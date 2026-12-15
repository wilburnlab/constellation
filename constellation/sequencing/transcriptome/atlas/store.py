"""The atlas's support store: writing it in cluster order, and reading one
cluster of it as a few memory-mapped slices.

The format is :mod:`.schemas`'. This module owns it on both sides — the EM
builder (``em.atlas_build``) hands the writer batches; the reader serves the
read API (:mod:`.read`), a notebook and the browser — and imports nothing of
the EM.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.sequencing.transcriptome.atlas.schemas import (
    ATLAS_CLUSTER_RANGE_TABLE,
    ATLAS_DEPARTURE_TABLE,
    ATLAS_INSERTION_TABLE,
    ATLAS_READ_INDEX,
    ATLAS_READ_OFFSETS,
    ATLAS_READ_TABLE,
    CLUSTERS_FILE,
    DEPARTURES_FILE,
    INSERTIONS_FILE,
    READ_INDEX_FILE,
    READ_OFFSETS_FILE,
    READS_FILE,
    STAMP_FILE,
    SUPPORT_FORMAT,
)
from constellation.sequencing.transcriptome.atlas.wire import (
    BELOW_FLOOR,
    EXTENT_REFUSED,
    INSERT_CLIP_3P,
    INSERT_CLIP_5P,
    INSERT_INTERIOR,
    INSERT_UNPLACED,
    PLACED,
    UNDER_PLACED,
    allele_of_byte,
)


class StoreError(ValueError):
    """A support store is missing, unfinished or of another format."""


#: Every file a support store holds; :func:`clear_store_dir` removes these
#: and refuses anything else.
STORE_FILES = (
    READS_FILE,
    DEPARTURES_FILE,
    INSERTIONS_FILE,
    READ_OFFSETS_FILE,
    CLUSTERS_FILE,
    READ_INDEX_FILE,
    STAMP_FILE,
)


def _fresh(path: Path) -> Path:
    """``path`` with nothing at it: a file there is unlinked rather than
    truncated, so a hard link into a published revision is never written
    through (review of 2026-12-07, D4)."""
    if path.is_symlink() or path.exists():
        path.unlink()
    return path


def check_store_dir(directory: Path) -> None:
    """Raise :class:`StoreError` unless ``directory`` is absent, empty or
    holds only a store's files: the directories a store may be written to
    (review of 2026-12-07, D2)."""
    directory = Path(directory)
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise StoreError(f"{directory} is not a directory")
    if not directory.exists():
        return
    allowed = set(STORE_FILES) | {f"{name}.tmp" for name in STORE_FILES}
    foreign = sorted(
        p.name
        for p in directory.iterdir()
        if p.name not in allowed or p.is_dir() or p.is_symlink()
    )
    if foreign:
        shown = ", ".join(foreign[:5]) + (
            f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
        )
        raise StoreError(
            f"{directory} holds {shown}, which a support store does not: give a "
            f"new or empty directory, or a support store's own"
        )


def clear_store_dir(directory: Path) -> None:
    """Make ``directory`` ready for a store: create it, or remove the store
    files in it. Anything else in it is refused (:func:`check_store_dir`)
    and nothing is removed: a caller's directory is never emptied."""
    directory = Path(directory)
    check_store_dir(directory)
    if not directory.exists():
        directory.mkdir(parents=True)
        return
    for p in list(directory.iterdir()):
        p.unlink()


_GAP = ord("-")
#: The wire's allele code of every byte, for whole arrays at once.
_ALLELE_LUT = np.array([allele_of_byte(b) for b in range(256)], dtype=np.int64)
#: Failure bits: a placed read carrying any of them is judged and refused.
_FAILED = BELOW_FLOOR | UNDER_PLACED | EXTENT_REFUSED


# ── writing ───────────────────────────────────────────────────────────


class SupportStoreWriter:
    """Write a support store, a batch of reads at a time, in cluster order.

    Each :meth:`add` gives reads sorted by ``(cluster_id, read_row)`` and
    following the previous batch's last read, with their departures and
    insertions grouped by read in the same order and counted per read. The
    writer streams each file and keeps only the running offsets and the
    current cluster's range, so memory is the batch (C5). :meth:`close`
    writes the offsets, the cluster ranges and the read index, and the stamp
    last: a store without its stamp is unfinished.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = self.directory / STAMP_FILE
        if stamp.exists():
            stamp.unlink()
        self._sinks = [
            pa.OSFile(str(_fresh(self.directory / name)), "wb")
            for name in (READS_FILE, DEPARTURES_FILE, INSERTIONS_FILE)
        ]
        self._reads, self._deps, self._ins = (
            pa.ipc.new_file(sink, schema)
            for sink, schema in zip(
                self._sinks,
                (ATLAS_READ_TABLE, ATLAS_DEPARTURE_TABLE, ATLAS_INSERTION_TABLE),
            )
        )
        self._dep_offsets: list[np.ndarray] = [np.zeros(1, np.int64)]
        self._ins_offsets: list[np.ndarray] = [np.zeros(1, np.int64)]
        self._n_reads = 0
        self._n_deps = 0
        self._n_ins = 0
        self._last: tuple[int, int] | None = None
        self._ranges: list[tuple[int, int, int]] = []  # cluster, lo, hi

    def add(
        self,
        reads: pa.Table,
        n_departures: np.ndarray,
        departures: pa.Table,
        n_insertions: np.ndarray,
        insertions: pa.Table,
    ) -> None:
        n = reads.num_rows
        if n == 0:
            return
        reads = reads.select(ATLAS_READ_TABLE.names).cast(ATLAS_READ_TABLE)
        cid = np.asarray(reads.column("cluster_id").to_numpy(), dtype=np.int64)
        row = np.asarray(reads.column("read_row").to_numpy(), dtype=np.int64)
        key_ok = (np.diff(cid) > 0) | ((np.diff(cid) == 0) & (np.diff(row) > 0))
        if not bool(np.all(key_ok)):
            raise StoreError("a batch's reads are not in (cluster_id, read_row) order")
        if self._last is not None and (int(cid[0]), int(row[0])) <= self._last:
            raise StoreError(
                "a batch does not follow the previous one in cluster order"
            )
        n_departures = np.asarray(n_departures, dtype=np.int64)
        n_insertions = np.asarray(n_insertions, dtype=np.int64)
        if n_departures.size != n or n_insertions.size != n:
            raise StoreError("one departure and one insertion count per read")
        if (
            int(n_departures.sum()) != departures.num_rows
            or int(n_insertions.sum()) != insertions.num_rows
        ):
            raise StoreError("the counts do not add up to the rows given")

        self._reads.write_table(reads)
        self._deps.write_table(
            departures.select(ATLAS_DEPARTURE_TABLE.names).cast(ATLAS_DEPARTURE_TABLE)
        )
        self._ins.write_table(
            insertions.select(ATLAS_INSERTION_TABLE.names).cast(ATLAS_INSERTION_TABLE)
        )
        self._dep_offsets.append(self._n_deps + np.cumsum(n_departures))
        self._ins_offsets.append(self._n_ins + np.cumsum(n_insertions))

        # Cluster ranges: where the cluster id changes, within and across batches.
        starts = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts.tolist(), ends.tolist()):
            c = int(cid[s])
            lo, hi = self._n_reads + s, self._n_reads + e
            if self._ranges and self._ranges[-1][0] == c:
                self._ranges[-1] = (c, self._ranges[-1][1], hi)
            else:
                self._ranges.append((c, lo, hi))

        self._n_reads += n
        self._n_deps += departures.num_rows
        self._n_ins += insertions.num_rows
        self._last = (int(cid[-1]), int(row[-1]))

    def close(self, *, extra: dict | None = None) -> dict:
        """Finish the store; returns the stamp written."""
        for w in (self._reads, self._deps, self._ins):
            w.close()
        for sink in self._sinks:
            sink.close()
        offsets = pa.table(
            {
                "dep_offset": pa.array(np.concatenate(self._dep_offsets)),
                "ins_offset": pa.array(np.concatenate(self._ins_offsets)),
            },
            schema=ATLAS_READ_OFFSETS,
        )
        _write_one(self.directory / READ_OFFSETS_FILE, offsets)
        ranges = np.asarray(self._ranges, dtype=np.int64).reshape(-1, 3)
        _write_one(
            self.directory / CLUSTERS_FILE,
            pa.table(
                {
                    "cluster_id": pa.array(ranges[:, 0]),
                    "read_lo": pa.array(ranges[:, 1]),
                    "read_hi": pa.array(ranges[:, 2]),
                },
                schema=ATLAS_CLUSTER_RANGE_TABLE,
            ),
        )
        # The read index: reads.arrow rows in read_id order (ties by row).
        with pa.memory_map(str(self.directory / READS_FILE), "r") as mm:
            ids = pa.ipc.open_file(mm).read_all().column("read_id")
            order = pc.sort_indices(
                pa.table(
                    {
                        "read_id": ids,
                        "row": pa.array(np.arange(len(ids), dtype=np.int64)),
                    }
                ),
                sort_keys=[("read_id", "ascending"), ("row", "ascending")],
            )
        _write_one(
            self.directory / READ_INDEX_FILE,
            pa.table({"row": order.cast(pa.int64())}, schema=ATLAS_READ_INDEX),
        )
        stamp = {
            "format": SUPPORT_FORMAT,
            "n_reads": self._n_reads,
            "n_clusters": int(ranges.shape[0]),
            "n_departures": self._n_deps,
            "n_insertions": self._n_ins,
            **(extra or {}),
        }
        stamp["bytes"] = {
            p.name: p.stat().st_size for p in sorted(self.directory.glob("*.arrow"))
        }
        tmp = self.directory / (STAMP_FILE + ".tmp")
        tmp.write_text(json.dumps(stamp, indent=1, sort_keys=True))
        tmp.replace(self.directory / STAMP_FILE)
        return stamp


def _write_one(path: Path, table: pa.Table) -> None:
    """One file, one record batch (so a reader views a column without a copy)."""
    with (
        pa.OSFile(str(_fresh(path)), "wb") as sink,
        pa.ipc.new_file(sink, table.schema) as w,
    ):
        w.write_table(table.combine_chunks(), max_chunksize=max(table.num_rows, 1))


def rebuild_window(
    consensus: bytes,
    span_lo: int | None,
    span_hi: int | None,
    dep_col: list[int],
    dep_base: list[int],
    ins_before: list[int],
    ins_kind: list[int],
    ins_bases: list[bytes],
    *,
    clips: bool = True,
) -> bytes:
    """One read's bytes from its stored rows and the consensus (C3).

    Walks the read's events, not its columns: the consensus is copied a
    stretch at a time between them, so the cost is the read's departures
    and insertions. Departures are in column order; interior insertions in
    the order stored, each before its column (``before_col == span_hi``
    after the last). An unplaced read (``span_lo`` None) is its kind-3
    bytes. ``clips=False`` gives the aligned stretch alone.
    """
    if span_lo is None:
        if not clips:
            return b""
        whole = [b for b, k in zip(ins_bases, ins_kind) if k == INSERT_UNPLACED]
        return whole[0] if whole else b""
    clip5 = clip3 = b""
    events: list[tuple[int, int, int, bytes | int]] = []
    for n, (c, k, b) in enumerate(zip(ins_before, ins_kind, ins_bases)):
        if k == INSERT_INTERIOR:
            # Before column c: sorts ahead of a departure at c, stored order kept.
            events.append((c, 0, n, b))
        elif k == INSERT_CLIP_5P:
            clip5 = b
        elif k == INSERT_CLIP_3P:
            clip3 = b
    for c, b in zip(dep_col, dep_base):
        events.append((c, 1, 0, b))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    buf = bytearray(clip5 if clips else b"")
    at = span_lo
    for c, is_dep, _n, b in events:
        if c > at:
            buf += consensus[at:c]
            at = c
        if is_dep:
            if b != _GAP:
                buf.append(b)
            at = c + 1
        else:
            buf += b
    if span_hi > at:
        buf += consensus[at:span_hi]
    if clips:
        buf += clip3
    return bytes(buf)


# ── reading ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ClusterSlice:
    """One cluster's rows of the store, zero-copy where Arrow allows."""

    cluster_id: int
    reads: pa.Table
    #: Per read, where its departures / insertions start in the slices
    #: below (``n + 1`` each, from 0).
    dep_start: np.ndarray
    ins_start: np.ndarray
    departures: pa.Table
    insertions: pa.Table


def _open(path: Path) -> pa.Table:
    """A store file, memory-mapped; one that is missing or not Arrow is a
    :class:`StoreError` (a damaged store, not a reader's defect)."""
    try:
        mm = pa.memory_map(str(path), "r")
        return pa.ipc.open_file(mm).read_all()
    except (OSError, pa.ArrowInvalid) as exc:
        raise StoreError(
            f"{path}: not a readable file of a support store: {exc}"
        ) from None


class SupportStore:
    """A finished support store, memory-mapped."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        stamp = self.directory / STAMP_FILE
        if not stamp.is_file():
            raise StoreError(
                f"{self.directory}: no {STAMP_FILE} — not a finished support store"
            )
        self.stamp = json.loads(stamp.read_text())
        if self.stamp.get("format") != SUPPORT_FORMAT:
            raise StoreError(
                f"{self.directory}: support store format {self.stamp.get('format')!r}; "
                f"this code reads {SUPPORT_FORMAT}"
            )
        # Sizes first: a file grown or cut under its stamp may not open.
        self._check_sizes()
        self.reads = _open(self.directory / READS_FILE)
        self.departures = _open(self.directory / DEPARTURES_FILE)
        self.insertions = _open(self.directory / INSERTIONS_FILE)
        offsets = _open(self.directory / READ_OFFSETS_FILE)
        self._dep_offset = offsets.column("dep_offset").chunk(0).to_numpy()
        self._ins_offset = offsets.column("ins_offset").chunk(0).to_numpy()
        ranges = _open(self.directory / CLUSTERS_FILE)
        self.cluster_ids = (
            ranges.column("cluster_id").chunk(0).to_numpy()
            if ranges.num_rows
            else np.empty(0, np.int64)
        )
        self._lo = (
            ranges.column("read_lo").chunk(0).to_numpy()
            if ranges.num_rows
            else np.empty(0, np.int64)
        )
        self._hi = (
            ranges.column("read_hi").chunk(0).to_numpy()
            if ranges.num_rows
            else np.empty(0, np.int64)
        )
        index = _open(self.directory / READ_INDEX_FILE)
        self._read_index = (
            index.column("row").chunk(0).to_numpy()
            if index.num_rows
            else np.empty(0, np.int64)
        )
        self._check_stamp()

    def _check_stamp(self) -> None:
        """The files are the ones the stamp was written over (C3 at read
        time; review of 2026-12-07, S4): its counts, its offsets' ends and
        its byte sizes. A file swapped, cut short or repaired by hand would
        otherwise open, and reads be rebuilt wrong without a word."""
        st = self.stamp
        n = self.reads.num_rows
        found = {
            "n_reads": n,
            "n_clusters": int(self.cluster_ids.size),
            "n_departures": self.departures.num_rows,
            "n_insertions": self.insertions.num_rows,
        }
        bad = [
            f"{k} {v} (stamped {st.get(k)})"
            for k, v in found.items()
            if st.get(k) is not None and int(st[k]) != v
        ]
        for name, offsets, total in (
            ("departure", self._dep_offset, self.departures.num_rows),
            ("insertion", self._ins_offset, self.insertions.num_rows),
        ):
            if offsets.size != n + 1 or (
                offsets.size and (int(offsets[0]) != 0 or int(offsets[-1]) != total)
            ):
                bad.append(
                    f"{name} offsets of {offsets.size} rows ending at "
                    f"{int(offsets[-1]) if offsets.size else None}, for {n} reads "
                    f"and {total} {name}s"
                )
        if self._read_index.size != n:
            bad.append(f"a read index of {self._read_index.size} rows for {n} reads")
        if self._hi.size and (int(self._lo[0]) != 0 or int(self._hi[-1]) != n):
            bad.append(
                f"cluster ranges covering [{int(self._lo[0])}, {int(self._hi[-1])})"
            )
        if bad:
            raise StoreError(
                f"{self.directory}: not the store its stamp describes: "
                + "; ".join(bad)
            )

    def _check_sizes(self) -> None:
        """The stamp's byte sizes, before anything is read."""
        bad = []
        for name, size in (self.stamp.get("bytes") or {}).items():
            path = self.directory / name
            have = path.stat().st_size if path.is_file() else None
            if have != int(size):
                bad.append(f"{name} of {have} bytes (stamped {size})")
        if bad:
            raise StoreError(
                f"{self.directory}: not the store its stamp describes: "
                + "; ".join(bad)
            )

    @classmethod
    def open(cls, directory: Path) -> "SupportStore":
        return cls(directory)

    @property
    def n_reads(self) -> int:
        return self.reads.num_rows

    @property
    def cluster_read_ranges(self) -> tuple[np.ndarray, np.ndarray]:
        """``(read_lo, read_hi)`` of every cluster, in ``cluster_ids`` order."""
        return self._lo, self._hi

    def cluster_range(self, cluster_id: int) -> tuple[int, int]:
        """``(read_lo, read_hi)`` of a cluster; ``KeyError`` if it has none."""
        i = int(np.searchsorted(self.cluster_ids, int(cluster_id)))
        if i >= self.cluster_ids.size or int(self.cluster_ids[i]) != int(cluster_id):
            raise KeyError(cluster_id)
        return int(self._lo[i]), int(self._hi[i])

    def cluster_slice(self, cluster_id: int) -> ClusterSlice:
        lo, hi = self.cluster_range(cluster_id)
        d0, d1 = int(self._dep_offset[lo]), int(self._dep_offset[hi])
        i0, i1 = int(self._ins_offset[lo]), int(self._ins_offset[hi])
        return ClusterSlice(
            cluster_id=int(cluster_id),
            reads=self.reads.slice(lo, hi - lo),
            dep_start=(self._dep_offset[lo : hi + 1] - d0).astype(np.int64),
            ins_start=(self._ins_offset[lo : hi + 1] - i0).astype(np.int64),
            departures=self.departures.slice(d0, d1 - d0),
            insertions=self.insertions.slice(i0, i1 - i0),
        )

    def rows_of_read(self, read_id: str) -> np.ndarray:
        """reads.arrow rows of every window of ``read_id`` (sorted)."""
        ids = _Permuted(self.reads.column("read_id"), self._read_index)
        lo = bisect.bisect_left(ids, read_id)
        hi = bisect.bisect_right(ids, read_id, lo=lo)
        return np.sort(self._read_index[lo:hi]).astype(np.int64)

    def cluster_of_row(self, row: int) -> int:
        """The cluster whose range holds reads.arrow row ``row``; ``KeyError``
        outside ``[0, n_reads)`` (S5)."""
        row = int(row)
        if not 0 <= row < self.n_reads:
            raise KeyError(row)
        i = int(np.searchsorted(self._lo, row, side="right")) - 1
        if i < 0 or row >= int(self._hi[i]):
            raise KeyError(row)
        return int(self.cluster_ids[i])

    # ── what a cluster's rows say ─────────────────────────────────────

    def reconstruct(
        self, cluster_id: int, consensus: str, *, which: str = "window"
    ) -> list[bytes]:
        """Each read's bytes, from the store and the consensus: ``"window"``
        is the whole transcript window (clips included; an unplaced read's
        stored bytes), ``"aligned"`` only its aligned stretch."""
        if which not in ("window", "aligned"):
            raise ValueError(f"which must be 'window' or 'aligned', got {which!r}")
        s = self.cluster_slice(cluster_id)
        cons = consensus.encode()
        span_lo = s.reads.column("span_lo").to_pylist()
        span_hi = s.reads.column("span_hi").to_pylist()
        dep_col = s.departures.column("col").to_numpy()
        dep_base = s.departures.column("base").to_numpy()
        ins_before = s.insertions.column("before_col").to_numpy()
        ins_kind = s.insertions.column("kind").to_numpy()
        ins_bases = s.insertions.column("bases").to_pylist()
        out: list[bytes] = []
        for r in range(s.reads.num_rows):
            d0, d1 = int(s.dep_start[r]), int(s.dep_start[r + 1])
            i0, i1 = int(s.ins_start[r]), int(s.ins_start[r + 1])
            out.append(
                rebuild_window(
                    cons,
                    span_lo[r],
                    span_hi[r],
                    dep_col[d0:d1].tolist(),
                    dep_base[d0:d1].tolist(),
                    ins_before[i0:i1].tolist(),
                    ins_kind[i0:i1].tolist(),
                    ins_bases[i0:i1],
                    clips=which == "window",
                )
            )
        return out

    def column_counts(
        self, cluster_id: int, consensus: str, *, over: str = "pass"
    ) -> dict:
        """Per consensus column, from the stored alignments: the reads
        covering it and their alleles (``counts[:, 0:5]`` = A C G T gap; an N
        or other byte counts toward none), over the placed reads that passed
        every rule (``"pass"``) or every placed read (``"all"``)."""
        if over not in ("pass", "all"):
            raise ValueError(f"over must be 'pass' or 'all', got {over!r}")
        s = self.cluster_slice(cluster_id)
        n_cols = len(consensus)
        placement = s.reads.column("placement").to_numpy()
        lo = s.reads.column("span_lo").fill_null(-1).to_numpy().astype(np.int64)
        hi = s.reads.column("span_hi").fill_null(-1).to_numpy().astype(np.int64)
        sel = (placement & PLACED) > 0
        if over == "pass":
            sel &= (placement & _FAILED) == 0
        cover = np.zeros(n_cols + 1, dtype=np.int64)
        np.add.at(cover, lo[sel], 1)
        np.add.at(cover, hi[sel], -1)
        cover = np.cumsum(cover)[:n_cols]
        ref = _ALLELE_LUT[np.frombuffer(consensus.encode(), dtype=np.uint8)]
        counts = np.zeros((n_cols, 5), dtype=np.int64)
        acgt = ref < 4
        counts[np.flatnonzero(acgt), ref[acgt]] = cover[acgt]
        read_of_dep = np.repeat(np.arange(s.reads.num_rows), np.diff(s.dep_start))
        keep = sel[read_of_dep]
        cols = s.departures.column("col").to_numpy()[keep].astype(np.int64)
        alleles = _ALLELE_LUT[s.departures.column("base").to_numpy()[keep]]
        from_ref = ref[cols] < 4
        np.add.at(counts, (cols[from_ref], ref[cols][from_ref]), -1)
        to_allele = alleles <= 4
        np.add.at(counts, (cols[to_allele], alleles[to_allele]), 1)
        return {"cover": cover, "counts": counts, "ref": ref}

    def columns(
        self,
        cluster_id: int,
        consensus: str,
        *,
        over: str = "pass",
        model=None,
        eps_floor: float = 0.0,
    ) -> pa.Table:
        """One row per consensus column, from the fresh alignments.

        ``cover`` counts the reads spanning the column; ``depth`` those with
        a known allele there (A C G T or gap: an N or other IUPAC byte is no
        vote), ``base_cov`` those with a base, ``major`` the commonest of the
        five and ``minor_frac`` the share of everything else — the support
        wire's definitions. ``hp_run`` is the consensus's homopolymer run (a
        column that is no base taking the base most voted there, as the
        M-step reads it) and ``eps`` the error rate the run's ``ErrorModel``
        gives the column's context (``variants.context_eps``, with ``minor``
        the runner-up allele as the M-step reads it), under ``model`` (the
        run's recorded model; the default ``ErrorModel()`` otherwise).
        """
        from constellation.sequencing.transcriptome.cluster.denovo._cigar import (
            base_codes,
        )
        from constellation.sequencing.transcriptome.cluster.denovo.variants import (
            ErrorModel,
            context_eps,
            homopolymer_runs,
        )

        got = self.column_counts(cluster_id, consensus, over=over)
        counts = got["counts"].astype(np.float64)
        n = counts.shape[0]
        depth = counts.sum(axis=1)
        base_cov = counts[:, :4].sum(axis=1)
        major = np.argmax(counts, axis=1)
        rest = counts.copy()
        rest[np.arange(n), major] = -1.0
        minor = np.argmax(rest, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            minor_frac = np.where(
                depth > 0, (depth - counts.max(axis=1)) / np.maximum(depth, 1), 0.0
            )
        # The M-step's context codes (``em.columns._context_codes``): a column
        # whose consensus is no base (N, a gap) sits in the run of the base
        # most voted there.
        codes = base_codes(consensus).astype(np.int64)
        codes = np.where(codes < 4, codes, np.argmax(counts[:, :4], axis=1))
        hp_run = homopolymer_runs(codes) if n else np.zeros(0, np.int32)
        eps = context_eps(major, minor, hp_run, model or ErrorModel(), eps_floor)
        return pa.table(
            {
                "col": pa.array(np.arange(n, dtype=np.int32)),
                "ref_base": pa.array(got["ref"].astype(np.int8)),
                "cover": pa.array(got["cover"].astype(np.int64)),
                "n_a": pa.array(got["counts"][:, 0]),
                "n_c": pa.array(got["counts"][:, 1]),
                "n_g": pa.array(got["counts"][:, 2]),
                "n_t": pa.array(got["counts"][:, 3]),
                "n_gap": pa.array(got["counts"][:, 4]),
                "depth": pa.array(depth),
                "base_cov": pa.array(base_cov),
                "major": pa.array(major.astype(np.int8)),
                "minor": pa.array(minor.astype(np.int8)),
                "minor_frac": pa.array(minor_frac),
                "hp_run": pa.array(hp_run.astype(np.int32)),
                "eps": pa.array(eps),
            }
        )


class _Permuted:
    """``column[order[i]]`` as a sequence ``bisect`` can search."""

    def __init__(self, column: pa.ChunkedArray, order: np.ndarray) -> None:
        self._chunks = column.chunks
        self._starts = np.concatenate(
            [[0], np.cumsum([len(c) for c in self._chunks])]
        ).astype(np.int64)
        self._order = order

    def __len__(self) -> int:
        return int(self._order.size)

    def __getitem__(self, i: int) -> str:
        row = int(self._order[i])
        c = int(np.searchsorted(self._starts, row, side="right")) - 1
        return self._chunks[c][row - int(self._starts[c])].as_py()


__all__ = [
    "STORE_FILES",
    "ClusterSlice",
    "StoreError",
    "SupportStore",
    "SupportStoreWriter",
    "check_store_dir",
    "clear_store_dir",
    "rebuild_window",
]
