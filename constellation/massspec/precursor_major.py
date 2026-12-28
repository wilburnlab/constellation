"""A bundle's points ordered by the precursor m/z each can be evidence for.

``peaks/`` is scan-major: a run's scans in the order they were acquired,
so every row group of it holds every isolation window (a window's scans
recur every cycle). A search reads the other way: a DIA query is matched
only in scans of its own window(s), over the whole gradient, and at MS1
only near its own m/z. This is the same points again, precursor-major,
so that what a query can match is contiguous on disk (PI, 2026-11-09;
``docs/plans/sweep.md``, "Precursor-major layout"). It is a copy, not an
index into ``peaks/``: Parquet reads pages, so pointers into a scan-major
file would read the whole run for each window.

Layout, one file per peak part (``part-RRRRR`` is ``peaks/part-RRRRR``'s
scans), so the build is the conversion's ranges and no scheme (DIA or
DDA, native windows or bins) has to be decided:

- ``ms<L>/part-RRRRR.parquet`` for L ≥ 2: ``lower`` (the scan's isolation
  lower bound; -inf for a scan missing either bound, which the sweep
  treats as unbounded), ``scan``, ``mz``, ``intensity``, and the
  instrument's point columns the peak part has (``peak_noise``,
  ``peak_baseline``, ``peak_resolution``: ``PEAK_INSTRUMENT_COLUMNS``),
  stably sorted by ``lower``, so each scan's points stay together and in
  stored order (a point's position among its scan's rows is its stored
  position). A row group closes where ``lower`` changes once it holds
  :data:`MIN_GROUP_ROWS`, and never holds more than :data:`MAX_GROUP_ROWS`,
  so a window's rows are a few row groups found by their statistics.
- ``ms1/part-RRRRR.parquet``: ``mz``, ``intensity``, ``scan``, ``point``
  (the stored position) and the same instrument columns, stably sorted by
  ``mz``, row groups of
  :data:`MAX_GROUP_ROWS`, so an m/z interval is a few row groups.
- ``scans.parquet``: every scan's ``scan``, ``level`` and ``n_points``,
  scans without points included.
- ``manifest.json`` and ``_SUCCESS``, whose stage key covers the layout
  version and a digest (xxh3-128) of every byte of each peak part and of
  ``scan_metadata.parquet`` (not the source's SHA-256, which every peak
  list of one ``.raw`` shares, nor modification times, which a copy
  changes; a file's size and footer were not enough, as two values swapped
  inside a page keep both). :func:`find_precursor_major` returns the
  layout only while that key still holds.

:func:`build_precursor_major` writes it from a bundle's peak parts, one
process per part at a time: ``massspec convert`` runs it as its last step
(unless ``--no-precursor-major``), as do ``centroid`` and the spectra-file
import, and ``massspec precursor-major BUNDLE`` runs it for any other
bundle. (Convert's range workers wrote it as they read until 2026-11-09:
no faster, and each held its range's points to sort them.) Values are the
bundle's own: no m/z correction is applied (a curve applies where named,
as everywhere).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core import stages
from constellation.massspec.bundle import MANIFEST_FILENAME as BUNDLE_MANIFEST
from constellation.massspec.bundle import peak_paths, read_bundle_manifest, require_scans
from constellation.massspec.schemas import PEAK_INSTRUMENT_COLUMNS

__all__ = [
    "LAYOUT_VERSION",
    "MAX_BUILD_WORKERS",
    "MAX_GROUP_ROWS",
    "MIN_GROUP_ROWS",
    "PRECURSOR_MAJOR_DIR",
    "BundleRead",
    "PrecursorMajor",
    "PrecursorMajorWriter",
    "build_precursor_major",
    "bundle_files",
    "check_digests",
    "finish_precursor_major",
    "find_precursor_major",
    "layout_key",
    "layout_stamp",
    "read_bundle",
    "stat_stamp",
]

PRECURSOR_MAJOR_DIR = "precursor_major"
#: Processes ``convert`` builds the layout in: on the wide-window run 8 were
#: no faster than 4 (memory bandwidth), and each holds at most
#: ``MAX_HELD_POINTS`` of a part's points at once (about 0.8 GB).
MAX_BUILD_WORKERS = 4
#: 2 (2026-11-09): a scan missing either isolation bound is stored as
#: unbounded (``lower`` -inf), as the sweep treats it; version 1 kept a
#: finite ``lower`` when only the upper bound was missing, and its points
#: were never read for that scan's queries.
#: 3 (2026-12-24, ladder-evidence §1.4): the instrument's point columns are
#: copied, for the sweep's point features.
LAYOUT_VERSION = 3
MIN_GROUP_ROWS = 1 << 13
MAX_GROUP_ROWS = 1 << 16
SCANS_FILENAME = "scans.parquet"
MANIFEST_FILENAME = "manifest.json"
KIND = "massspec_precursor_major"


def level_dir(level: int) -> str:
    return f"ms{int(level)}"


# ── writing ───────────────────────────────────────────────────────────


#: Points a layout writer holds before it writes what it has as files of
#: their own (``part-NNNNN-CCC.parquet``), at a scan's end: about 0.8 GB at
#: the ~100 bytes a held point costs while it is sorted. Until 2026-11-10 a
#: writer held its whole peak part, and a writer of one part a run
#: (``convert(workers=1)``, a ``.dia`` import) held the whole run.
MAX_HELD_POINTS = 1 << 23


class PrecursorMajorWriter:
    """One peak part's points, precursor-major. Fed the part's peaks in
    stored order (scans ascending, each scan's points together), it holds
    them and writes each level's file sorted on :meth:`close`, which returns
    each scan's point count, a row per run of a scan's points (summed by
    :func:`finish_precursor_major`). Past ``max_points`` held it writes what
    it holds, whole scans only, as files of their own: the sweep reads each
    file on its own, so a part's layout may be any number of them."""

    def __init__(self, root: Path | str, index: int, *, max_points: int | None = None) -> None:
        self.root = Path(root)
        self.index = int(index)
        self.max_points = MAX_HELD_POINTS if max_points is None else int(max_points)
        self._rows: dict[int, list[dict[str, np.ndarray]]] = {}
        self._types: dict[str, pa.DataType] = {}
        self._counts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._held = 0
        self._chunks = 0
        self._last_scan: int | None = None
        #: The most points held at once (for tests and measurement).
        self.peak_held = 0

    def write(self, peaks: pa.Table) -> None:
        """``peaks``: rows with ``scan``, ``level``, ``mz``, ``intensity``,
        ``isolation_lower`` and ``isolation_upper``, in stored order."""
        if peaks.num_rows == 0:
            return
        if self._held >= self.max_points:
            # Write out at a scan's end: the rows that finish the last scan
            # held go with it.
            scan = peaks.column("scan").to_numpy()
            if self._last_scan is not None and scan[0] == self._last_scan:
                other = scan != self._last_scan
                if not other.any():
                    # The whole batch is the scan held last, which may go on
                    # past it: hold it and write out where the scan ends.
                    # Until 2026-11-11 the flush came here, splitting a scan
                    # spanning three batches (review A8).
                    self._hold(peaks)
                    return
                k = int(np.argmax(other))
                self._hold(peaks.slice(0, k))
                peaks = peaks.slice(k)
            self._flush(final=False)
            if peaks.num_rows == 0:
                return
        self._hold(peaks)

    def _hold(self, peaks: pa.Table) -> None:
        if peaks.num_rows == 0:
            return
        scan = peaks.column("scan").to_numpy().astype(np.int64)
        self._last_scan = int(scan[-1])
        self._held += peaks.num_rows
        self.peak_held = max(self.peak_held, self._held)
        level = peaks.column("level").to_numpy().astype(np.int8)
        self._counts.append(_runs(scan, level))
        # Held as numpy columns (the bundle's own m/z and intensity types),
        # one list per level.
        for name in ("mz", "intensity"):
            self._types.setdefault(name, peaks.schema.field(name).type)
        lower = peaks.column("isolation_lower").to_numpy(zero_copy_only=False).astype(np.float64)
        upper = peaks.column("isolation_upper").to_numpy(zero_copy_only=False).astype(np.float64)
        cols = {
            "scan": scan.astype(np.int32),
            "mz": peaks.column("mz").to_numpy(),
            "intensity": peaks.column("intensity").to_numpy(),
            # Missing either bound is unbounded, as the sweep's schedule has it.
            "lower": np.where(np.isnan(lower) | np.isnan(upper), -np.inf, lower),
        }
        # The instrument's point columns, null as NaN (written back as null).
        for name in PEAK_INSTRUMENT_COLUMNS:
            if name in peaks.column_names:
                cols[name] = peaks.column(name).cast(pa.float32()).fill_null(np.nan).to_numpy()
        levels = np.unique(level)
        for lv in levels.tolist():
            sel = None if levels.size == 1 else level == lv
            self._rows.setdefault(int(lv), []).append(cols if sel is None else {k: v[sel] for k, v in cols.items()})

    def close(self) -> pa.Table:
        self._flush(final=True)
        return self._count_table()

    def _flush(self, *, final: bool) -> None:
        """Write what is held, each level sorted, as one file a level: the
        part's own name when it is all of the part, else a numbered piece."""
        name = (f"part-{self.index:05d}.parquet" if final and self._chunks == 0
                else f"part-{self.index:05d}-{self._chunks:03d}.parquet")  # fmt: skip
        for level, parts in sorted(self._rows.items()):
            if not parts:
                continue
            # Whole scans of one part: what it holds since the last piece.
            rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            self._rows[level] = []
            path = self.root / level_dir(level) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if level == 1:
                _write_ms1(rows, path, self._types)
            else:
                _write_fragments(rows, path, self._types)
        self._held = 0
        self._chunks += 1

    def _count_table(self) -> pa.Table:
        """Rows to be summed by (scan, level): each run of a scan's points,
        with its rows."""
        parts = self._counts
        if not parts:
            return pa.table({"scan": pa.array([], pa.int32()), "level": pa.array([], pa.int8()),
                             "n_points": pa.array([], pa.int32())})  # fmt: skip
        return pa.table({
            "scan": pa.array(np.concatenate([s for s, _, _ in parts]).astype(np.int32)),
            "level": pa.array(np.concatenate([lv for _, lv, _ in parts]).astype(np.int8)),
            "n_points": pa.array(np.concatenate([n for _, _, n in parts]).astype(np.int32)),
        })  # fmt: skip


def _runs(scan: np.ndarray, level: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each run of one scan's rows: (scan, level, rows)."""
    starts = np.flatnonzero(np.r_[True, scan[1:] != scan[:-1]])
    return scan[starts], level[starts], np.diff(np.r_[starts, scan.size]).astype(np.int64)


def _replace_into(table_writes, path: Path, schema: pa.Schema) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    # Encoded as the peak list is (plain floats under zstd): dictionaries of
    # m/z and intensity only grow the file.
    with pq.ParquetWriter(tmp, schema, compression="zstd", use_dictionary=False) as w:
        for t in table_writes:
            w.write_table(t, row_group_size=MAX_GROUP_ROWS)
    os.replace(tmp, path)


def _write_fragments(rows: dict[str, np.ndarray], path: Path, types: dict[str, pa.DataType]) -> None:
    lower = rows["lower"]
    # A run's scans have few distinct windows: sort their codes, which a
    # stable sort of small integers does in linear time.
    windows, code = np.unique(lower, return_inverse=True)
    code = code.astype(np.int16 if windows.size < (1 << 15) else np.int64)
    order = np.argsort(code, kind="stable")
    lower = lower[order]
    table = pa.table({
        "lower": pa.array(lower),
        "scan": pa.array(rows["scan"][order]),
        "mz": pa.array(rows["mz"][order], types.get("mz")),
        "intensity": pa.array(rows["intensity"][order], types.get("intensity")),
        **_instrument_columns(rows, order),
    })  # fmt: skip
    cuts = _group_cuts(lower)
    _replace_into((table.slice(a, b - a) for a, b in zip(cuts[:-1], cuts[1:], strict=True)), path, table.schema)


def _group_cuts(lower: np.ndarray) -> list[int]:
    """Row-group edges: a group closes where ``lower`` changes once it holds
    MIN_GROUP_ROWS, and holds at most MAX_GROUP_ROWS."""
    n = lower.size
    if n == 0:
        return [0, 0]
    changes = np.flatnonzero(lower[1:] != lower[:-1]) + 1
    cuts = [0]
    for edge in [*changes.tolist(), n]:
        while edge - cuts[-1] > MAX_GROUP_ROWS:
            cuts.append(cuts[-1] + MAX_GROUP_ROWS)
        if edge - cuts[-1] >= MIN_GROUP_ROWS or edge == n:
            if edge > cuts[-1]:
                cuts.append(edge)
    return cuts


def _write_ms1(rows: dict[str, np.ndarray], path: Path, types: dict[str, pa.DataType]) -> None:
    scan = rows["scan"]
    starts = np.flatnonzero(np.r_[True, scan[1:] != scan[:-1]])
    point = (np.arange(scan.size, dtype=np.int64) - np.repeat(starts, np.diff(np.r_[starts, scan.size]))).astype(np.int32)
    order = np.argsort(rows["mz"], kind="stable")
    table = pa.table({
        "mz": pa.array(rows["mz"][order], types.get("mz")),
        "intensity": pa.array(rows["intensity"][order], types.get("intensity")),
        "scan": pa.array(scan[order]),
        "point": pa.array(point[order]),
        **_instrument_columns(rows, order),
    })  # fmt: skip
    _replace_into([table], path, table.schema)


def _instrument_columns(rows: dict[str, np.ndarray], order: np.ndarray) -> dict[str, pa.Array]:
    """The instrument's point columns held, in ``order``, NaN written as null."""
    out = {}
    for name in PEAK_INSTRUMENT_COLUMNS:
        if name in rows:
            values = rows[name][order]
            out[name] = pa.array(values, pa.float32(), mask=np.isnan(values))
    return out


# ── the whole layout ─────────────────────────────────────────────────


def _content_digest(path: Path) -> str:
    """xxh3-128 of a file's bytes: the project's digest of content too large
    for 64 bits (CLAUDE.md, "Content-derived ids"); about 2 GB/s here, where
    SHA-256 ran at 350 MB/s (7 s for the wide-window run's peaks, at every
    sweep's start)."""
    import xxhash

    digest = xxhash.xxh3_128()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return f"{path.stat().st_size}:{digest.hexdigest()}"


#: The digest of a file's bytes that keys what is made from a bundle (the
#: layout here, the sweep's window totals).
content_digest = _content_digest


def bundle_files(bundle: Path | str) -> list[Path]:
    """The files a bundle's run is made of, in the order their digests are
    taken: its peak parts, then its scan metadata."""
    bundle = Path(bundle)
    return [*peak_paths(bundle), bundle / "scan_metadata.parquet"]


#: A secret of this process that seals what :func:`read_bundle` read, so a
#: check takes digests only with the stat they were read under.
_SEAL = os.urandom(16)


def _seal_of(bundle: str, digests: tuple, stamp: tuple) -> str:
    import xxhash

    described = json.dumps([bundle, [[str(f), d] for f, d in digests], [list(s) for s in stamp]])
    return xxhash.xxh3_128_hexdigest(_SEAL + described.encode())


@dataclass(frozen=True, eq=False)
class BundleRead:
    """What :func:`read_bundle` read of a bundle's run: each of
    :func:`bundle_files`' content digest and the stat they were read under,
    bound together. Opaque: made by :func:`read_bundle` alone (sealed with a
    secret of this process), and taken by every check where digests are
    (``check_digests``, ``layout_key``, ``find_precursor_major``,
    ``sweep.engine.run_identity``), so stale digests cannot travel with a
    stat taken later (the Claude review of §1.5, its third pass: a bundle's
    old digests with a stamp taken now judged its stale layout current and
    named the old run). It is checked in the process that read it, never
    sent to another."""

    bundle: str
    digests: tuple[tuple[Path, str], ...]
    stamp: tuple
    _seal: str = field(repr=False)

    def __reduce__(self):
        raise TypeError("a bundle's read is checked in the process that read it: send what is made from it")


def read_bundle(bundle: Path | str) -> BundleRead:
    """Each of :func:`bundle_files`' content digest (:func:`content_digest`),
    with their stat (:func:`stat_stamp`) as they were read, sealed together
    (:class:`BundleRead`). Every file's stat is taken before and after the
    whole is read, and a file that changed meanwhile (its size, its times,
    or the file itself replaced) is refused: the digests would be of no one
    state of the bundle."""
    files = bundle_files(bundle)
    before = _stat_stamp(files)
    out = tuple((f, _content_digest(f)) for f in files)
    if stat_stamp(bundle) != before:
        raise ValueError(f"{bundle}: its peak parts or scan metadata changed while they were read")
    where = os.path.abspath(bundle)
    return BundleRead(where, out, before, _seal_of(where, out, before))


def stat_stamp(bundle: Path | str) -> tuple:
    """Each of :func:`bundle_files`' path, device, inode, size and
    modification and change times: free to take, and different after any
    rewrite through new files (``convert --force`` replaces each part). It
    does not say a file's bytes are the ones read (a write through a
    writable memory mapping keeps it), so it is a check beside the digests,
    never in their place."""
    return _stat_stamp(bundle_files(bundle))


def layout_stamp(bundle: Path | str) -> tuple:
    """The stat (:func:`stat_stamp`'s fields) of what a precursor-major
    sweep reads: the bundle's scan metadata and every file of its layout.
    Taken when the layout is found current and again when the sweep ends,
    it says the files read are the ones the layout's key was judged on."""
    bundle = Path(bundle)
    root = bundle / PRECURSOR_MAJOR_DIR
    return _stat_stamp([bundle / "scan_metadata.parquet", *sorted(p for p in root.rglob("*") if p.is_file())])


def _stat_stamp(files) -> tuple:
    out = []
    for f in files:
        st = os.stat(f)
        out.append((str(f), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(out)


def _check_own_read(bundle: Path, read) -> None:
    """``read`` is :func:`read_bundle`'s, sealed in this process, and of
    ``bundle`` (its path; whether its files are still the ones read, a part
    added or removed included, is the stat's to say: :func:`check_digests`).
    Until the Claude review of §1.5, its sixth pass, the files were compared
    here too, so a part added during a build was called another bundle's
    read, not a change, and lost the advice to build again."""
    if not isinstance(read, BundleRead) or read._seal != _seal_of(read.bundle, read.digests, read.stamp):
        raise ValueError(f"{bundle}: a bundle's files are given as read_bundle read them (its BundleRead, "
                         f"made in this process), not as digests and a stat put together")  # fmt: skip
    if read.bundle != os.path.abspath(bundle):
        raise ValueError(f"{bundle}: the file digests given are not of its own peak parts and scan metadata")


def check_digests(bundle: Path | str, read: BundleRead) -> None:
    """Refuse ``read`` (:func:`read_bundle`'s) unless it is of ``bundle``'s
    own files, each in its place (:func:`bundle_files`), as they are now.
    Another bundle's digests, or a list cut short: the layout key took any
    list ending in a file named ``scan_metadata.parquet`` (the Claude review
    of §1.5: another copy's digests judged a stale layout current), where
    the run identity refused another bundle's paths. Digests no longer
    current: a file replaced or rewritten since changes the stat they were
    read under (its second pass: a bundle's own digests, read before its
    peaks were replaced, judged its stale layout current). And anything not
    made by :func:`read_bundle` in this process: digests and a stat given
    apart could pair stale digests with a stat taken now (its third pass)."""
    _check_own_read(bundle, read)
    if stat_stamp(bundle) != read.stamp:
        raise ValueError(f"{bundle}: its peak parts or scan metadata changed since the file digests given were "
                         f"read: read them again")  # fmt: skip


def layout_key(bundle: Path | str, *, read: BundleRead | None = None) -> str:
    """The stage key of a bundle's precursor-major layout: the layout
    version and a digest of every byte of each peak part and of the scan
    metadata. Until 2026-11-09 each file's size and Parquet footer stood in
    for its bytes, and two intensities swapped inside a page kept both, so
    an obsolete layout passed as current (review by Codex). About a second
    for 2 GB of peaks, paid once by a sweep's parent and once by a build.
    ``read`` (:func:`read_bundle`'s) must be the bundle's own and current
    (:func:`check_digests`), read already."""
    bundle = Path(bundle)
    if read is None:
        read = read_bundle(bundle)
    check_digests(bundle, read)
    parts = [[f.name, d] for f, d in read.digests[:-1]]
    return stages.stage_key(layout=LAYOUT_VERSION, peaks=parts, scan_metadata=read.digests[-1][1])


def finish_precursor_major(bundle: Path | str, counts: Iterable[pa.Table], *, read: BundleRead) -> Path:
    """Write ``scans.parquet`` (from the parts' point counts), the manifest
    and ``_SUCCESS``, after every part is written and the scan metadata is.
    Refuses a layout whose rows are not the peak list's. ``read``
    (:func:`read_bundle`'s) is what the build read before it read the
    parts: the layout's key is taken from it (:func:`layout_key`, which
    refuses a read that is not the bundle's own and current), so the files'
    stat is compared with it here and a change refused, and every count
    table must carry that key (:func:`_build_part` stamps it), so the
    layout is never stamped current for peaks it was not made from (the
    Claude review of §1.5, its second pass: the key was taken from the peaks
    as they were after the build, and peaks replaced during it left a layout
    of the old points current, 21 read where scan-major read 50; its fourth:
    a key and a read both taken after the peaks were replaced, given apart,
    finished a layout of the old points)."""
    bundle = Path(bundle)
    if not isinstance(read, BundleRead):
        raise TypeError("finish_precursor_major needs the read the build took before it read the parts "
                        "(read_bundle's)")  # fmt: skip
    # The read judged as this bundle's first, its stat after: until the
    # Claude review of §1.5, its fifth pass, the stat came first and named
    # another bundle's read a change during the build.
    _check_own_read(bundle, read)
    if stat_stamp(bundle) != read.stamp:
        raise ValueError(f"{bundle}: its peak parts or scan metadata changed while its precursor-major layout was "
                         f"built from them: build it again on a bundle no one is writing")  # fmt: skip
    key = layout_key(bundle, read=read)
    counts = list(counts)
    if any((t.schema.metadata or {}).get(_BUILD_KEY) != key.encode() for t in counts):
        raise ValueError(f"{bundle}: point counts not made by a build under this read of the bundle (each part's "
                         f"counts carry the layout key the build took first): build it again")  # fmt: skip
    root = bundle / PRECURSOR_MAJOR_DIR
    root.mkdir(parents=True, exist_ok=True)
    tables = [t.replace_schema_metadata(None) for t in counts if t.num_rows]
    scans = (pa.concat_tables(tables) if tables else
             pa.table({"scan": pa.array([], pa.int32()), "level": pa.array([], pa.int8()),
                       "n_points": pa.array([], pa.int32())}))  # fmt: skip
    scans = scans.group_by(["scan", "level"]).aggregate([("n_points", "sum")]).rename_columns(
        ["scan", "level", "n_points"]).sort_by("scan")  # fmt: skip
    scans = scans.set_column(2, "n_points", scans.column("n_points").cast(pa.int32()))
    peak_rows = sum(pq.read_metadata(p).num_rows for p in peak_paths(bundle))
    held = sum(pq.read_metadata(p).num_rows for p in root.glob("ms*/part-*.parquet"))
    counted = int(pc.sum(scans.column("n_points")).as_py() or 0)
    if not (peak_rows == held == counted):
        raise ValueError(
            f"{root}: {held} rows written and {counted} counted for a peak list of {peak_rows}: not its points"
        )
    pq.write_table(scans, root / SCANS_FILENAME, compression="zstd")
    levels = sorted(int(d.name[2:]) for d in root.glob("ms*") if d.is_dir())
    manifest = {
        "kind": KIND,
        "layout_version": LAYOUT_VERSION,
        # The instrument's point columns copied, with the bytes they add.
        "point_columns": _column_bytes(root.glob("ms*/part-*.parquet")),
        "levels": levels,
        "parts": {level_dir(lv): sorted(p.name for p in (root / level_dir(lv)).glob("part-*.parquet")) for lv in levels},
        "rows": held,
        "min_group_rows": MIN_GROUP_ROWS,
        "max_group_rows": MAX_GROUP_ROWS,
    }
    tmp = root / f".{MANIFEST_FILENAME}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(tmp, root / MANIFEST_FILENAME)
    stages.mark_done(root, key)
    return root


def _column_bytes(paths: Iterable[Path]) -> dict[str, int]:
    """Compressed bytes of each instrument point column over ``paths``."""
    out: dict[str, int] = {}
    for path in paths:
        meta = pq.read_metadata(path)
        names = meta.schema.to_arrow_schema().names
        for name in PEAK_INSTRUMENT_COLUMNS:
            if name not in names:
                continue
            i = names.index(name)
            size = sum(meta.row_group(g).column(i).total_compressed_size for g in range(meta.num_row_groups))
            out[name] = out.get(name, 0) + int(size)
    return out


@dataclass(frozen=True)
class PrecursorMajor:
    """A bundle's finished precursor-major layout."""

    root: Path
    levels: tuple[int, ...]
    key: str
    #: The instrument's point columns it holds (``PEAK_INSTRUMENT_COLUMNS``).
    point_columns: tuple[str, ...] = ()

    def files(self, level: int) -> list[Path]:
        return sorted((self.root / level_dir(level)).glob("part-*.parquet"))

    def scans(self) -> pa.Table:
        return pq.read_table(self.root / SCANS_FILENAME)


def find_precursor_major(bundle: Path | str, *, read: BundleRead | None = None) -> PrecursorMajor | None:
    """The bundle's precursor-major layout if it is finished and still the
    peak list's (its key holds); None otherwise. ``read``: the bundle's
    files read already (:func:`read_bundle`)."""
    bundle = Path(bundle)
    root = bundle / PRECURSOR_MAJOR_DIR
    if not (root / MANIFEST_FILENAME).exists():
        return None
    if read is not None:
        # Refused, not taken for a missing layout: digests of another bundle
        # are the caller's mistake (another copy's judged a stale layout
        # current), as are digests no longer current (its own, read before
        # its peaks changed).
        check_digests(bundle, read)
    try:
        key = layout_key(bundle, read=read)
    except (OSError, ValueError):
        return None
    if not stages.is_done(root, key):
        return None
    manifest = json.loads((root / MANIFEST_FILENAME).read_text())
    if manifest.get("kind") != KIND or manifest.get("layout_version") != LAYOUT_VERSION:
        return None
    return PrecursorMajor(root=root, levels=tuple(manifest["levels"]), key=key,
                          point_columns=tuple(c for c in PEAK_INSTRUMENT_COLUMNS
                                              if c in manifest.get("point_columns", {})))  # fmt: skip


# ── building one for an existing bundle ──────────────────────────────

_COLUMNS = ["scan", "level", "mz", "intensity", "isolation_lower", "isolation_upper"]


#: Rows a build reads of a peak part at a time.
BUILD_BATCH_ROWS = 1 << 20


#: The layout key a build took first, on each part's point counts
#: (:func:`finish_precursor_major` takes counts made under its read alone).
_BUILD_KEY = b"x.massspec.precursor_major.build_key"


def _build_part(part: str, root: str, index: int, key: str) -> pa.Table:
    writer = PrecursorMajorWriter(root, index)
    f = pq.ParquetFile(part)
    present = set(f.schema_arrow.names)
    columns = [*_COLUMNS, *(c for c in PEAK_INSTRUMENT_COLUMNS if c in present)]
    for batch in f.iter_batches(columns=columns, batch_size=BUILD_BATCH_ROWS):
        writer.write(pa.Table.from_batches([batch]))
    return _stamped(writer.close(), key)


def _stamped(counts: pa.Table, key: str) -> pa.Table:
    return counts.replace_schema_metadata({**(counts.schema.metadata or {}), _BUILD_KEY: key.encode()})


def build_precursor_major(bundle: Path | str, *, workers: int = 1, force: bool = False) -> Path:
    """Write ``bundle``'s precursor-major layout from its peak parts (in
    ``workers`` processes); a layout that is finished and current is kept
    unless ``force``."""
    import shutil

    bundle = Path(bundle)
    if (bundle / BUNDLE_MANIFEST).is_file():  # convert and centroid build it before their manifest
        require_scans(read_bundle_manifest(bundle), bundle, "the precursor-major layout")
    if not force and find_precursor_major(bundle) is not None:
        return bundle / PRECURSOR_MAJOR_DIR
    root = bundle / PRECURSOR_MAJOR_DIR
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    # The key of the peaks about to be read, taken first (finish_precursor_major).
    read = read_bundle(bundle)
    key = layout_key(bundle, read=read)
    parts = peak_paths(bundle)
    indices = [_part_index(p, i) for i, p in enumerate(parts)]
    jobs = [(str(p), str(root), k, key) for p, k in zip(parts, indices, strict=True)]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            counts = list(pool.map(_build_part, *zip(*jobs, strict=True)))
    else:
        counts = [_build_part(*job) for job in jobs]
    # Scans with no points are in no part: they come from the scan metadata.
    meta = pq.read_table(bundle / "scan_metadata.parquet", columns=["scan", "level"])
    every = pa.table({"scan": meta.column("scan").cast(pa.int32()), "level": meta.column("level").cast(pa.int8()),
                      "n_points": pa.array(np.zeros(meta.num_rows, np.int32))})  # fmt: skip
    return finish_precursor_major(bundle, [_stamped(every, key), *counts], read=read)


def _part_index(path: Path, i: int) -> int:
    stem = path.stem
    if stem.startswith("part-") and stem[5:].isdigit():
        return int(stem[5:])
    return i


def describe(bundle: Path | str) -> dict[str, Any] | None:
    """What a bundle's layout holds (its manifest), or None without one."""
    root = Path(bundle) / PRECURSOR_MAJOR_DIR
    path = root / MANIFEST_FILENAME
    return json.loads(path.read_text()) if path.exists() else None
