"""Make a finished EM run into an atlas (docs/plans/transcriptome-atlas.md,
PR1 P5): a self-contained, read-optimised revision that needs neither the
run's rounds nor its corpus to be read.

A revision holds::

    manifest.json        AtlasManifest (kind transcriptome_atlas)
    stages/<stage>.json  each stage's key, paths, the stages it depends on, inputs,
                         time, and where it was reused from (core.revisions)
    support/             every member aligned afresh (em.atlas_build, atlas.store)
    evidence/            the last round's M-step evidence on the clusters
    tables/              index.parquet, sequences.parquet, nodes.parquet,
                         feature_quant.parquet, cluster_edges.parquet
    fasta/               cluster.fa.gz and proteins.fa.gz, bgzip with .fai / .gzi
    samples/             the demultiplexing's samples, when they can be found

Each stage is keyed by everything it depends on (C4). A stage whose key is
the current revision's is hard-linked from it, never rebuilt; anything else
is built in ``.building-<rev>/`` and the revision published by repointing
``CURRENT`` (``core.revisions``). A stage the builder does not make (one an
annotation export added through ``core.revisions.derive``) is carried into
the new revision while the stages it depends on keep their keys, and
dropped by name, with a note, when one does not.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core import revisions as R
from constellation.core.stages import file_sha256, read_json, stage_key
from constellation.sequencing.transcriptome.atlas.identity import (
    different_run,
    run_generation,
    run_identity,
)
from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest
from constellation.sequencing.transcriptome.atlas.schemas import (
    ATLAS_INDEX_TABLE,
    ATLAS_SEQUENCE_TABLE,
    SUPPORT_FORMAT,
)
from constellation.sequencing.transcriptome.atlas.store import SupportStore
from constellation.sequencing.transcriptome.atlas.wire import (
    BELOW_FLOOR,
    EXTENT_REFUSED,
    PLACED,
    ROLE_ABSORBED,
    ROLE_FOLDED,
    UNDER_PLACED,
    WIRE_VERSION,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
    BLOCK_ROWS,
    BUCKET_BYTES,
    AtlasBuildError,
    build_support,
    last_round,
    run_rules,
    support_inputs,
    verify_revision,
)

#: Bump when what a stage writes changes, so a revision from before is
#: never reused for one after. Tables 2: ``nodes.parquet``.
TABLES_VERSION = 2
FASTA_VERSION = 2
SAMPLES_VERSION = 1
#: What ``build_tables`` writes into ``sequences.parquet``, the one file the
#: FASTA reads: the FASTA is keyed on it and ``clusters.parquet``, not on the
#: whole tables stage (review of 2026-12-07, "Keys").
SEQUENCES_VERSION = 1
#: Rows per row group of sequences.parquet: one cluster's read is one group.
SEQUENCE_ROW_GROUP = 8_192
INDEX_ROW_GROUP = 65_536

#: Each stage's directories in a revision.
STAGE_PATHS = {
    "support": ("support",),
    "evidence": ("evidence",),
    "tables": ("tables",),
    "fasta": ("fasta",),
    "samples": ("samples",),
}
#: The stages each stage is made from, beyond its own inputs: recorded with
#: their keys (``core.revisions.write_stage_record``), so a stage another
#: program adds can say what it reads and be carried by the same rule. The
#: FASTA is keyed on the sequences themselves, not on the tables stage.
STAGE_DEPENDS = {
    "evidence": ("support",),
    "tables": ("support", "evidence"),
}


# ── tables ────────────────────────────────────────────────────────────


def _digest(values: list) -> pa.Array:
    import xxhash

    return pa.array(
        [
            None if v is None else xxhash.xxh3_128_digest(v.encode("ascii", "replace"))
            for v in values
        ],
        pa.binary(16),
    )


def _column_or_nulls(batch: pa.RecordBatch, name: str, typ) -> pa.Array:
    i = batch.schema.get_field_index(name)
    return pa.nulls(batch.num_rows, typ) if i < 0 else batch.column(i).cast(typ)


def _support_stats(store: SupportStore, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Per cluster of ``ids`` (sorted): its reads' range in the store, counts
    by placement and role, and the median ``aln_identity`` of its placed
    reads (exact)."""
    n = ids.size
    at = np.searchsorted(store.cluster_ids, ids)
    at_c = np.minimum(at, max(store.cluster_ids.size - 1, 0))
    has = (store.cluster_ids.size > 0) & (store.cluster_ids[at_c] == ids)
    lo_all, hi_all = store.cluster_read_ranges
    lo = np.where(has, lo_all[at_c] if lo_all.size else 0, 0).astype(np.int64)
    hi = np.where(has, hi_all[at_c] if hi_all.size else 0, 0).astype(np.int64)

    reads = store.reads
    placement = reads.column("placement").to_numpy().astype(np.uint8)
    role = reads.column("role").to_numpy().astype(np.int8)
    ident = (
        reads.column("aln_identity").to_numpy(zero_copy_only=False).astype(np.float64)
    )
    # Which index row each store read belongs to (the store is in id order).
    which = np.repeat(np.arange(n), hi - lo)
    if which.size != reads.num_rows:
        raise AtlasBuildError(
            f"the index's clusters cover {which.size} of the store's {reads.num_rows} reads"
        )
    placed = (placement & PLACED) > 0
    failed = (placement & (BELOW_FLOOR | UNDER_PLACED | EXTENT_REFUSED)) > 0

    def count(mask: np.ndarray) -> np.ndarray:
        return np.bincount(which[mask], minlength=n).astype(np.int32)

    out = {
        "read_lo": lo,
        "read_hi": hi,
        "n_placed": count(placed),
        "n_admitted": count(placed & ~failed),
        "n_below_floor": count((placement & BELOW_FLOOR) > 0),
        "n_under_placed": count((placement & UNDER_PLACED) > 0),
        "n_extent_refused": count((placement & EXTENT_REFUSED) > 0),
        "n_unplaced": count(~placed),
        "n_absorbed_reads": count(role == ROLE_ABSORBED),
        "n_folded_reads": count(role == ROLE_FOLDED),
    }
    ok = placed & np.isfinite(ident)
    w, v = which[ok], ident[ok]
    order = np.lexsort((v, w))
    w, v = w[order], v[order]
    k = np.bincount(w, minlength=n)
    start = np.concatenate([[0], np.cumsum(k)[:-1]])
    median = np.full(n, np.nan)
    some = k > 0
    if v.size:
        a = v[start[some] + (k[some] - 1) // 2]
        b = v[start[some] + k[some] // 2]
        median[some] = (a + b) / 2.0
    out["median_aln_identity"] = median.astype(np.float32)
    return out


def build_tables(
    run_dir: Path,
    store_dir: Path,
    out: Path,
    evidence_dir: Path | None = None,
    *,
    round_index: int | None = None,
) -> dict:
    """``tables/``: the index (one narrow row per cluster, with what the
    store found of its reads), the sequences, every node of the last round
    (``nodes.parquet``, :func:`~.atlas_build.round_nodes`), and the run's
    quantities and cluster edges as they are."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        round_nodes,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        ReplayError,
        cluster_node_map,
    )

    run_dir = Path(run_dir)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(run_dir / "clusters.parquet")
    names = set(pf.schema_arrow.names)
    wanted = [
        c
        for c in (
            "cluster_id",
            "n_reads",
            "consensus_sequence",
            "predicted_protein",
            "orf_start",
            "orf_end",
            "orf_strand",
            "codon_table",
            "n_unique_sequences",
            "representative_read_id",
        )
        if c in names
    ]
    base_parts = []
    last_id = None
    with pq.ParquetWriter(
        tables / "sequences.parquet", ATLAS_SEQUENCE_TABLE, compression="zstd"
    ) as seq_writer:
        for batch in pf.iter_batches(batch_size=65_536, columns=wanted):
            ids = batch.column(batch.schema.get_field_index("cluster_id")).cast(
                pa.int64()
            )
            ids_np = ids.to_numpy()
            if (last_id is not None and ids_np.size and ids_np[0] <= last_id) or np.any(
                np.diff(ids_np) <= 0
            ):
                raise AtlasBuildError("clusters.parquet is not in cluster_id order")
            if ids_np.size:
                last_id = int(ids_np[-1])
            cons = _column_or_nulls(batch, "consensus_sequence", pa.string())
            prot = _column_or_nulls(batch, "predicted_protein", pa.string())
            seq_writer.write_table(
                pa.table(
                    {
                        "cluster_id": ids,
                        "consensus": pc.fill_null(cons, ""),
                        "protein": prot,
                    },
                    schema=ATLAS_SEQUENCE_TABLE,
                ),
                row_group_size=SEQUENCE_ROW_GROUP,
            )
            base_parts.append(
                pa.table(
                    {
                        "cluster_id": ids,
                        "n_reads": _column_or_nulls(batch, "n_reads", pa.int32()),
                        "length": pc.fill_null(pc.binary_length(cons), 0).cast(
                            pa.int32()
                        ),
                        "protein_length": pc.fill_null(pc.binary_length(prot), 0).cast(
                            pa.int32()
                        ),
                        "orf_start": _column_or_nulls(batch, "orf_start", pa.int32()),
                        "orf_end": _column_or_nulls(batch, "orf_end", pa.int32()),
                        "orf_strand": _column_or_nulls(
                            batch, "orf_strand", pa.string()
                        ),
                        "codon_table": _column_or_nulls(
                            batch, "codon_table", pa.int32()
                        ),
                        "n_unique_sequences": _column_or_nulls(
                            batch, "n_unique_sequences", pa.int32()
                        ),
                        "representative_read_id": _column_or_nulls(
                            batch, "representative_read_id", pa.string()
                        ),
                        "consensus_digest": _digest(cons.to_pylist()),
                        "protein_digest": _digest(prot.to_pylist()),
                    }
                )
            )
    base = pa.concat_tables(base_parts).combine_chunks() if base_parts else None
    if base is None:
        raise AtlasBuildError(f"{run_dir}: clusters.parquet holds no cluster")

    try:
        nodes = cluster_node_map(run_dir)
    except ReplayError:
        nodes = None
    if nodes is not None:
        folded = (
            pc.fill_null(
                pc.list_value_length(nodes.column("folded_node_template_ids")), 0
            )
            if "folded_node_template_ids" in nodes.column_names
            else pa.array(np.zeros(nodes.num_rows, np.int32))
        )
        keep = [
            c
            for c in (
                "cluster_id",
                "round",
                "parent_template_id",
                "haplotype_id",
                "node_template_id",
                "rebuilt",
                "n_absorbed",
                "consensus_content_id",
                "protein_content_id",
            )
            if c in nodes.column_names
        ]
        nodes = nodes.select(keep).append_column("n_folded", folded.cast(pa.int32()))
        base = base.join(nodes, "cluster_id", join_type="left outer").sort_by(
            "cluster_id"
        )

    ids = base.column("cluster_id").to_numpy().astype(np.int64)
    stats = _support_stats(SupportStore.open(store_dir), ids)
    cols = {}
    for f in ATLAS_INDEX_TABLE:
        if f.name in stats:
            cols[f.name] = pa.array(stats[f.name]).cast(f.type)
        elif f.name in base.column_names:
            cols[f.name] = base.column(f.name).cast(f.type)
        else:
            cols[f.name] = pa.nulls(base.num_rows, f.type)
    if evidence_dir is not None:
        # How each cluster's M-step evidence was put on its consensus (C6);
        # "none" where its template left none.
        from constellation.sequencing.transcriptome.atlas.schemas import (
            EVIDENCE_CLUSTERS_FILE,
        )

        ev = pa.ipc.open_file(
            pa.memory_map(str(Path(evidence_dir) / EVIDENCE_CLUSTERS_FILE))
        ).read_all()
        e_ids = ev.column("cluster_id").to_numpy().astype(np.int64)
        e_map = ev.column("mapping").to_pylist()
        at = np.searchsorted(e_ids, ids)
        status = [
            e_map[k] if k < e_ids.size and e_ids[k] == i else "none"
            for k, i in zip(at.tolist(), ids.tolist())
        ]
        cols["evidence_status"] = pa.array(status, pa.string())
    median = cols["median_aln_identity"]
    cols["median_aln_identity"] = pc.if_else(
        pc.is_nan(median), pa.scalar(None, pa.float32()), median
    )
    index = pa.table(cols, schema=ATLAS_INDEX_TABLE)
    pq.write_table(
        index,
        tables / "index.parquet",
        compression="zstd",
        row_group_size=INDEX_ROW_GROUP,
    )
    n_nodes = None
    if nodes is not None:
        node_table = round_nodes(run_dir, round_index)
        pq.write_table(
            node_table,
            tables / "nodes.parquet",
            compression="zstd",
            row_group_size=INDEX_ROW_GROUP,
        )
        n_nodes = node_table.num_rows
    copied = []
    for name in ("feature_quant.parquet", "cluster_edges.parquet"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, tables / name)
            copied.append(name)
    return {"n_clusters": index.num_rows, "n_nodes": n_nodes, "copied": copied}


def tables_inputs(
    run_dir: Path, support_key: str, evidence_key: str | None = None
) -> dict:
    run_dir = Path(run_dir)
    return {
        "support": support_key,
        "evidence": evidence_key,
        "files": {
            name: file_sha256(run_dir / name) if (run_dir / name).exists() else None
            for name in (
                "clusters.parquet",
                "cluster_nodes.parquet",
                "feature_quant.parquet",
                "cluster_edges.parquet",
            )
        },
        "version": TABLES_VERSION,
    }


# ── fasta ─────────────────────────────────────────────────────────────


class _BgzipSink:
    """A BGZF file written through ``bgzip -@ threads`` where the env has one
    (deflate is the stage's whole cost: about 12x faster at 6 threads, the
    same bytes), else through pysam's single-threaded writer. A bgzip that
    fails is an ``AtlasBuildError`` carrying what it said (R4)."""

    def __init__(self, path: Path, threads: int) -> None:
        import subprocess
        import tempfile

        from constellation.thirdparty.compress import resolve_bgzip

        self.path = path
        self._fh = None
        self._err = None
        self._proc = None
        self._pysam = None
        bgzip = resolve_bgzip()
        if bgzip is not None:
            self._fh = open(path, "wb")
            self._err = tempfile.TemporaryFile()
            self._proc = subprocess.Popen(
                [str(bgzip), "-@", str(max(1, int(threads))), "-c"],
                stdin=subprocess.PIPE,
                stdout=self._fh,
                stderr=self._err,
            )
        else:
            from pysam.libcbgzf import BGZFile

            self._pysam = BGZFile(str(path), "wb")

    def _failure(self, what: str) -> AtlasBuildError:
        code = self._proc.wait()
        self._err.seek(0)
        said = self._err.read().decode("utf-8", "replace").strip()
        return AtlasBuildError(
            f"bgzip {what} writing {self.path} (exit {code})"
            + (f": {said}" if said else "")
        )

    def write(self, data: bytes) -> None:
        if self._proc is None:
            self._pysam.write(data)
            return
        try:
            self._proc.stdin.write(data)
        except OSError as exc:  # BrokenPipeError: bgzip has gone
            self.abort()
            raise self._failure("stopped") from exc

    def close(self) -> None:
        if self._proc is None:
            self._pysam.close()
            return
        try:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            code = self._proc.wait()
        finally:
            self._fh.close()
        if code != 0:
            raise self._failure("failed")
        self._err.close()

    def abort(self) -> None:
        """Stop without finishing the file (another sink failed)."""
        if self._proc is None:
            try:
                self._pysam.close()
            except Exception:  # noqa: BLE001 - closing what is being abandoned
                pass
            return
        if self._proc.poll() is None:
            self._proc.kill()
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        self._proc.wait()
        self._fh.close()


def fasta_inputs(run_dir: Path) -> dict:
    """What the FASTA depends on: the sequences, which ``build_tables``
    takes from ``clusters.parquet`` alone."""
    path = Path(run_dir) / "clusters.parquet"
    return {
        "clusters": file_sha256(path) if path.exists() else None,
        "sequences_version": SEQUENCES_VERSION,
        "version": FASTA_VERSION,
    }


def build_fasta(tables_dir: Path, out: Path, *, threads: int = 1) -> dict:
    """``fasta/cluster.fa.gz`` and ``proteins.fa.gz``: bgzip, with the
    ``.fai`` and ``.gzi`` a reader needs to fetch one record."""
    import pysam

    fasta = out / "fasta"
    fasta.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(Path(tables_dir) / "sequences.parquet")
    counts = {"cluster.fa.gz": 0, "proteins.fa.gz": 0}
    nt = _BgzipSink(fasta / "cluster.fa.gz", threads)
    try:
        aa = _BgzipSink(fasta / "proteins.fa.gz", threads)
    except BaseException:
        nt.abort()
        raise
    try:
        for batch in pf.iter_batches(batch_size=65_536):
            ids = batch.column(0).to_pylist()
            seqs = batch.column(1).to_pylist()
            prots = batch.column(2).to_pylist()
            nt.write(
                "".join(f">cluster_{c}\n{s}\n" for c, s in zip(ids, seqs)).encode(
                    "ascii"
                )
            )
            counts["cluster.fa.gz"] += len(ids)
            kept = [(c, p) for c, p in zip(ids, prots) if p]
            aa.write("".join(f">cluster_{c}\n{p}\n" for c, p in kept).encode("ascii"))
            counts["proteins.fa.gz"] += len(kept)
    except BaseException:
        nt.abort()
        aa.abort()
        raise
    try:
        nt.close()
    finally:
        aa.close()
    for name, n in counts.items():
        if n:
            pysam.faidx(str(fasta / name))
        else:
            (fasta / name).unlink()
    return counts


# ── samples ───────────────────────────────────────────────────────────


def find_samples(run_dir: Path, demux_dir: Path | None) -> Path | None:
    """The demultiplexing's ``samples/`` bundle: from ``demux_dir``, which
    must hold one, else the one the run's manifest names, when it is there.
    A relative path in the manifest is the run's, never the shell's working
    directory (review of 2026-12-07, W2)."""
    if demux_dir is not None:
        d = Path(demux_dir).expanduser()
        if not (d / "samples" / "samples.parquet").is_file():
            raise AtlasBuildError(
                f"--demux-dir {d} holds no samples/samples.parquet: is it the "
                f"run's `transcriptome demultiplex` directory?"
            )
        return d / "samples"
    record = read_json(Path(run_dir) / "manifest.json")
    recorded = record.get("demux_dir") if isinstance(record, dict) else None
    if recorded:
        d = Path(recorded)
        if not d.is_absolute():
            d = Path(run_dir) / d
        if (d / "samples" / "samples.parquet").is_file():
            return d / "samples"
    return None


_BUNDLE_FILES = ("samples.parquet", "edges.parquet")


def _write_bundle(base_dir: Path, out: Path, metadata_from: Path | None, metadata=None) -> Path:
    """A ``Samples`` bundle at ``out``: ``base_dir``'s samples and edges
    (their bytes), and metadata copied from ``metadata_from`` or written from
    ``metadata``, or none; its manifest written as ``save_samples`` writes
    one."""
    from constellation.sequencing.samples import (
        METADATA_FILE,
        METADATA_RECORD,
        save_metadata,
    )

    out.mkdir(parents=True)
    for name in _BUNDLE_FILES:
        shutil.copyfile(base_dir / name, out / name)
    tables = ["samples", "edges"]
    if metadata_from is not None:
        for name in (METADATA_FILE, METADATA_RECORD):
            shutil.copyfile(metadata_from / name, out / name)
        tables.append("metadata")
    elif metadata is not None:
        save_metadata(metadata, out)
        tables.append("metadata")
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "format": "parquet_dir",
                "tables": tables,
                "container": "Samples",
                "schema_version": 1,
            },
            indent=2,
        )
    )
    return out


def stage_samples(
    found: Path | None,
    current: Path | None,
    sample_metadata: Path | bool | None,
    scratch: Path,
) -> Path | None:
    """The ``samples/`` bundle a build stages (docs/plans/explore-v2.md
    §3.2), or None to carry the current revision's (as before, when the
    demultiplexing's is not found and nothing is asked).

    ``found`` is the demultiplexing's bundle; ``current`` this run's current
    revision. ``sample_metadata``:

    - a path: a TSV read against the samples (``found``'s, else the current
      revision's), attached in place of any metadata they had;
    - ``False``: the samples without metadata;
    - ``None``: a bundle that carries metadata is used as it is; otherwise
      the current revision's metadata is kept while the samples are the
      ones it was attached to (its ``base_digest``), and a build whose
      samples changed stops, naming the change, rather than drop the
      metadata or attach it to other samples.

    A bundle the rule changes is written under ``scratch``."""
    from constellation.sequencing.samples import (
        METADATA_RECORD,
        SampleMetadataError,
        load_metadata,
        load_samples,
        read_sample_metadata,
        samples_digest,
    )

    held_dir = None
    if current is not None and (current / "samples" / "samples.parquet").is_file():
        held_dir = current / "samples"
    base_dir = found if found is not None else held_dir
    try:
        if sample_metadata is None:
            # Read only where metadata is in play: a bundle is otherwise
            # staged as it is, whatever it holds.
            if found is None or held_dir is None or (found / METADATA_RECORD).is_file():
                return found
            held = load_metadata(held_dir)
            if held is None:
                return found
            base = load_samples(found)
            digest = samples_digest(base)
            if held.base_digest != digest:
                raise AtlasBuildError(
                    f"the samples at {found} are not the ones the current revision's "
                    f"sample metadata was attached to (digest {digest[:12]}, the "
                    f"metadata's {held.base_digest[:12]}): give --sample-metadata TSV "
                    f"to attach metadata to these samples, or --no-sample-metadata "
                    f"to build without"
                )
            return _write_bundle(found, scratch / "samples", held_dir)
        if base_dir is None:
            if sample_metadata is False:
                return None
            raise AtlasBuildError(
                "--sample-metadata: no samples to attach it to (the demultiplexing's "
                "samples/ was not found and the current revision has none; give --demux-dir)"
            )
        base = load_samples(base_dir).with_metadata(None)
        if sample_metadata is False:
            if load_metadata(base_dir) is None and base_dir == found:
                return found
            return _write_bundle(base_dir, scratch / "samples", None)
        metadata = read_sample_metadata(Path(sample_metadata), base)
        return _write_bundle(base_dir, scratch / "samples", None, metadata)
    except SampleMetadataError as exc:
        raise AtlasBuildError(f"sample metadata: {exc}") from None


def samples_inputs(samples: Path | None) -> dict:
    files = {}
    if samples is not None:
        for p in sorted(samples.rglob("*")):
            if p.is_file():
                files[str(p.relative_to(samples))] = file_sha256(p)
    return {"files": files, "version": SAMPLES_VERSION}


# ── which run ─────────────────────────────────────────────────────────
# (``run_identity`` and ``different_run`` are the reader's, ``atlas.identity``.)


def _other_run(keep_dir: Path, other_dir: Path) -> str | None:
    """``prune``'s test: a revision of another run than the current one's is
    spared."""
    from constellation.core.manifests import ManifestError, read_manifest

    try:
        keep = read_manifest(keep_dir, AtlasManifest)
        other = read_manifest(other_dir, AtlasManifest)
    except ManifestError as exc:
        return f"manifest unreadable: {exc}"
    reason = different_run(
        other.run_identity, other.run_dir, keep.run_identity, keep.run_dir
    )
    return None if reason is None else f"another run's: {reason}"


# ── the E-step ────────────────────────────────────────────────────────


def estep_record(run_dir: Path, round_index: int) -> dict:
    """How the last round's E-step chose, for a reader of each read's
    runner-up (review of 2026-12-07, P3): the aligner and round-1 rule the
    run's stamp records, and whether the round measured who came second
    (where not, a read's missing runner-up is unknown, not "no rival")."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        round_runner_up_measured,
    )

    run_dir = Path(run_dir)
    stamp = read_json(run_dir / "rounds" / "estep.json")
    stamp = stamp if isinstance(stamp, dict) else {}
    rd = run_dir / "rounds" / f"r{int(round_index):02d}"
    return {
        "round": int(round_index),
        # A run without a stamp is minimap2's (round_io's reading).
        "aligner": stamp.get("estep_aligner", "minimap2"),
        "round1_rule": stamp.get("round1_rule", "replication"),
        "runner_up_measured": bool(round_runner_up_measured(rd)),
    }


# ── the atlas ─────────────────────────────────────────────────────────


@dataclass
class AtlasBuild:
    """What :func:`build_atlas` did."""

    atlas_dir: Path
    revision: str
    revision_dir: Path
    #: False when the current revision already held every stage's key.
    built: bool
    manifest: AtlasManifest
    report: dict = field(default_factory=dict)


def _stage_record(directory: Path, name: str) -> dict | None:
    """A stage's completion record, or None: none, or one that cannot be
    read (a kill while it was written), which is no record (R1)."""
    return R.stage_record(directory, name)


def _finished(directory: Path | None, name: str, key: str) -> dict | None:
    """The record of stage ``name`` in ``directory`` when it is of ``key``
    and its files are there (a stage removed by hand is not reused, R3). A
    record from before records named their paths has the builder's."""
    return R.whole_stage(directory, name, key, default_paths=STAGE_PATHS.get(name))


def _depends(name: str, keys: dict) -> dict:
    """The stages ``name`` is made from, with their keys."""
    return {d: keys[d] for d in STAGE_DEPENDS.get(name, ()) if d in keys}


def carried_stages(
    current: Path | None, keys: dict
) -> tuple[dict[str, dict], dict[str, str]]:
    """The stages of ``current`` the builder does not make (an annotation
    export's), carried into a revision holding ``keys`` while every stage
    each depends on keeps its key and its files are whole; the others,
    dropped by name with why (review of 2026-12-07, P2)."""
    if current is None:
        return {}, {}
    foreign = {}
    for name in sorted(R.stage_names(current) - set(STAGE_PATHS)):
        record = R.stage_record(current, name)
        if record is not None:
            foreign[name] = record
    # The builder's own stages' paths are its, whether or not built.
    held_paths = [p for paths in STAGE_PATHS.values() for p in paths]
    carried, dropped = R.carry(foreign, keys, held_paths)
    for name, record in list(carried.items()):
        if R.whole_stage(current, name, record.get("key")) is None:
            del carried[name]
            dropped[name] = "its files are not whole in the current revision"
    # What depended on a stage dropped just now goes too.
    if dropped:
        again, more = R.carry(carried, keys, held_paths)
        carried, dropped = again, {**dropped, **more}
    return carried, dropped


@dataclass
class StagePlan:
    """Which stages a revision holds, each one's key and inputs, and why a
    stage is carried from the current revision or left out."""

    keys: dict
    inputs: dict
    notes: dict = field(default_factory=dict)


def plan_stages(
    run_dir: Path,
    round_index: int,
    rules,
    *,
    samples: Path | None,
    evidence: bool,
    fasta: bool,
    current: Path | None = None,
) -> StagePlan:
    """Every stage's inputs and key (C4). ``evidence`` / ``fasta`` False do
    not build the stage, and carry the current revision's where its key
    still holds (a flag means "do not build", never "drop"). Samples not
    found are carried from the current revision when it has them."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
        evidence_inputs,
    )

    run_dir = Path(run_dir)
    inputs = {"support": support_inputs(run_dir, round_index, rules)}
    keys = {"support": stage_key(**inputs["support"])}
    notes: dict = {}

    def optional(name: str, wanted: bool, make_inputs, flag: str) -> None:
        held = _stage_record(current, name) if current is not None else None
        if not wanted and held is None:
            return
        got = make_inputs()
        key = stage_key(**got)
        if wanted:
            inputs[name], keys[name] = got, key
        elif _finished(current, name, key) is not None:
            inputs[name], keys[name] = got, key
            notes[name] = f"carried: {flag} keeps the current revision's"
        else:
            notes[name] = (
                f"left out: {flag}, and the current revision's no longer holds"
            )

    optional(
        "evidence",
        evidence,
        lambda: {"support": keys["support"], **evidence_inputs(run_dir, round_index)},
        "--no-evidence",
    )
    inputs["tables"] = tables_inputs(run_dir, keys["support"], keys.get("evidence"))
    keys["tables"] = stage_key(**inputs["tables"])
    optional("fasta", fasta, lambda: fasta_inputs(run_dir), "--no-fasta")
    if samples is not None:
        inputs["samples"] = samples_inputs(samples)
        keys["samples"] = stage_key(**inputs["samples"])
    elif current is not None:
        held = _stage_record(current, "samples")
        if held is not None and _finished(current, "samples", held.get("key")):
            inputs["samples"] = held.get("inputs") or {}
            keys["samples"] = held["key"]
            notes["samples"] = (
                "carried: the demultiplexing's samples/ was not found (give --demux-dir)"
            )
    return StagePlan(keys=keys, inputs=inputs, notes=notes)


def _same_run_revisions(atlas_dir: Path, identity: dict, run_dir: Path) -> list[Path]:
    """This run's revisions, newest first."""
    from constellation.core.manifests import ManifestError, read_manifest

    out = []
    for rev in reversed(R.list_revisions(atlas_dir)):
        d = R.revision_dir(atlas_dir, rev)
        try:
            m = read_manifest(d, AtlasManifest)
        except ManifestError:
            continue
        if different_run(m.run_identity, m.run_dir, identity, run_dir) is None:
            out.append(d)
    return out


def _holds(directory: Path, keys: dict, generation: str | None) -> bool:
    """``directory`` holds exactly these stages (its own and any it carries),
    each whole under its key, and was made from this finalization of the run
    (``identity.run_generation``, the reader's rule too: a revision the
    browser would refuse is never up to date)."""
    from constellation.core.manifests import ManifestError, read_manifest

    if not (
        R.stage_names(directory) == set(keys)
        and all(_finished(directory, n, k) is not None for n, k in keys.items())
    ):
        return False
    try:
        made_from = read_manifest(directory, AtlasManifest).run_created_at
    except ManifestError:
        return False
    return made_from == generation


def _clear_leftovers(
    atlas_dir: Path, say: Callable[[str], None] | None = None
) -> list[str]:
    """Remove what a kill or a failure left that is marked a build's of this
    atlas (``core.revisions``: ``.building-<rev>`` and ``.work`` holding the
    owner's mark). Anything merely named like one is left, and named."""
    removed = []
    for stale in R.unfinished_builds(atlas_dir):
        shutil.rmtree(stale)
        removed.append(stale.name)
    # An empty work directory is not a leftover worth reporting.
    if R.remove_work(atlas_dir):
        removed.append(R.WORK)
    if say is not None:
        for name in R.unclaimed(atlas_dir):
            say(f"left in place: {name} (not marked as a build of this atlas)")
    return removed


def build_atlas(
    run_dir: Path,
    atlas_dir: Path | None = None,
    *,
    demux_dir: Path | None = None,
    sample_metadata: Path | bool | None = None,
    threads: int = 1,
    resume: bool = False,
    fasta: bool = True,
    evidence: bool = True,
    verify: int | str | None = None,
    verify_seed: int = 0,
    force: bool = False,
    prune: bool = False,
    block_rows: int = BLOCK_ROWS,
    bucket_bytes: int = BUCKET_BYTES,
    progress: Callable[[str], None] | None = None,
) -> AtlasBuild:
    """Make (or bring up to date) the atlas of the EM run at ``run_dir`` in
    ``atlas_dir`` (``<run>/atlas`` by default).

    Every stage is keyed (C4); a stage whose key the current revision, or
    another revision of this run, holds whole is linked from it. When the
    current revision holds every stage, nothing is built; another revision
    of this run that holds every stage (one a kill left between its rename
    and the repoint) is published instead (``adopted`` in the report). ``resume`` keeps an interrupted build's work: its
    stamped blocks, and every stage it finished under the same key (linked
    from it); without it both are cleared. The work is kept until the
    revision is published.

    ``verify``: reads rebuilt from the finished store and compared with the
    corpus. ``None`` (the default) checks every read when the support is
    built here, and nothing more when it is not; ``"all"`` or a number of
    clusters drawn by ``verify_seed`` is a request, honoured whether or not
    anything is built (an up-to-date atlas, or a store linked from an
    earlier revision, is checked from its own tables); ``0`` checks none
    beyond the per-read check made while aligning. ``evidence``: replay the
    last round's evidence templates and put their evidence on the clusters
    (C6). ``evidence`` / ``fasta`` False build no such stage, and carry the
    current revision's where its key still holds. A stage of the current
    revision the builder does not make (one ``core.revisions.derive`` added)
    is carried while the stages it depends on keep their keys, and dropped
    by name otherwise (``report["notes"]``, the manifest's ``notes``).

    ``sample_metadata``: a TSV of typed columns per sample to attach,
    ``False`` to build without, or ``None`` to keep the current revision's
    while the samples are the ones it was attached to
    (:func:`stage_samples`).

    ``atlas_dir`` must be new, empty or an atlas, and an atlas made from
    another run is refused unless ``force`` (its revisions are then kept,
    and never pruned with this run's). ``prune``: afterwards, under the same
    lock, remove this run's revisions that the current one supersedes
    (:func:`~constellation.core.revisions.prune`)
    and what failed builds left; what was removed and spared is in
    ``report["pruned"]``. A prune that fails leaves the revision published
    and says why in ``report["prune_error"]``.
    """
    from constellation.core.locks import file_lock

    if not (
        verify is None or verify == "all" or (isinstance(verify, int) and verify >= 0)
    ):
        raise ValueError(f"verify must be None, 'all' or a count >= 0, not {verify!r}")
    say = progress or (lambda _msg: None)
    run_dir = Path(run_dir).resolve()
    atlas_dir = Path(atlas_dir) if atlas_dir is not None else run_dir / "atlas"
    try:
        R.check_root(atlas_dir, what="an atlas")
    except R.RevisionError as exc:
        raise AtlasBuildError(str(exc)) from None
    atlas_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(atlas_dir / R.LOCK, wait=False), tempfile.TemporaryDirectory(
        prefix="constellation-atlas-samples-"
    ) as scratch:
        try:
            build = _build_locked(
                run_dir,
                atlas_dir,
                demux_dir=demux_dir,
                sample_metadata=sample_metadata,
                scratch=Path(scratch),
                threads=threads,
                resume=resume,
                fasta=fasta,
                evidence=evidence,
                verify=verify,
                verify_seed=verify_seed,
                force=force,
                block_rows=block_rows,
                bucket_bytes=bucket_bytes,
                say=say,
            )
        except R.RevisionError as exc:
            raise AtlasBuildError(str(exc)) from None
        if prune:
            # The revision is published by now: a prune that fails says so
            # beside it (``report["prune_error"]``) rather than losing it.
            try:
                pruned = R.prune(atlas_dir, removable=_other_run, holding_lock=True)
                leftovers = _clear_leftovers(atlas_dir, say)
            except (R.RevisionError, OSError) as exc:
                build.report["prune_error"] = str(exc)
                say(f"pruning failed: {exc}")
                return build
            build.report["pruned"] = {
                "kept": pruned.kept,
                "removed": pruned.removed,
                "spared": pruned.spared,
                "leftovers": leftovers,
            }
            for rev in pruned.removed:
                say(f"pruned revision {rev}")
            for name in leftovers:
                say(f"removed {name}")
        return build


def _published(atlas_dir, revision_dir, report, *, adopted: bool) -> AtlasBuild:
    from constellation.core.manifests import read_manifest

    if adopted:
        report["adopted"] = revision_dir.name
    return AtlasBuild(
        atlas_dir=atlas_dir,
        revision=revision_dir.name,
        revision_dir=revision_dir,
        built=False,
        manifest=read_manifest(revision_dir, AtlasManifest),
        report=report,
    )


def _build_locked(
    run_dir,
    atlas_dir,
    *,
    demux_dir,
    sample_metadata,
    scratch,
    threads,
    resume,
    fasta,
    evidence,
    verify,
    verify_seed,
    force,
    block_rows,
    bucket_bytes,
    say,
):
    from constellation.core.manifests import (
        ManifestError,
        read_manifest,
        write_manifest,
    )

    t_all = time.perf_counter()
    # Before any work: a CURRENT this build could not repoint (a copied
    # atlas's) fails now, not after the alignment.
    R.check_pointers(atlas_dir)
    identity = run_identity(run_dir)
    r = last_round(run_dir)
    rules = run_rules(run_dir, r)
    found = find_samples(run_dir, demux_dir)
    generation = run_generation(run_dir)

    current = R.resolve_current(atlas_dir)
    other = None
    was = None
    if current is not None:
        try:
            was = read_manifest(current, AtlasManifest)
        except ManifestError as exc:
            raise AtlasBuildError(
                f"{atlas_dir}: the current revision's manifest is unreadable ({exc})"
            ) from None
        other = different_run(was.run_identity, was.run_dir, identity, run_dir)
        if other is not None and not force:
            raise AtlasBuildError(
                f"{atlas_dir} is the atlas of another run ({other}). Give this run's "
                f"atlas its own --output-dir, or --force to build it here (the other "
                f"run's revisions are kept)."
            )
    samples = stage_samples(
        found, current if other is None else None, sample_metadata, scratch
    )
    plan = plan_stages(
        run_dir,
        r,
        rules,
        samples=samples,
        evidence=evidence,
        fasta=fasta,
        current=current if other is None else None,
    )
    keys, inputs = plan.keys, plan.inputs
    # Stages another program added to this run's current revision: carried
    # while what they depend on holds, dropped by name otherwise (P2).
    carried, dropped = carried_stages(current if other is None else None, keys)
    for name, why in dropped.items():
        plan.notes[name] = f"dropped: {why}"
    all_keys = {**keys, **{n: rec["key"] for n, rec in carried.items()}}
    for name, note in plan.notes.items():
        say(f"{name}: {note}")

    # A request to verify (anything but the default and 0) is honoured
    # whether or not the support is built here.
    asked = verify is not None and verify != 0
    sample = None if verify in (None, "all") else int(verify)
    work = atlas_dir / R.WORK
    report: dict = {"notes": dict(plan.notes)} if plan.notes else {}

    def check(revision_dir: Path) -> None:
        if asked:
            say(f"verification: rebuilding reads from revision {revision_dir.name}")
            R.claim_work(atlas_dir)
            report["verify"] = verify_revision(
                revision_dir,
                run_dir,
                work=work / "verify",
                sample=sample,
                seed=verify_seed,
                threads=threads,
            )
            shutil.rmtree(work / "verify", ignore_errors=True)
            R.remove_work(atlas_dir, only_if_empty=True)

    # Up to date only for this run's own revision: another run's (built over
    # with force) can lend its stages, whose keys say they hold the same, but
    # never its manifest.
    mine = _same_run_revisions(atlas_dir, identity, run_dir)
    if current is not None and other is None and _holds(current, all_keys, generation):
        say(f"up to date: revision {current.name}")
        check(current)
        if not resume and (cleared := _clear_leftovers(atlas_dir, say)):
            report["cleared"] = cleared
        return _published(atlas_dir, current, report, adopted=False)
    # A revision of this run that holds every stage under these keys is what
    # this build would make: published instead (R2: one a kill left between
    # its rename and the repoint). Not told by name: a name's time is to the
    # second, and two revisions of one second sort by their digests.
    # Checked before it is pointed at: a revision whose verification fails
    # is never made current, and what a resume needs is kept until then.
    for d in mine:
        if d == current:
            continue
        if _holds(d, all_keys, generation):
            check(d)
            R.point_current(atlas_dir, d.name)
            say(f"published revision {d.name}, which holds every stage already")
            if not resume and (cleared := _clear_leftovers(atlas_dir, say)):
                report["cleared"] = cleared
            return _published(atlas_dir, d, report, adopted=True)

    # An interrupted build's finished stages are kept for a resume (their
    # stage record is written only once a stage is whole); otherwise cleared.
    # Only builds and work marked this atlas's (``core.revisions``); a
    # ``.work`` not so marked is refused here, before anything is made.
    donors: list[Path] = []
    for stale in R.unfinished_builds(atlas_dir):
        if resume:
            donors.append(stale)
        else:
            shutil.rmtree(stale)
    for name in R.unclaimed(atlas_dir):
        say(f"left in place: {name} (not marked as a build of this atlas)")
    if not resume:
        R.remove_work(atlas_dir)
    R.claim_work(atlas_dir)
    # Where a stage may be linked from, in order: the current revision (this
    # run's, or another's when forced: a key says what a stage holds), this
    # run's other revisions, newest first, then unfinished builds.
    sources: list[tuple[Path, str]] = []
    if current is not None:
        sources.append((current, current.name))
    sources += [(d, d.name) for d in mine if d != current]
    sources += [(d, f"unfinished build {d.name}") for d in donors]

    # Unique among builds and revisions: a resumed build can start within the
    # second the one it resumes did.
    rev = R.fresh_revision(atlas_dir, stage_key(**all_keys))
    building = R.start_build(atlas_dir, rev)
    (building / "stages").mkdir()

    reused: dict[str, str] = {}
    seconds: dict[str, float] = {}

    def stage(name: str, make: Callable[[], dict]) -> dict:
        t = time.perf_counter()
        source = record = None
        for d, label in sources:
            record = _finished(d, name, keys[name])
            if record is not None:
                source = (d, label)
                break
        if source is not None:
            d, label = source
            for rel in STAGE_PATHS[name]:
                R.link_tree(d / rel, building / rel)
            reused[name] = label
            out = {**record.get("result", {}), "reused_from": label}
            say(f"{name}: reused from {label}")
        else:
            say(f"{name}: building")
            out = make()
        seconds[name] = round(time.perf_counter() - t, 2)
        R.write_stage_record(
            building,
            name,
            key=keys[name],
            paths=STAGE_PATHS[name],
            depends=_depends(name, keys),
            inputs=inputs[name],
            seconds=seconds[name],
            reused_from=reused.get(name),
            result={k: v for k, v in out.items() if k != "reused_from"},
        )
        return out

    def make_support() -> dict:
        b = build_support(
            run_dir,
            building / "support",
            work_dir=work / "support",
            threads=threads,
            block_rows=block_rows,
            bucket_bytes=bucket_bytes,
            # Built here: every read unless a sample (or none) was asked for.
            verify=sample if verify not in (None, "all") else None,
            verify_seed=verify_seed,
            # Kept until the revision is published: a later stage's failure
            # must not cost the alignment (resume).
            keep_work=True,
            progress=say,
        )
        return b.report

    report["support"] = stage("support", make_support)
    if "evidence" in keys:
        from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
            build_evidence,
        )

        report["evidence"] = stage(
            "evidence",
            lambda: build_evidence(
                run_dir,
                building,
                work=work / "evidence",
                key=keys["evidence"],
                threads=threads,
                progress=say,
            ),
        )
    report["tables"] = stage(
        "tables",
        lambda: build_tables(
            run_dir,
            building / "support",
            building,
            evidence_dir=building / "evidence" if "evidence" in keys else None,
            round_index=r,
        ),
    )
    if "fasta" in keys:
        report["fasta"] = stage(
            "fasta", lambda: build_fasta(building / "tables", building, threads=threads)
        )
    if "samples" in keys:

        def make_samples() -> dict:
            shutil.copytree(samples, building / "samples")
            out = {"from": str(found) if found is not None else None}
            meta = building / "samples" / "metadata.json"
            if meta.is_file():
                out["metadata"] = json.loads(meta.read_text()).get("source")
            return out

        report["samples"] = stage("samples", make_samples)
    for name, record in sorted(carried.items()):
        for rel in R.record_paths(record):
            R.link_path(current / rel, building / rel)
        R.write_stage_record(
            building,
            name,
            **{
                **{k: v for k, v in record.items() if k != "stage"},
                "reused_from": current.name,
            },
        )
        reused[name] = current.name
        say(f"{name}: carried from {current.name}")

    store = SupportStore.open(building / "support")
    support_rec = (_stage_record(building, "support") or {}).get("result", {})
    verified = {
        k: support_rec.get(k)
        for k in ("verified_reads", "verified_clusters", "sampled")
    }
    if asked and "support" in reused:
        # The store was linked, not built: the check asked for is made on it.
        check(building)
        verified = {**report["verify"], "of": "linked store"}
    if found is not None:
        demux_record = str(found.parent)
    elif "samples" in keys and was is not None:
        demux_record = was.demux_dir
    else:
        demux_record = None
    manifest = AtlasManifest(
        revision=rev,
        run_dir=str(run_dir),
        run_created_at=generation,
        run_identity=identity,
        demux_dir=demux_record,
        round=r,
        n_clusters=int(store.cluster_ids.size),
        n_reads=int(store.n_reads),
        contents=[name for name in STAGE_PATHS if name in keys] + sorted(carried),
        stages=dict(all_keys),
        reused=reused,
        notes=dict(plan.notes),
        rules={
            "p_floor": rules.p_floor,
            "quality_scale": rules.quality_scale,
            "end_tolerance": rules.end_tolerance,
            "source": rules.source,
        },
        error_model={
            **rules.error_model,
            "source": rules.error_model_source,
            "eps_floor": rules.eps_floor,
        },
        orf={
            "min_aa_length": rules.min_aa_length,
            "caller": "best_sense_orf",
            "source": rules.source,
        },
        estep=estep_record(run_dir, r),
        support_format=SUPPORT_FORMAT,
        wire_version=WIRE_VERSION,
        placement=support_rec.get("placement", {}),
        by_role={str(k): v for k, v in (support_rec.get("by_role") or {}).items()},
        verified=verified,
    )
    del store
    write_manifest(building, manifest)
    target = R.publish(atlas_dir, building, rev)
    R.remove_work(atlas_dir)
    for donor in donors:
        shutil.rmtree(donor, ignore_errors=True)
    say(f"published revision {rev}")
    report["seconds"] = {**seconds, "total": round(time.perf_counter() - t_all, 2)}
    return AtlasBuild(
        atlas_dir=atlas_dir,
        revision=rev,
        revision_dir=target,
        built=True,
        manifest=manifest,
        report=report,
    )


__all__ = [
    "FASTA_VERSION",
    "SEQUENCES_VERSION",
    "STAGE_DEPENDS",
    "STAGE_PATHS",
    "TABLES_VERSION",
    "AtlasBuild",
    "StagePlan",
    "build_atlas",
    "build_fasta",
    "build_tables",
    "carried_stages",
    "different_run",
    "estep_record",
    "fasta_inputs",
    "find_samples",
    "stage_samples",
    "plan_stages",
    "run_identity",
]
