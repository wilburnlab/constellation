"""Make a finished EM run into an atlas (docs/plans/transcriptome-atlas.md,
PR1 P5): a self-contained, read-optimised revision that needs neither the
run's rounds nor its corpus to be read.

A revision holds::

    manifest.json        AtlasManifest (kind transcriptome_atlas)
    stages/<stage>.json  each stage's key, inputs, time, and where it was reused from
    support/             every member aligned afresh (em.atlas_build, atlas.store)
    tables/              index.parquet, sequences.parquet, feature_quant.parquet,
                         cluster_edges.parquet
    fasta/               cluster.fa.gz and proteins.fa.gz, bgzip with .fai / .gzi
    samples/             the demultiplexing's samples, when they can be found

Each stage is keyed by everything it depends on (C4). A stage whose key is
the current revision's is hard-linked from it, never rebuilt; anything else
is built in ``.building-<rev>/`` and the revision published by repointing
``CURRENT`` (``atlas.revisions``).
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core.stages import file_sha256, stage_key
from constellation.sequencing.transcriptome.atlas import revisions as R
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
#: never reused for one after.
TABLES_VERSION = 1
FASTA_VERSION = 1
SAMPLES_VERSION = 1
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
    run_dir: Path, store_dir: Path, out: Path, evidence_dir: Path | None = None
) -> dict:
    """``tables/``: the index (one narrow row per cluster, with what the
    store found of its reads), the sequences, and the run's quantities and
    cluster edges as they are."""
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
    copied = []
    for name in ("feature_quant.parquet", "cluster_edges.parquet"):
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, tables / name)
            copied.append(name)
    return {"n_clusters": index.num_rows, "copied": copied}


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
    same bytes), else through pysam's single-threaded writer."""

    def __init__(self, path: Path, threads: int) -> None:
        import subprocess

        from constellation.thirdparty.compress import resolve_bgzip

        self.path = path
        self._fh = None
        self._proc = None
        self._pysam = None
        bgzip = resolve_bgzip()
        if bgzip is not None:
            self._fh = open(path, "wb")
            self._proc = subprocess.Popen(
                [str(bgzip), "-@", str(max(1, int(threads))), "-c"],
                stdin=subprocess.PIPE,
                stdout=self._fh,
            )
        else:
            from pysam.libcbgzf import BGZFile

            self._pysam = BGZFile(str(path), "wb")

    def write(self, data: bytes) -> None:
        if self._proc is not None:
            self._proc.stdin.write(data)
        else:
            self._pysam.write(data)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            code = self._proc.wait()
            self._fh.close()
            if code != 0:
                raise AtlasBuildError(f"bgzip exited {code} writing {self.path}")
        else:
            self._pysam.close()


def build_fasta(tables_dir: Path, out: Path, *, threads: int = 1) -> dict:
    """``fasta/cluster.fa.gz`` and ``proteins.fa.gz``: bgzip, with the
    ``.fai`` and ``.gzi`` a reader needs to fetch one record."""
    import pysam

    fasta = out / "fasta"
    fasta.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(Path(tables_dir) / "sequences.parquet")
    counts = {"cluster.fa.gz": 0, "proteins.fa.gz": 0}
    nt = _BgzipSink(fasta / "cluster.fa.gz", threads)
    aa = _BgzipSink(fasta / "proteins.fa.gz", threads)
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
    finally:
        nt.close()
        aa.close()
    for name, n in counts.items():
        if n:
            pysam.faidx(str(fasta / name))
        else:
            (fasta / name).unlink()
    return counts


# ── samples ───────────────────────────────────────────────────────────


def find_samples(run_dir: Path, demux_dir: Path | None) -> Path | None:
    """The demultiplexing's ``samples/`` bundle: from ``demux_dir``, else
    the one the run's manifest names, when it is there."""
    candidates = []
    if demux_dir is not None:
        candidates.append(Path(demux_dir))
    manifest = Path(run_dir) / "manifest.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text()).get("demux_dir")
        if recorded:
            candidates.append(Path(recorded))
    for d in candidates:
        if (d / "samples" / "samples.parquet").exists():
            return d / "samples"
    return None


def samples_inputs(samples: Path | None) -> dict:
    files = {}
    if samples is not None:
        for p in sorted(samples.rglob("*")):
            if p.is_file():
                files[str(p.relative_to(samples))] = file_sha256(p)
    return {"files": files, "version": SAMPLES_VERSION}


# ── which run ─────────────────────────────────────────────────────────

#: The records written once, when a run began, that neither a resume nor a
#: re-finalization rewrites.
_RUN_ORIGIN = {
    "seed": ("seed", "params.json"),
    "round1": ("rounds", "r01", "params.json"),
}


def run_identity(run_dir: Path) -> dict:
    """What tells one EM run from another wherever it is: its corpus digest
    and the sha256 of each record written when it began (the seed's stamp,
    round 1's parameters). A value the run lacks is None."""
    run_dir = Path(run_dir)
    out: dict = {}
    for key, parts in _RUN_ORIGIN.items():
        path = run_dir.joinpath(*parts)
        out[key] = file_sha256(path) if path.is_file() else None
    corpus = None
    for path, field_name in (
        (run_dir.joinpath(*_RUN_ORIGIN["round1"]), "corpus_digest"),
        (run_dir / "corpus" / "digest.json", "corpus_digest"),
    ):
        try:
            corpus = json.loads(path.read_text()).get(field_name)
        except (OSError, ValueError, AttributeError):
            continue
        if corpus:
            break
    out["corpus"] = corpus or None
    return out


def different_run(
    identity_a: dict, run_dir_a: str | Path, identity_b: dict, run_dir_b: str | Path
) -> str | None:
    """Why two atlas revisions (or a revision and a run) are of different
    runs, or None when they are of the same one. Told by identity where both
    record a run's origin; otherwise (a revision from before identities were
    recorded) by the run's path, so a moved run is then another run: the
    safe direction for a check that only refuses and spares."""
    identity_a, identity_b = identity_a or {}, identity_b or {}
    shared = [
        k for k in ("corpus", *_RUN_ORIGIN) if identity_a.get(k) and identity_b.get(k)
    ]
    differ = [k for k in shared if identity_a[k] != identity_b[k]]
    if differ:
        return f"its {', '.join(differ)} differ"
    if any(k in _RUN_ORIGIN for k in shared):
        return None
    if Path(run_dir_a) != Path(run_dir_b):
        return f"it was made from {run_dir_a}, not {run_dir_b}"
    return None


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
    path = directory / "stages" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def build_atlas(
    run_dir: Path,
    atlas_dir: Path | None = None,
    *,
    demux_dir: Path | None = None,
    threads: int = 1,
    resume: bool = False,
    fasta: bool = True,
    evidence: bool = True,
    verify: int | str | None = None,
    force: bool = False,
    prune: bool = False,
    block_rows: int = BLOCK_ROWS,
    bucket_bytes: int = BUCKET_BYTES,
    progress: Callable[[str], None] | None = None,
) -> AtlasBuild:
    """Make (or bring up to date) the atlas of the EM run at ``run_dir`` in
    ``atlas_dir`` (``<run>/atlas`` by default).

    Every stage is keyed (C4); a stage whose key the current revision holds
    is linked from it. When every stage is, nothing is built. ``resume``
    keeps an interrupted build's work: its stamped blocks, and every stage
    it finished under the same key (linked from it); without it both are
    cleared. The work is kept until the revision is published.

    ``verify``: reads rebuilt from the finished store and compared with the
    corpus. ``None`` (the default) checks every read when the support is
    built here, and nothing more when it is not; ``"all"`` or a number of
    random clusters is a request, honoured whether or not anything is built
    (an up-to-date atlas, or a store linked from an earlier revision, is
    checked from its own tables); ``0`` checks none beyond the per-read check
    made while aligning. ``evidence``: replay the last round's evidence
    templates and put their evidence on the clusters (C6).

    ``atlas_dir`` must be new, empty or an atlas, and an atlas made from
    another run is refused unless ``force`` (its revisions are then kept,
    and never pruned with this run's). ``prune``: afterwards, under the same
    lock, remove this run's revisions that the current one supersedes
    (:func:`~constellation.sequencing.transcriptome.atlas.revisions.prune`;
    what was removed and spared is in ``report["pruned"]``).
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
        R.check_atlas_dir(atlas_dir)
    except R.RevisionError as exc:
        raise AtlasBuildError(str(exc)) from None
    atlas_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(atlas_dir / R.LOCK, wait=False):
        try:
            build = _build_locked(
                run_dir,
                atlas_dir,
                demux_dir=demux_dir,
                threads=threads,
                resume=resume,
                fasta=fasta,
                evidence=evidence,
                verify=verify,
                force=force,
                block_rows=block_rows,
                bucket_bytes=bucket_bytes,
                say=say,
            )
            if prune:
                pruned = R.prune(atlas_dir, removable=_other_run, holding_lock=True)
                build.report["pruned"] = {
                    "kept": pruned.kept,
                    "removed": pruned.removed,
                    "spared": pruned.spared,
                }
                for rev in pruned.removed:
                    say(f"pruned revision {rev}")
        except R.RevisionError as exc:
            raise AtlasBuildError(str(exc)) from None
        return build


def _build_locked(
    run_dir,
    atlas_dir,
    *,
    demux_dir,
    threads,
    resume,
    fasta,
    evidence,
    verify,
    force,
    block_rows,
    bucket_bytes,
    say,
):
    t_all = time.perf_counter()
    # Before any work: a CURRENT this build could not repoint (a copied
    # atlas's) fails now, not after the alignment.
    R.check_pointers(atlas_dir)
    identity = run_identity(run_dir)
    r = last_round(run_dir)
    rules = run_rules(run_dir, r)
    samples = find_samples(run_dir, demux_dir)

    inputs = {"support": support_inputs(run_dir, r, rules)}
    keys = {"support": stage_key(**inputs["support"])}
    if evidence:
        from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
            evidence_inputs,
        )

        inputs["evidence"] = {"support": keys["support"], **evidence_inputs(run_dir, r)}
        keys["evidence"] = stage_key(**inputs["evidence"])
    inputs["tables"] = tables_inputs(run_dir, keys["support"], keys.get("evidence"))
    keys["tables"] = stage_key(**inputs["tables"])
    if fasta:
        inputs["fasta"] = {"tables": keys["tables"], "version": FASTA_VERSION}
        keys["fasta"] = stage_key(**inputs["fasta"])
    if samples is not None:
        inputs["samples"] = samples_inputs(samples)
        keys["samples"] = stage_key(**inputs["samples"])

    current = R.resolve_current(atlas_dir)
    other = None
    if current is not None:
        from constellation.core.manifests import ManifestError, read_manifest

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
    held = {}
    if current is not None:
        for name in STAGE_PATHS:
            rec = _stage_record(current, name)
            if rec is not None:
                held[name] = rec.get("key")
    # A request to verify (anything but the default and 0) is honoured
    # whether or not the support is built here.
    asked = verify is not None and verify != 0
    sample = None if verify in (None, "all") else int(verify)
    work = atlas_dir / R.WORK
    # Up to date only for this run's own revision: another run's (built over
    # with force) can lend its stages, whose keys say they hold the same, but
    # never its manifest.
    if current is not None and held == keys and other is None:
        from constellation.core.manifests import read_manifest

        say(f"up to date: revision {current.name}")
        report: dict = {}
        if asked:
            say("verification: rebuilding reads from the current revision")
            report["verify"] = verify_revision(
                current, run_dir, work=work / "verify", sample=sample, threads=threads
            )
            shutil.rmtree(work / "verify", ignore_errors=True)
        return AtlasBuild(
            atlas_dir=atlas_dir,
            revision=current.name,
            revision_dir=current,
            built=False,
            manifest=read_manifest(current, AtlasManifest),
            report=report,
        )

    # An interrupted build's finished stages are kept for a resume (their
    # stage record is written only once a stage is whole); otherwise cleared.
    donors: list[Path] = []
    for stale in R.unfinished_builds(atlas_dir):
        if resume:
            donors.append(stale)
        else:
            shutil.rmtree(stale, ignore_errors=True)
    if not resume and work.exists():
        shutil.rmtree(work)
    # Unique among builds and revisions: a resumed build can start within the
    # second the one it resumes did.
    base_rev = rev = R.new_revision(stage_key(**keys))
    n = 1
    while (
        R.building_dir(atlas_dir, rev).exists()
        or R.revision_dir(atlas_dir, rev).exists()
    ):
        n += 1
        rev = f"{base_rev}-{n}"
    building = R.building_dir(atlas_dir, rev)
    building.mkdir(parents=True)
    (building / "stages").mkdir()

    reused: dict[str, str] = {}
    seconds: dict[str, float] = {}
    report: dict = {}

    def finished_in(directory: Path, name: str) -> dict | None:
        rec = _stage_record(directory, name)
        if rec is None or rec.get("key") != keys[name]:
            return None
        if not all((directory / rel).exists() for rel in STAGE_PATHS[name]):
            return None
        return rec

    def stage(name: str, make: Callable[[], dict]) -> dict:
        t = time.perf_counter()
        source = None
        if current is not None and held.get(name) == keys[name]:
            source, label = current, current.name
        else:
            for donor in donors:
                if finished_in(donor, name) is not None:
                    source, label = donor, f"unfinished build {donor.name}"
                    break
        if source is not None:
            for rel in STAGE_PATHS[name]:
                R.link_tree(source / rel, building / rel)
            reused[name] = label
            rec = _stage_record(source, name) or {}
            out = {**rec.get("result", {}), "reused_from": label}
            say(f"{name}: reused from {label}")
        else:
            say(f"{name}: building")
            out = make()
        seconds[name] = round(time.perf_counter() - t, 2)
        record = {
            "stage": name,
            "key": keys[name],
            "inputs": inputs[name],
            "seconds": seconds[name],
            "reused_from": reused.get(name),
            "result": {k: v for k, v in out.items() if k != "reused_from"},
        }
        (building / "stages" / f"{name}.json").write_text(
            json.dumps(record, indent=1, default=str)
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
            # Kept until the revision is published: a later stage's failure
            # must not cost the alignment (resume).
            keep_work=True,
            progress=say,
        )
        return b.report

    report["support"] = stage("support", make_support)
    if evidence:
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
            evidence_dir=building / "evidence" if evidence else None,
        ),
    )
    if fasta:
        report["fasta"] = stage(
            "fasta", lambda: build_fasta(building / "tables", building, threads=threads)
        )
    if samples is not None:

        def make_samples() -> dict:
            shutil.copytree(samples, building / "samples")
            return {"from": str(samples)}

        report["samples"] = stage("samples", make_samples)

    store = SupportStore.open(building / "support")
    support_rec = json.loads((building / "stages" / "support.json").read_text())[
        "result"
    ]
    verified = {
        k: support_rec.get(k)
        for k in ("verified_reads", "verified_clusters", "sampled")
    }
    if asked and "support" in reused:
        # The store was linked, not built: the check asked for is made on it.
        say("verification: rebuilding reads from the linked store")
        report["verify"] = verify_revision(
            building, run_dir, work=work / "verify", sample=sample, threads=threads
        )
        verified = {**report["verify"], "of": "linked store"}
    run_manifest = run_dir / "manifest.json"
    run_record = json.loads(run_manifest.read_text()) if run_manifest.exists() else {}
    manifest = AtlasManifest(
        revision=rev,
        run_dir=str(run_dir),
        run_created_at=run_record.get("created_at") or run_record.get("finished_at"),
        run_identity=identity,
        demux_dir=str(samples.parent) if samples is not None else None,
        round=r,
        n_clusters=int(store.cluster_ids.size),
        n_reads=int(store.n_reads),
        contents=[name for name in STAGE_PATHS if name in keys],
        stages=dict(keys),
        reused=reused,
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
        support_format=SUPPORT_FORMAT,
        wire_version=WIRE_VERSION,
        placement=support_rec.get("placement", {}),
        by_role={str(k): v for k, v in (support_rec.get("by_role") or {}).items()},
        verified=verified,
    )
    from constellation.core.manifests import write_manifest

    write_manifest(building, manifest)
    target = R.publish(atlas_dir, building, rev)
    shutil.rmtree(work, ignore_errors=True)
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
    "STAGE_PATHS",
    "TABLES_VERSION",
    "AtlasBuild",
    "build_atlas",
    "build_fasta",
    "build_tables",
    "different_run",
    "find_samples",
    "run_identity",
]
