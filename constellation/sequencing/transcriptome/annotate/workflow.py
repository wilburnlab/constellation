"""``transcriptome annotate``: annotate one atlas and export the result.

The clusters in scope (at least ``min_reads`` reads) are annotated:

- their distinct proteins, by each sequence-keyed annotator, into the shared
  cache (``annotation.run.annotate``; what the cache already holds is not
  computed again, whichever atlas it came from);
- the clusters themselves, by each cluster-keyed annotator.

Then the layers and the feature table are made and published as a new
revision of the atlas (:mod:`.export`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

#: Annotators ``transcriptome annotate`` knows, sequence-keyed then cluster-keyed.
SEQUENCE_KEYED = ("homology", "disorder")
CLUSTER_KEYED = ("orf_features", "read_vote")
ANNOTATORS = SEQUENCE_KEYED + CLUSTER_KEYED
DEFAULT_ANNOTATORS = ("orf_features", "homology", "disorder", "read_vote")


class AnnotateError(ValueError):
    """What was asked cannot be done (an input missing or mismatched)."""


@dataclass
class AnnotateResult:
    revision: str
    directory: Path
    record: dict
    timings: dict = field(default_factory=dict)


@dataclass
class Reference:
    """What an annotation needs of a reference install: its proteome and
    its gene features (either may be absent)."""

    label: str
    directory: Path
    protein_fasta: Path | None
    features: Path | None


def reference_from_dir(directory: Path | str, label: str | None = None) -> Reference:
    """A reference install's directory. Its label, unless given, is the
    handle its ``meta.toml`` records (a copy of an install is still that
    install), else the directory's name. The label names the proteome in
    hit rows and enters the homology annotator's cache identity, so the same
    install must get the same label whichever way it was named."""
    d = Path(directory).expanduser()
    if not d.is_dir():
        raise AnnotateError(f"{d}: no such reference directory")
    if label is None:
        from constellation.sequencing.reference.handle import read_meta_toml

        try:
            meta = read_meta_toml(d)
        except (ValueError, OSError):
            meta = None
        handle = (meta or {}).get("handle")
        label = handle if isinstance(handle, str) and handle else None
    faa = d / "protein.faa"
    feats = d / "annotation" / "features.parquet"
    return Reference(
        label or d.name,
        d,
        faa if faa.is_file() else None,
        feats if feats.is_file() else None,
    )


def reference_from_handle(handle: str) -> Reference:
    from constellation.sequencing.reference.handle import resolve

    try:
        return reference_from_dir(resolve(handle), label=handle)
    except KeyError as exc:  # ReferenceNotInstalledError
        raise AnnotateError(str(exc.args[0] if exc.args else exc)) from None


def align_reference_handle(align_dir: Path) -> str | None:
    m = Path(align_dir) / "manifest.json"
    if not m.is_file():
        return None
    return json.loads(m.read_text()).get("reference_handle")


def scope_of(atlas, min_reads: int) -> np.ndarray:
    idx = atlas.index
    keep = pc.greater_equal(idx.column("n_reads"), min_reads)
    return idx.column("cluster_id").filter(keep).to_numpy()


def proteins_in_scope(atlas, cluster_ids: np.ndarray) -> list[str]:
    """The proteins of ``cluster_ids`` (those that have one), as stored."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pq.read_table(
        Path(atlas.path) / "tables" / "sequences.parquet",
        columns=["cluster_id", "protein"],
        filters=pc.field("cluster_id").isin(pa.array(cluster_ids, pa.int64())),
    )
    prot = t.column("protein")
    prot = prot.filter(pc.and_(pc.is_valid(prot), pc.greater(pc.utf8_length(prot), 0)))
    return prot.to_pylist()


def annotate_atlas(
    atlas_path: Path | str,
    *,
    annotators: Sequence[str] = DEFAULT_ANNOTATORS,
    align_dir: Path | str | None = None,
    reference: Reference | None = None,
    databases: Sequence[str] = ("swissprot",),
    min_reads: int = 2,
    threads: int = 4,
    cache_root: Path | str | None = None,
    min_found_fraction: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> AnnotateResult:
    from constellation.annotation.run import annotate
    from constellation.annotation.store import Store, default_cache_root
    from constellation.sequencing.transcriptome.annotate.export import export_annotation
    from constellation.sequencing.transcriptome.annotate.features import (
        CacheSet,
        build_feature_table,
    )
    from constellation.sequencing.transcriptome.annotate.layers import (
        relation_layers,
        same_gene_layer,
        shared_reads_layer,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    say = progress or (lambda _m: None)
    unknown = sorted(set(annotators) - set(ANNOTATORS))
    if unknown:
        raise AnnotateError(
            f"unknown annotator(s) {unknown}; known: {list(ANNOTATORS)}"
        )
    if len(set(annotators)) != len(annotators):
        raise AnnotateError(f"an annotator is named twice: {list(annotators)}")
    if "read_vote" in annotators and align_dir is None:
        raise AnnotateError(
            "read_vote needs --align-dir (a genome-guided align of the same reads)"
        )
    if min_reads < 1:
        raise AnnotateError("--min-reads must be at least 1")

    atlas = open_atlas(atlas_path)
    if atlas.atlas_dir is None:
        raise AnnotateError(
            f"{atlas_path}: give the atlas directory, not one of its revisions"
        )
    timings: dict[str, float] = {}
    scope = scope_of(atlas, min_reads)
    say(
        f"atlas {atlas.revision}: {scope.size:,} of {atlas.index.num_rows:,} clusters have ≥ {min_reads} reads"
    )
    root = Path(cache_root) if cache_root is not None else default_cache_root()

    # Sequence-keyed: into the shared cache.
    seq_annotators = []
    licences: dict[str, str] = {}
    if "homology" in annotators:
        from constellation.annotation.databases import open_database
        from constellation.annotation.homology import (
            Homology,
            database_target,
            proteome_target,
        )

        targets = []
        for name in databases:
            db = open_database(name)
            targets.append(database_target(db))
            licences[f"homology.{targets[-1].name}"] = str(
                db.meta.get("licence", "see source")
            )
        if reference is not None and reference.protein_fasta is not None:
            targets.append(proteome_target(reference.protein_fasta, reference.label))
            licences[f"homology.{targets[-1].name}"] = (
                f"the reference's ({reference.label})"
            )
        seq_annotators.append(Homology(targets=targets, threads=threads))
    if "disorder" in annotators:
        from constellation.annotation.disorder import Disorder

        seq_annotators.append(Disorder())
        licences["disorder.summary"] = licences["disorder.regions"] = (
            "metapredict (MIT)"
        )

    seq_report = {}
    if seq_annotators:
        t0 = time.monotonic()
        proteins = proteins_in_scope(atlas, scope)
        say(f"{len(proteins):,} proteins in scope")
        rep = annotate(proteins, seq_annotators, cache_root=root, progress=say)
        timings["sequence_keyed"] = time.monotonic() - t0
        seq_report = {
            a.name: {
                "identity_key": a.identity_key,
                "proteins": a.proteins,
                "already_done": a.already_done,
                "attempted": a.attempted,
                "failed_batches": a.failed_batches,
                "states": a.states,
                "seconds": round(a.seconds, 1),
            }
            for a in rep.annotators
        }
        for a in rep.annotators:
            timings[a.name] = a.seconds

    # Cluster-keyed.
    cluster_sets = []
    vote = None
    if "orf_features" in annotators:
        from constellation.sequencing.transcriptome.annotate.orf_features import (
            orf_features,
        )

        t0 = time.monotonic()
        cluster_sets.append(orf_features(atlas, scope))
        timings["orf_features"] = time.monotonic() - t0
        say(f"orf_features: {cluster_sets[-1].state_counts()}")
    if "read_vote" in annotators:
        from constellation.sequencing.transcriptome.annotate.read_vote import (
            DEFAULT_MIN_FOUND_FRACTION,
            read_vote,
        )

        t0 = time.monotonic()
        vote = read_vote(
            atlas,
            align_dir,
            cluster_ids=scope,
            features=reference.features if reference is not None else None,
            min_found_fraction=(
                DEFAULT_MIN_FOUND_FRACTION
                if min_found_fraction is None
                else min_found_fraction
            ),
        )
        cluster_sets.append(vote)
        timings["read_vote"] = time.monotonic() - t0
        frac = vote.report["found_fraction"]
        found = "an unknown share" if frac is None else f"{frac:.1%}"
        say(f"read_vote: {found} of members found; {vote.state_counts()}")

    # Layers.
    t0 = time.monotonic()
    layers = relation_layers(atlas)
    if vote is not None:
        layers.append(same_gene_layer(vote, atlas.index))
    layers.append(shared_reads_layer(atlas, scope))
    timings["layers"] = time.monotonic() - t0
    for layer in layers:
        say(f"layer {layer.descriptor.name}: {layer.table.num_rows:,} edges")

    # The feature table, and the export.
    t0 = time.monotonic()
    cache_sets = [
        CacheSet.of(
            Store(root, a.identity()),
            fs,
            fs.description or a.name,
            licences.get(fs.name, "see source"),
        )
        for a in seq_annotators
        for fs in a.capabilities.feature_sets
    ]
    features = build_feature_table(
        atlas,
        min_reads=min_reads,
        cluster_sets=cluster_sets,
        cache_sets=cache_sets,
        licences=licences,
    )
    timings["feature_table"] = time.monotonic() - t0
    record = {
        "atlas_revision": atlas.revision,
        "annotators": list(annotators),
        "min_reads": min_reads,
        "cache_root": str(root),
        "reference": (
            {"label": reference.label, "directory": str(reference.directory)}
            if reference
            else None
        ),
        "align_dir": str(align_dir) if align_dir else None,
        "identities": {
            **{a.name: a.identity() for a in seq_annotators},
            **{cf.feature_set: cf.identity for cf in cluster_sets},
        },
        "sequence_keyed": seq_report,
        "cluster_keyed": {cf.feature_set: cf.report for cf in cluster_sets},
        "feature_table": features.report,
        "timings": {k: round(v, 1) for k, v in timings.items()},
    }
    t0 = time.monotonic()
    derived = export_annotation(atlas, features, layers, record)
    timings["export"] = time.monotonic() - t0
    say(f"published revision {derived.revision}")
    return AnnotateResult(derived.revision, derived.directory, record, timings)


__all__ = [
    "ANNOTATORS",
    "AnnotateError",
    "AnnotateResult",
    "CLUSTER_KEYED",
    "DEFAULT_ANNOTATORS",
    "Reference",
    "SEQUENCE_KEYED",
    "align_reference_handle",
    "annotate_atlas",
    "proteins_in_scope",
    "reference_from_dir",
    "reference_from_handle",
    "scope_of",
]
