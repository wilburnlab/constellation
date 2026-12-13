"""``transcriptome annotate``: annotate one atlas and export the result.

The clusters in scope (at least ``min_reads`` reads) are annotated:

- their distinct proteins, by each sequence-keyed annotator, into the shared
  cache (``annotation.run.annotate``; what the cache already holds is not
  computed again, whichever atlas it came from);
- the clusters themselves, by each cluster-keyed annotator.

Each sequence-keyed feature set has exactly one provider, resolved before
anything is built or written (:func:`resolve_providers`, PR3a §2.1): a run
of its annotator, or a store named in ``use`` (``--use NAME=IDENTITY_KEY``),
published as its ``identity.json`` declares it (``annotation.registry``),
whether or not its tool is here. ``homology`` is shorthand for its targets
(``homology.<db>`` per ``databases``, and ``homology.proteome`` given a
reference). A proteome store is published under a reference's handle only
when the reference's FASTA is the store's (by SHA-256); otherwise a given
reference is refused, and with none the label the store recorded is used.

Then the layers and the feature table are made and published as a new
revision of the atlas (:mod:`.export`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc

#: Annotators ``transcriptome annotate`` knows, sequence-keyed then
#: cluster-keyed. ``homology`` is the shorthand for its targets (and the
#: name of stores made before the split by target).
HOMOLOGY_TARGETS = ("homology.swissprot", "homology.proteome")
SEQUENCE_KEYED = ("homology", *HOMOLOGY_TARGETS, "disorder", "pfam", "eggnog")
CLUSTER_KEYED = ("orf_features", "read_vote")
ANNOTATORS = SEQUENCE_KEYED + CLUSTER_KEYED
DEFAULT_ANNOTATORS = ("orf_features", "homology", "disorder", "read_vote")


class AnnotateError(ValueError):
    """What was asked cannot be done (an input missing or mismatched)."""


@dataclass
class Providers:
    """Who provides each sequence-keyed feature set."""

    #: Annotators to run, by registered name.
    run: list[str]
    #: Feature set → ``run:<name>`` or ``use:<name>``.
    by_set: dict[str, str]
    notes: list[str] = field(default_factory=list)


def resolve_providers(
    asked: Sequence[str],
    *,
    explicit: bool,
    use_sets: Mapping[str, Sequence[str]],
    databases: Sequence[str],
    has_reference: bool,
) -> Providers:
    """One provider per feature set (PR3a §2.1). ``asked`` are the
    sequence-keyed names asked for (explicitly, or as the defaults);
    ``use_sets`` the feature sets each ``--use`` store declares."""
    from constellation.annotation.registry import provided_feature_sets

    notes: list[str] = []
    # 1. Expansion: name → explicit?
    cands: dict[str, bool] = {}

    def want(name: str, is_explicit: bool) -> None:
        cands[name] = cands.get(name, False) or is_explicit

    for name in asked:
        if name == "homology":
            for db in databases:
                t = f"homology.{db}"
                if t not in HOMOLOGY_TARGETS:
                    raise AnnotateError(
                        f"--databases {db}: not a homology target ({', '.join(HOMOLOGY_TARGETS)})"
                    )
                want(t, False)
            if has_reference:
                want("homology.proteome", False)
            else:
                notes.append("homology.proteome omitted: no reference given")
        else:
            want(name, explicit)
    if cands.get("homology.proteome") and not has_reference:
        raise AnnotateError("homology.proteome needs --reference or --reference-dir")

    # 2. The stores' sets, one store per set.
    by_set: dict[str, str] = {}
    for name, sets in use_sets.items():
        for fs in sets:
            if fs in by_set:
                raise AnnotateError(
                    f"feature set {fs} is provided twice: by {by_set[fs]} and use:{name}"
                )
            by_set[fs] = f"use:{name}"

    # 3. Runs: explicit beats implicit; one explicit provider per set.
    run = []
    for name, is_explicit in cands.items():
        sets = set(provided_feature_sets(name))
        taken = sorted(fs for fs in sets if fs in by_set)
        if taken:
            if is_explicit:
                raise AnnotateError(
                    f"feature set(s) {taken} provided twice: by run:{name} and {by_set[taken[0]]}"
                )
            if set(taken) != sets:
                raise AnnotateError(
                    f"{name}'s sets are partly provided by a store ({taken}); name a store with all of them, or none"
                )
            notes.append(f"{name} not run: {', '.join(taken)} from {by_set[taken[0]]}")
            continue
        for fs in sets:
            by_set[fs] = f"run:{name}"
        run.append(name)
    return Providers(run, by_set, notes)


def proteome_label(store, reference: Reference | None) -> tuple[str, str]:
    """``(label, licence)`` a proteome store is published under: the
    reference's handle when its FASTA is the store's, else the label the
    store recorded. A reference whose FASTA is not the store's is refused."""
    from constellation.annotation.databases import cached_sha256

    ident = store.identity
    if ident.get("adapter_version") == 1:
        entry = next(t for t in ident["targets"] if "proteome" in t)
        sha, recorded = entry.get("sha256"), str(entry["proteome"])
    else:
        sha = ident["target"]["proteome_sha256"]
        recorded = store.provenance.get("label")
    prov = store.provenance
    if reference is not None and reference.protein_fasta is not None:
        have = cached_sha256(reference.protein_fasta)
        if have != sha:
            raise AnnotateError(
                f"reference {reference.label}: its proteome (sha256 {have[:16]}…) is not the "
                f"one store {store.key} was made from (sha256 {str(sha)[:16]}…)"
            )
        label = reference.label
    else:
        label = (
            f"{recorded} (as recorded when the store was made)"
            if recorded
            else f"a proteome (sha256 {str(sha)[:16]}…)"
        )
    licence = prov.get("licence") or f"the proteome's source ({label})"
    return label, licence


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
        label = _install_handle(d)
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


def _install_handle(directory: Path) -> str | None:
    from constellation.sequencing.reference.handle import read_meta_toml

    try:
        meta = read_meta_toml(directory)
    except (ValueError, OSError):
        return None
    handle = (meta or {}).get("handle")
    return handle if isinstance(handle, str) and handle else None


def check_vote_reference(reference: Reference, align_dir: Path | str) -> None:
    """Refuse to name the genes of ``align_dir`` from ``reference``'s
    features unless it is the reference the align counted against.

    Gene ids are local to a reference (``gene_assignments`` holds feature
    ids), so the features of another install attach its names and biotypes
    to unrelated genes, and the ``same_gene`` layer with them, with nothing
    failing (review of PR #123, again in PR3.0's). The same install is the
    same directory or the same recorded handle (a copy of an install keeps
    its ``meta.toml``); an align that records neither cannot be checked and
    is refused too.
    """
    m = Path(align_dir) / "manifest.json"
    manifest = json.loads(m.read_text()) if m.is_file() else {}
    a_handle = manifest.get("reference_handle") or None
    a_path = manifest.get("reference_path") or None
    if a_handle is None and a_path is None:
        raise AnnotateError(
            f"read_vote: {align_dir} does not record the reference it was "
            f"aligned against, so its genes cannot be named from "
            f"{reference.label}'s features; leave out --reference / "
            "--reference-dir, or read_vote"
        )
    if a_path is not None:
        try:
            if Path(a_path).resolve() == Path(reference.directory).resolve():
                return
        except OSError:
            pass
    mine = {reference.label, _install_handle(Path(reference.directory))} - {None}
    if a_handle is not None and a_handle in mine:
        return
    raise AnnotateError(
        f"read_vote: {align_dir} was aligned against "
        f"{a_handle or a_path}, not {reference.label}; its gene ids would be "
        "named from another reference's features. Give that reference "
        f"({'--reference ' + a_handle if a_handle else '--reference-dir ' + str(a_path)}), "
        "or leave read_vote out"
    )


#: Layers built only when asked (``--layer``), never by default.
OPTIONAL_LAYERS = ("protein_homology",)


@dataclass
class ProteinHomologyPlan:
    params: Any
    proteins: Any
    entry: Any
    note: str


def plan_protein_homology(atlas, scope: np.ndarray, root: Path, params=None):
    """How ``protein_homology`` will be built: from its cache entry for
    exactly these proteins and parameters, else by mmseqs; neither is an
    ``AnnotateError`` (raised before any work)."""
    from constellation.annotation.run import distinct_proteins
    from constellation.sequencing.transcriptome.annotate.protein_homology import (
        LayerUnavailable,
        SearchParams,
        find_entry,
        mmseqs_for_layer,
        proteins_digest,
    )

    params = params or SearchParams()
    proteins = distinct_proteins(proteins_in_scope(atlas, scope))
    digest = proteins_digest(proteins)
    mmseqs = mmseqs_for_layer()
    try:
        entry = find_entry(root, digest, params, mmseqs)
    except LayerUnavailable as exc:
        raise AnnotateError(str(exc)) from None
    if entry is not None:
        note = f"protein_homology: from cache entry {entry.key[:16]}"
    elif proteins.num_rows < 2:
        note = (
            f"protein_homology: {proteins.num_rows} protein(s) in scope, no pair "
            "to search"
        )
    elif mmseqs is None:
        raise AnnotateError(
            f"--layer protein_homology: no cache entry for this scope's "
            f"{proteins.num_rows:,} proteins (digest {digest}) under {root}, and "
            "mmseqs cannot run here; install it (scripts/install-mmseqs2.sh) or "
            "copy the entry in"
        )
    else:
        note = (
            f"protein_homology: will search {proteins.num_rows:,} proteins with "
            f"mmseqs {mmseqs.get('version')}"
        )
    return ProteinHomologyPlan(params, proteins, entry, note)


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
    annotators: Sequence[str] | None = None,
    align_dir: Path | str | None = None,
    reference: Reference | None = None,
    databases: Sequence[str] = ("swissprot",),
    min_reads: int = 2,
    threads: int = 4,
    cache_root: Path | str | None = None,
    min_found_fraction: float | None = None,
    use: Mapping[str, str] | None = None,
    optional_layers: Sequence[str] = (),
    progress: Callable[[str], None] | None = None,
) -> AnnotateResult:
    from constellation.annotation.registry import (
        UnknownIdentity,
        declared_feature_sets,
        declared_licences,
    )
    from constellation.annotation.run import annotate, distinct_proteins, state_counts
    from constellation.annotation.store import CacheError, Store, default_cache_root
    from constellation.sequencing.transcriptome.annotate.export import export_annotation
    from constellation.sequencing.transcriptome.annotate.features import (
        CacheSet,
        build_feature_table,
    )
    from constellation.sequencing.transcriptome.annotate.layers import (
        protein_homology_layer,
        relation_layers,
        same_gene_layer,
        same_protein_layer,
        shared_reads_layer,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    say = progress or (lambda _m: None)
    use = dict(use or {})
    explicit = annotators is not None
    annotators = list(
        dict.fromkeys(DEFAULT_ANNOTATORS if annotators is None else annotators)
    )
    not_seq = sorted(set(use) - set(SEQUENCE_KEYED))
    if not_seq:
        raise AnnotateError(
            f"--use names a store of a sequence-keyed annotator ({', '.join(SEQUENCE_KEYED)}), not {not_seq}"
        )
    unknown = sorted(set(annotators) - set(ANNOTATORS))
    if unknown:
        raise AnnotateError(
            f"unknown annotator(s) {unknown}; known: {list(ANNOTATORS)}"
        )
    if "read_vote" in annotators and align_dir is None:
        raise AnnotateError(
            "read_vote needs --align-dir (a genome-guided align of the same reads)"
        )
    if min_reads < 1:
        raise AnnotateError("--min-reads must be at least 1")
    optional_layers = list(dict.fromkeys(optional_layers))
    bad = sorted(set(optional_layers) - set(OPTIONAL_LAYERS))
    if bad:
        raise AnnotateError(
            f"--layer {bad}: the layers built only when asked are {list(OPTIONAL_LAYERS)}"
        )
    if (
        "read_vote" in annotators
        and reference is not None
        and reference.features is not None
    ):
        check_vote_reference(reference, align_dir)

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

    # Layers built only when asked: refused here, before any work, when
    # neither their cache entry nor their tool is available.
    ph_plan = None
    if "protein_homology" in optional_layers:
        ph_plan = plan_protein_homology(atlas, scope, root)
        say(ph_plan.note)

    # Sequence-keyed stores to publish from, as they are: by key, nothing run.
    used: dict[str, Store] = {}
    for name, key in use.items():
        try:
            store = Store.open(root, key)
        except CacheError as exc:
            raise AnnotateError(f"--use {name}={key}: {exc}") from None
        if store.identity.get("name") != name:
            raise AnnotateError(
                f"--use {name}={key}: that store is {store.identity.get('name')!r}'s"
            )
        try:
            declared_feature_sets(store.identity)
        except UnknownIdentity as exc:
            raise AnnotateError(f"--use {name}={key}: {exc}") from None
        used[name] = store

    # One provider per feature set, before anything is built or written.
    providers = resolve_providers(
        [a for a in annotators if a in SEQUENCE_KEYED],
        explicit=explicit,
        use_sets={
            n: [fs.name for fs in declared_feature_sets(st.identity)]
            for n, st in used.items()
        },
        databases=databases,
        has_reference=reference is not None and reference.protein_fasta is not None,
    )
    for note in providers.notes:
        say(note)

    # Labels and licences of what is published: a proteome store only under
    # the reference it was made from (checked by hash), before any work.
    labels: dict[str, str] = {}
    licences: dict[str, str] = {}
    for name, store in used.items():
        licences.update(declared_licences(store.identity))
        for fs in declared_feature_sets(store.identity):
            if fs.name == "homology.proteome":
                labels[fs.name], licences[fs.name] = proteome_label(store, reference)

    # Sequence-keyed: into the shared cache.
    seq_annotators = []
    for name in providers.run:
        if name.startswith("homology."):
            from constellation.annotation.databases import open_database
            from constellation.annotation.homology import (
                Homology,
                database_target,
                proteome_target,
            )

            if name == "homology.proteome":
                target = proteome_target(reference.protein_fasta, reference.label)
            else:
                db = open_database(name.removeprefix("homology."))
                target = database_target(db)
                licences[name] = str(db.meta.get("licence", "see source"))
            labels[name] = target.database
            licences.setdefault(name, f"the reference's ({reference.label})" if reference else "see source")
            seq_annotators.append(Homology(target=target, threads=threads))
        elif name == "pfam":
            from constellation.annotation.databases import DatabaseError
            from constellation.annotation.pfam import Pfam

            try:
                seq_annotators.append(Pfam(cpus=threads))
            except DatabaseError as exc:
                raise AnnotateError(f"pfam: {exc}") from None
            licences["pfam.domains"] = licences["pfam.clans"] = "CC0 (Pfam, EMBL-EBI)"
        elif name == "eggnog":
            from constellation.annotation.eggnog import Eggnog

            eggnog = Eggnog(cpus=threads)
            seq_annotators.append(eggnog)
            licences.update(Eggnog.declared_licences({}))
        elif name == "disorder":
            from constellation.annotation.disorder import Disorder

            seq_annotators.append(Disorder())
            licences["disorder.summary"] = licences["disorder.regions"] = (
                "metapredict (MIT)"
            )
        else:  # pragma: no cover - resolve_providers names only these
            raise AnnotateError(f"no way to run {name}")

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
    if used:
        keys = distinct_proteins(proteins_in_scope(atlas, scope))
        for name, store in used.items():
            sets = [fs.name for fs in declared_feature_sets(store.identity)]
            seq_report[name] = {
                "identity_key": store.key,
                "from_store": True,
                "proteins": keys.num_rows,
                "states": state_counts(store, keys, sets),
            }
            say(f"{name}: published from store {store.key}, not run")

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
    layers.append(same_protein_layer(atlas, scope))
    layer_status = {layer.descriptor.name: "built" for layer in layers}
    if vote is None:
        layer_status["same_gene"] = "not asked (no read_vote)"
    for name in OPTIONAL_LAYERS:
        layer_status.setdefault(name, "not asked")
    if ph_plan is not None:
        from constellation.sequencing.transcriptome.annotate.protein_homology import (
            search,
        )

        t1 = time.monotonic()
        if ph_plan.entry is not None:
            entry, reused = ph_plan.entry, True
        elif ph_plan.proteins.num_rows < 2:
            entry, reused = None, False
        else:
            entry, reused = search(
                ph_plan.proteins,
                ph_plan.params,
                root=root,
                threads=threads,
                progress=say,
            )
        layers.append(protein_homology_layer(atlas, scope, entry, reused=reused))
        layer_status["protein_homology"] = (
            "built (no pair to search)"
            if entry is None
            else f"built ({'from cache entry' if reused else 'searched'} {entry.key[:16]})"
        )
        timings["protein_homology"] = time.monotonic() - t1
    timings["layers"] = time.monotonic() - t0
    for layer in layers:
        say(f"layer {layer.descriptor.name}: {layer.table.num_rows:,} edges")

    # The feature table, and the export.
    t0 = time.monotonic()
    def source(fs) -> str:
        label = labels.get(fs.name)
        return f"mmseqs2 hits in {label}" if label else (fs.description or fs.name)

    # One store per annotator, shared by its feature sets: one snapshot and
    # one summary of it (review of PR3a, 2026-12-12).
    run_stores = [(a, Store(root, a.identity())) for a in seq_annotators]
    cache_sets = [
        CacheSet.of(store, fs, source(fs), licences.get(fs.name, "see source"))
        for a, store in run_stores
        for fs in a.capabilities.feature_sets
    ] + [
        CacheSet.of(store, fs, source(fs), licences.get(fs.name, "see source"))
        for name, store in used.items()
        for fs in declared_feature_sets(store.identity)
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
        "providers": providers.by_set,
        "provider_notes": providers.notes,
        "labels": labels,
        "min_reads": min_reads,
        "cache_root": str(root),
        "reference": (
            {"label": reference.label, "directory": str(reference.directory)}
            if reference
            else None
        ),
        "align_dir": str(align_dir) if align_dir else None,
        "used_stores": {name: store.key for name, store in used.items()},
        "identities": {
            **{a.name: a.identity() for a in seq_annotators},
            **{name: store.identity for name, store in used.items()},
            **{cf.feature_set: cf.identity for cf in cluster_sets},
        },
        "sequence_keyed": seq_report,
        "cluster_keyed": {cf.feature_set: cf.report for cf in cluster_sets},
        "feature_table": features.report,
        "layers": layer_status,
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
    "HOMOLOGY_TARGETS",
    "OPTIONAL_LAYERS",
    "Providers",
    "Reference",
    "SEQUENCE_KEYED",
    "align_reference_handle",
    "annotate_atlas",
    "check_vote_reference",
    "plan_protein_homology",
    "proteins_in_scope",
    "proteome_label",
    "reference_from_dir",
    "reference_from_handle",
    "resolve_providers",
    "scope_of",
]
