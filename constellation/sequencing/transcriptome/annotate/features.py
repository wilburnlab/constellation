"""The feature table of one atlas (docs/plans/transcriptome-atlas.md §7).

One row per atlas cluster, in the index's order (sorted by ``cluster_id``),
so a list of clusters joins it by position. Each feature set's values sit
beside ``<set>__state`` and ``<set>__reason``; a column is named
``<set>__<feature>``. Every value column has a descriptor (dtype, kind,
source, reducer, licence).

The states are C7's, plus the export's own ``not_in_scope`` (always with a
reason): ``below_min_reads`` for a cluster under ``--min-reads``, and
``no_protein`` for a sequence-keyed set on a cluster with no protein. A
sequence-keyed set reads the shared cache through the cluster's protein key
(the index's ``protein_content_id`` / ``protein_digest``, recomputed from
the protein where an older index has none); a protein in scope that the
cache does not hold is ``failed`` (``not in the cache``), which a rerun of
``transcriptome annotate`` fills. Per shape, a protein's results become:

- scalars: one column per feature (a number, or text where the feature is
  text);
- regions: per feature, the count, the residues covered and the longest;
- hits: the best hit (rank 0) — target, description, identity, query and
  target coverage, e-value, bits — the number of hits kept, and a
  completeness call from the best hit's coverages: ``full_length`` (both
  ≥ ``coverage``), ``fragment`` (the protein covers less of the target),
  ``extended`` (the target covers less of the protein), ``partial``.

An annotator whose class gives its own summary (``annotation.summary``)
replaces these defaults for all of its sets: its declared columns, checked
against the contract, with its ``SUMMARY_VERSION`` in their descriptors and
in the report.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.registry import declared_feature_sets, summary_reader
from constellation.annotation.schemas import FAILED, NOT_IN_SCOPE, STATE_SUFFIX
from constellation.sequencing.transcriptome.annotate.base import (
    REASON,
    STATE,
    ClusterFeatures,
    Descriptor,
)

REASON_SUFFIX = "__reason"
SEP = "__"

BELOW_MIN_READS = "below_min_reads"
NO_PROTEIN = "no_protein"
NOT_CACHED = "not in the cache"

COMPLETENESS = ("full_length", "fragment", "extended", "partial")
DEFAULT_COVERAGE = 0.8

_KEY = ["content_id", "seq_digest"]


@dataclass
class FeatureTable:
    """The table, a descriptor per value column (with its feature set and
    column name), and what each feature set's states came to."""

    table: pa.Table
    descriptors: list[dict]
    report: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CacheSet:
    """A sequence-keyed feature set to read from the shared cache: the
    annotator's store, the set's name and shape, its licence, and the
    features it declares (``FeatureSet.features`` / ``text_features``; a
    scalar or region set's columns are made from these, whatever the cache
    holds, so the table's schema depends on the request alone; the same
    for a domain set's databases and a term set's namespaces)."""

    store: object  # annotation.store.Store
    name: str
    shape: str
    source: str
    licence: str = "see source"
    features: tuple[str, ...] = ()
    text_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.shape != "hits" and not self.features:
            raise ValueError(
                f"{self.name}: a {self.shape} set needs its declared features"
            )

    @classmethod
    def of(cls, store, feature_set, source: str, licence: str = "see source"):
        """The set an annotator declares (an ``annotation.base.FeatureSet``)."""
        return cls(
            store,
            feature_set.name,
            feature_set.shape,
            source,
            licence,
            tuple(feature_set.features),
            tuple(feature_set.text_features),
        )


def cluster_keys(atlas, cluster_ids: np.ndarray) -> pa.Table:
    """``row, cluster_id, content_id, seq_digest`` of ``cluster_ids`` (index
    rows) that have a protein; a key the index lacks is computed from the
    protein (an older index)."""
    from constellation.annotation.keys import protein_key
    from constellation.sequencing.transcriptome.atlas.read import atlas_sequences

    idx = atlas.index
    rows = np.searchsorted(idx.column("cluster_id").to_numpy(), cluster_ids)
    t = idx.take(pa.array(rows)).select(
        ["cluster_id", "protein_length", "protein_content_id", "protein_digest"]
    )
    t = t.append_column("row", pa.array(rows, pa.int64()))
    t = t.filter(pc.greater(t.column("protein_length"), 0))
    missing = pc.or_(
        pc.is_null(t.column("protein_content_id")),
        pc.is_null(t.column("protein_digest")),
    )
    if pc.any(missing).as_py():
        need = t.filter(missing).column("cluster_id").to_pylist()
        seqs = atlas_sequences(atlas, need)
        computed = {
            int(c): protein_key(p)
            for c, p in zip(
                seqs.column("cluster_id").to_pylist(),
                seqs.column("protein").to_pylist(),
            )
        }
        ids = t.column("cluster_id").to_pylist()
        cid = t.column("protein_content_id").to_pylist()
        dig = t.column("protein_digest").to_pylist()
        for i, c in enumerate(ids):
            if c in computed:
                cid[i], dig[i] = computed[c]
        t = t.set_column(
            t.column_names.index("protein_content_id"),
            "protein_content_id",
            pa.array(cid, pa.int64()),
        ).set_column(
            t.column_names.index("protein_digest"),
            "protein_digest",
            pa.array(dig, pa.binary(16)),
        )
    return pa.table(
        {
            "row": t.column("row"),
            "cluster_id": t.column("cluster_id"),
            "content_id": t.column("protein_content_id"),
            "seq_digest": t.column("protein_digest").cast(pa.binary(16)),
        }
    )


def _per_protein_hits(
    rows: pa.Table, coverage: float
) -> tuple[pa.Table, list[Descriptor]]:
    counts = (
        rows.group_by(_KEY)
        .aggregate([([], "count_all")])
        .rename_columns([*_KEY, "n_hits"])
    )
    best = rows.filter(pc.equal(rows.column("rank"), 0)).select(
        [*_KEY, "target", "description", "identity", "q_cov", "t_cov", "evalue", "bits"]
    )
    best = best.join(counts, _KEY, join_type="left outer")
    q = best.column("q_cov").to_numpy(zero_copy_only=False)
    t = best.column("t_cov").to_numpy(zero_copy_only=False)
    call = np.where(
        q >= coverage,
        np.where(t >= coverage, "full_length", "fragment"),
        np.where(t >= coverage, "extended", "partial"),
    )
    best = best.append_column("completeness", pa.array(call, pa.string()))
    descs = [
        Descriptor("target", "string", "label", "the best hit's target", ""),
        Descriptor("description", "string", "label", "its description", ""),
        Descriptor("identity", "float32", "fraction", "its identity", ""),
        Descriptor("q_cov", "float32", "fraction", "its coverage of the protein", ""),
        Descriptor("t_cov", "float32", "fraction", "its coverage of the target", ""),
        Descriptor("evalue", "float64", "scalar", "its e-value", ""),
        Descriptor("bits", "float32", "scalar", "its bit score", ""),
        Descriptor("n_hits", "int32", "count", "hits kept", "", reducer="max"),
        Descriptor(
            "completeness",
            "string",
            "category",
            f"from the best hit's coverages at {coverage}: full_length, fragment "
            "(the protein covers less of the target), extended, partial",
            "",
            reducer="mode",
            levels=COMPLETENESS,
        ),
    ]
    return best, descs


def _per_protein_scalars(
    rows: pa.Table, features: Sequence[str], text_features: Sequence[str] = ()
) -> tuple[pa.Table, list[Descriptor]]:
    keys = rows.select(_KEY).group_by(_KEY).aggregate([])
    out = keys
    descs = []
    for feat in features:
        mine = rows.filter(pc.equal(rows.column("feature"), feat))
        is_text = feat in text_features
        col = "text" if is_text else "value"
        part = mine.select([*_KEY, col]).rename_columns([*_KEY, feat])
        out = out.join(part, _KEY, join_type="left outer")
        descs.append(
            Descriptor(
                feat,
                "string" if is_text else "float64",
                "label" if is_text else "scalar",
                feat,
                "",
            )
        )
    return out, descs


def _per_protein_regions(
    rows: pa.Table, features: Sequence[str]
) -> tuple[pa.Table, list[Descriptor]]:
    rows = rows.append_column(
        "_len", pc.subtract(rows.column("end"), rows.column("start")).cast(pa.int64())
    )
    out = rows.select(_KEY).group_by(_KEY).aggregate([])
    descs = []
    for feat in features:
        mine = rows.filter(pc.equal(rows.column("feature"), feat))
        agg = mine.group_by(_KEY).aggregate(
            [([], "count_all"), ("_len", "sum"), ("_len", "max")]
        )
        agg = agg.rename_columns(
            [*_KEY, f"{feat}_n", f"{feat}_residues", f"{feat}_longest"]
        )
        out = out.join(agg, _KEY, join_type="left outer")
        descs += [
            Descriptor(f"{feat}_n", "int32", "count", f"{feat} regions", ""),
            Descriptor(
                f"{feat}_residues", "int32", "length", f"residues in {feat} regions", ""
            ),
            Descriptor(
                f"{feat}_longest", "int32", "length", f"the longest {feat} region", ""
            ),
        ]
    return out, descs


def _per_protein_domains(
    rows: pa.Table, features: Sequence[str]
) -> tuple[pa.Table, list[Descriptor]]:
    """Per database: how many domains, and their names in order along the
    protein (every domain the cache holds: a database's own rule for
    overlaps, such as Pfam's clans, is the annotator's to apply)."""
    out = rows.select(_KEY).group_by(_KEY).aggregate([])
    descs = []
    for db in features:
        mine = rows.filter(pc.equal(rows.column("database"), db)).sort_by(
            [*((k, "ascending") for k in _KEY), ("rank", "ascending")]
        )
        agg = mine.group_by(_KEY, use_threads=False).aggregate(
            [([], "count_all"), ("name", "list")]
        )
        arch = pa.array(
            [" ".join(v) for v in agg.column("name_list").to_pylist()], pa.string()
        )
        agg = pa.table(
            {
                **{k: agg.column(k) for k in _KEY},
                f"{db}_n": agg.column("count_all"),
                f"{db}_architecture": arch,
            }
        )
        out = out.join(agg, _KEY, join_type="left outer")
        descs += [
            Descriptor(f"{db}_n", "int32", "count", f"{db} domains", ""),
            Descriptor(
                f"{db}_architecture",
                "string",
                "label",
                f"the {db} domains' names in order along the protein",
                "",
            ),
        ]
    return out, descs


def _per_protein_terms(
    rows: pa.Table, features: Sequence[str]
) -> tuple[pa.Table, list[Descriptor]]:
    """Per namespace: how many distinct terms (the terms are read through
    the cache)."""
    out = rows.select(_KEY).group_by(_KEY).aggregate([])
    descs = []
    for ns in features:
        mine = rows.filter(pc.equal(rows.column("namespace"), ns))
        agg = mine.group_by(_KEY).aggregate([("term", "count_distinct")])
        agg = agg.rename_columns([*_KEY, f"{ns}_n"])
        out = out.join(agg, _KEY, join_type="left outer")
        descs.append(Descriptor(f"{ns}_n", "int32", "count", f"{ns} terms", ""))
    return out, descs


def _column(n: int, rows: np.ndarray, values: pa.Array, typ: pa.DataType) -> pa.Array:
    """``values`` placed at ``rows`` of an ``n``-row column, null elsewhere."""
    full = np.full(n, -1, np.int64)
    full[rows] = np.arange(rows.size)
    idx = pa.array(full, mask=full < 0)
    return values.cast(typ).take(idx)


def build_feature_table(
    atlas,
    *,
    min_reads: int = 2,
    cluster_sets: Sequence[ClusterFeatures] = (),
    cache_sets: Sequence[CacheSet] = (),
    licences: Mapping[str, str] | None = None,
    coverage: float = DEFAULT_COVERAGE,
) -> FeatureTable:
    """The feature table of ``atlas`` (see the module)."""
    idx = atlas.index
    ids = idx.column("cluster_id").to_numpy()
    n = ids.size
    in_scope = idx.column("n_reads").to_numpy() >= min_reads
    has_protein = idx.column("protein_length").to_numpy() > 0
    columns: dict[str, pa.Array] = {"cluster_id": pa.array(ids, pa.int64())}
    descriptors: list[dict] = []
    report: dict = {
        "clusters": int(n),
        "in_scope": int(in_scope.sum()),
        "min_reads": min_reads,
        "sets": {},
    }

    def add(
        feature_set,
        values: dict[str, pa.Array],
        descs,
        state,
        reason,
        source,
        licence,
        extra: Mapping | None = None,
    ):
        for d in descs:
            col = f"{feature_set}{SEP}{d.name}"
            columns[col] = values[d.name]
            entry = d.to_dict()
            entry.update(
                feature_set=feature_set,
                column=col,
                source=d.source or source,
                licence=licence
                if d.licence == "constellation" and licence
                else d.licence,
            )
            entry.update(extra or {})
            descriptors.append(entry)
        columns[f"{feature_set}{STATE_SUFFIX}"] = pa.array(state, pa.string())
        columns[f"{feature_set}{REASON_SUFFIX}"] = pa.array(reason, pa.string())
        counts = pc.value_counts(pa.array(state, pa.string())).to_pylist()
        report["sets"][feature_set] = {c["values"]: int(c["counts"]) for c in counts}

    for cf in cluster_sets:
        t = cf.table
        rows = np.searchsorted(ids, t.column("cluster_id").to_numpy())
        if rows.size and (
            rows.max() >= n
            or not np.array_equal(ids[rows], t.column("cluster_id").to_numpy())
        ):
            raise ValueError(f"{cf.feature_set}: clusters the atlas does not hold")
        covered = np.zeros(n, bool)
        covered[rows] = True
        if (in_scope & ~covered).any():
            raise ValueError(
                f"{cf.feature_set}: {(in_scope & ~covered).sum()} clusters in scope were not computed"
            )
        state = np.full(n, NOT_IN_SCOPE, dtype=object)
        reason = np.full(n, BELOW_MIN_READS, dtype=object)
        st = t.column(STATE).to_numpy(zero_copy_only=False)
        rs = t.column(REASON).to_numpy(zero_copy_only=False)
        scoped = in_scope[rows]
        state[rows[scoped]] = st[scoped]
        reason[rows[scoped]] = rs[scoped]
        values = {}
        for d in cf.descriptors:
            v = t.column(d.name).combine_chunks().filter(pa.array(scoped))
            values[d.name] = _column(n, rows[scoped], v, pa.type_for_alias(d.dtype))
        add(
            cf.feature_set,
            values,
            cf.descriptors,
            state,
            reason,
            cf.identity.get("name", ""),
            None,
        )

    if cache_sets:
        keys = cluster_keys(atlas, ids[in_scope & has_protein])
        k_rows = keys.column("row").to_numpy()
        k_table = keys.select(_KEY).append_column("_row", pa.array(k_rows))
        # Each protein in scope once (clusters may share one), to keep only
        # its rows of the shared cache.
        scope_keys = keys.select(_KEY).group_by(_KEY).aggregate([])
        scope_keys = scope_keys.append_column(
            "_in", pa.array(np.ones(scope_keys.num_rows, bool))
        )
    # One snapshot per store: its states and the rows of every shape asked
    # of it, read together (a compaction between two reads would leave hit
    # states without their rows).
    # Stores are told apart by where they are (their directory), never by
    # object: two objects of one store are one snapshot and one summary
    # (review of PR3a, 2026-12-12: each feature set's own Store object read
    # and summarized the store again, and a commit between two reads could
    # put two snapshots of one annotator in one table).
    def store_id(store) -> str:
        return str(Path(store.dir).resolve())

    snapshots: dict[str, object] = {}
    summaries: dict[str, tuple] = {}
    for cs in cache_sets:
        sid = store_id(cs.store)
        if sid not in snapshots:
            shapes = {c.shape for c in cache_sets if store_id(c.store) == sid}
            cls = summary_reader(cs.store.identity)
            if cls is not None:
                # A summary reads every set of its identity, asked for or not.
                shapes |= {f.shape for f in declared_feature_sets(cs.store.identity)}
            snapshots[sid] = cs.store.snapshot(sorted(shapes))
            if cls is not None:
                summaries[sid] = _summary(cls, cs.store, snapshots[sid], scope_keys)
                report.setdefault("summaries", {})[cs.store.identity["name"]] = (
                    cls.SUMMARY_VERSION
                )
    for cs in cache_sets:
        snap = snapshots[store_id(cs.store)]
        status = snap.status
        mine = status.filter(pc.equal(status.column("feature_set"), cs.name)).select(
            [*_KEY, "state", "reason"]
        )
        joined = k_table.join(mine, _KEY, join_type="left outer").sort_by("_row")
        rows = joined.column("_row").to_numpy()
        state = np.full(n, NOT_IN_SCOPE, dtype=object)
        reason = np.full(n, BELOW_MIN_READS, dtype=object)
        reason[in_scope & ~has_protein] = NO_PROTEIN
        st = joined.column("state").to_numpy(zero_copy_only=False)
        rs = joined.column("reason").to_numpy(zero_copy_only=False)
        absent = np.array([s is None for s in st], bool)
        st = np.where(absent, FAILED, st)
        rs = np.where(absent, NOT_CACHED, rs)
        state[rows] = st
        reason[rows] = rs

        summary = summaries.get(store_id(cs.store))
        if summary is None:
            cached = snap.results[cs.shape]
            results = cached.filter(
                pc.equal(cached.column("feature_set"), cs.name)
            )
            # Only the proteins in scope: the cache is shared with other runs.
            results = (
                results.join(scope_keys, _KEY, join_type="inner")
                .drop_columns(["_in"])
                .select(results.column_names)
            )
        if summary is not None:
            # The summary replaces the raw rows, which are not read here.
            per, descs = _summary_columns(summary, cs.name)
        elif cs.shape == "hits":
            per, descs = _per_protein_hits(results, coverage)
        elif cs.shape == "scalars":
            per, descs = _per_protein_scalars(results, cs.features, cs.text_features)
        elif cs.shape == "regions":
            per, descs = _per_protein_regions(results, cs.features)
        elif cs.shape == "domains":
            per, descs = _per_protein_domains(results, cs.features)
        elif cs.shape == "terms":
            per, descs = _per_protein_terms(results, cs.features)
        else:
            raise ValueError(
                f"{cs.name}: no feature-table summary of shape {cs.shape!r}"
            )
        on = joined.select([*_KEY, "_row", "state"]).join(
            per, _KEY, join_type="left outer"
        )
        on = on.filter(pc.equal(on.column("state"), "hit")).sort_by("_row")
        hit_rows = on.column("_row").to_numpy()
        values = {
            d.name: _column(
                n,
                hit_rows,
                on.column(d.name).combine_chunks(),
                pa.type_for_alias(d.dtype),
            )
            for d in descs
        }
        # A region feature a hit protein lacks has no row: none of it. (A
        # summary says its own nulls, checked by its contract.)
        for d in descs if summary is None else ():
            if cs.shape in ("regions", "domains", "terms") and d.kind in (
                "count",
                "length",
            ):
                v = values[d.name]
                hit_mask = pa.array(np.isin(np.arange(n), hit_rows))
                values[d.name] = pc.if_else(
                    pc.and_(hit_mask, pc.is_null(v)), pa.scalar(0, v.type), v
                )
        lic = (licences or {}).get(cs.name, cs.licence)
        extra = (
            {"summary": summary[2], "summary_version": summary[3]}
            if summary is not None
            else None
        )
        add(cs.name, values, descs, state, reason, cs.source, lic, extra)

    return FeatureTable(pa.table(columns), descriptors, report)


def _summary(cls, store, snap, scope_keys: pa.Table) -> tuple:
    """``cls``'s summary of the in-scope proteins of ``store``:
    ``(table, columns, annotator name, version)``."""
    from constellation.annotation.registry import declared_feature_sets
    from constellation.annotation.summary import SummaryContext, run_summary

    keys = scope_keys.select(_KEY)
    sets = [f.name for f in declared_feature_sets(store.identity)]
    st = snap.status.filter(
        pc.is_in(snap.status.column("feature_set"), pa.array(sets, pa.string()))
    ).select([*_KEY, "feature_set", "state"])
    st = st.join(keys, _KEY, join_type="inner", use_threads=False)
    rows = {}
    for fs in declared_feature_sets(store.identity):
        t = snap.results[fs.shape]
        t = t.filter(pc.equal(t.column("feature_set"), fs.name))
        rows[fs.name] = t.join(keys, _KEY, join_type="inner", use_threads=False).select(
            t.column_names
        )
    ctx = SummaryContext(dict(store.identity), keys, st, rows, store.auxiliary_path)
    table, columns = run_summary(cls, ctx)
    return table, columns, str(store.identity["name"]), int(cls.SUMMARY_VERSION)


def _summary_columns(summary: tuple, feature_set: str) -> tuple[pa.Table, list[Descriptor]]:
    """The columns of ``summary`` that belong to ``feature_set``, as a
    default summary gives them (key columns, then values, and descriptors)."""
    table, columns, _name, _version = summary
    mine = [c for c in columns if c.feature_set == feature_set]
    per = table.select([*_KEY, *(c.name for c in mine)])
    descs = [
        Descriptor(c.name, c.dtype, c.kind, c.description, "", reducer=c.reducer, levels=c.levels)
        for c in mine
    ]
    return per, descs


def write_feature_table(ft: FeatureTable, directory: Path) -> dict[str, Path]:
    """``features.parquet`` and ``features.json`` (descriptors, report) in
    ``directory``."""
    import json

    import pyarrow.parquet as pq

    directory.mkdir(parents=True, exist_ok=True)
    table_path = directory / "features.parquet"
    pq.write_table(ft.table, table_path, compression="zstd", row_group_size=131_072)
    meta = directory / "features.json"
    meta.write_text(
        json.dumps(
            {"descriptors": ft.descriptors, "report": ft.report},
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    return {"table": table_path, "descriptors": meta}


__all__ = [
    "BELOW_MIN_READS",
    "COMPLETENESS",
    "CacheSet",
    "FeatureTable",
    "NOT_CACHED",
    "NO_PROTEIN",
    "build_feature_table",
    "cluster_keys",
    "write_feature_table",
]
