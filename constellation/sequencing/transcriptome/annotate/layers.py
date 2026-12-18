"""Relations between an atlas's clusters, as layers (docs/plans/transcriptome-atlas.md §7).

A layer is an edge list: ``src_cluster_id, dst_cluster_id, layer, weight,
directed, inferred`` and then the layer's own attributes, with a
:class:`LayerDescriptor` that says what its edges and their weight mean.

- ``equivalent`` / ``contained``: the EM's own relations of the final
  clusters, from ``tables/cluster_edges.parquet`` (measured on the
  sequences: same extent within the tolerance; or ``src`` shorter than
  ``dst`` at 5′, 3′ or both, ``src`` first). Weight: the aligned identity.
- ``same_gene``: clusters whose reads a genome-guided align put mostly in
  one gene (the read vote's leading gene). Sameness is transitive, so the
  clique is held as a star: every cluster of a gene points at the gene's
  deepest one (most reads, then the lower id), which has no edge of its own.
  Weight: the pointing cluster's leading share.
- ``shared_reads``: inferred competition. Each member read's runner-up
  template (the template the last round's E-step would have chosen had
  the read's own not been a candidate) is projected through
  ``tables/nodes.parquet`` onto the clusters that template's nodes ended
  in. An edge ``src → dst`` counts the reads of ``src`` whose runner-up
  ended (wholly or in part) in ``dst``; it is never divided by abundance.
  A runner-up whose nodes ended in several clusters counts toward each and
  is flagged ``split``. A read from a round that did not measure
  runner-ups (the manifest's ``estep.runner_up_measured``) is unknown, not
  a read with no rival: it is counted apart and makes no edge.
- ``same_protein``: clusters whose ORF calls give one protein (the index's
  protein key), held as a star on the protein's deepest cluster as
  ``same_gene`` is. Weight 1.
- ``protein_homology`` (built only when asked): an approximate threshold
  graph from an mmseqs2 search of the distinct in-scope proteins against
  themselves (``protein_homology.py``), one undirected edge per pair between
  the two proteins' deepest clusters, weighted by the better direction's
  bits; both directions' attributes, null where a direction did not qualify.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.annotation.schemas import HIT
from constellation.sequencing.transcriptome.annotate.base import (
    ClusterFeatures,
    Descriptor,
    as_array,
)

#: The columns every layer begins with.
LAYER_COLUMNS = pa.schema(
    [
        pa.field("src_cluster_id", pa.int64(), nullable=False),
        pa.field("dst_cluster_id", pa.int64(), nullable=False),
        pa.field("layer", pa.string(), nullable=False),
        pa.field("weight", pa.float64(), nullable=False),
        pa.field("directed", pa.bool_(), nullable=False),
        pa.field("inferred", pa.bool_(), nullable=False),
    ]
)


#: What a layer's edges mean (docs/plans/explore-v2.md §3.5): ``relation``,
#: edges as stored; ``equivalence``, a class held as a star on its
#: representative (``dst``), whose members are the class.
FAMILIES = ("relation", "equivalence")


@dataclass(frozen=True)
class LayerDescriptor:
    name: str
    directed: bool
    inferred: bool
    description: str
    weight: str
    source: str
    attrs: tuple[Descriptor, ...] = ()
    family: str = "relation"

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"layer {self.name}: family {self.family!r} is not one of {FAMILIES}")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "directed": self.directed,
            "inferred": self.inferred,
            "description": self.description,
            "weight": self.weight,
            "source": self.source,
            "attrs": [a.to_dict() for a in self.attrs],
        }


@dataclass
class Layer:
    descriptor: LayerDescriptor
    table: pa.Table
    report: dict

    def __post_init__(self) -> None:
        want = LAYER_COLUMNS.names + [a.name for a in self.descriptor.attrs]
        if self.table.column_names != want:
            raise ValueError(
                f"layer {self.descriptor.name}: columns {self.table.column_names}, "
                f"expected {want}"
            )


def _layer_table(desc: LayerDescriptor, src, dst, weight, attrs: dict) -> pa.Table:
    n = len(src)
    cols = {
        "src_cluster_id": as_array(src, pa.int64()),
        "dst_cluster_id": as_array(dst, pa.int64()),
        "layer": pa.array([desc.name] * n, pa.string()),
        "weight": as_array(weight, pa.float64()),
        "directed": pa.array([desc.directed] * n, pa.bool_()),
        "inferred": pa.array([desc.inferred] * n, pa.bool_()),
    }
    for a in desc.attrs:
        v = attrs[a.name]
        typ = pa.type_for_alias(a.dtype)
        cols[a.name] = as_array(v, typ)
    schema = pa.schema(
        [
            *LAYER_COLUMNS,
            *(pa.field(a.name, pa.type_for_alias(a.dtype)) for a in desc.attrs),
        ]
    )
    return pa.table(cols).cast(schema)


# ── the EM's relations ─────────────────────────────────────────────────

_EDGES = "the EM's relations of its final clusters (tables/cluster_edges.parquet)"
_EDGE_ATTRS = (
    Descriptor("n_edits", "int32", "count", "edits between the shared spans", _EDGES),
    Descriptor("delta_5p", "int32", "length", "dst's 5′ end less src's (nt)", _EDGES),
    Descriptor("delta_3p", "int32", "length", "dst's 3′ end less src's (nt)", _EDGES),
    Descriptor("mergeable", "bool", "flag", "the final merge's predicate held", _EDGES),
    Descriptor(
        "same_split_origin",
        "bool",
        "flag",
        "the two come of one M-step split (kin)",
        _EDGES,
    ),
)

EQUIVALENT = LayerDescriptor(
    "equivalent",
    directed=False,
    inferred=False,
    description="same extent within the EM's end tolerance, at most the graph's edit budget apart",
    weight="aligned identity",
    source=_EDGES,
    attrs=_EDGE_ATTRS,
)
CONTAINED = LayerDescriptor(
    "contained",
    directed=True,
    inferred=False,
    description="src lies inside dst, cut short at 5′, 3′ or both",
    weight="aligned identity",
    source=_EDGES,
    attrs=(
        Descriptor(
            "truncation",
            "string",
            "category",
            "where src is cut short",
            _EDGES,
            levels=("5p", "3p", "both"),
        ),
        *_EDGE_ATTRS,
    ),
)


def relation_layers(atlas) -> list[Layer]:
    """``equivalent`` and ``contained`` from the atlas's cluster edges."""
    path = atlas.path / "tables" / "cluster_edges.parquet"
    cols = [
        "src_cluster_id",
        "dst_cluster_id",
        "relation",
        "truncation",
        "identity",
        *(a.name for a in _EDGE_ATTRS),
    ]
    edges = pq.read_table(path, columns=cols) if path.exists() else None
    out = []
    for desc in (EQUIVALENT, CONTAINED):
        if edges is None:  # a run that wrote no cluster edges
            t = _layer_table(
                desc,
                [],
                [],
                [],
                {a.name: pa.array([], pa.type_for_alias(a.dtype)) for a in desc.attrs},
            )
            out.append(Layer(desc, t, {"edges": 0, "source_missing": True}))
            continue
        mine = edges.filter(
            pc.equal(edges.column("relation").cast(pa.string()), desc.name)
        )
        attrs = {
            a.name: mine.column(a.name) for a in desc.attrs if a.name != "truncation"
        }
        if any(a.name == "truncation" for a in desc.attrs):
            attrs["truncation"] = mine.column("truncation").cast(pa.string())
        t = _layer_table(
            desc,
            mine.column("src_cluster_id"),
            mine.column("dst_cluster_id"),
            mine.column("identity"),
            attrs,
        )
        out.append(Layer(desc, t, {"edges": t.num_rows}))
    return out


# ── same gene ──────────────────────────────────────────────────────────

SAME_GENE = LayerDescriptor(
    "same_gene",
    directed=False,
    inferred=False,
    description=(
        "the two clusters' reads lead in one gene; held as a star on the gene's "
        "deepest cluster (sameness is transitive)"
    ),
    weight="src's leading share",
    source="the read vote (read_vote)",
    attrs=(
        Descriptor("gene_id", "int64", "id", "the gene", "the read vote"),
        Descriptor("gene", "string", "label", "its name", "the read vote"),
    ),
    family="equivalence",
)


def same_gene_layer(vote: ClusterFeatures, n_reads: pa.Table) -> Layer:
    """``same_gene`` from a read vote; ``n_reads`` is ``cluster_id,
    n_reads`` (the atlas index), which picks each gene's deepest cluster."""
    t = vote.table.filter(pc.equal(vote.table.column("state"), HIT)).select(
        ["cluster_id", "leading_gene_id", "leading_gene", "leading_share"]
    )
    depth = n_reads.select(["cluster_id", "n_reads"])
    t = t.join(depth, "cluster_id", join_type="left outer")
    cid = t.column("cluster_id").to_numpy()
    gene = t.column("leading_gene_id").to_numpy()
    reads = pc.fill_null(t.column("n_reads"), 0).to_numpy()
    # Per gene: deepest first, then the lower id.
    order = np.lexsort((cid, -reads.astype(np.int64), gene))
    g_sorted = gene[order]
    first = np.ones(order.size, bool)
    first[1:] = g_sorted[1:] != g_sorted[:-1]
    head = np.maximum.accumulate(np.where(first, np.arange(order.size), 0))
    rep = cid[order][head]
    member = ~first
    take = order[member]
    edges = _layer_table(
        SAME_GENE,
        cid[take],
        rep[member],
        t.column("leading_share").take(pa.array(take)),
        {
            "gene_id": pa.array(gene[take], pa.int64()),
            "gene": t.column("leading_gene").take(pa.array(take)),
        },
    ).sort_by([("dst_cluster_id", "ascending"), ("src_cluster_id", "ascending")])
    n_genes = int(first.sum())
    return Layer(
        SAME_GENE,
        edges,
        {
            "edges": edges.num_rows,
            "genes": n_genes,
            "genes_with_several_clusters": int(np.unique(rep[member]).size),
        },
    )


# ── shared reads ───────────────────────────────────────────────────────

SHARED_READS = LayerDescriptor(
    "shared_reads",
    directed=True,
    inferred=True,
    description=(
        "reads of src whose runner-up template (the last round's E-step) ended, "
        "wholly or in part, in dst"
    ),
    weight="reads (never divided by abundance)",
    source="the atlas's reads (runner_up_template_id) through tables/nodes.parquet",
    attrs=(
        Descriptor(
            "n_templates",
            "int32",
            "count",
            "distinct runner-up templates behind the edge",
            "reads",
        ),
        Descriptor(
            "split",
            "bool",
            "flag",
            "some runner-up behind the edge ended in more than one cluster",
            "reads",
        ),
    ),
)


def shared_reads_layer(atlas, cluster_ids=None) -> Layer:
    """``shared_reads`` from the atlas's reads (those of ``cluster_ids``,
    or all) and its last round's nodes."""
    measured = bool((atlas.manifest.estep or {}).get("runner_up_measured", False))
    reads = atlas.store.reads.select(["cluster_id", "runner_up_template_id"])
    if cluster_ids is not None:
        wanted = pa.array(np.unique(np.asarray(cluster_ids, dtype=np.int64)))
        reads = reads.filter(pc.is_in(reads.column("cluster_id"), value_set=wanted))
    n = reads.num_rows
    report = {"reads": n, "runner_up_measured": measured}
    empty = _layer_table(SHARED_READS, [], [], [], {"n_templates": [], "split": []})
    if not measured:
        report.update(unknown=n, no_rival=0, unresolved=0, own_cluster=0, edges=0)
        return Layer(SHARED_READS, empty, report)

    nodes = pq.read_table(
        atlas.path / "tables" / "nodes.parquet",
        columns=["parent_template_id", "cluster_id"],
    ).filter(pc.is_valid(pc.field("cluster_id")))
    # Each template's distinct clusters.
    tc = nodes.group_by(["parent_template_id", "cluster_id"]).aggregate([])
    t_ids = tc.column("parent_template_id").to_numpy()
    t_cl = tc.column("cluster_id").to_numpy()
    order = np.lexsort((t_cl, t_ids))
    t_ids, t_cl = t_ids[order], t_cl[order]
    uniq, start, count = np.unique(t_ids, return_index=True, return_counts=True)

    src = reads.column("cluster_id").to_numpy()
    ru = reads.column("runner_up_template_id")
    has = np.asarray(ru.is_valid().to_numpy(zero_copy_only=False))
    ru_v = pc.fill_null(ru, -1).to_numpy()
    pos = np.searchsorted(uniq, ru_v)
    pos_c = np.clip(pos, 0, max(uniq.size - 1, 0))
    resolved = (
        has & (pos < uniq.size) & (uniq[pos_c] == ru_v)
        if uniq.size
        else np.zeros(n, bool)
    )

    # One row per (read, cluster its runner-up ended in).
    r_idx = np.flatnonzero(resolved)
    k = count[pos_c[r_idx]]
    rows = np.repeat(r_idx, k)
    offs = np.repeat(start[pos_c[r_idx]], k) + (
        np.arange(rows.size) - np.repeat(np.cumsum(k) - k, k)
    )
    dst = t_cl[offs]
    s = src[rows]
    tmpl = ru_v[rows]
    split = np.repeat(k > 1, k)
    own = s == dst
    keep = ~own
    pairs = pa.table(
        {
            "src": s[keep],
            "dst": dst[keep],
            "tmpl": tmpl[keep],
            "split": split[keep],
        }
    )
    agg = pairs.group_by(["src", "dst"]).aggregate(
        [([], "count_all"), ("tmpl", "count_distinct"), ("split", "max")]
    )
    agg = agg.sort_by([("src", "ascending"), ("dst", "ascending")])
    edges = _layer_table(
        SHARED_READS,
        agg.column("src"),
        agg.column("dst"),
        agg.column("count_all").cast(pa.float64()),
        {
            "n_templates": agg.column("tmpl_count_distinct"),
            "split": agg.column("split_max"),
        },
    )
    # A read whose runner-up ended only in its own cluster.
    own_reads = np.zeros(n, bool)
    own_reads[rows[own]] = True
    other = np.zeros(n, bool)
    other[rows[keep]] = True
    report.update(
        unknown=0,
        no_rival=int((~has).sum()),
        unresolved=int((has & ~resolved).sum()),
        own_cluster=int((own_reads & ~other).sum()),
        reads_with_edge=int(other.sum()),
        edges=edges.num_rows,
    )
    return Layer(SHARED_READS, edges, report)


# ── proteins ───────────────────────────────────────────────────────────


def _protein_heads(atlas, cluster_ids) -> tuple[pa.Table, dict]:
    """Each in-scope cluster with a protein: ``cluster_id, content_id,
    seq_digest, head`` (its protein's deepest cluster: most reads, then the
    lower id), and counts of what has none."""
    from constellation.sequencing.transcriptome.annotate.features import cluster_keys

    idx = atlas.index
    scope = np.unique(np.asarray(cluster_ids, dtype=np.int64))
    known = np.isin(scope, idx.column("cluster_id").to_numpy())
    scope = scope[known]
    keys = cluster_keys(atlas, scope)
    reads = pc.fill_null(
        idx.column("n_reads").take(keys.column("row")), 0
    ).to_numpy().astype(np.int64)
    cid = keys.column("cluster_id").to_numpy()
    # Proteins numbered in key order.
    pk = pa.table(
        {"content_id": keys.column("content_id"), "seq_digest": keys.column("seq_digest")}
    )
    if pk.num_rows:
        uniq = pk.group_by(["content_id", "seq_digest"], use_threads=False).aggregate([])
        uniq = uniq.sort_by([("content_id", "ascending"), ("seq_digest", "ascending")])
        uniq = uniq.append_column("p", pa.array(np.arange(uniq.num_rows), pa.int64()))
        pnum = (
            pk.append_column("_i", pa.array(np.arange(pk.num_rows), pa.int64()))
            .join(uniq, ["content_id", "seq_digest"])
            .sort_by("_i")
            .column("p")
            .to_numpy()
        )
    else:
        pnum = np.zeros(0, np.int64)
    order = np.lexsort((cid, -reads, pnum))
    p_sorted = pnum[order]
    first = np.ones(order.size, bool)
    first[1:] = p_sorted[1:] != p_sorted[:-1]
    head_pos = np.maximum.accumulate(np.where(first, np.arange(order.size), 0))
    head = np.empty(order.size, np.int64)
    head[order] = cid[order][head_pos]
    t = pa.table(
        {
            "cluster_id": pa.array(cid, pa.int64()),
            "content_id": keys.column("content_id"),
            "seq_digest": keys.column("seq_digest"),
            "protein": pa.array(pnum, pa.int64()),
            "head": pa.array(head, pa.int64()),
        }
    )
    counts = {
        "clusters": int(idx.num_rows),
        "in_scope": int(scope.size),
        "out_of_scope": int(idx.num_rows - scope.size),
        "without_protein": int(scope.size - t.num_rows),
        "with_protein": int(t.num_rows),
        "proteins": int(np.unique(pnum).size),
    }
    return t, counts


SAME_PROTEIN = LayerDescriptor(
    "same_protein",
    directed=False,
    inferred=False,
    description=(
        "the two clusters' ORF calls give one protein; held as a star on the "
        "protein's deepest cluster (sameness is transitive)"
    ),
    weight="1",
    source="the atlas index's protein keys (protein_content_id, protein_digest)",
    attrs=(
        Descriptor(
            "protein_content_id", "int64", "id", "the protein's content id", "the atlas index"
        ),
    ),
    family="equivalence",
)


def same_protein_layer(atlas, cluster_ids) -> Layer:
    """``same_protein`` over the in-scope clusters ``cluster_ids``."""
    t, counts = _protein_heads(atlas, cluster_ids)
    member = pc.not_equal(t.column("cluster_id"), t.column("head"))
    m = t.filter(member)
    edges = _layer_table(
        SAME_PROTEIN,
        m.column("cluster_id"),
        m.column("head"),
        np.ones(m.num_rows),
        {"protein_content_id": m.column("content_id")},
    ).sort_by([("dst_cluster_id", "ascending"), ("src_cluster_id", "ascending")])
    return Layer(
        SAME_PROTEIN,
        edges,
        {
            **counts,
            "edges": edges.num_rows,
            "proteins_with_several_clusters": int(
                np.unique(m.column("head").to_numpy()).size
            ),
        },
    )


_PH_SOURCE = (
    "an mmseqs2 search of the distinct in-scope proteins against themselves "
    "(approximate: see the report's saturated, capped and recall)"
)


def _ph_attrs() -> tuple[Descriptor, ...]:
    out = []
    for side in ("src", "dst"):
        who = f"{side}'s protein as the query"
        out += [
            Descriptor(f"{side}_identity", "float64", "fraction", f"identity, {who}", _PH_SOURCE),
            Descriptor(f"{side}_q_cov", "float64", "fraction", f"query coverage, {who}", _PH_SOURCE),
            Descriptor(f"{side}_t_cov", "float64", "fraction", f"target coverage, {who}", _PH_SOURCE),
            Descriptor(f"{side}_evalue", "float64", "scalar", f"e-value, {who}", _PH_SOURCE),
            Descriptor(f"{side}_bits", "float64", "scalar", f"bit score, {who}", _PH_SOURCE),
        ]
    return tuple(out)


PROTEIN_HOMOLOGY = LayerDescriptor(
    "protein_homology",
    directed=False,
    inferred=True,
    description=(
        "the two clusters' proteins align within the e-value and cover each "
        "other (an approximate threshold graph; src is the lower cluster id); "
        "placed on each protein's deepest cluster"
    ),
    weight="the better direction's bit score",
    source=_PH_SOURCE,
    attrs=_ph_attrs(),
)


def protein_homology_layer(atlas, cluster_ids, entry, *, reused: bool = False) -> Layer:
    """``protein_homology`` from a search's cache entry
    (``protein_homology.Entry``) of the in-scope proteins; ``entry`` None
    where there are fewer than two (no pair, nothing searched)."""
    from constellation.sequencing.transcriptome.annotate.protein_homology import (
        HITS_SCHEMA,
        SearchParams,
        proteins_digest,
        recall_benchmark_for,
    )

    t, counts = _protein_heads(atlas, cluster_ids)
    heads = t.filter(pc.equal(t.column("cluster_id"), t.column("head")))
    heads = heads.sort_by("protein")
    if entry is None:
        if heads.num_rows > 1:
            raise ValueError("protein_homology: several proteins and no search")
        hits = HITS_SCHEMA.empty_table()
        prot = pa.table(
            {
                "saturated": pa.array([False] * heads.num_rows),
                "capped": pa.array([False] * heads.num_rows),
            }
        )
        record = {"params": SearchParams().to_dict(), "mmseqs": None, "key": None}
    else:
        if proteins_digest(heads) != entry.record.get("proteins_digest"):
            raise ValueError(
                f"protein_homology: cache entry {entry.path} holds other proteins "
                "than this scope's"
            )
        # Held to everything the entry says of itself, the same contract as
        # the preflight's (review of PR3a, 2026-12-13).
        prot, hits = entry.tables()
        record = entry.record
    head = heads.column("head").to_numpy()
    q = hits.column("query").to_numpy().astype(np.int64)
    s = hits.column("target").to_numpy().astype(np.int64)
    cq, cs = head[q], head[s]
    src = np.minimum(cq, cs)
    dst = np.maximum(cq, cs)
    src_query = cq == src
    cols = {"src": src, "dst": dst}
    names = ("identity", "q_cov", "t_cov", "evalue", "bits")
    for name in names:
        v = hits.column(name)
        for side, mask in (("src", src_query), ("dst", ~src_query)):
            cols[f"{side}_{name}"] = pc.if_else(
                pa.array(mask), v, pa.scalar(None, pa.float64())
            )
    rows = pa.table(cols)
    agg = rows.group_by(["src", "dst"], use_threads=False).aggregate(
        [(f"{side}_{n}", "max") for side in ("src", "dst") for n in names]
    )
    agg = agg.sort_by([("src", "ascending"), ("dst", "ascending")])
    sb = pc.fill_null(agg.column("src_bits_max"), -np.inf).to_numpy()
    db = pc.fill_null(agg.column("dst_bits_max"), -np.inf).to_numpy()
    edges = _layer_table(
        PROTEIN_HOMOLOGY,
        agg.column("src"),
        agg.column("dst"),
        np.maximum(sb, db),
        {
            f"{side}_{n}": agg.column(f"{side}_{n}_max")
            for side in ("src", "dst")
            for n in names
        },
    )
    params = record.get("params")
    sat = prot.column("saturated").to_numpy()
    cap = prot.column("capped").to_numpy()
    sat_clusters = int(np.isin(t.column("protein").to_numpy(), np.flatnonzero(sat)).sum())
    cap_clusters = int(np.isin(t.column("protein").to_numpy(), np.flatnonzero(cap)).sum())
    return Layer(
        PROTEIN_HOMOLOGY,
        edges,
        {
            **counts,
            "edges": edges.num_rows,
            "qualifying_hits": hits.num_rows,
            "saturated": int(sat.sum()),
            "saturated_clusters": sat_clusters,
            "capped": int(cap.sum()),
            "capped_clusters": cap_clusters,
            "params": params,
            "mmseqs": record.get("mmseqs"),
            "cache_entry": record.get("key"),
            "from_cache": bool(reused),
            # A reference benchmark of other proteins, offered only for the
            # same mmseqs at the same parameters; never this graph's recall.
            "recall_benchmark": recall_benchmark_for(params or {}, record.get("mmseqs")),
            "guarantee": (
                "for every protein neither saturated nor capped, every pair the "
                "prefilter proposed and the thresholds accept is an edge; pairs "
                "the k-mer prefilter never proposed may be missing"
            ),
        },
    )


__all__ = [
    "CONTAINED",
    "EQUIVALENT",
    "FAMILIES",
    "LAYER_COLUMNS",
    "Layer",
    "LayerDescriptor",
    "PROTEIN_HOMOLOGY",
    "SAME_GENE",
    "SAME_PROTEIN",
    "SHARED_READS",
    "protein_homology_layer",
    "relation_layers",
    "same_gene_layer",
    "same_protein_layer",
    "shared_reads_layer",
]
