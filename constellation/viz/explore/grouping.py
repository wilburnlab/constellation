"""Groupings on request (docs/plans/explore-v2.md §3.5).

A grouping is computed by the server for a query and never written. Its
definition (:class:`ResolvedGrouping`, from a query's ``groupings``) names

- the layers it uses, each with an optional **edge filter** over the
  layer's own columns (``weight`` and its attributes), in §3.4's grammar;
- a **scope**: a filter over the rows (clusters) that may name selections
  and stored columns, never a grouping;
- a **scope mode**: ``restrict`` (the default; components of the whole
  graph, then restricted to the scope, so a cluster outside it still
  connects those inside) or ``induced`` (components of the subgraph on the
  scope's clusters only).

Layers come in two families. A ``relation`` layer's edges are taken as
stored, undirected (components are weakly connected; a directed layer's
direction is ignored, and the report says so). An ``equivalence`` layer is
held as a star (``src`` a member, ``dst`` its class's representative) but
means a class: every member of one class is joined to the others through
the class itself, so excluding the representative (by an edge filter or the
scope) never splits it. An edge filter on an equivalence layer filters its
membership rows, one per member: the star's edges, and one for the
representative carrying its class's attributes and no weight.

Each grouping gives three columns, null outside the scope:
``query.grouping.<name>.id`` (the component's deepest cluster in the scope:
most reads, then the lowest id), ``.size`` and ``.reads`` (in the scope). A
cluster in no edge is its own group of one.

A definition's digest is that of its canonical form with every selection
its scope names replaced by its membership digest, so redefining a
grouping (or changing a selection it names) changes every query using it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

from constellation.viz.explore import catalogue as K
from constellation.viz.explore.filter import (
    compile_filter,
    evaluate,
    needed,
    selections_used,
)
from constellation.viz.explore.grammar import (
    MAX_CANONICAL,
    And,
    Compare,
    FilterError,
    InList,
    Node,
    Not,
    Or,
    Present,
    StateIs,
    Text,
    parse,
)

MODES = ("restrict", "induced")
FAMILIES = ("relation", "equivalence")
FIELDS = ("id", "size", "reads")
#: Groupings one query may define, at most.
MAX_GROUPINGS = 8
#: Largest components a report lists.
REPORT_LARGEST = 10
GROUPING_PREFIX = "query.grouping."
#: Layers stored as stars whose descriptor predates ``family``.
_EQUIVALENCE_BY_NAME = ("same_gene", "same_protein")


class GroupingError(ValueError):
    """A definition that cannot be used (422), naming the field."""

    def __init__(self, message: str, field: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.field = field

    def to_json(self) -> dict:
        return {"error": self.message, "field": self.field}


def family_of(name: str, descriptor: Mapping) -> str:
    """A layer's family: its descriptor's, else (a descriptor from before
    families) by its name."""
    fam = descriptor.get("family")
    if fam is None:
        fam = "equivalence" if name in _EQUIVALENCE_BY_NAME else "relation"
    if fam not in FAMILIES:
        raise GroupingError(f"layer {name}: family {fam!r} is not one of {FAMILIES}")
    return fam


def layer_catalogue(descriptor: Mapping) -> K.Catalogue:
    """The columns an edge filter may name: ``weight`` and the layer's
    attributes, each a plain (index-role) column: a null value makes every
    atom but ``is null`` false."""
    cols = [
        K.Column(
            id="weight",
            label="weight",
            role=K.INDEX,
            owner="layer",
            type=K.FLOAT,
            kind="weight",
            description=str(descriptor.get("weight", "")),
        )
    ]
    for a in descriptor.get("attrs", []):
        try:
            typ = K.logical_of_alias(a["dtype"])
        except TypeError:
            continue  # a type no filter compares
        cols.append(
            K.Column(
                id=K.column_id(a["name"]),
                label=a["name"],
                role=K.INDEX,
                owner="layer",
                type=typ,
                kind=a.get("kind", ""),
                description=a.get("description", ""),
                levels=tuple(a["levels"]) if a.get("levels") else None,
            )
        )
    return K.Catalogue(cols)


@dataclass(frozen=True)
class LayerUse:
    name: str
    family: str
    directed: bool
    filter: Node | None
    filter_text: str
    #: the layer's columns the edge filter reads
    columns: tuple[str, ...]
    catalogue: K.Catalogue = field(compare=False, repr=False)

    def canonical(self) -> dict:
        return {"name": self.name, "filter": self.filter_text}


@dataclass(frozen=True)
class ResolvedGrouping:
    name: str
    layers: tuple[LayerUse, ...]
    scope: Node | None
    scope_text: str
    mode: str
    #: the selections the scope names (name -> membership digest)
    selections: Mapping[str, str]
    digest: str

    def canonical(self) -> dict:
        return {
            "layers": [u.canonical() for u in self.layers],
            "scope": self.scope_text,
            "mode": self.mode,
        }

    def column_id(self, what: str) -> str:
        return K.column_id("query", "grouping", self.name, what)

    def columns(self) -> list[K.Column]:
        """Its three catalogue columns (role ``grouping``, owner ``query``)."""
        desc = {
            "id": "the group: its deepest cluster in the scope (most reads, then the lowest id)",
            "size": "clusters of the group in the scope",
            "reads": "reads of the group's clusters in the scope",
        }
        return [
            K.Column(
                id=self.column_id(what),
                label=f"{self.name} · {what}",
                role=K.GROUPING,
                owner="query",
                type=K.INT,
                kind="id" if what == "id" else "count",
                description=f"{desc[what]} (null outside the scope)",
                provenance="computed for this query from the atlas's layers",
                licence="constellation",
                units="reads" if what == "reads" else None,
                source=("grouping", self.name, what),
                extra={"grouping": self.name, "digest": self.digest},
            )
            for what in FIELDS
        ]


def _names_in(node: Node | None) -> list:
    """Every column name ``node`` writes (as parsed: positions kept)."""
    out = []

    def walk(n: Node) -> None:
        if isinstance(n, (And, Or)):
            for i in n.items:
                walk(i)
        elif isinstance(n, Not):
            walk(n.item)
        elif isinstance(n, (Compare, InList, Text, Present)):
            out.append(n.column)
        elif isinstance(n, StateIs):
            out.append(n.set)

    if node is not None:
        walk(node)
    return out


def _digest(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def _filter_error(exc: FilterError, where: str) -> FilterError:
    exc.field = where
    return exc


def resolve_grouping(
    name: str,
    raw,
    *,
    layers: Mapping[str, Mapping],
    catalogue: K.Catalogue,
    selections: Mapping[str, str],
) -> ResolvedGrouping:
    """A query's grouping ``name`` checked: its layers among ``layers`` (the
    revision's descriptors by name), its edge filters against each layer's
    columns, its scope against ``catalogue`` (the stored columns) and the
    query's ``selections`` (name -> membership digest)."""
    where = f"groupings.{name}"
    if not K.GROUPING_NAME.fullmatch(name):
        raise GroupingError(f"{name!r} is no grouping name ([A-Za-z_][A-Za-z0-9_]{{0,31}})", where)
    if not isinstance(raw, Mapping):
        raise GroupingError("a grouping is {layers, scope, mode}", where)
    unknown = sorted(set(raw) - {"layers", "scope", "mode"})
    if unknown:
        raise GroupingError(f"unknown field(s) {', '.join(unknown)}", f"{where}.{unknown[0]}")
    mode = raw.get("mode", "restrict")
    if mode not in MODES:
        raise GroupingError(f"a scope mode is one of {', '.join(MODES)}", f"{where}.mode")
    given = raw.get("layers")
    if not isinstance(given, list) or not given:
        raise GroupingError("a grouping uses at least one layer: [name or {name, filter}]", f"{where}.layers")
    uses: dict[str, LayerUse] = {}
    for i, item in enumerate(given):
        at = f"{where}.layers[{i}]"
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
            raise GroupingError("a layer is its name, or {name, filter}", at)
        extra = sorted(set(item) - {"name", "filter"})
        if extra:
            raise GroupingError(f"unknown field(s) {', '.join(extra)}", at)
        lname = item["name"]
        if lname not in layers:
            have = ", ".join(sorted(layers)) or "none"
            raise GroupingError(f"this revision has no layer {lname!r} (it has: {have})", at)
        if lname in uses:
            raise GroupingError(f"layer {lname} is used twice", at)
        text = item.get("filter") or ""
        if not isinstance(text, str):
            raise GroupingError("an edge filter is text", f"{at}.filter")
        desc = layers[lname]
        cat = layer_catalogue(desc)
        try:
            node, canon = compile_filter(text, cat, selections=())
        except FilterError as exc:
            raise _filter_error(exc, f"{at}.filter") from None
        uses[lname] = LayerUse(
            name=lname,
            family=family_of(lname, desc),
            directed=bool(desc.get("directed", False)),
            filter=node,
            filter_text=canon,
            columns=tuple(needed(node, cat)),
            catalogue=cat,
        )
    scope_raw = raw.get("scope") or ""
    if not isinstance(scope_raw, str):
        raise GroupingError("a scope is filter text", f"{where}.scope")
    try:
        # bounded as compile_filter bounds it (a canonical scope may be longer
        # than one written), which refuses what is past it just after
        for n in _names_in(parse(scope_raw, max_length=MAX_CANONICAL)):
            if n.text.startswith(GROUPING_PREFIX):
                raise FilterError(
                    "a grouping's scope may not name a grouping (only stored columns and selections)",
                    n.pos,
                    len(n.text),
                )
        scope, scope_text = compile_filter(scope_raw, catalogue, selections=set(selections))
    except FilterError as exc:
        raise _filter_error(exc, f"{where}.scope") from None
    used = {s: selections[s] for s in selections_used(scope)}
    ordered = tuple(uses[k] for k in sorted(uses))
    canon = {
        "layers": [u.canonical() for u in ordered],
        "scope": scope_text,
        "mode": mode,
        "selections": used,
    }
    return ResolvedGrouping(
        name=name,
        layers=ordered,
        scope=scope,
        scope_text=scope_text,
        mode=mode,
        selections=used,
        digest=_digest(canon),
    )


# ── computing ─────────────────────────────────────────────────────────


@dataclass
class Components:
    """A grouping's columns (one row per cluster, index order) and report."""

    table: pa.Table
    report: dict

    @property
    def nbytes(self) -> int:
        return int(self.table.nbytes) + 4096


def rows_of(ids: np.ndarray, cids: np.ndarray) -> np.ndarray:
    """Each of ``cids``'s row among ``ids`` (int64; -1 where it is none)."""
    order = np.argsort(ids, kind="stable")
    ordered = ids[order]
    n = ordered.size
    pos = np.searchsorted(ordered, cids)
    ok = pos < n
    pos[~ok] = 0
    if n:
        ok &= ordered[pos] == cids
    return np.where(ok, order[pos], -1).astype(np.int64)


@dataclass
class LayerIndex:
    """A layer prepared once for every grouping of it: its edges' rows (a
    relation layer), or its membership rows and their classes (an
    equivalence layer: the star's edges, then one row per representative)."""

    family: str
    #: the source end's row of each edge (membership row), -1 if no cluster
    src_row: np.ndarray
    #: relation: the other end's row; equivalence: the class's number
    dst: np.ndarray
    n_classes: int = 0
    #: equivalence: each class's first edge (its representative's attributes)
    first: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.src_row.size)

    @property
    def nbytes(self) -> int:
        return int(self.src_row.nbytes + self.dst.nbytes + (self.first.nbytes if self.first is not None else 0))

    def known(self) -> np.ndarray:
        if self.family == "relation":
            return (self.src_row >= 0) & (self.dst >= 0)
        return self.src_row >= 0


def index_layer(name: str, family: str, table: pa.Table, ids: np.ndarray) -> LayerIndex:
    """Prepare ``table`` (a layer's edges) over rows with ``ids``."""
    src = table.column("src_cluster_id").to_numpy()
    dst = table.column("dst_cluster_id").to_numpy()
    if family == "relation":
        return LayerIndex(family, rows_of(ids, src), rows_of(ids, dst))
    member = np.isin(src, dst)
    if member.any():
        raise GroupingError(
            f"layer {name} is no star: cluster {int(src[member][0])} is a member and a representative"
        )
    classes, first, cls = np.unique(dst, return_index=True, return_inverse=True)
    return LayerIndex(
        family,
        rows_of(ids, np.concatenate([src, classes])),
        np.concatenate([cls, np.arange(classes.size)]).astype(np.int64),
        n_classes=int(classes.size),
        first=first,
    )


def _membership_attrs(table: pa.Table, index: LayerIndex, columns: tuple[str, ...]) -> pa.Table:
    """An equivalence layer's membership rows' columns: the star's edges',
    then each representative's: its class's (its first edge's), no weight."""
    edges = table.select(list(columns))
    reps = edges.take(pa.array(index.first))
    if "weight" in columns:
        i = list(columns).index("weight")
        reps = reps.set_column(i, "weight", pa.nulls(reps.num_rows, reps.schema.field("weight").type))
    return pa.concat_tables([edges, reps.cast(edges.schema)])


def components(
    g: ResolvedGrouping,
    *,
    ids: np.ndarray,
    reads: np.ndarray,
    scope: np.ndarray,
    load_layer: Callable[[str], pa.Table],
    layer_index: Callable[[str, str], LayerIndex] | None = None,
    check: Callable[[], None] = lambda: None,
) -> Components:
    """The grouping ``g`` over rows with ``ids`` (cluster ids, index order),
    ``reads`` (their read counts) and ``scope`` (a boolean per row);
    ``layer_index(name, family)`` gives a layer prepared (made here if not
    given)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if layer_index is None:
        def layer_index(name, family):
            return index_layer(name, family, load_layer(name), ids)

    n = int(ids.size)
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    n_nodes = n
    layer_report: dict[str, dict] = {}
    notes: list[str] = []
    for use in g.layers:
        idx = layer_index(use.name, use.family)
        check()
        m = idx.n
        if use.filter is not None:
            table = load_layer(use.name)
            attrs = table if use.family == "relation" else _membership_attrs(table, idx, use.columns)
            keep = evaluate(use.filter, use.catalogue, lambda c: attrs.column(c), m).to_numpy(
                zero_copy_only=False
            )
        else:
            keep = np.ones(m, np.bool_)
        known = idx.known()
        rep: dict = {"family": use.family, "unknown_ids": int((~known).sum())}
        keep &= known
        s_row = idx.src_row
        if use.family == "relation":
            if g.mode == "induced":
                keep &= scope[s_row] & scope[idx.dst]
            us.append(s_row[keep])
            vs.append(idx.dst[keep])
            rep["edges"] = int(m)
            rep["kept"] = int(keep.sum())
            if use.directed:
                notes.append(f"{use.name} is directed; its edges are taken undirected (weak connectivity)")
        else:
            if g.mode == "induced":
                keep &= scope[s_row]
            # each class one node of its own past the rows: members joined
            # through it, the representative only if its own row is kept
            us.append(s_row[keep])
            vs.append(n_nodes + idx.dst[keep])
            n_nodes += idx.n_classes
            rep["members"] = int(m)
            rep["kept"] = int(keep.sum())
            rep["classes"] = idx.n_classes
        layer_report[use.name] = rep
    check()
    u = np.concatenate(us) if us else np.zeros(0, np.int64)
    v = np.concatenate(vs) if vs else np.zeros(0, np.int64)
    graph = coo_matrix((np.ones(u.size, np.int8), (u, v)), shape=(n_nodes, n_nodes)).tocsr()
    _n, labels = connected_components(graph, directed=False)
    lab = labels[:n]
    check()

    inside = np.flatnonzero(scope)
    li = lab[inside]
    r_in = reads[inside].astype(np.int64)
    id_in = ids[inside]
    n_lab = int(labels.max()) + 1 if labels.size else 0
    size = np.bincount(li, minlength=n_lab).astype(np.int64)
    total = np.zeros(n_lab, np.int64)
    np.add.at(total, li, r_in)
    most = np.full(n_lab, np.iinfo(np.int64).min, np.int64)
    np.maximum.at(most, li, r_in)
    tied = r_in == most[li]
    deepest = np.full(n_lab, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(deepest, li[tied], id_in[tied])

    mask = ~scope
    table = pa.table(
        {
            "id": pa.array(deepest[lab], pa.int64(), mask=mask),
            "size": pa.array(size[lab], pa.int64(), mask=mask),
            "reads": pa.array(total[lab], pa.int64(), mask=mask),
        }
    )
    present = np.flatnonzero(size > 0)
    order = present[np.lexsort((deepest[present], -total[present], -size[present]))]
    report = {
        "digest": g.digest,
        "mode": g.mode,
        "groups": int(present.size),
        "in_scope": int(inside.size),
        "largest": [
            {"id": int(deepest[k]), "size": int(size[k]), "reads": int(total[k])}
            for k in order[:REPORT_LARGEST]
        ],
        "layers": layer_report,
        "notes": notes,
    }
    return Components(table, report)


def scope_columns(g: ResolvedGrouping, catalogue: K.Catalogue) -> list[str]:
    return needed(g.scope, catalogue)


__all__ = [
    "Components",
    "LayerIndex",
    "index_layer",
    "rows_of",
    "FAMILIES",
    "FIELDS",
    "GroupingError",
    "LayerUse",
    "MAX_GROUPINGS",
    "MODES",
    "ResolvedGrouping",
    "components",
    "family_of",
    "layer_catalogue",
    "resolve_grouping",
    "scope_columns",
]
