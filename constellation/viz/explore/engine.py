"""Answering a resolved query (docs/plans/explore-v2.md §3.3.2–§3.3.4).

Generic over a :class:`Source`: what a modality offers for one revision
(its catalogue, its row count, its columns by id). Everything derived goes
through the process's :data:`~constellation.viz.explore.budget.BUDGET`,
keyed by the source and the part of the query's identity it depends on:

- a column, by ``(source, "column", id)``, loaded on first use (heavy);
- a permutation (the rows a list or a group's members show, in order), by
  ``(source, "rows", plan.rows_id)``;
- a group table, by ``(source, "groups", plan.groups_id)`` (heavy);
- a layer's edges, by ``(source, "layer", name)`` (heavy), and its
  adjacency for neighbourhoods by ``(source, "adjacency", name)``;
- a grouping's columns, by ``(source, "grouping", digest)`` (heavy);
- a selection's rows, by ``(source, "members", digest)``, beside the
  selection itself (``("selection", digest)``, uploaded or made).

A :class:`Run` answers one plan: it reads the plan's catalogue (the
revision's columns and those of the query's groupings), and the selections
the plan references are held by its lease for as long as it runs.

**Sort.** Up to three keys, each ascending or descending, then the row's
id ascending. Nulls sort last whatever the direction, and a float NaN
after every number, before the nulls. A column with declared levels (a
state column: C7's order) sorts in their order. A feature value sorts as
null where its set is not ``hit``, as the filter sees it.

**Groups.** One row per value of the grouping column over the filtered
rows (null is a group: no value, or no hit), with its size, the sum of its
reads, its deepest row (most reads, then lowest id) and, for each listed
column that declares a reducer (``sum``, ``max``, ``min``, ``mean``,
``mode``), that reduction over the group's values: nulls (and values of no
hit) skipped; ``max`` and ``min`` skip NaN too (a group of NaN only is
NaN), while ``sum`` and ``mean`` give NaN as IEEE does; ``mode`` ties to the
lowest value. ``-0.0`` and ``0.0`` are one key and one value. Groups sort by ``key``, ``size``, ``reads`` or an
aggregate; by ``reads`` descending when none is given; then by key.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.viz.explore import catalogue as K
from constellation.viz.explore import columns as C
from constellation.viz.explore import grouping as G
from constellation.viz.explore import selections as S
from constellation.viz.explore.budget import BUDGET, NEVER, Cancel, Lease, MemoryBudget
from constellation.viz.explore.filter import evaluate, needed
from constellation.viz.explore.query import Plan

REDUCERS = ("sum", "max", "min", "mean", "mode")
#: Cold columns read together (in one read of their file), at most.
PREFETCH_BATCH = 8


class Source(Protocol):
    key: Hashable
    catalogue: K.Catalogue
    n_rows: int
    #: the catalogue id of each row's identity (ascending: the last sort key)
    id_column: str
    #: the catalogue id of each row's read count (a group's reads), if any
    reads_column: str | None

    def load(self, column: K.Column) -> pa.Array: ...

    # optional: ``load_many(columns) -> list[pa.Array]``, several at once
    # (cheaper than one by one where the source reads them from one file);
    # ``layers() -> {name: descriptor}`` and ``load_layer(name) -> pa.Table``
    # (``src_cluster_id``, ``dst_cluster_id``, ``weight`` and the layer's
    # attributes), the layers groupings are built from


def _held_bytes(source, column: K.Column, arr: pa.Array) -> int:
    """What a loaded column adds to the budget: the source may say (a view
    of something it already counts adds nothing)."""
    fn = getattr(source, "held_bytes", None)
    return int(fn(column, arr)) if fn is not None else C.nbytes(arr)


def _released(arr: pa.Array) -> pa.Array:
    pa.default_memory_pool().release_unused()
    return arr


class Run:
    """One request's work: its source, its lease on what it reads, its
    cancellation token."""

    def __init__(self, source: Source, lease: Lease, cancel: Cancel = NEVER,
                 budget: MemoryBudget = BUDGET) -> None:
        self.source = source
        self.lease = lease
        self.cancel = cancel
        self.budget = budget
        self.plan: Plan | None = None
        #: each grouping computed for this run's plan: its report, by name
        self.reports: dict[str, dict] = {}

    # ── the plan ─────────────────────────────────────────────────────

    def use(self, plan: Plan) -> Run:
        """Answer ``plan``: read its catalogue, and hold (by this run's
        lease) every selection it references, each checked against the
        revision. Raises ``SelectionUnknown`` for a handle not held."""
        if self.plan is plan:
            return self
        self.plan = plan
        for name, ref in plan.selections.items():
            sel = S.held(self.budget, ref.digest, self.lease, field=f"selections.{name}")
            S.check_ref(ref, sel, plan.population, field=f"selections.{name}")
        return self

    @property
    def catalogue(self) -> K.Catalogue:
        if self.plan is not None and self.plan.catalogue is not None:
            return self.plan.catalogue
        return self.source.catalogue

    def _grouping_column(self, col: K.Column) -> tuple[str, str] | None:
        if col.role == K.GROUPING and col.source[:1] == ("grouping",):
            return col.source[1], col.source[2]
        return None

    def column(self, cid: str) -> pa.Array:
        col = self.catalogue[cid]
        gc = self._grouping_column(col)
        if gc is not None:
            return self.grouping(self.plan.groupings[gc[0]]).table.column(gc[1]).combine_chunks()
        return self.budget.get(
            (self.source.key, "column", cid),
            lambda: _released(C.single(self.source.load(col))),
            lambda arr: _held_bytes(self.source, col, arr),
            self.lease,
            what=f"column {cid}",
            heavy=True,
            cancel=self.cancel,
        )

    def needs(self, plan: Plan) -> list[str]:
        """Every stored column answering ``plan`` reads, the state columns
        gating its feature values included, and those the groupings it
        references read (their scopes, the id and reads)."""
        self.use(plan)
        cat = self.catalogue
        ids = [*plan.filter_columns, self.source.id_column]
        if plan.group_by is not None and not plan.members:
            # a group table reads its key and aggregates, not the list's columns
            ids += [plan.group_by, *plan.aggregates]
            if self.source.reads_column:
                ids.append(self.source.reads_column)
        else:
            ids += [c for c, _ in plan.sort]
            if plan.members:
                ids.append(plan.group_by)
            ids += plan.columns
        out = []
        groupings = set()
        for cid in ids:
            col = cat[cid]
            gc = self._grouping_column(col)
            if gc is not None:
                groupings.add(gc[0])
                continue
            if col.role == K.FEATURE_VALUE:
                out.append(col.state_column)
            out.append(cid)
        for name in sorted(groupings):
            g = plan.groupings[name]
            out += [*needed(g.scope, self.source.catalogue), self.source.id_column]
            if self.source.reads_column:
                out.append(self.source.reads_column)
        return list(dict.fromkeys(out))

    def prefetch(self, cids: list[str]) -> None:
        """Load the cold ones of ``cids`` together, where the source can
        (one read rather than one per column), then admit each."""
        many = getattr(self.source, "load_many", None)
        cold = [
            c for c in dict.fromkeys(cids)
            if c in self.source.catalogue and (self.source.key, "column", c) not in self.budget
        ]
        if many is None or len(cold) < 2:
            return
        cat = self.source.catalogue
        for i in range(0, len(cold), PREFETCH_BATCH):
            part = cold[i : i + PREFETCH_BATCH]
            loaded = self.budget.heavy(lambda part=part: many([cat[c] for c in part]), self.cancel)
            for cid, arr in zip(part, loaded):
                col = cat[cid]
                self.budget.get(
                    (self.source.key, "column", cid),
                    lambda arr=arr: C.single(arr),
                    lambda a, col=col: _held_bytes(self.source, col, a),
                    self.lease,
                    what=f"column {cid}",
                    cancel=self.cancel,
                )
            del loaded
            # what a batch read plain is given back, or the allocator keeps it
            # (P0: 2.9 GB resident against 2.0 GB of columns held)
            pa.default_memory_pool().release_unused()
            self.cancel.check()

    def hit(self, col: K.Column) -> np.ndarray | None:
        """Where a feature value's set is ``hit`` (None for other roles):
        made once per state column and kept beside it."""
        if col.role != K.FEATURE_VALUE:
            return None
        state = col.state_column
        return self.budget.get(
            (self.source.key, "hit", state),
            lambda: C.equal(self.column(state), "hit").to_numpy(zero_copy_only=False),
            lambda a: a.nbytes,
            self.lease,
            what=f"where {state} is hit",
            cancel=self.cancel,
        )

    # ── rows ─────────────────────────────────────────────────────────

    def members(self, name: str) -> pa.Array:
        """Selection ``name`` of the plan as a boolean per row."""
        ref = self.plan.selections[name]
        return pa.array(self._members(ref.digest, f"selections.{name}"))

    def _members(self, digest: str, field: str = "") -> np.ndarray:
        sel = S.held(self.budget, digest, self.lease, field=field)
        return self.budget.get(
            (self.source.key, "members", digest),
            lambda: S.members(
                sel.ids, self.column(self.source.id_column).to_numpy(zero_copy_only=False)
            ),
            lambda a: a.nbytes,
            self.lease,
            what=f"the rows of selection {digest}",
            cancel=self.cancel,
        )

    def _evaluate(self, node, cat: K.Catalogue, columns) -> np.ndarray:
        for cid in columns:  # loaded (and counted) before evaluating
            self.column(cid)
            self.cancel.check()
        out = evaluate(node, cat, self.column, self.source.n_rows, members=self.members)
        return out.to_numpy(zero_copy_only=False)

    def mask(self, plan: Plan) -> np.ndarray:
        self.use(plan)
        keep = self._evaluate(plan.filter, self.catalogue, plan.filter_columns)
        if plan.members:
            keep = keep & self._key_mask(plan)
        return keep

    def ids(self, plan: Plan) -> np.ndarray:
        """The ids of every row ``plan`` keeps (its filter; a group's
        members when it names one), sorted: what a selection snapshots."""
        keep = self.mask(plan)
        ids = self.column(self.source.id_column).to_numpy(zero_copy_only=False)
        return np.sort(ids[keep])

    def _key_mask(self, plan: Plan) -> np.ndarray:
        col = self.catalogue[plan.group_by]
        arr = C.plain(self.column(col.id))
        hit = self.hit(col)
        valid = arr.is_valid().to_numpy(zero_copy_only=False)
        if hit is not None:
            valid = valid & hit
        v = plan.group_key
        if v is None:
            return ~valid
        if isinstance(v, float) and v != v:
            nan = pc.fill_null(pc.is_nan(arr), False).to_numpy(zero_copy_only=False)
            return valid & nan
        if isinstance(v, bytes) and pa.types.is_fixed_size_binary(arr.type) and len(v) != arr.type.byte_width:
            return np.zeros(len(arr), np.bool_)
        if col.type == K.FLOAT:
            v = float(v)
        eq = C.equal(arr, v).to_numpy(zero_copy_only=False)
        return valid & eq

    def sort_keys(self, cid: str, descending: bool, rows: np.ndarray | None = None) -> list[np.ndarray]:
        col = self.catalogue[cid]
        arr = self.column(cid)
        hit = self.hit(col)
        if rows is not None and len(rows) < len(arr):
            arr = arr.take(pa.array(rows))
            hit = hit[rows] if hit is not None else None
        return sort_keys(arr, col, descending, hit)

    def permutation(self, plan: Plan) -> np.ndarray:
        self.use(plan)

        def make() -> np.ndarray:
            keep = self.mask(plan)
            self.cancel.check()
            rows = np.flatnonzero(keep)
            ids = self.column(self.source.id_column).to_numpy(zero_copy_only=False)[rows]
            keys = [ids]
            for cid, d in reversed(plan.sort):
                keys.extend(self.sort_keys(cid, d == "descending", rows))
                self.cancel.check()
            return rows[np.lexsort(keys)] if len(keys) > 1 else rows[np.argsort(ids, kind="stable")]

        return self.budget.get(
            (self.source.key, "rows", plan.rows_id),
            make,
            lambda a: a.nbytes,
            self.lease,
            what="this query's rows",
            cancel=self.cancel,
        )

    def window(self, plan: Plan, rows: np.ndarray) -> pa.Table:
        """The plan's window of ``rows`` (a permutation): the row id and every
        asked column, plain, a feature value null where its set is not hit."""
        q = plan.query
        take = pa.array(rows[q.offset : q.offset + q.limit])
        names = [self.source.id_column, *[c for c in plan.columns if c != self.source.id_column]]
        arrays = []
        for cid in names:
            col = self.catalogue[cid]
            arr = C.plain(self.column(cid).take(take))
            hit = self.hit(col)
            if hit is not None:
                arr = pc.if_else(pa.array(hit[take.to_numpy()]), arr, pa.nulls(len(arr), arr.type))
            arrays.append(arr)
            self.cancel.check()
        return pa.table(arrays, names=names)

    # ── groups ───────────────────────────────────────────────────────

    def groups(self, plan: Plan) -> pa.Table:
        self.use(plan)

        def make() -> pa.Table:
            return self._groups(plan)

        return self.budget.get(
            (self.source.key, "groups", plan.groups_id),
            make,
            lambda t: t.nbytes,
            self.lease,
            what="this query's groups",
            heavy=True,
            cancel=self.cancel,
        )

    def _groups(self, plan: Plan) -> pa.Table:
        cat = self.catalogue
        keep = self.mask(plan)
        every = bool(keep.all())
        rows = np.flatnonzero(keep)
        self.cancel.check()

        def at(arr):  # the kept rows (all of them: no copy)
            if every:
                return arr
            return arr.take(pa.array(rows)) if isinstance(arr, pa.Array) else arr[rows]

        gcol = cat[plan.group_by]
        key = at(C.plain(self.column(gcol.id)))
        hit = self.hit(gcol)
        if hit is not None:
            key = pc.if_else(pa.array(at(hit)), key, pa.nulls(len(key), key.type))
        if pa.types.is_floating(key.type):
            key = _one_zero(key)
        enc = pc.dictionary_encode(key.cast(pa.int8()) if pa.types.is_boolean(key.type) else key)
        gid = enc.indices.to_numpy(zero_copy_only=False)
        n_groups = len(enc.dictionary) + (1 if enc.null_count else 0)
        gid = np.where(enc.is_valid().to_numpy(zero_copy_only=False), gid, len(enc.dictionary)).astype(np.int64)
        keys = enc.dictionary.cast(key.type) if pa.types.is_boolean(key.type) else enc.dictionary
        if enc.null_count:
            keys = pa.concat_arrays([keys, pa.nulls(1, keys.type)])
        size = np.bincount(gid, minlength=n_groups).astype(np.int64)
        ids = at(self.column(self.source.id_column).to_numpy(zero_copy_only=False))
        if self.source.reads_column:
            reads_all = self.column(self.source.reads_column)
            reads = at(pc.fill_null(reads_all, 0).to_numpy(zero_copy_only=False).astype(np.int64))
        else:
            reads = np.zeros(len(rows), np.int64)
        total = np.zeros(n_groups, np.int64)
        np.add.at(total, gid, reads)
        # the deepest: most reads, then the lowest id
        most = np.full(n_groups, np.iinfo(np.int64).min, np.int64)
        np.maximum.at(most, gid, reads)
        tied = reads == most[gid]
        deepest = np.full(n_groups, np.iinfo(np.int64).max, np.int64)
        np.minimum.at(deepest, gid[tied], ids[tied])
        self.cancel.check()

        cols = {"key": keys, "size": pa.array(size), "reads": pa.array(total), "deepest": pa.array(deepest)}
        for cid in plan.aggregates:
            col = cat[cid]
            vals = at(C.plain(self.column(cid)))
            h = self.hit(col)
            if h is not None:
                vals = pc.if_else(pa.array(at(h)), vals, pa.nulls(len(vals), vals.type))
            cols[cid] = reduce(vals, gid, n_groups, col.reducer)
            self.cancel.check()
        table = pa.table(cols)

        # order: the asked keys, then the key ascending
        sort = list(plan.group_sort) or [("reads", "descending")]
        sort = [*sort, ("key", "ascending")] if all(f != "key" for f, _ in sort) else sort
        okeys = [np.arange(n_groups)]
        for field, d in reversed(sort):
            col = gcol if field == "key" else cat[field] if field in cat else None
            okeys.extend(sort_keys(table.column(field).combine_chunks(), col, d == "descending", None))
        return table.take(pa.array(np.lexsort(okeys)))


    # ── layers and groupings ─────────────────────────────────────────

    def layers(self) -> dict:
        fn = getattr(self.source, "layers", None)
        return dict(fn()) if fn is not None else {}

    def layer(self, name: str) -> pa.Table:
        """A layer's edges (every column), loaded once."""

        def make() -> pa.Table:
            t = self.source.load_layer(name)
            return t.combine_chunks()

        return self.budget.get(
            (self.source.key, "layer", name),
            make,
            lambda t: t.nbytes,
            self.lease,
            what=f"layer {name}",
            heavy=True,
            cancel=self.cancel,
        )

    def grouping(self, g: G.ResolvedGrouping) -> G.Components:
        """A grouping's columns and report, computed once per definition."""

        def make() -> G.Components:
            cat = self.source.catalogue
            scope = (
                self._evaluate(g.scope, cat, needed(g.scope, cat))
                if g.scope is not None
                else np.ones(self.source.n_rows, np.bool_)
            )
            ids = self.column(self.source.id_column).to_numpy(zero_copy_only=False)
            if self.source.reads_column:
                reads = pc.fill_null(self.column(self.source.reads_column), 0).to_numpy(
                    zero_copy_only=False
                )
            else:
                reads = np.zeros(ids.size, np.int64)
            self.cancel.check()
            return G.components(
                g, ids=ids, reads=reads, scope=scope, load_layer=self.layer,
                layer_index=self.layer_index, check=self.cancel.check,
            )

        got = self.budget.get(
            (self.source.key, "grouping", g.digest),
            make,
            lambda c: c.nbytes,
            self.lease,
            what=f"grouping {g.name}",
            heavy=True,
            cancel=self.cancel,
        )
        self.reports[g.name] = got.report
        return got

    def layer_index(self, name: str, family: str) -> G.LayerIndex:
        """A layer prepared for groupings (its edges' rows), made once."""

        def make() -> G.LayerIndex:
            ids = self.column(self.source.id_column).to_numpy(zero_copy_only=False)
            return G.index_layer(name, family, self.layer(name), ids)

        return self.budget.get(
            (self.source.key, "layer-index", name),
            make,
            lambda i: i.nbytes,
            self.lease,
            what=f"layer {name}'s rows",
            heavy=True,
            cancel=self.cancel,
        )

    def adjacency(self, name: str) -> dict:
        """A layer's edges indexed by each end (sorted positions), built
        once: a cluster's edges are two binary searches."""

        def make() -> dict:
            t = self.layer(name)
            src = t.column("src_cluster_id").to_numpy()
            dst = t.column("dst_cluster_id").to_numpy()
            by_src = np.argsort(src, kind="stable")
            by_dst = np.argsort(dst, kind="stable")
            return {
                "by_src": by_src,
                "src": src[by_src],
                "by_dst": by_dst,
                "dst": dst[by_dst],
            }

        return self.budget.get(
            (self.source.key, "adjacency", name),
            make,
            lambda a: sum(v.nbytes for v in a.values()),
            self.lease,
            what=f"layer {name}'s adjacency",
            cancel=self.cancel,
        )

    def neighbours(self, cluster_id: int, *, limit: int = 200) -> list[dict]:
        """One cluster's edges in every layer (§3.5's neighbourhood): for a
        relation layer its edges, each with the other end, its direction
        (``out``, ``in``, or ``both`` for an undirected layer), weight and
        attributes, heaviest first; for an equivalence layer its class (the
        representative) and the class's members. At most ``limit`` each."""
        out = []
        for name, desc in sorted(self.layers().items()):
            fam = G.family_of(name, desc)
            adj = self.adjacency(name)
            t = self.layer(name)
            lo, hi = np.searchsorted(adj["src"], [cluster_id, cluster_id + 1])
            out_rows = adj["by_src"][lo:hi]
            lo, hi = np.searchsorted(adj["dst"], [cluster_id, cluster_id + 1])
            in_rows = adj["by_dst"][lo:hi]
            attrs = [a["name"] for a in desc.get("attrs", []) if a["name"] in t.column_names]
            entry: dict = {
                "layer": name,
                "family": fam,
                "directed": bool(desc.get("directed", False)),
            }
            if fam == "equivalence":
                if out_rows.size:  # a member: its class is its edge's dst
                    rep = int(t.column("dst_cluster_id")[int(out_rows[0])].as_py())
                elif in_rows.size:  # the representative
                    rep = int(cluster_id)
                else:
                    rep = None
                entry["class"] = rep
                if rep is None:
                    entry.update(members=[], total=0, truncated=False)
                else:
                    lo, hi = np.searchsorted(adj["dst"], [rep, rep + 1])
                    rows = adj["by_dst"][lo:hi]
                    entry.update(_edges(t, rows, "src_cluster_id", "member", attrs, limit, key="members"))
                    entry["total"] += 1  # the representative itself
                out.append(entry)
                continue
            directed = entry["directed"]
            got_out = _edges(t, out_rows, "dst_cluster_id", "out" if directed else "both", attrs, None)
            got_in = _edges(t, in_rows, "src_cluster_id", "in" if directed else "both", attrs, None)
            edges = sorted(got_out["edges"] + got_in["edges"], key=_heaviest)
            entry["total"] = len(edges)
            entry["truncated"] = len(edges) > limit
            entry["edges"] = edges[:limit]
            out.append(entry)
            self.cancel.check()
        return out


def _heaviest(e: dict) -> tuple:
    """Heaviest first (no weight, or NaN, last), then by the other end."""
    w = e["weight"]
    missing = w is None or w != w
    return (missing, 0.0 if missing else -w, e["cluster_id"])


def _edges(t: pa.Table, rows: np.ndarray, other: str, direction: str, attrs: list[str],
           limit: int | None, *, key: str = "edges") -> dict:
    sub = t.take(pa.array(rows, pa.int64())) if rows.size else t.slice(0, 0)
    weight = sub.column("weight").to_pylist()
    ids = sub.column(other).to_pylist()
    att = {a: sub.column(a).to_pylist() for a in attrs}
    edges = [
        {
            "cluster_id": int(ids[i]),
            "direction": direction,
            "weight": weight[i],
            "attrs": {a: (v.hex() if isinstance(v, bytes) else v) for a, v in ((a, att[a][i]) for a in attrs)},
        }
        for i in range(len(ids))
    ]
    edges.sort(key=_heaviest)
    total = len(edges)
    if limit is not None:
        return {key: edges[:limit], "total": total, "truncated": total > limit}
    return {key: edges, "total": total}


def sort_keys(arr: pa.Array, col: K.Column | None, descending: bool, hit: np.ndarray | None) -> list[np.ndarray]:
    """``np.lexsort`` keys, least significant first, sorting ``arr`` in
    ``col``'s order: a value key (reversed if descending), then a flag (0 a
    value, 1 NaN, 2 null or no hit) that outranks it, so NaN and null come
    last whatever the direction."""
    flag = np.where(arr.is_valid().to_numpy(zero_copy_only=False), 0, 2).astype(np.int8)
    if hit is not None:
        flag[~hit] = 2
    levels = col.levels if col is not None else None
    typ = arr.type.value_type if pa.types.is_dictionary(arr.type) else arr.type
    if levels is not None:
        plain = C.plain(arr)
        idx = pc.index_in(plain, value_set=pa.array(list(levels), plain.type))
        value = pc.fill_null(idx, 0).to_numpy(zero_copy_only=False).astype(np.int64)
        # a value among no level sorts after the levels, by its own order
        extra = pc.is_null(idx).to_numpy(zero_copy_only=False) & (flag == 0)
        if extra.any():
            other = C.rank_key(C.encode(plain, share=1.0))
            other = pc.fill_null(other, 0).to_numpy(zero_copy_only=False).astype(np.int64)
            value = np.where(extra, len(levels) + other, value)
    elif (
        pa.types.is_string(typ)
        or pa.types.is_large_string(typ)
        or pa.types.is_binary(typ)
        or pa.types.is_fixed_size_binary(typ)
        or pa.types.is_large_binary(typ)
    ):  # binary: a group's key, ordered by its bytes
        enc = arr if pa.types.is_dictionary(arr.type) else pc.dictionary_encode(arr)
        value = pc.fill_null(C.rank_key(enc), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    elif pa.types.is_boolean(typ):
        value = pc.fill_null(arr, False).to_numpy(zero_copy_only=False).astype(np.int64)
    elif pa.types.is_floating(typ):
        value = pc.fill_null(arr.cast(pa.float64()), 0.0).to_numpy(zero_copy_only=False)
        nan = np.isnan(value)
        flag[nan & (flag == 0)] = 1
        value = np.where(flag == 0, -value if descending else value, 0.0)
        return [value, flag] if flag.any() else [value]
    else:
        value = pc.fill_null(arr, 0).to_numpy(zero_copy_only=False)
        value = value.astype(np.uint64 if value.dtype.kind == "u" else np.int64)
    value = ~value if descending else value  # ~v = -v - 1: no overflow
    if not flag.any():
        return [value]
    # rows of one flag past 0 tie here, falling to the next key
    return [np.where(flag == 0, value, value.dtype.type(0)), flag]


def reduce(vals: pa.Array, gid: np.ndarray, n_groups: int, reducer: str) -> pa.Array:
    """``reducer`` of ``vals`` within each group (nulls skipped; a group
    with no value is null)."""
    if reducer not in REDUCERS:
        return pa.nulls(n_groups, vals.type)
    nan_groups = None
    if pa.types.is_floating(vals.type):
        vals = _one_zero(vals)
        if reducer in ("max", "min"):
            # NaN is skipped (Arrow gives -inf / inf for a group of NaN only)
            nan = pc.fill_null(pc.is_nan(vals), False)
            nan_groups = np.zeros(n_groups, np.bool_)
            nan_groups[gid[nan.to_numpy(zero_copy_only=False)]] = True
            vals = pc.if_else(nan, pa.nulls(len(vals), vals.type), vals)
    t = pa.table({"g": pa.array(gid), "v": vals})
    if reducer == "mode":
        counted = t.filter(pc.is_valid(t.column("v"))).group_by(["g", "v"]).aggregate([("g", "count")])
        sort_v = counted.column("v")
        if pa.types.is_boolean(sort_v.type):
            sort_v = sort_v.cast(pa.int8())
        ranked = counted.append_column("_r", sort_v).sort_by(
            [("g", "ascending"), ("g_count", "descending"), ("_r", "ascending")]
        )
        g = ranked.column("g").to_numpy()
        first = np.ones(len(g), np.bool_)
        first[1:] = g[1:] != g[:-1]
        got = ranked.filter(pa.array(first))
        pos, values = got.column("g").to_numpy(), got.column("v")
    else:
        got = t.group_by("g").aggregate([("v", reducer)])
        got = got.filter(pc.is_valid(got.column(f"v_{reducer}")))
        pos, values = got.column("g").to_numpy(), got.column(f"v_{reducer}")
    out_type = pa.float64() if reducer == "mean" else vals.type
    values = values.cast(out_type)
    full = pa.nulls(n_groups, out_type)
    idx = np.full(n_groups, -1, np.int64)
    idx[pos] = np.arange(len(pos))
    if len(pos):
        taken = values.combine_chunks().take(pa.array(np.where(idx >= 0, idx, 0)))
        out = pc.if_else(pa.array(idx >= 0), taken, full)
    else:
        out = full
    if nan_groups is not None:  # a group of NaN (and nulls) only is NaN
        only_nan = nan_groups & (idx < 0)
        if only_nan.any():
            out = pc.if_else(pa.array(only_nan), pa.scalar(float("nan"), out_type), out)
    return out


def _one_zero(arr: pa.Array) -> pa.Array:
    """``-0.0`` as ``0.0``: one value when grouped or counted (``=`` holds
    them equal; Arrow's hashing does not)."""
    zero = pc.fill_null(pc.equal(arr, pa.scalar(0.0, arr.type)), False)
    return pc.if_else(zero, pa.scalar(0.0, arr.type), arr)


__all__ = ["REDUCERS", "Run", "Source", "reduce", "sort_keys"]
