"""Groupings on request and selections (docs/plans/explore-v2.md §3.5,
§3.6): components against ``core.graph.Network`` as the oracle, both scope
modes, equivalence layers, edge filters, identities, selections as
snapshots and their operations, neighbourhoods, and the budget."""

from __future__ import annotations

import itertools
import random

import numpy as np
import pyarrow as pa
import pytest

from constellation.core.graph.network import Network
from constellation.viz.explore import catalogue as K
from constellation.viz.explore import selections as S
from constellation.viz.explore.budget import MemoryBudget
from constellation.viz.explore.engine import Run
from constellation.viz.explore.grammar import FilterError
from constellation.viz.explore.query import QueryError, parse_query, resolve


def _col(cid, role, typ, **kw):
    return K.Column(id=cid, label=cid, role=role, owner="t", type=typ, aliases=(cid.split(".")[-1],), **kw)


CAT = K.Catalogue(
    [
        _col("index.id", K.INDEX, K.INT),
        _col("index.reads", K.INDEX, K.INT, reducer="sum"),
        _col("index.tag", K.INDEX, K.STRING),
    ]
)

_ATTRS_REL = [
    {"name": "kind", "dtype": "string", "kind": "category", "levels": ["x", "y"]},
    {"name": "n", "dtype": "int32", "kind": "count"},
]
_ATTRS_EQ = [{"name": "class_id", "dtype": "int64", "kind": "id"}]
_KEYS = itertools.count()


def _layer(src, dst, weight=None, **attrs):
    n = len(src)
    cols = {
        "src_cluster_id": pa.array(src, pa.int64()),
        "dst_cluster_id": pa.array(dst, pa.int64()),
        "weight": pa.array(weight if weight is not None else [1.0] * n, pa.float64()),
    }
    for k, v in attrs.items():
        cols[k] = pa.array(v)
    return pa.table(cols)


class Source:
    id_column = "index.id"
    reads_column = "index.reads"
    catalogue = CAT

    def __init__(self, ids, reads, tags=None, layers=None, descriptors=None):
        self.cols = {
            "index.id": pa.array(ids, pa.int64()),
            "index.reads": pa.array(reads, pa.int64()),
            "index.tag": pa.array(tags or ["t"] * len(ids)),
        }
        self.n_rows = len(ids)
        self.key = ("grouping-test", next(_KEYS))
        self._layers = layers or {}
        self._desc = descriptors or {}
        self.layer_loads = 0

    def load(self, column):
        return self.cols[column.id]

    def layers(self):
        return self._desc

    def load_layer(self, name):
        self.layer_loads += 1
        return self._layers[name]


def _rel(name, directed=False):
    return {"name": name, "family": "relation", "directed": directed, "attrs": _ATTRS_REL, "weight": "w"}


def _eq(name):
    return {"name": name, "family": "equivalence", "directed": False, "attrs": _ATTRS_EQ, "weight": "share"}


def _answer(src, body, budget=None):
    budget = budget or MemoryBudget()
    plan = resolve(parse_query(body), src.catalogue, revision="r", population="p", layers=src.layers())
    with budget.lease() as lease:
        run = Run(src, lease, budget=budget)
        if plan.group_by is not None and not plan.members:
            return plan, run.groups(plan).to_pylist(), run
        rows = run.permutation(plan)
        return plan, run.window(plan, rows).to_pylist(), run


def _groups_of(src, body):
    """{cluster id: grouping id} for every row."""
    _plan, rows, _run = _answer(src, {**body, "columns": ["query.grouping.g.id"], "window": {"limit": 5000}})
    return {r["index.id"]: r["query.grouping.g.id"] for r in rows}


# ── the oracle ────────────────────────────────────────────────────────


def _oracle(ids, reads, scope, edges, mode):
    """{id: deepest-in-scope id or None}, from Network's components over the
    undirected edges (both ends in scope under induced)."""
    in_scope = {i for i, s in zip(ids, scope) if s}
    if mode == "induced":
        edges = [(a, b) for a, b in edges if a in in_scope and b in in_scope]
    net = Network.from_edges(edges, node_ids=list(ids), directed=False)
    out = {}
    depth = dict(zip(ids, reads))
    for comp in net.connected_components():
        inside = [c for c in comp if c in in_scope]
        rep = min(inside, key=lambda c: (-depth[c], c)) if inside else None
        for c in comp:
            out[c] = rep if c in in_scope else None
    return out


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("mode", ["restrict", "induced"])
def test_relation_components_match_network(seed, mode):
    rng = random.Random(seed)
    n = 80
    ids = rng.sample(range(10**9, 10**9 + 10**6), n)
    reads = [rng.randrange(1, 6) for _ in range(n)]  # ties to the lower id
    tags = [rng.choice("ab") for _ in range(n)]
    e1 = [(rng.choice(ids), rng.choice(ids)) for _ in range(40)]
    e2 = [(rng.choice(ids), rng.choice(ids)) for _ in range(25)]
    src = Source(
        ids, reads, tags,
        layers={
            "r1": _layer(*zip(*e1), kind=["x"] * 40, n=[1] * 40),
            "r2": _layer(*zip(*e2), kind=["y"] * 25, n=[2] * 25),
        },
        descriptors={"r1": _rel("r1"), "r2": _rel("r2", directed=True)},
    )
    got = _groups_of(src, {"groupings": {"g": {"layers": ["r1", "r2"], "scope": 'tag = "a"', "mode": mode}}})
    want = _oracle(ids, reads, [t == "a" for t in tags], e1 + e2, mode)
    assert got == want


def test_restrict_and_induced_on_a_chain():
    # a - b - c with b outside the scope
    src = Source(
        [1, 2, 3, 4], [5, 9, 1, 1], ["in", "out", "in", "in"],
        layers={"r": _layer([1, 2], [2, 3], kind=["x", "x"], n=[0, 0])},
        descriptors={"r": _rel("r")},
    )
    restrict = _groups_of(src, {"groupings": {"g": {"layers": ["r"], "scope": 'tag = "in"'}}})
    induced = _groups_of(src, {"groupings": {"g": {"layers": ["r"], "scope": 'tag = "in"', "mode": "induced"}}})
    assert restrict == {1: 1, 2: None, 3: 1, 4: 4}  # b still connects a and c
    assert induced == {1: 1, 2: None, 3: 3, 4: 4}


def test_equivalence_representative_outside_the_scope():
    # class of representative 10 with members 1, 2, 3; 10 is out of scope
    star = _layer([1, 2, 3], [10, 10, 10], class_id=[7, 7, 7])
    src = Source(
        [1, 2, 3, 10, 20], [2, 4, 3, 50, 1], ["in", "in", "in", "out", "in"],
        layers={"eq": star}, descriptors={"eq": _eq("eq")},
    )
    for mode in ("restrict", "induced"):
        got = _groups_of(src, {"groupings": {"g": {"layers": ["eq"], "scope": 'tag = "in"', "mode": mode}}})
        # the class is not split: its in-scope members are one group, on the
        # deepest of them (2), never on the representative
        assert got == {1: 2, 2: 2, 3: 2, 10: None, 20: 20}, mode


def test_edge_filter_on_an_equivalence_layer_filters_membership():
    # the representative's own row has no weight: a weight filter drops it,
    # and its class still holds
    star = _layer([1, 2, 3], [10, 10, 10], weight=[0.9, 0.8, 0.1], class_id=[7, 7, 7])
    src = Source([1, 2, 3, 10], [1, 1, 1, 9], layers={"eq": star}, descriptors={"eq": _eq("eq")})
    got = _groups_of(src, {"groupings": {"g": {"layers": [{"name": "eq", "filter": "weight >= 0.5"}]}}})
    assert got == {1: 1, 2: 1, 3: 3, 10: 10}
    # the class attribute is carried by the representative's row
    got = _groups_of(src, {"groupings": {"g": {"layers": [{"name": "eq", "filter": "class_id = 7"}]}}})
    assert got == {1: 10, 2: 10, 3: 10, 10: 10}


def test_an_equivalence_layer_that_is_no_star_is_refused():
    bad = _layer([1, 2], [2, 3], class_id=[1, 1])
    src = Source([1, 2, 3], [1, 1, 1], layers={"eq": bad}, descriptors={"eq": _eq("eq")})
    with pytest.raises(Exception, match="no star"):
        _groups_of(src, {"groupings": {"g": {"layers": ["eq"]}}})


def test_edge_filters_are_checked_and_applied():
    src = Source(
        [1, 2, 3], [1, 1, 1],
        layers={"r": _layer([1, 2], [2, 3], weight=[0.2, 0.9], kind=["x", "y"], n=[1, 5])},
        descriptors={"r": _rel("r")},
    )
    assert _groups_of(src, {"groupings": {"g": {"layers": [{"name": "r", "filter": 'kind = "y"'}]}}}) == {
        1: 1, 2: 2, 3: 2,
    }
    assert _groups_of(src, {"groupings": {"g": {"layers": [{"name": "r", "filter": "n < 3"}]}}}) == {
        1: 1, 2: 1, 3: 3,
    }
    with pytest.raises(FilterError) as e:
        _groups_of(src, {"groupings": {"g": {"layers": [{"name": "r", "filter": 'kind = "z"'}]}}})
    assert e.value.field == "groupings.g.layers[0].filter"
    assert e.value.position == 0  # the atom's start


def test_columns_size_reads_and_singletons():
    src = Source(
        [5, 6, 7, 8], [3, 3, 10, 2],
        layers={"r": _layer([5], [6], kind=["x"], n=[0])}, descriptors={"r": _rel("r")},
    )
    _plan, rows, run = _answer(src, {
        "groupings": {"g": {"layers": ["r"]}},
        "columns": ["query.grouping.g.id", "query.grouping.g.size", "query.grouping.g.reads"],
        "sort": [["index.id", "ascending"]],
    })
    got = {r["index.id"]: (r["query.grouping.g.id"], r["query.grouping.g.size"], r["query.grouping.g.reads"]) for r in rows}
    assert got == {5: (5, 2, 6), 6: (5, 2, 6), 7: (7, 1, 10), 8: (8, 1, 2)}
    rep = run.reports["g"]
    assert rep["groups"] == 3 and rep["largest"][0] == {"id": 5, "size": 2, "reads": 6}


def test_group_by_a_grouping_and_its_members():
    src = Source(
        [1, 2, 3, 4], [1, 2, 3, 4],
        layers={"r": _layer([1, 3], [2, 4], kind=["x", "x"], n=[0, 0])}, descriptors={"r": _rel("r")},
    )
    body = {"groupings": {"g": {"layers": ["r"]}}, "group_by": "query.grouping.g.id"}
    _plan, groups, _run = _answer(src, body)
    assert [(g["key"], g["size"], g["reads"]) for g in groups] == [(4, 2, 7), (2, 2, 3)]
    _plan, rows, _run = _answer(src, {**body, "group_key": "2"})
    assert sorted(r["index.id"] for r in rows) == [1, 2]


def test_a_scope_naming_a_grouping_is_refused():
    src = Source([1], [1], layers={"r": _layer([], [], kind=[], n=[])}, descriptors={"r": _rel("r")})
    body = {"groupings": {
        "g": {"layers": ["r"]},
        "h": {"layers": ["r"], "scope": "index.reads > 0 and query.grouping.g.size > 1"},
    }}
    with pytest.raises(FilterError) as e:
        resolve(parse_query(body), CAT, revision="r", population="p", layers=src.layers())
    assert e.value.field == "groupings.h.scope"
    assert e.value.position == 20


@pytest.mark.parametrize(
    "groupings,field",
    [
        ({"g": {"layers": []}}, "groupings.g.layers"),
        ({"g": {"layers": ["nope"]}}, "groupings.g.layers[0]"),
        ({"g": {"layers": ["r", "r"]}}, "groupings.g.layers[1]"),
        ({"g": {"layers": ["r"], "mode": "both"}}, "groupings.g.mode"),
        ({"g": {"layers": ["r"], "extra": 1}}, "groupings.g.extra"),
        ({"bad-name": {"layers": ["r"]}}, "groupings.bad-name"),
    ],
)
def test_grouping_refusals_name_the_field(groupings, field):
    with pytest.raises(QueryError) as e:
        resolve(parse_query({"groupings": groupings}), CAT, revision="r", population="p",
                layers={"r": _rel("r")})
    assert e.value.field == field


def test_redefining_a_grouping_changes_identity_and_rows():
    src = Source(
        [1, 2, 3], [1, 1, 1],
        layers={"r": _layer([1, 2], [2, 3], weight=[0.2, 0.9], kind=["x", "x"], n=[0, 0])},
        descriptors={"r": _rel("r")},
    )

    def body(f):
        return {
            "groupings": {"g": {"layers": [{"name": "r", "filter": f}]}},
            "filter": "query.grouping.g.size > 1",
        }

    a, rows_a, _ = _answer(src, body("weight > 0.1"))
    b, rows_b, _ = _answer(src, body("weight > 0.5"))
    assert a.rows_id != b.rows_id and a.id != b.id
    assert {r["index.id"] for r in rows_a} == {1, 2, 3}
    assert {r["index.id"] for r in rows_b} == {2, 3}
    # equal definitions written differently are one digest
    c, _, _ = _answer(src, body("(weight > 0.1)"))
    assert c.rows_id == a.rows_id
    # a grouping defined and never referenced changes nothing
    plain = resolve(parse_query({}), CAT, revision="r", population="p", layers=src.layers())
    unused = resolve(parse_query({"groupings": {"g": {"layers": ["r"]}}}), CAT, revision="r",
                     population="p", layers=src.layers())
    assert plain.id == unused.id
    # referenced only as a column: the rows are the same, the query is not
    shown = resolve(parse_query({"groupings": {"g": {"layers": ["r"]}}, "columns": ["query.grouping.g.id"]}),
                    CAT, revision="r", population="p", layers=src.layers())
    assert shown.rows_id == plain.rows_id and shown.id != plain.id


def test_groupings_are_computed_once_and_layers_loaded_once():
    src = Source([1, 2], [1, 1], layers={"r": _layer([1], [2], kind=["x"], n=[0])}, descriptors={"r": _rel("r")})
    budget = MemoryBudget()
    body = {"groupings": {"g": {"layers": ["r"]}}, "columns": ["query.grouping.g.id"]}
    for offset in (0, 1):
        _answer(src, {**body, "window": {"offset": offset, "limit": 1}}, budget)
    _answer(src, {"groupings": {"h": {"layers": ["r"], "mode": "induced"}}, "columns": ["query.grouping.h.id"]}, budget)
    assert src.layer_loads == 1
    computed = [k for k in budget.computed if k[1] == "grouping"]
    assert len(computed) == 2 and all(budget.computed[k] == 1 for k in computed)


def test_distinct_groupings_stay_within_the_budget():
    rng = random.Random(3)
    n = 3000
    ids = list(range(n))
    e = [(rng.randrange(n), rng.randrange(n)) for _ in range(2000)]
    src = Source(ids, [1] * n, layers={"r": _layer(*zip(*e), kind=["x"] * 2000, n=list(range(2000)))},
                 descriptors={"r": _rel("r")})
    budget = MemoryBudget(limit=400_000)
    for k in range(40):
        body = {
            "groupings": {"g": {"layers": [{"name": "r", "filter": f"n >= {k * 37}"}]}},
            "columns": ["query.grouping.g.size"],
        }
        _answer(src, body, budget)
        assert budget.used <= budget.limit
    assert len([k for k in budget.computed if k[1] == "grouping"]) == 40


# ── selections ────────────────────────────────────────────────────────


def test_membership_digest_is_a_snapshot_of_ids_and_population():
    a = S.Selection.make([3, 1, 2, 2], "p")
    assert a.count == 3 and list(a.ids) == [1, 2, 3]
    assert a.digest == S.Selection.make([1, 2, 3], "p").digest
    # equal counts, different members
    assert a.digest != S.Selection.make([1, 2, 4], "p").digest
    # another population
    assert a.digest != S.Selection.make([1, 2, 3], "q").digest
    # an empty selection is valid, and distinct per population
    e = S.Selection.make([], "p")
    assert e.count == 0 and e.digest != S.Selection.make([], "q").digest
    # big ids are exact
    big = S.Selection.make([2**62 + 1, 2**62], "p")
    assert list(big.ids) == [2**62, 2**62 + 1]


def test_selections_filter_rows_and_are_held_by_the_run():
    src = Source([10, 20, 30, 2**60], [1, 1, 1, 1])
    budget = MemoryBudget()
    sel = S.hold(budget, S.Selection.make([20, 2**60, 99], "p"))
    empty = S.hold(budget, S.Selection.make([], "p"))
    body = {
        "selections": {"s": sel.digest, "e": {"digest": empty.digest, "population": "p", "count": 0}},
        "filter": "in set s or in set e",
    }
    plan, rows, _ = _answer(src, body, budget)
    assert sorted(r["index.id"] for r in rows) == [20, 2**60]
    assert set(plan.selections) == {"s", "e"}
    _plan, rows, _ = _answer(src, {**body, "filter": "not in set s"}, budget)
    assert sorted(r["index.id"] for r in rows) == [10, 30]
    # overlapping selections of equal count are distinct
    other = S.hold(budget, S.Selection.make([10, 20, 99], "p"))
    p1, r1, _ = _answer(src, {"selections": {"s": sel.digest}, "filter": "in set s"}, budget)
    p2, r2, _ = _answer(src, {"selections": {"s": other.digest}, "filter": "in set s"}, budget)
    assert p1.rows_id != p2.rows_id and r1 != r2


def test_unknown_and_foreign_selections_are_refused():
    src = Source([1, 2], [1, 1])
    budget = MemoryBudget()
    with pytest.raises(S.SelectionUnknown) as e:
        _answer(src, {"selections": {"s": "0" * 32}, "filter": "in set s"}, budget)
    assert e.value.status == 409 and e.value.to_json()["handle"] == "0" * 32
    foreign = S.hold(budget, S.Selection.make([1], "q"))
    with pytest.raises(S.SelectionPopulation):
        _answer(src, {"selections": {"s": foreign.digest}, "filter": "in set s"}, budget)
    mine = S.hold(budget, S.Selection.make([1], "p"))
    with pytest.raises(S.SelectionError, match="holds 1"):
        _answer(src, {"selections": {"s": {"digest": mine.digest, "count": 4}}, "filter": "in set s"}, budget)
    with pytest.raises(QueryError) as q:
        parse_query({"selections": {"s": "nothex"}})
    assert q.value.field == "selections.s"
    # a selection evicted is unknown again: the client uploads it again
    budget.set_limit(0)
    with pytest.raises(S.SelectionUnknown):
        _answer(src, {"selections": {"s": mine.digest}, "filter": "in set s"}, budget)


def test_a_scope_naming_a_selection():
    src = Source(
        [1, 2, 3], [1, 5, 1],
        layers={"r": _layer([1, 2], [2, 3], kind=["x", "x"], n=[0, 0])}, descriptors={"r": _rel("r")},
    )
    budget = MemoryBudget()
    sel = S.hold(budget, S.Selection.make([1, 3], "p"))
    body = {
        "selections": {"s": sel.digest},
        "groupings": {"g": {"layers": ["r"], "scope": "in set s", "mode": "induced"}},
        "columns": ["query.grouping.g.id"],
    }
    plan, rows, _ = _answer(src, body, budget)
    assert {r["index.id"]: r["query.grouping.g.id"] for r in rows} == {1: 1, 2: None, 3: 3}
    assert plan.groupings["g"].selections == {"s": sel.digest}
    assert plan.selections["s"].digest == sel.digest
    # another selection under the same name is another grouping
    other = S.hold(budget, S.Selection.make([1, 2, 3], "p"))
    plan2, _, _ = _answer(src, {**body, "selections": {"s": other.digest}}, budget)
    assert plan2.groupings["g"].digest != plan.groupings["g"].digest
    assert plan2.id != plan.id


def test_operations_and_mapping_by_key():
    a = S.Selection.make([1, 2, 3], "p")
    b = S.Selection.make([3, 4], "p")
    u = S.combine("union", [a, b])
    assert list(u.ids) == [1, 2, 3, 4] and u.provenance["operands"] == [a.digest, b.digest]
    assert list(S.combine("intersection", [a, b]).ids) == [3]
    assert list(S.combine("difference", [a, b]).ids) == [1, 2]
    with pytest.raises(S.SelectionPopulation):
        S.combine("union", [a, S.Selection.make([1], "q")])
    with pytest.raises(S.SelectionError):
        S.combine("xor", [a, b])
    # old ids 1, 2, 3 with keys a, b, c; new population: b on 7 and 8, c on 9
    mapped, unmatched, ambiguous = S.map_by_key(
        np.array([1, 2, 3]), np.array([b"a", b"b", b"c"]),
        np.array([7, 8, 9, 10]), np.array([b"b", b"b", b"c", b"z"]),
    )
    assert list(mapped) == [7, 8, 9] and list(unmatched) == [1] and ambiguous == 1
    added, removed = S.diff(np.array([1, 2, 3]), np.array([2, 3, 4]))
    assert list(added) == [4] and list(removed) == [1]


def test_upload_tables_round_trip():
    sel = S.Selection.make([5, 2**53 + 1], "p", {"kind": "hand"})
    ids, pop, prov = S.from_arrow(sel.to_arrow())
    assert list(ids) == [5, 2**53 + 1] and pop == "p" and prov == {"kind": "hand"}
    with pytest.raises(S.SelectionError):
        S.from_arrow(pa.table({"a": [1], "b": [2]}))
    with pytest.raises(S.SelectionError):
        S.from_arrow(pa.table({"a": ["x"]}))
    with pytest.raises(S.SelectionError):
        S.from_arrow(pa.table({"a": pa.array([1, None])}))


# ── neighbourhoods ────────────────────────────────────────────────────


def test_neighbourhood_of_a_cluster():
    src = Source(
        [1, 2, 3, 4, 10], [1] * 5,
        layers={
            "rel": _layer([1, 3], [2, 1], weight=[0.5, 0.9], kind=["x", "y"], n=[1, 2]),
            "eq": _layer([1, 2], [10, 10], class_id=[5, 5]),
        },
        descriptors={"rel": _rel("rel", directed=True), "eq": _eq("eq")},
    )
    budget = MemoryBudget()
    with budget.lease() as lease:
        run = Run(src, lease, budget=budget)
        got = {e["layer"]: e for e in run.neighbours(1)}
        rel = got["rel"]
        assert [(e["cluster_id"], e["direction"], e["weight"]) for e in rel["edges"]] == [
            (3, "in", 0.9), (2, "out", 0.5),
        ]
        assert rel["edges"][0]["attrs"] == {"kind": "y", "n": 2}
        eq = got["eq"]
        assert eq["class"] == 10 and eq["total"] == 3
        assert sorted(m["cluster_id"] for m in eq["members"]) == [1, 2]
        # the representative's own class; a cluster in no class
        assert {e["layer"]: e for e in run.neighbours(10)}["eq"]["class"] == 10
        assert {e["layer"]: e for e in run.neighbours(4)}["eq"]["class"] is None
        # limited, and said so
        small = {e["layer"]: e for e in run.neighbours(1, limit=1)}["rel"]
        assert small["truncated"] and len(small["edges"]) == 1
    assert src.layer_loads == 2


def test_eviction_during_a_request_leaves_it_correct():
    src = Source(
        [1, 2, 3], [3, 2, 1],
        layers={"r": _layer([1], [2], kind=["x"], n=[0])}, descriptors={"r": _rel("r")},
    )
    budget = MemoryBudget()
    sel = S.hold(budget, S.Selection.make([1, 2], "p"))
    body = {
        "selections": {"s": sel.digest},
        "groupings": {"g": {"layers": ["r"], "scope": "in set s"}},
        "columns": ["query.grouping.g.id"],
        "sort": [["index.id", "ascending"]],
    }
    plan = resolve(parse_query(body), CAT, revision="r", population="p", layers=src.layers())
    with budget.lease() as lease:
        run = Run(src, lease, budget=budget)
        rows = run.permutation(plan)
        run.window(plan, rows)
        budget.set_limit(0)  # everything not held by a request goes
        assert ("selection", sel.digest) in budget  # held by this request's lease
        got = run.window(plan, rows).to_pylist()
    assert [(r["index.id"], r["query.grouping.g.id"]) for r in got] == [(1, 1), (2, 1), (3, None)]
    budget.set_limit(0)
    assert ("selection", sel.digest) not in budget  # released, then evicted
