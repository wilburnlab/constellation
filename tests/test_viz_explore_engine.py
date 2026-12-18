"""Answering queries (docs/plans/explore-v2.md §3.3): the permutation, its
windows, groups and a group's members, against a plain-Python reference;
and the query model's resolution and identities."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter

import numpy as np
import pyarrow as pa
import pytest

from constellation.viz.explore import catalogue as K
from constellation.viz.explore import columns as C
from constellation.viz.explore.budget import Cancel, Cancelled, MemoryBudget
from constellation.viz.explore.engine import Run
from constellation.viz.explore.grammar import FilterError
from constellation.viz.explore.query import QueryError, parse_query, resolve

STATE = "feature.a.fs__state"


def _col(cid, role, typ, **kw):
    return K.Column(id=cid, label=cid, role=role, owner="t", type=typ, aliases=(cid.split(".")[-1],), **kw)


CAT = K.Catalogue(
    [
        _col("index.id", K.INDEX, K.INT),
        _col("index.reads", K.INDEX, K.INT, reducer="sum"),
        _col("index.x", K.INDEX, K.FLOAT, reducer="max"),
        _col("index.s", K.INDEX, K.STRING, reducer="mode"),
        _col("index.cat", K.INDEX, K.STRING, levels=("zeta", "alpha", "mid")),
        _col("index.b", K.INDEX, K.BOOL, reducer="mode"),
        _col("index.d", K.INDEX, K.BINARY),
        _col(STATE, K.FEATURE_STATE, K.STRING, levels=K.STATES, feature_set="fs"),
        _col("feature.a.fs__v", K.FEATURE_VALUE, K.INT, feature_set="fs", state_column=STATE, reducer="min"),
        _col("feature.a.fs__g", K.FEATURE_VALUE, K.STRING, feature_set="fs", state_column=STATE),
        _col("quant.sample.0.count", K.QUANTITY, K.INT, reducer="sum"),
        _col("index.m", K.INDEX, K.FLOAT, reducer="mean"),
    ]
)


_KEYS = itertools.count()


class FakeSource:
    id_column = "index.id"
    reads_column = "index.reads"
    catalogue = CAT

    def __init__(self, cols: dict[str, pa.Array], encode: set[str]):
        self.cols = cols
        self.encode = encode
        self.n_rows = len(cols["index.id"])
        self.key = ("fake", next(_KEYS))  # never reused, unlike id()
        self.loads = Counter()

    def load(self, column):
        self.loads[column.id] += 1
        arr = self.cols[column.id]
        return C.encode(arr, share=1.0) if column.id in self.encode else arr


def _table(rng, n):
    def maybe(v, p=0.15):
        return None if rng.random() < p else v

    ids = rng.sample(range(10**6), n)
    states = [rng.choice(K.STATES) for _ in range(n)]
    py = {
        "index.id": ids,
        "index.reads": [rng.randrange(1, 50) for _ in range(n)],
        "index.x": [maybe(rng.choice([-1.0, 0.0, -0.0, 0.5, 2.0, 7.25, float("nan")])) for _ in range(n)],
        "index.s": [maybe(rng.choice(["a", "b", "B", "é", "ab", ""])) for _ in range(n)],
        "index.cat": [maybe(rng.choice(["zeta", "alpha", "mid", "other"])) for _ in range(n)],
        "index.b": [maybe(rng.random() < 0.5) for _ in range(n)],
        "index.d": [maybe(bytes([rng.randrange(2)])) for _ in range(n)],
        STATE: states,
        "feature.a.fs__v": [maybe(rng.randrange(-3, 4)) for _ in range(n)],
        "feature.a.fs__g": [maybe(rng.choice(["G1", "G2", "G3"])) for _ in range(n)],
        "quant.sample.0.count": [rng.choice([0, 1, 2**40]) for _ in range(n)],
        "index.m": [maybe(rng.choice([0.25, 1.0, 3.0])) for _ in range(n)],
    }
    types = {
        "index.id": pa.int64(), "index.reads": pa.int64(), "index.x": pa.float64(),
        "index.s": pa.string(), "index.cat": pa.string(), "index.b": pa.bool_(),
        "index.d": pa.binary(1), STATE: pa.string(), "feature.a.fs__v": pa.int64(),
        "feature.a.fs__g": pa.string(), "quant.sample.0.count": pa.int64(), "index.m": pa.float64(),
    }
    return py, {k: pa.array(v, types[k]) for k, v in py.items()}


# ── the reference ────────────────────────────────────────────────────


def _value(py, cid, i):
    col = CAT[cid]
    if col.role == K.FEATURE_VALUE and py[col.state_column][i] != "hit":
        return None
    return py[cid][i]


def _codes(values, col, descending):
    """(code, rank) per value: dense rank of distinct values in order, then
    NaN, then null."""
    def is_nan(v):
        return isinstance(v, float) and math.isnan(v)

    present = [v for v in values if v is not None and not is_nan(v)]
    if col is not None and col.levels is not None:
        extra = sorted({v for v in present if v not in col.levels})
        order = list(col.levels) + extra
        rank = {v: order.index(v) for v in set(present)}
        top = len(order)
    else:
        distinct = sorted(set(present))
        rank = {v: i for i, v in enumerate(distinct)}
        top = len(distinct)
    out = []
    for v in values:
        if v is None:
            out.append(10**9 + 1)
        elif is_nan(v):
            out.append(10**9)
        else:
            out.append(top - 1 - rank[v] if descending else rank[v])
    return out


def _ref_rows(py, keep, sort):
    rows = [i for i in range(len(keep)) if keep[i]]
    keyed = []
    cols = [(cid, _codes([_value(py, cid, i) for i in rows], CAT[cid], d == "descending")) for cid, d in sort]
    for j, i in enumerate(rows):
        keyed.append((tuple(c[j] for _, c in cols), py["index.id"][i], i))
    return [i for *_, i in sorted(keyed)]


def _gkey(v):
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    if isinstance(v, float) and v == 0.0:
        return 0.0
    return v


def _reduce(vals, reducer):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    nan = [v for v in vals if isinstance(v, float) and math.isnan(v)]
    nums = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    if reducer in ("max", "min"):
        if not nums:
            return float("nan")
        return max(nums) if reducer == "max" else min(nums)
    if reducer in ("sum", "mean"):
        if nan:
            return float("nan")
        return sum(nums) if reducer == "sum" else sum(nums) / len(nums)
    counts = Counter(_gkey(v) for v in vals)
    best = max(counts.values())
    tied = [v for v, c in counts.items() if c == best]
    real = [v for v in tied if v != "NaN"]
    return min(real) if real else float("nan")


def _ref_groups(py, keep, by, aggregates, gsort):
    rows = [i for i in range(len(keep)) if keep[i]]
    groups: dict = {}
    for i in rows:
        groups.setdefault(_gkey(_value(py, by, i)), []).append(i)
    out = []
    for k, members in groups.items():
        deepest = sorted(members, key=lambda i: (-py["index.reads"][i], py["index.id"][i]))[0]
        out.append(
            {
                "key": float("nan") if k == "NaN" else k,
                "size": len(members),
                "reads": sum(py["index.reads"][i] for i in members),
                "deepest": py["index.id"][deepest],
                **{c: _reduce([_value(py, c, i) for i in members], CAT[c].reducer) for c in aggregates},
            }
        )
    sort = list(gsort) or [("reads", "descending")]
    if all(f != "key" for f, _ in sort):
        sort.append(("key", "ascending"))
    cols = [_codes([g[f] for g in out], CAT[by] if f == "key" else CAT[f] if f in CAT else None, d == "descending") for f, d in sort]
    idx = sorted(range(len(out)), key=lambda j: tuple(c[j] for c in cols))
    return [out[j] for j in idx]


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b or math.isclose(a, b, rel_tol=1e-12)
    return a == b


# ── the engine against the reference ─────────────────────────────────

FILTERS = [
    "",
    "reads > 10",
    'fs is hit and fs__g != "G2"',
    'not (fs__v >= 0) or s startswith "a"',
    'cat in ["alpha", "mid"] or x is null',
]
SORTS = [
    [],
    [("index.x", "descending")],
    [("index.s", "ascending"), ("index.reads", "descending")],
    [("index.cat", "descending"), (STATE, "ascending"), ("feature.a.fs__v", "descending")],
    [("index.b", "ascending"), ("feature.a.fs__g", "descending")],
]


def _plan(src, **body):
    return resolve(parse_query(body), src.catalogue, revision="r1", population="p1")


def test_rows_sort_and_page_as_the_reference():
    rng = random.Random(1)
    budget = MemoryBudget(10**8)
    for trial in range(12):
        py, cols = _table(rng, rng.choice([1, 30, 200]))
        src = FakeSource(cols, {c for c in cols if C.is_string(cols[c].type) and rng.random() < 0.5})
        for f in FILTERS:
            for sort in SORTS:
                plan = _plan(src, filter=f, sort=[list(k) for k in sort], columns=["x", "fs__v"],
                             window={"offset": 3, "limit": 7})
                with budget.lease() as lease:
                    run = Run(src, lease, budget=budget)
                    rows = run.permutation(plan)
                    keep = run.mask(plan)
                    want = _ref_rows(py, keep, sort)
                    assert rows.tolist() == want, (f, sort)
                    win = run.window(plan, rows)
                assert win.column_names == ["index.id", "index.x", "feature.a.fs__v"]
                assert win.column("index.id").to_pylist() == [py["index.id"][i] for i in want[3:10]]
                assert win.column("feature.a.fs__v").to_pylist() == [
                    _value(py, "feature.a.fs__v", i) for i in want[3:10]
                ]


def test_groups_and_members_as_the_reference():
    rng = random.Random(2)
    budget = MemoryBudget(10**8)
    cols_asked = ["reads", "x", "s", "b", "fs__v", "quant.sample.0.count", "m", "cat"]
    for trial in range(10):
        py, cols = _table(rng, rng.choice([1, 40, 300]))
        src = FakeSource(cols, {c for c in cols if C.is_string(cols[c].type) and rng.random() < 0.5})
        for by in ("index.s", "index.cat", "feature.a.fs__g", "index.b", "index.x", "feature.a.fs__v", "index.d"):
            for gsort in ([], [("size", "descending")], [("key", "descending")], [("index.x", "ascending"), ("size", "ascending")]):
                if by == "index.x" and ("index.x", "ascending") in gsort:
                    continue  # the grouping column is the key, no aggregate
                f = rng.choice(FILTERS)
                plan = _plan(src, filter=f, group_by=by, columns=cols_asked, group_sort=[list(k) for k in gsort])
                assert plan.aggregates == tuple(
                    c for c in ("index.reads", "index.x", "index.s", "index.b", "feature.a.fs__v",
                                "quant.sample.0.count", "index.m") if c != by
                )
                with budget.lease() as lease:
                    run = Run(src, lease, budget=budget)
                    got = run.groups(plan).to_pylist()
                    keep = run.mask(plan)
                want = _ref_groups(py, keep, by, plan.aggregates, gsort)
                assert len(got) == len(want), (by, gsort)
                for g, w in zip(got, want):
                    for k in w:
                        assert _same(g[k], w[k]), (by, gsort, k, g, w)
                # each group's members: the filter and the key, sorted
                for g in got[:4]:
                    key = g["key"]
                    raw = key.hex() if isinstance(key, bytes) else ("nan" if isinstance(key, float) and math.isnan(key) else key)
                    mplan = _plan(src, filter=f, group_by=by, group_key=raw, sort=[["index.reads", "descending"]])
                    with budget.lease() as lease:
                        rows = Run(src, lease, budget=budget).permutation(mplan)
                    assert len(rows) == g["size"]
                    assert {_gkey(_value(py, by, i)) for i in rows} == {_gkey(key)}


def test_a_column_is_loaded_once_and_a_permutation_reused():
    rng = random.Random(3)
    py, cols = _table(rng, 50)
    src = FakeSource(cols, set())
    budget = MemoryBudget(10**8)
    a = _plan(src, filter="reads > 3", sort=[["x", "descending"]], columns=["s"], window={"offset": 0, "limit": 5})
    b = _plan(src, filter=" reads>3 ", sort=[["index.x", "descending"]], columns=["cat"], window={"offset": 5, "limit": 5})
    assert a.rows_id == b.rows_id and a.id != b.id
    for plan in (a, b):
        with budget.lease() as lease:
            run = Run(src, lease, budget=budget)
            run.window(plan, run.permutation(plan))
    assert budget.computed[(src.key, "rows", a.rows_id)] == 1
    assert src.loads["index.reads"] == 1 and src.loads["index.x"] == 1


def test_a_cancelled_run_stops_at_a_stage_boundary():
    rng = random.Random(4)
    py, cols = _table(rng, 50)
    src = FakeSource(cols, set())
    cancel = Cancel()
    cancel.set()
    budget = MemoryBudget(10**8)
    with budget.lease() as lease, pytest.raises(Cancelled):
        Run(src, lease, cancel, budget=budget).permutation(_plan(src, filter="reads > 3"))
    assert not src.loads


def test_a_query_needing_more_than_the_budget_is_refused():
    from constellation.viz.explore.budget import BudgetExceeded

    rng = random.Random(5)
    py, cols = _table(rng, 1000)
    src = FakeSource(cols, set())
    budget = MemoryBudget(4000)
    with budget.lease() as lease, pytest.raises(BudgetExceeded, match="column index.s needs"):
        Run(src, lease, budget=budget).permutation(_plan(src, filter='s = "a"'))


# ── the query model ──────────────────────────────────────────────────


def test_identities():
    src = FakeSource(_table(random.Random(6), 5)[1], set())
    base = dict(filter="reads > 3 and s = \"a\"", sort=[["x", "descending"]], columns=["s"])
    a = _plan(src, **base)
    assert a.filter_text == '(index.reads > 3 and index.s = "a")'
    # aliases and ids, spacing and case are one query
    b = _plan(src, filter='index.reads>3 AND index.s = "a"', sort=[["index.x", "descending"]], columns=["index.s"])
    assert a.id == b.id
    # the window and the columns are not part of the rows
    c = _plan(src, **{**base, "columns": ["cat"], "window": {"offset": 200, "limit": 50}})
    assert c.rows_id == a.rows_id and c.id != a.id
    # the sort, the filter, the revision and the population are
    assert _plan(src, **{**base, "sort": [["x", "ascending"]]}).rows_id != a.rows_id
    assert _plan(src, **{**base, "filter": "reads > 4"}).rows_id != a.rows_id
    other = resolve(parse_query(base), CAT, revision="r2", population="p1")
    assert other.rows_id != a.rows_id
    # a group's members are other rows than the list
    m = _plan(src, **base, group_by="s", group_key="a")
    assert m.rows_id != a.rows_id
    assert _plan(src, **base, group_by="s", group_key=None).rows_id != m.rows_id
    # groups depend on the aggregated columns and the group order, not the sort
    g1 = _plan(src, filter="reads > 3", group_by="s", columns=["reads"])
    g2 = _plan(src, filter="reads > 3", group_by="s", columns=["reads"], sort=[["x", "ascending"]])
    g3 = _plan(src, filter="reads > 3", group_by="s", columns=["reads", "x"])
    assert g1.groups_id == g2.groups_id != g3.groups_id


@pytest.mark.parametrize(
    "body,field",
    [
        ({"columns": ["nope"]}, "columns[0]"),
        ({"sort": [["d", "ascending"]]}, "sort[0]"),
        ({"sort": [["x", "up"]]}, "sort[0]"),
        ({"sort": [["x", "ascending"], ["index.x", "descending"]]}, "sort[1]"),
        ({"sort": [["x", "ascending"]] * 4}, "sort"),
        ({"window": {"limit": 5001}}, "limit"),
        ({"window": {"offset": -1}}, "offset"),
        ({"semantics": 2}, "semantics"),
        ({"bogus": 1}, "bogus"),
        ({"group_sort": [["size", "ascending"]]}, "group_by"),
        ({"group_by": "s", "group_sort": [["x", "ascending"]]}, "group_sort[0]"),
        ({"group_by": "reads", "group_key": "abc"}, "group_key"),
        ({"group_by": "reads", "group_key": 1.5}, "group_key"),
        ({"population": "other"}, "population"),
        ({"groupings": {"g": {}}}, "groupings.g.layers"),
    ],
)
def test_refusals_name_the_field(body, field):
    with pytest.raises(QueryError) as e:
        resolve(parse_query(body), CAT, revision="r1", population="p1")
    assert e.value.field == field


def test_filter_errors_keep_their_position():
    with pytest.raises(FilterError) as e:
        resolve(parse_query({"filter": "reads > 1 and nope = 2"}), CAT, revision="r", population="p")
    assert e.value.position == 14
    with pytest.raises(FilterError, match="no selection"):
        resolve(parse_query({"filter": "in set s1"}), CAT, revision="r", population="p")


def test_group_keys_from_json_are_exact():
    src = FakeSource(_table(random.Random(7), 5)[1], set())
    big = 2**60 + 1
    assert _plan(src, group_by="reads", group_key=str(big)).group_key == big
    assert _plan(src, group_by="reads", group_key=3).group_key == 3
    assert _plan(src, group_by="d", group_key="01").group_key == b"\x01"
    assert np.isnan(_plan(src, group_by="x", group_key="nan").group_key)


def test_cold_columns_are_loaded_together_where_the_source_can():
    rng = random.Random(8)
    py, cols = _table(rng, 30)

    class Batched(FakeSource):
        def __init__(self, *a):
            super().__init__(*a)
            self.batches = []

        def load_many(self, columns):
            self.batches.append([c.id for c in columns])
            return [self.cols[c.id] for c in columns]

    src = Batched(cols, set())
    budget = MemoryBudget(10**8)
    plan = _plan(src, filter="fs__v > 0", sort=[["s", "ascending"]], columns=["x", "fs__g"])
    with budget.lease() as lease:
        run = Run(src, lease, budget=budget)
        need = run.needs(plan)
        assert need == [STATE, "feature.a.fs__v", "index.id", "index.s", "index.x", "feature.a.fs__g"]
        run.prefetch(need)
        run.window(plan, run.permutation(plan))
    assert src.batches == [need] and not src.loads  # nothing loaded one by one
    # a group table reads its key and aggregates, not the list's columns
    gplan = _plan(src, group_by="cat", columns=["reads", "s", "d"], sort=[["x", "ascending"]])
    with budget.lease() as lease:
        assert Run(src, lease, budget=budget).needs(gplan) == [
            "index.id", "index.cat", "index.reads", "index.s"
        ]
    with budget.lease() as lease:
        Run(src, lease, budget=budget).prefetch(need)
    assert len(src.batches) == 1  # warm: nothing read again
