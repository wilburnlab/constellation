"""The filter's checks and its truth table (docs/plans/explore-v2.md §3.4).

The oracle below implements the truth table row by row in plain Python,
without Arrow and without the evaluator's code; random tables (every role,
every state, nullable hits, dictionary and plain columns) and random
expressions are evaluated by both and must agree."""

from __future__ import annotations

import math
import random

import pyarrow as pa
import pytest

from constellation.viz.explore import catalogue as K
from constellation.viz.explore import columns as C
from constellation.viz.explore.filter import check, compile_filter, evaluate, needed, selections_used
from constellation.viz.explore.grammar import (
    And,
    Binary,
    Compare,
    FilterError,
    InList,
    Member,
    Not,
    Or,
    Present,
    StateIs,
    Text,
    canonical,
    parse,
)

STATE = "feature.ann.hom__state"
REASON = "feature.ann.hom__reason"


def _catalogue() -> K.Catalogue:
    def col(cid, role, typ, **kw):
        return K.Column(id=cid, label=cid, role=role, owner="t", type=typ, **kw)

    return K.Catalogue(
        [
            col("index.n", K.INDEX, K.INT, aliases=("n",)),
            col("index.f", K.INDEX, K.FLOAT, aliases=("f",)),
            col("index.f32", K.INDEX, K.FLOAT, aliases=("f32",)),
            col("index.s", K.INDEX, K.STRING, aliases=("s",)),
            col("index.cat", K.INDEX, K.STRING, aliases=("cat",), levels=("red", "green", "blue")),
            col("index.b", K.INDEX, K.BOOL, aliases=("b",)),
            col("index.d", K.INDEX, K.BINARY, aliases=("d",), extra={"byte_width": 2}),
            col(STATE, K.FEATURE_STATE, K.STRING, levels=K.STATES, feature_set="hom", aliases=("hom__state",)),
            col(REASON, K.FEATURE_REASON, K.STRING, feature_set="hom", aliases=("hom__reason",)),
            col("feature.ann.hom__identity", K.FEATURE_VALUE, K.FLOAT, feature_set="hom",
                state_column=STATE, aliases=("hom__identity",)),
            col("feature.ann.hom__target", K.FEATURE_VALUE, K.STRING, feature_set="hom",
                state_column=STATE, aliases=("hom__target",)),
            col("feature.ann.hom__rank", K.FEATURE_VALUE, K.INT, feature_set="hom",
                state_column=STATE, aliases=("hom__rank",)),
            col("quant.sample.0.count", K.QUANTITY, K.INT, aliases=("count",)),
            col("stage.grouping-g.group", K.GROUPING, K.INT, aliases=("group",)),
            # an alias two columns share
            col("index.dup1", K.INDEX, K.INT, aliases=("dup",)),
            col("index.dup2", K.INDEX, K.INT, aliases=("dup",)),
        ]
    )


CAT = _catalogue()


# ── checks ───────────────────────────────────────────────────────────


def test_names_resolve_to_ids():
    node, text = compile_filter('n > 3 and hom__target contains "P" and hom is hit', CAT)
    assert text == (
        '(index.n > 3 and feature.ann.hom__target contains "P" and feature.ann.hom__state is hit)'
    )
    # the canonical text compiles to itself
    assert compile_filter(text, CAT)[1] == text
    assert needed(node, CAT) == ["index.n", STATE, "feature.ann.hom__target"]
    assert compile_filter("", CAT) == (None, "")


def test_a_state_column_or_its_set():
    a = compile_filter("hom is refused", CAT)[1]
    b = compile_filter(f"{STATE} is refused", CAT)[1]
    assert a == b == f"{STATE} is refused"


@pytest.mark.parametrize(
    "text,pos,match",
    [
        ('n = "3"', 0, "compare it with a number"),
        ("s = 3", 0, "compare it with a string"),
        ("n = true", 0, "compare it with a number"),
        ("b = 1", 0, "true or false"),
        ("b < true", 0, "only = and !="),
        ('n contains "3"', 0, "takes a string column"),
        ('cat = "purple"', 0, "not a level"),
        ('cat in ["red", "purple"]', 0, "not a level"),
        ('d < x"0000"', 0, "only = and !="),
        ('d = x"00"', 0, "2 bytes"),
        ('d contains "a"', 0, "takes a string column"),
        ("n = 1 and nope = 2", 10, "no column 'nope'"),
        ("dup = 1", 0, "names several columns"),
        ("nope is hit", 0, "no feature set"),
        ("n is hit", 0, "no feature set's state"),
        ('hom__state = "maybe"', 0, "not a level"),
        ("in set mine", 7, "no selection"),
    ],
)
def test_type_errors_say_where(text, pos, match):
    with pytest.raises(FilterError, match=match) as e:
        compile_filter(text, CAT)
    assert e.value.position == pos


def test_selections_are_named_by_the_query():
    node, text = compile_filter("in set mine or in set other", CAT, selections={"mine", "other"})
    assert text == "(in set mine or in set other)"
    assert selections_used(node) == ["mine", "other"]


# ── the table, worked ────────────────────────────────────────────────

#            0      1         2        3         4               5
STATES_ = ["hit", "hit", "no_hit", "refused", "failed", "not_in_scope"]
IDENT = [0.9, None, None, None, 0.2, None]  # row 4: a value under a non-hit state
REASONS = [None, None, None, "too long", "length unknown", "length"]
TARGET = ["P1", "P2", None, None, None, None]
N = [1, None, 3, 4, 5, 6]


def _worked():
    cols = {
        STATE: pa.array(STATES_),
        "feature.ann.hom__identity": pa.array(IDENT, pa.float64()),
        REASON: pa.array(REASONS),
        "feature.ann.hom__target": pa.array(TARGET),
        "index.n": pa.array(N, pa.int64()),
    }
    return lambda cid: cols[cid]


def _rows(text, **kw):
    node, _ = compile_filter(text, CAT, **kw)
    out = evaluate(node, CAT, _worked(), 6, **kw.get("ev", {}))
    assert out.null_count == 0
    return [i for i, v in enumerate(out.to_pylist()) if v]


def test_truth_table_worked():
    # a feature value exists only on a hit
    assert _rows("hom__identity >= 0.1") == [0]
    assert _rows("hom__identity is null") == [1]
    assert _rows("hom__identity is not null") == [0]
    # everything but the hits below 0.5 (row 4 holds 0.2 under "failed": no hit)
    assert _rows("not (hom__identity < 0.5)") == [0, 1, 2, 3, 4, 5]
    assert _rows("not (hom__identity > 0.5)") == [1, 2, 3, 4, 5]
    # != and not (=) differ where the value is null or the set not hit
    assert _rows('hom__target != "P1"') == [1]
    assert _rows('not (hom__target = "P1")') == [1, 2, 3, 4, 5]
    # reasons are not gated
    assert _rows('hom__reason contains "length"') == [4, 5]
    assert _rows("hom__reason is null") == [0, 1, 2]
    # states
    assert _rows("hom is no_hit or hom is failed") == [2, 4]
    assert _rows('hom__state in ["refused", "not_in_scope"]') == [3, 5]
    # an index column's null
    assert _rows("n != 1") == [2, 3, 4, 5]
    assert _rows("not (n = 1)") == [1, 2, 3, 4, 5]
    assert _rows("n is null") == [1]
    assert _rows("") == [0, 1, 2, 3, 4, 5]


def test_integer_columns_against_any_number_exactly():
    big = 2**53 + 1
    vals = [big, big - 1, -5, 0, None, 2**63 - 1]
    arr = pa.array(vals, pa.int64())

    def rows(text):
        node, _ = compile_filter(text, CAT)
        out = evaluate(node, CAT, lambda c: arr, len(vals)).to_pylist()
        return [i for i, v in enumerate(out) if v]

    assert rows(f"n = {big}") == [0]
    assert rows(f"n = {float(big)}") == [1]  # 2^53 + 1 is no float: float(big) == 2^53
    assert rows(f"n > {float(2**53)}") == [0, 5]
    assert rows("n < -4.5") == [2]
    assert rows("n <= -4.5") == [2]
    assert rows("n > -5.5") == [0, 1, 2, 3, 5]
    assert rows("n = 0.5") == []
    assert rows("n != 0.5") == [0, 1, 2, 3, 5]
    assert rows(f"n < {2**70}") == [0, 1, 2, 3, 5]
    assert rows(f"n > {2**70}") == []
    assert rows(f"n > {-(2**70)}") == [0, 1, 2, 3, 5]
    assert rows(f"n in [0.0, 1.5, {2**64}, -5]") == [2, 3]


def test_float_columns_against_any_number_exactly():
    vals = [float(2**53), 0.0, -0.0, None, float("nan"), 1e308]
    arr = pa.array(vals, pa.float64())

    def rows(text, a=arr):
        node, _ = compile_filter(text, CAT)
        out = evaluate(node, CAT, lambda c: a, len(vals)).to_pylist()
        return [i for i, v in enumerate(out) if v]

    big = 2**53 + 1
    assert rows(f"f = {big}") == []
    assert rows(f"f != {big}") == [0, 1, 2, 4, 5]  # NaN != anything, as IEEE
    assert rows(f"f < {big}") == [0, 1, 2]
    assert rows(f"f >= {big}") == [5]
    assert rows(f"f < {2**1100}") == [0, 1, 2, 5]
    assert rows(f"f > {-(2**1100)}") == [0, 1, 2, 5]
    assert rows("f in [-0.0]") == [1, 2]
    assert rows("f in [0]") == [1, 2]
    assert rows(f"f in [{big}, 1.5]") == []
    # a float32 column is compared in float64: 0.1 is not narrowed into it
    f32 = pa.array([0.1, 0.5], pa.float32())
    assert rows("f32 = 0.1", f32) == []
    assert rows("f32 = 0.5", f32) == [1]
    assert rows("f32 < 0.1", f32) == []


# ── the oracle ───────────────────────────────────────────────────────


def _cmp(a, op, b) -> bool:
    if op == "=":
        return a == b
    if op == "!=":
        return a != b
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    return a >= b


def _lit(v):
    return v.value if isinstance(v, Binary) else v


def oracle(node, catalogue, rows: list[dict], selections: dict[str, set[int]]) -> list[bool]:
    """§3.4's truth table, one row at a time."""

    def atom(n, row) -> bool:
        col = catalogue[n.column]
        if col.role == K.FEATURE_VALUE and row[col.state_column] != "hit":
            return False
        x = row[n.column]
        if isinstance(n, Present):
            return (x is not None) if n.negate else (x is None)
        if x is None:
            return False
        if isinstance(n, Compare):
            return _cmp(x, n.op, _lit(n.value))
        if isinstance(n, InList):
            return any(x == _lit(v) for v in n.values)
        if isinstance(n, Text):
            return (n.value in x) if n.op == "contains" else x.startswith(n.value)
        raise TypeError(n)

    def ev(n, i, row) -> bool:
        if isinstance(n, And):
            return all(ev(m, i, row) for m in n.items)
        if isinstance(n, Or):
            return any(ev(m, i, row) for m in n.items)
        if isinstance(n, Not):
            return not ev(n.item, i, row)
        if isinstance(n, StateIs):
            return row[n.set] == n.state
        if isinstance(n, Member):
            return i in selections[n.name]
        return atom(n, row)

    if node is None:
        return [True] * len(rows)
    return [ev(node, i, row) for i, row in enumerate(rows)]


_STRINGS = ["", "a", "ab", "abc", "b", "B", "é", "ée", "😀", "a😀", "P12", "P1", "\x00"]


def _random_table(rng, n):
    """Python rows, and Arrow columns holding them (by id)."""
    rows = [dict() for _ in range(n)]

    def put(cid, values, typ):
        for r, v in zip(rows, values):
            r[cid] = v
        return pa.array(values, typ)

    def maybe(v, p=0.2):
        return None if rng.random() < p else v

    cols = {}
    small = [-3, -1, 0, 1, 2, 2**53 + 1, -(2**63), 2**63 - 1]
    cols["index.n"] = put("index.n", [maybe(rng.choice(small)) for _ in range(n)], pa.int64())
    floats = [-1.5, 0.0, -0.0, 0.25, 2.0, 1e300, float("nan"), float("inf")]
    cols["index.f"] = put("index.f", [maybe(rng.choice(floats)) for _ in range(n)], pa.float64())
    f32 = [-1.5, 0.0, -0.0, 0.25, 0.1, 16777217.0, float("nan")]
    cols["index.f32"] = put(
        "index.f32",
        [maybe(float(pa.scalar(rng.choice(f32), pa.float32()).as_py())) for _ in range(n)],
        pa.float32(),
    )
    cols["index.s"] = put("index.s", [maybe(rng.choice(_STRINGS)) for _ in range(n)], pa.string())
    cols["index.cat"] = put("index.cat", [maybe(rng.choice(["red", "green", "blue"])) for _ in range(n)], pa.string())
    cols["index.b"] = put("index.b", [maybe(rng.random() < 0.5) for _ in range(n)], pa.bool_())
    cols["index.d"] = put(
        "index.d", [maybe(bytes([rng.randrange(3), rng.randrange(3)])) for _ in range(n)], pa.binary(2)
    )
    states = [rng.choice(K.STATES) for _ in range(n)]
    cols[STATE] = put(STATE, states, pa.string())
    reasons = [
        rng.choice(["too long", "length", "X in sequence", ""]) if s in ("refused", "failed", "not_in_scope") else None
        for s in states
    ]
    cols[REASON] = put(REASON, reasons, pa.string())
    # values: nullable when hit, and (as stored) anything under another state
    cols["feature.ann.hom__identity"] = put(
        "feature.ann.hom__identity", [maybe(rng.choice(floats), 0.3) for _ in range(n)], pa.float64()
    )
    cols["feature.ann.hom__target"] = put(
        "feature.ann.hom__target", [maybe(rng.choice(_STRINGS), 0.3) for _ in range(n)], pa.string()
    )
    cols["feature.ann.hom__rank"] = put(
        "feature.ann.hom__rank", [maybe(rng.choice(small), 0.3) for _ in range(n)], pa.int64()
    )
    cols["quant.sample.0.count"] = put(
        "quant.sample.0.count", [rng.choice([0, 1, 5, 2**24 + 3]) for _ in range(n)], pa.int64()
    )
    cols["stage.grouping-g.group"] = put(
        "stage.grouping-g.group", [maybe(rng.randrange(4)) for _ in range(n)], pa.int64()
    )
    for c in ("index.dup1", "index.dup2"):
        cols[c] = put(c, [maybe(rng.randrange(3)) for _ in range(n)], pa.int64())
    return rows, cols


_TYPED = {
    K.INT: lambda rng: rng.choice([-3, 0, 1, 2, 2**53 + 1, 2**63 - 1, 2**70, -(2**64), 0.5, -2.5, 1e300, 2.0**53]),
    K.FLOAT: lambda rng: rng.choice(
        [-1.5, 0.0, -0.0, 0, 0.25, 0.1, 2, 1e300, -1, 2**70, 1.7e308, 2**53 + 1, -(2**1100), 16777217]
    ),
    K.STRING: lambda rng: rng.choice(_STRINGS),
    K.BOOL: lambda rng: rng.random() < 0.5,
    K.BINARY: lambda rng: Binary(bytes([rng.randrange(3), rng.randrange(3)])),
}


def _random_atom(rng, cat: K.Catalogue, selections):
    ids = [c for c in cat.columns if not c.startswith("index.dup")]
    k = rng.randrange(10)
    if k == 0:
        return StateIs(0, STATE, rng.choice(K.STATES))
    if k == 1 and selections:
        return Member(0, rng.choice(sorted(selections)))
    cid = rng.choice(ids)
    col = cat[cid]

    def lit():
        if col.levels is not None:
            return rng.choice(col.levels)
        return _TYPED[col.type](rng)

    if k == 2:
        return Present(0, cid, rng.random() < 0.5)
    if k == 3:
        return InList(0, cid, tuple(lit() for _ in range(rng.randint(1, 4))))
    if k == 4 and col.type == K.STRING:
        return Text(0, cid, rng.choice(["contains", "startswith"]), rng.choice(_STRINGS))
    ops = ("=", "!=") if col.type in (K.BOOL, K.BINARY) else ("=", "!=", "<", "<=", ">", ">=")
    return Compare(0, cid, rng.choice(ops), lit())


def _random_expr(rng, cat, selections, depth=0):
    if depth < 3 and rng.random() < 0.5:
        k = rng.randrange(3)
        if k == 0:
            return Not(0, _random_expr(rng, cat, selections, depth + 1))
        items = tuple(_random_expr(rng, cat, selections, depth + 1) for _ in range(rng.randint(2, 3)))
        return (And if k == 1 else Or)(0, items)
    return _random_atom(rng, cat, selections)


def test_the_evaluator_agrees_with_the_oracle():
    rng = random.Random(20261214)
    checked = 0
    for trial in range(60):
        n = rng.choice([1, 7, 40])
        rows, cols = _random_table(rng, n)
        # dictionary-encode some string columns (share 1: always), keep others plain
        held = {
            cid: (C.encode(arr, share=1.0) if C.is_string(arr.type) and rng.random() < 0.5 else arr)
            for cid, arr in cols.items()
        }
        sel = {"mine": {i for i in range(n) if rng.random() < 0.4}}
        mem = {"mine": pa.array([i in sel["mine"] for i in range(n)])}
        for _ in range(60):
            expr = _random_expr(rng, CAT, sel)
            text = canonical(expr)
            node, canon = compile_filter(text, CAT, selections=sel)
            assert canon == canonical(node)
            want = oracle(node, CAT, rows, sel)
            got = evaluate(node, CAT, lambda c: held[c], n, members=lambda s: mem[s])
            assert got.null_count == 0
            assert got.to_pylist() == want, (text, [r for r in rows])
            # the canonical text, read back, filters the same rows
            again, _ = compile_filter(canon, CAT, selections=sel)
            assert again == node
            checked += 1
    assert checked == 3600


def test_the_oracle_is_not_the_evaluator():
    # one case the oracle decides by Python's own exact int / float compare
    rows = [{"index.n": 2**53 + 1}]
    node = check(parse(f"index.n > {float(2**53)}"), CAT)
    assert oracle(node, CAT, rows, {}) == [True]
    assert math.isnan(float("nan"))


# ── on an atlas: its catalogue, its columns as Explore holds them ─────


def test_filters_on_the_fixture_atlas_agree_with_the_oracle(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from _explore_fixtures import explore_atlas

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.viz.modalities.transcriptome.explore.atlas import AtlasExplore

    fx = explore_atlas(tmp_path)
    ex = AtlasExplore(open_atlas(fx.atlas_dir))
    cat = ex.catalogue
    n = ex.n_rows
    held = {c.id: ex.read(c) for c in cat}
    assert any(pa.types.is_dictionary(a.type) for a in held.values())
    rows = [{cid: held[cid][i].as_py() for cid in held} for i in range(n)]

    # worked: the fixture's states sit at clusters 10–13 of every set
    node, text = compile_filter("homology.swissprot is refused", cat)
    got = evaluate(node, cat, held.__getitem__, n).to_pylist()
    assert got == oracle(node, cat, rows, {}) and sum(got) >= 1
    node, text = compile_filter("homology.swissprot__identity >= 0", cat)
    assert text.startswith("feature.annotation.homology.swissprot__identity >= 0")

    rng = random.Random(3)
    ids = [c.id for c in cat if c.type != K.BINARY or c.extra.get("byte_width")]
    for _ in range(1500):
        cid = rng.choice(ids)
        col = cat[cid]
        seen = [v for v in held[cid].to_pylist() if v is not None and v == v]
        if col.role == K.FEATURE_STATE or (col.levels and rng.random() < 0.5):
            lit = rng.choice(col.levels)
        elif seen and rng.random() < 0.8:
            lit = rng.choice(seen)
            lit = Binary(lit) if col.type == K.BINARY else lit
        elif col.type == K.BINARY:
            continue  # a digest literal of another width is refused by the check
        else:
            lit = _TYPED[col.type](rng)
        if col.levels and isinstance(lit, str) and lit not in col.levels:
            continue
        k = rng.randrange(4)
        if k == 0:
            atom = Present(0, cid, rng.random() < 0.5)
        elif k == 1 and col.type == K.STRING and isinstance(lit, str):
            atom = Text(0, cid, rng.choice(["contains", "startswith"]), lit[: rng.randrange(len(lit) + 1)])
        else:
            ops = ("=", "!=") if col.type in (K.BOOL, K.BINARY) else ("=", "!=", "<", "<=", ">", ">=")
            atom = Compare(0, cid, rng.choice(ops), lit)
        expr = Not(0, atom) if rng.random() < 0.3 else atom
        node, _ = compile_filter(canonical(expr), cat)
        got = evaluate(node, cat, held.__getitem__, n).to_pylist()
        assert got == oracle(node, cat, rows, {}), canonical(expr)
