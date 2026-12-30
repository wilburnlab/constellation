"""``viz.explore.columns``: dictionary-level string operations give the
rows the plain column gives (docs/plans/explore-v2.md §3.3.2, P0's gate)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.viz.explore import columns as C

ALPHABET = ["", "a", "ab", "abc", "b", "B", "ä", "ü x", "zz", "a\"b", "α", "αβ"]


def _random(seed: int, n: int = 400) -> pa.Array:
    rng = np.random.default_rng(seed)
    vals = [None if rng.random() < 0.2 else ALPHABET[int(rng.integers(len(ALPHABET)))] for _ in range(n)]
    return pa.array(vals, pa.string())


@pytest.mark.parametrize("seed", range(8))
def test_every_operator_agrees_with_the_plain_column(seed) -> None:
    col = _random(seed)
    enc = C.encode(col)
    assert C.is_dictionary(enc)
    probes = ALPHABET + ["absent"]
    for v in probes:
        assert C.equal(enc, v).equals(C.equal(col, v))
        for op in ("=", "!=", "<", "<=", ">", ">="):
            assert C.compare(enc, op, v).equals(C.compare(col, op, v)), (op, v)
        assert C.contains(enc, v[:1] or "a").equals(C.contains(col, v[:1] or "a"))
        assert C.startswith(enc, v).equals(C.startswith(col, v))
    assert C.isin(enc, probes[:5]).equals(C.isin(col, probes[:5]))
    assert C.isin(enc, ["absent"]).equals(C.isin(col, ["absent"]))
    for m in (C.equal(enc, "a"), C.compare(enc, "!=", "a"), C.contains(enc, "b")):
        assert m.null_count == 0
    # A null value matches nothing, != included.
    nulls = pc.is_null(col).to_numpy(zero_copy_only=False)
    assert not C.compare(enc, "!=", "a").to_numpy(zero_copy_only=False)[nulls].any()


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("descending", [False, True])
def test_a_rank_key_sorts_as_the_values(seed, descending) -> None:
    col = _random(seed, 300)
    ids = pa.array(np.arange(300)[::-1].copy(), pa.int64())
    order = "descending" if descending else "ascending"

    def sort(v):
        return pc.sort_indices(
            pa.table({"v": v, "id": ids}),
            sort_keys=[("v", order), ("id", "ascending")],
            null_placement="at_end",
        )

    assert sort(C.rank_key(C.encode(col))).equals(sort(col))


def test_a_column_of_many_distinct_values_stays_plain() -> None:
    col = pa.array([f"v{i}" for i in range(100)])
    assert not C.is_dictionary(C.encode(col))
    few = pa.array(["a", "b"] * 50)
    assert C.is_dictionary(C.encode(few))
    # numbers are held as they are
    assert C.encode(pa.array([1, 2, 3])).type == pa.int64()


def test_chunks_with_their_own_dictionaries_are_unified() -> None:
    a = pa.array(["x", "y", "x"]).dictionary_encode()
    b = pa.array(["z", "x"]).dictionary_encode()
    one = C.single(pa.chunked_array([a, b]))
    assert one.to_pylist() == ["x", "y", "x", "z", "x"]
    assert C.equal(C.encode(one), "x").to_pylist() == [True, False, True, False, True]


def test_an_all_null_or_empty_column() -> None:
    empty = pa.array([], pa.string())
    assert len(C.equal(C.encode(empty), "a")) == 0
    nulls = pa.array([None, None, None, None, None], pa.string())
    enc = C.encode(nulls)
    assert C.contains(enc, "a").to_pylist() == [False] * 5
    assert C.rank_key(enc).null_count == 5 if C.is_dictionary(enc) else True
