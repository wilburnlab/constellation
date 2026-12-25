"""``core.stats.fit_trace``: the trace of an iterative fit."""

from __future__ import annotations

import numpy as np
import pyarrow as pa

from constellation.core.stats.fit_trace import FIT_TRACE_TABLE, FitTrace, trace_key


def _trace(order):
    t = FitTrace("f")
    for it in order:
        t.record("em", "g", it, objective=-10.0 + it, max_rel_change=0.5 / (it + 1), mu=0.1 * it, sigma=[1.0, 2.0])
    t.solve("pi", "g", 0, "a", [0.0, 12.0 - 5e-15], residual=[1e-9, 3.0], bracket=1e-14, lower=-12.0, upper=12.0)
    t.end("em", "g", max(order), converged=True, stop_reason="tolerance")
    return t.table()


def test_a_trace_has_the_schema_and_its_rows():
    t = _trace([0, 1, 2])
    assert t.schema.equals(FIT_TRACE_TABLE, check_metadata=False)
    obj = t.filter(pa.compute.equal(t.column("parameter"), "objective"))
    assert obj.column("objective").to_pylist() == [-10.0, -9.0, -8.0]
    sig = t.filter(pa.compute.and_(pa.compute.equal(t.column("parameter"), "sigma"),
                                   pa.compute.equal(t.column("iteration"), 1)))  # fmt: skip
    assert sig.column("index").to_pylist() == [0, 1] and sig.column("value").to_pylist() == [1.0, 2.0]


def test_a_solve_records_its_residual_bracket_and_pin():
    t = _trace([0])
    a = t.filter(pa.compute.equal(t.column("parameter"), "a")).to_pylist()
    assert [r["pinned"] for r in a] == [False, True]
    assert [r["residual"] for r in a] == [1e-9, 3.0]
    end = t.filter(pa.compute.equal(t.column("parameter"), "end")).to_pylist()
    assert end[0]["converged"] is True and end[0]["stop_reason"] == "tolerance"


def test_the_key_follows_values_not_row_order():
    a, b = _trace([0, 1, 2]), _trace([2, 0, 1])
    assert trace_key(a) == trace_key(b)
    c = FitTrace("f")
    c.record("em", "g", 0, objective=-10.0, mu=np.nextafter(0.0, 1.0))
    d = FitTrace("f")
    d.record("em", "g", 0, objective=-10.0, mu=0.0)
    assert trace_key(c.table()) != trace_key(d.table())


def test_shapes_the_trace_once_refused_or_mangled():
    """Codex's review of PR B, L2: a 2-D parameter is recorded flattened, a
    solve of two values with one residual broadcasts it, and a scalar
    diagnostic given per value must have one per value."""
    import pytest

    t = FitTrace("f")
    t.record("em", "g", 0, objective=1.0, sigma=np.arange(6.0).reshape(2, 3))
    t.solve("pi", "g", 0, "a", [0.5, 11.99], residual=0.1, bracket=0.02, lower=-12.0, upper=12.0)
    tab = t.table()
    sig = tab.filter(pa.compute.equal(tab.column("parameter"), "sigma"))
    assert sig.column("value").to_pylist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    a = tab.filter(pa.compute.equal(tab.column("parameter"), "a"))
    assert a.column("residual").to_pylist() == [0.1, 0.1] and a.column("pinned").to_pylist() == [False, True]
    with pytest.raises(ValueError, match="broadcast|values for"):
        t.solve("pi", "g", 0, "b", [0.5, 0.6], residual=[0.1, 0.2, 0.3], bracket=0.02, lower=-12.0, upper=12.0)


def test_the_key_frames_its_strings():
    """L2: ("a", "bc") and ("ab", "c") as (stage, group) differ."""
    one, two = FitTrace("f"), FitTrace("f")
    one.record("a", "bc", 0, objective=1.0)
    two.record("ab", "c", 0, objective=1.0)
    assert trace_key(one.table()) != trace_key(two.table())
