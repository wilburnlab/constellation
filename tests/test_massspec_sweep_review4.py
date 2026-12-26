"""Codex's fourth review of §1.5 (``docs/plans/sweep.md``, "Decisions after
Codex's fourth review"): one test per finding, each from Codex's own probe
(``/var/tmp/ladder-codex/r15d-*/probes``), each failing on 5f2948d but
``l21[float64]``, a control (it passes before). The examples are Codex's, on the third review's fixture: ``x`` is PEPTIDEK 2+
M0, the MS1 scans at 0 and 10 s identical, the MS2 scan between them at 5
s, its window [x − 2, x + 8]."""

from __future__ import annotations

import json
import mmap
import os
import pickle
import runpy
import shutil
import sys
import tracemalloc
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_windows as w
from test_massspec_sweep_review import _PLAN, _X, _scans, _share
from constellation.massspec.bundle import peak_paths
from constellation.massspec.mz_axis import save_mz_axis
from constellation.massspec.sweep import engine, kernel, windows
from constellation.massspec.sweep.engine import SweepSettings, run_identity, sweep
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.reduce import Ledger, QuerySummaryReducer
from constellation.massspec.sweep.rules import AnyWithin
from constellation.massspec.sweep.shadows import ShadowSettings, exposure, shadow_cells

_ROOT = Path(__file__).resolve().parents[1]


def _runs(tmp_path, *units, prefix="run"):
    """Bundles of Codex's run: a point at x holding ``units`` of 100."""
    return [w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, float(u), 100.0 - u]), f"{prefix}{i}")
            for i, u in enumerate(units)]  # fmt: skip


def _replace_points(into: Path, source: Path) -> None:
    for a, b in zip(peak_paths(into), peak_paths(source), strict=True):
        shutil.copyfile(b, a)


# ── High ──────────────────────────────────────────────────────────────


def test_h15_points_rewritten_through_a_memory_mapping_are_another_run(tmp_path):
    """Peak parts written through a writable mapping keep every field of
    their stat, and the process's cache of identities gave the new points
    the old identity: the old totals were joined to them, 21 over 22. The
    identity is read afresh, so the old totals are refused and new ones are
    the new run's (21/21 = 1), with one worker and with two."""
    a, b = _runs(tmp_path, 22, 21, prefix="map")
    files = peak_paths(a)
    assert [f.stat().st_size for f in files] == [f.stat().st_size for f in peak_paths(b)]
    fds = [os.open(f, os.O_RDWR) for f in files]
    maps = [mmap.mmap(fd, 0) for fd in fds]
    try:
        for m in maps:
            m[:] = m[:]
        old = w.window_totals(a)
        for m, f in zip(maps, peak_paths(b), strict=True):
            m[:] = f.read_bytes()
            m.flush()
        assert run_identity(a) == run_identity(b) != old.source
        for workers in (1, 2):
            with pytest.raises(ValueError, match="another run"):
                _share(a, totals=old, workers=workers, work_dir=tmp_path / f"work{workers}")
        fresh = w.window_totals(a)
        assert fresh.source == run_identity(b)
        r = _share(a, totals=fresh)
        assert (r["own_prev"], r["total_prev"], r["purity"]) == (21.0, 21.0, pytest.approx(1.0))
    finally:
        for m in maps:
            m.close()
        for fd in fds:
            os.close(fd)


def test_h16_totals_of_points_replaced_while_they_are_summed_are_refused_and_not_kept(tmp_path):
    """The peaks are replaced after the run is hashed and before its totals
    are summed: the totals of the new points were kept under the old run's
    key, and found there by a later sweep of it once it was put back (22
    over its 21). They are refused, and nothing is kept."""
    a, b, orig = _runs(tmp_path, 21, 22, 21)
    real = windows._assemble

    def racing(bundle, *args, **kw):
        _replace_points(a, b)
        return real(bundle, *args, **kw)

    with patch.object(windows, "_assemble", racing), pytest.raises(ValueError, match="changed during"):
        w.window_totals(a)
    assert not list((a / "window_totals").glob("*/totals.parquet"))
    _replace_points(a, orig)
    r = _share(a, totals=w.window_totals(a))
    assert (r["own_prev"], r["total_prev"], r["purity"]) == (21.0, 21.0, pytest.approx(1.0))


@pytest.mark.parametrize("workers", [1, 2])
def test_h16_a_sweep_whose_points_were_replaced_after_its_parent_read_them_is_refused(tmp_path, workers):
    """Replaced after the parent hashes the run and before the workers read
    it: the sweep returned the new run's points under the old run's
    identity (22/21, clipped). It reads the files again before it returns,
    refuses, and leaves no directory of its own behind."""
    a, b = _runs(tmp_path, 21, 22)
    totals = w.window_totals(a)
    real = engine.run_identity
    state = {"replaced": False}

    def racing(path, **kw):
        identity = real(path, **kw)
        if not state["replaced"]:
            _replace_points(a, b)
            state["replaced"] = True
        return identity

    work = tmp_path / "work"
    with patch.object(engine, "run_identity", racing), pytest.raises(ValueError, match="changed during"):
        _share(a, totals=totals, workers=workers, work_dir=work)
    assert state["replaced"]
    assert not list(work.glob("sweep-*"))


def test_h17_crowded_shadow_positions_gather_each_interval_once(tmp_path):
    """N channels share 500 Th in a scan of N points, all within the
    tolerance of their one hit position (+4): each position's points were
    gathered on their own, N² (5.3 / 18.7 / 69.3 MB at N = 500 / 1,000 /
    2,000) for N rows of output. An interval is gathered once, its points a
    bounded batch at a time."""
    peaks = {}
    for n in (500, 2000):
        mz = np.linspace(504.001, 504.003, n)
        tracemalloc.start()
        cell, count, intensity, hits = shadow_cells(mz, np.arange(n, dtype=float), np.array([0, n]), np.array([0]),
                                                    np.full(n, 500.0), np.ones(n), np.zeros(n, np.int64),
                                                    np.arange(n), ShadowSettings(), finite=True)  # fmt: skip
        peaks[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert cell.size == n and set(count.tolist()) == {1}
        assert set(intensity.tolist()) == {float(n - 1)}
    assert peaks[2000] < 6 * peaks[500], peaks


def test_h17_the_interval_maximum_is_a_brute_force_maximum_under_any_budget():
    from constellation.massspec.sweep.shadows import _interval_max

    rng = np.random.default_rng(4)
    values = rng.normal(size=300)
    values[rng.integers(0, 300, 30)] = np.nan
    start = rng.integers(0, 290, 400)
    stop = start + rng.integers(1, 10, 400)
    start[::7], stop[::7] = start[0], stop[0]  # repeated intervals
    expected = np.array([np.fmax.reduce(values[s:e]) for s, e in zip(start, stop, strict=True)])
    for budget in (1, 7, 64, 1 << 20):
        np.testing.assert_array_equal(_interval_max(values, start, stop, budget=budget), expected)


# ── Medium ────────────────────────────────────────────────────────────


def test_m17_totals_made_from_a_relative_name_serve_a_sweep_run_from_elsewhere(tmp_path, monkeypatch):
    """Totals made from a relative bundle name kept that path: a two-worker
    sweep run from another directory failed to unpickle them
    (FileNotFoundError, then BrokenProcessPool), where inline gave 1."""
    (b,) = _runs(tmp_path, 21, prefix="relative")
    monkeypatch.chdir(tmp_path)
    totals = w.window_totals(b.name)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    for workers in (1, 2):
        r = _share(b, totals=totals, workers=workers, work_dir=tmp_path / f"work{workers}")
        assert r["purity"] == pytest.approx(1.0), workers
    assert totals.path is not None and totals.path.is_absolute()
    # Totals whose file has gone travel whole.
    totals.path.unlink()
    assert pickle.loads(pickle.dumps(totals)).table.equals(totals.table)


def test_m18_a_lone_next_bracket_widens_the_ms1_interval_to_it(tmp_path):
    """No MS1 scan before the MS2 scan at 5 s, the next one at 10 s, and an
    MS1 interval of [20, 30] already: it stayed [20, 30], and the share was
    null. Widened to [10, 30], the share is the next bracket's, 1."""
    scans = _scans([_X], [25.0])[1:]
    plan = replace(_PLAN, ms1_rt_lo=np.full(2, 20.0), ms1_rt_hi=np.full(2, 30.0))
    b = w._bundle(tmp_path, scans, "bracket")
    lo, hi = w.with_ms1_brackets(plan, b).rt_bounds(1)
    np.testing.assert_array_equal(lo, [10.0, 10.0])
    np.testing.assert_array_equal(hi, [30.0, 30.0])
    r = w._purity(tmp_path, plan, scans, name="bracket")[(0, 2)]
    assert (r["status"], r["purity"]) == ("next", pytest.approx(1.0))


def test_m18_a_lone_previous_bracket_widens_the_ms1_interval_to_it(tmp_path):
    """The mirror: the last MS2 scan has no MS1 after it, and its previous
    bracket at 0 s lies before an interval of [-30, -20]."""
    scans = _scans([_X], [25.0])[:-1]
    plan = replace(_PLAN, ms1_rt_lo=np.full(2, -30.0), ms1_rt_hi=np.full(2, -20.0))
    b = w._bundle(tmp_path, scans, "bracket_prev")
    lo, hi = w.with_ms1_brackets(plan, b).rt_bounds(1)
    np.testing.assert_array_equal(lo, [-30.0, -30.0])
    np.testing.assert_array_equal(hi, [0.0, 0.0])


def test_m19_a_null_ms1_bound_beside_a_nan_own_bound_is_unbounded():
    """Ordinary bounds [NaN, NaN] and [1, 10], MS1 bounds [null, null] and
    [0, 12]: the second MS1 row made the first's null be filled with its raw
    NaN, refused as 'a plan's MS1 bounds hold NaN'."""
    q, c = _PLAN.to_tables()
    for name, values in (("rt_lo", [np.nan, 1.0]), ("rt_hi", [np.nan, 10.0]), ("ms1_rt_lo", [None, 0.0]),
                         ("ms1_rt_hi", [None, 12.0])):  # fmt: skip
        q = q.set_column(q.schema.get_field_index(name), name, pa.array(values, pa.float64()))
    lo, hi = QueryPlan.from_tables(q, c).rt_bounds(1)
    np.testing.assert_array_equal(lo, [-np.inf, 0.0])
    np.testing.assert_array_equal(hi, [np.inf, 12.0])


class _ShadowOfChannel5:
    name, gated, zero_fills = "shadow", False, True
    schema = pa.schema([(n, pa.int64()) for n in ("count", "exposed", "exposed_hits")])

    def reduce(self, batch):
        c = batch.cells(2)
        k = (c.channel == 5) & (c.query == 0)
        return pa.table([pa.array(a[k]) for a in (c.shadow_count, c.shadow_exposed, c.shadow_exposed_hits)],
                        schema=self.schema)  # fmt: skip


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_m20_the_bench_count_keeps_its_multiplicity_and_its_occupancy_is_one(tmp_path, layout):
    """Three points near the ion under ``count="points"``: h = 3, and the
    hits among the one acquired position were 3, a "rate" of 3 over 1. The
    position is occupied: 1 over 1."""
    y = float(_PLAN.fragments.mz[5])
    scans = _scans([_X], [25.0])
    scans[1].update(mz=np.array([y, y + 0.0001, y + 0.0002]), intensity=np.ones(3))
    b = w._bundle(tmp_path, scans, "points")
    settings = SweepSettings(w._TOL, shadows={2: dict(count="points")}, unit_cells=1)
    rows = sweep(b, _PLAN, settings, reducers=[_ShadowOfChannel5()], layout=layout).table("shadow").to_pylist()
    assert rows == [{"count": 3, "exposed": 1, "exposed_hits": 1}]


def test_m21_the_point_kernel_passes_its_budget_to_its_channel_fallback():
    """Over 16 distinct tolerances the point-driven kernel matches channel-
    driven, and dropped the caller's budget: 640,000 cells at once against
    max_elements of 4,000. The budget is passed, and the rows are the
    channel kernel's."""
    n = 800
    args = (np.full(n, 200.0), np.ones(n), np.arange(n + 1), np.arange(n), np.full(n, 500.0), AnyWithin(),
            np.linspace(0.001, 0.002, n), "Da")  # fmt: skip
    with patch.object(kernel, "match_by_channel", wraps=kernel.match_by_channel) as fallback:
        m = kernel.match_group(*args, kernel="point", max_elements=4000)
    assert fallback.call_count >= 1
    assert all(call.kwargs.get("max_elements") == 4000 for call in fallback.call_args_list)
    direct = kernel.match_group(*args, kernel="channel", max_elements=4000)
    assert m.n == direct.n == 0


def test_m22_exposure_reads_the_gap_counts_of_the_rows_asked_only():
    """One cell of a ledger with one gap: an exposure of it diffed the whole
    ledger's gap offsets first, 8 MB at a million scans for 11 kB at a
    thousand."""
    peaks = {}
    for n in (1000, 1_000_000):
        v = np.zeros(n)
        ledger = Ledger(np.arange(n), v, v, v, v, v, gap_offsets=np.r_[0, np.ones(n, np.int64)],
                        gap_lower=np.array([800.0]), gap_upper=np.array([900.0]))  # fmt: skip
        tracemalloc.start()
        got = exposure(ledger, np.array([0]), np.array([500.0]), np.ones(1), ShadowSettings())
        peaks[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert got.tolist() == [40]
    assert peaks[1_000_000] < 4 * peaks[1000] + 100_000, peaks


@pytest.mark.parametrize("shift", [np.nan, np.inf])
def test_m23_a_curve_with_a_non_finite_knot_is_refused(tmp_path, shift):
    """One knot of NaN shift: every corrected point and bound was NaN, read
    as acquiring everything and counting nothing (0 of 0, coverage 1,
    complete)."""
    b = w._bundle(tmp_path, _scans([_X, _X + 5.0], [25.0, 75.0]), "bad")
    # Refused where the curve is made (the Claude review of §1.5), and so
    # where a file holding one is read.
    with pytest.raises(ValueError, match="non-finite"):
        replace(w._axis("bad", 0.0), table=pa.table({"level": pa.array([1], pa.int8()), "mz": [_X],
                                                     "shift_th": [shift]}))  # fmt: skip
    path = save_mz_axis(b, replace(w._axis("bad", 0.0), table=pa.table({"level": pa.array([1], pa.int8()),
                                                                         "mz": [_X], "shift_th": [0.0]})))  # fmt: skip
    t = pq.read_table(path)
    pq.write_table(t.set_column(t.schema.get_field_index("shift_th"), "shift_th", pa.array([shift])), path)
    with pytest.raises(ValueError, match="non-finite"):
        w.window_totals(b, mz_axis="bad", store=False)
    with pytest.raises(ValueError, match="non-finite"):
        sweep(b, _PLAN, SweepSettings(w._TOL, mz_axis="bad"), reducers=[QuerySummaryReducer()])


def test_m24_a_precursor_major_sweep_reads_its_files_for_both_keys_at_once(tmp_path):
    """The run's identity and the layout's key were made from two reads of
    the same files (3 + 3 cold). They are made from one, the layout key
    never reading on its own; and since the Claude review of §1.5 the peaks
    are not read again after the sweep, which reads the layout and not them
    (what it read is checked by its files' stat, ``test_review5``): once
    per file in all (twice before, 2 × 3 = 6, which held on 5f2948d too)."""
    import constellation.massspec.precursor_major as pm

    (b,) = _runs(tmp_path, 25, prefix="double")
    files = len(peak_paths(b)) + 1
    plan = w.with_ms1_brackets(_PLAN, b)
    totals = w.window_totals(b, store=False)
    with patch.object(pm, "_content_digest", wraps=pm._content_digest) as read, \
            patch.object(pm, "layout_key", wraps=pm.layout_key) as key:  # fmt: skip
        sweep(b, plan, SweepSettings(w._TOL), reducers=[w._Purity(totals)], layout="precursor_major")
    assert key.call_count >= 1
    assert all(call.kwargs.get("digests") is not None for call in key.call_args_list)
    assert read.call_count == files


# ── Low ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_l21_a_ledger_on_an_axis_holds_its_ranges_in_float64(dtype):
    """A float32 bound of 465 corrected by −0.003 Th lay below the
    corrected point recorded at 465, and an integer one became 464."""
    one = np.array([1])
    ledger = Ledger(one, one, one, one, one, one, scan_lower=np.array([465], dtype),
                    scan_upper=np.array([500], dtype))  # fmt: skip
    curve = w._axis("c", 0.003)
    on = ledger.on_axis(curve)
    point = curve.corrected(1, np.array([465.0]))
    assert on.scan_lower.dtype == np.float64
    assert on.scan_lower[0] == point[0]
    assert on.acquired(np.array([0]), point).tolist() == [True]


def test_l22_the_bench_says_whether_its_totals_were_read_or_summed(tmp_path, monkeypatch, capsys):
    """Totals kept under the same key were read and timed as a sum."""
    (b,) = _runs(tmp_path, 25, prefix="bench")
    w.window_totals(b)
    script = str(_ROOT / "scripts" / "bench-ladder-ragged.py")
    lines = {}
    for flag in ([], ["--recompute"]):
        monkeypatch.setattr(sys, "argv", [script, "--bundle", str(b), "--config", "windows", *flag])
        with patch.object(windows, "_assemble", wraps=windows._assemble) as summed:
            runpy.run_path(script, run_name="__main__")
        lines[bool(flag)] = (json.loads(capsys.readouterr().out.strip().splitlines()[-1]), summed.call_count)
    assert lines[False][0]["cached"] is True and lines[False][1] == 0
    assert lines[True][0]["cached"] is False and lines[True][1] == 1
    source = Path(script).read_text()
    assert "shadow_exposed_hit_rows" in source and "shadow_exposed=" not in source


def test_l23_a_fractional_shadow_shift_is_refused():
    """(4.9,) was truncated to (4,), a position 0.9 periods from the one asked."""
    with pytest.raises(ValueError, match="whole lattice steps"):
        ShadowSettings(shifts=(4.9,))
    with pytest.raises(ValueError, match="whole lattice steps"):
        ShadowSettings(shifts=(True, 5))
    assert ShadowSettings(shifts=(4.0, -5)).shifts == (4, -5)
