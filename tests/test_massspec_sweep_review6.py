"""The second Claude review of §1.5 (``docs/plans/sweep.md``, "Decisions
after the second Claude review of §1.5"): one test per finding, from the
reviewers' probes (``/var/tmp/claude-review/s15b-{boundaries,science-exec}``),
each failing on 8073855 unless its docstring says it pins behaviour that
was already there."""

from __future__ import annotations

import mmap
import os
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_ragged as rg
import test_massspec_sweep_windows as w
from _massspec_fixtures import with_scan_stats
from test_massspec_sweep_review import _PLAN, _X, _scans
from constellation.massspec import precursor_major as pm
from constellation.massspec import scans as S
from constellation.massspec.bundle import peak_paths
from constellation.massspec.mz_axis import MzAxis, load_mz_axis, save_mz_axis
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.sweep import shadows, windows
from constellation.massspec.sweep.engine import SweepSettings, run_identity, sweep
from constellation.massspec.sweep.reduce import QuerySummaryReducer

_LAYOUTS = ["scan_major", "precursor_major"]
_IT = np.array([60.0, 29.0, 9.0, 2.0, 0.4])


def _rows(bundle, plan, totals, *, layout="scan_major", mz_axis=None) -> dict:
    t = sweep(bundle, plan, SweepSettings(w._TOL, mz_axis=mz_axis), reducers=[w._Purity(totals)],
              layout=layout).table("purity")  # fmt: skip
    return {(r["query"], r["scan"]): r for r in t.to_pylist()}


def _narrow(plan, lo, hi):
    n = plan.n_queries
    return replace(plan, rt_lo=np.full(n, lo), rt_hi=np.full(n, hi), ms1_rt_lo=np.full(n, lo), ms1_rt_hi=np.full(n, hi))


def _widen(plan, form, bundle, totals, mz_axis=None):
    if form == "totals":
        return windows.with_ms1_brackets(plan, totals)
    return windows.with_ms1_brackets(plan, bundle, **({} if mz_axis is None else {"mz_axis": mz_axis}))


# ── Science F1: every MS2 scan's brackets, not the ends' ──────────────


def _split_cycle(plan) -> list[dict]:
    """Cycles of two MS1 scans, A (t, 300–470 Th, query 0's envelope) and B
    (t + 1, 470–1500, query 1's), then MS2 X (t + 5) over query 1's window
    and Y (t + 6) over query 0's: X's bracket before is B, Y's is A."""
    iso = plan.isotopes
    q0 = np.array([float(iso.mz[k]) for k in range(5)])
    q1 = np.array([float(iso.mz[iso.offsets[1] + k]) for k in range(5)])
    out, n = [], 1
    for c in range(3):
        t = 10.0 * c
        out.append(dict(scan=n, level=1, rt=t, mz=q0, intensity=_IT, scan_window_lower=300.0, scan_window_upper=470.0))
        out.append(dict(scan=n + 1, level=1, rt=t + 1, mz=q1, intensity=_IT, scan_window_lower=470.0,
                        scan_window_upper=1500.0))  # fmt: skip
        n += 2
        if c < 2:
            for dt, m in ((5.0, q1[0]), (6.0, q0[0])):
                out.append(dict(scan=n, level=2, rt=t + dt, mz=np.array([150.0]), intensity=np.array([1.0]),
                                isolation_lower=m - 1, isolation_upper=m + 3, scan_window_lower=100.0,
                                scan_window_upper=1500.0))  # fmt: skip
                n += 1
    return with_scan_stats(out)


@pytest.mark.parametrize("form", ["bundle", "totals"])
@pytest.mark.parametrize("layout", _LAYOUTS)
def test_f1_a_narrow_interval_reaches_the_brackets_of_every_scan_in_it(tmp_path, layout, form):
    """Brackets chosen by coverage are not in time order with their MS2
    scans, and the widening took the first and last MS2 scans' only: an
    RT interval narrower than the run lost a bracket, and both lone
    peptides' shares were null where the unbounded run's were 1."""
    plan = w._plan()
    b = w._bundle(tmp_path, _split_cycle(plan), "order")
    totals = windows.window_totals(b, store=False)
    got = _rows(b, _widen(_narrow(plan, 4.5, 6.5), form, b, totals), totals, layout=layout)
    assert {k: (r["status"], r["purity"]) for k, r in got.items()} == {(0, 4): ("both", 1.0), (1, 3): ("both", 1.0)}
    whole = _rows(b, plan, totals, layout=layout)
    assert all(whole[k]["purity"] == r["purity"] for k, r in got.items())


def test_f1_an_interior_scan_s_bracket_widens_the_interval(tmp_path):
    """The interval's first and last MS2 scans (Z, a window on A and B's
    boundary, half on each: a tie, so the nearer scan, B before and A
    after) do not hold its extreme brackets; its interior X and Y do (A
    at t before Y, B at t + 11 after X). Widened by the ends alone, both
    shares are null."""
    plan = w._plan()
    rows, n = [], 1
    iso = plan.isotopes
    q0 = np.array([float(iso.mz[k]) for k in range(5)])
    q1 = np.array([float(iso.mz[iso.offsets[1] + k]) for k in range(5)])
    for c in range(3):
        t = 10.0 * c
        rows.append(dict(scan=n, level=1, rt=t, mz=q0, intensity=_IT, scan_window_lower=300.0, scan_window_upper=470.0))
        rows.append(dict(scan=n + 1, level=1, rt=t + 1, mz=q1, intensity=_IT, scan_window_lower=470.0,
                         scan_window_upper=1500.0))  # fmt: skip
        n += 2
        if c < 2:
            for dt, lo, hi in ((4.0, 469.0, 471.0), (5.0, q1[0] - 1, q1[0] + 3), (6.0, q0[0] - 1, q0[0] + 3),
                               (7.0, 469.0, 471.0)):  # fmt: skip
                rows.append(dict(scan=n, level=2, rt=t + dt, mz=np.array([150.0]), intensity=np.array([1.0]),
                                 isolation_lower=lo, isolation_upper=hi, scan_window_lower=100.0,
                                 scan_window_upper=1500.0))  # fmt: skip
                n += 1
    b = w._bundle(tmp_path, with_scan_stats(rows), "interior")
    totals = windows.window_totals(b, store=False)
    for form in ("bundle", "totals"):
        got = _rows(b, _widen(_narrow(plan, 3.5, 7.5), form, b, totals), totals)
        assert {k: (r["status"], r["purity"]) for k, r in got.items()} == {(0, 5): ("both", 1.0), (1, 4): ("both", 1.0)}


def test_f1_the_widening_is_the_extreme_over_the_interval():
    """``_range_extreme`` against a loop, on random intervals."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=257)
    values[rng.random(257) < 0.1] = np.nan
    first = rng.integers(0, 257, 500)
    last = np.minimum(first + rng.integers(0, 80, 500), 256)
    for op in (np.fmin, np.fmax):
        got = windows._range_extreme(values, first, last, op)
        want = np.array([op.reduce(values[a:z + 1]) for a, z in zip(first, last)])
        np.testing.assert_array_equal(got, want)


# ── Boundaries M1 and science F3: one axis for both choices ───────────


def _edges_on_the_window() -> list[dict]:
    """Two MS1 scans a cycle (t, t + 1), both covering the MS2 window
    [x − 2, x + 8] with range edges 2 mTh outside it: a tie on the stored
    ranges that a flat 0.004 Th curve breaks (0.9998 against 1.0)."""
    iso = _PLAN.isotopes
    own = np.array([float(iso.mz[k]) for k in range(5)])
    out, n = [], 1
    for cycle in range(3):
        t = 10.0 * cycle
        out.append(dict(scan=n, level=1, rt=t, mz=own, intensity=_IT, scan_window_lower=300.0,
                        scan_window_upper=_X + 8.002))  # fmt: skip
        out.append(dict(scan=n + 1, level=1, rt=t + 1.0, mz=own, intensity=_IT, scan_window_lower=_X - 2.002,
                        scan_window_upper=1200.0))  # fmt: skip
        n += 2
        if cycle < 2:
            out.append(dict(scan=n, level=2, rt=t + 5.0, mz=np.array([150.0, 250.0]), intensity=np.array([1.0, 1.0]),
                            isolation_lower=_X - 2.0, isolation_upper=_X + 8.0, scan_window_lower=100.0,
                            scan_window_upper=1500.0))  # fmt: skip
            n += 1
    return with_scan_stats(out)


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_m1_brackets_chosen_on_a_curve_are_reached_on_that_curve(tmp_path, layout):
    """The totals chose brackets on the curve's ranges and the widening on
    the stored ones: a 0.004 Th curve took the totals' next bracket a cycle
    away (t = 11, outside the plan's MS1 interval [1, 10]), and the share
    was null where 06326b7 gave 1. One choice on one axis: a plan widened
    with the totals, or on their curve, reaches their brackets, and one
    widened on the stored ranges says ``not_swept``. Since the third Claude
    review of §1.5 the curve's sliver (0.9998 against 1.0) is no tie, as
    any sliver: the next bracket is the scan at t = 11, which acquired the
    whole window (until then coverages within ``COVERAGE_TIE`` = 10⁻³ of
    the largest were a tie, and the bracket the scan at t = 10)."""
    b = w._bundle(tmp_path, _edges_on_the_window(), "tie")
    save_mz_axis(b, w._axis("s", 0.004))
    plan = w._plan({0: dict(rt_start=4.0, rt_end=6.0), 1: dict(rt_start=4.0, rt_end=6.0)})
    totals = windows.window_totals(b, mz_axis="s", store=False)
    row = totals.table.to_pylist()[0]
    assert (row["prev_scan"], row["next_scan"]) == (2, 5), row
    for widened in (windows.with_ms1_brackets(plan, b, mz_axis="s"), windows.with_ms1_brackets(plan, totals)):
        r = _rows(b, widened, totals, layout=layout, mz_axis="s")[(0, 3)]
        assert (r["prev_scan"], r["next_scan"], r["status"], r["purity"]) == (2, 5, "both", 1.0), r
    r = _rows(b, windows.with_ms1_brackets(plan, b), totals, layout=layout, mz_axis="s")[(0, 3)]
    assert (r["next_scan"], r["status"], r["purity"]) == (5, "not_swept", None), r


def test_f3_a_plan_widened_with_its_totals_reaches_their_brackets(tmp_path):
    """A window whose lower bound is the second MS1 scan's: a −0.01 Th
    curve moves that scan's range above M0, and the totals (on the curve)
    take the first scan, which a plan widened on the stored ranges never
    swept (a share null, complete). Widened with the totals, or on their
    curve, it reaches them; widened on another axis, the share says
    ``not_swept``."""
    from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
    from constellation.massspec.sweep import compile_queries

    rows = [dict(target_id=0, modified_sequence="PEPTIDEK", precursor_charge=2, rt_start=4.0, rt_end=6.0)]
    plan = compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[1, 2],
                           channels=ChannelSettings(n_isotopes=8))  # fmt: skip
    iso = plan.isotopes
    m0 = float(iso.mz[0])
    # Stored 0.01 Th low, where the curve says the instrument read them.
    own = np.array([float(iso.mz[k]) for k in range(5)]) - 0.01
    scans, n = [], 1
    for c in range(2):
        t = 10.0 * c
        scans.append(dict(scan=n, level=1, rt=t, mz=own, intensity=_IT, scan_window_lower=m0 - 50,
                          scan_window_upper=1000.0))  # fmt: skip
        scans.append(dict(scan=n + 1, level=1, rt=t + 1, mz=own, intensity=_IT, scan_window_lower=m0 - 0.004,
                          scan_window_upper=1000.0))  # fmt: skip
        n += 2
        if c == 0:
            scans.append(dict(scan=n, level=2, rt=5.0, mz=np.array([150.0]), intensity=np.array([1.0]),
                              isolation_lower=m0 - 0.004, isolation_upper=m0 + 4.0, scan_window_lower=100.0,
                              scan_window_upper=1500.0))  # fmt: skip
            n += 1
    b = w._bundle(tmp_path, with_scan_stats(scans), "ax")
    save_mz_axis(b, MzAxis(key="ax", table=pa.table({"level": pa.array([1, 1, 2, 2], pa.int8()),
                                                     "mz": [100.0, 2000.0] * 2, "shift_th": [-0.01] * 4}),
                           parameters={}))  # fmt: skip
    totals = windows.window_totals(b, mz_axis="ax", store=False)
    assert totals.table.column("prev_scan").to_pylist() == [1]
    for widened in (windows.with_ms1_brackets(plan, totals), windows.with_ms1_brackets(plan, b, mz_axis="ax")):
        (r,) = _rows(b, widened, totals, mz_axis="ax").values()
        assert (r["status"], r["purity"], r["complete"]) == ("both", 1.0, True), r
    (r,) = _rows(b, windows.with_ms1_brackets(plan, b), totals, mz_axis="ax").values()
    assert (r["status"], r["purity"]) == ("not_swept", None), r


def test_not_swept_says_why_a_share_is_unknown(tmp_path):
    """A plan not widened to its brackets: the share was a bare null with
    no status. It says ``not_swept``."""
    plan = w._plan()
    b = w._bundle(tmp_path, _split_cycle(plan), "order")
    totals = windows.window_totals(b, store=False)
    got = _rows(b, _narrow(plan, 4.5, 6.5), totals)
    assert {(r["status"], r["purity"]) for r in got.values()} == {("not_swept", None)}


def test_a_widening_form_that_cannot_hold_an_axis_refuses_one(tmp_path):
    b = w._bundle(tmp_path, _split_cycle(w._plan()), "order")
    totals = windows.window_totals(b, store=False)
    with pytest.raises(ValueError, match="their own m/z axis"):
        windows.with_ms1_brackets(w._plan(), totals, mz_axis="s")


# ── Science F2 and boundaries L7: a cycle of MS1 scans ────────────────


def test_f2_ms1_scans_of_a_cycle_interleaved_with_ms2_scans_are_one_cycle(tmp_path):
    """MS1 300–470 Th, MS2, MS1 470–1500 Th, MS2, ...: the candidates were
    MS1 scans back to back, so each was a survey of its own, and the MS2
    scan after the 470–1500 scan had it as its bracket (coverage 0): every
    share ``not_acquired``. The candidates are the MS1 scans back to the
    repeat of a range."""
    plan = w._plan()
    q0 = np.array([float(plan.isotopes.mz[k]) for k in range(5)])
    scans, n = [], 1
    for c in range(3):
        t = 10.0 * c
        scans.append(dict(scan=n, level=1, rt=t, mz=q0, intensity=_IT, scan_window_lower=300.0,
                          scan_window_upper=470.0))  # fmt: skip
        n += 1
        if c < 2:
            for dt, lo, hi, kind in ((2.0, None, None, 2), (4.0, 470.0, 1500.0, 1), (6.0, None, None, 2)):
                if kind == 2:
                    scans.append(dict(scan=n, level=2, rt=t + dt, mz=np.array([150.0]), intensity=np.array([1.0]),
                                      isolation_lower=q0[0] - 1, isolation_upper=q0[0] + 3, scan_window_lower=100.0,
                                      scan_window_upper=1500.0))  # fmt: skip
                else:
                    scans.append(dict(scan=n, level=1, rt=t + dt, mz=np.array([800.0]), intensity=np.array([5.0]),
                                      scan_window_lower=lo, scan_window_upper=hi))  # fmt: skip
                n += 1
    got = w._purity(tmp_path, plan, with_scan_stats(scans), name="inter")
    mine = {s: (r["prev_scan"], r["next_scan"], r["status"], r["purity"]) for (q, s), r in got.items() if q == 0}
    assert mine == {2: (1, 5, "both", 1.0), 4: (1, 5, "both", 1.0), 6: (5, 9, "both", 1.0),
                    8: (5, 9, "both", 1.0)}, mine  # fmt: skip


def test_l7_a_cycle_has_no_bound_in_time(tmp_path):
    """Pins today's rule, for the PI (sweep.md, decision L7): an MS1-only
    stretch before the method (300–1500 Th, every minute) and the method's
    first MS1 scan (300–465.7 Th, half the window) are one cycle, so the
    first MS2 scan's bracket before is the stretch's last scan, 122 s
    before it, not the method's 2 s before. It was the same on 8073855."""
    plan = w._plan()
    q0 = np.array([float(plan.isotopes.mz[k]) for k in range(5)])
    scans = [dict(scan=i + 1, level=1, rt=60.0 * i, mz=q0, intensity=_IT, scan_window_lower=300.0,
                  scan_window_upper=1500.0) for i in range(4)]  # fmt: skip
    n = 5
    for c in range(2):
        t = 300.0 + 10.0 * c
        scans.append(dict(scan=n, level=1, rt=t, mz=q0, intensity=_IT, scan_window_lower=300.0,
                          scan_window_upper=q0[0] + 1.0))  # fmt: skip
        scans.append(dict(scan=n + 1, level=2, rt=t + 2.0, mz=np.array([150.0]), intensity=np.array([1.0]),
                          isolation_lower=q0[0] - 1, isolation_upper=q0[0] + 3, scan_window_lower=100.0,
                          scan_window_upper=1500.0))  # fmt: skip
        n += 2
    b = w._bundle(tmp_path, with_scan_stats(scans), "far")
    t = windows.window_totals(b, store=False).table
    first = t.to_pylist()[0]
    assert (first["scan"], first["prev_scan"], first["prev_rt"], first["rt"]) == (6, 4, 180.0, 302.0)


def test_f2_a_cycle_whose_ranges_never_repeat_is_bounded():
    """A run whose MS1 ranges never repeat would make every MS1 scan before
    an MS2 scan a candidate: at most ``MAX_CYCLE_MS1`` are judged."""
    n = 300
    scan = np.arange(1, n + 2)
    level = np.r_[np.ones(n, np.int64), 2]
    rt = np.arange(n + 1, dtype=float)
    judged = []

    def coverage(m, s):
        judged.append(m.size)
        return np.zeros(m.size)

    _, prev, _ = windows.ms1_brackets(scan, level, rt, range_id=np.arange(n + 1), coverage=coverage)
    assert judged == [windows.MAX_CYCLE_MS1] and scan[prev[0]] == n


def test_s3_a_tie_goes_to_the_nearer_scan_and_a_near_tie_too():
    """The tie rule (the nearer in time) had no test. The exact tie pins a
    rule already on 8073855. Since the third pass a near tie (0.9995
    against 1.0) is no tie: the farther scan, which acquired the sliver
    the nearer lacks (it took the nearer under the fixed tie of 1e-3 of the
    second pass)."""
    scan = np.arange(1, 8)
    level = np.array([1, 1, 2, 1, 1, 1, 1])
    rt = np.arange(7, dtype=float)
    ranges = np.array([0, 1, 0, 0, 1, 0, 1])
    for far, near, want_prev, want_next in ((1.0, 1.0, 2, 4), (1.0, 0.9995, 1, 5), (1.0, 0.99, 1, 5)):
        cov = {1: far, 2: near, 4: near, 5: far}
        _, prev, nxt = windows.ms1_brackets(scan, level, rt, range_id=ranges,
                                            coverage=lambda m, s: np.array([cov[int(scan[i])] for i in m]))  # fmt: skip
        assert (scan[prev[0]], scan[nxt[0]]) == (want_prev, want_next), (far, near)
    with pytest.raises(ValueError, match="range_id"):
        windows.ms1_brackets(scan, level, rt, coverage=lambda m, s: np.ones(m.size))


# ── Science F4: an isotope whose tolerance reaches into the window ────


def test_f4_an_isotope_without_a_channel_that_can_be_observed_inside_the_window_makes_the_share_incomplete(tmp_path):
    """Default channels (M0–M2): M+3 (2 %) 3 ppm beyond the window's upper
    bound in theory and observed 6 ppm inside it was in the total and not
    the query's own, a share of 0.980, ``complete``. An isotope whose
    tolerance reaches into the window needs its channel too: the share is
    unknown without it, 1 with it."""
    def ppm(m, p):
        return m * (1 + p * 1e-6)

    for channels, want in ((ChannelSettings(), (None, False)), (ChannelSettings(n_isotopes=8), (1.0, True))):
        plan = w._plan(channels=channels)
        env = plan.isolation_envelope
        mz = [float(env.mz[k]) for k in range(4)]
        share = [float(env.share[k]) * 100 for k in range(4)]
        upper = ppm(mz[3], -3)
        scans = w._two_brackets(plan, [*mz[:3], ppm(mz[3], -6)], share, window=(mz[0] - 0.5, upper))
        r = w._purity(tmp_path, plan, scans, name=f"c{channels.n_isotopes}")[(0, 2)]
        assert (r["purity"] if r["purity"] is None else round(r["purity"], 12), r["complete"]) == want, r


# ── Execution F5: the engine's budget, the dense view's rule ──────────


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_e6_the_sweep_hands_its_budget_to_the_shadows(tmp_path, monkeypatch, layout):
    """``test_e6`` called ``shadow_cells`` directly; a sweep that no longer
    passed ``kernel_elements`` to it passed every test."""
    budgets = []
    real = shadows._interval_max
    monkeypatch.setattr(shadows, "_interval_max",
                        lambda *a, budget=shadows.INTERVAL_POINTS: budgets.append(budget) or real(*a, budget=budget))
    plan = rg._shadow_plan()
    b, _ = rg._shadow_bundle(tmp_path, plan, seed=1)
    sweep(b, plan, SweepSettings(rg._TOL, shadows={2: dict(cells="eligible")}, kernel_elements=64),
          reducers=[QuerySummaryReducer()], layout=layout)  # fmt: skip
    assert budgets and set(budgets) == {64}


class _Acquired:
    name, gated, zero_fills = "acquired", False, True
    schema = pa.schema([("channel", pa.int64()), ("any_acquired", pa.bool_())])

    def reduce(self, batch):
        d = batch.dense(1, queries=np.array([0])) if 0 in batch.queries else None
        if d is None:
            return self.schema.empty_table()
        acquired = np.asarray(d.acquired)[0].any(axis=0)  # query 0's channels
        return pa.table({"channel": np.arange(acquired.size), "any_acquired": acquired}, schema=self.schema)


def test_s5_the_dense_view_acquires_no_channel_of_an_mz_that_is_not_finite(tmp_path):
    """The dense view's copy of ``Ledger.acquired``'s rule had its own
    ``isfinite``, which nothing tested (a plan refuses a non-finite channel
    where it is made, so it is defence in depth): a channel's m/z made NaN
    in place, after the plan's checks, is acquired in no slot."""
    b = w._bundle(tmp_path, _scans([_X, _X + 5.0], [25.0, 75.0]), "nan")
    plan = _PLAN
    # Past the plan's own refusal: since §1.3 a plan's arrays are sealed
    # read-only, so a writable copy is put in their place, and put back.
    sealed = plan.isotopes.mz
    mz = np.array(sealed, copy=True)
    mz[1] = np.nan
    object.__setattr__(plan.isotopes, "mz", mz)
    try:
        got = sweep(b, plan, SweepSettings(w._TOL), reducers=[_Acquired()]).table("acquired").to_pylist()
    finally:
        object.__setattr__(plan.isotopes, "mz", sealed)
    assert float(plan.isotopes.mz[1]) == _PLAN_M1
    flags = [r["any_acquired"] for r in got if r["channel"] == 1]
    assert flags and not any(flags), got


_PLAN_M1 = float(_PLAN.isotopes.mz[1])


# ── Boundaries L1, L2, L3, L5, L6: what was read is the run named ─────


def _a(tmp_path, v=21.0, name="A"):
    return w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, v, 79.0]), name)


def test_l1_a_precursor_major_sweep_that_joins_by_run_reads_its_scan_metadata_again(tmp_path):
    """A precursor-major sweep checked only the stat of the scan metadata it
    read, and a rewrite through a memory mapping keeps it: the sweep was
    accepted and the run's identity had changed by its end (06326b7 read
    the whole run again and refused it)."""
    a = _a(tmp_path)
    fa = a / "scan_metadata.parquet"
    for i, v in enumerate([22.0, 23.0, 31.0, 41.0, 50.0, 61.0, 77.0]):
        other = _a(tmp_path, v, f"B{i}") / "scan_metadata.parquet"
        if other.stat().st_size == fa.stat().st_size and other.read_bytes() != fa.read_bytes():
            break
    else:
        pytest.skip("no scan metadata of the same size and other bytes")
    totals = w.window_totals(a, store=False)
    fd = os.open(fa, os.O_RDWR)
    try:
        m = mmap.mmap(fd, 0)
        m[:] = m[:]  # pages dirtied first: the rewrite changes no stat field

        class Swap(w._Purity):
            done = False

            def reduce(self, batch):
                if not Swap.done:
                    m[:] = other.read_bytes()
                    Swap.done = True
                return super().reduce(batch)

        with pytest.raises(ValueError, match="scan metadata changed during the sweep"):
            sweep(a, _PLAN, SweepSettings(w._TOL), reducers=[Swap(totals)], layout="precursor_major")
        m.close()
    finally:
        os.close(fd)


def test_l2_scan_metadata_replaced_as_a_precursor_major_sweep_begins_is_refused(tmp_path, monkeypatch):
    """Between the digests (``read_bundle``) and the layout's stat
    (``layout_stamp``) a scan metadata replaced was never compared with the
    one digested: the workers read run B's times under A's identity, and
    the sweep was accepted. Refused as it begins, before the workers read
    (the end-of-sweep check of L1 would refuse it only afterwards)."""
    a = _a(tmp_path)
    sb = _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0])
    for s in sb:
        s["rt"] = s["rt"] * 2.0
    b = w._bundle(tmp_path, sb, "B")
    totals = w.window_totals(a, store=False)
    real, calls = pm.layout_stamp, []

    def racing(bundle):
        calls.append(1)
        if len(calls) == 1:
            shutil.copyfile(b / "scan_metadata.parquet", a / "scan_metadata.new")
            os.replace(a / "scan_metadata.new", a / "scan_metadata.parquet")
        return real(bundle)

    monkeypatch.setattr(pm, "layout_stamp", racing)
    with pytest.raises(ValueError, match="scan metadata changed as the sweep began"):
        sweep(a, _PLAN, SweepSettings(w._TOL), reducers=[w._Purity(totals)], layout="precursor_major")


@pytest.mark.parametrize("store", [False, True])
def test_l3_totals_summed_across_a_replaced_part_are_refused(tmp_path, monkeypatch, store):
    """``window_totals`` verified the run's bytes but not its files' stat: a
    part replaced by a new file of the same bytes while it was summed
    (``convert --force``) passed, and was kept under the run's key."""
    a = _a(tmp_path)
    real = windows._window_sums

    def racing(bundle, *args, **kw):
        out = real(bundle, *args, **kw)
        part = peak_paths(bundle)[0]
        shutil.copyfile(part, part.with_suffix(".new"))
        os.replace(part.with_suffix(".new"), part)
        return out

    monkeypatch.setattr(windows, "_window_sums", racing)
    with pytest.raises(ValueError, match="changed during"):
        windows.window_totals(a, store=store)
    assert not (a / "window_totals").exists() or not any((a / "window_totals").rglob("_SUCCESS"))


def test_l5_digests_no_longer_current_are_refused(tmp_path):
    """``check_digests`` checked the digests' paths only: a bundle's own
    digests, read before its peaks were replaced, judged its stale layout
    current. Digests come with the stat they were read under (since the
    third pass, sealed with it in one ``BundleRead``), and a stat that
    changed since is refused."""
    a = _a(tmp_path)
    b = _a(tmp_path, 22.0, "B")
    old = pm.read_bundle(a)
    for x, y in zip(peak_paths(a), peak_paths(b), strict=True):
        shutil.copyfile(y, x)
    assert pm.find_precursor_major(a) is None
    with pytest.raises(ValueError, match="changed since"):
        pm.find_precursor_major(a, read=old)
    with pytest.raises(ValueError, match="changed since"):
        run_identity(a, read=old)
    fresh = pm.read_bundle(a)
    assert pm.layout_key(a, read=fresh) == pm.layout_key(a)


def test_l6_a_layout_built_while_its_peaks_changed_is_not_made_current(tmp_path, monkeypatch):
    """``finish_precursor_major`` took the layout's key from the peaks as
    they were after the build: peaks replaced after a part was read left a
    layout of the old points current, and precursor-major read 21 where
    scan-major read 50. The key is taken before the parts are read, and a
    change during the build is refused."""
    a = _a(tmp_path)
    b = _a(tmp_path, 50.0, "B")
    real = pm._build_part

    def racing(*args):
        t = real(*args)
        for x, y in zip(peak_paths(a), peak_paths(b), strict=True):
            shutil.copyfile(y, x)
        return t

    monkeypatch.setattr(pm, "_build_part", racing)
    with pytest.raises(ValueError, match="changed while its precursor-major layout was built"):
        pm.build_precursor_major(a, force=True)
    monkeypatch.undo()
    assert pm.find_precursor_major(a) is None


# ── Boundaries L4: a curve's order, wherever it is made or read ───────


@pytest.mark.parametrize("case", ["unsorted", "duplicate", "steep"])
def test_l4_a_curve_that_does_not_keep_the_order_of_mz_is_refused_where_it_is_made_and_read(tmp_path, case):
    """Knots out of order or repeated, and a shift rising by 0.5 Th per Th
    or more, were refused by the sweep alone (``Ledger.on_axis``);
    ``MzAxis``, ``load_mz_axis``, ``scans.spectrum`` and ``scans.xic``
    applied them (a repeated knot made an XIC of 25 into 0)."""
    lv, mz, sh = {"unsorted": ([1, 1, 1], [100.0, 2000.0, _X], [0.0, 0.0, 0.3]),
                  "duplicate": ([1, 1, 1], [100.0, _X, _X], [0.0, 0.0, 0.3]),
                  "steep": ([1, 1], [_X, _X + 1.0], [0.0, 0.9])}[case]  # fmt: skip
    table = pa.table({"level": pa.array(lv, pa.int8()), "mz": mz, "shift_th": sh})
    with pytest.raises(ValueError, match="keep the order"):
        MzAxis(key=case, table=table, parameters={})
    b = w._bundle(tmp_path, _scans([_X, _X + 5.0], [25.0, 75.0]), "bad")
    save_mz_axis(b, MzAxis(key=case, table=pa.table({"level": pa.array([1, 1], pa.int8()), "mz": [100.0, 2000.0],
                                                     "shift_th": [0.0, 0.0]}), parameters={}))  # fmt: skip
    (stored,) = list((b / "mz_axes").glob("*.parquet"))
    t = pq.read_table(stored)
    rows = pa.table({"level": pa.array(lv, t.schema.field("level").type), "mz": mz, "shift_th": sh,
                     **{n: [0.0] * len(lv) for n in t.schema.names if n not in ("level", "mz", "shift_th")}})  # fmt: skip
    pq.write_table(rows.select(t.schema.names).cast(t.schema), stored)
    with pytest.raises(ValueError, match="keep the order"):
        load_mz_axis(b, case)
    with pytest.raises(ValueError, match="keep the order"):
        S.xic(b, [_X], tolerance=20, tolerance_unit="ppm", level=1, mz_axis=case)


# ── Boundaries N1 ─────────────────────────────────────────────────────


def test_n1_a_table_of_points_is_told_it_names_no_run(tmp_path):
    """A reducer joining totals over a table of points was told to declare
    ``joins_by_run``, which it had."""
    b = _a(tmp_path)
    totals = w.window_totals(b, store=False)
    points = pa.concat_tables([pq.read_table(p) for p in peak_paths(b)])
    with pytest.raises(ValueError, match="names no run"):
        sweep(points, _PLAN, SweepSettings(w._TOL), reducers=[w._Purity(totals)])
