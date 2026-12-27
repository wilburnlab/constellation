"""The third Claude review of §1.5 (``docs/plans/sweep.md``, "The third
Claude review of §1.5"): one test per finding, from the reviewers' probes
(``/var/tmp/claude-review/s15c-{boundaries,science-exec}``), each failing on
0137b9b unless its docstring says it pins behaviour that was already there
(S4: a test for a mutant of the review's that no test killed)."""

from __future__ import annotations

import json
import pickle
import shutil
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_windows as w
from _massspec_fixtures import with_scan_stats
from test_massspec_sweep_review import _X, _scans
from constellation.massspec import precursor_major as pm
from constellation.massspec.bundle import peak_paths
from constellation.massspec.mz_axis import MZ_AXES_DIR, MZ_AXIS_TABLE, MzAxis
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.sweep import windows
from constellation.massspec.sweep.engine import SweepSettings, run_identity, sweep

_LAYOUTS = ["scan_major", "precursor_major"]
_WIDE = {1: (0.35, "Da"), 2: (0.35, "Da")}


def _ppm(m: float, p: float) -> float:
    return m * (1 + p * 1e-6)


def _envelope(plan, n: int = 8) -> tuple[list[float], list[float]]:
    """Query 0's envelope: m/z and share (in %) of its first ``n`` isotopes."""
    env = plan.isolation_envelope
    return [float(env.mz[k]) for k in range(n)], [float(env.share[k]) * 100 for k in range(n)]


def _row(tmp_path, plan, scans, name, **kw) -> dict:
    return w._purity(tmp_path, plan, scans, name=name, **kw)[(0, 2)]


def _sweep_rows(bundle, plan, totals, **kw) -> dict:
    t = sweep(bundle, plan, SweepSettings(w._TOL), reducers=[w._Purity(totals)], **kw).table("purity")
    return {(r["query"], r["scan"]): r for r in t.to_pylist()}


# ── S1: an isotope is needed where its point can lie inside the window ─


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_s1_a_wide_match_tolerance_does_not_make_an_isotope_beyond_the_window_needed(tmp_path, layout):
    """At an ion trap's 0.35 Da, a lone peptide's M+3 0.2 Th above the
    window (planted at its own m/z, outside it) made the share unknown,
    though it was exactly 1: the match tolerance reached into the window.
    Whether an isotope can be observed inside is judged by the analyzer's
    error, not the tolerance (0.1 Th here, the analyzer unrecorded, widened
    by an uncorrected axis's 0.15 Th since the fourth pass: 0.2 Th was this
    test's gap until then): 0.3 Th above, 1, complete. 0.05 Th above, it
    can: unknown, ``no_channel``."""
    plan = w._plan(channels=ChannelSettings())
    mz, share = _envelope(plan)
    for gap, want in ((0.3, (1.0, "both", True)), (0.05, (None, "no_channel", False))):
        upper = mz[3] - gap
        scans = w._two_brackets(plan, mz[:7], share[:7], window=(upper - 8.0, upper))
        r = _row(tmp_path, plan, scans, f"g{gap}", tol=_WIDE, layout=layout)
        assert (r["purity"] if r["purity"] is None else round(r["purity"], 12), r["status"], r["complete"]) == want, r


@pytest.mark.parametrize("analyzers, want", [(("ITMS", "ITMS"), (None, "no_channel", False)),
                                             (("FTMS", "FTMS"), (1.0, "both", True)),
                                             ((None, None), (None, "no_channel", False)),
                                             (("FTMS", "ITMS"), (None, "no_channel", False)),
                                             (("ITMS", "FTMS"), (None, "no_channel", False))],
                         ids=["ITMS", "FTMS", "unrecorded", "FTMS-ITMS", "ITMS-FTMS"])  # fmt: skip
def test_s1_an_isotope_beyond_the_window_is_needed_by_the_brackets_analyzer(tmp_path, analyzers, want):
    """An M+3 0.05 Th beyond the window can be observed inside it in an ion
    trap (0.1 Th; an unrecorded analyzer is taken as one), not in an
    Orbitrap (5 ppm, 2.3 mTh here), at a 0.35 Da match tolerance; with
    brackets of both, by the wider."""
    plan = w._plan(channels=ChannelSettings())
    mz, share = _envelope(plan)
    upper = mz[3] - 0.05
    scans = w._two_brackets(plan, mz[:4], share[:4], window=(upper - 8.0, upper))
    for s, analyzer in zip(scans[::2], analyzers, strict=True):
        if analyzer is not None:
            s["analyzer"] = analyzer
    analyzer = "-".join(map(str, analyzers))
    r = _row(tmp_path, plan, scans, f"a{analyzer}", tol=_WIDE)
    assert (r["purity"] if r["purity"] is None else round(r["purity"], 12), r["status"], r["complete"]) == want, r


def test_s1_an_isotope_inside_the_window_without_a_channel_still_makes_the_share_unknown(tmp_path):
    """F4's intent, kept: M+3 inside the window with no channel (M0–M2):
    the share is unknown, and says why."""
    plan = w._plan(channels=ChannelSettings())
    mz, share = _envelope(plan)
    scans = w._two_brackets(plan, mz[:7], share[:7], window=(mz[0] - 0.5, mz[3] + 0.2))
    r = _row(tmp_path, plan, scans, "inside", tol=_WIDE)
    assert (r["purity"], r["status"], r["complete"]) == (None, "no_channel", False), r


# ── S2: a near tie never takes a bracket lacking the window ───────────


def _sliver_scans(plan, frac: float) -> list[dict]:
    """A (300–1500 Th) at 0 and 10 s, B at 1 and 11 s ending a sliver
    (1 − ``frac`` of the 10 Th window) below the window's top, M0 4 mTh
    below the top: in A, not in B. MS2 at 5 s."""
    mz, share = _envelope(plan, 6)
    hi = mz[0] + 0.004
    lo = hi - 10.0
    b_top = hi - (1 - frac) * 10.0

    def ms1(n, t, top):
        keep = np.asarray(mz) <= top
        return dict(scan=n, level=1, rt=t, mz=np.asarray(mz)[keep], intensity=np.asarray(share)[keep],
                    scan_window_lower=300.0, scan_window_upper=top)  # fmt: skip

    return with_scan_stats([
        ms1(1, 0.0, 1500.0), ms1(2, 1.0, b_top),
        dict(scan=3, level=2, rt=5.0, mz=np.array([150.0, 250.0]), intensity=np.array([1.0, 1.0]),
             isolation_lower=lo, isolation_upper=hi, scan_window_lower=100.0, scan_window_upper=1500.0),
        ms1(4, 10.0, 1500.0), ms1(5, 11.0, b_top),
    ])  # fmt: skip


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_s2_a_near_tie_takes_the_bracket_that_acquired_the_sliver(tmp_path, layout):
    """B lacks 0.08 % of the window (8 mTh), A none: the fixed tie of 1e-3
    took B, the nearer, which lacks M0, and the share was null with no
    status. With no curve the tie is floating-point noise: A, the share 1."""
    plan = w._plan()
    b = w._bundle(tmp_path, _sliver_scans(plan, 0.9992), "sliver")
    totals = windows.window_totals(b, store=False)
    r = _sweep_rows(b, windows.with_ms1_brackets(plan, totals), totals, layout=layout)[(0, 3)]
    assert (r["prev_scan"], r["next_scan"], r["status"], r["purity"], r["complete"]) == (1, 4, "both", 1.0, True), r


def test_s2_a_tie_is_floating_point_noise():
    """A fixed tie of 1e-3 of the window took the nearer of two scans lacking
    an 8 mTh sliver; one sized to an m/z curve's shift took the scan the
    curve moved off M0 (``test_f3_…`` of the second pass). Coverages tie
    only within ``COVERAGE_SLACK``: 1 − 10⁻⁹ loses to 1, 1 − 10⁻¹³ ties and
    the nearer scan is the bracket."""
    scan = np.arange(1, 8)
    level = np.array([1, 1, 2, 1, 1, 1, 1])
    rt = np.arange(7, dtype=float)
    ranges = np.array([0, 1, 0, 0, 1, 0, 1])
    for near, want in ((1 - 1e-9, (1, 5)), (1 - 1e-13, (2, 4))):
        cov = {1: 1.0, 2: near, 4: near, 5: 1.0}
        _, prev, nxt = windows.ms1_brackets(scan, level, rt, range_id=ranges,
                                            coverage=lambda m, s: np.array([cov[int(scan[i])] for i in m]))  # fmt: skip
        assert (scan[prev[0]], scan[nxt[0]]) == want, near


def test_s2_every_unknown_share_says_why(tmp_path):
    """A share unknown for any reason but ``not_acquired`` / ``not_swept``
    was a bare null. Each now says why."""
    plan = w._plan()
    mz, share = _envelope(plan)
    m0 = mz[0]
    window = (m0 - 2.0, m0 + 8.0)
    got = {}
    # M+2 above the brackets' scan range, which acquired a quarter of the window.
    scans = w._two_brackets(plan, mz[:6], share[:6], window=window, ms1=dict(scan_window_upper=m0 + 0.75))
    got["isotope_not_acquired"] = _row(tmp_path, plan, scans, "cut")
    # M+1 stored without an intensity.
    it = list(share[:6])
    it[1] = float("nan")
    got["unmeasured"] = _row(tmp_path, plan, w._two_brackets(plan, mz[:6], it, window=window), "nan")
    # ... in the bracket after alone.
    scans = w._two_brackets(plan, mz[:6], share[:6], window=window)
    scans[2]["intensity"] = np.asarray(it)
    got["unmeasured, after"] = _row(tmp_path, plan, scans, "nan_after")
    # Nothing at all in the window.
    got["empty_window"] = _row(tmp_path, plan, w._two_brackets(plan, [300.5], [1.0], window=window), "empty")
    # No MS1 scan in the run.
    ms2 = [dict(scan=1, level=2, rt=5.0, mz=np.array([150.0]), intensity=np.array([1.0]), isolation_lower=window[0],
                isolation_upper=window[1], scan_window_lower=100.0, scan_window_upper=1500.0)]  # fmt: skip
    got["no_bracket"] = w._purity(tmp_path, plan, with_scan_stats(ms2), name="none")[(0, 1)]
    for why, r in got.items():
        assert (r["purity"], r["status"]) == (None, why.split(",")[0]), (why, r)


# ── S3: the cycle search, bounded ─────────────────────────────────────


def test_s3_the_forward_search_is_capped_too():
    """An MS2 scan followed by 300 MS1 scans whose ranges never repeat: at
    most ``MAX_CYCLE_MS1`` are judged after it as before it, so the full
    coverage of the 100th is not seen and the nearest is the bracket. No
    test held the forward cap."""
    n = 300
    scan = np.arange(1, n + 2)
    level = np.r_[2, np.ones(n, np.int64)]
    rt = np.arange(n + 1, dtype=float)
    judged = []

    def coverage(m, s):
        judged.append(m.size)
        return (scan[m] == 100).astype(float)

    _, prev, nxt = windows.ms1_brackets(scan, level, rt, range_id=np.arange(n + 1), coverage=coverage)
    assert judged == [windows.MAX_CYCLE_MS1] and prev[0] == -1 and scan[nxt[0]] == 2


def _split_run(seed: int):
    """Cycles of 1–3 MS1 scans of three ranges in a random order, and 1–6
    MS2 scans, some cycles' ranges never seen again."""
    rng = np.random.default_rng(seed)
    level, rid = [], []
    for c in range(200):
        k = int(rng.integers(1, 4))
        level += [1] * k
        rid += (rng.permutation(3)[:k] if c % 7 else 100 + c * 4 + np.arange(k)).tolist()
        m = int(rng.integers(1, 7))
        level += [2] * m
        rid += [0] * m
    n = len(level)
    return np.arange(1, n + 1), np.asarray(level), np.arange(n, dtype=float), np.asarray(rid)


def test_s3_the_candidates_are_judged_a_budget_at_a_time(monkeypatch):
    """Every candidate was judged at once: a run whose ranges never repeat
    held ``MAX_CYCLE_MS1`` a side for every MS2 scan (127 M coverages and
    4.2 GB at a million). Judged ``CANDIDATE_BUDGET`` at a time, the same
    brackets."""
    scan, level, rt, rid = _split_run(1)

    def coverage(sizes):
        def judge(m, s):
            sizes.append(m.size)
            return ((m * 7919 + s * 104729) % 997) / 997.0
        return judge

    whole, chunked = [], []
    want = windows.ms1_brackets(scan, level, rt, range_id=rid, coverage=coverage(whole))
    monkeypatch.setattr(windows, "CANDIDATE_BUDGET", 50)
    got = windows.ms1_brackets(scan, level, rt, range_id=rid, coverage=coverage(chunked))
    assert len(whole) == 2 and len(chunked) > 10 and max(chunked) <= 50 + windows.MAX_CYCLE_MS1
    assert sum(chunked) == sum(whole)
    for a, b in zip(want, got, strict=True):
        assert a.tolist() == b.tolist()


# ── S4: tests for the mutants no test killed ──────────────────────────


def test_s4_box_scans_over_one_scan_range_are_two_ranges(tmp_path):
    """BoxCar-like: two MS1 scans over 300–1500 Th with complementary
    boxes, A's gap over the window. A cycle is its ranges, gaps included:
    keyed on the scan range alone both were one range, the cycle the
    nearest scan (A), and every share ``not_acquired`` (the review's
    mutant ``range_ids_no_gaps``, which no test killed)."""
    plan = w._plan()
    mz, share = _envelope(plan, 6)
    lo, hi = mz[0] - 1.0, mz[0] + 4.0
    gap = [dict(lower=300.0, upper=lo - 2), dict(lower=hi + 2, upper=1500.0)]
    box = [dict(lower=300.0, upper=400.0), dict(lower=lo - 3, upper=hi + 3), dict(lower=1400.0, upper=1500.0)]
    scans, n, t = [], 1, 0.0
    for _ in range(3):
        for windows_of in (box, gap):
            scans.append(dict(scan=n, level=1, rt=t, mz=np.asarray(mz), intensity=np.asarray(share),
                              scan_windows=windows_of, scan_window_lower=300.0, scan_window_upper=1500.0))  # fmt: skip
            n, t = n + 1, t + 1.0
        scans.append(dict(scan=n, level=2, rt=t, mz=np.array([150.0]), intensity=np.array([1.0]), isolation_lower=lo,
                          isolation_upper=hi, scan_window_lower=100.0, scan_window_upper=1500.0))  # fmt: skip
        n, t = n + 1, t + 1.0
    got = w._purity(tmp_path, plan, with_scan_stats(scans), name="boxcar")
    mine = {s: (r["prev_scan"], r["next_scan"], r["status"], r["coverage_prev"]) for (q, s), r in got.items() if q == 0}
    assert mine == {3: (1, 4, "both", 1.0), 6: (4, 7, "both", 1.0), 9: (7, None, "prev", 1.0)}, mine


def test_s4_the_reach_is_the_level_tolerance_whole(tmp_path):
    """Under 20 ppm (the MS2 tolerance 30), an M+3 without a channel 15 ppm
    beyond the window reaches into it (needed), and 25 ppm beyond does not:
    neither half the tolerance nor the MS2 level's (mutants
    ``reach_half_tol``, ``reach_ms2_tol``). Pins 0137b9b's rule."""
    plan = w._plan(channels=ChannelSettings())
    mz, share = _envelope(plan)
    for beyond, want in ((15, (None, False)), (25, (1.0, True))):
        upper = _ppm(mz[3], -beyond)
        scans = w._two_brackets(plan, mz[:4], share[:4], window=(mz[0] - 0.5, upper))
        r = _row(tmp_path, plan, scans, f"r{beyond}")
        assert (r["purity"] if r["purity"] is None else round(r["purity"], 12), r["complete"]) == want, (beyond, r)


def test_s4_the_reach_has_a_lower_side(tmp_path):
    """Channels M+1 to M+7, no M0: M0 10 ppm below the window's lower bound
    reaches into it (unknown, ``no_channel``); 0.4 Th below it does not
    (known, complete). With the lower side's test dropped every isotope
    below a window was needed (mutant ``reach_upper_side_only``). Pins
    0137b9b's rule; it fails there only on the status, null before the
    third pass."""
    plan = w._plan(channels=ChannelSettings(isotope_offsets=(1, 2, 3, 4, 5, 6, 7)))
    mz, share = _envelope(plan)
    for name, lo, want in (("far", mz[1] - 0.1, ("both", True)), ("reach", _ppm(mz[0], 10), ("no_channel", False))):
        r = _row(tmp_path, plan, w._two_brackets(plan, mz[:6], share[:6], window=(lo, lo + 8.0)), name)
        assert (r["status"], r["complete"]) == want, (name, r)


def test_s4_the_reach_is_each_channels_tolerance(tmp_path):
    """Tolerances per channel, 30 ppm but M+3's 5 ppm: M+3 15 ppm beyond the
    window does not reach into it by its own tolerance, so its channel need
    not be acquired (the brackets end 10 ppm below it): 1, complete. By the
    widest (mutant ``reach_widest_always``) it is needed and not acquired.
    Pins 0137b9b's rule; it fails there only on the status, null before the
    third pass."""
    base = w._plan(channels=ChannelSettings(n_isotopes=4))
    iso = base.isotopes
    mz, share = _envelope(base)
    upper = _ppm(mz[3], -15)
    for name, m3, want in (("own", 5.0, (1.0, "both")), ("flat", 30.0, (None, "isotope_not_acquired"))):
        tol = np.where(np.asarray(iso.isotope) == 3, m3, 30.0)
        plan = replace(base, isotopes=replace(iso, tolerance=tol, tolerance_unit="ppm"))
        scans = w._two_brackets(plan, mz[:3], share[:3], window=(mz[0] - 0.5, upper),
                                ms1=dict(scan_window_upper=_ppm(mz[3], -10)))  # fmt: skip
        r = _row(tmp_path, plan, scans, name, tol={1: (30.0, "ppm"), 2: (30.0, "ppm")})
        assert (r["purity"] if r["purity"] is None else round(r["purity"], 12), r["status"]) == want, (name, r)


def _three_cycles(tmp_path, name, *, next_range=None):
    plan = w._plan()
    _, share = _envelope(plan, 6)
    scans = w._purity_scans(plan, [{0: share}] * 3, [0, 0, 0])
    if next_range is not None:
        scans[4].update(scan_window_lower=next_range[0], scan_window_upper=next_range[1])
    b = w._bundle(tmp_path, scans, name)
    totals = windows.window_totals(b, store=False)
    return plan, b, totals, windows.with_ms1_brackets(plan, totals)


def test_s4_not_swept_on_the_next_side(tmp_path):
    """A sweep ending before the last MS1 scan: the MS2 scan before it has
    its bracket after unswept, ``not_swept`` (only the side before was
    tested: mutant ``not_swept_one_side``). Pins 0137b9b's rule."""
    _, b, totals, plan = _three_cycles(tmp_path, "next")
    got = _sweep_rows(b, plan, totals, scan_range=(1, 4))
    mine = {s: (r["prev_scan"], r["next_scan"], r["status"]) for (q, s), r in got.items() if q == 0}
    assert mine == {2: (1, 3, "both"), 4: (3, 5, "not_swept")}, mine


def test_s4_not_acquired_comes_before_not_swept(tmp_path):
    """A bracket after that acquired none of the window and was not swept
    says ``not_acquired``: no sweep could have made the share known
    (mutant ``not_swept_overrides_not_acquired``). Pins 0137b9b's rule."""
    _, b, totals, plan = _three_cycles(tmp_path, "order", next_range=(1000.0, 1500.0))
    for scan_range in (None, (1, 4)):
        r = _sweep_rows(b, plan, totals, **({} if scan_range is None else {"scan_range": scan_range}))[(0, 4)]
        assert (r["next_scan"], r["status"], r["purity"]) == (5, "not_acquired", None), (scan_range, r)


def test_s4_window_totals_hold_no_scan_without_a_bracket(tmp_path):
    """A run of MS2 scans and no MS1: no totals (mutant
    ``windowed_no_bracket_filter`` kept bracketless rows). Pins 0137b9b's
    rule."""
    ms2 = [dict(scan=i + 1, level=2, rt=float(i), mz=np.array([150.0]), intensity=np.array([1.0]),
                isolation_lower=500.0, isolation_upper=510.0, scan_window_lower=100.0, scan_window_upper=1500.0)
           for i in range(3)]  # fmt: skip
    b = w._bundle(tmp_path, with_scan_stats(ms2), "ms2")
    assert windows.window_totals(b, store=False).table.num_rows == 0


def test_s4_a_steeply_falling_curve_keeps_the_order_and_is_accepted():
    """The corrected m/z is m/z − shift, so a falling shift keeps the order
    however steep; only a shift rising by ``STEEPEST_SHIFT`` Th per Th or
    more is refused (mutant ``axis_slope_abs``). Pins 0137b9b's rule."""
    table = pa.table({"level": pa.array([1, 1], pa.int8()), "mz": [100.0, 101.0], "shift_th": [0.0, -5.0]})
    axis = MzAxis(key="fall", table=table, parameters={})
    assert np.all(np.diff(100.0 + np.arange(3) * 0.5 - axis.shift(1, 100.0 + np.arange(3) * 0.5)) > 0)


# ── N1: a stamp bound to its digests ──────────────────────────────────


def test_n1_digests_travel_only_with_the_stat_they_were_read_under(tmp_path):
    """A bundle's old digests with a stat taken after its peaks were
    replaced judged its stale layout current and named the old run. What
    ``read_bundle`` read is one sealed object: pairing its digests with
    another stat, building one by hand, or sending one to another process
    is refused."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    b = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 50.0, 79.0]), "B")
    old = pm.read_bundle(a)
    for x, y in zip(peak_paths(a), peak_paths(b), strict=True):
        shutil.copyfile(y, x)
    stale = replace(old, stamp=pm.stat_stamp(a))
    for check in (lambda r: pm.find_precursor_major(a, read=r), lambda r: run_identity(a, read=r),
                  lambda r: pm.layout_key(a, read=r)):  # fmt: skip
        with pytest.raises(ValueError, match="put together"):
            check(stale)
        with pytest.raises(ValueError, match="put together"):
            check(pm.BundleRead(old.bundle, old.digests, pm.stat_stamp(a), "0" * 32))
        with pytest.raises(ValueError, match="changed since"):
            check(old)
    assert pm.find_precursor_major(a) is None
    with pytest.raises(TypeError, match="process that read it"):
        pickle.dumps(pm.read_bundle(a))


# ── N2: range ids at the public boundary ──────────────────────────────


@pytest.mark.parametrize("bad", ["short", "long", "nan", "fractional"])
def test_n2_range_ids_are_an_integer_per_scan(bad):
    """Fractional or NaN ids were cut to equal integers (every cycle one
    scan), and an array of another length was read in part."""
    scan = np.arange(1, 8)
    level = np.array([1, 1, 2, 1, 1, 1, 1])
    rt = np.arange(7, dtype=float)
    rid = {"short": np.array([0, 1]), "long": np.arange(50) % 2,
           "nan": np.array([np.nan, np.nan, 0, np.nan, np.nan, np.nan, np.nan]),
           "fractional": np.array([0.1, 0.2, 0, 0.3, 0.4, 0.1, 0.2])}[bad]  # fmt: skip
    with pytest.raises(ValueError, match="range_id is an integer id per scan"):
        windows.ms1_brackets(scan, level, rt, coverage=lambda m, s: np.ones(m.size), range_id=rid)
    for good in (np.array([0, 1, 0, 0, 1, 0, 1]), np.array([0, 1, 0, 0, 1, 0, 1], bool)):
        windows.ms1_brackets(scan, level, rt, coverage=lambda m, s: np.ones(m.size), range_id=good)


# ── B2: a summary describes a bundle whatever its curve ───────────────


def test_b2_a_stored_curve_that_is_refused_is_reported_not_raised(tmp_path):
    """A curve written by an older build with a repeated knot, which
    ``MzAxis`` now refuses, made ``summarize_bundle`` raise. It is reported
    as refused, with why."""
    from constellation.massspec.bundle_summary import format_bundle_summary, summarize_bundle

    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    (a / MZ_AXES_DIR).mkdir(exist_ok=True)
    rows = [dict(level=2, mz=m, shift_th=s, se_th=0.001, coherence=0.9, half_window_th=20.0)
            for m, s in ((100.0, 0.0), (500.0, 0.01), (500.0, 0.02))]  # fmt: skip
    t = pa.Table.from_pylist(rows, schema=MZ_AXIS_TABLE)
    pq.write_table(t.replace_schema_metadata({b"x.massspec.mz_axis": json.dumps({}).encode()}),
                   a / MZ_AXES_DIR / "old.parquet")  # fmt: skip
    summary = summarize_bundle(a)
    assert summary["mz_axis"] == [] and list(summary["mz_axis_refused"]) == [summary["name"]]
    assert "does not keep the order" in summary["mz_axis_refused"][summary["name"]]
    assert "its stored m/z curve cannot be applied" in format_bundle_summary(summary)


def test_b2_a_summary_of_a_bundle_without_curves_refuses_none(tmp_path):
    from constellation.massspec.bundle_summary import summarize_bundle

    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    assert summarize_bundle(a)["mz_axis_refused"] == {}
