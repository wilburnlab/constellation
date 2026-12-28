"""Codex's third review of §1.5 (``docs/plans/sweep.md``, "Codex's third
review of §1.5"): one test per finding, each from Codex's own probe, each
failing on 27f82fb. The examples are Codex's: ``x`` is PEPTIDEK 2+ M0, the
MS1 scans at 0 and 10 s identical, the MS2 scan between them at 5 s, its
window [x − 2, x + 8] unless said otherwise."""

from __future__ import annotations

import os
import pickle
import shutil
import tracemalloc
import warnings
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pytest

import test_massspec_sweep_windows as w
from _massspec_fixtures import with_scan_stats
from constellation.massspec.bundle import peak_paths
from constellation.massspec.mz_axis import save_mz_axis
from constellation.massspec.sweep import engine
from constellation.massspec.sweep.engine import SweepSettings, run_identity, sweep
from constellation.massspec.sweep.evidence import EvidenceGate
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.reduce import QuerySummaryReducer
from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, ShadowSettings, exposure, shadow_cells

_PLAN = w._plan()
_X = float(_PLAN.isotopes.mz[0])


def _scans(mz, intensity, *, lo=_X - 2.0, hi=_X + 8.0, start=300.0, end=1500.0, plan=_PLAN, **more):
    """Codex's ``probe.scans``: both MS1 scans hold ``mz`` at ``intensity``,
    acquired over [start, end] (or ``scan_windows``)."""
    s = w._purity_scans(plan, [{}] * 2, [0, 0], window=(lo, hi))
    for a in s[::2]:
        a.update(mz=np.asarray(mz, float), intensity=np.asarray(intensity, float), scan_window_lower=start,
                 scan_window_upper=end, **more)  # fmt: skip
    return with_scan_stats(s)


def _share(bundle, plan=_PLAN, *, axis=None, totals=None, layout="scan_major", query=0, **kw) -> dict | None:
    """The MS2 scan's row of the co-isolation share for ``query`` (None
    where it has none)."""
    totals = totals or w.window_totals(bundle, mz_axis=axis, store=False)
    settings = SweepSettings(w._TOL, mz_axis=axis, **kw.pop("settings", {}))
    t = sweep(bundle, plan, settings, reducers=[w._Purity(totals)], layout=layout, **kw).table("purity")
    rows = [r for r in t.to_pylist() if r["query"] == query and r["scan"] == 2]
    return rows[0] if rows else None


_LAYOUTS = ["scan_major", "precursor_major"]


def _every_path(tmp_path, bundle, plan, totals):
    """The share's row on every path a sweep takes: in memory, on disk with
    one and two workers, spilled, and precursor-major."""
    out = {}
    for name, layout, workers, spill, disk in [("memory", "scan_major", 1, False, False),
                                               ("disk", "scan_major", 1, False, True),
                                               ("disk2", "scan_major", 2, False, True),
                                               ("spill", "scan_major", 1, True, False),
                                               ("precursor", "precursor_major", 1, False, False)]:  # fmt: skip
        settings = dict(memory_rows=1 if spill else 1 << 20, shard_rows=1)
        kw = dict(work_dir=tmp_path / f"work-{name}") if disk else {}
        out[name] = _share(bundle, plan, totals=totals, layout=layout, workers=workers, settings=settings, **kw)
    return out


# ── High ──────────────────────────────────────────────────────────────


def test_h7_a_plan_without_an_envelope_has_the_same_share_on_every_path(tmp_path):
    """A plan built with no envelope was M0 alone in memory and the whole
    envelope after a disk round trip: 0.1 and 1 for one input, and a row
    on one path and none on another."""
    plan = replace(_PLAN, envelope=None)
    m1 = float(_PLAN.isotopes.mz[1])
    assert plan.envelope is not None
    back = QueryPlan.from_tables(*plan.to_tables())
    np.testing.assert_array_equal(back.envelope.mz, plan.envelope.mz)
    np.testing.assert_array_equal(back.envelope.share, plan.envelope.share)
    for name, lo, hi in [("wide", _X - 2.0, _X + 8.0), ("narrow", _X + 0.4, _X + 0.6)]:
        bundle = w._bundle(tmp_path, _scans([_X, m1], [10.0, 90.0], lo=lo, hi=hi), name)
        rows = _every_path(tmp_path / name, bundle, plan, w.window_totals(bundle, store=False))
        assert all(r is not None for r in rows.values()), (name, rows)
        assert [r["purity"] for r in rows.values()] == [pytest.approx(1.0)] * len(rows), (name, rows)


def test_h8_a_query_with_no_isolation_anchor_is_unknown(tmp_path):
    """Compiled without its precursor m/z, a query had an empty envelope and
    so a complete zero for a pure signal; unanchored, it is unknown."""
    plan = w.compile_queries(_PLAN.targets, levels=[1, 2], channels=w._COVER, derive_precursor_mz=False)
    bundle = w._bundle(tmp_path, _scans([_X], [25.0]))
    for layout in _LAYOUTS:
        r = _share(bundle, plan, layout=layout)
        assert r is not None and r["purity"] is None and r["complete"] is False, (layout, r)


def _on_axis(tmp_path, name, scans, axis):
    bundle = w._bundle(tmp_path, scans, name)
    save_mz_axis(bundle, axis)
    return bundle


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_h9_acquisition_is_judged_on_the_axis_the_points_are_matched_on(tmp_path, layout):
    """A curve moves the points; the scan's acquired range moves with them
    (+0.003 Th: a point stored at x + 0.003 is x, a range stored from
    x + 0.001 starts at x − 0.002)."""
    up, down = w._axis("c", 0.003), w._axis("c", -0.003)
    # M0 acquired after correction: 25 of 100.
    b = _on_axis(tmp_path, "outside", _scans([_X + 0.003, _X + 0.05], [25.0, 75.0], start=_X + 0.001, lo=_X - 0.1,
                                              hi=_X + 0.1), up)  # fmt: skip
    r = _share(b, axis="c", layout=layout)
    assert r["purity"] == pytest.approx(0.25) and r["complete"] is True
    # M0 not acquired after correction (the range starts at x + 0.002):
    # unknown, not a complete zero.
    b = _on_axis(tmp_path, "inside", _scans([_X + 0.05], [75.0], start=_X - 0.001, lo=_X - 0.1, hi=_X + 0.1), down)
    r = _share(b, axis="c", layout=layout)
    assert r["purity"] is None and r["complete"] is False
    # A narrow window the corrected range covers: its total, not null.
    b = _on_axis(tmp_path, "zero", _scans([_X + 0.003], [25.0], start=_X + 0.001, lo=_X - 0.001, hi=_X + 0.0005), up)
    r = _share(b, axis="c", layout=layout)
    assert r["total_prev"] == pytest.approx(25.0) and r["total_next"] == pytest.approx(25.0)
    # A range ending at x + 0.05 stored ends at x + 0.047: 97 % of x ± 0.05.
    b = _on_axis(tmp_path, "covered", _scans([_X + 0.003], [25.0], end=_X + 0.05, lo=_X - 0.05, hi=_X + 0.05), up)
    r = _share(b, axis="c", layout=layout)
    assert r["coverage_prev"] == pytest.approx(0.97) and r["partial"] is True


class _Cells:
    """Each level's cells of query 0 at its first channel (MS1, scan 1) and
    channel 5 (MS2, scan 2), kept on the class."""

    name, zero_fills, gated = "cells", True, False
    schema = pa.schema([("x", pa.int64())])
    seen: dict = {}

    def reduce(self, batch):
        for level, channel, scan in ((1, 0, 1), (2, 5, 2)):
            c = batch.cells(level)
            at = np.flatnonzero((c.query == 0) & (c.channel == channel) & (c.scan == scan))
            if at.size and c.shadow_count is not None:
                # (``shadow_exposed_hits`` is new with the fix: None before it.)
                type(self).seen[level] = {k: None if getattr(c, k, None) is None else getattr(c, k)[at].tolist()
                                          for k in ("matched", "shadow_count", "shadow_exposed",
                                                    "shadow_exposed_hits")}  # fmt: skip
        return pa.table({"x": [1]}, schema=self.schema)


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_h9_a_cell_on_a_curve_has_its_shadows_and_their_exposure(tmp_path, layout):
    """A channel and a shadow (+4 at MS2, +8 at MS1) stored 0.003 Th above
    their theoretical m/z, the scan starting 0.001 above the channel: on the
    curve's axis the channel and every shadow position is acquired, at MS1
    and MS2 (it was count and exposure −1). At MS1 the plan's isotope
    channels reach M+7, so +4 to +7 are the precursor's own isotopes, not
    chance, and are not exposed (M7, Codex's re-review of §1.3), nor is +8,
    its M+8 at its own m/z within 17 ppm of its position (the second Claude
    review of §1.3, F2; its M+9, 19 ppm away, is below the PI's floor of
    10⁻⁶ of its apex, so chance; the shadow is planted at +10, 21 ppm from
    its M+10): 15 of the 20 positions above the channel."""
    y, z = float(_PLAN.fragments.mz[5]), int(_PLAN.fragments.fragment_charge[5])
    s = _scans([_X + 0.003, _X + 0.003 + 10 * MASS_CLUSTER_SPACING / 2], [25.0, 25.0], start=_X + 0.001)
    s[1].update(mz=np.array([y + 0.003, y + 0.003 + 4 * MASS_CLUSTER_SPACING / z]), intensity=np.ones(2),
                scan_window_lower=y + 0.001)  # fmt: skip
    b = _on_axis(tmp_path, "shift", s, w._axis("a", 0.003))
    _Cells.seen = {}
    # MS1 shadows are scan-major only (precursor-major reads MS1 by m/z).
    levels = (1, 2) if layout == "scan_major" else (2,)
    sweep(b, _PLAN, SweepSettings(w._TOL, shadows=dict.fromkeys(levels, True), mz_axis="a"), reducers=[_Cells()],
          layout=layout)  # fmt: skip
    for level in levels:
        got = _Cells.seen[level]
        exposed = {1: 15, 2: 20}[level]
        assert got["matched"] == [True] and got["shadow_count"] == [1] and got["shadow_exposed"] == [exposed], \
            (level, got)  # fmt: skip
        assert got["shadow_exposed_hits"] == [1]


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_h10_a_shadow_rate_is_of_the_positions_its_scan_acquired(tmp_path, layout):
    """Every one of the 40 positions planted, the lowest's centre not
    acquired but its point moved inside: 40 hits for 39 acquired. The rate
    is of the hits among the acquired, 39/39; with none acquired, 0/0.
    Since the PI's decision of 2026-12-27 the b2²⁺'s own water loss and
    its isotopes (k = −18..−16) are its own, neither hit nor exposed: 36/36."""
    y, z = float(_PLAN.fragments.mz[5]), int(_PLAN.fragments.fragment_charge[5])
    pts = y + np.r_[-23:-3, 4:24] * MASS_CLUSTER_SPACING / z
    edge = _scans([_X + 0.003], [25.0], start=_X + 0.001)
    moved = pts.copy()
    moved[0] += 0.0002
    edge[1].update(mz=moved, intensity=np.ones(pts.size), scan_window_lower=pts[0] + 0.0001)
    gap = _scans([_X + 0.003], [25.0], start=_X + 0.001)
    gap[1].update(mz=np.array([pts[-1] + 0.0002]), intensity=np.ones(1), scan_window_lower=y - 0.01,
                  scan_windows=[dict(lower=y - 0.01, upper=y + 0.01), dict(lower=pts[-1] + 0.0001, upper=1500.0)])  # fmt: skip
    for name, s, want in [("edge", edge, (36, 36)), ("gap", gap, (0, 0))]:
        b = w._bundle(tmp_path, s, name)
        _Cells.seen = {}
        sweep(b, _PLAN, SweepSettings(w._TOL, shadows={2: dict(cells="eligible")}), reducers=[_Cells()],
              layout=layout)  # fmt: skip
        got = _Cells.seen[2]
        assert (got["shadow_exposed_hits"][0], got["shadow_exposed"][0]) == want, (name, got)
        assert got["shadow_exposed_hits"][0] <= got["shadow_exposed"][0]


def test_h11_a_point_on_a_bound_of_a_varying_curve_is_acquired(tmp_path):
    """A shift from −0.097 to +0.103 Th over x ± 20 (+0.003 at x) and a scan
    starting at x: the point at x was reconstructed 2e-12 Th below the
    bound and lost (own 0, total 75)."""
    axis = replace(w._axis("c", 0.003), table=pa.table({"level": pa.array([1, 1], pa.int8()),
                                                        "mz": [_X - 20.0, _X + 20.0],
                                                        "shift_th": [-0.097, 0.103]}))  # fmt: skip
    b = _on_axis(tmp_path, "curve", _scans([_X, _X + 5.0], [25.0, 75.0], start=_X), axis)
    for layout in _LAYOUTS:
        r = _share(b, axis="c", layout=layout)
        assert (r["own_prev"], r["total_prev"]) == (pytest.approx(25.0), pytest.approx(100.0)), layout
        assert r["purity"] == pytest.approx(0.25)


def test_h12_points_changed_under_their_file_times_are_another_run(tmp_path):
    """One run's peak parts replaced by another's, their file times
    restored: the run's identity is its content, so the totals of the old
    points are refused and new ones made (22/21 = 1.047 before)."""
    a, b = (w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, float(i), 100.0 - i]), str(i)) for i in (21, 22))
    old = w.window_totals(a)
    assert _share(a, totals=old)["purity_unclipped"] == pytest.approx(1.0)
    for pa_, pb in zip(peak_paths(a), peak_paths(b), strict=True):
        st = pa_.stat()
        shutil.copyfile(pb, pa_)
        os.utime(pa_, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert run_identity(a) == run_identity(b) != old.source
    with pytest.raises(ValueError):
        _share(a, totals=old)
    assert _share(a, totals=w.window_totals(a))["purity_unclipped"] == pytest.approx(1.0)


def test_h13_a_curve_saved_again_during_a_sweep_is_not_read(tmp_path):
    """The curve is saved again under its key just after the sweep resolves
    it: every later read is of the curve resolved (purity 0.25), never the
    new one (0 before)."""
    b = w._bundle(tmp_path, _scans([_X, _X + 5.0], [25.0, 75.0]))
    load = engine._load_axis

    def racing(bundle, settings):
        axis = load(bundle, settings)
        if not settings._mz_axis_digest:
            save_mz_axis(bundle, w._axis("a", 0.3))
        return axis

    for layout, kw in [("scan_major", {}), ("scan_major", dict(workers=2, work_dir=tmp_path / "work")),
                       ("precursor_major", {})]:  # fmt: skip
        save_mz_axis(b, w._axis("a", 0.0))
        totals = w.window_totals(b, mz_axis="a", store=False)
        with patch.object(engine, "_load_axis", racing):
            r = _share(b, axis="a", totals=totals, layout=layout, **kw)
        assert r["purity"] == pytest.approx(0.25), (layout, kw)


def _peak(fn, *args, **kw):
    tracemalloc.start()
    try:
        out = fn(*args, **kw)
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _group(n, width, *, assigned=False, gaps=0, nan=False, max_elements=1 << 21):
    """Codex's ``perf.group``: one window group of ``n`` MS2 scans of
    ``width`` points, ``n`` queries sharing one channel at 500 Th whose +4
    shadow every point is, each eligible in its own scan only."""
    from constellation.massspec.sweep.reduce import Ledger

    row = np.arange(n)
    rt = row.astype(float)
    mz = np.full(n * width, 500 + 4 * 1.000495)
    if nan:
        mz[-1] = np.nan
    ledger = Ledger(scan=row + 1, level=row * 0 + 2, rt=rt, lower=np.full(n, 100.0), upper=np.full(n, 2000.0),
                    n_points=row * 0 + width,
                    gap_offsets=np.arange(n + 1) * gaps if gaps else None,
                    gap_lower=np.tile(np.arange(gaps) + 1000.0, n), gap_upper=np.tile(np.arange(gaps) + 1000.5, n))  # fmt: skip
    block = SimpleNamespace(mz=mz, intensity=np.ones(n * width), offsets=np.arange(n + 1) * width, rt=rt,
                            scan=row + 1, ledger=ledger, ledger_rows=row)  # fmt: skip
    bounds = (rt * 0, rt * 0 + n) if assigned else (rt, rt)
    args = (block, row, np.full(n, 500.0), np.ones(n), row, row * 0, None, lambda q, r: q == r,
            ShadowSettings(cells="eligible"), 2, dict(kernel="auto", max_elements=max_elements), bounds)  # fmt: skip
    import inspect

    kw = dict(assigned=row + 1) if assigned and "assigned" in inspect.signature(engine._group_shadows).parameters else {}
    return args, kw


def test_h14_shadows_of_assigned_scans_cost_their_cells(tmp_path):
    """One isolation window, a broad RT interval, each query assigned its
    own scan: every interval pair was built before the assignment was
    applied, 8 / 33 / 132 MB for 500 / 1,000 / 2,000 cells. Linear now."""
    peaks = []
    for n in (500, 1000, 2000):
        args, kw = _group(n, 1, assigned=True)
        sh, peak = _peak(engine._group_shadows, *args, **kw)
        assert sh.n == n and (sh.count == 1).all()
        peaks.append(peak)
    # Linear (4×, where pairing every scan of the interval first was 16×).
    assert peaks[2] < 6.0 * peaks[0], peaks
    assert peaks[2] < 20e6, peaks


# ── Medium ────────────────────────────────────────────────────────────


def test_m9_a_nan_rt_bound_is_unbounded_and_one_bound_alone_is_refused(tmp_path):
    """``rt_lo`` NaN on one query of an Arrow plan poisoned the other's unit
    precursor-major (1 scan-major, 0 precursor-major); ``ms1_rt_hi`` given
    without ``ms1_rt_lo`` was read as no bound at all."""
    q, c = _PLAN.to_tables()
    q = q.set_column(q.schema.get_field_index("rt_lo"), "rt_lo", pa.array([-np.inf, np.nan]))
    plan = QueryPlan.from_tables(q, c)
    assert np.isneginf(plan.rt_lo).all()
    b = w._bundle(tmp_path, _scans([_X], [10.0]))
    rows = {layout: _share(b, plan, layout=layout) for layout in _LAYOUTS}
    assert rows["scan_major"] == rows["precursor_major"] and rows["scan_major"]["purity"] == pytest.approx(1.0)
    q, c = _PLAN.to_tables()
    q = q.drop(["ms1_rt_lo"])
    q = q.set_column(q.schema.get_field_index("ms1_rt_hi"), "ms1_rt_hi", pa.array([10.0, 10.0]))
    with pytest.raises(ValueError, match="ms1_rt"):
        QueryPlan.from_tables(q, c)


def test_m10_shadow_memory_is_bounded_by_the_group(tmp_path):
    """Seven gaps per scan in one map chunk (77 MB before, 26 MB without
    gaps), and exposure of 65,536 cells with one gap on the reduce path
    (258 MB before). A chunk is the kernel's budget of positions whatever
    the gaps; what grows with the cells is their rows."""
    plain = _peak(engine._group_shadows, *_group(6553, 1)[0])[1]
    gaps = _peak(engine._group_shadows, *_group(6553, 1, gaps=7)[0])[1]
    assert gaps < 1.1 * plain, (plain, gaps)
    args, kw = _group(26212, 1, gaps=7, max_elements=1 << 18)
    sh, peak = _peak(engine._group_shadows, *args, **kw)
    assert sh.n == 26212 and peak < 20e6, peak
    from constellation.massspec.sweep.reduce import Ledger

    n = 65536
    ledger = Ledger(scan=np.array([1]), level=np.array([2]), rt=np.ones(1), lower=np.array([100.0]),
                    upper=np.array([2000.0]), n_points=np.ones(1), gap_offsets=np.array([0, 1]),
                    gap_lower=np.array([503.5]), gap_upper=np.array([505.0]))  # fmt: skip
    got, peak = _peak(exposure, ledger, np.zeros(n, int), np.full(n, 500.0), np.ones(n), ShadowSettings())
    assert peak < 48e6, peak
    # 40 positions at 500 + kΔ (|k| from 4 to 23), the gap holding k = 4.
    assert (np.asarray(got) == 39).all()


def test_m10_a_groups_points_are_looked_over_once(tmp_path):
    """Every shadow chunk compacted the whole group's finite points again:
    0.4 / 1.6 / 5.6 million visits for 0.2 / 0.4 / 0.8 million points."""
    import constellation.massspec.sweep.kernel as k

    for n in (10000, 40000):
        visits = []
        finite = k._finite_points

        def counted(mz, intensity, offsets, rows, _f=finite):
            visits.append(int((offsets[rows + 1] - offsets[rows]).sum()))
            return _f(mz, intensity, offsets, rows)

        args, kw = _group(n, 20)
        with patch.object(k, "_finite_points", counted):
            engine._group_shadows(*args, **kw)
        assert sum(visits) <= 2 * n * 20, (n, sum(visits), len(visits))


class _Warm(w._Purity):
    """Records, in a file, each call's process and whether the totals'
    columns were already made in it."""

    def __init__(self, totals, path):
        super().__init__(totals)
        self.path = path

    def reduce(self, batch):
        from constellation.massspec.sweep import windows

        warm = self.totals.key in {key for _, key in getattr(windows, "_COLUMNS", {})}
        out = super().reduce(batch)
        with self.path.open("a") as f:
            print(os.getpid(), int(warm), file=f)
        return out


def test_m11_stored_totals_travel_by_path_and_are_made_once_per_process(tmp_path):
    """Twelve reduce buckets on two workers each made the totals' columns
    again; a stored totals is pickled by its path, and its columns are
    made once per process."""
    b = w._bundle(tmp_path, _scans([_X], [25.0]))
    t = w.window_totals(b)
    one, two = pickle.loads(pickle.dumps(t)), pickle.loads(pickle.dumps(t))
    assert one.table.equals(t.table) and one == t
    assert len(pickle.dumps(t)) < len(pickle.dumps(t.table))
    assert one._columns is two._columns
    plan = w.compile_queries(pa.Table.from_pylist([dict(target_id=i, modified_sequence="PEPTIDEK", precursor_charge=2)
                                                   for i in range(12)], schema=w.XIC_TARGET_TABLE),
                             levels=[1, 2], channels=w._COVER)  # fmt: skip
    log = tmp_path / "calls"
    sweep(b, plan, SweepSettings(w._TOL, reduce_rows=1), workers=2, work_dir=tmp_path / "work",
          reducers=[_Warm(t, log)])  # fmt: skip
    calls = [tuple(map(int, line.split())) for line in log.read_text().splitlines()]
    assert len(calls) > 2
    cold = {}
    for pid, warm in calls:
        cold[pid] = cold.get(pid, 0) + (1 - warm)
    assert all(v <= 1 for v in cold.values()), calls


def test_m11_the_share_of_an_assigned_batch_costs_its_batch(tmp_path):
    """100,000 queries, a batch of one, each assigned a scan: the share
    held 3.3 MB (eligibility 0.6, the envelope's counts 0.8)."""
    from constellation.massspec.sweep import isolation
    from constellation.massspec.sweep.reduce import Matches, QueryBatch

    b = w._bundle(tmp_path, _scans([_X], [25.0]))
    ledger = engine._scan_metadata(b)
    ledger.n_points[:] = ledger.peak_count
    totals = w.window_totals(b)
    # A plan's arrays are sealed (the fifth Claude review of §1.3, M-1): the
    # scan is assigned through ``with_bounds``.
    plan = _PLAN.take(np.zeros(100000, np.int64)).with_bounds(assigned_scan=np.full(100000, 2))
    plan.isolation_points  # noqa: B018 (made once, as a sweep has it)
    batch = QueryBatch(plan=plan, queries=np.array([0]), matches=Matches.empty(), scans=ledger,
                       scan_order=ledger.order(), settings=SweepSettings(w._TOL))  # fmt: skip
    w.co_isolation(batch, totals)
    _, peak = _peak(batch.eligible, 2)
    assert peak < 1e5, peak
    _, peak = _peak(isolation.transmission, plan.envelope, plan.isolation, np.array([0]), np.array([450.0]),
                    np.array([480.0]))  # fmt: skip
    assert peak < 1e5, peak
    _, peak = _peak(w.co_isolation, batch, totals)
    assert peak < 1e5, peak


def test_m11_a_subsets_isolation_points_are_the_plans_restricted():
    """A batch's isolation points are gathered from its own isotopes, not
    found by a mask over the plan's: the same arrays in the same order."""
    from constellation.massspec.sweep.isolation import _restrict

    plan = w.compile_queries(pa.Table.from_pylist([dict(target_id=i, modified_sequence=s, precursor_charge=z)
                                                   for i, (s, z) in enumerate([("PEPTIDEK", 2), ("PEPTIDER", 3),
                                                                               ("ELVISLIVESK", 2)] * 30)]),
                             levels=[1, 2], channels=w._COVER)  # fmt: skip
    plan = replace(plan, precursor_mz=np.where(np.arange(plan.n_queries) % 7 == 3, np.nan, plan.precursor_mz),
                   envelope=None)  # fmt: skip
    points = plan.isolation_points
    rng = np.random.default_rng(3)
    for size in (1, 3, 10):
        queries = np.sort(rng.choice(plan.n_queries, size, replace=False))
        got = _restrict(points, queries)
        want = _restrict(tuple(points), queries)
        for g, e in zip(got, want, strict=True):
            np.testing.assert_array_equal(g, e)


def test_m12_a_point_of_no_mz_is_not_evidence(tmp_path):
    """One matched fragment of intensity 1 and a NaN m/z of intensity 2:
    the NaN took the top peak, failing the gate, and halved the percentile."""
    y = float(_PLAN.fragments.mz[5])
    for mz in ([y], [y, np.nan]):
        s = _scans([_X], [10.0])
        s[1].update(mz=np.array(mz), intensity=np.arange(len(mz)) + 1.0)
        b = w._bundle(tmp_path, s, f"gate{len(mz)}")
        t = sweep(b, _PLAN, SweepSettings(w._TOL, gate=EvidenceGate(min_fragments=1, min_consecutive=1, top_peaks=1),
                                          point_features={2: ["percentile"]}),
                  reducers=[QuerySummaryReducer()])  # fmt: skip
        at = t.matches.level == 2
        assert np.asarray(t.matches.features["percentile"])[at].tolist() == [1.0], mz
        assert t.matches.point_index[at].tolist() == [0], mz
        assert t.table("query_summary")["passed"].to_pylist()[0] is True, mz


def test_m13_a_share_at_another_mass_is_not_complete(tmp_path):
    """A precursor m/z supplied 0.05 Th off the sequence's: null purity but
    ``complete`` true. And a channel table naming M0 twice let the second
    add 75 unrelated units (0.25 → 1): refused."""
    m = _X + 0.05
    plan = w.compile_queries(pa.Table.from_pylist([dict(target_id=0, modified_sequence="PEPTIDEK", precursor_charge=2,
                                                        precursor_mz=m)], schema=w.XIC_TARGET_TABLE),
                             levels=[1, 2], channels=w._COVER)  # fmt: skip
    b = w._bundle(tmp_path, _scans([m], [25.0], lo=m - 0.025, hi=m + 0.025), "override")
    r = _share(b, plan)
    assert r["purity"] is None and r["complete"] is False
    q, c = _PLAN.to_tables()
    iso = c.column("isotope").to_pylist()
    iso[6] = 0
    b = w._bundle(tmp_path, _scans([_X, float(_PLAN.isotopes.mz[6])], [25.0, 75.0]), "dupe")
    # Refused where the tables are given, since the second Claude review of
    # ladder-evidence §1.3 (M-B: given tables are held to their queries).
    with pytest.raises(ValueError, match="isotope"):
        dupe = QueryPlan.from_tables(q, c.set_column(c.schema.get_field_index("isotope"), "isotope",
                                                     pa.array(iso, pa.int8())))  # fmt: skip
        _share(b, dupe)


def test_m14_a_read_only_bundle_is_read_once_per_identity(tmp_path):
    """Read-only, the identity's cache could not be written, so every call
    read every file again: 9 file hashes for the totals, 15 for a sweep of
    four shards. Since Codex's fourth review of §1.5 an operation reads its
    files once for the identity and once more to check them before it
    returns (nothing is kept between operations: a stat cannot say that a
    file's bytes are the ones read), never once per shard; and storing the
    totals warns."""
    import constellation.massspec.precursor_major as pm

    b = w._bundle(tmp_path, w._dia_scans(2), "ro")
    files = len(peak_paths(b)) + 1
    b.chmod(0o555)
    try:
        with patch.object(pm, "_content_digest", wraps=pm._content_digest) as h:
            totals = w.window_totals(b, store=False)
            assert h.call_count == 2 * files
            res = sweep(b, _PLAN, SweepSettings(w._TOL, shard_rows=500), reducers=[w._Purity(totals)],
                        work_dir=tmp_path / "work")  # fmt: skip
            assert len(list((res.work / "scans").glob("*.parquet"))) > 1
            assert h.call_count == 4 * files
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stored = w.window_totals(b)
        assert any("not writable" in str(x.message) for x in caught), caught
        assert stored.table.equals(totals.table)
    finally:
        b.chmod(0o755)


def test_m15_nested_acquired_ranges_are_merged(tmp_path):
    """Ranges [−2, 5], [−1, 1], [6, 8] about x: 9 of the window's 10 Th
    acquired, not a gap invented from 1 to 5. (Codex's points were at x + 2
    and x + 4, within 20 ppm of M+4 and M+8, so 0.75 of them is the
    precursor's own; these are off its isotopes.)"""
    s = _scans([_X, _X + 2.25, _X + 4.25], [25.0, 50.0, 25.0], start=_X - 2, end=_X + 8,
               scan_windows=[dict(lower=_X - 2, upper=_X + 5), dict(lower=_X - 1, upper=_X + 1),
                             dict(lower=_X + 6, upper=_X + 8)])  # fmt: skip
    b = w._bundle(tmp_path, s)
    for layout in _LAYOUTS:
        r = _share(b, layout=layout)
        assert r["coverage_prev"] == pytest.approx(0.9) and r["total_prev"] == pytest.approx(100.0), layout
        assert r["purity"] == pytest.approx(0.25)
    assert w._brute_totals(s)[2][2:] == (100.0, 100.0, pytest.approx(0.9), pytest.approx(0.9))


def test_m16_forced_point_matching_of_mixed_tolerances_is_bounded():
    """Point-driven, one channel of 9 Da among 0.0001 Da ones widened every
    point by 9 Da: 72 MB for 1,000 channels. The same rows as
    channel-driven, at its cost."""
    from constellation.massspec.sweep.kernel import match_group
    from constellation.massspec.sweep.rules import AnyWithin, Nearest, SumWithin

    n = 1000
    mz = np.linspace(400.0, 408.0, n)
    tol = np.full(n, 0.0001)
    tol[0] = 9.0
    for rule in (AnyWithin(), Nearest(), SumWithin()):
        args = (mz, np.arange(n) + 1.0, np.array([0, n]), np.array([0]), mz, rule, tol, "Da")
        point, peak = _peak(match_group, *args, kernel="point", max_elements=5000)
        channel = match_group(*args, kernel="channel", max_elements=5000)
        assert peak < 4e6, (rule, peak)
        for f in ("row", "channel", "point", "n_points", "mz", "intensity"):
            np.testing.assert_array_equal(getattr(point, f), getattr(channel, f), err_msg=f"{rule} {f}")
    # Many distinct tolerances fall back to the channel-driven kernel.
    tol = np.linspace(0.0001, 0.001, n)
    args = (mz, np.ones(n), np.array([0, n]), np.array([0]), mz, AnyWithin(), tol, "Da")
    a, b = match_group(*args, kernel="point"), match_group(*args, kernel="channel")
    np.testing.assert_array_equal(a.channel, b.channel)


# ── Low ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bad", [dict(count="points", cap=np.nan), dict(cap=2.5), dict(cap=np.inf),
                                 dict(spacing=np.inf), dict(spacing=-1.0), dict(tolerance_ppm=np.inf),
                                 dict(tolerance_ppm=np.nan)])  # fmt: skip
def test_l17_shadow_settings_out_of_their_domain_are_refused(bad):
    with pytest.raises(ValueError):
        ShadowSettings(**bad)


def test_l18_brackets_widen_an_ms1_interval_and_never_narrow_it(tmp_path):
    b = w._bundle(tmp_path, _scans([_X], [25.0]))
    plan = replace(_PLAN, ms1_rt_lo=np.array([-10.0, -15.0]), ms1_rt_hi=np.array([40.0, 50.0]),
                   rt_lo=np.full(2, 4.0), rt_hi=np.full(2, 6.0))  # fmt: skip
    lo, hi = w.with_ms1_brackets(plan, b).rt_bounds(1)
    assert lo.tolist() == [-10.0, -15.0] and hi.tolist() == [40.0, 50.0]
    plan = replace(plan, ms1_rt_lo=None, ms1_rt_hi=None)
    lo, hi = w.with_ms1_brackets(plan, b).rt_bounds(1)
    assert lo.tolist() == [0.0, 0.0] and hi.tolist() == [10.0, 10.0]


def _half_ppm(q, ppm):
    import torch

    from constellation.core.signal.matching import tolerance_window

    return tolerance_window(torch.from_numpy(np.asarray(q, np.float64)), ppm, "ppm").numpy()


def test_l20_the_shadow_search_is_the_any_rule(tmp_path):
    """The shadow search is its own binary search, not either kernel: held
    to ``AnyWithin`` through ``match_group`` at the same positions, and to a
    brute force for the top intensity, over ties, NaN m/z and intensity,
    points on the tolerance's bounds and one float step past them, and
    scans with none."""
    from constellation.massspec.sweep.kernel import match_group
    from constellation.massspec.sweep.rules import AnyWithin
    from constellation.massspec.sweep.shadows import positions

    settings = ShadowSettings()
    rng = np.random.default_rng(7)
    channel_mz = np.array([400.0, 400.0 + 1e-3, 612.3, 900.0])
    charge = np.array([1, 2, 3, 2])
    pos = positions(channel_mz, charge, settings)
    half = _half_ppm(pos, settings.tolerance_ppm)
    lo, hi = pos - half, pos + half
    scans = []
    for s in range(5):
        pick = rng.random(pos.shape) < 0.4
        mz = [pos[pick] + rng.uniform(-0.5, 0.5, pick.sum()) * (hi - lo)[pick]]
        mz += [lo[pick][::3], hi[pick][1::3], np.nextafter(lo[pick][2::3], -np.inf), np.nextafter(hi[pick][::4], np.inf)]
        mz += [pos[pick][::5]] * 2  # ties
        mz += [np.full(2, np.nan)] if s % 2 else []
        mz = np.sort(np.concatenate(mz)) if s != 3 else np.empty(0)
        scans.append(mz)
    offsets = np.r_[0, np.cumsum([m.size for m in scans])]
    points = np.concatenate(scans)
    intensity = rng.uniform(1, 100, points.size)
    intensity[rng.random(points.size) < 0.1] = np.nan
    rows = np.arange(len(scans))
    cell_row = np.repeat(rows, channel_mz.size)
    cell_channel = np.tile(np.arange(channel_mz.size), len(scans))
    cell, count, mean, hits = shadow_cells(points, intensity, offsets, rows, channel_mz, charge, cell_row,
                                           cell_channel, settings)  # fmt: skip
    k = pos.shape[1]
    got = np.zeros((cell_row.size, k), bool)
    got[cell] = (hits[:, None] >> np.arange(k)[None, :]) & 1
    flat = pos[cell_channel].ravel()
    m = match_group(points, intensity, offsets, rows, pos.ravel(), AnyWithin(), settings.tolerance_ppm, "ppm",
                    kernel="channel")  # fmt: skip
    want = np.zeros((len(scans), pos.size), bool)
    want[m.row, m.channel] = True
    want = want[cell_row][:, None, :].reshape(cell_row.size, -1)
    sel = cell_channel[:, None] * k + np.arange(k)[None, :]
    want = np.take_along_axis(want, sel, axis=1)
    np.testing.assert_array_equal(got, want)
    assert (count == got[cell].sum(axis=1)).all()
    for i, c in enumerate(cell):
        tops = []
        for j in np.flatnonzero(got[c]):
            seg = slice(offsets[cell_row[c]], offsets[cell_row[c] + 1])
            q = flat[c * k + j]
            h = _half_ppm(np.array([q]), settings.tolerance_ppm)[0]
            inside = (points[seg] >= q - h) & (points[seg] <= q + h)
            top = np.fmax.reduce(intensity[seg][inside]) if inside.any() else np.nan
            tops.append(top)
        assert mean[i] == pytest.approx(np.sum(tops) / len(tops), nan_ok=True)
