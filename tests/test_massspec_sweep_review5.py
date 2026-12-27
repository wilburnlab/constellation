"""The Claude review of §1.5 (``docs/plans/sweep.md``, "Decisions after the
Claude review of §1.5"): one test per finding, from the reviewers' probes
(``/var/tmp/claude-review/s15-{boundaries,science,execution}``), each
failing on 06326b7 unless its docstring says it pins a fix already there.
``x`` is PEPTIDEK 2+ M0, the MS1 scans at 0 and 10 s identical, the MS2
scan between them at 5 s, its window [x − 2, x + 8] unless said
otherwise."""

from __future__ import annotations

import os
import shutil
import tracemalloc
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_windows as w
from _massspec_fixtures import with_scan_stats
from test_massspec_sweep_review import _PLAN, _X, _scans
from constellation.massspec import precursor_major as pm
from constellation.massspec import scans as S
from constellation.massspec.bundle import peak_paths
from constellation.massspec.mz_axis import MzAxis, load_mz_axis, save_mz_axis
from constellation.massspec.sweep import schedule, shadows, windows
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.kernel import _half
from constellation.massspec.sweep.reduce import Ledger, QuerySummaryReducer
from constellation.massspec.sweep.shadows import ShadowSettings, shadow_cells

_ONE = pa.schema([("x", pa.int64())])


def _run(tmp_path, name="run"):
    return w._bundle(tmp_path, _scans([_X, _X + 5.0], [25.0, 75.0]), name)


def _count_reads(monkeypatch) -> list:
    """Every file whose content digest is taken from now on."""
    calls = []
    real = pm._content_digest
    monkeypatch.setattr(pm, "_content_digest", lambda p: calls.append(Path(p)) or real(p))
    return calls


# ── Boundaries and execution: the run's identity ─────────────────────


class _JoinsUndeclared(w._Purity):
    """A reducer that joins window totals and does not say so."""

    joins_by_run = False


def test_m1_the_run_is_read_only_for_a_reducer_that_joins_by_it(tmp_path, monkeypatch):
    """A sweep read every byte of the bundle twice (its identity, then
    again to verify it) whatever it ran: a sweep of one scan of RF30 cost
    two reads of the run, 31–229 s where the lab's runs live. Now: none for
    a scan-major sweep that joins nothing by run, one for precursor-major
    (its layout's key, the identity from the same read, and the peaks,
    which it does not read, not read again), two (read, verify) for a
    scan-major reducer that joins window totals; and a reducer that joins
    them without saying so is refused, not given a ledger naming no run."""
    b = _run(tmp_path)
    files = len(peak_paths(b)) + 1
    totals = w.window_totals(b, store=False)
    calls = _count_reads(monkeypatch)
    sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[QuerySummaryReducer()], scan_range=(1, 1))
    assert calls == []
    for reducer in (QuerySummaryReducer(), w._Purity(totals)):
        calls.clear()
        sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[reducer], layout="precursor_major")
        assert len(calls) == files, reducer
    calls.clear()
    sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[w._Purity(totals)])
    assert len(calls) == 2 * files
    with pytest.raises(ValueError, match="joins_by_run"):
        sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[_JoinsUndeclared(totals)])


class _Rewrites(w._Purity):
    """While the sweep runs, a file of the bundle is replaced by a new file
    of the same bytes (``convert --force`` replaces each part), or the
    precursor-major layout is built again."""

    joins_by_run = True

    def __init__(self, totals, bundle, what):
        super().__init__(totals)
        self.bundle, self.what = bundle, what

    def reduce(self, batch):
        if self.what == "layout":
            pm.build_precursor_major(self.bundle, force=True)
        else:
            part = peak_paths(self.bundle)[0]
            shutil.copyfile(part, part.with_suffix(".new"))
            os.replace(part.with_suffix(".new"), part)
        return super().reduce(batch) if self.joins_by_run else self.schema.empty_table()


def test_l4_points_replaced_during_a_sweep_by_the_same_bytes_are_refused(tmp_path):
    """The verification compared digests only: a part replaced by a new
    file a worker may have read half of passed when it ended in the same
    bytes. The files' stat (device, inode, size, times) is compared too."""
    b = _run(tmp_path)
    with pytest.raises(ValueError, match="changed during"):
        sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[_Rewrites(w.window_totals(b, store=False), b, "peaks")])


@pytest.mark.parametrize("joins", [True, False])
def test_e1_a_precursor_major_sweep_checks_the_files_it_read(tmp_path, joins):
    """A precursor-major sweep read the peaks again after it ran, which it
    never reads, and not the layout it did read: a layout built again under
    it passed. What it read (the layout's files, the scan metadata) is
    checked by their stat, whether or not a reducer joins by run."""
    b = _run(tmp_path)
    reducer = _Rewrites(w.window_totals(b, store=False), b, "layout")
    reducer.joins_by_run = joins
    with pytest.raises(ValueError, match="changed during"):
        sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[reducer], layout="precursor_major")


def test_e3_files_that_change_while_their_digests_are_taken_are_refused(tmp_path, monkeypatch):
    """``read_bundle`` takes every file's stat before and after it reads
    them all and refuses a change between: no test held it (a mutation
    that removed it passed every test). Pins a fix already on 06326b7."""
    b = _run(tmp_path)
    real = pm._content_digest

    def racing(path):
        out = real(path)
        if Path(path).name == "scan_metadata.parquet":
            part = peak_paths(b)[0]
            shutil.copyfile(part, part.with_suffix(".new"))
            os.replace(part.with_suffix(".new"), part)
        return out

    monkeypatch.setattr(pm, "_content_digest", racing)
    with pytest.raises(ValueError, match="changed while they were read"):
        pm.read_bundle(b)


def test_l1_totals_kept_by_the_previous_version_are_not_reused(tmp_path, monkeypatch):
    """The brackets changed (S3) and the version did not: totals kept by
    the code before were found under the same key and given as current."""
    b = _run(tmp_path)
    monkeypatch.setattr(windows, "WINDOW_TOTALS_VERSION", 5)
    old = windows.window_totals(b)
    path = b / "window_totals" / old.key / "totals.parquet"
    t = pq.read_table(path)
    at = t.schema.get_field_index("prev_total")
    doubled = [None if v is None else 2 * v for v in t.column(at).to_pylist()]
    pq.write_table(t.set_column(at, t.schema.field(at), pa.array(doubled, t.schema.field(at).type)), path)
    monkeypatch.undo()
    got = windows.window_totals(b, store=False)
    assert got.key != old.key
    assert got.table.column("prev_total").equals(windows.window_totals(b, recompute=True).table.column("prev_total"))


def test_l2_a_curve_with_a_knot_not_finite_is_refused_where_it_is_made_and_read(tmp_path):
    """The sweep refused a curve with a NaN knot; ``MzAxis``,
    ``load_mz_axis`` and ``scans.spectrum`` took it (NaN spectra)."""
    b = _run(tmp_path, "bad")
    for shift in (float("nan"), float("inf")):
        table = pa.table({"level": pa.array([1], pa.int8()), "mz": [_X], "shift_th": [shift]})
        with pytest.raises(ValueError, match="non-finite"):
            MzAxis(key="bad", table=table, parameters={})
    save_mz_axis(b, w._axis("bad", 0.0))
    (stored,) = [p for p in (b / "mz_axes").glob("*.parquet")]
    t = pq.read_table(stored)
    shift = t.column("shift_th").to_numpy().copy()
    shift[0] = np.nan
    pq.write_table(t.set_column(t.schema.get_field_index("shift_th"), t.schema.field("shift_th"), pa.array(shift)),
                   stored)  # fmt: skip
    with pytest.raises(ValueError, match="non-finite"):
        load_mz_axis(b, "bad")
    with pytest.raises(ValueError, match="non-finite"):
        S.spectrum(b, 1, mz_axis="bad")


def test_l3_digests_of_another_bundle_are_refused(tmp_path):
    """``find_precursor_major`` and ``layout_key`` took any digests ending
    in a file named ``scan_metadata.parquet``: a copy's judged a stale
    layout current."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    other = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 22.0, 78.0]), "B")
    copy = tmp_path / "A-copy"
    shutil.copytree(a, copy)
    for x, y in zip(peak_paths(a), peak_paths(other), strict=True):
        shutil.copyfile(y, x)  # A's layout is now stale
    assert pm.find_precursor_major(a) is None
    with pytest.raises(ValueError, match="not of its own"):
        pm.find_precursor_major(a, read=pm.read_bundle(copy))
    with pytest.raises(ValueError, match="not of its own"):
        pm.layout_key(a, read=pm.read_bundle(copy))
    # A list cut short can no longer be given: a read is read_bundle's, whole.
    own = pm.read_bundle(a)
    with pytest.raises(ValueError, match="put together"):
        pm.layout_key(a, read=replace(own, digests=own.digests[1:]))


class _Dense:
    name, gated, zero_fills = "dense", False, True
    schema = _ONE

    def reduce(self, batch):
        batch.dense(1)
        return pa.table({"x": [1]}, schema=_ONE)


def test_l5_the_dense_view_takes_the_gap_counts_of_its_rows_only(tmp_path, monkeypatch):
    """``np.diff`` over the whole ledger's gap offsets, per call: 8 bytes a
    scan of the run for a batch of one query."""
    from constellation.massspec.sweep import dense

    scans = _scans([_X], [25.0], scan_windows=[dict(lower=300.0, upper=400.0), dict(lower=420.0, upper=1500.0)])
    b = w._bundle(tmp_path, scans)
    seen = []

    class _Np:
        def __getattr__(self, name):
            return getattr(np, name)

        @staticmethod
        def diff(a, *args, **kw):
            seen.append(np.asarray(a).size)
            return np.diff(a, *args, **kw)

    monkeypatch.setattr(dense, "np", _Np())
    sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[_Dense()])
    assert len(scans) + 1 not in seen, seen


def test_e5_a_result_in_a_relative_work_dir_reads_after_a_change_of_directory(tmp_path, monkeypatch):
    """A relative ``work_dir`` gave a result whose parts were relative, so
    ``table()`` found nothing after a chdir (both layouts; predates the
    branch, the neighbour of Codex's M17)."""
    b = _run(tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    for layout in ("scan_major", "precursor_major"):
        want = sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[QuerySummaryReducer()],
                     layout=layout).table("query_summary")  # fmt: skip
        monkeypatch.chdir(tmp_path / "a")
        result = sweep(b, _PLAN, SweepSettings(w._TOL), reducers=[QuerySummaryReducer()], layout=layout, workers=2,
                       work_dir="rel")  # fmt: skip
        monkeypatch.chdir(tmp_path / "b")
        # (Not read before the chdir: a result keeps a table it has read.)
        assert result.table("query_summary").equals(want), layout


# ── Execution: the interval maximum's two halves (H17) ────────────────


def test_e2_each_distinct_interval_is_gathered_once(monkeypatch):
    """N channels sharing an m/z in a scan of N points, all within their
    one hit position's tolerance: the points gathered are N (one interval),
    not N² (each position its own). A mutation that gathered each position
    on its own passed every test. Pins a fix already on 06326b7."""
    gathered = []
    real = schedule.ragged_arange
    monkeypatch.setattr(schedule, "ragged_arange", lambda s, n: gathered.append(int(np.sum(n))) or real(s, n))
    n = 2000
    mz = np.linspace(504.001, 504.003, n)
    shadow_cells(mz, np.arange(n, dtype=float), np.array([0, n]), np.array([0]), np.full(n, 500.0), np.ones(n),
                 np.zeros(n, np.int64), np.arange(n), ShadowSettings(), finite=True)  # fmt: skip
    assert sum(gathered) == n, gathered


def test_e2_distinct_intervals_are_gathered_a_bounded_batch_at_a_time():
    """N channels whose +4 windows slide over a scan of N points, every
    interval distinct and about N/2 points: gathered at once, 31 / 119 /
    430 MB at N = 2,000 / 4,000 / 8,000; a batch at a time, flat. A
    mutation that gathered them at once passed every test. Pins a fix
    already on 06326b7."""
    settings = ShadowSettings(shifts=(4,))
    peaks = {}
    for n in (2000, 8000):
        h = float(_half(np.array([504.0]), 20.0, "ppm")[0])
        mz = np.linspace(504.0, 504.0 + 4 * h, n)
        q = 504.0 + h + 2 * h * (np.arange(n) + 0.5) / n
        intensity = np.random.default_rng(0).random(n)
        tracemalloc.start()
        cell, count, top, hits = shadow_cells(mz, intensity, np.array([0, n]), np.array([0]),
                                              q - 4 * settings.spacing, np.ones(n), np.zeros(n, np.int64),
                                              np.arange(n), settings, finite=True)  # fmt: skip
        peaks[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert cell.size == n
    assert peaks[8000] < 2 * peaks[2000], peaks


def test_e6_the_callers_budget_bounds_the_gather(monkeypatch):
    """``shadow_cells`` took the kernel's ``max_elements`` and gathered by
    a fixed 1M points whatever it was."""
    budgets = []
    real = shadows._interval_max
    monkeypatch.setattr(shadows, "_interval_max",
                        lambda *a, budget=shadows.INTERVAL_POINTS: budgets.append(budget) or real(*a, budget=budget))
    mz = np.array([504.0])
    shadow_cells(mz, np.ones(1), np.array([0, 1]), np.array([0]), mz - 4 * shadows.MASS_CLUSTER_SPACING, np.ones(1),
                 np.zeros(1, np.int64), np.zeros(1, np.int64), ShadowSettings(), finite=True,
                 max_elements=1000)  # fmt: skip
    assert budgets == [1000]


# ── Science ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", ["theory outside, observed inside", "theory inside, observed outside"])
def test_s1_the_querys_own_is_counted_by_the_totals_rule(tmp_path, case):
    """A lone peptide whose M+1 lies at the window's upper bound: the total
    counted its point by its observed m/z, the query's own by M+1's
    theoretical one, so the lone peptide was impure (0.67). Both count a
    point by where it was observed. (The second case, a point observed
    outside the window M+1's theory is inside, is a control: it is 1 on
    06326b7 too.)"""
    m0, m1 = float(_PLAN.isotopes.mz[0]), float(_PLAN.isotopes.mz[1])
    upper, observed = {"theory outside, observed inside": (m1 - m1 * 3e-6, m1 * (1 - 6e-6)),
                       "theory inside, observed outside": (m1 + m1 * 3e-6, m1 * (1 + 6e-6))}[case]  # fmt: skip
    scans = w._two_brackets(_PLAN, [m0, observed], [60.0, 30.0], window=(m0 - 0.5, upper))
    r = w._purity(tmp_path, _PLAN, scans)[(0, 2)]
    assert r["purity"] == pytest.approx(1.0), r


def _two_ms1_scans(low_range) -> list[dict]:
    """Three cycles of two MS1 scans, ``low_range`` holding the peptide's
    envelope and 700–1200 Th not, and an MS2 scan over [x − 2, x + 8]."""
    iso = _PLAN.isotopes
    own_mz = np.array([float(iso.mz[k]) for k in range(5)])
    own_it = np.array([60.0, 29.0, 9.0, 2.0, 0.4])
    scans, n = [], 1
    for cycle in range(3):
        t = 10.0 * cycle
        scans.append(dict(scan=n, level=1, rt=t, mz=own_mz, intensity=own_it, scan_window_lower=low_range[0],
                          scan_window_upper=low_range[1]))  # fmt: skip
        scans.append(dict(scan=n + 1, level=1, rt=t + 1.0, mz=np.array([800.0, 900.0]), intensity=np.array([5.0, 5.0]),
                          scan_window_lower=700.0, scan_window_upper=1200.0))  # fmt: skip
        n += 2
        if cycle < 2:
            scans.append(dict(scan=n, level=2, rt=t + 5.0, mz=np.array([150.0, 250.0]), intensity=np.array([1.0, 1.0]),
                              isolation_lower=_X - 2.0, isolation_upper=_X + 8.0, scan_window_lower=100.0,
                              scan_window_upper=1500.0))  # fmt: skip
            n += 1
    return with_scan_stats(scans)


def test_s3_brackets_are_the_ms1_scans_that_acquired_the_window(tmp_path):
    """Two MS1 scans a cycle over different ranges (300–700 and 700–1200
    Th): the nearest MS1 scan before an MS2 scan acquired none of its
    window, so a lone peptide's share was unknown. The bracket is the
    survey's MS1 scan that acquired most of it; where none did, the share
    says ``not_acquired``."""
    got = w._purity(tmp_path, _PLAN, _two_ms1_scans((300.0, 700.0)), name="low")
    rows = [r for (q, _), r in sorted(got.items()) if q == 0]
    assert [(r["prev_scan"], r["next_scan"]) for r in rows] == [(1, 4), (4, 7)], rows
    assert all(r["status"] == "both" and r["purity"] == pytest.approx(1.0) for r in rows), rows
    got = w._purity(tmp_path, _PLAN, _two_ms1_scans((1300.0, 1400.0)), name="none")
    assert {r["status"] for (q, _), r in got.items() if q == 0} == {"not_acquired"}


def test_s5_an_mz_that_is_not_finite_is_acquired_nowhere(tmp_path):
    """``Ledger.acquired`` took a NaN m/z as acquired (no comparison with it
    is true): a channel of NaN m/z had 40 of 40 shadow positions exposed.
    It is acquired nowhere, and a plan with such a channel is refused."""
    from constellation.massspec.sweep.engine import _scan_metadata

    ledger = _scan_metadata(_run(tmp_path))
    assert isinstance(ledger, Ledger)
    got = ledger.acquired(np.zeros(3, np.int64), np.array([np.nan, np.inf, 500.0]))
    assert got.tolist() == [False, False, True]
    mz = _PLAN.fragments.mz.copy()
    mz[0] = np.nan
    with pytest.raises(ValueError, match="finite m/z"):
        replace(_PLAN, fragments=replace(_PLAN.fragments, mz=mz))
