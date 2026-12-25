"""The window totals and the co-isolation share (ladder-evidence plan §1.5,
``sweep.windows``): each MS2 scan's window total at its bracketing MS1
scans, held to a sum by brute force over the MS1 points inside the
window's own bounds (points at the bounds and one float step past them
included); and the share of it that was a query's own: the precursor's
points, each once, over its transmitted envelope, interpolated by its
parts, not its ratio. Codex's review of §1.5 found each of the defects
the later tests hold."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from _massspec_fixtures import with_scan_stats, write_bundle, write_bundle_manifest
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.precursor_major import build_precursor_major
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.windows import (
    CO_ISOLATION_TABLE,
    co_isolation,
    ms1_brackets,
    window_totals,
    with_ms1_brackets,
)

_TOL = {1: (20.0, "ppm"), 2: (30.0, "ppm")}


# ── window totals ─────────────────────────────────────────────────────


def _dia_scans(seed: int = 0) -> list[dict]:
    """Four cycles of an MS1 scan and five MS2 windows (two staggered), MS1
    points dense, and points planted 1e-7 Th inside and outside each
    window's edges."""
    rng = np.random.default_rng(seed)
    windows = [(400.0, 425.0), (425.0, 450.0), (450.0, 475.0), (412.5, 437.5), (437.25, 462.75)]
    scans, n = [], 1
    for cycle in range(4):
        mz = [rng.uniform(380.0, 500.0, 400)]
        for lo, hi in windows:
            mz.append(np.array([lo + 1e-7, lo - 1e-7, hi + 1e-7, hi - 1e-7]))
        mz = np.sort(np.concatenate(mz))
        scans.append(dict(scan=n, level=1, rt=30.0 * cycle, mz=mz, intensity=np.round(rng.uniform(1, 1e4, mz.size), 1),
                          scan_window_lower=350.0, scan_window_upper=1500.0))  # fmt: skip
        n += 1
        for i, (lo, hi) in enumerate(windows):
            scans.append(dict(scan=n, level=2, rt=30.0 * cycle + 2.0 + 4.0 * i, mz=np.array([200.0, 300.0]),
                              intensity=np.array([1.0, 2.0]), isolation_lower=lo, isolation_upper=hi,
                              scan_window_lower=100.0, scan_window_upper=1500.0))  # fmt: skip
            n += 1
    return scans


def _bundle(tmp_path: Path, scans, name="run") -> Path:
    bundle = write_bundle_manifest(write_bundle(tmp_path, name, scans))
    build_precursor_major(bundle)
    return bundle


def _brute_totals(scans) -> dict[int, tuple]:
    """MS2 scan → (prev MS1 scan, next MS1 scan, total at each): every MS1
    point with lower <= m/z <= upper, the window's own bounds, compared as
    they are stored."""
    ordered = sorted(scans, key=lambda s: (s["rt"], s["scan"]))
    ms1 = [s for s in ordered if s["level"] == 1]
    out = {}
    for s in ordered:
        if s["level"] == 1:
            continue
        before = [m for m in ms1 if (m["rt"], m["scan"]) < (s["rt"], s["scan"])]
        after = [m for m in ms1 if (m["rt"], m["scan"]) > (s["rt"], s["scan"])]
        lo, hi = s["isolation_lower"], s["isolation_upper"]

        def total(m):
            a, z_ = max(lo, m["scan_window_lower"]), min(hi, m["scan_window_upper"])
            if z_ < a or (z_ == a and hi > lo):
                return None
            return float(sum(i for z, i in zip(m["mz"], m["intensity"]) if a <= z <= z_))

        p = before[-1] if before else None
        x = after[0] if after else None
        out[s["scan"]] = (p and p["scan"], x and x["scan"], p and total(p), x and total(x))
    return out


def test_window_totals_are_a_brute_force_sum(tmp_path):
    scans = _dia_scans()
    bundle = _bundle(tmp_path, scans)
    got = window_totals(bundle, store=False).table
    want = _brute_totals(scans)
    assert got.num_rows == len(want) == 20
    for r in got.to_pylist():
        p, x, tp, tx = want[r["scan"]]
        assert (r["prev_scan"], r["next_scan"]) == (p, x)
        # The last cycle's windows have no MS1 after them.
        assert (r["prev_total"] is None) == (tp is None) and (r["next_total"] is None) == (tx is None)
        if tp is not None:
            assert r["prev_total"] == pytest.approx(tp, rel=1e-12)
        if tx is not None:
            assert r["next_total"] == pytest.approx(tx, rel=1e-12)
    assert sum(v[2] is not None for v in want.values()) == 20


def test_a_windows_own_bounds_are_inside_it_and_the_next_float_is_not(tmp_path):
    # Codex: [400.0, 401.3] made a centre and half-width that ended at
    # 401.29999999999995, so the point at 401.3 was left out (5, not 15).
    lo, hi = 400.0, 401.3
    mz = np.array([np.nextafter(lo, -np.inf), lo, hi, np.nextafter(hi, np.inf)])
    intensity = np.array([1000.0, 5.0, 10.0, 100.0])
    scans = [dict(scan=1, level=1, rt=0.0, mz=mz, intensity=intensity, scan_window_lower=350.0,
                  scan_window_upper=1500.0),
             dict(scan=2, level=2, rt=1.0, mz=np.array([200.0]), intensity=np.array([1.0]), isolation_lower=lo,
                  isolation_upper=hi, scan_window_lower=100.0, scan_window_upper=1500.0),
             dict(scan=3, level=1, rt=2.0, mz=mz, intensity=intensity * 2, scan_window_lower=350.0,
                  scan_window_upper=1500.0)]  # fmt: skip
    r = window_totals(_bundle(tmp_path, scans), store=False).table.to_pylist()[0]
    assert (r["prev_total"], r["next_total"]) == (15.0, 30.0)


def test_a_window_its_ms1_scan_acquired_in_part_has_the_total_of_that_part(tmp_path):
    """The MS1 scan before stops at 440 Th, inside some windows: their total
    is the MS1 of the part it acquired, with the share of the window's width
    that part is; a window it acquired none of has no total. (RF30's MS1
    ends at 1200 Th and its top window at 1200.8 in every cycle: a rule
    that nulled every partial window lost that window's total in all
    2,340 cycles.)"""
    scans = _dia_scans(2)
    scans[0]["scan_window_upper"] = 440.0
    got = {r["scan"]: r for r in window_totals(_bundle(tmp_path, scans), store=False).table.to_pylist()}
    want = _brute_totals(scans)
    windows = {s["scan"]: (s["isolation_lower"], s["isolation_upper"]) for s in scans[1:6]}
    partial = 0
    for scan, (lo, hi) in windows.items():
        cover = min(max(440.0 - lo, 0.0), hi - lo) / (hi - lo)
        assert got[scan]["prev_coverage"] == pytest.approx(cover, abs=1e-12), (lo, hi)
        assert got[scan]["next_coverage"] == 1.0
        if cover == 0:
            assert got[scan]["prev_total"] is None
        else:
            assert got[scan]["prev_total"] == pytest.approx(want[scan][2], rel=1e-12)
            partial += cover < 1
        assert got[scan]["next_total"] is not None
    assert partial == 2


def test_a_share_over_a_partial_window_is_flagged(tmp_path):
    """The window reaches past the MS1 scans' range, the query's isotopes
    inside it: the share is known, as an upper bound, and says so."""
    plan = _plan()
    scans = _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [5, 5, 5])
    centre = float(plan.precursor_mz.mean())
    for s in scans:
        if s["level"] == 1:
            s["scan_window_upper"] = centre + 10.0
    got = _purity(tmp_path, plan, scans, name="edge")
    r = got[(0, 2)]
    assert r["purity"] == pytest.approx(100 / 105, abs=1e-12) and r["partial"] is True
    full = _purity(tmp_path, plan, _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [5, 5, 5]), name="full")
    assert full[(0, 2)]["partial"] is False


def test_window_totals_are_kept_beside_the_bundle_and_reused(tmp_path):
    scans = _dia_scans(1)
    bundle = _bundle(tmp_path, scans)
    first = window_totals(bundle)
    stored = bundle / "window_totals" / first.key
    assert (stored / "totals.parquet").exists() and (stored / "_SUCCESS").read_text() == first.key
    again = window_totals(bundle)
    assert again.key == first.key and again.table.equals(first.table)
    # What they are of comes back with them.
    assert (again.source, again.mz_axis, again.transmission) == (first.source, None, {"name": "rectangle"})
    assert window_totals(bundle, mz_axis=None, store=False).key == first.key
    with pytest.raises(ValueError, match="rectangle"):
        window_totals(bundle, isolation=Isolation(transmission=_Smooth()))


class _Smooth:
    name = "smooth"
    positive_on_support = True

    def identity(self):
        return {"name": "smooth"}


def _axis(key: str, shift: float):
    from constellation.massspec.mz_axis import MzAxis

    return MzAxis(key=key, table=pa.table({"level": pa.array([1, 1, 2, 2], pa.int8()),
                                           "mz": [100.0, 2000.0, 100.0, 2000.0],
                                           "shift_th": [shift] * 4}), parameters={})  # fmt: skip


def test_latest_is_the_curve_latest_names_now(tmp_path):
    """Codex: ``latest`` went into the key as the word, so totals made on one
    curve were taken for the next one's after it was saved."""
    from constellation.massspec.mz_axis import save_mz_axis

    bundle = _bundle(tmp_path, _dia_scans(3))
    path = save_mz_axis(bundle, _axis("none", 0.0))
    first = window_totals(bundle, mz_axis="latest")
    assert first.mz_axis == "none"
    later = save_mz_axis(bundle, _axis("shifted", 0.3))
    os.utime(later, ns=(path.stat().st_mtime_ns + 10**9,) * 2)
    got = window_totals(bundle, mz_axis="latest")
    named = window_totals(bundle, mz_axis="shifted", store=False)
    assert got.mz_axis == "shifted" and got.key == named.key != first.key
    assert got.table.equals(named.table) and not got.table.equals(first.table)


def test_brackets_are_by_acquisition_order():
    scan = np.array([1, 2, 3, 4, 5, 6])
    level = np.array([2, 1, 2, 2, 1, 2])
    rt = np.array([0.0, 1.0, 2.0, 2.0, 3.0, np.nan])
    rows, prev, nxt = ms1_brackets(scan, level, rt)
    assert rows.tolist() == [0, 2, 3] and prev.tolist() == [-1, 1, 1] and nxt.tolist() == [1, 4, 4]


# ── the co-isolation share ────────────────────────────────────────────

_A, _B = ("PEPTIDEK", 2), ("PEPTIDER", 2)
#: MS1 channels for every isotope a 40 Th window transmits with a share of
#: at least epsilon: what the share needs to be known.
_COVER = ChannelSettings(n_isotopes=8)


def _plan(rt: dict | None = None, channels: ChannelSettings = _COVER):
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, **(rt or {}).get(i, {}))
            for i, (s, z) in enumerate((_A, _B))]  # fmt: skip
    return compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[1, 2], channels=channels)


def _purity_scans(plan, ms1: list[dict[int, list[float]]], others: list[float], *, window=None,
                  other_mz=None) -> list[dict]:  # fmt: skip
    """MS1 scans at 0, 10, 20 s, each with query q's isotope channels at the
    intensities ``ms1[i][q]`` and one other point in the window of
    ``others[i]``; MS2 scans midway (5, 15 s), one window over both (or
    ``window``)."""
    iso = plan.isotopes
    centre = float(plan.precursor_mz.mean())
    lo, hi = window or (centre - 20.0, centre + 20.0)
    scans = []
    for i, (own, other) in enumerate(zip(ms1, others, strict=True)):
        mz, it = [], []
        for q, values in own.items():
            mz.extend(iso.mz[iso.offsets[q]:iso.offsets[q + 1]][: len(values)])
            it.extend(values)
        if other:
            mz.append(centre + 3.3 if other_mz is None else other_mz)
            it.append(other)
        order = np.argsort(mz)
        scans.append(dict(scan=2 * i + 1, level=1, rt=10.0 * i, mz=np.asarray(mz, float)[order],
                          intensity=np.asarray(it, float)[order], scan_window_lower=300.0,
                          scan_window_upper=1500.0))  # fmt: skip
        if i < len(ms1) - 1:
            scans.append(dict(scan=2 * i + 2, level=2, rt=10.0 * i + 5.0, mz=np.array([150.0, 250.0]),
                              intensity=np.array([1.0, 1.0]), isolation_lower=lo, isolation_upper=hi,
                              scan_window_lower=100.0, scan_window_upper=1500.0))  # fmt: skip
    return with_scan_stats(scans)


class _Purity:
    name, gated, zero_fills = "purity", False, True
    schema = CO_ISOLATION_TABLE

    def __init__(self, totals):
        self.totals = totals

    def reduce(self, batch):
        return co_isolation(batch, self.totals).table(batch.plan, batch.scans)


def _purity(tmp_path, plan, scans, *, layout="scan_major", widen=True, name="p", workers=1, tol=_TOL,
            totals=None, rules=None) -> dict:  # fmt: skip
    bundle = tmp_path / name if (tmp_path / name).exists() else _bundle(tmp_path, scans, name)
    totals = totals or window_totals(bundle, store=False)
    if widen:
        plan = with_ms1_brackets(plan, bundle)
    kw = dict(workers=workers, work_dir=tmp_path / f"w-{name}-{layout}") if workers > 1 else {}
    t = sweep(bundle, plan, SweepSettings(tolerances=tol, rules=rules or {}), reducers=[_Purity(totals)],
              layout=layout, **kw).table("purity")  # fmt: skip
    return {(r["query"], r["scan"]): r for r in t.to_pylist()}


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_lone_peptide_is_pure_and_two_share_by_their_intensity(tmp_path, layout):
    plan = _plan()
    lone = _purity(tmp_path, plan, _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [0, 0, 0]), layout=layout,
                   name="lone")  # fmt: skip
    assert {round(r["purity"], 12) for (q, _), r in lone.items() if q == 0} == {1.0}
    assert not any(r["clipped"] for r in lone.values())
    shared = _purity(tmp_path, plan, _purity_scans(plan, [{0: [40, 20, 10], 1: [15, 10, 5]}] * 3, [0, 0, 0]),
                     layout=layout, name="shared")  # fmt: skip
    for (q, _), r in shared.items():
        assert r["purity"] == pytest.approx(0.7 if q == 0 else 0.3, abs=1e-12)


def test_the_share_interpolates_its_parts_not_its_ratio(tmp_path):
    """1/1 at the scan before, 0/99 at the scan after, the MS2 scan midway:
    0.5 / 50 = 0.01, not the 0.5 that interpolated ratios give."""
    plan = _plan()
    got = _purity(tmp_path, plan, _purity_scans(plan, [{0: [0.5, 0.3, 0.2]}, {}, {}], [0, 99, 99]))
    r = got[(0, 2)]
    assert (r["own_prev"], r["total_prev"], r["own_next"], r["total_next"]) == (1.0, 1.0, 0.0, 99.0)
    assert r["purity"] == pytest.approx(0.01, abs=1e-15) and r["purity_unclipped"] == r["purity"]


def test_a_query_cut_at_a_flank_still_gets_both_brackets(tmp_path):
    """Its interval starts after the MS1 scan before its first MS2 scan:
    widened, its MS1 reaches that scan, and its MS2 cells are unchanged."""
    plan = _plan({0: dict(rt_start=4.0, rt_end=16.0), 1: dict(rt_start=4.0, rt_end=16.0)})
    scans = _purity_scans(plan, [{0: [50, 30, 20]}, {0: [25, 15, 10]}, {0: [10, 5, 5]}], [10, 30, 50])
    cut = _purity(tmp_path, plan, scans, widen=False, name="cut")
    whole = _purity(tmp_path, plan, scans, name="whole")
    assert set(cut) == set(whole) == {(0, 2), (0, 4), (1, 2), (1, 4)}
    # Cut: the scan before (0 s) and after (20 s) lie outside 4–16 s.
    assert cut[(0, 2)]["own_prev"] is None and cut[(0, 4)]["own_next"] is None
    for key in ((0, 2), (0, 4)):
        assert whole[key]["own_prev"] is not None and whole[key]["own_next"] is not None
    # 0 s: 100/110, 10 s: 50/80, midway: 75 / 95.
    assert whole[(0, 2)]["purity"] == pytest.approx(75 / 95, abs=1e-12)
    # The widened bounds reach workers on disk, in either layout.
    for layout in ("scan_major", "precursor_major"):
        assert _purity(tmp_path, plan, scans, name="whole", layout=layout, workers=2) == whole, layout
    widened = with_ms1_brackets(plan, Path(tmp_path / "whole"))
    assert widened.ms1_rt_lo.tolist() == [0.0, 0.0] and widened.ms1_rt_hi.tolist() == [20.0, 20.0]
    assert widened.rt_lo.tolist() == plan.rt_lo.tolist() and widened.rt_bounds(2)[0].tolist() == [4.0, 4.0]


def test_a_point_outside_the_window_is_not_the_querys_own(tmp_path):
    """M0's channel inside the window and its point 5 ppm outside: the
    channel matches it (20 ppm), but the window did not transmit it, so it
    is neither in the total nor the query's own. Until Codex's review the
    share weighed the channel's m/z, counted it, and came to 2."""
    plan = _plan()
    centre = float(plan.precursor_mz.mean())
    iso = plan.isotopes
    m0 = float(iso.mz[iso.offsets[0]])
    scans = _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [0, 0, 0])
    for s in scans:
        if s["level"] == 1:
            s["mz"] = np.where(np.isclose(s["mz"], m0, rtol=0, atol=1e-9), m0 * (1 - 10e-6), s["mz"])
        else:
            s["isolation_lower"], s["isolation_upper"] = m0 * (1 - 5e-6), centre + 20.0
    r = _purity(tmp_path, plan, scans, name="outside")[(0, 2)]
    assert (r["own_prev"], r["total_prev"]) == (50.0, 50.0)
    assert r["purity_unclipped"] == 1.0 and r["purity"] == 1.0 and r["clipped"] is False


def test_the_share_is_of_the_transmitted_envelope_not_the_reported_isotopes(tmp_path):
    """Codex: a window around PEPTIDEK's M+3 alone (its share about 2 %,
    above epsilon, so the pair is eligible) came to 0 with the default
    M0–M+2 channels. With no channel for the isotope the window transmits,
    the share is unknown; with one, it is the whole window's."""
    m3 = float(_plan().isotopes.mz[3])
    window = (m3 - 0.1, m3 + 0.1)
    for name, channels, want in (("reported", ChannelSettings(), None), ("covered", _COVER, 1.0)):
        plan = _plan(channels=channels)
        scans = _purity_scans(plan, [{}] * 3, [0, 0, 0], window=window)
        for s in scans:
            if s["level"] == 1:
                s["mz"], s["intensity"] = np.array([m3]), np.array([40.0])
        got = _purity(tmp_path, plan, with_scan_stats(scans), name=name)
        assert got[(0, 2)]["purity"] == want, name
        assert got[(0, 2)]["total_prev"] == 40.0


def test_an_m_minus_one_channel_is_not_the_precursors_signal(tmp_path):
    """Codex: 25 at M0 and 75 of interference at M−1, with an M−1 channel
    asked: the share was 100 %. M−1 is a diagnostic, not the precursor's,
    so its 75 is interference: 25 %."""
    plan = _plan(channels=ChannelSettings(isotope_offsets=tuple(range(-1, 8))))
    iso = plan.isotopes
    q0 = iso.mz[iso.offsets[0]:iso.offsets[1]]
    m_minus, m0 = float(q0[0]), float(q0[1])
    scans = _purity_scans(plan, [{}] * 3, [75, 75, 75], other_mz=m_minus)
    for s in scans:
        if s["level"] == 1:
            s["mz"], s["intensity"] = np.array([m_minus, m0]), np.array([75.0, 25.0])
    got = _purity(tmp_path, plan, with_scan_stats(scans), name="m-1")
    assert got[(0, 2)]["purity"] == pytest.approx(0.25, abs=1e-12)


def test_a_point_two_channels_match_is_counted_once(tmp_path):
    """Codex: at 0.6 Da, a 2+ precursor's M0 and M+1 channels (0.50 Th
    apart) both take M0's point when M+1 has none: 25 of a 100 total read
    as 50. Counted once it is 25."""
    plan = _plan()
    iso = plan.isotopes
    m0 = float(iso.mz[iso.offsets[0]])
    scans = _purity_scans(plan, [{}] * 3, [0, 0, 0])
    for s in scans:
        if s["level"] == 1:
            s["mz"], s["intensity"] = np.array([m0 - 2.0, m0]), np.array([75.0, 25.0])
    got = _purity(tmp_path, plan, with_scan_stats(scans), name="twice", tol={1: (0.6, "Da"), 2: (0.3, "Da")})
    r = got[(0, 2)]
    assert (r["own_prev"], r["total_prev"]) == (25.0, 100.0) and r["purity"] == pytest.approx(0.25, abs=1e-12)


def test_a_rule_without_point_identity_is_refused(tmp_path):
    plan = _plan()
    scans = _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [0, 0, 0])
    with pytest.raises(ValueError, match="counts each MS1 point once"):
        _purity(tmp_path, plan, scans, name="sum", rules={1: "sum"})


def test_window_totals_of_another_run_or_axis_are_refused(tmp_path):
    """Codex: totals of another bundle, its scans numbered, timed and
    isolated alike, were joined by scan number without a word (25 % read
    as 10 %). So were totals on another m/z axis."""
    from constellation.massspec.mz_axis import save_mz_axis

    plan = _plan()
    mine = _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [0, 0, 0])
    theirs = _purity_scans(plan, [{0: [50, 30, 20]}] * 3, [150, 150, 150])
    _bundle(tmp_path, mine, "mine")
    foreign = window_totals(_bundle(tmp_path, theirs, "theirs"), store=False)
    with pytest.raises(ValueError, match="another run"):
        _purity(tmp_path, plan, mine, name="mine", totals=foreign)
    save_mz_axis(tmp_path / "mine", _axis("flat", 0.0))
    on_axis = window_totals(tmp_path / "mine", mz_axis="flat", store=False)
    with pytest.raises(ValueError, match="m/z axis"):
        _purity(tmp_path, plan, mine, name="mine", totals=on_axis)
    assert _purity(tmp_path, plan, mine, name="mine")[(0, 2)]["purity"] == pytest.approx(1.0)
