"""The fourth Claude review of §1.5 (``docs/plans/sweep.md``, "The fourth
Claude review of §1.5"): one test per finding, from the reviewers' probes
(``/var/tmp/claude-review/s15d-{boundaries,science-exec}``), each failing on
5f62ecf unless its docstring says it pins behaviour that was already there
(T1: tests for the review's mutants that no test killed)."""

from __future__ import annotations

import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_windows as w
from _massspec_fixtures import with_scan_stats
from test_massspec_sweep_review import _X, _scans
from constellation.massspec import precursor_major as pm
from constellation.massspec.bundle import peak_paths
from constellation.massspec.mz_axis import MzAxis, save_mz_axis
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries, windows
from constellation.massspec.sweep.engine import SweepSettings, sweep

_LAYOUTS = ["scan_major", "precursor_major"]
_WIDE = {1: (0.35, "Da"), 2: (0.35, "Da")}


def _ppm(m: float, p: float) -> float:
    return m * (1 + p * 1e-6)


def _envelope(plan, n: int = 8) -> tuple[list[float], list[float]]:
    env = plan.isolation_envelope
    return [float(env.mz[k]) for k in range(n)], [float(env.share[k]) * 100 for k in range(n)]


def _flat(key: str, shift: float, **parameters) -> MzAxis:
    """A curve reading ``shift`` Th high at both levels."""
    table = pa.table({"level": pa.array([1, 1, 2, 2], pa.int8()), "mz": [100.0, 2000.0] * 2, "shift_th": [shift] * 4})
    return MzAxis(key=key, table=table, parameters=parameters)


def _beyond(plan, gap: float, analyzer: str | None, *, ppm: bool = False) -> list[dict]:
    """Query 0's M0 to M+6 at their own m/z, the window ending ``gap`` (Th,
    or ppm) below M+3, which has no channel (M0–M2), both brackets measured
    by ``analyzer``."""
    mz, share = _envelope(plan)
    upper = _ppm(mz[3], -gap) if ppm else mz[3] - gap
    scans = w._two_brackets(plan, mz[:7], share[:7], window=(upper - 8.0, upper))
    for s in scans[::2]:
        if analyzer is not None:
            s["analyzer"] = analyzer
    return scans


def _short(r) -> tuple:
    return (r["purity"] if r["purity"] is None else round(r["purity"], 12), r["status"], r["complete"])


_NEEDED = (None, "no_channel", False)
_PURE = (1.0, "both", True)


def _uncorrected(tmp_path, plan, scans, name, *, stored: MzAxis | None = None, layout="scan_major") -> dict:
    """The share on no curve, the bundle storing ``stored`` (not applied)."""
    b = w._bundle(tmp_path, scans, name)
    if stored is not None:
        save_mz_axis(b, stored)
    return w._purity(tmp_path, plan, scans, name=name, tol=_WIDE, layout=layout)[(0, 2)]


def _applied(tmp_path, plan, scans, name, *, shift: float = 0.0, layout="scan_major") -> dict:
    """The share on a curve the sweep and its totals apply."""
    b = w._bundle(tmp_path, scans, name)
    save_mz_axis(b, _flat("z", shift))
    totals = windows.window_totals(b, mz_axis="z", store=False)
    t = sweep(b, windows.with_ms1_brackets(plan, totals), SweepSettings(_WIDE, mz_axis="z"),
              reducers=[w._Purity(totals)], layout=layout).table("purity")  # fmt: skip
    return {(r["query"], r["scan"]): r for r in t.to_pylist()}[(0, 2)]


# ── S1-a: an uncorrected axis widens the reach ───────────────────────


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("gap, want", [(0.2, _NEEDED), (0.22, _NEEDED), (0.28, _PURE)])
def test_s1a_rf30_an_ion_trap_on_no_curve_needs_an_isotope_its_offset_brings_in(tmp_path, layout, gap, want):
    """RF30: an ion trap, no curve stored, its MS1 reading 0.10–0.15 Th low.
    An M+3 0.2 Th above the window (no channel) was not needed (the ion
    trap's 0.1 Th), so a share counting its point, read inside the window,
    as interference was called complete. On an uncorrected axis the reach
    is 0.1 + 0.15 Th: 0.2 and 0.22 Th beyond are needed, 0.28 Th is not."""
    plan = w._plan(channels=ChannelSettings())
    r = _uncorrected(tmp_path, plan, _beyond(plan, gap, "ITMS"), f"rf{gap}", layout=layout)
    assert _short(r) == want, r


@pytest.mark.parametrize("analyzer", [None, "SQMS"])
@pytest.mark.parametrize("gap, want", [(0.22, _NEEDED), (0.28, _PURE)])
def test_s1a_an_unrecorded_or_other_analyzer_on_no_curve_is_taken_as_an_ion_trap(tmp_path, analyzer, gap, want):
    """An imported ``.dia`` (no analyzer) or a quadrupole: the ion trap's
    0.1 + 0.15 Th (``UNKNOWN_UNCORRECTED_AXIS_ERROR``)."""
    plan = w._plan(channels=ChannelSettings())
    r = _uncorrected(tmp_path, plan, _beyond(plan, gap, analyzer), f"u{analyzer}{gap}")
    assert _short(r) == want, r


@pytest.mark.parametrize("gap, want", [(0.08, _NEEDED), (0.12, _PURE), (0.2, _PURE)])
def test_s1a_on_an_applied_curve_the_ion_trap_reaches_its_own_error_alone(tmp_path, gap, want):
    """A curve the sweep applies corrects the axis: the ion trap's 0.1 Th
    alone, so 0.2 Th beyond is not needed. Pins ``OBSERVATION_ERROR['ITMS']``
    on a real ion-trap bracket: 0.3 Th (most of the 0.35 Da regression) or
    0.06 Th fails (the review's mutants ``itms_0.3`` / ``itms_0.06``)."""
    plan = w._plan(channels=ChannelSettings())
    r = _applied(tmp_path, plan, _beyond(plan, gap, "ITMS"), f"ap{gap}")
    assert _short(r) == want, r


@pytest.mark.parametrize("analyzer", [None, "SQMS"])
@pytest.mark.parametrize("gap, want", [(0.08, _NEEDED), (0.12, _PURE)])
def test_t1_unrecorded_and_other_analyzers_take_the_unknown_error(tmp_path, analyzer, gap, want):
    """``UNKNOWN_OBSERVATION_ERROR`` (0.1 Th) for an unrecorded analyzer and
    for one the table does not name (mutants ``unknown_0.19``,
    ``unknown_0.06``, ``other_recorded_as_ftms``). Pins 5f62ecf's rule."""
    plan = w._plan(channels=ChannelSettings())
    r = _applied(tmp_path, plan, _beyond(plan, gap, analyzer), f"x{analyzer}{gap}")
    assert _short(r) == want, r


@pytest.mark.parametrize("curve", ["none", "applied"])
@pytest.mark.parametrize("analyzer, gap, want", [("FTMS", 3.0, _NEEDED), ("FTMS", 7.0, _PURE),
                                                 ("TOFMS", 7.0, _NEEDED), ("TOFMS", 12.0, _PURE)])  # fmt: skip
def test_t1_an_orbitrap_and_a_tof_reach_their_own_error_on_either_axis(tmp_path, curve, analyzer, gap, want):
    """5 ppm for an Orbitrap, 10 for a TOF, with no widening for an
    uncorrected axis (none measured): 3 / 7 ppm beyond the window against
    7 / 12 (mutant ``tof_as_ftms``; an FTMS or TOF uncorrected bound above
    about 2 ppm fails too). Pins 5f62ecf's constants."""
    plan = w._plan(channels=ChannelSettings())
    scans = _beyond(plan, gap, analyzer, ppm=True)
    name = f"{curve}{analyzer}{gap}"
    r = _uncorrected(tmp_path, plan, scans, name) if curve == "none" else _applied(tmp_path, plan, scans, name)
    assert _short(r) == want, r


@pytest.mark.parametrize("shift, want", [(-0.2, _NEEDED), (0.0, _PURE), (0.2, _PURE)])
def test_s1a_a_stored_curve_not_applied_moves_the_reach_by_its_shift(tmp_path, shift, want):
    """A curve stored and not applied says where the points lie: observed =
    true + shift. An M+3 0.28 Th above the window, beyond the reach with no
    curve (±0.25 Th), is read inside it when the axis reads 0.2 Th low
    (needed), not when it reads true or high. (At 0.2 Th above until the
    sixth pass, which made a stored curve never narrow the reach below
    having none, so every shift there is needed.)"""
    plan = w._plan(channels=ChannelSettings())
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.28, "ITMS"), f"st{shift}", stored=_flat("s", shift))
    assert _short(r) == want, r


@pytest.mark.parametrize("shift, want", [(0.2, ("no_channel", False)), (-0.2, ("both", True))])
def test_s1a_a_stored_curve_moves_the_lower_side_the_other_way(tmp_path, shift, want):
    """Channels M+1 to M+7, M0 0.28 Th below the window: read 0.2 Th high
    it can lie inside (needed), read low it cannot (0.2 Th below and 0.15
    until the sixth pass)."""
    plan = w._plan(channels=ChannelSettings(isotope_offsets=(1, 2, 3, 4, 5, 6, 7)))
    mz, share = _envelope(plan)
    lo = mz[0] + 0.28
    scans = w._two_brackets(plan, mz[:6], share[:6], window=(lo, lo + 8.0))
    for s in scans[::2]:
        s["analyzer"] = "ITMS"
    r = _uncorrected(tmp_path, plan, scans, f"lo{shift}", stored=_flat("s", shift))
    assert (r["status"], r["complete"]) == want, r


def test_s1a_a_stored_curve_undetermined_at_ms1_is_no_curve(tmp_path):
    """A stored curve whose MS1 branch is ambiguous says nothing of MS1:
    the uncorrected bound applies (0.2 Th above, read high, still needed)."""
    plan = w._plan(channels=ChannelSettings())
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.2, "ITMS"), "amb", stored=_flat("s", 0.15, ambiguous_levels=[1]))
    assert _short(r) == _NEEDED, r


# ── T1: each status reason, and their order ──────────────────────────


def test_t1_a_query_without_a_precursor_mz_says_no_isotopes(tmp_path):
    """No envelope, nothing to anchor the share (mutant
    ``reason_no_isotopes_off``: ``no_channel``)."""
    plan = w.compile_queries(w._plan().targets, levels=[1, 2], channels=w._COVER, derive_precursor_mz=False)
    r = w._purity(tmp_path, plan, _scans([_X], [25.0]), name="anchorless")[(0, 2)]
    assert (r["purity"], r["status"], r["complete"]) == (None, "no_isotopes", False), r


def test_t1_channels_off_the_envelope_say_off_envelope(tmp_path):
    """A precursor m/z 0.05 Th off the sequence's (mutant
    ``reason_off_envelope_off``: ``isotope_not_acquired``)."""
    m = w._m0(w._plan()) + 0.05
    plan = compile_queries(pa.Table.from_pylist([dict(target_id=0, modified_sequence="PEPTIDEK", precursor_charge=2,
                                                      precursor_mz=m)], schema=XIC_TARGET_TABLE),
                           levels=[1, 2], channels=w._COVER)  # fmt: skip
    r = w._purity(tmp_path, plan, w._two_brackets(plan, [m], [25.0], window=(m - 0.025, m + 0.025)), name="off")
    assert (r[(0, 2)]["purity"], r[(0, 2)]["status"]) == (None, "off_envelope"), r


def test_t1_a_total_without_a_measured_intensity_says_unmeasured(tmp_path):
    """Another peptide's point in the window stored as NaN: the query's own
    are measured, its window total is not (mutant
    ``reason_total_nan_ignored``: ``empty_window``)."""
    plan = w._plan()
    mz, share = _envelope(plan, 6)
    m0 = mz[0]
    points = sorted([*zip(mz, share, strict=True), (m0 + 3.3, float("nan"))])
    scans = w._two_brackets(plan, [p[0] for p in points], [p[1] for p in points], window=(m0 - 2.0, m0 + 8.0))
    r = w._purity(tmp_path, plan, scans, name="nan_total")[(0, 2)]
    assert r["own_prev"] is not None and r["total_prev"] is None, r
    assert (r["purity"], r["status"]) == (None, "unmeasured"), r


def test_t1_no_channel_comes_before_isotope_not_acquired(tmp_path):
    """M+3 inside the window without a channel, and the brackets' range
    ending below M+2's channel: both hold, and the first in the documented
    order is said (mutant ``reason_iso_before_channel``)."""
    plan = w._plan(channels=ChannelSettings())
    mz, share = _envelope(plan)
    scans = w._two_brackets(plan, mz[:7], share[:7], window=(mz[0] - 0.5, mz[3] + 0.2),
                            ms1=dict(scan_window_upper=mz[2] - 0.1))  # fmt: skip
    r = w._purity(tmp_path, plan, scans, name="order", tol=_WIDE)[(0, 2)]
    assert (r["purity"], r["status"]) == (None, "no_channel"), r


def test_t1_a_range_id_of_another_shape_is_refused():
    """A 2-D ``range_id`` of the scans' size (the review's nit
    ``rid_shape_only_len``). Pins 5f62ecf's check."""
    scan = np.arange(1, 8)
    with pytest.raises(ValueError, match="range_id is an integer id per scan"):
        windows.ms1_brackets(scan, np.array([1, 1, 2, 1, 1, 1, 1]), np.arange(7, dtype=float),
                             coverage=lambda m, s: np.ones(m.size), range_id=np.zeros((7, 1), np.int64))  # fmt: skip


# ── N1: a layout finished only with its own build's counts ───────────


def _replaced(tmp_path):
    """A's layout built over 21, its peaks then replaced by B's (22)."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    b = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 22.0, 79.0]), "B")
    root = a / pm.PRECURSOR_MAJOR_DIR
    counts = [pq.read_table(root / pm.SCANS_FILENAME)]
    (root / "_SUCCESS").unlink()
    p = peak_paths(a)[0]
    tmp = p.with_suffix(".new")
    shutil.copy2(peak_paths(b)[0], tmp)
    os.replace(tmp, p)
    return a, counts


def test_n1_a_finish_with_a_read_taken_after_the_peaks_changed_is_refused(tmp_path):
    """The reviewer's ``finish_unbound``: a key and a read both taken after
    the peaks were replaced, with the old build's counts, stamped a layout
    of 21 current over peaks of 22. The key is the read's, and the counts
    must carry the key their build took."""
    a, counts = _replaced(tmp_path)
    with pytest.raises(ValueError, match="point counts not made by a build under this read"):
        pm.finish_precursor_major(a, counts, read=pm.read_bundle(a))
    assert pm.find_precursor_major(a) is None


def test_n1_a_finish_needs_the_builds_read(tmp_path):
    """Without a read the key was taken from the peaks as they are now."""
    a, counts = _replaced(tmp_path)
    with pytest.raises(TypeError):
        pm.finish_precursor_major(a, counts)
    with pytest.raises(TypeError, match="needs the read the build took"):
        pm.finish_precursor_major(a, counts, read=None)
    assert pm.find_precursor_major(a) is None


def test_n1_a_finish_takes_only_a_sealed_read(tmp_path):
    """A read put together by hand, with the bundle's current stat, and
    counts stamped with the current key: refused (the key is the read's,
    checked; this round's mutant ``n1_key_now``, the key taken afresh,
    accepted it)."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    read = pm.read_bundle(a)
    counts = [pm._stamped(pq.read_table(a / pm.PRECURSOR_MAJOR_DIR / pm.SCANS_FILENAME), pm.layout_key(a, read=read))]
    with pytest.raises(ValueError, match="put together"):
        pm.finish_precursor_major(a, counts, read=pm.BundleRead(read.bundle, read.digests, read.stamp, "0" * 32))
    pm.finish_precursor_major(a, counts, read=read)
    assert pm.find_precursor_major(a) is not None


def test_n1_counts_stamped_under_an_older_read_are_refused(tmp_path):
    """Counts made under the read before the peaks changed: refused with
    that read (its stat is stale) and with a new one (their key is not
    its)."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    b = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 22.0, 79.0]), "B")
    old = pm.read_bundle(a)
    counts = [pm._stamped(pq.read_table(a / pm.PRECURSOR_MAJOR_DIR / pm.SCANS_FILENAME), pm.layout_key(a, read=old))]
    pm.finish_precursor_major(a, counts, read=old)
    p = peak_paths(a)[0]
    tmp = p.with_suffix(".new")
    shutil.copy2(peak_paths(b)[0], tmp)
    os.replace(tmp, p)
    with pytest.raises(ValueError, match="changed while"):
        pm.finish_precursor_major(a, counts, read=old)
    with pytest.raises(ValueError, match="point counts not made"):
        pm.finish_precursor_major(a, counts, read=pm.read_bundle(a))


# ── N2: a bracket of no weight takes no part in the reach ────────────


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_n2_a_bracket_of_no_weight_does_not_widen_the_reach(tmp_path, layout):
    """An MS2 scan at its Orbitrap bracket's time (f = 0), the bracket after
    an ion trap: the share is the bracket before's alone, so its 5 ppm
    decides, not the ion trap's error. An M+3 0.05 Th beyond: 1, ``prev``
    (``no_channel`` until now)."""
    plan = w._plan(channels=ChannelSettings())
    mz, share = _envelope(plan)
    upper = mz[3] - 0.05
    scans = w._two_brackets(plan, mz[:4], share[:4], window=(upper - 8.0, upper))
    scans[1]["rt"] = 0.0
    for s, analyzer in zip(scans[::2], ("FTMS", "ITMS"), strict=True):
        s["analyzer"] = analyzer
    r = w._purity(tmp_path, plan, scans, name="zw", tol=_WIDE, layout=layout)[(0, 2)]
    assert (r["weight_next"], *_short(r)) == (0.0, 1.0, "prev", True), r
