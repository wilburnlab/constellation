"""The fifth Claude review of §1.5 (``docs/plans/sweep.md``, "The fifth
Claude review of §1.5"): one test per finding, from the reviewer's probes
(``/var/tmp/claude-review/s15e-combined/probes``), each failing on 539bbf4
unless its docstring says it pins behaviour that was already there."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_windows as w
from test_massspec_sweep_review import _X, _scans
from test_massspec_sweep_review8 import _NEEDED, _PURE, _beyond, _envelope, _flat, _short, _uncorrected
from constellation.massspec import precursor_major as pm
from constellation.massspec.bundle_summary import summarize_bundle
from constellation.massspec.mz_axis import MZ_AXES_DIR, MzAxis, load_mz_axis, save_mz_axis
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.sweep import windows

_LAYOUTS = ["scan_major", "precursor_major"]
_PPM = {1: (20.0, "ppm"), 2: (20.0, "ppm")}


# ── F1: a stored curve not applied spans both positions ──────────────


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("shift", [0.005, 0.03, -0.03])
def test_f1_a_stored_orbitrap_curve_does_not_move_the_reach_off_the_uncorrected_position(tmp_path, layout, shift):
    """An Orbitrap at 20 ppm, M0–M2 matched where they are, M+3 (no channel)
    3 ppm beyond the window and its centroid read 4 ppm low, inside it. With
    a curve stored and not applied (±0.03 Th, too jagged to read as an
    offset, or +0.005 Th) the reach was moved wholly to the curve's side (or
    emptied, beyond the tolerance) and the share was 0.980 complete: the
    M+3 point was the rest's. The reach spans both positions: needed."""
    plan = w._plan(channels=ChannelSettings())
    scans = _beyond(plan, 3.0, "FTMS", ppm=True)
    m3 = float(plan.isolation_envelope.mz[3])
    for s in scans[::2]:
        mz = np.array(s["mz"], float)
        mz[int(np.argmin(np.abs(mz - m3)))] = m3 * (1 - 4e-6)
        s["mz"] = mz
    name = f"j{shift}"
    b = w._bundle(tmp_path, scans, name)
    save_mz_axis(b, _flat("s", shift))
    r = w._purity(tmp_path, plan, scans, name=name, tol=_PPM, layout=layout)[(0, 2)]
    assert _short(r) == _NEEDED, r


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_f1_a_shift_beyond_the_tolerance_keeps_the_reach_about_the_uncorrected_position(tmp_path, layout):
    """A stored ion-trap curve reading 0.5 Th low, beyond the 0.35 Da match
    tolerance: the reach about the shift alone was [−0.35, −0.4], empty, so
    an M+3 0.05 Th above the window was not needed (1.0 complete). About
    both positions, [−0.35, 0.1]: needed."""
    plan = w._plan(channels=ChannelSettings())
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.05, "ITMS"), "far", stored=_flat("s", -0.5), layout=layout)
    assert _short(r) == _NEEDED, r


def test_f1_the_shift_still_widens_the_side_it_reads_toward(tmp_path):
    """Pins 539bbf4's gain: read 0.2 Th low, an M+3 0.28 Th above the window
    is needed (the reach with no curve, ±0.25 Th, would not reach it), and
    read 0.2 Th high it is not. (0.15 Th and 0.2 Th above until the sixth
    pass, whose hull reaches that with any curve.)"""
    plan = w._plan(channels=ChannelSettings())
    low = _uncorrected(tmp_path, plan, _beyond(plan, 0.28, "ITMS"), "lo", stored=_flat("s", -0.2))
    high = _uncorrected(tmp_path, plan, _beyond(plan, 0.28, "ITMS"), "hi", stored=_flat("s", 0.2))
    assert (_short(low), _short(high)) == (_NEEDED, _PURE), (low, high)


def _below(plan, gap: float) -> list[dict]:
    """Query 0's M0 to M+6 at their own m/z, measured by an ion trap, the
    window beginning ``gap`` Th above M0 (whose channel is not asked: the
    plan's channels are M+1 to M+3) and ending 0.05 Th above M+3, so M+4
    is 0.45 Th beyond it at 2+, out of every reach here."""
    mz, share = _envelope(plan)
    scans = w._two_brackets(plan, mz[:7], share[:7], window=(mz[0] + gap, mz[3] + 0.05))
    for s in scans[::2]:
        s["analyzer"] = "ITMS"
    return scans


_NO_M0 = ChannelSettings(isotope_offsets=(1, 2, 3))


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_f1_a_curve_reading_low_still_reaches_up_from_the_uncorrected_position(tmp_path, layout):
    """Mutation check: the high side of the hull was not tested (every
    unchanneled isotope lay above the window). M0 without a channel, 0.05
    Th below the window, a curve stored reading 0.15 Th low: about the shift
    alone the reach is [−0.25, −0.05] and M0 is not needed (1.0 complete);
    about both positions, [−0.25, 0.1]: needed."""
    plan = w._plan(channels=_NO_M0)
    r = _uncorrected(tmp_path, plan, _below(plan, 0.05), "up", stored=_flat("s", -0.15), layout=layout)
    assert _short(r) == _NEEDED, r


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_f1_the_reach_up_stops_at_the_match_tolerance(tmp_path, layout):
    """Mutation check: the clamp on the high side was not tested. A curve
    stored reading 0.5 Th high reaches up to the 0.35 Da tolerance and no
    further: M0 0.45 Th below the window is not needed, M0 0.3 Th below it
    is. On 539bbf4 the reach about the shift alone, [0.4, 0.35], was empty,
    and neither was needed."""
    plan = w._plan(channels=_NO_M0)
    far = _uncorrected(tmp_path, plan, _below(plan, 0.45), "far", stored=_flat("s", 0.5), layout=layout)
    near = _uncorrected(tmp_path, plan, _below(plan, 0.3), "near", stored=_flat("s", 0.5), layout=layout)
    assert (_short(far), _short(near)) == (_PURE, _NEEDED), (far, near)


# ── F2: an unreadable stored curve is no curve, with one error ───────


_GOOD = pa.table({"level": pa.array([1, 1, 2, 2], pa.int8()), "mz": [100.0, 2000.0] * 2, "shift_th": [-0.1] * 4})
_BAD = {
    "no_metadata": lambda p: pq.write_table(_GOOD, p),
    "parameters_a_list": lambda p: pq.write_table(_GOOD.replace_schema_metadata({b"x.massspec.mz_axis": b"[1]"}), p),
    "no_shift_column": lambda p: pq.write_table(
        _GOOD.drop(["shift_th"]).replace_schema_metadata({b"x.massspec.mz_axis": b"{}"}), p),
}


def _with_bad_curve(tmp_path, name):
    plan = w._plan()
    mz = [float(plan.isolation_envelope.mz[k]) for k in range(8)]
    sh = [float(plan.isolation_envelope.share[k]) * 100 for k in range(8)]
    b = w._bundle(tmp_path, w._two_brackets(plan, mz, sh), name)
    (b / MZ_AXES_DIR).mkdir(exist_ok=True)
    _BAD[name](b / MZ_AXES_DIR / "bad.parquet")
    return plan, b


@pytest.mark.parametrize("name", sorted(_BAD))
def test_f2_a_malformed_stored_curve_is_refused_as_a_value_error(tmp_path, name):
    """``load_mz_axis`` raised TypeError, AttributeError or KeyError for a
    curve file with no metadata, parameters not a mapping, or no
    ``shift_th``: one kind of error, ValueError, for every unreadable curve."""
    _, b = _with_bad_curve(tmp_path, name)
    with pytest.raises(ValueError):
        load_mz_axis(b)


@pytest.mark.parametrize("name", sorted(_BAD))
def test_f2_window_totals_take_a_malformed_stored_curve_as_none(tmp_path, name):
    """``window_totals`` on no curve reads the stored curve (539bbf4) and
    broke on these files, where 5f62ecf computed the totals: they are
    computed, the axis taken as uncorrected, as the bundle form of
    ``with_ms1_brackets`` already did."""
    plan, b = _with_bad_curve(tmp_path, name)
    totals = windows.window_totals(b, store=False)
    assert totals.unapplied_axis is None and totals.table.num_rows > 0
    windows.with_ms1_brackets(plan, b)


@pytest.mark.parametrize("name", sorted(_BAD))
def test_f2_a_bundle_summary_names_a_malformed_curve_refused(tmp_path, name):
    """``summarize_bundle`` caught ValueError alone: such a curve is now
    reported as refused, not raised."""
    _, b = _with_bad_curve(tmp_path, name)
    refused = summarize_bundle(b)["mz_axis_refused"]
    assert any("'bad'" in why for why in refused.values()), refused


@pytest.mark.parametrize("parameters, table", [
    ([1], _GOOD),
    ({}, _GOOD.drop(["shift_th"])),
    ({}, _GOOD.drop(["level"])),
])  # fmt: skip
def test_f2_a_curve_made_malformed_is_refused_where_it_is_made(parameters, table):
    """The same checks where a curve is constructed, not only where read."""
    with pytest.raises(ValueError):
        MzAxis(key="m", table=table, parameters=parameters)


# ── F3: the review's surviving mutants ───────────────────────────────


def test_f3_the_reach_takes_the_ms1_branch_of_a_curve_whose_levels_differ(tmp_path):
    """A curve reading 0.15 Th low at MS1 and 0.15 Th high at MS2 (an
    Orbitrap survey with ion-trap MS2 reads apart): the MS1 shift brings an
    M+3 0.2 Th above the window in (mutant ``shift_ms2_branch``, which took
    MS2's, survived ``_flat``'s one shift for both). Pins 539bbf4's rule."""
    plan = w._plan(channels=ChannelSettings())
    curve = MzAxis(key="d", parameters={},
                   table=pa.table({"level": pa.array([1, 1, 2, 2], pa.int8()), "mz": [100.0, 2000.0] * 2,
                                   "shift_th": [-0.15, -0.15, 0.15, 0.15]}))  # fmt: skip
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.2, "ITMS"), "ms1", stored=curve)
    assert _short(r) == _NEEDED, r


def test_f3_a_curve_with_ms2_knots_only_says_nothing_of_ms1(tmp_path):
    """A stored curve with MS2 knots alone is no MS1 curve: the uncorrected
    bound applies, the ion trap's 0.1 + 0.15 Th, and an M+3 0.2 Th above the
    window is needed (mutant ``no_ms1_knot_check``, a shift of 0 and the
    0.1 Th alone, survived). Pins 539bbf4's rule."""
    plan = w._plan(channels=ChannelSettings())
    curve = MzAxis(key="m2", parameters={},
                   table=pa.table({"level": pa.array([2, 2], pa.int8()), "mz": [100.0, 2000.0],
                                   "shift_th": [0.0, 0.0]}))  # fmt: skip
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.2, "ITMS"), "m2", stored=curve)
    assert _short(r) == _NEEDED, r


# ── F4: a foreign read is named as one ───────────────────────────────


def test_f4_finish_names_another_bundles_read_as_not_its_own(tmp_path):
    """Given a byte-identical copy's read, ``finish_precursor_major`` said
    the bundle's files "changed while" its layout was built, since its own
    stat check ran first: it says the read is not of its own files."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    c = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "C")
    counts = [pm._stamped(pq.read_table(a / pm.PRECURSOR_MAJOR_DIR / pm.SCANS_FILENAME), pm.layout_key(a))]
    with pytest.raises(ValueError, match="not of its own peak parts"):
        pm.finish_precursor_major(a, counts, read=pm.read_bundle(c))
