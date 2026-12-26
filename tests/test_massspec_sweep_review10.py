"""The sixth Claude review of §1.5 (``docs/plans/sweep.md``, "The sixth
Claude review of §1.5"): one test per finding, from the reviewer's probes
(``/var/tmp/claude-review/s15f-combined/probes``), each failing on 83cd895
unless its docstring says it pins behaviour that was already there."""

from __future__ import annotations

import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import test_massspec_sweep_windows as w
from test_massspec_sweep_review import _X, _scans
from test_massspec_sweep_review8 import _NEEDED, _PURE, _beyond, _envelope, _flat, _short, _uncorrected
from test_massspec_sweep_review9 import _GOOD
from constellation.massspec import precursor_major as pm
from constellation.massspec import scans as S
from constellation.massspec.bundle_summary import format_bundle_summary, summarize_bundle
from constellation.massspec.mz_axis import MZ_AXES_DIR, MzAxis, load_mz_axis, save_mz_axis
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.sweep import windows
from constellation.massspec.sweep.engine import SweepSettings, sweep

_LAYOUTS = ["scan_major", "precursor_major"]
_PPM = {1: (20.0, "ppm"), 2: (20.0, "ppm")}


# ── G2: a stored curve never narrows the reach below having none ─────


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("shift", [0.0, 0.02, -0.02, -0.15])
def test_g2_a_stored_curve_near_zero_does_not_narrow_the_ion_trap_reach(tmp_path, layout, shift):
    """The reviewer's probe: an ion trap, M+3 (no channel) 0.12 Th above the
    window and its centroid read 0.15 Th low, inside it. With no curve the
    reach (0.1 + 0.15 Th) needs it; a stored curve near 0 took the reach to
    [min(0, s) − 0.1, max(0, s) + 0.1] and the share was 0.980 complete,
    the M+3 point the rest's. The hull [min(−U, s) − e, max(U, s) + e]:
    needed, as with no curve (shifts of −0.02 and −0.15 Th, needed on
    83cd895 too, are pinned)."""
    plan = w._plan(channels=ChannelSettings())
    m3 = float(plan.isolation_envelope.mz[3])
    scans = _beyond(plan, 0.12, "ITMS")
    for s in scans[::2]:
        mz = np.array(s["mz"], float)
        mz[int(np.argmin(np.abs(mz - m3)))] = m3 - 0.15
        s["mz"] = np.sort(mz)
    none = _uncorrected(tmp_path, plan, scans, f"none{layout}", layout=layout)
    stored = _uncorrected(tmp_path, plan, scans, f"s{shift}{layout}", stored=_flat("s", shift), layout=layout)
    assert (_short(none), _short(stored)) == (_NEEDED, _NEEDED), (none, stored)


@pytest.mark.parametrize("gap", [0.2, 0.22])
@pytest.mark.parametrize("shift", [0.0, 0.1, 0.15])
def test_g2_above_the_window_a_stored_curve_reaches_as_far_as_none(tmp_path, gap, shift):
    """An M+3 0.2–0.22 Th above the window is needed on an uncorrected ion
    trap with no curve (0.1 + 0.15 Th); a stored curve reading true or high
    left it out. Every stored shift now needs it."""
    plan = w._plan(channels=ChannelSettings())
    r = _uncorrected(tmp_path, plan, _beyond(plan, gap, "ITMS"), f"a{gap}{shift}", stored=_flat("s", shift))
    assert _short(r) == _NEEDED, r


@pytest.mark.parametrize("shift", [0.0, -0.1, -0.15])
def test_g2_below_the_window_a_stored_curve_reaches_as_far_as_none(tmp_path, shift):
    """Channels M+1 to M+7, M0 0.2 Th below the window: needed with no
    curve, and with a stored curve reading true or low (the fifth pass's
    hull reached 0.1 Th up for those)."""
    plan = w._plan(channels=ChannelSettings(isotope_offsets=(1, 2, 3, 4, 5, 6, 7)))
    mz, share = _envelope(plan)
    lo = mz[0] + 0.2
    scans = w._two_brackets(plan, mz[:6], share[:6], window=(lo, lo + 8.0))
    for s in scans[::2]:
        s["analyzer"] = "ITMS"
    r = _uncorrected(tmp_path, plan, scans, f"b{shift}", stored=_flat("s", shift))
    assert (r["status"], r["complete"]) == ("no_channel", False), r


def test_g2_the_reach_takes_the_ms1_branch_beyond_the_no_curve_reach(tmp_path):
    """A curve reading 0.2 Th low at MS1 and 0.2 Th high at MS2: an M+3
    0.28 Th above the window, beyond the no-curve reach (0.25 Th), is
    brought in by the MS1 shift alone (the review's mutant
    ``shift_ms2_branch`` is killed here, where 0.2 Th above now reaches with
    any curve). Pins the rule."""
    plan = w._plan(channels=ChannelSettings())
    curve = MzAxis(key="d", parameters={},
                   table=pa.table({"level": pa.array([1, 1, 2, 2], pa.int8()), "mz": [100.0, 2000.0] * 2,
                                   "shift_th": [-0.2, -0.2, 0.2, 0.2]}))  # fmt: skip
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.28, "ITMS"), "ms1", stored=curve)
    assert _short(r) == _NEEDED, r


@pytest.mark.parametrize("shift", [None, 0.0])
def test_g2_an_orbitrap_reach_is_not_widened_by_the_ion_traps_offset(tmp_path, shift):
    """On an Orbitrap U is 0 (``UNCORRECTED_AXIS_ERROR``), so the hull is
    its own error about 0 and s: an M+3 0.2 Th above the window, at a
    0.35 Da tolerance, is not needed with no curve or a curve of 0 stored.
    Pins the rule (a U of the ion trap's would need it)."""
    plan = w._plan(channels=ChannelSettings())
    stored = None if shift is None else _flat("s", shift)
    r = _uncorrected(tmp_path, plan, _beyond(plan, 0.2, "FTMS"), f"o{shift}", stored=stored)
    assert _short(r) == _PURE, r


# ── G1: malformed ambiguous_levels are a ValueError everywhere ───────


_AMBIGUOUS = {"an_int": 1, "a_string": "1", "a_string_element": ["x"], "a_null_element": [None],
              "a_float_element": [1.7], "a_bool_element": [True]}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_AMBIGUOUS))
def test_g1_ambiguous_levels_not_a_list_of_levels_are_refused_where_a_curve_is_made(name):
    """``ambiguous_levels`` of 1, ["x"] or [null] made a curve whose methods
    raised TypeError (or took 1.7 as 1); refused where it is made."""
    with pytest.raises(ValueError, match="ambiguous_levels"):
        MzAxis(key="a", table=_GOOD, parameters={"ambiguous_levels": _AMBIGUOUS[name]})


def _bundle_storing(tmp_path, name, write=None):
    plan = w._plan()
    mz = [float(plan.isolation_envelope.mz[k]) for k in range(8)]
    sh = [float(plan.isolation_envelope.share[k]) * 100 for k in range(8)]
    b = w._bundle(tmp_path, w._two_brackets(plan, mz, sh), name)
    if write is not None:
        (b / MZ_AXES_DIR).mkdir(exist_ok=True)
        write(b / MZ_AXES_DIR / "bad.parquet")
    return plan, b


def _write_ambiguous(value):
    import json

    raw = json.dumps({"ambiguous_levels": value}).encode()
    return lambda p: pq.write_table(_GOOD.replace_schema_metadata({b"x.massspec.mz_axis": raw}), p)


@pytest.mark.parametrize("name", ["an_int", "a_string_element", "a_null_element"])
def test_g1_window_totals_take_such_a_stored_curve_as_none(tmp_path, name):
    """``window_totals`` on no curve raised TypeError (or an uncaught
    ValueError from ``int("x")``) for such a stored curve: taken as none."""
    plan, b = _bundle_storing(tmp_path, name, _write_ambiguous(_AMBIGUOUS[name]))
    totals = windows.window_totals(b, store=False)
    assert totals.unapplied_axis is None and totals.table.num_rows > 0
    windows.with_ms1_brackets(plan, b)


_LEVEL_STR = pa.table({"level": ["1", "1"], "mz": [100.0, 2000.0], "shift_th": [-0.1, -0.1]})


@pytest.mark.parametrize("name", ["an_int", "a_string_element", "level_str"])
@pytest.mark.parametrize("caller", ["totals", "brackets", "sweep", "spectrum"])
def test_g1_every_caller_naming_a_malformed_curve_refuses_it_as_a_value_error(tmp_path, name, caller):
    """Named (``mz_axis='bad'``), such a curve gave TypeError, or for a
    string level no error and no correction: a ValueError from each (["x"]
    raised one already, from ``int("x")``, and is pinned)."""
    if name == "level_str":
        write = lambda p: pq.write_table(_LEVEL_STR.replace_schema_metadata({b"x.massspec.mz_axis": b"{}"}), p)  # noqa: E731
    else:
        write = _write_ambiguous(_AMBIGUOUS[name])
    plan, b = _bundle_storing(tmp_path, f"{name}{caller}", write)
    call = {
        "totals": lambda: windows.window_totals(b, mz_axis="bad", store=False),
        "brackets": lambda: windows.with_ms1_brackets(plan, b, mz_axis="bad"),
        "sweep": lambda: sweep(b, plan, SweepSettings(_PPM, mz_axis="bad")),
        "spectrum": lambda: S.spectrum(b, 1, mz_axis="bad"),
    }[caller]
    with pytest.raises(ValueError):
        call()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 0")
def test_g1_an_unreadable_stored_curve_is_no_curve_and_is_described_refused(tmp_path):
    """A stored curve the process cannot read (PermissionError) broke the
    bundle's summary, which caught ValueError alone; window totals take it
    as none and the summary names it refused."""
    def write(p):
        pq.write_table(_GOOD.replace_schema_metadata({b"x.massspec.mz_axis": b"{}"}), p)
        os.chmod(p, 0)

    _, b = _bundle_storing(tmp_path, "perm", write)
    try:
        assert windows.window_totals(b, store=False).unapplied_axis is None
        assert summarize_bundle(b)["mz_axis_refused"]
    finally:
        os.chmod(b / MZ_AXES_DIR / "bad.parquet", 0o644)


# ── G4, G5: a curve's columns of their kind; the summary of any curve ─


@pytest.mark.parametrize("column, values", [
    ("level", pa.array(["1", "1", "2", "2"])),
    ("level", pa.array([1, None, 2, 2], pa.int8())),
    ("level", pa.array([1.0, 1.0, 2.0, 2.0])),
    ("mz", pa.array(["100", "2000", "100", "2000"])),
    ("mz", pa.array([100.0, None, 100.0, 2000.0])),
    ("shift_th", pa.array(["-0.1"] * 4)),
])  # fmt: skip
def test_g5_a_curve_whose_columns_are_not_of_their_kind_is_refused(column, values):
    """A string level matched no level, so the curve applied nothing without
    a word; a null level, a float level or a string m/z were taken in.
    Refused where a curve is made (a null m/z was refused already, as
    non-finite, and is pinned)."""
    table = _GOOD.set_column(_GOOD.column_names.index(column), column, values)
    with pytest.raises(ValueError, match=column):
        MzAxis(key="c", table=table, parameters={})


def test_g5_a_string_level_curve_is_not_applied_as_no_correction(tmp_path):
    """The reviewer's probe: saved with a string level it loaded and
    ``scans.spectrum(mz_axis=)`` returned the uncorrected m/z. Refused."""
    with pytest.raises(ValueError, match="level"):
        MzAxis(key="strlev", table=_GOOD.set_column(0, "level", pa.array(["1", "1", "2", "2"])), parameters={})


def test_g4_a_curve_without_coherence_is_summarised(tmp_path):
    """``summarize_bundle`` read a ``coherence`` column ``MzAxis`` does not
    ask for, and raised KeyError on a curve without one: described, with
    no coherence."""
    _, b = _bundle_storing(tmp_path, "nocoh")
    save_mz_axis(b, _flat("s", -0.1))
    summary = summarize_bundle(b)
    assert summary["mz_axis_refused"] == {}
    bins = [row for entry in summary["mz_axis"] for item in entry["lists"] for row in item["bins"].values()]
    assert bins and all(row["coherence"] is None for row in bins), summary["mz_axis"]
    format_bundle_summary(summary)


# ── G3: a part added during a build is a change, not a foreign read ──


def _added_after_read(tmp_path):
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    read = pm.read_bundle(a)
    counts = [pm._stamped(pq.read_table(a / pm.PRECURSOR_MAJOR_DIR / pm.SCANS_FILENAME), pm.layout_key(a, read=read))]
    last = pm.bundle_files(a)[:-1][-1]
    shutil.copy(last, last.with_name("part-99999.parquet"))
    return a, read, counts


def test_g3_a_part_added_during_the_build_is_reported_as_a_change(tmp_path):
    """A peak part added after the build's read was called another bundle's
    read ("not of its own peak parts"), without the advice to build again:
    it is a change during the build."""
    a, read, counts = _added_after_read(tmp_path)
    with pytest.raises(ValueError, match="changed while its precursor-major layout was built"):
        pm.finish_precursor_major(a, counts, read=read)


def test_g3_check_digests_reports_a_part_added_since_the_read(tmp_path):
    """The same for ``check_digests``: the stat check says the files changed
    since they were read."""
    a, read, _ = _added_after_read(tmp_path)
    with pytest.raises(ValueError, match="changed since the file digests given were read"):
        pm.check_digests(a, read)


def test_g3_another_bundles_read_is_still_named_foreign(tmp_path):
    """Pins F4 of the fifth pass: a byte-identical copy's read is not this
    bundle's."""
    a = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "A")
    c = w._bundle(tmp_path, _scans([_X - 4, _X, _X + 9], [100.0, 21.0, 79.0]), "C")
    with pytest.raises(ValueError, match="not of its own peak parts"):
        pm.check_digests(a, pm.read_bundle(c))


# ── G6: the review's surviving mutants ───────────────────────────────


def test_g6_a_curve_without_an_mz_column_is_refused():
    """Mutant ``cols_no_mz`` survived: no test made a curve without ``mz``.
    Pins the rule."""
    with pytest.raises(ValueError, match="no mz column"):
        MzAxis(key="m", table=_GOOD.drop(["mz"]), parameters={})


def test_g6_load_refuses_a_stored_curve_without_an_mz_column(tmp_path):
    """The same where a curve is read. Pins the rule."""
    _, b = _bundle_storing(
        tmp_path, "nomz", lambda p: pq.write_table(
            _GOOD.drop(["mz"]).replace_schema_metadata({b"x.massspec.mz_axis": b"{}"}), p))  # fmt: skip
    with pytest.raises(ValueError, match="no mz column"):
        load_mz_axis(b)


def test_g6_window_totals_version_is_bumped_for_the_sixth_pass():
    """Mutant ``version_9`` survived: the version is pinned. The reach
    changed in this pass, so totals of v10 are not reused."""
    assert windows.WINDOW_TOTALS_VERSION == 11
