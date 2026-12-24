"""The scan's header in the sweep's ledger (ladder-evidence plan §1.1): its
analyzer, activation, collision energy, precursor m/z and charge and the
instrument's monoisotopic m/z, the fragmentation mode keyed from them, and
the refusal of a level measured with several analyzers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _massspec_fixtures import planted_run, write_bundle, write_bundle_manifest
from constellation.massspec.precursor_major import build_precursor_major
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, _read_ledger, _scan_metadata, _write, sweep
from constellation.massspec.sweep.reduce import FragmentationMode, Ledger, encode_strings
from constellation.massspec.sweep.schemas import SWEEP_SCAN_TABLE

_TOL = {1: (20.0, "ppm"), 2: (0.35, "Da")}


def _described(scans, *, analyzer="FTMS", energy=27.5, assign=True, dependent=None):
    """The scans with a header: every scan's analyzer, and (``assign``)
    every other MS2 scan a monoisotopic m/z and charge the instrument
    assigned (the precursor m/z it stores is then that, not the
    isolation target). ``dependent`` is every MS2 scan's flag (MS1 scans
    False), or left unrecorded (None)."""
    out = []
    n_ms2 = 0
    for s in scans:
        s = dict(s, analyzer=analyzer(s) if callable(analyzer) else analyzer)
        if dependent is not None:
            s["dependent"] = bool(dependent) and s["level"] == 2
        if s["level"] == 2:
            s["collision_energy"] = energy
            if assign and n_ms2 % 2 == 0:
                mono = float(s["precursor_mz"]) - 0.5
                s.update(monoisotopic_mz_override=mono, precursor_mz=mono, precursor_charge=2)
            n_ms2 += 1
        out.append(s)
    return out


def _bundle(root: Path, name: str, scans) -> Path:
    bundle = write_bundle_manifest(write_bundle(root, name, scans, row_group_size=97))
    build_precursor_major(bundle)
    return bundle


def _plan(run):
    return compile_queries(pa.Table.from_pylist(run.targets.to_pylist(), schema=XIC_TARGET_TABLE), levels=[1, 2])


def _metadata(bundle: Path) -> dict[str, list]:
    t = pq.read_table(bundle / "scan_metadata.parquet").sort_by("scan")
    return {name: t.column(name).to_pylist() for name in t.column_names}


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_the_ledger_carries_each_scans_header(tmp_path, layout):
    run = planted_run(acquisition="dda", cycles=40)
    bundle = _bundle(tmp_path, "run", _described(run.scans, dependent=True))
    ledger = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL), layout=layout).scans
    meta = _metadata(bundle)
    by = np.argsort(ledger.scan)
    assert ledger.scan[by].tolist() == meta["scan"]
    table = ledger.table().take(pa.array(by))
    for column in ("analyzer", "activation_type", "precursor_charge", "precursor_mz", "monoisotopic_mz_override",
                   "dependent"):  # fmt: skip
        assert table.column(column).to_pylist() == meta[column], column
    assert table.column("collision_energy").to_pylist() == meta["collision_energy"]
    # The instrument's assignment where it made one, NaN where it did not
    # (the header flag, ``sweep.header``, then compares the m/z isolated).
    ms2 = ledger.level == 2
    assigned = np.isfinite(ledger.monoisotopic_mz)
    assert assigned[ms2].any() and not assigned[ms2].all() and not assigned[~ms2].any()
    np.testing.assert_array_equal(ledger.precursor_mz[assigned], ledger.monoisotopic_mz[assigned])
    assert (ledger.precursor_charge[assigned] == 2).all() and (ledger.precursor_charge[~ms2] == 0).all()
    # Data-dependent scans: what the header records is the instrument's assignment.
    recorded = (ledger.precursor_charge > 0) | assigned
    assert recorded[ms2].all()
    np.testing.assert_array_equal(ledger.assignment() == 1, ms2)
    np.testing.assert_array_equal(ledger.assigned_charge(), np.where(ms2, ledger.precursor_charge, 0))
    np.testing.assert_array_equal(ledger.assigned_monoisotopic_mz(), ledger.monoisotopic_mz)


def _dia_with_default_charge(cycles: int, **described):
    """A DIA run whose every MS2 scan records the method's default charge
    (3, as a surveyed Orbitrap DIA run does) and one a monoisotopic m/z."""
    run = planted_run(acquisition="dia", cycles=cycles, window_width=100.0)
    scans = [dict(s, precursor_charge=3) if s["level"] == 2 else s
             for s in _described(run.scans, assign=False, **described)]  # fmt: skip
    ms2 = [i for i, s in enumerate(scans) if s["level"] == 2]
    scans[ms2[0]].update(monoisotopic_mz_override=scans[ms2[0]]["precursor_mz"])
    return run, scans


@pytest.mark.parametrize(
    ("dependent", "charge", "mono", "want"),
    [
        (1, 2, 500.0, 1), (1, 2, np.nan, 1), (1, 0, 500.0, 1), (1, 0, np.nan, 0),
        (0, 2, 500.0, 0), (0, 0, np.nan, 0),
        (-1, 2, 500.0, -1), (-1, 2, np.nan, -1), (-1, 0, 500.0, -1), (-1, 0, np.nan, 0),
    ],
)  # fmt: skip
def test_assignment_is_dependency_and_a_recorded_header_together(dependent, charge, mono, want):
    """``Ledger.assignment()``'s truth table (Codex's review of #133, finding
    1): 1 a data-dependent scan whose header records a charge or a
    monoisotopic m/z; -1 a header that records one where nothing says
    whether the scan was data-dependent (an assignment that may or may not
    be); 0 otherwise, including a header that records neither, whatever is
    known of the scan, since there is then no assignment. §1.2's header
    flag (``sweep.header``) is unknown wherever ``dependent`` is not 1, and
    compares a data-dependent scan without an assignment by the m/z it
    isolated, as the prototype does."""
    ledger = Ledger(np.arange(1), np.array([2], np.int8), np.zeros(1), np.full(1, 400.0), np.full(1, 600.0),
                    np.zeros(1, np.int64), precursor_charge=np.array([charge], np.int8),
                    monoisotopic_mz=np.array([mono]), dependent=np.array([dependent], np.int8))  # fmt: skip
    assert ledger.assignment()[0] == want
    assert ledger.assigned_charge()[0] == (charge if want == 1 else 0)
    assigned = ledger.assigned_monoisotopic_mz()[0]
    assert (assigned == mono) if want == 1 and np.isfinite(mono) else np.isnan(assigned)


def test_a_malformed_filter_string_does_not_stop_the_ledger(tmp_path):
    """A bundle without the ``dependent`` column reads it from its filter
    strings, which went through the whole filter parser and raised on an
    energy cut short (``@hcd.``; Codex's review of #133, finding 3). The flag
    is read from the tokens alone; a string that is not a Thermo filter
    says nothing."""
    _, scans = _dia_with_default_charge(6)
    for k, s in enumerate(scans):
        s["filter_string"] = (
            "FTMS + p NSI Full ms [400.0000-1600.0000]" if s["level"] == 1
            else "FTMS + c NSI d Full ms2 500.00@hcd. [100.0-900.0]" if k % 2
            else "not a d filter"
        )  # fmt: skip
    ledger = _scan_metadata(_bundle(tmp_path, "run", scans))
    rows = ledger.scan_rows(np.array([s["scan"] for s in scans]))
    want = np.array([0 if s["level"] == 1 else (1 if k % 2 else -1) for k, s in enumerate(scans)], np.int8)
    np.testing.assert_array_equal(ledger.dependent[rows], want)


@pytest.mark.parametrize("cycles", [8, 9, 10, 11, 20])
def test_whether_a_header_assigns_its_precursor_is_the_scan_s_not_the_run_s(tmp_path, cycles):
    """A DIA window's charge is the method's, whatever the run's length.
    Until Codex's review (2026-12-24) the ledger withheld charge and
    monoisotopic m/z when the acquisition test (ten visits per window)
    called the run DIA: a planted run kept charge 3 at 8 and 9 cycles and
    lost it at 10. Now the header's values are kept and each scan's
    flag says whether they are an assignment: not, in every scan of a DIA
    run, at any length; unknown where nothing says."""
    run, scans = _dia_with_default_charge(cycles, dependent=False)
    ledger = _scan_metadata(_bundle(tmp_path, "run", scans))
    ms2 = ledger.level == 2
    assert (ledger.precursor_charge[ms2] == 3).all()  # the header, kept
    assert (ledger.dependent == 0).all()
    assert (ledger.assignment() == 0).all() and (ledger.assigned_charge() == 0).all()
    assert np.isnan(ledger.assigned_monoisotopic_mz()).all()
    # With nothing to say whether a scan was data-dependent: unknown, not none.
    _, bare = _dia_with_default_charge(cycles)
    bare = [{k: v for k, v in s.items() if k != "filter_string"} for s in bare]
    unknown = _scan_metadata(_bundle(tmp_path, "bare", bare))
    assert (unknown.dependent == -1).all()
    assert (unknown.assignment()[ms2] == -1).all() and (unknown.assignment()[~ms2] == 0).all()


def test_a_repeatedly_targeted_run_keeps_its_assignments(tmp_path):
    """Data-dependent scans that isolate the same windows cycle after cycle
    (what the acquisition test calls DIA) keep the instrument's
    assignments."""
    _, scans = _dia_with_default_charge(20, dependent=True)
    ledger = _scan_metadata(_bundle(tmp_path, "run", scans))
    ms2 = ledger.level == 2
    assert (ledger.assignment()[ms2] == 1).all() and (ledger.assigned_charge()[ms2] == 3).all()


def test_a_thermo_bundle_from_before_v6_says_it_by_its_filter_strings(tmp_path):
    """A bundle with no ``dependent`` column reads each scan's from its
    filter string: ``d`` for a data-dependent scan, nothing for a DIA
    window (as on a surveyed DDA and DIA run)."""
    _, scans = _dia_with_default_charge(6)
    for k, s in enumerate(scans):
        if s["level"] == 1:
            s["filter_string"] = "FTMS + p NSI Full ms [400.0000-1600.0000]"
        else:
            flag = "d " if k % 2 else ""
            s["filter_string"] = f"FTMS + c NSI {flag}Full ms2 500.0000@hcd27.00 [100.0000-1500.0000]"
    ledger = _scan_metadata(_bundle(tmp_path, "run", scans))
    want = np.array([int(s["level"] == 2 and k % 2 == 1) for k, s in enumerate(scans)], np.int8)
    rows = ledger.scan_rows(np.array([s["scan"] for s in scans]))
    np.testing.assert_array_equal(ledger.dependent[rows], want)


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_slice_of_a_run_says_what_the_whole_run_says(tmp_path, layout):
    """Each scan's flag is its own, so a sweep over part of a run gives its
    scans what the whole run's sweep gives them."""
    run, scans = _dia_with_default_charge(20, dependent=False)
    bundle = _bundle(tmp_path, "run", scans)
    whole = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL), layout=layout).scans
    first = int(whole.scan.min())
    part = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL), layout=layout,
                 scan_range=(first, first + 12)).scans  # fmt: skip
    rows = whole.scan_rows(part.scan)
    np.testing.assert_array_equal(part.assignment(), whole.assignment()[rows])
    np.testing.assert_array_equal(part.precursor_charge, whole.precursor_charge[rows])


def test_the_header_survives_the_ledger_on_disk(tmp_path):
    run = planted_run(acquisition="dda", cycles=40)
    scans = _described(run.scans, dependent=True)
    scans[0].pop("dependent")  # one scan that says nothing, by either
    scans[0].pop("filter_string")
    bundle = _bundle(tmp_path, "run", scans)
    ledger = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL)).scans
    assert set(ledger.dependent.tolist()) == {-1, 0, 1}
    _write(ledger.table(), tmp_path / "scans.parquet")
    back = _read_ledger(tmp_path / "scans.parquet")
    for name in ("analyzer", "activation", "collision_energy", "precursor_mz", "precursor_charge", "monoisotopic_mz",
                 "dependent"):  # fmt: skip
        np.testing.assert_array_equal(getattr(back, name), getattr(ledger, name), err_msg=name)
    assert (back.analyzers, back.activations) == (ledger.analyzers, ledger.activations)
    assert back.fragmentation_modes()[1] == ledger.fragmentation_modes()[1]
    np.testing.assert_array_equal(back.fragmentation_modes()[0], ledger.fragmentation_modes()[0])
    assert pq.read_schema(tmp_path / "scans.parquet").equals(SWEEP_SCAN_TABLE, check_metadata=False)


def test_a_fragmentation_mode_is_analyzer_activation_and_rounded_energy(tmp_path):
    run = planted_run(acquisition="dia", cycles=20, window_width=100.0)
    scans = _described(run.scans, energy=27.5)
    # A second energy on every other MS2 scan, and one MS2 scan without one.
    ms2 = [i for i, s in enumerate(scans) if s["level"] == 2]
    for k, i in enumerate(ms2):
        if k % 2:
            scans[i]["collision_energy"] = 33.4
    scans[ms2[0]]["collision_energy"] = None
    ledger = _scan_metadata(_bundle(tmp_path, "run", scans))
    codes, modes = ledger.fragmentation_modes()
    assert modes == (FragmentationMode("FTMS", "cid", 28), FragmentationMode("FTMS", "cid", 33))
    assert (codes[ledger.level == 1] == -1).all()
    row = ledger.scan_rows(np.array([scans[ms2[0]]["scan"]]))[0]
    assert codes[row] == -1  # no energy, no mode
    named = (ledger.level == 2) & (codes >= 0)
    energies = {modes[c].energy for c in codes[named]}
    assert energies == {28, 33}


def test_an_imported_dia_says_nothing_it_does_not_record(tmp_path):
    """A ``.dia`` records no analyzer, activation or energy, and its precursor
    m/z is the isolation target: no scan has a mode or an assignment."""
    from constellation.massspec.io.encyclopedia import import_dia, write_dia

    run = planted_run(acquisition="dia", cycles=6, window_width=100.0)
    source = write_bundle_manifest(write_bundle(tmp_path, "src", _described(run.scans, assign=False)))
    write_dia([source], tmp_path / "run.dia")
    (imported,) = import_dia(tmp_path / "run.dia", tmp_path / "imported")
    ledger = _scan_metadata(imported)
    ms2 = ledger.level == 2
    assert (ledger.analyzer == -1).all() and (ledger.activation == -1).all()
    assert np.isnan(ledger.collision_energy).all() and np.isnan(ledger.monoisotopic_mz).all()
    assert np.isfinite(ledger.precursor_mz[ms2]).all()
    np.testing.assert_allclose(ledger.precursor_mz[ms2], (ledger.lower[ms2] + ledger.upper[ms2]) / 2)
    assert (ledger.fragmentation_modes()[0] == -1).all() and ledger.fragmentation_modes()[1] == ()
    assert ledger.one_analyzer(2, "run") is None
    assert (ledger.dependent == -1).all()  # a .dia says nothing of it
    table = ledger.table()
    for column in ("analyzer", "activation_type", "collision_energy", "monoisotopic_mz_override", "dependent"):
        assert table.column(column).null_count == table.num_rows, column


def test_a_level_measured_with_several_analyzers_is_refused(tmp_path):
    run = planted_run(acquisition="dia", cycles=6, window_width=100.0)
    one = _scan_metadata(_bundle(tmp_path, "one", _described(run.scans, analyzer="ITMS")))
    assert one.one_analyzer(2, "one") == "ITMS" and one.one_analyzer(1, "one") == "ITMS"

    flip = iter(range(10**6))
    mixed = _described(run.scans, analyzer=lambda s: "FTMS" if s["level"] == 1 or next(flip) % 2 else "ITMS")
    ledger = _scan_metadata(_bundle(tmp_path, "mixed", mixed))
    assert ledger.one_analyzer(1, "mixed") == "FTMS"
    with pytest.raises(ValueError, match="several analyzers"):
        ledger.one_analyzer(2, "mixed")

    partial = _described(run.scans, analyzer=lambda s: "FTMS" if s["level"] == 1 else None)
    partial[[i for i, s in enumerate(partial) if s["level"] == 2][0]]["analyzer"] = "FTMS"
    with pytest.raises(ValueError, match="some MS2 scans record their analyzer"):
        _scan_metadata(_bundle(tmp_path, "partial", partial)).one_analyzer(2, "partial")


def test_a_ledger_without_metadata_records_no_header():
    n = 3
    ledger = Ledger(np.arange(n), np.array([1, 2, 2], np.int8), np.arange(n, dtype=float), np.full(n, np.nan),
                    np.full(n, np.nan), np.zeros(n, np.int64))  # fmt: skip
    table = ledger.table()
    for column in ("analyzer", "activation_type", "collision_energy", "precursor_mz", "precursor_charge",
                   "monoisotopic_mz_override", "dependent"):  # fmt: skip
        assert table.column(column).null_count == n, column
    assert (ledger.assignment() == 0).all()
    assert ledger.fragmentation_modes() == (ledger.fragmentation_modes()[0], ())
    assert ledger.one_analyzer(2, "points") is None


def test_encode_strings_codes_by_sorted_value():
    codes, vocabulary = encode_strings(pa.chunked_array([["ITMS", None], ["FTMS", "ITMS"]]))
    assert vocabulary == ("FTMS", "ITMS") and codes.tolist() == [1, -1, 0, 1]
