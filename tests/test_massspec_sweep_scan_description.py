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


def _described(scans, *, analyzer="FTMS", energy=27.5, assign=True):
    """The scans with a header: every scan's analyzer, and (``assign``)
    every other MS2 scan a monoisotopic m/z and charge the instrument
    assigned (the precursor m/z it stores is then that, not the
    isolation target)."""
    out = []
    n_ms2 = 0
    for s in scans:
        s = dict(s, analyzer=analyzer(s) if callable(analyzer) else analyzer)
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
    bundle = _bundle(tmp_path, "run", _described(run.scans))
    ledger = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL), layout=layout).scans
    meta = _metadata(bundle)
    by = np.argsort(ledger.scan)
    assert ledger.scan[by].tolist() == meta["scan"]
    table = ledger.table().take(pa.array(by))
    for column in ("analyzer", "activation_type", "precursor_charge", "precursor_mz", "monoisotopic_mz_override"):
        assert table.column(column).to_pylist() == meta[column], column
    assert table.column("collision_energy").to_pylist() == meta["collision_energy"]
    # What the plan's header flags read: an assignment where the instrument
    # made one, unknown (NaN) where it did not, which is not "no match".
    ms2 = ledger.level == 2
    assigned = np.isfinite(ledger.monoisotopic_mz)
    assert assigned[ms2].any() and not assigned[ms2].all() and not assigned[~ms2].any()
    np.testing.assert_array_equal(ledger.precursor_mz[assigned], ledger.monoisotopic_mz[assigned])
    assert (ledger.precursor_charge[assigned] == 2).all() and (ledger.precursor_charge[~ms2] == 0).all()


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_dia_run_has_no_precursor_charge_whatever_its_header_says(tmp_path, layout):
    """A DIA window isolates every precursor in it. An Orbitrap DIA method
    records its default charge state on every MS2 scan (3, on a surveyed
    run) and could record a monoisotopic m/z; the bundle keeps them, the
    ledger does not take them for the precursor's."""
    run = planted_run(acquisition="dia", cycles=20, window_width=100.0)
    scans = [dict(s, precursor_charge=3) if s["level"] == 2 else s for s in _described(run.scans, assign=False)]
    ms2 = [i for i, s in enumerate(scans) if s["level"] == 2]
    scans[ms2[0]].update(monoisotopic_mz_override=scans[ms2[0]]["precursor_mz"])
    bundle = _bundle(tmp_path, "run", scans)
    assert set(_metadata(bundle)["precursor_charge"]) == {None, 3}
    ledger = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL), layout=layout).scans
    assert (ledger.precursor_charge == 0).all() and np.isnan(ledger.monoisotopic_mz).all()
    table = ledger.table()
    assert table.column("precursor_charge").null_count == table.num_rows
    assert table.column("monoisotopic_mz_override").null_count == table.num_rows
    # Its scans still have a mode and a precursor m/z (the target).
    assert np.isfinite(ledger.precursor_mz[ledger.level == 2]).all()
    assert (ledger.fragmentation_modes()[0][ledger.level == 2] >= 0).all()


def test_the_header_survives_the_ledger_on_disk(tmp_path):
    run = planted_run(acquisition="dda", cycles=40)
    bundle = _bundle(tmp_path, "run", _described(run.scans))
    ledger = sweep(bundle, _plan(run), SweepSettings(tolerances=_TOL)).scans
    _write(ledger.table(), tmp_path / "scans.parquet")
    back = _read_ledger(tmp_path / "scans.parquet")
    for name in ("analyzer", "activation", "collision_energy", "precursor_mz", "precursor_charge", "monoisotopic_mz"):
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
    table = ledger.table()
    for column in ("analyzer", "activation_type", "collision_energy", "monoisotopic_mz_override"):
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
                   "monoisotopic_mz_override"):  # fmt: skip
        assert table.column(column).null_count == n, column
    assert ledger.fragmentation_modes() == (ledger.fragmentation_modes()[0], ())
    assert ledger.one_analyzer(2, "points") is None


def test_encode_strings_codes_by_sorted_value():
    codes, vocabulary = encode_strings(pa.chunked_array([["ITMS", None], ["FTMS", "ITMS"]]))
    assert vocabulary == ("FTMS", "ITMS") and codes.tolist() == [1, -1, 0, 1]
