"""Whether an MS2 scan's header names a query's precursor (ladder-evidence
plan §1.2): the header m/z within 10 ppm of the query's M0, M+1 or M+2 m/z
at the query's charge or none recorded, known only in a data-dependent
scan; a reported flag that gates nothing."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
import torch

from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
from constellation.massspec.precursor_major import build_precursor_major
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.header import HEADER_TOLERANCE_PPM, header_match
from constellation.massspec.sweep.reduce import Ledger, Matches, QueryBatch

_TOL = {1: (20.0, "ppm"), 2: (0.35, "Da")}


def _ledger(header_mz, header_z=0, dependent=1, mono=np.nan, level=2) -> Ledger:
    """One scan per header given, all at MS2 unless ``level`` says."""
    n = np.size(header_mz)
    full = lambda v, dt=float: np.broadcast_to(np.asarray(v, dt), (n,)).copy()  # noqa: E731
    return Ledger(np.arange(n), full(level, np.int8), np.arange(n, dtype=float), np.full(n, np.nan),
                  np.full(n, np.nan), np.ones(n, np.int64), precursor_mz=full(header_mz),
                  precursor_charge=full(header_z, np.int8), monoisotopic_mz=full(mono),
                  dependent=full(dependent, np.int8))  # fmt: skip


_MZ0, _Z = 600.3, 2


def _one(header_mz, *, query_mz=_MZ0, query_z=_Z, **kw):
    h = header_match(_ledger([header_mz], **kw), np.array([query_mz]), np.array([query_z], np.int16), [0], [0])
    return h, int(h.matches()[0])


@pytest.mark.parametrize("k", [0, 1, 2])
def test_a_header_at_m0_m1_or_m2_names_the_precursor(k):
    h, flag = _one(_MZ0 + k * ISOTOPE_MASS_DIFF / _Z)
    assert flag == 1 and h.isotope[0] == k and h.error_ppm[0] == pytest.approx(0.0, abs=1e-9)


def test_a_header_at_m3_or_elsewhere_names_another():
    for header in (_MZ0 + 3 * ISOTOPE_MASS_DIFF / _Z, _MZ0 - ISOTOPE_MASS_DIFF / _Z, 700.0):
        h, flag = _one(header)
        assert flag == 0 and h.known[0], header


def test_the_tolerance_is_in_ppm_of_m0():
    """10 ppm of the query's M0 m/z, the prototype's rule, at any isotope."""
    step = ISOTOPE_MASS_DIFF / _Z
    for k in (0, 2):
        inside, _ = _one(_MZ0 + k * step + 9.99e-6 * _MZ0)
        outside, _ = _one(_MZ0 + k * step - 10.01e-6 * _MZ0)
        assert inside.matches()[0] == 1 and outside.matches()[0] == 0
        assert inside.error_ppm[0] == pytest.approx(9.99) and outside.error_ppm[0] == pytest.approx(-10.01)
        # The tolerance is applied afterwards, so any can be.
        assert outside.matches(10.02)[0] == 1 and inside.matches(9.98)[0] == 0
    assert HEADER_TOLERANCE_PPM == 10.0


def test_the_charge_must_agree_or_be_unrecorded():
    for header_z, want in ((0, 1), (_Z, 1), (3, 0), (1, 0)):
        h, flag = _one(_MZ0, header_z=header_z)
        assert flag == want and h.charge_agrees[0] == bool(want), header_z


def test_only_a_data_dependent_scan_s_header_can_name_a_precursor():
    """A DIA window's header m/z is its centre and its charge the method's;
    an imported ``.dia``'s says nothing of how the scan was made: unknown,
    not false, even where the m/z is the query's M0."""
    for dependent in (0, -1):
        h, flag = _one(_MZ0, header_z=_Z, dependent=dependent)
        assert flag == -1 and not h.known[0] and h.isotope[0] == -1 and np.isnan(h.error_ppm[0])
        assert not h.charge_agrees[0]


def test_nothing_to_compare_is_unknown():
    assert _one(np.nan)[1] == -1  # no header m/z
    assert _one(_MZ0, query_mz=np.nan)[1] == -1  # a query without a precursor m/z
    assert _one(_MZ0, query_z=-1)[1] == -1  # nor a charge


def test_assigned_says_whether_the_header_m_z_is_the_instrument_s_assignment():
    """A data-dependent scan without an assignment (charge 0, as for most of
    a surveyed DDA run's MS2 scans) is compared by the m/z it isolated."""
    isolated, flag = _one(_MZ0 + ISOTOPE_MASS_DIFF / _Z)
    assert flag == 1 and not isolated.assigned[0]
    assigned, flag = _one(_MZ0, header_z=_Z, mono=_MZ0)
    assert flag == 1 and assigned.assigned[0]


def test_a_charge_alone_leaves_the_m_z_compared_the_one_isolated():
    """A data-dependent scan recording a charge and a monoisotopic m/z of 0
    (none): the reader stores the m/z isolated, which is what is compared,
    so it is not the instrument's assignment, though ``Ledger.assignment()``
    counts the charge (Codex's review of #134, A1: it said assigned)."""
    led = _ledger([500.25], header_z=2)
    h = header_match(led, np.array([500.25]), np.array([2], np.int16), [0], [0])
    assert led.assignment()[0] == 1
    assert h.matches()[0] == 1 and h.charge_agrees[0] and not h.assigned[0]
    for header_z, mono, want in ((0, np.nan, False), (2, np.nan, False), (0, 500.25, True), (2, 500.25, True)):
        h = header_match(_ledger([500.25], header_z=header_z, mono=mono), np.array([500.25]),
                         np.array([2], np.int16), [0], [0])  # fmt: skip
        assert h.assigned[0] == want, (header_z, mono)


def test_an_m_z_of_zero_or_below_names_nothing():
    """Unknown, without a warning, rather than a ppm of a nonphysical m/z
    (C1: a query and header at 0 gave 0 with division warnings, both at
    -600.3 gave 1)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for query_mz, header in ((0.0, 0.0), (-600.3, -600.3), (600.3, 0.0), (600.3, -600.3), (-600.3, 600.3)):
            h, flag = _one(header, query_mz=query_mz)
            assert flag == -1 and not h.known[0], (query_mz, header)


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_a_tolerance_must_be_finite_and_not_negative(tolerance):
    """A negative or NaN tolerance called every header another precursor's
    and an infinite one every header the query's (C2): refused, in the
    long form and the dense view alike. 0 is a tolerance."""
    h, _ = _one(_MZ0)
    with pytest.raises(ValueError, match="tolerance"):
        h.matches(tolerance)
    assert h.matches(0.0)[0] == 1
    from constellation.massspec.sweep.dense import Dense

    known = torch.ones(1, 1, dtype=torch.bool)
    dense = SimpleNamespace(level=2, header_known=known, header_charge_agrees=known,
                            header_error_ppm=torch.zeros(1, 1, dtype=torch.float64))  # fmt: skip
    with pytest.raises(ValueError, match="tolerance"):
        Dense.header_match(dense, tolerance)
    assert Dense.header_match(dense, 0.0).item() == 1


def test_a_batch_s_cost_is_its_pairs_not_the_run_s(monkeypatch):
    """Only the pairs' own rows are read: nothing is computed over the
    whole ledger (B1: ``Ledger.assignment()`` over every scan at each call,
    0.5 ms a call on 250,000 scans, at every dense view)."""

    def whole(self):
        raise AssertionError("computed over the whole ledger")

    monkeypatch.setattr(Ledger, "assignment", whole)
    n = 250_000
    led = _ledger(np.full(n, _MZ0), header_z=2)
    h = header_match(led, np.array([_MZ0]), np.array([2], np.int16), np.zeros(3, np.int64), np.array([0, 7, n - 1]))
    assert (h.matches() == 1).all()


def test_a_header_is_read_at_ms2_only():
    with pytest.raises(ValueError, match="MS2"):
        header_match(_ledger([_MZ0], level=1), np.array([_MZ0]), np.array([2], np.int16), [0], [0])
    led = _ledger([_MZ0])
    batch = QueryBatch(plan=_plan(), queries=np.arange(1), matches=Matches.empty(), scans=led,
                       scan_order=led.order(), settings=SweepSettings(tolerances=_TOL))  # fmt: skip
    with pytest.raises(ValueError, match="MS1"):
        batch.header(1)


# ── on a run ─────────────────────────────────────────────────────────

_PEPTIDES = [("LVNELTEFAK", 2), ("SAMPLERSAMPLERSAMPLERSAMPLERK", 3), ("ELVISLIVESK", 2), ("LVNELTEFAK", 3)]


def _plan(peptides=_PEPTIDES):
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None)
            for i, (s, z) in enumerate(peptides)]  # fmt: skip
    return compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[2])


def _scans(plan):
    """An MS1 scan, then per query MS2 scans triggered (1.3 Th windows) on
    each of M0..M+3 with the isolated m/z as header and no charge, one with
    the instrument's assignment, one assigned another charge, one with a
    charge and no monoisotopic m/z (triggered on M+1), one header
    6 ppm and one 15 ppm off, a DIA-like scan (not data-dependent) on M0,
    one of unknown dependency, and one triggered on another peptide's M0
    whose window still holds this one's isotopes."""
    scans = [dict(scan=1, level=1, rt=0.0, mz=np.array([400.0, 900.0]), intensity=np.array([1e4, 1e4]),
                  scan_window_lower=300.0, scan_window_upper=1500.0, dependent=False)]  # fmt: skip
    ch = plan.fragments
    n = 1

    def add(q, header, *, z=0, mono=None, dependent=True, centre=None):
        nonlocal n
        n += 1
        c = header if centre is None else centre
        mz = np.sort(ch.mz[ch.offsets[q]:ch.offsets[q + 1]])
        scans.append(dict(scan=n, level=2, rt=2.0 * n, mz=mz, intensity=np.full(mz.size, 5e3),
                          isolation_lower=c - 0.65, isolation_upper=c + 0.65, precursor_scan=1.0,
                          precursor_mz=header, precursor_charge=z, monoisotopic_mz_override=mono,
                          dependent=dependent, activation_type="hcd", analyzer="FTMS",
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip

    for q in range(plan.n_queries):
        mz0, z = float(plan.precursor_mz[q]), int(plan.precursor_charge[q])
        for k in range(4):
            add(q, mz0 + k * ISOTOPE_MASS_DIFF / z)
        add(q, mz0, z=z, mono=mz0)
        add(q, mz0, z=z + 1, mono=mz0)
        add(q, mz0 + ISOTOPE_MASS_DIFF / z, z=z)  # a charge and no monoisotopic m/z: the m/z isolated
        add(q, mz0 * (1 + 6e-6))
        add(q, mz0 * (1 + 15e-6))
        add(q, mz0, z=z, dependent=False)
        add(q, mz0, z=z, mono=mz0, dependent=None)
        add(q, mz0 + 0.2, centre=mz0 + 0.2)  # another precursor 0.2 Th up
    return scans


def _bundle(tmp_path: Path, plan, name="run") -> tuple[Path, list[dict]]:
    scans = _scans(plan)
    bundle = write_bundle_manifest(write_bundle(tmp_path, name, scans))
    build_precursor_major(bundle)
    return bundle, scans


def _oracle(plan, scans, eligible: set[tuple[int, int]]) -> dict[tuple[int, int], tuple]:
    """By hand, per (query, scan number): (flag, isotope, assigned)."""
    by_scan = {s["scan"]: s for s in scans}
    out = {}
    for q, scan in eligible:
        s = by_scan[scan]
        mz0, z = float(plan.precursor_mz[q]), int(plan.precursor_charge[q])
        if s.get("dependent") is not True:
            out[(q, scan)] = (-1, -1, False)
            continue
        err = [abs(s["precursor_mz"] - (mz0 + k * ISOTOPE_MASS_DIFF / z)) / mz0 * 1e6 for k in range(3)]
        k = int(np.argmin(err))
        hz = s.get("precursor_charge") or 0
        flag = int(err[k] <= 10.0 and (hz <= 0 or hz == z))
        assigned = s.get("monoisotopic_mz_override") is not None  # the m/z compared is it
        out[(q, scan)] = (flag, k, assigned)
    return out


_HEADER_ROWS = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("flag", pa.int8()), ("isotope", pa.int8()),
                          ("assigned", pa.bool_()), ("error_ppm", pa.float64())])  # fmt: skip


class _HeaderRows:
    """A reducer writing each eligible pair's header, so that every layout
    and worker count is compared through what a sweep returns."""

    name = "header_rows"
    schema = _HEADER_ROWS
    gated = False

    def reduce(self, batch):
        h = batch.header(2)
        return pa.table({"query": batch.plan.global_query(h.query), "scan": batch.scans.scan[h.row],
                         "flag": h.matches(), "isotope": h.isotope, "assigned": h.assigned,
                         "error_ppm": h.error_ppm}, schema=_HEADER_ROWS)  # fmt: skip


def _header_rows(bundle, plan, **kw) -> dict[tuple[int, int], tuple]:
    t = sweep(bundle, plan, SweepSettings(tolerances=_TOL), reducers=[_HeaderRows()], **kw).table("header_rows")
    cols = [t.column(c).to_pylist() for c in ("query", "scan", "flag", "isotope", "assigned", "error_ppm")]
    out = {(q, s): (f, k, a, e) for q, s, f, k, a, e in zip(*cols, strict=True)}
    assert len(out) == t.num_rows  # one row per pair
    return out


@pytest.mark.parametrize(("layout", "workers"), [("scan_major", 1), ("scan_major", 2), ("precursor_major", 1)])
def test_every_pair_s_header_is_the_oracle_s_in_every_layout(tmp_path, layout, workers):
    plan = _plan()
    bundle, scans = _bundle(tmp_path, plan)
    kw = dict(workers=workers, work_dir=tmp_path / "w") if workers > 1 else {}
    got = _header_rows(bundle, plan, layout=layout, **kw)
    want = _oracle(plan, scans, set(got))
    assert {k: v[:3] for k, v in got.items()} == want
    # Every case is there: a match at each of M0..M+2, misses, and unknowns.
    flags = [v[0] for v in want.values()]
    assert {(v[0], v[1]) for v in want.values() if v[0] == 1} >= {(1, 0), (1, 1), (1, 2)}
    assert flags.count(0) and flags.count(-1)
    # Every MS2 scan made for a query is one of its pairs (the windows hold an isotope).
    per_query = len(scans[1:]) // plan.n_queries
    for q in range(plan.n_queries):
        assert {s for qq, s in got if qq == q} >= set(range(2 + q * per_query, 2 + (q + 1) * per_query))
    # The same values, to the bit, whatever the layout.
    if (layout, workers) != ("scan_major", 1):
        reference = _header_rows(bundle, plan)
        assert got.keys() == reference.keys()
        for key, value in got.items():
            np.testing.assert_array_equal(np.array(value[3]), np.array(reference[key][3]), err_msg=str(key))


def test_the_flag_gates_nothing(tmp_path):
    """A scan triggered on another precursor whose window holds the query's
    isotopes is eligible, with flag 0; a DIA-like scan on the
    query's M0 is eligible with flag -1."""
    plan = _plan()
    bundle, scans = _bundle(tmp_path, plan)
    got = _header_rows(bundle, plan)
    per_query = len(scans[1:]) // plan.n_queries
    for q in range(plan.n_queries):
        other = 1 + (q + 1) * per_query  # the last scan of the query's own, triggered 0.2 Th up
        dia = other - 2
        assert got[(q, other)][0] == 0 and got[(q, dia)][0] == -1


def test_the_dense_view_carries_the_header(tmp_path):
    plan = _plan()
    bundle, _ = _bundle(tmp_path, plan)
    settings = SweepSettings(tolerances=_TOL)
    ledger = sweep(bundle, plan, settings).scans
    every = np.arange(plan.n_queries, dtype=np.int64)
    batch = QueryBatch(plan=plan, queries=every, matches=Matches.empty(), scans=ledger,
                       scan_order=ledger.order(), settings=settings)  # fmt: skip
    dense, long = batch.dense(2), batch.header(2)
    by_pair = {(int(q), int(r)): i for i, (q, r) in enumerate(zip(long.query, long.row, strict=True))}
    rows = dense.row.numpy()
    flag = dense.header_match().numpy()
    want_flag = long.matches()
    for qi, si in zip(*np.nonzero(rows >= 0), strict=True):
        i = by_pair[(int(dense.queries[qi]), int(rows[qi, si]))]
        assert flag[qi, si] == want_flag[i]
        assert dense.header_known[qi, si].item() == long.known[i]
        assert dense.header_isotope[qi, si].item() == long.isotope[i]
        np.testing.assert_array_equal(dense.header_error_ppm[qi, si].numpy(), long.error_ppm[i])
        assert dense.header_charge_agrees[qi, si].item() == long.charge_agrees[i]
        assert dense.header_assigned[qi, si].item() == long.assigned[i]
    assert (flag[rows < 0] == -1).all() and not dense.header_known.numpy()[rows < 0].any()
    assert (dense.header_match(1e6).numpy() != -1).sum() == (flag != -1).sum()
    # MS1 has none.
    plan1 = compile_queries(pa.Table.from_pylist(
        [dict(target_id=0, modified_sequence="LVNELTEFAK", precursor_charge=2, rt_center=None)],
        schema=XIC_TARGET_TABLE), levels=[1])  # fmt: skip
    b1 = QueryBatch(plan=plan1, queries=np.arange(1), matches=Matches.empty(), scans=ledger,
                    scan_order=ledger.order(), settings=settings)  # fmt: skip
    d1 = b1.dense(1)
    assert d1.header_known is None
    with pytest.raises(ValueError, match="MS1"):
        d1.header_match()
