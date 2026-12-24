"""Isolation by the precursor's isotope envelope through a transmission
filter (ladder-evidence plan §1.2): a query is matched in every MS2 scan
whose window transmits an isotope of its precursor with a share of at least
epsilon, not only those holding its M0, and reducers get what was
transmitted (T_k and S)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pytest

import _xic_scan_major_oracle as oracle
from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.massspec.precursor_major import build_precursor_major
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import (
    TRANSMISSION_FILTERS,
    Isolation,
    IsolationEnvelope,
    Rectangle,
    isolation_envelopes,
    make_filter,
    transmission,
    transmitting_windows,
    window_pairs,
)
from constellation.massspec.sweep.precursor_major import LAYOUT_KEY
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.reduce import Matches, QueryBatch
from constellation.massspec.sweep.schedule import isolation_groups, pair_eligible

_TOL = {1: (20.0, "ppm"), 2: (0.35, "Da")}
_C13 = 1.0033548378  # the binned envelope's spacing, near enough for placing windows

#: (sequence, charge): a light and a heavy peptide.
_PEPTIDES = [("LVNELTEFAK", 2), ("SAMPLERSAMPLERSAMPLERSAMPLERK", 3)]


def _targets(peptides=_PEPTIDES, **extra) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None, **extra)
            for i, (s, z) in enumerate(peptides)]  # fmt: skip
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _plan(isolation: Isolation | None = None, peptides=_PEPTIDES) -> QueryPlan:
    return compile_queries(_targets(peptides), levels=[2], isolation=isolation)


def _envelope(plan: QueryPlan, q: int) -> tuple[np.ndarray, np.ndarray]:
    env = plan.isolation_envelope
    k = slice(env.offsets[q], env.offsets[q + 1])
    return env.mz[k], env.share[k]


# ── the envelope ─────────────────────────────────────────────────────


def test_each_query_has_its_envelope_to_one_minus_tail():
    plan = _plan()
    for q in range(plan.n_queries):
        mz, share = _envelope(plan, q)
        z = int(plan.precursor_charge[q])
        assert mz[0] == plan.precursor_mz[q]
        np.testing.assert_allclose(np.diff(mz), _C13 / z, rtol=2e-4)
        assert share.sum() >= 1 - plan.isolation.tail - 1e-7
        assert share[:-1].sum() < 1 - plan.isolation.tail  # no isotope more than needed
        assert plan.isolation_envelope.truncated[q] == pytest.approx(max(0.0, 1 - share.sum()), abs=1e-12)
        assert plan.isolation_envelope.modelled[q]
    # The heavy peptide's envelope is longer and peaks above M0.
    assert plan.isolation_envelope.counts()[1] > plan.isolation_envelope.counts()[0]
    assert np.argmax(_envelope(plan, 1)[1]) > 0


def test_a_bare_mz_has_m0_alone_and_no_mz_has_nothing():
    env = isolation_envelopes([], np.array([-1, -1, -1]), np.array([2, -1, 2]), np.array([500.0, 600.0, np.nan]),
                              Isolation())  # fmt: skip
    assert env.counts().tolist() == [1, 1, 0]
    assert env.mz.tolist() == [500.0, 600.0] and env.share.tolist() == [1.0, 1.0]
    assert not env.modelled.any()
    pt_q, pt_mz, none = env.points(1e-3)
    assert pt_q.tolist() == [0, 1] and none.tolist() == [2]


def test_an_envelope_wider_than_the_first_computed_is_widened():
    from constellation.massspec.sweep import isolation as iso

    long = ("ACDEFGHIKLMNPQRSTVWY" * 7 + "K", 4)
    plan = _plan(peptides=[long])
    narrow = iso.ENVELOPE_WIDTH
    assert plan.isolation_envelope.counts()[0] > narrow // 2
    mz, share = _envelope(plan, 0)
    assert share.sum() >= 1 - plan.isolation.tail - 1e-7


def test_the_envelope_is_the_same_whatever_the_chunk_and_on_disk(tmp_path):
    peptides = [("PEPTIDEK", 2), ("LVNELTEFAK", 2), ("SAMPLERK", 1), ("GK", 1), ("ELVISLIVESK", 3)] * 3
    whole = compile_queries(_targets(peptides), levels=[2], chunk_targets=None)
    chunked = compile_queries(_targets(peptides), levels=[2], chunk_targets=4)
    for name in ("offsets", "mz", "share", "truncated", "modelled"):
        np.testing.assert_array_equal(getattr(chunked.envelope, name), getattr(whole.envelope, name), err_msg=name)
    whole.write(tmp_path / "plan")
    back = QueryPlan.read(tmp_path / "plan")
    for name in ("offsets", "mz", "share", "truncated", "modelled"):
        np.testing.assert_array_equal(getattr(back.envelope, name), getattr(whole.envelope, name), err_msg=name)
    assert back.isolation == whole.isolation
    taken = whole.take(np.array([4, 1]))
    np.testing.assert_array_equal(taken.isolation_envelope.mz, np.r_[_envelope(whole, 4)[0], _envelope(whole, 1)[0]])


def test_the_filter_is_a_registered_stage():
    assert make_filter("rectangle") == Rectangle() and make_filter(Rectangle().identity()) == Rectangle()
    assert Isolation.from_description(Isolation(epsilon=0.01).describe()) == Isolation(epsilon=0.01)
    with pytest.raises(ValueError, match="unknown transmission filter"):
        make_filter("gaussian")
    with pytest.raises(ValueError, match="epsilon"):
        Isolation(epsilon=0.0)


def test_the_m0_gate_is_still_expressible(tmp_path):
    """``envelope="monoisotopic"`` is M0 alone with share 1 (the gate
    before 2026-12-24), kept through a description and a plan on disk."""
    mono = Isolation(envelope="monoisotopic")
    assert Isolation.from_description(mono.describe()) == mono
    with pytest.raises(ValueError, match="envelope"):
        Isolation(envelope="m0")
    plan = _plan(mono)
    env = plan.isolation_envelope
    assert env.counts().tolist() == [1, 1] and not env.modelled.any()
    np.testing.assert_array_equal(env.mz, plan.precursor_mz)
    np.testing.assert_array_equal(env.share, [1.0, 1.0])
    plan.write(tmp_path / "plan")
    assert QueryPlan.read(tmp_path / "plan").isolation == mono


# ── eligibility on a hand-made run ──────────────────────────────────


def _run(tmp_path: Path, plan: QueryPlan, windows: list[tuple[int, float, float]], *, name="run",
         empty: set[int] = frozenset()) -> Path:  # fmt: skip
    """An MS1 scan, then one MS2 scan per (query, lower, upper) in
    ``windows``, each holding the query's fragment m/z (none for a scan in
    ``empty``), 2 s apart."""
    scans = [dict(scan=1, level=1, rt=0.0, mz=np.array([400.0, 900.0]), intensity=np.array([1e4, 1e4]),
                  scan_window_lower=300.0, scan_window_upper=1500.0)]  # fmt: skip
    ch = plan.fragments
    for i, (q, lo, hi) in enumerate(windows):
        mz = np.sort(ch.mz[ch.offsets[q]:ch.offsets[q + 1]]) if i + 2 not in empty else np.empty(0)
        scans.append(dict(scan=i + 2, level=2, rt=2.0 * (i + 1), mz=mz, intensity=np.full(mz.size, 5e3),
                          isolation_lower=lo, isolation_upper=hi, precursor_scan=1.0,
                          precursor_mz=(lo + hi) / 2, activation_type="hcd",
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, name, scans))
    build_precursor_major(bundle)
    return bundle


class _Capture:
    """A reducer keeping each batch's transmission, eligible pairs and MS2
    dense view."""

    name = "capture"
    outputs = {}
    gated = False
    zero_fills = True

    def __init__(self):
        self.seen = []

    def reduce(self, batch):
        self.seen.append((batch.global_queries if hasattr(batch, "global_queries") else batch.plan.global_query(batch.queries),
                          batch.transmission(2), batch.dense(2)))  # fmt: skip
        return {}


def _transmitted(plan: QueryPlan, bundle: Path, **kw):
    cap = _Capture()
    sweep(bundle, plan, SweepSettings(tolerances=_TOL), reducers=[cap], **kw)
    out = {}
    for _, t, dense in cap.seen:
        for i, (q, r) in enumerate(zip(t.query.tolist(), t.row.tolist(), strict=True)):
            out[(q, r)] = (t.weight[t.offsets[i]:t.offsets[i + 1]], t.share[i])
    return out, cap


def test_a_scan_triggered_on_m_plus_2_is_eligible_with_what_it_transmitted(tmp_path):
    """A 2+ peptide's window centred on M+2, 1.3 Th wide: it holds M+1, M+2
    and M+3 and not M0, which the M0 gate never looked at."""
    plan = _plan()
    mz, share = _envelope(plan, 0)
    centre = mz[2]
    bundle = _run(tmp_path, plan, [(0, centre - 0.65, centre + 0.65)])
    got, cap = _transmitted(plan, bundle)
    (weight, s), = [v for (q, _), v in got.items() if q == 0]
    want = np.zeros(mz.size)
    want[1:4] = 1.0
    np.testing.assert_array_equal(weight, want)
    assert s == pytest.approx(share[1] + share[2] + share[3])
    # The M0 gate would not have looked: the window misses M0.
    assert not (centre - 0.65 <= mz[0] <= centre + 0.65)
    # ...and the sweep matched the scan's fragments.
    traces = sweep(bundle, plan, SweepSettings(tolerances=_TOL), reducers=[XicTraceReducer()]).table("xic_trace")
    assert traces.num_rows > 0 and set(traces.column("target_id").to_pylist()) == {0}


def test_a_window_holding_m0_alone_transmits_p0(tmp_path):
    plan = _plan()
    mz, share = _envelope(plan, 0)
    bundle = _run(tmp_path, plan, [(0, mz[0] - 0.1, mz[0] + 0.1)])
    got, _ = _transmitted(plan, bundle)
    (weight, s), = [v for (q, _), v in got.items() if q == 0]
    assert weight[0] == 1.0 and not weight[1:].any()
    assert s == share[0]


def test_epsilon_decides_whether_an_isotope_alone_makes_a_query_eligible(tmp_path):
    """A window holding only an isotope below epsilon is not looked at; one
    above it is."""
    plan = _plan()
    mz, share = _envelope(plan, 0)
    k = int(np.flatnonzero(share < 1e-2)[0])  # a small isotope of the light peptide
    lo, hi = mz[k] - 0.1, mz[k] + 0.1
    for epsilon, eligible in ((share[k] * 0.5, True), (share[k] * 2.0, False)):
        p = _plan(Isolation(epsilon=epsilon))
        bundle = _run(tmp_path, p, [(0, lo, hi)], name=f"eps-{eligible}")
        got, _ = _transmitted(p, bundle)
        assert ((0, 1) in got) is eligible
        if eligible:
            assert got[(0, 1)][1] == pytest.approx(share[k])


def test_a_heavy_peptide_eligible_only_through_m_plus_3(tmp_path):
    plan = _plan()
    mz, share = _envelope(plan, 1)
    bundle = _run(tmp_path, plan, [(1, mz[3] - 0.1, mz[3] + 0.1)])
    got, _ = _transmitted(plan, bundle)
    (weight, s), = [v for (q, _), v in got.items() if q == 1]
    assert np.flatnonzero(weight).tolist() == [3] and s == pytest.approx(share[3])
    assert share[3] > share[0]


# ── one rule: the oracle ────────────────────────────────────────────


def _oracle(plan: QueryPlan, ledger, level: int = 2) -> set[tuple[int, int]]:
    """Every (query, ledger row) pair by the definition, one at a time."""
    env, eps = plan.isolation_envelope, plan.isolation.epsilon
    counts = plan.channels_for_level(level).counts()
    out = set()
    for q in range(plan.n_queries):
        if counts[q] == 0:
            continue
        k = slice(env.offsets[q], env.offsets[q + 1])
        for r in range(ledger.n):
            if ledger.level[r] != level or not ledger.present[r] or np.isnan(ledger.rt[r]):
                continue
            if not plan.rt_lo[q] <= ledger.rt[r] <= plan.rt_hi[q]:
                continue
            lo, hi = ledger.lower[r], ledger.upper[r]
            if np.isnan(lo) or np.isnan(hi) or np.isnan(plan.precursor_mz[q]) or any(
                    lo <= m <= hi for m, w in zip(env.mz[k], env.share[k], strict=True) if w >= eps):
                out.add((q, r))
    return out


def _many(tmp_path: Path, name="many"):
    """Several peptides at charges 1–3, and windows of every kind against
    them: around one isotope, around several, between isotopes (none),
    wide (DIA-like, several queries), unbounded, and scans with no points."""
    peptides = [("LVNELTEFAK", 2), ("SAMPLERSAMPLERSAMPLERSAMPLERK", 3), ("PEPTIDEK", 1), ("GK", 1),
                ("ELVISLIVESK", 2), ("LVNELTEFAK", 3)]  # fmt: skip
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None) for i, (s, z) in enumerate(peptides)]
    rows.append(dict(target_id=99, modified_sequence="PEPTIDEK", precursor_charge=2, precursor_mz=None,
                     rt_center=None))  # fmt: skip
    plan = compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[2])
    windows = []
    for q in range(len(peptides)):
        mz, _ = _envelope(plan, q)
        z = int(plan.precursor_charge[q])
        windows += [(q, mz[1] - 0.05, mz[1] + 0.05), (q, mz[0] + 0.1 / z, mz[0] + 0.3 / z),
                    (q, mz[1] - 0.6, mz[3] + 0.1), (q, mz[0] - 10.0, mz[0] + 10.0)]  # fmt: skip
    windows.append((0, np.nan, np.nan))
    bundle = _run(tmp_path, plan, windows, name=name, empty={5, 9})
    return plan, bundle


def test_one_rule_decides_eligibility_everywhere(tmp_path):
    """The oracle agrees exactly with what counting, replay, the dense axis
    and the map each use (zero-hit scans and several isotopes in one window
    included), and the M0 gate is a strict part of it."""
    plan, bundle = _many(tmp_path)
    settings = SweepSettings(tolerances=_TOL)
    ledger = sweep(bundle, plan, settings).scans
    want = _oracle(plan, ledger)
    every = np.arange(plan.n_queries, dtype=np.int64)
    batch = QueryBatch(plan=plan, queries=every, matches=Matches.empty(), scans=ledger,
                       scan_order=ledger.order(), settings=settings)  # fmt: skip
    q, r = batch.eligible(2)
    assert set(zip(q.tolist(), r.tolist(), strict=True)) == want  # replay
    counts = batch.eligible_counts(2)
    assert counts.tolist() == [sum(1 for qq, _ in want if qq == x) for x in every.tolist()]  # counting
    dense = batch.dense(2)
    got_dense = {(int(dense.queries[i]), int(row)) for i, rows in enumerate(dense.row.numpy())
                 for row in rows if row >= 0}  # fmt: skip
    assert got_dense == want  # the dense axis
    # The map: window groups, each pair then held to its scan's time.
    rows = np.flatnonzero(ledger.level == 2)
    groups = isolation_groups(every, ledger.lower[rows], ledger.upper[rows], rows, gate=True,
                              points=plan.isolation_points, isolation=plan.isolation)  # fmt: skip
    mapped = set()
    for g in groups:
        for row in g.rows:
            ok = pair_eligible(g.queries, np.full(g.queries.size, ledger.rt[row]), np.full(g.queries.size, ledger.scan[row]),
                               plan.rt_lo, plan.rt_hi, plan.assigned_scan)  # fmt: skip
            mapped |= {(int(qq), int(row)) for qq in g.queries[ok]
                       if plan.fragments.counts()[qq] > 0 and ledger.present[row]}  # fmt: skip
    assert mapped == want
    # Zero-hit scans and several isotopes in one window are in it, and the
    # M0 gate's pairs are a strict subset.
    empty_rows = set(ledger.scan_rows(np.array([5, 9])).tolist())
    assert {row for _, row in want} >= empty_rows
    m0 = Isolation()
    m0_pairs = set()
    pts = IsolationEnvelope.monoisotopic(plan.precursor_mz).points(m0.epsilon)
    w, wq = window_pairs(ledger.lower[rows], ledger.upper[rows], pts, every, m0)
    for wi, qq in zip(w.tolist(), wq.tolist(), strict=True):
        if (int(qq), int(rows[wi])) in want:
            m0_pairs.add((int(qq), int(rows[wi])))
    assert m0_pairs < want


def _by_target(table: pa.Table) -> pa.Table:
    t = table.take(pa.array(np.argsort(table.column("target_id").to_numpy(), kind="stable")))
    return t.replace_schema_metadata({k: v for k, v in (t.schema.metadata or {}).items() if k != LAYOUT_KEY})


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
@pytest.mark.parametrize("workers", [1, 2])
def test_layouts_and_workers_give_the_same_rows(tmp_path, layout, workers):
    plan, bundle = _many(tmp_path, name=f"many-{layout}-{workers}")
    settings = SweepSettings(tolerances=_TOL)
    want = sweep(bundle, plan, settings, reducers=[XicTraceReducer()]).table("xic_trace")
    kw = dict(workers=workers, work_dir=tmp_path / "w") if workers > 1 else {}
    got = sweep(bundle, plan, settings, reducers=[XicTraceReducer()], layout=layout, **kw).table("xic_trace")
    if layout == "precursor_major":  # rows per query, ordered by query
        got, want = _by_target(got), _by_target(want)
    oracle.assert_traces_identical(got, want)
    assert want.num_rows > 0


def test_the_dense_view_carries_the_transmission(tmp_path):
    plan, bundle = _many(tmp_path)
    settings = SweepSettings(tolerances=_TOL)
    ledger = sweep(bundle, plan, settings).scans
    every = np.arange(plan.n_queries, dtype=np.int64)
    batch = QueryBatch(plan=plan, queries=every, matches=Matches.empty(), scans=ledger,
                       scan_order=ledger.order(), settings=settings)  # fmt: skip
    dense = batch.dense(2)
    long = batch.transmission(2)
    by_pair = {(int(q), int(r)): (long.weight[long.offsets[i]:long.offsets[i + 1]], long.share[i])
               for i, (q, r) in enumerate(zip(long.query, long.row, strict=True))}  # fmt: skip
    rows = dense.row.numpy()
    for qi, si in zip(*np.nonzero(rows >= 0), strict=True):
        weight, share = by_pair[(int(dense.queries[qi]), int(rows[qi, si]))]
        np.testing.assert_array_equal(dense.transmission[qi, si, :weight.size].numpy(), weight.astype(np.float32))
        assert not dense.transmission[qi, si, weight.size:].any()
        assert dense.transmitted_share[qi, si].item() == share
        env_share = dense.envelope_share[qi].numpy()
        assert share == pytest.approx(float(np.nansum(env_share[:weight.size] * weight)))
    assert np.isnan(dense.transmitted_share.numpy()[rows < 0]).all()
    # A window without bounds transmits all of it. (A query with no precursor
    # m/z, S = 1, cannot come from compile_queries at MS2: it computes one.)
    free = int(ledger.scan_rows(np.array([ledger.scan[ledger.level == 2].max()]))[0])
    assert by_pair[(0, free)][1] == pytest.approx(1.0 - plan.isolation_envelope.truncated[0], abs=1e-12)
    # MS1 has none.
    assert compile_queries(_targets(), levels=[1, 2]).n_queries == 2


# ── Codex's review of 2026-12-24 ─────────────────────────────────────


def _same_envelope(a: IsolationEnvelope, b: IsolationEnvelope) -> None:
    for name in ("offsets", "mz", "share", "truncated", "modelled"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def test_every_way_of_reading_a_plan_again_keeps_its_isolation(tmp_path):
    """A1: the two tables alone, the plan on disk and a chunked compile each
    give the compile's envelope, so the same eligible pairs and transmitted
    shares (an M+1-only window included). The two tables used to fall back
    to M0 alone. (A plan on disk whose envelope file is gone raises
    FileNotFoundError, since it records that one was stored: tested below.)"""
    plan, bundle = _many(tmp_path)
    want, _ = _transmitted(plan, bundle)
    m1_only = {(q, r) for (q, r), (weight, _) in want.items() if weight.size > 1 and weight[0] == 0 and weight[1] == 1}
    assert m1_only, "the run has windows holding M+1 and not M0"
    plan.write(tmp_path / "plan")
    on_disk = QueryPlan.read(tmp_path / "plan")
    two_tables = QueryPlan.from_tables(*plan.to_tables())
    full = pa.Table.from_pylist(plan.targets.to_pylist(), schema=XIC_TARGET_TABLE)
    chunked = compile_queries(full, levels=[2], chunk_targets=2)
    for other in (on_disk, two_tables, chunked):
        assert other.isolation == plan.isolation
        _same_envelope(other.isolation_envelope, plan.isolation_envelope)
        got, _ = _transmitted(other, bundle)
        assert got.keys() == want.keys()
        for key, (weight, share) in want.items():
            np.testing.assert_array_equal(got[key][0], weight)
            assert got[key][1] == share


def test_a_written_plan_missing_the_envelope_it_stored_is_refused(tmp_path):
    """A plan that records a stored envelope and has lost its file fails
    rather than read as another isolation (Codex's re-review, R2)."""
    plan, _ = _many(tmp_path)
    plan.write(tmp_path / "plan")
    (tmp_path / "plan" / "isolation.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        QueryPlan.read(tmp_path / "plan")


def test_a_plan_from_before_isolation_was_recorded_is_read_with_the_m0_gate():
    """A plan whose tables say nothing of isolation was compiled under the
    M0 gate, and is read with it rather than with the isotopes it never
    had."""
    queries, channels = _plan().to_tables()
    meta = {k: v for k, v in channels.schema.metadata.items() if not k.startswith(b"x.massspec.sweep.isolation")}
    old = QueryPlan.from_tables(queries, channels.replace_schema_metadata(meta))
    assert old.isolation == Isolation(envelope="monoisotopic")
    assert old.isolation_envelope.counts().tolist() == [1, 1]


def test_a_plan_written_over_another_keeps_none_of_its_envelope(tmp_path):
    """B1: an MS1 plan written where an MS2 plan was reads back without the
    MS2 plan's envelope, and an envelope that is not a plan's is refused."""
    where = tmp_path / "plan"
    ms2 = _plan()
    ms2.write(where)
    assert (where / "isolation.parquet").exists()
    ms1 = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1])
    ms1.write(where)
    assert not (where / "isolation.parquet").exists()
    back = QueryPlan.read(where)
    assert back.n_queries == 1 and back.envelope is None
    # Another plan's envelope of the same size: refused, not inherited.
    other = _plan(peptides=[("ELVISLIVESK", 2), ("GK", 1)])
    with pytest.raises(ValueError, match="does not belong"):
        QueryPlan.from_tables(*ms2.to_tables(), ms2.targets, envelope=other.envelope.table())
    bigger = _plan(peptides=[("ELVISLIVESK", 2), ("GK", 1), ("PEPTIDEK", 2)])
    with pytest.raises(ValueError, match="for a plan of 2"):
        QueryPlan.from_tables(*ms2.to_tables(), ms2.targets, envelope=bigger.envelope.table())


def test_no_isotope_left_out_of_an_envelope_could_have_been_eligible():
    """B2: the tail must be below epsilon, so whatever an envelope leaves
    out is below the eligibility threshold. Tail 0.4 had stopped
    LVNELTEFAK's envelope at M+1 and dropped an M+2 of 12 %."""
    for tail in (0.4, 1e-3):
        with pytest.raises(ValueError, match="below epsilon"):
            Isolation(epsilon=1e-3, tail=tail)
    plan = _plan(Isolation(epsilon=0.2, tail=0.1))
    mz, share = _envelope(plan, 0)
    assert (plan.isolation_envelope.truncated <= 0.1 + 1e-12).all()
    assert share[2] > 0.1  # M+2 is in the envelope at tail 0.1


def test_a_query_s_envelope_does_not_depend_on_what_it_is_compiled_beside():
    """B3: LVNELTEFAK compiled beside a 100-residue peptide and alone has
    the same envelope to the bit, so an epsilon set at its M+1 share makes
    it eligible either way (the shares differed by 2e-15)."""
    peptides = [("LVNELTEFAK", 2), ("W" * 100, 3), ("PEPTIDEK", 2), ("W" * 100 + "K", 4)]
    together = compile_queries(_targets(peptides), levels=[2], chunk_targets=None)
    alone = compile_queries(_targets(peptides), levels=[2], chunk_targets=1)
    _same_envelope(alone.envelope, together.envelope)
    epsilon = float(_envelope(together, 0)[1][1])
    at = Isolation(epsilon=epsilon)
    a = compile_queries(_targets(peptides), levels=[2], chunk_targets=None, isolation=at)
    b = compile_queries(_targets(peptides), levels=[2], chunk_targets=1, isolation=at)
    for x, y in zip(a.isolation_points, b.isolation_points, strict=True):
        np.testing.assert_array_equal(x, y)


def test_the_windows_a_read_needs_are_found_without_building_the_pairs():
    """A2: ``transmitting_windows`` is the set of windows of
    ``window_pairs``, and holds 10,000 queries without a precursor m/z on
    100,000 DDA windows (10⁹ pairs) in a few megabytes."""
    import tracemalloc

    plan = _plan(peptides=_PEPTIDES + [("PEPTIDEK", 2), ("GK", 1)])
    rng = np.random.default_rng(7)
    lower = np.sort(rng.uniform(300.0, 1200.0, 400))
    upper = lower + rng.choice([0.4, 1.3, 8.0], lower.size)
    lower[::37] = np.nan
    points = plan.isolation_points
    for queries in (np.arange(plan.n_queries), np.array([0, 2]), np.array([3]), np.array([], np.int64)):
        want = np.unique(window_pairs(lower, upper, points, queries, plan.isolation)[0])
        np.testing.assert_array_equal(transmitting_windows(lower, upper, points, queries, plan.isolation), want)
    no_mz = IsolationEnvelope.monoisotopic(np.full(10_000, np.nan)).points(1e-3)
    dda_lo = 400.0 + 0.01 * np.arange(100_000)
    tracemalloc.start()
    try:
        held = transmitting_windows(dda_lo, dda_lo + 0.005, no_mz, np.arange(10_000), Isolation())
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert held.size == 100_000
    assert peak < 32 << 20, f"{peak / 2**20:.0f} MB"


@dataclass(frozen=True)
class _Notch:
    """A filter whose support is the window but which passes nothing in its
    lower half: positive on part of its support only."""

    name: ClassVar[str] = "notch"
    positive_on_support: ClassVar[bool] = False

    def identity(self):
        return {"name": self.name}

    def support(self, lower, upper):
        return np.asarray(lower, np.float64), np.asarray(upper, np.float64)

    def weight(self, lower, upper, mz):
        return ((mz > (lower + upper) / 2) & (mz <= upper)).astype(np.float64)


def test_eligibility_is_the_filter_s_weight_not_its_support(monkeypatch):
    """C1: a window whose filter passes nothing where a query's isotopes
    are does not make it eligible, so no eligible scan transmits nothing."""
    monkeypatch.setitem(TRANSMISSION_FILTERS, "notch", _Notch)
    iso = Isolation(transmission=make_filter("notch"))
    plan = _plan(iso)
    mz, _ = _envelope(plan, 0)
    # A window whose lower half holds every isotope of query 0 above epsilon:
    # in the support, passing nothing.
    lower = np.array([mz[0] - 0.01, mz[0] - 6.0])
    upper = np.array([mz[0] + 8.0, mz[0] + 6.0])
    every = np.arange(plan.n_queries)
    pair_w, pair_q = window_pairs(lower, upper, plan.isolation_points, every, iso)
    assert (0, 0) not in set(zip(pair_w.tolist(), pair_q.tolist(), strict=True))
    np.testing.assert_array_equal(transmitting_windows(lower, upper, plan.isolation_points, every, iso),
                                  np.unique(pair_w))  # fmt: skip
    _, _, share = transmission(plan.isolation_envelope, iso, pair_q, lower[pair_w], upper[pair_w])
    assert (share > 0).all()


def test_a_segment_is_sized_by_every_one_of_its_envelopes(tmp_path):
    """B4: two precursors between the same window bounds, one of them near
    the upper bound with its M+1 in the next window: the segment's points
    are both windows', not its first query's window alone."""
    from constellation.massspec.sweep.precursor_major import _segment_points

    rows = [dict(target_id=0, modified_sequence="LVNELTEFAK", precursor_charge=2, precursor_mz=501.0, rt_center=None),
            dict(target_id=1, modified_sequence="LVNELTEFAK", precursor_charge=2, precursor_mz=507.9, rt_center=None)]
    plan = compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[2])
    assert _envelope(plan, 1)[0][1] > 508.0  # query 1's M+1 is in the next window
    bundle = _run(tmp_path, plan, [(0, 500.0, 508.0), (0, 500.0, 508.0), (1, 508.0, 516.0)])
    ledger = sweep(bundle, plan, SweepSettings(tolerances=_TOL)).scans
    ms2 = ledger.level == 2
    upper = ledger.upper[ms2]
    every = float(ledger.n_points[ms2].sum())
    first_window = float(ledger.n_points[ms2][upper == 508.0].sum())
    assert 0 < first_window < every
    order = plan.precursor_order
    segment, points = _segment_points(plan, ledger, order, plan.n_queries)
    assert segment[0] == segment[1]
    assert points.tolist() == [every, every]
