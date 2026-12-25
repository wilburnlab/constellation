"""The fragment isotope envelope given what was isolated (ladder-evidence
plan §1.3): ``massspec.peptide.fragment_envelope``, the fragment isotope
channels of ``ChannelSettings.fragment_isotopes`` and the sweep's
``QueryBatch.fragment_envelope``."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.core.chem.elements import ELEMENT_SYMBOLS, ELEMENTS, ISOTOPE_MASS_DIFF
from constellation.core.chem.isotopes import isotope_distributions
from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import natural_abundance_compositions
from constellation.massspec.peptide.channels import (
    ChannelSettings,
    Uniform,
    fragment_channels,
)
from constellation.massspec.peptide.fragment_envelope import (
    COMPOSITION_UNKNOWN,
    ION_TYPE,
    MODELLED,
    NEUTRAL_LOSS,
    NO_ENVELOPE,
    fragment_compositions,
    fragment_envelopes,
    joint_shares,
)
from constellation.massspec.peptide.ions import IonType, fragment_ladder_arrays_batch
from constellation.massspec.peptide.mz import PROTON_MASS
from constellation.massspec.precursor_major import build_precursor_major
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.evidence import EvidenceGate
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.reduce import Matches, QueryBatch

B, Y = int(IonType.B), int(IonType.Y)


def _pf(text: str):
    return parse_proforma(text)


def _all_ions(peptides):
    """Every b and y bond of every peptide: (peptide, ion type, position)."""
    rows = [(i, t, p) for i, pf in enumerate(peptides) for p in range(len(pf.sequence) - 1) for t in (B, Y)]
    return tuple(np.array(c, np.int64) for c in zip(*rows, strict=True))


# ── compositions ─────────────────────────────────────────────────────

_MODIFIED = ["LVNELTEFAK", "[Acetyl]-PEPC[Carbamidomethyl]TIDEK", "PEPTIDEK[Label:13C(6)15N(2)]",
             "<13C><15N>PEPTIDEK", "<13C>SAMPLEC[Carbamidomethyl]K", "[TMT6plex]-PEPTIDEK[TMT6plex]", "EM[Oxidation]PTYR",
             "PEPTIDE-[Amidated]"]  # fmt: skip


def test_fragment_and_complement_sum_to_the_precursor():
    """F + C is the precursor's natural composition for every ion, labelled
    and modified ones included."""
    peptides = [_pf(s) for s in _MODIFIED]
    pep, it, pos = _all_ions(peptides)
    c = fragment_compositions(peptides, pep, it, pos)
    assert (c.reason == MODELLED).all()
    full = natural_abundance_compositions(peptides).numpy().astype(np.int64)
    np.testing.assert_array_equal(c.precursor, full[pep])
    assert (c.fragment >= 0).all() and (c.complement >= 0).all()
    # b at bond p and y at bond p are each other's complement.
    b, y = it == B, it == Y
    np.testing.assert_array_equal(c.fragment[b], c.complement[y])


def test_a_fragment_s_composition_has_the_ladder_s_mass():
    """For unlabelled peptides, F's monoisotopic mass is the ladder's
    neutral fragment mass: b holds residues 0..position, y the rest, the
    N-terminal modification on b and the C-terminal one on y."""
    peptides = [_pf(s) for s in ("LVNELTEFAK", "[Acetyl]-PEPC[Carbamidomethyl]TIDEK", "EM[Oxidation]PTYR",
                                 "PEPTIDE-[Amidated]", "<[Carbamidomethyl]@C>ACDCK")]  # fmt: skip
    ladder = fragment_ladder_arrays_batch(peptides, ion_types=(IonType.B, IonType.Y), max_fragment_charge=1)
    pep = np.repeat(np.arange(len(peptides)), np.diff(ladder.offsets))
    c = fragment_compositions(peptides, pep, ladder.ion_type, ladder.position)
    mono = np.array([ELEMENTS[s].monoisotopic_mass for s in ELEMENT_SYMBOLS])
    np.testing.assert_allclose(c.fragment @ mono, ladder.mz - PROTON_MASS, rtol=0, atol=1e-8)


def test_fixed_modifications_are_placed_as_explicit_ones():
    fixed = _pf("<[Carbamidomethyl]@C>PEPCTIDECK")
    explicit = _pf("PEPC[Carbamidomethyl]TIDEC[Carbamidomethyl]K")
    pep, it, pos = _all_ions([fixed])
    a = fragment_compositions([fixed], pep, it, pos)
    b = fragment_compositions([explicit], pep, it, pos)
    np.testing.assert_array_equal(a.fragment, b.fragment)
    np.testing.assert_array_equal(a.complement, b.complement)


def test_batched_compositions_equal_one_at_a_time():
    peptides = [_pf(s) for s in _MODIFIED]
    pep, it, pos = _all_ions(peptides)
    batch = fragment_compositions(peptides, pep, it, pos)
    for j in range(pep.size):
        one = fragment_compositions([peptides[pep[j]]], np.array([0]), it[j:j + 1], pos[j:j + 1])
        np.testing.assert_array_equal(one.fragment[0], batch.fragment[j])
        np.testing.assert_array_equal(one.complement[0], batch.complement[j])


def test_what_is_not_modelled_says_why():
    peptides = [_pf("PEPTIDEK"), _pf("PEP[+79.966]TIDEK")]
    c = fragment_compositions(peptides, np.array([0, 0, 0, 1, -1]), np.array([B, int(IonType.A), Y, B, B]),
                              np.array([2, 2, 2, 2, 2]), np.array([1, 0, 0, 0, 0]))  # fmt: skip
    assert c.reason.tolist() == [NEUTRAL_LOSS, ION_TYPE, MODELLED, COMPOSITION_UNKNOWN, 1]
    assert not c.fragment[[0, 1, 3, 4]].any()


@pytest.mark.parametrize("label", ["<D>", "<2H>", "<18O>", "<T>"])
def test_a_global_label_on_h_or_o_is_refused_with_the_reason(label):
    with pytest.raises(ValueError, match="H or O.*water"):
        fragment_compositions([_pf(f"{label}PEPTIDEK")], np.array([0]), np.array([B]), np.array([2]))


def test_a_bond_out_of_range_is_refused():
    with pytest.raises(ValueError, match="out of range"):
        fragment_compositions([_pf("PEPTIDEK")], np.array([0]), np.array([B]), np.array([7]))


# ── the joint shares ─────────────────────────────────────────────────


def _envelopes(peptides, width):
    pep, it, pos = _all_ions(peptides)
    c = fragment_compositions(peptides, pep, it, pos)
    full = natural_abundance_compositions(peptides).numpy().astype(np.int64)
    return pep, c, fragment_envelopes(c, np.full(pep.size, width)), isotope_distributions(full, width)


_PEPTIDES = [_pf(s) for s in ("LVNELTEFAK", "SAMPLERSAMPLERSAMPLERSAMPLERK", "<13C>SAMPLEC[Carbamidomethyl]K")]


@pytest.mark.parametrize("pattern", ["m0", "m1", "partial", "whole"])
def test_the_joint_shares_sum_to_the_transmitted_share(pattern):
    k = 12
    pep, _, e, p = _envelopes(_PEPTIDES, k)
    t = {"m0": np.eye(k)[0], "m1": np.eye(k)[1], "partial": np.r_[0.0, 0.25, 1.0, 1.0, 0.5, np.zeros(k - 5)],
         "whole": np.ones(k)}[pattern]  # fmt: skip
    tt = np.broadcast_to(t, (pep.size, k))
    j = joint_shares(e.fragment, e.complement, tt)
    np.testing.assert_allclose(j.sum(axis=1), (p[pep] * t).sum(axis=1), rtol=1e-12, atol=1e-15)


def test_m0_alone_gives_a_purely_monoisotopic_fragment():
    k = 12
    pep, _, e, p = _envelopes(_PEPTIDES, k)
    t = np.broadcast_to(np.eye(k)[0], (pep.size, k))
    j = joint_shares(e.fragment, e.complement, t)
    np.testing.assert_array_equal(j[:, 0], e.fragment[:, 0] * e.complement[:, 0])
    assert not j[:, 1:].any()
    np.testing.assert_allclose(j[:, 0], p[pep, 0], rtol=1e-12)
    np.testing.assert_allclose(j / p[pep, :1], np.broadcast_to(np.eye(k)[0], j.shape), rtol=1e-12, atol=0)


def test_the_whole_envelope_gives_each_fragment_its_own():
    k = 40  # past every envelope's 1 - 1e-12
    pep, _, e, _ = _envelopes(_PEPTIDES, k)
    j = joint_shares(e.fragment, e.complement, np.ones((pep.size, k)))
    np.testing.assert_allclose(j, e.fragment, rtol=0, atol=1e-13)


def _atom_polynomial(symbol: str) -> list[float]:
    """An atom's isotope shares by extra neutrons. The abundances are
    rounded to float32, as ``core.chem.isotopes`` holds them, so that the
    comparison is of the method, not of that rounding (7e-8 relative)."""
    natural = [i for i in ELEMENTS[symbol].isotopes if i.abundance > 0]
    base = min(i.mass_number for i in natural)
    poly = [0.0] * (max(i.mass_number for i in natural) - base + 1)
    for i in natural:
        poly[i.mass_number - base] += float(np.float32(i.abundance))
    total = sum(poly)
    return [v / total for v in poly]


def _brute_force(fragment: np.ndarray, complement: np.ndarray, t: np.ndarray) -> np.ndarray:
    """J by enumerating isotopologues atom by atom: every atom of the
    fragment and of the complement takes each of its isotopes in turn, the
    probability of each (extra neutrons in F, extra neutrons in C) kept,
    and T applied to their total."""
    dist = {(0, 0): 1.0}
    for side, counts in ((0, fragment), (1, complement)):
        for e in np.flatnonzero(counts).tolist():
            poly = _atom_polynomial(ELEMENT_SYMBOLS[e])
            for _ in range(int(counts[e])):
                new: dict[tuple[int, int], float] = defaultdict(float)
                for (a, b), w in dist.items():
                    for d, v in enumerate(poly):
                        if v:
                            new[(a + d, b) if side == 0 else (a, b + d)] += w * v
                dist = new
    k = t.size
    j = np.zeros(k)
    for (a, b), w in dist.items():
        if a + b < k:
            j[a] += t[a + b] * w
    return j


@pytest.mark.parametrize("sequence", ["GA", "GAS", "CMK", "GC[Carbamidomethyl]M"])
def test_the_joint_shares_equal_a_brute_force_enumeration(sequence):
    peptides = [_pf(sequence)]
    k = 6
    pep, c, e, _ = _envelopes(peptides, k)
    rng = np.random.default_rng(len(sequence))
    for row in range(pep.size):
        t = rng.uniform(size=k)
        got = joint_shares(e.fragment[row:row + 1], e.complement[row:row + 1], t[None, :])[0]
        np.testing.assert_allclose(got, _brute_force(c.fragment[row], c.complement[row], t), rtol=1e-10, atol=1e-15)


def test_one_isotope_is_the_whole_vector_s_value_bit_for_bit():
    k = 12
    pep, _, e, _ = _envelopes(_PEPTIDES, k)
    rng = np.random.default_rng(3)
    t = rng.uniform(size=(pep.size, k))
    whole = joint_shares(e.fragment, e.complement, t)
    for i in range(k + 2):
        got = joint_shares(e.fragment, e.complement, t, isotope=np.full(pep.size, i))
        np.testing.assert_array_equal(got, whole[:, i] if i < k else np.zeros(pep.size))


def test_batched_envelopes_equal_one_at_a_time_whatever_the_widths():
    """A row's values are its own, whatever it is computed beside: widths
    of 5, 12 and 60 (past the first computing width) in one call."""
    peptides = [_pf(s) for s in _MODIFIED]
    pep, it, pos = _all_ions(peptides)
    c = fragment_compositions(peptides, pep, it, pos)
    width = np.resize([5, 12, 60], pep.size)
    batch = fragment_envelopes(c, width)
    for j in range(pep.size):
        one = fragment_envelopes(type(c)(c.fragment[j:j + 1], c.complement[j:j + 1], c.reason[j:j + 1]), width[j:j + 1])
        w = int(width[j])
        np.testing.assert_array_equal(one.fragment[0], batch.fragment[j, :w])
        np.testing.assert_array_equal(one.complement[0], batch.complement[j, :w])
        assert not batch.fragment[j, w:].any()
        assert one.extent[0] == batch.extent[j] and one.truncated[0] == batch.truncated[j]


def test_the_fragment_s_own_tail_is_reported_not_folded_in():
    k = 40
    _, _, e, _ = _envelopes(_PEPTIDES, k)
    assert (e.extent >= 1).all() and (e.extent <= k).all()
    kept = np.array([e.fragment[i, :x].sum() for i, x in enumerate(e.extent)])
    assert (kept >= 1.0 - 1e-6 - 1e-12).all()
    np.testing.assert_allclose(e.truncated, 1.0 - kept, atol=1e-15)
    assert (e.truncated <= 1e-6).all()
    # Below the extent, the last isotope kept is needed to reach 1 - tail.
    short = np.array([e.fragment[i, :x - 1].sum() for i, x in enumerate(e.extent)])
    assert (short < 1.0 - 1e-6).all()


def test_an_ion_without_a_model_is_nan_and_no_width_is_no_envelope():
    peptides = [_pf("PEPTIDEK")]
    c = fragment_compositions(peptides, np.array([0, 0, 0]), np.array([B, int(IonType.A), Y]), np.array([1, 1, 1]))
    e = fragment_envelopes(c, np.array([6, 6, 0]))
    assert e.reason.tolist() == [MODELLED, ION_TYPE, NO_ENVELOPE]
    j = joint_shares(e.fragment, e.complement, np.ones((3, e.fragment.shape[1])), isotope=np.array([0, 0, 0]))
    assert np.isfinite(j[0]) and np.isnan(j[1:]).all()


# ── fragment isotope channels ────────────────────────────────────────


def _channels(settings, abundance=None):
    peptides = [_pf("LVNELTEFAK"), _pf("[Acetyl]-SAMPLEC[Carbamidomethyl]K")]
    kw = {} if abundance is None else {"abundance": abundance}
    return fragment_channels(peptides, np.array([0, 1, -1]), np.array([2, 3, 2]), settings,
                             precursor_mz=np.array([580.0, 450.0, 500.0]), **kw)  # fmt: skip


def test_one_fragment_isotope_is_today_s_channels():
    base = ChannelSettings(min_fragment_mz=200.0)
    one = ChannelSettings(min_fragment_mz=200.0, fragment_isotopes=1)
    a, b = _channels(base, Uniform()), _channels(one, Uniform())
    for name in ("offsets", "mz", "isotope", "ion_type", "position", "fragment_charge", "loss", "abundance",
                 "evidence_key"):  # fmt: skip
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not a.isotope.any()
    # Nothing of it in the settings' JSON or repr, so plans and keys keep their bytes.
    assert "fragment_isotopes" not in one.to_dict() and "fragment_isotopes" not in repr(one)
    assert set(one.to_dict()) == {"n_isotopes", "isotope_offsets", "top_isotopes", "charge_range",
                                  "fallback_charge_range", "ion_types", "max_fragment_charge",
                                  "fragment_charge_below_precursor", "neutral_losses", "top_fragments",
                                  "min_fragment_mz", "precursor_exclusion_th"}  # fmt: skip
    three = ChannelSettings(fragment_isotopes=3)
    assert three.to_dict()["fragment_isotopes"] == 3 and ChannelSettings.from_dict(three.to_dict()) == three
    assert "fragment_isotopes=3" in repr(three)
    for bad in (0, 128, 1.5, True):
        with pytest.raises(ValueError, match="fragment_isotopes"):
            ChannelSettings(fragment_isotopes=bad)


def test_fragment_isotope_channels_follow_their_ion():
    mono = _channels(ChannelSettings(min_fragment_mz=200.0), Uniform())
    three = _channels(ChannelSettings(min_fragment_mz=200.0, fragment_isotopes=3), Uniform())
    np.testing.assert_array_equal(three.offsets, mono.offsets * 3)
    src = np.repeat(np.arange(mono.n), 3)
    iso = np.tile(np.arange(3), mono.n)
    np.testing.assert_array_equal(three.isotope, iso)
    for name in ("ion_type", "position", "fragment_charge", "loss", "evidence_key", "precursor_charge"):
        np.testing.assert_array_equal(getattr(three, name), getattr(mono, name)[src])
    np.testing.assert_array_equal(three.mz[iso == 0], mono.mz)
    np.testing.assert_allclose(three.mz, mono.mz[src] + iso * ISOTOPE_MASS_DIFF / mono.fragment_charge[src], rtol=0,
                               atol=1e-12)  # fmt: skip
    np.testing.assert_array_equal(three.abundance[iso == 0], mono.abundance)
    assert np.isnan(three.abundance[iso > 0]).all()


def test_the_selection_is_decided_on_the_monoisotopic_ion():
    """An ion whose M0 is below the minimum m/z has no channel, though its
    M+1 is above; one whose M0 is kept keeps every isotope."""
    mono_all = _channels(ChannelSettings())
    cut = float(np.sort(mono_all.mz[mono_all.fragment_charge == 1])[3]) + 0.5  # between an M0 and its M+1
    mono = _channels(ChannelSettings(min_fragment_mz=cut))
    three = _channels(ChannelSettings(min_fragment_mz=cut, fragment_isotopes=3))
    assert three.n == 3 * mono.n
    assert (three.mz[three.isotope == 0] >= cut).all()
    below = mono_all.mz < cut
    assert (mono_all.mz[below] + ISOTOPE_MASS_DIFF / mono_all.fragment_charge[below] > cut).any()


def test_a_plan_with_fragment_isotopes_is_written_and_read_whole(tmp_path):
    t = _targets([("LVNELTEFAK", 2)])
    plan = compile_queries(t, levels=[2], channels=ChannelSettings(fragment_isotopes=3))
    plan.write(tmp_path / "plan")
    back = QueryPlan.read(tmp_path / "plan")
    assert back.settings.fragment_isotopes == 3
    for name in ("offsets", "mz", "isotope", "evidence_key", "abundance"):
        np.testing.assert_array_equal(getattr(back.fragments, name), getattr(plan.fragments, name))
    _, channels = plan.to_tables()
    assert channels.column("isotope").null_count == 0
    # Without fragment isotopes the column stays null for fragments, as before.
    _, channels = compile_queries(t, levels=[2]).to_tables()
    assert channels.column("isotope").null_count == channels.num_rows


def test_the_kl_scorer_refuses_fragment_isotopes(tmp_path):
    from constellation.massspec.search.score import score_acquisition

    with pytest.raises(ValueError, match="monoisotopic fragment channels only"):
        score_acquisition(tmp_path / "none", _targets([("LVNELTEFAK", 2)]), fragment_abundance=Uniform(),
                          channels=ChannelSettings(fragment_isotopes=2))  # fmt: skip


# ── the sweep ────────────────────────────────────────────────────────

_TOL = {1: (20.0, "ppm"), 2: (0.02, "Da")}
_LAYOUTS = [("scan_major", 1), ("scan_major", 2), ("spill", 1), ("precursor_major", 1), ("precursor_major", 2)]
_SWEEP_PEPTIDES = [("LVNELTEFAK", 2), ("SAMPLERSAMPLERSAMPLERSAMPLERK", 3), ("[Acetyl]-PEPC[Carbamidomethyl]TIDEK", 2),
                   ("ELVISLIVESK", 2)]  # fmt: skip


def _targets(peptides, **extra) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None, **extra)
            for i, (s, z) in enumerate(peptides)]  # fmt: skip
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _sweep_plan(n=3, peptides=_SWEEP_PEPTIDES, **kw) -> QueryPlan:
    return compile_queries(_targets(peptides), levels=[2], channels=ChannelSettings(fragment_isotopes=n), **kw)


def _bundle(tmp_path: Path, plan: QueryPlan, name="run") -> Path:
    """An MS1 scan, then per query MS2 scans whose windows transmit M0
    alone, M+1 alone, M+1 to M+3 and the whole envelope (and one without
    bounds), each holding the query's fragment channels' m/z (all isotopes
    of a plan with fragment isotopes), its last scan empty."""
    scans = [dict(scan=1, level=1, rt=0.0, mz=np.array([400.0, 900.0]), intensity=np.array([1e4, 1e4]),
                  scan_window_lower=300.0, scan_window_upper=1500.0)]  # fmt: skip
    env, ch = plan.isolation_envelope, plan.fragments
    windows = []
    for q in range(plan.n_queries):
        mz = env.mz[env.offsets[q]:env.offsets[q + 1]]
        z = int(plan.precursor_charge[q])
        half = 0.3 / z
        windows += [(q, mz[0] - half, mz[0] + half), (q, mz[1] - half, mz[1] + half),
                    (q, mz[1] - half, mz[3] + half), (q, mz[0] - 10.0, mz[0] + 10.0)]  # fmt: skip
    windows.append((0, np.nan, np.nan))
    for i, (q, lo, hi) in enumerate(windows):
        mz = np.unique(ch.mz[ch.offsets[q]:ch.offsets[q + 1]]) if i != len(windows) - 1 else np.empty(0)
        scans.append(dict(scan=i + 2, level=2, rt=2.0 * (i + 1), mz=mz, intensity=np.full(mz.size, 5e3),
                          isolation_lower=lo, isolation_upper=hi, precursor_scan=1.0,
                          precursor_mz=(lo + hi) / 2, activation_type="hcd",
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, name, scans))
    build_precursor_major(bundle)
    return bundle


_FE = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()), ("joint", pa.float64()),
                 ("share", pa.float64()), ("reason", pa.int8()), ("past_extent", pa.bool_()),
                 ("truncated", pa.float64())])  # fmt: skip


class _FragmentEnvelopeRows:
    name, gated, zero_fills = "fe_rows", False, True
    schema = _FE

    def reduce(self, batch):
        f = batch.fragment_envelope(2)
        pair = f.pair_of()
        return pa.table({"query": f.global_query[pair], "scan": batch.scans.scan[f.row[pair]], "channel": f.channel,
                         "joint": f.joint, "share": f.share[pair], "reason": f.reason, "past_extent": f.past_extent,
                         "truncated": f.truncated}, schema=_FE)  # fmt: skip


def _fe_table(bundle, plan, layout, workers, tmp_path) -> pa.Table:
    settings = SweepSettings(tolerances=_TOL, memory_rows=20) if layout == "spill" else SweepSettings(tolerances=_TOL)
    layout = "scan_major" if layout == "spill" else layout
    kw = dict(workers=workers, work_dir=tmp_path / f"w{layout}{workers}") if workers > 1 else {}
    t = sweep(bundle, plan, settings, reducers=[_FragmentEnvelopeRows()], layout=layout, **kw).table("fe_rows")
    keys = [t.column(c).to_numpy() for c in ("channel", "scan", "query")]
    return t.take(pa.array(np.lexsort(keys))).replace_schema_metadata(None)


def _batch(plan, bundle, queries=None) -> QueryBatch:
    settings = SweepSettings(tolerances=_TOL)
    ledger = sweep(bundle, plan, settings).scans
    every = np.arange(plan.n_queries, dtype=np.int64) if queries is None else queries
    return QueryBatch(plan=plan, queries=every, matches=Matches.empty(), scans=ledger, scan_order=ledger.order(),
                      settings=settings)  # fmt: skip


def test_the_sweep_s_fragment_envelope_is_the_pure_function_s(tmp_path):
    plan = _sweep_plan()
    bundle = _bundle(tmp_path, plan)
    batch = _batch(plan, bundle)
    f = batch.fragment_envelope(2)
    t = batch.transmission(2)
    np.testing.assert_array_equal(f.query, t.query)
    np.testing.assert_array_equal(f.row, t.row)
    np.testing.assert_array_equal(f.share, t.share)
    env, ch = plan.isolation_envelope, plan.fragments
    peptides = [_pf(s) for s, _ in _SWEEP_PEPTIDES]
    seen_isotopes = set()
    for i in range(f.n_pairs):
        q = int(f.query[i])
        k = int(env.counts()[q])
        weight = t.weight[t.offsets[i]:t.offsets[i + 1]]
        at = slice(int(ch.offsets[q]), int(ch.offsets[q + 1]))
        n = at.stop - at.start
        c = fragment_compositions(peptides, np.full(n, q), ch.ion_type[at], ch.position[at], ch.loss[at])
        e = fragment_envelopes(c, np.full(n, k))
        want = joint_shares(e.fragment, e.complement, np.broadcast_to(weight, (n, k)), ch.isotope[at].astype(np.int64))
        got = f.joint[f.offsets[i]:f.offsets[i + 1]]
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(f.channel[f.offsets[i]:f.offsets[i + 1]], np.arange(n))
        # Each ion's isotopes sum to at most S; with every isotope of the
        # envelope given a channel they would sum to it.
        ions = ch.evidence_key[at] * 8 + ch.fragment_charge[at]
        for ion in np.unique(ions):
            assert got[ions == ion].sum() <= t.share[i] * (1 + 1e-12)
        seen_isotopes |= set(ch.isotope[at][got > 0].tolist())
    assert seen_isotopes == {0, 1, 2}
    # The M0-alone window: M+1 and M+2 of every fragment get exactly 0.
    m0 = [i for i in range(f.n_pairs) if np.array_equal(t.weight[t.offsets[i]:t.offsets[i + 1]] > 0,
                                                       np.eye(env.counts()[f.query[i]])[0] > 0)]  # fmt: skip
    assert m0
    for i in m0:
        q = int(f.query[i])
        iso = ch.isotope[ch.offsets[q]:ch.offsets[q + 1]]
        got = f.joint[f.offsets[i]:f.offsets[i + 1]]
        assert not got[iso > 0].any() and (got[iso == 0] > 0).all()
        np.testing.assert_allclose(f.conditional()[f.offsets[i]:f.offsets[i + 1]][iso == 0] ,
                                   got[iso == 0] / t.share[i])  # fmt: skip


def test_the_fragment_envelope_is_the_same_in_every_layout_and_worker_count(tmp_path):
    plan = _sweep_plan()
    bundle = _bundle(tmp_path, plan)
    want = _fe_table(bundle, plan, "scan_major", 1, tmp_path)
    assert want.num_rows > 0 and np.isfinite(want.column("joint").to_numpy()).all()
    for layout, workers in _LAYOUTS[1:]:
        assert _fe_table(bundle, plan, layout, workers, tmp_path).equals(want), (layout, workers)
    # And on a plan written to disk and read again.
    plan.write(tmp_path / "plan")
    assert _fe_table(bundle, QueryPlan.read(tmp_path / "plan"), "scan_major", 1, tmp_path).equals(want)


def test_a_subset_of_the_batch_gets_its_own_rows_unchanged(tmp_path):
    plan = _sweep_plan()
    bundle = _bundle(tmp_path, plan)
    batch = _batch(plan, bundle)
    whole = batch.fragment_envelope(2)
    sub = batch.fragment_envelope(2, queries=np.array([1, 3]))
    mine = np.isin(whole.pair_of(), np.flatnonzero(np.isin(whole.query, [1, 3])))
    np.testing.assert_array_equal(sub.joint, whole.joint[mine])
    taken = _batch(plan.take(np.array([1, 3])), bundle)
    np.testing.assert_array_equal(taken.fragment_envelope(2).joint, whole.joint[mine])


def test_the_dense_view_gets_the_same_values(tmp_path):
    plan = _sweep_plan()
    bundle = _bundle(tmp_path, plan)
    batch = _batch(plan, bundle)
    dense = batch.dense(2)
    f = batch.fragment_envelope(2)
    laid = f.to_dense(dense).numpy()
    cond = f.to_dense(dense, conditional=True).numpy()
    rows = dense.row.numpy()
    pair = {(int(q), int(r)): i for i, (q, r) in enumerate(zip(f.query, f.row, strict=True))}
    for qi, si in zip(*np.nonzero(rows >= 0), strict=True):
        i = pair[(int(dense.queries[qi]), int(rows[qi, si]))]
        got = f.joint[f.offsets[i]:f.offsets[i + 1]]
        np.testing.assert_array_equal(laid[qi, si, :got.size], got)
        assert np.isnan(laid[qi, si, got.size:]).all()
        np.testing.assert_array_equal(cond[qi, si, :got.size], got / f.share[i])
    assert np.isnan(laid[rows < 0]).all()


def test_an_unmodelled_envelope_or_ion_is_nan(tmp_path):
    """A plan isolated by M0 alone has no modelled envelope; a neutral-loss
    channel has no model."""
    mono = _sweep_plan(isolation=Isolation(envelope="monoisotopic"))
    bundle = _bundle(tmp_path, _sweep_plan(), name="mono")
    f = _batch(mono, bundle).fragment_envelope(2)
    assert f.n_pairs and np.isnan(f.joint).all() and (f.reason == NO_ENVELOPE).all()
    lossy = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2],
                            channels=ChannelSettings(neutral_losses=("H2O",)))  # fmt: skip
    bundle = _bundle(tmp_path, lossy, name="lossy")
    f = _batch(lossy, bundle).fragment_envelope(2)
    loss = lossy.fragments.loss[f.channel] > 0
    assert loss.any() and np.isnan(f.joint[loss]).all() and (f.reason[loss] == NEUTRAL_LOSS).all()
    assert np.isfinite(f.joint[~loss]).all()


def test_a_fragment_level_is_asked_for():
    plan = _sweep_plan()
    batch = QueryBatch(plan=plan, queries=np.arange(plan.n_queries), matches=Matches.empty(), scans=None,
                       scan_order=np.empty(0, np.int64), settings=SweepSettings(tolerances=_TOL))  # fmt: skip
    with pytest.raises(ValueError, match="fragment level"):
        batch.fragment_envelope(1)


def test_tables_name_a_fragment_s_isotope_only_with_fragment_isotopes(tmp_path):
    three = _sweep_plan()
    one = _sweep_plan(n=1)
    bundle = _bundle(tmp_path, three)
    for plan, named in ((three, True), (one, False)):
        result = sweep(bundle, plan, SweepSettings(tolerances=_TOL, claims=True), reducers=[XicTraceReducer()])
        trace = result.table("xic_trace")
        iso = trace.column("isotope")
        assert trace.num_rows and (iso.null_count == 0) == named and (iso.null_count == trace.num_rows) != named
        if named:
            assert set(iso.to_pylist()) == {0, 1, 2}
        claims = result.table("point_claims")
        if claims.num_rows:
            assert (claims.column("isotope").null_count == 0) == named
        batch = _batch(plan, bundle)
        cells = batch.cells(2).table()
        assert (cells.column("isotope").null_count == 0) == named


_EV = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("n_keys", pa.int64()), ("n_channels", pa.int64())])


class _EvidenceRows:
    name, gated, zero_fills = "evidence_rows", False, False
    schema = _EV

    def reduce(self, batch):
        e = batch.evidence
        return pa.table({"query": batch.plan.global_query(e.query), "scan": e.scan, "n_keys": e.n_keys,
                         "n_channels": e.n_channels}, schema=_EV)  # fmt: skip


def test_the_gate_counts_one_ion_once_whichever_isotopes_are_seen(tmp_path):
    """Evidence counts distinct ions: a scan holding M0, M+1 and M+2 of
    every fragment gives the same count of ions with three isotope
    channels as with one, from more channels."""
    three = _sweep_plan()
    bundle = _bundle(tmp_path, three)
    gate = EvidenceGate(min_fragments=1, top_peaks=None, min_consecutive=1)
    got = []
    for plan in (three, _sweep_plan(n=1)):
        t = sweep(bundle, plan, SweepSettings(tolerances=_TOL, gate=gate), reducers=[_EvidenceRows()]).table("evidence_rows")
        got.append(t.take(pa.array(np.lexsort([t.column("scan").to_numpy(), t.column("query").to_numpy()]))))
    assert got[0].num_rows > 0
    for name in ("query", "scan", "n_keys"):
        assert got[0].column(name).equals(got[1].column(name)), name
    assert (got[0].column("n_channels").to_numpy() > got[1].column("n_channels").to_numpy()).all()
