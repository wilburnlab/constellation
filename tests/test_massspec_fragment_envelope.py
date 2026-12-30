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
def test_a_global_label_on_h_or_o_is_not_modelled_with_the_reason(label):
    # Masked with a reason, as every other unmodelled ion is: until the
    # Claude review of §1.3 (science F1) it raised, and one such peptide in
    # a batch refused the whole batch.
    from constellation.massspec.peptide.fragment_envelope import LABEL_REFUSED

    c = fragment_compositions([_pf(f"{label}PEPTIDEK")], np.array([0]), np.array([B]), np.array([2]))
    assert c.reason.tolist() == [LABEL_REFUSED]
    assert not c.fragment.any() and not c.complement.any()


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
        one = fragment_envelopes(c.take(slice(j, j + 1)), width[j:j + 1])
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
    # Each isotope near the ¹³C spacing, at its bin's mean mass (exactly:
    # test_fragment_isotope_channels_sit_at_their_bins_mean_mass).
    np.testing.assert_allclose(three.mz, mono.mz[src] + iso * ISOTOPE_MASS_DIFF / mono.fragment_charge[src], rtol=0,
                               atol=0.02)  # fmt: skip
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
    channels as with one, from more channels where the window can send
    them: none more in a window of M0 alone, M0 and M+1 in one of M+1
    alone (its precursor's M+1 can give either), all three past that
    (Codex's review: every isotope counted in every window)."""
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
    # Each query's scans: M0 alone, M+1 alone, M+1 to M+3, the whole
    # envelope (``_bundle``), so isotopes 0, 0..1, 0..2 and 0..2 can count.
    reach = np.tile([1, 2, 3, 3], got[0].num_rows // 4)
    assert got[0].num_rows % 4 == 0
    np.testing.assert_array_equal(got[0].column("n_channels").to_numpy(),
                                  got[1].column("n_channels").to_numpy() * reach)  # fmt: skip


# ── Codex's review of §1.3 ───────────────────────────────────────────
# Regressions for the review of 766f510. Not every test below failed on
# 766f510 (Codex's re-review counted 28 of 30): the prefix-equivalence
# check (``test_unit_compositions_equal_the_prefix_peptides_own``) and the
# 0.7 Th window of ``test_a_fragment_isotope_its_window_could_not_send_is_no_evidence``
# are controls that pass on both; the reference-offset and mass-defect
# tests fail there at import, of functions that did not exist; and the
# fragment-isotope count of 0 failed there only on its message.

from collections import Counter  # noqa: E402
from dataclasses import replace  # noqa: E402

from constellation.massspec.peptide.fragment_envelope import REASONS  # noqa: E402


def _reason(name: str) -> int:
    return REASONS.index(name)


def _one(sequence: str, n: int = 3, charge: int = 2) -> QueryPlan:
    return _sweep_plan(n=n, peptides=[(sequence, charge)])


def test_arrays_of_no_columns_are_nan_not_zero():
    """H1: K = 0 holds no modelled row (a modelled row has a width of at
    least 1), so every row is NaN, in both forms."""
    empty = np.zeros((3, 0))
    assert np.isnan(joint_shares(empty, empty, empty, np.array([0, 1, 2]))).all()
    assert joint_shares(empty, empty, empty).shape == (3, 0)


def test_an_unmodelled_query_is_nan_alone_beside_others_and_in_every_layout(tmp_path):
    """H1: a query with no precursor envelope (no m/z, derived none) is NaN
    whether a modelled query shares its batch or not, so precursor-major
    (units of it alone) and scan-major agree."""
    q = _one("PEPTIDEK")
    bundle = _bundle(tmp_path, q)
    t = _targets([("PEPTIDEK", 2)] * 2)
    t = t.set_column(t.column_names.index("precursor_mz"), "precursor_mz", pa.array([None, q.precursor_mz[0]]))
    p = compile_queries(t, levels=[2], channels=q.settings, derive_precursor_mz=False)
    assert not p.isolation_envelope.modelled[0] and p.isolation_envelope.modelled[1]
    alone = _batch(p, bundle, queries=np.array([0])).fragment_envelope()
    beside = _batch(p, bundle).fragment_envelope()
    assert alone.joint.size and np.isnan(alone.joint).all()
    assert (alone.reason == NO_ENVELOPE).all()
    assert np.isnan(beside.joint[beside.query[beside.pair_of()] == 0]).all()
    assert np.isnan(alone.conditional()).all()
    st = SweepSettings(tolerances=_TOL, reduce_rows=10000, batch_cells=100, unit_cells=100)
    for layout in ("scan_major", "precursor_major"):
        a = sweep(bundle, p, st, reducers=[_FragmentEnvelopeRows()], layout=layout).table("fe_rows")
        values = a["joint"].to_numpy()[a["query"].to_numpy() == 0]
        assert values.size and np.isnan(values).all(), layout


def test_the_width_is_every_row_s_modelled_or_not():
    """M4: K is the widest width asked of any row; an unsupported row is
    NaN across it, so a caller's (n, K) transmission fits."""
    c = fragment_compositions([_pf("PEPTIDEK")], [0, 0], [B, int(IonType.A)], [1, 1])
    e = fragment_envelopes(c, [4, 6])
    assert e.fragment.shape == (2, 6) and e.complement.shape == (2, 6)
    assert np.isnan(e.fragment[1]).all() and (e.fragment[0, 4:] == 0).all()
    j = joint_shares(e.fragment, e.complement, np.ones((2, 6)), np.array([0, 0]))
    assert np.isfinite(j[0]) and np.isnan(j[1])
    only = fragment_envelopes(fragment_compositions([_pf("PEPTIDEK")], [0], [int(IonType.A)], [1]), [6])
    assert only.fragment.shape == (1, 6) and np.isnan(only.fragment).all()


def test_reference_offsets_are_the_bins_from_lightest_to_monoisotopic():
    """H3: the binned distribution's bin 0 is every atom's lightest natural
    isotope; the ladder's M0 is the most abundant. They differ by six bins
    a selenium atom and two an iron atom, not at all for CHNOPS."""
    from constellation.core.chem.isotopes import reference_offsets

    rows = np.zeros((4, len(ELEMENT_SYMBOLS)), np.int64)
    for e, n in {"C": 30, "H": 50, "N": 8, "O": 9, "S": 2, "P": 1}.items():
        rows[0, ELEMENT_SYMBOLS.index(e)] = n
    rows[1, ELEMENT_SYMBOLS.index("Se")] = 1
    rows[2, ELEMENT_SYMBOLS.index("Se")] = 2
    rows[3, ELEMENT_SYMBOLS.index("Fe")] = 1
    np.testing.assert_array_equal(reference_offsets(rows), [0, 6, 12, 2])


def test_a_selenium_peptide_has_no_binned_envelope_anywhere():
    """H3: M[UNIMOD:162]K holds selenium, whose M0 the binned distribution
    put 0.0077 where it holds 0.43 (the ⁷⁴Se bin). Its MS1 isotope
    abundances are NaN (not modelled), its isolation envelope is M0 alone
    (not modelled), and its fragments are not modelled, with the reason;
    a peptide without one is unchanged."""
    from constellation.massspec.peptide.envelope import neutral_envelopes

    pfs = [_pf("M[UNIMOD:162]K"), _pf("MK")]
    _, shares = neutral_envelopes(pfs, n_peaks=5)
    assert np.isnan(shares[0]).all() and np.isfinite(shares[1]).all()
    c = fragment_compositions(pfs, [0, 0, 1], [B, Y, B], [0, 0, 0])
    np.testing.assert_array_equal(c.reason, [_reason("isotope_reference")] * 2 + [MODELLED])
    plan = compile_queries(_targets([("M[UNIMOD:162]K", 2), ("MK", 2)]), levels=[1, 2],
                           channels=ChannelSettings(fragment_isotopes=3))  # fmt: skip
    env = plan.isolation_envelope
    assert not env.modelled[0] and env.modelled[1]
    assert env.counts()[0] == 1 and env.share[env.offsets[0]] == 1.0
    iso = plan.isotopes
    assert np.isnan(iso.abundance[iso.offsets[0]:iso.offsets[1]]).all()
    assert np.isfinite(iso.abundance[iso.offsets[1]:iso.offsets[2]]).all()


def test_a_fixed_mass_alone_is_judged_where_it_applies():
    """M5: a fixed modification that is a mass alone makes a peptide's
    atoms unknown only where it is placed: not on PEPTIDEK (no C), not on
    a C with an explicit modification of its own; on PEPCIDEK the core
    composition refuses it as it refuses an explicit one (it had added its
    mass and no atoms, so the precursor envelope was the unmodified
    peptide's)."""
    from constellation.core.sequence.protein import peptide_compositions

    c = fragment_compositions([_pf("<[+57]@C>PEPTIDEK"), _pf("<[+57]@C>PEPC[Carbamidomethyl]IDEK"),
                               _pf("<[+57]@C>PEPCIDEK")], [0, 1, 2], [B, B, B], [1, 1, 1])  # fmt: skip
    np.testing.assert_array_equal(c.reason, [MODELLED, MODELLED, COMPOSITION_UNKNOWN])
    for text in ("<[+57]@C>PEPCIDEK", "PEPC[+57]IDEK"):
        with pytest.raises(ValueError, match="bare mass-delta"):
            peptide_compositions([_pf(text)])
    peptide_compositions([_pf("<[+57]@C>PEPTIDEK")])  # applies nowhere: no atoms are unknown


def test_a_substitution_naming_atoms_its_residue_lacks_is_not_modelled():
    """M6: glycine holds two carbons and one nitrogen, so ¹³C₆¹⁵N₂ on it
    is impossible; the composition clamped the deficit and took it from
    the complement (b1 H₃O, the lysine complement short of four carbons).
    So too where the prefix's other residues hide the deficit; heavy
    lysine on lysine is modelled."""
    # Since the merge of the candidate space (§2) with §1.3 the two
    # impossible ones are refused in core, before any unit is composed
    # (``core.sequence.protein.refuse_impossible_composition``, §2's science
    # F5: "six 13C on a glycine"), so they never reach the not-modelled path
    # this test first held; one rule for both branches.
    from constellation.core.sequence.protein import ImpossibleCompositionError

    for bad in ("G[Label:13C(6)15N(2)]K", "AAAG[Label:13C(6)]K"):
        with pytest.raises(ImpossibleCompositionError, match="takes more"):
            fragment_compositions([_pf(bad)], [0, 0], [B, Y], [0, 0])
    c = fragment_compositions([_pf("GK[Label:13C(6)15N(2)]")], [0, 0], [B, Y], [0, 0])
    np.testing.assert_array_equal(c.reason, [MODELLED] * 2)


def test_a_signed_formula_count_is_a_loss():
    """The formula parser read H-2 as one hydrogen added: A[Formula:H-2]K
    had six hydrogens on b1 where alanine's five less two leave three."""
    from constellation.core.chem.composition import parse_formula

    assert parse_formula("HN-1O2") == {"H": 1, "N": -1, "O": 2}
    c = fragment_compositions([_pf("A[Formula:H-2]K")], [0], [B], [0])
    assert c.fragment[0, ELEMENT_SYMBOLS.index("H")] == 3
    with pytest.raises(ValueError, match="cannot parse formula"):
        parse_formula("[13C2]H4")


_LABELLED = ["PEPTIDEK", "<13C>RK", "AK[Label:13C(6)15N(2)]", "[TMT6plex]-AK[TMT6plex]", "<[Carbamidomethyl]@C>CK",
             "<13C>C[Carbamidomethyl]K", "[Acetyl]-AK-[Amidated]", "<15N>PEPT[Phospho]IDEK", "[UNIMOD:28]-QPEPK",
             "<[Oxidation]@M,C-term>MAMK", "LVNELTEFAK[Label:13C(6)15N(2)]-[Amidated]"]  # fmt: skip


def test_unit_compositions_equal_the_prefix_peptides_own():
    """M3: a prefix composed as the sum of its residues' units is the
    composition the prefix peptide has as a peptide of its own (how it
    was computed before), for every bond of labelled, heavy, terminally
    and fixed-modified peptides."""
    from constellation.massspec.peptide.fragment_envelope import _placed

    pfs = [_pf(s) for s in _LABELLED]
    peptide, ion_type, position = _all_ions(pfs)
    c = fragment_compositions(pfs, peptide, ion_type, position)
    assert c.modelled.all()
    water = np.zeros(len(ELEMENT_SYMBOLS), np.int64)
    water[ELEMENT_SYMBOLS.index("H")], water[ELEMENT_SYMBOLS.index("O")] = 2, 1
    for j in range(peptide.size):
        pf = _placed(pfs[peptide[j]])
        pre = type(pf)(sequence=pf.sequence[: position[j] + 1],
                       residue_mods={i: m for i, m in pf.residue_mods.items() if i <= position[j]},
                       n_term_mods=pf.n_term_mods, global_isotopes=pf.global_isotopes)  # fmt: skip
        whole, b = (natural_abundance_compositions([x]).numpy().astype(np.int64)[0] for x in (pf, pre))
        b = b - water
        want = b if ion_type[j] == B else whole - b
        np.testing.assert_array_equal(c.fragment[j], want)
        np.testing.assert_array_equal(c.complement[j], whole - want)


def test_each_distinct_composition_is_distributed_once(monkeypatch):
    """M3: one ion repeated (its isotopes, its charges, other queries of
    its peptide) and its complementary ion at the same bond (b's fragment
    is y's complement) are two compositions, computed once each."""
    import constellation.massspec.peptide.fragment_envelope as fe

    seen = []
    real = fe.isotope_distributions

    def counting(counts, n_peaks):
        seen.append(len(counts))
        return real(counts, n_peaks)

    monkeypatch.setattr(fe, "isotope_distributions", counting)
    c = fragment_compositions([_pf("PEPTIDEK")], [0] * 8, [B] * 4 + [Y] * 4, [3] * 8)
    e = fragment_envelopes(c, np.full(8, 4))
    assert sum(seen) == 2
    np.testing.assert_array_equal(e.fragment[0], e.complement[4])


def test_the_envelope_needs_a_batch_sized_by_cells(tmp_path):
    """M2: it builds an entry for every eligible cell, as the dense view
    does, so a batch sized by matches alone is refused."""
    q = _one("PEPTIDEK")
    b = _batch(q, _bundle(tmp_path, q))
    with pytest.raises(ValueError, match="zero_fills"):
        replace(b, sized_for_cells=False).fragment_envelope()


@pytest.mark.parametrize("queries", [[0], [-1], [2, 1], [1, 1], [[1]], [1.0]])
def test_queries_outside_the_batch_or_out_of_order_are_refused(tmp_path, queries):
    """L3: ``queries`` is a strictly ascending subset of the batch's."""
    q = _sweep_plan(peptides=[("PEPTIDEK", 2)] * 3)
    b = _batch(q, _bundle(tmp_path, q), queries=np.array([1, 2]))
    with pytest.raises(ValueError, match="queries"):
        b.fragment_envelope(queries=np.array(queries))
    with pytest.raises(ValueError, match="queries"):
        b.transmission(2, np.array(queries))


def test_targets_that_are_not_the_plan_s_are_refused():
    """L2: a same-length target table of another peptide gave J / S of
    1.33; the targets are checked against the query table."""
    q = _one("PEPTIDEK")
    with pytest.raises(ValueError, match="targets are not the plan's"):
        QueryPlan.from_tables(*q.to_tables(), _targets([("GGGGGGGG", 2)]))
    other = _targets([("PEPTIDEK", 2)])
    other = other.set_column(0, "target_id", pa.array([7], other.schema.field("target_id").type))
    with pytest.raises(ValueError, match="target_id"):
        QueryPlan.from_tables(*q.to_tables(), other)
    QueryPlan.from_tables(*q.to_tables(), q.targets)


def test_channels_the_settings_do_not_make_are_refused():
    """M8: fragment isotope channels put into a plan whose settings make
    none were written as M0 three times and read back so, and passed the
    KL scorer; channels and settings are held to agree."""
    from constellation.massspec.peptide.channels import with_fragment_isotopes
    from constellation.massspec.search.score import _refuse_fragment_isotopes

    mono, three = _one("PEPTIDEK", n=1), _one("PEPTIDEK", n=3)
    with pytest.raises(ValueError, match="settings and channels disagree"):
        replace(mono, fragments=with_fragment_isotopes(mono.fragments, 3))
    with pytest.raises(ValueError, match="settings and channels disagree"):
        replace(three, fragments=mono.fragments)
    with pytest.raises(ValueError, match="isotopes above 0"):
        _refuse_fragment_isotopes(ChannelSettings(), three.fragments)
    _refuse_fragment_isotopes(ChannelSettings(), mono.fragments)


def test_a_plan_with_fragment_isotopes_needs_each_one_written():
    """M8: a null isotope in a plan that makes them was read as 0."""
    q, c = _one("PEPTIDEK").to_tables()
    i = c.schema.get_field_index("isotope")
    nulled = c.set_column(i, c.schema.field(i), pa.nulls(len(c), pa.int8()))
    with pytest.raises(ValueError, match="without an isotope"):
        QueryPlan.from_tables(q, nulled)
    q1, c1 = _one("PEPTIDEK", n=1).to_tables()
    assert QueryPlan.from_tables(q1, c1).fragments.n == _one("PEPTIDEK", n=1).fragments.n


@pytest.mark.parametrize("bad", [2.5, True, "3", 2.0, 0, 128])
def test_fragment_isotopes_are_checked_alike_everywhere(bad):
    """L1: the JSON reader converted 2.5 to 2 and True to 1, and the
    exported helper took 129 (isotope -128)."""
    from constellation.massspec.peptide.channels import with_fragment_isotopes

    with pytest.raises(ValueError, match="fragment_isotopes"):
        ChannelSettings.from_dict(dict(ChannelSettings().to_dict(), fragment_isotopes=bad))
    with pytest.raises(ValueError, match="fragment_isotopes"):
        ChannelSettings(fragment_isotopes=bad)
    with pytest.raises(ValueError, match="fragment_isotopes"):
        with_fragment_isotopes(_one("PEPTIDEK", n=1).fragments, bad)
    with pytest.raises(ValueError, match="fragment_isotopes"):
        with_fragment_isotopes(_one("PEPTIDEK", n=1).fragments, 129)


class _Gate:
    name, gated, zero_fills = "g", False, True
    schema = pa.schema([("passed", pa.bool_()), ("best", pa.int64())])

    def reduce(self, b):
        return pa.Table.from_arrays([pa.array(b.decision.passed), pa.array(b.decision.best_n)], schema=self.schema)


@pytest.mark.parametrize("width, best", [(0.1, 0), (0.7, 8)])
def test_a_fragment_isotope_its_window_could_not_send_is_no_evidence(tmp_path, width, best):
    """H2: three scans holding only PEPTIDEMK's eight singly charged y M+1
    ions passed the gate in a window of M0 alone, where the joint share of
    each is 0; in a window that also sends M+1 they are evidence."""
    p = _one("PEPTIDEMK")
    ch = p.fragments
    m = np.sort(ch.mz[(ch.isotope == 1) & (ch.fragment_charge == 1) & (ch.ion_type == Y)])
    pm = float(p.precursor_mz[0])
    scans = [dict(scan=i + 2, level=2, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0),
                  isolation_lower=pm - 0.1, isolation_upper=pm + width, precursor_mz=pm, activation_type="hcd",
                  scan_window_lower=100.0, scan_window_upper=2000.0) for i in range(3)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "m0", scans))
    r = sweep(bundle, p, SweepSettings(tolerances={2: (20.0, "ppm")}, gate=EvidenceGate()), reducers=[_Gate()])
    t = r.table("g")
    assert t["best"][0].as_py() == best and t["passed"][0].as_py() == (best > 0)


def _isotopologue_bins(atoms: Counter, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Shares and mean masses (less the monoisotopic) of bins 0..n−1, by
    convolving atom by atom over every natural isotope's exact mass: an
    oracle sharing nothing with the series the package uses."""
    p, m = np.zeros(n), np.zeros(n)
    p[0] = 1.0
    for symbol, count in atoms.items():
        element = ELEMENTS[symbol]
        mono = next(i for i in element.isotopes if abs(i.exact_mass - element.monoisotopic_mass) < 1e-9)
        for _ in range(count):
            q, w = np.zeros(n), np.zeros(n)
            for iso in element.isotopes:
                if not iso.abundance:
                    continue
                d = iso.mass_number - mono.mass_number
                if d < 0 or d >= n:
                    continue
                q[d:] += iso.abundance * p[: n - d]
                w[d:] += iso.abundance * (m[: n - d] + p[: n - d] * (iso.exact_mass - mono.exact_mass))
            p, m = q, w
    with np.errstate(invalid="ignore", divide="ignore"):
        return p / p.sum(), np.where(p > 0, m / np.where(p > 0, p, 1.0), 0.0)


def test_fragment_isotope_channels_sit_at_their_bins_mean_mass():
    """M1: an isotope channel is placed at its bin's abundance-weighted
    mean, not on the ¹³C spacing: PEPTIDEMK's y2 M+2 (C₁₁H₂₃N₃O₃S, mostly
    ³⁴S) is 280.15143 Th, 31 ppm from the spacing's 280.16000, and within
    0.05 ppm here (both independent sums of isotopologues); every b and y
    channel of these peptides is within 0.05 ppm of the oracle."""
    p = _one("PEPTIDEMK")
    ch = p.fragments
    y2 = ch.mz[(ch.ion_type == Y) & (ch.position == 6) & (ch.fragment_charge == 1)]
    assert abs(y2[2] - 280.15143293252504) / 280.15 * 1e6 < 0.05
    residues = {"P": Counter(C=5, H=7, N=1, O=1), "E": Counter(C=5, H=7, N=1, O=3), "T": Counter(C=4, H=7, N=1, O=2),
                "I": Counter(C=6, H=11, N=1, O=1), "D": Counter(C=4, H=5, N=1, O=3), "M": Counter(C=5, H=9, N=1, O=1, S=1),
                "K": Counter(C=6, H=12, N=2, O=1), "C": Counter(C=3, H=5, N=1, O=1, S=1),
                "R": Counter(C=6, H=12, N=4, O=1)}  # fmt: skip
    for sequence in ("PEPTIDEMK", "CMK", "RCMDK"):
        p = _one(sequence, n=4)
        ch = p.fragments
        for c in range(0, ch.n, 4):
            part = sequence[: ch.position[c] + 1] if ch.ion_type[c] == B else sequence[ch.position[c] + 1:]
            atoms = sum((residues[r] for r in part), Counter())
            if ch.ion_type[c] == Y:
                atoms += Counter(H=2, O=1)
            _, mean = _isotopologue_bins(atoms, 4)
            z = float(ch.fragment_charge[c])
            want = ch.mz[c] + mean / z
            np.testing.assert_allclose(ch.mz[c:c + 4], want, rtol=0.05e-6, atol=0)


def test_mass_defects_equal_an_isotopologue_sum():
    """M1, the core function: each bin's mean mass off the ¹³C spacing,
    against the atom-by-atom oracle, for compositions of one to a few
    hundred atoms with S and P; NaN for selenium (no monoisotopic bin 0)."""
    from constellation.core.chem.isotopes import isotope_mass_defects

    formulas = [Counter(C=11, H=23, N=3, O=3, S=1), Counter(C=60, H=98, N=16, O=20, S=3, P=1), Counter(H=2, O=1),
                Counter(C=3, H=5, N=1, O=1)]  # fmt: skip
    rows = np.zeros((len(formulas) + 1, len(ELEMENT_SYMBOLS)), np.int64)
    for i, f in enumerate(formulas):
        for e, n in f.items():
            rows[i, ELEMENT_SYMBOLS.index(e)] = n
    rows[-1, ELEMENT_SYMBOLS.index("Se")] = 1
    got = isotope_mass_defects(rows, 6)
    for i, f in enumerate(formulas):
        share, mean = _isotopologue_bins(f, 6)
        want = mean - np.arange(6) * ISOTOPE_MASS_DIFF
        ok = share > 1e-12
        np.testing.assert_allclose(got[i][ok], want[ok], atol=1e-12, rtol=0)
    assert np.isnan(got[-1]).all()


# ── Codex's re-review of §1.3 ────────────────────────────────────────
# Each test below fails on the branch as re-reviewed (ca22613), except the
# controls, which say so: they hold what is to stay as it was.

import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

_CHEMISTRY = b"x.massspec.sweep.chemistry"
_DIGESTS = (b"x.massspec.sweep.plan_digest", b"x.massspec.sweep.isolation_envelope_digest")


def _as_legacy(directory: Path) -> Path:
    """A plan written as before chemistry revisions were recorded: its
    channel table without the revision and digests, as 766f510 and ca22613
    wrote it."""
    path = directory / "channels.parquet"
    t = pq.read_table(path)
    meta = {k: v for k, v in t.schema.metadata.items() if k not in (_CHEMISTRY, *_DIGESTS)}
    pq.write_table(t.replace_schema_metadata(meta), path)
    return directory


def test_a_plan_of_another_chemistry_revision_is_refused(tmp_path):
    """H4: a plan records the chemistry it was compiled under, and a plan of
    another revision is refused, to be compiled again."""
    p = _one("PEPTIDEK")
    p.write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    t = pq.read_table(path)
    pq.write_table(t.replace_schema_metadata({**t.schema.metadata, _CHEMISTRY: b"1"}), path)
    with pytest.raises(ValueError, match="chemistry revision 1"):
        QueryPlan.read(tmp_path / "p")


def test_a_legacy_plan_of_fragment_isotopes_is_refused(tmp_path):
    """H4: fragment isotope channels were placed otherwise before revisions
    were recorded (on the ¹³C spacing, then batch-dependent)."""
    _one("PEPTIDEMK", n=3).write(tmp_path / "p")
    with pytest.raises(ValueError, match="fragment isotope"):
        QueryPlan.read(_as_legacy(tmp_path / "p"))


def test_a_legacy_plan_s_stored_envelope_is_held_to_the_one_computed_now(tmp_path):
    """H4: a saved selenium plan kept its ⁷⁴Se-binned envelope (M0 share
    0.0077, modelled). A stored envelope of a legacy plan that is not the
    one computed now from its queries is refused."""
    _one("PEPTIDEK", n=1).write(tmp_path / "p")
    d = _as_legacy(tmp_path / "p")
    path = d / "isolation.parquet"
    t = pq.read_table(path)
    share = t.column("share").to_numpy().copy()
    share[1] *= 0.5
    pq.write_table(t.set_column(t.schema.get_field_index("share"), "share", pa.array(share)), path)
    with pytest.raises(ValueError, match="isolation envelope"):
        QueryPlan.read(d)


def test_a_legacy_plan_of_the_defaults_is_read_as_it_was(tmp_path):
    """Control (passes on ca22613 too): a legacy plan the changes do not
    touch is read, the same plan."""
    p = _one("PEPTIDEK", n=1)
    p.write(tmp_path / "p")
    got = QueryPlan.read(_as_legacy(tmp_path / "p"))
    np.testing.assert_array_equal(got.fragments.mz, p.fragments.mz)
    np.testing.assert_array_equal(got.isolation_envelope.share, p.isolation_envelope.share)


def test_files_of_a_plan_not_written_together_are_refused(tmp_path):
    """H4: a written plan's query and channel tables are bound by a digest,
    so another plan's query table is not read as this one's."""
    p = _one("PEPTIDEK")
    p.write(tmp_path / "p")
    q = pq.read_table(tmp_path / "p" / "queries.parquet")
    q = q.set_column(q.schema.get_field_index("rt_hi"), "rt_hi", pa.array([1.0]))
    pq.write_table(q, tmp_path / "p" / "queries.parquet")
    with pytest.raises(ValueError, match="written together"):
        QueryPlan.read(tmp_path / "p")


def test_an_isotope_channel_s_mass_does_not_depend_on_its_batch():
    """H5: compiled one target at a time or all at once, GK's b1 M+1 was
    64.0446256 Th in one and not the other, by 2e-14, and a point there
    matched one plan alone. Every channel is the same bit for bit, and so
    is every mass defect of a composition alone and in a batch."""
    from constellation.core.chem.isotopes import isotope_mass_defects
    from constellation.massspec.sweep.kernel import match_group
    from constellation.massspec.sweep.rules import Nearest

    t = _targets([("GK", 2), ("AK", 2), ("PEPTIDEMK", 2), ("[Acetyl]-PEPC[Carbamidomethyl]TIDEK", 3)])
    ch = ChannelSettings(fragment_isotopes=7, ion_types=(IonType.B, IonType.Y), max_fragment_charge=2)
    a, b = [compile_queries(t, levels=[2], channels=ch, chunk_targets=k).fragments.mz for k in (1, None)]
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))

    def hits(m):
        return match_group(np.array([64.04462560515915]), np.array([10.0]), np.array([0, 1]), np.array([0]), m,
                           Nearest(), 20.0, "ppm").n  # fmt: skip

    assert hits(a) == hits(b)
    rows = np.zeros((4, len(ELEMENT_SYMBOLS)), np.int64)
    for i, f in enumerate([dict(C=2, H=5, N=1, O=1), dict(C=11, H=23, N=3, O=3, S=1), dict(C=60, H=98, N=16, O=20),
                           dict(C=4, H=4, Br=1)]):  # fmt: skip
        for e, n in f.items():
            rows[i, ELEMENT_SYMBOLS.index(e)] = n
    whole = isotope_mass_defects(rows, 12)
    for i in range(4):
        np.testing.assert_array_equal(isotope_mass_defects(rows[i:i + 1], 12)[0].view(np.uint64),
                                      whole[i].view(np.uint64))  # fmt: skip


@pytest.mark.parametrize("sequence, n", [("PEPTIDEMK", 28), ("A[Formula:Br]K", 34)])
def test_high_isotope_channels_rise_within_their_physical_bounds(sequence, n):
    """M1's series at high bins: PEPTIDEMK's b2⁺ M+26 and M+27 ran backwards
    (255.096, 254.193 Th) and A[Formula:Br]K's M+33 was −2.9e26 Th. Each
    ion's channels rise, each bin's mean within its physical bounds (a bin
    k neutrons up is k times the most and least any neutron can add off the
    ¹³C spacing away), and past the composition's reach a bin is empty, at
    the spacing."""
    # The most an added neutron moves a mass off the ¹³C spacing, of any
    # isotope of any element, from its element's monoisotopic one.
    bound = max(abs((i.exact_mass - e.monoisotopic_mass) / (i.mass_number - mono) - ISOTOPE_MASS_DIFF)
                for e in (ELEMENTS[s] for s in ELEMENT_SYMBOLS) if e.isotopes
                for mono in [next((j.mass_number for j in e.isotopes
                                   if abs(j.exact_mass - e.monoisotopic_mass) < 1e-9), None)]
                if mono is not None
                for i in e.isotopes if i.abundance and i.mass_number != mono)  # fmt: skip
    p = _one(sequence, n)
    m = p.fragments.mz.reshape(-1, n)
    assert (m > 0).all() and (np.diff(m, axis=1) > 0).all()
    z = p.fragments.fragment_charge.reshape(-1, n)[:, :1].astype(np.float64)
    defect = (m - m[:, :1]) * z - np.arange(n) * ISOTOPE_MASS_DIFF
    assert (np.abs(defect) <= np.arange(n) * bound + 1e-9).all()


def test_a_fragment_isotope_its_ion_cannot_carry_is_no_evidence(tmp_path):
    """H2 again: six b and y ions of ≤ 3 residues of a ¹³C¹⁵N-labelled
    PEPTIDE-like peptide at M+20, more neutrons than their atoms and their
    complements' can carry together in the window, passed the gate over
    three scans. A channel is evidence only where its ion can carry its
    isotope."""
    p = _one("<13C><15N>GGG" + "M" * 40 + "GGG", 21)
    c = p.fragments
    pick = (c.isotope == 20) & (c.fragment_charge == 1) & (((c.ion_type == B) & (c.position < 3))
                                                         | ((c.ion_type == Y) & (c.position >= 42)))  # fmt: skip
    m = np.sort(c.mz[pick])
    assert m.size == 6
    scans = [dict(scan=i + 2, level=2, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0),
                  isolation_lower=np.nan, isolation_upper=np.nan, precursor_mz=p.precursor_mz[0],
                  activation_type="hcd", scan_window_lower=20.0, scan_window_upper=2000.0) for i in range(3)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "no", scans))
    t = sweep(bundle, p, SweepSettings(tolerances={2: (20.0, "ppm")}, gate=EvidenceGate()), reducers=[_Gate()])
    t = t.table("g")
    assert t["best"][0].as_py() == 0 and not t["passed"][0].as_py()


@pytest.mark.parametrize("label", ["18O(2)", "2H(4)"])
def test_a_label_on_atoms_inside_the_chain_its_residue_lacks_is_not_modelled(label):
    """M6 again: an internal glycine holds one oxygen and three hydrogens in
    the chain; its unit's water had hidden the deficit, so AAAG[Label:18O(2)]K
    and AAAG[Label:2H(4)]K were modelled at every bond and in the precursor
    envelope. Neither is; the label on the C-terminal residue, which holds
    the chain's terminal water, is."""
    from constellation.massspec.peptide.envelope import neutral_envelopes

    c = fragment_compositions([_pf(f"AAAG[Label:{label}]K"), _pf(f"AAAGK[Label:{label}]")], [0, 1], [B, B], [3, 3])
    assert not c.modelled[0] and c.reason[0] == COMPOSITION_UNKNOWN
    # The precursor's envelope is refused in core since the merge of §2 with
    # §1.3 (a label naming more atoms than its site holds, §2's science F5),
    # where §1.3 alone left it not modelled (NaN shares).
    from constellation.core.sequence.protein import ImpossibleCompositionError

    with pytest.raises(ImpossibleCompositionError, match="takes more"):
        neutral_envelopes([_pf(f"AAAG[Label:{label}]K")], n_peaks=5)


def test_a_plan_s_channels_moved_between_ions_are_refused():
    """M8 again: the M+1 rows of two ions swapped kept isotopes 0, 1, 2 in
    each block and gave the evidence keys 0, 7, 0."""
    q, c = _one("PEPTIDEK").to_tables()
    idx = np.arange(c.num_rows)
    idx[1], idx[7] = 7, 1
    with pytest.raises(ValueError, match="moved"):
        QueryPlan.from_tables(q, c.take(pa.array(idx)))
    # The identity of one row of a block changed, its place kept.
    pos = c.column("position").to_numpy().copy()
    pos[1] += 1
    # (Its evidence key is no longer its ion's: refused by that check, which
    # since the Claude review of §1.3 comes first, or by the block's.)
    with pytest.raises(ValueError, match="one ion's per block|evidence keys"):
        QueryPlan.from_tables(q, c.set_column(c.schema.get_field_index("position"), "position", pa.array(pos)))


def test_a_channel_value_beyond_its_type_is_refused_not_narrowed():
    """M8 again: an int64 isotope column raised by 256 read as the same
    channels (narrowed to int8)."""
    q, c = _one("PEPTIDEK").to_tables()
    iso = c.column("isotope").cast(pa.int64()).to_numpy(zero_copy_only=False).copy()
    iso[1] += 256
    with pytest.raises(ValueError, match="does not fit"):
        QueryPlan.from_tables(q, c.set_column(c.schema.get_field_index("isotope"), "isotope", pa.array(iso)))


def test_targets_of_another_charge_are_refused():
    """L2 again: a charge-3 target was taken for a charge-2 query."""
    q, c = _one("PEPTIDEK").to_tables()
    with pytest.raises(ValueError, match="charge"):
        QueryPlan.from_tables(q, c, _targets([("PEPTIDEK", 3)]))


def test_an_envelope_of_another_peptide_is_refused():
    """L2 again: WWWWWWWW's envelope anchored at PEPTIDEK's precursor m/z
    gave a conditional share of 1.69."""
    p = _one("PEPTIDEK")
    q, c = p.to_tables()
    e = _one("WWWWWWWW").isolation_envelope.table()
    shift = float(p.precursor_mz[0]) - e.column("mz")[0].as_py()
    e = e.set_column(e.schema.get_field_index("mz"), "mz", pc.add(e.column("mz"), shift))
    with pytest.raises(ValueError, match="isolation envelope"):
        QueryPlan.from_tables(q, c, envelope=e)


def test_a_plan_s_arrays_cannot_be_changed_once_checked():
    """M8 and the KL scorer: channels are checked where a plan is made, and
    the scorer trusts that (it rescanned every fragment isotope of the plan
    each reduction); so they cannot be written after."""
    p = _one("PEPTIDEK")
    for a in (p.fragments.isotope, p.fragments.mz, p.isolation_envelope.share, p.precursor_mz):
        with pytest.raises(ValueError, match="read-only"):
            a[0] = a[0]


def test_one_query_s_envelope_costs_its_query_not_the_plan(tmp_path):
    """M9: every evidence window counted the channels and isotopes of the
    whole plan (``counts()[queries]``): one query's fragment envelope in a
    plan of 100,000 held 0.8 MB of counts, against 0.16 MB in all now."""
    import tracemalloc

    p = _one("PEPTIDEK")
    bundle = _bundle(tmp_path, p)
    big = p.take(np.zeros(100_000, np.int64))
    big.isolation_points  # once per plan, not per batch
    b = _batch(big, bundle, queries=np.array([0]))
    tracemalloc.start()
    f = b.fragment_envelope()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert f.row.size and peak < 500_000, peak


def test_compositions_hold_the_elements_their_ions_hold():
    """M10: compositions were held as 118 columns an ion (1.1 GB each for
    1.2 million ions; a full-ladder compile of 8,192 queries at three
    isotopes went from 784 to 1,283 MiB). They hold the elements present:
    20,000 ions' compositions peak below one array of 118 columns."""
    import tracemalloc

    peptides = [_pf(s) for s in _MODIFIED]
    pep, it, pos = _all_ions(peptides)
    reps = 20_000 // pep.size + 1
    pep, it, pos = (np.tile(a, reps) for a in (pep, it, pos))
    tracemalloc.start()
    c = fragment_compositions(peptides, pep, it, pos)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # 43.8 MB on ca22613, 7.6 MB now; one (n, 118) int64 array is 18.9 MB.
    assert peak < pep.size * len(ELEMENTS) * 8, peak
    assert c.fragment_counts.shape[1] <= 8


def test_the_exported_envelope_function_needs_a_batch_sized_by_cells(tmp_path):
    """M2 again: ``fragment_envelope_rows`` called directly on a batch not
    sized by cells built its rows; only the method refused."""
    from constellation.massspec.sweep.fragment_envelope import fragment_envelope_rows

    p = _one("PEPTIDEK")
    b = _batch(p, _bundle(tmp_path, p))
    with pytest.raises(ValueError, match="zero_fills"):
        fragment_envelope_rows(replace(b, sized_for_cells=False))


@pytest.mark.parametrize("formula", ["(H-)2", "([13C2])2H4", "(C!H)2"])
def test_a_malformed_formula_group_is_refused(formula):
    """L (formula groups): ``(H-)2`` read as H₂, ``([13C2])2H4`` as C₄H₄ and
    ``A[Formula:(C!H)2]K`` was modelled; a group is read whole or refused,
    in a formula and in a peptide (by ProForma's grammar or by the formula
    reader)."""
    from constellation.core.chem.composition import parse_formula
    from constellation.core.sequence.proforma import ProFormaError

    with pytest.raises(ValueError):
        parse_formula(formula)
    with pytest.raises((ValueError, ProFormaError)):
        fragment_compositions([_pf(f"A[Formula:{formula}]K")], [0], [B], [0])


def test_the_sweep_says_why_a_selenium_fragment_is_not_modelled(tmp_path):
    """L (reasons): a selenium peptide's fragments are ``isotope_reference``
    in the pure function and were ``no_envelope`` in the sweep."""
    base = _one("PEPTIDEK")
    t = _targets([("M[UNIMOD:162]K", 2), ("PEPTIDEK", 2)])
    t = t.set_column(t.schema.get_field_index("precursor_mz"), "precursor_mz",
                     pa.array([base.precursor_mz[0]] * 2))  # fmt: skip
    p = compile_queries(t, levels=[2], channels=base.settings, derive_precursor_mz=False)
    f = _batch(p, _bundle(tmp_path, base)).fragment_envelope()
    se = f.global_query[f.pair_of()] == 0
    assert se.any() and (f.reason[se] == _reason("isotope_reference")).all()
    assert np.isnan(f.joint[se]).all()


def test_the_co_isolation_share_of_an_unknown_envelope_is_unknown(tmp_path):
    """Purity: a selenium query (envelope M0 alone, not modelled) with M0's
    channel alone read 0.5, not partial; the isotopes it holds beside M0 are
    unknown, so the share is. Gated on M0 alone (``envelope=
    "monoisotopic"``) the share is M0's by design, 0.5 (a control: so it
    was)."""
    from test_massspec_sweep_windows import _COVER, _purity, _two_brackets

    rows = [dict(target_id=0, modified_sequence="M[UNIMOD:162]PEPTIDEK", precursor_charge=2)]
    t = pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)
    for isolation, want in ((Isolation(), None), (Isolation(envelope="monoisotopic"), 0.5)):
        plan = compile_queries(t, levels=[1, 2], channels=_COVER, isolation=isolation)
        x = float(plan.isotopes.mz[plan.isotopes.offsets[0]])
        r = _purity(tmp_path, plan, _two_brackets(plan, [x, x + 5.0], [25.0, 25.0]),
                    name=f"se-{isolation.envelope}")[(0, 2)]  # fmt: skip
        assert r["purity"] == (want if want is None else pytest.approx(want, abs=1e-12)), r


class _ShadowCells:
    name, gated, zero_fills = "sh", False, True
    schema = pa.schema([("isotope", pa.int64()), ("count", pa.int64()), ("exposed", pa.int64()),
                        ("exposed_hits", pa.int64()), ("dense_exposed", pa.float64())])  # fmt: skip
    pick: tuple = ()

    def reduce(self, batch):
        c = batch.cells(2)
        d = batch.dense(2)
        iso = c.channels.isotope[c.channel_index].astype(np.int64)
        keep = np.isin(c.channel_index, self.pick) & (c.shadow_count >= 0)
        # One query, one MS2 scan: the dense view's slot (0, 0).
        dense = d.shadow_exposed.numpy()[0, 0, c.channel[keep]].astype(np.float64)
        return pa.table({"isotope": iso[keep], "count": c.shadow_count[keep], "exposed": c.shadow_exposed[keep],
                         "exposed_hits": c.shadow_exposed_hits[keep], "dense_exposed": dense}, schema=self.schema)


def _own_count(nat: dict, heavy: int, mz: float, charge: int, isotope: int, bottom: int, top: int) -> int:
    """How many of a fragment channel's 40 positions lie on its ion's own
    isotopes, by the independent oracle (``tests/_own_isotope_oracle.py``):
    one the ion can have that its plan places (``bottom..top``) or whose
    mean m/z lies within the position's ±20 ppm."""
    import _own_isotope_oracle as O
    from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, SHADOW_SHIFTS

    return len(O.own_shifts(nat, heavy, mz, charge, isotope, bottom, top, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                            on_spacing=False))  # fmt: skip


def test_an_ion_s_own_isotopes_are_not_its_shadows(tmp_path):
    """M7: with five fragment isotopes, PEPTIDEMK's y8⁺ M0 and M+4 each
    counted the other as background (counts 1 and 1, means 100,000 and
    100). A shadow on the ion's own isotopes, placed or physical (S2), is
    neither a hit nor exposed. Since the second Claude review of §1.3 (F2)
    each is judged at its own mean m/z, which keeps within ±20 ppm of the
    positions to M+14 (9 ppm at M+8, 14 at M+11), and since the PI's floor
    (2026-12-26) none below 10⁻⁶ of its apex is its own: M0 has 34
    positions (M+4..M+9), M+4 37 (M0 placed, M+8, M+9), and a point at M0 − 7
    steps, below what the unlabelled ion can have, is one hit of each (at
    k = −11 of M+4's)."""
    import _own_isotope_oracle as O
    from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING

    p = _one("PEPTIDEMK", n=5)
    ch = p.fragments
    y8 = np.flatnonzero((ch.ion_type == Y) & (ch.position == 0) & (ch.fragment_charge == 1))
    m0, m4 = float(ch.mz[y8[0]]), float(ch.mz[y8[4]])
    nat, heavy = O.fragment_atoms("PEPTIDEMK", "y", 0)
    exposed = [40 - _own_count(nat, heavy, m0, 1, 0, 0, 4), 40 - _own_count(nat, heavy, m4, 1, 4, 0, 4)]
    assert exposed == [34, 37]
    for name, extra, counts in (("own", [], [0, 0]), ("other", [m0 - 7 * MASS_CLUSTER_SPACING], [1, 1])):
        mz = np.array(sorted([m0, m4] + extra))
        scans = [dict(scan=2, level=2, rt=1.0, mz=mz, intensity=np.where(mz == m0, 1e5, 100.0),
                      isolation_lower=np.nan, isolation_upper=np.nan, precursor_mz=p.precursor_mz[0],
                      activation_type="hcd", scan_window_lower=100.0, scan_window_upper=2000.0)]  # fmt: skip
        bundle = write_bundle_manifest(write_bundle(tmp_path, name, scans))
        reducer = _ShadowCells()
        reducer.pick = (y8[0], y8[4])
        t = sweep(bundle, p, SweepSettings(tolerances={2: (20.0, "ppm")}, shadows={2: True}),
                  reducers=[reducer]).table("sh").sort_by("isotope")  # fmt: skip
        assert t["isotope"].to_pylist() == [0, 4]
        assert t["count"].to_pylist() == counts and t["exposed_hits"].to_pylist() == counts, (name, t)
        assert t["exposed"].to_pylist() == exposed and t["dense_exposed"].to_pylist() == [float(x) for x in exposed]
