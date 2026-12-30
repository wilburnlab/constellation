"""The fifth Claude review of ladder-evidence §1.3 (93a741d): each finding
with a test that fails on the code before. The science reviewer's oracle
(``_own_isotope_oracle_f13e``, numpy and math only) is the reference for
the MS1 and MS2 own positions, with isotope offsets down to −6."""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

import _own_isotope_oracle_f13e as F
from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY, QueryPlan
from constellation.massspec.sweep.shadows import SHADOW_SHIFTS, OwnIons, ShadowSettings

B, Y = int(IonType.B), int(IonType.Y)
K8 = "PEPTIDEK[Label:13C(6)15N(2)]"


def _targets(peptides) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _shifts(bits) -> list[int]:
    return [k for j, k in enumerate(SHADOW_SHIFTS) if int(bits) >> j & 1]


def _fresh_vocab(monkeypatch):
    """UNIMOD's tables as the test's own, so registrations end with it."""
    from constellation.core.chem.modifications import UNIMOD

    for name in ("_by_id", "_by_alias", "_by_folded"):
        monkeypatch.setattr(UNIMOD, name, dict(getattr(UNIMOD, name)))
    return UNIMOD


def _bundle(tmp_path, plan: QueryPlan, name: str = "run"):
    """MS1 scans holding every isotope channel, each followed by an MS2 scan
    holding every fragment channel."""
    scans = []
    mz1 = np.sort(plan.isotopes.mz) if plan.isotopes is not None else np.array([500.0])
    m2 = np.sort(plan.fragments.mz) if plan.fragments is not None else None
    for i in range(4):
        scans.append(dict(scan=2 * i + 1, level=1, rt=1.0 + i, mz=mz1, intensity=np.full(mz1.size, 1e4),
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
        if m2 is not None:
            scans.append(dict(scan=2 * i + 2, level=2, rt=1.2 + i, mz=m2, intensity=np.full(m2.size, 500.0),
                              isolation_lower=300.0, isolation_upper=1000.0, precursor_mz=600.0,
                              activation_type="hcd", scan_window_lower=50.0, scan_window_upper=2000.0))  # fmt: skip
    return write_bundle_manifest(write_bundle(tmp_path, name, scans))


def _experimental(caught) -> list:
    return [w for w in caught if issubclass(w.category, ExperimentalWarning)]


_TWO = _targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)])


# ── M-1: where a plan looks is copied and sealed ───────────────────────


def test_m1_plans_made_in_a_loop_keep_their_own_window():
    """M-1: three plans made with one reused buffer all held the last
    window, ``[20, 20]``–``[25, 25]``, verified."""
    plan = compile_queries(_TWO, levels=[1])
    lo, hi, plans = np.empty(2), np.empty(2), []
    for start in (0.0, 10.0, 20.0):
        lo[:] = start
        hi[:] = start + 5.0
        plans.append(plan.with_bounds(rt_lo=lo, rt_hi=hi))
    assert [p.rt_lo.tolist() for p in plans] == [[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]]
    assert [p.rt_hi.tolist() for p in plans] == [[5.0, 5.0], [15.0, 15.0], [25.0, 25.0]]


def test_m1_a_caller_s_writes_after_the_check_do_not_reach_the_plan(tmp_path):
    """M-1: a scan of 2⁴⁰ written after ``with_bounds`` was read back as
    scan 0, verified; ``rt_hi`` set below ``rt_lo`` after the call was
    written and could not be read."""
    plan = compile_queries(_TWO, levels=[1])
    scan, lo, hi = np.array([-1, -1]), np.array([1.0, 2.0]), np.array([5.0, 6.0])
    bounded = plan.with_bounds(rt_lo=lo, rt_hi=hi, assigned_scan=scan)
    scan[0], hi[1] = 2**40, -3.0
    assert bounded.assigned_scan.tolist() == [-1, -1] and bounded.rt_hi.tolist() == [5.0, 6.0]
    bounded.write(tmp_path / "plan")
    assert QueryPlan.read(tmp_path / "plan").rt_hi.tolist() == [5.0, 6.0]
    # The constructor's route (``replace``) copies alike.
    lo2 = np.array([0.0, 0.0])
    other = replace(plan, rt_lo=lo2)
    lo2[0] = 99.0
    assert other.rt_lo.tolist() == [0.0, 0.0]


@pytest.mark.parametrize("field", ["rt_lo", "rt_hi", "assigned_scan", "ms1_rt_lo", "ms1_rt_hi"])
def test_m1_where_fields_are_sealed(field):
    """M-1: ``plan.rt_lo.setflags(write=True)`` was allowed."""
    plan = compile_queries(_TWO, levels=[1]).with_bounds(rt_lo=np.zeros(2), rt_hi=np.full(2, 9.0),
                                                         ms1_rt_lo=np.zeros(2), ms1_rt_hi=np.full(2, 9.0))  # fmt: skip
    values = getattr(plan, field)
    with pytest.raises(ValueError):
        values.setflags(write=True)
    with pytest.raises(ValueError):
        values[0] = 1


# ── L-2: bounds are held to the plan ───────────────────────────────────


@pytest.mark.parametrize("bounds", [
    dict(rt_lo=[0.0], rt_hi=[10.0], assigned_scan=[-1]),
    dict(rt_lo=[0.0] * 3, rt_hi=[10.0] * 3, assigned_scan=[-1] * 3),
    dict(rt_lo=np.array([1 + 2j, 0]), rt_hi=[10.0, 10.0]),
    dict(rt_lo=["0", "1"], rt_hi=[10.0, 10.0]),
    dict(rt_lo=[True, False], rt_hi=[10.0, 10.0]),
    dict(assigned_scan=np.array([None, None])),
])  # fmt: skip
def test_l2_with_bounds_refuses_what_its_plan_cannot_hold(bounds):
    """L-2: one value for 2 queries was verified (``n_queries`` 1, every
    sweep then an ArrowInvalid); complex times lost their imaginary part;
    str and bool times were taken."""
    plan = compile_queries(_TWO, levels=[1])
    with pytest.raises(ValueError):
        plan.with_bounds(**bounds)


def test_l2_a_list_scan_becomes_the_plan_s_own_array():
    """L-2: ``assigned_scan=[-1, -1]`` stayed a list, so a verified plan's
    scan could be changed in place and every sweep and ``write`` failed on
    ``.astype``."""
    plan = compile_queries(_TWO, levels=[1]).with_bounds(assigned_scan=[-1, 3])
    assert isinstance(plan.assigned_scan, np.ndarray) and plan.assigned_scan.dtype.kind == "i"
    assert plan.assigned_scan.tolist() == [-1, 3] and plan.n_queries == 2 and plan.verified


# ── M-2: labelled is the resolved chemistry ────────────────────────────


@pytest.mark.parametrize("seq", [
    "PEPTIDEK[Label:13C(6)15N(2)|INFO:x]", "PEPTIDEK[Label:13C(6)15N(2)|Obs:+8.0142]",
    "PEPTIDEK[INFO:x|Label:13C(6)15N(2)]", "[Label:13C(6)15N(2)|INFO:x]-KPEPTIDE", "[Label:13C(6)15N(2)]-KPEPTIDE",
])  # fmt: skip
def test_m2_a_label_spelled_with_a_pipe_tag_warns_and_is_marked(tmp_path, seq):
    """M-2: ``[Label:13C(6)15N(2)|INFO:x]`` compiled at K8's m/z and its own
    bits moved with the enrichment, yet ``labelled`` was False: no warning
    and no mark. ``[INFO:x|Label:…]`` was read as the INFO tag alone, at the
    unlabelled m/z; an N-terminal label, whose atoms are not its first
    residue's, is warned of though no path models it."""
    plan = compile_queries(_targets([(seq, 2)]), levels=[1])
    k8 = compile_queries(_targets([(K8, 2)]), levels=[1])
    assert plan.labelled
    assert abs(float(plan.precursor_mz[0]) - float(k8.precursor_mz[0])) < 1e-9
    bundle = _bundle(tmp_path, plan)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sweep(bundle, plan, SweepSettings(tolerances={1: (20.0, "ppm")}), reducers=[XicTraceReducer()])
    assert len(_experimental(caught)) == 1
    assert json.loads(r.metadata["xic_trace"][EXPERIMENTAL_KEY])


@pytest.mark.parametrize("seq", ["[Label:13C(6)15N(2)|INFO:x]-PEPTIDEK", "[Label:13C(6)15N(2)]-PEPTIDEK"])
def test_m2_an_n_terminal_label_its_first_residue_cannot_hold_is_refused(seq):
    """M-2's N-terminal cases on a proline since the merge of §2 with §1.3:
    six ¹³C and two ¹⁵N are more than P1 and its N-terminus hold, which core
    refuses (§2's science F5) where §1.3 alone warned of it and compiled it
    at K8's m/z; on a first lysine (above) it compiles and warns."""
    from constellation.core.sequence.protein import ImpossibleCompositionError

    with pytest.raises(ImpossibleCompositionError, match="takes more"):
        compile_queries(_targets([(seq, 2)]), levels=[1])


@pytest.mark.parametrize("seq", ["PEPTIDEK", "PEPTIDEM[Oxidation]K", "PEPTIDEK[INFO:x]", "PEPTIDEK[INFO:x|Oxidation]",
                                 "<[Carbamidomethyl]@C>PEPTCIDEK"])  # fmt: skip
def test_m2_unlabelled_spellings_are_not_labelled(seq):
    """M-2's other side: no heavy atom, no label; nor a bare mass, whose
    atoms are not known (its plan is refused for its envelope, so the
    label test is asked directly)."""
    from constellation.massspec.sweep.queries import _resolves_labels

    assert not compile_queries(_targets([(seq, 2)]), levels=[1]).labelled
    assert not _resolves_labels(pa.array(["PEPTIDEK[+8.014199]", "[+42.0106]-PEPTIDEK"]))


def test_m2_the_label_test_resolves_only_what_can_be_labelled(monkeypatch):
    """M-2's cost: resolving every sequence parsed each label's name with
    the grammar (about 25 ms a sequence; 116 s for 100,000 SILAC
    peptides). Brackets of light modifications, INFO tags and masses are
    not resolved, and a labelled plan stops at its first few."""
    from constellation.massspec.sweep import queries as Q

    calls = []
    real = Q._peptidoform
    monkeypatch.setattr(Q, "_peptidoform", lambda m: calls.append(m) or real(m))
    light = [f"PEPT{'A' * (i % 7)}IDEM[Oxidation]K" for i in range(500)] + ["PEPTIDEK[INFO:x|+8.01]"]
    assert not Q._resolves_labels(pa.array(light)) and calls == []
    heavy = [f"PEPT{'A' * i}IDEK[Label:13C(6)15N(2)]" for i in range(200)]
    assert Q._resolves_labels(pa.array(light + heavy)) and len(calls) <= 16


def test_m2_an_info_tag_before_a_modification_does_not_replace_it():
    """M-2's aside: ProForma 2.0 reads ``[INFO:x|Oxidation]`` as Oxidation
    with a note; it was read as the note alone (no mass)."""
    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.peptide.mz import precursor_mz

    for tagged, plain in (("PEPTIDEM[INFO:x|Oxidation]K", "PEPTIDEM[Oxidation]K"),
                          ("PEPTIDEK[INFO:x|Label:13C(6)15N(2)]", K8)):  # fmt: skip
        a, b = parse_proforma(tagged), parse_proforma(plain)
        assert abs(precursor_mz(a, charge=2) - precursor_mz(b, charge=2)) < 1e-9, tagged


# ── L-1: precursor-major warns and marks as ``sweep`` does ─────────────


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("shadows", [False, True])
def test_l1_sweep_precursor_major_warns_once_and_marks(tmp_path, workers, shadows):
    """L-1: ``sweep_precursor_major`` called directly warned 0, 4 (one a
    unit) or 0 times by shadows and workers, and marked nothing."""
    from constellation.massspec.precursor_major import build_precursor_major
    from constellation.massspec.sweep.precursor_major import sweep_precursor_major

    seqs = [K8, "LVNELTEFAK[Label:13C(6)15N(2)]", "SAMPLER[Label:13C(6)15N(4)]", "VLDEFGHK[Label:13C(6)15N(2)]"]
    plan = compile_queries(_targets([(s, 2) for s in seqs]), levels=[1, 2])
    bundle = _bundle(tmp_path, plan)
    build_precursor_major(bundle)
    settings = SweepSettings(tolerances={1: (20.0, "ppm"), 2: (20.0, "ppm")}, unit_cells=1,
                             shadows={2: ShadowSettings(cells="eligible")} if shadows else None)  # fmt: skip
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sweep_precursor_major(bundle, plan, settings, [XicTraceReducer()], workers, None, None, None)
    assert len(_experimental(caught)) == 1
    assert len(r.parts["xic_trace"]) > 1  # several units, each a plan taken
    assert EXPERIMENTAL_KEY in r.metadata["xic_trace"]


def test_l1_a_pickled_plan_warns_again():
    """L-1's aside: ``_warned`` was pickled, so a plan pickled after its
    warning never warned in a later process."""
    plan = compile_queries(_targets([(K8, 2)]), levels=[1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan.own_positions_at(1, np.arange(plan.isotopes.n), ShadowSettings())
        loaded = pickle.loads(pickle.dumps(plan))
        loaded.own_positions_at(1, np.arange(loaded.isotopes.n), ShadowSettings())
    assert len(_experimental(caught)) == 2


# ── L-3: a source's values are finite shares or refused ────────────────


class _Source:
    ranks = True

    def __init__(self, described, values):
        self.described, self.values = described, values

    def model_losses(self):
        return ()

    def abundance(self, ions):
        v = np.full(ions.mz.size, 0.05)
        v[: len(self.values)] = self.values
        return v

    def describe(self):
        return self.described


@pytest.mark.parametrize("values", [[np.inf, 0.3], [1e308, 1e308]])
@pytest.mark.parametrize("source", ["mine", "library"])
def test_l3_a_source_giving_infinity_is_refused_at_compile(values, source):
    """L-3: ``inf`` (and 1e308, ``inf`` in float32) from a source of any
    name compiled and ran in memory, then failed in workers and on read."""
    with pytest.raises(ValueError, match="abundance"):
        compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2], channels=ChannelSettings(top_fragments=5),
                        fragment_abundance=_Source({"source": source}, values))  # fmt: skip


# ── L-4: losses are held to the settings ───────────────────────────────


@pytest.mark.parametrize("losses", [(), None, ("H2O",)])
def test_l4_loss_channels_the_settings_do_not_make_are_refused(losses):
    """L-4: 78 of 126 channels were losses the edited settings do not make,
    verified, written and read."""
    base = ChannelSettings(neutral_losses=("H2O", "NH3"), fragment_isotopes=3, n_isotopes=3, max_fragment_charge=2)
    plan = compile_queries(_targets([("PEPTIDEKSTEDK", 3), ("LVNELTEFAKR", 3)]), levels=[1, 2], channels=base)
    with pytest.raises(ValueError, match="neutral loss"):
        replace(plan, settings=replace(base, neutral_losses=losses))


# ── L-5: label_enrichment names real heavy isotopes ────────────────────


@pytest.mark.parametrize("kw", [
    dict(label_enrichment={"13c": 0.6}), dict(label_enrichment={"12C": 0.9}),
    dict(label_enrichment={"99C": 0.9}), dict(label_enrichment={"2H": 0.97, "D": 0.5}),
    dict(label_enrichment=[("13C", 0.9), ("13C", 0.5)]), dict(enrichment=5e-324),
    dict(enrichment=0.005), dict(label_enrichment={"13C": 1e-300}),
])  # fmt: skip
def test_l5_enrichments_that_cannot_apply_are_refused(kw):
    """L-5: ``{'13c': 0.6}`` was recorded in the metadata and never applied;
    12C and 99C were taken; ``2H`` and ``D`` collapsed to the last;
    5e-324 overflowed the odds and dropped every lighter form."""
    with pytest.raises(ValueError):
        ShadowSettings(**kw)


def test_l5_the_least_enrichment_applies():
    """The least enrichment taken (0.01) gives finite odds and every form."""
    from constellation.massspec.sweep.shadows import MIN_ENRICHMENT

    plan = compile_queries(_targets([(K8, 2)]), levels=[1])
    at = np.arange(plan.isotopes.n)
    low = [len(_shifts(b)) for b in plan.own_positions_at(1, at, ShadowSettings(enrichment=MIN_ENRICHMENT))]
    assert low == [10, 10, 10]
    assert dict(ShadowSettings(label_enrichment={"D": 0.98}).label_enrichment) == {"2H": 0.98}


# ── L-6: heavy atoms are checked wherever a modification is made ───────


@pytest.mark.parametrize("kw", [
    dict(heavy_atoms={"13C": 6, "15N": 2}, mass_override=float("nan")),
    dict(heavy_atoms={"13C": 6.7, "15N": 2}, mass_override=8.014199),
    dict(heavy_atoms={"13C": "6", "15N": 2}, mass_override=8.014199),
    dict(heavy_atoms={"13C": True}, mass_override=1.003355),
    dict(heavy_atoms={"13C": -6, "15N": -2}, mass_override=-8.014199),
    dict(heavy_atoms={"12C": 6}, mass_override=0.0),
    dict(heavy_atoms={"13C": 0}, mass_override=0.0),
    dict(heavy_atoms={"34S": 1}, mass_override=0.0),
])  # fmt: skip
@pytest.mark.parametrize("route", ["register_custom", "add"])
def test_l6_impossible_heavy_atoms_are_refused_by_every_route(monkeypatch, kw, route):
    """L-6: NaN mass, 6.7, "6", negative counts with nothing removed, ¹²C
    and a zero count passed ``register_custom``; ``UNIMOD.add`` checked
    nothing (³⁴S at ³²S's mass compiled, verified)."""
    from constellation.core.chem.composition import Composition
    from constellation.core.chem.modifications import Modification

    vocab = _fresh_vocab(monkeypatch)
    with pytest.raises(ValueError):
        if route == "register_custom":
            vocab.register_custom("CUSTOM:9", "Nine", Composition.from_formula(""), **kw)
        else:
            vocab.add(Modification(id="CUSTOM:9", name="Nine", delta_composition=Composition.from_formula(""), **kw))


def test_l6_a_heavy_atom_removed_with_its_element_is_kept():
    """UNIMOD:1419 (loss of ammonia, ¹⁵N) removes a ¹⁵N with the N its
    composition loses: kept, as every packaged label (132) is."""
    from constellation.core.chem.modifications import UNIMOD

    assert UNIMOD.get("UNIMOD:1419").heavy_atoms == {"15N": -1}
    assert sum(1 for m in UNIMOD if m.heavy_atoms) == 132


# ── L-7: the chemistry key is kept while the registries are ────────────


def test_l7_the_chemistry_key_is_digested_once_while_the_registries_stand(monkeypatch):
    """L-7: with any custom modification registered, every ``verified``
    and ``take`` digested the whole plan's sequences again (173 and 201 ms
    at 200,000 queries). Kept now, and recomputed on a registration, a
    table swapped for another and a package data change."""
    from constellation.core.chem.composition import Composition
    from constellation.massspec.sweep import queries as Q

    vocab = _fresh_vocab(monkeypatch)
    vocab.register_custom("CUSTOM:77", "Unused", Composition.from_formula("C2H2O"))
    plan = compile_queries(_TWO, levels=[1])
    calls = []
    real = Q.chemistry_data_digest
    monkeypatch.setattr(Q, "chemistry_data_digest", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert plan.verified
    first = len(calls)
    for _ in range(5):
        assert plan.verified
    assert len(calls) == first
    vocab.register_custom("CUSTOM:78", "Other", Composition.from_formula("C3H4O"))
    assert plan.verified and len(calls) == first + 1
    _fresh_vocab(monkeypatch)  # tables swapped for copies
    assert plan.verified and len(calls) == first + 2
    monkeypatch.setattr(Q, "_DATA_DIGEST", "another-package-data")
    assert not plan.verified and len(calls) == first + 3


# ── L-8: the six-field OwnIons is migrated ─────────────────────────────


def test_l8_own_ions_without_natural_tables_keep_their_lighter_forms():
    """L-8: an ``OwnIons`` made as at e29988d (no natural tables) had no
    lighter forms, silently: −4 was its own there and nothing at 93a741d.
    Its natural table is now M0 alone."""
    from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
    from constellation.massspec.sweep.shadows import FORM_KEY, MASS_CLUSTER_SPACING, own_positions

    one = np.array([0])
    ions = OwnIons(np.zeros(1, np.int64), np.array([[0.0, ISOTOPE_MASS_DIFF, 2 * ISOTOPE_MASS_DIFF]]), np.ones((1, 3)),
                   np.zeros(1, np.int64), np.array([0 * FORM_KEY + 4], np.int64),
                   np.array([4 * MASS_CLUSTER_SPACING]))  # fmt: skip
    bits = own_positions(one, one, np.array([2]), np.array([500.0]), np.array([1]), ShadowSettings(own_floor=0.0),
                         lowest=np.array([-4]), highest=np.array([2]), ion=np.array([0]), ions=ions)  # fmt: skip
    assert _shifts(bits[0]) == [-4]
    with pytest.raises(ValueError):
        OwnIons(np.zeros(1, np.int64), np.array([[0.0]]), np.ones((1, 1)), np.zeros(1, np.int64),
                np.array([4], np.int64), np.array([4.0]), natural_share=np.ones((1, 1)))  # fmt: skip


# ── F-1, F-2: a labelled isotope below M0 is floored on its sum ────────


_MS1 = [("PEPTIDEK", 2), (K8, 2), ("LVNELTEFAR[Label:13C(6)15N(4)]", 2), ("[TMT6plex]-PEPTIDEK[TMT6plex]", 2),
        ("[TMTpro]-PEPTIDEK[TMTpro]", 2), ("[TMTpro]-PEPTKIDEK[TMTpro]K[TMTpro]", 3),
        ("PEPTIDEK-[Label:18O(2)]", 1), ("PEPTIDEK-[Label:18O(2)]", 2), ("PEPTIDEM[Delta:S(-1)Se(1)]K", 2),
        ("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2),
        ("M[Delta:S(-1)Se(1)]M[Delta:S(-1)Se(1)]PEPTIDEK[Label:13C(6)15N(2)]", 3),
        ("PEPTIDEK[Dimethyl:2H(4)]", 2), ("[Dimethyl:2H(4)]-PEPTIDEK[Dimethyl:2H(4)]", 2),
        ("YLYEIARRHPYFYAPELLYYANK[Label:13C(6)15N(2)]", 3), ("[TMTpro]-YLYEIARRHPYFYAPELLYYANK[TMTpro]", 4),
        (K8, 1)]  # fmt: skip


@pytest.mark.parametrize("offsets", [(-6, -5, -4, -3, -2, -1, 0, 1, 2), (-4, -3, -2, -1, 0), (-1, 0, 1, 2)])
@pytest.mark.parametrize("floor", [1e-6, 0.0, 1e-4])
def test_f1_f2_ms1_own_positions_are_the_science_oracle_s(offsets, floor):
    """F-1, F-2 at MS1: 16 peptides (SILAC K8 and R10, TMT and TMTpro,
    ¹⁸O(2), dimethyl-d4, selenium with and without a label) against the
    science reviewer's oracle, offsets down to −6. Before: a placed M−4 of
    K8 was its own at 7.3·10⁻⁷ (48 of 144 channels at −6..2 disagreed), and
    the floor was per fine-structure way."""
    bad = []
    for seq, z in _MS1:
        plan = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
        ch = plan.isotopes
        got = plan.own_positions_at(1, np.arange(ch.n), ShadowSettings(own_floor=floor))
        ion = F.precursor(seq)
        comps = F.components(ion)
        m0mz = (F.mono_mass(ion) + z * F.PROTON) / z
        for c in range(ch.n):
            want = F.own_shifts(comps, m0mz, z, float(ch.mz[c]), int(ch.isotope[c]), min(offsets), max(offsets),
                                floor=floor, rule="summed")  # fmt: skip
            if _shifts(got[c]) != sorted(want):
                bad.append((seq, z, int(ch.isotope[c]), _shifts(got[c]), sorted(want)))
    assert bad == []


_MS2 = [(K8, 2), ("LVNELTEFAR[Label:13C(6)15N(4)]", 2), ("[TMTpro]-PEPTIDEK[TMTpro]", 2),
        ("PEPTIDEK-[Label:18O(2)]", 2), ("PEPTIDEM[Delta:S(-1)Se(1)]K", 2), ("M[Delta:S(-1)Se(1)]PEPTIDEK", 2),
        ("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2), ("[Dimethyl:2H(4)]-PEPTIDEK[Dimethyl:2H(4)]", 2),
        ("SAMPLER[Label:13C(6)15N(4)]", 2)]  # fmt: skip


def _j_of(ion):
    P, _ = F.natural_bins(ion)
    ref = F.reference(ion)
    return {b - ref: float(P[b]) for b in range(F.W) if P[b] > 0}


@pytest.mark.parametrize("isolation", ["isotopes", "monoisotopic"])
@pytest.mark.parametrize("floor", [1e-6, 0.0])
def test_f1_f2_ms2_own_positions_are_the_science_oracle_s(isolation, floor):
    """F-1, F-2 at MS2: b and y ions of nine labelled and selenium peptides,
    four fragment isotopes, against the oracle, under both isolations (the
    monoisotopic isolation's natural shares J(j) = P_F(j)·P_C(−j), capped at
    the complement's reference)."""
    mono = isolation == "monoisotopic"
    names = {B: "b", Y: "y"}
    bad = []
    for seq, z in _MS2:
        plan = compile_queries(_targets([(seq, z)]), levels=[2], isolation=Isolation(envelope=isolation),
                               channels=ChannelSettings(fragment_isotopes=4, max_fragment_charge=2))  # fmt: skip
        ch = plan.fragments
        got = plan.own_positions_at(2, np.arange(ch.n), ShadowSettings(own_floor=floor))
        residues, _, _ = F.parse(seq)
        cache = {}
        for c in range(ch.n):
            ty = int(ch.ion_type[c])
            if int(ch.loss[c]) or ty not in names:
                continue
            name, pos, zc, i = names[ty], int(ch.position[c]), int(ch.fragment_charge[c]), int(ch.isotope[c])
            n = pos + 1 if name == "b" else len(residues) - pos - 1
            if (name, pos) not in cache:
                fion, cion = F.fragment(seq, name, n), F.complement(seq, name, n)
                comps = F.components(fion)
                if mono:
                    pf, pc = _j_of(fion), _j_of(cion)
                    J = {j: p * pc.get(-j, 0.0) for j, p in pf.items()}
                    apex = max(J.values())
                    comps = [(x[0], x[1], J.get(x[0], 0.0) / apex, "nat", 1.0, 0) if x[3] == "nat" else x
                             for x in comps]  # fmt: skip
                cache[name, pos] = (fion, cion, comps)
            fion, cion, comps = cache[name, pos]
            m0mz = (F.mono_mass(fion) + zc * F.PROTON) / zc
            want = F.own_shifts(comps, m0mz, zc, float(ch.mz[c]), i, 0, 3, floor=floor, rule="summed",
                                highest=F.reference(cion) if mono else None)  # fmt: skip
            if _shifts(got[c]) != sorted(want):
                bad.append((seq, name, pos, zc, i, _shifts(got[c]), sorted(want)))
    assert bad == []


def test_f1_a_placed_lighter_form_below_the_floor_is_chance():
    """F-1: K8 2+'s M0 owned −4 (7.3·10⁻⁷ of the apex) and −6 (3·10⁻¹¹) when
    the plan placed them, though a placed natural isotope below the floor
    is chance; at a floor of 0 every lighter form is its own."""
    offsets = (-6, -5, -4, -3, -2, -1, 0)
    plan = compile_queries(_targets([(K8, 2)]), levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
    m0 = int(np.flatnonzero(plan.isotopes.isotope == 0)[0])
    assert _shifts(plan.own_positions_at(1, np.array([m0]), ShadowSettings())[0]) == [4, 5, 6, 7, 8]
    assert {-6, -5, -4} <= set(_shifts(plan.own_positions_at(1, np.array([m0]), ShadowSettings(own_floor=0.0))[0]))


@pytest.mark.parametrize(("floor", "own"), [(1e-6, True), (3e-6, False)])
def test_f2_r10_and_tmt6plex_get_one_verdict_at_m_minus_4(floor, own):
    """F-2: R10 2+ (6 ¹³C, 4 ¹⁵N) and TMT6plex×2 2+ (8 ¹³C, 2 ¹⁵N) both lack
    four neutrons at 2.2·10⁻⁶ of the apex; R10's largest way is 9.4·10⁻⁷,
    TMT6plex's 1.17·10⁻⁶, and the verdicts differed (chance, own). Floored
    on the sum, as a natural isotope: the same."""
    verdicts = []
    for seq in ("LVNELTEFAR[Label:13C(6)15N(4)]", "[TMT6plex]-PEPTIDEK[TMT6plex]"):
        plan = compile_queries(_targets([(seq, 2)]), levels=[1])
        m0 = int(np.flatnonzero(plan.isotopes.isotope == 0)[0])
        verdicts.append(-4 in _shifts(plan.own_positions_at(1, np.array([m0]), ShadowSettings(own_floor=floor))[0]))
    assert verdicts == [own, own]


class _Ms2Shadows:
    """Every MS2 cell's shadows, by plan query, scan and channel."""

    name, gated, zero_fills = "sh", False, True
    schema = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()), ("count", pa.int64()),
                        ("exposed", pa.int64()), ("hits", pa.int64())])  # fmt: skip

    def reduce(self, batch):
        c = batch.cells(2)
        keep = c.shadow_count >= 0
        return pa.table({"query": c.global_query[keep], "scan": c.scans.scan[c.row[keep]].astype(np.int64),
                         "channel": c.channel[keep], "count": c.shadow_count[keep],
                         "exposed": c.shadow_exposed[keep], "hits": c.shadow_hits[keep]}, schema=self.schema)  # fmt: skip


@pytest.mark.parametrize("isolation", ["isotopes", "monoisotopic"])
def test_f1_f2_shadows_agree_across_layouts_and_workers(tmp_path, isolation):
    """The summed floor gives the same MS2 shadows scan-major and
    precursor-major, with 1 and 2 workers, on labelled and selenium
    peptides (their positions' own isotopes from ``own_positions``)."""
    from constellation.massspec.precursor_major import build_precursor_major

    seqs = [(K8, 2), ("LVNELTEFAR[Label:13C(6)15N(4)]", 2), ("[TMT6plex]-PEPTIDEK[TMT6plex]", 2),
            ("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2)]  # fmt: skip
    plan = compile_queries(_targets(seqs), levels=[1, 2], isolation=Isolation(envelope=isolation),
                           channels=ChannelSettings(fragment_isotopes=4))  # fmt: skip
    bundle = _bundle(tmp_path, plan)
    build_precursor_major(bundle)
    settings = SweepSettings(tolerances={1: (20.0, "ppm"), 2: (20.0, "ppm")},
                             shadows={2: ShadowSettings(cells="eligible")})  # fmt: skip
    tables = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for layout, workers in (("scan_major", 1), ("scan_major", 2), ("precursor_major", 1), ("precursor_major", 2)):
            r = sweep(bundle, plan, settings, reducers=[_Ms2Shadows()], workers=workers, layout=layout)
            tables.append(r.table("sh").sort_by([("query", "ascending"), ("scan", "ascending"),
                                                 ("channel", "ascending")]))  # fmt: skip
    assert tables[0].num_rows > 0 and pa.compute.sum(tables[0]["count"]).as_py() > 0
    assert all(t.equals(tables[0]) for t in tables[1:])
