"""The sixth Claude review of ladder-evidence §1.3 (a1cb7b0): each finding
with a test that fails on the code before, and pins for what its mutants
showed no test held (T-1)."""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle
import random
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.core.chem.composition import Composition
from constellation.core.chem.elements import ELEMENTS
from constellation.core.chem.modifications import UNIMOD, Modification, ModVocab
from constellation.core.sequence import proforma as P
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep import queries as Q
from constellation.massspec.sweep import shadows as SH
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.shadows import SHADOW_SHIFTS, OwnIons, ShadowSettings

K8 = "PEPTIDEK[Label:13C(6)15N(2)]"


def _targets(peptides) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _shifts(bits) -> list[int]:
    return [k for j, k in enumerate(SHADOW_SHIFTS) if int(bits) >> j & 1]


def _fresh_vocab(monkeypatch):
    """UNIMOD's tables as the test's own, so registrations end with it."""
    for name in ("_by_id", "_by_alias", "_by_folded"):
        monkeypatch.setattr(UNIMOD, name, dict(getattr(UNIMOD, name)))
    return UNIMOD


def _own_ions(plan, settings, level=1):
    """The ``OwnIons`` ``own_positions`` is given for every channel of
    ``level``."""
    got = []
    real = SH.own_positions

    def capture(*args, **kwargs):
        got.append(kwargs["ions"])
        return real(*args, **kwargs)

    channels = plan.channels_for_level(level)
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        mp.setattr(SH, "own_positions", capture)
        plan.own_positions_at(level, np.arange(channels.n), settings)
    assert len(got) == 1
    return got[0]


# ── M-1: a registered modification changed in place is seen ────────────


def test_m1_heavy_atoms_are_read_only():
    """M-1: ``Modification.heavy_atoms`` was a plain dict, so
    ``mod.heavy_atoms["13C"] = 2`` changed a registered label in place,
    past its mass check and unseen by a plan's chemistry key. Read-only now,
    with none as with some, and kept so through pickle and copy."""
    # Copies, so that code that lets them be changed changes no registered
    # modification for the tests after this one.
    k8 = dataclasses.replace(UNIMOD.get("UNIMOD:259"))
    oxidation = dataclasses.replace(UNIMOD.get("Oxidation"))
    with pytest.raises(TypeError):
        k8.heavy_atoms["13C"] = 2
    with pytest.raises(TypeError):
        k8.heavy_atoms.update({"13C": 2})
    with pytest.raises(TypeError):
        del k8.heavy_atoms["13C"]
    with pytest.raises(TypeError):
        oxidation.heavy_atoms["13C"] = 1
    for again in (pickle.loads(pickle.dumps(k8)), copy.deepcopy(k8), copy.copy(k8)):
        assert again == k8 and dict(again.heavy_atoms) == {"13C": 6, "15N": 2}
        with pytest.raises(TypeError):
            again.heavy_atoms["13C"] = 2


def _foo_plan(monkeypatch):
    vocab = _fresh_vocab(monkeypatch)
    mod = vocab.register_custom("CUSTOM:F13G", "Foo", Composition.from_formula("C2H2O"), aliases=("FooAlias",))
    plan = compile_queries(_targets([("PEPTIDEK[FooAlias]", 2), ("PEPTIDEM[FooAlias]K", 2)]), levels=[1, 2])
    assert plan.verified
    return vocab, mod, plan


@pytest.mark.parametrize("change", ["composition", "alias", "entry"])
def test_m1_a_registration_changed_in_place_is_not_the_verified_chemistry(monkeypatch, tmp_path, change):
    """M-1: the chemistry key was kept while counters and table sizes held,
    so a custom composition edited in place (C2H2O to C3H2O), an alias
    re-pointed in ``_by_alias`` or an entry replaced in ``_by_id`` left a
    plan verified, and it was written and read back verified 6 Th off
    (485.74 against 491.74). Not verified now, and refused by ``write``."""
    vocab, mod, plan = _foo_plan(monkeypatch)
    # The tables refuse a write since the seventh Claude review of §1.3
    # (F1, ``RegistryTable``); going around them with ``dict``'s own method
    # is still seen.
    if change == "composition":
        mod.delta_composition.counts[ELEMENTS.index("C")] += 1
    elif change == "alias":
        vocab.register_custom("CUSTOM:F13G_BAR", "Bar", Composition.from_formula("C5"))
        assert plan.verified  # re-keyed under the new registration, still this plan's chemistry
        dict.__setitem__(vocab._by_alias, "FooAlias", "CUSTOM:F13G_BAR")
    else:
        dict.__setitem__(vocab._by_id, mod.id, Modification(id=mod.id, name="Foo", aliases=("FooAlias",),
                                                            delta_composition=Composition.from_formula("C3H4O")))  # fmt: skip
    assert not plan.verified
    with pytest.raises(ValueError, match="not what its queries give"):
        plan.write(tmp_path / "plan")


def test_m1_write_stamps_the_chemistry_it_verified_under(monkeypatch, tmp_path):
    """M-1: ``write`` decided "verified" by the cached key and stamped a
    digest it computed again, one quantity computed two ways. It stamps
    the key it verified under."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1])
    assert plan.verified
    revision, data = plan.__dict__["_verified_key"]
    monkeypatch.setattr(Q, "chemistry_data_digest", lambda *a, **k: "computed-again")
    plan.write(tmp_path / "plan")
    meta = pq.read_schema(tmp_path / "plan" / "channels.parquet").metadata
    assert meta[Q._CHEMISTRY_DATA_KEY] == data.encode()
    assert meta[Q._CHEMISTRY_KEY] == str(revision).encode()


# ── M-2: a label in braces is a label ──────────────────────────────────


@pytest.mark.parametrize("seq", ["{Label:13C(6)15N(2)}PEPTIDEK", "{TMT6plex}PEPTIDEK", "{Dimethyl:2H(4)}PEPTIDEK",
                                 "{UNIMOD:259}PEPTIDEK", "{Label:13C(6)15N(2)|INFO:x}PEPTIDEK"])  # fmt: skip
def test_m2_a_labile_label_warns_and_is_marked(tmp_path, seq):
    """M-2: the prefilter and the candidate scan saw only ``[`` and ``<``,
    so a labile label took the label envelopes with no warning and no
    mark."""
    plan = compile_queries(_targets([(seq, 2)]), levels=[1])
    assert plan.labelled
    scans = [dict(scan=1, level=1, rt=1.0, mz=np.sort(plan.isotopes.mz), intensity=np.full(plan.isotopes.n, 1e4),
                  scan_window_lower=100.0, scan_window_upper=2000.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "run", scans))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = sweep(bundle, plan, SweepSettings(tolerances={1: (20.0, "ppm")}), reducers=[XicTraceReducer()])
    assert len([w for w in caught if issubclass(w.category, ExperimentalWarning)]) == 1
    assert json.loads(r.metadata["xic_trace"][Q.EXPERIMENTAL_KEY])


@pytest.mark.parametrize("seq", ["{Oxidation}PEPTIDEK", "{Glycan:Hex}PEPTIDEK", "{+15.995}PEPTIDEK"])
def test_m2_a_light_labile_modification_is_not_labelled(seq):
    assert not Q._resolves_labels(pa.array([seq]))


# ── L-1, E-3: what cannot name heavy atoms is not parsed to say so ──────


_LIGHT = ["PEPTIDEK[Formula:HPO3]", "PEPTIDEN[Glycan:Hex]K", "PEPTIDEN[glycan:HexNAc(2)]K", "PEPTIDEM[U:Oxidation]K",
          "PEPTIDEM[u:Oxidation]K", "PEPTIDEM[M:Oxidation]K", "PEPTIDEM[MOD:00719]K", "PEPTIDEM[RESID:AA0581]K",
          "PEPTIDEM[U:+15.995]K", "PEPTIDEM[Oxidation#g1]K", "PEPT[Phospho#g1]IDES[#g1]K",
          "PEPTIDEM[Oxidation|INFO:x]K", "{Formula:HPO3}PEPTIDEK"]  # fmt: skip


def test_l1_e3_light_spellings_are_not_candidates(monkeypatch):
    """L-1, E-3: a formula, a glycan, a CV-prefixed name (``U:``, ``M:``),
    a PSI-MOD accession and a group label were candidates, every sequence
    parsed by the grammar (8–9 ms each: about 15 minutes for 100,000 on
    every sweep of a plan read from disk), where the old check stripped
    ``U:`` and ``M:``. None is now, and none is parsed."""
    assert Q._label_candidates(_LIGHT) == []
    calls = []
    monkeypatch.setattr(Q, "_peptidoform", lambda m: calls.append(m))
    assert not Q._resolves_labels(pa.array(_LIGHT * 3))
    assert calls == []


@pytest.mark.parametrize("seq", ["PEPTIDEK[U:Label:13C(6)15N(2)]", "PEPTIDEK[u:TMT6plex]", "PEPTIDEK[UNIMOD:259#g1]",
                                 "PEPTIDEK[Formula:[13C2]H4]", "PEPTIDEK[INFO:x|Label:13C(6)15N(2)]",
                                 "PEPTIDEK[Unknown_mod]"])  # fmt: skip
def test_l1_e3_what_can_name_heavy_atoms_stays_a_candidate(seq):
    """What can resolve to heavy atoms, or names what the vocabulary does
    not know, stays a candidate for the resolution to decide."""
    assert Q._label_candidates([seq]) == [seq]


@pytest.mark.parametrize("seq", ["PEPTIDEK[U:Label:13C(6)15N(2)]", "PEPTIDEK[m:TMT6plex]"])
def test_e3_a_cv_prefixed_label_is_labelled(seq):
    plan = compile_queries(_targets([(seq, 2)]), levels=[1])
    assert plan.labelled


# ── L-2: a tiny floor ───────────────────────────────────────────────────


@pytest.mark.parametrize("level", [1, 2])
def test_l2_a_floor_whose_product_with_the_tail_underflows(level):
    """L-2: ``log(floor * FORM_TAIL)`` raised "math domain error" for a
    floor below about 4.9·10⁻³¹⁵, which ``ShadowSettings`` accepts. The
    logs are summed now, and the floor acts as the least positive one."""
    plan = compile_queries(_targets([(K8, 2)]), levels=[level], channels=ChannelSettings(fragment_isotopes=2))
    n = plan.channels_for_level(level).n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        tiny = plan.own_positions_at(level, np.arange(n), ShadowSettings(own_floor=5e-324))
        small = plan.own_positions_at(level, np.arange(n), ShadowSettings(own_floor=1e-300))
    np.testing.assert_array_equal(tiny, small)


# ── L-3: one definition of a heavy isotope ──────────────────────────────


def _se_label(mass_number: int) -> Modification:
    se = ELEMENTS["Se"]
    return Modification(id=f"CUSTOM:{mass_number}Se", name=f"{mass_number}Se", delta_composition=Composition.from_formula("Se"),
                        mass_override=se.isotope_mass(mass_number), heavy_atoms={f"{mass_number}Se": 1})  # fmt: skip


@pytest.mark.parametrize("label", ["80Se", "56Fe", "12C", "32S"])
def test_l3_an_enrichment_of_a_monoisotopic_isotope_is_refused(label):
    """L-3: ``label_enrichment`` refused only an element's lightest
    isotope, so ⁸⁰Se and ⁵⁶Fe enrichments were taken that no label can
    carry (``Modification`` refuses them)."""
    with pytest.raises(ValueError, match="heavy isotope"):
        ShadowSettings(label_enrichment={label: 0.9})


@pytest.mark.parametrize("mass_number", [74, 76, 78])
def test_l3_a_label_lighter_than_the_monoisotopic_isotope_is_refused(mass_number):
    """L-3: ``Modification`` refused only the monoisotopic isotope, so ⁷⁴Se
    (and ⁵⁴Fe) labels were taken whose enrichment ``label_enrichment``
    could not set. Neither takes one now."""
    with pytest.raises(ValueError, match="heavier than Se's monoisotopic"):
        _se_label(mass_number)
    with pytest.raises(ValueError, match="heavy isotope"):
        ShadowSettings(label_enrichment={f"{mass_number}Se": 0.9})


def test_l3_a_heavier_isotope_is_heavy_for_both():
    assert dict(_se_label(82).heavy_atoms) == {"82Se": 1}
    assert dict(ShadowSettings(label_enrichment={"82Se": 0.9, "57Fe": 0.8, "34S": 0.95}).label_enrichment) == {
        "82Se": 0.9, "57Fe": 0.8, "34S": 0.95}
    assert ELEMENTS["Se"].is_heavy_isotope(82) and not ELEMENTS["Se"].is_heavy_isotope(80)
    assert not ELEMENTS["Se"].is_heavy_isotope(79) and ELEMENTS["H"].is_heavy_isotope(2)


# ── L-4: a vocabulary's counts are the constructor's to judge ───────────


@pytest.mark.parametrize("count", [6.7, "6", 6.0, True])
def test_l4_a_vocabulary_s_heavy_atom_counts_are_not_truncated(count):
    """L-4: ``ModVocab._from_doc`` ran ``int()`` over the counts first, so
    ``{"13C": 6.7}`` loaded as 6, and "6" and 6.0 as 6, all of which the
    constructor refuses."""
    rec = {"id": "CUSTOM:L4", "name": "L4", "delta_composition": {"C": 0}, "mass_override": 6.020129,
           "heavy_atoms": {"13C": count}}  # fmt: skip
    with pytest.raises(ValueError, match="not a whole number"):
        ModVocab._from_doc({"modifications": [rec]})
    rec["heavy_atoms"] = {"13C": 6}
    assert dict(ModVocab._from_doc({"modifications": [rec]}).get("CUSTOM:L4").heavy_atoms) == {"13C": 6}


# ── L-5: a group label on any entry of a bracket ────────────────────────


@pytest.mark.parametrize("seq", ["PEPTIDES[INFO:x#g1|Phospho]K[#g1]", "PEPTIDES[Phospho|INFO:x#g1]K[#g1]"])
def test_l5_a_group_label_on_an_info_entry_is_kept(seq):
    """L-5: the label was taken from the primary entry alone, so once the
    INFO tag stopped being primary ``[INFO:x#g1|Phospho]`` became a definite
    phospho on S, ``K[#g1]`` dangling."""
    p = P.parse_proforma(seq)
    (mod,) = p.residue_mods[7]
    assert mod.group_id == "g1" and mod.mod.name == "Phospho"
    assert P.format_proforma(p) == "PEPTIDES[Phospho#g1]K[#g1]"


def test_l5_the_primary_entry_s_label_comes_first():
    (mod,) = P.parse_proforma("PEPTIDES[INFO:x#g2|Phospho#g1]K[#g1]").residue_mods[7]
    assert mod.group_id == "g1"


# ── E-1: a lighter form's natural tables are as wide as it can lack ─────


@pytest.mark.parametrize("seq, z, most", [(K8, 2, 8), ("LVNELTEFAR[Label:13C(6)15N(4)]", 2, 10),
                                          ("[TMTpro]-PEPTKIDEK[TMTpro]K[TMTpro]", 3, 27)])  # fmt: skip
def test_e1_the_lighter_forms_natural_tables_stop_at_the_label(seq, z, most):
    """E-1: the natural tables a lighter form is convolved with were
    computed to the ion's whole natural reach past the deepest shift (some
    464 bins a tryptic ion, at a cost quadratic in it: 78 % of a labelled
    ask, and 76.9 ms a query on a SILAC search space). A way lacks at most
    the ion's own labelled neutrons, so the tables stop there."""
    plan = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=(-6, -5, -4, -3,
                                                                                                         -2, -1, 0, 1, 2)))  # fmt: skip
    ions = _own_ions(plan, ShadowSettings(own_floor=1e-6))
    assert (ions.forms >= 0).all()
    assert 0 < ions.natural_offset.shape[1] <= most


_LOW = [(K8, 2), ("LVNELTEFAR[Label:13C(6)15N(4)]", 2), ("PEPTIDEK-[Label:18O(2)]", 1),
        ("[Dimethyl:2H(4)]-PEPTIDEK[Dimethyl:2H(4)]", 2), ("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2),
        # One ¹⁸O, alone: its (way −1, all labelled neutrons lacking)
        # component is what ``labelled − 2`` drops (the eighth Claude review
        # of §1.3, T-1: the edit to M+3 alone never killed that mutant).
        ("PEPTIDEK-[Label:18O(1)]", 2)]  # fmt: skip


@pytest.mark.parametrize("enrichment", [0.5, 0.02])
@pytest.mark.parametrize("floor", [1e-6, 0.0])
def test_e1_low_enrichments_are_the_oracle_s(enrichment, floor):
    """E-1's bound is tight: at a low enrichment a way lacking all of an
    ion's labelled neutrons is above the floor, and its component at the
    last natural bin the tables now hold (``labelled − 1``) lies at M−1.
    The MS1 own positions agree with the science reviewer's oracle there
    (the review-5 oracle tests ran at 97 and 99 %, where one bin fewer gave
    the same bits)."""
    import _own_isotope_oracle_f13e as F

    # To M+3, so a shift of −4 asks M−1, where the component the cap keeps
    # lies (the seventh Claude review of §1.3, T-1: to M+2 it was never asked).
    offsets = (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3)
    bad = []
    for seq, z in _LOW:
        plan = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
        ch = plan.isotopes
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            got = plan.own_positions_at(1, np.arange(ch.n), ShadowSettings(own_floor=floor, enrichment=enrichment))
        ion = F.precursor(seq)
        comps = F.components(ion, enrichment=enrichment)
        m0mz = (F.mono_mass(ion) + z * F.PROTON) / z
        for c in range(ch.n):
            want = F.own_shifts(comps, m0mz, z, float(ch.mz[c]), int(ch.isotope[c]), min(offsets), max(offsets),
                                floor=floor, rule="summed")  # fmt: skip
            if _shifts(got[c]) != sorted(want):
                bad.append((seq, z, int(ch.isotope[c]), _shifts(got[c]), sorted(want)))
    assert bad == []


# ── E-2: a name with element counts takes the fast path ─────────────────


def _corpus() -> list[str]:
    random.seed(1)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    out = []
    for _ in range(400):
        s = "".join(random.choice(aa) for _ in range(random.randint(6, 30)))
        lab = random.choice(["K[Label:13C(6)15N(2)]", "R[Label:13C(6)15N(4)]", "K[Label:13C(6)]", "K[Dimethyl:2H(4)]",
                             "R[Label:13C(6)15N(4)]/2", "K[Label:18O(2)]", "R[Label:2H(4)13C(6)]"])  # fmt: skip
        extra = random.choice(["", "M[Oxidation]", "M[Delta:S(-1)Se(1)]", "C[UNIMOD:4]", "S[+79.966]"])
        k = random.randint(0, len(s))
        s = s[:k] + extra + s[k:] + lab
        if random.random() < 0.2:
            s = "[Acetyl]-" + s
        if random.random() < 0.1:
            s = "<15N>" + s
        out.append(s)
    # Every case that must go to the grammar or be read as it reads it.
    out += ["PEPTIDEK[U:Label:13C(6)15N(2)]", "PEPTIDEK[INFO:x|Label:13C(6)15N(2)]", "PEPTIDEK[Formula:C2H4]",
            "PEPTIDEK[label:13c(6)]", "PEPTIDEK[UNIMOD:13C(6)]", "PEPTIDEK[Obs:13C(6)]", "PEPTIDEK[m:13C(6)]",
            "PEPTIDEK[MOD:13C(6)]", "PEPTIDEK[Formula:13C(6)]", "PEPTIDEK[Glycan:Hex(1)]", "PEPTIDEK[Info:13C(6)]",
            "PEPTIDEK[Label:13C(06)]", "PEPTIDEK[Label:13C(+6)]", "PEPTIDEK[Label:13C6]", "PEPTIDEK[Label:13C(6) ]",
            "{Label:13C(6)15N(2)}PEPTIDEK", "PEPTIDEK[Label:13C(6)#g1]", "PEPT[Label:13C(6)#g1]IDEK[#g1]",
            "PEPTIDEK[Label:13C(6)15N(2)]-[Amidated]", "[Label:13C(6)]-PEPTIDEK", "PEPTIDEK[Label:13C(6)|INFO:x]",
            "PEPTIDEK[INFO:x#g1|Label:13C(6)]", "<[Label:13C(6)15N(2)]@K>PEPTIDEK", "PEPTIDEK[Label:13C(6)]/2[+2Na+]",
            "pepTIDEK[Label:13C(6)]", "PEPTIDEK[Label:13C(6)][Oxidation]", "PEPTIDEK[Label:13C(-6)]",
            "PEPTIDEK[Delta:H(2)C(2)]", "PEPTIDEK[X:13C(6)]", "PEPTIDEK[gno:13C(6)]"]  # fmt: skip
    return out


def test_e2_the_fast_path_is_the_grammar_s_reading():
    """E-2: a name followed by element counts went to the grammar at about
    10 ms a sequence (3,000 SILAC targets compiled in 30.1 s). The fast path
    reads it now, and gives exactly the grammar's result or defers to it,
    on the review's 404-string corpus widened with braces, group labels,
    INFO tags, every reserved prefix and the spellings the grammar reads
    otherwise."""
    corpus = _corpus()
    fast = 0
    for s in corpus:
        try:
            want = P._parse_with_grammar(s)
        except Exception as e:  # noqa: BLE001 (the fast path must not read what the grammar refuses)
            want = type(e)
        got = P._parse_simple(s)
        if got is not None:
            fast += 1
            assert got == want, s
            P._validate(got)
    assert fast >= 400
    for reserved in ("U", "m", "MOD", "UNIMOD", "Obs", "Formula", "Glycan", "INFO", "gno", "X"):
        assert P._parse_simple(f"PEPTIDEK[{reserved}:13C(6)]") is None


def test_e2_a_label_name_compiles_without_the_grammar(monkeypatch):
    calls = []
    real = P._parse_with_grammar
    monkeypatch.setattr(P, "_parse_with_grammar", lambda s: calls.append(s) or real(s))
    seqs = [(f"PEPTIDE{'ACDEFGH'[i % 7]}K[Label:13C(6)15N(2)]", 2) for i in range(7)]
    seqs += [("LVNELTEFAR[Label:13C(6)15N(4)]", 2), ("PEPTIDEK[Dimethyl:2H(4)]", 2)]
    plan = compile_queries(_targets(seqs), levels=[1, 2])
    assert plan.labelled and calls == []


# ── T-1: pins the mutants showed missing ───────────────────────────────


def test_t1_form_tail_is_one_billionth_of_the_floor():
    """``FORM_TAIL``: ways are kept down to 10⁻⁹ of the floor. K8's way
    lacking five ¹³C, 6.3·10⁻¹⁰ of the labelled form, is below 10⁻³ of a
    10⁻⁶ floor and kept."""
    assert Q.FORM_TAIL == 1e-9
    plan = compile_queries(_targets([(K8, 2)]), levels=[1])
    ratio = _own_ions(plan, ShadowSettings(own_floor=1e-6)).form_ratio
    assert ratio.min() >= 1e-6 * Q.FORM_TAIL and (ratio < 1e-6 * 1e-3).any()


def test_t1_a_way_is_cut_only_once_whole():
    """A way is cut at the tail only once whole: K8 at ¹³C 99.9 % and ¹⁵N
    2 % lacks all six ¹³C at 10⁻¹⁸ of the labelled form, and both ¹⁵N then
    multiply it by 49² to 2.4·10⁻¹⁵, above the 10⁻¹⁵ tail of a 10⁻⁶ floor:
    that way (eight neutrons) is kept."""
    plan = compile_queries(_targets([(K8, 2)]), levels=[1])
    ions = _own_ions(plan, ShadowSettings(own_floor=1e-6, label_enrichment={"13C": 0.999, "15N": 0.02}))
    steps = ions.form_steps % SH.FORM_KEY
    assert 8 in steps.tolist()
    assert ions.form_ratio[steps == 8][0] == pytest.approx((1e-3 / 0.999) ** 6 * 49.0**2, rel=1e-6)


def test_t1_a_migrated_own_ions_holds_its_form_at_its_whole_share():
    """L-8's migration gives an ``OwnIons`` without natural tables its M0
    at all of its natural share, so a form at its ratio 1 is its own under
    a floor of 0.6 (the review-5 test ran at floor 0 alone)."""
    from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
    from constellation.massspec.sweep.shadows import FORM_KEY, MASS_CLUSTER_SPACING, own_positions

    one = np.array([0])
    ions = OwnIons(np.zeros(1, np.int64), np.array([[0.0, ISOTOPE_MASS_DIFF, 2 * ISOTOPE_MASS_DIFF]]), np.ones((1, 3)),
                   np.zeros(1, np.int64), np.array([0 * FORM_KEY + 4], np.int64),
                   np.array([4 * MASS_CLUSTER_SPACING]))  # fmt: skip
    assert ions.natural_share[0, 0] == 1.0
    bits = own_positions(one, one, np.array([2]), np.array([500.0]), np.array([1]), ShadowSettings(own_floor=0.6),
                         lowest=np.array([-4]), highest=np.array([2]), ion=np.array([0]), ions=ions)  # fmt: skip
    assert _shifts(bits[0]) == [-4]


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
def test_t1_shadows_agree_across_layouts_and_workers_fanned_out(tmp_path, isolation):
    """The review-5 parity test ran as one part with two workers, so the
    claim across worker counts was untested. Small shards, units, batches
    and blocks fan it out to several parts on every route; the tables
    agree."""
    from constellation.massspec.precursor_major import build_precursor_major

    seqs = [(K8, 2), ("LVNELTEFAR[Label:13C(6)15N(4)]", 2), ("[TMT6plex]-PEPTIDEK[TMT6plex]", 2),
            ("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2)]  # fmt: skip
    plan = compile_queries(_targets(seqs), levels=[1, 2], isolation=Isolation(envelope=isolation),
                           channels=ChannelSettings(fragment_isotopes=4))  # fmt: skip
    scans = []
    mz1, m2 = np.sort(plan.isotopes.mz), np.sort(plan.fragments.mz)
    for i in range(4):
        scans.append(dict(scan=2 * i + 1, level=1, rt=1.0 + i, mz=mz1, intensity=np.full(mz1.size, 1e4),
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
        scans.append(dict(scan=2 * i + 2, level=2, rt=1.2 + i, mz=m2, intensity=np.full(m2.size, 500.0),
                          isolation_lower=300.0, isolation_upper=1000.0, precursor_mz=600.0,
                          activation_type="hcd", scan_window_lower=50.0, scan_window_upper=2000.0))  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "run", scans))
    build_precursor_major(bundle)
    settings = SweepSettings(tolerances={1: (20.0, "ppm"), 2: (20.0, "ppm")}, shadows={2: ShadowSettings(cells="eligible")},
                             shard_rows=40, unit_cells=60, batch_cells=80, reduce_rows=300, block_rows=5)  # fmt: skip
    tables, fanned = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for layout, workers in (("scan_major", 1), ("scan_major", 2), ("precursor_major", 1), ("precursor_major", 2)):
            extra = dict(workers=workers, work_dir=tmp_path / f"w-{layout}-{workers}") if workers > 1 else {}
            r = sweep(bundle, plan, settings, reducers=[_Ms2Shadows()], layout=layout, **extra)
            if workers > 1:
                fanned.append(max(len(v) for v in (r.parts or {}).values()) if r.parts else 0)
            tables.append(r.table("sh").sort_by([("query", "ascending"), ("scan", "ascending"),
                                                 ("channel", "ascending")]))  # fmt: skip
    assert min(fanned) > 1
    assert tables[0].num_rows > 0 and pa.compute.sum(tables[0]["count"]).as_py() > 0
    assert all(t.equals(tables[0]) for t in tables[1:])
