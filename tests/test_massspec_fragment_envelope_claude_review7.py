"""The seventh Claude review of ladder-evidence §1.3 (8042aa1): each finding
with a test that fails on the code before, and pins for what its mutants
showed no test held (T-1, T-2)."""

from __future__ import annotations

import dataclasses
import math
import pickle
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.core.chem.composition import Composition
from constellation.core.chem.elements import ELEMENTS
from constellation.core.chem.modifications import UNIMOD, Modification, ModVocab
from constellation.core.sequence import proforma as P
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.neutral_losses import LOSS_REGISTRY
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep import queries as Q
from constellation.massspec.sweep.shadows import SHADOW_SHIFTS, ShadowSettings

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


def _custom(vocab, i, *, heavy=None, formula="C2H2O"):
    comp = Composition.from_formula(formula)
    mass = None
    if heavy:
        mass = comp.mass + sum(n * (ELEMENTS[s].isotope_mass(int(a)) - ELEMENTS[s].monoisotopic_mass)
                               for (a, s), n in ((P.parse_isotope_label(k), v) for k, v in heavy.items()))  # fmt: skip
    return vocab.register_custom(f"CUSTOM:R7_{i}", f"R7Name{i}", comp, aliases=(f"R7a{i}",), mass_override=mass,
                                 heavy_atoms=heavy)  # fmt: skip


# ── X-1: the chemistry check costs a few lookups a registration ────────


def test_x1_a_take_serialises_no_registration_again(monkeypatch):
    """X-1: every ``verified`` and ``take`` serialised every custom
    registration (its formula from its counts, its placements, its names,
    as JSON): 0.35 ms each, 9.2 s of a 27.7 s precursor-major sweep with 50
    registered. Counted here: with 50 registered and the plan naming five,
    20 takes serialise none again, and nothing serialises them all."""
    vocab = _fresh_vocab(monkeypatch)
    for i in range(50):
        _custom(vocab, i)
    plan = compile_queries(_targets([(f"PEPTIDE{'ACDEFGH'[i % 7]}K[R7a{i % 5}]", 2) for i in range(40)]), levels=[1])
    assert plan.verified
    plan.take(np.arange(10))  # the first take serialises what it names
    formulas = []
    real_formula = Composition.formula
    monkeypatch.setattr(Composition, "formula", property(lambda c: formulas.append(1) or real_formula.fget(c)))
    whole = []
    real = Q._custom_chemistry

    def counted(modified_sequences=None, loss_ids=None):
        if modified_sequences is None:
            whole.append(1)
        return real(modified_sequences, loss_ids)

    monkeypatch.setattr(Q, "_custom_chemistry", counted)
    for _ in range(20):
        unit = plan.take(np.arange(10))
        assert unit.verified and plan.verified
    assert whole == [] and len(formulas) <= 5


@pytest.mark.parametrize("change", ["composition", "alias", "entry", "entry sharing its composition", "public alias"])
def test_x1_the_stamps_still_see_every_change(monkeypatch, change):
    """X-1's stamps catch what the serialised registrations caught (M-1):
    a custom composition edited in place, a custom name re-pointed or a
    custom entry replaced by going around the guarded tables, and a
    packaged alias re-bound by a registration."""
    vocab = _fresh_vocab(monkeypatch)
    mod = _custom(vocab, 0)
    plan = compile_queries(_targets([("PEPTIDEK[R7a0]", 2), ("PEPTIDEM[Oxidation]K", 2)]), levels=[1])
    assert plan.verified
    if change == "composition":
        mod.delta_composition.counts[ELEMENTS.index("C")] += 1
    elif change == "alias":
        _custom(vocab, 1, formula="C5")
        assert plan.verified
        dict.__setitem__(vocab._by_alias, "R7a0", "CUSTOM:R7_1")
    elif change == "entry":
        dict.__setitem__(vocab._by_id, mod.id, Modification(id=mod.id, name=mod.name, aliases=mod.aliases,
                                                            delta_composition=Composition.from_formula("C3H4O")))  # fmt: skip
    elif change == "entry sharing its composition":
        # one put in its place holding the same composition object, which
        # only the entry's own identity tells apart
        mass = mod.delta_composition.mass + 1.0
        dict.__setitem__(vocab._by_id, mod.id, dataclasses.replace(mod, mass_override=mass))
    else:
        vocab.register_custom("CUSTOM:R7_OX", "R7Ox", Composition.from_formula("O2"), aliases=("Oxidation",))
    assert not plan.verified


# ── F1: a registry's tables are written by its add alone ──────────────


_WRITES = {
    "setitem": lambda t, k, v: t.__setitem__(k, v),
    "delitem": lambda t, k, v: t.__delitem__(k),
    "pop": lambda t, k, v: t.pop(k),
    "popitem": lambda t, k, v: t.popitem(),
    "setdefault": lambda t, k, v: t.setdefault(k + "_new", v),
    "update": lambda t, k, v: t.update({k: v}),
    "ior": lambda t, k, v: t.__ior__({k: v}),
    "clear": lambda t, k, v: t.clear(),
}


@pytest.mark.parametrize("how", sorted(_WRITES))
@pytest.mark.parametrize("table, key, value", [("_by_alias", "Oxidation", "UNIMOD:21"),
                                               ("_by_id", "UNIMOD:35", None),
                                               ("_by_folded", "oxidation", "UNIMOD:21")])  # fmt: skip
def test_f1_the_vocabulary_s_tables_refuse_writes(monkeypatch, how, table, key, value):
    """F1: the chemistry key digested custom registrations only, so
    ``UNIMOD._by_alias["Oxidation"] = "UNIMOD:21"`` (or a packaged entry
    replaced in ``_by_id``) left a plan of ``PEPTIDEM[Oxidation]K``
    verified, written and read back 32 Th off. The tables refuse it."""
    vocab = _fresh_vocab(monkeypatch)
    t = getattr(vocab, table)
    if value is None:
        value = Modification(id="UNIMOD:35", name="Oxidation", delta_composition=Composition.from_formula("O2"))
    before = dict(t)
    with pytest.raises(TypeError, match="tables"):
        _WRITES[how](t, key, value)
    assert dict(t) == before


def test_f1_the_loss_registry_s_table_refuses_writes(monkeypatch):
    monkeypatch.setattr(LOSS_REGISTRY, "_by_id", dict(LOSS_REGISTRY._by_id))
    some = next(iter(LOSS_REGISTRY))
    with pytest.raises(TypeError, match="tables"):
        LOSS_REGISTRY._by_id[some.id] = some
    with pytest.raises(TypeError, match="tables"):
        LOSS_REGISTRY._by_id.pop(some.id)


def test_f1_a_vocabulary_still_registers_and_pickles():
    """Pin: ``add`` writes its tables; a vocabulary and its tables pickle
    as themselves, and a subset is a vocabulary of its own."""
    vocab = ModVocab()
    mod = vocab.register_custom("CUSTOM:R7_P", "R7P", Composition.from_formula("C2H2O"), aliases=("R7p",))
    assert vocab.get("R7p") is mod and vocab.get("r7p") is mod
    again = pickle.loads(pickle.dumps(vocab))
    assert again.get("R7p") == mod and type(again._by_alias).__name__ == "RegistryTable"
    with pytest.raises(TypeError):
        again._by_alias["R7p"] = "x"
    assert UNIMOD.subset(["Oxidation"]).get("Oxidation").id == "UNIMOD:35"


# ── F2 / N-2: heavy atoms cannot be changed in place ─────────────────


_HEAVY_WRITES = {
    "__init__": lambda h: h.__init__({"13C": 2}),
    "dict.__init__": lambda h: dict.__init__(h, {"13C": 2}),
    "dict.__setitem__": lambda h: dict.__setitem__(h, "13C", 2),
    "dict.update": lambda h: dict.update(h, {"13C": 2}),
    "dict.clear": lambda h: dict.clear(h),
    "setitem": lambda h: h.__setitem__("13C", 2),
    "update": lambda h: h.update({"13C": 2}),
    "clear": lambda h: h.clear(),
    "pop": lambda h: h.pop("13C"),
    "setdefault": lambda h: h.setdefault("2H", 1),
    "ior": lambda h: h.__ior__({"13C": 2}),
}


@pytest.mark.parametrize("how", sorted(_HEAVY_WRITES))
def test_f2_heavy_atoms_cannot_be_changed_in_place(monkeypatch, how):
    """F2 / N-2: ``HeavyAtoms`` was a dict subclass, so ``__init__`` and
    ``dict``'s own methods still wrote it: ``k8.heavy_atoms.__init__(
    {"13C": 2, "15N": 2})`` changed the packaged SILAC lysine (M0 0.6183
    against the plan's 0.6455), the plan still verified."""
    vocab = _fresh_vocab(monkeypatch)
    mod = _custom(vocab, 0, heavy={"13C": 4})
    with pytest.raises(TypeError):
        _HEAVY_WRITES[how](mod.heavy_atoms)
    assert dict(mod.heavy_atoms) == {"13C": 4}


def test_f2_heavy_atoms_read_as_a_mapping():
    """Pin: equal to a dict of the same items, read, iterated, copied and
    pickled as themselves."""
    h = UNIMOD.get("UNIMOD:259").heavy_atoms
    assert h == {"13C": 6, "15N": 2} and dict(h) == {"13C": 6, "15N": 2} and len(h) == 2 and "13C" in h
    assert sorted(h.items()) == [("13C", 6), ("15N", 2)]
    assert pickle.loads(pickle.dumps(h)) == h and repr(h) == repr({"13C": 6, "15N": 2})


# ── F3: unpickling runs the constructor's checks ──────────────────────


def _with_plain_heavy_atoms(mod, heavy):
    object.__setattr__(mod, "heavy_atoms", dict(heavy))
    return mod


def test_f3_an_unpickled_modification_is_read_only():
    """F3: the dataclass's ``__setstate__`` set the fields without
    ``__post_init__``, so a pickle holding a plain dict (one from before
    ``HeavyAtoms``, or made by hand) came back mutable and unchecked."""
    vocab = ModVocab()
    mod = _custom(vocab, 0, heavy={"13C": 2})
    back = pickle.loads(pickle.dumps(_with_plain_heavy_atoms(mod, {"13C": 2})))
    assert type(back.heavy_atoms).__name__ == "HeavyAtoms"
    with pytest.raises(TypeError):
        back.heavy_atoms["13C"] = 3


def test_f3_an_unpickled_modification_is_checked():
    vocab = ModVocab()
    mod = _custom(vocab, 0, heavy={"13C": 2})
    data = pickle.dumps(_with_plain_heavy_atoms(mod, {"13C": 5}))  # its mass carries two
    with pytest.raises(ValueError, match="mass"):
        pickle.loads(data)


# ── F4: the fast path takes no more terminal modifications than the grammar ──


_TERMINAL_MODS = ["Acetyl", "Amidated", "UNIMOD:1", "+42.011", "Label:13C(6)", "Dimethyl:2H(4)", "-17.03"]


def _terminal_shapes() -> list[str]:
    out = []
    for m in _TERMINAL_MODS:
        for n in (3, 4):
            out += [f"[{m}]" * n + "-PEPTIDEK", "PEPTIDEK-" + f"[{m}]" * n, f"[{m}]" * n + "-PEPTIDEK/2"]
    out += ["[Acetyl][Label:13C(6)][Acetyl]-PEPTIDEK", "PEPTIDEK-[Amidated][Amidated][Label:18O(2)]",
            "[Acetyl][Acetyl][Acetyl]-PEPTIDEK-[Amidated]", "[+42.011][Acetyl][UNIMOD:1]-PEPTIDEK[Oxidation]",
            "<13C>[Acetyl][Acetyl][Acetyl]-PEPTIDEK", "PEPTIDEK[Label:13C(6)15N(2)]-[Amidated][Amidated][Amidated]"]  # fmt: skip
    return out


@pytest.mark.parametrize("s", _terminal_shapes())
def test_f4_three_terminal_modifications_are_the_grammar_s_to_refuse(s):
    """F4: the fast path read any number of terminal modifications, where
    the grammar takes at most two (``nterm: mod_or_label mod_or_label?``):
    42 of 236 fast reads on the boundaries review's corpus were strings the
    grammar refuses, among them ``[Label:13C(6)]`` three times, which the
    sixth review's change began to read. It defers, and the string is
    refused."""
    with pytest.raises(Exception) as grammar:  # noqa: PT011 (the grammar's own error, whatever it is)
        P._parse_with_grammar(s)
    assert P._parse_simple(s) is None
    with pytest.raises(type(grammar.value)):
        P.parse_proforma(s)


def _boundaries_corpus() -> list[str]:
    """The boundaries review's hostile corpus (``e2_fuzz.py``, seed 7):
    names, element counts and shapes, triple termini among them."""
    import random

    rng = random.Random(7)
    names = ["Label", "label", "LABEL", "Dimethyl", "Delta", "Foo_x-1", "UU", "Un", "Unimodx", "Infox", "OBSx", "Xl",
             "B", "U", "u", "M", "m", "R", "r", "X", "x", "G", "g", "Obs", "obs", "OBS", "UNIMOD", "Unimod", "MOD", "Mod",
             "RESID", "Resid", "XLMOD", "xlmod", "GNO", "gno", "Formula", "formula", "Glycan", "glycan", "INFO", "Info",
             "info", "C", "N", "H", "z", "Z"]  # fmt: skip
    counts = ["13C(6)", "15N(2)", "2H(4)", "18O(2)", "13C(6)15N(2)", "13C(6)13C(1)", "C(-1)", "S(-1)Se(1)", "13C(0)",
              "13C(-0)", "13C(06)", "13C(-06)", "Xx(1)", "99Zz(3)", "0C(1)", "13C(99999999999999999999)", "D(4)", "T(1)",
              "Hex(1)", "He(1)", "13c(6)", "13C(6) ", " 13C(6)", "13C(+6)", "13C()", "13C(6)(1)", "Se(1)", "82Se(1)",
              "57Fe(2)", "1", "01", "z2", "Z(2)", "Zn(2)", "13C(6)#g1", "13C(6)|Oxidation", "[13C(6)]", "13C(6)]", "13C(6",
              "13C(1.5)"]  # fmt: skip
    shapes = ["PEPTIDEK[{m}]", "[{m}]-PEPTIDEK", "PEPTIDEK-[{m}]", "PEPTIDEK[{m}]/2", "PEPTIDEK[{m}]/0",
              "PEPTIDEK[{m}]/02", "<13C>PEPTIDEK[{m}]", "<D>PEPTIDEK[{m}]", "PEPTIDEK[{m}][Oxidation]",
              "PEPTIDEK[{m}][{m}]", "[{m}][{m}]-PEPTIDEK", "[{m}][{m}][{m}]-PEPTIDEK", "PEPTIDEK-[{m}][{m}][{m}]",
              "pepTIDEK[{m}]", "PEPTIDEK[{m}]//PEPTIDEK", "PEPTIDEK[{m}]+PEPTIDEK", "{{{m}}}PEPTIDEK",
              "PEPTIDEK[{m}#g1]", "PEPTIDEK[{m}]?", "[{m}]?PEPTIDEK", "K[{m}]", "[{m}]-K-[{m}]", "PEPTIDE(K)[{m}]",
              "PEPTIDEK[{m}]/2[+H+]", "PEPTIDEK[{m}]/-2", "PEPTIDEK[[{m}]]", "<[{m}]@K>PEPTIDEK",
              "PEPTIDEK[{m}|INFO:x]", "PEPTIDEK[INFO:x|{m}]", "(>n)PEPTIDEK[{m}]"]  # fmt: skip
    corpus = set()
    for n in names:
        for c in counts:
            corpus.add(rng.choice(shapes).format(m=f"{n}:{c}"))
    for _ in range(600):
        corpus.add(rng.choice(shapes).format(m=f"{rng.choice(names)}:{rng.choice(counts)}"))
    for m in _TERMINAL_MODS:
        corpus.update(s.replace("{m}", m) for s in shapes if s.count("{m}") >= 3)
    return sorted(corpus)


def test_f4_the_boundaries_corpus_is_the_grammar_s():
    """F4: on the boundaries review's corpus the fast path read 236
    strings, 42 of them three terminal modifications the grammar refuses.
    Every string it reads now is the grammar's reading."""
    fast = 0
    for s in _boundaries_corpus():
        got = P._parse_simple(s)
        if got is None:
            continue
        fast += 1
        try:
            want = P._parse_with_grammar(s)
        except Exception as e:  # noqa: BLE001 (the fast path must not read what the grammar refuses)
            want = type(e)
        assert got == want, s
    assert fast >= 150


@pytest.mark.parametrize("s", ["[Acetyl][Acetyl]-PEPTIDEK", "PEPTIDEK-[Amidated][Label:18O(2)]",
                               "[Label:13C(6)]-PEPTIDEK-[Amidated]"])  # fmt: skip
def test_f4_two_terminal_modifications_are_still_read_fast(s):
    """Pin: two on a terminus are the grammar's reading, taken fast."""
    assert P._parse_simple(s) == P._parse_with_grammar(s)


# ── F5: heavy-atom counts fit what stores them ────────────────────────


@pytest.mark.parametrize("count", [2**31, 2**32 + 6, 2**63, -(2**31) - 1])
def test_f5_a_count_beyond_int32_is_refused(count):
    """F5: a ¹³C count of 2³² + 6 was taken (its precursor at m/z 2.15·10⁹)
    and counted as 6 in ``heavy_atom_compositions``' int32; 2³¹ became
    −2³¹; 2⁶³ raised ``OverflowError``. Refused by the constructor, so by
    ``register_custom`` and a vocabulary file alike."""
    comp = Composition.from_formula("H2")
    # A mass the atoms carry, so that only the bound refuses it (the eighth
    # Claude review of §1.3, T-2: a mass of 1.0 was refused by the mass
    # check before any bound, at 8042aa1 too).
    mass = comp.mass + count * (ELEMENTS["C"].isotope_mass(13) - ELEMENTS["C"].monoisotopic_mass)
    with pytest.raises(ValueError, match="more than"):
        Modification(id="CUSTOM:R7_BIG", name="Big", delta_composition=comp, heavy_atoms={"13C": count},
                     mass_override=mass)  # fmt: skip
    doc = {"modifications": [{"id": "CUSTOM:R7_BIG", "delta_composition": {"H": 2}, "mass_override": mass,
                              "heavy_atoms": {"13C": count}}]}  # fmt: skip
    with pytest.raises(ValueError, match="more than"):
        ModVocab._from_doc(doc)


# ── F6: a mass number is a whole number ──────────────────────────────


@pytest.mark.parametrize("value", [13.9, "13", True, math.nan, math.inf, None, 13.5, np.float64(13.2)])
def test_f6_what_names_no_isotope_is_not_heavy(value):
    """F6: ``int()`` made 13.9 and ``"13"`` a heavy ¹³C and ``True`` mass
    number 1, while ``isotope_mass`` has no isotope of them; NaN raised. One
    definition: none of them is a heavy isotope."""
    assert ELEMENTS["C"].is_heavy_isotope(value) is False


@pytest.mark.parametrize("value, heavy", [(13, True), (13.0, True), (np.int64(13), True), (12, False),
                                          (np.float32(15), False)])  # fmt: skip
def test_f6_a_whole_mass_number_is_judged(value, heavy):
    """Pin: a whole mass number, of any numeric type, is judged."""
    assert ELEMENTS["C"].is_heavy_isotope(value) is heavy


# ── N-1: a global label is held to the same definition ────────────────


@pytest.mark.parametrize("seq", ["<74Se>PEPTIDEK", "<54Fe>PEPTIDEK", "<6Li>PEPTIDEK",
                                 "<74Se>PEPTIDEM[Delta:S(-1)Se(1)]K"])  # fmt: skip
def test_n1_a_global_label_lighter_than_monoisotopic_is_refused(seq):
    """N-1: a global label was not held to ``Element.is_heavy_isotope``:
    ``<74Se>`` was taken, its unlabelled atoms heavier than it, which no
    lighter form models. Refused, as a modification of it is."""
    with pytest.raises(ValueError, match="not heavier than"):
        compile_queries(_targets([(seq, 2)]), levels=[1])


def test_n1_a_depleted_global_label_is_refused():
    """N-1: ``<12C>PEPTIDEK`` took the label path with no warning; since
    the eighth Claude review of §1.3 (S-1) a depleted label is refused, in
    core, until the follow-up PR that models a label as reweighted natural
    abundance: it was modelled as 100 % pure whatever the enrichment."""
    with pytest.raises(ValueError, match="not heavier than"):
        compile_queries(_targets([("<12C>PEPTIDEK", 2)]), levels=[1],
                        channels=ChannelSettings(isotope_offsets=(0, 1, 2)))  # fmt: skip


def test_n1_heavy_and_unlabelled_plans_are_as_they_were():
    """Pin: ``<13C>`` still compiles and warns; a plain plan warns of
    nothing."""
    plan = compile_queries(_targets([("<13C>PEPTIDEK", 2)]), levels=[1])
    with pytest.warns(ExperimentalWarning):
        plan.own_positions_at(1, np.arange(plan.isotopes.n), ShadowSettings())
    plain = compile_queries(_targets([("PEPTIDEK", 2), ("PEPTIDEM[Oxidation]K", 2)]), levels=[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        plain.own_positions_at(1, np.arange(plain.isotopes.n), ShadowSettings())


# ── T-1: the lighter-form cap is the exact bound ─────────────────────


def test_t1_a_single_ion_s_m_minus_1_is_the_oracle_s(monkeypatch):
    """T-1: the cap ``labelled − 1`` was thought one bin wider than needed
    (the mutant ``labelled − 2`` survived), but no test asked M−1 of an ion
    alone. A single ¹⁸O's lighter form lacking both neutrons has its one
    component at natural bin 1 (M−1); ``PEPTIDEK-[UNIMOD:258]`` 2+ at
    isotopes 0..3 asks it (3 − 4), and the oracle owns it."""
    import _own_isotope_oracle_f13e as F

    seq, z, offsets = "PEPTIDEK-[UNIMOD:258]", 2, (0, 1, 2, 3)
    plan = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
    ch = plan.isotopes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        got = plan.own_positions_at(1, np.arange(ch.n), ShadowSettings())
    monkeypatch.setitem(F.MODS, "Label:18O(1)", ("", {"18O": 1}))
    ion = F.precursor("PEPTIDEK-[Label:18O(1)]")
    comps = F.components(ion)
    m0mz = (F.mono_mass(ion) + z * F.PROTON) / z
    for c in range(ch.n):
        want = F.own_shifts(comps, m0mz, z, float(ch.mz[c]), int(ch.isotope[c]), min(offsets), max(offsets),
                            rule="summed")  # fmt: skip
        assert _shifts(got[c]) == sorted(want), int(ch.isotope[c])
    assert -4 in _shifts(got[list(ch.isotope).index(3)])  # M−1 is its own


def test_t1_an_ion_s_bits_do_not_depend_on_its_plan():
    """T-1: under the narrower cap a fragment of ``W[UNIMOD:995]CFCTSR``
    (¹⁵N₂ on W) lost an own bit alone (111 → 110) and kept it beside a K8,
    whose row widened the tables for both. Its bits are the same either
    way, and there are 111 of its isotopes (438 with its own water and
    ammonia losses since the PI's decision of 2026-12-27)."""
    settings = dict(levels=[2], channels=ChannelSettings(fragment_isotopes=4, max_fragment_charge=1))
    alone = compile_queries(_targets([("W[UNIMOD:995]CFCTSR", 2)]), **settings)
    both = compile_queries(_targets([("W[UNIMOD:995]CFCTSR", 2), (K8, 2)]), **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        a = alone.own_positions_at(2, np.arange(alone.fragments.n), ShadowSettings())
        b = both.own_positions_at(2, np.arange(alone.fragments.n), ShadowSettings())
    assert np.array_equal(a, b)
    assert sum(bin(int(x)).count("1") for x in a) == 438


# ── T-2: the chemistry revision ──────────────────────────────────────


def test_t2_the_chemistry_revision_is_5():
    """T-2: the revision is what refuses a plan of chemistry since changed,
    and reverting it left every test passing. 5: a global label lighter
    than its element's monoisotopic isotope and a terminus of three
    modifications are refused (this review); 4: a group label on any entry
    of a bracket (the sixth)."""
    assert Q.CHEMISTRY_REVISION >= 5  # 6 since the eighth Claude review (review 8 pins it)


@pytest.mark.parametrize("revision", [3, 4])
def test_t2_a_plan_of_an_earlier_revision_is_refused(tmp_path, revision):
    """T-2: a plan written under revision 3 (where ``PEPTIDES[INFO:x#g1|
    Phospho]K`` compiled at MS2 with a definite phospho) or 4 (where
    ``<74Se>`` and three terminal modifications compiled) is compiled
    again, not read."""
    plan = compile_queries(_targets([("PEPTIDES[Phospho]K", 2)]), levels=[1])
    plan.write(tmp_path / "plan")
    path = tmp_path / "plan" / "channels.parquet"
    table = pq.read_table(path)
    meta = dict(table.schema.metadata)
    meta[Q._CHEMISTRY_KEY] = str(revision).encode()
    pq.write_table(table.replace_schema_metadata(meta), path)
    with pytest.raises(ValueError, match="revision"):
        Q.QueryPlan.read(tmp_path / "plan")


def test_t2_a_group_label_on_an_info_entry_is_refused_at_ms2():
    """T-2 / decision 65: ``PEPTIDES[INFO:x#g1|Phospho]K``, the group
    written once on a non-primary entry, compiled at MS2 under revision 3
    with the phospho definite; its group is kept now, and an ambiguity
    group is refused at MS2."""
    with pytest.raises(ValueError, match="group"):
        compile_queries(_targets([("PEPTIDES[INFO:x#g1|Phospho]K", 2)]), levels=[2])
