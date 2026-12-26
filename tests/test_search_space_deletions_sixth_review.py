"""The third Claude review of ladder-evidence §2's fifth fix round
(2026-12-26, at ``8fce7ad``; boundaries and science + execution, under
``/var/tmp/ladder-review/claude/s2c-*.md``): a test per finding (the plan's
"§2 after the third Claude review of the fifth fix round").

Each fails on ``8fce7ad`` except those marked ``pin`` in their comment: they
hold behaviour that was right there and that a mutation of the last round's
fixes would break (the science reviewer's surviving mutants, F4).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from test_search_space_deletions_second_review import build, cli

from constellation.core.sequence.proforma import ModRef, parse_proforma
from constellation.core.sequence.protein import (
    ImpossibleCompositionError,
    peptide_composition,
    peptide_mass,
    peptide_masses,
    refuse_impossible_composition,
)
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import (
    check_family_population,
    family_strings,
    peptide_families,
    population_fingerprint,
    stamp_families,
)
from constellation.massspec.library.library import assign_ids
from constellation.massspec.library.search_space import (
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    build_search_space,
    check_rule,
    count_search_space,
)
from constellation.massspec.peptide.channels import ChannelSettings, fragment_channels
from constellation.massspec.peptide.ions import fragment_ladder, fragment_ladder_arrays_batch

# Independent of the package's tables: AME2020 masses.
H, N, O, S, C = 1.00782503207, 14.0030740048, 15.99491461956, 31.97207100, 12.0
GLY = 2 * C + 3 * H + N + O
WATER = 2 * H + O


def peptides(*modseqs: str):
    return assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])


def mass(modseq: str) -> float:
    return peptide_mass(parse_proforma(modseq))


def _settings(*rules: ModRule, **kw) -> SearchSpaceSettings:
    return SearchSpaceSettings(digestion=Digestion(missed_cleavages=0, min_length=5, excise_initiator_met=False),
                               charges=(2,), min_mz=0, max_mz=1e6, rules=rules, **kw)  # fmt: skip


def _fasta(tmp_path, *sequences: str):
    path = tmp_path / "p.fa"
    path.write_text("".join(f">{chr(65 + i)}\n{seq}\n" for i, seq in enumerate(sequences)))
    return path


# ── boundaries F1, science F9: a rule placing what no site holds ─────────

_NO_MOLECULE = "takes more atoms than the site holds"


@pytest.mark.parametrize("text", ["UNIMOD:1971@D", "UNIMOD:1971@*", "UNIMOD:1971"])
def test_a_rule_placing_what_its_site_cannot_hold_is_refused_at_parse(text):
    # Fe3 H-7 O on a D (which holds 5 H): 8fce7ad parsed it, then build and
    # count aborted mid-way on the first such peptide
    with pytest.raises(ValueError, match=_NO_MOLECULE):
        ModRule.parse(text, "variable")


def test_a_rule_placing_what_its_site_holds_is_kept():
    # pin: an E holds 7 H
    assert ModRule.parse("UNIMOD:1971@E", "variable").sites == ("E",)


def test_build_and_count_refuse_such_a_rule_before_they_start(tmp_path):
    fasta = _fasta(tmp_path, "PEPTIDEKAGDLLSEAFR")
    rule = ModRule("UNIMOD:1971", ("D",))
    with pytest.raises(ValueError, match=_NO_MOLECULE):
        check_rule(rule)
    for run in (build_search_space, count_search_space):
        with pytest.raises(ValueError, match=_NO_MOLECULE):
            run([fasta], _settings(rule))


def test_the_cli_refuses_such_a_rule_and_never_resumes_it(tmp_path, monkeypatch, capsys):
    # A space an older code made with the rule (simulated here by making it
    # with the check off) is never taken as built: the rule is refused
    # before the resume key is read (8fce7ad said "already built").
    import constellation.core.sequence.protein as protein
    import constellation.massspec.library.search_space as ss

    fasta = _fasta(tmp_path, "PEPTIDEKAGELLSEAFR")
    out = tmp_path / "space"
    argv = ("--fasta", str(fasta), "-o", str(out), "--min-mz", "0", "--variable", "UNIMOD:1971@D")
    with monkeypatch.context() as m:
        m.setattr(ss, "_impossible", lambda *a, **k: None, raising=False)
        m.setattr(protein, "refuse_impossible_composition", lambda *a, **k: None)
        assert cli(*argv) == 0
    assert (out / "_SUCCESS").exists()
    capsys.readouterr()
    with pytest.raises((ValueError, SystemExit)) as info:
        code = cli(*argv, "--resume")
        raise SystemExit(code)
    text = capsys.readouterr()
    assert "already built" not in text.out + text.err
    assert info.type is ValueError or info.value.code != 0


def test_two_rules_that_together_take_more_than_a_terminal_residue_holds_are_refused():
    # The a-ion and the proline's oxidation both take the C-terminal
    # proline's carbonyl: no molecule; refused when the settings are made,
    # not mid-build. (This test's first pair, Met-loss with Dethiomethyl on
    # the methionine it removes, is a rule set since the fourth Claude
    # review of §2: the removed residue takes its modifications with it.)
    with pytest.raises(ValueError, match="together place"):
        SearchSpaceSettings(rules=(ModRule.parse("UNIMOD:140@C-term", "variable"),
                                   ModRule.parse("UNIMOD:360@P", "variable")))  # fmt: skip
    # pin: each alone
    SearchSpaceSettings(rules=(ModRule.parse("UNIMOD:140@C-term", "variable"),))
    SearchSpaceSettings(rules=(ModRule.parse("UNIMOD:360@P", "variable"),))


# ── science F1: a terminal residue is judged with its terminal group ─────


@pytest.mark.parametrize(
    ("residue", "terminal", "expected"),
    [("PEPTIDEGG[UNIMOD:822]", "PEPTIDEGG-[UNIMOD:822]", 855.397412),
     ("PEPTIDEG[Formula:O-2]", "PEPTIDEG-[Formula:O-2]", 824.391599),
     ("G[Formula:H-4]PEPTIDEK", "[Formula:H-4]-GPEPTIDEK", 980.445091)],
)  # fmt: skip
def test_a_terminal_residues_modification_may_take_its_terminus_atoms(residue, terminal, expected):
    # Gly-loss+Amide off Gly-COOH, two O off a C-terminal glycine, four H off
    # an N-terminal one: 8fce7ad refused the residue spelling of each
    assert mass(residue) == pytest.approx(expected, abs=1e-6)
    assert mass(terminal) == pytest.approx(expected, abs=1e-6)


def test_both_spellings_of_glycine_amidation_have_one_ladder():
    a = fragment_ladder_arrays_batch([parse_proforma("PEPTIDEGG[UNIMOD:822]")])
    b = fragment_ladder_arrays_batch([parse_proforma("PEPTIDEGG-[UNIMOD:822]")])
    assert np.allclose(np.sort(a.mz[np.isfinite(a.mz)]), np.sort(b.mz[np.isfinite(b.mz)]), atol=1e-6)


# ── boundaries F3, science F6: a group and a range are held by their sites ──


@pytest.mark.parametrize(
    "modseq",
    ["(AA)[UNIMOD:368]CK", "(AA)[Formula:S-1]CK", "AA[UNIMOD:368#g1]A[#g1]CK", "T[UNIMOD:368#g1]K[#g1]MDEK",
     "A[UNIMOD:368#g1]A[#g1]CDEK", "(AA)[Formula:S-1]CDEK"],
)  # fmt: skip
def test_no_site_of_a_group_or_range_holds_it(modseq):
    # Cys->Dha on alanines (or a threonine and a lysine); the chain's sulfur
    # is a residue no group member or range residue is
    with pytest.raises(ImpossibleCompositionError, match="its (group|range)"):
        mass(modseq)
    with pytest.raises(ImpossibleCompositionError):
        peptide_composition(parse_proforma(modseq))


@pytest.mark.parametrize("modseq", ["A[UNIMOD:368#g1]C[#g1]DEK", "(AC)[UNIMOD:368]K", "[UNIMOD:368]?AACK"])
def test_a_group_or_range_one_of_whose_sites_holds_it_is_a_molecule(modseq):
    # pin
    assert np.isfinite(mass(modseq))


def test_a_cross_link_groups_sites_are_pooled():
    # pin: a link's atoms may come from either end; from both fails on
    # 8fce7ad, whose grammar read Formula:S-2#XL1 as a name (science F7)
    assert np.isfinite(mass("AC[UNIMOD:368#XL1]DEK[#XL1]"))
    assert mass("AC[Formula:S-2#XL1]DEC[#XL1]K") == pytest.approx(mass("ACDECK") - 2 * S, abs=1e-6)


def test_a_group_member_holds_what_its_own_modifications_leave():
    # (pin; fails on 8fce7ad on its message only, which judged the
    # group by the chain): the placed Dha took C2's sulfur; A3 has none
    with pytest.raises(ImpossibleCompositionError, match="every site of its group #g1"):
        mass("AC[UNIMOD:368][UNIMOD:368#g1]A[#g1]DEK")
    assert np.isfinite(mass("AC[UNIMOD:368]C[UNIMOD:368#g1]A[#g1]DEK"))


def test_two_groups_on_one_member_are_compared_with_the_chain():
    # (pin): each group alone fits on C2, both do not: one sulfur in
    # the chain
    with pytest.raises(ImpossibleCompositionError, match="its chain"):
        mass("AC[UNIMOD:368#g1][UNIMOD:368#g2]A[#g1][#g2]DEK")
    assert np.isfinite(mass("AC[UNIMOD:368#g1]C[UNIMOD:368#g2]A[#g1][#g2]DEK"))


def test_a_batch_judges_each_range_by_its_residues():
    # a range's verdict is keyed by its residues
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\).*range"):
        peptide_masses([parse_proforma("(AC)[Formula:S-1]DEK"), parse_proforma("(AA)[Formula:S-1]CK")])


def test_a_fixed_terminal_modification_takes_from_its_terminal_group():
    # (pin; fails on 8fce7ad on its message only)
    with pytest.raises(ImpossibleCompositionError, match="residue A1 and its N-terminus"):
        mass("<[Formula:S-1]@N-term>ACDEK")
    with pytest.raises(ImpossibleCompositionError, match="residue K5 and its C-terminus"):
        mass("<[Formula:S-1]@C-term>ACDEK")
    assert mass("<[Formula:S-1]@N-term>CADEK") == pytest.approx(mass("CADEK") - S, abs=1e-6)


# ── boundaries Info I2: the public check refuses as the masses do ────────


@pytest.mark.parametrize(
    ("modseq", "error"),
    [("PEPK//KR", NotImplementedError), ("PEPTIDEK[Glycan:Hex1]", NotImplementedError)],
)
def test_the_public_check_refuses_what_the_masses_refuse(modseq, error):
    # several chains were an AttributeError; the glycan is a pin
    p = parse_proforma(modseq)
    with pytest.raises(error):
        peptide_mass(p)
    with pytest.raises(error):
        refuse_impossible_composition(p)


def test_the_public_check_refuses_an_index_out_of_range_with_its_message():
    p = parse_proforma("AC[UNIMOD:368]DEK")
    bad = replace(p, residue_mods={9: p.residue_mods[1]})
    with pytest.raises(IndexError, match="out of range for length-5 peptide"):
        refuse_impossible_composition(bad)


# ── boundaries F4, science F2: one ambiguity, one localization family ────


def test_the_two_writings_of_one_ambiguity_share_a_localization_family():
    a = "<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1]PEK"
    b = "<[Carbamidomethyl]@C>EMEVTC[#g1]SC[Oxidation#g1]PEK"
    identity, localization, _ = family_strings(peptides(a, b))
    assert identity[0] == identity[1]
    assert localization[0] == localization[1]
    assert mass(a) == pytest.approx(mass(b), abs=1e-9)


def test_a_group_over_different_residues_keeps_its_written_member():
    # pin (decision 46): a group over S and C under fixed CAM@C changes mass
    # with the member written, so its writings are not one form
    a = "<[Carbamidomethyl]@C>EMEVTS[Phospho#g1]C[#g1]PEK"
    b = "<[Carbamidomethyl]@C>EMEVTS[#g1]C[Phospho#g1]PEK"
    assert mass(a) != pytest.approx(mass(b), abs=1e-3)
    identity, _, _ = family_strings(peptides(a, b))
    assert identity[0] != identity[1]


def test_a_group_whose_member_holds_another_modification_keeps_its_written_member():
    # pin: C8's methyl keeps carbamidomethyl off it, so the oxidation on C6
    # or on C8 leaves carbamidomethyl on C8 or C6 alone: two molecules
    a = "<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1][Methyl]PEK"
    b = "<[Carbamidomethyl]@C>EMEVTC[#g1]SC[Oxidation#g1][Methyl]PEK"
    assert mass(a) != pytest.approx(mass(b), abs=1e-3)
    identity, _, _ = family_strings(peptides(a, b))
    assert identity[0] != identity[1]


# ── science F5: heavy atoms are counted apart from light ones ────────────


@pytest.mark.parametrize(
    "modseq",
    ["G[Label:13C(6)]GGK", "K[Label:13C(6)][Label:13C(6)]GGK", "PEPTIDEK-[Label:18O(2)][Label:18O(2)]",
     "[UNIMOD:1419]-CAPTSGG", "<[Label:13C(6)]@G>GGK", "G[Label:13C(6)]GN[Deamidated]K"],
)  # fmt: skip
def test_a_heavy_atom_no_site_has_is_not_taken_or_made(modseq):
    # six heavy carbons on a two-carbon glycine; twelve on a lysine; four 18O
    # on a carboxyl; a 15N lost from a chain that holds none (0.997 Da off
    # the composition the package reports); 8fce7ad gave each a mass
    with pytest.raises(ImpossibleCompositionError):
        mass(modseq)
    with pytest.raises(ImpossibleCompositionError):
        fragment_ladder(parse_proforma(modseq))


@pytest.mark.parametrize(
    "modseq", ["K[Label:13C(6)]GGK", "PEPTIDEK-[Label:18O(2)]", "<15N>[UNIMOD:1419]-CAPTSGG", "AK[Label:13C(6)15N(2)]"]
)
def test_a_heavy_atom_a_site_has_is_taken_or_made(modseq):
    # pin
    assert np.isfinite(mass(modseq))


def test_a_labelled_chain_holds_no_light_atoms_of_its_label():
    # pin: the public check (check_rule's) refuses a 13C6 label on a <13C>
    # chain by its atoms; the masses refuse it as a double label first
    with pytest.raises(ImpossibleCompositionError, match="light C"):
        refuse_impossible_composition(parse_proforma("<13C>GK[Label:13C(6)]G"))
    refuse_impossible_composition(parse_proforma("<15N>GK[Label:13C(6)]G"))


def test_the_label_state_is_part_of_a_batch_verdict():
    labelled, light = parse_proforma("<15N>[UNIMOD:1419]-CAPTSGG"), parse_proforma("[UNIMOD:1419]-CAPTSGG")
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        peptide_masses([labelled, light])
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 0\)"):
        peptide_masses([light, labelled])


def test_a_light_search_space_does_not_lose_a_15n_it_has_none_of(tmp_path):
    fasta = _fasta(tmp_path, "CAPTSGGKPEPTIDEK")
    rule = ModRule.parse("UNIMOD:1419", "variable")  # lenient: some label state holds it
    with pytest.raises(ValueError, match=_NO_MOLECULE):
        build_search_space([fasta], _settings(rule))
    lib = build_search_space([fasta], _settings(rule, labels=(("A", ("15N",)),)))
    forms = lib.peptides.column("modified_sequence").to_pylist()
    assert any("[UNIMOD:1419]-C" in f for f in forms)


# ── science F4: the last round's surviving mutants ───────────────────────


def test_a_batch_judges_each_site_by_its_modifications():
    # A13 (pin): the verdict a batch keeps is keyed by the site's modifications
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        peptide_masses([parse_proforma("AC[UNIMOD:368]DEK"), parse_proforma("ACC[UNIMOD:368][UNIMOD:368]DEK")])


def test_a_batch_judges_each_chain_by_its_residues():
    # A14 (pin): an unknown position's verdict is keyed by the chain
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        peptide_masses([parse_proforma("[UNIMOD:368]^2?ACCDEK"), parse_proforma("[UNIMOD:368]^2?ACDEK")])


def test_a_batch_judges_each_terminus_by_its_residue():
    # A15 (pin): a terminal group's verdict is keyed by its residue
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        peptide_masses([parse_proforma("[Formula:S-1]-CADEK"), parse_proforma("[Formula:S-1]-ACDEK")])
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        peptide_masses([parse_proforma("ACDEC-[Formula:S-1]"), parse_proforma("ACDEK-[Formula:S-1]")])


def test_the_termini_hold_their_h_and_oh():
    # A8, A9, A11 (pins): the C-terminal group holds an O and the residue's
    # atoms, the N-terminal one an H
    assert mass("PEPTIDEGGG-[UNIMOD:822]") == pytest.approx(855.397412 + GLY, abs=1e-6)
    assert mass("[Formula:H-4]-GPEPK") == pytest.approx(mass("GPEPK") - 4 * H, abs=1e-6)
    assert mass("ACDEC-[Formula:S-1]") == pytest.approx(mass("ACDEC") - S, abs=1e-6)


def test_a_one_residue_chain_holds_its_residue_and_water():
    # A6, A16 (pins)
    with pytest.raises(ImpossibleCompositionError, match="its termini"):
        mass("[Formula:S-1]-A")
    assert mass("[Formula:S-1]-C") == pytest.approx(mass("C") - S, abs=1e-6)
    assert mass("{Formula:O-2}G") == pytest.approx(GLY + WATER - 2 * O, abs=1e-6)
    # a placed modification too: the residue's site holds the water
    for modseq in ("G[Formula:O-2]", "[Formula:O-2]-G"):
        assert mass(modseq) == pytest.approx(GLY + WATER - 2 * O, abs=1e-6)


def test_the_chain_counts_a_landed_fixed_modification():
    # A19 (pin): the fixed Dha took the one sulfur
    with pytest.raises(ImpossibleCompositionError):
        mass("<[UNIMOD:368]@C>[UNIMOD:368]?ACDEK")


def test_a_terminal_groups_modification_is_held_by_its_members():
    # A22 (pin): written on the N-terminus, held by the cysteine
    assert mass("[UNIMOD:368#g1]-AC[#g1]DEK") == pytest.approx(mass("ACDEK") - (2 * H + S), abs=1e-6)


def test_a_target_protein_without_a_sequence_is_not_compared(tmp_path):
    # C3 (pin): the decoy parent check skips a target whose sequence is null
    lib = build(tmp_path, "PEPTIDEK", "GHISTALK")
    proteins = lib.proteins.to_pylist()
    for row in proteins:
        if row["accession"] == "A":
            row["sequence"] = None
    replace(lib, proteins=pa.Table.from_pylist(proteins, schema=lib.proteins.schema))


def test_check_rule_judges_a_residue_where_it_holds_least():
    # pin: a residue rule is judged in a peptide's interior; four H fit an
    # N-terminal glycine (its H with it) but not an interior one
    from constellation.core.chem.composition import Composition
    from constellation.core.chem.modifications import Modification, ModVocab, Specificity

    vocab = ModVocab()
    vocab.add(Modification(id="UNIMOD:990001", name="Test H-4", delta_composition=Composition.from_formula("H-4"),
                           specificities=(Specificity("Anywhere", "G"),)))  # fmt: skip
    with pytest.raises(ValueError, match=_NO_MOLECULE):
        check_rule(ModRule("UNIMOD:990001", ("G",)), vocab)


def test_check_rule_refuses_a_link_and_an_unknown_modification():
    # E5, E6 (pins): a link refused, an unknown modification a ValueError
    with pytest.raises(ValueError, match="links two residues"):
        check_rule(ModRule("UNIMOD:1897", ("K",)))
    with pytest.raises(ValueError, match="unknown modification"):
        check_rule(ModRule("UNIMOD:99999999", ("K",)))


# ── boundaries F2: UNIMOD's terminal sites at position "Anywhere" ────────


@pytest.mark.parametrize(
    ("text", "sites"),
    [("UNIMOD:298", ("C-term", "D", "E", "K", "R")), ("UNIMOD:2140", ("K", "N-term")), ("UNIMOD:811", ("C-term",)),
     ("UNIMOD:1251", None), ("UNIMOD:1252", None)],
)  # fmt: skip
def test_a_terminal_site_unimod_writes_at_anywhere_is_placed(text, sites):
    # written by hand from UNIMOD's XML: each lists site N-term or C-term at
    # position Anywhere; 8fce7ad dropped them (298, 2140) or refused the
    # rule (811, 1251, 1252)
    rule = ModRule.parse(text, "variable")
    if sites is not None:
        assert rule.sites == sites
    else:
        assert set(rule.sites) <= {"N-term", "C-term"} and rule.sites


def test_a_terminal_site_at_anywhere_is_placed_in_a_build(tmp_path):
    fasta = _fasta(tmp_path, "PEPTIDEKAGGLLSEAFK")
    lib = build_search_space([fasta], _settings(ModRule.parse("UNIMOD:298", "variable")))
    forms = lib.peptides.column("modified_sequence").to_pylist()
    assert any(f.endswith("-[UNIMOD:298]") for f in forms)


# ── boundaries F5: the families refuse what the masses refuse ────────────


@pytest.mark.parametrize("modseq", ["AC[UNIMOD:368][UNIMOD:368]DEK", "ACC[UNIMOD:368][UNIMOD:368]DEK",
                                    "[Formula:S-1]-ACDEK", "G[Label:13C(6)]GGK"])  # fmt: skip
def test_an_unlabelled_peptide_with_no_molecule_has_no_family(modseq):
    with pytest.raises(ImpossibleCompositionError, match=r"\(peptide "):
        peptide_families(peptides("PEPTIDEK", modseq))


# ── boundaries F6: a library peptide is one chain, its sequence supplied or not ──


@pytest.mark.parametrize("modseq", ["PEPKTIDE//KR", "PEPK[XL:DSS#XL1]TIDE//K[#XL1]R", "PEPTIDE+ACDEK", "PEPTIDE//"])
def test_a_supplied_sequence_does_not_admit_several_chains(modseq):
    sequence = "".join(ch for ch in modseq.split("[")[0] if ch.isalpha()) or "PEPTIDE"
    with pytest.raises(ValueError):
        assign_ids(proteins=[], peptides=[dict(modified_sequence=modseq, sequence=sequence)], precursors=[])


def test_a_bracketed_mass_is_not_a_second_peptide():
    # pin: a '+' inside brackets is a mass, with a supplied sequence or not
    assign_ids(proteins=[], peptides=[dict(modified_sequence="PEP[+15.99]TIDE")], precursors=[])
    assign_ids(proteins=[], peptides=[dict(modified_sequence="PEP[+15.99]TIDE", sequence="PEPTIDE")], precursors=[])


# ── boundaries F7: a population's fingerprint names its peptides ─────────


def test_a_subsets_families_restamped_as_the_population_are_refused_by_expected(tmp_path):
    lib = build(tmp_path / "s", "ACADEKPEPTIDEKLLSGGGK", "ACDAEKGHISTALK", "CADEKMMPEPK")
    full = peptide_families(lib)
    keep = pc.is_in(full.column("peptide_id"), value_set=full.column("peptide_id").slice(0, full.num_rows // 2))
    cut = stamp_families(full.filter(keep), population_fingerprint(lib))
    with pytest.raises(ValueError, match="not those of the population"):
        check_family_population(cut, expected=population_fingerprint(lib))
    with pytest.raises(ValueError, match="not those of the population"):
        check_family_population(cut)
    # pin: the whole table, in any order
    shuffled = full.take(np.random.default_rng(1).permutation(full.num_rows))
    assert check_family_population(shuffled, expected=population_fingerprint(lib))


def test_a_family_column_of_hexadecimal_text_is_refused():
    # boundaries Info I1: "0x10" was read as 16
    table = pa.table({"peptide_id": pa.array([1, 2]), "identity_family": pa.array(["0x10", "5"]),
                      "localization_family": pa.array([1, 2])})  # fmt: skip
    with pytest.raises(ValueError, match="identity_family"):
        stamp_families(table, "p")


# ── boundaries F8: a rule names its modification by its id ───────────────


def test_a_rule_named_by_its_modifications_name_is_refused(tmp_path):
    with pytest.raises(ValueError, match="by its id"):
        check_rule(ModRule("Oxidation", ("M",)))
    with pytest.raises(ValueError, match="by its id"):
        build_search_space([_fasta(tmp_path, "PEPTMIDEK")], _settings(ModRule("Oxidation", ("M",))))
    # pin: the parser gives the id
    assert ModRule.parse("Oxidation@M", "variable").modification == "UNIMOD:35"


# ── science F7, F8: a grouped formula, and the row a ladder refuses ──────


def test_a_grouped_formula_is_a_formula():
    p = parse_proforma("PEPT[Formula:H-2#g1]IDE[#g1]K")
    tm = p.residue_mods[3][0]
    assert tm.mod == ModRef(cv="Formula", formula="H-2") and tm.group_id == "g1"
    assert mass("PEPT[Formula:H-2#g1]IDE[#g1]K") == pytest.approx(mass("PEPTIDEK") - 2 * H, abs=1e-6)


def test_a_ladder_names_the_row_it_refuses():
    good, bad = parse_proforma("PEPTIDEK"), parse_proforma("ACC[UNIMOD:368][UNIMOD:368]DEK")
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        fragment_ladder_arrays_batch([good, bad])
    # fragment_channels names the caller's row, not its distinct peptides'
    with pytest.raises(ImpossibleCompositionError, match=r"\(peptidoforms\[2\]\)"):
        fragment_channels([good, good, bad], np.array([2, 2]), np.array([2, 2]), ChannelSettings())


# ── the whole of a default build, through every new check ────────────────


def test_a_rule_with_deletions_and_decoys_still_builds(tmp_path):
    # pin: the new checks take a whole default build through
    fasta = _fasta(tmp_path, "PEPTMIDEKACDMEKRQPEPTIDEK")
    rules = (ModRule.parse("Oxidation@M", "variable"), ModRule.parse("Carbamidomethyl@C", "fixed"),
             ModRule.parse("Gln->pyro-Glu@N-term", "variable"), ModRule.parse("Deamidated@N,Q", "variable"))  # fmt: skip
    lib = build_search_space([fasta], _settings(*rules, deletions=Deletions(), decoys=(DecoySet("reverse-interior"),)))
    assert lib.peptides.num_rows
    assert peptide_families(lib).num_rows == lib.peptides.num_rows


def test_the_ladder_judges_a_terminal_residue_with_its_terminus():
    # pin of science F3's fast path: each H-3 fits any site alone; the N-terminal
    # glycine with its H holds four, not six; the C-terminal one with its
    # OH, four, not five
    for modseq in ("[Formula:H-3]-G[Formula:H-3]PEPK", "PEPKG[Formula:H-3]-[Formula:H-2]"):
        with pytest.raises(ImpossibleCompositionError):
            mass(modseq)
        with pytest.raises(ImpossibleCompositionError):
            fragment_ladder_arrays_batch([parse_proforma(modseq)])
    # pin: on two sites, or on one that holds them, a molecule
    for modseq in ("[Formula:H-3]-GG[Formula:H-3]PEPK", "PEPTIDEGG[Formula:H-2][Formula:O-1]"):
        assert np.isfinite(fragment_ladder_arrays_batch([parse_proforma(modseq)]).mz).any()
