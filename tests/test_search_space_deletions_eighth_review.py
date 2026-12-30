"""The fifth Claude review of ladder-evidence §2's fixes (2026-12-26, at
``400f44c``; boundaries and science + execution, under
``/var/tmp/ladder-review/claude/s2e-*.md``), with the decisions recorded in
the plan's "§2 after the fifth Claude review" (decisions 76 onward).

Each fails on ``400f44c`` except those marked ``pin`` in their comment:
they hold behaviour that was right there and that a mutation would break
(the science reviewer's surviving mutants, F4).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from _search_space_routes import loss_routes
from test_search_space_deletions_second_review import cli

from constellation.core.chem.elements import ELEMENTS
from constellation.core.sequence import protein
from constellation.core.sequence.proforma import format_proforma, parse_proforma
from constellation.core.sequence.protein import (
    ImpossibleCompositionError,
    SiteContext,
    count_modforms,
    enumerate_modforms,
    heavy_atom_compositions,
    peptide_mass,
    peptide_masses,
)
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.library import assign_ids
from constellation.massspec.library.search_space import (
    EXPERIMENTAL_METADATA_KEY,
    MODE_REVISIONS,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    StaleSearchSpaceError,
    build_search_space,
    check_search_space_layout,
    count_search_space,
    search_space_key,
    search_space_revisions,
)
from constellation.massspec.peptide.channels import ChannelSettings, fragment_channels, isotope_channels
from constellation.massspec.peptide.envelope import neutral_envelope
from constellation.massspec.peptide.ions import (
    IonType,
    fragment_ladder,
    fragment_ladder_arrays_batch,
    fragment_ladder_indices_batch,
    fragment_ladders_batch,
    ion_number,
)
from constellation.massspec.peptide.mz import precursor_mz

N = ELEMENTS.index("N")


def mass(modseq: str) -> float:
    return peptide_mass(parse_proforma(modseq))


def peptides(*modseqs: str):
    return assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])


def ions(modseq: str) -> dict[str, float]:
    """b and y ions (1+, no loss) by name, numbered in their series (a y
    ion at bond ``p`` is y_(L-1-p))."""
    form = parse_proforma(modseq)
    table, _ = fragment_ladder(form, ion_types=(IonType.B, IonType.Y), max_fragment_charge=1)
    d = table.to_pydict()
    return {
        f"{'y' if int(t) == IonType.Y else 'b'}{ion_number(IonType(int(t)), int(p), len(form.sequence))}": mz
        for t, p, mz, loss in zip(d["ion_type"], d["position"], d["mz_theoretical"], d["loss_id"], strict=True)
        if not loss
    }


def ion_mzs(modseq: str) -> list[float]:
    """Every b and y m/z of the arrays ladder, sorted."""
    arrays = fragment_ladder_arrays_batch([parse_proforma(modseq)])
    return sorted(round(float(x), 6) for x in arrays.mz)


def _fasta(tmp_path, *sequences: str):
    path = tmp_path / "p.fa"
    path.write_text("".join(f">{chr(65 + i)}\n{seq}\n" for i, seq in enumerate(sequences)))
    return path


def _settings(*rules, excise: bool = False, min_length: int = 4, **kw) -> SearchSpaceSettings:
    return SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=1, min_length=min_length, excise_initiator_met=excise),
        charges=(2,), min_mz=0, max_mz=1e6,
        rules=tuple(ModRule.parse(r, k) for r, k in rules), **kw,
    )  # fmt: skip


def _forms(library) -> list[str]:
    return sorted(library.peptides.column("modified_sequence").to_pylist())


# ── boundaries F1: a SILAC label and a Label: combination on one residue ─


PAIRS = [
    (("UNIMOD:188@K", "fixed"), ("UNIMOD:835@K", "variable")),
    (("UNIMOD:188@K", "variable"), ("UNIMOD:835@K", "variable")),
    (("UNIMOD:259@K", "fixed"), ("UNIMOD:835@K", "variable")),
    (("UNIMOD:184@Y", "variable"), ("UNIMOD:185@Y", "variable")),
    (("UNIMOD:184@Y", "fixed"), ("UNIMOD:185@Y", "variable")),
    (("UNIMOD:267@R", "fixed"), ("UNIMOD:1006@R", "variable")),
    # 2H: possible by atoms, and still two labels for one slot
    (("UNIMOD:481@K", "fixed"), ("UNIMOD:834@K", "variable")),
]


@pytest.mark.parametrize(("a", "b"), PAIRS)
def test_a_substitution_and_a_combination_on_one_residue_are_refused_with_the_settings(a, b):
    # 400f44c: accepted here; the build stopped part way on the first form
    # (or, for 481 + 834, built them)
    with pytest.raises(ValueError, match="isotope labels, and a residue holds one") as info:
        _settings(a, b)
    assert a[0] in str(info.value) and b[0] in str(info.value)


@pytest.mark.parametrize(
    "pair",
    [
        # pin: two of one kind are alternatives in one slot
        (("UNIMOD:188@K", "variable"), ("UNIMOD:259@K", "variable")),
        (("UNIMOD:835@K", "variable"), ("UNIMOD:836@K", "variable")),
        # pin: a substitution and a combination on different residues
        (("UNIMOD:267@R", "fixed"), ("UNIMOD:835@K", "variable")),
    ],
)
def test_labels_that_share_no_slot_still_build(tmp_path, pair):
    library = build_search_space([_fasta(tmp_path, "PEPTIDEKAAGRLLKSTEK")], _settings(*pair))
    assert library.peptides.num_rows > 0


def test_resume_never_keeps_a_space_with_two_labels_on_a_residue(tmp_path, monkeypatch, capsys):
    # A space older code made (simulated with the checks off) is refused,
    # not "already built" (400f44c: exit 0, "already built", 72 peptides
    # holding twelve 13C on a six-carbon lysine).
    import constellation.massspec.library.search_space as ss

    fasta = _fasta(tmp_path, "PEPTIDEKAAGRLLKSTEK")
    out = tmp_path / "space"
    argv = ("--fasta", str(fasta), "-o", str(out), "--min-mz", "0", "--min-length", "4",
            "--fixed", "UNIMOD:188@K", "--variable", "UNIMOD:835@K")  # fmt: skip
    with monkeypatch.context() as m:
        m.setattr(ss, "check_rule_combinations", lambda *a, **k: None)
        m.setattr(protein, "refuse_impossible_composition", lambda *a, **k: None)
        m.setattr(protein, "_heavy_excess", lambda *a, **k: {})
        assert cli(*argv) == 0
    assert (out / "_SUCCESS").exists()
    capsys.readouterr()
    assert cli(*argv, "--resume") != 0
    text = capsys.readouterr()
    assert "already built" not in text.out
    assert "a residue holds one" in text.err


# ── boundaries F2: a residue loss written as a fixed terminal declaration ─


REMOVED_BY_DECLARATION = [
    "<[UNIMOD:765]@N-term>M[UNIMOD:35]PEPTIDEK",
    "<[UNIMOD:313]@C-term>GGGRK[Label:13C(6)15N(2)]",
    "<[UNIMOD:1287]@C-term>GGGKR[Label:13C(6)15N(4)]",
]


def _every_entry_point(modseq: str):
    pf = parse_proforma(modseq)
    return [
        lambda: peptide_mass(pf),
        lambda: peptide_masses([pf]),
        lambda: precursor_mz(pf, charge=2),
        lambda: fragment_ladder(pf),
        lambda: fragment_ladders_batch([pf]),
        lambda: fragment_ladder_arrays_batch([pf]),
        lambda: fragment_ladder_indices_batch([pf]),
        lambda: heavy_atom_compositions([pf]),
        lambda: neutral_envelope(pf),
        lambda: fragment_channels([pf], np.array([0]), np.array([2]), ChannelSettings()),
        lambda: isotope_channels([pf], np.array([0]), np.array([2]), np.array([np.nan]), ChannelSettings()),
        lambda: peptide_families(peptides(modseq)),
    ]


@pytest.mark.parametrize("modseq", REMOVED_BY_DECLARATION)
def test_a_declared_residue_losss_removed_residue_holds_nothing_anywhere(modseq):
    # 400f44c: the masses and ladders accepted these (the Met-loss with
    # oxidation 15.995 Da heavy); only the families refused them
    for call in _every_entry_point(modseq):
        with pytest.raises(ImpossibleCompositionError, match="removes"):
            call()


def test_a_declared_met_loss_alone_is_the_clipped_peptide():
    # pin: the declaration that lands is the written loss
    assert mass("<[UNIMOD:765]@N-term>MPEPTIDEK") == pytest.approx(mass("PEPTIDEK"), abs=1e-6)


# ── boundaries F3: a revision only where the bytes change ───────────────


#: Their keys at 9eacac0 (the fifth review's fixes changed no byte of
#: these spaces). Since the sixth Claude review of §2 every space with a
#: residue loss is revised (residue_chemistry 3: a loss placed only where
#: min_length residues are left), so neither keeps it.
KEYS_9EACAC0 = {
    "metloss_acetyl": "f07c67ceb12f3bd0198b2ac422f2d881",
    "lysloss_alone": "85b0b77efd71a2f8db04d7ecd1d8de93",
}
UNCHANGED = {
    "metloss_acetyl": ((("UNIMOD:765", "variable"), ("Acetyl@Protein N-term", "variable")), False),
    "lysloss_alone": ((("UNIMOD:313@Protein C-term", "variable"), ("Oxidation@M", "variable")), True),
}
#: A space with no residue loss whose bytes no round changed keeps its key.
UNCHANGED_NO_LOSS = ((("Oxidation@M", "variable"), ("Acetyl@Protein N-term", "variable")), False)


@pytest.mark.parametrize("name", sorted(UNCHANGED))
def test_a_residue_loss_space_is_revised_by_the_sixth_review(tmp_path, name):
    rules, excise = UNCHANGED[name]
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGRLLKSTEK")
    s = _settings(*rules, excise=excise)
    # 4 since the tenth review (one molecule, one row), 6 since decision 126
    # (every row written as its molecule)
    assert search_space_revisions(s) == {"residue_chemistry": 6}
    assert search_space_key([fasta], s) != KEYS_9EACAC0[name]


def test_a_space_whose_bytes_are_unchanged_keeps_its_key(tmp_path):
    rules, excise = UNCHANGED_NO_LOSS
    assert search_space_revisions(_settings(*rules, excise=excise)) == {}


@pytest.mark.parametrize(
    ("rules", "labels", "revised"),
    [
        # the commonest SILAC set: labels on K and R, deamidation on N and Q
        ((("UNIMOD:259@K", "fixed"), ("UNIMOD:267@R", "fixed"), ("Deamidated@N,Q", "variable")), (), False),
        ((("UNIMOD:259@K", "fixed"), ("UNIMOD:267@R", "fixed"), ("Gln->pyro-Glu", "variable")), (), False),
        ((("UNIMOD:185", "variable"), ("Deamidated@N,Q", "variable")), (), False),
        # every residue loss since the sixth review (residue_chemistry 3)
        ((("UNIMOD:313@Protein C-term", "variable"),), (("p.fa", ("13C",)),), True),
        # a combination and a rule on its residue are alternatives in one slot
        ((("UNIMOD:1005@R", "variable"), ("UNIMOD:372", "variable")), (), False),
        # the other direction, pins (400f44c revised them too): these meet
        # on a site and an element
        ((("UNIMOD:267@R", "fixed"), ("UNIMOD:372", "variable")), (), True),
        ((("UNIMOD:259@K", "fixed"), ("UNIMOD:313@Protein C-term", "variable")), (), True),
        ((("UNIMOD:313@Protein C-term", "variable"), ("Acetyl@K", "variable")), (), True),
        ((("UNIMOD:1419", "variable"),), (("p.fa", ("15N",)),), True),
        ((("UNIMOD:766", "variable"),), (("p.fa", ("13C",)),), True),
        ((("UNIMOD:822", "variable"),), (("p.fa", ("15N",)),), True),
    ],
)
def test_the_chemistry_revision_follows_the_bytes(rules, labels, revised):
    # 400f44c: the False rows were revised (any label beside any rule that
    # takes atoms, and any residue loss), with the bytes 9eacac0 wrote
    s = _settings(*rules, labels=labels)
    assert ("residue_chemistry" in search_space_revisions(s)) is revised


def test_an_unchanged_space_older_code_made_is_not_refused(tmp_path):
    # Read as 9eacac0 wrote it (no revisions): no "older code" refusal for
    # an unchanged space; one for a space the fixes changed (a warning
    # until decision 124).
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGRLLKSTEK")
    rules, excise = UNCHANGED_NO_LOSS
    library = build_search_space([fasta], _settings(*rules, excise=excise))
    library.metadata["x.constellation.search_space"].pop("revisions", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_search_space_layout(library)
    library = build_search_space([fasta], _settings(("UNIMOD:765", "variable"), ("Oxidation@M", "variable")))
    library.metadata["x.constellation.search_space"].pop("revisions")
    with pytest.raises(StaleSearchSpaceError, match="residue_chemistry"):
        check_search_space_layout(library)


def test_a_space_400f44c_revised_and_this_round_changes_is_stale():
    # residue_chemistry 2 (3 since the sixth review, 4 since the tenth): a
    # space 400f44c made (revision 1) whose bytes this round changes is rebuilt
    assert MODE_REVISIONS["residue_chemistry"] == 6
    s = _settings(("UNIMOD:765", "variable"), ("Oxidation@M", "variable"), excise=True)
    assert search_space_revisions(s)["residue_chemistry"] == 6


# ── boundaries F4: combined residue losses under a global label ──────────


@pytest.mark.parametrize(
    ("loss", "same"),
    [
        ("<13C>[UNIMOD:766]-MPEPTIDEK", "<13C>[UNIMOD:1]-PEPTIDEK"),
        ("<2H>[UNIMOD:766]-MPEPTIDEK", "<2H>[UNIMOD:1]-PEPTIDEK"),
        ("<15N>[UNIMOD:766]-MPEPTIDEK", "<15N>[UNIMOD:1]-PEPTIDEK"),
        # (not under 15N since the sixth review: 822's amide nitrogen is the
        # glycine's, labelled; an amidation's is the modification's)
        ("<13C>PEPTIDEG-[UNIMOD:822]", "<13C>PEPTIDE-[UNIMOD:2]"),
        ("<2H>PEPTIDEG-[UNIMOD:822]", "<2H>PEPTIDE-[UNIMOD:2]"),
    ],
)
def test_a_combined_residue_loss_prices_the_residue_heavy_and_its_chemistry_light(loss, same):
    # 400f44c: <13C>[766] 1011.60639 (+2.00671), <2H>[766] +2.01255,
    # <15N>...G-[822] 806.35223 (+0.99703)
    assert mass(loss) == pytest.approx(mass(same), abs=2e-6)
    assert peptide_masses([parse_proforma(loss)]).item() == pytest.approx(mass(same), abs=2e-6)
    assert precursor_mz(parse_proforma(loss), charge=2) == pytest.approx(
        precursor_mz(parse_proforma(same), charge=2), abs=2e-6
    )
    assert ion_mzs(loss) == pytest.approx(ion_mzs(same), abs=2e-6)


def test_the_named_masses_of_the_combined_losses():
    assert mass("<13C>[UNIMOD:766]-MPEPTIDEK") == pytest.approx(1009.599685, abs=2e-6)
    assert mass("<2H>[UNIMOD:766]-MPEPTIDEK") == pytest.approx(1034.873480, abs=2e-6)
    # 806.352228 since the sixth review (science F1; 400f44c's value)
    assert mass("<15N>PEPTIDEG-[UNIMOD:822]") == pytest.approx(806.352228, abs=2e-6)


def test_a_plain_residue_loss_under_a_label_is_unchanged():
    # pin: 765, 313 and 1287 remove exactly their residue
    assert mass("<13C>[UNIMOD:765]-MPEPTIDEK") == pytest.approx(mass("<13C>PEPTIDEK"), abs=2e-6)
    assert mass("<13C>GGGRK-[UNIMOD:313]") == pytest.approx(mass("<13C>GGGR"), abs=2e-6)
    assert mass("<15N>GGGKR-[UNIMOD:1287]") == pytest.approx(mass("<15N>GGGK"), abs=2e-6)


# ── science F1: a label and UNIMOD:1419 on one site ──────────────────────


@pytest.mark.parametrize(
    ("modseq", "expected", "heavy_n"),
    [
        ("K[Label:15N(2)][UNIMOD:1419]GG", 244.118941, 1),
        ("[UNIMOD:1419]-K[Label:15N(2)]GG", 244.118941, 1),
        ("[UNIMOD:1419]-C[Label:15N(1)]GG", 218.036128, 0),
        ("GGR[Label:13C(6)15N(4)][UNIMOD:1419]K", 408.234251, 3),
    ],
)
def test_a_named_heavy_removal_comes_from_the_label_once(modseq, expected, heavy_n):
    # 400f44c: 0.997035 Da light each (the 15N priced heavy twice)
    pf = parse_proforma(modseq)
    assert peptide_mass(pf) == pytest.approx(expected, abs=2e-6)
    assert peptide_masses([pf]).item() == pytest.approx(expected, abs=2e-6)
    assert precursor_mz(pf, charge=2) == pytest.approx((expected + 2 * 1.007276466812) / 2, abs=2e-6)
    assert heavy_atom_compositions([pf]).numpy()[0][N] == heavy_n
    # b + y of every bond is the molecule plus two protons
    by = ions(modseq)
    L = len(pf.sequence)
    for p in range(1, L):
        assert by[f"b{p}"] + by[f"y{L - p}"] == pytest.approx(expected + 2 * 1.007276466812, abs=2e-6)


def test_its_first_b_ion():  # science F1
    # 400f44c: 85.992878
    assert ions("[UNIMOD:1419]-C[Label:15N(1)]GG")["b1"] == pytest.approx(86.989912, abs=2e-6)


def test_a_label_whose_only_heavy_atom_is_removed_leaves_a_natural_molecule():
    # 400f44c (and 9eacac0): heavy N 1, natural N 2; the label's one 15N is
    # the one 1419 removes
    pf = parse_proforma("K[Label:15N(1)][UNIMOD:1419]GG")
    assert heavy_atom_compositions([pf]).numpy()[0][N] == 0
    natural = protein.natural_abundance_compositions([pf]).numpy()[0]
    assert natural[N] == 3
    light = parse_proforma("K[UNIMOD:385]GG")
    np.testing.assert_allclose(neutral_envelope(pf)[1], neutral_envelope(light)[1], atol=1e-12)
    a = isotope_channels([pf], np.array([0]), np.array([2]), np.array([np.nan]), ChannelSettings())
    b = isotope_channels([light], np.array([0]), np.array([2]), np.array([np.nan]), ChannelSettings())
    np.testing.assert_allclose(a.abundance, b.abundance, atol=1e-12)


# ── science F2: a combination makes heavy what its title names ──────────


@pytest.mark.parametrize(
    ("combined", "separate", "expected"),
    [
        ("AK[UNIMOD:864][Formula:N-1]GGK", "AK[UNIMOD:259][UNIMOD:121][Formula:N-1]GGK", 566.337549),
        ("AK[UNIMOD:835][Formula:C-1]GGK", "AK[Label:13C(6)][Acetyl][Formula:C-1]GGK", 494.307871),
        ("AR[UNIMOD:1005][UNIMOD:372]GGK", "AR[UNIMOD:267][UNIMOD:36][UNIMOD:372]GGK", 480.307026),
    ],
)
def test_two_spellings_of_one_molecule_have_one_mass(combined, separate, expected):
    # 400f44c: 567.334584, 495.311226 and 481.310381 for the combined ones
    for modseq in (combined, separate):
        assert mass(modseq) == pytest.approx(expected, abs=2e-6), modseq
        assert peptide_masses([parse_proforma(modseq)]).item() == pytest.approx(expected, abs=2e-6)
    assert ion_mzs(combined) == pytest.approx(ion_mzs(separate), abs=2e-6)


@pytest.mark.parametrize(
    ("combined", "separate"),
    [
        ("AK[UNIMOD:864][UNIMOD:864]GGK", "AK[UNIMOD:259][UNIMOD:121][UNIMOD:259][UNIMOD:121]GGK"),
        ("AK[Label:15N(2)][UNIMOD:864]GGK", "AK[Label:15N(2)][UNIMOD:259][UNIMOD:121]GGK"),
        ("AK[UNIMOD:799][UNIMOD:799]GGK", "AK[Label:13C(6)][UNIMOD:121][Label:13C(6)][UNIMOD:121]GGK"),
    ],
)
def test_two_spellings_of_one_impossible_molecule_are_both_refused(combined, separate):
    # 400f44c: the combined spellings were accepted
    for modseq in (combined, separate):
        with pytest.raises(ImpossibleCompositionError):
            mass(modseq)


def test_a_combinations_heavy_atoms_are_its_titles():
    # 400f44c: 835 made 4 C heavy, 853 none
    from constellation.core.chem.modifications import UNIMOD

    for key, expected in (("UNIMOD:835", {"C": 6}), ("UNIMOD:864", {"C": 6, "N": 2}),
                          ("UNIMOD:853", {"H": 4}), ("UNIMOD:2122", {"C": 6, "N": 2})):  # fmt: skip
        assert protein._label_part(UNIMOD[key]) == expected


# ── science F3: no form loses every residue, and no phantom ions ─────────


@pytest.mark.parametrize("modseq", ["[UNIMOD:765]-M", "[UNIMOD:765]-MK-[UNIMOD:313]", "R-[UNIMOD:1287]"])
def test_a_form_with_no_residue_left_is_refused_everywhere(modseq):
    # 400f44c: water, laddered (a one-residue sequence never had a ladder)
    for call in _every_entry_point(modseq):
        with pytest.raises(ValueError, match="no peptide is left|requires sequence length"):
            call()
    with pytest.raises(ImpossibleCompositionError, match="no peptide is left"):
        mass(modseq)


@pytest.mark.parametrize(
    ("loss", "same"),
    [
        ("[UNIMOD:765]-MPEPTIDEK", "PEPTIDEK"),
        ("GGGKR-[UNIMOD:1287]", "GGGK"),
        ("GGGRK-[UNIMOD:313]", "GGGR"),
        ("[UNIMOD:766]-MPEPK", "[UNIMOD:1]-PEPK"),
    ],
)
def test_a_residue_loss_form_has_the_ions_of_its_molecule(loss, same):
    # 400f44c: [765]-MPEPTIDEK had a proton for b1 and the whole molecule
    # for its y8; GGGKR-[1287] H3O+ for its y1
    assert ion_mzs(loss) == pytest.approx(ion_mzs(same), abs=2e-6)
    for batch in (fragment_ladders_batch, fragment_ladder_indices_batch):
        assert batch([parse_proforma(loss)]) is not None


def test_no_dead_bond_in_the_indices_ladder():
    got = fragment_ladder_indices_batch([parse_proforma("[UNIMOD:765]-MPEPTIDEK")])[0]
    assert all(np.isfinite(v) and v > 2.0 for v in got.values())


@pytest.mark.parametrize("peptide", ["M", "R", "MR"])
def test_the_enumeration_never_builds_a_form_with_no_residue(peptide):
    # 400f44c: [765]-M, [765]-MR-[1287]; count equals build
    kw = dict(variable={"Protein N-term": "UNIMOD:765", "Protein C-term": "UNIMOD:1287", "M": "UNIMOD:35"},
              context=SiteContext(True, True), skip_unlicensed=True)  # fmt: skip
    forms = enumerate_modforms(peptide, **kw)
    assert count_modforms(peptide, **kw) == len(forms)
    for form in forms:
        assert len(protein.removed_residues(form)) < len(peptide), format_proforma(form)
        peptide_mass(form)


def test_a_dipeptides_two_losses_exclude_each_other_and_nothing_else():
    kw = dict(variable={"Protein N-term": "UNIMOD:765", "Protein C-term": ["UNIMOD:1287", "UNIMOD:2"]},
              context=SiteContext(True, True), skip_unlicensed=True)  # fmt: skip
    got = sorted(format_proforma(f) for f in enumerate_modforms("MR", **kw))
    assert got == sorted(["MR", "[UNIMOD:765]-MR", "MR-[UNIMOD:1287]", "MR-[UNIMOD:2]", "[UNIMOD:765]-MR-[UNIMOD:2]"])
    assert count_modforms("MR", **kw) == 5


def test_a_space_of_short_peptides_builds_without_a_bare_water(tmp_path):
    # min length 1: 400f44c built [UNIMOD:765]-MR-[UNIMOD:1287] (water)
    s = _settings(("UNIMOD:765", "variable"), ("UNIMOD:1287@Protein C-term", "variable"), min_length=1)
    fasta = _fasta(tmp_path, "MR", "MKMPEPTIDEK")
    library = build_search_space([fasta], s)
    assert "[UNIMOD:765]-MR-[UNIMOD:1287]" not in _forms(library)
    assert count_search_space([fasta], s)["peptidoforms_planned"] == library.metadata[
        "x.constellation.search_space"]["counts"]["peptidoforms_planned"]  # fmt: skip


# ── science F4: the mutants that survived ────────────────────────────────


def test_e2_the_n_terminus_holds_light_hydrogen_too():
    # pin: K's light H and its N-terminus's; under E2 1.006277 Da light
    assert mass("K[Label:2H(4)][Formula:H-9]GG") == pytest.approx(255.103137, abs=2e-6)
    got = ions("K[Label:2H(4)][Formula:H-9]GG")
    assert got["b1"] == pytest.approx(124.056921, abs=2e-6)
    assert got["b2"] == pytest.approx(181.078385, abs=2e-6)


def test_e6_the_heavy_excess_is_on_its_own_residue():
    # pin: under E6 b4 is off by 2.997425
    heavy, light = ions("GGGR[Label:13C(6)15N(4)][UNIMOD:372]K"), ions("GGGR[UNIMOD:372]K")
    assert heavy["b4"] == pytest.approx(293.161825, abs=2e-6)
    assert heavy["b4"] - light["b4"] == pytest.approx(438.260076 - 431.249232, abs=2e-6)
    assert heavy["b3"] == pytest.approx(light["b3"], abs=1e-9)
    assert heavy["y1"] == pytest.approx(light["y1"], abs=1e-9)  # K alone
    assert heavy["y2"] - light["y2"] == pytest.approx(438.260076 - 431.249232, abs=2e-6)


def test_l3_a_fixed_heavy_removal_counts_at_every_site():
    # pin: two cysteines, two 15N removed; under L3 0.997035 Da light
    expected = mass("<15N>GC[UNIMOD:1419]GC[UNIMOD:1419]K")
    assert expected == pytest.approx(436.101866, abs=2e-6)
    assert mass("<15N><[UNIMOD:1419]@C>GCGCK") == pytest.approx(expected, abs=1e-9)
    assert ion_mzs("<15N><[UNIMOD:1419]@C>GCGCK") == pytest.approx(ion_mzs("<15N>GC[UNIMOD:1419]GC[UNIMOD:1419]K"))


def test_w1_a_global_label_alone_warns(monkeypatch):
    # pin: under W1 a global label no longer warned (the test's SILAC mass
    # warned under the same key)
    monkeypatch.setattr(protein, "_EXPERIMENTAL_WARNED", set())
    with pytest.warns(ExperimentalWarning, match="peptide masses"):
        mass("<15N>PEPTIDEK")


def test_the_helper_names_y_ions_from_the_c_terminus():
    # pin: the helper the seventh review's file had named y ions by bond
    got = ions("GGGRK")
    assert got["y1"] == pytest.approx(147.112804, abs=2e-6)  # K
    assert got["y4"] - got["y3"] == pytest.approx(57.021464, abs=2e-6)  # G


# ── F5: label paths warn in the ladders, and spaces say they are experimental ─


@pytest.mark.parametrize("modseq", ["<15N>PEPTIDEK", "PEPTIDEK[UNIMOD:259]", "GGGR[UNIMOD:267][UNIMOD:372]K",
                                    "PEPTIDEY[UNIMOD:185]K"])  # fmt: skip
@pytest.mark.parametrize(
    ("call", "what"),
    [
        (lambda pf: fragment_ladder(pf), "fragment ladders"),
        (lambda pf: fragment_ladders_batch([pf]), "fragment ladders"),
        (lambda pf: fragment_ladder_arrays_batch([pf]), "fragment ladders"),
        (lambda pf: fragment_ladder_indices_batch([pf]), "fragment ladders"),
        (lambda pf: fragment_channels([pf], np.array([0]), np.array([2]), ChannelSettings()), "fragment channels"),
    ],
)
def test_a_ladder_on_a_label_path_warns(monkeypatch, modseq, call, what):
    # 400f44c: no ExperimentalWarning from any ladder
    monkeypatch.setattr(protein, "_EXPERIMENTAL_WARNED", set())
    with pytest.warns(ExperimentalWarning, match=what):
        call(parse_proforma(modseq))


@pytest.mark.parametrize("modseq", ["PEPTIDEK", "PEPTIDEK[UNIMOD:1]", "[UNIMOD:765]-MPEPTIDEK"])
def test_a_ladder_off_the_label_paths_is_quiet(monkeypatch, modseq):
    # pin
    monkeypatch.setattr(protein, "_EXPERIMENTAL_WARNED", set())
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        fragment_ladder_arrays_batch([parse_proforma(modseq)])


@pytest.mark.parametrize(
    ("rules", "labels", "record"),
    [
        ((("UNIMOD:259@K", "fixed"),), (), {"labels": [], "rules": ["UNIMOD:259@K"]}),
        ((("Oxidation@M", "variable"),), (("p.fa", ("15N",)),), {"labels": ["p.fa=15N"], "rules": []}),
    ],
)
def test_a_labelled_space_records_that_it_is_experimental(tmp_path, rules, labels, record):
    # 400f44c: nothing in its metadata said so
    library = build_search_space([_fasta(tmp_path, "MPEPTIDEKAAGRLLKSTEK")], _settings(*rules, labels=labels))
    got = library.metadata[EXPERIMENTAL_METADATA_KEY]
    assert {k: got[k] for k in ("labels", "rules")} == record
    assert got["what"] == "isotope labels" and "experimental" in got["reason"]
    assert library.metadata["x.constellation.search_space"]["revisions"]["labels"] == MODE_REVISIONS["labels"] == 4  # 2: the tenth review; 3: the merge with PR B; 4: decision 125


def test_an_unlabelled_space_records_nothing_experimental(tmp_path):
    # pin
    library = build_search_space([_fasta(tmp_path, "MPEPTIDEKAAGR")], _settings(("Oxidation@M", "variable")))
    assert EXPERIMENTAL_METADATA_KEY not in library.metadata
    assert "labels" not in library.metadata["x.constellation.search_space"].get("revisions", {})


def test_a_labelled_space_older_code_made_is_refused(tmp_path):
    library = build_search_space([_fasta(tmp_path, "MPEPTIDEKAAGR")], _settings(("UNIMOD:259@K", "fixed")))
    library.metadata["x.constellation.search_space"].pop("revisions")
    library.metadata.pop(EXPERIMENTAL_METADATA_KEY)
    with pytest.raises(StaleSearchSpaceError, match="labels mode"):
        check_search_space_layout(library)


# ── science F7: a Met-loss where initiator-Met excision makes the molecule ─


def test_a_met_loss_is_not_built_beside_its_excised_twin(tmp_path):
    # 400f44c: [UNIMOD:765]-MPEPTIDEK beside PEPTIDEK, one molecule twice
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR", "MKLLR")
    s = _settings(("UNIMOD:765", "variable"), ("Acetyl@Protein N-term", "variable"), excise=True)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert not [f for f in forms if "UNIMOD:765" in f]
    assert {"PEPTIDEK", "PEPTIDEKAAGR", "KLLR", "[UNIMOD:1]-PEPTIDEK", "[UNIMOD:1]-MPEPTIDEK"} <= set(forms)
    counts = library.metadata["x.constellation.search_space"]["counts"]
    counted = count_search_space([fasta], s)
    assert counted["peptidoforms_planned"] == counts["peptidoforms_planned"]
    # the count is of forms as written, a bound since the tenth Claude
    # review of §2: the Met-loss spelling is counted, and built as the row
    # its excised twin spells
    assert counts["peptidoforms_enumerated"] < counts["peptidoforms_planned"]


def test_a_met_loss_is_not_built_beside_its_excised_twins_deletions(tmp_path):
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR", "MKLLR")
    s = _settings(("UNIMOD:765", "variable"), excise=True, deletions=Deletions(min_parent_length=4))
    library = build_search_space([fasta], s)
    assert not [f for f in _forms(library) if "UNIMOD:765" in f]
    counts = library.metadata["x.constellation.search_space"]["counts"]
    assert count_search_space([fasta], s)["peptidoforms_planned"] == counts["peptidoforms_planned"]


def test_a_met_loss_without_an_excised_twin_is_kept(tmp_path):
    # pin: the clipped span is too short to be made, so the Met-loss form is
    # its only route (since the sixth review it too must leave min_length
    # residues: at 6 it is not made, at 5 it is); with excision off every
    # Met-loss form is kept
    fasta = _fasta(tmp_path, "MPEPTK")
    # (each written as its molecule since decision 126, its Met-loss on its
    # span's edge)
    library = build_search_space([fasta], _settings(("UNIMOD:765", "variable"), excise=True, min_length=6))
    assert ("PEPTK", "UNIMOD:765", None) not in loss_routes(library)
    library = build_search_space([fasta], _settings(("UNIMOD:765", "variable"), excise=False, min_length=5))
    assert ("PEPTK", "UNIMOD:765", None) in loss_routes(library)
    library = build_search_space([_fasta(tmp_path, "MPEPTIDEK")], _settings(("UNIMOD:765", "variable")))
    assert ("PEPTIDEK", "UNIMOD:765", None) in loss_routes(library)


def test_a_fixed_met_loss_with_excision_is_refused():
    # 400f44c: built, every excised peptide twice and no form with its Met
    with pytest.raises(ValueError, match="fixed Met-loss"):
        _settings(("UNIMOD:765", "fixed"), excise=True)
    _settings(("UNIMOD:765", "fixed"), excise=False)  # pin
