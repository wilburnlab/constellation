"""The fourth Claude review of ladder-evidence §2's fixes (2026-12-26, at
``9eacac0``; boundaries and science + execution, under
``/var/tmp/ladder-review/claude/s2d-*.md``), with the PI's decisions of the
same day: a residue a residue loss removes takes its modifications with it,
and label-specific behaviour is experimental (the plan's "§2 after the
fourth Claude review").

Each fails on ``9eacac0`` except those marked ``pin`` in their comment: they
hold behaviour that was right there and that a mutation would break (the
science reviewer's surviving mutants, F9).
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
from _search_space_routes import loss_routes
from test_search_space_deletions_second_review import cli

from constellation.core.chem.modifications import UNIMOD
from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import (
    ImpossibleCompositionError,
    count_modforms,
    enumerate_modforms,
    heavy_atom_compositions,
    labelled_compositions,
    peptide_mass,
    peptide_masses,
    refuse_impossible_composition,
)
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.library import assign_ids
from constellation.massspec.library.search_space import (
    Digestion,
    ModRule,
    SearchSpaceSettings,
    build_search_space,
    count_search_space,
    search_space_revisions,
)
from constellation.massspec.peptide.channels import ChannelSettings, fragment_channels
from constellation.massspec.peptide.ions import IonType, fragment_ladder, fragment_ladder_arrays_batch

PROTON = 1.007276466812


def mass(modseq: str) -> float:
    return peptide_mass(parse_proforma(modseq))


def peptides(*modseqs: str):
    return assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])


def ions(modseq: str) -> dict[str, float]:
    """b and y ions (1+, no loss) by name, numbered in their series: ``b1``,
    ``y7`` (a y ion's number counts from the C-terminus: ``L - 1 - p`` at
    bond ``p``; until the fifth Claude review of §2 this named it
    ``p + 1``, science F4)."""
    from constellation.massspec.peptide.ions import ion_number

    form = parse_proforma(modseq)
    table, _ = fragment_ladder(form, ion_types=(IonType.B, IonType.Y), max_fragment_charge=1)
    d = table.to_pydict()
    return {
        f"{'y' if int(t) == IonType.Y else 'b'}{ion_number(IonType(int(t)), int(p), len(form.sequence))}": mz
        for t, p, mz, loss in zip(d["ion_type"], d["position"], d["mz_theoretical"], d["loss_id"], strict=True)
        if not loss
    }


def _settings(*rules: ModRule, **kw) -> SearchSpaceSettings:
    return SearchSpaceSettings(digestion=Digestion(missed_cleavages=0, min_length=2, excise_initiator_met=False),
                               charges=(2,), min_mz=0, max_mz=1e6, rules=rules, **kw)  # fmt: skip


def _fasta(tmp_path, *sequences: str):
    path = tmp_path / "p.fa"
    path.write_text("".join(f">{chr(65 + i)}\n{seq}\n" for i, seq in enumerate(sequences)))
    return path


def _forms(library) -> list[str]:
    return library.peptides.column("modified_sequence").to_pylist()


def _mz(library, modseq: str) -> float:
    pid = _forms(library).index(modseq)
    ids = library.peptides.column("peptide_id").to_pylist()[pid]
    rows = [r for r in library.precursors.to_pylist() if r["peptide_id"] == ids]
    return rows[0]["precursor_mz"]


@pytest.fixture(autouse=True)
def _quiet_experimental():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="EXPERIMENTAL")
        yield


# ── boundaries F2, science F1: a heavy atom's loss under a label priced once ──


@pytest.mark.parametrize(
    ("modseq", "expected"),
    [
        # GG(15N) 134.047563 - 15NH3 18.023584
        ("<15N>[UNIMOD:1419]-GG", 116.023979),
        ("<15N>[UNIMOD:1419]-CAPTSGGK", 710.276955),
        # the one molecule two ways: NH3 lost from a 15N chain
        ("<15N>[UNIMOD:1419]-CAGELLSEAFR", 1190.505213),
        ("<15N>[UNIMOD:385]-CAGELLSEAFR", 1190.505213),
    ],
)
def test_a_15n_a_modification_removes_under_15n_is_priced_once(modseq, expected):
    # 9eacac0: 0.997035 Da light (the 15N taken off the label's count and
    # priced heavy again by the modification's mass)
    assert mass(modseq) == pytest.approx(expected, abs=2e-6)
    assert peptide_masses([parse_proforma(modseq)]).item() == pytest.approx(expected, abs=2e-6)


def test_the_two_spellings_of_one_15n_molecule_have_one_mass():
    assert mass("<15N>[UNIMOD:1419]-CAGELLSEAFR") == pytest.approx(mass("<15N>[UNIMOD:385]-CAGELLSEAFR"), abs=1e-7)


def test_its_b_ions_are_priced_once_and_its_y_ions_unchanged():
    got = ions("<15N>[UNIMOD:1419]-CAPTSGGK")
    for name, expected in (("b1", 86.989912), ("b2", 159.024061), ("b7", 563.184634)):
        assert got[name] == pytest.approx(expected, abs=2e-6), name
    # pin: y ions never held the N-terminus
    ys = sorted(v for k, v in got.items() if k.startswith("y"))
    assert ys[-1] == pytest.approx(625.301595, abs=2e-6)


def test_its_labelled_count_is_unchanged():
    # pin: one 15N of GG's two is left
    n = labelled_compositions([parse_proforma("<15N>[UNIMOD:1419]-GG")]).numpy()[0]
    from constellation.core.chem.elements import ELEMENTS

    assert n[ELEMENTS.index("N")] == 1


def test_a_15n_space_builds_its_precursor_at_the_molecules_mz(tmp_path):
    fasta = tmp_path / "p.fa"
    fasta.write_text(">A\nMCAPTSGGKSAPTSGGR\n")
    s = _settings(ModRule.parse("UNIMOD:1419@N-term", "variable"), labels=(("p.fa", ("15N",)),))
    s = replace(s, digestion=Digestion(missed_cleavages=0, min_length=2))  # the initiator M excised
    library = build_search_space([fasta], s)
    # 9eacac0: 355.647236, 0.4985 Th low
    assert _mz(library, "<15N>[UNIMOD:1419]-CAPTSGGK") == pytest.approx(356.145754, abs=2e-6)


# ── science F2: a removal from a residue a label made heavy ──────────────


def test_ornithine_from_heavy_arginine_keeps_its_heavy_atoms():
    # 13C5 15N2 ornithine; 9eacac0: 441.257501 (+2.997425)
    assert mass("GGGR[Label:13C(6)15N(4)][UNIMOD:372]K") == pytest.approx(438.260076, abs=2e-6)
    # pin: light ornithine
    assert mass("GGGR[UNIMOD:372]K") == pytest.approx(431.249232, abs=2e-6)


def test_its_ions_and_heavy_atoms_agree_with_its_mass():
    heavy, light = ions("GGGR[Label:13C(6)15N(4)][UNIMOD:372]K"), ions("GGGR[UNIMOD:372]K")
    assert heavy["y2"] - light["y2"] == pytest.approx(438.260076 - 431.249232, abs=2e-6)
    assert heavy["b3"] == pytest.approx(light["b3"], abs=1e-9)  # no arginine
    from constellation.core.chem.elements import ELEMENTS

    h = heavy_atom_compositions([parse_proforma("GGGR[Label:13C(6)15N(4)][UNIMOD:372]K")]).numpy()[0]
    assert (h[ELEMENTS.index("C")], h[ELEMENTS.index("N")]) == (5, 2)


def test_a_c_terminal_residues_light_atoms_include_its_terminus():
    # D4 lysine (UNIMOD:481) holds 8 light H, and its C-terminus 1 more: 9
    # removed are light, a tenth is a deuterium (the mutation check's
    # survivor M22, the terminus left out of what the site holds).
    d, h = 2.014101778, 1.007825032
    base = mass("GGK") + 4 * (d - h)
    assert mass("GGK[Label:2H(4)][Formula:H-8]-[Formula:H-1]") == pytest.approx(base - 9 * h, abs=1e-6)
    assert mass("GGK[Label:2H(4)][Formula:H-8]-[Formula:H-2]") == pytest.approx(base - 9 * h - d, abs=1e-6)


# ── science F3: a label combined with chemistry takes light atoms ────────


@pytest.mark.parametrize(
    "modseq",
    [
        "AG[UNIMOD:185]K",  # nine 13C from a glycine's two carbons
        "Y[UNIMOD:185][UNIMOD:185]GK",
        "K[Label:13C(6)][UNIMOD:835]GGK",
        "AM[UNIMOD:1267][UNIMOD:1267]K",
        "AG[UNIMOD:1267]K",
        "AR[UNIMOD:1006][UNIMOD:1006]K",
    ],
)
def test_a_combined_label_more_than_its_residue_holds_is_refused(modseq):
    with pytest.raises(ImpossibleCompositionError, match="light"):
        refuse_impossible_composition(parse_proforma(modseq))
    with pytest.raises(ImpossibleCompositionError):
        mass(modseq)


@pytest.mark.parametrize("modseq", ["Y[UNIMOD:185]GK", "K[UNIMOD:835]GGK"])
def test_a_combined_label_its_residue_holds_is_kept(modseq):
    # pin
    refuse_impossible_composition(parse_proforma(modseq))
    assert mass(modseq) > 0


# ── science F7, boundaries F7: a global label beside an isotope label ────


@pytest.mark.parametrize("modseq", ["<15N>PEPTIDEK[UNIMOD:188]", "<15N>L[Label:13C(6)]QNH", "<18O>K[UNIMOD:835]GK"])
def test_a_global_label_beside_an_isotope_label_has_no_ions_or_family(modseq):
    pf = parse_proforma(modseq)
    with pytest.raises(ValueError, match="global isotope label"):
        mass(modseq)
    with pytest.raises(ValueError, match="global isotope label"):
        fragment_ladder(pf)
    with pytest.raises(ValueError, match="global isotope label"):
        fragment_ladder_arrays_batch([pf], ion_types=(IonType.B, IonType.Y), max_fragment_charge=1)
    with pytest.raises(ValueError, match="global isotope label"):
        fragment_channels([pf], np.array([0]), np.array([2]), ChannelSettings())
    with pytest.raises(ValueError, match="global isotope label"):
        peptide_families(peptides(modseq))


@pytest.mark.parametrize("modseq", ["<15N><[Label:13C(6)]@K>Y", "<15N><[Label:13C(6)]@K>PEPTIDEK"])
def test_a_global_label_beside_a_fixed_isotope_label_has_no_family(modseq):
    # The masses refuse the declaration placed or not; the families judged
    # the key, which drops a declaration that lands nowhere (the oracle fuzz
    # of the fourth Claude review of §2: 91 such rows in two seeds).
    with pytest.raises(ValueError, match="global isotope label"):
        mass(modseq)
    with pytest.raises(ValueError, match="global isotope label"):
        peptide_families(peptides(modseq))


def test_a_search_space_refuses_a_combined_label_rule_beside_a_label(tmp_path):
    fasta = _fasta(tmp_path, "PEPTIDEKAGELLSEAFR")
    s = _settings(ModRule.parse("UNIMOD:835@K", "variable"), labels=(("p.fa", ("15N",)),))
    with pytest.raises(ValueError, match="label one residue's atoms twice"):
        count_search_space([fasta], s)


# ── boundaries F1: --resume never keeps a space the build now refuses ────


def test_resume_never_keeps_a_light_space_with_a_15n_loss(tmp_path, monkeypatch, capsys):
    # A space older code made (simulated with the checks off) is refused,
    # not "already built", where the build refuses it under its proteins'
    # label states (9eacac0: exit 0, "already built").
    import constellation.core.sequence.protein as protein
    import constellation.massspec.library.search_space as ss

    fasta = _fasta(tmp_path, "PEPTIDEKCAGELLSEAFR")
    out = tmp_path / "space"
    argv = ("--fasta", str(fasta), "-o", str(out), "--min-mz", "0", "--variable", "UNIMOD:1419")
    with monkeypatch.context() as m:
        m.setattr(ss, "_impossible", lambda *a, **k: None)
        m.setattr(protein, "refuse_impossible_composition", lambda *a, **k: None)
        assert cli(*argv) == 0
    assert (out / "_SUCCESS").exists()
    capsys.readouterr()
    assert cli(*argv, "--resume") == 1
    text = capsys.readouterr()
    assert "already built" not in text.out
    assert "15N" in text.err or "heavy N" in text.err


# ── boundaries F3: a cross-link's modification written on both ends ──────


@pytest.mark.parametrize(
    "modseq", ["AC[UNIMOD:368#XL1]A[UNIMOD:368#XL1]K", "AC[UNIMOD:368#BRANCH]A[UNIMOD:368#BRANCH]K"]
)
def test_a_cross_links_modification_on_both_ends_counts_once(modseq):
    # 9eacac0: refused ("takes more ['S'] off its group #xl1's sites")
    refuse_impossible_composition(parse_proforma(modseq))
    assert mass(modseq) == pytest.approx(mass("AC[UNIMOD:368#XL1]A[#XL1]K"), abs=1e-9)
    assert mass(modseq) == pytest.approx(357.20122, abs=1e-5)


# ── boundaries F4, science F5: families of glycans and charged formulas ──


def test_families_hold_glycans_and_charged_formulas():
    # 9eacac0: NotImplementedError / ValueError for the whole library
    library = peptides(
        "AN[Glycan:HexNAc1]K",
        "PEPN[Glycan:Hex]K",
        "PEPN[Glycan:Hex#g1]K[#g1]",
        "{Glycan:Hex}AC[UNIMOD:368]K",
        "<[Glycan:Hex]@N>ANC[UNIMOD:368]K",
        "AC[Formula:Zn1H-2:z+2]K",
        "PEPTIDEK",
    )
    assert peptide_families(library).num_rows == 7


# ── science F6: a key of labile modifications alone is judged ────────────


@pytest.mark.parametrize("modseq", ["{Formula:S-1}AAAK", "{UNIMOD:368}{UNIMOD:368}ACK", "{UNIMOD:1419}V"])
def test_families_refuse_labile_modifications_the_masses_refuse(modseq):
    with pytest.raises(ImpossibleCompositionError):
        mass(modseq)
    with pytest.raises(ImpossibleCompositionError):
        peptide_families(peptides("PEPTIDEK", modseq))


# ── science F4: an unknown position or a labile one, judged by its sites ──


@pytest.mark.parametrize(
    "modseq",
    ["[Formula:O-4]?GGGGK", "G[Formula:O-4#g1]G[#g1]G[#g1]G[#g1]K[#g1]", "{Formula:O-4}GGGGK"],
)
def test_a_modification_no_site_holds_is_refused_however_its_place_is_written(modseq):
    # no site holds four oxygens (G O1, K with its OH O2); the chain holds 6:
    # 9eacac0 accepted the first and the third
    with pytest.raises(ImpossibleCompositionError):
        refuse_impossible_composition(parse_proforma(modseq))
    with pytest.raises(ImpossibleCompositionError):
        peptide_families(peptides("PEPTIDEK", modseq))


def test_an_unknown_position_some_site_holds_is_kept():
    # pin: one Cys->Dha (S-1) somewhere a cysteine is
    refuse_impossible_composition(parse_proforma("[UNIMOD:368]?AACK"))


# ── boundaries F5 and the PI's decision (a): a removed residue's modifications ──


def test_silac_lysine_with_lys_loss_is_the_peptide_without_it(tmp_path):
    fasta = _fasta(tmp_path, "GGDLLTEAFK")
    s = _settings(ModRule.parse("UNIMOD:259@K", "fixed"), ModRule.parse("UNIMOD:313@Protein C-term", "variable"))
    library = build_search_space([fasta], s)
    forms = _forms(library)
    # 9eacac0: GGDLLTEAFK[UNIMOD:259]-[UNIMOD:313], 929.4586 (+8.0142);
    # written as its molecule since decision 126
    assert ("GGDLLTEAF", None, "UNIMOD:313") in loss_routes(library, decoys=False)
    assert mass("GGDLLTEAF") == pytest.approx(921.4444, abs=1e-4)
    assert not any("[UNIMOD:259]-[UNIMOD:313]" in f for f in forms)
    assert mass("GGDLLTEAFK-[UNIMOD:313]") == pytest.approx(921.4444, abs=1e-4)
    assert len(forms) == count_search_space([fasta], s)["peptidoforms"] + count_search_space([fasta], s).get(
        "decoy_peptidoforms", 0
    )


@pytest.mark.parametrize("kind", ["fixed", "variable"])
def test_silac_methionine_with_met_loss_is_the_peptide_without_it(tmp_path, kind):
    # The N-terminal residue's label slot (the mutation check's survivor
    # M2): 13C5 15N1 methionine (UNIMOD:268) is removed with the methionine.
    fasta = _fasta(tmp_path, "MPEPTIDEK")
    s = _settings(ModRule.parse("UNIMOD:268@M", kind), ModRule.parse("UNIMOD:765@Protein N-term", "variable"))
    library = build_search_space([fasta], s)
    forms = _forms(library)
    # written as its molecule since decision 126: PEPTIDEK, its Met (and
    # the Met's label) gone
    assert ("PEPTIDEK", "UNIMOD:765", None) in loss_routes(library, decoys=False)
    assert not any("UNIMOD:765" in f for f in forms)
    assert ("M[UNIMOD:268]PEPTIDEK" in forms) and (("MPEPTIDEK" in forms) == (kind == "variable"))
    counts = count_search_space([fasta], s)
    assert len(forms) == counts["peptidoforms"] + counts.get("decoy_peptidoforms", 0)


def test_silac_arginine_with_arg_loss_is_the_peptide_without_it(tmp_path):
    fasta = _fasta(tmp_path, "STEPTIDER")
    s = _settings(ModRule.parse("UNIMOD:267@R", "fixed"), ModRule.parse("UNIMOD:1287@Protein C-term", "variable"))
    library = build_search_space([fasta], s)
    # 9eacac0: STEPTIDER[UNIMOD:267]-[UNIMOD:1287], 900.3952 (+10.0083);
    # written as its molecule since decision 126
    assert ("STEPTIDE", None, "UNIMOD:1287") in loss_routes(library, decoys=False)
    assert mass("STEPTIDE") == pytest.approx(890.3869, abs=1e-4)
    assert mass("STEPTIDER-[UNIMOD:1287]") == pytest.approx(890.3869, abs=1e-4)


@pytest.mark.parametrize("kind", ["variable", "fixed"])
def test_met_loss_takes_the_methionines_oxidation(tmp_path, kind):
    fasta = _fasta(tmp_path, "MPEPTIDEK")
    s = _settings(ModRule.parse("UNIMOD:765", "variable"), ModRule.parse("UNIMOD:35@M", kind))
    library = build_search_space([fasta], s)
    forms = _forms(library)
    # 9eacac0: [UNIMOD:765]-M[UNIMOD:35]PEPTIDEK (943.4498); with the
    # oxidation fixed the Met-loss product itself was never made. Written
    # as its molecule, PEPTIDEK, since decision 126
    assert ("PEPTIDEK", "UNIMOD:765", None) in loss_routes(library, decoys=False)
    assert not any("UNIMOD:765" in f for f in forms)
    assert mass("[UNIMOD:765]-MPEPTIDEK") == pytest.approx(927.4549, abs=1e-4)


@pytest.mark.parametrize(
    ("fixed", "variable"),
    [
        ({"K": "UNIMOD:259"}, {"Protein C-term": ["UNIMOD:313"], "K": ["UNIMOD:1"]}),
        ({"M": "UNIMOD:35"}, {"Protein N-term": ["UNIMOD:765", "UNIMOD:1"], "M": ["UNIMOD:526"]}),
        ({"Protein N-term": "UNIMOD:765"}, {"M": ["UNIMOD:35"], "N-term": ["UNIMOD:1"]}),
        ({}, {"C-term": ["UNIMOD:1287"], "R": ["UNIMOD:267", "UNIMOD:34"]}),
    ],
)
def test_count_equals_build_and_nothing_sits_on_a_removed_residue(fixed, variable):
    from constellation.core.sequence.proforma import format_proforma
    from constellation.core.sequence.protein import SiteContext

    losses = {"765": 0, "313": -1, "1287": -1}
    made = 0
    for peptide in ("MKPEMKR", "MPEPK", "MK", "MAKR", "MPEPR"):
        kw = dict(fixed=fixed, variable=variable, max_variable=3, skip_unlicensed=True, context=SiteContext(True, True))
        forms = enumerate_modforms(peptide, **kw)
        texts = [format_proforma(f) for f in forms]
        assert count_modforms(peptide, **kw) == len(texts) == len(set(texts))
        for f in forms:
            for tm in (*f.n_term_mods, *f.c_term_mods):
                at = losses.get(tm.mod.accession)
                if at is not None:
                    made += 1
                    # 9eacac0: MK[UNIMOD:259]-[UNIMOD:313], [UNIMOD:765]-M[UNIMOD:35]PEPK, ...
                    assert not f.residue_mods.get(at % len(f.sequence)), format_proforma(f)
            refuse_impossible_composition(f)
    assert made


@pytest.mark.parametrize(
    "modseq",
    [
        "[UNIMOD:765]-M[UNIMOD:35]PEPTIDEK",
        "GGGRK[Label:13C(6)15N(2)][UNIMOD:313]",
        "GGGKR[Label:13C(6)15N(4)]-[UNIMOD:1287]",
        "<[UNIMOD:35]@M>[UNIMOD:765]-MPEPTIDEK",
    ],
)
def test_a_form_writing_a_modification_on_a_removed_residue_is_refused_everywhere(modseq):
    pf = parse_proforma(modseq)
    with pytest.raises(ImpossibleCompositionError, match="removes"):
        refuse_impossible_composition(pf)
    with pytest.raises(ImpossibleCompositionError, match="removes"):
        mass(modseq)
    with pytest.raises(ImpossibleCompositionError, match="removes"):
        peptide_families(peptides("PEPTIDEK", modseq))
    if not pf.fixed_mods:
        with pytest.raises(ImpossibleCompositionError, match="removes"):
            fragment_ladder(pf)


def test_the_removed_residues_built_forms_have_the_masses_of_the_residue_gone():
    # pin: what the space builds in their stead
    assert mass("GGGRK-[UNIMOD:313]") == pytest.approx(345.176067, abs=2e-6)
    assert mass("GGGKR-[UNIMOD:1287]") == pytest.approx(317.169919, abs=2e-6)


def test_met_loss_with_a_modification_of_the_methionine_is_a_rule_set():
    # 9eacac0 refused it ("together place"): the methionine goes with what
    # was on it, and the forms with Met-loss carry nothing there
    SearchSpaceSettings(rules=(ModRule.parse("UNIMOD:765", "variable"), ModRule.parse("UNIMOD:526@M", "variable")))


# ── boundaries F6: Lys-loss on a residue ─────────────────────────────────


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("UNIMOD:313", "on a terminal residue and on its terminus at once"),
        ("UNIMOD:313@*", "on a terminal residue and on its terminus at once"),
        ("UNIMOD:313@K", "on residue K"),
    ],
)
def test_lys_loss_on_a_residue_is_refused_with_the_rule_to_name(text, said):
    # 9eacac0: refused as two rules ("give them to separate search spaces")
    with pytest.raises(ValueError, match=said) as info:
        SearchSpaceSettings(rules=(ModRule.parse(text, "variable"),))
    assert "name 'UNIMOD:313@Protein C-term'" in str(info.value)
    assert "separate search spaces" not in str(info.value)


def test_lys_loss_at_its_terminus_is_a_rule():
    # pin
    assert ModRule.parse("UNIMOD:313@Protein C-term", "variable").sites == ("Protein C-term",)


# ── boundaries F8: fragment_channels names the right row ─────────────────


@pytest.mark.parametrize("note", ["see (item 7)", "see (item 0)", "see (item 1)"])
def test_fragment_channels_names_the_row_not_an_info_note(note):
    ok = parse_proforma("PEPTIDEK")
    modseq = f"AC[UNIMOD:368][UNIMOD:368]DEK[INFO:{note}]"
    bad = parse_proforma(modseq)
    with pytest.raises(ImpossibleCompositionError) as info:
        fragment_channels([ok, ok, bad], np.array([2, 0]), np.array([2, 2]), ChannelSettings())
    text = str(info.value)
    # 9eacac0: IndexError, or the note rewritten
    assert f"[INFO:{note}] (peptidoforms[2])" in text


# ── science F8: a terminal rule some residue can hold ────────────────────


@pytest.mark.parametrize("site", ["C-term", "N-term"])
def test_a_terminal_rule_possible_beside_some_residues_is_kept(site):
    # 9eacac0: refused for aspartate, though possible beside 15 residues
    assert ModRule.parse(f"UNIMOD:1971@{site}", "variable").sites == (site,)


def test_its_build_leaves_out_the_residues_that_cannot_hold_it(tmp_path):
    fasta = _fasta(tmp_path, "PEPTIDEKAGELLSEAFRGGDDGGD")
    s = _settings(ModRule.parse("UNIMOD:1971@C-term", "variable"))
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "PEPTIDEK-[UNIMOD:1971]" in forms
    assert not any(f.endswith("D-[UNIMOD:1971]") for f in forms)
    counts = count_search_space([fasta], s)
    assert library.peptides.num_rows == counts["peptidoforms"] + counts.get("decoy_peptidoforms", 0)


def test_a_rule_beside_a_terminal_rule_never_placed_there_is_no_combination(tmp_path):
    # UNIMOD:1971 is never placed beside D, so a methyl on D is no pair with
    # it (the mutation check's survivor S5: the pair was judged, and refused).
    fasta = _fasta(tmp_path, "PEPTIDEKAGELLSEAFRGGDDGGD")
    s = _settings(ModRule.parse("UNIMOD:1971@C-term", "variable"), ModRule.parse("Methyl@D", "variable"))
    forms = _forms(build_search_space([fasta], s))
    assert any("D[UNIMOD:34]" in f for f in forms)
    assert not any(f.endswith("D-[UNIMOD:1971]") or f.endswith("D[UNIMOD:34]-[UNIMOD:1971]") for f in forms)


# ── science F9: the surviving mutants S7, S8, S9 ─────────────────────────


def test_a_c_terminal_pair_is_judged():
    # pin (S7): the a-ion and the proline's oxidation both take the
    # C-terminal proline's carbonyl
    with pytest.raises(ValueError, match="together place"):
        SearchSpaceSettings(rules=(ModRule.parse("UNIMOD:140@C-term", "variable"),
                                   ModRule.parse("UNIMOD:369@P", "variable")))  # fmt: skip


def test_a_glycans_text_stops_at_its_group_label():
    # pin (S8)
    pf = parse_proforma("PEPN[Glycan:Hex#g1]K[#g1]")
    tm = pf.residue_mods[3][0]
    assert (tm.mod.glycan, tm.group_id) == ("Hex", "g1")


def test_a_supplied_sequence_is_compared_with_the_modified_ones():
    # pin (S9)
    with pytest.raises(ValueError):
        assign_ids(proteins=[], peptides=[dict(modified_sequence="PEPTIDE/2", sequence="PEPTIDEK")], precursors=[])


@pytest.mark.parametrize("modseq", ["PEPTIDEK/2", "PEPTIDEK/3"])
def test_a_library_peptide_has_no_charge(modseq):
    # boundaries I2: 9eacac0 kept PEPTIDEK/2 as a peptide
    with pytest.raises(ValueError, match="charge"):
        peptides(modseq)
    with pytest.raises(ValueError, match="charge"):
        assign_ids(proteins=[], peptides=[dict(modified_sequence=modseq, sequence="PEPTIDEK")], precursors=[])


# ── science F10: "Anywhere" termini in the terminal predicates ───────────


def _shown(key: str):
    # UNIMOD lists these five placements hidden, and the predicates read
    # the shown ones: the same placements, shown, as a vocabulary may
    mod = UNIMOD[key]
    return replace(mod, specificities=mod.hidden_specificities, hidden_specificities=())


@pytest.mark.parametrize("key", ["UNIMOD:1251", "UNIMOD:1252", "UNIMOD:2140"])
def test_an_anywhere_n_terminus_is_n_terminal(key):
    assert _shown(key).has_n_term_specificity
    assert _shown(key).licenses("N-term", terminal_residue="A")


@pytest.mark.parametrize("key", ["UNIMOD:298", "UNIMOD:811"])
def test_an_anywhere_c_terminus_is_c_terminal(key):
    assert _shown(key).has_c_term_specificity


def test_a_modification_placed_only_at_termini_is_terminal_only():
    assert _shown("UNIMOD:1251").has_only_terminal_specificity
    assert not _shown("UNIMOD:2140").has_only_terminal_specificity  # pin: K too


# ── the PI's decision (b): label paths are experimental ─────────────────


def test_label_paths_warn_once_as_experimental(tmp_path, monkeypatch):
    import constellation.core.sequence.protein as protein
    from constellation.core.warnings import ExperimentalWarning

    monkeypatch.setattr(protein, "_EXPERIMENTAL_WARNED", set())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mass("PEPTIDEK")
        assert not [w for w in caught if issubclass(w.category, ExperimentalWarning)]
        mass("<15N>PEPTIDEK")
        mass("PEPTIDEK[UNIMOD:259]")
        build_search_space([_fasta(tmp_path, "PEPTIDEK")], _settings(ModRule.parse("UNIMOD:259@K", "fixed")))
    said = [str(w.message) for w in caught if issubclass(w.category, ExperimentalWarning)]
    assert len(said) == 2  # the masses once, the search space once
    assert all("EXPERIMENTAL; needs SILAC test data" in s for s in said)


# ── resume: a space the fixes change is rebuilt ──────────────────────────


@pytest.mark.parametrize(
    ("rules", "labels", "revised"),
    [
        # A residue loss alone changed no byte at the fifth Claude review
        # of §2, which narrowed the revision to rules that meet (boundaries
        # F3); the sixth changes every residue loss's (min_length).
        (("UNIMOD:313@Protein C-term",), (), True),
        (("UNIMOD:313@Protein C-term", "UNIMOD:1@K"), (), True),
        (("UNIMOD:765", "UNIMOD:35@M"), (), True),
        (("UNIMOD:1419@N-term",), (("p.fa", ("15N",)),), True),
        (("UNIMOD:267@R", "UNIMOD:372@R"), (), True),
        (("UNIMOD:4@C", "UNIMOD:35@M"), (), False),
        (("UNIMOD:259@K", "UNIMOD:35@M"), (), False),
    ],
)
def test_the_spaces_the_fixes_change_carry_a_revision(rules, labels, revised):
    s = SearchSpaceSettings(rules=tuple(ModRule.parse(r, "variable") for r in rules), labels=labels)
    assert ("residue_chemistry" in search_space_revisions(s)) is revised
