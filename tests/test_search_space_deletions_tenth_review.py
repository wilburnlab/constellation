"""The tenth Claude review of ladder-evidence §2 (2026-12-27, of the ninth
fix round at ``924c1db``; boundaries and science + execution, under
``/var/tmp/ladder-review/claude/s2g-*.md``), with the decisions recorded in
the plan's "§2 after the tenth Claude review" (decisions 100–112). The PI
made this the last fix round of §2.

Each fails on ``924c1db`` except those marked ``pin`` in their comment:
they hold behaviour that was right there and that a mutation would break
(the science reviewer's surviving mutants, F5).
"""

from __future__ import annotations

import random
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from _search_space_routes import loss_routes

from constellation.core.sequence.proforma import format_proforma, parse_proforma
from constellation.core.sequence.protein import SiteContext, count_modforms, enumerate_modforms, peptide_mass
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.ids import canonical_peptide_key
from constellation.massspec.library.library import Library
from constellation.massspec.library.search_space import (
    MODE_REVISIONS,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    _is_label,
    build_search_space,
    count_search_space,
    search_space_revisions,
)
from constellation.massspec.peptide.ions import fragment_ladder

# ── an oracle of its own: a form's molecule, written plainly ────────────

#: residue loss → (terminus, residue, what it leaves at the terminus)
LOSSES = {
    "UNIMOD:765": ("N", "M", None), "UNIMOD:766": ("N", "M", "UNIMOD:1"),
    "UNIMOD:313": ("C", "K", None), "UNIMOD:1287": ("C", "R", None), "UNIMOD:822": ("C", "G", "UNIMOD:2"),
}  # fmt: skip


def molecule(modseq: str) -> str:
    """The canonical key of the molecule a form is: each terminal residue
    loss written as its residue's absence and what it adds (UNIMOD:822 left
    as written under a global label, whose amide keeps the glycine's heavy
    atoms)."""
    form = parse_proforma(modseq)
    seq = form.sequence
    mods = dict(form.residue_mods)
    n_term, c_term = list(form.n_term_mods), list(form.c_term_mods)

    def loss(tms):
        for tm in tms:
            if tm.mod is not None and f"{tm.mod.cv}:{tm.mod.accession}" in LOSSES:
                return f"{tm.mod.cv}:{tm.mod.accession}"
        return None

    n, c = loss(n_term), loss(c_term)
    if c is not None and not (c == "UNIMOD:822" and form.global_isotopes):
        assert seq[-1] == LOSSES[c][1]
        mods.pop(len(seq) - 1, None)
        seq = seq[:-1]
        c_term = [parse_proforma(f"A-[{LOSSES[c][2]}]").c_term_mods[0]] if LOSSES[c][2] else []
    if n is not None:
        assert seq[0] == LOSSES[n][1]
        mods = {i - 1: t for i, t in mods.items() if i > 0}
        seq = seq[1:]
        n_term = [parse_proforma(f"[{LOSSES[n][2]}]-A").n_term_mods[0]] if LOSSES[n][2] else []
    from dataclasses import replace

    out = replace(form, sequence=seq, residue_mods=mods, n_term_mods=tuple(n_term), c_term_mods=tuple(c_term))
    return canonical_peptide_key(format_proforma(out))


def _fasta(tmp_path, *sequences: str):
    path = tmp_path / "p.fa"
    path.write_text("".join(f">{chr(65 + i)}\n{seq}\n" for i, seq in enumerate(sequences)))
    return path


def _settings(*rules, excise: bool = False, min_length: int = 4, missed: int = 1, **kw) -> SearchSpaceSettings:
    return SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=missed, min_length=min_length, excise_initiator_met=excise),
        charges=(2,), min_mz=0, max_mz=1e6,
        rules=tuple(ModRule.parse(r, k) for r, k in rules), **kw,
    )  # fmt: skip


def _forms(library) -> list[str]:
    return sorted(library.peptides.column("modified_sequence").to_pylist())


def _twice(library) -> dict:
    seen: dict[tuple[str, bool], list[str]] = {}
    for p in library.peptides.to_pylist():
        seen.setdefault((molecule(p["modified_sequence"]), p["is_decoy"]), []).append(p["modified_sequence"])
    return {k: v for k, v in seen.items() if len(v) > 1}


def _claims(library, modseq: str) -> set[str]:
    """The accessions of the proteins claiming a peptidoform."""
    pid = library.peptides.filter(pc.equal(library.peptides.column("modified_sequence"), modseq))
    assert pid.num_rows == 1, modseq
    edges = library.protein_peptide.filter(pc.equal(library.protein_peptide.column("peptide_id"), pid["peptide_id"][0]))
    prot = library.proteins.filter(pc.is_in(library.proteins.column("protein_id"), value_set=edges["protein_id"]))
    return set(prot.column("accession").to_pylist())


def _edge_losses(library, modseq: str) -> set[tuple[str | None, str | None]]:
    pid = library.peptides.filter(pc.equal(library.peptides.column("modified_sequence"), modseq))["peptide_id"][0]
    rows = library.span_peptide.filter(pc.equal(library.span_peptide.column("peptide_id"), pid))
    return set(zip(rows.column("n_loss").to_pylist(), rows.column("c_loss").to_pylist(), strict=True))


# ── science F1–F3, boundaries F2, the fixer's (a): one molecule, one row ─


def test_a_766_form_is_its_acetylated_rest(tmp_path):
    # 924c1db: [UNIMOD:766]-MPEPTIDEK beside [UNIMOD:1]-PEPTIDEK (32,829
    # human protein-N-terminal spans)
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR")
    s = _settings(("UNIMOD:766", "variable"), ("Acetyl@Protein N-term", "variable"), excise=True)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "[UNIMOD:1]-PEPTIDEK" in forms and not [f for f in forms if "UNIMOD:766" in f]
    assert (("UNIMOD:766", None)) in _edge_losses(library, "[UNIMOD:1]-PEPTIDEK")
    assert not _twice(library)


def test_a_c_terminal_loss_is_the_shorter_span(tmp_path):
    # 924c1db: MQKR-[UNIMOD:1287] beside MQK (89,727 human forms)
    fasta = _fasta(tmp_path, "GGRMQKRLLEAGR")
    s = _settings(("UNIMOD:1287@C-term", "variable"), missed=1, min_length=3)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "MQK" in forms and "MQKR-[UNIMOD:1287]" not in forms
    assert (None, "UNIMOD:1287") in _edge_losses(library, "MQK")
    assert not _twice(library)


def test_a_lys_loss_is_the_deletion_of_its_lysine(tmp_path):
    # 924c1db: AAGRPEPTIDEK-[UNIMOD:313] beside the deletion AAGRPEPTIDE
    fasta = _fasta(tmp_path, "AAGRPEPTIDEK")
    s = _settings(("UNIMOD:313@Protein C-term", "variable"), deletions=Deletions(min_parent_length=4))
    library = build_search_space([fasta], s)
    rows = {p["modified_sequence"]: p for p in library.peptides.to_pylist()}
    # one row, written as its molecule since decision 126 (AAGRPEPTIDE, the
    # Lys-loss on its span's edge), and the deletion of the lysine a route
    # of it (until then, beside AAGRPEPTIDEK-[UNIMOD:313], it could not say
    # how it made the row)
    assert "AAGRPEPTIDE" in rows and (None, "UNIMOD:313") in _edge_losses(library, "AAGRPEPTIDE")
    deleted = set(library.peptide_deletions.column("peptide_id").to_pylist())
    assert rows["AAGRPEPTIDE"]["peptide_id"] in deleted
    assert not _twice(library)


def test_a_gly_loss_is_the_amidated_shorter_span(tmp_path):
    # 924c1db: GTDMPDRG-[UNIMOD:822] beside GTDMPDR-[UNIMOD:2]
    fasta = _fasta(tmp_path, "GTDMPDRG")
    s = _settings(("UNIMOD:822@Protein C-term", "variable"), ("Amidated@C-term", "variable"), min_length=4)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "GTDMPDR-[UNIMOD:2]" in forms and "GTDMPDRG-[UNIMOD:822]" not in forms
    assert (None, "UNIMOD:822") in _edge_losses(library, "GTDMPDR-[UNIMOD:2]")
    assert not _twice(library)


def test_a_gly_loss_under_a_label_is_not_the_amidated_form(tmp_path):
    # pin: under 15N the 822 amide keeps the glycine's heavy nitrogen, so
    # the two are different molecules (decisions 92 and 104) and both are built
    fasta = _fasta(tmp_path, "GTDMPDRG")
    s = _settings(("UNIMOD:822@Protein C-term", "variable"), ("Amidated@C-term", "variable"), min_length=4,
                  labels=(("p.fa", ("15N",)),))  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        forms = _forms(build_search_space([fasta], s))
        assert {"<15N>GTDMPDR-[UNIMOD:2]", "<15N>GTDMPDRG-[UNIMOD:822]"} <= set(forms)
        assert mass("<15N>GTDMPDRG-[UNIMOD:822]") - mass("<15N>GTDMPDR-[UNIMOD:2]") == pytest.approx(0.997035, abs=2e-6)


def mass(modseq: str) -> float:
    return peptide_mass(parse_proforma(modseq))


def test_a_met_loss_whose_molecule_another_protein_spells_keeps_its_protein(tmp_path):
    # 924c1db: AEPTIDEK claimed by B alone (A's Met-loss form skipped with its
    # claim; 8 molecules of the first 3,000 human proteins, excision off)
    fasta = _fasta(tmp_path, "MAEPTIDEKR", "GGKAEPTIDEK")
    s = _settings(("UNIMOD:765", "variable"), missed=0)
    library = build_search_space([fasta], s)
    assert _claims(library, "AEPTIDEK") == {"A", "B"}
    assert ("UNIMOD:765", None) in _edge_losses(library, "AEPTIDEK")
    assert "[UNIMOD:765]-MAEPTIDEK" not in _forms(library)


def test_a_fixed_met_loss_beside_another_proteins_span_is_one_row(tmp_path):
    # the fixer's (a): 924c1db built [UNIMOD:765]-MAEPTIDEK beside AEPTIDEK
    # (232 human forms at min_length 6)
    fasta = _fasta(tmp_path, "MAEPTIDEKR", "GGKAEPTIDEK")
    s = _settings(("UNIMOD:765", "fixed"), missed=0, min_length=6)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "AEPTIDEK" in forms and "[UNIMOD:765]-MAEPTIDEK" not in forms
    assert _claims(library, "AEPTIDEK") == {"A", "B"}
    assert not _twice(library)


def test_partial_coverage_keeps_only_the_molecule_no_other_route_makes(tmp_path):
    # science F3: 924c1db built [UNIMOD:765]-MAEPTIDEK beside AEPTIDEK; the
    # amidated Met-loss form, which no other route makes, stays (pin of V2)
    fasta = _fasta(tmp_path, "MAEPTIDEK", "GGKAEPTIDEKR")
    s = _settings(("UNIMOD:765", "variable"), ("Amidated@Protein C-term", "variable"), missed=0)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "[UNIMOD:765]-MAEPTIDEK" not in forms and "AEPTIDEK" in forms
    # written as its molecule since decision 126
    assert "AEPTIDEK-[UNIMOD:2]" in forms and _edge_losses(library, "AEPTIDEK-[UNIMOD:2]") == {("UNIMOD:765", None)}
    assert _claims(library, "AEPTIDEK") == {"A", "B"}
    assert not _twice(library)


@pytest.mark.parametrize("kind", ["variable", "fixed"])
def test_a_met_loss_target_stays_a_target_beside_the_deletion_of_its_met(tmp_path, kind):
    # boundaries F2a: under a variable Met-loss 924c1db made the molecule a
    # deletion only, with no span edge (under a fixed one it kept the
    # target: a pin)
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR")
    s = _settings(("UNIMOD:765", kind), deletions=Deletions(min_parent_length=4), missed=0)
    library = build_search_space([fasta], s)
    rows = {p["modified_sequence"]: p for p in library.peptides.to_pylist()}
    # written as its molecule since decision 126: a target by its span, the
    # deletion of its Met a route of it (until then, beside the target
    # [UNIMOD:765]-MPEPTIDEK, the deletion could not say how it made it)
    assert "PEPTIDEK" in rows and not rows["PEPTIDEK"]["is_decoy"]
    assert _edge_losses(library, "PEPTIDEK") == {("UNIMOD:765", None)}
    assert _claims(library, "PEPTIDEK") == {"A"}
    deleted = set(library.peptide_deletions.column("peptide_id").to_pylist())
    assert rows["PEPTIDEK"]["peptide_id"] in deleted


def test_a_met_loss_is_not_lost_to_a_deletion_dropped_as_an_il_twin(tmp_path):
    # boundaries F2b: 924c1db built SEPTLDEK under no spelling (its Met-loss
    # skipped for the deletion, the deletion dropped as SEPTIDEK's I/L twin)
    fasta = _fasta(tmp_path, "MSEPTLDEKAAGR", "GGRSEPTIDEKAAR")
    s = _settings(("UNIMOD:765", "variable"), deletions=Deletions(min_parent_length=4), missed=0)
    library = build_search_space([fasta], s)
    by_molecule = {molecule(f): f for f in _forms(library)}
    assert "SEPTLDEK" in by_molecule
    assert "A" in _claims(library, by_molecule["SEPTLDEK"])


def test_no_decoy_is_a_targets_molecule(tmp_path):
    # boundaries F6: with excision off a decoy SSSVEQK (of SQEVSSK) beside
    # the target [UNIMOD:765]-MSSSVEQK (15 human pairs)
    fasta = _fasta(tmp_path, "MSSSVEQKR", "GGRSQEVSSKAAR")
    s = _settings(("UNIMOD:765", "variable"), missed=0)
    library = build_search_space([fasta], s)
    peptides = library.peptides.to_pylist()
    targets = {molecule(p["modified_sequence"]) for p in peptides if not p["is_decoy"]}
    decoys = {molecule(p["modified_sequence"]) for p in peptides if p["is_decoy"]}
    assert "SSSVEQK" in targets
    assert not targets & decoys


def test_a_decoy_met_loss_form_is_not_a_targets_molecule(tmp_path):
    # boundaries F6, the other way: a decoy [UNIMOD:765]-M… whose molecule
    # is a target's (pin: 924c1db held this one)
    fasta = _fasta(tmp_path, "MREVEQEQKGGR", "AAKQEQEVERGGK")
    s = _settings(("UNIMOD:765", "variable"), missed=0)
    library = build_search_space([fasta], s)
    peptides = library.peptides.to_pylist()
    targets = {molecule(p["modified_sequence"]) for p in peptides if not p["is_decoy"]}
    decoys = {molecule(p["modified_sequence"]) for p in peptides if p["is_decoy"]}
    assert not targets & decoys


POOL = [("UNIMOD:765", "variable"), ("Oxidation@M", "variable"), ("Acetyl@Protein N-term", "variable"),
        ("UNIMOD:766", "variable"), ("UNIMOD:313@Protein C-term", "variable"), ("UNIMOD:1287@C-term", "variable"),
        ("UNIMOD:822@Protein C-term", "variable"), ("Amidated@C-term", "variable"), ("Deamidated@N,Q", "variable"),
        ("UNIMOD:737@N-term", "fixed")]  # fmt: skip


@pytest.mark.parametrize("seed", range(4))
def test_random_builds_hold_no_molecule_twice(tmp_path, seed):
    # 924c1db: seeds 1 and 2 hold a molecule twice (EDITPEPK-[313] beside
    # EDITPEP; [766]-MSTDEQK beside [1]-STDEQK), which the ninth review's
    # 765-only normaliser could not see
    fasta = _fasta(tmp_path, "MPEPTIDEKMAGELLSEAFR", "MMSTDEQKGGGKR", "MKMSTEPKGGMK", "MEDITPEPK", "GGKELEAKR",
                   "GTDMPDRGMQKR", "MAEPTIDEKR", "GGKAEPTIDEK")  # fmt: skip
    rnd = random.Random(seed)
    for _ in range(5):
        rules = [("UNIMOD:765", "variable"), *rnd.sample(POOL[1:], rnd.randint(1, 3))]
        s = _settings(
            *rules, excise=rnd.random() < 0.5, min_length=rnd.choice([2, 3, 4]), missed=rnd.choice([0, 1]),
            deletions=Deletions(min_parent_length=rnd.choice([3, 4, 5])) if rnd.random() < 0.6 else None,
            max_variable=rnd.choice([1, 2]),
        )  # fmt: skip
        library = build_search_space([fasta], s)
        counts = library.metadata["x.constellation.search_space"]["counts"]
        counted = count_search_space([fasta], s)["peptidoforms_planned"]
        assert counted == counts["peptidoforms_planned"] >= counts["peptidoforms_enumerated"]
        assert not _twice(library), (rules, s.digestion, s.deletions, _twice(library))
        # every protein that makes a molecule claims it
        for p in library.peptides.filter(pc.invert(library.peptides.column("is_decoy"))).to_pylist():
            assert _claims(library, p["modified_sequence"]) or p["peptide_id"] in set(
                library.peptide_deletions.column("peptide_id").to_pylist()
            )


def test_a_modification_on_the_met_loss_rest_is_one_molecule(tmp_path):
    # science F5, mutant V4 (the rest's residue indices unshifted): pin
    fasta = _fasta(tmp_path, "MPEMKR")
    s = _settings(("UNIMOD:765", "variable"), ("Oxidation@M", "variable"), excise=True, min_length=3)
    library = build_search_space([fasta], s)
    assert not _twice(library)
    assert "PEM[UNIMOD:35]K" in _forms(library)


# ── boundaries F1: a fixed loss that min_length forbids ─────────────────


@pytest.mark.parametrize(
    ("protein", "rules", "min_length", "absent"),
    [("MKAAGR", [("UNIMOD:765", "fixed")], 2, {"MK"}),
     ("MSKLLR", [("UNIMOD:765", "fixed")], 3, {"MSK"}),
     ("AARGGK", [("UNIMOD:313@Protein C-term", "fixed")], 3, {"GGK"}),
     ("MAGK", [("UNIMOD:313@Protein C-term", "fixed"), ("UNIMOD:765", "variable")], 3, {"[UNIMOD:765]-MAGK"}),
     ("MAGK", [("UNIMOD:313@Protein C-term", "fixed"), ("UNIMOD:765", "variable")], 4, {"MAGK", "[UNIMOD:765]-MAGK"}),
     ("MAGSTK", [("UNIMOD:313@Protein C-term", "fixed"), ("UNIMOD:765", "variable")], 5, {"[UNIMOD:765]-MAGSTK"})],
)  # fmt: skip
def test_a_fixed_loss_min_length_forbids_makes_no_form(tmp_path, protein, rules, min_length, absent):
    fasta = _fasta(tmp_path, protein)
    s = _settings(*rules, min_length=min_length, missed=0)
    library = build_search_space([fasta], s)
    forms = set(_forms(library))
    assert not forms & absent, forms
    for f in forms:
        form = parse_proforma(f)
        if form.sequence.startswith("M") and any(r == "UNIMOD:765" and k == "fixed" for r, k in rules):
            assert "UNIMOD:765" in f  # never the Met kept
    counts = library.metadata["x.constellation.search_space"]["counts"]
    assert count_search_space([fasta], s)["peptidoforms_planned"] == counts["peptidoforms_planned"]


def test_a_fixed_loss_too_short_is_replaced_by_a_variable_alternative():
    # a variable modification at the slot stands in for the fixed loss
    kw = dict(fixed={"Protein N-term": "UNIMOD:765"}, variable={"Protein N-term": "UNIMOD:1"},
              context=SiteContext(True, True), skip_unlicensed=True, min_remaining=6)  # fmt: skip
    forms = [format_proforma(f) for f in enumerate_modforms("MPEPTK", **kw)]
    assert forms == ["[UNIMOD:1]-MPEPTK"]
    assert count_modforms("MPEPTK", **kw) == 1


# ── boundaries F3: the deletion floor ───────────────────────────────────


def test_a_deletions_residue_loss_leaves_the_deletions_own_minimum(tmp_path):
    # 924c1db: at min_length 7, min_parent_length 6, Met-loss deletion
    # molecules of 5 residues beside 6-residue deletions (mutant L3)
    # and a Met-loss on a 7-residue deletion, a 6-residue molecule, is built
    # (mutant L3: the floor min_length)
    fasta = _fasta(tmp_path, "MAEPTIKR", "GGRAAPEPTIKR", "MGEPSTIKR")
    s = _settings(("UNIMOD:765", "variable"), min_length=7, missed=0, deletions=Deletions(min_parent_length=6))
    library = build_search_space([fasta], s)
    deleted = set(library.peptide_deletions.column("peptide_id").to_pylist())
    rows = {p["modified_sequence"]: p["peptide_id"] for p in library.peptides.to_pylist()}
    shortest = min(len(molecule(f)) for f, pid in rows.items() if pid in deleted)
    assert shortest == 6
    # written as its molecule since decision 126, the deletion's Met-loss on
    # its deletion row
    assert rows.get("GEPTIK") in deleted
    assert ("GEPTIK", "UNIMOD:765", None) in loss_routes(library)


# ── science (b): the compound dipeptide ─────────────────────────────────


def test_the_compound_dipeptide_is_built_beside_a_variable_c_terminal_modification():
    # 924c1db: [UNIMOD:765]-MK[UNIMOD:1][UNIMOD:259] missing when a variable
    # Amidated is offered at the C-terminus
    kw = dict(fixed={"Protein C-term": "UNIMOD:313", "K": "UNIMOD:259"},
              variable={"Protein N-term": "UNIMOD:765", "K": "UNIMOD:1", "C-term": "UNIMOD:2"},
              context=SiteContext(True, True), skip_unlicensed=True, max_variable=3)  # fmt: skip
    forms = enumerate_modforms("MK", **kw)
    spelled = [format_proforma(f) for f in forms]
    assert count_modforms("MK", **kw) == len(spelled) == len(set(spelled))
    assert "[UNIMOD:765]-MK[UNIMOD:1][UNIMOD:259]" in spelled
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        assert mass("[UNIMOD:765]-MK[UNIMOD:1][UNIMOD:259]") == pytest.approx(196.130291, abs=2e-6)


# ── science F6: UNIMOD:923 is chemistry ─────────────────────────────────


def test_923_is_heavy_diglycine_on_a_light_lysine(monkeypatch):
    # 924c1db: PEPK[259][923]R refused (decision 91 read 923 as a label)
    assert mass("PEPK[UNIMOD:259][UNIMOD:923]R") == pytest.approx(753.419376, abs=2e-6)
    assert mass("PEPK[UNIMOD:188][UNIMOD:923]R") == pytest.approx(751.425306, abs=2e-6)
    from constellation.core.chem.modifications import UNIMOD

    assert not _is_label(UNIMOD["UNIMOD:923"])
    assert _is_label(UNIMOD["UNIMOD:853"]) and _is_label(UNIMOD["UNIMOD:2122"])  # pin: question (c)
    from constellation.core.sequence import protein

    monkeypatch.setattr(protein, "_EXPERIMENTAL_WARNED", set())
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        fragment_ladder(parse_proforma("PEPK[UNIMOD:923]R"))


@pytest.mark.parametrize("modseq", ["PEPTIDEK[UNIMOD:737]", "[UNIMOD:737]-PEPTIDEK[UNIMOD:737]"])
def test_a_tmt_ladder_does_not_warn(monkeypatch, modseq):
    # science F5, mutant W1: pin (warned once a process, so the record of
    # what was warned is emptied first)
    from constellation.core.sequence import protein

    monkeypatch.setattr(protein, "_EXPERIMENTAL_WARNED", set())
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        fragment_ladder(parse_proforma(modseq))
        mass(modseq)


# ── science F4: neutral losses after a residue loss ─────────────────────


@pytest.mark.parametrize(("lossy", "plain"), [("PEPTIDEK-[UNIMOD:313]", "PEPTIDE"),
                                              ("AAAAK-[UNIMOD:313]", "AAAA"),
                                              ("PEPTIDERK-[UNIMOD:313]", "PEPTIDER")])  # fmt: skip
def test_a_removed_residue_licenses_no_neutral_loss(lossy, plain):
    # 924c1db: PEPTIDEK-[313] with NH3 losses gave ions PEPTIDE has not (the
    # last case, whose R licenses NH3 either way, a pin against over-masking)
    def ions(modseq):
        table, _t = fragment_ladder(parse_proforma(modseq), neutral_losses=["H2O", "NH3"], max_fragment_charge=2)
        mz = table.column("mz_theoretical").to_numpy()
        return sorted(round(float(x), 5) for x in mz[np.isfinite(mz)])

    assert ions(lossy) == ions(plain)


# ── boundaries F4: Koina's dead-bond count ──────────────────────────────


def test_koina_counts_the_fragments_on_dead_bonds(tmp_path):
    fasta = _fasta(tmp_path, "MPEPTIDEKLVNELTEFAKSAMPLER")
    s = _settings(("UNIMOD:765", "variable"), missed=0, min_length=6, decoys=())
    library = build_search_space([fasta], s)
    # Since decision 126 a search space writes every row as its molecule
    # (PEPTIDEK), so none has a dead bond: a library another producer wrote
    # through the loss ([UNIMOD:765]-MPEPTIDEK) still has one
    _out, plain = _koina(library)
    assert plain.n_dead_bond_fragments == 0
    peptides = library.peptides
    spelled = ["[UNIMOD:765]-MPEPTIDEK" if m == "PEPTIDEK" else m
               for m in peptides.column("modified_sequence").to_pylist()]  # fmt: skip
    assert "[UNIMOD:765]-MPEPTIDEK" in spelled
    peptides = peptides.set_column(peptides.schema.get_field_index("modified_sequence"), "modified_sequence",
                                   pa.array(spelled, pa.string()))  # fmt: skip
    peptides = peptides.set_column(peptides.schema.get_field_index("sequence"), "sequence",
                                   pa.array([parse_proforma(m).sequence for m in spelled], pa.string()))  # fmt: skip
    library = Library(proteins=library.proteins, peptides=peptides, precursors=library.precursors,
                      fragments=library.fragments, protein_peptide=library.protein_peptide)  # fmt: skip
    out, stats = _koina(library)
    dead = out.metadata_extras["x.massspec.prediction.report"]["fragments_on_dead_bonds"]
    assert dead > 0 and stats.n_dead_bond_fragments == dead


def _koina(library):
    from constellation.massspec.library.koina.api import predict_library

    class Client:
        model_inputs = {"peptide_sequences": ((-1, 1), "BYTES"), "precursor_charges": ((-1, 1), "INT32"),
                        "collision_energies": ((-1, 1), "FP32"), "fragmentation_types": ((-1, 1), "BYTES")}  # fmt: skip
        model_outputs = {"intensities": "FP32", "mz": "FP32", "annotation": "BYTES"}

        def predict(self, arrays, **_):
            import re

            seqs = [str(x) for x in np.asarray(arrays["peptide_sequences"]).ravel()]
            inten = np.full((len(seqs), 58), -1.0)
            mz = np.full((len(seqs), 58), -1.0)
            ann = np.full((len(seqs), 58), b"", dtype=object)
            for i, sq in enumerate(seqs):
                n = len(re.sub(r"\[[^\]]*\]|-", "", sq))
                j = 0
                for t in ("b", "y"):
                    for k in range(1, n):
                        inten[i, j], mz[i, j], ann[i, j] = 0.5, 300.0, f"{t}{k}+1".encode()
                        j += 1
            return {"intensities": inten, "mz": mz, "annotation": ann}

    return predict_library(library=library, ms2_model_name="Prosit_2025_intensity_22PTM", rt_model_name=None,
                           collision_energy=30.0, ms2_client=Client(), on_unsupported="skip")  # fmt: skip


# ── boundaries F5, F7, I2 ───────────────────────────────────────────────


def test_a_light_entry_beside_a_label_revises_the_space():
    # boundaries F5: 924c1db kept 2c9e0df's key (labels 1) for a space whose
    # experimental record no longer lists the light entry
    s = _settings(labels=(("p.fa", ()), ("p.fa", ("13C",))))
    assert search_space_revisions(s)["labels"] == MODE_REVISIONS["labels"] == 4  # 3 since the merge with PR B, 4 since decision 125


@pytest.mark.parametrize("bad", [True, 2.5, float("nan"), np.float64(3.0)])
def test_min_remaining_is_an_integer(bad):
    kw = dict(variable={"Protein N-term": "UNIMOD:765"}, context=SiteContext(True, True), skip_unlicensed=True)
    with pytest.raises(ValueError, match="min_remaining"):
        enumerate_modforms("MAGK", min_remaining=bad, **kw)
    with pytest.raises(ValueError, match="min_remaining"):
        count_modforms("MAGK", min_remaining=bad, **kw)
    assert count_modforms("MAGK", min_remaining=np.int64(3), **kw) == 2  # pin: numpy integers are integers


def test_a_library_from_an_older_prediction_layout_says_so():
    # boundaries I2: 924c1db said only "describe different molecules"
    from constellation.massspec.library.fragment_abundance import LibraryFragments
    from constellation.massspec.library.prediction import PREDICTION_LAYOUT

    empty = pa.table({"precursor_id": pa.array([], pa.int64())})
    old = LibraryFragments(source=empty, coverage={"ion_types": ["b", "y"]}, layout=None)
    assert "older layout" in old._layout_hint() and str(PREDICTION_LAYOUT) in old._layout_hint()
    assert LibraryFragments(source=empty, coverage={}, layout=PREDICTION_LAYOUT)._layout_hint() == ""


def test_a_prediction_records_its_layout(tmp_path):
    from constellation.massspec.library.prediction import PREDICTION_LAYOUT
    from constellation.massspec.library.prediction.run import LAYOUT_KEY

    fasta = _fasta(tmp_path, "MPEPTIDEKLVNELTEFAK")
    library = build_search_space([fasta], _settings(missed=0, min_length=6, decoys=()))
    from constellation.massspec.library.koina.api import predict_library

    class Client:
        model_inputs = {"peptide_sequences": ((-1, 1), "BYTES"), "precursor_charges": ((-1, 1), "INT32"),
                        "collision_energies": ((-1, 1), "FP32"), "fragmentation_types": ((-1, 1), "BYTES")}  # fmt: skip
        model_outputs = {"intensities": "FP32", "mz": "FP32", "annotation": "BYTES"}

        def predict(self, arrays, **_):
            n = len(np.asarray(arrays["peptide_sequences"]).ravel())
            ann = np.full((n, 2), b"", dtype=object)
            ann[:, 0] = b"y1+1"
            return {"intensities": np.full((n, 2), 0.5), "mz": np.full((n, 2), 300.0), "annotation": ann}

    out, _stats = predict_library(library=library, ms2_model_name="Prosit_2025_intensity_22PTM", rt_model_name=None,
                                  collision_energy=30.0, ms2_client=Client(), on_unsupported="skip")  # fmt: skip
    assert out.metadata_extras[LAYOUT_KEY] == PREDICTION_LAYOUT


# ── the edge's loss is held to its span ─────────────────────────────────


def test_an_edges_loss_must_remove_its_spans_residue(tmp_path):
    from dataclasses import replace

    fasta = _fasta(tmp_path, "MAEPTIDEKR", "GGKAEPTIDEK")
    library = build_search_space([fasta], _settings(("UNIMOD:765", "variable"), missed=0))
    edges = library.span_peptide
    lossy = pc.is_valid(edges.column("n_loss"))
    assert pc.any(lossy).as_py()
    wrong = edges.set_column(
        edges.schema.get_field_index("n_loss"), "n_loss",
        pc.if_else(lossy, pa.scalar("UNIMOD:313"), edges.column("n_loss")),
    )  # fmt: skip
    with pytest.raises(ValueError, match="residue loss"):
        replace(library, span_peptide=wrong)
    cleared = edges.set_column(edges.schema.get_field_index("n_loss"), "n_loss", pa.nulls(edges.num_rows, pa.string()))
    with pytest.raises(ValueError, match="not its peptide's"):
        replace(library, span_peptide=cleared)


@pytest.mark.parametrize(("label", "rows"), [("13C", 1), ("D", 1), ("15N", 2)])
def test_a_gly_loss_under_a_label_is_the_amidated_form_where_it_weighs_the_same(tmp_path, label, rows):
    # 924c1db built both under any label (and with none); decision 104
    fasta = _fasta(tmp_path, "GTDMPDRG")
    s = _settings(("UNIMOD:822@Protein C-term", "variable"), ("Amidated@C-term", "variable"), min_length=4,
                  labels=(("p.fa", (label,)),))  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        library = build_search_space([fasta], s)
    forms = [f for f in _forms(library) if f.endswith(("GTDMPDR-[UNIMOD:2]", "GTDMPDRG-[UNIMOD:822]"))]
    assert len(forms) == rows, forms


@pytest.mark.parametrize("max_mz", [1e6, 700.0])
def test_an_edges_loss_survives_a_dropped_row_before_it(tmp_path, max_mz):
    # the fixer's own check (the science reviewer's g7_attrib.py on 3,000
    # human proteins): an edge's loss looked up by its row's index after
    # rows out of range were dropped, so MARGKAK's edge to ARGKAK said no
    # loss and the library refused itself
    fasta = _fasta(tmp_path, "WWWWWWWWWWWWWWWWWWWKAAAAGGGGK", "MARGKAKEEGR", "GGRGKARGKAKAKR")
    s = SearchSpaceSettings(digestion=Digestion(missed_cleavages=2, min_length=6), charges=(1,), min_mz=0,
                            max_mz=max_mz, rules=(ModRule.parse("UNIMOD:765", "variable"),))  # fmt: skip
    library = build_search_space([fasta], s)
    assert _edge_losses(library, "ARGKAK") == {("UNIMOD:765", None), (None, None)}
    assert _claims(library, "ARGKAK") == {"B", "C"}
