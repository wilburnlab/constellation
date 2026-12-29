"""Codex's second review of ladder-evidence §2 (2026-12-25, at ``f3834a3``):
a test per finding (the plan's "§2 after Codex's second review"). Not every
one fails on ``f3834a3``: six pin behaviour that did not change (the
fixture's own difference, charge 0, a label that still covers an atom,
subsets that validate, L8's row counts, L10's four methionines), and five
others fail there only for a name that did not exist yet (Codex's third
review, L12, counted them). Several cases are Codex's own
(``/var/tmp/ladder-codex/s2check.npz3``)."""

from __future__ import annotations

import shutil
import sqlite3
import warnings
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import labelled_compositions
from constellation.massspec.library import families as families_module
from constellation.massspec.library import search_space as search_space_module
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import family_strings, peptide_families
from constellation.massspec.library.ids import ID_SCHEME_METADATA_KEY, with_content_ids
from constellation.massspec.library.io import load_library, save_library
from constellation.massspec.library.library import Library, assign_ids, attach_predictions
from constellation.massspec.library.search_space import (
    SEARCH_SPACE_METADATA_KEY,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceBudgetError,
    SearchSpaceSettings,
    StaleSearchSpaceError,
    build_search_space,
    check_search_space_layout,
    search_space_key,
)

FIXTURES = Path(__file__).parent / "data" / "search_space_resume"


def build(tmp_path: Path, *sequences: str, method: str | None = "reverse-interior", **kw) -> Library:
    """Codex's builder: one protein per sequence (A, B, ...), no missed
    cleavages, length at least 5, every m/z, charge 2, deletions on."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "p.fa"
    path.write_text("".join(f">{chr(65 + i)}\n{seq}\n" for i, seq in enumerate(sequences)))
    settings = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5, excise_initiator_met=False),
        charges=(2,),
        min_mz=0,
        max_mz=1e6,
        deletions=Deletions(),
        decoys=(DecoySet(method),) if method else (),
    )
    return build_search_space([path], replace(settings, **kw))


def lookup(lib: Library) -> dict[str, dict]:
    identity, localization, deletion = family_strings(lib)
    return {
        p["modified_sequence"]: dict(p, ident=i, local=lo, deletion=d)
        for p, i, lo, d in zip(lib.peptides.to_pylist(), identity, localization, deletion, strict=True)
    }


def peptide_id(lib: Library, modseq: str) -> int:
    return lookup(lib)[modseq]["peptide_id"]


def decoy_of(lib: Library, modseq: str) -> str:
    target = peptide_id(lib, modseq)
    return next(r["modified_sequence"] for r in lib.peptides.to_pylist() if r["decoy_of"] == target)


def precursor(lib: Library, modseq: str) -> dict:
    target = peptide_id(lib, modseq)
    return next(r for r in lib.precursors.to_pylist() if r["peptide_id"] == target)


def protein(lib: Library, accession: str) -> int:
    return next(p["protein_id"] for p in lib.proteins.to_pylist() if p["accession"] == accession)


def cli(*argv: str) -> int:
    from constellation.cli.__main__ import _build_parser

    args = _build_parser().parse_args(["massspec", "search-space", *argv])
    return args.func(args)


# ── H4: a search space older code made is rebuilt, not resumed ───────────


@pytest.mark.parametrize(
    ("made_by", "fasta", "mode"),
    [
        # without excision, which reverse-protein is refused beside since
        # decision 126 (no protein of reverse.fasta starts with M)
        ("reverse-7a7674b", "reverse.fasta", ["--decoys", "reverse-protein", "--no-initiator-met-excision"]),
        ("deletion-6c58c43", "deletion.fasta", ["--deletions"]),
        ("deletion-f3834a3", "deletion.fasta", ["--deletions"]),
    ],
)
def test_resume_rebuilds_a_search_space_older_code_made(tmp_path, capsys, made_by, fasta, mode):
    # Each fixture is a finished space (with its _SUCCESS key) that code
    # before the fixes made from the same FASTA and flags
    # (tests/data/search_space_resume/README.md); --resume took them as
    # current and printed "already built".
    shutil.copy(FIXTURES / fasta, tmp_path / fasta)
    old = tmp_path / "old"
    shutil.copytree(FIXTURES / made_by, old)
    flags = ["--fasta", str(tmp_path / fasta), "--min-mz", "0", "--missed-cleavages", "0", *mode]
    assert cli(*flags, "-o", str(old), "--resume") == 0
    assert "already built" not in capsys.readouterr().out
    assert cli(*flags, "-o", str(tmp_path / "fresh")) == 0
    resumed, fresh = load_library(old), load_library(tmp_path / "fresh")
    for name in ("proteins", "peptides", "precursors", "protein_peptide", "peptide_deletions"):
        assert getattr(resumed, name).equals(getattr(fresh, name)), name


def test_the_reverse_protein_fixture_differs_from_a_fresh_build(tmp_path):
    # What makes the old reverse-protein space stale: EDITPEP, a target of B,
    # had an edge to DECOY_A too (the first review's H2).
    shutil.copy(FIXTURES / "reverse.fasta", tmp_path / "reverse.fasta")
    cli("--fasta", str(tmp_path / "reverse.fasta"), "--min-mz", "0", "--missed-cleavages", "0",
        "--decoys", "reverse-protein", "--no-initiator-met-excision", "-o", str(tmp_path / "fresh"))  # fmt: skip
    old = load_library(FIXTURES / "reverse-7a7674b", allow_stale=True)  # it is stale (decision 124)
    fresh = load_library(tmp_path / "fresh")
    assert old.protein_peptide.num_rows == 4 and fresh.protein_peptide.num_rows == 3


def test_a_version_1_deletion_table_is_refused_when_read():
    # Version 1 gave a deletion's decoy no protein; cast to version 2 it lost
    # that decoy in a protein subset without a word.
    with pytest.raises(ValueError, match="PEPTIDE_DELETION_TABLE is version 1"):
        load_library(FIXTURES / "deletion-6c58c43")


def test_a_deletion_space_older_code_made_is_refused():
    # warned about until decision 124 (PI, 2026-12-28): refused when read,
    # and read for inspection only with allow_stale, which warns
    with pytest.raises(StaleSearchSpaceError, match="deletions mode by older code"):
        load_library(FIXTURES / "deletion-f3834a3")
    with pytest.warns(UserWarning, match="deletions mode by older code"):
        lib = load_library(FIXTURES / "deletion-f3834a3", allow_stale=True)
    with pytest.raises(StaleSearchSpaceError, match="deletions mode by older code"):
        check_search_space_layout(lib)


def test_the_key_of_a_deletion_or_reverse_protein_space_carries_its_revision(tmp_path, monkeypatch):
    fasta = tmp_path / "p.fa"
    fasta.write_text(">A\nPEPTIDEK\n")
    plain = SearchSpaceSettings()
    assert search_space_module.search_space_revisions(plain) == {}
    for settings, mode in [
        (replace(plain, deletions=Deletions()), "deletions"),
        (replace(plain, decoys=(DecoySet("reverse-protein"),),
                 digestion=replace(plain.digestion, excise_initiator_met=False)), "reverse_protein"),
    ]:
        # deletions 2 since decision 113 (2026-12-28), 3 since its review's
        # fixes the same day (decoy routes, boundaries F1)
        now = search_space_module.MODE_REVISIONS[mode]
        # reverse_protein 2 since decision 126 (refused beside excision)
        assert search_space_module.search_space_revisions(settings) == {mode: now} and now == {"deletions": 3}.get(
            mode, 2)  # fmt: skip
        before, unrelated = search_space_key([fasta], settings), search_space_key([fasta], plain)
        monkeypatch.setitem(search_space_module.MODE_REVISIONS, mode, now + 1)
        assert search_space_key([fasta], settings) != before
        assert search_space_key([fasta], plain) == unrelated
        monkeypatch.undo()


# ── H5: a modification that removes a label's last atom ───────────────────


def sulfur_space(tmp_path: Path, light_target: bool) -> Library:
    """APECPTIDEK with fixed Cys->Dha (which removes H2S, the chain's only
    sulfur), labelled 34S (and light, or a light PECPTIDEK beside it)."""
    sequences = ["APECPTIDEK", "PECPTIDEK"] if light_target else ["APECPTIDEK"]
    labels = (("A", ("34S",)),) if light_target else (("A", ("34S",)), ("A", ()))
    return build(tmp_path, *sequences, method=None, labels=labels, rules=(ModRule.parse("Cys->Dha@C", "fixed"),))


def test_a_label_a_modification_leaves_no_atom_of_is_no_edit(tmp_path):
    lib = sulfur_space(tmp_path, light_target=False)
    forms = [x for x, v in lookup(lib).items() if v["sequence"] == "PECPTIDEK"]
    # One molecule, one row since Codex's review of §2 at 21b0705 (H3,
    # decision 125): until then the light and the 34S deletion were two
    # rows of one mass, in one family. The reference spelling is the light
    # one, which writes no label that changes nothing.
    assert forms == ["PEC[UNIMOD:368]PTIDEK"]
    assert labelled_compositions([parse_proforma(x) for x in forms]).sum() == 0


def test_a_deletion_that_is_a_target_once_its_modification_removes_the_label_is_dropped(tmp_path):
    lib = sulfur_space(tmp_path, light_target=True)
    assert [x for x, v in lookup(lib).items() if v["sequence"] == "PECPTIDEK"] == ["PEC[UNIMOD:368]PTIDEK"]


def test_a_label_that_still_covers_an_atom_is_kept(tmp_path):
    # Without the modification the chain keeps its sulfur, and <34S> is an edit.
    lib = build(tmp_path, "APECPTIDEK", method=None, labels=(("A", ("34S",)), ("A", ())))
    forms = [x for x, v in lookup(lib).items() if v["sequence"] == "PECPTIDEK"]
    assert len(forms) == 2
    assert lookup(lib)[forms[0]]["local"] != lookup(lib)[forms[1]]["local"]


# ── H6: the population families are computed over ────────────────────────


def test_families_record_the_population_they_were_computed_over(tmp_path):
    lib = build(tmp_path, "APEPTIDEK", "GPEPTLDEK")
    families = peptide_families(lib)
    assert families_module.FAMILY_POPULATION_KEY in families.schema.metadata
    full = families_module.family_population(families)
    # the table's order does not change it; a subset does
    shuffled = replace(lib, peptides=lib.peptides.take(pa.array(list(range(lib.peptides.num_rows))[::-1])))
    assert families_module.family_population(peptide_families(shuffled)) == full
    keep = [precursor(lib, "PEPTIDEK")["precursor_id"]]
    subset = families_module.family_population(peptide_families(lib.subset_precursors(keep)))
    assert subset != full
    assert families_module.check_family_population(families, peptide_families(shuffled)) == full
    with pytest.raises(ValueError, match="different populations"):
        families_module.check_family_population(families, peptide_families(lib.subset_precursors(keep)))
    with pytest.raises(ValueError, match="no population"):
        families_module.check_family_population(families.cast(families.schema.remove_metadata()))


def test_a_subset_can_split_a_family_the_fingerprint_tells(tmp_path):
    # Codex's chain in miniature: CADEK and ACDEK are ACADEK less an A, ACDEK
    # and CDAEK are ACDAEK less an A, so the three are one identity family;
    # CADEK and CDAEK share no parent, and held without ACDEK they are two.
    lib = build(tmp_path, "ACADEK", "ACDAEK", method=None)
    full = {r["sequence"]: r for r in lib.peptides.join(peptide_families(lib), keys="peptide_id").to_pylist()}
    assert full["CADEK"]["identity_family"] == full["CDAEK"]["identity_family"]
    sub = lib.subset_precursors([precursor(lib, "CADEK")["precursor_id"], precursor(lib, "CDAEK")["precursor_id"]])
    split = {r["sequence"]: r for r in sub.peptides.join(peptide_families(sub), keys="peptide_id").to_pylist()}
    assert split["CADEK"]["identity_family"] != split["CDAEK"]["identity_family"]
    # which the fingerprints tell apart, so the two cannot be merged
    with pytest.raises(ValueError, match="different populations"):
        families_module.check_family_population(peptide_families(lib), peptide_families(sub))


# ── M9: a prediction does not inject the source's metadata ───────────────


def test_a_prediction_does_not_give_the_source_an_id_scheme_or_a_search_space(tmp_path):
    lib = build(tmp_path, "PEPTIDEK")
    source = assign_ids(
        proteins=[],
        peptides=[dict(modified_sequence="PPTIDEK")],
        precursors=[dict(modified_sequence="PPTIDEK", charge=2, precursor_mz=400.2)],
    )
    merged = attach_predictions(source, lib)[0]
    assert merged.peptides["peptide_id"][0].as_py() == 0
    assert not {ID_SCHEME_METADATA_KEY, SEARCH_SPACE_METADATA_KEY} & set(merged.metadata_extras)


def test_with_content_ids_refuses_a_dangling_decoy_after_such_a_merge(tmp_path):
    lib = build(tmp_path, "PEPTIDEK")
    decoy = decoy_of(lib, "PPTIDEK")
    prediction = lib.subset_precursors([precursor(lib, decoy)["precursor_id"]])

    def scramble(table: pa.Table) -> pa.Table:
        for i, name in enumerate(table.column_names):
            if name in ("peptide_id", "precursor_id", "protein_id", "decoy_of"):
                table = table.set_column(i, table.schema.field(name), pc.bit_wise_not(table[name]))
        return table

    names = ("proteins peptides precursors fragments peptide_spans span_peptide peptide_deletions "
             "protein_peptide peptide_modifications").split()  # fmt: skip
    source = replace(lib, **{k: scramble(getattr(lib, k)) for k in names}, metadata_extras={})
    merged = attach_predictions(source, prediction)[0]
    assert ID_SCHEME_METADATA_KEY not in merged.metadata_extras
    with pytest.raises(ValueError, match="not content ids"):
        with_content_ids(merged)


# ── M10: contradictory deletion provenance is refused ────────────────────


def two_set_space(tmp_path: Path) -> Library:
    return build(tmp_path, "PEPTIDEK", "GHISTALK", method=None,
                 decoys=(DecoySet("reverse-interior", 0), DecoySet("shuffle-interior", 1)))  # fmt: skip


@pytest.mark.parametrize("other", ["DECOY_B", "DECOY1_A", "DECOY1_B"])
def test_a_deletion_decoy_on_another_decoy_protein_is_refused(tmp_path, other):
    lib = two_set_space(tmp_path)
    decoy = decoy_of(lib, "PPTIDEK")
    k, to = peptide_id(lib, decoy), protein(lib, other)
    assert lookup(lib)[decoy]["decoy_set"] == 0

    def move(table: pa.Table) -> pa.Table:
        return pa.Table.from_pylist(
            [r | dict(protein_id=to) if r["peptide_id"] == k else r for r in table.to_pylist()], schema=table.schema
        )

    with pytest.raises(ValueError, match="decoy protein|no row of"):
        replace(lib, peptide_deletions=move(lib.peptide_deletions), protein_peptide=move(lib.protein_peptide))


def test_a_deletion_decoy_naming_another_parent_is_refused(tmp_path):
    lib = build(tmp_path, "PEPTIDEK")
    k = peptide_id(lib, decoy_of(lib, "PPTIDEK"))
    rows = lib.peptide_deletions.to_pylist()
    for r in rows:
        if r["peptide_id"] == k:  # EPTPIDEK less its E is PTPIDEK, a permutation of the decoy, but not PPTIDEK
            r.update(parent_sequence="EPTPIDEK", position=0, residue="E")
    with pytest.raises(ValueError, match="is not a deletion of the run"):
        replace(lib, peptide_deletions=pa.Table.from_pylist(rows, schema=lib.peptide_deletions.schema))


def test_a_peptide_both_spanned_and_a_deletion_is_a_target_of_both_routes(tmp_path):
    # M10 refused this; since decision 113 (PI, 2026-12-28: every route to a
    # molecule is recorded) the build writes it, the library holds it, and a
    # subset without the span's protein holds the peptide as a deletion only.
    lib = build(tmp_path, "APEPTIDEK", "PEPTIDEK", method=None)
    pid = peptide_id(lib, "PEPTIDEK")
    rows = [r for r in lib.peptide_deletions.to_pylist() if r["peptide_id"] == pid]
    assert [(r["parent_sequence"], r["position"], r["residue"]) for r in rows] == [("APEPTIDEK", 0, "A")]
    fam = {r["peptide_id"]: r for r in peptide_families(lib).to_pylist()}
    assert fam[pid]["is_deletion"] is False and fam[pid]["family_explanations"] == 2
    alone = lib.subset_proteins([protein(lib, "A")])
    fam = {r["peptide_id"]: r for r in peptide_families(alone).to_pylist()}
    assert fam[pid]["is_deletion"] is True


def test_a_protein_subset_still_validates(tmp_path):
    # the checks compare only what a subset holds
    lib = two_set_space(tmp_path)
    for accession in ("A", "B"):
        lib.subset_proteins([protein(lib, accession)])
    decoy = decoy_of(lib, "PPTIDEK")
    alone = lib.subset_precursors([precursor(lib, decoy)["precursor_id"]])
    alone.subset_proteins(alone.proteins["protein_id"].to_pylist())


# ── M11: a parent's deletions are made one at a time ─────────────────────


def test_a_long_parent_over_budget_makes_one_deletion_not_all(tmp_path, monkeypatch):
    made = []
    real = search_space_module._deleted

    def counting(sequence, position):  # strings made, not items yielded (third review, L11)
        made.append(position)
        return real(sequence, position)

    monkeypatch.setattr(search_space_module, "_deleted", counting)
    with pytest.raises(SearchSpaceBudgetError):
        build(tmp_path, "AG" * 4000, method=None, max_peptidoforms=1,
              digestion=Digestion(protease="No_enzyme", max_length=None, min_length=5))  # fmt: skip
    assert len(made) == 1  # was 8,000 strings of 7,999 residues (64 MB) before the refusal


# ── M12: a .dlib that maps forms of one sequence to different proteins ───


def test_a_dlib_warns_when_forms_of_one_sequence_have_different_proteins(tmp_path):
    lib = build(tmp_path, "AHEPTIDEK", "LLKHEPTIDEK", method=None,
                rules=(ModRule.parse("Acetyl@Protein N-term", "variable"),))  # fmt: skip
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_library(lib, tmp_path / "mix.dlib", format="encyclopedia.dlib")
    assert any("forms from different proteins" in str(w.message) for w in caught)
    rows = sqlite3.connect(tmp_path / "mix.dlib").execute(
        "select ProteinAccession from peptidetoprotein where PeptideSeq='HEPTIDEK'"
    ).fetchall()
    assert sorted(r[0] for r in rows) == ["A", "B"]  # the format's limit, now said


# ── M13: integers where integers are meant ───────────────────────────────


@pytest.mark.parametrize("index", [0.5, True, 1.0])
def test_a_decoy_set_index_is_an_integer(index):
    with pytest.raises(TypeError):
        DecoySet("reverse-protein", index)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (dict(charges=(2.9,)), TypeError),
        (dict(charges=(2**31,)), ValueError),
        (dict(charges=(0,)), ValueError),
        (dict(max_peptidoforms=float("nan")), TypeError),
        (dict(max_precursors=float("nan")), TypeError),
        (dict(max_precursors=-1), ValueError),
        (dict(max_variable=1.5), TypeError),
    ],
)
def test_settings_refuse_numbers_that_are_not_their_integers(change, error):
    with pytest.raises(error):
        SearchSpaceSettings(**change)


def test_integer_settings_are_python_ints():
    import numpy as np

    s = SearchSpaceSettings(charges=(np.int64(2),), max_peptidoforms=np.int32(10))
    assert type(s.charges[0]) is int and type(s.max_peptidoforms) is int
    assert type(DecoySet("reverse-interior", np.int64(1)).index) is int


# ── L6, L7: families of an INFO tag, an unknown residue, ambiguous sites ──


def families_of(*modseqs: str) -> list[tuple[str, str]]:
    lib = assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])
    identity, localization, _ = family_strings(lib)
    by = dict(zip(lib.peptides["modified_sequence"].to_pylist(), zip(identity, localization, strict=True), strict=True))
    return [by[x] for x in modseqs]


def test_an_info_tag_is_no_edit():
    [(i, lo)] = families_of("PEP[INFO:note]TIDEK")
    [(j, lp)] = families_of("PEPTIDEK")
    assert (i, lo) == (j, lp)


def test_a_label_on_an_unknown_residue_is_kept_not_refused():
    [(i, lo)] = families_of("<34S>AXPEPTIDEK")
    [(j, _)] = families_of("AXPEPTIDEK")
    assert "label:34S" in i and i != j


def test_forms_of_disjoint_possible_sites_are_not_one_localization():
    (i, lo), (j, lp) = families_of("PE(ST)[Phospho]ASTK", "PESTA(ST)[Phospho]K")
    assert i == j and lo != lp


# ── L8: a deletion decoy's rows are per distinct parent and run ───────────


def test_a_parent_held_twice_gives_its_deletion_two_rows_and_its_decoy_one(tmp_path):
    lib = build(tmp_path, "AEPTIDEKAEPTIDEK")
    deletion = peptide_id(lib, "APTIDEK")
    decoy = peptide_id(lib, decoy_of(lib, "APTIDEK"))
    rows = lib.peptide_deletions.to_pylist()
    assert sum(r["peptide_id"] == deletion for r in rows) == 2
    assert sum(r["peptide_id"] == decoy for r in rows) == 1


# ── L9: deletions off makes no molecule keys ──────────────────────────────


def test_without_deletions_no_molecule_is_keyed(tmp_path, monkeypatch):
    calls = []
    real = families_module.observable_keys
    monkeypatch.setattr(families_module, "observable_keys", lambda *a, **k: calls.append(1) or real(*a, **k))
    monkeypatch.setattr(families_module, "observable_key", lambda *a, **k: calls.append(1) or "")
    build(tmp_path, "PEPTIDEKAMSAMEGLR", deletions=None)
    assert not calls


# ── L10: a rule's limit on a deletion, apart from max_variable ────────────


def test_a_deletion_of_four_methionines_reaches_the_rules_limit_not_max_variable(tmp_path):
    lib = build(tmp_path, "AMMMMPEK", method=None, rules=(ModRule.parse("Oxidation@M:max=3", "variable"),),
                max_variable=4)  # fmt: skip
    forms = [p["modified_sequence"] for p in lib.peptides.to_pylist() if p["sequence"] == "MMMMPEK"]
    assert len(forms) == 15
    oxidations = [x.count("UNIMOD:35") for x in forms]
    assert oxidations.count(3) == 4 and oxidations.count(4) == 0
