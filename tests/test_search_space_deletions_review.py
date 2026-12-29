"""Codex's review of ladder-evidence §2 (2026-12-25): a test per finding,
each failing on ``6c58c43`` (the plan's "§2 as built, revised after
Codex's review"). Several cases are Codex's own (``/tmp/s2rev.xKST``)."""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import peptide_composition
from constellation.massspec.library import search_space as search_space_module
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.ids import with_content_ids
from constellation.massspec.library.io import load_library, save_library
from constellation.massspec.library.library import Library, assign_ids, attach_predictions
from constellation.massspec.library.schemas import PEPTIDE_DELETION_TABLE
from constellation.massspec.library.search_space import (
    SEARCH_SPACE_METADATA_KEY,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceBudgetError,
    SearchSpaceSettings,
    build_search_space,
    count_search_space,
    search_space_key,
)


def build(tmp_path: Path, *sequences: str, method: str | None = "reverse-interior", **kw) -> Library:
    """Codex's builder: one protein per sequence (P0, P1, ...), no missed
    cleavages, every m/z, charge 2, deletions on."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "proteins.fa"
    path.write_text("".join(f">P{i}\n{seq}\n" for i, seq in enumerate(sequences)))
    settings = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5, excise_initiator_met=False),
        charges=(2,),
        min_mz=0,
        max_mz=1e6,
        deletions=Deletions(),
        decoys=(DecoySet(method),) if method else (),
    )
    return build_search_space([path], replace(settings, **kw))


def family_map(lib: Library) -> dict[str, dict]:
    table = lib.peptides.join(peptide_families(lib), keys="peptide_id")
    return {r["modified_sequence"]: r for r in table.to_pylist()}


def child_decoy(lib: Library, target: str) -> dict:
    rows = lib.peptides.to_pylist()
    target_id = next(p["peptide_id"] for p in rows if p["sequence"] == target and not p["is_decoy"])
    return next(p for p in rows if p["decoy_of"] == target_id)


def only_decoy(tmp_path: Path) -> Library:
    """A library holding one decoy of a deletion and nothing else: the
    reverse-interior decoy of PPTIDEK (PEPTIDEK less its first E)."""
    lib = build(tmp_path, "PEPTIDEK")
    decoy = child_decoy(lib, "PPTIDEK")
    return lib.subset_precursors(
        [p["precursor_id"] for p in lib.precursors.to_pylist() if p["peptide_id"] == decoy["peptide_id"]]
    )


def accession_of(lib: Library) -> dict[int, str]:
    return dict(zip(lib.proteins.column("protein_id").to_pylist(), lib.proteins.column("accession").to_pylist(), strict=True))


def proteins_of(lib: Library, sequence: str) -> set[str]:
    acc = accession_of(lib)
    pids = {p["peptide_id"] for p in lib.peptides.to_pylist() if p["sequence"] == sequence}
    return {acc[r["protein_id"]] for r in lib.protein_peptide.to_pylist() if r["peptide_id"] in pids}


# ── H1: indistinguishable deletions are one family ─────────────────────


@pytest.mark.parametrize(
    "sequences,left,right",
    [
        (("PEPILTAK",), "PEPITAK", "PEPLTAK"),  # the deleted residue, I or L
        (("APEPTIDEK", "GPEPTLDEK"), "PEPTIDEK", "PEPTLDEK"),  # I/L-twin products of two parents
    ],
)
def test_il_twin_deletions_are_two_identities(tmp_path, sequences, left, right):
    """I and L are two residues (PI, 2026-12-28, decision 117): the deletion
    of an I and of an L, or I/L-twin products of two parents, are two
    explanations, each the other's identity competitor (until then one
    family, never each other's competitors)."""
    keys = family_map(build(tmp_path, *sequences))
    assert keys[left]["identity_family"] != keys[right]["identity_family"]
    assert keys[left]["localization_family"] != keys[right]["localization_family"]


@pytest.mark.parametrize("method", ["reverse-interior", "reverse-c-fixed", "shuffle-interior", "reverse-protein"])
def test_il_twin_deletion_decoys_are_two_identities(tmp_path, method):
    lib = build(tmp_path, "PEPILTAK", method=method)
    keys = family_map(lib)
    if method == "reverse-protein":
        left, right = "ATLPEP", "ATIPEP"
    else:
        left, right = (child_decoy(lib, k)["sequence"] for k in ("PEPITAK", "PEPLTAK"))
    assert keys[left]["identity_family"] != keys[right]["identity_family"]
    assert keys[left]["localization_family"] != keys[right]["localization_family"]


# ── M1: a deletion two parents explain ─────────────────────────────────


def test_a_deletion_two_parents_explain_joins_their_families(tmp_path):
    # PEPTIDEAGK is PEPATIDEAGK less an A and PEPGTIDEAGK less a G;
    # PEPATIDEGK is the first less its other A, PEPGTIDEAK the second less its
    # other G. All three are one composition, and the shared product is a
    # localization alternative of both: they are one identity family (v1 gave
    # PEPGTIDEAK an identity family of its own, the smallest parent's choice).
    lib = build(tmp_path, "PEPATIDEAGK", "PEPGTIDEAGK", method=None)
    keys = family_map(lib)
    three = ("PEPTIDEAGK", "PEPATIDEGK", "PEPGTIDEAK")
    assert len({keys[s]["identity_family"] for s in three}) == 1
    assert len({keys[s]["localization_family"] for s in three}) == 3
    assert {keys[s]["family_explanations"] for s in three} == {2}
    # the parents themselves are other families, of one explanation each
    assert keys["PEPATIDEAGK"]["identity_family"] != keys["PEPTIDEAGK"]["identity_family"]
    assert keys["PEPATIDEAGK"]["family_explanations"] == 1
    # every identity family is one composition
    by_family: dict[int, set] = {}
    for modseq, row in keys.items():
        comp = peptide_composition(parse_proforma(modseq)).formula
        by_family.setdefault((row["is_decoy"], row["identity_family"]), set()).add(comp)
    assert all(len(c) == 1 for c in by_family.values())


def test_the_families_do_not_depend_on_the_tables_order(tmp_path):
    lib = build(tmp_path, "PEPATIDEAGK", "PEPGTIDEAGK", "PEPILTAK")
    fam = peptide_families(lib)
    flipped = replace(lib, peptides=lib.peptides.take(pa.array(np.arange(lib.peptides.num_rows)[::-1])))
    again = peptide_families(flipped)
    back = again.take(pc.index_in(fam.column("peptide_id"), value_set=again.column("peptide_id")))
    assert back.equals(fam)


# ── M4: a label that changes no atom ───────────────────────────────────


def test_a_label_on_no_atom_of_the_product_is_no_edit(tmp_path):
    # PEPMTIDEK light and with every sulfur 34S: deleting its only S-bearing
    # residue gives PEPTIDEK twice, one molecule.
    path = tmp_path / "p.fa"
    path.write_text(">P\nPEPMTIDEK\n>Q\nPEPCMTIDEK\n")
    settings = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5, excise_initiator_met=False),
        labels=(("P", ()), ("P", ("34S",)), ("Q", ()), ("Q", ("34S",))),
        charges=(2,), min_mz=0, max_mz=1e6, decoys=(), deletions=Deletions(),
    )  # fmt: skip
    keys = family_map(build_search_space([path], settings))
    # one molecule, one row since Codex's review of §2 at 21b0705 (H3,
    # decision 125): until then <34S>PEPTIDEK was a row beside PEPTIDEK,
    # in its family
    assert "PEPTIDEK" in keys and "<34S>PEPTIDEK" not in keys
    # ... where the product keeps a sulfur, the label is an edit
    assert keys["PEPCTIDEK"]["identity_family"] != keys["<34S>PEPCTIDEK"]["identity_family"]
    # and the targets keep theirs
    assert keys["PEPMTIDEK"]["identity_family"] != keys["<34S>PEPMTIDEK"]["identity_family"]


# ── M3: target exclusion compares molecules ────────────────────────────


def test_a_heavy_deletion_beside_a_light_target_is_kept(tmp_path):
    path = tmp_path / "p.fa"
    path.write_text(">HEAVY\nAPEPTIDEK\n>LIGHT\nPEPTIDEK\n")
    settings = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5, excise_initiator_met=False),
        labels=(("HEAVY", ("13C",)),), charges=(2,), min_mz=0, max_mz=1e6, decoys=(), deletions=Deletions(),
    )  # fmt: skip
    lib = build_search_space([path], settings)
    keys = family_map(lib)
    assert keys["<13C>PEPTIDEK"]["is_deletion"]
    assert not keys["PEPTIDEK"]["is_deletion"]


def test_an_acetylated_terminal_deletion_beside_an_internal_target_is_kept(tmp_path):
    rules = (ModRule.parse("Acetyl@Protein N-term", "variable"),)
    alone = build(tmp_path / "a", "AHEPTIDEK", method=None, rules=rules)
    both = build(tmp_path / "b", "AHEPTIDEK", "LLKHEPTIDEK", method=None, rules=rules)
    assert family_map(alone)["[UNIMOD:1]-HEPTIDEK"]["is_deletion"]
    keys = family_map(both)
    assert keys["[UNIMOD:1]-HEPTIDEK"]["is_deletion"]
    assert not keys["HEPTIDEK"]["is_deletion"]  # the internal span's target
    counts = both.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]
    assert counts["deletions_equal_to_target"] == 1  # unacetylated HEPTIDEK, the target's molecule


# ── H2: a reversed protein's copy of a target ──────────────────────────


def test_a_target_deletion_a_reversed_protein_also_makes_is_not_on_its_decoy_protein(tmp_path):
    # EDITPEP is a deletion of B (EDITTPEP less a T) and a peptide of A
    # reversed (KEDITPEP): a hypothesis, on B alone.
    lib = build(tmp_path, "PEPTIDEK", "EDITTPEP", method="reverse-protein")
    assert proteins_of(lib, "EDITPEP") == {"P1"}
    selected = lib.subset_proteins([lib.proteins["protein_id"][0].as_py()])
    assert "EDITPEP" not in selected.peptides["sequence"].to_pylist()
    (record,) = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]["decoy_sets"]
    assert record["dropped"] >= 1


def test_a_target_a_reversed_protein_also_makes_is_not_on_its_decoy_protein(tmp_path):
    # Without deletions: EDITPEP is B's own span and a peptide of A reversed.
    lib = build(tmp_path, "PEPTIDEK", "EDITPEP", method="reverse-protein", deletions=None)
    assert proteins_of(lib, "EDITPEP") == {"P1"}
    (record,) = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]["decoy_sets"]
    assert record["dropped"] == 1


def test_validation_refuses_a_target_deletion_on_a_decoy_protein(tmp_path):
    # A reversed protein's deletion, its peptide marked a target: a target
    # whose parent is a decoy protein, which no builder makes.
    lib = build(tmp_path, "PEPTIDEK", method="reverse-protein")
    decoy_proteins = set(lib.proteins.filter(lib.proteins.column("is_decoy")).column("protein_id").to_pylist())
    row = next(r for r in lib.peptide_deletions.to_pylist() if r["protein_id"] in decoy_proteins)
    peptides = lib.peptides.to_pylist()
    for p in peptides:
        if p["peptide_id"] == row["peptide_id"]:
            p.update(is_decoy=False, decoy_set=None)
    with pytest.raises(ValueError, match="target on a decoy protein"):
        replace(lib, peptides=pa.Table.from_pylist(peptides, schema=lib.peptides.schema))


# ── H3 and M2: a decoy of a deletion under a protein subset ────────────


def test_a_deletion_decoy_alone_survives_a_subset_of_every_protein(tmp_path):
    lib = only_decoy(tmp_path)
    assert lib.peptides.num_rows == 1
    again = lib.subset_proteins(lib.proteins["protein_id"].to_pylist())
    assert again.peptides.equals(lib.peptides)
    assert again.peptide_deletions.equals(lib.peptide_deletions)


def test_a_deletion_decoy_names_its_decoy_protein(tmp_path):
    lib = build(tmp_path, "PEPTIDEK")
    decoy = child_decoy(lib, "PPTIDEK")
    assert proteins_of(lib, decoy["sequence"]) == {"DECOY_P0"}
    rows = [r for r in lib.peptide_deletions.to_pylist() if r["peptide_id"] == decoy["peptide_id"]]
    assert rows and all(accession_of(lib)[r["protein_id"]] == "DECOY_P0" and r["start"] is None for r in rows)


def test_a_protein_subset_limits_a_deletion_decoys_parents(tmp_path):
    # PEPTIDEAK is PEPATIDEAK less an A and PEPGTIDEAK less its G.
    lib = build(tmp_path, "PEPATIDEAK", "PEPGTIDEAK")
    one = lib.subset_proteins([lib.proteins["protein_id"][1].as_py()])
    decoy = child_decoy(one, "PEPTIDEAK")
    parents = {r["parent_sequence"] for r in one.peptide_deletions.to_pylist() if r["peptide_id"] == decoy["peptide_id"]}
    assert parents == {"PEPGTIDEAK"}
    # target and decoy keep corresponding explanations
    target = next(p for p in one.peptides.to_pylist() if p["sequence"] == "PEPTIDEAK")
    assert {r["parent_sequence"] for r in one.peptide_deletions.to_pylist() if r["peptide_id"] == target["peptide_id"]} == parents


# ── M5: validation ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        (dict(protein_id=None, start=100), "names part of a span"),
        (dict(protein_id=None, end=999), "names part of a span"),
        (dict(start=1), "names part of a span"),  # a decoy's row with half a span
        (dict(end=9), "names part of a span"),
        (dict(position=None), "no position"),
        (dict(parent_sequence="WWWWW", position=0, residue="W", run_length=5), "is not a deletion of the run"),
    ],
)
def test_validation_refuses_an_impossible_decoy_row(tmp_path, changes, error):
    # Each refused for its own reason (Codex's second review of §2, L10:
    # dropping the protein could be refused by the projection check alone).
    lib = only_decoy(tmp_path)
    t = lib.peptide_deletions
    rows = t.to_pylist()
    rows[0].update(changes)
    with pytest.raises(ValueError, match=error):
        replace(lib, peptide_deletions=pa.Table.from_pylist(rows, schema=t.schema))


# ── M6: deletion provenance is not lost without a word ─────────────────


def test_a_table_the_manifest_lists_must_be_there(tmp_path):
    save_library(only_decoy(tmp_path), tmp_path / "lib", format="parquet_dir")
    (tmp_path / "lib" / "peptide_deletions.parquet").rename(tmp_path / "moved")
    with pytest.raises(FileNotFoundError, match="peptide_deletions"):
        load_library(tmp_path / "lib")


def test_a_reader_that_ignores_deletions_refuses_a_space_with_them(tmp_path):
    # An older reader reads no peptide_deletions.parquet: what it builds does
    # not validate, so a space with deletions is not read as one without.
    # Not so for a library holding only decoys of deletions and no span
    # (the plan's "§2 as built, revised", decision 8): there the reader that
    # ignores the table cannot tell.
    lib = build(tmp_path, "PEPTIDEK")
    with pytest.raises(ValueError, match="PROTEIN_PEPTIDE_EDGE"):
        replace(lib, peptide_deletions=PEPTIDE_DELETION_TABLE.empty_table())
    # a protein subset keeping a target keeps it so
    one = lib.subset_proteins(lib.proteins["protein_id"][:1].to_pylist())
    with pytest.raises(ValueError, match="PROTEIN_PEPTIDE_EDGE"):
        replace(one, peptide_deletions=PEPTIDE_DELETION_TABLE.empty_table())


def test_a_dlib_export_warns_that_deletion_provenance_is_lost(tmp_path):
    lib = build(tmp_path, "PEPTIDEK", method=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_library(lib, tmp_path / "out.dlib", format="encyclopedia.dlib")
    assert any("single-residue deletion" in str(w.message) for w in caught)


# ── M7: every deletion has a fragment ladder ───────────────────────────


def test_min_parent_length_is_at_least_three():
    with pytest.raises(ValueError, match="at least 3"):
        Deletions(2)
    Deletions(3)


def test_the_shortest_deletions_compile_for_ms2(tmp_path):
    from constellation.massspec.quant.targets import targets_from_library
    from constellation.massspec.sweep import compile_queries

    lib = build(tmp_path, "ACK", digestion=Digestion(min_length=2), deletions=Deletions(3))
    assert lib.peptide_deletions.num_rows
    compile_queries(targets_from_library(lib), levels=[2], rt_window=None)


# ── M8: a space over budget is refused before its deletions are held ───


def test_a_space_over_budget_is_refused_before_its_deletions_are_made(tmp_path, monkeypatch):
    path = tmp_path / "p.fa"
    path.write_text("".join(f">P{i}\n{seq}\n" for i, seq in enumerate(
        ["PEPTIDEKAMSAMEGLRSAPPPGLTKEDITTPEPKLLGKSTPEPTIDEK"] * 1)))  # fmt: skip
    base = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5), charges=(2,), min_mz=0, max_mz=1e6, decoys=()
    )
    targets_only = count_search_space([path], base)["peptidoforms_planned"]
    made = Counter()
    real = search_space_module._deleted

    def counting(sequence, position):
        # counts each deletion's string made, below the iterator, not each
        # call (second review, L10) nor each item yielded (third review, L11)
        made[sequence] += 1
        return real(sequence, position)

    monkeypatch.setattr(search_space_module, "_deleted", counting)
    with pytest.raises(SearchSpaceBudgetError):
        build_search_space([path], replace(base, deletions=Deletions(), max_peptidoforms=targets_only))
    assert sum(made.values()) == 1  # refused at the first deletion over budget
    made.clear()
    with pytest.raises(SearchSpaceBudgetError):
        build_search_space([path], replace(base, deletions=Deletions(), max_peptidoforms=targets_only - 1))
    assert not made  # the targets alone are over: no deletion is made


# ── L1: a label bound by a file's name is in the key ───────────────────


def test_the_key_sees_which_files_a_label_binds(tmp_path):
    paths = [tmp_path / "X", tmp_path / "Y"]
    for p in paths:
        p.write_text(">X\nPEPTIDEK\n>B\nLAVTSEFK\n")
    settings = SearchSpaceSettings(labels=(("X", ("13C",)),), deletions=Deletions())
    assert search_space_key([paths[0]], settings) != search_space_key([paths[1]], settings)


# ── L2: families of every library ──────────────────────────────────────


def test_a_fixed_declaration_is_expanded_for_families():
    lib = assign_ids(
        proteins=[],
        peptides=[dict(modified_sequence="<[Carbamidomethyl]@C>ACDEFGH"), dict(modified_sequence="AC[UNIMOD:4]DEFGHK")],
        precursors=[],
    )
    fam = peptide_families(lib).to_pylist()
    expanded = assign_ids(proteins=[], peptides=[dict(modified_sequence="AC[UNIMOD:4]DEFGH")], precursors=[])
    assert fam[0]["localization_family"] == peptide_families(expanded).to_pylist()[0]["localization_family"]


def test_a_lowercase_sequence_has_the_uppercase_family():
    lower = assign_ids(proteins=[], peptides=[dict(sequence="peptidek", modified_sequence="PEPTIDEK")], precursors=[])
    upper = assign_ids(proteins=[], peptides=[dict(sequence="PEPTIDEK", modified_sequence="PEPTIDEK")], precursors=[])
    assert peptide_families(lower).column("identity_family").equals(peptide_families(upper).column("identity_family"))


def test_a_modification_of_unknown_position_has_a_family():
    lib = assign_ids(
        proteins=[],
        peptides=[dict(modified_sequence="[Oxidation]?PEMPTMDEK"), dict(modified_sequence="PEM[Oxidation]PTMDEK")],
        precursors=[],
    )
    a, b = peptide_families(lib).to_pylist()
    assert a["identity_family"] == b["identity_family"]  # the same edits
    assert a["localization_family"] != b["localization_family"]  # one placed, one not


# ── L3: a prediction keeps the source's record ─────────────────────────


def test_attaching_predictions_keeps_the_source_record(tmp_path):
    source = build(tmp_path / "s", "PEPATIDEAK", "PEPGTIDEAK")
    predicted = build(tmp_path / "p", "PEPTIDEAK", deletions=None)
    out, _ = attach_predictions(source, predicted)
    assert len(out.peptide_deletions) == len(source.subset_precursors(out.precursors["precursor_id"]).peptide_deletions)
    assert out.peptide_deletions.num_rows > 0
    assert out.metadata[SEARCH_SPACE_METADATA_KEY] == source.metadata[SEARCH_SPACE_METADATA_KEY]


# ── L4: numbers ────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", ["6", 2.8, True])
def test_min_parent_length_is_an_integer(value):
    with pytest.raises(TypeError):
        Deletions(value)


def test_a_run_longer_than_int16_is_written(tmp_path):
    lib = build(tmp_path, "A" * 32768 + "K", method=None, max_mz=1e7, digestion=Digestion(
        missed_cleavages=0, min_length=5, max_length=None, excise_initiator_met=False))  # fmt: skip
    assert sorted(lib.peptide_deletions.column("run_length").to_pylist()) == [1, 32768]  # K, and the As


def test_a_decoy_set_index_beyond_int16_is_refused():
    with pytest.raises(ValueError, match="at most 32766"):
        DecoySet("reverse-protein", 32768)
    DecoySet("reverse-protein", 32766)


def test_a_nan_mz_bound_is_refused():
    with pytest.raises(ValueError, match="must be numbers"):
        SearchSpaceSettings(min_mz=float("nan"))


# ── L5: ids, counts and four methionines ───────────────────────────────


def _scrambled(lib: Library) -> Library:
    """The library with every protein, peptide and precursor id replaced by
    an arbitrary other (not a content id)."""
    rng = np.random.default_rng(7)

    def mapping(column):
        old = column.to_pylist()
        new = rng.permutation(len(old)) * 7919 + 13
        return dict(zip(old, (int(v) for v in new), strict=True))

    prot, pep, prec = mapping(lib.proteins["protein_id"]), mapping(lib.peptides["peptide_id"]), mapping(lib.precursors["precursor_id"])

    def remap(table, **columns):
        for name, m in columns.items():
            values = [None if v is None else m[v] for v in table.column(name).to_pylist()]
            table = table.set_column(table.schema.get_field_index(name), table.schema.field(name), pa.array(values, table.schema.field(name).type))
        return table

    return Library(
        proteins=remap(lib.proteins, protein_id=prot),
        peptides=remap(lib.peptides, peptide_id=pep, decoy_of=pep),
        precursors=remap(lib.precursors, precursor_id=prec, peptide_id=pep),
        fragments=lib.fragments,
        protein_peptide=remap(lib.protein_peptide, protein_id=prot, peptide_id=pep),
        peptide_spans=remap(lib.peptide_spans, protein_id=prot),
        span_peptide=remap(lib.span_peptide, protein_id=prot, peptide_id=pep),
        peptide_modifications=remap(lib.peptide_modifications, peptide_id=pep),
        peptide_deletions=remap(lib.peptide_deletions, protein_id=prot, peptide_id=pep),
        metadata_extras={},
    )


def test_content_ids_from_other_ids_keep_every_deletion_and_family(tmp_path):
    lib = build(tmp_path, "PEPATIDEAK", "PEPGTIDEAK", "PEPILTAK")
    scrambled = _scrambled(lib)
    assert not scrambled.peptides["peptide_id"].equals(lib.peptides["peptide_id"])
    back = with_content_ids(scrambled)
    for name in ("peptides", "protein_peptide", "span_peptide", "peptide_modifications"):
        a, b = getattr(back, name), getattr(lib, name)
        keys = [c for c in a.column_names]
        sort = [(c, "ascending") for c in keys]
        assert a.take(pc.sort_indices(a, sort_keys=sort)).equals(b.take(pc.sort_indices(b, sort_keys=sort))), name
    d_sort = [(c, "ascending") for c in PEPTIDE_DELETION_TABLE.names]
    a, b = back.peptide_deletions, lib.peptide_deletions
    assert a.take(pc.sort_indices(a, sort_keys=d_sort)).equals(b.take(pc.sort_indices(b, sort_keys=d_sort)))
    fam_back = peptide_families(back).sort_by("peptide_id")
    assert fam_back.equals(peptide_families(lib).sort_by("peptide_id"))


def test_four_methionines_reach_three_oxidations_on_a_deletion(tmp_path):
    lib = build(tmp_path, "MMMMPEPK", method=None, rules=(ModRule.parse("Oxidation@M:max=3", "variable"),),
                max_variable=3)  # fmt: skip
    forms = {p["modified_sequence"] for p in lib.peptides.to_pylist() if p["sequence"] == "MMMPEPK"}
    assert len(forms) == 8
    assert "M[UNIMOD:35]M[UNIMOD:35]M[UNIMOD:35]PEPK" in forms
    parent = {p["modified_sequence"] for p in lib.peptides.to_pylist() if p["sequence"] == "MMMMPEPK"}
    assert len(parent) == 15
