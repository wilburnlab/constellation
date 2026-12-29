"""Codex's third review of ladder-evidence §2 (2026-12-25, at ``f50a2b7``):
a test per finding (the plan's "§2 after Codex's third review"). Overlaid
on ``f50a2b7`` (the Claude execution review, ``before.log``): 18 of 19
fail; one passes, the ``labelled.fasta`` case its comment pins. Of the
18, four fail only on a symbol ``f50a2b7`` lacks: the ``expected=``
keyword, ``stamp_families``, the CLI's ``_charges`` and the search
space's ``_deleted`` (the last is genuine: an eager deletion iterator
fails it at ``e92ed30``). Several cases are Codex's own
(``/var/tmp/ladder-codex/s2third``)."""

from __future__ import annotations

import shutil
import sqlite3
from dataclasses import replace

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from test_search_space_deletions_second_review import (
    FIXTURES,
    build,
    cli,
    decoy_of,
    peptide_id,
    precursor,
    protein,
)

from constellation.massspec.library.families import FAMILY_FINGERPRINT_VERSION as _FV
from constellation.core.chem.modifications import ModVocab
from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import peptide_mass
from constellation.massspec.library import search_space as search_space_module
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import (
    FAMILY_POPULATION_KEY,
    check_family_population,
    family_population,
    family_strings,
    peptide_families,
)
from constellation.massspec.library.io import load_library, save_library
from constellation.massspec.library.library import Library, assign_ids
from constellation.massspec.library.search_space import (
    Digestion,
    ModRule,
    SearchSpaceBudgetError,
    SearchSpaceSettings,
)


def peptides(*modseqs: str) -> Library:
    return assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])


# ── H7: a labelled space main made is rebuilt, from a file of either name ──


@pytest.mark.parametrize("name", ["labelled.fasta", "copy.fasta"])
def test_a_labelled_space_main_made_is_rebuilt_from_a_file_of_either_name(tmp_path, capsys, name):
    # label-7a7674b: main's code, labelled.fasta, --label labelled.fasta=13C,
    # which bound the file (every protein labelled). From a byte-identical
    # copy of another name, the label binds the accession labelled.fasta
    # alone; main's key never held a binding, and the copy's, binding no
    # file, was main's: "already built", every protein still labelled. From
    # labelled.fasta itself it rebuilt on f50a2b7 too (pinned).
    shutil.copy(FIXTURES / "labelled.fasta", tmp_path / name)
    old = tmp_path / "old"
    shutil.copytree(FIXTURES / "label-7a7674b", old)
    flags = ["--fasta", str(tmp_path / name), "--min-mz", "0", "--missed-cleavages", "0",
             "--label", "labelled.fasta=13C"]  # fmt: skip
    assert cli(*flags, "-o", str(old), "--resume") == 0
    assert "already built" not in capsys.readouterr().out
    assert cli(*flags, "-o", str(tmp_path / "fresh")) == 0
    resumed, fresh = load_library(old), load_library(tmp_path / "fresh")
    assert resumed.peptides.equals(fresh.peptides)
    labelled = {s for s in resumed.peptides.column("modified_sequence").to_pylist() if s.startswith("<13C>")}
    assert ("<13C>LAVTSEFK" in labelled) == (name == "labelled.fasta")


# ── H8: the fingerprint is of the families, not only the population ─────


def test_families_under_another_vocabulary_have_another_fingerprint():
    # Without UNIMOD, Cys->Dha's loss of the chain's sulfur is unknown, so the
    # heavy form is another identity: other families of one population,
    # which f50a2b7 certified as one.
    lib = peptides("<34S>PEC[UNIMOD:368]PTIDEK", "PEC[UNIMOD:368]PTIDEK")
    a, b = peptide_families(lib), peptide_families(lib, vocab=ModVocab())
    assert not a.equals(b)
    assert family_population(a) != family_population(b)
    with pytest.raises(ValueError, match="different populations, or by different rules"):
        check_family_population(a, b)


# ── M14: a family table is checked whole, its rows against its stamp ────


def test_a_slice_or_a_concatenation_of_family_tables_is_refused(tmp_path):
    lib = build(tmp_path, "ACADEK", "ACDAEK", method=None)
    full = peptide_families(lib)
    assert check_family_population(full) == family_population(full)
    with pytest.raises(ValueError, match="rows are not those its fingerprint was made of"):
        check_family_population(full.slice(0, 2))
    # Codex's case: CADEK's row from the whole population's families beside
    # CDAEK's from families computed without the ACDEK that joins them; the
    # concatenation keeps the first table's stamp.
    sub = lib.subset_precursors([precursor(lib, "CADEK")["precursor_id"], precursor(lib, "CDAEK")["precursor_id"]])
    part = peptide_families(sub)
    mixed = pa.concat_tables([
        full.filter(pc.equal(full.column("peptide_id"), peptide_id(lib, "CADEK"))),
        part.filter(pc.equal(part.column("peptide_id"), peptide_id(lib, "CDAEK"))),
    ])  # fmt: skip
    assert family_population(mixed) == family_population(full)
    with pytest.raises(ValueError, match="rows are not those its fingerprint was made of"):
        check_family_population(full, mixed)
    # A join keeps no stamp: the table is checked before it is joined.
    assert family_population(lib.peptides.join(full, keys="peptide_id")) is None


def test_an_expected_fingerprint_must_be_the_one_found(tmp_path):
    full = peptide_families(build(tmp_path, "ACADEK", method=None))
    assert check_family_population(full, expected=family_population(full)) == family_population(full)
    with pytest.raises(ValueError, match="was expected"):
        check_family_population(full, expected="v2.another.population")


def test_a_hand_made_family_table_is_stamped_over_its_rows():
    from constellation.massspec.library.families import stamp_families

    table = pa.table({"peptide_id": pa.array([21, 22, 23], pa.int64()),
                      "identity_family": pa.array([1, 2, 1], pa.int64()),
                      "localization_family": pa.array([11, 22, 12], pa.int64())})  # fmt: skip
    stamped = stamp_families(table, "hand-built")
    assert check_family_population(stamped).startswith(f"v{_FV}.hand-built.")
    with pytest.raises(ValueError, match="rows are not"):
        check_family_population(stamped.slice(1))
    with pytest.raises(ValueError, match="not one this code makes"):
        check_family_population(table.replace_schema_metadata({FAMILY_POPULATION_KEY: b"hand-built"}))
    with pytest.raises(ValueError, match="names a peptide twice"):
        stamp_families(pa.concat_tables([table, table]), "hand-built")


# ── M15: a search space's deletion decoys carry their whole provenance ──


def _change(table: pa.Table, peptide: int, **values) -> pa.Table:
    rows = [r | values if r["peptide_id"] == peptide else r for r in table.to_pylist()]
    return pa.Table.from_pylist(rows, schema=table.schema)


@pytest.mark.parametrize("what", ["protein", "decoy_of", "decoy_set"])
def test_a_deletion_decoy_missing_its_provenance_is_refused(tmp_path, what):
    lib = build(tmp_path, "PEPTIDEK", "GHISTALK",
                decoys=(DecoySet("reverse-interior", 0), DecoySet("shuffle-interior", 1)))  # fmt: skip
    k = peptide_id(lib, decoy_of(lib, "PPTIDEK"))
    if what == "protein":  # then a subset of its precursor and every protein lost it
        changes = dict(peptide_deletions=_change(lib.peptide_deletions, k, protein_id=None),
                       protein_peptide=lib.protein_peptide.filter(pc.field("peptide_id") != k))  # fmt: skip
    elif what == "decoy_of":  # then moved to DECOY_B unchecked, and selecting A lost it
        other = protein(lib, "DECOY_B")
        changes = dict(peptides=_change(lib.peptides, k, decoy_of=None),
                       peptide_deletions=_change(lib.peptide_deletions, k, protein_id=other),
                       protein_peptide=_change(lib.protein_peptide, k, protein_id=other))  # fmt: skip
    else:  # a null set read as set 0's prefix, and its family took another namespace
        changes = dict(peptides=_change(lib.peptides, k, decoy_set=None))
    with pytest.raises(ValueError, match="deletion decoys name .* in every row"):
        replace(lib, **changes)


# ── M16: a label beside unknown chemistry is kept; impossible chemistry refused ──


def test_a_label_beside_a_bare_mass_is_kept():
    identity, localization, _ = family_strings(peptides("<34S>PEP[+12.3]TIDEK", "PEP[+12.3]TIDEK"))
    assert identity[0] != identity[1] and localization[0] != localization[1]


def test_more_atoms_off_a_chain_than_it_holds_is_refused():
    # Two Cys->Dha on one cysteine take off two sulfurs of the chain's one.
    with pytest.raises(ValueError, match="takes more"):
        family_strings(peptides("<34S>PEC[UNIMOD:368][UNIMOD:368]PTIDEK"))


# ── M17: an INFO note does not hold a site against a fixed modification ──


def test_an_info_note_does_not_hold_a_site_against_a_fixed_modification():
    noted, plain = "<[Carbamidomethyl]@C>AC[INFO:note]DEK", "<[Carbamidomethyl]@C>ACDEK"
    identity, localization, _ = family_strings(peptides(noted, plain))
    assert identity[0] == identity[1] and localization[0] == localization[1]
    assert peptide_mass(parse_proforma(noted)) == peptide_mass(parse_proforma(plain))  # 564.22 against 621.24


# ── M18: the .dlib warning compares every form, an unmapped one too ─────


def test_a_dlib_warns_for_a_mapped_and_an_unmapped_form_of_one_sequence(tmp_path):
    forms = ["HEPTIDEK", "[UNIMOD:1]-HEPTIDEK"]
    lib = assign_ids(proteins=[dict(accession="A")], peptides=[dict(modified_sequence=x) for x in forms],
                     precursors=[dict(modified_sequence=x, charge=2, precursor_mz=500.0) for x in forms],
                     protein_peptide=[("A", forms[0])])  # fmt: skip
    with pytest.warns(UserWarning, match="forms from different proteins"):
        save_library(lib, tmp_path / "a.dlib", format="encyclopedia.dlib")
    # what the file maps is as before (pinned): the union, by sequence
    rows = sqlite3.connect(tmp_path / "a.dlib").execute(
        "select PeptideSeq, isDecoy, ProteinAccession from peptidetoprotein order by 1, 3"
    ).fetchall()
    assert rows == [("HEPTIDEK", 0, "A"), ("HEPTIDEK", 0, "UNMAPPED_HEPTIDEK")]


# ── M19: charges the queries can hold; integer rule limits ──────────────


def test_a_charge_past_what_queries_hold_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at most 127"):
        SearchSpaceSettings(charges=(128,))
    assert SearchSpaceSettings(charges=(127,)).charges == (127,)
    path = tmp_path / "p.fa"
    path.write_text(">A\nPEPTIDEK\n")
    # on f50a2b7 this built, and targets_from_library then failed on int8
    assert cli("--fasta", str(path), "--max-charge", "128", "-o", str(tmp_path / "out")) != 0


def test_the_cli_refuses_a_charge_range_before_making_it():
    from constellation.massspec.cli.search_space import _charges

    with pytest.raises(ValueError, match="within 1..127"):
        _charges(2, 10**12)  # made whole (a tuple of 10¹² ints) before it was refused
    assert _charges(2, 4) == (2, 3, 4)


@pytest.mark.parametrize("limit", [1.5, True])
def test_a_rule_limit_is_an_integer(limit):
    # 1.5 and True were a limit of one: five MMMMPEK forms at max_variable=4
    with pytest.raises((TypeError, ValueError)):
        ModRule("UNIMOD:35", ("M",), "variable", limit)


# ── L11: a long parent's deletions are made one at a time ──────────────


def test_a_long_parent_over_budget_makes_one_deletion_string(tmp_path, monkeypatch):
    # Counts the strings, below the iterator: an iterator over a list made
    # whole first (Codex's mutation) yields one and made 8,000.
    made = []
    real = search_space_module._deleted
    monkeypatch.setattr(search_space_module, "_deleted", lambda s, i: made.append(i) or real(s, i))
    with pytest.raises(SearchSpaceBudgetError):
        build(tmp_path, "AG" * 4000, method=None, max_peptidoforms=1,
              digestion=Digestion(protease="No_enzyme", max_length=None, min_length=5))  # fmt: skip
    assert len(made) == 1


# ── L13: an ambiguity group declared on two members is refused ──────────


def test_an_ambiguity_group_declared_on_two_members_is_refused():
    with pytest.raises(ValueError, match="more than one member"):
        family_strings(peptides("PEPS[Phospho#g1]T[Phospho#g1]K"))
    # declared once, in either order, it is one localization (pinned)
    _, localization, _ = family_strings(peptides("PEPS[Phospho#g1]T[#g1]K", "PEPS[#g1]T[Phospho#g1]K"))
    assert localization[0] == localization[1]
