"""The Claude review of ladder-evidence §2's third fix round (2026-12-25, at
``e92ed30``; boundaries, science and execution, under
``scratchpad/review/claude/s2-*.md``): a test per finding (the plan's "§2
after the Claude review of the third fix round").

Each fails on ``e92ed30`` except those marked ``pin`` in their comment: they
hold behaviour that was right there and that a mutation of this round's
fixes would break (the execution reviewer's surviving mutants, F7).
"""

from __future__ import annotations

import sqlite3
import warnings
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from test_search_space_deletions_second_review import build, decoy_of, peptide_id, precursor, protein

from constellation.massspec.library.families import FAMILY_FINGERPRINT_VERSION as _FV
from constellation.core.chem.composition import Composition, parse_formula
from constellation.core.sequence.proforma import ModRef, Peptidoform, parse_proforma
from constellation.core.sequence.protein import peptide_composition, peptide_mass, peptide_masses
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import (
    FAMILY_POPULATION_KEY,
    check_family_population,
    family_population,
    family_strings,
    peptide_families,
    population_fingerprint,
    stamp_families,
)
from constellation.massspec.library.ids import NoCanonicalKeyError
from constellation.massspec.library.io import save_library
from constellation.massspec.library.library import Library, assign_ids
from constellation.massspec.library.search_space import ModRule
from constellation.massspec.peptide.ions import IonType, fragment_ladder_arrays_batch, fragment_ladder_indices_batch

PROTON = 1.007276466621


def peptides(*modseqs: str) -> Library:
    return assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])


def _closure(b: np.ndarray, y: np.ndarray, mass: float) -> np.ndarray:
    """b_i + y_(L-i) - (M + 2 protons), every bond (singly charged, no loss):
    zero for a ladder of the precursor's molecule."""
    return np.sort(b) + np.sort(y)[::-1] - (mass + 2 * PROTON)


# ── F1 (all three): a fixed modification lands where the precursor has it ──

_NOTED = ["<[Carbamidomethyl]@C>AC[INFO:note]DEK", "<[Oxidation]@M>AM[INFO:n]DEK"]


@pytest.mark.parametrize("modseq", _NOTED)
def test_a_noted_site_has_its_fixed_modification_in_the_fragments_too(modseq):
    # The precursor had it (M17's fix) and the fragments did not: b+y was
    # 57.02 Da (15.99 Da) short of M + 2p, one modseq two molecules.
    pf = parse_proforma(modseq)
    mass = peptide_mass(pf)
    ladder = fragment_ladder_indices_batch([pf])[0]
    b = np.array([v for k, v in ladder.items() if k[0] == IonType.B and k[2] == 1 and k[3] is None])
    y = np.array([v for k, v in ladder.items() if k[0] == IonType.Y and k[2] == 1 and k[3] is None])
    assert np.abs(_closure(b, y, mass)).max() < 1e-6
    arrays = fragment_ladder_arrays_batch([pf])
    plain = arrays.loss == 0
    b2 = arrays.mz[plain & (arrays.ion_type == int(IonType.B)) & (arrays.charge == 1)]
    y2 = arrays.mz[plain & (arrays.ion_type == int(IonType.Y)) & (arrays.charge == 1)]
    assert np.abs(_closure(b2, y2, mass)).max() < 1e-6
    unnoted = parse_proforma(modseq.replace("[INFO:note]", "").replace("[INFO:n]", ""))
    assert np.array_equal(arrays.mz, fragment_ladder_arrays_batch([unnoted]).mz)


def test_a_noted_terminus_keeps_its_fixed_modification():
    # pin: a terminal note was right at e92ed30 (core's helper); reverting
    # the terminal rule to "any modification occupies" survived every test.
    noted, plain = "<[Acetyl]@N-term>[INFO:note]-ACDEK", "<[Acetyl]@N-term>ACDEK"
    assert peptide_mass(parse_proforma(noted)) == peptide_mass(parse_proforma(plain))
    identity, localization, _ = family_strings(peptides(noted, plain))
    assert identity[0] == identity[1] and localization[0] == localization[1]
    # an explicit terminal modification still overrides the fixed one
    formyl = peptide_mass(parse_proforma("<[Acetyl]@N-term>[Formyl]-ACDEK"))
    assert formyl == peptide_mass(parse_proforma("[Formyl]-ACDEK"))


def test_a_fixed_rule_matches_its_residue_in_any_case_everywhere():
    # The families compared case-insensitively, core's masses did not: a
    # Peptidoform made with location 'c' had a carbamidomethyl in its family
    # and none in its mass.
    cam = ModRef(name="Carbamidomethyl")
    lower = Peptidoform("ACDEK", fixed_mods=((cam, ("c",)),))
    upper = Peptidoform("ACDEK", fixed_mods=((cam, ("C",)),))
    assert peptide_mass(lower) == peptide_mass(upper) == peptide_mass(parse_proforma("AC[Carbamidomethyl]DEK"))


def test_a_fixed_rule_of_a_terminal_residue_is_refused_in_the_families_too():
    # <[Acetyl]@N-term:K>: core refuses its mass; the families placed it
    # nowhere without a word.
    with pytest.raises(ValueError, match="unsupported fixed-mod location"):
        family_strings(peptides("<[Acetyl]@N-term:K>KPEPTIDEK"))


# ── science F3: a formula's negative counts keep their sign ─────────────


def test_a_formula_with_negative_counts_is_read_with_its_sign():
    # ProForma 2.0's own example: HN-1O2 read as HNO2, 28.006 Da heavy.
    assert parse_formula("HN-1O2") == {"H": 1, "N": -1, "O": 2}
    assert parse_formula("H-2S-1") == {"H": -2, "S": -1}
    assert parse_formula("(OH)-2") == {"O": -2, "H": -2}
    assert Composition.from_formula("HN-1O2") == Composition.from_dict({"H": 1, "N": -1, "O": 2})
    # Composition.formula writes negative counts; they read back
    amidation = Composition.from_dict({"H": 1, "N": 1, "O": -1})
    assert Composition.from_formula(amidation.formula) == amidation
    # Cys->Dha written as a formula is Cys->Dha's molecule
    by_formula = peptide_mass(parse_proforma("PEPC[Formula:H-2S-1]TIDEK"))
    assert by_formula == pytest.approx(peptide_mass(parse_proforma("PEPC[UNIMOD:368]TIDEK")), abs=1e-9)


@pytest.mark.parametrize("text", ["N-", "h2o", "H2O]", "Ca(OH", "[13C2]H2N", "H2O+"])
def test_text_that_is_not_a_formula_is_refused(text):
    # Read in part before: "N-" was one nitrogen, "H2O]" water.
    with pytest.raises(ValueError):
        parse_formula(text)


def test_a_label_on_a_chain_a_formula_strips_is_dropped():
    # <34S> beside a formula taking the chain's only sulfur: the label
    # covers nothing (it was kept, the formula read as adding a sulfur).
    identity, _, _ = family_strings(peptides("<34S>PEPC[Formula:H-2S-1]TIDEK", "PEPC[Formula:H-2S-1]TIDEK"))
    assert identity[0] == identity[1]


# ── science F5: an INFO alternative does not hide the modification ──────


def test_the_modification_of_an_info_alternative_is_read():
    noted = parse_proforma("AC[INFO:x|Oxidation]DEK")
    assert peptide_mass(noted) == peptide_mass(parse_proforma("AC[Oxidation]DEK"))
    # ... and it holds its site against a fixed modification (it got CAM)
    fixed = parse_proforma("<[Carbamidomethyl]@C>AC[INFO:x|Oxidation]DEK")
    assert peptide_mass(fixed) == peptide_mass(parse_proforma("AC[Oxidation]DEK"))
    # a label on the alternative is kept
    grouped = parse_proforma("AS[INFO:x|Phospho#g1]DS[#g1]EK")
    assert grouped.residue_mods[1][0].group_id == "g1" and grouped.residue_mods[1][0].mod.name == "Phospho"


# ── science F2: a cross-link or branch within one chain has no family ────


@pytest.mark.parametrize(
    "modseq", ["PEPK[UNIMOD:1#XL1]TIDEK[UNIMOD:1#XL1]R", "PEPK[UNIMOD:1#XL1]TIDEK[#XL1]R",
               "PEPK[UNIMOD:1#BRANCH]TIDEK[#BRANCH]R"],
)  # fmt: skip
def test_a_cross_linked_or_branched_peptidoform_has_no_family(modseq):
    # One family with PEPK[UNIMOD:1]TIDEK[UNIMOD:1]R, 42.01 Da heavier.
    with pytest.raises(NoCanonicalKeyError, match="cross-linked or branched"):
        family_strings(peptides(modseq))


# ── science F4: impossible chemistry refused once, in core ──────────────


@pytest.mark.parametrize("modseq", ["PEC[UNIMOD:368][UNIMOD:368]PTIDEK", "PEC[Formula:H-2S-1][Formula:H-2S-1]PTIDEK"])
def test_more_atoms_off_a_chain_than_it_holds_has_no_mass(modseq):
    # The families refused only the labelled form; core gave S = -1, 962.49 Da.
    pf = parse_proforma(modseq)
    for f in (peptide_mass, peptide_composition, lambda p: peptide_masses([p])):
        with pytest.raises(ValueError, match="takes more"):
            f(pf)


# ── boundaries F2, execution F2, F3: the family check ───────────────────


@pytest.fixture
def space(tmp_path):
    lib = build(tmp_path / "s", "ACADEKPEPTIDEKLLSGGGK", "ACDAEKGHISTALK", "CADEKMMPEPK")
    return lib, peptide_families(lib)


def test_a_schema_is_not_a_family_table(space):
    _lib, full = space
    with pytest.raises(TypeError, match="holds no rows"):
        check_family_population(full.slice(0, 1).schema)
    with pytest.raises(TypeError, match="holds no rows"):
        check_family_population(full, full.slice(0, 1).schema)


def test_a_partitioned_family_table_is_checked_as_its_dataset(space, tmp_path):
    lib, full = space
    stamp = family_population(full)
    out = tmp_path / "parts"
    ds.write_dataset(full, out, format="parquet", max_rows_per_file=7, max_rows_per_group=7)
    assert check_family_population(ds.dataset(out)) == stamp  # a dataset was read as a schema, unchecked
    assert check_family_population(ds.dataset(out), library=lib) == stamp
    # one partition's families edited, its ids and its stamp kept: refused
    # (a swapped partition's schema passed before)
    files = sorted(out.glob("*.parquet"))
    part = pq.read_table(files[-1])
    identity = part.column("identity_family").to_numpy().copy()
    identity[0] = identity[0] + 1
    pq.write_table(part.set_column(part.schema.get_field_index("identity_family"), "identity_family",
                                   pa.array(identity, pa.int64())), files[-1])  # fmt: skip
    with pytest.raises(ValueError, match=r"rows are not those its fingerprint was made of \(families\)"):
        check_family_population(ds.dataset(out))


def test_the_same_rows_in_another_storage_are_the_same_table(space, tmp_path):
    _lib, full = space
    stamp = family_population(full)
    # a hive partition by is_deletion reads the flag back as text
    ds.write_dataset(full, tmp_path / "hive", format="parquet", partitioning=["is_deletion"], partitioning_flavor="hive")
    assert check_family_population(ds.dataset(tmp_path / "hive", partitioning="hive")) == stamp
    assert check_family_population(full.select(["peptide_id", "identity_family", "localization_family"])) == stamp
    wide = full.set_column(full.schema.get_field_index("family_explanations"), "family_explanations",
                           full.column("family_explanations").cast(pa.int64()))  # fmt: skip
    assert check_family_population(wide) == stamp
    assert check_family_population(full.to_batches(max_chunksize=1_000_000)[0]) == stamp


@pytest.mark.parametrize("column", ["localization_family", "is_deletion", "family_explanations"])
def test_an_edit_of_any_column_the_stamp_covers_is_refused(space, column):
    # pin for localization_family (and, at e92ed30, for both optional
    # columns): a digest without them survived every test.
    _lib, full = space
    values = full.column(column).to_numpy(zero_copy_only=False).copy()
    values[0] = (not values[0]) if values.dtype == bool else values[0] + 1
    edited = full.set_column(full.schema.get_field_index(column), column, pa.array(values, full.schema.field(column).type))
    with pytest.raises(ValueError, match="rows are not those"):
        check_family_population(edited)


def test_a_column_the_stamp_was_made_without_is_refused():
    table = pa.table({"peptide_id": pa.array([1, 2], pa.int64()), "identity_family": pa.array([5, 6], pa.int64()),
                      "localization_family": pa.array([7, 8], pa.int64())})  # fmt: skip
    stamped = stamp_families(table, "hand-built")
    added = stamped.append_column("family_explanations", pa.array([1, 1], pa.int32()))
    with pytest.raises(ValueError, match="made without"):
        check_family_population(added)


def test_families_are_checked_against_the_library_at_hand(space):
    # The only fingerprint a library yields is its population; expected=
    # with it always refused, and families of a subset passed alone.
    lib, full = space
    population = population_fingerprint(lib)
    assert check_family_population(full, expected=population) == family_population(full)
    assert check_family_population(full, library=lib) == family_population(full)
    sub = lib.subset_precursors(lib.precursors.column("precursor_id").to_pylist()[::2])
    part = peptide_families(sub)
    assert check_family_population(part) == family_population(part)
    with pytest.raises(ValueError, match="not this library's"):
        check_family_population(part, library=lib)
    with pytest.raises(ValueError, match="was expected"):
        check_family_population(part, expected=population)


@pytest.mark.parametrize("population", [5, None, "", "a.b", "x\n"])
def test_a_population_is_a_plain_name(space, population):
    # 5 raised a TypeError from ``in`` and "x\n" was accepted; None, "" and
    # "a.b" were refused at e92ed30 too (pin).
    _lib, full = space
    with pytest.raises(ValueError, match="a population is named by"):
        stamp_families(full, population)


def test_the_population_digest_frames_nulls_and_lengths():
    # pin: the population digest now hashes Arrow buffers; a null set and
    # set 0, and strings that a separator would join alike, stay apart.
    base = dict(peptide_id=[1, 2], modified_sequence=["AB", "C"], is_decoy=[True, True], decoy_set=[None, 0])

    def population(**changes) -> str:
        cols = {**base, **changes}
        peptides = pa.table({"peptide_id": pa.array(cols["peptide_id"], pa.int64()),
                             "modified_sequence": pa.array(cols["modified_sequence"], pa.string()),
                             "is_decoy": pa.array(cols["is_decoy"], pa.bool_()),
                             "decoy_set": pa.array(cols["decoy_set"], pa.int16())})  # fmt: skip
        deletions = pa.table({"peptide_id": pa.array([], pa.int64()), "parent_sequence": pa.array([], pa.string()),
                              "residue": pa.array([], pa.string()), "n_loss": pa.array([], pa.string()),
                              "c_loss": pa.array([], pa.string())})  # fmt: skip
        spans = pa.table({"peptide_id": pa.array([], pa.int64())})
        return population_fingerprint(
            type("L", (), {"peptides": peptides, "peptide_deletions": deletions, "span_peptide": spans})()
        )

    assert population() != population(decoy_set=[0, 0])
    assert population() != population(modified_sequence=["A", "BC"])
    assert population() == population(peptide_id=[1, 2])


def test_glycans_are_unresolved_chemistry():
    # pin: _unresolved's glycan branch survived every test (a glycan's
    # chemistry raises later anyway, and the label is kept either way).
    from constellation.massspec.library.families import _unresolved

    assert _unresolved(parse_proforma("PEPN[Glycan:Hex]TIDEK"))
    assert not _unresolved(parse_proforma("PEPN[Deamidated]TIDEK"))


# ── boundaries F3: a dangling decoy_of does not skip the parent check ───


def _change(table: pa.Table, peptide: int, **values) -> pa.Table:
    rows = [r | values if r["peptide_id"] == peptide else r for r in table.to_pylist()]
    return pa.Table.from_pylist(rows, schema=table.schema)


def test_a_deletion_decoy_on_a_protein_without_its_parent_is_refused(tmp_path):
    # Codex's M15 move, with decoy_of 999 (not held) in place of null:
    # accepted, and a subset of A then lost the decoy.
    lib = build(tmp_path, "PEPTIDEK", "GHISTALK",
                decoys=(DecoySet("reverse-interior", 0), DecoySet("shuffle-interior", 1)))  # fmt: skip
    k = peptide_id(lib, decoy_of(lib, "PPTIDEK"))
    other = protein(lib, "DECOY_B")
    with pytest.raises(ValueError, match="parents their decoy protein's target protein does not hold"):
        replace(lib, peptides=_change(lib.peptides, k, decoy_of=999),
                peptide_deletions=_change(lib.peptide_deletions, k, protein_id=other),
                protein_peptide=_change(lib.protein_peptide, k, protein_id=other))  # fmt: skip
    # a dangling decoy_of alone (its deletion subset away) is still a record
    assert replace(lib, peptides=_change(lib.peptides, k, decoy_of=999)).n_peptides == lib.n_peptides
    assert precursor(lib, "PPTIDEK")


# ── boundaries F4, execution F4: the .dlib warning compares sets ────────


def _dlib_warnings(lib: Library, path) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_library(lib, path, format="encyclopedia.dlib")
    return [str(w.message) for w in caught if "different proteins" in str(w.message)]


def test_an_accession_holding_the_separator_is_not_two_accessions(tmp_path):
    forms = ["HEPTIDEK", "[UNIMOD:1]-HEPTIDEK"]
    lib = assign_ids(proteins=[dict(accession=a) for a in ("A", "B", "A\x1fB")],
                     peptides=[dict(modified_sequence=x) for x in forms],
                     precursors=[dict(modified_sequence=x, charge=2, precursor_mz=500.0) for x in forms],
                     protein_peptide=[("A", forms[0]), ("B", forms[0]), ("A\x1fB", forms[1])])  # fmt: skip
    assert _dlib_warnings(lib, tmp_path / "a.dlib")


def test_two_protein_rows_of_one_accession_are_one_accession(tmp_path):
    forms = ["HEPTIDEK", "[UNIMOD:1]-HEPTIDEK"]
    lib = assign_ids(proteins=[dict(accession="A"), dict(accession="B")],
                     peptides=[dict(modified_sequence=x) for x in forms],
                     precursors=[dict(modified_sequence=x, charge=2, precursor_mz=500.0) for x in forms],
                     protein_peptide=[("A", forms[0]), ("B", forms[0]), ("A", forms[1])])  # fmt: skip
    rows = lib.proteins.to_pylist()
    rows[1]["accession"] = "A"
    lib = replace(lib, proteins=pa.Table.from_pylist(rows, schema=lib.proteins.schema))
    assert not _dlib_warnings(lib, tmp_path / "b.dlib")
    mapped = sqlite3.connect(tmp_path / "b.dlib").execute("select distinct ProteinAccession from peptidetoprotein")
    assert mapped.fetchall() == [("A",)]


# ── boundaries F5: a rule's sites ───────────────────────────────────────


@pytest.mark.parametrize("sites", ["N-term", ("MK",), (), ("X",), (35,)])
def test_a_rule_names_its_sites(sites):
    # 'N-term' as a string was read one letter at a time and placed nothing;
    # 'MK' was two sites; () placed nothing without a word.
    with pytest.raises(ValueError, match="sites"):
        ModRule("UNIMOD:1", sites, "variable")


def test_a_fixed_rule_takes_no_limit():
    with pytest.raises(ValueError, match="fixed rule takes no"):
        ModRule("UNIMOD:4", ("C",), "fixed", 0)
    assert ModRule("UNIMOD:35", ["M", "M"], "variable").sites == ("M",)


def test_the_stamp_records_its_version():
    table = pa.table({"peptide_id": pa.array([1], pa.int64()), "identity_family": pa.array([5], pa.int64()),
                      "localization_family": pa.array([7], pa.int64())})  # fmt: skip
    stamp = family_population(stamp_families(table, "hand-built"))
    assert stamp.startswith(f"v{_FV}.hand-built.") and stamp.endswith(".-.-")
    old = table.replace_schema_metadata({FAMILY_POPULATION_KEY: b"v2.hand-built.0123"})
    with pytest.raises(ValueError, match="not one this code makes"):
        check_family_population(old)
    assert pc.all(pc.equal(table.column("peptide_id"), 1)).as_py()
