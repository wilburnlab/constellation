"""The second Claude review of ladder-evidence §2's fourth fix round
(2026-12-26, at ``5976ab1``; boundaries and science + execution, under
``/var/tmp/ladder-review/claude/s2b-*.md``): a test per finding (the plan's
"§2 after the second Claude review of the fourth fix round").

Each fails on ``5976ab1`` except those marked ``pin`` in their comment: they
hold behaviour that was right there and that a mutation of the last round's
fixes would break (the science reviewer's surviving mutants, F4).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pytest
from test_search_space_deletions_second_review import build, cli

from constellation.core.chem.modifications import UNIMOD
from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import (
    ImpossibleCompositionError,
    fixed_mod_residue_indices,
    labelled_compositions,
    peptide_composition,
    peptide_mass,
    peptide_masses,
)
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import (
    check_family_population,
    family_strings,
    peptide_families,
    population_fingerprint,
    stamp_families,
)
from constellation.massspec.library.ids import NoCanonicalKeyError
from constellation.massspec.library.io import load_library
from constellation.massspec.library.library import assign_ids
from constellation.massspec.library.search_space import (
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    build_search_space,
    count_search_space,
)
from constellation.massspec.peptide.channels import ChannelSettings, fragment_channels
from constellation.massspec.peptide.ions import (
    fragment_ladder,
    fragment_ladder_arrays_batch,
    fragment_ladder_indices_batch,
    fragment_ladders_batch,
)

PROTON = 1.007276466621
# Independent of the package's tables: AME2020 masses.
H, N, O, S, C = 1.00782503207, 14.0030740048, 15.99491461956, 31.97207100, 12.0
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
TERMINAL = {"Any N-term": "N-term", "Protein N-term": "Protein N-term",
            "Any C-term": "C-term", "Protein C-term": "Protein C-term"}  # fmt: skip


def peptides(*modseqs: str):
    return assign_ids(proteins=[], peptides=[dict(modified_sequence=x) for x in modseqs], precursors=[])


# ── boundaries F1: a rule's sites are one set, and UNIMOD's rules parse ──


def _expected_sites(specs) -> list[str]:
    """What a rule read from UNIMOD places on: its residue placements on the
    20 canonical residues (no other is in a search space) and its terminal
    ones, in UNIMOD's order."""
    out: list[str] = []
    for s in specs:
        if s.position == "Anywhere" and s.site in ("N-term", "C-term"):
            # UNIMOD writes five terminal placements as site N-term or
            # C-term at position Anywhere (298, 811, 1251, 1252, 2140): that
            # terminus of any peptide (the third Claude review of §2,
            # boundaries F2; until then they were dropped)
            site = s.site
        elif s.position == "Anywhere":
            site = s.site if s.site in CANONICAL else None
        else:
            site = TERMINAL.get(s.position)
        if site is not None and site not in out:
            out.append(site)
    return out


def test_every_unimod_rule_parses_to_the_sites_unimod_lists():
    # Oxidation@*, Carbamidomethyl@*, Label:2H(4) and five more parsed at
    # e92ed30 and were refused at 5976ab1: ModRule refused the U _sites_of
    # gave it. Every entry, in both forms, as either kind.
    refused_for_links = 0
    impossible: set[str] = set()
    losses: set[str] = set()
    for mod in UNIMOD:
        forms = {mod.id: _expected_sites(mod.specificities or mod.hidden_specificities),
                 mod.id + "@*": _expected_sites(mod.all_specificities)}  # fmt: skip
        for text, expected in forms.items():
            for kind in ("variable", "fixed"):
                try:
                    rule = ModRule.parse(text, kind)
                except ValueError as exc:
                    if "links two residues" in str(exc):
                        refused_for_links += 1
                        continue
                    if "takes more atoms than the site holds" in str(exc):
                        impossible.add(mod.id)  # a placement no molecule has
                        continue
                    if "which removes its residue" in str(exc):
                        losses.add(mod.id)  # on a residue (the fourth Claude review of §2)
                        continue
                    assert not expected, (text, kind, exc)
                    continue
                assert list(rule.sites) == expected, (text, kind)
                assert "U" not in rule.sites
    assert refused_for_links  # the half-link and the intact cross-linkers
    assert impossible == {"UNIMOD:1971"}  # Fe3H-7O: an E holds 7 H, a D 5
    assert losses == {"UNIMOD:313"}  # Lys-loss, listed on K "Anywhere"


def test_the_cli_takes_a_rule_unimod_lists_on_selenocysteine(tmp_path):
    fasta = tmp_path / "p.fa"
    fasta.write_text(">A\nPEPTMIDEKACDMEKR\n")
    out = tmp_path / "space"
    assert cli("--fasta", str(fasta), "-o", str(out), "--min-mz", "0", "--variable", "Oxidation@*",
               "--variable", "Label:2H(4)", "--fixed", "Carbamidomethyl@C") == 0  # fmt: skip
    forms = set(load_library(out).peptides.column("modified_sequence").to_pylist())
    assert "PEPTM[UNIMOD:35]IDEK" in forms


def test_a_rule_naming_selenocysteine_says_why_it_is_refused():
    # pin of the refusal (e92ed30 refused '@U' as an unknown site); the
    # message is new
    with pytest.raises(ValueError, match="20 canonical residues"):
        ModRule.parse("Oxidation@U", "variable")
    with pytest.raises(ValueError, match="20 canonical residue letters"):
        ModRule("UNIMOD:35", ("U",))


# ── boundaries F4: a rule built directly is checked as a parsed one ──────


def _settings(*rules: ModRule) -> SearchSpaceSettings:
    return SearchSpaceSettings(digestion=Digestion(missed_cleavages=0, min_length=5, excise_initiator_met=False),
                               rules=rules, charges=(2,), min_mz=0, max_mz=1e6, decoys=())  # fmt: skip


def test_a_rule_built_directly_places_only_where_unimod_lists(tmp_path):
    # Phospho on leucine, which UNIMOD never lists: parse refused it, and a
    # rule built directly placed nothing without a word. (Oxidation on K,
    # the review's example, is listed, hidden, and parses.)
    fasta = tmp_path / "p.fa"
    fasta.write_text(">A\nMLKPEPTIDEK\n")
    for function in (build_search_space, count_search_space):
        with pytest.raises(ValueError, match="UNIMOD lists no placement of UNIMOD:21"):
            function([fasta], _settings(ModRule("UNIMOD:21", ("L",))))
    # pin: a site UNIMOD lists, shown or hidden, builds
    lib = build_search_space([fasta], _settings(ModRule("UNIMOD:35", ("M", "K"))))
    forms = set(lib.peptides.column("modified_sequence").to_pylist())
    assert {"M[UNIMOD:35]LKPEPTIDEK", "MLK[UNIMOD:35]PEPTIDEK"} <= forms


def test_a_limit_of_zero_is_refused():
    with pytest.raises(ValueError, match="max_per_peptide must be at least 1"):
        ModRule("UNIMOD:35", ("M",), max_per_peptide=0)
    with pytest.raises(ValueError, match="max_per_peptide must be at least 1"):
        ModRule.parse("Oxidation@M:max=0", "variable")


def test_a_bare_string_is_not_a_rules_sites():
    # pin (science F4: a mutant reading "MK" as two sites survived)
    with pytest.raises(ValueError, match="a tuple of sites"):
        ModRule("UNIMOD:35", "MK")


# ── boundaries F2, science F1: decision 35 joins no sequence per row ─────


def test_the_decoy_parent_check_holds_no_protein_sequence_per_row(tmp_path):
    # Loading validates, decision 35's check included; Arrow's peak in a
    # fresh process is the load's. One 8,000-residue protein, 9,522 deletion
    # rows: 127 MB at 5976ab1 (its sequence joined onto every row; 122 MB
    # with only the join put back), 16-17 MB at e92ed30 and now.
    import subprocess
    import sys
    from pathlib import Path

    import constellation
    from constellation.massspec.library.io import save_library

    rng = np.random.default_rng(3)
    length = 8000
    fasta = tmp_path / "long.fa"
    fasta.write_text(">A\n" + "".join(rng.choice(np.array(sorted(CANONICAL)), length)) + "\n")
    settings = replace(_settings(), deletions=Deletions(), decoys=(DecoySet("reverse-interior"),),
                       digestion=Digestion(missed_cleavages=0, min_length=7, excise_initiator_met=False))  # fmt: skip
    lib = build_search_space([fasta], settings)
    rows = lib.peptide_deletions.num_rows
    assert rows > 5000
    save_library(lib, tmp_path / "lib", format="parquet_dir")
    code = ("import sys, pyarrow as pa; from constellation.massspec.library.io import load_library; "
            "load_library(sys.argv[1]); print(pa.default_memory_pool().max_memory())")  # fmt: skip
    root = str(Path(constellation.__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "lib")], capture_output=True, text=True,
                         check=True, env={**__import__("os").environ, "PYTHONPATH": root})  # fmt: skip
    assert int(out.stdout.strip()) < rows * length // 2


def test_the_decoy_parent_check_still_refuses_a_foreign_parent(tmp_path):
    # pin: the narrowed check still compares every held sequence
    from test_search_space_deletions_fourth_review import _change
    from test_search_space_deletions_second_review import decoy_of, peptide_id, protein

    lib = build(tmp_path, "PEPTIDEK", "GHISTALK",
                decoys=(DecoySet("reverse-interior", 0), DecoySet("shuffle-interior", 1)))  # fmt: skip
    k = peptide_id(lib, decoy_of(lib, "PPTIDEK"))
    other = protein(lib, "DECOY_B")
    with pytest.raises(ValueError, match="parents their decoy protein's target protein does not hold"):
        replace(lib, peptides=_change(lib.peptides, k, decoy_of=999),
                peptide_deletions=_change(lib.peptide_deletions, k, protein_id=other),
                protein_peptide=_change(lib.protein_peptide, k, protein_id=other))  # fmt: skip


# ── boundaries F3, science F2: impossible chemistry, everywhere and per site ──

_IMPOSSIBLE = ["AC[UNIMOD:368][UNIMOD:368]DEK", "AC[Formula:H-99]DEK", "<13C>AC[UNIMOD:368][UNIMOD:368]DEK",
               "<[UNIMOD:368]@C><[UNIMOD:368]@C>ACDEK", "ACC[UNIMOD:368][UNIMOD:368]DEK",
               "[Formula:S-1]-ACDEK", "ACDEK-[Formula:S-1]"]  # fmt: skip
_LADDERS = {
    "fragment_ladder": lambda p: fragment_ladder(p),
    "fragment_ladder_arrays_batch": lambda p: fragment_ladder_arrays_batch([p]),
    "fragment_ladder_indices_batch": lambda p: fragment_ladder_indices_batch([p]),
    "fragment_ladders_batch": lambda p: fragment_ladders_batch([p]),
    "fragment_channels": lambda p: fragment_channels([p], np.array([0]), np.array([2]), ChannelSettings()),
}


@pytest.mark.parametrize("modseq", _IMPOSSIBLE)
@pytest.mark.parametrize("entry", sorted(_LADDERS))
def test_a_molecule_with_no_mass_has_no_fragments(modseq, entry):
    p = parse_proforma(modseq)
    with pytest.raises(ImpossibleCompositionError):
        peptide_mass(p)
    with pytest.raises(ImpossibleCompositionError):
        _LADDERS[entry](p)


def test_one_residue_cannot_lose_what_it_does_not_hold():
    # Two Cys->Dha on one cysteine of ACCDEK: the chain holds two sulfurs,
    # the residue one. 5976ab1 gave 599.255 and a y5 with -1 S.
    with pytest.raises(ImpossibleCompositionError, match="off residue C3"):
        peptide_mass(parse_proforma("ACC[UNIMOD:368][UNIMOD:368]DEK"))
    # each cysteine its own: a molecule, two H2S lighter
    p = parse_proforma("AC[UNIMOD:368]C[UNIMOD:368]DEK")
    expected = peptide_mass(parse_proforma("ACCDEK")) - 2 * (2 * H + S)
    assert peptide_mass(p) == pytest.approx(expected, abs=1e-6)
    assert np.isfinite(fragment_ladder_arrays_batch([p]).mz).any()


def test_a_terminus_takes_only_from_its_end():
    # The chain holds a sulfur (C2), the N-terminus and its alanine none.
    with pytest.raises(ImpossibleCompositionError, match="off residue A1 and its N-terminus"):
        peptide_mass(parse_proforma("[Formula:S-1]-ACDEK"))
    assert peptide_mass(parse_proforma("[Formula:S-1]-CADEK")) == pytest.approx(
        peptide_mass(parse_proforma("CADEK")) - S, abs=1e-6
    )
    # pin: cyclizations take their atoms from the terminal residue
    for modseq in ("[UNIMOD:28]-QPEPTIDEK", "[UNIMOD:27]-EPEPTIDEK", "PEPTIDEK-[UNIMOD:2]"):
        assert peptide_mass(parse_proforma(modseq)) > 0


def test_a_groups_modification_is_held_by_the_chain_not_its_written_site():
    # pin: which residue of the group holds it is not known, so only the
    # chain is compared: written on A, the Dha is the cysteine's
    p = parse_proforma("A[UNIMOD:368#g1]C[#g1]DEK")
    assert peptide_mass(p) == pytest.approx(peptide_mass(parse_proforma("ACDEK")) - (2 * H + S), abs=1e-6)


def test_a_fixed_rule_takes_only_what_its_residue_holds():
    # The chain holds two sulfurs (C, M); a fixed formula takes two off the
    # cysteine alone. 5976ab1 gave a mass.
    with pytest.raises(ImpossibleCompositionError, match="off residue C4"):
        peptide_mass(parse_proforma("<[Formula:S-2]@C>PEPCMK"))


@pytest.mark.parametrize("modseq", ["[UNIMOD:368]^2?ACDEK", "(AC)[Formula:S-2]DEK", "{Formula:S-2}ACDEK"])
def test_what_no_site_holds_is_still_compared_with_the_chain(modseq):
    # pin: an unknown position, a range and a labile modification take two
    # sulfurs off a chain of one; a range is judged on its residues since the
    # third Claude review of §2 (science F6)
    # (a labile one is judged at every site since the fourth Claude review)
    with pytest.raises(ImpossibleCompositionError, match="off (its|every site of its) (chain|range's residues)"):
        peptide_mass(parse_proforma(modseq))
    # a range over two cysteines holds them
    assert peptide_mass(parse_proforma("A(CC)[Formula:S-2]DEK")) == pytest.approx(
        peptide_mass(parse_proforma("ACCDEK")) - 2 * S, abs=1e-6
    )


def test_a_batch_judges_each_site_by_its_own_residue():
    # pin of the refusal (5976ab1 refused it by the whole chain; the message
    # is new): one modification on a cysteine (which holds the sulfur it
    # takes) and on an alanine (which holds none), in one batch; what one
    # site is allowed says nothing of the other, in either order (the
    # verdicts a batch keeps are keyed by residue).
    good, bad = parse_proforma("AC[UNIMOD:368]DEK"), parse_proforma("AA[UNIMOD:368]DEK")
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\).*residue A2"):
        peptide_masses([good, bad])
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 0\).*residue A2"):
        peptide_masses([bad, good])
    with pytest.raises(ImpossibleCompositionError):
        fragment_ladder_arrays_batch([good, bad])


def test_every_sequence_held_under_an_accession_holds_the_parent(tmp_path):
    # pin: a library holding an accession twice compares each of its
    # sequences, as 5976ab1 did, not the last one read
    lib = build(tmp_path, "PEPTIDEK", "GHISTALK")
    proteins = lib.proteins.to_pylist()
    for row in proteins:
        if row["accession"] == "B":
            row["accession"] = "A"
    # in either order: the last "A" read holding the parents passes nothing
    proteins = proteins[::-1]
    with pytest.raises(ValueError, match="parents their decoy protein's target protein does not hold"):
        replace(lib, proteins=pa.Table.from_pylist(proteins, schema=lib.proteins.schema))


def test_a_batch_names_the_row_it_refuses():
    with pytest.raises(ImpossibleCompositionError, match=r"\(item 1\)"):
        peptide_masses([parse_proforma("PEPTIDEK"), parse_proforma("ACC[UNIMOD:368][UNIMOD:368]DEK")])


# ── boundaries F5: library= checks the rows are the library's ────────────


@pytest.fixture
def space(tmp_path):
    lib = build(tmp_path / "s", "ACADEKPEPTIDEKLLSGGGK", "ACDAEKGHISTALK", "CADEKMMPEPK")
    return lib, peptide_families(lib)


def test_a_subsets_families_stamped_as_the_library_are_refused(space):
    lib, full = space
    keep = pc.is_in(full.column("peptide_id"), value_set=full.column("peptide_id").slice(0, full.num_rows // 2))
    cut = stamp_families(full.filter(keep), population_fingerprint(lib))
    with pytest.raises(ValueError, match="where the library holds"):
        check_family_population(cut, library=lib)
    # pin: the whole table, in any order
    shuffled = full.take(np.random.default_rng(1).permutation(full.num_rows))
    assert check_family_population(shuffled, library=lib)


# ── boundaries F6: integer text from a hive partition is its value ───────


def test_a_hive_partition_by_family_is_the_same_table(space, tmp_path):
    lib, full = space
    ds.write_dataset(full, tmp_path / "h", format="parquet", partitioning=["identity_family"],
                     partitioning_flavor="hive")  # fmt: skip
    read = ds.dataset(tmp_path / "h", format="parquet", partitioning="hive")
    assert pa.types.is_string(read.schema.field("identity_family").type)
    assert check_family_population(read, library=lib)


@pytest.mark.parametrize(
    "values", [pa.array(["1", "x"]), pa.array(["1", "1.5"]), pa.array([1.0, 2.0])], ids=["text", "decimal", "float"]
)
def test_a_family_column_that_is_not_integers_is_refused(values):
    # pin: refused at 5976ab1 too (all text was; a float's refusal is the
    # science reviewer's surviving mutant, F4); only integer text is read now
    table = pa.table({"peptide_id": pa.array([1, 2]), "identity_family": values,
                      "localization_family": pa.array([1, 2])})  # fmt: skip
    with pytest.raises(ValueError, match="identity_family"):
        stamp_families(table, "p")


# ── science F4: the last round's untested behaviour ──────────────────────


def test_a_family_table_is_its_values_whatever_their_storage():
    # pin: dictionaries decoded, and an id beyond int64 refused, not wrapped
    plain = pa.table({"peptide_id": pa.array([1, 2], pa.int64()), "identity_family": pa.array([5, 5], pa.int64()),
                      "localization_family": pa.array([7, 8], pa.int64())})  # fmt: skip
    coded = plain.set_column(1, "identity_family", pc.dictionary_encode(plain.column("identity_family")))
    assert stamp_families(coded, "p").schema.metadata == stamp_families(plain, "p").schema.metadata
    huge = plain.set_column(0, "peptide_id", pa.array([1, 2**63], pa.uint64()))
    with pytest.raises(ValueError):
        stamp_families(huge, "p")
    holed = plain.set_column(1, "identity_family", pa.array([5, None], pa.int64()))
    with pytest.raises(ValueError, match="null identity_family"):
        stamp_families(holed, "p")


def test_a_fixed_rule_on_every_residue_takes_a_noted_site():
    # pin: '*' (reachable only by hand; the grammar refuses @*) places on a
    # site that holds only an INFO note
    p = parse_proforma("<[Methyl]@C>AC[INFO:n]DEK")
    p = replace(p, fixed_mods=tuple((m, ("*",)) for m, _ in p.fixed_mods))
    assert fixed_mod_residue_indices(p.sequence, "*", p) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="unsupported fixed-mod location"):
        fixed_mod_residue_indices(p.sequence, "1", p)


def test_a_noted_c_terminus_keeps_its_fixed_modification():
    # pin (the N-terminal note was tested, the C-terminal one not)
    assert peptide_mass(parse_proforma("<[Amidated]@C-term>PEPTIDEK-[INFO:z]")) == pytest.approx(
        peptide_mass(parse_proforma("PEPTIDEK-[Amidated]")), abs=1e-9
    )


def test_a_label_on_a_chain_a_fixed_modification_strips_counts_what_is_left():
    # pin: a fixed declaration's removed atoms come off the labelled chain,
    # as an explicit placement's do
    for fixed, explicit in [("<15N><[Deamidated]@N>PENTIDEK", "<15N>PEN[Deamidated]TIDEK"),
                            ("<34S><[UNIMOD:368]@C>PECTIDEK", "<34S>PEC[UNIMOD:368]TIDEK")]:  # fmt: skip
        a, b = parse_proforma(fixed), parse_proforma(explicit)
        assert peptide_mass(a) == pytest.approx(peptide_mass(b), abs=1e-9)
        assert np.array_equal(labelled_compositions([a]).numpy(), labelled_compositions([b]).numpy())


def test_an_alternatives_group_label_is_kept_from_any_entry():
    # pin: the chosen entry (Phospho) has no label; the note carries it
    p = parse_proforma("PEPT[Phospho|INFO:x#g1]S[#g1]IDEK")
    (tagged,) = p.residue_mods[3]
    assert tagged.group_id == "g1" and tagged.mod.name == "Phospho"


@pytest.mark.parametrize("modseq", ["PEPK[UNIMOD:1#xl1]TIDEK[#xl1]R", "PEPK[UNIMOD:1#branch]TIDEK[#branch]R"])
def test_a_cross_link_in_lower_case_has_no_family(modseq):
    # pin (upper case only was tested)
    with pytest.raises(NoCanonicalKeyError):
        family_strings(peptides(modseq))


def test_families_refuse_impossible_chemistry_in_a_mixed_batch():
    # pin: a row the batch fails on for another reason (a label with SILAC)
    # sends the families row by row, where the impossible one is refused
    with pytest.raises(ImpossibleCompositionError):
        family_strings(peptides("<13C>PEPK[Label:13C(6)]TIDEK", "<34S>AC[UNIMOD:368][UNIMOD:368]DEK"))


# ── science F6: several chains are not a library peptide ─────────────────


def test_a_library_peptide_is_one_chain():
    with pytest.raises(ValueError, match="several chains"):
        peptides("PEPKTIDE//KR")


# ── item 10 (boundaries, pre-existing): a bare group label holds no site ──


def test_a_bare_group_label_leaves_a_fixed_modification_its_site():
    # One oxidation on one of two cysteines, carbamidomethyl on the other;
    # 5976ab1 put carbamidomethyl on neither (1270.488, 57.02 Da light).
    grouped = parse_proforma("<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1]PEK")
    written = parse_proforma("EMEVTC[Oxidation]SC[Carbamidomethyl]PEK")
    assert peptide_mass(grouped) == pytest.approx(peptide_mass(written), abs=1e-9)
    assert np.array_equal(peptide_composition(grouped).counts.numpy(), peptide_composition(written).counts.numpy())
    assert peptide_mass(grouped) == pytest.approx(
        peptide_mass(parse_proforma("EMEVTCSCPEK")) + O + (2 * C + 3 * H + N + O), abs=1e-6
    )
