"""The search space is the scientist's prior (PI, 2026-12-28; ladder-evidence
§2, decisions 113–115): degeneracy is molecular identity, never mass; every
route to one molecule is recorded under one reference spelling; I/L twins
are two molecules; no cap by default."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.search_space import (
    Deletions,
    Digestion,
    SearchSpaceBudgetError,
    SearchSpaceSettings,
    build_search_space,
    count_search_space,
    search_space_key,
)

#: The PR C reviewer's example (science F4): APEPTIDK is P1's own span and
#: APEPTIDEK less its second E; APPTIDEK is APEPTIDEK less its first.
PROTEINS = {"P1": "MAGKAPEPTIDEKAPEPTIDKAG", "P2": "MAGKAPEPTLDEKGG"}


def _fasta(tmp_path: Path, proteins: dict[str, str]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "p.fasta"
    path.write_text("".join(f">{a}\n{s}\n" for a, s in proteins.items()))
    return path


def _settings(**kw) -> SearchSpaceSettings:
    base = dict(
        digestion=Digestion(missed_cleavages=0, min_length=5, max_length=30, excise_initiator_met=False),
        rules=(),
        charges=(2,),
        min_mz=0.0,
        max_mz=1e9,
        decoys=(DecoySet(),),
        deletions=Deletions(),
    )
    base.update(kw)
    return SearchSpaceSettings(**base)


def _targets(lib) -> dict[str, int]:
    return {r["sequence"]: r["peptide_id"] for r in lib.peptides.to_pylist() if not r["is_decoy"]}


# ── decision 113: a deletion that is a target's molecule is its route ─────


def test_a_target_that_is_a_deletion_records_the_deletion_as_its_route(tmp_path):
    lib = build_search_space([_fasta(tmp_path, PROTEINS)], _settings())
    pid = _targets(lib)["APEPTIDK"]
    rows = [r for r in lib.peptide_deletions.to_pylist() if r["peptide_id"] == pid]
    assert [(r["parent_sequence"], r["position"], r["run_length"], r["residue"]) for r in rows] == [
        ("APEPTIDEK", 7, 1, "E")
    ]
    # its span edge is kept beside it, and the row is spelled by the span
    assert pid in set(lib.span_peptide.column("peptide_id").to_pylist())
    assert [r["modified_sequence"] for r in lib.peptides.to_pylist() if r["peptide_id"] == pid] == ["APEPTIDK"]
    counts = lib.metadata["x.constellation.search_space"]["counts"]
    assert counts["deletions_equal_to_target"] >= 1


def test_the_target_and_the_other_placement_are_localization_alternatives(tmp_path):
    """APPTIDEK's localization family holds APEPTIDK (both APEPTIDEK less an
    E), and APEPTIDK is not its identity competitor (science F4)."""
    lib = build_search_space([_fasta(tmp_path, PROTEINS)], _settings())
    ids = _targets(lib)
    fam = {r["peptide_id"]: r for r in peptide_families(lib).to_pylist()}
    a, b = fam[ids["APEPTIDK"]], fam[ids["APPTIDEK"]]
    assert a["identity_family"] == b["identity_family"]
    assert a["localization_family"] != b["localization_family"]
    assert a["is_deletion"] is False and b["is_deletion"] is True
    assert a["family_explanations"] >= 2


def test_a_peptide_level_decoy_of_such_a_target_mirrors_its_routes(tmp_path):
    lib = build_search_space([_fasta(tmp_path, PROTEINS)], _settings())
    pid = _targets(lib)["APEPTIDK"]
    decoys = [r["peptide_id"] for r in lib.peptides.to_pylist() if r["decoy_of"] == pid]
    assert decoys
    rows = [r for r in lib.peptide_deletions.to_pylist() if r["peptide_id"] in set(decoys)]
    assert rows and all(r["start"] is None for r in rows)


# ── decision 114: an I/L twin is another molecule ────────────────────────


def test_a_deletion_that_is_a_targets_il_twin_is_a_peptide_of_its_own(tmp_path):
    # WPEPTLDEK less W is PEPTLDEK; PEPTIDEK is a target: two molecules
    lib = build_search_space(
        [_fasta(tmp_path, {"A": "WPEPTLDEK", "B": "PEPTIDEK"})], _settings(decoys=())
    )
    ids = _targets(lib)
    assert "PEPTLDEK" in ids and "PEPTIDEK" in ids
    rows = [r for r in lib.peptide_deletions.to_pylist() if r["peptide_id"] == ids["PEPTLDEK"]]
    assert [(r["parent_sequence"], r["residue"]) for r in rows] == [("WPEPTLDEK", "W")]
    assert not [r for r in lib.peptide_deletions.to_pylist() if r["peptide_id"] == ids["PEPTIDEK"]]
    assert lib.metadata["x.constellation.search_space"]["counts"]["deletions_equal_to_target"] == 0
    # the plan counts it as before (an upper bound, decision 102)
    assert count_search_space([_fasta(tmp_path / "c", {"A": "WPEPTLDEK", "B": "PEPTIDEK"})],
                              _settings(decoys=()))["peptidoforms_planned"] >= len(ids)  # fmt: skip


# ── decision 115: no cap by default ──────────────────────────────────────


def test_no_budget_by_default_and_one_given_still_refuses(tmp_path):
    s = SearchSpaceSettings()
    assert s.max_peptidoforms is None and s.max_precursors is None
    fasta = _fasta(tmp_path, PROTEINS)
    with pytest.raises(SearchSpaceBudgetError):
        build_search_space([fasta], _settings(max_peptidoforms=1))
    with pytest.raises(SearchSpaceBudgetError):
        build_search_space([fasta], _settings(max_precursors=1))


def test_the_cli_has_no_budget_by_default():
    from constellation.cli.__main__ import _build_parser

    args = _build_parser().parse_args(["massspec", "search-space", "--fasta", "x.fa", "-o", "out"])
    assert args.max_peptidoforms is None and args.max_precursors is None


def test_a_budget_is_not_in_the_key(tmp_path):
    fasta = _fasta(tmp_path, PROTEINS)
    s = _settings()
    assert search_space_key([fasta], s) == search_space_key([fasta], replace(s, max_peptidoforms=10**9))
    assert search_space_key([fasta], s) == search_space_key([fasta], replace(s, max_precursors=3))
