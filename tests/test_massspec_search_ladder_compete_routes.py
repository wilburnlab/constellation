"""A deletion's other placements are its localization alternatives, a target
among them (ladder-evidence §3.10, C32; §2 decision 113; PR C's science F4),
and a deletion that is only a target's I/L twin, or an I/L-twin target, is an
identity competitor (§2 decisions 114 and 117; C33)."""

from __future__ import annotations

import warnings
from pathlib import Path

from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.search_space import Deletions, Digestion, SearchSpaceSettings, build_search_space
from constellation.massspec.quant.targets import targets_from_library
from constellation.massspec.search.ladder.compete import FamilyIndex

# P1 alone holds decision 113: its span APEPTIDK is also the deletion of
# APEPTIDEK (less E), and APPTIDEK is that deletion's other placement. P2's
# APEPTLDEK makes APEPTLDK (less E), only APEPTIDK's I/L twin (decision 114),
# and is itself APEPTIDEK's I/L twin. Before the boundaries review of §2 (F4)
# one fixture held all three, so the 113 test passed without decision 113.
P1 = {"P1": "MAGKAPEPTIDEKAPEPTIDKAG"}
P1_P2 = {**P1, "P2": "MAGKAPEPTLDEKGG"}


def _index(tmp_path: Path, proteins: dict[str, str]):
    path = tmp_path / "p.fasta"
    path.write_text("".join(f">{a}\n{s}\n" for a, s in proteins.items()))
    settings = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5, max_length=30, excise_initiator_met=False),
        rules=(), charges=(2,), min_mz=0.0, max_mz=1e9, decoys=(DecoySet(),), deletions=Deletions(),
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib = build_search_space([path], settings)
    targets = targets_from_library(lib)
    index = FamilyIndex.of(targets, peptide_families(lib))
    seq = dict(zip(lib.peptides.column("peptide_id").to_pylist(), lib.peptides.column("sequence").to_pylist(),
                   strict=True))  # fmt: skip
    by = {}
    for tid, pid, decoy in zip(*(targets.column(c).to_pylist() for c in ("target_id", "peptide_id", "is_decoy")),
                               strict=True):  # fmt: skip
        if not decoy:
            by.setdefault(seq[pid], tid)
    return index, by


def test_a_target_that_is_a_deletion_is_a_localization_alternative_of_the_other_placement(tmp_path):
    index, by = _index(tmp_path, P1)
    ident, loc = index.lookup([by["APEPTIDK"], by["APPTIDEK"]])
    assert ident[0] == ident[1], "APEPTIDK would be APPTIDEK's identity competitor"
    assert loc[0] != loc[1], "two molecules, two localization families"


def test_other_compositions_stay_identity_competitors(tmp_path):
    index, by = _index(tmp_path, P1)
    ident, _loc = index.lookup([by["APEPTIDK"], by["APEPTDEK"]])
    assert ident[0] != ident[1]


def test_a_deletion_that_is_only_a_targets_il_twin_is_its_identity_competitor(tmp_path):
    """Decision 114: APEPTLDK (APEPTLDEK less E) is a target of its own, not
    APEPTIDK, and with I and L apart (decision 117) the two compete."""
    index, by = _index(tmp_path, P1_P2)
    assert "APEPTLDK" in by, "the I/L twin deletion was dropped as the target"
    ident, loc = index.lookup([by["APEPTLDK"], by["APEPTIDK"]])
    assert ident[0] != ident[1], "APEPTLDK and APEPTIDK were made one family"
    assert loc[0] != loc[1]


def test_il_twin_targets_are_identity_competitors(tmp_path):
    """Decision 117: two spans that differ by I/L are two molecules and two
    explanations, so E measures the margin between them."""
    index, by = _index(tmp_path, P1_P2)
    ident, loc = index.lookup([by["APEPTLDEK"], by["APEPTIDEK"]])
    assert ident[0] != ident[1]
    assert loc[0] != loc[1]


def test_decision_113_holds_beside_the_il_twin(tmp_path):
    """P2 changes nothing of decision 113's families."""
    index, by = _index(tmp_path, P1_P2)
    ident, loc = index.lookup([by["APEPTIDK"], by["APPTIDEK"]])
    assert ident[0] == ident[1]
    assert loc[0] != loc[1]
