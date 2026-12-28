"""A deletion's other placements are its localization alternatives, a target
among them (ladder-evidence §3.10, C32; §2 decision 113; PR C's science F4)."""

from __future__ import annotations

import warnings
from pathlib import Path

from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.search_space import Deletions, Digestion, SearchSpaceSettings, build_search_space
from constellation.massspec.quant.targets import targets_from_library
from constellation.massspec.search.ladder.compete import FamilyIndex

PROTEINS = {"P1": "MAGKAPEPTIDEKAPEPTIDKAG", "P2": "MAGKAPEPTLDEKGG"}


def _index(tmp_path: Path):
    path = tmp_path / "p.fasta"
    path.write_text("".join(f">{a}\n{s}\n" for a, s in PROTEINS.items()))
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
    index, by = _index(tmp_path)
    ident, loc = index.lookup([by["APEPTIDK"], by["APPTIDEK"]])
    assert ident[0] == ident[1], "APEPTIDK would be APPTIDEK's identity competitor"
    assert loc[0] != loc[1], "two molecules, two localization families"


def test_other_compositions_stay_identity_competitors(tmp_path):
    index, by = _index(tmp_path)
    ident, _loc = index.lookup([by["APEPTIDK"], by["APEPTDEK"]])
    assert ident[0] != ident[1]
