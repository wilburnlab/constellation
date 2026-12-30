"""Decision 126 (ladder-evidence §2): the Claude review of decision 125.

Every row of a search space is written as its molecule, a target's too
(H-1, M-1, L-1): until then a target was spelled through its residue loss
(``[UNIMOD:766]-MSEPTIDEK``) while its decoy was written plainly, so a
predictor refused the target and kept its decoy, and the two had families of
different shapes. Reverse-protein decoys are refused beside initiator-Met
excision and residue-loss rules (M-2, the PI's rule of 2026-12-29: refuse
reverse-protein's edge cases; reverse-interior is preferred). Every
peptide's modification rows are its spelling (L-2). A search-space bundle
whose manifest has lost its record is refused (L-3).
"""

from __future__ import annotations

import json
import random
import warnings
from collections import Counter
from pathlib import Path

import pytest
import torch
from _jchronologer_fixtures import FakeBundle
from _search_space_routes import loss_routes

from constellation.core.sequence.proforma import parse_proforma
from constellation.core.sequence.protein import RESIDUE_LOSSES
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import family_strings
from constellation.massspec.library.io import load_library, save_library
from constellation.massspec.library.jchronologer import models as jm
from constellation.massspec.library.prediction.run import predict_onto
from constellation.massspec.library.search_space import (
    SEARCH_SPACE_METADATA_KEY,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    StaleSearchSpaceError,
    build_search_space,
)


def _build(root: Path, proteins, *, rules=(), decoys=(DecoySet(),), labels=(), deletions=False, excise=False,
           min_length=5, missed=0, name="p"):  # fmt: skip
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{name}.fasta"
    items = proteins.items() if isinstance(proteins, dict) else proteins
    path.write_text("".join(f">{a}\n{s}\n" for a, s in items))
    s = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=missed, min_length=min_length, max_length=40, excise_initiator_met=excise),
        rules=tuple(rules), charges=(2,), min_mz=0.0, max_mz=1e9, decoys=tuple(decoys), labels=tuple(labels),
        deletions=Deletions(min_parent_length=6) if deletions else None,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_search_space([path], s)


def R(text: str, kind: str = "variable") -> ModRule:
    return ModRule.parse(text, kind)


def _rows(lib) -> list[dict]:
    return lib.peptides.to_pylist()


def _losses_written(modseq: str) -> set[str]:
    form = parse_proforma(modseq)
    return {f"{t.mod.cv}:{t.mod.accession}" for t in (*form.n_term_mods, *form.c_term_mods) if t.mod is not None} \
        & RESIDUE_LOSSES  # fmt: skip


LOSS_RULES = (R("UNIMOD:766@Protein N-term"), R("UNIMOD:765@Protein N-term"))


# ── H-1: a target and its decoy, refused or accepted together ──────────


def test_h1_a_predictor_refuses_a_target_and_its_decoy_together(tmp_path):
    # 4c35f39: JChronologer refused [UNIMOD:766]-MSEPTIDEK and
    # [UNIMOD:765]-MPEPTIDEGAAGR (unsupported_modification) and kept their
    # decoys, written plainly: 3 targets dropped, 0 decoys
    lib = _build(tmp_path, {"A": "MSEPTIDEK", "B": "MPEPTIDEGAAGR", "C": "GGKSEPTIDEK"}, rules=LOSS_RULES)
    bundle = FakeBundle({"chronologer": lambda t: torch.full((t.shape[0], 1), 12.5)})
    out, report = predict_onto(lib, {"retention_time": jm.ChronologerRetentionTime(bundle)})
    assert (report.dropped_targets, report.dropped_decoys) == (0, 0)
    kept = set(out.peptides.column("peptide_id").to_pylist())
    rows = {r["peptide_id"]: r for r in _rows(lib)}
    for r in rows.values():
        if r["is_decoy"]:
            assert (r["peptide_id"] in kept) is (r["decoy_of"] in kept), r["modified_sequence"]
    # the molecules the losses make, among them
    by_seq = {r["modified_sequence"] for r in rows.values() if not r["is_decoy"]}
    assert {"[UNIMOD:1]-SEPTIDEK", "PEPTIDEGAAGR", "[UNIMOD:1]-PEPTIDEGAAGR"} <= by_seq


@pytest.mark.parametrize("method", ["reverse-interior", "shuffle-interior", "reverse-c-fixed"])
@pytest.mark.parametrize(
    "rules",
    [(R("UNIMOD:765@Protein N-term"), R("Oxidation@M")), (R("UNIMOD:766@Protein N-term"),),
     (R("UNIMOD:313@Protein C-term"),), (R("UNIMOD:1287@Protein C-term"),), (R("UNIMOD:822@Protein C-term"),)],
    ids=["765", "766", "313", "1287", "822"],
)  # fmt: skip
def test_h1_no_row_is_written_through_a_residue_loss(tmp_path, method, rules):
    # 4c35f39: every target a loss made was written through it (its decoy
    # plainly); the loss is now on its route's edge
    proteins = {"A": "MSEPTIDEMKR", "B": "MPEPTIDEGAAGRK", "C": "MAQDEFLGK", "D": "GGKSEPTMDER", "E": "AMEPTLDEG"}
    lib = _build(tmp_path, proteins, rules=rules, decoys=(DecoySet(method),), deletions=True)
    written = {r["modified_sequence"]: _losses_written(r["modified_sequence"]) for r in _rows(lib)}
    assert not {k: v for k, v in written.items() if v}
    assert loss_routes(lib, decoys=False)


def test_h1_a_labelled_822_stays_written(tmp_path):
    # pin (decisions 92 and 104): under 15N the glycine's loss keeps its
    # heavy nitrogen, another molecule than the amidated shorter span, so
    # it is written through the loss
    lib = _build(tmp_path, {"A": "GTDMPDRG"}, rules=(R("UNIMOD:822@Protein C-term"),),
                 labels=(("A", ("15N",)),), min_length=4, missed=1)  # fmt: skip
    targets = {r["modified_sequence"] for r in _rows(lib) if not r["is_decoy"]}
    assert "<15N>GTDMPDRG-[UNIMOD:822]" in targets


# ── M-1: families of one shape on both sides ──────────────────────────


def test_m1_targets_and_decoys_have_families_of_the_same_sizes(tmp_path):
    # 4c35f39: [UNIMOD:766]-MSEPTIDEK and SEPTIDEK[UNIMOD:1], positional
    # isomers, were two families of one; their decoys one family of two
    lib = _build(tmp_path, {"A": "MSEPTIDEK", "B": "GGKSEPTIDEK"}, rules=(R("UNIMOD:766@Protein N-term"), R("Acetyl@K")))
    identity, _loc, _del = family_strings(lib)
    rows = _rows(lib)
    sizes = Counter(identity)
    by_id = {r["peptide_id"]: (r, i) for r, i in zip(rows, identity, strict=True)}
    for r, i in by_id.values():
        if r["is_decoy"]:
            _t, ti = by_id[r["decoy_of"]]
            assert sizes[i] == sizes[ti], (r["modified_sequence"], _t["modified_sequence"])
    t = {r["modified_sequence"]: i for r, i in by_id.values() if not r["is_decoy"]}
    assert t["[UNIMOD:1]-SEPTIDEK"] == t["SEPTIDEK[UNIMOD:1]"]


# ── L-1: no spelling writes a label that changes nothing ──────────────


@pytest.mark.parametrize("order", [0, 1])
def test_l1_a_met_loss_molecule_is_written_without_a_label_that_changes_nothing(tmp_path, order):
    # 4c35f39: the light protein's Met-loss molecule PEPTIDEK (no sulfur)
    # was written <34S>[UNIMOD:765]-MPEPTIDEK, its decoy <34S>PEDITPEK, each
    # with a 34S label row
    proteins = [("A", "MPEPTIDEK"), ("B", "MPEPTIDEK")]
    lib = _build(tmp_path, proteins[::-1] if order else proteins, rules=(R("UNIMOD:765@Protein N-term"),),
                 labels=(("A", ("34S",)),))  # fmt: skip
    rows = {r["modified_sequence"]: r for r in _rows(lib)}
    assert "PEPTIDEK" in rows and "PEDITPEK" in rows
    assert not [s for s in rows if "34S" in s and "M" not in parse_proforma(s).sequence]
    labelled = {r["peptide_id"] for r in lib.peptide_modifications.to_pylist() if r["origin"] == "label"}
    assert rows["PEPTIDEK"]["peptide_id"] not in labelled and rows["PEDITPEK"]["peptide_id"] not in labelled


# ── M-2: reverse-protein beside processed termini ──────────────────────


@pytest.mark.parametrize(
    ("kw", "named"),
    [(dict(digestion=Digestion()), "initiator-Met excision"),
     (dict(digestion=Digestion(excise_initiator_met=False), rules=(R("UNIMOD:765@Protein N-term"),)),
      r"residue-loss rules \(UNIMOD:765\)"),
     (dict(digestion=Digestion(excise_initiator_met=False), rules=(R("UNIMOD:766@Protein N-term"),)),
      r"residue-loss rules \(UNIMOD:766\)"),
     (dict(digestion=Digestion(excise_initiator_met=False), rules=(R("UNIMOD:313@Protein C-term"),)),
      r"residue-loss rules \(UNIMOD:313\)")],
    ids=["excision-default", "765", "766", "313"],
)  # fmt: skip
def test_m2_reverse_protein_is_refused_beside_excision_and_residue_losses(kw, named):
    # 4c35f39: built; MPEPTIDEKAAGLIQDEFR and MSSWWEEKGGLR gave the targets
    # MPEPTIDEK and PEPTIDEK, MSSWWEEK and SSWWEEK but only the decoys
    # EDITPEPM and EEWWSSM (6 targets, 4 decoys)
    with pytest.raises(ValueError, match=named) as raised:
        SearchSpaceSettings(decoys=(DecoySet("reverse-protein"),), **kw)
    assert "reverse-interior" in str(raised.value)


def test_m2_reverse_protein_without_excision_is_built_and_symmetric(tmp_path):
    lib = _build(tmp_path, {"A": "MPEPTIDEKAAGLIQDEFR", "B": "MSSWWEEKGGLR"}, decoys=(DecoySet("reverse-protein"),),
                 min_length=4)  # fmt: skip
    counts = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]
    assert counts["peptidoforms"] == counts["decoy_peptidoforms"] == 4


# ── L-2: a peptide's modification rows are its spelling ────────────────


def _spelled_rows(modseq: str) -> set[tuple]:
    f = parse_proforma(modseq)
    out = {(i, None, f"{t.mod.cv}:{t.mod.accession}") for i, tms in f.residue_mods.items() for t in tms}
    out |= {(None, "N", f"{t.mod.cv}:{t.mod.accession}") for t in f.n_term_mods}
    out |= {(None, "C", f"{t.mod.cv}:{t.mod.accession}") for t in f.c_term_mods}
    return out


@pytest.mark.parametrize("seed", range(6))
def test_l2_every_peptides_modification_rows_are_its_spelling(tmp_path, seed):
    # A mutant that left a loss-made molecule's residue rows at the loss
    # spelling's positions (no shift) passed all of decision 125's tests,
    # its oxidation on the wrong residue (<13C>M[Ox]NMTV's row at 3)
    rng = random.Random(seed)
    proteins = {f"P{i}": rng.choice(["M", "MM", "MA"]) + "".join(rng.choice("ADEFGMNPQSTVW") for _ in range(6))
                + rng.choice(["K", "R", "G"]) for i in range(4)}  # fmt: skip
    proteins["Q"] = "MMNMTVK"
    rules = (R("UNIMOD:765@Protein N-term"), R("UNIMOD:766@Protein N-term"), R("UNIMOD:313@Protein C-term"),
             R("UNIMOD:822@Protein C-term"), R("Oxidation@M"))  # fmt: skip
    labels = (("Q", ("13C",)),) if seed % 2 else ()
    lib = _build(tmp_path, proteins, rules=rules, labels=labels, deletions=seed % 3 == 0, min_length=4)
    rows: dict[int, set] = {}
    for m in lib.peptide_modifications.to_pylist():
        if m["origin"] != "label":
            rows.setdefault(m["peptide_id"], set()).add((m["position"], m["terminus"], m["modification"]))
    for r in _rows(lib):
        assert rows.get(r["peptide_id"], set()) == _spelled_rows(r["modified_sequence"]), r["modified_sequence"]
    # an oxidised molecule a Met-loss made, and its decoy, are among them
    oxidised = [r for r in _rows(lib) if "UNIMOD:35" in r["modified_sequence"]]
    assert {r["is_decoy"] for r in oxidised} == {False, True}
    assert [s for s, n, _c in loss_routes(lib, decoys=False) if n == "UNIMOD:765" and "UNIMOD:35" in s]


# ── L-3: a bundle whose manifest has lost its record ───────────────────


@pytest.mark.parametrize("variant", ["record_removed", "metadata_empty"])
def test_l3_a_search_space_bundle_without_its_record_is_refused(tmp_path, variant):
    # 4c35f39: refused only without manifest.json; with its record deleted
    # or its metadata emptied, a stale space compiled to 36 queries
    lib = _build(tmp_path, {"A": "PEPTIDEKWELCAMEKAAGR"}, deletions=True)
    out = tmp_path / "space"
    save_library(lib, out, format="parquet_dir")
    manifest = json.loads((out / "manifest.json").read_text())
    if variant == "record_removed":
        del manifest["metadata"][SEARCH_SPACE_METADATA_KEY]
    else:
        manifest["metadata"] = {}
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(StaleSearchSpaceError, match="no search-space record"):
        load_library(out)
    with pytest.warns(UserWarning, match="no search-space record"):
        load_library(out, allow_stale=True)


def test_l3_a_current_bundle_and_a_library_without_spans_are_read(tmp_path):
    lib = _build(tmp_path, {"A": "PEPTIDEKWELCAMEKAAGR"}, deletions=True)
    save_library(lib, tmp_path / "space", format="parquet_dir")
    assert load_library(tmp_path / "space").peptides.num_rows == lib.peptides.num_rows
