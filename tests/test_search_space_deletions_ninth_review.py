"""The sixth Claude review of ladder-evidence §2's fixes (2026-12-26, at
``2c9e0df``; boundaries and science + execution, under
``/var/tmp/ladder-review/claude/s2f-*.md``), with the decisions recorded in
the plan's "§2 after the sixth Claude review" (decisions 88 onward).

Each fails on ``2c9e0df`` except those marked ``pin`` in their comment:
they hold behaviour that was right there and that a mutation would break
(the science reviewer's surviving mutants, F4).
"""

from __future__ import annotations

import random
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pyarrow.compute as pc
import pytest

from constellation.core.sequence.proforma import format_proforma, parse_proforma
from constellation.core.sequence.protein import (
    ImpossibleCompositionError,
    SiteContext,
    count_modforms,
    dead_bonds,
    enumerate_modforms,
    heavy_atom_compositions,
    peptide_mass,
    peptide_masses,
    removed_residues,
)
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.digest import PrecursorSpec
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.io import load_library, save_library
from constellation.massspec.library.koina import assemble_library, ms2_model
from constellation.massspec.library.library import assign_ids
from constellation.massspec.library.prediction import PREDICTION_LAYOUT
from constellation.massspec.library.prediction.assemble import Ladders, fragment_table, reported_mz_error_ppm
from constellation.massspec.library.prediction.base import Capabilities, FragmentArrays, merge_refusals
from constellation.massspec.library.prediction.run import predict_onto
from constellation.massspec.library.search_space import (
    EXPERIMENTAL_METADATA_KEY,
    MODE_REVISIONS,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    _is_label,
    build_search_space,
    count_search_space,
    experimental_record,
    search_space_revisions,
)
from constellation.massspec.peptide.channels import ChannelSettings, fragment_channels
from constellation.massspec.peptide.ions import (
    IonType,
    fragment_ladder,
    fragment_ladder_arrays_batch,
    fragment_ladder_indices_batch,
    fragment_ladders_batch,
)
from constellation.massspec.peptide.mz import precursor_mz


def mass(modseq: str) -> float:
    return peptide_mass(parse_proforma(modseq))


def ion_mzs(modseq: str) -> list[float]:
    """Every b and y m/z (1+, intact) of the arrays ladder, sorted."""
    return sorted(round(float(x), 6) for x in fragment_ladder_arrays_batch([parse_proforma(modseq)]).mz)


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


# ── boundaries F1 / science F6: prediction on a residue-loss peptide ─────


class EveryIon:
    """A fragment predictor that accepts every request and predicts every
    b and y ion at 1+ (its m/z reported as the peptide sent's)."""

    def __init__(self, report_mz: bool = False) -> None:
        self.name = "every:fragments"
        self.capabilities = Capabilities(
            property="fragments", needs_charge=True, ion_types=(IonType.B, IonType.Y), max_fragment_charge=1
        )
        self.report_mz = report_mz

    def identity(self) -> dict:
        return {"backend": "every", "model": "fragments"}

    def check(self, requests):
        return merge_refusals(len(requests), {})

    def predict(self, requests):
        lengths = np.array([len(requests.peptides[p].residues) for p in requests.peptide])
        req, types, numbers = [], [], []
        for i, n in enumerate(lengths.tolist()):
            for t in (IonType.B, IonType.Y):
                for k in range(1, n):
                    req.append(i)
                    types.append(int(t))
                    numbers.append(k)
        m = len(req)
        return FragmentArrays(
            request=np.array(req, np.int64),
            ion_type=np.array(types, np.int8),
            ion_number=np.array(numbers, np.int32),
            fragment_charge=np.ones(m, np.int32),
            intensity=np.linspace(0.1, 1.0, m),
            mz_reported=np.full(m, 500.0) if self.report_mz else None,
        )


PREDICT_PROTEINS = ">P1\nMPEPTIDEKLVNELTEFAKSAMPLERHLVDEPQNLIK\n>P2\nAEFVEVTKYLYEIARQTALVELLK\n"


def _prediction_space(tmp_path, rule: str):
    fasta = tmp_path / "proteins.fa"
    fasta.write_text(PREDICT_PROTEINS)
    s = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=6, excise_initiator_met=False),
        charges=(2,), min_mz=0, max_mz=1e6, decoys=(DecoySet(),), rules=(ModRule.parse(rule, "variable"),),
    )  # fmt: skip
    return build_search_space([fasta], s)


@pytest.mark.parametrize(
    "modseq",
    ["[UNIMOD:765]-MPEPTIDEK", "[UNIMOD:766]-MPEPTIDEK", "GGGRK-[UNIMOD:313]", "PEPTIDEG-[UNIMOD:822]",
     "M[UNIMOD:765]PEPTIDEK", "<[UNIMOD:765]@M>MPEPTIDEK"],
)  # fmt: skip
def test_ladders_look_up_a_residue_loss_peptide_with_nan_at_its_dead_bonds(modseq):
    # 2c9e0df: ValueError("a ladder is missing intact ions")
    ladders = Ladders([modseq], (IonType.B, IonType.Y), 1)
    form = parse_proforma(modseq)
    dead = dead_bonds(len(form.sequence), removed_residues(form))
    assert dead
    L = len(form.sequence)
    for p in range(L - 1):
        got = ladders.mz(np.zeros(2, np.int64), np.array([IonType.B, IonType.Y]), np.array([p, p]), np.ones(2, np.int64))
        assert np.isnan(got).all() == (p in dead)
        assert not np.isnan(got).any() or p in dead


def test_ladders_with_losses_look_up_a_residue_loss_peptide():
    # 2c9e0df: ValueError("a ladder with losses is missing ions")
    ladders = Ladders(["[UNIMOD:765]-MPEPTIDEK"], (IonType.B, IonType.Y), 1)
    got = ladders.mz(
        np.zeros(2, np.int64), np.array([IonType.Y, IonType.Y]), np.array([0, 3]), np.ones(2, np.int64),
        np.array([1, 1]), ("H2O",),
    )  # fmt: skip
    assert np.isnan(got[0]) and np.isfinite(got[1])


@pytest.mark.parametrize(
    ("rule", "spelled", "dead_ions"),
    [("UNIMOD:765", "[UNIMOD:765]-MPEPTIDEK", {(int(IonType.B), 1), (int(IonType.Y), 8)}),
     ("UNIMOD:313@Protein C-term", "QTALVELLK-[UNIMOD:313]", None)],
)  # fmt: skip
def test_predict_onto_drops_and_counts_the_ions_of_dead_bonds(tmp_path, rule, spelled, dead_ions):
    # 2c9e0df: ValueError for the whole library; 400f44c: phantom b1 and y8
    lib = _prediction_space(tmp_path, rule)
    peptides = {p["peptide_id"]: p["modified_sequence"] for p in lib.peptides.to_pylist()}
    assert spelled in peptides.values()
    out, report = predict_onto(lib, {"fragments": EveryIon()})
    frags = out.fragments
    mz = frags.column("mz_theoretical").to_numpy()
    assert np.isfinite(mz).all()
    precursor_of = {r["precursor_id"]: peptides[r["peptide_id"]] for r in out.precursors.to_pylist()}
    on_loss = [r for r in frags.to_pylist() if precursor_of[r["precursor_id"]] == spelled]
    L = len(parse_proforma(spelled).sequence)
    form = parse_proforma(spelled)
    dead = set(dead_bonds(L, removed_residues(form)))
    assert on_loss and not [r for r in on_loss if r["position"] in dead]
    # every b and y of the bonds left, once per precursor charge
    n_precursors = sum(1 for v in precursor_of.values() if v == spelled)
    assert len(on_loss) == n_precursors * 2 * (L - 1 - len(dead))
    # every precursor's, its decoys' included
    expected = 0
    for v in precursor_of.values():
        f = parse_proforma(v)
        expected += 2 * len(dead_bonds(len(f.sequence), removed_residues(f)))
    assert report.fragments_on_dead_bonds == expected > 0
    assert report.to_dict()["fragments_on_dead_bonds"] == report.fragments_on_dead_bonds
    if dead_ions is not None:
        assert not {(r["ion_type"], r["position"] + 1 if r["ion_type"] == IonType.B else L - 1 - r["position"])
                    for r in on_loss} & dead_ions  # fmt: skip


def test_a_dlib_is_written_from_a_prediction_of_a_residue_loss_space(tmp_path):
    # 2c9e0df: the prediction raised, so no .dlib could be written
    lib = _prediction_space(tmp_path, "UNIMOD:765")
    out, _report = predict_onto(lib, {"fragments": EveryIon()})
    path = tmp_path / "lib.dlib"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        save_library(out, path)
    back = load_library(path)
    peptides = {p["peptide_id"]: p["modified_sequence"] for p in back.peptides.to_pylist()}
    precursor_of = {r["precursor_id"]: peptides[r["peptide_id"]] for r in back.precursors.to_pylist()}
    met_loss = [r for r in back.fragments.to_pylist() if "MPEPTIDEK" in precursor_of[r["precursor_id"]]
                and precursor_of[r["precursor_id"]].startswith("[")]  # fmt: skip
    assert met_loss
    assert np.isfinite([r["mz_theoretical"] for r in met_loss]).all()
    assert 0 not in {r["position"] for r in met_loss if r["ion_type"] is not None}


def test_the_reported_mz_check_skips_dead_bonds(tmp_path):
    # 2c9e0df: ValueError; a NaN here would hide every disagreement
    lib = _prediction_space(tmp_path, "UNIMOD:765")
    _out, report = predict_onto(lib, {"fragments": EveryIon(report_mz=True)})
    assert report.max_reported_mz_error_ppm is not None and np.isfinite(report.max_reported_mz_error_ppm)
    # every m/z is reported as 500: a NaN for the batch holding a Met-loss
    # peptide would hide its disagreement (the run takes a max)
    assert report.max_reported_mz_error_ppm > 1e5


def test_fragment_table_counts_into_a_dict():
    ladders = Ladders(["[UNIMOD:765]-MPEPTIDEK"], (IonType.B, IonType.Y), 1)
    one = FragmentArrays(
        request=np.zeros(2, np.int64), ion_type=np.array([IonType.B, IonType.B], np.int8),
        ion_number=np.array([1, 2], np.int32), fragment_charge=np.ones(2, np.int32), intensity=np.ones(2),
    )  # fmt: skip
    dropped: dict[str, int] = {}
    table = fragment_table(one, np.array([0]), np.array([7]), np.array([0]), ladders, dropped)
    assert table.num_rows == 1 and table.column("position").to_pylist() == [1]
    assert dropped == {"fragments_on_dead_bonds": 1}


def test_the_koina_assembler_drops_dead_bond_ions_and_counts_them():
    # 2c9e0df: kept as a partial-ID row with Koina's m/z (n_ladder_misses)
    spec = PrecursorSpec("[UNIMOD:765]-MPEPTIDEK", "MPEPTIDEK", 2, precursor_mz(parse_proforma("[UNIMOD:765]-MPEPTIDEK"), charge=2))
    response = {
        "intensities": np.array([[0.5, 0.25, 0.75]]),
        "mz": np.array([[1.0, 98.0600, 147.1128]]),
        "annotation": np.array([[b"b1+1", b"b2+1", b"y1+1"]], dtype=object),
    }
    lib, stats = assemble_library([spec], response, ms2_model=ms2_model("Prosit_2020_intensity_HCD"))
    rows = lib.fragments.to_pylist()
    assert stats.n_dead_bond_fragments == 1 and stats.n_ladder_misses == 0
    assert stats.as_dict()["n_dead_bond_fragments"] == 1
    assert len(rows) == 2 and all(r["ion_type"] is not None for r in rows)


def test_the_prediction_layout_is_bumped():
    # 2c9e0df: 2, so a prediction holding phantom rows was reused
    assert PREDICTION_LAYOUT == 3


# ── boundaries F2: a fixed residue loss declared on a residue ───────────


REFUSED_EVERYWHERE = [
    "<[UNIMOD:765]@M>MM",
    "<[UNIMOD:765]@M><[UNIMOD:35]@M>MPEPTIDEK",
    "<[UNIMOD:313]@K><[UNIMOD:1]@K>PEPTIDEK",
]


def _every_entry_point(modseq: str):
    pf = parse_proforma(modseq)
    return [
        lambda: peptide_mass(pf),
        lambda: peptide_masses([pf]),
        lambda: precursor_mz(pf, charge=2),
        lambda: fragment_ladder(pf),
        lambda: fragment_ladders_batch([pf]),
        lambda: fragment_ladder_arrays_batch([pf]),
        lambda: fragment_ladder_indices_batch([pf]),
        lambda: heavy_atom_compositions([pf]),
        lambda: fragment_channels([pf], np.array([0]), np.array([2]), ChannelSettings()),
        lambda: peptide_families(assign_ids(proteins=[], peptides=[dict(modified_sequence=modseq)], precursors=[])),
    ]


@pytest.mark.parametrize("modseq", REFUSED_EVERYWHERE)
def test_a_fixed_loss_on_a_residue_is_refused_as_the_written_one_is(modseq):
    # 2c9e0df: the masses and ladders accepted these (water; a Met-loss
    # with oxidation 15.995 Da heavy); only the families refused them
    for call in _every_entry_point(modseq):
        with pytest.raises(ImpossibleCompositionError):
            call()


@pytest.mark.parametrize("modseq", ["<[UNIMOD:765]@M>M", "<[UNIMOD:313]@K>K", "<[UNIMOD:822]@G>G"])
def test_a_fixed_loss_of_the_only_residue_is_refused(modseq):
    # 2c9e0df: water, accepted by the masses
    with pytest.raises(ImpossibleCompositionError, match="every residue"):
        mass(modseq)
    with pytest.raises(ImpossibleCompositionError):
        peptide_masses([parse_proforma(modseq)])


@pytest.mark.parametrize(
    ("declared", "written"),
    [("<[UNIMOD:765]@M>MPEPTIDEK", "M[UNIMOD:765]PEPTIDEK"),
     ("<[UNIMOD:765]@M>PEPMTIDEK", "PEPM[UNIMOD:765]TIDEK"),
     ("<[UNIMOD:313]@K>PEPTIDEKK", "PEPTIDEK[UNIMOD:313]K[UNIMOD:313]")],
)  # fmt: skip
def test_a_fixed_loss_on_a_residue_has_the_written_ones_ladder(declared, written):
    # 2c9e0df: 16 rows for the first, the phantom b1 and whole-molecule y
    assert mass(declared) == pytest.approx(mass(written), abs=1e-6)
    assert ion_mzs(declared) == ion_mzs(written)
    assert removed_residues(parse_proforma(declared)) .keys() == removed_residues(parse_proforma(written)).keys()


def test_an_explicit_modification_overrides_a_fixed_loss_there():
    # pin (ProForma: a written modification takes its residue from a fixed
    # declaration): <[765]@M>M[Oxidation]… is M[Oxidation]…
    assert mass("<[UNIMOD:765]@M>M[UNIMOD:35]PEPTIDEK") == pytest.approx(mass("M[UNIMOD:35]PEPTIDEK"), abs=1e-6)


# ── science F5: an interior loss and the dead-bond rule ─────────────────


def test_an_interior_loss_leaves_no_duplicate_ion():
    # 2c9e0df: 32 ions, b3 = b4 (PEPTIDEK has 28)
    assert ion_mzs("PEPM[UNIMOD:765]TIDEK") == ion_mzs("PEPTIDEK")
    arrays = fragment_ladder_arrays_batch([parse_proforma("PEPM[UNIMOD:765]TIDEK")])
    assert len(arrays.mz) == len(set(np.round(arrays.mz, 6).tolist()))


@pytest.mark.parametrize(
    ("length", "removed", "dead"),
    [(9, [0], (0,)), (9, [8], (7,)), (9, [3], (3,)), (9, [0, 8], (0, 7)), (3, [0, 2], (0, 1)),
     (5, [1, 2], (1, 2)), (4, [3, 2], (1, 2))],
)  # fmt: skip
def test_the_dead_bonds(length, removed, dead):
    # bond j gives an ion only if residue j remains and one after it does
    assert dead_bonds(length, removed) == dead


def test_no_loss_channels_at_a_dead_bond():
    # pin; kills D2 (dead bonds set after the loss_rules=False return): 30
    # channels for [765]-MPEPTIDEK against its twin's 28
    @dataclass
    class Ranked:
        ranks: bool = field(default=True)

        def model_losses(self):
            return ("H2O",)

        def abundance(self, ions):
            return (1.0 + ions.mz) / 1000.0

        def describe(self):
            return {"source": "ranked"}

    forms = [parse_proforma(t) for t in ("[UNIMOD:765]-MPEPTIDEK", "PEPTIDEK")]
    ch = fragment_channels(forms, np.arange(2), np.full(2, 2), ChannelSettings(max_fragment_charge=1), Ranked())
    counts = ch.counts().tolist()
    assert counts[0] == counts[1] == 28
    assert 0 not in set(ch.position[: ch.offsets[1]].tolist())


# ── boundaries F3, science F3 and F6: one molecule, built once ──────────


def test_a_met_loss_is_not_built_beside_the_deletion_of_its_met(tmp_path):
    # 2c9e0df: [UNIMOD:765]-MPEPTIDEK beside the deletion PEPTIDEK. Since
    # the tenth Claude review of §2 (boundaries F2) the molecule is one row,
    # spelled by the target's span: the Met-loss without excision (the
    # deletion is dropped as the target's, as under a fixed Met-loss), the
    # excised span with it
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR", "MMSTDEQKGGGKR")
    for excise in (False, True):
        s = _settings(("UNIMOD:765", "variable"), excise=excise, deletions=Deletions(min_parent_length=4), missed=0)
        library = build_search_space([fasta], s)
        forms = _forms(library)
        assert ("[UNIMOD:765]-MPEPTIDEK" in forms) is not excise and ("PEPTIDEK" in forms) is excise
        assert ("[UNIMOD:765]-MMSTDEQK" in forms) is not excise and ("MSTDEQK" in forms) is excise
        families = {p["modified_sequence"]: p["peptide_id"] for p in library.peptides.to_pylist()}
        deleted = set(library.peptide_deletions.column("peptide_id").to_pylist())
        counts = library.metadata["x.constellation.search_space"]["counts"]
        # Since decision 113 (PI, 2026-12-28) the deletion is a route of the
        # target: recorded on the excised span's PEPTIDEK; beside
        # [UNIMOD:765]-MPEPTIDEK, whose spelled sequence no deletion of
        # MPEPTIDEK leaves, it cannot say how it makes the row, and is
        # counted as unrecorded.
        assert (families.get("PEPTIDEK", families.get("[UNIMOD:765]-MPEPTIDEK")) in deleted) is excise
        assert counts.get("routes_unrecorded", 0) >= (0 if excise else 1)
        # ``deletions_equal_to_target`` counts only deletions with a route
        # recorded (the Claude review of decisions 113–116, science F2b)
        assert counts["deletions_equal_to_target"] >= (1 if excise else 0)
        assert counts["deletions_equal_to_target"] + counts.get("routes_unrecorded", 0) >= 1
        assert count_search_space([fasta], s)["peptidoforms_planned"] == counts["peptidoforms_planned"]


@pytest.mark.parametrize("fixed", ["Acetyl@Protein N-term", "UNIMOD:737@N-term"])
def test_a_met_loss_is_built_where_its_twin_carries_a_fixed_n_terminal_modification(tmp_path, fixed):
    # 2c9e0df: not built, though the excised twin is acetylated (or TMT)
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR")
    s = _settings(("UNIMOD:765", "variable"), (fixed, "fixed"), excise=True, missed=0)
    forms = _forms(build_search_space([fasta], s))
    assert [f for f in forms if f.startswith("[UNIMOD:765]-MPEPTIDEK")], forms


def test_a_met_loss_is_not_built_beside_an_internal_span_of_its_rest(tmp_path):
    # science F6: [765]-MELEAK beside ELEAK (here a span of another protein)
    fasta = _fasta(tmp_path, "MELEAKR", "GGKELEAKR")
    s = _settings(("UNIMOD:765", "variable"), missed=0)
    forms = _forms(build_search_space([fasta], s))
    assert "ELEAK" in forms and not [f for f in forms if "UNIMOD:765" in f]


def test_a_deletion_of_the_met_a_fixed_met_loss_removes_is_the_target(tmp_path):
    # 2c9e0df: [UNIMOD:765]-MPEPTIDEK (fixed, excision off) beside the
    # deletion PEPTIDEK; a fixed loss is never skipped, so the deletion,
    # spelled or compared as the molecule it is, is the target's
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR", "MKMSTEPKGGMK")
    s = _settings(("UNIMOD:765", "fixed"), deletions=Deletions(min_parent_length=4), missed=1)
    library = build_search_space([fasta], s)
    rows = {p["modified_sequence"]: p for p in library.peptides.to_pylist()}
    assert "[UNIMOD:765]-MPEPTIDEK" in rows and "PEPTIDEK" not in rows
    # the deletion MMSTEPK (of MKMSTEPK) spelled with the fixed loss is the
    # span MSTEPK's molecule
    assert "[UNIMOD:765]-MMSTEPK" not in rows and "MSTEPK" in rows
    counts = library.metadata["x.constellation.search_space"]["counts"]
    # recorded or, where the target's spelling cannot say how the deletion
    # makes it, counted as unrecorded (science F2b)
    assert counts["deletions_equal_to_target"] + counts.get("routes_unrecorded", 0) >= 2


def test_a_deletions_residue_loss_leaves_its_minimum_length(tmp_path):
    # 2c9e0df: [UNIMOD:765]-MAK, the deletion MAK (of MAPK) less its Met,
    # a lone AK at min_length 3 (min_parent_length 4: a deletion is at
    # least 3)
    fasta = _fasta(tmp_path, "MAPKGGR")
    s = _settings(("UNIMOD:765", "variable"), min_length=3, missed=0, deletions=Deletions(min_parent_length=4))
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "MAK" in forms and "MPK" in forms
    # the span's Met-loss (APK, 3 residues) stands, spelled by the target's
    # span, beside no deletion; no deletion's Met-loss (2 residues) is made
    targets = [f for f in forms if f.startswith("[UNIMOD:765]")
               and not library.peptides.filter(pc.equal(library.peptides.column("modified_sequence"), f))
               .column("is_decoy")[0].as_py()]  # fmt: skip
    assert targets == ["[UNIMOD:765]-MAPK"]
    assert "APK" not in forms
    counts = library.metadata["x.constellation.search_space"]["counts"]
    assert count_search_space([fasta], s)["peptidoforms_planned"] == counts["peptidoforms_planned"]


def test_a_target_met_loss_does_not_yield_to_a_decoy(tmp_path):
    # pin: a decoy's route never takes a target's molecule: B's reversed
    # protein, a decoy, makes PEPTIDEK, which is the target's
    # [UNIMOD:765]-MPEPTIDEK (since the tenth Claude review of §2 one row,
    # the target's, which its decoy protein does not claim)
    fasta = _fasta(tmp_path, "MPEPTIDEKAAGR", "GGRKEDITPEP")
    s = _settings(("UNIMOD:765", "variable"), missed=0, decoys=(DecoySet("reverse-protein"),))
    library = build_search_space([fasta], s)
    rows = {p["modified_sequence"]: p["is_decoy"] for p in library.peptides.to_pylist()}
    assert "PEPTIDEK" not in rows
    assert rows.get("[UNIMOD:765]-MPEPTIDEK") is False


# a form's molecule, every residue loss written as its residue's absence
# (the tenth review generalised this from UNIMOD:765 alone: 924c1db held
# EDITPEPK-[UNIMOD:313] beside EDITPEP, which a 765-only normaliser missed)
from test_search_space_deletions_tenth_review import molecule as _molecule  # noqa: E402


POOL = [("UNIMOD:765", "variable"), ("Oxidation@M", "variable"), ("Acetyl@Protein N-term", "fixed"),
        ("Acetyl@Protein N-term", "variable"), ("UNIMOD:737@N-term", "fixed"), ("UNIMOD:313@Protein C-term", "variable"),
        ("Deamidated@N,Q", "variable")]  # fmt: skip


@pytest.mark.parametrize("seed", range(3))
def test_random_builds_hold_no_molecule_twice(tmp_path, seed):
    # 2c9e0df: 31 of 263 random builds held one molecule twice
    fasta = _fasta(tmp_path, "MPEPTIDEKMAGELLSEAFR", "MMSTDEQKGGGKR", "MKMSTEPKGGMK", "MEDITPEPK", "GGKELEAKR")
    rnd = random.Random(seed)
    for _ in range(4):
        rules = [("UNIMOD:765", "variable"), *rnd.sample(POOL[1:], rnd.randint(0, 2))]
        if ("Acetyl@Protein N-term", "variable") in rules and ("Acetyl@Protein N-term", "fixed") in rules:
            continue
        if ("Acetyl@Protein N-term", "fixed") in rules and ("UNIMOD:737@N-term", "fixed") in rules:
            continue
        s = _settings(
            *rules, excise=rnd.random() < 0.5, min_length=rnd.choice([2, 3, 4]), missed=rnd.choice([0, 1]),
            deletions=Deletions(min_parent_length=rnd.choice([3, 4, 5])) if rnd.random() < 0.6 else None,
            max_variable=rnd.choice([1, 2]),
        )  # fmt: skip
        library = build_search_space([fasta], s)
        counts = library.metadata["x.constellation.search_space"]["counts"]
        assert count_search_space([fasta], s)["peptidoforms_planned"] == counts["peptidoforms_planned"]
        seen: dict[tuple[str, bool], list[str]] = {}
        for p in library.peptides.to_pylist():
            seen.setdefault((_molecule(p["modified_sequence"]), p["is_decoy"]), []).append(p["modified_sequence"])
        twice = {k: v for k, v in seen.items() if len(v) > 1}
        assert not twice, (rules, s.digestion, s.deletions, twice)


# ── science F2: a variable N-terminal loss displacing a fixed C-terminal one ─


@pytest.mark.parametrize(
    ("peptide", "fixed", "variable", "expected"),
    [("MR", {"C-term": "UNIMOD:1287", "R": "UNIMOD:267"}, {"Protein N-term": "UNIMOD:765"},
      {"[UNIMOD:765]-MR[UNIMOD:267]": 184.119945}),
     ("MK", {"Protein C-term": "UNIMOD:313", "K": "UNIMOD:259"}, {"Protein N-term": "UNIMOD:765"},
      {"[UNIMOD:765]-MK[UNIMOD:259]": 154.119727}),
     ("MK", {"Protein C-term": "UNIMOD:313", "K": "UNIMOD:259"}, {"Protein N-term": "UNIMOD:765", "K": "UNIMOD:1"},
      {"[UNIMOD:765]-MK[UNIMOD:259]": 154.119727, "[UNIMOD:765]-MK[UNIMOD:1][UNIMOD:259]": 196.130291}),
     ("MK", {"Protein C-term": "UNIMOD:313", "K": "UNIMOD:259", "Protein N-term": "UNIMOD:765"}, {},
      {"[UNIMOD:765]-MK[UNIMOD:259]": 154.119727})],
)  # fmt: skip
def test_a_displaced_c_terminal_loss_leaves_its_residues_modifications(peptide, fixed, variable, expected):
    # 2c9e0df: [765]-MR at 174.111676 (R light, without its fixed label),
    # [765]-MK light, and no [765]-MK[Acetyl]
    kw = dict(fixed=fixed, variable=variable, context=SiteContext(True, True), skip_unlicensed=True)
    forms = enumerate_modforms(peptide, **kw)
    assert count_modforms(peptide, **kw) == len(forms)
    spelled = [format_proforma(f) for f in forms]
    assert len(set(spelled)) == len(spelled)
    # the forms that keep the methionine keep the C-terminal loss
    c_loss = fixed.get("C-term") or fixed["Protein C-term"]
    kept = set() if fixed.get("Protein N-term") == "UNIMOD:765" else {f"{peptide}-[{c_loss}]"}
    assert {f for f in spelled if "UNIMOD:765" not in f} == kept
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)  # R[UNIMOD:267], a SILAC label
        got = {format_proforma(f): peptide_mass(f) for f in forms if "UNIMOD:765" in format_proforma(f)}
    assert got.keys() == expected.keys()
    for k, v in expected.items():
        assert got[k] == pytest.approx(v, abs=2e-6)


def test_the_search_space_builds_the_displaced_form_labelled(tmp_path):
    # 2c9e0df: [UNIMOD:765]-MK with a light lysine
    fasta = _fasta(tmp_path, "MK")
    s = _settings(("UNIMOD:313@Protein C-term", "fixed"), ("UNIMOD:259@K", "fixed"), ("UNIMOD:765", "variable"),
                  min_length=1)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        forms = _forms(build_search_space([fasta], s))
    assert "[UNIMOD:765]-MK[UNIMOD:259]" in forms and "[UNIMOD:765]-MK" not in forms


# ── boundaries I2: the molecule meets min_length ───────────────────────


def test_a_residue_loss_leaves_at_least_min_length_residues(tmp_path):
    # 2c9e0df: [765]-MAK-[313] (a lone A) and [765]-MK (a lone K) built at
    # min_length 2
    fasta = _fasta(tmp_path, "MAK", "MKGGR")
    s = _settings(("UNIMOD:765", "variable"), ("UNIMOD:313@C-term", "variable"), min_length=2, missed=1)
    library = build_search_space([fasta], s)
    forms = _forms(library)
    assert "[UNIMOD:765]-MAK-[UNIMOD:313]" not in forms and "[UNIMOD:765]-MK" not in forms
    assert {"[UNIMOD:765]-MAK", "MAK-[UNIMOD:313]"} <= set(forms)
    for f in forms:
        form = parse_proforma(f)
        assert len(form.sequence) - len(removed_residues(form)) >= 2, f
    counts = library.metadata["x.constellation.search_space"]["counts"]
    assert count_search_space([fasta], s)["peptidoforms_planned"] == counts["peptidoforms_planned"]
    assert counts["peptidoforms_enumerated"] == counts["peptidoforms_planned"]


def test_min_remaining_in_the_modform_enumeration():
    kw = dict(variable={"Protein N-term": "UNIMOD:765", "Protein C-term": "UNIMOD:313"},
              context=SiteContext(True, True), skip_unlicensed=True)  # fmt: skip
    assert "[UNIMOD:765]-MAK-[UNIMOD:313]" in {format_proforma(f) for f in enumerate_modforms("MAK", **kw)}  # pin
    two = {format_proforma(f) for f in enumerate_modforms("MAK", min_remaining=2, **kw)}
    assert two == {"MAK", "[UNIMOD:765]-MAK", "MAK-[UNIMOD:313]"}
    assert count_modforms("MAK", min_remaining=2, **kw) == 3
    with pytest.raises(ValueError, match="min_remaining"):
        count_modforms("MAK", min_remaining=0, **kw)


# ── boundaries F4: what is a label ──────────────────────────────────────


def test_a_light_only_label_labels_nothing(tmp_path):
    # 2c9e0df: a labels revision (a new key) and an experimental record
    s = _settings(("Oxidation@M", "variable"), labels=(("p.fa", ()),))
    assert search_space_revisions(s) == {}
    assert experimental_record(s) is None
    library = build_search_space([_fasta(tmp_path, "MPEPTIDEKAAGR")], s)
    assert EXPERIMENTAL_METADATA_KEY not in library.metadata
    # pin: a light entry beside a heavy one is recorded as the heavy one
    s = _settings(labels=(("p.fa", ()), ("p.fa", ("13C",))))
    assert experimental_record(s)["labels"] == ["p.fa=13C"]


def test_unimod_923_is_chemistry_again():
    # Decision 91 (this file's first form of this test) read UNIMOD:923 as a
    # label, refusing K[UNIMOD:259][UNIMOD:923]; the tenth review reversed
    # it (decision 105): 923 adds heavy GlyGly to a lysine as it is, its
    # classification notwithstanding, so it changes no atom of the chain
    from constellation.core.chem.modifications import UNIMOD
    from constellation.core.sequence import protein

    mod = UNIMOD["UNIMOD:923"]
    assert {s.classification for s in mod.all_specificities} == {"Isotopic label"}
    assert not _is_label(mod)
    assert experimental_record(_settings(("UNIMOD:923@K", "variable"))) is None
    for call in (lambda: peptide_masses([parse_proforma("PEPTIDEK[UNIMOD:923]")]),
                 lambda: fragment_ladder_arrays_batch([parse_proforma("PEPTIDEK[UNIMOD:923]")]),
                 lambda: fragment_channels([parse_proforma("PEPTIDEK[UNIMOD:923]")], np.array([0]),
                                           np.array([2]), ChannelSettings())):  # fmt: skip
        protein._EXPERIMENTAL_WARNED.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ExperimentalWarning)
            call()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        assert mass("PEPTIDEK[UNIMOD:188][UNIMOD:923]") == pytest.approx(1053.525473, abs=2e-6)


def test_unimod_923_beside_a_removal_takes_light_carbons():
    # Under decision 91, 542.327594 (the removal taking one of the heavy
    # carbons it read a label as making); 923 being chemistry again (decision
    # 105), the lysine's six carbons are light and a removal takes three
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        assert mass("AK[UNIMOD:923][Formula:C-3]GGK") == pytest.approx(543.330949, abs=2e-6)


# ── science F1: UNIMOD:822's nitrogen is the glycine's ─────────────────


@pytest.mark.parametrize(
    ("modseq", "expected"),
    [("<15N>PEPTIDEG-[UNIMOD:822]", 806.352228), ("<13C><15N>PEPTIDEG-[UNIMOD:822]", 840.466292),
     ("<2H>PEPTIDEG-[UNIMOD:822]", 851.708616), ("<13C>PEPTIDEG-[UNIMOD:822]", 832.490013),
     ("<18O>PEPTIDEG-[UNIMOD:822]", 826.435378)],
)  # fmt: skip
def test_the_glycine_loss_keeps_its_nitrogen(modseq, expected):
    # 2c9e0df: <15N> 805.355193 and <13C><15N> 839.469257 (the nitrogen
    # priced light); the other rows pin. The 18O row kills C1 (the whole residue taken, 822's
    # extra oxygen ignored: 828.439623)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        assert mass(modseq) == pytest.approx(expected, abs=2e-6)
        assert peptide_masses([parse_proforma(modseq)]).item() == pytest.approx(expected, abs=2e-6)
        assert precursor_mz(parse_proforma(modseq), charge=1) == pytest.approx(expected + 1.007276, abs=2e-6)


def test_the_glycine_losss_ions_keep_its_nitrogen():
    # 2c9e0df: every y ion of <15N>PEPTIDEG-[822] 0.997 Da light
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        loss = fragment_ladder_indices_batch([parse_proforma("<15N>PEPTIDEG-[UNIMOD:822]")])[0]
        amide = fragment_ladder_indices_batch([parse_proforma("<15N>PEPTIDE-[UNIMOD:2]")])[0]
    shift = 15.000108898 - 14.003074004  # 15N − 14N
    for key, mz in amide.items():
        ion_type, position, _charge, _loss = key
        if position >= 6:
            continue  # the glycine's bond is dead in the loss
        expected = mz + (shift if ion_type == IonType.Y else 0.0)
        assert loss[key] == pytest.approx(expected, abs=2e-6)


# ── science F4: the other surviving mutants ────────────────────────────


@pytest.mark.parametrize(
    ("rules", "digestion"),
    [((("UNIMOD:765", "variable"),), dict(excise_initiator_met=True)),  # S8
     ((("UNIMOD:1287@C-term", "variable"),), dict(min_length=2)),  # S10
     ((("UNIMOD:313@Protein C-term", "variable"),), dict())],
)  # fmt: skip
def test_every_residue_loss_space_carries_the_third_chemistry_revision(rules, digestion):
    # 2c9e0df: revision 2 (and the third row none); 4 since the tenth review
    s = SearchSpaceSettings(digestion=Digestion(**digestion), rules=tuple(ModRule.parse(r, k) for r, k in rules))
    assert MODE_REVISIONS["residue_chemistry"] == 4
    assert search_space_revisions(s) == {"residue_chemistry": 4}


# ── boundaries I3: the refusal names the rule's terminus ───────────────


@pytest.mark.parametrize("rule", ["UNIMOD:765@N-term", "UNIMOD:765@Protein N-term"])
def test_a_fixed_met_loss_refusal_names_its_rules_sites(rule):
    # 2c9e0df: "every protein N-terminal span" for either
    with pytest.raises(ValueError, match=f"fixed Met-loss on {rule.split('@')[1]}"):
        _settings((rule, "fixed"), excise=True)
