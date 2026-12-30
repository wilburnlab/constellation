"""I/L classes in decoy making (ladder-evidence §2, decision 123; PI,
2026-12-28, on the science review of decisions 117–120, F1 and F3).

I and L are two residues everywhere (decision 117). Decoy making alone
takes a sequence's I/L class (every I written L) for two rules:

- I/L-twin targets get I/L-twin decoys: one residue order for the class,
  the first every member can take, seeded by its first sequence. Under
  decision 117 each twin had its own shuffle: on 300 human proteins 4,696
  of 4,747 twin groups under shuffle-interior had decoys that were not
  twins, so the decoys lacked the near-identical competitor the targets
  have.
- A decoy that is its own target's I/L twin is a collision. Reversing
  VALYIAR's interior gives VAIYLAR, with the target's precursor and every
  b/y m/z; 109 such decoys under reverse-interior and 42 under
  reverse-c-fixed on 300 human proteins.

Helpers here never import what this round adds, so each test fails on the
code before on its behaviour.
"""

from __future__ import annotations

import random
import warnings
from pathlib import Path

import pytest

from constellation.core.sequence.proforma import format_proforma, parse_proforma
from constellation.massspec.library import decoys as D
from constellation.massspec.library.decoys import DecoySet, peptide_decoys
from constellation.massspec.library.search_space import (
    Digestion,
    SearchSpaceSettings,
    build_search_space,
)


def il(seq: str) -> str:
    return seq.replace("I", "L")


def _decoys(seqs, ds, taken=None):
    forms = [parse_proforma(s) for s in seqs]
    taken = set(seqs) if taken is None else taken
    out = peptide_decoys(forms, ds, taken=taken, key=format_proforma)
    return {seqs[t]: d.sequence for t, d in zip(out.target, out.decoy, strict=True)}, out


# ── own-target I/L twins are collisions ──────────────────────────────


@pytest.mark.parametrize("method, target", [("reverse-interior", "VALYIAR"), ("reverse-c-fixed", "IGGLK")])
def test_a_decoy_is_never_its_own_targets_il_twin(method, target):
    got, out = _decoys([target], DecoySet(method))
    decoy = got[target]
    assert il(decoy) != il(target), decoy
    assert out.n_fallback == 1  # the method's own candidate (the twin) gave way


def test_own_twins_are_refused_over_many_sequences():
    rng = random.Random(5)
    seqs = sorted({"".join(rng.choice("ILAVG") for _ in range(rng.randint(5, 9))) + "K" for _ in range(400)})
    for method in ("reverse-interior", "reverse-c-fixed", "shuffle-interior"):
        got, _ = _decoys(seqs, DecoySet(method))
        assert got, method
        assert not [t for t, d in got.items() if il(d) == il(t)], method


# ── twin targets get twin decoys ─────────────────────────────────────


@pytest.mark.parametrize("method", ["shuffle-interior", "reverse-interior", "reverse-c-fixed"])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_il_twin_targets_get_il_twin_decoys(method, seed):
    classes = [["SAMPLEIVDEK", "SAMPLELVDEK"], ["SAMPLEIIDEK", "SAMPLELIDEK", "SAMPLEILDEK", "SAMPLELLDEK"]]
    others = ["PEPTIDEK", "AGGLSTWK"]
    got, out = _decoys([t for c in classes for t in c] + others,
                       DecoySet(method, 1 if method == "shuffle-interior" else 0, seed))  # fmt: skip
    for twins in classes:
        assert {il(got[t]) for t in twins} == {il(got[twins[0]])}, twins
        assert len({got[t] for t in twins}) == len(twins)
    assert getattr(out, "n_il_split", 0) == 0


def test_the_first_twin_keeps_the_decoy_it_gets_alone():
    ds = DecoySet("shuffle-interior", 1, 3)
    alone, _ = _decoys(["SAMPLEIVDEK"], ds)
    both, _ = _decoys(["SAMPLELVDEK", "SAMPLEIVDEK"], ds)
    assert both["SAMPLEIVDEK"] == alone["SAMPLEIVDEK"]


def test_decoys_do_not_depend_on_the_order_targets_come_in():
    rng = random.Random(9)
    seqs = sorted({"".join(rng.choice("ILAVGSTE") for _ in range(rng.randint(6, 10))) + "K" for _ in range(300)})
    ds = DecoySet("shuffle-interior", 1, 2)
    first, _ = _decoys(seqs, ds)
    shuffled = seqs[:]
    rng.shuffle(shuffled)
    second, _ = _decoys(shuffled, ds)
    assert first == second


def test_a_class_no_one_order_suits_is_split_and_counted(monkeypatch):
    # Only the method's own candidate (no shuffles): the second twin's is
    # taken, so no order suits both; the first keeps it, the second goes.
    monkeypatch.setattr(D, "MAX_ATTEMPTS", 0)
    ds = DecoySet("reverse-interior")
    a, b = "SAMPLEIVDEK", "SAMPLELVDEK"
    taken = {a, b, "SEDVLELPMAK"}  # b's reversal
    got, out = _decoys([a, b], ds, taken=taken)
    assert got == {a: "SEDVIELPMAK"}
    assert getattr(out, "n_il_split", 0) == 1 and out.n_dropped == 1


# ── the build ────────────────────────────────────────────────────────


def _build(root: Path, proteins: dict[str, str], decoys):
    root.mkdir(parents=True, exist_ok=True)
    fasta = root / "p.fasta"
    fasta.write_text("".join(f">{a}\n{s}\n" for a, s in proteins.items()))
    s = SearchSpaceSettings(digestion=Digestion(missed_cleavages=0, min_length=5, max_length=30), charges=(2,),
                            min_mz=0.0, max_mz=1e9, decoys=tuple(decoys))  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_search_space([fasta], s)


def test_a_search_space_gives_twins_twin_decoys_and_no_own_twin(tmp_path):
    proteins = {"A": "SAMPLEIVDEKAGRVALYIARIGGLK", "B": "SAMPLELVDEKAGR"}
    lib = _build(tmp_path, proteins, (DecoySet(), DecoySet("shuffle-interior", 1, 4), DecoySet("reverse-c-fixed", 2)))
    rows = lib.peptides.to_pylist()
    by_id = {r["peptide_id"]: r for r in rows}
    per_set: dict[int, dict[str, str]] = {}
    for r in rows:
        if r["is_decoy"]:
            per_set.setdefault(r["decoy_set"], {})[by_id[r["decoy_of"]]["sequence"]] = r["sequence"]
    assert set(per_set) == {0, 1, 2}
    for s, made in per_set.items():
        assert il(made["SAMPLEIVDEK"]) == il(made["SAMPLELVDEK"]) != il("SAMPLEIVDEK"), s
        assert not [t for t, d in made.items() if il(d) == il(t)], s
    assert lib.metadata["x.constellation.search_space"]["layout"] == 4
