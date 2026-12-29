"""I and L two residues everywhere, and routes in every namespace (decisions
117–120 of ``docs/plans/ladder-evidence.md`` §2; the PI, 2026-12-28, and
the Claude review of decisions 113–116).

41 of the 50 tests here fail on ``aa9c170``; the other nine (the
label-route pin, two oracle seeds and six seeds of the one-mass check)
pass there and hold what it already did (the Claude review of decisions
117–120, science F5). Tests added by that review's fix round, each with
the mutation it kills, are in ``test_search_space_il_routes_review.py``.
"""

from __future__ import annotations

import collections
import json
import random
import re
import warnings
from pathlib import Path

import pyarrow as pa
import pytest

from constellation.massspec.library.decoys import DecoySet, peptide_decoys
from constellation.massspec.library.families import (
    check_family_population,
    peptide_families,
    population_fingerprint,
)
from constellation.massspec.library.search_space import (
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    build_search_space,
)


def _fasta(root: Path, proteins: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "p.fasta"
    path.write_text("".join(f">{a}\n{s}\n" for a, s in proteins.items()))
    return path


def _settings(*, rules=(), decoys=(DecoySet(),), mc=0, excise=False, deletions=True, min_parent=6, **kw):
    return SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=mc, min_length=5, max_length=30, excise_initiator_met=excise),
        rules=tuple(rules), charges=(2,), min_mz=0.0, max_mz=1e9, decoys=tuple(decoys),
        deletions=Deletions(min_parent_length=min_parent) if deletions else None, **kw,
    )  # fmt: skip


def _build(root: Path, proteins: dict[str, str], **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_search_space([_fasta(root, proteins)], _settings(**kw))


def _rows(lib) -> list[dict]:
    fam = {r["peptide_id"]: r for r in peptide_families(lib).to_pylist()}
    routes = collections.defaultdict(set)
    for r in lib.peptide_deletions.to_pylist():
        routes[r["peptide_id"]].add((r["parent_sequence"], r["position"], r["residue"], r["n_loss"], r["c_loss"]))
    return [
        {**r, **{k: fam[r["peptide_id"]][k] for k in ("identity_family", "localization_family", "is_deletion")},
         "routes": routes.get(r["peptide_id"], set())}
        for r in lib.peptides.to_pylist()
    ]  # fmt: skip


def _by(lib, decoy: bool = False) -> dict[str, dict]:
    return {r["modified_sequence"]: r for r in _rows(lib) if bool(r["is_decoy"]) is decoy}


# ── decision 117: I and L two residues in decoys ───────────────────────


def test_a_decoy_may_be_a_targets_il_twin(tmp_path):
    """SAMPLEIVDEK's interior reversal SEDVIELPMAK is the I/L twin of the
    target SEDVLELPMAK: made (until then it fell back to a shuffle)."""
    lib = _build(tmp_path, {"A": "SAMPLEIVDEKAGR", "B": "SEDVLELPMAKAGR"}, deletions=False)
    rows = lib.peptides.to_pylist()
    by_id = {r["peptide_id"]: r for r in rows}
    decoy_of = {by_id[r["decoy_of"]]["sequence"]: r["sequence"] for r in rows if r["is_decoy"]}
    assert decoy_of["SAMPLEIVDEK"] == "SEDVIELPMAK"
    assert not {r["sequence"] for r in rows if r["is_decoy"]} & {r["sequence"] for r in rows if not r["is_decoy"]}


def test_il_twin_targets_get_twin_decoys(tmp_path):
    """Under a shuffle, I/L twins' decoys are twins (decision 123), the
    first twin's (in sorted order) the decoy it gets alone. Under decision
    117 each twin had its own seeded shuffle, and the decoys were not twins
    (the science review of 117–120, F1)."""
    def il_class(seq: str) -> str:
        return seq.replace("I", "L")

    method = (DecoySet("shuffle-interior"),)
    both = _build(tmp_path / "both", {"A": "SAMPLEIVDEKAGR", "B": "SAMPLELVDEKAGR"}, decoys=method, deletions=False)
    rows = both.peptides.to_pylist()
    by_id = {r["peptide_id"]: r for r in rows}
    decoy_of = {by_id[r["decoy_of"]]["sequence"]: r["sequence"] for r in rows if r["is_decoy"]}
    assert decoy_of["SAMPLEIVDEK"] != decoy_of["SAMPLELVDEK"]
    assert il_class(decoy_of["SAMPLEIVDEK"]) == il_class(decoy_of["SAMPLELVDEK"])
    alone = _build(tmp_path / "A", {"A": "SAMPLEIVDEKAGR"}, decoys=method, deletions=False).peptides.to_pylist()
    assert decoy_of["SAMPLEIVDEK"] == next(r["sequence"] for r in alone if r["is_decoy"])


def test_peptide_decoys_take_no_il_equivalence():
    """``peptide_decoys``'s collision test is by sequence, I and L apart."""
    from constellation.core.sequence.proforma import format_proforma, parse_proforma

    forms = [parse_proforma("SAMPLEIVDEK")]
    out = peptide_decoys(forms, DecoySet(), taken={"SAMPLEIVDEK", "SEDVLELPMAK"}, key=format_proforma)
    assert [d.sequence for d in out.decoy] == ["SEDVIELPMAK"] and out.n_fallback == 0


def test_a_reversed_proteins_deletion_may_be_a_spans_il_twin(tmp_path):
    """A reverse-protein decoy deletion that is a span's I/L twin is made
    (until then dropped as one of its masses)."""
    lib = _build(tmp_path, {"Q": "GAKDITPEPAKEDLTPEPAKGAM"}, decoys=(DecoySet("reverse-protein"),))
    decoys = {r["sequence"] for r in lib.peptides.to_pylist() if r["is_decoy"]}
    # the decoy protein MAGKAPEPTLDEKAPEPTIDKAG: its span APEPTLDEK, less its
    # E, is APEPTLDK, the I/L twin of the decoy span APEPTIDK
    assert {"APEPTLDEK", "APEPTIDK", "APEPTLDK"} <= decoys


# ── decision 117: I and L two residues in families ─────────────────────


def test_a_targets_il_twin_deletion_does_not_pull_it_into_the_deletions_family(tmp_path):
    """Science F3: the target APEPTLDEK and the deletion APEPTIDEK (its I/L
    twin, of ATPEPTIDEK) shared a molecule token, so the target joined the
    deletion's family and ATPEPIDEK, the other placement, became its
    localization alternative."""
    by = _by(_build(tmp_path, {"A": "GGKAPEPTLDEKR", "B": "GGKATPEPTIDEKR"}))
    assert by["APEPTLDEK"]["identity_family"] != by["APEPTIDEK"]["identity_family"]
    assert by["APEPTLDEK"]["identity_family"] != by["ATPEPIDEK"]["identity_family"]
    assert by["APEPTIDEK"]["identity_family"] == by["ATPEPIDEK"]["identity_family"]


# ── boundaries F1 / science F4: routes in a decoy set's namespace ──────


def test_decoy_routes_mirror_target_routes_under_reverse_protein(tmp_path):
    """Decision 113 in the decoy namespace: reverse(P1)'s decoy protein is
    P1, so its decoys hold what P1's targets hold, routes and families
    alike (until then a decoy span peptide kept no deletion rows, and
    APPTIDEK and APEPTIDK were identity competitors as decoys only)."""
    p1 = "MAGKAPEPTIDEKAPEPTIDKAG"
    method = (DecoySet("reverse-protein"),)
    target = _by(_build(tmp_path / "t", {"P1": p1}, decoys=method))
    decoy = _by(_build(tmp_path / "d", {"Q": p1[::-1]}, decoys=method), decoy=True)
    for seq in ("APEPTIDEK", "APEPTIDK", "APPTIDEK", "APEPTDEK"):
        assert decoy[seq]["routes"] == target[seq]["routes"], seq
        assert decoy[seq]["is_deletion"] == target[seq]["is_deletion"], seq
    assert ("APEPTIDEK", 7, "E", None, None) in decoy["APEPTIDK"]["routes"]
    assert decoy["APPTIDEK"]["identity_family"] == decoy["APEPTIDK"]["identity_family"]
    assert decoy["APPTIDEK"]["localization_family"] != decoy["APEPTIDK"]["localization_family"]


def test_decoy_routes_are_counted_apart(tmp_path):
    """A decoy set counts its routes as the targets count theirs: build(P)'s
    targets and build(reverse P)'s decoys are one population, so the counts
    mirror where no decoy is dropped as a target's (the Claude review of
    decisions 117–120, boundaries F4: asserted only >= 1 until then)."""
    p1 = "MAGKAPEPTIDEKAPEPTIDKAG"
    method = (DecoySet("reverse-protein"),)
    target = _build(tmp_path / "t", {"P1": p1}, decoys=method).metadata["x.constellation.search_space"]["counts"]
    decoy = _build(tmp_path / "d", {"Q": p1[::-1]}, decoys=method).metadata["x.constellation.search_space"]["counts"]
    assert target["decoy_sets"][0]["dropped"] == decoy["decoy_sets"][0]["dropped"] == 0
    assert decoy["decoy_deletions_equal_to_decoy"] == target["deletions_equal_to_target"] >= 1
    assert target["decoy_deletions_equal_to_decoy"] == decoy["deletions_equal_to_target"]


# ── science F1: a row's residue loss is part of its explanation ────────


def test_a_rows_residue_loss_keeps_its_family_one_composition(tmp_path):
    """AEPTMDEK is MMAEPTMDEK less one M of its run and its first M
    (UNIMOD:765): one family with MAEPTDEK (MMAEPTDEK's Met-loss molecule,
    written [UNIMOD:765]-MMAEPTDEK until decision 126), its placement
    alternative, never with MMAEPTDEK, 131 Da heavier."""
    met_loss = (ModRule.parse("UNIMOD:765@Protein N-term", "variable"),)
    by = _by(_build(tmp_path, {"A": "MMAEPTMDEKR", "B": "GGKAEPTMDEKR"}, rules=met_loss))
    assert ("MMAEPTMDEK", 0, "M", "UNIMOD:765", None) in by["AEPTMDEK"]["routes"]
    assert by["AEPTMDEK"]["identity_family"] == by["MAEPTDEK"]["identity_family"]
    assert by["AEPTMDEK"]["identity_family"] != by["MMAEPTDEK"]["identity_family"]


# ── science F2b: what deletions_equal_to_target counts ─────────────────


def test_an_unrecorded_route_is_not_counted_as_recorded(tmp_path):
    """A deletion whose only route onto the target could not be written (the
    target spelled [UNIMOD:765]-MAEPTMDEK, the deletion AEPTMDEK) was
    counted in routes_unrecorded, not in deletions_equal_to_target. Since
    decision 126 the target is written as its molecule, AEPTMDEK, so the
    deletion is recorded as its route and counted as such."""
    met_loss = (ModRule.parse("UNIMOD:765@Protein N-term", "variable"),)
    lib = _build(tmp_path, {"A": "MAEPTMDEKR", "B": "GGKAMEPTMDEKR"}, rules=met_loss)
    counts = lib.metadata["x.constellation.search_space"]["counts"]
    assert counts.get("routes_unrecorded", 0) == 0
    assert counts["deletions_equal_to_target"] >= 1
    by = _by(lib)
    assert ("AMEPTMDEK", 1, "M", None, None) in by["AEPTMDEK"]["routes"]


# ── boundaries F2: the population covers the span edges ────────────────


def test_a_subset_that_drops_a_span_edge_changes_the_population(tmp_path):
    lib = _build(tmp_path, {"P1": "APEPTIDK", "P2": "APEPTIDEK"}, min_parent=9)
    pid = dict(zip(lib.proteins.column("accession").to_pylist(), lib.proteins.column("protein_id").to_pylist(), strict=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sub = lib.subset_proteins([pid["P2"]])
    assert sub.peptides.num_rows == lib.peptides.num_rows
    assert sub.span_peptide.num_rows < lib.span_peptide.num_rows
    assert population_fingerprint(sub) != population_fingerprint(lib)
    with pytest.raises(ValueError):
        check_family_population(peptide_families(lib), library=sub)


def test_the_population_covers_a_rows_residue_loss():
    """Two deletion tables apart only by a row's loss are two populations."""
    peptides = pa.table({"peptide_id": pa.array([1], pa.int64()), "modified_sequence": pa.array(["AEPK"]),
                         "is_decoy": pa.array([False]), "decoy_set": pa.array([None], pa.int16())})  # fmt: skip

    def population(n_loss):
        deletions = pa.table({"peptide_id": pa.array([1], pa.int64()), "parent_sequence": pa.array(["MAEPPK"]),
                              "residue": pa.array(["P"]), "n_loss": pa.array([n_loss], pa.string()),
                              "c_loss": pa.array([None], pa.string())})  # fmt: skip
        spans = pa.table({"peptide_id": pa.array([], pa.int64())})
        return population_fingerprint(
            type("L", (), {"peptides": peptides, "peptide_deletions": deletions, "span_peptide": spans})()
        )

    assert population(None) != population("UNIMOD:765")


# ── boundaries F3: an older space is refused where families are read (decision 124)


def _stale(lib):
    from dataclasses import replace

    meta = json.loads(json.dumps(lib.metadata_extras, default=str))
    meta["x.constellation.search_space"]["revisions"] = {"deletions": 1}
    return replace(lib, metadata_extras=meta)


def test_families_and_targets_refuse_a_space_of_an_older_deletions_revision(tmp_path):
    # warned until decision 124 (PI, 2026-12-28)
    from constellation.massspec.library.search_space import StaleSearchSpaceError
    from constellation.massspec.quant.targets import targets_from_library

    stale = _stale(_build(tmp_path, {"P1": "APEPTIDEK"}))
    with pytest.raises(StaleSearchSpaceError, match="made in deletions mode by older code"):
        peptide_families(stale)
    with pytest.raises(StaleSearchSpaceError, match="made in deletions mode by older code"):
        targets_from_library(stale)


# ── boundaries F5 / science F5: a route onto a label-equal target ──────


def test_a_deletion_equal_to_a_target_once_a_label_is_dropped_is_its_route(tmp_path):
    """<34S>APECPTIDEK under Cys->Dha (which takes the only S) less its A is
    the light target PECPTIDEK: its route is recorded there."""
    path = _fasta(tmp_path, {"A": "APECPTIDEK", "B": "PECPTIDEK"})
    s = _settings(decoys=(), rules=(ModRule.parse("Cys->Dha@C", "fixed"),), labels=(("A", ("34S",)),), min_parent=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib = build_search_space([path], s)
    rows = [r for r in _rows(lib) if r["sequence"] == "PECPTIDEK"]
    assert len(rows) == 1
    assert {(parent, residue) for parent, _p, residue, _n, _c in rows[0]["routes"]} == {("APECPTIDEK", "A")}


# ── boundaries F6: --resume holds a finished space to a budget given ───


def _cli():
    import argparse

    from constellation.massspec.cli.search_space import _build_search_space_parser, _cmd_search_space

    parser = argparse.ArgumentParser()
    _build_search_space_parser(parser.add_subparsers())
    return lambda argv: _cmd_search_space(parser.parse_args(argv))


@pytest.mark.parametrize("budget", ["--max-precursors", "--max-peptidoforms"])
def test_resume_refuses_a_finished_space_over_a_budget_given(tmp_path, capsys, budget):
    """At the edge of each budget, on a space with deletions and decoys:
    --resume keeps a space holding exactly N and refuses one over N-1, as a
    fresh build does (the Claude review of decisions 117–120, boundaries
    F2: only --max-precursors 1 was tested, so dropping the peptidoform
    check, > as >=, and counting target precursors only all passed)."""
    run = _cli()
    fasta = _fasta(tmp_path, {"P1": "APEPTIDEKAPEPTIDKAGR", "P2": "MSAMPLEIVDEKR"})
    out = tmp_path / "space"
    base = ["search-space", "--fasta", str(fasta), "--output-dir", str(out), "--deletions"]
    assert run(base) == 0
    counts = json.loads((out / "manifest.json").read_text())["metadata"]["x.constellation.search_space"]["counts"]
    if budget == "--max-precursors":
        n = counts["precursors"] + counts["deletion_precursors"] + counts["decoy_precursors"]
        assert n > counts["precursors"] + counts["deletion_precursors"] > counts["precursors"]
    else:
        n = counts["peptidoforms_planned"]
    capsys.readouterr()
    assert run([*base, "--resume", budget, str(n)]) == 0
    assert run([*base, "--resume", budget, str(n - 1)]) == 1
    assert "budget" in capsys.readouterr().err
    assert run([*base, "--resume"]) == 0
    fresh = ["search-space", "--fasta", str(fasta), "--deletions", budget]
    assert run([*fresh, str(n), "--output-dir", str(tmp_path / "at")]) == 0
    assert run([*fresh, str(n - 1), "--output-dir", str(tmp_path / "under")]) != 0


# ── an independent oracle, I and L apart ───────────────────────────────


def _cleave(seq: str) -> list[int]:
    return sorted({0, len(seq), *(m.end() for m in re.finditer(r"(?<=[KR])(?!P)", seq) if 0 < m.end() < len(seq))})


def _oracle(proteins: dict[str, str], mc: int, lo: int = 5, hi: int = 30, min_parent: int = 6):
    """Targets only, no modifications. A molecule is its residue string (I
    and L two residues); its routes are every span and every (span,
    maximal run) deletion that makes it; one identity family is closed
    over shared explanations ((sequence, ''), or (parent, deleted residue))."""
    spans = []
    for seq in proteins.values():
        cuts = _cleave(seq)
        for i in range(len(cuts) - 1):
            for j in range(i + 1, min(i + 2 + mc, len(cuts))):
                if lo <= cuts[j] - cuts[i] <= hi:
                    spans.append(seq[cuts[i] : cuts[j]])
    span_mols = set(spans)
    routes = collections.defaultdict(set)
    for seq in spans:
        if len(seq) < min_parent:
            continue
        i = 0
        while i < len(seq):
            j = i
            while j < len(seq) and seq[j] == seq[i]:
                j += 1
            routes[seq[:i] + seq[i + 1 :]].add((seq, i, seq[i]))
            i = j
    mols = span_mols | set(routes)
    up = {m: m for m in mols}

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    first: dict = {}
    for m in sorted(mols):
        tokens = [("e", m, "")] if m in span_mols else []
        tokens += [("e", parent, residue) for parent, _pos, residue in routes.get(m, ())]
        for t in tokens:
            k = first.setdefault(t, m)
            a, b = find(m), find(k)
            if a != b:
                up[max(a, b)] = min(a, b)
    return span_mols, routes, {m: find(m) for m in mols}


def _random_proteins(rng: random.Random, n: int) -> dict[str, str]:
    alphabet, motifs = "AEGILMDTPKRQ", ["PEPTIDEK", "PEPTLDEK", "GGGK", "AAPK", "LLIK", "MAGK"]
    out = {}
    for i in range(n):
        parts: list[str] = []
        target_len = rng.randint(12, 40)
        while sum(map(len, parts)) < target_len:
            parts.append(rng.choice(motifs) if rng.random() < 0.35 else
                         "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 6))))  # fmt: skip
        out[f"P{i}"] = re.sub(r"([KR])P", r"\1A", "".join(parts))
    return out


@pytest.mark.parametrize("seed", range(24))
def test_the_build_is_the_oracles(tmp_path, seed):
    """One row per molecule, every route recorded, the oracle's identity
    families (so M1 holds and I/L twins are never joined by being twins),
    one composition per family and one molecule per localization."""
    rng = random.Random(seed)
    proteins = _random_proteins(rng, rng.randint(2, 5))
    mc = rng.choice((0, 1))
    span_mols, routes, fam = _oracle(proteins, mc)
    lib = _build(tmp_path, proteins, decoys=(), mc=mc)
    rows = [r for r in _rows(lib) if not r["is_decoy"]]
    seqs = collections.Counter(r["sequence"] for r in rows)
    assert max(seqs.values()) == 1
    assert set(seqs) == set(fam)
    for r in rows:
        assert {(p, pos, res) for p, pos, res, _n, _c in r["routes"]} == routes.get(r["sequence"], set()), r["sequence"]
    ident = {r["sequence"]: r["identity_family"] for r in rows}
    assert {frozenset(m for m in fam if fam[m] == f) for f in set(fam.values())} == {
        frozenset(s for s in ident if ident[s] == f) for f in set(ident.values())
    }
    by_family = collections.defaultdict(set)
    for s, f in ident.items():
        by_family[f].add("".join(sorted(s.replace("I", "L"))))  # one elemental composition (I, L: C6H11NO)
    assert all(len(c) == 1 for c in by_family.values())
    local = collections.defaultdict(set)
    for r in rows:
        local[r["localization_family"]].add(r["sequence"])
    assert all(len(m) == 1 for m in local.values())


@pytest.mark.parametrize("seed", range(12))
def test_no_identity_family_holds_two_masses_with_met_loss_and_decoys(tmp_path, seed):
    """Science F1 at random: with a variable Met-loss and decoys, every
    identity family is one composition (one neutral mass). Reverse-interior
    decoys since decision 126 (reverse-protein is refused beside a residue
    loss)."""
    rng = random.Random(1000 + seed)
    proteins = {k: "M" + v for k, v in _random_proteins(rng, rng.randint(2, 4)).items()}
    met_loss = (ModRule.parse("UNIMOD:765@Protein N-term", "variable"),)
    excise = rng.random() < 0.5
    lib = _build(tmp_path, proteins, rules=met_loss, decoys=(DecoySet("reverse-interior"),), excise=excise)
    mass = {}
    for r in lib.precursors.to_pylist():
        mass[r["peptide_id"]] = round((r["precursor_mz"] - 1.007276467) * r["charge"], 4)
    by_family = collections.defaultdict(set)
    for r in _rows(lib):
        if r["peptide_id"] in mass:
            by_family[r["identity_family"]].add(mass[r["peptide_id"]])
    assert all(len(m) == 1 for m in by_family.values())
