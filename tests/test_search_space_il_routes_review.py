"""The Claude review of decisions 117–120 (``docs/plans/ladder-evidence.md``
§2, decision 121): tests for what that round's code did right but nothing
held, each named with the mutation of ``865e88c`` it kills, and the two
code fixes (decoy sets settled by index; the CLI printing its route
counts), which fail on ``865e88c``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from constellation.massspec.library import families
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.search_space import (
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    build_search_space,
)

DHA = ModRule.parse("Cys->Dha@C", "fixed")
MET_LOSS = ModRule.parse("UNIMOD:765@Protein N-term", "variable")
LABEL = (("A", ("34S",)),)


def _build(root: Path, proteins: dict[str, str], *, rules=(), decoys=(DecoySet(),), excise=False, labels=(),
           deletions=True):  # fmt: skip
    root.mkdir(parents=True, exist_ok=True)
    path = root / "p.fasta"
    path.write_text("".join(f">{a}\n{s}\n" for a, s in proteins.items()))
    s = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=5, max_length=30, excise_initiator_met=excise),
        rules=tuple(rules), charges=(2,), min_mz=0.0, max_mz=1e9, decoys=tuple(decoys), labels=labels,
        deletions=Deletions(min_parent_length=6) if deletions else None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_search_space([path], s)


def _namespace(lib, decoy: bool) -> dict[str, set]:
    """Each row of one namespace by its spelling, with its deletion routes."""
    fam = {r["peptide_id"]: r for r in peptide_families(lib).to_pylist()}
    routes: dict[int, set] = {}
    for r in lib.peptide_deletions.to_pylist():
        routes.setdefault(r["peptide_id"], set()).add(
            (r["parent_sequence"], r["position"], r["residue"], r["n_loss"], r["c_loss"])
        )
    return {
        r["modified_sequence"]: routes.get(r["peptide_id"], set())
        for r in lib.peptides.to_pylist()
        if bool(r["is_decoy"]) is decoy and r["peptide_id"] in fam
    }


def _counts(lib) -> dict:
    return lib.metadata["x.constellation.search_space"]["counts"]


def _mirror(tmp_path, proteins, **kw):
    """build(P)'s targets and build(reverse P)'s decoys under reverse-protein
    decoys: the same proteins, so the same rows, routes and counts."""
    method = (DecoySet("reverse-protein"),)
    target = _build(tmp_path / "t", proteins, decoys=method, **kw)
    decoy = _build(tmp_path / "d", {a: s[::-1] for a, s in proteins.items()}, decoys=method, **kw)
    return target, decoy


# ── boundaries F1: a decoy-set deletion that is a decoy span's molecule in
#    another form (search_space.py, ``candidates_decoy``; mutation M8,
#    ``[:0]`` on it, passed all 851 search-space tests) ──────────────────


def test_a_decoy_deletion_equal_to_a_decoy_once_a_label_is_dropped_is_its_route(tmp_path):
    """The decoy-set mirror of the target-side label-route test: <34S>APECPTIDEK
    under Cys->Dha (which takes the only S) less its A is the light decoy
    PEC[UNIMOD:368]PTIDEK; its route is recorded there, one row for one
    molecule. With M8 the decoy set held two rows for it, the labelled one
    holding the route."""
    target, decoy = _mirror(tmp_path, {"A": "APECPTIDEK", "B": "PECPTIDEK"}, rules=(DHA,), labels=LABEL)
    d = _namespace(decoy, decoy=True)
    assert "<34S>PEC[UNIMOD:368]PTIDEK" not in d
    assert {(p, res) for p, _q, res, _n, _c in d["PEC[UNIMOD:368]PTIDEK"]} == {("APECPTIDEK", "A")}
    assert d == _namespace(target, decoy=False)
    assert _counts(decoy)["decoy_deletions_equal_to_decoy"] == _counts(target)["deletions_equal_to_target"] == 1


def test_a_decoy_deletion_through_a_met_loss_equal_to_a_decoy_is_its_route(tmp_path):
    """The same with the deletion spelled through a Met loss (excision on):
    [UNIMOD:765]-MAPECPTIDEK less its A, labelled, was the light decoy
    PEC[UNIMOD:368]PTIDEK, both routes recorded on it (with M8 they sat on
    a second row). Since decision 126 (the Claude review of decision 125,
    M-2) reverse-protein decoys are refused beside a residue loss and
    beside initiator-Met excision, so no decoy protein makes such a route;
    the target side keeps both."""
    with pytest.raises(ValueError, match="reverse-protein decoys cannot be made beside initiator-Met excision"):
        _mirror(tmp_path, {"A": "MAPECPTIDEK", "B": "PECPTIDEK"}, rules=(MET_LOSS, DHA), labels=LABEL, excise=True)
    target = _build(tmp_path / "t", {"A": "MAPECPTIDEK", "B": "PECPTIDEK"}, rules=(MET_LOSS, DHA), labels=LABEL,
                    excise=True)  # fmt: skip
    t = _namespace(target, decoy=False)
    assert "<34S>PEC[UNIMOD:368]PTIDEK" not in t
    assert t["PEC[UNIMOD:368]PTIDEK"] == {
        ("APECPTIDEK", 0, "A", None, None),
        ("MAPECPTIDEK", 1, "A", "UNIMOD:765", None),
    }
    assert _counts(target)["deletions_equal_to_target"] == 2


# ── boundaries F3: the family scheme is pinned (mutation M20) ──────────


def test_the_family_scheme_is_the_one_these_rules_make():
    """Family keys made by decisions 113–120's rules (I and L apart, a row's
    loss in its explanation) are family-v3; a change of those rules bumps
    it, and family-v2 keys (I = L) are not these."""
    assert families.FAMILY_SCHEME == "family-v3"


# ── science F4: peptide-level decoy sets settled by index ──────────────


def test_set_zeros_decoys_do_not_depend_on_the_order_the_sets_are_given(tmp_path):
    """A set takes what an earlier one made, so the sets are settled by
    index: set 0 (the FDR's) is the same whether an entrapment set is listed
    first. On 865e88c, listing reverse-interior (set 1) first took AGGAK and
    GAAGK from set 0, which fell back to AAGGK."""
    sets = (DecoySet("shuffle-interior", 0), DecoySet("reverse-interior", 1))

    def decoys(lib) -> list[tuple]:
        return sorted(
            (r["modified_sequence"], r["decoy_set"], r["decoy_of"]) for r in lib.peptides.to_pylist() if r["is_decoy"]
        )

    proteins = {"P1": "GAGAKAGAGKGGAAK"}
    given = _build(tmp_path / "a", proteins, decoys=sets, deletions=False)
    reversed_ = _build(tmp_path / "b", proteins, decoys=sets[::-1], deletions=False)
    assert decoys(given) == decoys(reversed_)
    assert {s for s, ds, _ in decoys(given) if ds == 0} == {"AGGAK", "GAAGK"}
    assert _counts(given)["decoy_sets"] == _counts(reversed_)["decoy_sets"]
    assert [d["set"] for d in _counts(reversed_)["decoy_sets"]] == [0, 1]


# ── boundaries F4: the CLI shows the route counts the manifest records ─


@pytest.mark.parametrize("count_only", [False, True])
def test_the_cli_prints_decoy_routes_and_unrecorded_routes(tmp_path, capsys, count_only):
    import argparse

    from constellation.massspec.cli.search_space import _build_search_space_parser, _cmd_search_space

    path = tmp_path / "p.fasta"
    path.write_text(">A\nMAEPTMDEKR\n>B\nGGKAMEPTMDEKR\n")
    parser = argparse.ArgumentParser()
    _build_search_space_parser(parser.add_subparsers())
    # reverse-interior since decision 126 (reverse-protein is refused beside
    # a residue loss), where the route is recorded: the target is written
    # as its molecule, AEPTMDEK
    argv = ["search-space", "--fasta", str(path), "--output-dir", str(tmp_path / "space"), "--deletions",
            "--variable", "UNIMOD:765@Protein N-term", "--no-initiator-met-excision",
            "--missed-cleavages", "0", "--min-length", "5"]  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _cmd_search_space(parser.parse_args([*argv, *(["--count"] if count_only else [])])) == 0
    out = capsys.readouterr().out
    assert "decoy deletion peptidoforms equal to a decoy" in out
    line = next(x for x in out.splitlines() if "routes unrecorded" in x)
    assert int(line.split()[-1].replace(",", "")) == 0
    line = next(x for x in out.splitlines() if "deletion peptidoforms equal to a target" in x)
    assert int(line.split()[-1].replace(",", "")) >= 1
