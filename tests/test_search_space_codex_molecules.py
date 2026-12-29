"""Codex's review of §2 at 21b0705 (``docs/plans/ladder-evidence.md`` §2,
decision 125): one physical-molecule representation for the enumeration,
the routes, the families and the decoys, and the stale-space guards at the
lowest entry points.

The molecule oracle here is independent of the build's: a residue loss is
written plainly at a terminus where doing so leaves the mass unchanged
(a labelled UNIMOD:822 does not), and a global label is dropped where it
changes no mass (no atom of its element left)."""

from __future__ import annotations

import json
import random
import warnings
from dataclasses import replace
from itertools import combinations, permutations
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.core.sequence.proforma import format_proforma, parse_proforma
from constellation.massspec.library import load_library, save_library
from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import (
    check_family_population,
    family_strings,
    peptide_families,
    population_fingerprint,
)
from constellation.massspec.library.ids import canonical_peptide_key
from constellation.massspec.library.search_space import (
    SEARCH_SPACE_LAYOUT,
    SEARCH_SPACE_METADATA_KEY,
    SEARCH_SPACE_PROVENANCE_KEY,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceSettings,
    StaleSearchSpaceError,
    build_search_space,
    search_space_provenance,
)
from constellation.core.sequence.protein import peptide_mass

MET_LOSS = ModRule.parse("UNIMOD:765@Protein N-term", "variable")
MET_ACETYL_LOSS = ModRule.parse("UNIMOD:766@Protein N-term", "variable")
GLY_LOSS = ModRule.parse("UNIMOD:822@Protein C-term", "variable")
OXIDATION = ModRule.parse("Oxidation@M", "variable")

# ── the oracle ────────────────────────────────────────────────────────────

#: residue loss → (terminus, residue, what it leaves at the terminus)
LOSSES = {
    "UNIMOD:765": ("N", "M", None), "UNIMOD:766": ("N", "M", "UNIMOD:1"),
    "UNIMOD:313": ("C", "K", None), "UNIMOD:1287": ("C", "R", None), "UNIMOD:822": ("C", "G", "UNIMOD:2"),
}  # fmt: skip


def _loss(tms) -> str | None:
    for tm in tms:
        if tm.mod is not None and f"{tm.mod.cv}:{tm.mod.accession}" in LOSSES:
            return f"{tm.mod.cv}:{tm.mod.accession}"
    return None


def _plain(form, terminus: str):
    """``form`` with its residue loss at ``terminus`` written plainly."""
    loss = _loss(form.n_term_mods if terminus == "N" else form.c_term_mods)
    if loss is None:
        return form
    _t, residue, leaves = LOSSES[loss]
    seq, mods = form.sequence, dict(form.residue_mods)
    if terminus == "N":
        assert seq[0] == residue
        left = (parse_proforma(f"[{leaves}]-A").n_term_mods[0],) if leaves else ()
        return replace(form, sequence=seq[1:], residue_mods={i - 1: t for i, t in mods.items() if i > 0},
                       n_term_mods=left)  # fmt: skip
    assert seq[-1] == residue
    mods.pop(len(seq) - 1, None)
    left = (parse_proforma(f"A-[{leaves}]").c_term_mods[0],) if leaves else ()
    return replace(form, sequence=seq[:-1], residue_mods=mods, c_term_mods=left)


def molecule(modseq: str) -> str:
    """The physical molecule a spelling is, as a canonical key: each residue
    loss written plainly where that keeps the mass, each global label
    dropped where it changes none."""
    form = parse_proforma(modseq)
    mass = peptide_mass(form)
    for terminus in ("N", "C"):
        plain = _plain(form, terminus)
        if plain is not form and abs(peptide_mass(plain) - mass) < 1e-6:
            form = plain
    if form.global_isotopes:
        bare = replace(form, global_isotopes=())
        kept = tuple(
            iso for iso in form.global_isotopes
            if abs(peptide_mass(replace(bare, global_isotopes=(iso,))) - peptide_mass(bare)) > 1e-6
        )  # fmt: skip
        form = replace(form, global_isotopes=kept)
    return canonical_peptide_key(format_proforma(form))


def _build(tmp: Path, proteins, *, rules=(), decoys=(DecoySet(),), labels=(), deletions=False, max_variable=2,
           termini=(), min_length=5, excise=False):  # fmt: skip
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "p.fasta"
    path.write_text("".join(f">{a}\n{s}\n" for a, s in proteins))
    s = SearchSpaceSettings(
        digestion=Digestion(missed_cleavages=0, min_length=min_length, max_length=40, excise_initiator_met=excise),
        rules=tuple(rules), charges=(2,), min_mz=0.0, max_mz=1e9, decoys=tuple(decoys), labels=tuple(labels),
        deletions=Deletions(min_parent_length=6) if deletions else None, max_variable=max_variable,
        protein_termini=tuple(termini),
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_search_space([path], s)


def _rows(lib) -> list[dict]:
    return lib.peptides.to_pylist()


def _no_two_rows_one_molecule(lib) -> None:
    seen: dict[tuple, str] = {}
    for r in _rows(lib):
        k = (r["is_decoy"], r["decoy_set"], molecule(r["modified_sequence"]))
        assert k not in seen, (seen[k], r["modified_sequence"])
        seen[k] = r["modified_sequence"]


def _population(lib) -> dict:
    """What a build holds, named by spellings and accessions only (no row
    order, no ids): rows with their decoy's source, protein claims, span
    edges with losses, deletion rows."""
    seq = {r["peptide_id"]: r["modified_sequence"] for r in _rows(lib)}
    acc = {r["protein_id"]: r["accession"] for r in lib.proteins.to_pylist()}
    return {
        "rows": sorted((r["modified_sequence"], r["is_decoy"], r["decoy_set"], seq.get(r["decoy_of"]))
                       for r in _rows(lib)),  # fmt: skip
        "claims": sorted((acc[r["protein_id"]], seq[r["peptide_id"]]) for r in lib.protein_peptide.to_pylist()),
        "edges": sorted((acc[r["protein_id"]], r["start"], r["end"], seq[r["peptide_id"]], r["n_loss"] or "",
                         r["c_loss"] or "") for r in lib.span_peptide.to_pylist()),  # fmt: skip
        "deletions": sorted((acc.get(r["protein_id"], ""), r["parent_sequence"], r["position"],
                             seq[r["peptide_id"]], r["n_loss"] or "", r["c_loss"] or "")
                            for r in lib.peptide_deletions.to_pylist()),  # fmt: skip
        "population": population_fingerprint(lib),
        "families": sorted(
            (seq[r["peptide_id"]], r["identity_family"]) for r in peptide_families(lib).to_pylist()
        ),
    }


# ── H1: UNIMOD:766's acetyl counted once ─────────────────────────────────


def test_h1_a_766_route_counts_its_acetyl_once(tmp_path):
    # [UNIMOD:766]-MMAEPTDEK[UNIMOD:1] (an acetyl more) shared the family of
    # [UNIMOD:1]-AEPTMDEK, whose deletion route's acetyl was counted twice
    lib = _build(tmp_path, [("A", "MMAEPTMDEK"), ("B", "AEPTMDEK")],
                 rules=(ModRule.parse("UNIMOD:766@Protein N-term", "variable"),
                        ModRule.parse("Acetyl@N-term,K", "variable")),
                 decoys=(), deletions=True)  # fmt: skip
    fam = {r["peptide_id"]: r["identity_family"] for r in peptide_families(lib).to_pylist()}
    by = {r["modified_sequence"]: fam[r["peptide_id"]] for r in _rows(lib)}
    # written as its molecule, Ac-MAEPTDEK, since decision 126
    heavier = [s for s in by if s.startswith("[UNIMOD:1]-MAEPTDEK") and "K[UNIMOD:1]" in s]
    assert heavier and "[UNIMOD:1]-AEPTMDEK" in by
    for s in heavier:
        # its family is that of the molecule of its mass, Ac-AEPTMDEK with
        # an acetyl K, not the lighter Ac-AEPTMDEK's
        assert by[s] != by["[UNIMOD:1]-AEPTMDEK"], s
        assert by[s] == by["[UNIMOD:1]-AEPTMDEK[UNIMOD:1]"], s
    # and the 766 route of [UNIMOD:1]-AEPTMDEK explains it as UNIMOD:766
    # and the deletion, the acetyl once
    identity, _loc, _del = family_strings(lib)
    light = identity[[r["modified_sequence"] for r in _rows(lib)].index("[UNIMOD:1]-AEPTMDEK")]
    assert light.endswith("|1xUNIMOD:1")


# ── H2: a decoy is no target's molecule ─────────────────────────────────


def test_h2_a_decoy_through_an_ineffective_label_is_no_target(tmp_path):
    # <34S>[UNIMOD:765]-MFEDQAK, the molecule FEDQAK once its label has no
    # sulfur left, was a decoy beside the target FEDQAK
    lib = _build(tmp_path, [("A", "MAQDEFK"), ("B", "FEDQAK")], rules=(MET_LOSS,), labels=(("A", ("34S",)),))
    targets = {molecule(r["modified_sequence"]) for r in _rows(lib) if not r["is_decoy"]}
    decoys = [molecule(r["modified_sequence"]) for r in _rows(lib) if r["is_decoy"]]
    assert "FEDQAK" in targets
    assert not targets & set(decoys)
    _no_two_rows_one_molecule(lib)


# ── H3: a label that changes nothing makes no second row ─────────────────


@pytest.mark.parametrize("proteins, labels", [
    ([("a", "PEPTIDEK"), ("b", "PEPTIDEK"), ("c", "APEPTIDEK")], (("a", ("34S",)), ("c", ("33S",)))),
    ([("a", "APEPTIDEK"), ("b", "APEPTIDEK")], (("a", ("34S",)),)),
])  # fmt: skip
def test_h3_an_ineffective_label_is_one_molecule_in_any_order(tmp_path, proteins, labels):
    built = [
        _build(tmp_path / str(i), order, labels=labels, deletions=True)
        for i, order in enumerate((proteins, proteins[::-1]))
    ]
    for lib in built:
        _no_two_rows_one_molecule(lib)
        assert "<34S>PEPTIDEK" not in {r["modified_sequence"] for r in _rows(lib)}
    assert _population(built[0]) == _population(built[1])


# ── H4: an N-terminal loss beside a labelled UNIMOD:822 ──────────────────


def test_h4_a_labelled_822_does_not_undo_an_n_terminal_loss(tmp_path):
    lib = _build(tmp_path, [("A", "MPEPTIDEG")], rules=(MET_LOSS, GLY_LOSS), labels=(("A", ("15N",)),), decoys=(),
                 excise=True)  # fmt: skip
    forms = {r["modified_sequence"] for r in _rows(lib)}
    assert "<15N>PEPTIDEG-[UNIMOD:822]" in forms
    assert "<15N>[UNIMOD:765]-MPEPTIDEG-[UNIMOD:822]" not in forms
    _no_two_rows_one_molecule(lib)
    # the 822 route of the labelled chain stays its own molecule (decision 104)
    assert "<15N>PEPTIDE-[UNIMOD:2]" not in forms


# ── H5: decoys settled the same whatever the FASTA's order ───────────────


def test_h5_decoys_do_not_follow_the_fasta_order(tmp_path):
    proteins = [("A", "MACDEFK"), ("B", "FACDEK")]
    built = [_build(tmp_path / str(i), order, rules=(MET_LOSS,)) for i, order in enumerate((proteins, proteins[::-1]))]
    assert _population(built[0]) == _population(built[1])
    for lib in built:
        _no_two_rows_one_molecule(lib)


# ── M1: I/L classes of molecules ─────────────────────────────────────────


def test_m1_twin_molecules_get_twin_decoys(tmp_path):
    lib = _build(tmp_path, [("A", "MAIQDEFK"), ("B", "ALQDEFK")], rules=(MET_LOSS,))
    seq = {r["peptide_id"]: r["modified_sequence"] for r in _rows(lib)}
    decoy_of = {molecule(seq[r["decoy_of"]]): molecule(r["modified_sequence"]) for r in _rows(lib) if r["is_decoy"]}
    a, b = decoy_of["AIQDEFK"], decoy_of["ALQDEFK"]
    assert a != b and a.replace("I", "L") == b.replace("I", "L")


# ── M2: a library saved over a finished space; resume holds to the counts ─


def test_m2_saving_over_a_finished_space_unmarks_it(tmp_path):
    from constellation.core.stages import SUCCESS_MARKER, mark_done

    lib = _build(tmp_path, [("A", "PEPTIDEKWELCAMEK")])
    out = tmp_path / "out"
    save_library(lib, out, format="parquet_dir")
    mark_done(out, "key")
    save_library(lib.subset_precursors(lib.precursors["precursor_id"][:1]), out, format="parquet_dir")
    assert not (out / SUCCESS_MARKER).exists()


def test_m2_resume_rebuilds_a_space_whose_tables_are_not_its_counts(tmp_path):
    import argparse

    from constellation.massspec.cli.search_space import _build_search_space_parser, _cmd_search_space

    fasta = tmp_path / "p.fa"
    fasta.write_text(">a\nPEPTIDEK\n>b\nWELCAMEKWPEPTIDEK\n")
    out = tmp_path / "out"
    parser = argparse.ArgumentParser()
    _build_search_space_parser(parser.add_subparsers())
    args = parser.parse_args(["search-space", "--fasta", str(fasta), "--output-dir", str(out), "--resume"])
    assert _cmd_search_space(args) == 0
    whole = load_library(out).precursors.num_rows
    # written over behind the writer's back (the marker stays)
    table = pq.read_table(out / "precursors.parquet")
    pq.write_table(table.slice(0, 1), out / "precursors.parquet")
    assert _cmd_search_space(args) == 0
    assert load_library(out).precursors.num_rows == whole


# ── M3: a plan's targets are its own and current ─────────────────────────


def _stale_table(table: pa.Table, lib) -> pa.Table:
    record = search_space_provenance(lib)
    record = {**record, "layout": SEARCH_SPACE_LAYOUT - 1}
    meta = {**(table.schema.metadata or {}), SEARCH_SPACE_PROVENANCE_KEY.encode(): json.dumps(record).encode()}
    return table.replace_schema_metadata(meta)


def _stale(lib):
    record = dict(lib.metadata[SEARCH_SPACE_METADATA_KEY])
    record["layout"] = SEARCH_SPACE_LAYOUT - 1
    return lib.with_metadata({SEARCH_SPACE_METADATA_KEY: record})


def test_m3_a_plan_with_stale_targets_is_refused_when_read(tmp_path):
    from constellation.massspec.quant.targets import targets_from_library
    from constellation.massspec.sweep.queries import QueryPlan, compile_queries

    lib = _build(tmp_path, [("A", "PEPTIDEKWELCAMEKAAGR")])
    targets = targets_from_library(lib)
    plan = compile_queries(targets, levels=[1])
    plan.write(tmp_path / "plan")
    pq.write_table(_stale_table(targets, lib), tmp_path / "plan" / "targets.parquet")
    with pytest.raises(StaleSearchSpaceError):
        QueryPlan.read(tmp_path / "plan")


def test_m3_targets_in_another_order_are_not_the_plans(tmp_path):
    from constellation.massspec.quant.targets import targets_from_library
    from constellation.massspec.sweep.queries import QueryPlan, compile_queries

    lib = _build(tmp_path, [("A", "PEPTIDEKWELCAMEKAAGR")])
    plan = compile_queries(targets_from_library(lib), levels=[1])
    queries, channels = plan.to_tables()
    assert QueryPlan.from_tables(queries, channels, plan.targets).n_queries == plan.n_queries
    reversed_targets = plan.targets.take(list(reversed(range(plan.targets.num_rows))))
    with pytest.raises(ValueError, match="not the plan's"):
        QueryPlan.from_tables(queries, channels, reversed_targets)


# ── M4: the stale guards at the lowest entry points ──────────────────────


@pytest.fixture
def spaces(tmp_path):
    lib = _build(tmp_path, [("P1", "MPEPTIDEKAAGRLLKSTEKVALYIAR"), ("P2", "GGLLSPEPTIDEKWWR")])
    return lib, _stale(lib)


def test_m4_targets_from_quantities_refuse_and_record(spaces):
    from constellation.massspec.quant.targets import targets_from_precursor_quant

    fresh, stale = spaces
    quant = SimpleNamespace(precursor_quant=pa.table({"precursor_id": fresh.precursors["precursor_id"][:1],
                                                      "rt_observed": [5.0]}))  # fmt: skip
    with pytest.raises(StaleSearchSpaceError):
        targets_from_precursor_quant(quant, stale)
    made = targets_from_precursor_quant(quant, fresh)
    assert SEARCH_SPACE_PROVENANCE_KEY.encode() in (made.schema.metadata or {})


@pytest.mark.parametrize("entry", ["family_strings", "check_family_population", "fragments", "requests",
                                   "attach_source", "attach_predicted"])  # fmt: skip
def test_m4_entry_points_refuse_a_stale_space(spaces, entry):
    from constellation.massspec.library.fragment_abundance import LibraryFragments
    from constellation.massspec.library.library import attach_predictions
    from constellation.massspec.library.prediction.requests import build_requests

    fresh, stale = spaces
    calls = {
        "family_strings": lambda: family_strings(stale),
        "check_family_population": lambda: check_family_population(
            _stale_table(peptide_families(fresh), fresh), library=fresh
        ),
        "fragments": lambda: LibraryFragments.from_library(stale),
        "requests": lambda: build_requests(stale),
        "attach_source": lambda: attach_predictions(stale, fresh),
        "attach_predicted": lambda: attach_predictions(fresh, stale),
    }
    with pytest.raises(StaleSearchSpaceError):
        calls[entry]()


def test_m4_check_family_population_refuses_a_stale_library(spaces):
    fresh, stale = spaces
    with pytest.raises(StaleSearchSpaceError):
        check_family_population(peptide_families(fresh), library=stale)


def test_m4_a_search_space_bundle_without_its_manifest_is_refused(spaces, tmp_path):
    from constellation.massspec.quant.targets import load_targets
    from constellation.massspec.sweep.queries import compile_queries

    fresh, _stale_lib = spaces
    out = tmp_path / "bundle"
    save_library(fresh, out, format="parquet_dir")
    (out / "manifest.json").rename(tmp_path / "manifest.json.away")
    with pytest.raises(StaleSearchSpaceError):
        compile_queries(load_targets(out), levels=[1])


# ── M5: reverse-protein decoys beside declared termini are refused ──────


def test_m5_reverse_protein_decoys_beside_declared_termini_are_refused(tmp_path):
    """The PI (2026-12-29): a reversed protein has no counterpart of a
    processed terminus, and reverse-interior, which keeps each peptide's
    cleavage residues at its termini, is the preferred method. Until then
    the reversed proteins silently lost the declared termini."""
    with pytest.raises(ValueError, match="reverse-interior"):
        _build(tmp_path, [("A", "AEQDSVAYFWQEDKLLTSEGR")], decoys=(DecoySet("reverse-protein"),),
               termini=(("A", 5, None),), min_length=4)  # fmt: skip
    # reverse-interior, the default, takes them
    lib = _build(tmp_path / "ri", [("A", "AEQDSVAYFWQEDKLLTSEGR")], termini=(("A", 5, None),), min_length=4)
    assert "SVAYFWQEDK" in {r["modified_sequence"] for r in _rows(lib)}


@pytest.mark.parametrize("rules, deletions", [
    ((), False),
    ((ModRule.parse("Acetyl@Protein N-term", "variable"), ModRule.parse("Amidated@Protein C-term", "variable")),
     False),
    ((ModRule.parse("Acetyl@Protein N-term", "variable"),), True),
])  # fmt: skip
def test_reverse_protein_decoys_are_the_reversed_proteins_targets(tmp_path, rules, deletions):
    """Without declared termini, the decoys of build(P) are the targets of
    build(reverse P) under the same settings, terminal modifications and
    deletions included (less what the forward targets make)."""
    protein = "AEQDSVAYFWQEDKLLTSEGR"

    def held(lib, decoy: bool) -> set[str]:
        return {r["modified_sequence"] for r in _rows(lib) if r["is_decoy"] == decoy}

    forward = _build(tmp_path / "f", [("A", protein)], rules=rules, decoys=(DecoySet("reverse-protein"),),
                     deletions=deletions, min_length=4)  # fmt: skip
    backward = _build(tmp_path / "b", [("A", protein[::-1])], rules=rules, decoys=(), deletions=deletions,
                      min_length=4)  # fmt: skip
    assert held(forward, True) == held(backward, False) - held(forward, False)


# ── the oracle: losses, labels with nothing left, and the FASTA's order ──


def _variants(acc, seq, start, end, labels, max_variable, min_length=5):
    """Every form the build may make of one span, by an independent
    enumeration: Oxidation@M, UNIMOD:765 or 766 at a protein N-terminal M,
    UNIMOD:822 at a protein C-terminal G, at most ``max_variable`` in all,
    under the protein's label."""
    p = seq[start:end]
    label = "".join(f"<{i}>" for i in labels.get(acc, ()))
    n_opts = [None] + (["UNIMOD:765", "UNIMOD:766"] if start == 0 and p[0] == "M" else [])
    c_opts = [None] + (["UNIMOD:822"] if end == len(seq) and p[-1] == "G" else [])
    sites = [k for k, c in enumerate(p) if c == "M"]
    for n in n_opts:
        for c in c_opts:
            used = (n is not None) + (c is not None)
            if len(p) - used < min_length:  # what is left is no peptide of the space
                continue
            # a removed residue takes its modifications with it
            free = [k for k in sites if not (n and k == 0) and not (c and k == len(p) - 1)]
            for k in range(max_variable - used + 1):
                for ox in combinations(free, k):
                    body = "".join(ch + ("[UNIMOD:35]" if i in ox else "") for i, ch in enumerate(p))
                    yield label + (f"[{n}]-" if n else "") + body + (f"-[{c}]" if c else "")


def _tryptic(seq, min_length=5):
    cut = [0] + [i + 1 for i, c in enumerate(seq[:-1]) if c in "KR"] + [len(seq)]
    return [(a, b) for a, b in zip(cut, cut[1:]) if b - a >= min_length]


def _oracle_proteins(seed: int) -> list[tuple[str, str]]:
    """Five proteins of tryptic chunks, three from an initiator M, one a
    single span ending in G (both termini's losses on one peptide), chunks
    with and without sulfur (so a 34S label acts on some and on nothing in
    others), the last ending in G or K."""
    rng = random.Random(1250 + seed)

    def chunk(end: str) -> str:
        body = rng.choices("AILDETQ", k=rng.randint(4, 7))
        if rng.random() < 0.4:
            body.insert(rng.randrange(len(body) + 1), rng.choice("MC"))
        return "".join(body) + end

    single = "M" + chunk("G")
    proteins = [("0", "M" + chunk("K") + chunk("R") + chunk(rng.choice("GK")))]
    proteins.append(("1", "M" + chunk("R") + chunk(rng.choice("GK"))))
    proteins.append(("2", single))
    # the same chains elsewhere: 0 without its initiator M, unlabelled (a
    # Met-loss molecule, and a 34S peptide with no sulfur, met by a plain
    # span), and 2 without its M, labelled as 2 is (an N-terminal loss
    # beside a C-terminal one, met by the span that has only the latter)
    proteins.append(("3", proteins[0][1][1:]))
    proteins.append(("4", single[1:]))
    return proteins


@pytest.mark.parametrize("seed", range(6))
def test_the_build_is_the_molecule_oracles(tmp_path, seed):
    """One row per molecule (losses plain where the mass allows, labels
    with nothing left dropped), every span route reaching its molecule's
    row, and the same population whatever the FASTA's order."""
    proteins = _oracle_proteins(seed)
    # a protein's label with nothing of its element in some spans (34S on
    # peptides with no C or M), and 15N, under which 822 stays written
    labels = {"0": ("34S",), "1": ("15N",), "2": ("34S",) if seed % 2 else ("15N",)}
    labels["4"] = labels["2"]
    rules = (MET_LOSS, MET_ACETYL_LOSS, GLY_LOSS, OXIDATION)
    expected = set()
    for acc, seq in proteins:
        for start, end in _tryptic(seq):
            for form in _variants(acc, seq, start, end, labels, 2):
                expected.add((acc, start, end, molecule(form)))
    built = []
    orders = [proteins, proteins[::-1], proteins[2:] + proteins[:2]]
    for i, order in enumerate(orders):
        lib = _build(tmp_path / str(i), list(order), rules=rules, labels=tuple(labels.items()))
        _no_two_rows_one_molecule(lib)
        seq = {r["peptide_id"]: r["modified_sequence"] for r in _rows(lib)}
        acc = {r["protein_id"]: r["accession"] for r in lib.proteins.to_pylist()}
        got = {
            (acc[r["protein_id"]], r["start"], r["end"], molecule(seq[r["peptide_id"]]))
            for r in lib.span_peptide.to_pylist()
            if not acc[r["protein_id"]].startswith("DECOY")
        }
        unrecorded = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"].get("routes_unrecorded", 0)
        assert got <= expected, sorted(got - expected)[:5]
        assert len(expected - got) == unrecorded, sorted(expected - got)[:5]
        targets = {molecule(r["modified_sequence"]) for r in _rows(lib) if not r["is_decoy"]}
        assert targets == {m for _a, _s, _e, m in expected}
        decoys = [molecule(r["modified_sequence"]) for r in _rows(lib) if r["is_decoy"]]
        assert not targets & set(decoys) and len(decoys) == len(set(decoys))
        built.append(_population(lib))
    assert all(b == built[0] for b in built[1:])


def test_the_oracle_runs_its_permutations_with_deletions(tmp_path):
    """Deletions beside losses and labels: one row per molecule, and the
    population the same in every FASTA order."""
    proteins = [("0", "MACDLEKMMGEDTIK"), ("1", "MPEPTIDEGAAK"), ("2", "AEPTIDEGLLKMPEPTIDEG")]
    labels = (("0", ("34S",)), ("2", ("15N",)))
    built = []
    for i, order in enumerate(permutations(proteins)):
        lib = _build(tmp_path / str(i), list(order), rules=(MET_LOSS, MET_ACETYL_LOSS, GLY_LOSS, OXIDATION),
                     labels=labels, deletions=True)  # fmt: skip
        _no_two_rows_one_molecule(lib)
        built.append(_population(lib))
    assert all(b == built[0] for b in built[1:])


def test_ids_do_not_change_with_the_fasta_order(tmp_path):
    proteins = [("A", "MACDEFK"), ("B", "FACDEK"), ("C", "MAIQDEFK"), ("D", "ALQDEFK")]
    ids = []
    for i, order in enumerate((proteins, proteins[::-1])):
        lib = _build(tmp_path / str(i), order, rules=(MET_LOSS,), labels=(("A", ("34S",)),))
        ids.append(sorted(zip(lib.peptides["peptide_id"].to_pylist(), lib.peptides["modified_sequence"].to_pylist())))
    assert ids[0] == ids[1]
