"""Competition per spectrum (``search.ladder.compete``, ladder-evidence §3.5, §3.10)."""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from constellation.core.chem.elements import PROTON_MASS
from constellation.massspec.search.ladder import compete as C
from constellation.massspec.library.families import family_population, stamp_families
from constellation.massspec.search.ladder.parameters import ParameterSet
from constellation.massspec.search.ladder.schemas import LADDER_CANDIDATE_TABLE, LADDER_PARTIAL_TABLE

# Hand-built family tables are stamped with a made-up population, as
# ``peptide_families`` stamps what it makes (§2, H6 and H8): an edited, sliced
# or concatenated table must be stamped again.
_POPULATION = "hand-built"

_INT64_MAX = 2**63 - 1


def _row(**kw) -> dict:
    base = {"acquisition_id": 0, "scan": 7, "rt": 1.0, "query": 0, "target_id": 0, "precursor_id": None,
            "peptide_id": 0, "modified_sequence": "PEPTIDEK", "precursor_charge": 2, "precursor_mz": 400.0,
            "is_decoy": False, "decoy_set": None, "pass": 1, "role": "search", "fold": -1, "parameters": "p",
            "feature_version": 3, "identity_family": 1,
            "localization_family": 10, "evidence": 0.0, "n_in_range": 9, "n_matched": 5, "header_match": 1}  # fmt: skip
    base.update(kw)
    return base


def _tab(rows) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=LADDER_PARTIAL_TABLE)


def _rows(rng, n_scans=6, n_per=40, n_fam=12, ties=False):
    rows = []
    q = 0
    for s in range(n_scans):
        for _ in range(n_per):
            fam = int(rng.integers(0, n_fam))
            e = float(rng.integers(-5, 6)) if ties else float(rng.normal(0, 5))
            rows.append(_row(scan=100 + s, rt=10.0 + s, query=q, target_id=1000 + q,
                             precursor_id=None if q % 7 == 0 else 5000 + (q * 7919) % 9973, peptide_id=2000 + q,
                             precursor_charge=2 + q % 2, precursor_mz=500.0 + q % 5,
                             is_decoy=bool(rng.uniform() < 0.3), identity_family=fam,
                             localization_family=fam * 10 + int(rng.integers(0, 3)), evidence=e))  # fmt: skip
            q += 1
    return _tab(rows)


def _order(r):
    """The rank order written out independently of the module: E
    descending; a precursor id before none, ascending; target; query."""
    return (-r["evidence"], r["precursor_id"] is None, r["precursor_id"] or 0, r["target_id"], r["query"])


def _brute(t: pa.Table, k: int):
    """The global answer by brute force over every row."""
    out = {}
    rows = t.to_pylist()
    for s in sorted({r["scan"] for r in rows}):
        sub = sorted((r for r in rows if r["scan"] == s), key=_order)
        decoys = [r for r in sub if r["is_decoy"]]
        for rank, r in enumerate(sub[:k], 1):
            other = [x for x in sub if x["identity_family"] != r["identity_family"]]
            loc = [x for x in sub if x["identity_family"] == r["identity_family"]
                   and x["localization_family"] != r["localization_family"]]  # fmt: skip
            out[(s, r["query"])] = {
                "rank": rank, "n_candidates": len(sub), "n_decoys": len(decoys),
                "identity_margin": None if not other else r["evidence"] - other[0]["evidence"],
                "identity_competitor_query": None if not other else other[0]["query"],
                "best_decoy_target_id": decoys[0]["target_id"] if decoys else None,
                "localization_margin": None if not loc else r["evidence"] - loc[0]["evidence"],
                "localization_competitor_query": None if not loc else loc[0]["query"],
            }  # fmt: skip
    return out


def _merge(parts, k):
    """Each part kept as a partition keeps it, merged."""
    return C.merge_partials(pa.concat_tables([C._keep(p, k) for p in parts]),
                            pa.concat_tables([C._counts(p) for p in parts]),
                            pa.concat_tables([C._scored_queries(p) for p in parts]), k=k)  # fmt: skip


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_merge_of_partitions_is_exact(seed, ties):
    """Rows split into random partitions (a query wholly in one), each
    keeping its own top K, two best families and best decoy: the merge
    equals brute force over every row; and pass 2's keep of the same rows,
    split again, gives brute force's localization margins."""
    rng = np.random.default_rng(seed)
    t = _rows(rng, ties=ties)
    k = 5
    part = rng.integers(0, 6, t.num_rows)
    parts = [t.filter(pa.array(part == p)) for p in range(6)]
    got = _merge(parts, k)
    part2 = rng.integers(0, 4, t.num_rows)
    second = pa.concat_tables([C._keep_localization(t.filter(pa.array(part2 == p))) for p in range(4)])
    got = C.localize(got, second)
    want = _brute(t, k)
    assert got.num_rows == len(want)
    for r in got.to_pylist():
        w = want[(r["scan"], r["query"])]
        for name, value in w.items():
            if name.endswith("margin") and value is not None:
                assert r[name] == pytest.approx(value, abs=1e-12)
            else:
                assert r[name] == value, name


def test_the_identity_runner_up_behind_k_rows_of_its_own_partition():
    """The top candidate is alone in one partition; the other holds 20 rows
    of its family above the best of another family: a partition keeping only
    its top K would lose the runner-up."""
    a = [_row(query=0, target_id=0, evidence=40.0)]
    b = [_row(query=1 + i, target_id=1 + i, evidence=30.0 - i) for i in range(20)]
    b.append(_row(query=21, target_id=21, identity_family=2, localization_family=20, evidence=5.0))
    got = _merge([_tab(a), _tab(b)], 20)
    top = got.filter(pc.equal(got.column("rank"), 1)).to_pylist()[0]
    assert top["identity_margin"] == pytest.approx(35.0)
    assert top["identity_competitor_query"] == 21
    assert top["n_candidates"] == 22
    assert got.num_rows == 20


def test_no_other_family_is_a_null_margin_with_a_reason():
    t = _rows(np.random.default_rng(4), n_scans=1, n_per=5, n_fam=1)
    got = _merge([t], 20)
    assert set(got.column("identity_reason").to_pylist()) == {"none eligible"}
    assert got.column("identity_margin").null_count == got.num_rows


def test_a_pair_in_two_partitions_is_refused():
    t = _rows(np.random.default_rng(5), n_scans=1, n_per=5)
    with pytest.raises(ValueError, match="two partitions"):
        C.merge_partials(pa.concat_tables([t, t]), C._counts(t), C._scored_queries(t), k=20)


def test_a_query_both_partitions_discarded_is_still_refused():
    """M3: query 3 is in both partitions and kept by neither: only the
    scored queries can show it, and the counts would count it twice."""
    a = _tab([_row(query=1, target_id=1, evidence=3.0), _row(query=3, target_id=3, evidence=1.0)])
    b = _tab([_row(query=2, target_id=2, evidence=2.0), _row(query=3, target_id=3, evidence=1.0)])
    with pytest.raises(ValueError, match="two partitions"):
        _merge([a, b], 1)


def test_counts_of_another_acquisition_or_scan_are_refused():
    """M4: counts are joined by (acquisition, scan) and checked against the
    partials."""
    t = _tab([_row(query=1, target_id=1, evidence=3.0), _row(query=2, target_id=2, evidence=2.0)])
    q = C._scored_queries(t)
    other = C._counts(_tab([_row(acquisition_id=10, query=1, target_id=1, evidence=3.0)]))
    with pytest.raises(ValueError, match="acquisition"):
        C.merge_partials(t, other, q, k=1)
    extra = pa.concat_tables([C._counts(t), C._counts(_tab([_row(scan=99, query=5, target_id=5)]))])
    with pytest.raises(ValueError, match="no partial rows"):
        C.merge_partials(t, extra, q, k=1)
    short = C._counts(t.slice(0, 1))
    with pytest.raises(ValueError, match="below"):
        C.merge_partials(t, short, q, k=1)


def test_a_null_precursor_id_ranks_after_the_largest_one():
    """L1: a null precursor id breaks a tie after every value, the largest
    int64 among them (a sentinel collided with it)."""
    t = _tab([_row(query=1, target_id=1, evidence=3.0, precursor_id=None),
              _row(query=2, target_id=2, evidence=3.0, precursor_id=_INT64_MAX, identity_family=2)])  # fmt: skip
    got = _merge([t], 1)
    assert got.column("query").to_pylist() == [2]


def test_non_finite_evidence_is_refused():
    """M8: a NaN E is no ranked candidate and no competitor."""
    t = _tab([_row(query=1, target_id=1, evidence=3.0),
              _row(query=2, target_id=2, evidence=float("nan"), identity_family=2)])  # fmt: skip
    with pytest.raises(ValueError, match="not finite"):
        _merge([t], 1)
    good = _merge([t.slice(0, 1)], 1)
    with pytest.raises(ValueError, match="not finite"):
        C.localize(good, t)


def test_empty_inputs_are_refused_with_a_reason():
    """L2: empty families, counts or pass 2 are errors that say what is
    missing, never an index error or a silent ``none eligible``."""
    t = _tab([_row(query=1, target_id=1, peptide_id=21, evidence=3.0)])
    fam = pa.table({"peptide_id": pa.array([], pa.int64()), "identity_family": pa.array([], pa.int64()),
                    "localization_family": pa.array([], pa.int64())})  # fmt: skip
    with pytest.raises(ValueError, match="no family"):
        C.FamilyIndex.of(t, fam)
    with pytest.raises(ValueError, match="no count"):
        C.merge_partials(t, C._counts(t).slice(0, 0), C._scored_queries(t), k=1)
    cands = _merge([t], 1)
    with pytest.raises(ValueError, match="did not score"):
        C.localize(cands, t.slice(0, 0))
    with pytest.raises(ValueError, match="did not score"):
        C.localize(cands, _tab([_row(scan=8, query=1, target_id=1, evidence=3.0)]))


def test_malformed_families_are_refused():
    """M7: a null family, an identity family of targets and decoys, and a
    localization family in two identities are refused."""
    t = pa.table({"target_id": pa.array([1, 2, 3], pa.int64()), "peptide_id": pa.array([21, 22, 23], pa.int64()),
                  "is_decoy": [False, True, False]})  # fmt: skip

    def fam(ident, loc):
        return pa.table({"peptide_id": pa.array([21, 22, 23], pa.int64()),
                         "identity_family": pa.array(ident, pa.int64()),
                         "localization_family": pa.array(loc, pa.int64())})  # fmt: skip

    C.FamilyIndex.of(t, fam([1, 2, 1], [11, 22, 12]))
    with pytest.raises(ValueError, match="null identity_family"):
        C.FamilyIndex.of(t, fam([None, 2, 1], [11, 22, 12]))
    with pytest.raises(ValueError, match="null localization_family"):
        C.FamilyIndex.of(t, fam([1, 2, 1], [None, 22, 12]))
    with pytest.raises(ValueError, match="targets and decoys"):
        C.FamilyIndex.of(t, fam([1, 1, 1], [11, 22, 12]))
    with pytest.raises(ValueError, match="two identity families"):
        C.FamilyIndex.of(t, fam([1, 2, 3], [11, 22, 11]))


def test_neutral_masses_use_the_package_proton():
    """L4: one proton mass, ``core.chem``'s."""
    got = C._neutral(np.array([500.0, 500.0]), np.array([2, 0]))
    assert got[0] == (500.0 - PROTON_MASS) * 2
    assert np.isnan(got[1])


def test_partials_and_candidates_carry_pass_and_role():
    """M9: a candidate says which pass of a search made it and for what; and
    (C18) the regime it was scored in."""
    for schema in (LADDER_PARTIAL_TABLE, LADDER_CANDIDATE_TABLE):
        assert {"pass", "role", "fold", "parameters", "feature_version"} <= set(schema.names)
        assert schema.metadata[b"schema_version"] == b"3"
    got = _merge([_tab([_row(query=1, target_id=1, evidence=3.0, **{"pass": 2, "role": "calibrant"})])], 1)
    assert got.select(["pass", "role"]).to_pylist() == [{"pass": 2, "role": "calibrant"}]


# ── with a sweep ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from test_massspec_search_ladder import PEPTIDE, _bundle, _params_set, _run, _targets

    rng = np.random.default_rng(11)
    scans, pmz = _run(rng)
    root = tmp_path_factory.mktemp("compete")
    bundle = _bundle(root, scans)
    from constellation.massspec.precursor_major import build_precursor_major

    build_precursor_major(bundle)
    base = _targets(pmz)
    # A third target: PEPTIDE's positional variant (same mass), in PEPTIDE's
    # identity family with another localization; the decoy is a family of
    # its own.
    iso = base.slice(0, 1).to_pylist()[0]
    iso.update(target_id=3, modified_sequence="LVNETLEFAK", precursor_id=13, peptide_id=23)
    targets = pa.concat_tables([base, pa.Table.from_pylist([iso], schema=base.schema)])
    families = pa.table({"peptide_id": pa.array([21, 22, 23], pa.int64()),
                         "is_deletion": [False, False, False],
                         "identity_family": pa.array([1, 2, 1], pa.int64()),
                         "localization_family": pa.array([11, 22, 12], pa.int64())})  # fmt: skip
    families = stamp_families(families, _POPULATION)
    ps = _params_set(np.random.default_rng(3))
    return bundle, targets, families, ps, PEPTIDE


def _evidence(bundle, targets, ps, **kw):
    from constellation.massspec.search.ladder import score_ladder

    return score_ladder(bundle, targets, ps, layout="scan_major", **kw).table("ladder_evidence")


def _check_queries(cand: pa.Table, ions: pa.Table, ev: pa.Table) -> None:
    """Every query the competition names is the query of the target beside
    it, as the scoring sweep of every target numbers them (H1)."""
    q_of = dict(zip(ev.column("target_id").to_pylist(), ev.column("query").to_pylist(), strict=True))
    for r in cand.to_pylist():
        assert r["query"] == q_of[r["target_id"]]
        for f in ("identity", "localization"):
            if r[f"{f}_competitor_target_id"] is not None:
                assert r[f"{f}_competitor_query"] == q_of[r[f"{f}_competitor_target_id"]], f
    for tid, q in zip(ions.column("target_id").to_pylist(), ions.column("query").to_pylist(), strict=True):
        assert q == q_of[tid]


def test_competition_ranks_margins_and_localizes(run):
    bundle, targets, families, ps, _ = run
    comp = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=20)
    cand = comp.candidates
    assert cand.schema.equals(LADDER_CANDIDATE_TABLE, check_metadata=False)
    ev = _evidence(bundle, targets, ps, mu_run=0.0)
    E = {(r["scan"], r["target_id"]): r["evidence"] for r in ev.to_pylist()}
    for r in cand.to_pylist():
        assert r["evidence"] == E[(r["scan"], r["target_id"])]
        others = [(e, t) for (s, t), e in E.items() if s == r["scan"] and t != r["target_id"]]
        fam = {1: 1, 2: 2, 3: 1}
        other_fam = [e for e, t in others if fam[t] != fam[r["target_id"]]]
        same_fam = [e for e, t in others if fam[t] == fam[r["target_id"]]]
        assert r["identity_margin"] == pytest.approx(r["evidence"] - max(other_fam))
        if same_fam:
            assert r["localization_margin"] == pytest.approx(r["evidence"] - max(same_fam))
        else:
            assert r["localization_reason"] == "none eligible"
        assert r["best_decoy_target_id"] == 2
        assert (r["pass"], r["role"]) == (1, "search")
    for s in set(cand.column("scan").to_pylist()):
        sub = sorted((r for r in cand.to_pylist() if r["scan"] == s), key=lambda r: r["rank"])
        assert [r["rank"] for r in sub] == list(range(1, len(sub) + 1))
        assert all(a["evidence"] >= b["evidence"] for a, b in zip(sub, sub[1:], strict=False))
    lead = {(r["target_id"], r["scan"]) for r in cand.to_pylist() if r["rank"] == 1}
    got = set(zip(comp.leader_ions.column("target_id").to_pylist(), comp.leader_ions.column("scan").to_pylist(),
                  strict=True))  # fmt: skip
    assert got == lead
    _check_queries(cand, comp.leader_ions, ev)


def test_pass_two_keeps_pass_one_query_numbers(run):
    """H1: at k = 1 pass 2 sweeps PEPTIDE's family alone (targets 1 and 3);
    the competitor's query is still the one pass 1 gave target 3."""
    bundle, targets, families, ps, _ = run
    comp = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=1)
    cand = comp.candidates
    assert 3 in cand.column("localization_competitor_target_id").to_pylist()
    _check_queries(cand, comp.leader_ions, _evidence(bundle, targets, ps, mu_run=0.0))


def _small_units(monkeypatch, **kw):
    from constellation.massspec.search.ladder import scorer as S

    orig = S.ladder_sweep_settings
    monkeypatch.setattr(S, "ladder_sweep_settings", lambda **a: dataclasses.replace(orig(**a), **kw))


@pytest.mark.parametrize(("layout", "workers", "units"), [
    ("scan_major", 2, {}), ("precursor_major", 1, {}),
    ("precursor_major", 2, {"unit_cells": 1, "reduce_rows": 10}),
    ("scan_major", 1, {"memory_rows": 1, "reduce_rows": 10}),
])  # fmt: skip
def test_every_layout_gives_the_same_candidates_and_ions(run, layout, workers, units, tmp_path, monkeypatch):
    """Candidates and leader ions alike, row for row in their canonical
    order (L3), across layouts, workers, small partitions and a spill."""
    bundle, targets, families, ps, _ = run
    a = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=2)
    _small_units(monkeypatch, **units)
    b = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout=layout, workers=workers, k=2,
                         work_dir=tmp_path, spill_dir=tmp_path)  # fmt: skip
    assert a.candidates.equals(b.candidates)
    assert a.leader_ions.equals(b.leader_ions)


def test_leader_ions_are_in_canonical_order_across_layouts(run, tmp_path, monkeypatch):
    """L3: two leaders at two scans, partitions of one query: the leader
    ions come by scan, query and channel in every layout."""
    bundle, targets, families, ps, _ = run
    rows = targets.to_pylist()
    tt = pa.Table.from_pylist([rows[0], dict(rows[1], precursor_mz=582.2, precursor_id=1)], schema=targets.schema)
    _small_units(monkeypatch, unit_cells=1, reduce_rows=10)
    got = [C.compete_ladder(bundle, tt, families, ps, layout=lay, mu_run=0.0, k=1, work_dir=tmp_path).leader_ions
           for lay in ("scan_major", "precursor_major")]  # fmt: skip
    assert got[0].num_rows and got[0].equals(got[1])
    key = list(zip(*(got[0].column(c).to_pylist() for c in ("scan", "query", "channel")), strict=True))
    assert key == sorted(key)


def test_a_target_without_a_family_is_refused(run):
    bundle, targets, families, ps, _ = run
    with pytest.raises(ValueError, match="no family"):
        C.compete_ladder(bundle, targets, stamp_families(families.slice(0, 2), _POPULATION), ps, mu_run=0.0, layout="scan_major")


def test_a_decoy_in_a_target_family_is_refused(run):
    """M7 through the driver: all three in one identity family."""
    bundle, targets, families, ps, _ = run
    ff = stamp_families(families.set_column(2, "identity_family", pa.array([1, 1, 1], pa.int64())), _POPULATION)
    with pytest.raises(ValueError, match="targets and decoys"):
        C.compete_ladder(bundle, targets, ff, ps, mu_run=0.0, layout="scan_major")


def test_a_computed_precursor_mz_reaches_both_passes(run):
    """M1: a target whose m/z is null, or a table without the column: the
    compiled m/z, and every mass relation, in both passes."""
    bundle, targets, families, ps, _ = run
    want = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=20).candidates
    mz = targets.column("precursor_mz").to_pylist()
    nulled = targets.set_column(targets.schema.get_field_index("precursor_mz"), "precursor_mz",
                                pa.array([None, *mz[1:]], pa.float64()))  # fmt: skip
    for t in (nulled, targets.drop(["precursor_mz"])):
        got = C.compete_ladder(bundle, t, families, ps, mu_run=0.0, layout="scan_major", k=20).candidates
        assert np.isfinite(got.column("precursor_mz").to_numpy()).all()
        for name in ("precursor_mz", "identity_competitor_delta_mass", "localization_competitor_delta_mass"):
            a, b = got.column(name).to_pylist(), want.column(name).to_pylist()
            assert [x is None for x in a] == [x is None for x in b], name
            assert np.allclose([x for x in a if x is not None], [x for x in b if x is not None], atol=1e-6), name
        assert got.column("localization_competitor_delta_mass").drop_null().to_pylist()


def test_competition_provenance_names_the_families(run, tmp_path):
    """M2: other families, another key; the candidates and leader ions are
    stamped, and written with their stamps."""
    bundle, targets, families, ps, _ = run
    x = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=1)
    ff = stamp_families(families.set_column(2, "identity_family", pa.array([1, 2, 3], pa.int64())), _POPULATION)
    y = C.compete_ladder(bundle, targets, ff, ps, mu_run=0.0, layout="scan_major", k=1)
    key = b"x.massspec.ladder.competition.key"
    for t in (x.candidates, x.leader_ions):
        assert key in t.schema.metadata and b"x.massspec.ladder" in t.schema.metadata
    assert x.candidates.schema.metadata[key] != y.candidates.schema.metadata[key]
    assert x.first.metadata["ladder_partials"] != y.first.metadata["ladder_partials"]
    out = x.write(tmp_path / "out")
    for name in ("candidates", "leader_ions"):
        meta = pq.read_schema(out / f"{name}.parquet").metadata
        assert meta[key] == x.candidates.schema.metadata[key]


def test_parity_parameters_compete(run):
    """M6: the parity configuration competes with the prototype's offset
    function, forwarded to both passes."""
    from test_massspec_search_ladder import _params_set

    from constellation.massspec.search.ladder import ParityOffset

    bundle, targets, families, _, _ = run
    parity = _params_set(np.random.default_rng(3), objective="parity")
    po = ParityOffset((590.0, 610.0), (0.0, 0.0))
    comp = C.compete_ladder(bundle, targets, families, parity, parity_offset=po, layout="scan_major", k=20)
    ev = _evidence(bundle, targets, parity, parity_offset=po)
    E = {(r["scan"], r["target_id"]): r["evidence"] for r in ev.to_pylist()}
    assert comp.candidates.num_rows
    for r in comp.candidates.to_pylist():
        assert r["evidence"] == E[(r["scan"], r["target_id"])]


def test_pass_two_is_bounded_by_what_it_is_asked(run, tmp_path):
    """H2: 200 members of one identity family at k = 1, on disk. Pass 2
    writes the leader's ion rows alone and at most two localization rows
    per (scan, family) per partition, and neither pass's whole-table cache
    is filled."""
    bundle, targets, _, ps, _ = run
    row = targets.to_pylist()[0]
    tt = pa.Table.from_pylist([dict(row, target_id=1000 + j, precursor_id=2000 + j, peptide_id=3000 + j)
                               for j in range(200)], schema=targets.schema)  # fmt: skip
    ff = pa.table({"peptide_id": pa.array(range(3000, 3200), pa.int64()),
                   "identity_family": pa.array([1] * 200, pa.int64()),
                   "localization_family": pa.array(range(200), pa.int64())})  # fmt: skip
    ff = stamp_families(ff, _POPULATION)
    comp = C.compete_ladder(bundle, tt, ff, ps, mu_run=0.0, layout="scan_major", k=1, work_dir=tmp_path)
    assert not comp.first.tables and not comp.second.tables
    n_ion_rows = sum(pq.ParquetFile(f).metadata.num_rows for name, schema in comp.second.schemas.items()
                     if schema.metadata[b"schema_name"] == b"LadderIonTable" for f in comp.second.parts[name])  # fmt: skip
    assert n_ion_rows == comp.leader_ions.num_rows > 0
    lead = comp.candidates.filter(pc.equal(comp.candidates.column("rank"), 1))
    assert set(zip(comp.leader_ions.column("scan").to_pylist(), comp.leader_ions.column("target_id").to_pylist(),
                   strict=True)) == set(zip(lead.column("scan").to_pylist(), lead.column("target_id").to_pylist(),
                                            strict=True))  # fmt: skip
    for f in comp.second.parts["ladder_localization"]:
        t = pq.read_table(f)
        if t.num_rows:
            g = t.group_by(["scan", "identity_family"]).aggregate([("evidence", "count")])
            assert pc.max(g.column("evidence_count")).as_py() <= 2
    # The localization margins are those of every member's E.
    ev = _evidence(bundle, tt, ps, mu_run=0.0)
    for r in comp.candidates.to_pylist():
        others = [x["evidence"] for x in ev.to_pylist() if x["scan"] == r["scan"] and x["target_id"] != r["target_id"]]
        assert r["localization_margin"] == pytest.approx(r["evidence"] - max(others))


@pytest.fixture(scope="module")
def library_run(tmp_path_factory):
    """Codex's library-backed case: §2's families of a six-protein search
    space (decoys, Met-ox, deletions, charges 2 and 3), three planted
    spectra (PEPTIDEK, the deletion PPTIDEK, AMSAMEGLR oxidized at its
    first Met)."""
    import test_massspec_search_ladder as T
    import test_search_space_deletions as D

    from constellation.massspec.quant.targets import targets_from_library

    root = tmp_path_factory.mktemp("compete_lib")
    lib = D.build_search_space([D._pool(root)], D._settings())
    targets = targets_from_library(lib)
    families = D.peptide_families(lib)
    rng = np.random.default_rng(80)
    scans = []
    for j, seq in enumerate(["PEPTIDEK", "PPTIDEK", "AM[UNIMOD:35]SAMEGLR"]):
        pmz = T._pmz(seq, 2)
        mz = T._ladder(seq)[-1]
        rt = 600.0 + j
        s = T._ms2(2 * j + 2, rt + 0.5, mz, np.full(len(mz), 1e5), pmz)
        s.update(isolation_lower=150.0, isolation_upper=700.0)
        scans.extend([T._ms1(2 * j + 1, rt, pmz, rng), s])
    bundle = T._bundle(root, T.with_scan_stats(scans))
    return bundle, targets, families, T._params_set(rng)


@pytest.mark.parametrize("k", [1, 4])
def test_real_families_compete_and_localize(library_run, k):
    """H1 on §2's own families: every competitor query is its target's, pass
    2's E is the scoring sweep's, and the planted spectra win."""
    bundle, targets, families, ps = library_run
    comp = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=k)
    cand = comp.candidates
    ev = _evidence(bundle, targets, ps, mu_run=0.0)
    _check_queries(cand, comp.leader_ions, ev)
    E = {(r["scan"], r["target_id"]): r["evidence"] for r in ev.to_pylist()}
    seq = dict(zip(targets.column("target_id").to_pylist(), targets.column("modified_sequence").to_pylist(),
                   strict=True))  # fmt: skip
    for r in cand.to_pylist():
        assert r["evidence"] == E[(r["scan"], r["target_id"])]
        if r["localization_competitor_target_id"] is not None:
            assert r["localization_competitor_evidence"] == E[(r["scan"], r["localization_competitor_target_id"])]
    win = {r["scan"]: seq[r["target_id"]] for r in cand.to_pylist() if r["rank"] == 1}
    assert win[4] == "PPTIDEK" and win[6] == "AM[UNIMOD:35]SAMEGLR"
    assert win[2] in ("PEPTIDEK", "PEPTLDEK")
    loc = {r["scan"]: r for r in cand.to_pylist() if r["rank"] == 1}
    assert loc[6]["localization_margin"] is not None and loc[6]["localization_margin"] > 0



def _stamped_population(table: pa.Table) -> str:
    import json

    return json.loads(table.schema.metadata[b"x.massspec.ladder.competition"])["competition"]["family_population"]


def test_families_must_record_the_population_they_were_computed_over(run):
    """Families are closed over a whole population (§2, H6 of Codex's second
    review): a table that records none is refused, and the population goes
    into the competition's stamp and key."""
    bundle, targets, families, ps, _ = run
    with pytest.raises(ValueError, match="population fingerprint"):
        C.compete_ladder(bundle, targets, families.replace_schema_metadata(None), ps, mu_run=0.0,
                         layout="scan_major", k=1)  # fmt: skip
    key = b"x.massspec.ladder.competition.key"
    x = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=1)
    other = stamp_families(families, "another")
    y = C.compete_ladder(bundle, targets, other, ps, mu_run=0.0, layout="scan_major", k=1)
    assert _stamped_population(x.candidates) == _stamped_population(x.leader_ions) == family_population(families)
    assert _stamped_population(y.candidates) == family_population(other) != family_population(families)
    assert x.candidates.schema.metadata[key] != y.candidates.schema.metadata[key]


def test_real_families_carry_their_population_into_the_stamp(library_run):
    bundle, targets, families, ps = library_run
    comp = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=1)
    assert _stamped_population(comp.candidates) == family_population(families) is not None


def test_competition_reducers_refuse_parameters_changed_under_their_key(run):
    """Both passes' reducers score with their own copy of the parameters and
    refuse a change made through them (Codex's second re-review of PR A, B,
    applied to competition)."""
    bundle, targets, families, ps, _ = run
    index = C.FamilyIndex.of(targets, families)
    from constellation.massspec.search.ladder.evidence import LadderContext

    ctx = LadderContext(parameters=ps, configuration=ps.objective, mu_run=0.0)
    for red in (C.LadderCompetitor(context=ctx, families=index, totals=None, acquisition_id=0, k=1),
                C.LadderLocalizer(context=ctx, families=index, totals=None, acquisition_id=0,
                                  group_scan=np.zeros(0, np.int64), group_family=np.zeros(0, np.int64),
                                  leader_scan=np.zeros(0, np.int64), leader_target=np.zeros(0, np.int64))):  # fmt: skip
        assert red.context.parameters is not ps
        held = red.context.parameters
        mode = next(iter(held.params))
        p = held.params[mode]
        changed = dataclasses.replace(p, a=np.full_like(p.a, 5.0))
        # The write itself is refused since D40 (read-only mappings).
        with pytest.raises(TypeError):
            held.params[mode] = changed
        # A mapping swapped behind the API is refused before any batch.
        object.__setattr__(held, "params", {**held.params, mode: changed})
        with pytest.raises(ValueError, match="read-only"):
            red.reduce(None)
        object.__setattr__(held, "params", MappingProxyType({**held.params}))
        # A set replaced on the reducer's context is not the one keyed.
        other = ParameterSet({mode: changed}, meta={"case": "replaced"})
        object.__setattr__(red, "context", dataclasses.replace(red.context, parameters=other))
        with pytest.raises(ValueError, match="changed after it took their key"):
            red.reduce(None)


def test_a_cut_or_edited_family_table_is_refused(run):
    """Families are taken whole, as computed (§2's third review, H8): a slice
    or an edit keeps the stamp of the table it came from, and is refused."""
    bundle, targets, families, ps, _ = run
    for cut in (families.slice(0, 2), families.set_column(2, "identity_family", pa.array([1, 2, 3], pa.int64()))):
        with pytest.raises(ValueError):
            C.compete_ladder(bundle, targets, cut, ps, mu_run=0.0, layout="scan_major", k=1)


def test_competition_reads_the_run_when_its_parameters_look_it_up(run):
    """Since §1.5's Claude review a sweep reads the run's identity only for
    a reducer that joins by run; the ladder's look a fitted offset or a
    known run's fold up by it (D47). Both competition reducers say so as
    the scorer does: without it, competition with fitted offsets was
    refused for want of the run (merge of PR B into PR C, C18)."""
    import json

    from constellation.massspec.search.ladder.evidence import LadderContext
    from constellation.massspec.sweep.engine import joins_by_run, run_identity

    bundle, targets, families, ps, _ = run
    index = C.FamilyIndex.of(targets, families)
    fitted = ParameterSet(dict(ps.params), run_offsets={run_identity(bundle): {"FTMS": 2.0}})
    empty = np.zeros(0, np.int64)

    def reducers(params, **kw):
        ctx = LadderContext(parameters=params, configuration=params.objective, **kw)
        return (C.LadderCompetitor(context=ctx, families=index, acquisition_id=0, k=1),
                C.LadderLocalizer(context=ctx, families=index, acquisition_id=0, group_scan=empty,
                                  group_family=empty, leader_scan=empty, leader_target=empty))  # fmt: skip

    assert not any(map(joins_by_run, reducers(ps)))
    assert all(map(joins_by_run, reducers(fitted)))
    assert not any(map(joins_by_run, reducers(fitted, mu_run=0.0, mu_source="given")))
    comp = C.compete_ladder(bundle, targets, families, fitted, layout="scan_major", k=1)
    record = json.loads(comp.candidates.schema.metadata[b"x.massspec.ladder"])
    assert record["offset"] == {"mu_run": 2.0, "mu_source": "fitted"}
    assert record["run"] == run_identity(bundle)
    # The leaders' ion rows name their regime (D42): the parameters' key,
    # the fold and the feature version.
    ions = comp.leader_ions
    assert ions.num_rows > 0
    assert set(ions.column("parameters").to_pylist()) == {fitted.key()}
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    assert set(ions.column("feature_version").to_pylist()) == {FEATURE_SET["version"]}
    # E's status reaches competition's outputs too (D45).
    for table in (comp.candidates, comp.leader_ions):
        assert json.loads(table.schema.metadata[b"x.massspec.feature_set"])["calibrated"] is False


def test_candidates_of_two_regimes_are_not_ranked_together():
    """D42 applied to competition (C18): pass 1's partials carried no regime,
    so two sweeps of one acquisition, one held out of fold 0 and one pooled
    (or under two parameter sets, or two feature versions), merged into one
    ranking. Each is refused, in the merge and between the passes."""
    one = _row(query=1, target_id=1, evidence=3.0)
    for other in ({"fold": 0}, {"parameters": "q"}, {"feature_version": 2}):
        two = _row(query=2, target_id=2, evidence=2.0, identity_family=2, **other)
        with pytest.raises(ValueError, match="regimes"):
            _merge([_tab([one, two])], 2)
        cand = _merge([_tab([one])], 1)
        second = _tab([_row(query=1, target_id=1, evidence=3.0, role="localization", **other)])
        with pytest.raises(ValueError, match="another regime"):
            C.localize(cand, second)
    # One regime merges and localizes as before.
    cand = _merge([_tab([one])], 1)
    assert C.localize(cand, _tab([_row(query=1, target_id=1, evidence=3.0, role="localization")])).num_rows == 1
