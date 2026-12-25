"""Competition per spectrum (``search.ladder.compete``, ladder-evidence §3.5, §3.10)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.massspec.search.ladder import compete as C
from constellation.massspec.search.ladder.schemas import LADDER_CANDIDATE_TABLE, LADDER_PARTIAL_TABLE


def _rows(rng, n_scans=6, n_per=40, n_fam=12, ties=False):
    rows = []
    q = 0
    for s in range(n_scans):
        for _ in range(n_per):
            fam = int(rng.integers(0, n_fam))
            e = float(rng.integers(-5, 6)) if ties else float(rng.normal(0, 5))
            rows.append({
                "acquisition_id": 0, "scan": 100 + s, "rt": 10.0 + s, "query": q, "target_id": 1000 + q,
                "precursor_id": None if q % 7 == 0 else 5000 + (q * 7919) % 9973, "peptide_id": 2000 + q,
                "modified_sequence": "PEPTIDEK", "precursor_charge": 2 + q % 2, "precursor_mz": 500.0 + q % 5,
                "is_decoy": bool(rng.uniform() < 0.3), "decoy_set": None, "identity_family": fam,
                "localization_family": fam * 10 + int(rng.integers(0, 3)), "evidence": e, "n_in_range": 10,
                "n_matched": 3, "header_match": None,
            })  # fmt: skip
            q += 1
    return pa.Table.from_pylist(rows, schema=LADDER_PARTIAL_TABLE)


def _brute(t: pa.Table, k: int):
    """The global answer by brute force over every row."""
    out = {}
    for s in sorted(set(t.column("scan").to_pylist())):
        sub = [r for r in t.to_pylist() if r["scan"] == s]
        key = lambda r: (-r["evidence"], r["precursor_id"] if r["precursor_id"] is not None else C._NULL_ID,  # noqa: E731
                         r["target_id"], r["query"])  # fmt: skip
        sub.sort(key=key)
        decoys = [r for r in sub if r["is_decoy"]]
        for rank, r in enumerate(sub[:k], 1):
            other = [x for x in sub if x["identity_family"] != r["identity_family"]]
            out[(s, r["query"])] = (rank, None if not other else r["evidence"] - other[0]["evidence"],
                                    None if not other else other[0]["query"],
                                    decoys[0]["target_id"] if decoys else None, len(sub))  # fmt: skip
    return out


def _counts_of(t):
    return C._counts(t)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_merge_of_partitions_is_exact(seed, ties):
    """Rows split into random partitions, each keeping its own top K and
    two best families and best decoy: the merge equals brute force over
    every row (ranks, identity margins and competitors, best decoys)."""
    rng = np.random.default_rng(seed)
    t = _rows(rng, ties=ties)
    k = 5
    part = rng.integers(0, 6, t.num_rows)
    partials, counts = [], []
    for p in range(6):
        sub = t.filter(pa.array(part == p))
        partials.append(C._keep(sub, k))
        counts.append(_counts_of(sub))
    got = C.merge_partials(pa.concat_tables(partials), pa.concat_tables(counts), k=k)
    want = _brute(t, k)
    assert got.num_rows == len(want)
    for r in got.to_pylist():
        rank, margin, comp, decoy, n = want[(r["scan"], r["query"])]
        assert r["rank"] == rank
        assert r["identity_competitor_query"] == comp
        assert (r["identity_margin"] is None) == (margin is None)
        if margin is not None:
            assert r["identity_margin"] == pytest.approx(margin, abs=1e-12)
        assert r["best_decoy_target_id"] == decoy
        assert r["n_candidates"] == n
        assert r["localization_reason"] == "not scored"


def test_the_identity_runner_up_at_rank_21_in_another_partition():
    """The top candidate's 20 nearest rivals share its family; the best of
    another family is 21st, alone in a partition of its own."""
    rows = []
    for i in range(21):
        rows.append({"acquisition_id": 0, "scan": 7, "rt": 1.0, "query": i, "target_id": i, "precursor_id": i,
                     "peptide_id": i, "modified_sequence": "X", "precursor_charge": 2, "precursor_mz": 400.0,
                     "is_decoy": False, "decoy_set": None, "identity_family": 1 if i < 20 else 2,
                     "localization_family": 10 + i, "evidence": 30.0 - i, "n_in_range": 9, "n_matched": 5,
                     "header_match": 1})  # fmt: skip
    t = pa.Table.from_pylist(rows, schema=LADDER_PARTIAL_TABLE)
    a, b = t.slice(0, 20), t.slice(20)
    got = C.merge_partials(pa.concat_tables([C._keep(a, 20), C._keep(b, 20)]),
                           pa.concat_tables([C._counts(a), C._counts(b)]), k=20)  # fmt: skip
    top = got.filter(pc.equal(got.column("rank"), 1)).to_pylist()[0]
    assert top["identity_margin"] == pytest.approx(30.0 - 10.0)
    assert top["identity_competitor_query"] == 20
    assert top["n_candidates"] == 21
    assert got.num_rows == 20


def test_no_other_family_is_a_null_margin_with_a_reason():
    t = _rows(np.random.default_rng(4), n_scans=1, n_per=5, n_fam=1)
    got = C.merge_partials(C._keep(t, 20), C._counts(t), k=20)
    assert set(got.column("identity_reason").to_pylist()) == {"none eligible"}
    assert got.column("identity_margin").null_count == got.num_rows


def test_a_pair_in_two_partitions_is_refused():
    t = _rows(np.random.default_rng(5), n_scans=1, n_per=5)
    with pytest.raises(ValueError, match="two partitions"):
        C.merge_partials(pa.concat_tables([t, t]), C._counts(t), k=20)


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
    ps = _params_set(np.random.default_rng(3))
    return bundle, targets, families, ps, PEPTIDE


def test_competition_ranks_margins_and_localizes(run):
    from constellation.massspec.search.ladder import score_ladder

    bundle, targets, families, ps, _ = run
    comp = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=20)
    cand = comp.candidates
    assert cand.schema.equals(LADDER_CANDIDATE_TABLE, check_metadata=False)
    ev = score_ladder(bundle, targets, ps, mu_run=0.0, layout="scan_major").table("ladder_evidence")
    E = {(r["scan"], r["target_id"]): r["evidence"] for r in ev.to_pylist()}
    for r in cand.to_pylist():
        assert r["evidence"] == E[(r["scan"], r["target_id"])]
        others = [(e, t) for (s, t), e in E.items() if s == r["scan"] and t != r["target_id"]]
        fam = {1: 1, 2: 2, 3: 1}
        other_fam = [e for e, t in others if fam[t] != fam[r["target_id"]]]
        same_fam = [e for e, t in others if fam[t] == fam[r["target_id"]]]
        assert r["identity_margin"] == pytest.approx(r["evidence"] - max(other_fam))
        assert r["localization_margin"] == pytest.approx(r["evidence"] - max(same_fam)) if same_fam else \
            r["localization_reason"] == "none eligible"  # fmt: skip
        assert r["best_decoy_target_id"] == 2
    # Ranks per scan are 1..n by E.
    for s in set(cand.column("scan").to_pylist()):
        sub = sorted((r for r in cand.to_pylist() if r["scan"] == s), key=lambda r: r["rank"])
        assert [r["rank"] for r in sub] == list(range(1, len(sub) + 1))
        assert all(a["evidence"] >= b["evidence"] for a, b in zip(sub, sub[1:], strict=False))
    # Leader ions: rank 1's only.
    lead = {(r["target_id"], r["scan"]) for r in cand.to_pylist() if r["rank"] == 1}
    got = set(zip(comp.leader_ions.column("target_id").to_pylist(), comp.leader_ions.column("scan").to_pylist(),
                  strict=True))  # fmt: skip
    assert got == lead


@pytest.mark.parametrize(("layout", "workers"), [("scan_major", 2), ("precursor_major", 1)])
def test_every_layout_gives_the_same_candidates(run, layout, workers, tmp_path):
    bundle, targets, families, ps, _ = run
    a = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout="scan_major", k=2).candidates
    b = C.compete_ladder(bundle, targets, families, ps, mu_run=0.0, layout=layout, workers=workers, k=2,
                         work_dir=tmp_path).candidates  # fmt: skip
    key = [("scan", "ascending"), ("rank", "ascending")]
    assert a.sort_by(key).equals(b.sort_by(key))


def test_a_target_without_a_family_is_refused(run):
    bundle, targets, families, ps, _ = run
    with pytest.raises(ValueError, match="no family"):
        C.compete_ladder(bundle, targets, families.slice(0, 2), ps, mu_run=0.0, layout="scan_major")
