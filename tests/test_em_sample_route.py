"""The sample route (PI, 2026-11-28; docs/plans/em-split-evidence.md, P5).

A lone site the frequency route does not take — a homopolymer run, or a
substitution below its bar — splits when its minor allele's share differs
between samples beyond one shared error rate. The cases are em_261125's: Atp11b
14014/14015 (a 2-base deletion in a run, KO 67% vs KI 6% / WT 11%) must split;
Tcp1 1605568 (11% in every mouse) and Spa17 1411763 (graded, V 0.22) must not.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

edlib = pytest.importorskip("edlib")

sys.path.insert(0, str(Path(__file__).parent))
from _em_fixtures import mutate, random_orf, random_utr, write_demux  # noqa: E402

from constellation.sequencing.transcriptome.cluster.denovo.consensus import (  # noqa: E402
    MemberSpec,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.covariance import (  # noqa: E402
    sample_heterogeneity,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (  # noqa: E402
    refine_template,
    refine_template_with_internals,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (  # noqa: E402
    MStepParams,
    mstep_params_from_record,
)

#: Atp11b 14014/14015 per mouse: minority (the D2 allele) and total reads.
#: Mice 1-4 KI, 5-8 KO, 9-12 WT.
ATP11B_MINOR = np.array([1, 0, 0, 1, 4, 1, 7, 4, 0, 1, 1, 0])
ATP11B_TOTAL = np.array([15, 8, 5, 7, 4, 2, 7, 11, 3, 6, 9, 0])


def _flank(rng, n):
    return "".join(rng.choice(list("ACGT"), n)).replace("ATG", "ATC")


def _run_frame(rng, run: str):
    left, right = _flank(rng, 300), _flank(rng, 300)
    b = run[0]
    other = "C" if b != "C" else "A"
    left = left[:-1] + (other if left[-1] == b else left[-1])
    right = (other if right[0] == b else right[0]) + right[1:]
    return left, right


def _at(frame, read, member_id, cigar=None):
    return MemberSpec(read, 1.0, cigar or f"{len(frame)}M", False, 0, 0, member_id)


def _site_members(rng, minor, total, *, run="GGGGGG", short=2):
    """Reads of one template whose run is ``short`` bases shorter in
    ``minor[i]`` of sample ``i``'s ``total[i]`` reads."""
    left, right = _run_frame(rng, run)
    frame = left + run + right
    var = left + run[:-short] + right
    cig = f"{len(left) + len(run) - short}M{short}D{len(right)}M"
    members, sample = [], []
    for sid, (m, t) in enumerate(zip(minor, total)):
        for k in range(int(t)):
            is_minor = k < int(m)
            members.append(_at(frame, var if is_minor else frame, len(members), cig if is_minor else None))
            sample.append(sid)
    return frame, var, members, np.array(sample, dtype=np.int64)


# ── the test ──────────────────────────────────────────────────────────


def test_the_adjusted_test_is_pearson_without_dispersion_and_matches_the_screen():
    from scipy import stats

    live = ATP11B_TOTAL > 0
    table = np.stack([ATP11B_MINOR[live], ATP11B_TOTAL[live] - ATP11B_MINOR[live]], 1)
    chi, p_ref, _df, _ = stats.chi2_contingency(table, correction=False)
    p, v, per_df, k = sample_heterogeneity(ATP11B_MINOR, ATP11B_TOTAL, overdispersion=0.0)
    assert k == 11 and p == pytest.approx(p_ref, rel=1e-9)
    assert per_df == pytest.approx(chi / 10)
    p, v, _per_df, _k = sample_heterogeneity(ATP11B_MINOR, ATP11B_TOTAL)
    assert p == pytest.approx(1.5e-5, rel=0.1) and v == pytest.approx(0.69, abs=0.01)
    p_bb, _v, _pd, _k = sample_heterogeneity(ATP11B_MINOR, ATP11B_TOTAL, test="beta-binomial")
    assert p_bb < 1e-4
    with pytest.raises(ValueError, match="test must be one of"):
        sample_heterogeneity(ATP11B_MINOR, ATP11B_TOTAL, test="g-test")


@pytest.mark.parametrize("test", ["adjusted-chi2", "beta-binomial"])
def test_the_tests_are_not_anticonservative_under_their_null(test):
    """One shared rate, each sample's count beta-binomial at the null's own
    dispersion: rejections at alpha 0.01 stay near nominal (seeded)."""
    rng = np.random.default_rng(2026)
    draws, hits = 300 if test == "adjusted-chi2" else 60, 0
    for _ in range(draws):
        n = rng.poisson(25, 12) + 1
        a, b = 0.08 * 99, 0.92 * 99  # rho 0.01
        x = rng.binomial(n, rng.beta(a, b, 12))
        hits += sample_heterogeneity(x, n, test=test)[0] < 0.01
    assert hits / draws <= 0.03


def test_a_duplicate_jackpot_in_one_mouse_splits_only_the_tolerant_test():
    """Seven of eight reads of one mouse carry the allele: one molecule
    amplified, against 1-2 of 8 elsewhere. The adjusted chi-square calls it
    (p 5e-6); the beta-binomial test, built for PCR duplicates, does not."""
    x = [0, 1, 0, 1, 0, 7, 1, 0, 1, 0, 0, 1]
    n = [8] * 12
    assert sample_heterogeneity(x, n)[0] < 1e-4
    assert sample_heterogeneity(x, n, test="beta-binomial")[0] > 1e-4


# ── the route, in the kernel ──────────────────────────────────────────


def test_an_atp11b_like_length_allele_splits_on_its_samples():
    """A 2-base deletion in a G6 run in the Atp11b mice's proportions. It is
    a homopolymer length change, so nothing sample-blind may split it — and
    it differs between mice, so the sample route does, and the length fold
    must not undo it."""
    rng = np.random.default_rng(14014)
    frame, var, members, sample = _site_members(rng, ATP11B_MINOR, ATP11B_TOTAL)
    nodes = refine_template(frame, members, member_sample=sample)
    assert sorted(n.n_reads for n in nodes) == [20, 57]
    assert next(n for n in nodes if n.n_reads == 20).consensus == var
    st = nodes[0].stats
    assert st["n_signatures_sample"] == 1 and st["n_sample_sites_tested"] == 1
    assert st["n_folded_homopolymer"] == 0
    assert len(refine_template(frame, members)) == 1  # no samples, no route
    assert len(refine_template(frame, members, member_sample=sample, sample_splits=False)) == 1


def test_a_uniform_error_is_tested_and_not_split():
    """Tcp1: 11% in every mouse."""
    rng = np.random.default_rng(1605568)
    total = np.full(12, 100)
    minor = np.full(12, 11)
    frame, _var, members, sample = _site_members(rng, minor, total, short=1)
    nodes, internals = refine_template_with_internals(frame, members, member_sample=sample)
    assert len(nodes) == 1
    assert len(internals.sample_sites) == 1 and not internals.sample_sites[0]["split"]
    assert internals.sample_sites[0]["effect"] < 0.1


def test_a_graded_share_is_refused_on_its_effect():
    """Spa17: shares 2%-25% across mice with no genotype pattern. At depth
    it is significant even against the dispersion-tolerant null; its effect,
    V ~0.2, is what refuses it."""
    minor = np.rint(np.linspace(0.02, 0.25, 12) * 600)
    p, v, _per_df, _k = sample_heterogeneity(minor, np.full(12, 600.0))
    assert p < 1e-4 and v < 0.3
    rng = np.random.default_rng(1411763)
    total = np.full(12, 120)
    minor = np.rint(np.linspace(0.02, 0.25, 12) * 120).astype(int)
    frame, _var, members, sample = _site_members(rng, minor, total, short=1)
    nodes, internals = refine_template_with_internals(frame, members, member_sample=sample)
    assert len(nodes) == 1
    site = internals.sample_sites[0]
    assert site["effect"] < 0.3 and not site["split"]


def test_a_single_sample_run_has_no_sample_splits():
    rng = np.random.default_rng(1)
    frame, _var, members, sample = _site_members(rng, ATP11B_MINOR, ATP11B_TOTAL)
    nodes = refine_template(frame, members, member_sample=np.zeros_like(sample))
    assert len(nodes) == 1 and nodes[0].stats["n_sample_sites_tested"] == 0


def test_replicates_mapped_to_one_unit_are_one_individual():
    """Samples 0 and 1 are one animal sequenced twice; sample 2 another.
    The allele is in 60% of sample 0's reads and none of sample 1's: a
    difference between replicates, which is technical. As three units it
    splits; as two (0 and 1 pooled, 30% each) it does not."""
    rng = np.random.default_rng(3)
    minor, total = np.array([24, 0, 12]), np.array([40, 40, 40])
    frame, _var, members, sample = _site_members(rng, minor, total, short=1)
    assert len(refine_template(frame, members, member_sample=sample)) == 2
    pooled = ((0, "A"), (1, "A"), (2, "B"))
    nodes = refine_template(frame, members, member_sample=sample, sample_units=pooled)
    assert len(nodes) == 1
    # Excluded from the test, the replicate's reads are still clustered.
    excluded = ((1, "-"),)
    nodes = refine_template(frame, members, member_sample=sample, sample_units=excluded)
    assert sum(n.n_reads for n in nodes) == 120


def test_sample_units_survive_the_params_record():
    p = MStepParams(sample_units=[[2, "B"], [0, "A"], [1, "A"]])
    assert p.sample_units == ((0, "A"), (1, "A"), (2, "B"))
    assert mstep_params_from_record(asdict(p)) == p
    with pytest.raises(ValueError, match="more than once"):
        MStepParams(sample_units=((0, "A"), (0, "B")))


def test_the_route_is_round_gated_with_the_frequency_route():
    p = MStepParams()
    assert p.effective(1).sample_splits is False and p.effective(2).sample_splits is True
    assert "sample_units" not in p.semantic(1) and "sample_units" in p.semantic(2)


def test_a_fork_after_round_one_may_change_its_units_and_nothing_else(tmp_path):
    import json

    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import (
        EmParams,
        _check_mstep_state,
    )

    ran = EmParams(merge=False)
    rd = tmp_path / "rounds" / "r01"
    rd.mkdir(parents=True)
    (rd / "_SUCCESS").write_bytes(b"")
    (rd / "params.json").write_text(json.dumps({"params": asdict(ran)}))
    other_units = EmParams(merge=False, mstep=MStepParams(sample_units=((0, "A"), (1, "A"))))
    _check_mstep_state(tmp_path / "rounds", other_units, resume=True)
    other_phi = EmParams(merge=False, mstep=MStepParams(min_linkage_phi=0.7))
    with pytest.raises(ValueError, match="round 1 ran the M-step with min_linkage_phi"):
        _check_mstep_state(tmp_path / "rounds", other_phi, resume=True)


# ── end to end ────────────────────────────────────────────────────────


def _panel(tmp_path: Path, seed: int = 14015) -> Path:
    """One gene whose 3' UTR holds a G6 run: in the four "KO" samples
    (4-7) most reads carry it as G4, elsewhere a few do (a hotspot), with
    errors in the UTRs away from it so every read shares one ORF."""
    rng = np.random.default_rng(seed)
    utr5, orf, utr3 = random_utr(rng, 200), random_orf(rng, 150), random_utr(rng, 300)
    site = 150
    utr3 = utr3[: site - 1] + "A" + "GGGGGG" + "C" + utr3[site + 7 :]
    short3 = utr3[:site] + "GGGG" + utr3[site + 6 :]
    rows = []
    for sid in range(12):
        ko = 4 <= sid < 8
        for i in range(12):
            carries = i < (8 if ko else 1)
            three = short3 if carries else utr3
            noisy3 = mutate(rng, three[: site - 5], 0.01) + three[site - 5 : site + 15]
            noisy3 += mutate(rng, three[site + 15 :], 0.01)
            rows.append(
                (f"s{sid:02d}_{'d2' if carries else 'g6'}_{i:02d}",
                 mutate(rng, utr5, 0.01) + orf + noisy3, 30.0, sid)
            )
    return write_demux(tmp_path, rows)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import (
        EmParams,
        run_em,
    )

    base = tmp_path_factory.mktemp("sample_route")
    out = base / "em"
    params = EmParams(
        rounds=3,
        seeding="orf",
        estep_aligner="native",
        threads=1,
        mstep_workers=1,
        max_window_length=None,
        min_aa_length=30,
        stop_frac_changed=0.0,
    )
    run_em(_panel(base), out, params=params, report=False)
    return out


def test_the_length_allele_ends_in_its_own_cluster_and_says_why(run) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        mstep_record,
        split_history,
    )

    mem = pq.read_table(run / "cluster_membership.parquet").to_pylist()
    counts: dict[str, dict[int, int]] = {}
    for row in mem:
        c = counts.setdefault(row["read_id"].split("_")[1], {})
        c[row["cluster_id"]] = c.get(row["cluster_id"], 0) + 1
    best = {k: max(c, key=c.get) for k, c in counts.items()}
    assert best["d2"] != best["g6"]
    assert counts["d2"][best["d2"]] >= 0.9 * sum(counts["d2"].values())
    history = split_history(run, best["d2"]).to_pylist()
    assert any("sample" in (h["split_kinds"] or "") for h in history), history
    sites = mstep_record(run, 2, "sample_sites")
    assert sites is not None and sites.num_rows >= 12
    assert set(sites.column("sample_id").to_pylist()) == set(range(12))


def test_the_report_says_what_each_rule_did(run) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em.diagnostics import (
        section_mstep,
    )

    body = section_mstep(run).body
    assert "**Split evidence**" in body and "sample splits" in body
    assert "Profile *default*" in body and "sample_splits True" in body
    row2 = next(ln for ln in body.splitlines() if ln.startswith("| 2 |") and "—" not in ln.split("|")[2])
    assert row2  # round 2 recorded the counters


# ── a run's allele is its length change, wherever it was placed (Codex's review) ──


def _placed(rng, carriers_of, place_of, n=100, samples=12):
    left, right = _run_frame(rng, "GGGGGG")
    frame = left + "GGGGGG" + right
    var = left + "GGGGG" + right
    members, sample = [], []
    for sid in range(samples):
        for k in range(n):
            if k < carriers_of(sid):
                at = len(left) + place_of(sid, k)
                cig = f"{at}M1D{len(frame) - at - 1}M"
                members.append(_at(frame, var, len(members), cig))
            else:
                members.append(_at(frame, frame, len(members)))
            sample.append(sid)
    return frame, var, members, np.array(sample, dtype=np.int64)


def test_a_uniform_error_placed_differently_by_sample_is_not_split():
    """One deletion, 30% in every sample, aligned at the run's first column in
    six samples and at its last in the other six. Read as exact column
    patterns that was two alleles with a sample-structured share (two nodes,
    1,020 / 180, p 9.5e-18); read as a length change it is one, uniform."""
    rng = np.random.default_rng(7)
    frame, _var, members, sample = _placed(
        rng, lambda s: 30, lambda s, k: 0 if s < 6 else 5
    )
    nodes, internals = refine_template_with_internals(frame, members, member_sample=sample)
    assert [n.n_reads for n in nodes] == [1200]
    site = internals.sample_sites[0]
    assert not site["split"] and site["effect"] < 0.05


def test_a_real_length_allele_placed_two_ways_still_splits():
    rng = np.random.default_rng(8)
    frame, var, members, sample = _placed(
        rng, lambda s: 70 if 4 <= s < 8 else 5, lambda s, k: k % 2
    )
    nodes = refine_template(frame, members, member_sample=sample)
    assert sorted(n.n_reads for n in nodes) == [320, 880]
    assert next(n for n in nodes if n.n_reads == 320).consensus == var


def test_site_alleles_read_a_run_as_its_net_length_change():
    from constellation.sequencing.transcriptome.cluster.denovo.em.covariance import (
        GAP_STATE,
        MAJOR,
        ReadStates,
        site_alleles,
    )

    # Three candidate columns of one run: two base columns (deletions) and an
    # insertion column (gap-major). Reads: none; a deletion at the first; a
    # deletion at the second; an insertion; a deletion and an insertion.
    rows = [[], [(0, GAP_STATE)], [(1, GAP_STATE)], [(2, 3)], [(0, GAP_STATE), (2, 3)]]
    ptr = np.cumsum([0] + [len(r) for r in rows])
    st = ReadStates(
        ptr=ptr.astype(np.int64),
        v=np.array([v for r in rows for v, _ in r], np.int32),
        state=np.array([s for r in rows for _, s in r], np.int8),
        obs_lo=np.zeros(5, np.int32),
        obs_hi=np.full(5, 3, np.int32),
        weight=np.ones(5),
        is_coverage=np.zeros(3, bool),
        n_members=5,
        n_candidates=3,
    )
    _x, seen, allele = site_alleles(st, [0, 1, 2], length_of=np.array([2, 2, 4]))
    assert seen.all() and allele.tolist() == [0, -1, -1, 1, 0]
    _x, _seen, pattern = site_alleles(st, [0, 1, 2])
    assert pattern[1] != pattern[2]  # as exact patterns, two placements are two
    assert MAJOR == 0


def test_the_beta_binomial_test_works_across_the_dispersions_it_accepts():
    """Its optimizer started only at fixed points below 0.4, so from a null
    dispersion of 0.4 the alternative never moved and every p was 1."""
    x, n = [0] * 6 + [100] * 6, [100] * 12
    below = sample_heterogeneity(x, n, test="beta-binomial", overdispersion=0.39999)[0]
    at = sample_heterogeneity(x, n, test="beta-binomial", overdispersion=0.4)[0]
    assert below < 1e-10 and at == pytest.approx(below, rel=1e-3)
    assert sample_heterogeneity(x, n, test="beta-binomial", overdispersion=0.6)[0] < 1e-4
    with pytest.raises(ValueError, match="sample_split_overdispersion"):
        MStepParams(sample_split_overdispersion=0.95)


def test_the_offline_screen_groups_by_the_units_the_run_recorded(tmp_path):
    """Replicates 0 and 1 of one animal pooled by the run: per sample the
    site looks sample-structured (60% / 0% / 30%), in the run's units it is
    not (30% / 30%). The screen must default to what the run tested."""
    import importlib.util
    import json

    import pyarrow as pa

    spec = importlib.util.spec_from_file_location(
        "screen", Path(__file__).parent.parent / "scripts" / "screen-sample-tests.py"
    )
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)

    rd = tmp_path / "rounds" / "r02"
    rd.mkdir(parents=True)
    units = [[0, "A"], [1, "A"], [2, "B"]]
    params = asdict(MStepParams(sample_units=units))
    (rd / "params.json").write_text(json.dumps({"params": {"mstep": params}}, default=list))
    alpha, min_effect, min_n, recorded = screen._gate(tmp_path)
    assert [list(p) for p in recorded] == units
    sites = pa.table(
        {
            "round": [2, 2, 2],
            "template_id": [9, 9, 9],
            "site": [0, 0, 0],
            "sample_id": [0, 1, 2],
            "n_minor": [24.0, 0.0, 12.0],
            "n_total": [40.0, 40.0, 40.0],
            "split": [False, False, False],
        }
    )
    pooled = list(screen._groups(sites, screen._unit_index(recorded)))[0]
    assert pooled[1].tolist() == [24.0, 12.0] and pooled[2].tolist() == [80.0, 40.0]
    p_pooled = sample_heterogeneity(pooled[1], pooled[2])[0]
    alone = list(screen._groups(sites, None))[0]
    p_alone = sample_heterogeneity(alone[1], alone[2])[0]
    assert p_alone < alpha < p_pooled
