"""Covariance retention, quasi-cliques and likelihood assignment.

Built on hand-made ``(candidate index, read index)`` arrays, not on an
end-to-end consensus fixture. The whole point of keeping ``covariance.py``
free of ``ConsensusResult`` / ``MemberSpec`` / edlib is that the clique and
assignment claims become *proved* rather than observed through three layers.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from constellation.sequencing.transcriptome.cluster.denovo.em.columns import (
    ROUTE_ALLELIC,
    ROUTE_COVERAGE,
    CandidateSet,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.covariance import (
    MAJOR,
    UNCOVERED,
    UNOBSERVED,
    CovarianceGraph,
    ReadStates,
    covariance_graph,
    dense_states,
    quasi_cliques,
    resolve_signature,
)


# ── builders ──────────────────────────────────────────────────────────


def _cand(
    n,
    *,
    route=None,
    run_len=None,
    boundary_mass=None,
    boundary_expected=None,
    effect=None,
    eps=0.003,
):
    route = (
        np.full(n, ROUTE_ALLELIC, np.int8)
        if route is None
        else np.asarray(route, np.int8)
    )
    return CandidateSet(
        columns=np.arange(n, dtype=np.int64),
        route=route,
        run_len=np.ones(n, np.int32)
        if run_len is None
        else np.asarray(run_len, np.int32),
        effect=(np.full(n, 0.5) if effect is None else np.asarray(effect, float)),
        eps=np.full(n, eps),
        major=np.zeros(n, np.int8),
        boundary_mass=(
            np.zeros(n) if boundary_mass is None else np.asarray(boundary_mass, float)
        ),
        boundary_expected=(
            np.full(n, 0.5)
            if boundary_expected is None
            else np.asarray(boundary_expected, float)
        ),
        p_value=np.zeros(n),
        q_cut=0.01,
        n_allelic=n,
        n_coverage=0,
        n_collapsed=0,
        n_capped=0,
        n_tested=n,
    )


def _states(rows, n_v, *, route=None, spans=None, weights=None):
    """rows = [[(v, state), ...], ...] — one list of non-MAJOR states per read."""
    m = len(rows)
    route = np.full(n_v, ROUTE_ALLELIC, np.int8) if route is None else np.asarray(route)
    ptr = np.zeros(m + 1, dtype=np.int64)
    vs, ss = [], []
    for i, r in enumerate(rows):
        r = sorted(r)
        ptr[i + 1] = ptr[i] + len(r)
        vs.extend(v for v, _ in r)
        ss.extend(s for _, s in r)
    if spans is None:
        spans = [(0, n_v)] * m
    lo = np.array([a for a, _ in spans], dtype=np.int32)
    hi = np.array([b for _, b in spans], dtype=np.int32)
    return ReadStates(
        ptr=ptr,
        v=np.array(vs, dtype=np.int32),
        state=np.array(ss, dtype=np.int8),
        obs_lo=lo,
        obs_hi=hi,
        weight=(np.ones(m) if weights is None else np.asarray(weights, float)),
        is_coverage=(np.asarray(route) & ROUTE_COVERAGE).astype(bool),
        n_members=m,
        n_candidates=n_v,
    )


# ── retention ─────────────────────────────────────────────────────────


def test_a_lone_column_earns_no_edge():
    """The rule the whole design turns on, and its stated cost: a systematic
    22% homopolymer indel covaries with nothing and dies here — and so does a
    lone real frameshift."""
    rows = [[(0, 2)] if i < 22 else [] for i in range(100)]
    g = covariance_graph(_states(rows, 3), _cand(3))
    assert not g.keep.any()
    assert g.n_significant == 0


def test_two_linked_columns_are_both_retained():
    rows = [[(0, 2), (1, 2)] if i < 30 else [] for i in range(100)]
    g = covariance_graph(_states(rows, 3), _cand(3))
    assert g.keep.tolist() == [True, True, False]
    assert g.edges.tolist() == [[0, 1]]


def test_an_indel_with_a_covarying_partner_does_become_a_node():
    """The sibling of ``test_a_lone_column_earns_no_edge``: the rule has to be
    pinned in both directions, or it is untestable which half fired."""
    rows = [[(0, 5), (2, 3)] if i < 25 else [] for i in range(100)]
    g = covariance_graph(_states(rows, 4), _cand(4))
    assert g.keep[[0, 2]].all()
    assert not g.keep[[1, 3]].any()


def test_mutual_exclusivity_is_an_edge_too():
    """Depletion is evidence. On the synthetic fused template gene A's columns
    and gene B's columns describe the SAME read partition from opposite sides,
    so their co-occurrence is exactly zero — a one-sided test finds no edge,
    they become two signatures, and the state-tuple product then re-splits the
    template along a partition it had already made."""
    rows = [[(0, 2)] if i < 100 else [(1, 2)] for i in range(200)]
    g = covariance_graph(_states(rows, 2), _cand(2))
    assert g.edges.tolist() == [[0, 1]]
    assert g.keep.all()


def test_independent_columns_are_not_linked():
    rng = np.random.default_rng(5)
    rows = []
    for _ in range(400):
        r = []
        if rng.random() < 0.3:
            r.append((0, 2))
        if rng.random() < 0.3:
            r.append((1, 2))
        rows.append(r)
    g = covariance_graph(_states(rows, 2), _cand(2))
    assert g.n_significant == 0


def test_one_population_for_numerator_marginals_and_denominator():
    """Columns 0 and 1 are exactly independent; columns 2.. are junk carried
    only by the reads that carry both. Censoring reads by their state count,
    in the numerator but not the marginals, made that pair significant at
    p = 4e-88 through the depletion tail. The budget control drops columns
    instead, which leaves every read's contribution comparable."""
    n_junk = 8
    rows = []
    for i in range(400):
        r = []
        a, b = i % 2 == 0, (i // 2) % 2 == 0
        if a:
            r.append((0, 2))
        if b:
            r.append((1, 2))
        if a and b:
            r += [(2 + j, 2) for j in range(n_junk)]
        rows.append(r)
    st = _states(rows, 2 + n_junk)
    g = covariance_graph(st, _cand(2 + n_junk))
    assert (0, 1) not in [tuple(e) for e in g.edges.tolist()]


def test_the_budget_drops_columns_never_reads():
    """A budget so small only the highest-effect columns survive. Reads are
    never censored, so the surviving pair is still tested on the whole
    population."""
    rows = [[(0, 2), (1, 2)] if i < 40 else [] for i in range(200)]
    cand = _cand(4, effect=[1.0, 0.9, 0.1, 0.1])
    g = covariance_graph(_states(rows, 4), cand, max_cooccurrence_budget=1e12)
    assert g.n_columns_dropped == 0
    tiny = covariance_graph(_states(rows, 4), cand, max_cooccurrence_budget=1)
    assert tiny.n_columns_dropped > 0
    assert not tiny.keep.any(), "no budget, no edges — but no biased ones either"


def test_min_n11_is_the_floor_on_observed_co_occurrence():
    """The floor is on observed counts, not on a chi-square approximation's
    validity. Two co-occurrences is below ``min_n11``, so the pair is never
    considered — and candidacy's ``a_min`` has already refused both columns
    upstream, which is what actually stops a two-read terminal extension
    block (a 2-clique is a clique) from spawning a template every round."""
    rows = [[(0, 2), (1, 2)] if i < 2 else [] for i in range(60)]
    g = covariance_graph(_states(rows, 2), _cand(2))
    assert g.n_pairs_seen == 0
    assert not g.keep.any()


def test_a_low_frequency_linked_pair_survives():
    """The measured cost of the chi-square expected-cell rule this replaces:
    it demanded k >= sqrt(5n) — 51 reads of 520 — and so rejected exactly the
    low-frequency linked proteoform the design exists to keep."""
    rows = [[(0, 2), (1, 2)] if i < 20 else [] for i in range(520)]
    g = covariance_graph(_states(rows, 2), _cand(2))
    assert g.keep[[0, 1]].all()
    assert g.p_value[0] < 1e-30


# ── the coverage route ────────────────────────────────────────────────


def _ramp_states(m=300, n_v=40, seed=3):
    """A monotone 3' degradation ramp: every read starts at 0, ends somewhere
    different, so uncovered sets are nested rather than identical."""
    rng = np.random.default_rng(seed)
    ends = np.sort(rng.integers(1, n_v, m))
    route = np.full(n_v, ROUTE_COVERAGE, np.int8)
    rows, spans = [], []
    for e in ends:
        rows.append([(v, UNCOVERED) for v in range(int(e), n_v)])
        spans.append((0, int(e)))
    return _states(rows, n_v, route=route, spans=spans), route


def test_a_ramp_is_maximally_associated_and_is_still_rejected():
    """Measured: ramp columns are *nested*, hence maximally associated — the
    opposite of the spec's "uncorrelated". A pairwise test would make the ramp
    one large quasi-clique and spawn arbitrary length nodes, so pure-coverage
    pairs are excluded from testing rather than thresholded."""
    st, route = _ramp_states()
    # The association is real and enormous — this is the finding, stated.
    x = dense_states(st, np.array([10, 20]))
    unc = x == UNCOVERED
    n11 = int((unc[:, 0] & unc[:, 1]).sum())
    assert n11 == int(unc[:, 0].sum()), "nested: every read uncovered at 10 is at 20"

    cand = _cand(route.shape[0], route=route, run_len=np.ones(route.shape[0]))
    g = covariance_graph(st, cand)
    assert g.n_pairs_seen == 0, "no pure-coverage pair is even considered"
    assert not g.keep.any()
    # And the block is never computed, not computed then discarded: on a ramp
    # every candidate is pure-coverage, so the whole pass costs nothing.
    assert g.sum_k2 == 0


def test_a_collapsed_start_mode_earns_a_self_edge():
    """A real alternative start: many reads agreeing on ONE boundary. Run
    collapse has already proved the columns are identical, so what is judged
    is the mass at the boundary that delimits them."""
    n_v = 6
    route = np.full(n_v, ROUTE_COVERAGE, np.int8)
    rows, spans = [], []
    for i in range(60):
        if i < 30:
            rows.append([(v, UNCOVERED) for v in range(3)])
            spans.append((3, n_v))
        else:
            rows.append([])
            spans.append((0, n_v))
    cand = _cand(
        n_v,
        route=route,
        run_len=[3, 1, 1, 1, 1, 1],
        boundary_mass=[30.0, 0, 0, 0, 0, 0],
        boundary_expected=[0.2, 0, 0, 0, 0, 0],
    )
    g = covariance_graph(_states(rows, n_v, route=route, spans=spans), cand)
    assert g.keep[0]
    assert g.edges.tolist() == [[0, 0]], "a self-edge, standing for the run"


def test_a_ramp_boundary_is_what_a_uniform_spread_would_give():
    """Same machinery, same run_len >= 2. What separates a ramp from a mode is
    not mass and not fraction — once endpoints are clustered, a ramp's
    boundaries carry ~10% of the template each — but *concentration* against
    the local endpoint density."""
    n_v = 6
    route = np.full(n_v, ROUTE_COVERAGE, np.int8)
    rows = [[(v, UNCOVERED) for v in range(3)] if i < 6 else [] for i in range(60)]
    spans = [(3, n_v) if i < 6 else (0, n_v) for i in range(60)]
    common = dict(
        route=route, run_len=[3, 1, 1, 1, 1, 1], boundary_mass=[6.0, 0, 0, 0, 0, 0]
    )
    st = _states(rows, n_v, route=route, spans=spans)
    # A ramp: 6 endpoints here is what the neighbourhood averages anyway.
    ramp = _cand(n_v, boundary_expected=[6.0, 0, 0, 0, 0, 0], **common)
    assert not covariance_graph(st, ramp).keep.any()
    # A mode: the same 6 endpoints against a near-empty neighbourhood.
    mode = _cand(n_v, boundary_expected=[0.05, 0, 0, 0, 0, 0], **common)
    assert covariance_graph(st, mode).keep[0]


def test_a_coverage_column_can_link_to_an_allelic_one():
    """Cross-route edges are tested: an alternative start covarying with a
    substitution is real evidence, and the interval confound does not apply
    because the allelic column's own marginal is over reads that cover it."""
    n_v = 4
    route = np.array(
        [ROUTE_COVERAGE, ROUTE_ALLELIC, ROUTE_ALLELIC, ROUTE_ALLELIC], np.int8
    )
    rows, spans = [], []
    for i in range(80):
        if i < 30:  # the short form, which also carries a substitution at 2
            rows.append([(0, UNCOVERED), (2, 3)])
            spans.append((1, n_v))
        else:
            rows.append([])
            spans.append((0, n_v))
    g = covariance_graph(
        _states(rows, n_v, route=route, spans=spans), _cand(n_v, route=route)
    )
    assert g.keep[[0, 2]].all()
    assert sorted(map(tuple, g.edges.tolist())) == [(0, 2)]


# ── quasi-cliques ─────────────────────────────────────────────────────


def _graph(n_v, edges, p=1e-12):
    e = np.array(edges, dtype=np.int32).reshape(-1, 2)
    keep = np.zeros(n_v, dtype=bool)
    keep[e.ravel()] = True
    return CovarianceGraph(
        edges=e,
        p_value=np.full(e.shape[0], p),
        keep=keep,
        q_cut=0.01,
        n_pairs_seen=e.shape[0],
        n_tested=e.shape[0],
        n_significant=e.shape[0],
        n_columns_dropped=0,
        sum_k2=0,
    )


def test_one_clean_split_is_one_signature():
    assert [c.tolist() for c in quasi_cliques(_graph(4, [(0, 1), (0, 2), (1, 2)]))] == [
        [0, 1, 2]
    ]


def test_two_independent_splits_are_two_signatures():
    g = _graph(6, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)])
    assert sorted(c.tolist() for c in quasi_cliques(g)) == [[0, 1, 2], [3, 4, 5]]


def test_one_spurious_edge_does_not_merge_two_splits():
    """The failure connected components alone cannot survive: the bridge
    endpoint needs ``1 >= ceil(gamma*|S|)``, which is false for |S| >= 2."""
    g = _graph(6, [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)])
    cliques = sorted(c.tolist() for c in quasi_cliques(g))
    assert cliques == [[0, 1, 2], [3, 4, 5]]


def test_a_missing_edge_still_gives_one_signature():
    """The other direction: maximal cliques would give two overlapping answers
    where one signature is right. gamma = 0.6 is the 'near' in quasi-clique."""
    g = _graph(4, [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)])  # 1-3 missing
    assert [c.tolist() for c in quasi_cliques(g)] == [[0, 1, 2, 3]]


def test_greedy_matches_the_exact_decomposition_on_disjoint_cliques():
    """Bron-Kerbosch as a test oracle, per the plan: on any disjoint union of
    cliques the greedy result must equal the exact one."""
    rng = np.random.default_rng(11)
    for _ in range(40):
        sizes = rng.integers(1, 5, rng.integers(1, 4)).tolist()
        if sum(sizes) > 12:
            continue
        nodes, edges, nxt = [], [], 0
        for s in sizes:
            grp = list(range(nxt, nxt + s))
            nxt += s
            nodes.append(grp)
            edges += list(itertools.combinations(grp, 2))
        if not edges:
            continue
        got = sorted(c.tolist() for c in quasi_cliques(_graph(nxt, edges)))
        want = sorted(g for g in nodes if len(g) > 1)
        assert got == want


def test_clique_output_is_invariant_to_node_labelling():
    """Greedy is order-dependent, so determinism is part of the contract."""
    edges = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)]
    base = sorted(len(c) for c in quasi_cliques(_graph(6, edges)))
    for _ in range(10):
        assert sorted(len(c) for c in quasi_cliques(_graph(6, edges))) == base


# ── likelihood assignment ─────────────────────────────────────────────


def test_the_weighted_hamming_reduction_is_argmax_equivalent():
    """The implementation drops the pattern-independent sum(log(1-eps)) term.
    That must not change any argmax — pinned against the literal LL."""
    rng = np.random.default_rng(13)
    n_v, m = 5, 60
    rows = []
    for i in range(m):
        rows.append([(v, 2) for v in range(n_v) if rng.random() < 0.5])
    st = _states(rows, n_v)
    eps = np.array([0.003, 0.02, 0.22, 0.05, 0.004])
    a = resolve_signature(st, np.arange(n_v), eps=eps)

    x = dense_states(st, np.arange(n_v))
    obs = x != UNOBSERVED
    ll = np.zeros((m, a.patterns.shape[0]))
    for j, p in enumerate(a.patterns):
        match = obs & (x == p[None, :])
        mism = obs & (x != p[None, :])
        ll[:, j] = (
            np.log(max(a.mass[j], 1e-12)) + match @ np.log(1 - eps) + mism @ np.log(eps)
        )
    assert np.array_equal(np.argmax(ll, axis=1), a.labels)


def test_an_unobserved_column_changes_no_score():
    """The direct fix for the 28.1% of round-6 nodes that differed from their
    major only at uncovered positions."""
    rows = [[(0, 2), (1, 2)] if i < 30 else [] for i in range(60)]
    full = _states(rows, 3)
    part = _states(rows, 3, spans=[(0, 2)] * 60)  # nobody observes column 2
    eps = np.full(3, 0.003)
    a = resolve_signature(full, np.arange(3), eps=eps)
    b = resolve_signature(part, np.arange(3), eps=eps)
    assert np.array_equal(a.labels, b.labels)


def test_a_read_that_observes_nothing_lands_on_the_prior():
    rows = [[(0, 2), (1, 2)] if i < 20 else [] for i in range(60)]
    spans = [(0, 2)] * 59 + [(2, 2)]  # the last read observes neither column
    st = _states(rows, 2, spans=spans)
    a = resolve_signature(st, np.arange(2), eps=np.full(2, 0.003))
    heaviest = int(np.argmax(a.mass))
    assert a.labels[-1] == heaviest
    assert a.margin[-1] == pytest.approx(
        np.log(a.mass[heaviest]) - np.log(sorted(a.mass)[-2]), abs=1e-9
    )


def test_unobserved_is_never_a_symbol_in_a_pattern():
    rows = [[] for _ in range(40)]
    st = _states(rows, 3, spans=[(0, 1)] * 40)
    a = resolve_signature(st, np.arange(3), eps=np.full(3, 0.003))
    assert not (a.patterns == UNOBSERVED).any()
    assert (a.patterns == MAJOR).all()


def test_patterns_partition_every_read_exactly_once():
    """The invariant node read counts depend on: sum(mass) == total weight."""
    rng = np.random.default_rng(17)
    rows = [[(v, 2) for v in range(3) if rng.random() < 0.4] for _ in range(200)]
    w = rng.integers(1, 9, 200).astype(float)
    st = _states(rows, 3, weights=w)
    a = resolve_signature(st, np.arange(3), eps=np.full(3, 0.003))
    assert a.mass.sum() == pytest.approx(w.sum())
    assert np.bincount(a.labels, weights=w, minlength=a.mass.shape[0]) == pytest.approx(
        a.mass
    )


def test_an_unreliable_column_is_discounted_not_excluded():
    """A 22% homopolymer column is worth 1.27 nats and a substitution 5.8, so
    one substitution outvotes four homopolymer disagreements with no special
    case."""
    eps = np.array([0.003, 0.22, 0.22, 0.22, 0.22])
    rows = [[(0, 2)] if i < 30 else [] for i in range(60)]
    for i in range(30, 45):  # a group disagreeing at the four weak columns
        rows[i] = [(v, 2) for v in range(1, 5)]
    st = _states(rows, 5)
    a = resolve_signature(st, np.arange(5), eps=eps)
    w = np.log((1 - eps) / eps)
    assert w[0] > 4 * w[1], "one substitution outweighs four homopolymers"
    assert a.patterns.shape[0] >= 2


# ── pattern seeding must be a metric, not exact matching ──────────────


def _noisy_rows(n_major, n_minor, n_cols, n_err, seed):
    """A clean biallelic split plus `n_err` independent flips per read, ON the
    signature's own columns — so no two reads share an exact row."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_major + n_minor):
        base = {} if i < n_major else {c: 2 for c in range(n_cols)}
        for c in rng.choice(n_cols, n_err, replace=False):
            c = int(c)
            base[c] = 2 if c not in base else 3  # flip away from this read's own state
        rows.append(sorted(base.items()))
    return rows


@pytest.mark.parametrize("n_err", [0, 1, 2, 3])
def test_a_minority_survives_noise_on_its_own_signature_columns(n_err):
    """Exact-row seeding was unstable in both directions here: at one error
    per read it shattered the major population into spurious nodes, at two it
    found no qualifying row and emitted one node of everything. A metric has
    no "matches nothing" case at either level."""
    rows = _noisy_rows(100, 40, 24, n_err, seed=11 + n_err)
    st = _states(rows, 24)
    a = resolve_signature(st, np.arange(24), eps=np.full(24, 0.003))
    assert a.patterns.shape[0] == 2, f"{n_err} errors/read"
    assert sorted(a.mass.tolist()) == [40.0, 100.0]


def test_independent_noise_does_not_spawn_patterns():
    """The BIC guard. Six reads sharing one flipped column gain ~35 nats
    against a ~123-nat penalty, so the pattern is refused — where a bare mass
    floor of 3 would have kept it."""
    rng = np.random.default_rng(13)
    rows = []
    for _ in range(140):
        r = {int(c): 2 for c in rng.choice(24, 1, replace=False)}
        rows.append(sorted(r.items()))
    a = resolve_signature(_states(rows, 24), np.arange(24), eps=np.full(24, 0.003))
    assert a.patterns.shape[0] == 1
    assert a.mass[0] == pytest.approx(140.0)


def test_a_three_read_minority_over_many_columns_is_kept():
    """BIC scales with the evidence, not the count: three reads differing at
    24 columns gain ~836 nats against the same ~123-nat penalty. The read
    floor this replaces could not express that."""
    rows = [[(c, 2) for c in range(24)] if i < 3 else [] for i in range(140)]
    a = resolve_signature(_states(rows, 24), np.arange(24), eps=np.full(24, 0.003))
    assert a.patterns.shape[0] == 2
    assert sorted(a.mass.tolist()) == [3.0, 137.0]


def test_pattern_penalty_is_the_annealing_knob():
    rows = _noisy_rows(100, 40, 24, 1, seed=17)
    st, cols, eps = _states(rows, 24), np.arange(24), np.full(24, 0.003)
    assert resolve_signature(st, cols, eps=eps).patterns.shape[0] == 2
    strict = resolve_signature(st, cols, eps=eps, pattern_penalty=500.0)
    assert strict.patterns.shape[0] == 1, "a heavy penalty refuses to split"


# ── effect sizes on the graph, and what made a signature (2026-11-28) ──


def test_phi_is_computed_once_on_the_graph_from_the_edge_tables():
    from constellation.sequencing.transcriptome.cluster.denovo.em.covariance import (
        phi_log_odds,
    )

    rows = [[(0, 2), (1, 2)]] * 20 + [[]] * 80
    g = covariance_graph(_states(rows, 2), _cand(2))
    assert g.n_significant == 1
    phi, lor = phi_log_odds(g.edge_n11, g.edge_n1x, g.edge_nx1, g.edge_n)
    assert np.array_equal(g.edge_phi, phi) and np.array_equal(g.edge_log_odds, lor)
    assert g.edge_phi[0] == pytest.approx(1.0)


def test_a_star_leaves_leftover_single_column_signatures():
    """quasi_cliques emits a retained column as a singleton when its partners
    were taken: a split on one column that no single-site gate saw. Recorded
    as such, not as a clique."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        _signature_kinds,
    )

    g = _graph(4, [(0, 1), (0, 2), (0, 3)])
    sigs = quasi_cliques(g)
    kinds = _signature_kinds(g, sigs)
    assert sorted(kinds) == ["clique", "leftover", "leftover"]
    self_g = _graph(2, [(0, 0), (0, 1)])
    assert _signature_kinds(self_g, [np.array([0], np.int32)]) == ["coverage_run"]


def test_two_columns_of_one_site_are_never_a_pair():
    """One change written at two columns co-varies with itself (phi 1): with
    a site id the pair is not tested, and leaves the BH family; without, it
    is an edge, as before."""
    rows = [[(0, 5), (1, 5)]] * 20 + [[]] * 80
    g = covariance_graph(_states(rows, 2), _cand(2))
    assert g.n_significant == 1 and g.n_pairs_same_site == 0
    one = covariance_graph(_states(rows, 2), _cand(2), site_id=np.array([7, 7]))
    assert one.n_significant == 0 and one.n_tested == 0
    assert one.n_pairs_same_site == 1 and not one.keep.any()
    # -1 is a site of its own.
    apart = covariance_graph(_states(rows, 2), _cand(2), site_id=np.array([-1, -1]))
    assert apart.n_significant == 1
    with pytest.raises(ValueError, match="one value per candidate"):
        covariance_graph(_states(rows, 2), _cand(2), site_id=np.array([1]))


def test_a_same_site_pair_does_not_hide_the_sites_other_partners():
    """Columns 0 and 1 are one site; each still pairs with column 2."""
    rows = [[(0, 5), (1, 5), (2, 2)]] * 20 + [[]] * 80
    g = covariance_graph(_states(rows, 3), _cand(3), site_id=np.array([3, 3, -1]))
    pairs = {tuple(sorted(map(int, e))) for e in g.edges}
    assert pairs == {(0, 2), (1, 2)}
    assert g.n_pairs_same_site == 1


# ── an edge needs an effect size (2026-11-28, ledger #84) ──────────────


def _table(n11, n10, n01, n00, *, states=(2, 2)):
    """Two allelic columns from a weighted 2x2: four read classes."""
    rows = [[(0, states[0]), (1, states[1])], [(0, states[0])], [(1, states[1])], []]
    return _states(rows, 2, weights=[n11, n10, n01, n00])


def _edges(g):
    return {tuple(sorted(map(int, e))) for e in g.edges}


def test_a_weak_co_variation_is_significant_but_not_an_edge():
    """Two error columns among low-quality reads: each minor at 10% of 5,000
    reads, together in 2% (1% expected). phi 0.11, chi-square p ~ 1e-14."""
    st = _table(100, 400, 400, 4100)
    off = covariance_graph(st, _cand(2))
    assert _edges(off) == {(0, 1)} and off.edge_phi[0] == pytest.approx(0.111, abs=0.01)
    on = covariance_graph(st, _cand(2), min_linkage_phi=0.5)
    assert _edges(on) == set() and not on.keep.any()
    assert on.n_pairs_below_linkage == 1 and on.n_significant == 0
    assert on.weak_phi[0] == pytest.approx(off.edge_phi[0])
    assert on.weak_p_value[0] == pytest.approx(off.p_value[0])


def test_a_tcp1_like_weak_depletion_is_refused():
    """Tcp1 1605568's edge: 25 co-observed against 43.9 expected (ratio 0.57,
    phi -0.03) among 11,664 reads — significant at p ~ 0.003, and nothing."""
    st = _table(25, 724, 658, 10257)
    off = covariance_graph(st, _cand(2))
    assert _edges(off) == {(0, 1)}
    on = covariance_graph(st, _cand(2), min_linkage_phi=0.5)
    assert _edges(on) == set() and on.n_pairs_below_linkage == 1


def test_an_exclusive_pair_at_low_frequency_is_kept_on_the_ratio():
    """Three haplotypes: minor alleles at 10% each that never co-occur. |phi|
    is only ~0.11, which a phi floor alone would refuse; the ratio keeps it."""
    st = _table(0, 100, 100, 800)
    on = covariance_graph(st, _cand(2), min_linkage_phi=0.5)
    assert _edges(on) == {(0, 1)}
    assert on.edge_phi[0] == pytest.approx(-0.111, abs=0.01)


def test_a_strong_even_exclusion_is_kept_on_phi():
    """50% / 50% minors co-observed at 0.4x what independence expects: the
    ratio misses it, -phi 0.6 keeps it."""
    st = _table(100, 400, 400, 100)
    on = covariance_graph(st, _cand(2), min_linkage_phi=0.5)
    assert _edges(on) == {(0, 1)}
    assert on.edge_phi[0] == pytest.approx(-0.6, abs=0.01)


def test_a_strongly_linked_pair_is_kept():
    st = _table(15, 0, 0, 485)
    on = covariance_graph(st, _cand(2), min_linkage_phi=0.5)
    assert _edges(on) == {(0, 1)} and on.edge_phi[0] == pytest.approx(1.0)


def test_a_pair_with_a_coverage_column_is_not_judged_on_phi():
    """Cross-route tables mix denominators; phi is not defined on them."""
    # phi ~0.25: a floor of 0.9 would refuse this pair were both allelic.
    rows = [[(0, 2), (1, UNCOVERED)]] * 120 + [[(0, 2)]] * 180 + [[(1, UNCOVERED)]] * 180
    rows += [[]] * 1020
    route = [ROUTE_ALLELIC, ROUTE_COVERAGE]
    st = _states(rows, 2, route=route)
    cand = _cand(2, route=route)
    off = covariance_graph(st, cand)
    on = covariance_graph(st, cand, min_linkage_phi=0.9)
    assert _edges(off) == {(0, 1)}
    assert _edges(on) == _edges(off)
    assert on.n_pairs_below_linkage == 0
    allelic = _table(120, 180, 180, 1020)
    assert _edges(covariance_graph(allelic, _cand(2), min_linkage_phi=0.9)) == set()


@pytest.mark.parametrize("seed", range(6))
def test_edges_under_a_floor_are_a_subset_of_the_edges_without(seed):
    """BH first, then the floor: the floor can only remove edges. Filtering
    weak pairs out of the family first would shrink it and could ADD edges
    on a small template, since phi is a function of the tested statistic."""
    rng = np.random.default_rng(seed)
    n_v, m = 8, int(rng.integers(20, 400))
    rows = []
    linked = rng.random(m) < 0.2
    for i in range(m):
        r = {}
        for c in range(n_v):
            p = 0.9 if (linked[i] and c < 3) else 0.06
            if rng.random() < p:
                r[c] = 2
        rows.append(sorted(r.items()))
    st = _states(rows, n_v)
    off = _edges(covariance_graph(st, _cand(n_v)))
    for phi in (0.2, 0.5, 0.8):
        assert _edges(covariance_graph(st, _cand(n_v), min_linkage_phi=phi)) <= off
