"""Covariance over candidate columns: which of them earn a node, and how
reads partition across the ones that do.

The organising principle was that **a column earns a node only by co-varying
with another column**, which was to kill the homopolymers with no special
case: a systematic 22% indel at a 5-G run passes candidacy easily and then
covaries with nothing. Measured on em_261125 (2026-11-28, ledger #84 / #85;
docs/plans/em-split-evidence.md) both halves failed. A homopolymer DOES
co-vary — with itself: one length change is written at two columns of one
run, and they are perfectly linked, so homopolymer-only splits were 44% of
every round's. And the stated cost was large: a genotype-perfect allele
alone in its template was never sorted. So now:

* a site is not a column — two gap columns of one run are one site and never
  a pair (``site_id``);
* an edge needs an effect size as well as a significant p-value
  (``min_linkage_phi``), judged after BH;
* homopolymer length alone never distinguishes a pattern, and children that
  differ only in run length are one node (:mod:`.mstep`);
* a site with no partner can still split, on a frequent minor allele (the
  single-site route) or on a share that differs between samples (the sample
  route, :func:`sample_heterogeneity`), resolved two-state
  (:func:`resolve_site`).

Written against plain arrays in ``(candidate index, read index)`` space only:
no :class:`ConsensusResult`, no ``MemberSpec``, no ORFs, no edlib. The clique
and assignment behaviour is then provable on hand-built inputs rather than
asserted through an end-to-end fixture.

Three things here are **not** what the spec assumed, each because it was
measured:

1. **Coverage columns never earn an edge from another coverage column.** A
   read's coverage is an interval, so "uncovered at u" and "uncovered at v"
   are both implied by "this read ended before min(u, v)": the two sets are
   *nested*, which is maximal association, not the independence §3f assumed.
   A 300-read degradation ramp tests at p = 9e-44 between columns 200 apart.
   No threshold separates a ramp from a start mode on that statistic, so the
   statistic is not used. Coverage evidence comes from the exact-identity
   clique instead — see 2 — and from cross-route edges with allelic columns,
   where the confound does not apply.
2. **A collapsed coverage representative is tested as a degenerate 2×2 on
   its delimiting boundary mass.** Run collapse is exact, so a representative
   standing for ``run_len ≥ 2`` columns is already a clique; what has to be
   judged is whether the boundary is real, and the evidence for "these reads
   start here" is the reads that start *there*, not the reads that happen to
   be absent downstream.
3. **Marginals are not free from the PWM.** §3d says both "only ``n_uv``
   needs the pass" and "test each pair on the co-covered 2×2". The PWM's
   marginals are over all reads covering each column separately, so using
   them inflates significance in a depth- and overlap-dependent way — and
   they differ most in exactly the coverage-variable case that matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from constellation.sequencing.transcriptome.cluster.denovo.em.columns import (
    ROUTE_ALLELIC,
    ROUTE_COVERAGE,
    CandidateSet,
)
from constellation.sequencing.transcriptome.cluster.denovo.variants import (
    benjamini_hochberg,
)


#: Read-state alphabet. ``MAJOR`` is the implicit default and never stored.
MAJOR = 0
#: A base or gap allele ``a ∈ [0, 4]`` is stored as ``a + 1``.
GAP_STATE = 5  # the gap allele, stored as 4 + 1
UNCOVERED = 6  # observed *as* a state, at coverage columns only
UNOBSERVED = -1  # missing data: contributes exactly 0 to every score


@dataclass(frozen=True, slots=True)
class ReadStates:
    """Sparse per-read state over ``V`` candidate columns.

    Only departures from ``MAJOR`` are stored, and only where the read
    *observes* the column: covered, or — at a coverage column — anywhere at
    all, since "this read is not here" is the signal that route selected for.
    """

    ptr: np.ndarray  # (M+1,) int64
    v: np.ndarray  # (nnz,) int32 — candidate index
    state: np.ndarray  # (nnz,) int8
    obs_lo: np.ndarray  # (M,) int32 — first candidate index the read covers
    obs_hi: np.ndarray  # (M,) int32 — one past the last
    weight: np.ndarray  # (M,) float64
    is_coverage: np.ndarray  # (V,) bool — uncovered is a STATE at these
    n_members: int
    n_candidates: int

    @property
    def total_weight(self) -> float:
        return float(self.weight.sum())


@dataclass(frozen=True, slots=True)
class CovarianceGraph:
    """Significant covariance edges and the columns they retain."""

    edges: np.ndarray  # (E, 2) int32 — u ≤ v; u == v is a collapsed-run self-edge
    p_value: np.ndarray  # (E,) float64
    keep: np.ndarray  # (V,) bool
    q_cut: float
    n_pairs_seen: int  # pairs with any co-occurrence at all
    n_tested: int  # size of the BH family
    n_significant: int
    n_columns_dropped: int  # lowest-effect columns dropped to fit the budget
    sum_k2: int  # Sigma k_i^2 actually spent by the co-occurrence pass
    # The 2x2 each significant edge was tested on, edge-aligned and weighted:
    # co-observed non-major at both (n11), non-major at u (n1x) and at v
    # (nx1) among reads observing both, and those reads' weight (n). NaN on a
    # self-edge, which is judged on boundary mass, not a table. Kept for the
    # M-step's evidence: a p-value conflates depth with association, and
    # these are what an effect size is computed from.
    edge_n11: np.ndarray = field(default_factory=lambda: np.zeros(0))
    edge_n1x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    edge_nx1: np.ndarray = field(default_factory=lambda: np.zeros(0))
    edge_n: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # (V,) False where the budget dropped the column from the pass.
    budget_kept: np.ndarray | None = None
    # Effect sizes of each edge's 2x2, edge-aligned (NaN on a self-edge):
    # the phi coefficient, signed (+ co-occurring, - exclusive), and the
    # Haldane-corrected log odds ratio. Computed here, once, by
    # :func:`phi_log_odds`; the evidence tables read them.
    edge_phi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    edge_log_odds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Co-occurring pairs never tested because both columns are one site
    # (``site_id``): not evidence of two variants, and not in the BH family.
    n_pairs_same_site: int = 0
    # BH-significant pairs refused for a weak effect (``min_linkage_phi``):
    # their endpoints, p-values, 2x2s and effect sizes, kept so the evidence
    # can show what the floor refused. Not edges; nothing retains a column
    # through them.
    weak_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    weak_p_value: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weak_n11: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weak_n1x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weak_nx1: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weak_n: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weak_phi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    weak_log_odds: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_pairs_below_linkage(self) -> int:
        return int(self.weak_edges.shape[0])


def phi_log_odds(
    n11: np.ndarray, n1x: np.ndarray, nx1: np.ndarray, n: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(phi, log_odds)`` of many weighted 2x2 tables.

    ``n11`` co-observed non-major at both columns, ``n1x`` / ``nx1`` non-major
    at each, ``n`` the weight observing both. ``phi`` is the signed phi
    coefficient (NaN where a margin is empty); the log odds ratio is
    Haldane-corrected (0.5 in every cell). A p-value conflates depth with
    association; these are the effect sizes.
    """
    n10 = n1x - n11
    n01 = nx1 - n11
    n00 = n - n1x - nx1 + n11
    with np.errstate(invalid="ignore", divide="ignore"):
        den = np.sqrt(n1x * (n - n1x) * nx1 * (n - nx1))
        phi = np.where(den > 0, (n11 * n00 - n10 * n01) / den, np.nan)
        lor = np.log(((n11 + 0.5) * (n00 + 0.5)) / ((n10 + 0.5) * (n01 + 0.5)))
    return phi, lor


def read_states(events, cand: CandidateSet, weight: np.ndarray) -> ReadStates:
    """Project :class:`AlleleEvents` onto the candidate set's state alphabet.

    An uncovered entry becomes a *state* at a **pure**-coverage column and
    *missing data* everywhere else. That split is the direct fix for the 28.1%
    of round-6 nodes (1.24M reads) that differed from their major only at
    uncovered positions: there, missing data was a symbol everywhere, so a
    read that said nothing manufactured a species. Here it can only speak at a
    column selected *because* coverage varies there.

    "Pure" is load-bearing, and was measured. A column admitted by both routes
    already carries the coverage fact through the collapsed pure-coverage
    representative of the same block, so letting it speak again makes a read
    outside a block report "I am not here" once per column of every other
    block. On a 12 kb six-gene fused template that is 85 states per read
    instead of ~21 — past the old per-read state cap for **every** read, which
    silently emptied the whole co-occurrence pass and left the within-block
    allelic splits undetected. The redundancy, not the cap, was the bug.
    """
    v_cols = np.asarray(cand.columns, dtype=np.int64)
    route = np.asarray(cand.route)
    is_cov = ((route & ROUTE_COVERAGE) != 0) & ((route & ROUTE_ALLELIC) == 0)
    m = int(events.n_members)

    lo = np.searchsorted(v_cols, events.span_lo, side="left").astype(np.int32)
    hi = np.searchsorted(v_cols, events.span_hi, side="left").astype(np.int32)

    rows_v: list[np.ndarray] = []
    rows_s: list[np.ndarray] = []
    counts = np.zeros(m, dtype=np.int64)
    for i in range(m):
        a, b = events.nm_ptr[i], events.nm_ptr[i + 1]
        nm_v = events.nm_v[a:b]
        nm_s = (events.nm_allele[a:b] + 1).astype(np.int8)
        c, d = events.uc_ptr[i], events.uc_ptr[i + 1]
        uc_v = events.uc_v[c:d]
        # The allele reader writes -1 for two different things: a column
        # outside the read's alignment span, and an ambiguous base INSIDE it.
        # Only the first is absence. Without the span test an internal N made
        # a read say "I am not here" at a coverage column while it demonstrably
        # was, which is evidence for a coverage split manufactured out of a
        # basecall. An in-span ambiguity at a coverage column is therefore
        # simply presence (MAJOR).
        outside = (uc_v < lo[i]) | (uc_v >= hi[i])
        uc_v = uc_v[is_cov[uc_v] & outside]  # pure-coverage, genuinely absent
        vv = np.concatenate([nm_v, uc_v])
        ss = np.concatenate([nm_s, np.full(uc_v.shape[0], UNCOVERED, np.int8)])
        order = np.argsort(vv, kind="stable")
        rows_v.append(vv[order].astype(np.int32))
        rows_s.append(ss[order])
        counts[i] = vv.shape[0]

    ptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    return ReadStates(
        ptr=ptr,
        v=(np.concatenate(rows_v) if rows_v else np.zeros(0, np.int32)),
        state=(np.concatenate(rows_s) if rows_s else np.zeros(0, np.int8)),
        obs_lo=lo,
        obs_hi=hi,
        weight=np.asarray(weight, dtype=np.float64),
        is_coverage=is_cov,
        n_members=m,
        n_candidates=int(v_cols.shape[0]),
    )


def _cooccurrence(
    states: ReadStates,
    active: np.ndarray,
    pure_cov: np.ndarray,
    column_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """``(n11, deg_w, budget)`` over the ``active`` reads.

    ``n11`` is ``Aᵀ·diag(w)·A`` over the sparse non-major indicator, which
    touches only pairs that actually co-occur and never the ``V²`` that do
    not. The pure-coverage × pure-coverage block is **never computed**, not
    merely discarded: those pairs are not testable (see the module docstring),
    and on a degradation ramp — where every candidate is a pure-coverage
    column — skipping it takes the co-occurrence budget from 257,273 to 0 on
    the 300-read synthetic fixture, rather than spending it to test nothing.

    The caller passes ONE ``active`` mask and uses it for the observation
    tables and the total weight as well. An earlier version censored reads
    here by their state count while the marginals and the denominator kept
    them, so the numerator and the population it was compared against were
    different sets: an exactly independent pair came back at p = 4e-88 under
    the default cap, through the depletion tail, because ``n11`` was missing
    reads the marginals still counted.

    ``column_mask`` is the honest form of that control. Censoring a read by
    how many states it carries is censoring on the thing being measured;
    dropping the lowest-effect *columns* costs resolution but leaves every
    read's contribution comparable.
    """
    from scipy import sparse

    s_ptr, w = states.ptr, states.weight
    n_v = states.n_candidates
    rows = np.flatnonzero(active)
    n11 = np.zeros((n_v, n_v), dtype=np.float64)
    deg_w = np.zeros(n_v, dtype=np.float64)
    if rows.size == 0 or n_v == 0:
        return n11, deg_w, 0

    gather = np.concatenate([np.arange(s_ptr[i], s_ptr[i + 1]) for i in rows])
    if gather.size == 0:
        return n11, deg_w, 0
    k = (s_ptr[1:] - s_ptr[:-1]).astype(np.int64)
    col = states.v[gather].astype(np.int64)
    row = np.repeat(np.arange(rows.shape[0]), k[rows])
    ww = np.repeat(w[rows], k[rows])
    deg_w = np.bincount(col, weights=ww, minlength=n_v)

    shape = (rows.shape[0], n_v)
    a_ind = sparse.csr_matrix((np.ones(col.shape[0]), (row, col)), shape=shape)
    a_w = sparse.csr_matrix((ww, (row, col)), shape=shape)

    oth = np.flatnonzero(~pure_cov & column_mask)
    pcv = np.flatnonzero(pure_cov & column_mask)
    k_oth = np.bincount(
        row, weights=(~pure_cov & column_mask)[col], minlength=rows.shape[0]
    )
    k_pc = np.bincount(
        row, weights=(pure_cov & column_mask)[col], minlength=rows.shape[0]
    )
    budget = int((k_oth**2).sum() + (k_pc * k_oth).sum())
    if oth.size:
        blk = (a_ind[:, oth].T @ a_w[:, oth]).toarray()
        n11[np.ix_(oth, oth)] = blk
        if pcv.size:
            cross = (a_ind[:, pcv].T @ a_w[:, oth]).toarray()
            n11[np.ix_(pcv, oth)] = cross
            n11[np.ix_(oth, pcv)] = cross.T
    np.fill_diagonal(n11, 0.0)
    return n11, deg_w, budget


def _fit_budget(
    states: ReadStates,
    pure_cov: np.ndarray,
    effect: np.ndarray,
    max_budget: float,
) -> tuple[np.ndarray, int, int]:
    """Largest set of columns whose co-occurrence pass fits ``max_budget``.

    Binary search on how many of the highest-effect columns to keep, scoring
    each candidate set by the ``Σ kᵢ²`` it would actually cost. Effect size is
    the ranking because p-value ranking fills a budget with homopolymers —
    significance grows with depth and says nothing about how much of the
    template disagrees.
    """
    n_v = states.n_candidates
    all_on = np.ones(n_v, dtype=bool)
    if n_v == 0 or states.v.size == 0:
        return all_on, 0, 0

    k = (states.ptr[1:] - states.ptr[:-1]).astype(np.int64)
    row = np.repeat(np.arange(states.n_members), k)
    col = states.v.astype(np.int64)

    def cost(mask: np.ndarray) -> int:
        oth = mask & ~pure_cov
        k_oth = np.bincount(row, weights=oth[col], minlength=states.n_members)
        k_pc = np.bincount(
            row, weights=(mask & pure_cov)[col], minlength=states.n_members
        )
        return int((k_oth**2).sum() + (k_pc * k_oth).sum())

    full = cost(all_on)
    if full <= max_budget:
        return all_on, 0, full

    order = np.argsort(-np.asarray(effect, dtype=np.float64), kind="stable")
    lo, hi, best = 0, n_v, None
    while lo <= hi:
        mid = (lo + hi) // 2
        mask = np.zeros(n_v, dtype=bool)
        mask[order[:mid]] = True
        c = cost(mask)
        if c <= max_budget:
            best, lo = (mask, c), mid + 1
        else:
            hi = mid - 1
    if best is None:
        best = (np.zeros(n_v, dtype=bool), 0)
    return best[0], int(n_v - best[0].sum()), best[1]


def _observation_tables(
    states: ReadStates, active: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(D, A)``.

    ``D[u, v]`` (u ≤ v) is the weight of reads covering both allelic columns
    ``u`` and ``v``; ``D[v, v]`` is the weight covering ``v`` alone.
    ``A[u, v]`` is the weight of reads **non-major at u** that cover ``v``.

    Both are dominance counts over the reads' covered candidate intervals, not
    PWM marginals. The 2-D histogram is ``(V+1)²`` — 2 MB at the 512-column
    cap — so a prefix-in-``a`` / suffix-in-``b`` cumsum turns every pair query
    into one lookup.
    """
    n_v = states.n_candidates
    rows = np.flatnonzero(active)
    lo = np.clip(states.obs_lo[rows], 0, n_v).astype(np.int64)
    hi = np.clip(states.obs_hi[rows], 0, n_v).astype(np.int64)
    w = states.weight[rows]

    h = np.bincount(
        lo * (n_v + 1) + hi, weights=w, minlength=(n_v + 1) * (n_v + 1)
    ).reshape(n_v + 1, n_v + 1)
    c = np.cumsum(h, axis=0)  # Σ_{a ≤ u}
    r = np.cumsum(c[:, ::-1], axis=1)[:, ::-1]  # Σ_{b ≥ ·}
    d = r[:n_v, 1:]  # D[u, v] = Σ_{a ≤ u} Σ_{b ≥ v+1}

    # A: one difference array per column u over its non-major reads' spans,
    # accumulated as a single pair of bincounts over (u, span endpoint).
    s_ptr = states.ptr
    counts = (s_ptr[1:] - s_ptr[:-1])[rows]
    gather = (
        np.concatenate([np.arange(s_ptr[i], s_ptr[i + 1]) for i in rows]).astype(
            np.int64
        )
        if rows.size and counts.sum()
        else np.zeros(0, np.int64)
    )
    flat_u = states.v[gather].astype(np.int64)
    width = n_v + 2
    keys_lo = flat_u * width + np.repeat(lo, counts)
    keys_hi = flat_u * width + np.repeat(hi, counts)
    rep_w = np.repeat(w, counts)
    diff = np.bincount(keys_lo, weights=rep_w, minlength=n_v * width) - np.bincount(
        keys_hi, weights=rep_w, minlength=n_v * width
    )
    a_tab = np.cumsum(diff.reshape(n_v, width), axis=1)[:, :n_v]
    return d, a_tab


def _pair_pvalues(
    n11: np.ndarray,
    n1x: np.ndarray,
    nx1: np.ndarray,
    n: np.ndarray,
    *,
    min_expected: float = 5.0,
    max_exact: int = 20_000,
) -> np.ndarray:
    """Two-sided p-values for many 2×2 tables: chi-square where its
    approximation holds, exact hypergeometric where it does not.

    An earlier draft used chi-square everywhere and declared any table with an
    expected cell below 5 *untested*, "the conservative direction". Measured,
    that is not conservative, it is disabling: the expected co-occurrence cell
    is ``k²/n``, so requiring it to reach 5 demands ``k ≥ √(5n)`` — 51 reads of
    520, 316 of 20,000. It rejects precisely the low-frequency linked
    proteoform the pipeline exists to preserve, and only those.

    The fix is not to test those tables with the wrong distribution but to
    test them with the right one. The split also pays for itself: the exact
    test costs ~51 µs per pair, so at the 512-column cap testing every pair
    exactly is ~6.7 s **per template**, while chi-square is a vectorized
    microsecond. Small-cell tables are the sparse co-occurring ones — bounded
    by the co-occurrence budget, 35 of 36 on the synthetic fused fixture —
    so the exact path stays small by construction, with ``max_exact`` as a
    backstop that keeps the most extreme tables and leaves the rest untested.
    """
    e11 = n1x * nx1 / n
    e10 = n1x * (n - nx1) / n
    e01 = (n - n1x) * nx1 / n
    e00 = (n - n1x) * (n - nx1) / n
    valid = (n > 0) & (n1x > 0) & (nx1 > 0) & (n1x < n) & (nx1 < n)
    big = valid & (
        (e11 >= min_expected)
        & (e10 >= min_expected)
        & (e01 >= min_expected)
        & (e00 >= min_expected)
    )
    out = np.ones(n.shape[0], dtype=np.float64)
    if big.any():
        from scipy import stats

        n10 = n1x[big] - n11[big]
        n01 = nx1[big] - n11[big]
        n00 = n[big] - n1x[big] - nx1[big] + n11[big]
        num = np.maximum(np.abs(n11[big] * n00 - n10 * n01) - n[big] / 2.0, 0.0) ** 2
        den = n1x[big] * (n[big] - n1x[big]) * nx1[big] * (n[big] - nx1[big])
        out[big] = stats.chi2.sf(n[big] * num / den, 1)

    small = np.flatnonzero(valid & ~big)
    if small.size > max_exact:
        extreme = np.abs(n11[small] - e11[small])
        small = small[np.argsort(-extreme, kind="stable")[:max_exact]]
    if small.size:
        out[small] = _fisher_sf(n11[small], n1x[small], nx1[small], n[small])
    return out


def _fisher_sf(
    n11: np.ndarray, n1x: np.ndarray, nx1: np.ndarray, n: np.ndarray
) -> np.ndarray:
    """Two-sided Fisher exact p-values for many 2×2 tables at once.

    ``scipy.stats.hypergeom.sf`` **is** the one-sided Fisher test and it is a
    vectorized ufunc, so this never becomes the scalar
    ``scipy.stats.fisher_exact`` in a hot row loop — pitfall #1 in the module
    guide, and at 10k pairs per template it would dominate the M-step.

    The test is **two-sided**, because depletion is evidence too. Measured on
    the synthetic fused template: gene A's columns and gene B's columns encode
    the same read partition from opposite sides, so a read non-major at one is
    never non-major at the other and their co-occurrence is exactly zero. A
    one-sided test finds no edge, the two column sets become two separate
    signatures, and the state-tuple product then re-splits the template along
    a partition it had already made — emitting a spurious node for every
    disagreement between two descriptions of the same thing.

    Weights are read multiplicities, so they are rounded to integers here.
    """
    from scipy import stats

    nn = np.rint(n).astype(np.int64)
    a = np.rint(n1x).astype(np.int64)
    b = np.rint(nx1).astype(np.int64)
    k = np.rint(n11).astype(np.int64)
    ok = (nn > 0) & (a > 0) & (b > 0) & (a <= nn) & (b <= nn)
    out = np.ones(nn.shape[0], dtype=np.float64)
    if ok.any():
        upper = stats.hypergeom.sf(k[ok] - 1, nn[ok], a[ok], b[ok])
        lower = stats.hypergeom.cdf(k[ok], nn[ok], a[ok], b[ok])
        out[ok] = np.clip(2.0 * np.minimum(upper, lower), 0.0, 1.0)
    return out


def _mode_sf(mass: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Is this boundary a *mode*, or what a locally uniform spread would give?

    A collapsed coverage representative does not pose a question about
    association — run collapse already proved its columns are identical. The
    question is whether the boundary delimiting it is real, and the thing that
    separates an alternative transcription start from a degradation ramp is
    not mass and not fraction (measured, a ramp's boundaries carry 10% of the
    template each once endpoints are clustered) but *concentration*: a ramp
    scatters endpoints evenly across its support, a mode piles them at one
    position. So the null is "endpoints are uniform within ±``local_window``"
    and the statistic is a Poisson upper tail against that local density.
    """
    from scipy import stats

    lam = np.maximum(np.asarray(expected, dtype=np.float64), 1e-9)
    return stats.poisson.sf(np.rint(mass).astype(np.int64) - 1, lam)


def covariance_graph(
    states: ReadStates,
    cand: CandidateSet,
    *,
    q_edge: float = 0.01,
    min_n11: float = 3.0,
    min_mode_mass: float = 3.0,
    max_cooccurrence_budget: float = 2e8,
    site_id: np.ndarray | None = None,
    min_linkage_phi: float = 0.0,
    depletion_max_ratio: float = 0.25,
) -> CovarianceGraph:
    """Test every co-occurring candidate pair and retain what earns an edge.

    ``site_id`` (``(V,)`` int, optional) names the site each candidate is a
    column of, ``-1`` for a site of its own. Two candidates of one site are
    never tested as a pair: one change written at two columns co-varies with
    itself perfectly, and a site's shorter and longer alleles at its two
    columns exclude each other perfectly, and neither is evidence of two
    variants (2026-11-28, ledger #84: one homopolymer run counted twice was
    95% of the run's homopolymer-only splits). Such pairs leave the BH family
    as well — a structural exclusion, decided before any count is looked at,
    like the eligible family of candidacy — and are counted
    (``n_pairs_same_site``). What a site is stays the caller's business.

    ``min_linkage_phi`` (``> 0`` to apply) asks an edge for an effect, not
    only a p-value, which grows with depth (2026-11-28, ledger #84: a weak
    co-variation of two homopolymers among low-quality reads, phi 0.1–0.3, is
    significant at a few thousand reads). It applies after BH, over the
    family tested today, so the edges are always a subset of the edges without
    it: phi is a function of the same 2x2 as the test statistic (chi² = n·phi²),
    and dropping weak pairs from the family first would select on the
    statistic and could ADD edges on a small template. Allelic pairs only: a
    pair with a coverage column is tested on another observation model, and
    self-edges are judged on boundary mass. A co-occurring pair needs
    ``phi >= min_linkage_phi``. A depleted pair — evidence that two minor
    alleles sit on different molecules — needs its co-occurrence at most
    ``depletion_max_ratio`` of what independence expects, or
    ``-phi >= min_linkage_phi``: an exclusive pair at low frequency has a
    small |phi| (about -0.11 at 10% / 10%), which a phi floor alone would
    refuse, and a strong 50/50 exclusion must not fail on the ratio. The
    refused pairs are kept on the graph (``weak_*``) and counted.

    The co-occurrence pass costs ``Σ kᵢ²``, and on a template with many
    allelic columns that can run away. The control is ``max_cooccurrence_
    budget``, which drops the **lowest-effect columns** until the projected
    cost fits — never reads. Censoring a read by how many states it carries
    censors on the thing being measured, and doing it inconsistently (numerator
    without those reads, marginals with them) made an exactly independent pair
    significant at p = 4e-88. Dropping columns costs resolution, is already the
    ranking ``max_candidate_columns`` uses, and leaves every read comparable.
    """
    n_v = states.n_candidates
    route = np.asarray(cand.route)
    is_all = (route & ROUTE_ALLELIC).astype(bool)
    # A dual-route column speaks only through its allele here; its coverage
    # half is already carried by the block's collapsed pure-coverage
    # representative. `is_cov` therefore means "uncovered is a state", which
    # is what both the observation counts and `read_states` use.
    pure_cov = ((route & ROUTE_COVERAGE) != 0) & ~is_all
    is_cov = pure_cov
    active = np.ones(states.n_members, dtype=bool)
    column_mask, n_budget_dropped, sum_k2 = _fit_budget(
        states, pure_cov, np.asarray(cand.effect), max_cooccurrence_budget
    )

    n11, deg_w, sum_k2 = _cooccurrence(states, active, pure_cov, column_mask)
    d_tab, a_tab = _observation_tables(states, active)
    total_w = float(states.weight[active].sum())

    uu, vv = np.triu_indices(n_v, 1)
    # "Observes" means covered at an allelic column and unconditional at a
    # coverage column, so the co-observed set is an intersection of the two.
    k11 = n11[uu, vv]
    n1x = np.where(is_cov[vv], deg_w[uu], a_tab[uu, vv])
    nx1 = np.where(is_cov[uu], deg_w[vv], a_tab[vv, uu])
    n_obs = np.where(
        is_cov[uu] & is_cov[vv],
        total_w,
        np.where(
            is_cov[uu],
            d_tab[vv, vv],
            np.where(is_cov[vv], d_tab[uu, uu], d_tab[uu, vv]),
        ),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        expect = np.where(n_obs > 0, n1x * nx1 / np.maximum(n_obs, 1e-12), 0.0)
    # Either tail is evidence, so a pair qualifies on observed co-occurrence
    # OR on having enough expected co-occurrence for its absence to mean
    # something. A pair of pure-coverage columns is excluded outright, not
    # thresholded: coverage is an interval, so nested uncovered sets make the
    # test significant whether or not anything latent is there.
    seen = (k11 >= min_n11) | (expect >= min_n11)
    seen &= ~(pure_cov[uu] & pure_cov[vv])
    # A column the budget dropped has no computed co-occurrence, so admitting
    # it here would read n11 = 0 and fire the DEPLETION tail — the same defect
    # the budget control replaced, wearing a different hat. Dropped means
    # dropped: not counted, and not tested against.
    seen &= column_mask[uu] & column_mask[vv]
    n_same_site = 0
    if site_id is not None:
        sid = np.asarray(site_id, dtype=np.int64)
        if sid.shape != (n_v,):
            raise ValueError(f"site_id must have one value per candidate ({n_v})")
        same = (sid[uu] >= 0) & (sid[uu] == sid[vv])
        n_same_site = int((seen & same).sum())
        seen &= ~same
    uu, vv = uu[seen], vv[seen]
    n_pairs_seen = int(seen.sum())

    if uu.size:
        p_pair = _pair_pvalues(k11[seen], n1x[seen], nx1[seen], n_obs[seen])
        tested_p = np.ones(p_pair.shape[0], dtype=bool)
    else:
        p_pair = np.zeros(0)
        tested_p = np.zeros(0, dtype=bool)

    # Collapsed coverage runs: the representative already stands for a clique
    # of perfectly correlated columns, so what is judged is whether the
    # boundary delimiting it is real. k is the DELIMITING BOUNDARY MASS, not
    # the cumulative uncovered mass — a ramp accumulates the latter out of
    # boundaries carrying one read each.
    self_v = np.flatnonzero(pure_cov & (np.asarray(cand.run_len) >= 2))
    if self_v.size:
        k = np.asarray(cand.boundary_mass, dtype=np.float64)[self_v]
        p_self = _mode_sf(k, np.asarray(cand.boundary_expected)[self_v])
        tested_s = k >= min_mode_mass
    else:
        p_self = np.zeros(0)
        tested_s = np.zeros(0, dtype=bool)

    pvals = np.concatenate([p_pair, p_self])
    tested = np.concatenate([tested_p, tested_s])
    eu = np.concatenate([uu, self_v]).astype(np.int32)
    ev = np.concatenate([vv, self_v]).astype(np.int32)

    keep = np.zeros(n_v, dtype=bool)
    t_idx = np.flatnonzero(tested)
    if t_idx.size == 0:
        return CovarianceGraph(
            edges=np.zeros((0, 2), np.int32),
            p_value=np.zeros(0),
            keep=keep,
            q_cut=-1.0,
            n_pairs_seen=n_pairs_seen,
            n_tested=0,
            n_significant=0,
            n_columns_dropped=n_budget_dropped,
            sum_k2=sum_k2,
            budget_kept=column_mask.copy(),
            n_pairs_same_site=n_same_site,
        )
    p = pvals[t_idx]
    sig, q_cut = benjamini_hochberg(p, q_edge)
    hit = t_idx[sig]
    p_hit = p[sig]
    # Pair tables, edge-aligned: candidate edges 0..n_pair-1 are the seen
    # pairs, the rest self-edges with no table.
    n_pair = int(uu.size)
    pair = hit < n_pair
    counts = []
    for full in (k11, n1x, nx1, n_obs):
        col = np.full(hit.size, np.nan, dtype=np.float64)
        col[pair] = np.asarray(full[seen], dtype=np.float64)[hit[pair]]
        counts.append(col)
    phi, lor = phi_log_odds(*counts)
    weak = np.zeros(hit.size, dtype=bool)
    if min_linkage_phi > 0 and pair.any():
        allelic_pair = np.zeros(hit.size, dtype=bool)
        allelic_pair[pair] = (~pure_cov[uu] & ~pure_cov[vv])[hit[pair]]
        c11, c1x, cx1, cn = counts
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = np.where(cn > 0, c1x * cx1 / np.maximum(cn, 1e-12), 0.0)
        co = c11 > expected
        strong = np.where(
            co,
            phi >= float(min_linkage_phi),
            (c11 <= float(depletion_max_ratio) * expected) | (-phi >= float(min_linkage_phi)),
        )
        weak = allelic_pair & ~(strong & np.isfinite(phi))
    kept_e = ~weak
    keep[eu[hit[kept_e]]] = True
    keep[ev[hit[kept_e]]] = True
    hk, hw = hit[kept_e], hit[weak]
    return CovarianceGraph(
        edges=np.stack([eu[hk], ev[hk]], axis=1),
        p_value=p_hit[kept_e],
        keep=keep,
        q_cut=q_cut,
        n_pairs_seen=n_pairs_seen,
        n_tested=int(t_idx.size),
        n_significant=int(hk.size),
        n_columns_dropped=n_budget_dropped,
        sum_k2=sum_k2,
        edge_n11=counts[0][kept_e],
        edge_n1x=counts[1][kept_e],
        edge_nx1=counts[2][kept_e],
        edge_n=counts[3][kept_e],
        budget_kept=column_mask.copy(),
        edge_phi=phi[kept_e],
        edge_log_odds=lor[kept_e],
        n_pairs_same_site=n_same_site,
        weak_edges=np.stack([eu[hw], ev[hw]], axis=1).astype(np.int32),
        weak_p_value=p_hit[weak],
        weak_n11=counts[0][weak],
        weak_n1x=counts[1][weak],
        weak_nx1=counts[2][weak],
        weak_n=counts[3][weak],
        weak_phi=phi[weak],
        weak_log_odds=lor[weak],
    )


def quasi_cliques(graph: CovarianceGraph, *, gamma: float = 0.6) -> list[np.ndarray]:
    """Partition each connected component into density-``γ`` quasi-cliques.

    Seed at the highest-degree node ordered by ``(degree desc, Σ −log10 p
    desc, index asc)``; grow by adding any ``v`` with
    ``|N(v) ∩ S| ≥ ⌈γ|S|⌉``, restarting the scan on each addition; emit;
    remove; repeat.

    Components alone are not enough — one spurious edge between two real
    splits merges them, which is the failure §3f names. Maximal cliques are
    the wrong target in the other direction: a single *missing* edge inside a
    real k-column split yields two overlapping maximal cliques where the
    answer is one signature, leaving a set-cover problem with no objective.
    Bron–Kerbosch is also exponential exactly on the fused-template hairballs
    where it would be needed. It is kept as a **test oracle** on small random
    graphs instead.

    The ordering is part of the contract: greedy is order-dependent, so a
    deterministic key is what makes the result reproducible across runs and
    worker counts.
    """
    n_v = graph.keep.shape[0]
    pair = graph.edges[graph.edges[:, 0] != graph.edges[:, 1]]
    adj = [set() for _ in range(n_v)]
    strength = np.zeros(n_v, dtype=np.float64)
    for (u, v), p in zip(pair, graph.p_value[graph.edges[:, 0] != graph.edges[:, 1]]):
        adj[u].add(int(v))
        adj[v].add(int(u))
        s = -np.log10(max(float(p), 1e-300))
        strength[u] += s
        strength[v] += s

    out: list[np.ndarray] = []
    for comp in _components(adj, graph.keep):
        remaining = set(comp)
        while remaining:
            order = sorted(
                remaining,
                key=lambda x: (-len(adj[x] & remaining), -strength[x], x),
            )
            # Seed with an EDGE, not a node. At |S| = 1 the growth rule admits
            # any neighbour (⌈γ·1⌉ = 1), so a node-seeded greedy will happily
            # pick a spurious bridge and then stall at size 2 — which splits
            # the two real cliques it was supposed to keep apart. Choosing the
            # neighbour with the most common neighbours starts inside a dense
            # region instead: a bridge edge has zero triangles, a clique edge
            # has |C| − 2.
            head = order[0]
            nbrs = adj[head] & remaining
            s_set = {head}
            if nbrs:
                s_set.add(
                    min(nbrs, key=lambda y: (-len(adj[head] & adj[y] & remaining), y))
                )
            grew = True
            while grew:
                grew = False
                for x in order:
                    if x in s_set:
                        continue
                    need = int(np.ceil(gamma * len(s_set)))
                    if len(adj[x] & s_set) >= need:
                        s_set.add(x)
                        grew = True
                        break
            out.append(np.array(sorted(s_set), dtype=np.int32))
            remaining -= s_set
    return out


def _components(adj: list[set], keep: np.ndarray) -> list[list[int]]:
    """Connected components over the retained nodes (iterative DFS)."""
    seen = np.zeros(keep.shape[0], dtype=bool)
    comps: list[list[int]] = []
    for start in np.flatnonzero(keep):
        if seen[start]:
            continue
        stack, comp = [int(start)], []
        seen[start] = True
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if keep[y] and not seen[y]:
                    seen[y] = True
                    stack.append(y)
        comps.append(sorted(comp))
    return comps


@dataclass(frozen=True, slots=True)
class Assignment:
    """Reads partitioned across one signature's patterns."""

    columns: np.ndarray  # (S,) candidate indices
    patterns: np.ndarray  # (K, S) int8 states
    mass: np.ndarray  # (K,) float64
    labels: np.ndarray  # (M,) int32 — pattern index per read
    margin: np.ndarray  # (M,) float64 — best minus second-best log-likelihood


def dense_states(states: ReadStates, columns: np.ndarray) -> np.ndarray:
    """``(M, S) int8`` states at ``columns``: ``MAJOR``, a state, or
    ``UNOBSERVED``."""
    cols = np.asarray(columns, dtype=np.int64)
    s = cols.shape[0]
    x = np.full((states.n_members, s), MAJOR, dtype=np.int8)
    covered = (cols[None, :] >= states.obs_lo[:, None]) & (
        cols[None, :] < states.obs_hi[:, None]
    )
    x[~covered & ~states.is_coverage[cols][None, :]] = UNOBSERVED
    v = np.asarray(states.v, dtype=np.int64)
    if v.shape[0] == 0 or s == 0:
        return x
    owner = np.repeat(
        np.arange(states.n_members, dtype=np.int64), np.diff(np.asarray(states.ptr))
    )
    # Column of each entry: a repeated column value maps to its LAST index,
    # as a dict built over the columns in order does.
    order = np.argsort(cols, kind="stable")
    sc = cols[order]
    at = np.searchsorted(sc, v, side="right") - 1
    hit = at >= 0
    hit[hit] = sc[at[hit]] == v[hit]
    i, j = owner[hit], order[at[hit]]
    st = np.asarray(states.state)[hit]
    # Entries are written in order, so a repeated (member, column) keeps its
    # last; numpy does not promise an order for repeated fancy assignment.
    key = i * s + j
    _, last = np.unique(key[::-1], return_index=True)
    keep = key.shape[0] - 1 - last
    x[i[keep], j[keep]] = st[keep]
    return x


def _dense_states_loop(states: ReadStates, columns: np.ndarray) -> np.ndarray:
    """:func:`dense_states` as it was written first, entry by entry: the
    reference its vectorized form is tested against."""
    cols = np.asarray(columns, dtype=np.int64)
    s = cols.shape[0]
    pos = {int(c): j for j, c in enumerate(cols)}
    x = np.full((states.n_members, s), MAJOR, dtype=np.int8)
    covered = (cols[None, :] >= states.obs_lo[:, None]) & (
        cols[None, :] < states.obs_hi[:, None]
    )
    x[~covered & ~states.is_coverage[cols][None, :]] = UNOBSERVED
    for i in range(states.n_members):
        a, b = states.ptr[i], states.ptr[i + 1]
        for v, st in zip(states.v[a:b], states.state[a:b]):
            j = pos.get(int(v))
            if j is not None:
                x[i, j] = st
    return x


def _score(x, observed, wc, patterns, prior, *, chunk=4096):
    """``(M, K)`` log-likelihoods, up to a pattern-independent constant.

    ``Σ_observed log(1−ε_c)`` does not depend on the pattern, so the argmax
    reduces to ``log π_j`` minus an ε-weighted Hamming distance over the
    columns the read observes. Chunked over reads because the natural form
    materialises a dense ``(M, K)`` float64 mismatch product — 78 MiB per
    pattern at 20,000 reads × 512 columns, allocated once per pattern per
    iteration.
    """
    m, k = x.shape[0], patterns.shape[0]
    out = np.empty((m, k), dtype=np.float64)
    log_prior = np.log(np.maximum(prior, 1e-12))
    for lo in range(0, m, chunk):
        hi = min(lo + chunk, m)
        xs, obs = x[lo:hi], observed[lo:hi]
        for j in range(k):
            mism = obs & (xs != patterns[j][None, :])
            out[lo:hi, j] = log_prior[j] - mism @ wc
    return out


def _lloyd(x, observed, w, wc, patterns, n_rounds):
    """Assign → re-estimate, ``n_rounds`` times. Returns the settled state."""
    k = patterns.shape[0]
    total = float(w.sum())
    # Uniform priors to start: a freshly seeded pattern has zero mass, and
    # log(0) would stop it ever attracting the reads it was seeded from.
    prior = np.full(k, max(total / max(k, 1), 1e-9))
    labels = np.zeros(x.shape[0], dtype=np.int32)
    for _ in range(max(1, n_rounds)):
        ll = _score(x, observed, wc, patterns, prior)
        labels = np.argmax(ll, axis=1).astype(np.int32)
        prior = np.bincount(labels, weights=w, minlength=k)
        patterns = _reestimate(x, observed, labels, w, patterns)
    ll = _score(x, observed, wc, patterns, prior)
    labels = np.argmax(ll, axis=1).astype(np.int32)
    prior = np.bincount(labels, weights=w, minlength=k)
    return patterns, prior, labels, ll


def resolve_signature(
    states: ReadStates,
    columns: np.ndarray,
    *,
    eps: np.ndarray,
    a_min: float = 3.0,
    max_patterns: int = 8,
    n_rounds: int = 3,
    pattern_penalty: float = 1.0,
    gap_unobserved: np.ndarray | None = None,
) -> Assignment:
    """Assign every read to one pattern of ``columns`` by likelihood.

    ``gap_unobserved`` (``(S,)`` bool, optional) marks columns where a read's
    GAP state says nothing: a deletion aligned at a substitution column
    neither carries the minor base nor the major one, and is read as an N
    is — unobserved, contributing 0 to every pattern. Without it the gap is
    a third state, and a few percent of deletion errors there (a hotspot
    beside a homopolymer) grow a third pattern of their own (2026-11-28).

    For read ``r`` and pattern ``P_j``, summed over the columns ``r``
    **observes**::

        LL(r, j) = log π_j + Σ_c [ 1{a_r[c] == P_j[c]}·log(1−ε_c)
                                 + 1{a_r[c] != P_j[c]}·log ε_c ]

    An unobserved column contributes exactly **0** — never a symbol, never a
    pseudo-allele. Since the match term does not depend on the pattern, the
    argmax reduces to an ε-weighted Hamming distance over observed columns
    minus a log-prior, with ``w_c = log((1−ε_c)/ε_c)``. That reduction is the
    physical content: a substitution column (ε = 0.003) is worth 5.8 nats and
    a 22% homopolymer column 1.27, so the scheme discounts the unreliable
    column with no special case. It also means **"matches nothing" is not a
    case** — exact-row grouping has one, a metric does not. A read observing
    none of the signature scores ``log π_j`` against every pattern and lands
    on the prior with ``margin ≈ 0``, which reports the ambiguity: a read that
    *said nothing* placed on the most probable node is not the same as modal
    absorption folding in a read that *disagreed*.

    **How many patterns there are is decided by the same metric.** Patterns
    used to be seeded from distinct *exactly matching* observed rows with mass
    ≥ ``a_min``, which reintroduced the "matches nothing" case one level up:
    the probability a read's row is clean is ``(1−ε)^S``, so at 24 columns it
    is 79% and at a few hundred it is ~0. Measured on a 100-major / 40-minor
    fixture over 24 linked columns, that seeding was unstable in **both**
    directions — with one error per read it shattered the major population
    into six spurious 5–7 read nodes, and with two it found no qualifying row
    at all and emitted a single 140-read node, erasing a well-supported
    minority. Neither is a threshold problem; exact matching is.

    So patterns are grown instead: start from the weighted per-column
    majority, and repeatedly seed a new one from the **worst-explained read**
    (farthest in the same ε-weighted metric), re-fit, and keep it only if the
    likelihood gain clears a BIC penalty of ``(S + 1)·ln(N)`` nats. That
    penalty is what distinguishes the two cases above: a junk pattern
    capturing six reads that each save one column's weight gains ~35 nats
    against a ~123-nat penalty and is refused, while a real minority of 40
    reads differing at 22 columns gains ~5,100 and is kept — and so is a
    minority of 3 reads differing at 24, which the old read floor could not
    express. ``pattern_penalty`` scales it, so the round loop can anneal how
    readily a template is allowed to split.
    """
    cols = np.asarray(columns, dtype=np.int64)
    x = _site_states(states, cols, gap_unobserved)
    w = states.weight
    eps = np.clip(np.asarray(eps, dtype=np.float64), 1e-9, 0.5 - 1e-9)
    wc = np.log((1.0 - eps) / eps)
    observed = x != UNOBSERVED
    n_cols = cols.shape[0]

    seed = np.full((1, n_cols), MAJOR, dtype=np.int8)
    patterns, prior, labels, ll = _lloyd(
        x,
        observed,
        w,
        wc,
        _reestimate(x, observed, np.zeros(x.shape[0], np.int32), w, seed),
        n_rounds,
    )
    best = float(ll[np.arange(x.shape[0]), labels].sum())
    n_eff = max(int(observed.any(axis=1).sum()), 2)
    penalty = float(pattern_penalty) * (n_cols + 1) * np.log(n_eff)

    while patterns.shape[0] < max_patterns:
        cost = (observed & (x != patterns[labels])).astype(np.float64) @ wc
        r = int(np.argmax(cost))
        if cost[r] <= 0.0:
            break
        trial = np.vstack([patterns, np.where(observed[r], x[r], patterns[labels[r]])])
        t_pat, t_prior, t_lab, t_ll = _lloyd(x, observed, w, wc, trial, n_rounds)
        t_best = float(t_ll[np.arange(x.shape[0]), t_lab].sum())
        if 2.0 * (t_best - best) <= penalty:
            break
        patterns, prior, labels, ll, best = t_pat, t_prior, t_lab, t_ll, t_best

    # A pattern that ends up under-supported is folded away and its reads
    # re-assigned by the same metric — not absorbed into the modal node.
    if patterns.shape[0] > 1:
        keep = prior >= a_min
        if keep.any() and not keep.all():
            patterns, prior, labels, ll = _lloyd(
                x, observed, w, wc, patterns[keep], n_rounds
            )

    if patterns.shape[0] > 1:
        part = np.partition(ll, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
    else:
        margin = np.zeros(x.shape[0], dtype=np.float64)
    return Assignment(
        columns=cols, patterns=patterns, mass=prior, labels=labels, margin=margin
    )


def _site_states(states: ReadStates, columns, gap_unobserved) -> np.ndarray:
    """``(M, S)`` states at a site's columns, a gap unobserved where marked."""
    cols = np.asarray(columns, dtype=np.int64)
    x = dense_states(states, cols)
    if gap_unobserved is not None:
        gu = np.asarray(gap_unobserved, dtype=bool)
        if gu.shape != cols.shape:
            raise ValueError("gap_unobserved must have one value per column")
        if gu.any():
            sub = x[:, gu]
            sub[sub == GAP_STATE] = UNOBSERVED
            x[:, gu] = sub
    return x


def site_alleles(
    states: ReadStates, columns, *, gap_unobserved=None, length_of=None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x, observed, allele)``: each read's allele at one site.

    A site is one or more candidate columns read as one thing (a homopolymer
    run's deletion and insertion columns; a lone substitution is one column).
    ``observed`` is a read observing every column of it; ``allele`` is 0 for
    the major allele and for an unobserved read.

    ``length_of`` (``(S,)``, the columns' major alleles, 4 a gap) marks a site
    of gap columns, a run: its allele is the read's NET LENGTH CHANGE — bases
    it carries at gap-major (insertion) columns minus gaps at base-major
    columns — whichever of the run's columns an aligner wrote the change at.
    Exact column patterns made one deletion placed at two columns two alleles,
    and a placement that differed between samples (flanking errors align
    differently) a "sample-structured" split of a uniform error (Codex's
    review, 2026-11-28). Otherwise the allele is the read's exact pattern of
    states, numbered from 1 in sorted order.
    """
    x = _site_states(states, columns, gap_unobserved)
    observed = (x != UNOBSERVED).all(axis=1)
    allele = np.zeros(x.shape[0], dtype=np.int64)
    if length_of is not None:
        base_col = np.asarray(length_of, dtype=np.int64) < 4
        if base_col.shape[0] != x.shape[1]:
            raise ValueError("length_of must have one value per column")
        dele = ((x == GAP_STATE) & base_col[None, :]).sum(axis=1)
        ins = ((x >= 1) & (x <= 4) & ~base_col[None, :]).sum(axis=1)
        allele = (ins - dele).astype(np.int64)
    else:
        departs = (x != MAJOR).any(axis=1)
        if departs.any():
            _keys, inv = np.unique(x[departs], axis=0, return_inverse=True)
            allele[departs] = inv.ravel() + 1
    allele[~observed] = 0
    return x, observed, allele


def site_minor(
    states: ReadStates, columns, *, gap_unobserved=None, length_of=None
) -> tuple[int | None, float, float]:
    """``(minor, minor_mass, depth)`` of one site (:func:`site_alleles`).

    ``depth`` is the weight of reads observing the site; ``minor`` is the
    allele (a length change, or a pattern number) the observing reads carry
    most other than the major one, ties to the smallest; ``None`` when no
    observing read departs.
    """
    _x, observed, allele = site_alleles(
        states, columns, gap_unobserved=gap_unobserved, length_of=length_of
    )
    w = np.asarray(states.weight, dtype=np.float64)
    depth = float(w[observed].sum())
    dep = observed & (allele != 0)
    if not dep.any():
        return None, 0.0, depth
    keys, inv = np.unique(allele[dep], return_inverse=True)
    mass = np.bincount(inv.ravel(), weights=w[dep], minlength=keys.shape[0])
    k = int(np.argmax(mass))
    return int(keys[k]), float(mass[k]), depth


def resolve_site(
    states: ReadStates,
    columns,
    minor: int,
    *,
    eps: np.ndarray,
    gap_unobserved=None,
    length_of=None,
) -> Assignment:
    """Two patterns at one site: its minor allele, and everything else.

    Not grown by BIC like :func:`resolve_signature`: a site with no partner
    splits only on its own minor allele (review finding 10 — a one-column
    signature has the smallest penalty there is, and a few percent of reads
    in a third state, a deletion error at the SNP, would grow a third
    pattern). A read carrying the minor allele (:func:`site_alleles`: for a
    run, the same length change wherever it was placed) is pattern 1; every
    other read, including one that does not observe the site, is pattern 0.
    Pattern 1 is written as the minor allele's commonest column pattern.
    ``margin`` is the log-likelihood of a read's pattern over the other's,
    ``log pi_j`` included: under the column weights for a pattern site, and
    under the run's mean column weight per base of length difference for a
    run, so that a placement makes no difference to it either.
    """
    cols = np.asarray(columns, dtype=np.int64)
    x, observed, allele = site_alleles(
        states, cols, gap_unobserved=gap_unobserved, length_of=length_of
    )
    w = np.asarray(states.weight, dtype=np.float64)
    is_minor = observed & (allele == int(minor))
    labels = is_minor.astype(np.int32)
    rows_m = x[is_minor]
    if rows_m.shape[0]:
        keys, inv = np.unique(rows_m, axis=0, return_inverse=True)
        canon = keys[int(np.argmax(np.bincount(inv.ravel(), weights=w[is_minor])))]
    else:
        canon = np.full(cols.shape[0], MAJOR, dtype=np.int8)
    patterns = np.stack(
        [np.full(cols.shape[0], MAJOR, dtype=np.int8), canon.astype(np.int8)]
    )
    prior = np.array([float(w[~is_minor].sum()), float(w[is_minor].sum())])
    e = np.clip(np.asarray(eps, dtype=np.float64), 1e-9, 0.5 - 1e-9)
    wc = np.log((1.0 - e) / e)
    rows = np.arange(x.shape[0])
    if length_of is not None:
        log_prior = np.log(np.maximum(prior, 1e-12))
        per_base = float(wc.mean()) if wc.size else 0.0
        ll = np.stack(
            [
                log_prior[0] - per_base * np.abs(allele),
                log_prior[1] - per_base * np.abs(allele - int(minor)),
            ],
            axis=1,
        )
        ll[~observed] = log_prior[None, :]
    else:
        ll = _score(x, x != UNOBSERVED, wc, patterns, prior)
    margin = ll[rows, labels] - ll[rows, 1 - labels]
    return Assignment(columns=cols, patterns=patterns, mass=prior, labels=labels, margin=margin)


#: The sample route's tests (``sample_heterogeneity``), chosen by the screen
#: in docs/plans/em-split-evidence.md: a Pearson chi-square whose null lets
#: each sample vary a little (beta-binomial variance), and a beta-binomial
#: likelihood-ratio test that is robust to PCR duplicates at shallow depth.
SAMPLE_TESTS = ("adjusted-chi2", "beta-binomial")


def _beta_binomial_lrt(x: np.ndarray, n: np.ndarray, rho0: float) -> float:
    """One-sided p of H0: rho <= rho0 against rho > rho0 (beta-binomial), on
    integer counts. Deterministic starts; the boundary chi-square mixture."""
    from scipy import optimize, stats

    xi, ni = np.rint(x).astype(np.int64), np.rint(n).astype(np.int64)
    rho0 = float(min(max(rho0, 1e-6), 0.9))

    def nll(mu: float, rho: float) -> float:
        a = mu * (1.0 - rho) / rho
        b = (1.0 - mu) * (1.0 - rho) / rho
        return float(-stats.betabinom.logpmf(xi, ni, a, b).sum())

    def sig(t):
        return 1.0 / (1.0 + np.exp(-t))

    mu0 = float(np.clip(xi.sum() / max(ni.sum(), 1), 1e-6, 1 - 1e-6))
    f0 = optimize.minimize_scalar(
        lambda t: nll(sig(t), rho0), bounds=(-12, 12), method="bounded"
    ).fun
    best = f0
    # Starts spread across the alternative's own interval (rho0, 0.95): fixed
    # starts below rho0 were all skipped from rho0 0.4 on, the alternative's
    # likelihood stayed the null's and every p was 1 (Codex's review).
    for frac in (0.02, 0.08, 0.2, 0.45, 0.8):
        start = rho0 + (0.95 - rho0) * frac
        res = optimize.minimize(
            lambda th: nll(sig(th[0]), rho0 + (0.95 - rho0) * sig(th[1])),
            [np.log(mu0 / (1 - mu0)), np.log((start - rho0) / (0.95 - start))],
            method="Nelder-Mead",
            options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-6},
        )
        best = min(best, float(res.fun))
    stat = max(0.0, 2.0 * (f0 - best))
    return float(0.5 * stats.chi2.sf(stat, 1)) if stat > 0 else 1.0


def sample_heterogeneity(
    x,
    n,
    *,
    test: str = "adjusted-chi2",
    overdispersion: float = 0.01,
    min_sample_reads: float = 5.0,
) -> tuple[float, float, float, int]:
    """``(p, V, chi2_per_df, n_tested)``: does a site's minor-allele share
    differ between samples beyond what one shared rate explains?

    ``x`` / ``n`` are each sample's (or unit's) minor-allele weight and the
    weight observing the site. The null is a systematic error: one rate in
    every sample, each sample's count allowed a variance of
    ``n·p(1−p)·(1 + (n−1)·overdispersion)`` — the same rho the candidacy test
    uses — so a little technical variation between libraries, and some PCR
    duplicates sharing a state, are not called biology.

    * ``adjusted-chi2`` (default): Pearson's statistic with each sample
      weighted by the inverse of that inflation, on ``k − 1`` df, over samples
      with at least one read. Closed form.
    * ``beta-binomial``: a likelihood-ratio test of ``rho <= overdispersion``,
      robust to duplicates at shallow depth (0% false positives in the
      screen's duplicate null against 2% for the adjusted chi-square), at a
      cost of ~80 ms a site and some power.

    ``V`` is Cramér's V of the plain table over samples with at least
    ``min_sample_reads``: the effect, depth-free, which is what stops a
    technical per-sample difference from splitting at depth (31% false
    positives at rho 0.01 over 1,000 reads without it, 0% with V >= 0.3).
    ``chi2_per_df`` is the adjusted statistic over its df, the run's own
    dispersion when summed over sites (~1 when the null holds).
    """
    from scipy import stats

    if test not in SAMPLE_TESTS:
        raise ValueError(f"test must be one of {SAMPLE_TESTS}, got {test!r}")
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    live = n > 0
    k = int(live.sum())
    if k < 2:
        return 1.0, 0.0, float("nan"), k
    X, N = x[live], n[live]
    if not 0.0 < X.sum() < N.sum():
        return 1.0, 0.0, float("nan"), k
    big = n >= float(min_sample_reads)
    v_eff = 0.0
    if int(big.sum()) >= 2:
        xb, nb = x[big], n[big]
        pb = xb.sum() / nb.sum()
        if 0.0 < pb < 1.0:
            chi_b = float((((xb - nb * pb) ** 2) / (nb * pb * (1.0 - pb))).sum())
            v_eff = float(np.sqrt(chi_b / nb.sum()))
    rho = float(max(overdispersion, 0.0))
    wv = 1.0 / (1.0 + (N - 1.0) * rho)
    pw = float((wv * X).sum() / (wv * N).sum())
    if not 0.0 < pw < 1.0:
        return 1.0, v_eff, float("nan"), k
    stat = float((wv * (X - N * pw) ** 2 / (N * pw * (1.0 - pw))).sum())
    df = k - 1
    per_df = stat / df
    if test == "adjusted-chi2":
        p = float(stats.chi2.sf(stat, df))
    else:
        p = _beta_binomial_lrt(X, N, rho)
    return p, v_eff, per_df, k


def _reestimate(x, observed, labels, w, patterns):
    """Weighted per-column majority over each pattern's own members.

    One weighted ``bincount`` over (pattern, column, state) for every
    pattern and column at once. Each bin's weights are summed in row order,
    as the per-(pattern, column) loop summed them (`_reestimate_loop`, the
    reference), so the votes and their argmax are bit for bit the same.
    """
    out = patterns.copy()
    n_states = int(max(int(x.max()) + 1, UNCOVERED + 1))
    n_pat, n_col = patterns.shape
    if n_pat == 0 or n_col == 0:
        return out
    lab = np.asarray(labels, dtype=np.int64)
    ok = observed & ((lab >= 0) & (lab < n_pat))[:, None]
    r, c = np.nonzero(ok)  # row-major: each bin's entries in row order
    if r.shape[0] == 0:
        return out
    cell = lab[r] * n_col + c
    votes = np.bincount(
        cell * n_states + x[r, c].astype(np.int64),
        weights=np.asarray(w, dtype=np.float64)[r],
        minlength=n_pat * n_col * n_states,
    ).reshape(n_pat, n_col, n_states)
    seen = np.bincount(cell, minlength=n_pat * n_col).reshape(n_pat, n_col) > 0
    out[seen] = np.argmax(votes, axis=2).astype(np.int8)[seen]
    return out


def _reestimate_loop(x, observed, labels, w, patterns):
    """:func:`_reestimate` per pattern and column, as it was written first:
    the reference its vectorized form is tested against."""
    out = patterns.copy()
    n_states = int(max(int(x.max()) + 1, UNCOVERED + 1))
    for j in range(patterns.shape[0]):
        rows = np.flatnonzero(labels == j)
        if rows.size == 0:
            continue
        for s in range(patterns.shape[1]):
            sel = rows[observed[rows, s]]
            if sel.size == 0:
                continue
            votes = np.bincount(
                x[sel, s].astype(np.int64), weights=w[sel], minlength=n_states
            )
            out[j, s] = np.int8(np.argmax(votes))
    return out


__all__ = [
    "GAP_STATE",
    "MAJOR",
    "UNCOVERED",
    "UNOBSERVED",
    "Assignment",
    "CovarianceGraph",
    "ReadStates",
    "covariance_graph",
    "dense_states",
    "phi_log_odds",
    "quasi_cliques",
    "SAMPLE_TESTS",
    "read_states",
    "resolve_signature",
    "resolve_site",
    "sample_heterogeneity",
    "site_alleles",
    "site_minor",
]
