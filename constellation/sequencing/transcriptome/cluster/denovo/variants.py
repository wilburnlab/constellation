"""Context-aware within-cluster variant calling.

At each consensus position carrying a minor allele, decide *real variant*
vs *basecaller / PCR / RT error* using read depth and the **local
sequence context** — not a flat minor-allele-frequency cutoff. Per the
hifiasm-paper insight, Dorado error is non-uniform: homopolymer indels
dominate and scale with run length, while isolated substitutions are far
rarer. So the null error rate ε is conditioned on the variant class
(homopolymer indel by run length / substitution / non-homopolymer
indel), and the minor-allele count is tested against a Binomial (or, with
``overdispersion > 0``, Beta-Binomial) upper-tail under that ε.

The binomial ``n`` is the **raw read multiplicity** covering the position
(the abundance-weighted PWM column sums are exactly read counts, since a
unique sequence's weight is its read count). Low-depth positions
(``n < n_min``) are forced to ``ambiguous`` — you cannot distinguish a
variant from error without coverage. Surviving calls are FDR-controlled
(Benjamini-Hochberg) within the cluster.

The defaults are explicit priors (architecture invariant #1); the
empirical estimator that re-fits ε from the data lands in Cut 4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from constellation.sequencing.transcriptome.cluster.denovo._cigar import base_codes


_IDX_TO_BASE = "ACGT-"
# consensus.COL_EXT_5P / COL_EXT_3P — duplicated rather than imported, since
# variants.py is downstream of consensus.py in the module DAG only by data.
_COL_EXT_5P, _COL_EXT_3P = 2, 3


@dataclass(frozen=True, slots=True)
class ErrorModel:
    """Context-conditional per-read error-rate priors.

    Defaults are grounded in R10.4.1 / Dorado-sup error characteristics
    and the lab's homopolymer-dwell observations (CLAUDE.md): homopolymer
    indels dominate and scale with run length; substitutions are rarest.
    """

    eps_sub: float = 0.003
    eps_indel: float = 0.004  # non-homopolymer single-base indel
    eps_hp0: float = 0.01  # homopolymer-indel rate at the reference run length
    hp_ref_len: int = 3
    hp_slope: float = 0.015  # per extra base beyond hp_ref_len
    hp_min: float = 0.005
    # Raised from 0.15: the H3f3b 5-G run carries a measured 22% indel rate,
    # so the old ceiling sat *below* the observation and clamped the empirical
    # fit rather than merely bounding the prior. A refit could never reach the
    # thing it was fitting.
    hp_max: float = 0.35

    def epsilon_homopolymer(self, run_len: int) -> float:
        eps = self.eps_hp0 * (1.0 + self.hp_slope * (run_len - self.hp_ref_len))
        return float(min(max(eps, self.hp_min), self.hp_max))


def homopolymer_runs(codes: np.ndarray) -> np.ndarray:
    """Per-position length of the homopolymer run containing each position."""
    n = codes.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = codes[1:] != codes[:-1]
    grp = np.cumsum(change) - 1
    sizes = np.bincount(grp)
    return sizes[grp].astype(np.int32)


# Private alias kept so existing call sites read unchanged.
_homopolymer_runs = homopolymer_runs


def context_eps(
    major: np.ndarray,
    minor: np.ndarray,
    hp_run: np.ndarray,
    model: ErrorModel,
    eps_floor: float = 0.0,
) -> np.ndarray:
    """Each column's error rate ε under ``model``, from its context.

    A column whose major or minor allele is a gap (code 4) is a length
    change: a homopolymer indel at its run length when the run is two or
    longer, else a plain indel; any other column is a substitution. Keyed off
    either allele, because on a minority-insertion column the MAJOR allele is
    the gap. ``eps_floor`` is the M-step's annealing floor.

    The M-step's own rule (``em.columns.column_stats`` calls it), here
    beside ``ErrorModel`` so a reader of stored alignments can compute the ε
    the run would have used without importing the EM.
    """
    major = np.asarray(major)
    minor = np.asarray(minor)
    hp_run = np.asarray(hp_run)
    is_gap = (major == 4) | (minor == 4)
    is_hp = is_gap & (hp_run >= 2)
    eps = np.full(major.shape[0], model.eps_sub, dtype=np.float64)
    eps[is_gap & ~is_hp] = model.eps_indel
    for i in np.flatnonzero(is_hp):
        eps[i] = model.epsilon_homopolymer(int(hp_run[i]))
    np.maximum(eps, float(eps_floor), out=eps)
    return eps


def _run_length_encode(seq: str) -> tuple[np.ndarray, np.ndarray]:
    """``(letters, lengths)`` of ``seq``'s homopolymer runs, as uint8 / int64."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    if arr.size == 0:
        return arr, np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.concatenate([[True], arr[1:] != arr[:-1]]))
    lengths = np.diff(np.concatenate([starts, [arr.size]])).astype(np.int64)
    return arr[starts], lengths


def homopolymer_equivalent(a: str, b: str, *, min_run: int = 2) -> int | None:
    """How many homopolymer-length changes turn ``a`` into ``b``, or ``None``
    when they differ in anything else.

    ``a`` and ``b`` must cover the same region: both cut at the same column
    at each end (the M-step cuts two children of one column plan at their
    shared span). Nothing is aligned, so the answer does not depend on where
    an aligner placed an indel within a run. The two differ only in
    homopolymer length when:

    * their run-length encodings have the same letters — a substitution, or
      a base of a new letter inserted or deleted, changes the letters;
    * every run whose length differs is at least ``min_run`` long in one of
      the two (with 2, A -> AA is a length change; a base out of nothing in a
      new place is not);
    * no two neighbouring runs change length in opposite directions.
      GGGAA / GGAAA is one substitution at the boundary (~1.5e-3 a base for
      nanopore cDNA) far more often than two length errors (~1e-4), so it is
      not a homopolymer-only difference. Same-direction changes in
      neighbouring runs (GGGAA / GGGGAAA) are two length changes.

    Returns the total length change (``sum |delta|``), 0 for identical
    strings.
    """
    if a == b:
        return 0
    la, na = _run_length_encode(a)
    lb, nb = _run_length_encode(b)
    if la.shape != lb.shape or not np.array_equal(la, lb):
        return None
    delta = nb - na
    changed = delta != 0
    if not (np.maximum(na, nb)[changed] >= int(min_run)).all():
        return None
    sign = np.sign(delta)
    if sign.size > 1 and (sign[:-1] * sign[1:] < 0).any():
        return None
    return int(np.abs(delta).sum())


def survival(
    a: np.ndarray, n: np.ndarray, eps: np.ndarray, overdispersion: float = 0.0
) -> np.ndarray:
    """P(X ≥ a) under Binomial(n, eps) — or Beta-Binomial when ρ > 0.

    ρ is the depth penalty: a point binomial over-calls sub-1% minor alleles
    once depth passes ~10k reads, and ρ caps the effective depth at ~1/ρ.

    ``scipy`` is imported **inside** the function on purpose — the per-cluster
    pools are fork-based, and importing heavy numerics at module scope in the
    parent is what the torch-after-fork rule exists to avoid.
    """
    from scipy import stats

    if overdispersion and overdispersion > 0.0:
        rho = float(min(max(overdispersion, 1e-6), 1.0 - 1e-6))
        conc = (1.0 - rho) / rho
        alpha = eps * conc
        beta = (1.0 - eps) * conc
        return stats.betabinom.sf(a - 1, n, alpha, beta)
    return stats.binom.sf(a - 1, n, eps)


# Private alias kept so existing call sites read unchanged.
_survival = survival


def benjamini_hochberg(pvals: np.ndarray, q: float) -> tuple[np.ndarray, float]:
    """Benjamini-Hochberg step-up. Returns ``(significant_mask, cutoff)``.

    ``cutoff`` is the largest p-value that passes ``p ≤ (i/m)·q``, or ``-1.0``
    when nothing does — the form the callers want, so they can report the
    threshold alongside the calls.

    Factored out of two byte-identical inline copies (the per-consensus family
    in :func:`call_variants` and the per-cluster family in
    :func:`reclassify_variants`); the covariance M-step's pairwise family is
    the third consumer.
    """
    m = pvals.shape[0]
    if m == 0:
        return np.zeros(0, dtype=bool), -1.0
    ranked = np.sort(pvals)
    passing = ranked <= (np.arange(1, m + 1) / m) * q
    cutoff = float(ranked[passing].max()) if passing.any() else -1.0
    return pvals <= cutoff, cutoff


def _jeffreys(m: float, t: float) -> float:
    """``(m + 0.5) / (t + 1)`` — the Jeffreys posterior mean for a rate.

    A plain ``m / t`` returns **exactly 0** for a class that happened to show
    no minor allele, and ``binom.sf(a - 1, n, 0.0)`` is 0 for every ``a ≥ 1``
    — so every column in that class becomes maximally significant and the FDR
    gate stops gating. That is not a precision problem, it is a failure mode:
    the estimator has to be bounded away from zero, and Jeffreys is the
    standard way to do it without inventing a threshold.
    """
    return float((m + 0.5) / (t + 1.0)) if t > 0 else 0.0


def _core_region(kept_coverage: np.ndarray, core_frac: float) -> tuple[int, int]:
    """Contiguous well-covered core ``[start, end]`` (consensus positions).

    The 5'/3' ends ramp down in coverage (transcript-end length variation /
    SSP priming), so positions below ``core_frac`` of the coverage plateau
    are terminal raggedness, not real variation. Returns the first/last
    consensus position whose depth ≥ ``core_frac × median-plateau-depth``."""
    covered = kept_coverage[kept_coverage > 0]
    if covered.size == 0:
        return 0, max(0, kept_coverage.shape[0] - 1)
    plateau = float(np.median(covered))
    above = kept_coverage >= core_frac * plateau
    if not above.any():
        return 0, kept_coverage.shape[0] - 1
    start = int(np.argmax(above))
    end = int(above.shape[0] - 1 - np.argmax(above[::-1]))
    return start, end


def call_variants(
    cres,
    *,
    model: ErrorModel | None = None,
    n_min: int = 5,
    a_min: int = 2,
    q_real: float = 0.01,
    alpha_amb: float = 0.05,
    overdispersion: float = 0.0,
    core_frac: float = 0.5,
) -> list[tuple]:
    """Call within-cluster variants from a :class:`ConsensusResult`.

    Returns one tuple per tested consensus position::

        (consensus_pos, consensus_allele, minor_allele, variant_class,
         homopolymer_run, depth_total, depth_minor, minor_fraction,
         p_error, epsilon_class, call, in_core, pwm_column)

    ``in_core`` is False for positions in the ragged 5'/3' coverage ramps
    (terminal length variation), so the caller can keep them out of the
    haplotype columns while still cataloguing them. ``cluster_id`` is
    attached by the caller, which also drops ``pwm_column`` before writing
    ``CLUSTER_VARIANT_TABLE``.

    ``pwm_column`` is the position in the PWM's own (expanded) column space,
    and is what a caller must use to read per-member alleles — an insertion
    column has **no** consensus position at all, and ``consensus_pos`` for
    such a column is the preceding kept column, i.e. an anchor rather than an
    address.
    """
    model = model or ErrorModel()
    pwm = cres.pwm
    winner = cres.winner
    consensus = cres.consensus
    L = pwm.shape[0]
    if L == 0 or not consensus:
        return []
    # The PWM and the winner call live in the same (frame) coordinate system;
    # every position map below assumes it.
    assert winner.shape[0] == L, "pwm / winner frame length mismatch"

    # Must match frame_consensus's rule exactly — cons_pos is a cumsum over
    # `keep`, so any divergence misaligns every reported variant position. An
    # unresolved N (code 5) IS a consensus column. `consensus_of_frame` in
    # consensus.py is the shared definition.
    keep = winner != 4
    # `keep` answers "is this column in the consensus string"; it must NOT
    # also answer "is this column testable as a variant". An insertion column
    # is gap-winning by construction whenever the insertion is a minority, so
    # gating candidates on `keep` made a minority insertion untestable while
    # the same minority *deletion* tested fine — an asymmetry that turned on
    # nothing but which direction the seed read happened to differ. A column
    # is testable if it has depth and a real minor allele, full stop; `in_core`
    # below still handles the terminal coverage ramps `keep` was partly
    # proxying for.
    cons_pos_of_frame = np.cumsum(keep) - 1
    n = pwm.sum(axis=1)
    sorted_counts = np.sort(pwm, axis=1)
    minor_count = sorted_counts[:, -2]
    cand = (minor_count >= a_min) & (n >= 1)
    cand_idx = np.flatnonzero(cand)
    if cand_idx.size == 0:
        return []

    major = np.argmax(pwm, axis=1)
    pwm_nm = pwm.copy()
    pwm_nm[np.arange(L), major] = -1.0
    minor = np.argmax(pwm_nm, axis=1)

    cons_codes = base_codes(consensus)
    runs = _homopolymer_runs(cons_codes)

    # Well-covered core (consensus coordinates) for the terminal-raggedness
    # gate. Use BASE coverage (A/C/G/T votes, excluding gap): at ragged ends
    # many reads vote a deletion relative to the longer seed, so total coverage
    # (n, which counts gaps) stays flat there while base coverage ramps down.
    base_cov = pwm[:, :4].sum(axis=1)
    core_start, core_end = _core_region(base_cov[np.flatnonzero(keep)], core_frac)

    cpos = cons_pos_of_frame[cand_idx]
    in_core = (cpos >= core_start) & (cpos <= core_end)
    # A dropped column takes its `cons_pos` from the last kept column before
    # it, so a terminal extension block anchors *inside* the core and would
    # pass a purely positional test — letting a 75/25 length mixture define
    # haplotypes, which is the raggedness this gate exists to exclude. Column
    # provenance settles it. Note the criterion cannot be per-column base
    # coverage: an interior insertion column is low-base-coverage by
    # construction (non-inserters vote gap), so that rule would throw away
    # exactly the minority insertions the column space was built to keep.
    kind = getattr(cres, "column_kind", None)
    if kind is not None and len(kind) == L:
        terminal = np.isin(np.asarray(kind)[cand_idx], (_COL_EXT_5P, _COL_EXT_3P))
        in_core = in_core & ~terminal
    mj = major[cand_idx]
    mn = minor[cand_idx]
    a = np.rint(minor_count[cand_idx]).astype(np.int64)
    nn = np.rint(n[cand_idx]).astype(np.int64)
    hp_run_full = runs[np.clip(cpos, 0, len(runs) - 1)]

    # An indel event is either allele being a gap. On an insertion column the
    # MAJOR allele is the gap and the minor is a base, so keying only off the
    # minor would score a length change against the substitution null.
    is_gap = (mn == 4) | (mj == 4)
    is_hp = is_gap & (hp_run_full >= 2)
    eps = np.empty(cand_idx.shape[0], dtype=np.float64)
    eps[~is_gap] = model.eps_sub
    eps[is_gap & ~is_hp] = model.eps_indel
    for i in np.flatnonzero(is_hp):
        eps[i] = model.epsilon_homopolymer(int(hp_run_full[i]))

    pvals = survival(a, nn, eps, overdispersion)

    # Benjamini-Hochberg over this consensus's tested positions.
    m = pvals.shape[0]
    _sig, bh_cut = benjamini_hochberg(pvals, q_real)

    rows: list[tuple] = []
    for i in range(m):
        depth_gate = nn[i] < n_min
        if depth_gate:
            call = "ambiguous"
        elif pvals[i] <= bh_cut and a[i] >= a_min:
            call = "real"
        elif pvals[i] > alpha_amb:
            call = "collapsed_error"
        else:
            call = "ambiguous"
        vclass = (
            "homopolymer_indel"
            if is_hp[i]
            else ("non_hp_indel" if is_gap[i] else "substitution")
        )
        hp_run = int(hp_run_full[i]) if is_hp[i] else None
        rows.append(
            (
                int(cpos[i]),
                _IDX_TO_BASE[int(mj[i])],
                _IDX_TO_BASE[int(mn[i])],
                vclass,
                hp_run,
                int(nn[i]),
                int(a[i]),
                float(a[i] / nn[i]) if nn[i] else 0.0,
                float(pvals[i]),
                float(eps[i]),
                call,
                bool(in_core[i]),
                int(cand_idx[i]),
            )
        )
    rows.sort(key=lambda r: r[0])
    return rows


def disagreement_stats(
    cres, *, min_major_frac: float = 0.95, min_depth: int = 30
) -> dict[tuple[int, int], tuple[float, float]]:
    """Aggregate minor-allele mass at high-confidence positions per class.

    At positions where the consensus is unambiguous (major fraction ≥
    ``min_major_frac``) and deep (``≥ min_depth`` reads), the minor mass is
    dominated by error — the substrate for fitting ε empirically. Returns
    ``{(class_code, run_len): (minor_sum, total_sum)}`` where ``class_code``
    is 0=substitution, 1=homopolymer_indel, 2=non_hp_indel. Fully
    vectorized over the consensus.
    """
    pwm = cres.pwm
    winner = cres.winner
    consensus = cres.consensus
    L = pwm.shape[0]
    if L == 0 or not consensus:
        return {}
    # Must match frame_consensus's rule exactly — cons_pos is a cumsum over
    # `keep`, so any divergence misaligns every reported variant position. An
    # unresolved N (code 5) IS a consensus column.
    keep = winner != 4
    n = pwm.sum(axis=1)
    major = np.sort(pwm, axis=1)[:, -1]
    minor_total = n - major
    safe_n = np.maximum(n, 1)
    hc = keep & (n >= min_depth) & ((major / safe_n) >= min_major_frac)
    idx = np.flatnonzero(hc)
    if idx.size == 0:
        return {}

    cons_pos = (np.cumsum(keep) - 1)[idx]
    major_idx = np.argmax(pwm, axis=1)
    pwm_nm = pwm.copy()
    pwm_nm[np.arange(L), major_idx] = -1.0
    minor_idx = np.argmax(pwm_nm, axis=1)[idx]
    runs = _homopolymer_runs(base_codes(consensus))
    hp_run = runs[np.clip(cons_pos, 0, len(runs) - 1)]
    is_gap = minor_idx == 4
    is_hp = is_gap & (hp_run >= 2)
    class_code = np.where(is_gap, np.where(is_hp, 1, 2), 0)
    run_key = np.where(is_hp, hp_run, 0)

    # Exposure (the denominator) is a property of a position's CONTEXT,
    # not of the minor allele it happened to show. Bucketing numerator and
    # denominator together by the observed minor meant an error-free
    # position never contributed indel opportunity, so the indel rate was
    # computed over indel-showing positions only — a controlled case
    # estimated 2% where the truth was 0.02%, inflating the null that
    # classifies variants. Every high-confidence position is an
    # opportunity for BOTH a substitution and the indel class its
    # homopolymer context implies; only the numerator follows the
    # observed minor.
    sub_keys = np.zeros(idx.shape[0], dtype=np.int64)
    indel_keys = np.where(is_hp, 1, 2).astype(np.int64) * 1000 + run_key
    obs_keys = class_code.astype(np.int64) * 1000 + run_key

    uk = np.unique(np.concatenate([sub_keys, indel_keys, obs_keys]))
    pos_of = {int(k): i for i, k in enumerate(uk)}
    ms = np.zeros(uk.shape[0])
    ts = np.zeros(uk.shape[0])
    sub_inv = np.array([pos_of[int(k)] for k in sub_keys], dtype=np.int64)
    indel_inv = np.array([pos_of[int(k)] for k in indel_keys], dtype=np.int64)
    obs_inv = np.array([pos_of[int(k)] for k in obs_keys], dtype=np.int64)
    np.add.at(ts, sub_inv, n[idx])
    np.add.at(ts, indel_inv, n[idx])
    np.add.at(ms, obs_inv, minor_total[idx])
    return {
        (int(k // 1000), int(k % 1000)): (float(ms[i]), float(ts[i]))
        for i, k in enumerate(uk)
    }


def merge_disagreements(
    acc: dict[tuple[int, int], tuple[float, float]],
    other: dict[tuple[int, int], tuple[float, float]],
) -> None:
    """In-place merge of two disagreement-stat dicts (summing)."""
    for key, (m, t) in other.items():
        pm, pt = acc.get(key, (0.0, 0.0))
        acc[key] = (pm + m, pt + t)


def estimate_error_rates(
    stats: dict[tuple[int, int], tuple[float, float]],
    *,
    base: ErrorModel | None = None,
    min_total: float = 500.0,
) -> ErrorModel:
    """Fit a context-conditional :class:`ErrorModel` from disagreement stats.

    Substitution / non-homopolymer-indel rates are pooled ratios; the
    homopolymer-indel rate is a weighted linear fit of ε against run length
    mapped onto the parametric ``eps_hp0 · (1 + slope·(L − ref))`` form.
    Classes with too little evidence fall back to the prior.
    """
    base = base or ErrorModel()
    sub_m = sum(m for (c, _), (m, _t) in stats.items() if c == 0)
    sub_t = sum(t for (c, _), (_m, t) in stats.items() if c == 0)
    ind_m = sum(m for (c, _), (m, _t) in stats.items() if c == 2)
    ind_t = sum(t for (c, _), (_m, t) in stats.items() if c == 2)
    eps_sub = _jeffreys(sub_m, sub_t) if sub_t >= min_total else base.eps_sub
    eps_indel = _jeffreys(ind_m, ind_t) if ind_t >= min_total else base.eps_indel

    hp = [
        (run, m, t)
        for (c, run), (m, t) in stats.items()
        if c == 1 and t > 0 and run >= 2
    ]
    eps_hp0, hp_slope = base.eps_hp0, base.hp_slope
    if len(hp) >= 2 and sum(t for _r, _m, t in hp) >= min_total:
        runs = np.array([r for r, _m, _t in hp], dtype=np.float64)
        eps_obs = np.array([_jeffreys(m, t) for _r, m, t in hp])
        wt = np.array([t for _r, _m, t in hp])
        x = runs - base.hp_ref_len
        # weighted least squares: eps = intercept + coef * x
        W = wt.sum()
        xb = (wt * x).sum() / W
        yb = (wt * eps_obs).sum() / W
        sxx = (wt * (x - xb) ** 2).sum()
        sxy = (wt * (x - xb) * (eps_obs - yb)).sum()
        coef = sxy / sxx if sxx > 0 else 0.0
        intercept = yb - coef * xb
        if intercept > 1e-6:
            eps_hp0 = float(intercept)
            hp_slope = float(coef / intercept)

    return ErrorModel(
        eps_sub=float(eps_sub),
        eps_indel=float(eps_indel),
        eps_hp0=float(eps_hp0),
        hp_ref_len=base.hp_ref_len,
        hp_slope=float(hp_slope),
        hp_min=base.hp_min,
        hp_max=base.hp_max,
    )


# Column indices into a full variant-result tuple
# (cluster_id, consensus_pos, consensus_allele, minor_allele, variant_class,
#  homopolymer_run, depth_total, depth_minor, minor_fraction, p_error,
#  epsilon_class, call, max_linkage_r2).
_VR_CLUSTER, _VR_CLASS, _VR_HPRUN = 0, 4, 5
_VR_DTOTAL, _VR_DMINOR, _VR_PERR, _VR_EPS, _VR_CALL = 6, 7, 9, 10, 11


def reclassify_variants(
    variant_res: list[tuple],
    model: ErrorModel,
    *,
    overdispersion: float = 0.0,
    n_min: int = 5,
    a_min: int = 2,
    q_real: float = 0.01,
    alpha_amb: float = 0.05,
) -> list[tuple]:
    """Recompute ε / p_error / call for each variant row under ``model``.

    Used by ``--error-model empirical`` to re-test the already-found
    variant positions with the fitted error rates — no second consensus
    pass. Benjamini-Hochberg is re-applied per cluster.
    """
    if not variant_res:
        return variant_res
    rows = [list(r) for r in variant_res]
    eps = np.empty(len(rows))
    a = np.empty(len(rows), dtype=np.int64)
    n = np.empty(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        vclass = r[_VR_CLASS]
        hp_run = r[_VR_HPRUN]
        if vclass == "substitution":
            eps[i] = model.eps_sub
        elif vclass == "homopolymer_indel":
            eps[i] = model.epsilon_homopolymer(int(hp_run) if hp_run else 2)
        else:
            eps[i] = model.eps_indel
        a[i] = int(r[_VR_DMINOR])
        n[i] = int(r[_VR_DTOTAL])
    pvals = survival(a, n, eps, overdispersion)

    by_cluster: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_cluster.setdefault(int(r[_VR_CLUSTER]), []).append(i)
    for idxs in by_cluster.values():
        # The correction family is one cluster, not the whole run.
        _sig, bh_cut = benjamini_hochberg(np.array([pvals[i] for i in idxs]), q_real)
        for i in idxs:
            if n[i] < n_min:
                call = "ambiguous"
            elif pvals[i] <= bh_cut and a[i] >= a_min:
                call = "real"
            elif pvals[i] > alpha_amb:
                call = "collapsed_error"
            else:
                call = "ambiguous"
            rows[i][_VR_PERR] = float(pvals[i])
            rows[i][_VR_EPS] = float(eps[i])
            rows[i][_VR_CALL] = call
    return [tuple(r) for r in rows]


__all__ = [
    "call_variants",
    "ErrorModel",
    "disagreement_stats",
    "merge_disagreements",
    "estimate_error_rates",
    "reclassify_variants",
    # Shared primitives. The context-conditional null and its multiple-testing
    # correction live here because this module already owns the error model and
    # is a leaf (it imports only `_cigar`); the covariance M-step reuses them
    # rather than growing a third copy.
    "benjamini_hochberg",
    "survival",
    "homopolymer_runs",
    "homopolymer_equivalent",
]
