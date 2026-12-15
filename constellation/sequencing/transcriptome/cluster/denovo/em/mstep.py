"""Stage 3 — M-step: covariance-driven template refinement.

For one template and the reads the E-step assigned to it:

1. **Pooled folded consensus** over every assigned read. Round 1 needs no
   alignment work at all — minimap2's own ``cg:Z`` is already a read→template
   alignment in exactly the convention ``project_member`` wants (query = read,
   ``I`` consumes the read, ``D`` the template), so it feeds straight in with
   ``frame_start = t_start`` and ``member_start = q_start``, and the
   soft-clipped read flanks become the end-extension candidates. Only the
   post-splice passes call edlib.
2. **Candidate columns** (:mod:`.columns`) by allele or by coverage.
3. **Covariance** (:mod:`.covariance`) — which of them earn a node, grouped
   into signatures, with every read assigned to one pattern of each.
4. **One node per observed state-tuple**, its consensus built on the pooled
   column plan, its ORF predicted on that consensus.

The order matters and is not obvious: the pooled PWM has to come first,
because in round 1 there are no declared columns to group by.

**Emit by state-tuple, not per signature.** A read's label is the tuple of its
per-signature states, and each distinct observed tuple with enough mass is one
node. Three reasons. Every read lands in exactly one node, so
``Σ n_reads == template total`` — the invariant quant depends on. Two
independent signatures correctly give up to **four** templates rather than two
marginals that double-count reads. And the tuple space is bounded by *observed*
combinations, not ``2^k``.

**The ORF is an annotation of the consensus, and nothing more.** Each node's
protein is :func:`~..orf.best_sense_orf` on its consensus, under the run's
``min_aa_length``. Nothing in the loop reads it: the E-step's rankers and the
split do not, and the consensus itself is governed by the kernel's own
franchise rules (``min_insertion_support``, ``min_extension_support``, and the
trim to the covered span below). The support gate that used to stand here —
per-consensus-column base coverage and agreement thresholds, an ORF interval
carried forward from the previous round as "certified by construction", and a
truncation flag — was a holdover from ORF seeding. Measured on 9.4M reads it
cost 9.7% of full-length RefSeq proteins: evaluated on a 3-read node it was
noise, and under kmer seeding there was never a seed interval to anchor it.
The length floor is applied too, which it was not (``_NO_LENGTH_FLOOR = 1``
shipped 14,813 sub-30-aa proteins in one round). Lowering the floor only
*adds* short ORFs — the longest ATG→stop per (frame, stop) does not depend on
it — so it changes no protein a node already had.

**The coverage route is a parameter.** Candidate columns come by allele or by
coverage (:mod:`.columns`), and ``coverage_route=False`` keeps the allelic
route only. Every bench run since 2026-09-23 has run with it off; see
:class:`~.mstep_pool.MStepParams`.

**What is gone, and why.** ``call_variants`` and ``build_haplotypes`` are no
longer called from this path (they are unchanged, and the components path
still uses them). With them go ``_core_region``'s unimodal-plateau assumption,
the indel FDR bypass, the 64-column cap, ``np.unique(A, axis=0)`` treating
uncovered as a *symbol*, modal absorption folding unsupported rows into the
major node distance-blind, and the ``max_r2`` vector that the pairwise test in
:mod:`.covariance` replaces. Each of those was measured producing nodes on the
9.4M-read run: 28.1% of minor nodes differed from their major only at
uncovered positions, and 71.7% of the rest differed at exactly one.

**No ``**kernel_kwargs``.** Every annealing knob is an explicit per-round
argument, because a forwarded ``**kwargs`` is how ``--consensus-max-passes``
survived as a user-facing flag that did nothing for a release.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from constellation.sequencing.transcriptome.cluster.denovo.consensus import (
    COL_EXT_3P,
    COL_EXT_5P,
    ConsensusResult,
    MemberSpec,
    frame_consensus,
    member_allele_events,
    member_spans,
)
from constellation.sequencing.transcriptome.cluster.denovo.orf import best_sense_orf
from constellation.sequencing.transcriptome.cluster.denovo.em import covariance as cv
from constellation.sequencing.transcriptome.cluster.denovo.em.columns import (
    ROUTE_ALLELIC,
    candidate_columns,
    column_stats,
)
from constellation.sequencing.transcriptome.cluster.denovo.variants import (
    ErrorModel,
    disagreement_stats,
    homopolymer_equivalent,
)


@dataclass(slots=True)
class RefinedTemplate:
    """One node: a state-tuple's consensus, its ORF, and its read support."""

    parent_template_id: int
    haplotype_id: int
    consensus: str
    n_reads: int
    node_weight: float
    protein: str | None = None
    orf_start: int = -1
    orf_end: int = -1
    allele_string: str = ""
    declared_variants: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    n_inserted_columns: int = 0
    n_extended_5p: int = 0
    n_extended_3p: int = 0
    n_trimmed_5p: int = 0
    n_trimmed_3p: int = 0
    #: Indices into the ``members`` list this node was built from — i.e. WHICH
    #: reads it holds, not merely how many. Without it a caller that sees two
    #: nodes from one parent has no way to say which read went where, and the
    #: only recoverable mapping is read -> *parent*, which collapses every
    #: split back into one cluster.
    member_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    #: Per-template diagnostics, on the major node only. Carries the
    #: ``disagreement_stats`` the bench driver merges across round *r*'s
    #: templates to refit round *r+1*'s error model, plus the covariance
    #: counters ("the method returned one template" has to be visible rather
    #: than inferred from a quiet result).
    stats: dict = field(default_factory=dict, repr=False)


@dataclass(slots=True)
class KernelInternals:
    """What :func:`refine_template_with_internals` computed on the way to its
    nodes, held by reference for a caller that keeps evidence (the M-step's
    evidence tables, and replay). Nothing here is read to make the nodes, so
    collecting it cannot change them; a caller must copy before it sorts or
    writes into any of these arrays.

    ``children[k]`` is ``(haplotype_id, ConsensusResult, lo, hi)`` for node
    ``k`` in emission order: the node's consensus is ``cres.consensus[lo:hi]``
    on the pooled column plan, so one frame axis serves every sibling.
    """

    pooled: ConsensusResult
    stats: object  # columns.ColumnStats
    cand: object  # columns.CandidateSet
    states: object | None = None  # covariance.ReadStates
    graph: object | None = None  # covariance.CovarianceGraph
    signatures: list = field(default_factory=list)
    assignments: list = field(default_factory=list)  # covariance.Assignment
    #: (M,) the observed state-tuple of each member before small tuples fold.
    tuple_of_member: np.ndarray | None = None
    #: The tuples that survived as nodes (indices into the tuple space).
    surviving_tuples: np.ndarray | None = None
    #: (len(surviving_tuples),) the emitted node (haplotype id) each surviving
    #: tuple went to. Several tuples share a node when their children were
    #: the same (``fold_same``); otherwise one tuple per node.
    node_of_survivor: np.ndarray | None = None
    children: list = field(default_factory=list)
    #: ``signature_kind[k]`` (:data:`SIGNATURE_KINDS`) for ``signatures[k]``.
    signature_kind: list = field(default_factory=list)
    #: The columns each assignment was resolved on, and the signature each
    #: came from: ``assignments[j].columns == resolved[j]``, a subset of
    #: ``signatures[resolved_of[j]]`` (a signature's homopolymer columns never
    #: distinguish a pattern; one holding nothing else is not resolved).
    resolved: list = field(default_factory=list)
    resolved_of: list = field(default_factory=list)
    #: (V,) bool, the candidates that are homopolymer-length columns under the
    #: run's ``homopolymer_min_run``; None when homopolymer splits are allowed.
    hp_site: np.ndarray | None = None
    #: Per child, in the order children were built (heaviest first): how it is
    #: related to the head of the node it folded into (``FOLD_SAME`` /
    #: ``FOLD_HOMOPOLYMER``), ``None`` for a head.
    fold_kind: list = field(default_factory=list)
    #: Every lone site the sample route tested: dicts with its candidate
    #: columns, kind, per-SAMPLE minor and observing weight (``sample_id``,
    #: ``n_minor``, ``n_total``), the unit-level test (``p``, ``effect``,
    #: ``chi2_per_df``) and whether it split. Kept per sample, not per unit,
    #: so a grouping can be re-tested offline.
    sample_sites: list = field(default_factory=list)


#: What made a signature. ``clique``: a quasi-clique of two or more columns.
#: ``coverage_run``: a collapsed coverage run, kept by its own self-edge.
#: ``leftover``: one column whose partners all went to other signatures, a
#: split on one column that no single-site gate saw (recorded since
#: 2026-11-28). The rest are added by the single-site and sample routes and
#: by the homopolymer rule.
SIGNATURE_KINDS = (
    "clique",
    "coverage_run",
    "leftover",
    "homopolymer_unresolved",
    "single_site",
    "sample",
)


def _candidate_sites(stats, cand) -> np.ndarray | None:
    """``(V,)`` the site of each candidate for ``covariance_graph``: its
    homopolymer run (``ColumnStats.site_id``) when it is an allelic GAP column
    — a length change of the run — and ``-1`` (a site of its own) otherwise.

    A substitution inside a run is a different base, not a length change,
    and pairs normally; so does a coverage column. Not gated on
    ``homopolymer_min_run``: two gap columns of one run are one site whatever
    the threshold for believing a length change.
    """
    if stats.site_id is None:
        return None
    cols = np.asarray(cand.columns, dtype=np.int64)
    allelic = (np.asarray(cand.route) & ROUTE_ALLELIC) != 0
    gap = np.asarray(stats.is_gap, dtype=bool)[cols]
    return np.where(gap & allelic, np.asarray(stats.site_id)[cols], -1).astype(np.int64)


#: What a lone site is (:func:`_lone_sites`).
SITE_SUBSTITUTION = "substitution"
SITE_INDEL = "indel"
SITE_HOMOPOLYMER = "homopolymer"


def _lone_sites(
    stats, cand, graph, signatures, signature_kind, *, homopolymer_min_run: int
) -> list[tuple[np.ndarray, str]]:
    """``[(candidate indices, kind), ...]``: the sites no resolved signature holds.

    A site is a homopolymer run's allelic gap columns together (their
    ``site_id``), else one candidate column. It is *lone* when none of its
    columns is in a resolved signature (a column of an unresolved,
    homopolymer-only signature is), every column is an allelic candidate the
    co-occurrence budget kept, and none is a terminal extension column (an
    explicit mask: replays of older rounds admit those as candidates). A
    homopolymer column inside a resolved signature rides with that
    signature's real site and is never lone. ``kind``: a ``substitution``
    (neither allele a gap), an ``indel`` (gap columns in a run shorter than
    ``homopolymer_min_run``) or a ``homopolymer`` run. Ordered by first column.
    """
    cols = np.asarray(cand.columns, dtype=np.int64)
    n_v = cols.size
    if n_v == 0:
        return []
    in_resolved = np.zeros(n_v, dtype=bool)
    for k, sig in enumerate(signatures):
        if signature_kind[k] != "homopolymer_unresolved":
            in_resolved[np.asarray(sig, dtype=np.int64)] = True
    allelic = (np.asarray(cand.route) & ROUTE_ALLELIC) != 0
    budget = (
        np.asarray(graph.budget_kept, dtype=bool)
        if graph is not None and graph.budget_kept is not None
        else np.ones(n_v, dtype=bool)
    )
    ext = np.isin(np.asarray(stats.column_kind)[cols], (COL_EXT_5P, COL_EXT_3P))
    ok = allelic & budget & ~ext & ~in_resolved
    site = _candidate_sites(stats, cand)
    if site is None:
        site = np.full(n_v, -1, dtype=np.int64)
    is_gap = np.asarray(stats.is_gap, dtype=bool)[cols]
    hp_run = np.asarray(stats.hp_run)[cols]
    groups: dict[tuple, list[int]] = {}
    for v in range(n_v):
        key = ("run", int(site[v])) if site[v] >= 0 else ("col", v)
        groups.setdefault(key, []).append(v)
    out = []
    for members in groups.values():
        m = np.asarray(members, dtype=np.int64)
        if not ok[m].all():
            continue
        if not is_gap[m].any():
            kind = SITE_SUBSTITUTION
        elif (hp_run[m] >= int(homopolymer_min_run)).any():
            kind = SITE_HOMOPOLYMER
        else:
            kind = SITE_INDEL
        out.append((m, kind))
    out.sort(key=lambda site_kind: int(site_kind[0][0]))
    return out


def _site_length_of(cand, site_cols, kind: str) -> np.ndarray | None:
    """The major alleles of a gap site's columns, which make its allele a
    length change (`covariance.site_alleles`); ``None`` for a substitution."""
    if kind == SITE_SUBSTITUTION:
        return None
    return np.asarray(cand.major, dtype=np.int64)[np.asarray(site_cols, dtype=np.int64)]


def _member_units(member_sample: np.ndarray, sample_units) -> np.ndarray:
    """``(M,)`` the unit each member counts in for the sample route; ``-1``
    for an unknown sample and for a sample its unit excludes (``"-"``).

    ``sample_units`` are ``(sample_id, unit)`` pairs; a sample not listed is a
    unit of its own; ``None`` makes every sample its own unit.
    """
    s = np.asarray(member_sample, dtype=np.int64)
    if sample_units is None:
        return np.where(s >= 0, s, -1)
    names = sorted({u for _sid, u in sample_units if u != "-"})
    index = {u: i for i, u in enumerate(names)}
    of = {int(sid): (-1 if u == "-" else index[u]) for sid, u in sample_units}
    out = np.full(s.shape[0], -1, dtype=np.int64)
    base = len(names)
    for sid in np.unique(s[s >= 0]).tolist():
        out[s == sid] = of.get(int(sid), base + int(sid))
    return out


def _signature_kinds(graph, signatures) -> list[str]:
    """The kind of each ``quasi_cliques`` signature (see :data:`SIGNATURE_KINDS`)."""
    edges = np.asarray(graph.edges, dtype=np.int64).reshape(-1, 2)
    self_v = set(edges[edges[:, 0] == edges[:, 1], 0].tolist())
    out = []
    for s in signatures:
        if len(s) >= 2:
            out.append("clique")
        elif int(s[0]) in self_v:
            out.append("coverage_run")
        else:
            out.append("leftover")
    return out


def specs_from_assignments(
    rows,
    read_seq: dict[str, str],
) -> list[MemberSpec]:
    """Build PWM members straight from the E-step's minimap2 alignments.

    ``rows`` are dicts with ``read_id, cigar, t_start, q_start, weight``. The
    orientation is fixed: minimap2 emits query→target, so the template is the
    reference and ``centroid_is_query`` is False.
    """
    out: list[MemberSpec] = []
    for i, r in enumerate(rows):
        cig = r.get("cigar")
        if not cig:
            continue
        out.append(
            MemberSpec(
                member_seq=read_seq[r["read_id"]],
                weight=float(r.get("weight", 1.0)),
                cigar=cig,
                centroid_is_query=False,
                ref_start=int(r["t_start"]),
                member_start=int(r["q_start"]),
                member_id=i,
            )
        )
    return out


def _ALLELE_CHAR(v: int) -> str:
    """One character per signature column, for the human-facing node label."""
    if v == cv.MAJOR:
        return "="
    if v == cv.UNOBSERVED:
        return "."
    if v == cv.UNCOVERED:
        return "~"
    return "ACGT-"[v - 1]


def _sig_eps(cand, signatures) -> np.ndarray:
    """Per-column epsilon over the concatenated signature columns."""
    if not signatures:
        return np.zeros(0, dtype=np.float64)
    return np.clip(np.concatenate([cand.eps[s] for s in signatures]), 1e-9, 0.5 - 1e-9)


def _log_odds(eps: np.ndarray) -> np.ndarray:
    """``log((1 − ε)/ε)`` — the per-column weight of a disagreement."""
    return np.log((1.0 - eps) / eps) if eps.size else np.zeros(0, dtype=np.float64)


def _support_span(cres: ConsensusResult) -> tuple[int, int]:
    """``[lo, hi)`` of the child's consensus that its own reads cover.

    A child built on the POOLED column plan still has a column for every
    position of the parent, and ``_call_winner`` falls back to the template
    base where nobody voted — so a node whose reads all start 200 nt in would
    otherwise emit the parent's first 200 nt as its own reference, sequence no
    read of that node ever supported. Trimming to the covered span is what
    makes consensus **length** an output of the signature, and it is the
    direct answer to references inflating without bound (mean 1,558 → 2,346 nt
    across six rounds while their ORFs shrank).

    Only the flanks are trimmed. An interior hole means the node spans two
    disjoint regions, and splicing those together would fabricate a junction —
    strictly worse than carrying the parent's base through it.
    """
    f = cres.frame_of_cons
    if f is None or f.size == 0:
        return 0, 0
    covered = cres.pwm[f].sum(axis=1) > 0
    if not covered.any():
        return 0, 0
    lo = int(np.argmax(covered))
    hi = covered.shape[0] - int(np.argmax(covered[::-1]))
    return lo, hi


#: What a node's ends are (``MStepParams.node_extent``). ``"median"``
#: (2026-11-20): the median start and median end of its own reads — under
#: the E-step's extent rule its reads all end within the tolerance of the
#: template's ends, and the median follows their mode, so a template's ends
#: settle on the start and cleavage sites its reads share. ``"union"``: every
#: column any one of its reads covers, as before, which made a template as
#: long as the longest of its reads and most of its reads shorter than it.
NODE_EXTENTS = ("median", "union")


def _weighted_median(values: np.ndarray, weights: np.ndarray, *, upper: bool) -> int:
    """The lower (or upper) weighted median of integer ``values``."""
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    half = cum[-1] / 2.0
    at = np.searchsorted(cum, half, side="right" if upper else "left")
    return int(values[order][min(int(at), order.shape[0] - 1)])


def _node_span(cres: ConsensusResult, node_extent: str = "union") -> tuple[int, int]:
    """``[lo, hi)`` of ``cres.consensus`` a node keeps, per ``node_extent``.

    ``"median"`` keeps from the lower weighted median of its reads' starts
    to the upper weighted median of their ends (in PWM columns, then the
    consensus bases inside), within the covered span; a node whose reads
    give no span keeps the covered span.
    """
    if node_extent not in NODE_EXTENTS:
        raise ValueError(f"node_extent must be one of {NODE_EXTENTS}, got {node_extent!r}")
    lo, hi = _support_span(cres)
    if node_extent == "union" or hi <= lo or not len(cres.members):
        return lo, hi
    span_lo, span_hi = member_spans(cres)
    w = np.array([float(m.weight) for m in cres.members], dtype=np.float64)
    ok = (span_hi > span_lo) & (w > 0)
    if not ok.any():
        return lo, hi
    start = _weighted_median(span_lo[ok], w[ok], upper=False)
    end = _weighted_median(span_hi[ok], w[ok], upper=True)
    f = np.asarray(cres.frame_of_cons)
    m_lo = int(np.searchsorted(f, start, side="left"))
    m_hi = int(np.searchsorted(f, end, side="left"))
    n_lo, n_hi = max(lo, m_lo), min(hi, m_hi)
    return (n_lo, n_hi) if n_hi > n_lo else (lo, hi)


def _tuple_patterns(assignments, tuples: np.ndarray) -> np.ndarray:
    """``(T, ΣS)`` concatenated pattern vector for each distinct state-tuple."""
    if not assignments:
        return np.zeros((tuples.shape[0], 0), dtype=np.int8)
    return np.concatenate(
        [a.patterns[tuples[:, j]] for j, a in enumerate(assignments)], axis=1
    )


def _fold_small_tuples(
    keys: np.ndarray,
    mass: np.ndarray,
    inverse: np.ndarray,
    patterns: np.ndarray,
    weights: np.ndarray,
    column_weight: np.ndarray,
    *,
    min_node_reads: float,
    max_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the heaviest tuples; send the rest to the nearest survivor.

    "Nearest" is the same ε-weighted metric §3g assigns reads by, applied one
    level up — which is the point of deleting modal absorption. Folding an
    unsupported combination into the *modal* node regardless of distance is
    what let a read that actively disagreed be counted as agreeing.
    """
    order = np.argsort(-mass, kind="stable")
    survivors = [int(t) for t in order if mass[t] >= min_node_reads][:max_nodes]
    if not survivors:
        survivors = [int(order[0])]
    surv = np.asarray(survivors, dtype=np.int64)
    remap = np.empty(keys.shape[0], dtype=np.int64)
    remap[surv] = np.arange(surv.shape[0])
    lost = np.setdiff1d(np.arange(keys.shape[0]), surv, assume_unique=False)
    if lost.size:
        diff = patterns[lost][:, None, :] != patterns[surv][None, :, :]
        remap[lost] = np.argmin(diff @ column_weight, axis=1)
    labels = remap[inverse]
    new_mass = np.bincount(labels, weights=weights, minlength=surv.shape[0])
    return labels, new_mass, surv


#: ``ConsensusResult.winner`` code of a gap (``consensus._GAP``).
_WINNER_GAP = 4


def _frame_span(cres: ConsensusResult, lo: int, hi: int) -> tuple[int, int] | None:
    """``[first, last + 1)`` frame columns of consensus bases ``[lo, hi)``."""
    if hi <= lo:
        return None
    f = np.asarray(cres.frame_of_cons)
    return int(f[lo]), int(f[hi - 1]) + 1


def same_children(
    built: list[tuple[ConsensusResult, int, int]],
    *,
    tol_5p: int,
    tol_3p: int,
    short_tol_div: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of children the template graph would call the same.

    ``built[k]`` is ``(cres, lo, hi)``: child ``k`` emits
    ``cres.consensus[lo:hi]``, and every child is on ONE column plan. Two
    children are the same when their emitted SEQUENCES agree wherever both
    reach, and neither reaches beyond the other at either end by more than
    the graph's tolerance for the shorter (``min(tol, len //
    short_tol_div)``, :func:`~.graph.effective_tolerance`): the graph's
    ``equivalent`` relation with no edits.

    The plan says only where each child starts: how many bases the earlier
    one emits before the later one's first column is its 5' reach. From
    there the two strings are compared base for base — not their columns,
    since two co-optimal placements of a deletion in a homopolymer are
    different columns and the same sequence (Codex's review, 2026-11-25).

    Returns ``(a, b, off_5p, off_3p)``: the pairs, and how many bases ``b``
    reaches beyond ``a`` at each end (negative: ``a`` beyond ``b``).
    """
    spans = [_frame_span(c, lo, hi) for c, lo, hi in built]
    winners = [np.asarray(c.winner) for c, _lo, _hi in built]
    seqs = [c.consensus[lo:hi] for c, lo, hi in built]

    def bases(k: int, x: int, y: int) -> int:
        return int((winners[k][x:y] != _WINNER_GAP).sum())

    out: tuple[list, list, list, list] = ([], [], [], [])
    for i in range(len(built)):
        for j in range(i + 1, len(built)):
            if spans[i] is None or spans[j] is None:
                continue
            (si, ei), (sj, ej) = spans[i], spans[j]
            if min(ei, ej) <= max(si, sj):
                continue
            off_5p = bases(j, sj, si) if sj < si else -bases(i, si, sj)
            # Each string from where the other begins.
            ti, tj = seqs[i][max(0, -off_5p) :], seqs[j][max(0, off_5p) :]
            n = min(len(ti), len(tj))
            if n == 0 or ti[:n] != tj[:n]:
                continue
            off_3p = len(tj) - len(ti)
            cap = min(len(seqs[i]), len(seqs[j])) // short_tol_div
            if abs(off_5p) <= min(tol_5p, cap) and abs(off_3p) <= min(tol_3p, cap):
                for col, v in zip(out, (i, j, off_5p, off_3p)):
                    col.append(v)
    return tuple(np.asarray(col, dtype=np.int64) for col in out)


def homopolymer_same_children(
    built: list[tuple[ConsensusResult, int, int]],
    *,
    tol_5p: int,
    tol_3p: int,
    short_tol_div: int,
    min_run: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of children whose emitted sequences differ ONLY in
    homopolymer run lengths, with ends within the tolerances.

    ``built[k]`` is ``(cres, lo, hi)`` as for :func:`same_children`. Every
    child is on one column plan, so a pair is cut at the SAME plan columns at
    both ends of the frame span they share, ``[max(starts), min(ends))``:
    whatever either reaches beyond that is extent, measured in bases there
    and judged against the tolerance exactly as :func:`same_children` judges
    it, and inside it the two strings cover the same region and are compared
    by :func:`~..variants.homopolymer_equivalent`. No alignment, so the
    answer does not depend on where an indel was placed within a run.

    Returns ``(a, b, n_edits)``: the pairs, and the length change between
    them over the shared span, always at least 1 — a pair that is the same
    there is :func:`same_children`'s, so that ``fold_same`` alone decides it.
    """
    spans = [_frame_span(c, lo, hi) for c, lo, hi in built]
    winners = [np.asarray(c.winner) for c, _lo, _hi in built]
    seqs = [c.consensus[lo:hi] for c, lo, hi in built]

    def bases(k: int, x: int, y: int) -> int:
        return int((winners[k][x:y] != _WINNER_GAP).sum())

    out: tuple[list, list, list] = ([], [], [])
    for i in range(len(built)):
        for j in range(i + 1, len(built)):
            if spans[i] is None or spans[j] is None:
                continue
            (si, ei), (sj, ej) = spans[i], spans[j]
            lo_f, hi_f = max(si, sj), min(ei, ej)
            if hi_f <= lo_f:
                continue
            off_5p = bases(j, sj, si) if sj < si else -bases(i, si, sj)
            off_3p = bases(j, ei, ej) if ej > ei else -bases(i, ej, ei)
            cap = min(len(seqs[i]), len(seqs[j])) // short_tol_div
            if abs(off_5p) > min(tol_5p, cap) or abs(off_3p) > min(tol_3p, cap):
                continue
            ci, cj = built[i][0].consensus, built[j][0].consensus
            a_i = bases(i, 0, lo_f)
            a_j = bases(j, 0, lo_f)
            shared_i = ci[a_i : a_i + bases(i, lo_f, hi_f)]
            shared_j = cj[a_j : a_j + bases(j, lo_f, hi_f)]
            n = homopolymer_equivalent(shared_i, shared_j, min_run=min_run)
            # At least one run length differs: a pair the same over the span
            # is sameness, `fold_same`'s to decide, not this rule's.
            if n is not None and n > 0:
                for col, v in zip(out, (i, j, n)):
                    col.append(v)
    return tuple(np.asarray(col, dtype=np.int64) for col in out)


#: How a folded child is related to the head of its node (``fold_kind``).
FOLD_SAME = "same"
FOLD_HOMOPOLYMER = "homopolymer"


def _fold_groups(
    built: list[tuple[ConsensusResult, int, int]],
    *,
    tol_5p: int,
    tol_3p: int,
    short_tol_div: int,
    same: bool = True,
    hp_min_run: int | None = None,
    protected: np.ndarray | None = None,
) -> tuple[np.ndarray, list]:
    """``(head, kind)``: the child each child folds into (itself if none),
    and how a folded child is related to its head (``FOLD_SAME`` /
    ``FOLD_HOMOPOLYMER``; ``None`` for a head).

    ``built`` is heaviest first. Two children are related when they are the
    same (:func:`same_children`, if ``same``) or differ only in homopolymer
    length (:func:`homopolymer_same_children`, if ``hp_min_run`` is given),
    and a pair marked in ``protected`` (``(n, n)`` bool) is never related by
    the length rule: a split the sample route made on purpose. The heaviest
    child not yet in a group starts one, and takes, heaviest first, each
    child related to EVERY member so far. Neither relation is transitive (a
    child lacking 20 nt at one end can be the same as two that differ inside
    those 20 nt; A and B, B and C can differ in length at different runs
    while A and C also differ by a base), so holding every pair to it keeps
    a chain of tolerances from joining what no pair would (Codex's review,
    2026-11-25).
    """
    n = len(built)
    head = np.arange(n, dtype=np.int64)
    kind: list = [None] * n
    is_same = np.zeros((n, n), dtype=bool)
    is_hp = np.zeros((n, n), dtype=bool)
    tol = dict(tol_5p=tol_5p, tol_3p=tol_3p, short_tol_div=short_tol_div)
    if same:
        a, b, _, _ = same_children(built, **tol)
        is_same[a, b] = is_same[b, a] = True
    if hp_min_run is not None:
        a, b, _n = homopolymer_same_children(built, min_run=int(hp_min_run), **tol)
        is_hp[a, b] = is_hp[b, a] = True
        if protected is not None:
            is_hp &= ~np.asarray(protected, dtype=bool)
    related = is_same | is_hp
    if not related.any():
        return head, kind
    grouped = np.zeros(n, dtype=bool)
    for k in range(n):
        if grouped[k]:
            continue
        grouped[k] = True
        members = [k]
        for m in range(k + 1, n):
            if not grouped[m] and related[m, members].all():
                members.append(m)
                grouped[m] = True
                head[m] = k
                kind[m] = FOLD_SAME if is_same[m, k] else FOLD_HOMOPOLYMER
    return head, kind


def _same_groups(
    built: list[tuple[ConsensusResult, int, int]],
    *,
    tol_5p: int,
    tol_3p: int,
    short_tol_div: int,
) -> np.ndarray:
    """``head[k]``: the child that child ``k`` folds into (itself if none),
    by sameness alone — :func:`_fold_groups` without the length rule."""
    head, _kind = _fold_groups(
        built, tol_5p=tol_5p, tol_3p=tol_3p, short_tol_div=short_tol_div
    )
    return head


def _annotate_orf(node: RefinedTemplate, min_aa_length: int) -> RefinedTemplate:
    """The longest sense ORF of the node's consensus, at or above the floor."""
    hit = best_sense_orf(node.consensus, min_aa_length=min_aa_length)
    if hit is not None:
        node.protein, node.orf_start, node.orf_end = hit
    return node


def pooled_node_with_consensus(
    frame: str,
    members: list[MemberSpec],
    *,
    template_id: int = 0,
    haplotype_id: int = 0,
    min_aa_length: int = 30,
    fold_insertions: bool = True,
    min_insertion_support: float = 2.0,
    min_extension_support: float | None = 3.0,
    node_extent: str = "union",
) -> tuple[RefinedTemplate | None, ConsensusResult | None]:
    """:func:`pooled_node`, also returning the consensus it was cut from —
    what a replay of a final-merge rebuild shows reads against."""
    if not members:
        return None, None
    cres = frame_consensus(
        frame,
        members,
        frame_weight=0.0,
        fold_insertions=fold_insertions,
        min_insertion_support=min_insertion_support,
        min_extension_support=min_extension_support,
    )
    lo, hi = _node_span(cres, node_extent)
    cres.node_span = (lo, hi)
    if hi <= lo:
        return None, cres
    w = float(sum(m.weight for m in members))
    node = RefinedTemplate(
        parent_template_id=template_id,
        haplotype_id=haplotype_id,
        consensus=cres.consensus[lo:hi],
        n_reads=int(round(w)),
        node_weight=w,
        n_inserted_columns=cres.n_inserted_columns,
        n_extended_5p=cres.n_extended_5p,
        n_extended_3p=cres.n_extended_3p,
        n_trimmed_5p=lo,
        n_trimmed_3p=len(cres.consensus) - hi,
        member_ids=np.arange(len(members), dtype=np.int64),
    )
    return _annotate_orf(node, min_aa_length), cres


def pooled_node(
    frame: str,
    members: list[MemberSpec],
    *,
    template_id: int = 0,
    haplotype_id: int = 0,
    min_aa_length: int = 30,
    fold_insertions: bool = True,
    min_insertion_support: float = 2.0,
    min_extension_support: float | None = 3.0,
    node_extent: str = "union",
) -> RefinedTemplate | None:
    """One node from every member, with no split: the consensus step alone.

    What the final merge rebuilds a survivor from. The members are the pooled
    reads of every node the survivor absorbed, aligned to ITS consensus, and
    the result is the same consensus the M-step would have built for a
    template that recruited exactly those reads — trimmed to the span they
    cover, extended where enough of them reach past it — with its ORF called
    on that. ``None`` when nothing was covered.
    """
    node, _ = pooled_node_with_consensus(
        frame,
        members,
        template_id=template_id,
        haplotype_id=haplotype_id,
        min_aa_length=min_aa_length,
        fold_insertions=fold_insertions,
        min_insertion_support=min_insertion_support,
        min_extension_support=min_extension_support,
        node_extent=node_extent,
    )
    return node


def _sample_route(
    internals,
    states,
    stats,
    cand,
    graph,
    signatures,
    assignments,
    *,
    is_gap,
    hp_site,
    member_sample,
    sample_units,
    test,
    alpha,
    min_effect,
    overdispersion,
    min_reads,
    min_sample_reads,
    min_frac,
    homopolymer_min_run,
    max_sites,
) -> None:
    """Split lone sites whose minor-allele share differs between samples.

    The lone sites the frequency route did not take — homopolymer runs, and
    substitutions or indels below its bar — are tested when their minor
    pattern clears ``min_reads`` and ``min_frac``: per unit (an individual;
    `_member_units`), the minor weight against the weight observing the site,
    by `covariance.sample_heterogeneity`. A site splits (two-state, as the
    frequency route) at ``p < alpha`` and ``V >= min_effect``; at most
    ``max_sites``, strongest effect first. Every tested site is recorded per
    sample in ``internals.sample_sites``. Nothing else in the M-step reads a
    read's sample.
    """
    units = _member_units(member_sample, sample_units)
    if np.unique(units[units >= 0]).size < 2:
        return
    w = np.asarray(states.weight, dtype=np.float64)
    split_queue = []
    for site_cols, kind in _lone_sites(
        stats,
        cand,
        graph,
        signatures,
        internals.signature_kind,
        homopolymer_min_run=homopolymer_min_run,
    ):
        gu = ~is_gap[site_cols] if hp_site is not None else None
        lo = _site_length_of(cand, site_cols, kind)
        minor, mass, depth = cv.site_minor(states, site_cols, gap_unobserved=gu, length_of=lo)
        if minor is None or depth <= 0 or mass < min_reads or mass / depth < min_frac:
            continue
        _x, seen, allele = cv.site_alleles(states, site_cols, gap_unobserved=gu, length_of=lo)
        carries = seen & (allele == minor)
        ok_u = seen & (units >= 0)
        n_units = int(units.max()) + 1 if (units >= 0).any() else 0
        nu = np.bincount(units[ok_u], weights=w[ok_u], minlength=n_units)
        xu = np.bincount(units[ok_u & carries], weights=w[ok_u & carries], minlength=n_units)
        p, v_eff, per_df, k = cv.sample_heterogeneity(
            xu, nu, test=test, overdispersion=overdispersion, min_sample_reads=min_sample_reads
        )
        split = k >= 2 and p < alpha and v_eff >= min_effect
        samples = np.unique(member_sample[seen & (member_sample >= 0)])
        n_total = np.array([w[seen & (member_sample == sid)].sum() for sid in samples])
        n_minor = np.array([w[carries & (member_sample == sid)].sum() for sid in samples])
        internals.sample_sites.append(
            {
                "columns": np.asarray(site_cols, dtype=np.int64),
                "kind": kind,
                "sample_id": samples.astype(np.int64),
                "n_minor": n_minor,
                "n_total": n_total,
                "p": float(p),
                "effect": float(v_eff),
                "chi2_per_df": float(per_df),
                "split": bool(split),
            }
        )
        if split:
            split_queue.append(
                (v_eff, mass, site_cols, minor, gu, lo, len(internals.sample_sites) - 1)
            )
    split_queue.sort(key=lambda c: (-c[0], -c[1], int(c[2][0])))
    for site in internals.sample_sites:
        site["split"] = False
    for _v, _m, site_cols, minor, gu, lo, at in split_queue[: max(0, int(max_sites))]:
        internals.sample_sites[at]["split"] = True
        assignments.append(
            cv.resolve_site(
                states,
                site_cols,
                minor,
                eps=cand.eps[site_cols],
                gap_unobserved=gu,
                length_of=lo,
            )
        )
        signatures.append(np.asarray(site_cols, dtype=np.int32))
        internals.signature_kind.append("sample")
        internals.resolved.append(np.asarray(site_cols, dtype=np.int64))
        internals.resolved_of.append(len(signatures) - 1)


def refine_template_with_internals(
    frame: str,
    members: list[MemberSpec],
    *,
    template_id: int = 0,
    n_assigned: float | None = None,
    error_model: ErrorModel | None = None,
    overdispersion: float = 0.01,
    eps_floor: float = 0.0,
    f_min: float = 0.02,
    a_min: float = 3.0,
    q_candidate: float = 0.01,
    q_edge: float = 0.01,
    gamma: float = 0.6,
    local_window: int = 200,
    boundary_tolerance: int = 10,
    max_candidate_columns: int = 512,
    max_cooccurrence_budget: float = 2e8,
    max_nodes: int = 8,
    min_node_reads: float = 2.0,
    min_aa_length: int = 30,
    coverage_route: bool = True,
    fold_insertions: bool = True,
    min_insertion_support: float = 2.0,
    min_extension_support: float | None = 3.0,
    node_extent: str = "union",
    candidate_extensions: bool = False,
    fold_same: bool = True,
    same_tol_5p: int = 30,
    same_tol_3p: int = 30,
    same_short_tol_div: int = 10,
    homopolymer_one_site: bool = True,
    min_linkage_phi: float = 0.5,
    depletion_max_ratio: float = 0.25,
    homopolymer_splits: bool = False,
    homopolymer_min_run: int = 2,
    single_site_min_frac: float = 0.2,
    single_site_min_reads: float = 20.0,
    single_site_indels: bool = False,
    single_site_max_sites: int = 3,
    sample_splits: bool = True,
    sample_split_test: str = "adjusted-chi2",
    sample_split_alpha: float = 1e-4,
    sample_split_min_effect: float = 0.3,
    sample_split_overdispersion: float = 0.01,
    sample_split_min_reads: float = 10.0,
    sample_split_min_sample_reads: float = 5.0,
    sample_split_min_frac: float = 0.05,
    sample_units: tuple | None = None,
    member_sample: np.ndarray | None = None,
) -> tuple[list[RefinedTemplate], KernelInternals | None]:
    """:func:`refine_template`, also returning what it computed on the way.

    The one implementation of the M-step kernel: the round loop and replay
    both run it, so a replay cannot drift from the run it re-creates.

    ``candidate_extensions=False`` (2026-11-24): a terminal extension column
    of the pooled plan (``COL_EXT_5P`` / ``COL_EXT_3P``) is not a candidate.
    Under the extent rule a read joins a template only with both ends within
    the tolerance, so how far each read runs past the template's ends is
    extent, the E-step's question, and never a reason to split. Yet a read
    anchored at an end votes a gap in that end's extension block and a read
    that runs past votes its own bases (``consensus._covers_junction``), so
    every extension column reads as a base-versus-gap allele, and a set of
    reads sharing an alternative start or cleavage site is a perfect clique
    to the covariance test. On the Nov2026 run that split templates on
    molecule ends whose children then differed only outside their median
    extent. Interior insertion columns, at the first and last junctions
    too, stay candidates. ``call_variants`` applies the same rule.

    ``fold_same=True`` (2026-11-24): children the template graph would call
    the same — ``equivalent`` with no edits, ends within ``same_tol_5p`` /
    ``same_tol_3p`` (capped at a ``same_short_tol_div``-th of the shorter) —
    are one node (:func:`same_children`). A split exists to separate
    sequences; one whose children emit the same sequence separated nothing,
    and left the merge's kin guard to keep them apart in every later round.
    On the Nov2026 run 72% of round 12's splits had such children, because a
    node keeps its reads' median extent and the columns a split used can
    lie outside it. Folded children are pooled and their consensus built
    once more on the pooled plan; the node's ``allele_string`` is its
    heaviest child's. Haplotype ids stay ordered by weight, and a template
    with no same children is emitted exactly as before.

    ``member_sample`` (``(M,)`` int, -1 where unknown) is each member's
    demux sample, parallel to ``members``. Only the sample route reads it.
    """
    if not members:
        return [], None
    model = error_model or ErrorModel()
    pooled = frame_consensus(
        frame,
        members,
        frame_weight=0.0,
        fold_insertions=fold_insertions,
        min_insertion_support=min_insertion_support,
        min_extension_support=min_extension_support,
    )
    w = np.array([float(m.weight) for m in members], dtype=np.float64)
    total_reads = float(w.sum())

    stats = column_stats(
        pooled,
        model=model,
        n_assigned=float(n_assigned if n_assigned is not None else total_reads),
        eps_floor=eps_floor,
        local_window=local_window,
        boundary_tolerance=boundary_tolerance,
    )
    eligible = (
        None
        if candidate_extensions
        else ~np.isin(stats.column_kind, (COL_EXT_5P, COL_EXT_3P))
    )
    cand = candidate_columns(
        stats,
        f_min=f_min,
        a_min=a_min,
        q_candidate=q_candidate,
        overdispersion=overdispersion,
        max_columns=max_candidate_columns,
        coverage_route=coverage_route,
        eligible=eligible,
    )
    internals = KernelInternals(pooled=pooled, stats=stats, cand=cand)

    diag: dict = {
        "n_reads": total_reads,
        "n_columns": int(stats.n_columns),
        "n_candidates": int(cand.columns.size),
        "n_allelic": cand.n_allelic,
        "n_coverage": cand.n_coverage,
        "n_collapsed": cand.n_collapsed,
        "n_candidates_capped": cand.n_capped,
        "n_excluded_extension": cand.n_excluded,
        "disagreements": disagreement_stats(pooled),
    }

    signatures: list[np.ndarray] = []
    assignments: list[cv.Assignment] = []
    if cand.columns.size:
        events = member_allele_events(pooled, cand.columns, major=cand.major)
        states = cv.read_states(events, cand, w)
        graph = cv.covariance_graph(
            states,
            cand,
            q_edge=q_edge,
            max_cooccurrence_budget=max_cooccurrence_budget,
            site_id=_candidate_sites(stats, cand) if homopolymer_one_site else None,
            min_linkage_phi=min_linkage_phi,
            depletion_max_ratio=depletion_max_ratio,
        )
        diag.update(
            n_pairs_seen=graph.n_pairs_seen,
            n_pairs_same_site=graph.n_pairs_same_site,
            n_pairs_below_linkage=graph.n_pairs_below_linkage,
            n_tested_pairs=graph.n_tested,
            n_significant_edges=graph.n_significant,
            n_retained=int(graph.keep.sum()),
            n_columns_dropped=graph.n_columns_dropped,
            sum_k2=graph.sum_k2,
        )
        signatures = cv.quasi_cliques(graph, gamma=gamma)
        internals.signature_kind = _signature_kinds(graph, signatures)
        cols = np.asarray(cand.columns, dtype=np.int64)
        is_gap = np.asarray(stats.is_gap, dtype=bool)[cols]
        hp_site = None
        if not homopolymer_splits:
            # A length change of a homopolymer run: either allele a gap, in a
            # context run of at least `homopolymer_min_run`. is_hp and the
            # error model are not touched.
            hp_site = is_gap & (
                np.asarray(stats.hp_run)[cols] >= int(homopolymer_min_run)
            )
        internals.hp_site = hp_site
        for k, sig in enumerate(signatures):
            res = sig if hp_site is None else sig[~hp_site[sig]]
            if res.size == 0:
                # Nothing in it but run lengths: recorded, not resolved.
                internals.signature_kind[k] = "homopolymer_unresolved"
                continue
            assignments.append(
                cv.resolve_signature(
                    states,
                    res,
                    eps=cand.eps[res],
                    a_min=a_min,
                    max_patterns=max_nodes,
                    # A gap at a substitution column says nothing about its
                    # base (an N does the same); see `resolve_signature`.
                    gap_unobserved=None if hp_site is None else ~is_gap[res],
                )
            )
            internals.resolved.append(res)
            internals.resolved_of.append(k)
        if single_site_min_frac > 0:
            # A site with no covarying partner splits on its own minor allele
            # when that allele is frequent and supported enough (2026-11-28,
            # ledger #85): genotype-perfect alleles and paralog differences
            # that covariance can never sort. Substitutions, unless indels are
            # admitted; homopolymer runs only when their lengths may split.
            allowed = {SITE_SUBSTITUTION}
            if single_site_indels:
                allowed.add(SITE_INDEL)
            if homopolymer_splits:
                allowed.add(SITE_HOMOPOLYMER)
            chosen = []
            for site_cols, kind in _lone_sites(
                stats,
                cand,
                graph,
                signatures,
                internals.signature_kind,
                homopolymer_min_run=homopolymer_min_run,
            ):
                if kind not in allowed:
                    continue
                gu = ~is_gap[site_cols] if hp_site is not None else None
                lo = _site_length_of(cand, site_cols, kind)
                minor, mass, depth = cv.site_minor(
                    states, site_cols, gap_unobserved=gu, length_of=lo
                )
                if minor is None or depth <= 0:
                    continue
                frac = mass / depth
                if frac >= single_site_min_frac and mass >= single_site_min_reads:
                    chosen.append((frac, mass, site_cols, minor, gu, lo))
            chosen.sort(key=lambda c: (-c[0], -c[1], int(c[2][0])))
            for _frac, _mass, site_cols, minor, gu, lo in chosen[: int(single_site_max_sites)]:
                assignments.append(
                    cv.resolve_site(
                        states,
                        site_cols,
                        minor,
                        eps=cand.eps[site_cols],
                        gap_unobserved=gu,
                        length_of=lo,
                    )
                )
                signatures.append(np.asarray(site_cols, dtype=np.int32))
                internals.signature_kind.append("single_site")
                internals.resolved.append(np.asarray(site_cols, dtype=np.int64))
                internals.resolved_of.append(len(signatures) - 1)
        n_lone_signatures = internals.signature_kind.count("single_site")
        if sample_splits and member_sample is not None and n_lone_signatures < int(
            single_site_max_sites
        ):
            _sample_route(
                internals,
                states,
                stats,
                cand,
                graph,
                signatures,
                assignments,
                is_gap=is_gap,
                hp_site=hp_site,
                member_sample=np.asarray(member_sample, dtype=np.int64),
                sample_units=sample_units,
                test=sample_split_test,
                alpha=sample_split_alpha,
                min_effect=sample_split_min_effect,
                overdispersion=sample_split_overdispersion,
                min_reads=sample_split_min_reads,
                min_sample_reads=sample_split_min_sample_reads,
                min_frac=sample_split_min_frac,
                homopolymer_min_run=homopolymer_min_run,
                max_sites=int(single_site_max_sites) - n_lone_signatures,
            )
        internals.states = states
        internals.graph = graph
        internals.signatures = signatures
        internals.assignments = assignments
    resolved = internals.resolved
    diag["n_signatures"] = len(resolved)
    diag["n_signatures_leftover"] = internals.signature_kind.count("leftover")
    diag["n_signatures_homopolymer"] = internals.signature_kind.count(
        "homopolymer_unresolved"
    )
    diag["n_signatures_single_site"] = internals.signature_kind.count("single_site")
    diag["n_signatures_sample"] = internals.signature_kind.count("sample")
    diag["n_sample_sites_tested"] = len(internals.sample_sites)

    # Only the columns that distinguish a node are declared on it.
    declared = (
        np.concatenate([cand.columns[r] for r in resolved])
        if resolved
        else np.empty(0, dtype=np.int64)
    )
    declared.sort()

    def _child(idx: np.ndarray) -> tuple[ConsensusResult, int, int]:
        hap = [members[int(i)] for i in idx]
        # Children are built on the POOLED column plan. On their own plans each
        # would have a different column space, and a position taken from the
        # parent would address a different base in every child.
        cres = (
            pooled
            if len(hap) == len(members)
            else frame_consensus(
                frame,
                hap,
                frame_weight=0.0,
                plan=pooled.plan,
                fold_insertions=fold_insertions,
                min_insertion_support=min_insertion_support,
                min_extension_support=min_extension_support,
                # Its reads were projected onto this frame for the pool.
                projections=[pooled.projections[int(i)] for i in idx],
                member_codes=[pooled.member_codes[int(i)] for i in idx],
            )
        )
        lo, hi = _node_span(cres, node_extent)
        cres.node_span = (lo, hi)
        return cres, lo, hi

    def _node(
        hid: int,
        idx: np.ndarray,
        allele: str,
        built: tuple[ConsensusResult, int, int] | None = None,
    ) -> RefinedTemplate:
        cres, lo, hi = built if built is not None else _child(idx)
        consensus = cres.consensus[lo:hi]
        internals.children.append((hid, cres, lo, hi))
        # Declared columns are PWM columns; each child reports them in its own
        # consensus coordinates and drops the ones it has no base for (a
        # minority insertion exists for the node that carries it and nowhere
        # else — which is exactly the right answer), and the ones its own
        # reads do not reach.
        child_cols = np.array(
            [
                int(cres.cons_of_frame[c]) - lo
                for c in declared
                if lo <= cres.cons_of_frame[c] < hi
            ],
            dtype=np.int64,
        )
        node = RefinedTemplate(
            parent_template_id=template_id,
            haplotype_id=hid,
            consensus=consensus,
            n_reads=int(round(float(w[idx].sum()))),
            node_weight=float(w[idx].sum()),
            allele_string=allele,
            declared_variants=child_cols,
            n_inserted_columns=cres.n_inserted_columns,
            n_extended_5p=cres.n_extended_5p,
            n_extended_3p=cres.n_extended_3p,
            n_trimmed_5p=lo,
            n_trimmed_3p=len(cres.consensus) - hi,
            member_ids=np.asarray(idx, dtype=np.int64),
            stats=diag if hid == 0 else {},
        )
        return _annotate_orf(node, min_aa_length)

    diag["n_folded_same"] = 0
    diag["n_folded_homopolymer"] = 0
    if not assignments:
        diag["n_nodes"] = 1
        return [_node(0, np.arange(len(members)), "")], internals

    # One node per observed state-tuple. Not per signature: two independent
    # signatures give up to four templates, and two marginals would each count
    # every read once — twice in total.
    state = np.stack([a.labels for a in assignments], axis=1)
    keys, inverse = np.unique(state, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    mass = np.bincount(inverse, weights=w, minlength=keys.shape[0])
    labels, new_mass, surv = _fold_small_tuples(
        keys,
        mass,
        inverse,
        _tuple_patterns(assignments, keys),
        w,
        _log_odds(_sig_eps(cand, resolved)),
        min_node_reads=min_node_reads,
        max_nodes=max_nodes,
    )
    diag["n_tuples_observed"] = int(keys.shape[0])
    internals.tuple_of_member = inverse
    internals.surviving_tuples = surv

    pats = _tuple_patterns(assignments, keys[surv])
    order = np.argsort(-new_mass, kind="stable")
    # Every surviving tuple's child, heaviest first, built before any node is
    # emitted: whether two of them are one node is decided on what they
    # would emit.
    idx_of = [np.flatnonzero(labels == t) for t in order.tolist()]
    built = [_child(idx) for idx in idx_of]
    head = np.arange(len(built), dtype=np.int64)
    fold_kind: list = [None] * len(built)
    # Children a sample-route split separated are never folded by the length
    # rule: that split was made on purpose, on evidence the rule cannot see.
    protected = None
    sample_j = [
        j
        for j, k in enumerate(internals.resolved_of)
        if internals.signature_kind[k] == "sample"
    ]
    if sample_j and len(built) > 1:
        tup = keys[surv][order][:, sample_j]
        protected = (tup[:, None, :] != tup[None, :, :]).any(axis=2)
    if (fold_same or not homopolymer_splits) and len(built) > 1:
        # Children that are the same, and — unless homopolymer splits are
        # allowed — children whose emitted sequences differ only in run
        # length, are one node: the length rule's guarantee, whatever made
        # the split (a homopolymer pattern inside a signature with a real
        # site, a consensus call at a hotspot, a leftover signature).
        head, fold_kind = _fold_groups(
            built,
            tol_5p=same_tol_5p,
            tol_3p=same_tol_3p,
            short_tol_div=same_short_tol_div,
            same=fold_same,
            hp_min_run=None if homopolymer_splits else int(homopolymer_min_run),
            protected=protected,
        )
    internals.fold_kind = fold_kind
    groups = [np.flatnonzero(head == g) for g in np.unique(head)]
    group_mass = np.array([float(new_mass[order[k]].sum()) for k in groups])
    # Haplotype ids by weight, as before; with nothing folded this is the
    # tuples' own order, so a template with no same children is emitted
    # exactly as it was.
    by_mass = np.argsort(-group_mass, kind="stable")
    diag["n_nodes"] = len(groups)
    diag["n_folded_same"] = fold_kind.count(FOLD_SAME)
    diag["n_folded_homopolymer"] = fold_kind.count(FOLD_HOMOPOLYMER)
    node_of_survivor = np.empty(surv.shape[0], dtype=np.int64)
    out: list[RefinedTemplate] = []
    for hid, g in enumerate(by_mass.tolist()):
        ks = groups[g]
        # The group's head is its heaviest child (claimed first), whose
        # tuple names the node: the folded children differ from it only
        # outside the span they emit, or in nothing at all.
        allele = "".join(_ALLELE_CHAR(int(v)) for v in pats[order[ks[0]]])
        node_of_survivor[order[ks]] = hid
        if ks.shape[0] == 1:
            out.append(_node(hid, idx_of[ks[0]], allele, built=built[ks[0]]))
        else:
            idx = np.sort(np.concatenate([idx_of[k] for k in ks.tolist()]))
            out.append(_node(hid, idx, allele))
    internals.node_of_survivor = node_of_survivor
    return out, internals


def refine_template(
    frame: str,
    members: list[MemberSpec],
    *,
    template_id: int = 0,
    n_assigned: float | None = None,
    error_model: ErrorModel | None = None,
    overdispersion: float = 0.01,
    eps_floor: float = 0.0,
    f_min: float = 0.02,
    a_min: float = 3.0,
    q_candidate: float = 0.01,
    q_edge: float = 0.01,
    gamma: float = 0.6,
    local_window: int = 200,
    boundary_tolerance: int = 10,
    max_candidate_columns: int = 512,
    max_cooccurrence_budget: float = 2e8,
    max_nodes: int = 8,
    min_node_reads: float = 2.0,
    min_aa_length: int = 30,
    coverage_route: bool = True,
    fold_insertions: bool = True,
    min_insertion_support: float = 2.0,
    min_extension_support: float | None = 3.0,
    node_extent: str = "union",
    candidate_extensions: bool = False,
    fold_same: bool = True,
    same_tol_5p: int = 30,
    same_tol_3p: int = 30,
    same_short_tol_div: int = 10,
    homopolymer_one_site: bool = True,
    min_linkage_phi: float = 0.5,
    depletion_max_ratio: float = 0.25,
    homopolymer_splits: bool = False,
    homopolymer_min_run: int = 2,
    single_site_min_frac: float = 0.2,
    single_site_min_reads: float = 20.0,
    single_site_indels: bool = False,
    single_site_max_sites: int = 3,
    sample_splits: bool = True,
    sample_split_test: str = "adjusted-chi2",
    sample_split_alpha: float = 1e-4,
    sample_split_min_effect: float = 0.3,
    sample_split_overdispersion: float = 0.01,
    sample_split_min_reads: float = 10.0,
    sample_split_min_sample_reads: float = 5.0,
    sample_split_min_frac: float = 0.05,
    sample_units: tuple | None = None,
    member_sample: np.ndarray | None = None,
) -> list[RefinedTemplate]:
    """Refine one template into its state-tuple nodes.

    Every annealing knob is an explicit per-round argument so the round loop
    can schedule them; there is no ``**kwargs`` for one to hide in. The
    kernel is :func:`refine_template_with_internals`.
    """
    nodes, _ = refine_template_with_internals(
        frame,
        members,
        template_id=template_id,
        n_assigned=n_assigned,
        error_model=error_model,
        overdispersion=overdispersion,
        eps_floor=eps_floor,
        f_min=f_min,
        a_min=a_min,
        q_candidate=q_candidate,
        q_edge=q_edge,
        gamma=gamma,
        local_window=local_window,
        boundary_tolerance=boundary_tolerance,
        max_candidate_columns=max_candidate_columns,
        max_cooccurrence_budget=max_cooccurrence_budget,
        max_nodes=max_nodes,
        min_node_reads=min_node_reads,
        min_aa_length=min_aa_length,
        coverage_route=coverage_route,
        fold_insertions=fold_insertions,
        min_insertion_support=min_insertion_support,
        min_extension_support=min_extension_support,
        node_extent=node_extent,
        candidate_extensions=candidate_extensions,
        fold_same=fold_same,
        same_tol_5p=same_tol_5p,
        same_tol_3p=same_tol_3p,
        same_short_tol_div=same_short_tol_div,
        homopolymer_one_site=homopolymer_one_site,
        min_linkage_phi=min_linkage_phi,
        depletion_max_ratio=depletion_max_ratio,
        homopolymer_splits=homopolymer_splits,
        homopolymer_min_run=homopolymer_min_run,
        single_site_min_frac=single_site_min_frac,
        single_site_min_reads=single_site_min_reads,
        single_site_indels=single_site_indels,
        single_site_max_sites=single_site_max_sites,
        sample_splits=sample_splits,
        sample_split_test=sample_split_test,
        sample_split_alpha=sample_split_alpha,
        sample_split_min_effect=sample_split_min_effect,
        sample_split_overdispersion=sample_split_overdispersion,
        sample_split_min_reads=sample_split_min_reads,
        sample_split_min_sample_reads=sample_split_min_sample_reads,
        sample_split_min_frac=sample_split_min_frac,
        sample_units=sample_units,
        member_sample=member_sample,
    )
    return nodes


__all__ = [
    "SIGNATURE_KINDS",
    "KernelInternals",
    "RefinedTemplate",
    "pooled_node",
    "pooled_node_with_consensus",
    "refine_template",
    "refine_template_with_internals",
    "same_children",
    "specs_from_assignments",
]
