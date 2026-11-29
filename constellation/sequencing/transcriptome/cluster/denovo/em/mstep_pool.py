"""Fanning the M-step out over templates, without a copy-on-write trap.

``refine_template`` handles one template. Making that a round means answering
two questions the prototype got wrong in opposite directions.

**What crosses the fork boundary.** The prototype put a ``dict[read_id, str]``
of every read plus one dict per assignment into a module global and forked,
expecting copy-on-write to share them. Measured: ~16 GB *private* per worker
over a ~30 GB shared base, because CPython writes the refcount word of every
object a worker touches. Here nothing large crosses: a worker receives its
slice of the assignment table and **opens the corpus and the templates
itself** by mmap. That also makes the design correct under ``spawn``, rather
than silently depending on ``fork``.

**How templates are scheduled.** The prototype handed out static contiguous
template ranges, so one mega-template serialised the stage — effective
parallelism was ~2-3 workers of 8. Units are bin-packed largest-cost-first
instead (cost = members x template length, the ``frame_consensus`` term),
which measures at load imbalance 1.000 packing 4M templates into 832 units.

LPT cannot fix a single template that is the critical path on its own, so
``max_members_per_template`` subsamples by abundance above a cap. That is the
likeliest explanation for the prototype's 12.7 h round-1 M-step:
``_CONSENSUS_MAX_MEMBERS`` bounds the components path but nothing bounded
this one.

**No torch, ever, below this line.** ``consensus`` / ``columns`` /
``covariance`` are numpy-only by design because the parent has already spawned
torch's thread pool during minimizer extraction, and a torch op after
``fork()`` deadlocks on OpenMP. The failure is a silent hang, not an
exception.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.io.schemas import register_schema
from constellation.sequencing.transcriptome.cluster.denovo.consensus import MemberSpec


REFINED_NODE_TABLE: pa.Schema = pa.schema(
    [
        pa.field("round", pa.int32(), nullable=False),
        pa.field("parent_template_id", pa.int64(), nullable=False),
        pa.field("parent_template_row", pa.int32(), nullable=False),
        pa.field("haplotype_id", pa.int32(), nullable=False),
        pa.field("consensus", pa.large_string(), nullable=False),
        pa.field("n_reads", pa.int64(), nullable=False),
        pa.field("node_weight", pa.float64(), nullable=False),
        pa.field("protein", pa.large_string(), nullable=True),
        pa.field("orf_start", pa.int32(), nullable=False),
        pa.field("orf_end", pa.int32(), nullable=False),
        pa.field("allele_string", pa.string(), nullable=True),
        pa.field("declared_variants", pa.list_(pa.int64()), nullable=False),
        pa.field("n_inserted_columns", pa.int32(), nullable=False),
        pa.field("n_extended_5p", pa.int32(), nullable=False),
        pa.field("n_extended_3p", pa.int32(), nullable=False),
        pa.field("n_trimmed_5p", pa.int32(), nullable=False),
        pa.field("n_trimmed_3p", pa.int32(), nullable=False),
        pa.field("n_members_used", pa.int32(), nullable=False),
        # <1.0 when max_members_per_template subsampled; node_weight is
        # scaled back up by its reciprocal so quant stays on the real mass.
        pa.field("subsample_fraction", pa.float32(), nullable=False),
    ],
    metadata={b"schema_name": b"EmRefinedNodeTable"},
)

register_schema("EmRefinedNodeTable", REFINED_NODE_TABLE)


#: Which reads a node holds, not merely how many. Keyed on
#: ``(parent_template_id, haplotype_id)`` because that pair is unique within a
#: round and is known at emission, where the child's future ``template_id``
#: is not — it is assigned by row once every shard is concatenated.
#:
#: Without this table the only recoverable mapping is read -> *parent*, and a
#: parent that split into several nodes collapses back into one cluster: every
#: one of its reads lands on whichever child happened to be last.
NODE_MEMBERSHIP_TABLE: pa.Schema = pa.schema(
    [
        pa.field("round", pa.int32(), nullable=False),
        pa.field("parent_template_id", pa.int64(), nullable=False),
        pa.field("haplotype_id", pa.int32(), nullable=False),
        pa.field("read_row", pa.int32(), nullable=False),
        pa.field("weight", pa.float32(), nullable=False),
    ],
    metadata={b"schema_name": b"EmNodeMembershipTable"},
)

register_schema("EmNodeMembershipTable", NODE_MEMBERSHIP_TABLE)


@dataclass(frozen=True, slots=True)
class MStepUnit:
    """A contiguous row range of the template-sorted assignment table."""

    unit_idx: int
    rows: np.ndarray  # template rows in this unit
    row_lo: np.ndarray  # per template, start in the sorted table
    row_hi: np.ndarray
    cost: float


@dataclass(frozen=True, slots=True)
class MStepParams:
    """Every annealing knob, explicitly. No ``**kwargs``.

    Forwarding ``**kwargs`` is how ``--consensus-max-passes`` survived as a
    user-facing flag that did nothing for a release, so the round loop passes
    this object and a typo is a TypeError rather than a silently ignored key.
    """

    min_node_reads: float = 2.0
    f_min: float = 0.02
    a_min: float = 3.0
    q_candidate: float = 0.01
    q_edge: float = 0.01
    gamma: float = 0.6
    max_nodes: int = 8
    max_candidate_columns: int = 512
    #: The protein-annotation floor: `best_sense_orf` on each node's
    #: consensus, at or above this many residues. 30, not 60: at 60 there
    #: is no Prm1 (51 aa), the most abundant transcript in the tissue this
    #: was built for. The ORF is an annotation — nothing in the loop reads
    #: it — so the floor changes which proteins are REPORTED, never how a
    #: template is split or what its consensus is. The round loop sets it
    #: from `EmParams.min_aa_length`, the one source of truth.
    min_aa_length: int = 30
    #: Admit candidate columns for their covered read-set as well as for a
    #: minor allele (`columns.candidate_columns`). OFF: every bench result
    #: since 2026-09-23 was produced with the coverage route disabled — as
    #: an env-gated patch (`EM_NO_COVERAGE_ROUTE=1`) that lived only on the
    #: bench checkout until it became this field — and the merge, graph and
    #: ORF decisions that followed were all measured under it. The A/B that
    #: motivated it (`slurm/88`, `merge1M_260923` vs `nocov1M_260923`) was
    #: never written up; its outputs are on the bench node.
    coverage_route: bool = False
    overdispersion: float = 0.01
    eps_floor: float = 0.0
    min_extension_support: float | None = 3.0
    fold_insertions: bool = True
    max_members_per_template: int = 20_000
    # Kernel knobs that were `refine_template`'s own defaults until they had
    # to be recorded: a replay of one template has to run the kernel exactly
    # as the round did, and a default nobody wrote down is a parameter only
    # the code of that day knows. Values unchanged.
    #: Window of the local uncovered fraction (`columns.column_stats`).
    local_window: int = 200
    #: Span endpoints within this many nt are one boundary, support-ranked.
    boundary_tolerance: int = 10
    #: Σkᵢ² the co-occurrence pass may spend before dropping low-effect columns.
    max_cooccurrence_budget: float = 2e8
    #: Reads that must carry an interior insertion for it to get a column.
    min_insertion_support: float = 2.0
    #: A node's ends (`mstep.NODE_EXTENTS`): "median" of its reads' ends
    #: (2026-11-20), or "union", every column any read covers (before). A
    #: run recorded before the field replays as "union".
    node_extent: str = "median"
    #: Admit the pooled plan's terminal extension columns as candidates
    #: (`mstep.refine_template_with_internals`). Off (2026-11-24): under the
    #: extent rule how far a read runs past a template's end is extent, never
    #: a reason to split. A run recorded before the field replays with them
    #: admitted.
    candidate_extensions: bool = False
    #: Emit children the template graph would call the same (`equivalent`,
    #: no edits) as ONE node (`mstep.same_children`). On (2026-11-24); a run
    #: recorded before the field replays without it.
    fold_same: bool = True
    #: The tolerance "the same" is judged at: the merge's (the graph's unless
    #: narrowed), capped at a `same_short_tol_div`-th of the shorter child,
    #: as the graph caps it. Set from `EmParams` so the M-step and the merge
    #: agree on what is the same; recorded so a replay judges as the run did.
    same_tol_5p: int = 30
    same_tol_3p: int = 30
    same_short_tol_div: int = 10
    #: Two gap columns of one homopolymer run are one site: never tested as a
    #: pair, so a run's length change written at two columns cannot co-vary
    #: with itself into a split (`covariance.covariance_graph`'s `site_id`).
    #: On (2026-11-28, ledger #84); a run recorded before the field replays
    #: without it.
    homopolymer_one_site: bool = True
    #: An edge needs an effect, not only a BH-significant p-value (which
    #: grows with depth): phi at least this for a co-occurring pair; for a
    #: depleted pair, co-occurrence at most `depletion_max_ratio` of what
    #: independence expects, or -phi at least this (`covariance_graph`).
    #: 0.5 (2026-11-28, ledger #84): real splits sit at |phi| ~ 1 (genotype-
    #: linked p10 0.92; paralog-like p10 0.74), homopolymer-only ones at a
    #: median 0.71 with 31% below 0.5. 0 switches both tests off; a run
    #: recorded before the field replays with 0.
    min_linkage_phi: float = 0.5
    depletion_max_ratio: float = 0.25
    #: Allow a homopolymer length difference, on its own, to separate two
    #: nodes. Off (2026-11-28, ledger #84): homopolymer-only splits were 44% of
    #: every round's splits from round 2 on and made 862 frameshifted
    #: satellites; per-site homopolymer error runs at 2-25% and no run-length
    #: curve captures it. Off means a signature's homopolymer columns never
    #: distinguish a pattern, a signature of nothing else is not resolved, a
    #: gap at a substitution column is unobserved, and children differing
    #: only in run length are one node (`mstep.refine_template_with_internals`).
    #: A run recorded before the field replays with it on.
    homopolymer_splits: bool = False
    #: A gap column in a context run at least this long is a homopolymer-
    #: length column for that rule (and for the sequence comparison of
    #: children). Not the error model's class: is_hp and epsilon are unchanged.
    homopolymer_min_run: int = 2
    #: The single-site route (2026-11-28, ledger #85): a site with no
    #: covarying partner — a substitution; a non-homopolymer indel under
    #: `single_site_indels`; a homopolymer run under `homopolymer_splits` —
    #: splits on its own minor allele when it is at least this frequent and
    #: carried by at least `single_site_min_reads` reads. 226 one-node
    #: templates of em_261125's round 12 held such a substitution at >= 20%
    #: with >= 20 minor reads: genotype-perfect alleles (Mkrn1, Rab3ip) and
    #: paralog differences (Dynlt2a, Tssk6). Substitution error is ~0.15%
    #: (per-template p99 0.27%), so 0.2 is conservative; the read floor is
    #: what keeps a lower fraction safe at depth. 0 switches the route off;
    #: a run recorded before the field replays without it. RNA editing
    #: (A>G) splits edited from unedited molecules, which is defensible for
    #: proteoforms.
    single_site_min_frac: float = 0.2
    single_site_min_reads: float = 20.0
    single_site_indels: bool = False
    #: At most this many single sites per template, strongest first: k of
    #: them make up to 2^k state-tuples, and `max_nodes` caps the rest.
    single_site_max_sites: int = 3
    #: The first round the route acts in (`MStepParams.effective`). Round-1
    #: templates are single seed reads; from round 2 every template is a
    #: consensus, and the lone columns measured persist to round 12, so
    #: starting at 2 costs nothing.
    single_site_from_round: int = 2
    #: The sample route (PI, 2026-11-28): a lone site the frequency route did
    #: not take — a homopolymer run, or a substitution or indel below its bar
    #: — splits when its minor allele's share differs between samples (mice)
    #: beyond what one shared error rate explains: per-sample variation is
    #: taken as biological. On by default; does nothing with fewer than two
    #: samples. A cluster it splits is selection-biased for a later genotype
    #: test, and is tagged (`signature_kind = "sample"`). Same round gate as
    #: the frequency route. A run recorded before the field replays without.
    sample_splits: bool = True
    #: `covariance.SAMPLE_TESTS`; chosen by a screen of tests on em_261125
    #: (docs/plans/em-split-evidence.md): a dispersion-adjusted chi-square,
    #: or the PCR-duplicate-robust beta-binomial LRT.
    sample_split_test: str = "adjusted-chi2"
    #: p below this, and Cramér's V at least `sample_split_min_effect` over
    #: samples with `sample_split_min_sample_reads`: on em_261125's sibling
    #: pairs this kept Atp11b and Ccl27a and none of 618 homopolymer-error
    #: pairs, and refused Spa17 (graded, V 0.22) and Tcp1 (V 0.04).
    sample_split_alpha: float = 1e-4
    sample_split_min_effect: float = 0.3
    #: The between-sample dispersion the null tolerates (rho; the
    #: candidacy test's value).
    sample_split_overdispersion: float = 0.01
    sample_split_min_reads: float = 10.0
    sample_split_min_sample_reads: float = 5.0
    #: Held above 1/(1 + support_ratio) by `EmParams`, as for the frequency
    #: route: below it the E-step would hand the minority back.
    sample_split_min_frac: float = 0.05
    #: What counts as one individual for the test: ``(sample_id, unit)``
    #: pairs, ``unit == "-"`` excluded from the test (its reads are still
    #: clustered); a sample not listed is a unit of its own. ``None``: every
    #: demux sample is a unit. Set from `--sample-units`.
    sample_units: tuple | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.min_linkage_phi) <= 1.0:
            raise ValueError(
                f"min_linkage_phi must be in [0, 1], got {self.min_linkage_phi!r}"
            )
        if not 0.0 <= float(self.depletion_max_ratio) <= 1.0:
            raise ValueError(
                f"depletion_max_ratio must be in [0, 1], got {self.depletion_max_ratio!r}"
            )
        if int(self.homopolymer_min_run) < 2 or int(self.homopolymer_min_run) != self.homopolymer_min_run:
            raise ValueError(
                f"homopolymer_min_run must be an integer >= 2, got {self.homopolymer_min_run!r}"
            )
        if not 0.0 <= float(self.single_site_min_frac) <= 0.5:
            raise ValueError(
                f"single_site_min_frac must be in [0, 0.5], got {self.single_site_min_frac!r}"
            )
        if float(self.single_site_min_reads) < 1:
            raise ValueError(
                f"single_site_min_reads must be at least 1, got {self.single_site_min_reads!r}"
            )
        for name in ("single_site_max_sites", "single_site_from_round"):
            value = getattr(self, name)
            if int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
        from constellation.sequencing.transcriptome.cluster.denovo.em.covariance import (
            SAMPLE_TESTS,
        )

        if self.sample_split_test not in SAMPLE_TESTS:
            raise ValueError(
                f"sample_split_test must be one of {SAMPLE_TESTS}, "
                f"got {self.sample_split_test!r}"
            )
        if not 0.0 < float(self.sample_split_alpha) < 1.0:
            raise ValueError(
                f"sample_split_alpha must be in (0, 1), got {self.sample_split_alpha!r}"
            )
        if not 0.0 <= float(self.sample_split_min_effect) < 1.0:
            raise ValueError(
                f"sample_split_min_effect must be in [0, 1), got {self.sample_split_min_effect!r}"
            )
        # The tests' own range: the beta-binomial alternative is rho in
        # (rho0, 0.95), and a null tolerating more than this much per-sample
        # dispersion would be a null of no information.
        if not 0.0 <= float(self.sample_split_overdispersion) <= 0.9:
            raise ValueError(
                f"sample_split_overdispersion must be in [0, 0.9], "
                f"got {self.sample_split_overdispersion!r}"
            )
        if not 0.0 <= float(self.sample_split_min_frac) <= 0.5:
            raise ValueError(
                f"sample_split_min_frac must be in [0, 0.5], got {self.sample_split_min_frac!r}"
            )
        if self.sample_units is not None:
            units = tuple(
                (int(sid), str(unit)) for sid, unit in self.sample_units
            )
            ids = [sid for sid, _ in units]
            if len(set(ids)) != len(ids):
                raise ValueError("sample_units lists a sample more than once")
            object.__setattr__(self, "sample_units", tuple(sorted(units)))

    def effective(self, round_index: int) -> "MStepParams":
        """What round ``round_index``'s kernel actually runs under.

        A round-gated route (:data:`ROUND_GATED`) below its first round is
        switched off here, so the loop and a replay of the same round derive
        the same parameters from one record and the round number, and no
        per-round record is needed.
        """
        changes: dict[str, Any] = {}
        for from_field, _gated, off in ROUND_GATED:
            if int(round_index) < int(getattr(self, from_field)):
                changes.update(off)
        return replace(self, **changes) if changes else self

    def semantic(self, round_index: int) -> dict[str, Any]:
        """The fields that decided round ``round_index``'s nodes.

        What a resume compares against a finished round's record: every
        field of :meth:`effective`, except those that only annotate
        (:data:`ANNOTATION_ONLY`) and the fields of a route the round did not
        run. A route off in round 1 used none of its settings there, so a run
        copied after round 1 may resume under others.
        """
        eff = self.effective(round_index)
        out = {f.name: getattr(eff, f.name) for f in fields(eff)}
        for name in ANNOTATION_ONLY:
            out.pop(name, None)
        for from_field, gated, _off in ROUND_GATED:
            if int(round_index) < int(getattr(self, from_field)):
                for name in (from_field, *gated):
                    out.pop(name, None)
        return out

    def kernel_kwargs(self) -> dict[str, Any]:
        return {
            "min_node_reads": self.min_node_reads,
            "f_min": self.f_min,
            "a_min": self.a_min,
            "q_candidate": self.q_candidate,
            "q_edge": self.q_edge,
            "gamma": self.gamma,
            "max_nodes": self.max_nodes,
            "max_candidate_columns": self.max_candidate_columns,
            "min_aa_length": self.min_aa_length,
            "coverage_route": self.coverage_route,
            "overdispersion": self.overdispersion,
            "eps_floor": self.eps_floor,
            "min_extension_support": self.min_extension_support,
            "fold_insertions": self.fold_insertions,
            "local_window": self.local_window,
            "boundary_tolerance": self.boundary_tolerance,
            "max_cooccurrence_budget": self.max_cooccurrence_budget,
            "min_insertion_support": self.min_insertion_support,
            "node_extent": self.node_extent,
            "candidate_extensions": self.candidate_extensions,
            "fold_same": self.fold_same,
            "same_tol_5p": self.same_tol_5p,
            "same_tol_3p": self.same_tol_3p,
            "same_short_tol_div": self.same_short_tol_div,
            "homopolymer_one_site": self.homopolymer_one_site,
            "min_linkage_phi": self.min_linkage_phi,
            "depletion_max_ratio": self.depletion_max_ratio,
            "homopolymer_splits": self.homopolymer_splits,
            "homopolymer_min_run": self.homopolymer_min_run,
            "single_site_min_frac": self.single_site_min_frac,
            "single_site_min_reads": self.single_site_min_reads,
            "single_site_indels": self.single_site_indels,
            "single_site_max_sites": self.single_site_max_sites,
            "sample_splits": self.sample_splits,
            "sample_split_test": self.sample_split_test,
            "sample_split_alpha": self.sample_split_alpha,
            "sample_split_min_effect": self.sample_split_min_effect,
            "sample_split_overdispersion": self.sample_split_overdispersion,
            "sample_split_min_reads": self.sample_split_min_reads,
            "sample_split_min_sample_reads": self.sample_split_min_sample_reads,
            "sample_split_min_frac": self.sample_split_min_frac,
            "sample_units": self.sample_units,
        }


#: Fields that only annotate a node (the ORF floor), never decide which nodes
#: exist: a resume may change them.
ANNOTATION_ONLY: frozenset[str] = frozenset({"min_aa_length"})

#: Routes that act only from some round on: ``(field naming the first round,
#: the route's own fields, the values that switch it off)``. Read by
#: :meth:`MStepParams.effective` (the kernel's view of a round) and
#: :meth:`MStepParams.semantic` (what a resume compares).
ROUND_GATED: tuple[tuple[str, tuple[str, ...], dict[str, Any]], ...] = (
    (
        "single_site_from_round",
        (
            "single_site_min_frac",
            "single_site_min_reads",
            "single_site_indels",
            "single_site_max_sites",
        ),
        {"single_site_min_frac": 0.0},
    ),
    (
        "single_site_from_round",
        (
            "sample_splits",
            "sample_split_test",
            "sample_split_alpha",
            "sample_split_min_effect",
            "sample_split_overdispersion",
            "sample_split_min_reads",
            "sample_split_min_sample_reads",
            "sample_split_min_frac",
            "sample_units",
        ),
        {"sample_splits": False},
    ),
)

#: How a recorded M-step record without a field reads: what the code did
#: before the field existed. One map, read by replay and by the resume check,
#: so both re-create a round from before a field the same way.
MSTEP_LEGACY_DEFAULTS: dict[str, Any] = {
    # Before 2026-11-20: a node was every column its reads covered.
    "node_extent": "union",
    # Before 2026-11-24: terminal extension columns were candidates.
    "candidate_extensions": True,
    # Before 2026-11-24: children were emitted however alike.
    "fold_same": False,
    # Before 2026-11-28: every pair of candidate columns was tested.
    "homopolymer_one_site": False,
    # Before 2026-11-28: an edge needed only a BH-significant p-value.
    "min_linkage_phi": 0.0,
    # Before 2026-11-28: a homopolymer length difference could split alone.
    "homopolymer_splits": True,
    # Before 2026-11-28: a site needed a covarying partner to split.
    "single_site_min_frac": 0.0,
    # Before 2026-11-28: nothing read which sample a read came from.
    "sample_splits": False,
}


class UnknownMStepFields(ValueError):
    """A recorded M-step names fields this code does not have."""


def mstep_params_from_record(d: dict) -> "MStepParams":
    """The :class:`MStepParams` a recorded ``mstep`` dict describes.

    A field the record lacks reads as :data:`MSTEP_LEGACY_DEFAULTS` says (else
    the dataclass default, which was the value when the field was added
    without a change of behaviour). A field this code does not know raises
    :class:`UnknownMStepFields`: the record was made by a different M-step.
    """
    known = {f.name for f in fields(MStepParams)}
    d = dict(d)
    for name, before in MSTEP_LEGACY_DEFAULTS.items():
        if name in known and name not in d:
            d[name] = before
    unknown = sorted(set(d) - known)
    if unknown:
        raise UnknownMStepFields(
            f"the run's M-step parameters name fields this code does not have "
            f"({unknown}): it was made by a different M-step"
        )
    return MStepParams(**{k: v for k, v in d.items() if k in known})


def specs_from_assignment_slice(
    rows: pa.Table, reads, *, max_members: int = 20_000, seed: int = 0
) -> tuple[list[MemberSpec], np.ndarray, float]:
    """PWM members for one template: :func:`member_specs` without the slice
    positions."""
    members, read_row, fraction, _ = member_specs(
        rows, reads, max_members=max_members, seed=seed
    )
    return members, read_row, fraction


def member_specs(
    rows: pa.Table, reads, *, max_members: int = 20_000, seed: int = 0
) -> tuple[list[MemberSpec], np.ndarray, float, np.ndarray]:
    """PWM members for one template.

    Returns ``(members, read_row, subsample_fraction, slice_pos)`` — the read
    rows and the members' positions in ``rows`` run parallel to ``members``,
    so a node's ``member_ids`` can be turned back into reads, and into the
    slice's own rows without a lookup keyed on read rows.

    Replaces the dict-per-assignment-row + ``dict[read_id, str]`` form. The
    caller passes this template's contiguous slice of the sorted assignment
    table; sequences come from the mmapped corpus by ``read_row``, so the only
    Python strings that exist are this template's own members — bounded by
    ``max_members``, never by the corpus.

    Orientation is fixed: minimap2 emits query -> target, so the template is
    the reference and ``centroid_is_query`` is False.
    """
    empty = np.empty(0, dtype=np.int64)
    if rows.num_rows == 0:
        return [], empty, 1.0, empty

    keep = pc.is_valid(rows.column("cigar"))
    keep = pc.and_(keep, pc.not_equal(pc.binary_length(rows.column("cigar")), 0))
    pos = np.flatnonzero(
        pc.fill_null(keep, False).to_numpy(zero_copy_only=False)
    ).astype(np.int64)
    rows = rows.filter(keep)
    if rows.num_rows == 0:
        return [], empty, 1.0, empty

    weight = rows.column("weight").to_numpy(zero_copy_only=False).astype(np.float64)
    fraction = 1.0
    if max_members and rows.num_rows > max_members:
        # A UNIFORM RANDOM sample, not the heaviest members. Under the current
        # rule every assigned read has weight 1.0, so "take the heaviest" is a
        # stable sort over ties — i.e. the first `max_members` rows in
        # whatever order the assignment table happened to be in. That is a
        # prefix, not a sample, and it is systematically biased: a 60/40
        # variant mixture can lose the minority entirely, which is precisely
        # the population this pipeline exists to keep.
        #
        # Seeded per template so a re-run and a resumed run agree.
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        order = np.sort(
            rng.choice(rows.num_rows, size=max_members, replace=False)
        )
        fraction = max_members / rows.num_rows
        rows = rows.take(pa.array(order))
        weight = weight[order]
        pos = pos[order]

    read_row = rows.column("read_row").to_numpy(zero_copy_only=False).astype(np.int64)
    seqs = reads.take_sequences(read_row)
    cigars = rows.column("cigar").to_pylist()
    t_start = rows.column("t_start").to_numpy(zero_copy_only=False)
    q_start = rows.column("q_start").to_numpy(zero_copy_only=False)

    return [
        MemberSpec(
            member_seq=seqs[i],
            weight=float(weight[i]),
            cigar=cigars[i],
            centroid_is_query=False,
            ref_start=int(t_start[i]),
            member_start=int(q_start[i]),
            member_id=i,
        )
        for i in range(rows.num_rows)
    ], read_row, fraction, pos


def plan_mstep_units(
    template_row: np.ndarray,
    row_lo: np.ndarray,
    row_hi: np.ndarray,
    template_length: np.ndarray,
    *,
    n_units: int,
    max_members: int = 20_000,
) -> list[MStepUnit]:
    """Bin-pack templates into ``n_units``, largest cost first.

    Cost is ``min(members, max_members) x template length`` — the
    ``frame_consensus`` term, capped exactly as the worker caps it. The cap
    has to be in the model or the two disagree: a 500k-member template costs
    the planner 60x a unit's budget and gets its own unit, while the worker
    only ever builds 20k of them.

    It is also why the cap exists at all. LPT balances what it can divide, and
    packing 200k templates with no mega-template measures at load imbalance
    **1.000**; insert one 500k-member template and it goes to **60.6**,
    because no packing can split a single unit of work. Capping members is the
    only thing that bounds it.
    """
    sizes = (row_hi - row_lo).astype(np.int64)
    live = np.flatnonzero(sizes > 0)
    if live.size == 0:
        return []
    effective = (
        np.minimum(sizes[live], int(max_members)) if max_members else sizes[live]
    )
    cost = effective.astype(np.float64) * np.maximum(
        template_length[template_row[live]].astype(np.float64), 1.0
    )
    order = live[np.argsort(-cost, kind="stable")]
    n_units = max(1, min(int(n_units), order.size))

    loads = np.zeros(n_units, dtype=np.float64)
    buckets: list[list[int]] = [[] for _ in range(n_units)]
    cost_of = dict(zip(live.tolist(), cost.tolist()))
    for t in order.tolist():
        b = int(np.argmin(loads))
        buckets[b].append(t)
        loads[b] += cost_of[t]

    units: list[MStepUnit] = []
    for idx in np.argsort(-loads):
        members = buckets[int(idx)]
        if not members:
            continue
        sel = np.array(sorted(members), dtype=np.int64)
        units.append(
            MStepUnit(
                unit_idx=len(units),
                rows=template_row[sel],
                row_lo=row_lo[sel],
                row_hi=row_hi[sel],
                cost=float(loads[int(idx)]),
            )
        )
    return units


def sort_assignments_by_template(assignments: pa.Table) -> tuple[pa.Table, np.ndarray]:
    """Sort by ``template_row`` and return ``(sorted, group_starts)``.

    Sorts on the NARROW numeric projection and then takes once, rather than
    handing Acero the wide table: at this cardinality putting ``cigar`` and
    ``read_id`` through the offsets rewrite pins one core for hours (the
    standing resolve-stage rule).
    """
    assigned = assignments.filter(
        pc.greater_equal(assignments.column("template_row"), 0)
    )
    if assigned.num_rows == 0:
        return assigned, np.zeros(1, dtype=np.int64)
    perm = pc.sort_indices(
        assigned.select(["template_row"]),
        sort_keys=[("template_row", "ascending")],
    )
    srt = assigned.take(perm)
    tr = srt.column("template_row").to_numpy(zero_copy_only=False)
    starts = np.flatnonzero(np.concatenate([[True], tr[1:] != tr[:-1]]))
    return srt, starts


# Per-process handles, opened on first use and reused. A forked worker
# inherits an empty dict and mmaps for itself, so nothing large is pickled and
# nothing depends on the start method.
_OPEN: dict[str, object] = {}


def _reads(path: str):
    key = f"reads:{path}"
    if key not in _OPEN:
        from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
            ReadStore,
        )

        _OPEN[key] = ReadStore.open(path)
    return _OPEN[key]


def _templates(path: str):
    key = f"templates:{path}"
    if key not in _OPEN:
        from constellation.sequencing.transcriptome.cluster.denovo.em.templates import (
            TemplateStore,
        )

        _OPEN[key] = TemplateStore.open(path)
    return _OPEN[key]


#: The M-step worker's output keys. ``nodes`` / ``node_membership`` are the
#: round; ``templates`` / ``disagreements`` are its accounting, always
#: written (:mod:`.evidence`). ``run_batched`` raises on any mismatch between
#: these and what a worker returns, so both sides read this one function.
def mstep_output_keys(evidence: str = "none") -> tuple[str, ...]:
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        evidence_keys,
    )

    return ("nodes", "node_membership", *evidence_keys(evidence))


@dataclass(slots=True)
class TemplateResult:
    """Everything one template's M-step produced.

    ``read_row`` / ``haplotype_of_read`` cover EVERY read assigned to the
    template, in slice order, sampled into the PWM or not; ``member_pos``
    are the sampled members' positions in that order. ``internals`` is the
    kernel's working state, kept only when evidence was asked for and the
    kernel ran (status ``ok``).
    """

    node_rows: list[tuple]
    nodes: list
    parent_template_id: int
    read_row: np.ndarray
    haplotype_of_read: np.ndarray
    member_pos: np.ndarray
    record: object  # evidence.TemplateRecord
    internals: object | None = None
    #: The compact evidence tables (``columns`` / ``covariance`` / ``reads``),
    #: when asked for.
    evidence: dict | None = None


def _template_node(frame: str, template_id: int, n_members: int, min_aa_length: int):
    """The template carried forward as it is — the last fallback."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        RefinedTemplate,
        _annotate_orf,
    )

    node = RefinedTemplate(
        parent_template_id=int(template_id),
        haplotype_id=0,
        consensus=frame,
        n_reads=0,
        node_weight=0.0,
        member_ids=np.arange(n_members, dtype=np.int64),
    )
    return _annotate_orf(node, min_aa_length)


def _fallback_nodes(frame, members, template_id, params) -> tuple[list, str]:
    """When the kernel raised: one pooled node, else the template itself.

    Never no node. A template that emits nothing loses every read it was
    assigned — they are in the round's assignments and in no node's
    membership, so in the final round they vanished from the clusters and
    from quant, and nothing counted them (review F5).
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        STATUS_FALLBACK_POOLED,
        STATUS_FALLBACK_TEMPLATE,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        pooled_node,
    )

    try:
        node = pooled_node(
            frame,
            members,
            template_id=int(template_id),
            min_aa_length=params.min_aa_length,
            fold_insertions=params.fold_insertions,
            min_insertion_support=params.min_insertion_support,
            min_extension_support=params.min_extension_support,
            node_extent=params.node_extent,
        )
    except Exception:  # noqa: BLE001 — the template itself is what is left
        node = None
    if node is not None:
        return [node], STATUS_FALLBACK_POOLED
    node = _template_node(frame, template_id, len(members), params.min_aa_length)
    return [node], STATUS_FALLBACK_TEMPLATE


def _split_kinds(internals, n_nodes: int) -> str | None:
    """The kinds of the signatures a template split on, sorted and joined:
    those whose read assignment has two or more patterns, when it emitted
    more than one node."""
    if internals is None or n_nodes < 2:
        return None
    kinds = {
        internals.signature_kind[k]
        for a, k in zip(internals.assignments, internals.resolved_of)
        if np.asarray(a.patterns).shape[0] >= 2
    }
    return ",".join(sorted(kinds)) or None


def _member_samples(rows: pa.Table, member_pos: np.ndarray) -> np.ndarray | None:
    """Each PWM member's ``sample_id`` (-1 where unknown), parallel to the
    members; ``None`` when the slice carries no sample column."""
    if "sample_id" not in rows.column_names:
        return None
    col = pc.fill_null(rows.column("sample_id"), -1)
    sample = col.to_numpy(zero_copy_only=False).astype(np.int64)
    return sample[np.asarray(member_pos, dtype=np.int64)]


def refine_one_template(
    rows: pa.Table,
    reads,
    store,
    row: int,
    params: "MStepParams",
    *,
    round_index: int,
    error_model=None,
    evidence: str = "none",
    on_error: str = "record",
) -> TemplateResult:
    """One template's M-step, from its assignment slice to its rows.

    The worker body, so that it is the only one: :func:`mstep_worker` runs
    it for every template of a unit and :mod:`.replay` runs it for one, and
    a replay therefore cannot drift from the run it re-creates. ``rows`` is
    the template's contiguous slice of the template-sorted assignment table
    (only :data:`MSTEP_WORKER_COLUMNS` are read).

    ``on_error='record'`` (the loop) turns a kernel failure into a fallback
    node and a record; ``'raise'`` (tests, replay) lets it propagate.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        EVIDENCE_FAILED,
        EVIDENCE_NONE,
        EVIDENCE_OK,
        KERNEL_COUNTERS,
        STATUS_NO_MEMBERS,
        STATUS_OK,
        TemplateRecord,
        compact_evidence,
        empty_compact,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        refine_template_with_internals,
    )

    if on_error not in ("record", "raise"):
        raise ValueError(f"on_error must be 'record' or 'raise', got {on_error!r}")
    template_id = int(store.template_id[row])
    frame = store.sequence(row)
    all_read_row = (
        rows.column("read_row").to_numpy(zero_copy_only=False).astype(np.int64)
    )
    members, _member_rows, fraction, member_pos = member_specs(
        rows,
        reads,
        max_members=params.max_members_per_template,
        seed=template_id,
    )
    record = TemplateRecord(
        round=int(round_index),
        template_id=template_id,
        template_row=int(row),
        n_assigned=int(rows.num_rows),
        n_members_used=len(members),
        subsample_fraction=float(fraction),
    )
    internals = None
    if not members:
        # Every assigned read lacked an alignment. Before this record the
        # template was skipped and its reads left the round unrecorded.
        record.status = STATUS_NO_MEMBERS
        nodes = [_template_node(frame, template_id, 0, params.min_aa_length)]
    else:
        try:
            nodes, internals = refine_template_with_internals(
                frame,
                members,
                template_id=template_id,
                n_assigned=float(sum(m.weight for m in members)),
                error_model=error_model,
                member_sample=_member_samples(rows, member_pos),
                **params.effective(round_index).kernel_kwargs(),
            )
            if not nodes:
                raise RuntimeError("the M-step kernel emitted no node")
            record.status = STATUS_OK
            stats = nodes[0].stats or {}
            record.counters = {k: stats.get(k) for k in KERNEL_COUNTERS}
            record.split_kinds = _split_kinds(internals, len(nodes))
            record.disagreements = dict(stats.get("disagreements") or {})
        except Exception as exc:  # noqa: BLE001 — one template never kills a unit
            if on_error == "raise":
                raise
            record.record_error(exc)
            nodes, record.status = _fallback_nodes(frame, members, template_id, params)
            internals = None
    record.n_nodes_emitted = len(nodes)

    # Every read assigned to this template, not just the ones sampled into
    # the PWM. The cap bounds what the CONSENSUS is built from; it must not
    # bound what the cluster CONTAINS: emitting only sampled reads made
    # exported counts and quantification report the cap.
    hap_ids = np.array([n.haplotype_id for n in nodes], dtype=np.int32)
    node_of_member = np.zeros(len(members), dtype=np.int64)
    for h, node in enumerate(nodes):
        node_of_member[np.asarray(node.member_ids, dtype=np.int64)] = h
    # The sample is uniform, so the unsampled tail is exchangeable with it;
    # there is no per-read evidence to place those reads on a minor node.
    # They go to the major one (nodes are emitted mass-descending), which is
    # the approximation the cap buys and is recorded as such.
    hap_of_row = np.full(all_read_row.size, nodes[0].haplotype_id, dtype=np.int32)
    if member_pos.size:
        hap_of_row[member_pos] = hap_ids[node_of_member]
    counts = np.bincount(hap_of_row, minlength=int(hap_ids.max()) + 1)
    node_rows = [
        _node_row(
            node, row, round_index, len(members), fraction, int(counts[node.haplotype_id])
        )
        for node in nodes
    ]

    # Evidence comes last and in its own try: the nodes above exist whatever
    # happens here, so collecting evidence can never turn a good template
    # into a fallback or change what it emitted.
    tables = None
    record.evidence_status = EVIDENCE_NONE
    if evidence != "none":
        tables = empty_compact()
        if internals is not None:
            try:
                tables = compact_evidence(
                    round_index=int(round_index),
                    template_id=template_id,
                    internals=internals,
                    read_row=all_read_row,
                    haplotype_of_read=hap_of_row,
                    member_pos=member_pos,
                )
                record.evidence_status = EVIDENCE_OK
            except Exception as exc:  # noqa: BLE001 — evidence never sinks a node
                if on_error == "raise":
                    raise
                record.evidence_status = EVIDENCE_FAILED
                if record.error_message is None:
                    record.record_error(exc)
                tables = empty_compact()
    if evidence != "full":
        internals = None
    return TemplateResult(
        node_rows=node_rows,
        nodes=nodes,
        parent_template_id=template_id,
        read_row=all_read_row,
        haplotype_of_read=hap_of_row,
        member_pos=member_pos,
        record=record,
        internals=internals,
        evidence=tables,
    )


def mstep_worker(
    batch: pa.Table,
    *,
    corpus_path: str,
    templates_path: str,
    round_index: int,
    params: "MStepParams",
    error_model=None,
    evidence: str = "none",
) -> dict[str, pa.Table]:
    """Refine every template in one unit. Module-level, so it pickles by name.

    ``batch`` is this unit's slice of the template-sorted assignment table.
    Nothing else crosses the process boundary: the corpus and the templates
    are mmapped here.

    **No torch below this line.** The parent has already spawned torch's
    thread pool during minimizer extraction, and a torch op after ``fork()``
    deadlocks on OpenMP — a silent hang, not an exception. The kernels this
    calls (consensus / columns / covariance) are numpy-only by design.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        COMPACT_KEYS,
        disagreement_table,
        empty_compact,
        template_table,
    )

    reads = _reads(corpus_path)
    store = _templates(templates_path)
    keys = mstep_output_keys(evidence)
    if batch.num_rows == 0:
        out = {
            "nodes": REFINED_NODE_TABLE.empty_table(),
            "node_membership": NODE_MEMBERSHIP_TABLE.empty_table(),
            "templates": template_table([]),
            "disagreements": disagreement_table([]),
            **empty_compact(),
        }
        return {k: out[k] for k in keys}

    tr = batch.column("template_row").to_numpy(zero_copy_only=False)
    starts = np.flatnonzero(np.concatenate([[True], tr[1:] != tr[:-1]]))
    bounds = np.concatenate([starts, [batch.num_rows]])

    rows: list[tuple] = []
    mem_parent: list[np.ndarray] = []
    mem_hap: list[np.ndarray] = []
    mem_read: list[np.ndarray] = []
    mem_weight: list[np.ndarray] = []
    records = []
    pieces: dict[str, list[pa.Table]] = {k: [] for k in COMPACT_KEYS}
    for i in range(starts.size):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        result = refine_one_template(
            batch.slice(lo, hi - lo),
            reads,
            store,
            int(tr[lo]),
            params,
            round_index=round_index,
            error_model=error_model,
            evidence=evidence,
        )
        rows.extend(result.node_rows)
        n = result.read_row.size
        mem_parent.append(np.full(n, result.parent_template_id, np.int64))
        mem_hap.append(result.haplotype_of_read)
        mem_read.append(result.read_row)
        mem_weight.append(np.ones(n, dtype=np.float32))
        records.append(result.record)
        if result.evidence:
            for k in COMPACT_KEYS:
                if result.evidence[k].num_rows:
                    pieces[k].append(result.evidence[k])

    out = {
        "nodes": _rows_to_nodes(rows),
        "node_membership": _rows_to_membership(
            round_index, mem_parent, mem_hap, mem_read, mem_weight
        ),
        "templates": template_table(records),
        "disagreements": disagreement_table(records),
    }
    empty = empty_compact()
    for k in COMPACT_KEYS:
        out[k] = pa.concat_tables(pieces[k]) if pieces[k] else empty[k]
    return {k: out[k] for k in keys}


def in_node_order(nodes: pa.Table) -> pa.Table:
    """``nodes`` sorted by ``(parent_template_id, haplotype_id)``: the order
    the next round's template ids are assigned in.

    The shards are written unit by unit, and the units are a bin-packing of
    the templates over ``--mstep-workers x 16``, so concatenated they stand
    in an order that depends on the worker count. Template ids are row
    positions (``template_id_for(round, row)``), and the claim order of the
    merge, the set cover and the E-step's final tie-break all read them —
    so the same nodes at two worker counts gave different ids, one different
    merge in round 1 and 94,560 clusters against 94,556 (ledger #60). The
    pair is unique within a round and known at emission, which makes it the
    one order that is a property of the nodes alone. Membership rows are
    keyed on the same pair and are sorted with :func:`in_membership_order`.
    """
    if nodes.num_rows < 2:
        return nodes
    return nodes.take(
        pc.sort_indices(
            nodes.select(["parent_template_id", "haplotype_id"]),
            sort_keys=[("parent_template_id", "ascending"), ("haplotype_id", "ascending")],
        )
    )


def in_membership_order(membership: pa.Table) -> pa.Table:
    """``membership`` sorted by ``(parent_template_id, haplotype_id,
    read_row)`` — see :func:`in_node_order`; this is what fixes the row order
    of ``cluster_membership.parquet``."""
    if membership.num_rows < 2:
        return membership
    return membership.take(
        pc.sort_indices(
            membership.select(["parent_template_id", "haplotype_id", "read_row"]),
            sort_keys=[
                ("parent_template_id", "ascending"),
                ("haplotype_id", "ascending"),
                ("read_row", "ascending"),
            ],
        )
    )


def _rows_to_membership(round_index, parent, hap, read, weight) -> pa.Table:
    if not parent:
        return NODE_MEMBERSHIP_TABLE.empty_table()
    p_arr = np.concatenate(parent)
    return pa.table(
        {
            "round": pa.array(np.full(p_arr.size, int(round_index), np.int32)),
            "parent_template_id": pa.array(p_arr),
            "haplotype_id": pa.array(np.concatenate(hap)),
            "read_row": pa.array(np.concatenate(read).astype(np.int32)),
            "weight": pa.array(np.concatenate(weight)),
        },
        schema=NODE_MEMBERSHIP_TABLE,
    )


def _node_row(node, parent_row, round_index, n_members, fraction, n_reads) -> tuple:
    return (
        int(round_index),
        int(node.parent_template_id),
        int(parent_row),
        int(node.haplotype_id),
        node.consensus,
        # From MEMBERSHIP, not from the PWM's sampled mass: n_reads and
        # node_weight are what quant and the next round's abundance ranking
        # read, and they have to describe the reads the cluster actually holds.
        int(n_reads),
        float(n_reads),
        node.protein or None,
        int(node.orf_start),
        int(node.orf_end),
        node.allele_string,
        [int(v) for v in np.asarray(node.declared_variants).tolist()],
        int(node.n_inserted_columns),
        int(node.n_extended_5p),
        int(node.n_extended_3p),
        int(node.n_trimmed_5p),
        int(node.n_trimmed_3p),
        int(n_members),
        float(fraction),
    )


def _rows_to_nodes(rows: list[tuple]) -> pa.Table:
    if not rows:
        return REFINED_NODE_TABLE.empty_table()
    cols = list(zip(*rows))
    return pa.table(
        {
            f.name: pa.array(cols[i], type=f.type)
            for i, f in enumerate(REFINED_NODE_TABLE)
        },
        schema=REFINED_NODE_TABLE,
    )


#: The only columns the worker reads. Projecting before the pickle boundary
#: drops `read_id` and twelve others that cross it for nothing. `sample_id`
#: is read by the sample route alone (2026-11-28); nothing else in the
#: M-step may look at it.
MSTEP_WORKER_COLUMNS: tuple[str, ...] = (
    "template_row",
    "read_row",
    "cigar",
    "t_start",
    "q_start",
    "weight",
    "sample_id",
)


def iter_unit_batches(
    sorted_assignments: pa.Table, units: list[MStepUnit]
) -> Iterator[pa.Table]:
    """One ``pa.Table`` per unit, largest first.

    Yielded lazily so ``run_batched``'s bounded in-flight window backpressures
    the iterator instead of the whole round's slices existing at once.

    **``combine_chunks()`` here is not tidying — it is the difference between
    running and dying.** ``pa.concat_tables`` of one slice per template gives
    a table with one CHUNK per template, and every Arrow chunk holds a
    reference to the whole parent buffer. Pickling for ``ProcessPoolExecutor``
    then serialises that parent once per chunk, so the payload scales with the
    NUMBER OF TEMPLATES in the unit rather than the rows it contains.

    Measured on a 200k-row stand-in, 400 templates to a unit: **7,360 MB
    pickled, against 3.7 MB after detaching — 1,991x, for byte-identical
    content.** On the real 1M-read data it was ~90 GB per batch against 1.4 MB,
    which is why 100k reads ran and 1M did not, and why *fewer* workers made it
    worse: fewer workers means more templates per unit means a linearly larger
    pickle.

    ``take`` rather than ``concat_tables(...).combine_chunks()``, because
    **combine_chunks is a no-op on a single-chunk column** and a unit holding
    ONE template is exactly one slice. Measured: such a unit pickled at
    **60.4 MB for 6 KB of content** while its parent stayed attached. That is
    not an edge case — a unit holds one template whenever a mega-template is
    packed alone, which LPT does deliberately for the biggest ones, and
    whenever live templates fall below the requested unit count. ``take``
    gathers into fresh buffers unconditionally.
    """
    columns = [c for c in MSTEP_WORKER_COLUMNS if c in sorted_assignments.column_names]
    narrow = sorted_assignments.select(columns)
    for unit in units:
        spans = [
            np.arange(int(lo), int(hi), dtype=np.int64)
            for lo, hi in zip(unit.row_lo, unit.row_hi)
            if hi > lo
        ]
        if spans:
            yield narrow.take(pa.array(np.concatenate(spans)))


__all__ = [
    "ANNOTATION_ONLY",
    "MSTEP_LEGACY_DEFAULTS",
    "MSTEP_WORKER_COLUMNS",
    "ROUND_GATED",
    "UnknownMStepFields",
    "mstep_params_from_record",
    "TemplateResult",
    "member_specs",
    "mstep_output_keys",
    "refine_one_template",
    "NODE_MEMBERSHIP_TABLE",
    "REFINED_NODE_TABLE",
    "MStepParams",
    "MStepUnit",
    "in_membership_order",
    "in_node_order",
    "iter_unit_batches",
    "mstep_worker",
    "plan_mstep_units",
    "sort_assignments_by_template",
    "specs_from_assignment_slice",
]
