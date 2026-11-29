"""The round loop — the engine the EM stages were missing.

``seed`` / ``fold`` / E-step / M-step all shipped; nothing iterated them, so
none of it was reachable and the policy could only be measured by a driver
outside the package. This is that driver, in-tree and on the project's own
data rules.

Per round::

    templates -> E-step -> assignments -> M-step -> nodes -> refine -> templates
                                                      |         |
                                                    graph    lineage

and convergence is the lineage-aware read-switch fraction, so a read that
moved only because its template split does not count as churn.

**The graph is a report, and merging is a separate decision.** After the
M-step each round's nodes are related to each other (:mod:`.graph`): which are
the same transcript within an end tolerance, which are contained in which. By
default that is all that happens — ``rounds/rNN/graph/edges.parquet`` is
written and nothing is collapsed. ``merge=True`` collapses the pairs the merge
predicate accepts, between rounds and in the final output;
``template_graph="off"`` runs nothing at all after the M-step. One graph per
round, over that round's *nodes*, serves both: :func:`.refine.next_templates`
turns nodes into next-round templates one for one, so "after every M-step" and
"on the final nodes" are the same sequences.

Because a merge changes every later round's templates it is a commitment of
the run, recorded per round in ``refine.json`` and checked on resume
(:func:`_check_merge_state`). A graph that merged nothing changes nothing, so
its parameters may change freely and its failure never sinks a round.

Everything on disk is addressable and every round is ``_SUCCESS``-gated, so a
resumed run restarts after the last complete round and rebuilds identical
template ids (they are ``(round << 40) | row``, not a counter).
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from constellation.sequencing.parallel import run_batched
from constellation.sequencing.transcriptome.cluster.denovo.em import graph as gr
from constellation.sequencing.transcriptome.cluster.denovo.em import refine as rf
from constellation.sequencing.transcriptome.cluster.denovo.em.assign import (
    EM_ASSIGNMENT_TABLE,
    run_em_estep,
    runner_up_measured,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
    ReadStore,
    chunked_take,
    write_corpus,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.fold import fold_orfs
from constellation.sequencing.transcriptome.cluster.denovo.em.graph import (
    GraphParams,
    MergePredicate,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.outputs import (
    CLUSTER_EDGES,
    build_cluster_tables,
    cluster_node_table,
    write_cluster_nodes,
    write_cluster_edges,
    write_em_manifest,
    write_em_outputs,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
    NODE_MEMBERSHIP_TABLE,
    REFINED_NODE_TABLE,
    MStepParams,
    UnknownMStepFields,
    in_membership_order,
    in_node_order,
    iter_unit_batches,
    mstep_output_keys,
    mstep_params_from_record,
    mstep_worker,
    plan_mstep_units,
    sort_assignments_by_template,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
    MSTEP_TEMPLATE_TABLE,
    STATUS_FALLBACK_POOLED,
    STATUS_FALLBACK_TEMPLATE,
    STATUSES,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.rebuild import (
    extent_refusals,
    rebuild_survivors,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
    FINAL_PARAMS,
    read_round_membership,
    read_round_nodes,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.scheduler import (
    DEFAULT_END_TOLERANCE,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.seed import (
    extract_seed_orfs,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.seed_kmer import (
    DEFAULT_MAX_CLUSTER_READ_FRAC,
    DEFAULT_MIN_CHAIN_CLUSTER_READS,
    DEFAULT_SEED_IDENTITY,
    DEFAULT_SEED_MAX_3P,
    DEFAULT_SEED_MAX_5P,
    ChainedClusterError,
    seed_by_kmer_clustering,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.templates import (
    TEMPLATE_TABLE,
    TEMPLATES_ARROW,
    TEMPLATES_FASTA,
    TemplateStore,
    templates_from_seeds,
    write_templates,
)

_SUCCESS = "_SUCCESS"


@dataclass(frozen=True, slots=True)
class EmParams:
    """Everything the loop schedules, in one picklable object."""

    rounds: int = 6
    stop_frac_changed: float = 0.005
    # The pool (A1) — a correctness parameter, not a cost one.
    p_floor: float = 0.97
    #: How far (nt) each end of a read may lie from its template's end for
    #: the read to join it (`scheduler.extent_ok`; PI, 2026-11-20: the EM
    #: removes sequencing error only, and a molecule of another extent is a
    #: relation between templates, answered after clustering). The same
    #: value bounds the kmer seeder's overhangs, the final rebuild and,
    #: unless set apart, the graph's `equivalent` relation. ``None`` turns
    #: the rule off (as before 2026-11-20); node ends are a separate setting,
    #: ``MStepParams.node_extent`` ("median" unless set to "union").
    end_tolerance: int | None = DEFAULT_END_TOLERANCE
    minimap2_n: int = 500
    index_batch_size: str = "16G"
    # The E-step's base aligner. "minimap2" is the single pass (`-c` on every
    # candidate); "edlib" shortlists on minimap2's chaining score and
    # base-aligns only the shortlist (`em/realign.py`); "native" replaces the
    # shortlist's SOURCE too — Constellation's own minimizer join supplies
    # the candidates (`em/native.py`), because minimap2 masks high-frequency
    # minimizers as repeats when here they are usually unconsolidated
    # near-duplicate templates, exactly what the E-step must see. Alignment,
    # admission floor and ranking are the same code under edlib and native.
    # The shortlist size is an UNMEASURED operating point —
    # `shortlist_truncated` reports its cost per read — which is why both
    # two-pass aligners are opt-in.
    estep_aligner: Literal["minimap2", "edlib", "native"] = "minimap2"
    #: Candidates base-aligned per read under the two-pass aligners. 32, up
    #: from 16 (2026-10-05): under native the shortlist key is shared
    #: probes, a small integer, so family candidates tie in droves and a
    #: 16-deep cut over near-ties lost reads of deep genes outright.
    estep_shortlist_k: int = 32
    estep_shortlist_frac: float = 0.8
    #: Probes per read in the native candidate join — one per position
    #: stratum, so also how finely a read's length is sampled. Raised with
    #: the shortlist: more probes means finer `n_shared` granularity, which
    #: is what makes the shortlist key discriminate inside a family at all.
    estep_probes_per_read: int = 32
    #: 0 means `threads`.
    estep_align_workers: int = 0
    #: None is the flat admission floor. A value `s` lets each read's floor
    #: ease to `min(p_floor, 1 - s * 10^(-Q/10))` — a read may miss its
    #: template by `s` times its own expected error before it is rejected,
    #: which is what stops the below-Q20 tail from being dropped wholesale.
    #: UNCALIBRATED: the per-read identity/quality record the E-step writes
    #: is the calibration substrate, so the first run stays flat and the
    #: second is a one-flag change (ledger #66, #68).
    p_floor_quality_scale: float | None = None
    # The template graph (graph.py). "rounds" relates every round's nodes and
    # the final ones; "final" only the last round's; "off" runs nothing after
    # the M-step — the escape hatch. A report unless `merge` is set.
    template_graph: Literal["rounds", "final", "off"] = "rounds"
    graph: GraphParams = field(default_factory=GraphParams)
    # Merge (refine.py). A pair merges iff it is `equivalent` in the graph,
    # within `merge_max_edits` over the shared span and the end tolerances,
    # and not separated by the same M-step split. ON by default since
    # 2026-09-30: at 9.4M reads a K = 1..6 sweep left full-length proteins
    # and genes flat (±0.3%) while K = 2 nearly stopped node growth (r4→r5
    # +1,790 nodes against +4,543 exact and +5,623 unmerged) and was
    # nominally best on every recall count. The merge this one replaced,
    # which cost 13 points of ORF carriage, judged identity on a local
    # alignment and re-joined what the M-step had split.
    merge: bool = True
    #: Edits over the shared span. An absolute count, like the tolerances: a
    #: fraction lets two differences through above 2 kb and blocks them
    #: below. 2 is the conservative point of the sweep: genotype structure
    #: rises with the count and substitutions carry alleles, so a larger K
    #: wants to be edit-type-aware rather than a bigger number.
    merge_max_edits: int = 2
    #: ``None`` is the graph's tolerance; a merge tolerance may not exceed it,
    #: because `equivalent` is defined by the graph's.
    merge_tol_5p: int | None = None
    merge_tol_3p: int | None = None
    merge_min_reads: int = 0
    #: Let templates separated by the same split merge again. Off: that is the
    #: split/merge limit cycle (51.6% of the old merge's pairs).
    merge_siblings: bool = False
    #: Which kin the split-origin guard lets through (`graph.KIN_EXEMPT`):
    #: "same" (2026-11-24) — equivalent with no edits — or "identical",
    #: byte-identical only, the rule before.
    merge_kin_exempt: str = "same"
    #: End the final stage on a sameness fold that changes no consensus
    #: (`_fold_same_final`): after the rebuild, clusters that are now the
    #: same are joined into the deepest, its consensus kept. On (2026-11-24).
    final_fold_same: bool = True
    #: Merge only after rounds >= this (1 = every round).
    merge_from_round: int = 1
    # Round 2+ ranking (A3).
    delta_logl: float = 5.0
    support_ratio: float = 20.0
    near_tie_z: float = 2.0
    read_error_rate: float = 0.01
    # Seeding (Part C).
    #: Which round-1 seeder builds the templates. "orf" is the original —
    #: one template per distinct sense ORF, folded. "kmer" clusters the READS
    #: with the `--mode kmer` kernels and elects one per cluster; measured on
    #: 9.39M reads it is 4.4x fewer templates and a 2.9 h round-1 E-step
    #: against 13.95 h, at the same gene agreement. Fields below are split by
    #: which seeder reads them; the sketch ones are shared because the two
    #: seeders never both run.
    seeding: Literal["orf", "kmer"] = "orf"
    #: The protein-annotation floor on every node (`best_sense_orf` on its
    #: consensus), and under ORF seeding the seeding key as well. One source
    #: of truth: `mstep.min_aa_length` is set from this in `__post_init__`.
    min_aa_length: int = 30
    seed_representative: str = "longest-above-quality"
    min_seed_reads: int = 1
    # orf seeding only — the ORF-level fold.
    fold_identity: float = 0.97
    max_len_delta: int = 9
    # Shared sketch (fold's ORFs / kmer's reads).
    kmer: int = 15
    window: int = 10
    #: ``None`` is uncapped. 0 is NOT — it caps every sketch at zero.
    minimizers_per_seq: int | None = 50
    # kmer seeding only — the read-level gate and grouping.
    seed_identity: float = DEFAULT_SEED_IDENTITY
    #: ``None``: the end tolerance (or, with it off, 5' unbounded / 3' 100).
    seed_max_5p_overhang: int | None = None
    seed_max_3p_overhang: int | None = None
    seed_grouping: str = "components"
    min_shared: int = 2
    diag_span_max: int = 20
    max_cluster_read_frac: float = DEFAULT_MAX_CLUSTER_READ_FRAC
    min_chain_cluster_reads: int = DEFAULT_MIN_CHAIN_CLUSTER_READS
    # Corpus.
    max_window_length: int | None = 15_000
    threads: int = 8
    mstep_workers: int = 0
    units_per_worker: int = 16
    mstep: MStepParams = field(default_factory=MStepParams)
    #: What the M-step keeps beyond its nodes (em/evidence.py). The per-
    #: template record and disagreement statistics are always written;
    #: "compact" adds candidate columns, significant covariance edges with
    #: their 2x2 counts, and per-read margins of split templates. Report-
    #: only: it changes no node, so it is not a resume commitment.
    mstep_evidence: Literal["compact", "none"] = "compact"
    #: The `--split-profile` the M-step's split-evidence fields were resolved
    #: from (`em.profiles`), for the record. Resume compares the resolved
    #: fields, never this name.
    split_profile: str | None = None

    def __post_init__(self) -> None:
        if self.end_tolerance is not None and (
            isinstance(self.end_tolerance, bool)
            or not isinstance(self.end_tolerance, int)
            or self.end_tolerance < 0
        ):
            raise ValueError(
                f"end_tolerance must be an int >= 0 or None, got {self.end_tolerance!r}"
            )
        for name, fallback in (
            ("seed_max_5p_overhang", DEFAULT_SEED_MAX_5P),
            ("seed_max_3p_overhang", DEFAULT_SEED_MAX_3P),
        ):
            if getattr(self, name) is None:
                object.__setattr__(
                    self,
                    name,
                    int(self.end_tolerance) if self.end_tolerance is not None else fallback,
                )
        if self.mstep_evidence not in ("compact", "none"):
            raise ValueError(
                f"mstep_evidence must be 'compact' or 'none', got "
                f"{self.mstep_evidence!r}"
            )
        if self.estep_aligner not in ("minimap2", "edlib", "native"):
            raise ValueError(f"unknown estep_aligner {self.estep_aligner!r}")
        if self.estep_shortlist_k < 1:
            raise ValueError("estep_shortlist_k must be >= 1")
        if not 0.0 < self.estep_shortlist_frac <= 1.0:
            raise ValueError("estep_shortlist_frac must be in (0, 1]")
        if (
            isinstance(self.estep_probes_per_read, bool)
            or not isinstance(self.estep_probes_per_read, int)
            or self.estep_probes_per_read < 2
        ):
            # min_shared needs two probes: one cannot make a candidate.
            raise ValueError(
                f"estep_probes_per_read must be an integer >= 2, got "
                f"{self.estep_probes_per_read!r}"
            )
        if self.p_floor_quality_scale is not None and (
            isinstance(self.p_floor_quality_scale, bool)
            or not isinstance(self.p_floor_quality_scale, (int, float))
            or not self.p_floor_quality_scale > 0
        ):
            raise ValueError(
                f"p_floor_quality_scale must be a positive number or None, "
                f"got {self.p_floor_quality_scale!r}"
            )
        if self.template_graph not in ("rounds", "final", "off"):
            raise ValueError(f"unknown template_graph {self.template_graph!r}")
        for name in ("merge", "merge_siblings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in (
            "merge_max_edits",
            "merge_min_reads",
            "merge_from_round",
            "merge_tol_5p",
            "merge_tol_3p",
        ):
            value = getattr(self, name)
            if name.startswith("merge_tol") and value is None:
                continue
            # bool is an int and 1.5 truncates to one: neither is a count.
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an int, got {value!r}")
        for name in ("merge_max_edits", "merge_min_reads"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.merge_from_round < 1:
            raise ValueError("merge_from_round must be >= 1")
        if not self.merge and self.merge_from_round != 1:
            raise ValueError(
                "merge_from_round has no effect without merge: it only "
                "schedules merging"
            )
        if self.template_graph == "off":
            # Nothing reads them, and a knob that did nothing makes a run
            # look like evidence about it. Judged against the field defaults,
            # which is all a library caller can be held to: the CLI refuses
            # the FLAGS, whatever their values.
            if self.graph != GraphParams():
                raise ValueError(
                    "graph parameters have no effect under template_graph='off'"
                )
            for f in dataclasses.fields(self):
                if f.name.startswith("merge_") and getattr(self, f.name) != f.default:
                    raise ValueError(
                        f"{f.name} has no effect under template_graph='off': "
                        f"there is no graph for it to define `mergeable` on"
                    )
        # One tolerance: the graph's `equivalent` relation follows the end
        # tolerance unless its own was set —
        # resolved before the merge tolerances are checked against it.
        default_graph = GraphParams()
        if (
            self.end_tolerance is not None
            and self.template_graph != "off"
            and self.graph.tol_5p == default_graph.tol_5p
            and self.graph.tol_3p == default_graph.tol_3p
            and int(self.end_tolerance) != default_graph.tol_5p
        ):
            object.__setattr__(
                self,
                "graph",
                dataclasses.replace(
                    self.graph,
                    tol_5p=int(self.end_tolerance),
                    tol_3p=int(self.end_tolerance),
                ),
            )
        for name, limit in (
            ("merge_tol_5p", self.graph.tol_5p),
            ("merge_tol_3p", self.graph.tol_3p),
        ):
            tol = getattr(self, name)
            if tol is not None and not 0 <= int(tol) <= int(limit):
                raise ValueError(
                    f"{name} must be in [0, {limit}]: a pair is `equivalent` "
                    f"under the GRAPH's tolerance, so a wider merge tolerance "
                    f"would ask for pairs the graph filed as `contained`"
                )
        if self.merge and self.template_graph == "off":
            raise ValueError(
                "merge needs the template graph: template_graph='off' runs "
                "nothing after the M-step (merge is on by default; pass "
                "merge=False)"
            )
        if self.merge and self.template_graph == "final":
            # No graph between rounds, so nothing to merge there. A knob
            # that cannot act is an error.
            if self.merge_from_round != 1:
                raise ValueError(
                    "merge_from_round has no effect under template_graph="
                    "'final', which merges the final output only"
                )
        if (
            isinstance(self.min_aa_length, bool)
            or not isinstance(self.min_aa_length, (int, np.integer))
            or self.min_aa_length < 1
        ):
            raise ValueError(
                f"min_aa_length must be an int >= 1, got {self.min_aa_length!r}"
            )
        if self.mstep.min_aa_length != self.min_aa_length:
            object.__setattr__(
                self,
                "mstep",
                dataclasses.replace(self.mstep, min_aa_length=int(self.min_aa_length)),
            )
        # The graph's edit budget may never pre-empt the merge cap: an edge
        # exists only within `edit_budget = max(min_budget, floor(L * (1 -
        # identity_floor)))`, so at the default 0.99 a pair whose shorter
        # template is under 100 * K nt could not merge at K edits however
        # the predicate read — 13% of a 9.4M-read run's nodes at K = 6. The
        # budget follows the cap; long-template edges are unchanged.
        if self.merge_max_edits > self.graph.min_budget:
            object.__setattr__(
                self,
                "graph",
                dataclasses.replace(self.graph, min_budget=int(self.merge_max_edits)),
            )
        # What the M-step folds as "the same" is what the merge would treat
        # as the same: the merge's end tolerances (the graph's unless
        # narrowed), capped for short templates as the graph caps them.
        pred = self.merge_predicate()
        same = {
            "same_tol_5p": int(pred.tol_5p),
            "same_tol_3p": int(pred.tol_3p),
            "same_short_tol_div": int(self.graph.short_tol_div),
        }
        if any(getattr(self.mstep, k) != v for k, v in same.items()):
            object.__setattr__(self, "mstep", dataclasses.replace(self.mstep, **same))
        if self.split_profile is not None:
            from constellation.sequencing.transcriptome.cluster.denovo.em.profiles import (
                SPLIT_PROFILE_NAMES,
            )

            if self.split_profile not in SPLIT_PROFILE_NAMES:
                raise ValueError(
                    f"split_profile must be one of {SPLIT_PROFILE_NAMES}, "
                    f"got {self.split_profile!r}"
                )
        # A split on one site must not be undone by the next E-step. Round 2+
        # lets a template `support_ratio` times better supported take a read
        # inside the near-tie window, and a homopolymer site is worth less
        # than that window. A minor share above 1/(1 + support_ratio) keeps
        # the major child's support below the ratio, so the escape cannot
        # fire between the two children (review finding 11).
        floor = 1.0 / (1.0 + float(self.support_ratio))
        for name, on in (
            ("single_site_min_frac", self.mstep.single_site_min_frac > 0),
            ("sample_split_min_frac", self.mstep.sample_splits),
        ):
            frac = float(getattr(self.mstep, name))
            if on and frac <= floor:
                raise ValueError(
                    f"{name} {frac:g} is at or below 1/(1 + support_ratio) = "
                    f"{floor:.4g}: the E-step's abundance escape (--support-ratio "
                    f"{self.support_ratio:g}) would hand the minor child's reads "
                    f"back to the major one, which the next M-step splits "
                    f"again. Raise the fraction, or raise --support-ratio."
                )

    def round1_rule(self) -> str:
        """The seeder's round-1 ranking rule (`scheduler.ROUND1_RULES`).

        kmer seeding ranks by identity with replication inside the noise
        band; ORF seeding keeps replication-first, because there each read's
        own ORF elects a template and argmax-identity is self-capture.
        """
        return "identity_band" if self.seeding == "kmer" else "replication"

    def merge_predicate(self) -> MergePredicate:
        """The merge predicate with its tolerances resolved."""
        return MergePredicate(
            max_edits=int(self.merge_max_edits),
            tol_5p=int(
                self.graph.tol_5p if self.merge_tol_5p is None else self.merge_tol_5p
            ),
            tol_3p=int(
                self.graph.tol_3p if self.merge_tol_3p is None else self.merge_tol_3p
            ),
            min_reads=int(self.merge_min_reads),
            merge_siblings=bool(self.merge_siblings),
            kin_exempt=str(self.merge_kin_exempt),
        )

    def merges_after(self, r: int) -> bool:
        """Does round ``r``'s refine collapse anything?"""
        return bool(
            self.merge
            and self.template_graph == "rounds"
            and r >= self.merge_from_round
        )


@dataclass(frozen=True, slots=True)
class RoundResult:
    round_index: int
    n_templates: int
    estep: dict[str, Any]
    n_nodes: int
    churn: dict[str, float]
    seconds: dict[str, float]
    #: What the M-step wrote: ``n_units`` (which of ``mstep/<key>/`` shards
    #: are this round's — see :mod:`.round_io`) and ``n_membership_rows``.
    mstep: dict[str, Any] = field(default_factory=dict)


def run_em(
    demux_dir: Path,
    output_dir: Path,
    *,
    params: EmParams | None = None,
    resume: bool = False,
    report: bool = True,
    progress=None,
) -> list[RoundResult]:
    """Run the EM loop to convergence (or ``params.rounds``)."""
    params = params or EmParams()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log = progress or (lambda _m: None)

    corpus = write_corpus(
        Path(demux_dir),
        output_dir / "corpus",
        max_window_length=params.max_window_length,
        resume=resume,
    )
    log(
        f"corpus: {corpus.n_reads:,} reads "
        f"({corpus.stats.get('n_dropped_long', 0):,} over --max-window-length)"
    )
    if corpus.n_reads == 0:
        return []

    reads = ReadStore.open(corpus.arrow_path)
    try:
        return _loop(
            corpus, reads, output_dir, Path(demux_dir), params, resume, report, log
        )
    finally:
        reads.close()


def _loop(corpus, reads, output_dir, demux_dir, params, resume, report, log) -> list[RoundResult]:
    rounds_dir = output_dir / "rounds"
    # Before anything is reused. The stamp describes what produced ROUND 1's
    # templates, and every later round descends from those — so a resume that
    # restarts at round 4 is just as committed to the original seeder as one
    # that reuses `seed/` directly, and checking only in the latter path left
    # the former silently running one seeder's templates under the other's
    # manifest.
    if resume:
        _check_seed_stamp(output_dir / "seed", params, log)
    _check_estep_stamp(rounds_dir, params, resume)
    _check_merge_state(rounds_dir, params, resume)
    # A finalize-only resume (--rounds 0) runs no round's M-step: the final
    # stage runs under the invoking command and records it
    # (final_params.json), as designed.
    _check_mstep_state(rounds_dir, params, resume and params.rounds > 0)

    if resume and params.rounds == 0:
        # Finalize only: every round the run owes is done, the final stage
        # (graph, merge, rebuild, outputs) is not — it died or raised. Run that
        # stage from the last finished round exactly as the loop would have
        # after it. `_resume_point` would instead refine that round into a
        # successor nobody asked for (and write its lineage), and the empty
        # loop then wrote no clusters at all.
        state = _last_round_state(rounds_dir)
        if state is None:
            raise ValueError(
                "--resume --rounds 0 finalizes a run from its last finished "
                f"round, and {rounds_dir} has none"
            )
        history, last, final_nodes, final_assignments, final_membership = state
        log(f"finalizing from round {last.round_index} (--resume --rounds 0)")
        return _finish(
            corpus, reads, output_dir, demux_dir, params, report, log, rounds_dir,
            history, [last], final_nodes, final_assignments, final_membership,
        )

    # The native E-step's read sketch: once per run, in the parent, before
    # any pool has forked — the sketch is torch and a forked child must
    # never be. Cached under its (kmer, window, corpus) stamp, so a resume
    # reuses it.
    minis_dir: Path | None = None
    if params.estep_aligner == "native":
        from constellation.sequencing.transcriptome.cluster.denovo.em import native

        minis_dir = native.write_read_minimizers(
            corpus.arrow_path,
            Path(output_dir) / "corpus" / "minimizers",
            kmer=params.kmer,
            window=params.window,
            progress=log,
        )

    start, templates_table, prev_assignments, history = _resume_point(
        rounds_dir, resume, log, params, reads=reads
    )

    if templates_table is None:
        templates_table = _round_one_templates(
            corpus, reads, output_dir, params, resume, log
        )
        if templates_table.num_rows == 0:
            log(
                "no read carries a qualifying ORF; nothing to cluster"
                if params.seeding == "orf"
                else "no cluster cleared --min-seed-reads; nothing to cluster"
            )
            return []

    results: list[RoundResult] = []
    final_nodes: pa.Table | None = None
    final_assignments: pa.Table | None = None
    final_membership: pa.Table | None = None
    params_record = _round_params_record(params, _cached_corpus_digest(corpus))
    for r in range(start, start + params.rounds):
        rd = rounds_dir / f"r{r:02d}"
        rd.mkdir(parents=True, exist_ok=True)
        # Before any work: what this round is about to be produced under,
        # readable while it runs and after it dies (manifest.json is written
        # only at the end of a run, and only for the last invocation).
        _write_json(rd / ROUND_PARAMS, params_record)
        t0 = time.time()

        tdir = rd / "templates"
        if not (tdir / _SUCCESS).exists():
            write_templates(templates_table, tdir)
            (tdir / _SUCCESS).write_bytes(b"")
        store = TemplateStore.open(tdir / TEMPLATES_ARROW)
        try:
            result, assignments, nodes, node_membership = _one_round(
                r,
                rd,
                store,
                corpus,
                reads,
                params,
                prev_assignments,
                t0,
                log,
                minis_dir=minis_dir,
            )
            results.append(result)
            final_nodes, final_assignments = nodes, assignments
            final_membership = node_membership

            last_round = r == start + params.rounds - 1
            # frac_unsettled, not frac_changed_lineage: the latter is measured
            # only over reads assigned in BOTH rounds, so losing half the
            # assignments scores zero churn as long as the survivors kept
            # their lineage, and the loop would call that converged.
            converged = (
                prev_assignments is not None
                and result.churn.get("frac_unsettled", 1.0)
                < params.stop_frac_changed
            )

            # Refine, and write the lineage, BEFORE the round is marked done.
            # `_SUCCESS` means "everything this round owes the next one is on
            # disk", and lineage.parquet is one of those things: without it
            # the next round cannot tell a split from a genuine switch. Dying
            # between the marker and the write left a round that claimed to
            # be complete and was not.
            refined = (
                None if (last_round or converged)
                else _refine_and_merge(rd, nodes, store, r, params, log, reads=reads)
            )
            if refined is not None:
                _write_lineage(rd, refined.lineage)
            (rd / _SUCCESS).write_bytes(b"")

            if last_round:
                break
            if converged:
                log(f"converged at round {r}")
                break
            log(
                f"round {r}: {refined.n_parents:,} templates -> "
                f"{refined.n_children:,} ({refined.n_unrecruited:,} recruited "
                f"nothing, {refined.n_merged:,} merged)"
            )
            if refined.templates.num_rows == 0:
                log("nothing carried forward; stopping")
                break
            templates_table = refined.templates
            prev_assignments = assignments
        finally:
            store.close()

    return _finish(
        corpus, reads, output_dir, demux_dir, params, report, log, rounds_dir,
        history, results, final_nodes, final_assignments, final_membership,
    )


def _last_round_state(rounds_dir: Path):
    """``(history, last, nodes, assignments, membership)`` of the last round
    with a ``_SUCCESS``, read back as the loop holds them after that round;
    ``None`` if no round finished. ``history`` is every earlier round."""
    if not rounds_dir.exists():
        return None
    done = sorted(
        int(d.name[1:])
        for d in rounds_dir.glob("r*")
        if d.name[1:].isdigit() and (d / _SUCCESS).exists()
    )
    if not done:
        return None
    history = _read_history(rounds_dir, done)
    if not history or history[-1].round_index != done[-1]:
        return None
    rd = rounds_dir / f"r{done[-1]:02d}"
    return (
        history[:-1],
        history[-1],
        read_round_nodes(rd),
        _read_assignments(rd / "assignments"),
        read_round_membership(rd),
    )


def _finish(
    corpus, reads, output_dir, demux_dir, params, report, log, rounds_dir,
    history, results, final_nodes, final_assignments, final_membership,
) -> list[RoundResult]:
    """The final stage — graph, merge, rebuild, outputs, manifest, report.

    After the loop's last round, or on its own for a run whose rounds all
    finished but whose final stage did not (``--resume --rounds 0``,
    :func:`_last_round_state`). ``results[-1]`` is the last round.
    """
    _write_summary(output_dir, history + results)
    if final_nodes is not None and final_assignments is not None:
        final_rd = rounds_dir / f"r{results[-1].round_index:02d}"
        # Before any work, as each round's own params.json: what the final
        # merge and rebuild run under. `--resume --rounds 0` finalizes under
        # the invoking command's parameters, which need not be the last
        # round's, and a rebuilt survivor replayed under the round's would
        # re-create other evidence and still verify (a member cap of 10 at
        # finalization replayed with all 34 reads).
        _write_json(
            final_rd / FINAL_PARAMS,
            _round_params_record(params, _cached_corpus_digest(corpus)),
        )
        final_nodes, final_membership, final = _final_graph_and_merge(
            final_rd,
            final_nodes,
            final_membership,
            results[-1].round_index,
            params,
            log,
            corpus_path=corpus.arrow_path,
        )
        clusters, membership, sample_id = build_cluster_tables(
            final_nodes,
            final_assignments,
            final_membership,
            reads=reads,
            identity_threshold=params.p_floor,
        )
        paths = write_em_outputs(output_dir, clusters, membership, sample_id)
        merged_path = final_rd / "merged_final.parquet"
        paths["cluster_nodes"] = write_cluster_nodes(
            output_dir,
            cluster_node_table(
                final_nodes,
                round_index=results[-1].round_index,
                keep_rows=final.get("keep_rows"),
                rebuilt_rows=final.get("rebuilt_rows"),
                # Only this run's: a graph that was off or failed writes no
                # merged_final, and one from an earlier invocation may sit there.
                merged=(
                    pq.read_table(merged_path)
                    if final.get("merge_applied") and merged_path.exists()
                    else None
                ),
                folded=(
                    pq.read_table(final_rd / FOLDED_FINAL)
                    if final.get("same_fold") == "ok"
                    and (final_rd / FOLDED_FINAL).exists()
                    else None
                ),
            ),
        )
        counts = _cluster_edges(
            output_dir, final, clusters, paths, log, rd=final_rd, params=params
        )
        _write_final_record(final_rd, final, int(clusters.num_rows), counts)
        # Again, now that the last round's graph has a time to report.
        _write_summary(output_dir, history + results)
        last = results[-1] if results else None
        write_em_manifest(
            output_dir,
            demux_dir,
            parameters={"mode": "em", **asdict(params)},
            stages={
                "n_input_reads": int(corpus.stats.get("n_input", corpus.n_reads)),
                "n_reads": int(corpus.n_reads),
                # The run's rounds, not this invocation's: a resumed run
                # used to report only the rounds it ran itself.
                "n_rounds": len(history) + len(results),
                "n_clusters": int(clusters.num_rows),
                "n_membership_rows": int(membership.num_rows),
                "converged": bool(
                    last is not None
                    and last.churn.get("frac_unsettled", 1.0)
                    < params.stop_frac_changed
                ),
            },
            outputs={k: v.name for k, v in paths.items()},
        )
        log(
            f"wrote {clusters.num_rows:,} clusters over "
            f"{membership.num_rows:,} assigned reads"
        )
    if report:
        try:
            from constellation.sequencing.transcriptome.cluster.denovo.em import (
                diagnostics as em_diag,
            )

            log(f"diagnostic report: {em_diag.build_em_report(output_dir)}")
        except Exception as exc:  # noqa: BLE001 — a report never sinks a run
            log(
                f"diagnostics failed ({type(exc).__name__}); "
                f"regenerate with `em.diagnostics.build_em_report`: {exc}"
            )
    return results


def _one_round(
    r, rd, store, corpus, reads, params, prev_assignments, t0, log, *, minis_dir=None
):
    log(f"round {r}: E-step over {store.n_templates:,} templates")
    if params.estep_aligner == "native":
        from constellation.sequencing.transcriptome.cluster.denovo.em import native

        estep_stats = native.run_native_estep(
            store=store,
            reads=reads,
            output_dir=rd / "assignments",
            round_index=r,
            minis_dir=minis_dir,
            kmer=params.kmer,
            window=params.window,
            params=native.NativeParams(
                probes_per_read=params.estep_probes_per_read
            ),
            align_workers=params.estep_align_workers or params.threads,
            corpus_path=corpus.arrow_path,
            templates_path=rd / "templates" / TEMPLATES_ARROW,
            progress=log,
            p_floor=params.p_floor,
            p_floor_quality_scale=params.p_floor_quality_scale,
            delta_logl=params.delta_logl,
            support_ratio=params.support_ratio,
            shortlist_k=params.estep_shortlist_k,
            shortlist_frac=params.estep_shortlist_frac,
            round1_rule=params.round1_rule(),
            near_tie_z=params.near_tie_z,
            error_rate=params.read_error_rate,
            end_tolerance=params.end_tolerance,
        )
    else:
        estep_stats = run_em_estep(
            rd / "templates" / TEMPLATES_FASTA,
            corpus.fasta_path,
            store=store,
            reads=reads,
            output_dir=rd / "assignments",
            round_index=r,
            threads=params.threads,
            minimap2_n=params.minimap2_n,
            index_batch_size=params.index_batch_size,
            p_floor=params.p_floor,
            p_floor_quality_scale=params.p_floor_quality_scale,
            delta_logl=params.delta_logl,
            support_ratio=params.support_ratio,
            near_tie_z=params.near_tie_z,
            error_rate=params.read_error_rate,
            round1_rule=params.round1_rule(),
            end_tolerance=params.end_tolerance,
            progress=log,
            **_estep_aligner_kwargs(params, rd, corpus),
        )
    t_estep = time.time() - t0
    _warn_on_saturation(estep_stats, params, log)
    # Whether a null runner-up means "no rival" or "never looked": the lazy
    # round-1 walk stops at its first admitted template.
    estep_stats["runner_up_measured"] = runner_up_measured(
        r, estep_aligner=params.estep_aligner, round1_rule=params.round1_rule()
    )

    assignments = _read_assignments(rd / "assignments")
    if prev_assignments is not None:
        estep_stats["n_newly_lost"] = _newly_lost(prev_assignments, assignments)
    t1 = time.time()
    nodes, node_membership, mstep_block = _run_mstep(
        r, rd, store, corpus, assignments, params, log
    )
    t_mstep = time.time() - t1
    mstep_block.update(_read_invariant(assignments, nodes, node_membership, r, log))

    churn = (
        rf.measure_churn(
            prev_assignments, assignments, _read_lineage(rd), n_reads=corpus.n_reads
        )
        if prev_assignments is not None
        else {}
    )
    result = RoundResult(
        round_index=r,
        n_templates=int(store.n_templates),
        estep=estep_stats,
        n_nodes=int(nodes.num_rows),
        churn=churn,
        seconds={"estep": round(t_estep, 1), "mstep": round(t_mstep, 1)},
        mstep=mstep_block,
    )
    (rd / "round.json").write_text(json.dumps(asdict(result), indent=2, default=str))
    return result, assignments, nodes, node_membership


def _estep_aligner_kwargs(params: EmParams, rd: Path, corpus) -> dict:
    """The extra ``run_em_estep`` arguments for the chosen aligner."""
    if params.estep_aligner == "minimap2":
        return {}
    return {
        "aligner": "edlib",
        "shortlist_k": params.estep_shortlist_k,
        "shortlist_frac": params.estep_shortlist_frac,
        "align_workers": params.estep_align_workers or params.threads,
        "corpus_path": corpus.arrow_path,
        "templates_path": rd / "templates" / TEMPLATES_ARROW,
    }


def _newly_lost(prev: pa.Table, now: pa.Table) -> int:
    """Reads assigned in the previous round and unassigned in this one.

    The cheapest leading indicator of a systemic loss — a masked family, a
    quality tail — visible in ``round.json`` instead of needing a forensic
    job over two rounds' parquet.
    """
    prev_rows = prev.column("read_row").to_numpy(zero_copy_only=False)
    prev_has = prev.column("template_id").to_numpy(zero_copy_only=False) >= 0
    now_rows = now.column("read_row").to_numpy(zero_copy_only=False)
    now_has = now.column("template_id").to_numpy(zero_copy_only=False) >= 0
    was = np.sort(prev_rows[prev_has])
    lost = now_rows[~now_has]
    at = np.searchsorted(was, lost)
    np.clip(at, 0, max(was.shape[0] - 1, 0), out=at)
    return int((was[at] == lost).sum()) if was.size else 0


_ESTEP_STAMP = "estep.json"

#: The two-pass E-step's admission and candidate rules, as a version. A
#: change to WHAT is admitted or HOW a candidate is scored is as much a
#: mid-run switch as a changed floor, and has no parameter to stamp.
#: 1 — through 91e7c69. 2 — placement guard (half the shorter sequence);
#: native candidates scored by distinct probes and aligned at the join's
#: diagonal (review of 91e7c69).
_TWO_PASS_RULES = 2


def _check_estep_stamp(rounds_dir: Path, params: EmParams, resume: bool) -> None:
    """Refuse a resume that would switch E-step aligners mid-run; stamp it.

    Rounds already on disk were assigned by one aligner, and the M-step built
    the next round's templates from those CIGARs — so a resume that continues
    under the other aligner writes a run whose rounds disagree about how a
    read was aligned while the manifest records one of them. A stampless
    rounds directory predates the flag and can only be minimap2's.
    """
    rounds_dir.mkdir(parents=True, exist_ok=True)
    path = rounds_dir / _ESTEP_STAMP
    want: dict = {
        "estep_aligner": params.estep_aligner,
        "p_floor_quality_scale": params.p_floor_quality_scale,
        "round1_rule": params.round1_rule(),
        "end_tolerance": params.end_tolerance,
    }
    if params.estep_aligner in ("edlib", "native"):
        # The shortlist is what the ranking sees; a changed size mid-run
        # makes the rounds' assignments incomparable, exactly like a
        # changed floor. Stamped only where it acts.
        want.update(
            estep_shortlist_k=int(params.estep_shortlist_k),
            estep_shortlist_frac=float(params.estep_shortlist_frac),
            two_pass_rules=_TWO_PASS_RULES,
        )
    if params.estep_aligner == "native":
        from constellation.sequencing.transcriptome.cluster.denovo.em.native import (
            NativeParams,
        )

        want.update(
            kmer=int(params.kmer),
            window=int(params.window),
            **NativeParams(
                probes_per_read=params.estep_probes_per_read
            ).semantic(),
        )
    if resume and any(rounds_dir.glob(f"r*/{_SUCCESS}")):
        # A stamp from before a field existed reads as that field's default:
        # an old run could only have been running what the code then did —
        # which for the round-1 rule was replication-first, whatever the
        # seeder.
        # The shortlist defaults are what the OLD code ran, not today's: a
        # stamp from before they were recorded belongs to a 16-deep run.
        defaults = {
            "estep_aligner": "minimap2",
            "p_floor_quality_scale": None,
            "round1_rule": "replication",
            # Before 2026-11-20 nothing compared a read's extent with its
            # template's.
            "end_tolerance": None,
            "estep_shortlist_k": 16,
            "estep_shortlist_frac": 0.8,
            "two_pass_rules": 1,
        }
        have = json.loads(path.read_text()) if path.exists() else {}
        for key, value in want.items():
            if have.get(key, defaults.get(key)) == value:
                continue
            if key == "estep_aligner":
                raise ValueError(
                    f"--resume would continue {rounds_dir.parent}, whose "
                    f"finished rounds were assigned with --estep-aligner "
                    f"{have.get(key, 'minimap2')!r}, under {value!r}. Later "
                    f"rounds' templates were built from those alignments, so "
                    f"the run would mix aligners under one manifest. Choose "
                    f"another --output-dir, or restore the original aligner."
                )
            if key == "two_pass_rules":
                raise ValueError(
                    f"--resume would continue {rounds_dir.parent}, whose "
                    f"finished rounds were assigned by an earlier two-pass "
                    f"E-step (rules v{have.get(key, 1)}; this is "
                    f"v{value}). v2 refuses an alignment placed over less "
                    f"than half the shorter of read and template, and under "
                    f"--estep-aligner native scores a candidate by distinct "
                    f"shared probes and aligns it where the join placed it. "
                    f"The rounds would not be comparable. Choose another "
                    f"--output-dir."
                )
            raise ValueError(
                f"--resume would continue {rounds_dir.parent}, whose finished "
                f"rounds admitted and shortlisted with {key} = "
                f"{have.get(key, defaults.get(key))!r}, under {value!r}. The "
                f"assignments would not be comparable across rounds. Choose "
                f"another --output-dir, or restore the original value."
            )
    path.write_text(json.dumps(want, indent=2))


def _warn_on_saturation(stats: dict, params: EmParams, log) -> None:
    """The pool must contain every template within p_floor. Say so if it did not.

    minimap2 truncates by SCORE, and among near-clone templates score
    differences are 1-2 units — arbitrary. So a read whose candidate list hit
    the ``-N`` cap had its pool truncated, and both rankers then arbitrated
    over an arbitrary subset of the set they were supposed to rank. That is
    not a degraded answer; it is an answer to a different question, which is
    why this is loud rather than informational.
    """
    frac = stats.get("cap_hit_fraction", 0.0)
    if frac > 0.01:
        log(
            f"  WARNING: {frac:.2%} of reads hit the -N {params.minimap2_n} "
            "candidate cap, so their pool was TRUNCATED and this round's "
            f"rankings are unsound for them. Raise --minimap2-n."
        )
    trunc = stats.get("shortlist_truncated_fraction", 0.0)
    if trunc > 0.01:
        log(
            f"  WARNING: {trunc:.2%} of reads had their edlib shortlist cut "
            f"(--estep-shortlist-k {params.estep_shortlist_k}) where the cut "
            "could have changed their assignment. Raise --estep-shortlist-k "
            "or lower --estep-shortlist-frac."
        )


def _seed_stamp(params: EmParams) -> dict:
    """Only the fields the seeder actually reads, per seeding mode.

    Stamping every field would refuse a resume over a changed `--rounds`,
    which the seed stage neither reads nor is invalidated by.
    """
    shared = ("seeding", "seed_representative", "min_seed_reads")
    per_mode = (
        # `min_aa_length` is the ORF seeder's KEY — change it and the seeds
        # are different ORFs. The kmer seeder never reads it (its templates
        # carry no ORF), so it must not invalidate a kmer resume.
        (
            "min_aa_length",
            "fold_identity",
            "max_len_delta",
            "kmer",
            "window",
            "minimizers_per_seq",
        )
        if params.seeding == "orf"
        else (
            "kmer",
            "window",
            "minimizers_per_seq",
            "seed_identity",
            "seed_max_5p_overhang",
            "seed_max_3p_overhang",
            "seed_grouping",
            "min_shared",
            "diag_span_max",
        )
    )
    return {k: getattr(params, k) for k in (*shared, *per_mode)}


def _check_seed_stamp(seed_dir: Path, params: EmParams, log) -> None:
    """Refuse a resume whose seeding parameters differ from what is on disk."""
    if not (seed_dir / _SUCCESS).exists():
        return  # nothing was seeded here yet; there is nothing to disagree with
    path = seed_dir / "params.json"
    if not path.exists():
        _check_legacy_seed(seed_dir, params)
        return
    want = _seed_stamp(params)
    have = json.loads(path.read_text())
    if have.get("seeding") != want["seeding"]:
        # Report only this. The stamp is per-mode, so every other "difference"
        # is really a field the other seeder does not have, and listing them
        # buries the one fact that matters.
        raise ValueError(
            f"--resume would reuse the seed stage in {seed_dir}, but it was "
            f"produced by the {have.get('seeding')!r} seeder and this run asks "
            f"for {want['seeding']!r}. Round 1's templates would be one "
            f"seeder's while the manifest recorded the other's. Choose another "
            f"--output-dir."
        )
    changed = [k for k, v in want.items() if have.get(k) != v]
    if changed:
        detail = ", ".join(f"{k}: {have.get(k)!r} -> {want[k]!r}" for k in changed)
        raise ValueError(
            f"--resume would reuse the seed stage in {seed_dir}, but its "
            f"parameters differ ({detail}). Re-seeding silently would leave "
            f"round 1's templates disagreeing with the manifest. Choose "
            f"another --output-dir, or restore the original values."
        )
    log(f"--resume: reusing the {have.get('seeding', 'orf')} seed stage")


def _check_legacy_seed(seed_dir: Path, params: EmParams) -> None:
    """An unstamped ``seed/`` predates stamping. Verify it another way, or refuse.

    It can only have come from the ORF seeder, since that is the only one that
    existed — so a kmer run against it would reuse ORF templates under a kmer
    manifest. But "it is ORF-seeded" is not enough on its own: this release
    changed the effective ``--min-aa-length`` for ORF seeding from 60 to 30,
    so an ordinary legacy resume would keep the 60-aa seeds and write a
    manifest claiming 30. That is the same defect the stamp exists to prevent,
    one release earlier.

    A *completed* legacy run recorded its parameters in ``manifest.json``, so
    that is checkable. An interrupted one recorded nothing, and reusing what
    cannot be verified is exactly how an artifact from an earlier attempt gets
    read back as if it belonged to this one — so that case is refused.
    """
    if params.seeding != "orf":
        raise ValueError(
            f"{seed_dir} predates seed-parameter stamping, so it can only "
            f"hold ORF-seeded templates, but this run asks for "
            f"seeding={params.seeding!r}. Choose another --output-dir."
        )

    manifest = seed_dir.parent / "manifest.json"
    if not manifest.exists():
        raise ValueError(
            f"{seed_dir} predates seed-parameter stamping and its run never "
            f"completed, so there is no record of what produced these "
            f"templates — and this release changed the ORF seeder's effective "
            f"--min-aa-length from 60 to 30, so reusing them would put "
            f"60-aa-seeded templates under a manifest claiming 30. Start a "
            f"fresh --output-dir, or delete {seed_dir} to re-seed."
        )
    try:
        recorded = json.loads(manifest.read_text()).get("parameters", {})
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{seed_dir} predates seed-parameter stamping and its "
            f"manifest.json could not be read ({exc}), so what produced these "
            f"templates cannot be verified. Start a fresh --output-dir."
        ) from None

    want = _seed_stamp(params)
    # `seeding` postdates those manifests; everything else is comparable.
    changed = [
        k
        for k, v in want.items()
        if k != "seeding" and k in recorded and recorded[k] != v
    ]
    if changed:
        detail = ", ".join(f"{k}: {recorded[k]!r} -> {want[k]!r}" for k in changed)
        raise ValueError(
            f"--resume would reuse the pre-stamp seed stage in {seed_dir}, but "
            f"the manifest of the run that produced it records different "
            f"parameters ({detail}). Note this release changed the ORF "
            f"seeder's effective --min-aa-length from 60 to 30, so an "
            f"unchanged command line can still land here. Pass the original "
            f"values, or choose another --output-dir."
        )


def _round_one_templates(corpus, reads, output_dir, params, resume, log):
    """Round 1's templates, from whichever seeder ``params.seeding`` names."""
    seed_dir = output_dir / "seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    # The stamp is already checked in `_loop`, for every resume rather than
    # only the ones that land here.
    if resume and (seed_dir / _SUCCESS).exists():
        return pq.read_table(seed_dir / "templates.parquet")

    if params.seeding == "kmer":
        return _seed_kmer(reads, seed_dir, params, log)

    log(f"seeding ORFs over {reads.n_reads:,} reads…")
    seed, _read_orf = extract_seed_orfs(
        reads.table,
        min_aa_length=params.min_aa_length,
        representative=params.seed_representative,
        threads=params.threads,
        progress=log,
    )
    if seed.num_rows == 0:
        return TEMPLATE_TABLE.empty_table()
    log(f"folding {seed.num_rows:,} distinct ORFs…")
    fold = fold_orfs(
        seed,
        identity=params.fold_identity,
        max_len_delta=params.max_len_delta,
        kmer=params.kmer,
        window=params.window,
        minimizers_per_seq=params.minimizers_per_seq,
        threads=params.threads,
        progress=log,
    )
    row_of_id = {rid: i for i, rid in enumerate(reads.read_id.to_pylist())}
    templates = templates_from_seeds(
        seed,
        group_rep_orf=fold.group_rep_orf,
        group_n_reads=fold.group_n_reads,
        read_quality_of_row=reads.dorado_quality,
        read_row_of_id=row_of_id,
        min_seed_reads=params.min_seed_reads,
    )
    pq.write_table(templates, seed_dir / "templates.parquet")
    pq.write_table(seed, seed_dir / "seed_orfs.parquet")
    # The same shape the kmer seeder reports, so `section_seeding` renders
    # either without branching and the two are comparable at a glance.
    n_reads = np.asarray(
        templates.column("orf_replication").to_numpy(zero_copy_only=False)
    )
    _write_seed_stage(
        seed_dir,
        params,
        {
            "seeding": "orf",
            "n_reads": int(reads.n_reads),
            "n_orfs": int(seed.num_rows),
            "n_clusters": int(templates.num_rows),
            "n_clusters_ge2": int((n_reads >= 2).sum()),
            "template_mb": round(
                float(
                    pc.sum(pc.utf8_length(templates.column("sequence"))).as_py() or 0
                )
                / 1e6,
                3,
            ),
            "reads_per_template": round(
                float(n_reads.sum() / max(templates.num_rows, 1)), 3
            ),
            "singleton_frac": round(
                float((n_reads == 1).mean()) if n_reads.size else 0.0, 6
            ),
            "largest_cluster_reads": int(n_reads.max()) if n_reads.size else 0,
            "largest_cluster_read_frac": round(
                float(n_reads.max() / reads.n_reads) if n_reads.size else 0.0, 6
            ),
        },
    )
    log(f"round 1: {templates.num_rows:,} templates")
    return templates


def _seed_kmer(reads, seed_dir, params, log):
    """Round 1's templates from read-level kmer clustering."""
    log(f"kmer-clustering {reads.n_reads:,} reads for seeding…")
    result = seed_by_kmer_clustering(
        reads.table,
        identity=params.seed_identity,
        max_5p_overhang=params.seed_max_5p_overhang,
        max_3p_overhang=params.seed_max_3p_overhang,
        kmer=params.kmer,
        window=params.window,
        minimizers_per_seq=params.minimizers_per_seq,
        min_shared=params.min_shared,
        diag_span_max=params.diag_span_max,
        grouping=params.seed_grouping,
        min_seed_reads=params.min_seed_reads,
        representative=params.seed_representative,
        max_cluster_read_frac=params.max_cluster_read_frac,
        min_chain_cluster_reads=params.min_chain_cluster_reads,
        threads=params.threads,
        progress=log,
    )
    pq.write_table(result.templates, seed_dir / "templates.parquet")
    pq.write_table(result.read_cluster, seed_dir / "read_cluster.parquet")
    _write_seed_stage(seed_dir, params, result.stats)
    log(f"round 1: {result.templates.num_rows:,} templates")
    return result.templates


def _write_seed_stage(seed_dir: Path, params: EmParams, stats: dict) -> None:
    """Persist the seed stage's stats + parameter stamp, then mark it done.

    `_SUCCESS` last, and only after both writes: it means "everything this
    stage owes the run is on disk", and the stamp is one of those things —
    without it a resume cannot tell which seeder produced these templates.
    """
    (seed_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    (seed_dir / "params.json").write_text(
        json.dumps(_seed_stamp(params), indent=2, default=str)
    )
    (seed_dir / _SUCCESS).write_bytes(b"")


def _run_mstep(r, rd, store, corpus, assignments, params, log):
    """Run one round's M-step; return ``(nodes, membership, mstep_block)``.

    ``mstep_block`` goes into ``round.json``: ``n_units`` (which shards are
    the round's, :mod:`.round_io`) and the per-template accounting summed
    from the ``templates`` table (:mod:`.evidence`).

    ``mstep/`` is cleared first — before the early return too — because
    ``run_batched`` never clears its output and writes one shard per unit,
    so an earlier attempt with more units leaves shards a later reader that
    globs the directory would take for this round's (:mod:`.round_io`).
    """
    out = rd / "mstep"
    shutil.rmtree(out, ignore_errors=True)
    srt, starts = sort_assignments_by_template(assignments)
    if srt.num_rows == 0:
        return (
            REFINED_NODE_TABLE.empty_table(),
            NODE_MEMBERSHIP_TABLE.empty_table(),
            {"n_units": 0, **_template_counters(None)},
        )

    bounds = np.concatenate([starts, [srt.num_rows]])
    tr = srt.column("template_row").to_numpy(zero_copy_only=False)
    rows = tr[starts].astype(np.int64)
    row_lo = np.zeros(store.n_templates, dtype=np.int64)
    row_hi = np.zeros(store.n_templates, dtype=np.int64)
    row_lo[rows] = bounds[:-1]
    row_hi[rows] = bounds[1:]

    workers = params.mstep_workers or params.threads
    units = plan_mstep_units(
        np.arange(store.n_templates),
        row_lo,
        row_hi,
        store.lengths(),
        n_units=max(workers * params.units_per_worker, 1),
        max_members=params.mstep.max_members_per_template,
    )
    log(f"round {r}: M-step over {rows.size:,} live templates in {len(units)} units")

    outputs = run_batched(
        mstep_worker,
        iter_unit_batches(srt, units),
        output_dir=out,
        output_keys=mstep_output_keys(params.mstep_evidence),
        n_workers=max(int(workers), 1),
        worker_kwargs={
            "corpus_path": str(corpus.arrow_path),
            "templates_path": str(rd / "templates" / TEMPLATES_ARROW),
            "round_index": r,
            "params": params.mstep,
            "evidence": params.mstep_evidence,
        },
        stage_label=f"mstep-r{r}",
        total=len(units),
    )
    shards = outputs["nodes"].shard_paths
    # In node order, not shard order: the shards are one per unit and the
    # units depend on the worker count, while the rows here become the next
    # round's template ids.
    nodes = in_node_order(
        pa_ds.dataset(shards, schema=REFINED_NODE_TABLE).to_table()
        if shards
        else REFINED_NODE_TABLE.empty_table()
    )
    mem_shards = outputs["node_membership"].shard_paths
    membership = in_membership_order(
        pa_ds.dataset(mem_shards, schema=NODE_MEMBERSHIP_TABLE).to_table()
        if mem_shards
        else NODE_MEMBERSHIP_TABLE.empty_table()
    )
    tmpl_shards = outputs["templates"].shard_paths
    templates = (
        pa_ds.dataset(tmpl_shards, schema=MSTEP_TEMPLATE_TABLE).to_table(
            columns=["status", "n_nodes_emitted"]
        )
        if tmpl_shards
        else None
    )
    evidence_bytes = sum(
        path.stat().st_size
        for key in mstep_output_keys(params.mstep_evidence)[2:]
        for path in outputs[key].shard_paths
    )
    return nodes, membership, {
        "n_units": len(units),
        **_template_counters(templates),
        # On disk beyond the nodes and membership: what --mstep-evidence
        # costs, so its default can be judged on real data.
        "evidence_bytes": int(evidence_bytes),
    }


def _template_counters(templates: pa.Table | None) -> dict[str, int]:
    """What the round's M-step did, template by template, summed."""
    out = {
        "n_templates": 0,
        "n_split": 0,
        **{f"n_{status}": 0 for status in STATUSES},
    }
    if templates is None or templates.num_rows == 0:
        out["n_failed"] = 0
        return out
    status = templates.column("status").to_numpy(zero_copy_only=False)
    emitted = templates.column("n_nodes_emitted").to_numpy(zero_copy_only=False)
    out["n_templates"] = int(templates.num_rows)
    out["n_split"] = int((emitted > 1).sum())
    for name in STATUSES:
        out[f"n_{name}"] = int((status == name).sum())
    # The kernel raised: whatever the fallback produced, it was not a split.
    out["n_failed"] = out[f"n_{STATUS_FALLBACK_POOLED}"] + out[
        f"n_{STATUS_FALLBACK_TEMPLATE}"
    ]
    return out


def _read_invariant(assignments, nodes, membership, r, log) -> dict[str, int]:
    """Every assigned read is in exactly one node: the invariant quant reads.

    Recorded every round and warned about loudly when broken, because the
    way it used to break — a template whose M-step raised emitted nothing —
    was silent.
    """
    tr = assignments.column("template_row").to_numpy(zero_copy_only=False)
    n_assigned = int((tr >= 0).sum())
    n_in_nodes = int(
        nodes.column("n_reads").to_numpy(zero_copy_only=False).sum()
    ) if nodes.num_rows else 0
    block = {
        "n_reads_assigned": n_assigned,
        "n_reads_in_nodes": n_in_nodes,
        "n_membership_rows": int(membership.num_rows),
    }
    if n_in_nodes != n_assigned or membership.num_rows != n_assigned:
        log(
            f"WARNING round {r}: {n_assigned:,} reads were assigned but the "
            f"M-step's nodes hold {n_in_nodes:,} ({membership.num_rows:,} "
            f"membership rows) — reads were lost or double-counted"
        )
    return block


def _read_assignments(directory: Path) -> pa.Table:
    files = sorted(Path(directory).glob("part-*.parquet"))
    if not files:
        return EM_ASSIGNMENT_TABLE.empty_table()
    return pa_ds.dataset(files, schema=EM_ASSIGNMENT_TABLE).to_table()


#: Per round, written when the round starts: the parameters it runs under.
ROUND_PARAMS = "params.json"

#: What :data:`ROUND_PARAMS` holds; bumped when a field changes meaning.
ROUND_PARAMS_VERSION = 1

#: Libraries whose behaviour a replay depends on. numpy's
#: ``Generator.choice`` (the M-step's member subsample) is not promised
#: stable across releases, and the kernels are numpy / edlib throughout.
_RECORDED_LIBRARIES = ("numpy", "scipy", "pyarrow", "edlib")


def _check_mstep_state(rounds_dir: Path, params: EmParams, resume: bool) -> None:
    """Refuse a resume whose M-step would split templates under other rules.

    Each finished round's ``params.json`` records the M-step it ran. A
    resume continues that run, so the rules that decided which templates
    split must be the ones it ran under; otherwise the rounds disagree about
    what a split needs while the manifest records one of them. Compared per
    round, on what that round actually used (``MStepParams.semantic``): an
    annotation floor may change, and a route the round had not switched on
    yet used none of its settings, so a run copied after round 1 may resume
    under others. A field a record lacks reads as the code before it did
    (``mstep_pool.MSTEP_LEGACY_DEFAULTS``, the map replay uses). A round
    recorded before ``params.json`` existed is not compared. Not called for
    a finalize-only resume, which runs no round.
    """
    if not resume or not rounds_dir.is_dir():
        return
    for marker in sorted(rounds_dir.glob(f"r*/{_SUCCESS}")):
        rd = marker.parent
        path = rd / ROUND_PARAMS
        try:
            r = int(rd.name[1:])
        except ValueError:
            continue
        if not path.exists():
            continue
        recorded = json.loads(path.read_text()).get("params", {}).get("mstep")
        if recorded is None:
            continue
        try:
            have = mstep_params_from_record(recorded).semantic(r)
        except UnknownMStepFields as exc:
            raise ValueError(
                f"--resume would continue {rounds_dir.parent}: round {r}'s "
                f"M-step record cannot be read by this code ({exc}). Choose "
                f"another --output-dir."
            ) from None
        want = params.mstep.semantic(r)
        differ = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
        if differ:
            shown = ", ".join(
                f"{k} = {have.get(k)!r} (now {want.get(k)!r})" for k in differ
            )
            raise ValueError(
                f"--resume would continue {rounds_dir.parent}, whose round {r} "
                f"ran the M-step with {shown}. The rounds would split templates "
                f"under different rules while the manifest records one. Choose "
                f"another --output-dir, or restore the original values."
            )


def _round_params_record(params: EmParams, corpus_digest: str) -> dict:
    """``rNN/params.json``: everything a later replay of one of this round's
    templates needs to run the M-step exactly as the round did."""
    from importlib import metadata

    import constellation
    from constellation.sequencing.transcriptome.cluster.denovo.variants import (
        ErrorModel,
    )

    def _version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return {
        "version": ROUND_PARAMS_VERSION,
        "params": asdict(params),
        # The model every stage of every round uses: the loop never passes
        # one, so this is ErrorModel()'s defaults. A per-round refit is
        # wanted and deliberately deferred until clustering quality can be
        # assessed (the M-step's disagreement statistics are its substrate).
        "error_model": {"refit": False, **asdict(ErrorModel())},
        "corpus_digest": corpus_digest,
        "constellation": constellation.__version__,
        "libraries": {name: _version(name) for name in _RECORDED_LIBRARIES},
    }


def _cached_corpus_digest(corpus) -> str:
    """:func:`~.corpus.corpus_digest`, cached beside the corpus.

    One pass over the whole corpus, so it is done once and kept under the
    file's size and modification time; a corpus rebuilt in place misses the
    cache and is digested afresh.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        corpus_digest,
    )

    path = Path(corpus.arrow_path)
    st = path.stat()
    key = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    cache = path.parent / "digest.json"
    try:
        record = json.loads(cache.read_text())
        if record.get("key") == key:
            return str(record["corpus_digest"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    digest = corpus_digest(path)
    _write_json(cache, {"key": key, "corpus_digest": digest})
    return digest


def _write_json(path: Path, payload: dict) -> None:
    """Atomically: a record half-written is a record that lies."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


def _write_table(path: Path, table: pa.Table) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


@dataclass(frozen=True, slots=True)
class _NodeGraph:
    """One round's graph, as the merge needs it."""

    path: Path
    stats: dict
    stamp: dict
    ids: np.ndarray  # template id of every node row
    origin: np.ndarray  # split origin of every node row, -1 = none
    n_reads: np.ndarray


def _graph_stamp(params: EmParams, digest: str) -> dict:
    """What the cached edges depend on.

    The predicate is in it because the edge table stores ``mergeable``; the
    execution-only knobs (threads, chunk sizes) are not, because the output
    does not depend on them.
    """
    return {
        **gr.graph_stamp(params.graph, digest),
        "predicate": asdict(params.merge_predicate()),
    }


def _node_graph(rd: Path, nodes: pa.Table, r: int, params: EmParams, log) -> _NodeGraph:
    """Relate round ``r``'s nodes, or reuse the graph already on disk.

    Cached at ``rd/graph/`` and reused only when the stamp — kernel version,
    graph parameters, predicate, and a digest of the very sequences, ids, read
    counts and split origins — is equal and the file opens. The cache this
    replaces (``merge/pairs.parquet``) was reused whenever it opened.
    """
    n = nodes.num_rows
    ids = np.asarray(rf.template_id_for(r + 1, np.arange(n)), dtype=np.int64)
    n_reads = (
        nodes.column("n_reads").to_numpy(zero_copy_only=False).astype(np.int64)
    )
    parents = (
        nodes.column("parent_template_id")
        .to_numpy(zero_copy_only=False)
        .astype(np.int64)
    )
    origin = gr.split_origins(rd.parent, r, parents)
    sequences = nodes.column("consensus")
    stamp = _graph_stamp(
        params, gr.input_digest(sequences, ids, n_reads, origin)
    )

    gdir = rd / "graph"
    edges = gdir / "edges.parquet"
    if (gdir / _SUCCESS).exists() and _parquet_opens(edges):
        try:
            have = json.loads((gdir / "params.json").read_text())
            stats = json.loads((gdir / "stats.json").read_text())
        except (OSError, ValueError):
            have = stats = None
        if have == json.loads(json.dumps(stamp)) and stats is not None:
            return _NodeGraph(edges, stats, stamp, ids, origin, n_reads)

    # Anything else in there is from another attempt or other parameters.
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    log(f"round {r}: relating {n:,} nodes")
    result = gr.build_graph(
        sequences,
        ids=ids,
        n_reads=n_reads,
        split_origin=origin,
        node_round=r,
        params=params.graph,
        predicate=params.merge_predicate(),
        threads=params.threads,
        output_path=edges,
        progress=log,
    )
    _write_json(gdir / "params.json", stamp)
    _write_json(gdir / "stats.json", result.stats)
    (gdir / _SUCCESS).write_bytes(b"")
    return _NodeGraph(edges, result.stats, stamp, ids, origin, n_reads)


def _graph_or_failure(
    rd: Path, nodes: pa.Table, r: int, params: EmParams, log, *, merging: bool
) -> tuple[_NodeGraph | None, str | None]:
    """The graph, or why there is none.

    A graph nothing merges from is a report: if it fails, the round it
    describes is no less finished, so the failure is recorded and the round
    goes on. A graph a merge reads is part of the round, and its failure is
    the round's.
    """
    try:
        return _node_graph(rd, nodes, r, params, log), None
    except Exception as exc:  # noqa: BLE001 — a report never sinks a round
        if merging:
            raise
        log(
            f"round {r}: template graph failed ({type(exc).__name__}: {exc}); "
            f"nothing depends on it, continuing"
        )
        return None, f"{type(exc).__name__}: {exc}"


def _mergeable(graph: _NodeGraph, params: EmParams, *, exact_only: bool) -> dict:
    """The mergeable pairs of a graph, reading only those rows off disk."""
    edges = pq.read_table(graph.path, filters=[("mergeable", "==", True)])
    return gr.mergeable_pairs(
        edges, params.merge_predicate(), exact_only=exact_only
    )


def _refine_and_merge(rd: Path, nodes, store, r: int, params: EmParams, log, reads=None):
    """Next templates from this round's nodes; merged, if the run merges.

    One path for the live loop and the resume rebuild, so a resumed round
    does exactly what the live one did. What it did is written to
    ``refine.json`` before the round's marker, because the next resume has to
    be able to check it.
    """
    refined = rf.next_templates(nodes, store, round_index=r)
    if refined.templates.num_rows == 0:
        return refined

    merging = params.merges_after(r)
    record: dict[str, Any] = {
        "round": int(r),
        "template_graph": params.template_graph,
        "graph": "off",
        "merge_applied": False,
        "n_nodes": int(nodes.num_rows),
        "n_templates_before": int(refined.templates.num_rows),
    }
    merged = rf.MERGED_TABLE.empty_table()
    if params.template_graph != "rounds":
        # This round was somebody's final one and is being refined after
        # all, by a run that relates nothing here. The graph it was left
        # with describes a configuration this run is not.
        shutil.rmtree(rd / "graph", ignore_errors=True)
    else:
        graph, failure = _graph_or_failure(
            rd, nodes, r, params, log, merging=merging
        )
        record["graph"] = "ok" if graph is not None else "failed"
        if failure is not None:
            record["graph_error"] = failure
        if graph is not None:
            record["n_still_mergeable"] = int(graph.stats.get("n_mergeable", 0))
            record["n_kin_refused_same"] = int(graph.stats.get("n_kin_refused_same", 0))
        if graph is not None and merging:
            pred = params.merge_predicate()
            pairs = _mergeable(graph, params, exact_only=False)
            refined = rf.apply_merge(
                refined,
                pairs,
                tol_5p=pred.tol_5p,
                tol_3p=pred.tol_3p,
                origin_ids=None if pred.merge_siblings else graph.ids,
                origin=None if pred.merge_siblings else graph.origin,
            )
            merged = refined.merged
            record.update(
                merge_applied=True,
                predicate=asdict(pred),
                graph_stamp=graph.stamp,
                **_merge_counts(merged, pairs, graph),
            )
    record["n_merged"] = int(refined.n_merged)
    refined, reseed = _reseed_unmatched(rd, refined, nodes, reads, r, params, log)
    record.update(reseed)
    record["n_templates_after"] = int(refined.templates.num_rows)

    # Always written, empty or not: a file that is only there when something
    # merged is a file a re-run that merges nothing leaves behind.
    _write_table(rd / "merged.parquet", merged)
    # This round has a successor now, so it is no longer anybody's final one.
    for stale in ("final.json", "merged_final.parquet", FOLDED_FINAL, FINAL_PARAMS):
        (rd / stale).unlink(missing_ok=True)
    shutil.rmtree(rd / _FINAL_GRAPH, ignore_errors=True)
    _write_json(rd / "refine.json", record)
    if refined.n_merged and log:
        log(f"round {r}: merged {refined.n_merged:,} templates")
    return refined


def reseed_representative(params: EmParams) -> str:
    """The representative policy reseeding elects with: the run's own, unless
    it needs an ORF the kmer seeder never predicts (``most-5p-flank``, an
    em-orf policy), in which case the kmer default, ``longest-above-quality``.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.elect import (
        ORF_DEPENDENT_POLICIES,
    )

    if params.seed_representative in ORF_DEPENDENT_POLICIES:
        return "longest-above-quality"
    return params.seed_representative


def _reseed_unmatched(rd: Path, refined, nodes, reads, r: int, params: EmParams, log):
    """Templates for the reads round ``r`` found no template of their extent
    for (``unassigned_reason == 'extent'``), added to the next round's.

    The E-step's extent rule refuses a read every template whose ends are
    not within ``end_tolerance`` of its own, so a 5'-truncated molecule with
    no template of its length would leave the output for being a different
    length (PI, 2026-11-20: such a read seeds a template of its own). The
    reads are grouped by the kmer seeder under the run's own seeding gate —
    its overhangs follow the tolerance — and one is elected per group, so
    near-identical molecules share a template instead of each capturing
    itself. They take rows after the nodes', ids ``(r + 1) << 40 | row``,
    and a ``seed`` lineage row with no parent. Returns ``(refined, record)``.
    """
    import dataclasses as _dc

    import pyarrow.dataset as ds

    record: dict[str, Any] = {"n_reseeded_reads": 0, "n_reseeded_templates": 0}
    adir = rd / "assignments"
    if params.end_tolerance is None or reads is None or not adir.exists():
        return refined, record
    parts = sorted(adir.glob("part-*.parquet"))
    if not parts:
        return refined, record
    hit = (
        ds.dataset(parts)
        .to_table(
            columns=["read_row"], filter=pc.field("unassigned_reason") == "extent"
        )
        .column("read_row")
        .to_numpy(zero_copy_only=False)
    )
    rows = np.unique(hit.astype(np.int64))
    if rows.size == 0:
        return refined, record
    sub = pa.table(
        {
            name: chunked_take(reads.table.column(name), rows, reads.chunk_starts)
            for name in reads.table.column_names
        }
    )
    log(f"round {r}: seeding templates for {rows.size:,} reads of no template's extent")
    representative = reseed_representative(params)
    record["reseed_representative"] = representative

    def _seed(grouping: str):
        return seed_by_kmer_clustering(
            sub,
            identity=params.seed_identity,
            max_5p_overhang=params.seed_max_5p_overhang,
            max_3p_overhang=params.seed_max_3p_overhang,
            kmer=params.kmer,
            window=params.window,
            minimizers_per_seq=params.minimizers_per_seq,
            min_shared=params.min_shared,
            diag_span_max=params.diag_span_max,
            grouping=grouping,
            min_seed_reads=1,
            representative=representative,
            max_cluster_read_frac=params.max_cluster_read_frac,
            min_chain_cluster_reads=params.min_chain_cluster_reads,
            threads=params.threads,
            progress=None,
            # The guard's fraction is of the corpus, not of this subset.
            corpus_reads=int(reads.n_reads),
        )

    try:
        result = _seed(params.seed_grouping)
    except ChainedClusterError as exc:
        # The reads still need templates: radius-1 greedy grouping cannot
        # chain, so it is the fallback rather than dropping them.
        record["reseed_chained"] = str(exc)
        log(f"round {r}: reseeding chained ({exc}); grouping greedily instead")
        result = _seed("greedy")
    t = result.templates
    if t.num_rows == 0:
        return refined, record
    first = int(nodes.num_rows)  # rows after every node's, so ids never collide
    ids = rf.template_id_for(r + 1, first + np.arange(t.num_rows))
    local = t.column("seed_read_row").to_numpy(zero_copy_only=False).astype(np.int64)
    t = t.set_column(
        t.schema.get_field_index("template_id"), "template_id", pa.array(ids)
    ).set_column(
        t.schema.get_field_index("seed_read_row"),
        "seed_read_row",
        pa.array(np.where(local >= 0, rows[np.maximum(local, 0)], -1).astype(np.int32)),
    )
    size = t.column("orf_replication").to_numpy(zero_copy_only=False).astype(float)
    lineage = pa.table(
        {
            "round": pa.array(np.full(t.num_rows, r + 1, dtype=np.int32)),
            "child_template_id": pa.array(ids),
            "parent_template_id": pa.array(np.full(t.num_rows, -1, dtype=np.int64)),
            "rule": pa.array(["seed"] * t.num_rows, pa.string()),
            "n_reads": pa.array(size),
        },
        schema=rf.LINEAGE_TABLE,
    )
    record.update(n_reseeded_reads=int(rows.size), n_reseeded_templates=int(t.num_rows))
    return (
        _dc.replace(
            refined,
            templates=pa.concat_tables(
                [refined.templates, t.select(refined.templates.column_names).cast(refined.templates.schema)]
            ),
            lineage=pa.concat_tables([refined.lineage, lineage]),
            n_children=int(refined.n_children) + int(t.num_rows),
        ),
        record,
    )


def _merge_counts(merged: pa.Table, pairs: dict, graph: _NodeGraph) -> dict:
    """What a merge pass left behind, and how much of it undid a split.

    ``n_still_mergeable``: pairs the predicate accepts whose two templates
    both survived — refused by a group guard, or passed over because a
    neighbour was claimed first. ``n_merged_kin``: absorbed templates that
    share a split origin with their survivor, which only ``merge_siblings``
    or a kin-exempt pair (the same, or byte-identical before 2026-11-24)
    allows.
    """
    gone = merged.column("absorbed_template_id").to_numpy(zero_copy_only=False)
    kept = merged.column("survivor_template_id").to_numpy(zero_copy_only=False)
    still = ~np.isin(pairs["src_template_id"], gone) & ~np.isin(
        pairs["dst_template_id"], gone
    )
    a = graph.origin[np.searchsorted(graph.ids, gone)]
    b = graph.origin[np.searchsorted(graph.ids, kept)]
    return {
        "n_still_mergeable": int(still.sum()),
        "n_merged_kin": int(((a >= 0) & (a == b)).sum()),
    }


#: Rebuild passes the final merge may make while undoing absorptions whose
#: reads the rebuilt survivor refused for their extent. Each pass can only
#: undo; a pass that undoes nothing ends it.
_MAX_UNDO_PASSES = 4


def _absorptions_to_undo(
    nodes: pa.Table,
    membership: pa.Table,
    survivor: np.ndarray,
    keep: np.ndarray,
    refused: dict,
) -> np.ndarray:
    """The absorbed node rows (of the merge's INPUT) some read of which its
    survivor's rebuild refused for extent (``refused``: merged-table row ->
    corpus rows). Ascending."""
    if not refused or membership is None or membership.num_rows == 0:
        return np.empty(0, dtype=np.int64)
    read = np.concatenate([np.asarray(v, dtype=np.int64) for v in refused.values()])
    by = np.concatenate(
        [np.full(len(v), int(keep[int(j)]), dtype=np.int64) for j, v in refused.items()]
    )
    pid = nodes.column("parent_template_id").to_numpy(zero_copy_only=False)
    hap = nodes.column("haplotype_id").to_numpy(zero_copy_only=False).astype(np.int64)
    m_row = membership.column("read_row").to_numpy(zero_copy_only=False).astype(np.int64)
    pick = np.isin(m_row, read)
    if not pick.any():
        return np.empty(0, dtype=np.int64)
    m_key = rf._pair_key(
        membership.column("parent_template_id").to_numpy(zero_copy_only=False)[pick],
        membership.column("haplotype_id").to_numpy(zero_copy_only=False)[pick].astype(np.int64),
    )
    n_key = rf._pair_key(pid, hap)
    order = np.argsort(n_key)
    at = np.clip(np.searchsorted(n_key[order], m_key), 0, len(order) - 1)
    found = n_key[order][at] == m_key
    node_of_read = dict(zip(m_row[pick][found].tolist(), order[at][found].tolist()))
    undo = set()
    for row, surv in zip(read.tolist(), by.tolist()):
        node = node_of_read.get(row)
        if node is not None and node != surv and int(survivor[node]) == surv:
            undo.add(node)
    return np.array(sorted(undo), dtype=np.int64)


def _final_graph_and_merge(
    rd: Path,
    nodes,
    membership,
    r: int,
    params: EmParams,
    log,
    *,
    corpus_path: Path | str | None = None,
) -> tuple[pa.Table, pa.Table, dict]:
    """The final nodes' graph, and the final merge if the run merges.

    The last round is never refined, so its graph is built here (or found, if
    an earlier invocation stopped at this round). The merge is the run's —
    the same predicate as between rounds, the deepest member surviving — and
    because no M-step follows, the survivor's consensus is rebuilt here from
    the pooled reads of its group (:mod:`.rebuild`) and its ORF called on
    that. Held to exact pairs with the longest member kept, as it once was,
    the final output carried 7-13k of round 6's splits unmerged and the
    wrong form more often than not (ledger #52, #55).

    ``corpus_path`` is where the reads are; without it (tests) the survivors
    keep their own consensus and ``final["rebuild"]`` says so.
    """
    final: dict[str, Any] = {
        "round": int(r),
        "template_graph": params.template_graph,
        "graph": "off",
        "merge_applied": False,
        "n_merged": 0,
        "n_nodes": int(nodes.num_rows),
    }
    # Whatever an earlier invocation related or folded here, it was not
    # these clusters.
    shutil.rmtree(rd / _FINAL_GRAPH, ignore_errors=True)
    (rd / FOLDED_FINAL).unlink(missing_ok=True)
    if params.template_graph == "off":
        shutil.rmtree(rd / "graph", ignore_errors=True)
        return nodes, membership, final
    if nodes.num_rows == 0:
        final["graph"] = "empty"
        return nodes, membership, final

    graph, failure = _graph_or_failure(
        rd, nodes, r, params, log, merging=params.merge
    )
    if graph is None:
        final.update(graph="failed", graph_error=failure)
        return nodes, membership, final
    final["graph"] = "ok"
    final["n_kin_refused_same"] = int(graph.stats.get("n_kin_refused_same", 0))

    keep = np.arange(nodes.num_rows, dtype=np.int64)
    merged = rf.MERGED_TABLE.empty_table()
    if params.merge:
        pred = params.merge_predicate()
        pairs = _mergeable(graph, params, exact_only=False)
        # The merge's inputs, kept: an absorption the rebuild undoes is
        # re-applied from them.
        pre_nodes, pre_membership = nodes, membership
        nodes, membership, n_merged, survivor = rf.merge_nodes(
            nodes,
            membership,
            pairs,
            tol_5p=pred.tol_5p,
            tol_3p=pred.tol_3p,
            origin=None if pred.merge_siblings else graph.origin,
            prefer="support",
        )
        merged = rf.merged_table(
            graph.ids,
            survivor,
            pairs["src_row"],
            pairs["dst_row"],
            pairs["off_5p"],
            pairs["off_3p"],
            graph.n_reads,
            round_index=r + 1,
        )
        keep = np.flatnonzero(survivor == keep)
        final.update(
            merge_applied=True,
            n_merged=int(n_merged),
            predicate=asdict(pred),
            graph_stamp=graph.stamp,
            n_merged_kin=_merge_counts(merged, pairs, graph)["n_merged_kin"],
        )
        if n_merged and log:
            log(f"final output: merged {n_merged:,} nodes")
        if n_merged:
            # Survivors that absorbed something, as rows of the MERGED table.
            absorbed_into = np.bincount(survivor, minlength=survivor.shape[0])[keep]
            grew = np.flatnonzero(absorbed_into > 1)
            if corpus_path is None:
                final["rebuild"] = "skipped: no corpus"
            else:
                n_undone = 0
                for _pass in range(_MAX_UNDO_PASSES):
                    refused: dict = {}
                    rebuilt_nodes, counts, rebuilt_rows = rebuild_survivors(
                        nodes,
                        membership,
                        grew,
                        str(corpus_path),
                        params=params.mstep,
                        identity_floor=params.p_floor,
                        quality_scale=params.p_floor_quality_scale,
                        end_tolerance=params.end_tolerance,
                        threads=params.threads,
                        log=log,
                        refused_out=refused,
                    )
                    undo = _absorptions_to_undo(
                        pre_nodes, pre_membership, survivor, keep, refused
                    )
                    # The last pass keeps what it rebuilt: undoing after it
                    # would leave nodes rebuilt for another grouping.
                    if undo.size == 0 or _pass == _MAX_UNDO_PASSES - 1:
                        break
                    # A node some of whose reads the survivor's rebuilt
                    # consensus refused for their extent was never of the
                    # survivor's extent: it stays a cluster of its own, with
                    # its reads and consensus, and the survivor is rebuilt
                    # from what is left. Whole nodes, so membership, counts
                    # and the merge record agree.
                    n_undone += int(undo.size)
                    survivor = survivor.copy()
                    survivor[undo] = undo
                    nodes, membership, n_merged = rf.apply_survivors(
                        pre_nodes, pre_membership, survivor
                    )
                    merged = rf.merged_table(
                        graph.ids,
                        survivor,
                        pairs["src_row"],
                        pairs["dst_row"],
                        pairs["off_5p"],
                        pairs["off_3p"],
                        graph.n_reads,
                        round_index=r + 1,
                    )
                    keep = np.flatnonzero(survivor == np.arange(survivor.shape[0]))
                    absorbed_into = np.bincount(survivor, minlength=survivor.shape[0])[keep]
                    grew = np.flatnonzero(absorbed_into > 1)
                    final.update(
                        n_merged=int(n_merged),
                        n_merged_kin=_merge_counts(merged, pairs, graph)["n_merged_kin"],
                    )
                nodes = rebuilt_nodes
                final["n_merge_undone_extent"] = n_undone
                if n_undone and log:
                    log(
                        f"final output: {n_undone:,} absorbed node(s) kept apart, "
                        f"their reads refused by the survivor for their extent"
                    )
                final["rebuild"] = "ok"
                final.update(counts)
                final["rebuilt_rows"] = rebuilt_rows
                if counts["n_rebuilt"]:
                    # The graph the merge read measured consensus sequences
                    # the rebuild has just replaced. What the export needs
                    # to measure the clusters that are actually written.
                    final["export_graph"] = {
                        "sequences": nodes.column("consensus"),
                        "ids": graph.ids[keep],
                        "n_reads": nodes.column("n_reads")
                        .to_numpy(zero_copy_only=False)
                        .astype(np.int64),
                        "origin": gr.merged_origins(graph.origin, survivor, keep),
                    }
    _write_table(rd / "merged_final.parquet", merged)
    if final.get("export_graph") is not None:
        folded = rf.MERGED_TABLE.empty_table()
        if params.final_fold_same:
            nodes, membership, keep, folded = _fold_same_final(
                rd,
                nodes,
                membership,
                keep,
                final,
                params,
                log or (lambda _m: None),
                corpus_path=corpus_path,
                round_index=r + 1,
            )
        else:
            final["same_fold"] = "off"
        _write_table(rd / FOLDED_FINAL, folded)
    final["edges_path"] = graph.path
    final["keep_rows"] = keep
    return nodes, membership, final


#: The final stage's closing fold (`_fold_same_final`): clusters folded into
#: another because, after the rebuild, the two were the same. A
#: `MERGED_TABLE`, ids the round's node ids, as `merged_final.parquet`.
FOLDED_FINAL = "folded_final.parquet"


def _select_same_folds(
    n: int,
    pairs: dict,
    n_reads: np.ndarray,
    seq_len: np.ndarray,
    *,
    tol_5p: int,
    tol_3p: int,
    origin: np.ndarray | None,
    refuses,
) -> tuple[np.ndarray, int]:
    """The closing fold's groups, with read-level eligibility settled first.

    ``pairs`` are same pairs by row (``mergeable_pairs``); ``refuses(absorbed,
    into)`` answers, per pair of rows, whether ``into``'s ends refuse some
    read of ``absorbed``. The pairs are grouped as the merge groups them
    (deepest first, the group's ends within the tolerance, kin by the
    predicate's rule); any absorption refused for extent removes its edge
    and the grouping is made again, until none is refused. Removing a member
    after the grouping instead would leave the neighbours it had crowded out
    of the group's end allowance apart for no reason (Codex's review,
    2026-11-25). Each (absorbed, survivor) pair is checked once; every pass
    removes an edge, so the loop ends. Returns ``(survivor, n_refused)``.
    """
    a = np.asarray(pairs["src_row"], dtype=np.int64)
    b = np.asarray(pairs["dst_row"], dtype=np.int64)
    rows = np.arange(n, dtype=np.int64)
    allowed = np.ones(a.shape[0], dtype=bool)
    verdict: dict[tuple[int, int], bool] = {}
    while True:
        survivor = rf.select_merges(
            n,
            a[allowed],
            b[allowed],
            np.asarray(pairs["off_5p"], dtype=np.int64)[allowed],
            np.asarray(pairs["off_3p"], dtype=np.int64)[allowed],
            n_reads,
            seq_len,
            tol_5p=tol_5p,
            tol_3p=tol_3p,
            kin_exempt=np.asarray(pairs["kin_exempt"], dtype=bool)[allowed],
            origin=origin,
            prefer="support",
        )
        joined = [(int(x), int(survivor[x])) for x in np.flatnonzero(survivor != rows)]
        todo = [p for p in joined if p not in verdict]
        if todo:
            got = refuses(
                np.array([p[0] for p in todo], dtype=np.int64),
                np.array([p[1] for p in todo], dtype=np.int64),
            )
            verdict.update(zip(todo, np.asarray(got, dtype=bool).tolist()))
        bad = [min(p) * n + max(p) for p in joined if verdict[p]]
        if not bad:
            return survivor, int(sum(verdict.values()))
        allowed &= ~np.isin(
            np.minimum(a, b) * n + np.maximum(a, b), np.asarray(bad, dtype=np.int64)
        )


def _fold_same_final(
    rd: Path,
    nodes: pa.Table,
    membership: pa.Table,
    keep: np.ndarray,
    final: dict,
    params: EmParams,
    log,
    *,
    corpus_path,
    round_index: int,
) -> tuple[pa.Table, pa.Table, np.ndarray, pa.Table]:
    """The final stage's last step: fold the clusters that are now the same.

    The final merge is one pass, and the rebuild after it re-makes each
    survivor's consensus from its group's reads, which moves its ends to
    the pooled reads' medians and can flip a majority base. So clusters can
    be the same after the rebuild that were not before it, and pairs the one
    star pass left apart can be byte-identical by then: on Nov2026 em_261120
    that was 244 of the output's 467 twin pairs. Repeating merge and rebuild
    would be a third copy of the M-step's consensus step, each pass able to
    make new same pairs. The last step is instead a sameness check that
    changes no consensus, so one pass is final.

    The clusters are related as written here (the graph the cluster-edge
    export needs anyway, built before the outputs rather than after). Their
    same pairs — ``equivalent``, no edits, within the predicate's
    tolerances, kin exempt by its rule — are grouped as the merge groups
    them (the deepest first, the group's ends within the tolerance). An
    absorbed cluster joins only if the survivor's consensus refuses none of
    its reads for extent (:func:`~.rebuild.extent_refusals`); otherwise it
    stays apart, whole. The survivor keeps its consensus, ends and ORF, and
    holds the absorbed reads. ``folded_final.parquet`` records each fold;
    ``final.json`` its counts. Returns ``(nodes, membership, keep, folded)``
    with ``keep`` the merge input's rows that are still clusters.
    """
    export = final["export_graph"]
    try:
        edges_path = _relate_final_clusters(rd, final, params, log)
    except Exception as exc:  # noqa: BLE001 — the clusters stand without it
        final["same_fold"] = f"failed: {type(exc).__name__}: {exc}"[:500]
        log(f"final output: relating the clusters failed ({final['same_fold']})")
        return nodes, membership, keep, rf.MERGED_TABLE.empty_table()
    pred = params.merge_predicate()
    # Exact and mergeable: the stored verdict is the run's predicate, so this
    # reads only rows that can fold, not every exact `contained` edge.
    pairs = gr.mergeable_pairs(
        pq.read_table(
            edges_path, filters=[("n_edits", "==", 0), ("mergeable", "==", True)]
        ),
        pred,
        exact_only=True,
    )
    n = nodes.num_rows
    rows = np.arange(n, dtype=np.int64)
    n_reads = nodes.column("n_reads").to_numpy(zero_copy_only=False).astype(np.int64)
    seq_len = pc.utf8_length(nodes.column("consensus")).to_numpy(zero_copy_only=False)

    def refuses(absorbed: np.ndarray, into: np.ndarray) -> np.ndarray:
        return extent_refusals(
            nodes,
            membership,
            absorbed,
            into,
            str(corpus_path),
            identity_floor=params.p_floor,
            quality_scale=params.p_floor_quality_scale,
            end_tolerance=params.end_tolerance,
            threads=params.threads,
        )

    survivor, n_refused = _select_same_folds(
        n,
        pairs,
        n_reads,
        seq_len,
        tol_5p=pred.tol_5p,
        tol_3p=pred.tol_3p,
        origin=None if pred.merge_siblings else export["origin"],
        refuses=refuses,
    )
    folded = rf.merged_table(
        export["ids"],
        survivor,
        pairs["src_row"],
        pairs["dst_row"],
        pairs["off_5p"],
        pairs["off_3p"],
        n_reads,
        round_index=round_index,
    )
    nodes, membership, n_folded = rf.apply_survivors(nodes, membership, survivor)
    kept = np.flatnonzero(survivor == rows)
    still = np.isin(pairs["src_row"], kept) & np.isin(pairs["dst_row"], kept)
    rebuilt = np.asarray(final.get("rebuilt_rows", []), dtype=np.int64)
    final["rebuilt_rows"] = np.searchsorted(kept, rebuilt[np.isin(rebuilt, kept)])
    final["export_graph"] = {
        "sequences": nodes.column("consensus"),
        "ids": export["ids"][kept],
        "n_reads": nodes.column("n_reads").to_numpy(zero_copy_only=False).astype(np.int64),
        "origin": gr.merged_origins(export["origin"], survivor, kept),
    }
    # The edges of the clusters as related, and which of their rows are
    # still clusters: the export reads these instead of relating again.
    final["final_edges_path"] = edges_path
    final["final_edge_rows"] = kept
    final.update(
        same_fold="ok",
        n_same_pairs=int(pairs["src_row"].shape[0]),
        n_same_folded=int(n_folded),
        n_same_refused_extent=int(n_refused),
        n_same_remaining=int(still.sum()),
    )
    if n_folded:
        log(
            f"final output: folded {n_folded:,} cluster(s) into another they "
            f"had become the same as"
            + (
                f" ({int(n_refused):,} pair(s) refused for their reads' extent)"
                if n_refused
                else ""
            )
        )
    return nodes, membership, np.asarray(keep, dtype=np.int64)[kept], folded


#: Where the final clusters are related again, when the final merge rebuilt
#: any of them. Beside the round's own ``graph/``, which is the graph the
#: merge read and stays what it was.
_FINAL_GRAPH = "graph_final"


def _relate_final_clusters(rd: Path, final: dict, params: EmParams, log) -> Path:
    """Relate the clusters as written; return the edge file.

    The round's graph relates the nodes the M-step emitted. The final merge
    then rebuilt every survivor's consensus from its pooled reads, so an
    edge of that graph touching a rebuilt survivor describes a sequence
    that is in no output: its overhangs, edits and relation were measured
    on the consensus the rebuild replaced, beside a length taken from the
    one that replaced it (review of 91e7c69). A rebuild moves ends and
    bases, so the pairs that are edges can change too — a pair that was
    staggered may be equivalent now — and only a fresh candidate join finds
    those. So the final clusters are related from scratch: one more graph
    stage, 4-8 min at 9.4M reads like the round's own, and only when
    something was rebuilt.
    """
    export = final["export_graph"]
    gdir = rd / _FINAL_GRAPH
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    log(
        f"final output: relating the {len(export['sequences']):,} clusters "
        f"again ({final['n_rebuilt']:,} were rebuilt after the round's graph)"
    )
    result = gr.build_graph(
        export["sequences"],
        ids=export["ids"],
        n_reads=export["n_reads"],
        split_origin=export["origin"],
        node_round=int(final["round"]),
        params=params.graph,
        predicate=params.merge_predicate(),
        threads=params.threads,
        output_path=gdir / "edges.parquet",
        progress=log,
    )
    _write_json(gdir / "stats.json", result.stats)
    (gdir / _SUCCESS).write_bytes(b"")
    return gdir / "edges.parquet"


def _cluster_edges(
    output_dir: Path,
    final: dict,
    clusters,
    paths: dict,
    log,
    *,
    rd: Path | None = None,
    params: EmParams | None = None,
) -> dict:
    """Write ``cluster_edges.parquet``; return its counts.

    Nothing reads this file back — not even a merge, which has already
    happened — so it is a report whichever way the run was configured, and
    the run it describes is finished: the clusters are on disk. A failure
    here is recorded, and must not cost the run its manifest.

    The edges come from the round's graph, projected onto the survivors —
    unless the final merge rebuilt a consensus, in which case that graph is
    about sequences that were not written and the clusters are related
    again (:func:`_relate_final_clusters`). ``final["cluster_edges_source"]``
    says which. If relating them again fails there is no edge file, rather
    than the stale one.
    """
    if final.get("edges_path") is None:
        return {}
    try:
        edges_path, keep_rows = final["edges_path"], final["keep_rows"]
        final["cluster_edges_source"] = "round_graph"
        origin = predicate = None
        if final.get("final_edges_path") is not None:
            # Related already, before the closing fold; the fold changed
            # which rows are clusters, what they hold and whose kin they are.
            final["cluster_edges_source"] = "final_clusters"
            edges_path = final["final_edges_path"]
            keep_rows = final["final_edge_rows"]
            origin = final["export_graph"]["origin"]
            predicate = params.merge_predicate() if params is not None else None
        elif final.get("export_graph") is not None:
            if rd is None or params is None:
                raise ValueError(
                    "the final merge rebuilt consensus sequences, so the "
                    "clusters must be related again, and that needs the "
                    "round directory and the run's parameters"
                )
            final["cluster_edges_source"] = "final_clusters"
            edges_path = _relate_final_clusters(rd, final, params, log)
            keep_rows = np.arange(clusters.num_rows, dtype=np.int64)
        paths["cluster_edges"], counts = write_cluster_edges(
            output_dir,
            edges_path,
            keep_rows,
            clusters,
            cluster_origin=origin if predicate is not None else None,
            predicate=predicate,
        )
        return counts
    except Exception as exc:  # noqa: BLE001 — a report never sinks a run
        for name in (CLUSTER_EDGES, CLUSTER_EDGES + ".tmp"):
            (output_dir / name).unlink(missing_ok=True)
        paths.pop("cluster_edges", None)
        final["cluster_edges_error"] = f"{type(exc).__name__}: {exc}"
        log(
            f"cluster_edges.parquet could not be written "
            f"({type(exc).__name__}: {exc}); the clusters are unaffected"
        )
        return {}


def _write_final_record(rd: Path, final: dict, n_clusters: int, counts: dict) -> None:
    """``final.json``: what the final stage did, counted AFTER it did it.

    The record this replaces reported the pre-merge redundancy of a cluster
    table that had already been merged.
    """
    record = {
        k: v
        for k, v in final.items()
        if k
        not in (
            "edges_path",
            "keep_rows",
            "export_graph",
            "rebuilt_rows",
            "final_edges_path",
            "final_edge_rows",
        )
    }
    record["n_clusters"] = int(n_clusters)
    record.update({k: int(v) for k, v in counts.items()})
    _write_json(rd / "final.json", record)


#: Where the merge this version removed left its record. Its presence with a
#: merge in it is how a run directory is known to descend from that criterion.
_LEGACY_MERGE_STATS = Path("merge") / "stats.json"


def _check_merge_state(rounds_dir: Path, params: EmParams, resume: bool) -> None:
    """Refuse a resume that would change what finished rounds merged.

    A merge changes the templates every later round is built from, so it is a
    commitment of the run in the way the seeder and the E-step aligner are —
    but it is made per round (``merge_from_round``), so it is checked per
    round. A completed round with a ``refine.json`` must have merged exactly
    when this invocation would have, under the same predicate and graph.

    A completed round with NO ``refine.json`` was never refined under this
    version: it was the run's last or converged round, it produced no
    templates, or it predates the record. It accepts anything — which is what
    makes turning merge on for the rounds *after* a finished run possible —
    unless it carries the removed detector's record of a merge. Those
    templates cannot be reproduced, and continuing would put two merge
    criteria under one manifest.
    """
    if not resume or not rounds_dir.exists():
        return
    done = sorted(
        int(d.name[1:])
        for d in rounds_dir.glob("r*")
        if d.name[1:].isdigit() and (d / _SUCCESS).exists()
    )
    run = rounds_dir.parent
    # What each refined round did. A round the removed detector refined
    # without merging anything is a round that did not merge, and is held to
    # that like any other.
    record: dict[int, dict] = {}
    for r in done:
        rd = rounds_dir / f"r{r:02d}"
        if (rd / "refine.json").exists():
            record[r] = json.loads((rd / "refine.json").read_text())
            continue
        legacy = rd / _LEGACY_MERGE_STATS
        if not legacy.exists():
            continue
        try:
            old = json.loads(legacy.read_text())
        except (OSError, ValueError):
            old = {}
        if old.get("merge_applied") and int(old.get("n_merged", 0)) > 0:
            raise ValueError(
                f"--resume would continue {run}, whose round {r} merged "
                f"{int(old['n_merged']):,} templates under the minimap2 "
                f"redundancy criterion (local identity, proportional "
                f"coverage) that this version removed. Those templates "
                f"cannot be reproduced, and continuing would put two merge "
                f"criteria under one manifest. Choose another --output-dir."
            )
        record[r] = {"merge_applied": False}

    # The one --merge-from-round this directory accepts: where its merging
    # began, or past everything it refined if it never merged.
    merged = [r for r, have in record.items() if have.get("merge_applied")]
    accepted = min(merged) if merged else (max(record) + 1 if record else 1)
    want = params.merge_predicate()
    for r, have in sorted(record.items()):
        was, would = bool(have.get("merge_applied")), params.merges_after(r)
        if was != would:
            if merged:
                fix = (
                    f"Resume with --merge --merge-from-round {accepted}, as "
                    f"it was run, or choose another --output-dir."
                )
            else:
                fix = (
                    f"To merge only from here on, pass --merge-from-round "
                    f"{accepted}."
                )
            raise ValueError(
                f"--resume would continue {run}, whose round {r} "
                f"{'merged' if was else 'did not merge'} its templates, as a "
                f"run that {'would' if would else 'would not'} have. Later "
                f"rounds' templates descend from that choice, so the run "
                f"would mix both under one manifest. {fix}"
            )
        if not was:
            continue
        # The graph first: an unset merge tolerance IS the graph's, so a
        # changed graph tolerance shows up in the predicate too, and naming
        # the predicate would send the user to the wrong flags.
        old = have.get("graph_stamp") or {}
        new = json.loads(json.dumps(gr.graph_stamp(params.graph, "")))
        for key in ("kernel_version", "graph"):
            if old.get(key) != new.get(key):
                raise ValueError(
                    f"--resume would continue {run}, whose round {r} merged "
                    f"from a graph built with {key} = {old.get(key)}, with "
                    f"{key} = {new.get(key)}. A merge reads the graph, so "
                    f"its parameters are committed once a round has merged. "
                    f"Restore them or choose another --output-dir."
                )
        recorded = have.get("predicate")
        if isinstance(recorded, dict) and "kin_exempt" not in recorded:
            # Written before the field: only byte-identical kin were exempt.
            recorded = {**recorded, "kin_exempt": gr.KIN_EXEMPT_BEFORE}
        if recorded != asdict(want):
            why = (
                f" Its rounds let kin merge only when "
                f"{_KIN_EXEMPT_WORDS[recorded['kin_exempt']]}; this run would "
                f"let them merge when {_KIN_EXEMPT_WORDS[want.kin_exempt]}, "
                f"and the templates of its later rounds descend from that "
                f"rule."
                if isinstance(recorded, dict)
                and recorded.get("kin_exempt") in _KIN_EXEMPT_WORDS
                and recorded.get("kin_exempt") != want.kin_exempt
                else ""
            )
            raise ValueError(
                f"--resume would continue {run}, whose round {r} merged "
                f"under {recorded}, with the merge predicate "
                f"{asdict(want)}.{why} Restore the original merge flags or "
                f"choose another --output-dir."
            )


#: How a resume refusal names each `MergePredicate.kin_exempt` rule.
_KIN_EXEMPT_WORDS = {
    "same": "they are the same (equivalent, no edits)",
    "identical": "they are byte-identical",
}


def _write_lineage(rd: Path, lineage: pa.Table) -> Path:
    """Write ``rd/lineage.parquet`` atomically.

    A parquet file is only readable once its footer lands, so a run killed
    mid-write leaves a file that EXISTS and cannot be opened. Recovery then
    sees a present file, declines to rebuild, and the next round dies on
    ArrowInvalid instead. Rename into place so the path is either absent or
    complete.
    """
    path = rd / "lineage.parquet"
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(lineage, tmp)
    tmp.replace(path)
    return path


def _read_lineage(rd: Path) -> pa.Table:
    path = rd.parent / f"r{int(rd.name[1:]) - 1:02d}" / "lineage.parquet"
    return pq.read_table(path) if path.exists() else rf.LINEAGE_TABLE.empty_table()


def _resume_point(
    rounds_dir: Path, resume: bool, log, params: EmParams | None = None, reads=None
):
    """Start after the last round with a ``_SUCCESS``; rebuild its successor.

    Returns ``(start_round, templates, prev_assignments, history)``. The last
    two matter: without the previous round's assignments the resumed round has
    nothing to measure churn against and reports none, and without the history
    ``churn.tsv`` is overwritten with only the resumed invocation's rounds.
    """
    if not resume or not rounds_dir.exists():
        return 1, None, None, []
    done = sorted(
        int(d.name[1:])
        for d in rounds_dir.glob("r*")
        if d.name[1:].isdigit() and (d / _SUCCESS).exists()
    )
    if not done:
        return 1, None, None, []
    last = done[-1]
    prev = _read_assignments(rounds_dir / f"r{last:02d}" / "assignments")
    history = _read_history(rounds_dir, done)
    nxt_dir = rounds_dir / f"r{last + 1:02d}" / "templates"
    # The _SUCCESS marker, not the file's existence: a run interrupted DURING
    # that write leaves a truncated Arrow file behind, and trusting it makes
    # resume die with ArrowInvalid instead of rebuilding from the round that
    # did finish.
    if (nxt_dir / _SUCCESS).exists() and (nxt_dir / TEMPLATES_ARROW).exists():
        log(f"resuming at round {last + 1}")
        with pa.memory_map(str(nxt_dir / TEMPLATES_ARROW), "r") as mm:
            with pa.ipc.open_file(mm) as reader:
                return last + 1, reader.read_all(), prev, history
    # The successor's templates were never written: rebuild them from this
    # round's nodes, which with the assignments is all a restart needs.
    rd = rounds_dir / f"r{last:02d}"
    nodes_dir = rd / "mstep" / "nodes"
    store_path = rd / "templates" / TEMPLATES_ARROW
    if not nodes_dir.exists() or not store_path.exists():
        return 1, None, None, []
    log(f"resuming after round {last} (rebuilding its successor's templates)")
    # Through round_io, never a glob: shards an earlier attempt with more
    # units left behind would otherwise become duplicate templates.
    nodes = read_round_nodes(rd)
    store = TemplateStore.open(store_path)
    try:
        refined = _refine_and_merge(
            rd, nodes, store, last, params or EmParams(), log, reads=reads
        )
        # Persist the rebuilt lineage too: the resumed round's churn needs it
        # to tell a split from a genuine switch, and rebuilding it without
        # writing it would discard exactly that. Always, not only when the
        # file on disk will not open: the rebuild is deterministic, so for a
        # round this run refined before it writes what is there — and for one
        # it did not (a former final round, or one an older version refined)
        # the file there describes a refine that is not this one, without the
        # `merge` rows that make an absorbed template's reads inherited.
        _write_lineage(rd, refined.lineage)
        return last + 1, refined.templates, prev, history
    finally:
        store.close()


def _parquet_opens(path: Path) -> bool:
    """Does the file have a footer? Without reading what is above it.

    :func:`_lineage_is_readable` reads the table, which for a lineage is one
    row per node; an edge file is tens of millions of rows.
    """
    if not path.exists():
        return False
    try:
        pq.read_metadata(path)
    except Exception:  # noqa: BLE001 - any failure to open means "rebuild it"
        return False
    return True


def _lineage_is_readable(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        pq.read_table(path)
    except Exception:  # noqa: BLE001 - any failure to open means "rebuild it"
        return False
    return True


def _read_history(rounds_dir: Path, done: list[int]) -> list[RoundResult]:
    """Rebuild finished rounds' summaries from their own ``round.json``.

    So a resumed run's churn.tsv carries the whole run rather than only the
    rounds this invocation happened to execute.
    """
    out: list[RoundResult] = []
    for r in done:
        j = _round_json(rounds_dir / f"r{r:02d}")
        if not j:
            continue
        out.append(
            RoundResult(
                round_index=int(j.get("round_index", r)),
                n_templates=int(j.get("n_templates", 0)),
                estep=j.get("estep", {}),
                n_nodes=int(j.get("n_nodes", 0)),
                churn=j.get("churn", {}),
                seconds=j.get("seconds", {}),
                mstep=j.get("mstep", {}),
            )
        )
    return out


def _round_json(d: Path) -> dict:
    path = d / "round.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _graph_seconds(output_dir: Path, r: int) -> float | None:
    """The graph stage's wall time for round ``r``, where it ran.

    Read from the graph's own stats: ``round.json`` is written before the
    graph exists and is not rewritten.
    """
    path = output_dir / "rounds" / f"r{r:02d}" / "graph" / "stats.json"
    try:
        return json.loads(path.read_text()).get("seconds", {}).get("total")
    except (OSError, ValueError):
        return None


def _write_summary(output_dir: Path, results: list[RoundResult]) -> None:
    if not results:
        return
    import pyarrow.csv as pcsv

    rows = [
        {
            "round": r.round_index,
            "templates": r.n_templates,
            "nodes": r.n_nodes,
            "reads_assigned": r.estep.get("n_assigned", 0),
            "reads_unassigned": r.estep.get("n_unassigned", 0),
            "cap_hit_fraction": round(r.estep.get("cap_hit_fraction", 0.0), 5),
            "frac_changed": r.churn.get("frac_changed"),
            "frac_changed_lineage": r.churn.get("frac_changed_lineage"),
            # What the stopping rule reads — shown so the decision is legible
            # rather than inferred from the two columns beside it.
            "frac_unsettled": r.churn.get("frac_unsettled"),
            "reads_gained": r.churn.get("n_gained"),
            "reads_lost": r.churn.get("n_lost"),
            "estep_s": r.seconds.get("estep"),
            "mstep_s": r.seconds.get("mstep"),
            "graph_s": _graph_seconds(output_dir, r.round_index),
        }
        for r in results
    ]
    pcsv.write_csv(
        pa.Table.from_pylist(rows),
        str(output_dir / "churn.tsv"),
        write_options=pcsv.WriteOptions(delimiter="\t"),
    )


__all__ = ["EmParams", "RoundResult", "run_em"]
