"""Arrow schemas of a sweep: its plan, and what its map hands its reduce.

A sweep's queries and their channels are written out as
:data:`SWEEP_QUERY_TABLE` and :data:`SWEEP_CHANNEL_TABLE` so that worker
processes read the plan rather than receive it pickled. The map writes
the scans it saw (:data:`SWEEP_SCAN_TABLE`), the points it matched
(:data:`SWEEP_MATCH_TABLE`) and, with a gate, its fragment counts
(:data:`SWEEP_EVIDENCE_TABLE`); the reduce reads them back per bucket of
queries. Channel coordinates (isotope; ion type, position, fragment
charge, loss) use :data:`~constellation.massspec.quant.schemas.XIC_TRACE_TABLE`'s
types, so a trace is a join and a cast, not a conversion. The terms are
defined in ``docs/plans/sweep.md`` ("Vocabulary").
"""

from __future__ import annotations

import pyarrow as pa

from constellation.core.io.schemas import register_schema

#: 2 (2026-11-04): the vocabulary renames (ion → channel, peak → point).
#: 3 (2026-11-05): ``is_decoy`` on queries and the query summary.
#: 4 (2026-11-07): channel abundance is a share of the group's whole modelled
#: distribution and channels may be a top-N selection; the scan ledger
#: carries each scan's TIC and injection time; the cell view
#: (:data:`SWEEP_CELL_TABLE`).
#: 5 (2026-11-09): ``decoy_set`` on queries and the query summary; ``source_query`` on queries.
#: 6 (2026-11-10): the scan ledger carries each scan's acquired m/z range and
#: its parent scan; a cell outside its scan's range is not zero-filled.
#: 7 (2026-11-11): the scan ledger carries each scan's stored point count and
#: whether the sweep read it; a scan read with no points is a slot of zeros
#: (it was a gap). It also carries each scan's injection time imputed or not,
#: its intensity floor and where that came from, its centroider, and the
#: ranges of a scan acquired over several (a cell between them is not
#: acquired).
#: 8 (2026-12-24): the scan ledger carries each scan's header description
#: (analyzer, activation, collision energy, precursor m/z and charge, the
#: instrument's monoisotopic m/z), from which a fragmentation mode is keyed
#: (ladder-evidence plan §1.1).
#: 9 (2026-12-24): the scan ledger carries whether each scan was
#: data-dependent, and keeps a DIA run's header charge and monoisotopic m/z
#: (whether they are an assignment is the scan's, not the run's; review of
#: §1.1 by Codex).
#: 10 (2026-12-24): shadow counts per cell (:data:`SWEEP_SHADOW_TABLE`;
#: ladder-evidence §1.5), and a query's own MS1 bounds (``ms1_rt_lo`` /
#: ``ms1_rt_hi``), so that its MS1 cells reach the scans bracketing its MS2;
#: a channel's own tolerance (window channels).
#: 11 (2026-12-24, Codex's second review of §1.5): a shadow row says how many
#: of its cell's positions the scan acquired (``exposed``).
#: 12 (2026-12-25, Codex's third review of §1.5): and how many of those were
#: hit (``exposed_hits``, never more than ``exposed``); the scan ledger's
#: acquired ranges are on the m/z axis the sweep corrected by (its digest
#: in the table's metadata), and nested ranges are merged.
#: 13 (2026-12-25, the Claude review of §1.3): a shadow position on the
#: cell's ion's own isotopes, placed by its plan (M7, and below an MS1
#: plan's 0 where it places negative isotopes, M2) or physical within the
#: position's tolerance (S2), is neither a hit nor exposed: ``count``,
#: ``hits``, ``exposed`` and ``exposed_hits`` change for a lone ion's cells
#: above about 600 Th at 1+ (and lower at higher charges); no column
#: changed. A ladder ``feature_version`` that counts shadows moves with it.
#: 14 (2026-12-26, the second Claude review of §1.3): an ion's own isotopes
#: are judged at their exact positions (their mass defects, not the cluster
#: spacing: S-rich M+4 and above, F2), below its monoisotope only as far as
#: its labels reach (0 unlabelled, minus its heavy atoms' excess labelled,
#: whatever offsets the plan places: F1 / L-8), and above it only as far as
#: its atoms reach, and none below 10⁻⁶ of its apex (PI: ``OWN_ISOTOPE_FLOOR``,
#: recorded with the shadow settings); ``count``, ``hits``, ``exposed`` and ``exposed_hits``
#: change for those cells, no column changed.
#: 15 (2026-12-27, PI: "exclude the water and ammonia losses now"): a
#: fragment's own single water and ammonia losses and their isotopes are
#: its own positions (``shadows.own_loss_positions``; shifts −18 and up
#: from about 150 Th): ``count``, ``hits``, ``exposed`` and ``exposed_hits``
#: change for MS2 cells; MS1 unchanged, no column changed.
SWEEP_SCHEMA_VERSION: int = 15


def _meta(name: str) -> dict[bytes, bytes]:
    return {b"schema_name": name.encode(), b"schema_version": str(SWEEP_SCHEMA_VERSION).encode()}


# One row per query: an extraction target as the sweep resolved it. `query`
# is the target's position in the input, which is also the order output
# comes in.
SWEEP_QUERY_TABLE: pa.Schema = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        # The query's number in the plan this one was taken from
        # (``QueryPlan.take``), which outputs name it by; ``query`` for a
        # whole plan.
        pa.field("source_query", pa.int32(), nullable=False),
        pa.field("target_id", pa.int64(), nullable=False),
        pa.field("modified_sequence", pa.string(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        # Null: no isolation gate (the query is matched in every window).
        pa.field("precursor_mz", pa.float64(), nullable=True),
        # True where the target gave no precursor m/z and it was computed.
        pa.field("precursor_mz_derived", pa.bool_(), nullable=False),
        # Inclusive retention-time bounds (s); ±inf when unbounded.
        pa.field("rt_lo", pa.float64(), nullable=False),
        pa.field("rt_hi", pa.float64(), nullable=False),
        # Its MS1 bounds where they differ (widened to the MS1 scans that
        # bracket its MS2 scans, ``sweep.windows.with_ms1_brackets``); null:
        # ``rt_lo`` / ``rt_hi``.
        pa.field("ms1_rt_lo", pa.float64(), nullable=True),
        pa.field("ms1_rt_hi", pa.float64(), nullable=True),
        # The one scan its fragments may be matched in, if any.
        pa.field("assigned_scan", pa.int32(), nullable=True),
        pa.field("precursor_id", pa.int64(), nullable=True),
        pa.field("peptide_id", pa.int64(), nullable=True),
        # The target's decoy flag; null where its source did not say.
        pa.field("is_decoy", pa.bool_(), nullable=True),
        # The decoy's set (`XIC_TARGET_TABLE.decoy_set`); null for a target.
        pa.field("decoy_set", pa.int16(), nullable=True),
    ],
    metadata=_meta("SweepQuery"),
)

# One row per channel, an m/z a query expects signal at. `kind` 1 is a
# precursor isotope (matched in MS1 scans), 2 a fragment (matched in MS2 and
# higher). `channel` numbers a query's channels of one kind in output order.
SWEEP_CHANNEL_TABLE: pa.Schema = pa.schema(
    [
        pa.field("kind", pa.int8(), nullable=False),
        pa.field("query", pa.int32(), nullable=False),
        pa.field("channel", pa.int32(), nullable=False),
        pa.field("mz_theoretical", pa.float64(), nullable=False),
        pa.field("precursor_charge", pa.int8(), nullable=False),
        # The precursor's isotope; a fragment's where the plan makes fragment
        # isotope channels (``ChannelSettings.fragment_isotopes`` above 1;
        # ladder-evidence §1.3), null otherwise. Likewise in every table here.
        pa.field("isotope", pa.int8(), nullable=True),
        pa.field("ion_type", pa.int8(), nullable=True),
        pa.field("position", pa.int32(), nullable=True),
        pa.field("fragment_charge", pa.int32(), nullable=True),
        pa.field("loss_id", pa.string(), nullable=True),
        # The isotope's share of its envelope; null where not modelled.
        pa.field("abundance", pa.float32(), nullable=True),
        # What a match counts as evidence for: the isotope, or the rank of
        # the fragment's (ion type, position) within the query, so that one
        # fragment ion seen at two charges or with a loss counts once.
        pa.field("evidence_key", pa.int32(), nullable=False),
        # The channel's own tolerance and its unit; null: the level's.
        pa.field("tolerance", pa.float64(), nullable=True),
        pa.field("tolerance_unit", pa.string(), nullable=True),
    ],
    metadata=_meta("SweepChannel"),
)

# One row per scan the map read, scans without points included.
SWEEP_SCAN_TABLE: pa.Schema = pa.schema(
    [
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("level", pa.int8(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        pa.field("isolation_lower", pa.float64(), nullable=True),
        pa.field("isolation_upper", pa.float64(), nullable=True),
        pa.field("n_points", pa.int32(), nullable=False),
        # The scan's total ion current and ion injection time (ms), from the
        # bundle's scan metadata; null where it records none.
        pa.field("tic", pa.float64(), nullable=True),
        pa.field("iit", pa.float64(), nullable=True),
        # The m/z range the scan acquired, from the bundle's scan metadata;
        # null where it records none.
        pa.field("scan_window_lower", pa.float64(), nullable=True),
        pa.field("scan_window_upper", pa.float64(), nullable=True),
        # The scan one level down it was taken from (recorded, or derived:
        # ``acquisition_structure.parent_scans``); null for none.
        pa.field("parent_scan", pa.int32(), nullable=True),
        # The points the bundle holds for the scan (scan metadata's
        # ``peak_count``); null where it does not say.
        pa.field("peak_count", pa.int64(), nullable=True),
        # Whether the sweep read the scan (inside its scan or RT range).
        pa.field("read", pa.bool_(), nullable=False),
        # Whether ``iit`` was estimated from the TIC, not recorded.
        pa.field("iit_imputed", pa.bool_(), nullable=False),
        # The scan's lowest stored intensity; null where unknown. Its source:
        # 0 none, 1 recorded in the bundle, 2 found by the map.
        pa.field("intensity_floor", pa.float64(), nullable=True),
        pa.field("floor_source", pa.int8(), nullable=False),
        # What made the scan's peaks (scan metadata's ``centroider``).
        pa.field("centroider", pa.string(), nullable=True),
        # Every range of a scan acquired over several; null for one range.
        pa.field(
            "scan_windows",
            pa.list_(pa.struct([pa.field("lower", pa.float64()), pa.field("upper", pa.float64())])),
            nullable=True,
        ),
        # The scan's header, as scan metadata records it (null where it does
        # not): the mass analyzer, the primary activation and its collision
        # energy; the precursor m/z stored (the instrument's monoisotopic
        # m/z where it assigned one, else the isolation target) and charge;
        # and the monoisotopic m/z alone, null where the instrument assigned
        # none (always, for a .dia import). They are the header's: an
        # Orbitrap DIA method records its default charge on every MS2 scan,
        # and `dependent` says whether they are an assignment (true: a
        # data-dependent scan; false: a scan the method fixed, such as a DIA
        # window; null: nothing says). The isolation bounds above are the
        # window isolated, with the instrument's isolation offset applied.
        pa.field("analyzer", pa.string(), nullable=True),
        pa.field("activation_type", pa.string(), nullable=True),
        pa.field("collision_energy", pa.float32(), nullable=True),
        pa.field("precursor_mz", pa.float64(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        pa.field("monoisotopic_mz_override", pa.float64(), nullable=True),
        pa.field("dependent", pa.bool_(), nullable=True),
    ],
    metadata=_meta("SweepScan"),
)

# One row per match: a cell (a query's channel in a scan) and a point the
# rule gave it. Only what the map knows that the reduce cannot look up
# again: everything else is joined from the plan and the scan ledger.
SWEEP_MATCH_TABLE: pa.Schema = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        pa.field("level", pa.int8(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("channel", pa.int32(), nullable=False),
        # The point's position in its scan's stored order; null when a rule
        # aggregates several points into one match.
        pa.field("point_index", pa.int32(), nullable=True),
        pa.field("mz_observed", pa.float64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
        # Points the match stands for (1 except for aggregating rules).
        pa.field("n_points", pa.int32(), nullable=False),
    ],
    metadata=_meta("SweepMatch"),
)

# One row per (query, evidence group, scan) with any evidence: distinct
# evidence keys matched among the scan's evidence peaks, the distinct peaks
# that matched them, the channels involved, and those peaks' summed
# intensity. The gate is defined on peaks (centroids), so these are peaks.
SWEEP_EVIDENCE_TABLE: pa.Schema = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        # 0 for fragments; the precursor charge for isotopes.
        pa.field("group", pa.int8(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("n_keys", pa.int16(), nullable=False),
        pa.field("n_peaks", pa.int16(), nullable=False),
        pa.field("n_channels", pa.int16(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
    ],
    metadata=_meta("SweepEvidence"),
)


# One row per cell with a shadow hit (``sweep.shadows``; ladder-evidence
# §1.5): how many of the cell's shadow positions hold a point (or, counted
# as ``points``, how many points lie near the channel itself), the mean of
# those positions' most intense points, and which positions they were (bit
# j for the j-th shift), and how many of the cell's positions its scan
# acquired (inside its range and not in a gap: what a chance model divides
# by; ``count`` stays out of every position, the pilot's) and how many of
# those were hit (``exposed_hits``: a chance rate is ``exposed_hits /
# exposed``, none where ``exposed`` is 0). A cell the sweep gave shadows
# with no row has none.
SWEEP_SHADOW_TABLE: pa.Schema = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        pa.field("level", pa.int8(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("channel", pa.int32(), nullable=False),
        pa.field("count", pa.int16(), nullable=False),
        # NaN when counted as points.
        pa.field("intensity", pa.float64(), nullable=False),
        pa.field("hits", pa.int64(), nullable=False),
        pa.field("exposed", pa.int16(), nullable=False),
        pa.field("exposed_hits", pa.int16(), nullable=False),
    ],
    metadata=_meta("SweepShadow"),
)


# One row per (scan, point, claiming cell) for each point more than one
# cell matched, as the map found them: the hand-off to the claims table.
SWEEP_CLAIM_TABLE: pa.Schema = pa.schema(
    [
        pa.field("level", pa.int8(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("point_index", pa.int32(), nullable=False),
        pa.field("query", pa.int32(), nullable=False),
        pa.field("channel", pa.int32(), nullable=False),
        # Distinct queries and cells claiming the point.
        pa.field("n_queries", pa.int32(), nullable=False),
        pa.field("n_pairs", pa.int32(), nullable=False),
        pa.field("mz_observed", pa.float64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
    ],
    metadata=_meta("SweepClaim"),
)

# Terminal: one row per query, what the sweep saw of it.
SWEEP_QUERY_SUMMARY_TABLE: pa.Schema = pa.schema(
    [
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("target_id", pa.int64(), nullable=False),
        pa.field("query", pa.int32(), nullable=False),
        pa.field("modified_sequence", pa.string(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        # Null where the target's source did not say (a decoy rate needs it).
        pa.field("is_decoy", pa.bool_(), nullable=True),
        # Which set a decoy belongs to; which sets compete is FDR's choice.
        pa.field("decoy_set", pa.int16(), nullable=True),
        # The evidence gate's verdict; null without a gate.
        pa.field("gate_applicable", pa.bool_(), nullable=True),
        pa.field("passed", pa.bool_(), nullable=True),
        pa.field("n_evidence_scans", pa.int32(), nullable=True),
        pa.field("longest_run", pa.int32(), nullable=True),
        pa.field("best_scan", pa.int32(), nullable=True),
        pa.field("best_rt", pa.float64(), nullable=True),
        # Distinct fragment ions (or isotopes) at the best scan.
        pa.field("best_n_keys", pa.int32(), nullable=True),
        # Scans each level could have matched it in, and cells matched.
        pa.field("n_eligible_ms1", pa.int32(), nullable=False),
        pa.field("n_eligible_ms2", pa.int32(), nullable=False),
        pa.field("n_matched_ms1", pa.int32(), nullable=False),
        pa.field("n_matched_ms2", pa.int32(), nullable=False),
        # Its matches whose point another query also claimed; null without claims.
        pa.field("n_shared_matches", pa.int32(), nullable=True),
    ],
    metadata=_meta("SweepQuerySummary"),
)

# Terminal: the claims, with what each claimant is.
SWEEP_POINT_CLAIM_TABLE: pa.Schema = pa.schema(
    [
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("level", pa.int8(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        pa.field("point_index", pa.int32(), nullable=False),
        pa.field("mz_observed", pa.float64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
        pa.field("n_queries", pa.int32(), nullable=False),
        pa.field("n_pairs", pa.int32(), nullable=False),
        pa.field("target_id", pa.int64(), nullable=False),
        pa.field("query", pa.int32(), nullable=False),
        pa.field("modified_sequence", pa.string(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=False),
        pa.field("isotope", pa.int8(), nullable=True),
        pa.field("ion_type", pa.int8(), nullable=True),
        pa.field("position", pa.int32(), nullable=True),
        pa.field("fragment_charge", pa.int32(), nullable=True),
        pa.field("loss_id", pa.string(), nullable=True),
        pa.field("mz_theoretical", pa.float64(), nullable=False),
        pa.field("mz_error_ppm", pa.float64(), nullable=False),
    ],
    metadata=_meta("SweepPointClaim"),
)


# The cell view a reducer reads (`QueryBatch.cells`): one row per match of a
# cell, and one per eligible cell with none (`matched` false: intensity 0,
# m/z and errors NaN). Errors are signed observed − theoretical.
SWEEP_CELL_TABLE: pa.Schema = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        pa.field("level", pa.int8(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        pa.field("tic", pa.float64(), nullable=True),
        pa.field("iit", pa.float64(), nullable=True),
        pa.field("channel", pa.int32(), nullable=False),
        pa.field("precursor_charge", pa.int8(), nullable=False),
        pa.field("isotope", pa.int8(), nullable=True),
        pa.field("ion_type", pa.int8(), nullable=True),
        pa.field("position", pa.int32(), nullable=True),
        pa.field("fragment_charge", pa.int32(), nullable=True),
        pa.field("loss_id", pa.string(), nullable=True),
        pa.field("abundance", pa.float32(), nullable=True),
        pa.field("evidence_key", pa.int32(), nullable=False),
        pa.field("mz_theoretical", pa.float64(), nullable=False),
        pa.field("matched", pa.bool_(), nullable=False),
        pa.field("point_index", pa.int32(), nullable=True),
        pa.field("n_points", pa.int32(), nullable=False),
        pa.field("mz_observed", pa.float64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
        pa.field("mz_error_da", pa.float64(), nullable=False),
        pa.field("mz_error_ppm", pa.float64(), nullable=False),
    ],
    metadata=_meta("SweepCell"),
)

register_schema("SweepQuery", SWEEP_QUERY_TABLE)
register_schema("SweepCell", SWEEP_CELL_TABLE)
register_schema("SweepChannel", SWEEP_CHANNEL_TABLE)
register_schema("SweepScan", SWEEP_SCAN_TABLE)
register_schema("SweepMatch", SWEEP_MATCH_TABLE)
register_schema("SweepEvidence", SWEEP_EVIDENCE_TABLE)
register_schema("SweepShadow", SWEEP_SHADOW_TABLE)
register_schema("SweepClaim", SWEEP_CLAIM_TABLE)
register_schema("SweepQuerySummary", SWEEP_QUERY_SUMMARY_TABLE)
register_schema("SweepPointClaim", SWEEP_POINT_CLAIM_TABLE)

__all__ = [
    "SWEEP_SCHEMA_VERSION",
    "SWEEP_CELL_TABLE",
    "SWEEP_SHADOW_TABLE",
    "SWEEP_QUERY_TABLE",
    "SWEEP_CHANNEL_TABLE",
    "SWEEP_SCAN_TABLE",
    "SWEEP_MATCH_TABLE",
    "SWEEP_EVIDENCE_TABLE",
    "SWEEP_CLAIM_TABLE",
    "SWEEP_QUERY_SUMMARY_TABLE",
    "SWEEP_POINT_CLAIM_TABLE",
]
