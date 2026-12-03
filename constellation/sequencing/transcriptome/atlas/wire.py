"""The support view's wire: the tables a support view of one cluster or
template is sent as, whoever made them.

Two producers fill them — the EM's verified replay (``em.support``) and the
atlas's stored fresh alignments (``transcriptome.atlas``) — and the
frontend's ``support_data.ts`` decodes them. Kept here, outside the EM, so
the atlas's reader and the viz server can name them without importing the
pipeline (docs/plans/transcriptome-atlas.md, PR1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pyarrow as pa

SPACES = ("consensus", "frame")

READS_SCHEMA = pa.schema(
    [
        pa.field("idx", pa.int32(), nullable=False),
        pa.field("read_row", pa.int32(), nullable=False),
        pa.field("read_id", pa.string(), nullable=True),
        pa.field("sample_id", pa.int64(), nullable=True),
        pa.field("node", pa.int32(), nullable=False),
        # The node of the final merge's group this read came from, when the
        # merge absorbed that node into the cluster; null for the survivor's
        # own reads and for any template replay.
        pa.field("absorbed_from", pa.int64(), nullable=True),
        # Voted in the PWM. An unsampled read (beyond max_members_per_template)
        # has no alignment here and a null span.
        pa.field("sampled", pa.bool_(), nullable=False),
        pa.field("folded", pa.bool_(), nullable=True),
        pa.field("margin", pa.float32(), nullable=True),
        # Covered columns [lo, hi) in the chosen space.
        pa.field("span_lo", pa.int32(), nullable=True),
        pa.field("span_hi", pa.int32(), nullable=True),
        pa.field("n_departures", pa.int32(), nullable=False),
        pa.field("clip_5p", pa.int32(), nullable=True),
        pa.field("clip_3p", pa.int32(), nullable=True),
        pa.field("dorado_quality", pa.float32(), nullable=True),
        # The E-step's account of the read (null for a rebuilt cluster, whose
        # reads were re-aligned to the survivor, not assigned to it).
        pa.field("identity", pa.float32(), nullable=True),
        pa.field("logl_delta", pa.float32(), nullable=True),
        pa.field("runner_up_template_id", pa.int64(), nullable=True),
        pa.field("runner_up_logl_gap", pa.float32(), nullable=True),
    ]
)

DEPARTURES_SCHEMA = pa.schema(
    [
        pa.field("read_idx", pa.int32(), nullable=False),
        pa.field("col", pa.int32(), nullable=False),
        # 0-3 = ACGT, 4 = gap (the read lacks a base the reference carries),
        # 5 = N (the read covers the column with an ambiguous base: no
        # evidence, which is not agreement with the reference).
        pa.field("allele", pa.int8(), nullable=False),
    ]
)

INSERTIONS_SCHEMA = pa.schema(
    [
        pa.field("read_idx", pa.int32(), nullable=False),
        # The read's bases sit immediately before this column (the space's
        # column count: after the last).
        pa.field("before_col", pa.int32(), nullable=False),
        pa.field("length", pa.int32(), nullable=False),
        # True: the bases have PWM columns (voted; the reference just does not
        # carry them). False: the plan reserved no column for them — an
        # unsupported insertion, one longer than its block, or one at the
        # read's own first or last operation — so they never voted.
        pa.field("placed", pa.bool_(), nullable=False),
    ]
)

COLUMNS_SCHEMA = pa.schema(
    [
        pa.field("col", pa.int32(), nullable=False),
        pa.field("frame_col", pa.int32(), nullable=False),
        # -1 on an insertion / extension column of the plan.
        pa.field("template_col", pa.int32(), nullable=False),
        # The reference consensus's base: 0-3 ACGT, 4 gap, 5 unresolved N.
        pa.field("ref_base", pa.int8(), nullable=False),
        pa.field("depth", pa.float64(), nullable=False),
        pa.field("base_cov", pa.float64(), nullable=False),
        pa.field("major", pa.int8(), nullable=False),
        pa.field("minor_frac", pa.float64(), nullable=False),
        # The template's column statistics (pooled), where the kernel ran.
        pa.field("eps", pa.float64(), nullable=True),
        pa.field("hp_run", pa.int32(), nullable=True),
        pa.field("candidate", pa.bool_(), nullable=False),
        pa.field("route", pa.int8(), nullable=True),
        pa.field("signature", pa.int32(), nullable=True),
    ]
)

ARCS_SCHEMA = pa.schema(
    [
        pa.field("u_col", pa.int32(), nullable=False),
        pa.field("v_col", pa.int32(), nullable=False),
        pa.field("self_edge", pa.bool_(), nullable=False),
        pa.field("n11", pa.float64(), nullable=True),
        pa.field("n", pa.float64(), nullable=True),
        pa.field("phi", pa.float64(), nullable=True),
        pa.field("log_odds", pa.float64(), nullable=True),
        pa.field("p_value", pa.float64(), nullable=False),
    ]
)


@dataclass
class SupportTables:
    """The support view's data for one template or cluster."""

    space: str
    #: ``"pooled"`` or the haplotype id whose consensus is the reference.
    reference: str
    #: The reference consensus in the chosen space (frame space: ``-`` where
    #: the reference carries a gap, ``N`` where it is unresolved).
    consensus: str
    n_columns: int
    reads: pa.Table
    departures: pa.Table
    insertions: pa.Table
    columns: pa.Table
    arcs: pa.Table
    #: The replay's own verdict — for a cluster, the cluster's (its consensus
    #: checked against the cluster's), not only its node's.
    verified: bool
    warnings: list[str] = field(default_factory=list)
    mismatch: list[str] = field(default_factory=list)


DIFFERENCES_SCHEMA = pa.schema(
    [
        pa.field("frame_col", pa.int32(), nullable=False),
        pa.field("haplotype_id", pa.int32(), nullable=False),
        # 0-3 ACGT, 4 gap, 5 N: the node's consensus at the column.
        pa.field("allele", pa.int8(), nullable=False),
    ]
)


__all__ = [
    "ARCS_SCHEMA",
    "COLUMNS_SCHEMA",
    "DEPARTURES_SCHEMA",
    "DIFFERENCES_SCHEMA",
    "INSERTIONS_SCHEMA",
    "READS_SCHEMA",
    "SPACES",
    "SupportTables",
]
