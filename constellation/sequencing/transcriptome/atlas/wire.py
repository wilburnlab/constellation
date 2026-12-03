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

#: The wire's version (docs/plans/transcriptome-atlas.md, C2), sent in each
#: summary as ``wire``. 2: explicit placement, roles, both identities, the
#: read's own bytes.
WIRE_VERSION = 2

#: ``reads.placement`` bits: how this read sits on the consensus shown.
PLACED = 1  # aligned to it (a span, departures, insertions)
BELOW_FLOOR = 2  # aligned, under its identity floor
UNDER_PLACED = 4  # aligned over less than half of the shorter of the two
EXTENT_REFUSED = 8  # aligned, an end beyond the end tolerance
EXTENT_UNJUDGED = 16  # the run had no end tolerance: extent not judged

#: ``reads.role``: how a read came to be a member of the cluster.
ROLE_OWN = 0  # a read of the cluster's own node
ROLE_ABSORBED = 1  # a read of a node the final merge absorbed
ROLE_FOLDED = 2  # a read of a cluster the closing fold folded in

#: ``insertions.kind``.
INSERT_INTERIOR = 0
INSERT_CLIP_5P = 1
INSERT_CLIP_3P = 2
INSERT_UNPLACED = 3  # the whole read: it has no alignment to the consensus

READS_SCHEMA = pa.schema(
    [
        pa.field("idx", pa.int32(), nullable=False),
        pa.field("read_row", pa.int32(), nullable=False),
        pa.field("read_id", pa.string(), nullable=True),
        # With read_id, the transcript window (C1); null in corpora written
        # before the column.
        pa.field("window_start", pa.int32(), nullable=True),
        pa.field("sample_id", pa.int64(), nullable=True),
        pa.field("node", pa.int32(), nullable=False),
        # ROLE_*: own, absorbed by the final merge, folded by the closing fold.
        pa.field("role", pa.int8(), nullable=False),
        # The round node the read sat in (template_id_for(r + 1, node row));
        # null where the producer does not know it.
        pa.field("source_node", pa.int64(), nullable=True),
        # Placement bits, against the consensus shown. Under replay a read is
        # PLACED when it voted in the PWM (it has a projection) and carries
        # no failure bit: the M-step judged nothing per read.
        pa.field("placement", pa.uint8(), nullable=False),
        # The identity floor the read was judged against (store); null under
        # replay.
        pa.field("floor", pa.float32(), nullable=True),
        # Covered columns [lo, hi) in the chosen space.
        pa.field("span_lo", pa.int32(), nullable=True),
        pa.field("span_hi", pa.int32(), nullable=True),
        pa.field("n_departures", pa.int32(), nullable=False),
        pa.field("clip_5p", pa.int32(), nullable=True),
        pa.field("clip_3p", pa.int32(), nullable=True),
        pa.field("dorado_quality", pa.float32(), nullable=True),
        # Identity to the consensus SHOWN: matches over aligned length, the
        # aligned length counting every column of the span and every inserted
        # base inside it (an =XID CIGAR's = over its total). Null unplaced.
        pa.field("aln_identity", pa.float32(), nullable=True),
        # The E-step's account of the read, against the round's TEMPLATE —
        # not the consensus shown, which the M-step built afterwards (null
        # where the read was not assigned by an E-step, e.g. re-aligned to a
        # rebuilt survivor).
        pa.field("estep_identity", pa.float32(), nullable=True),
        pa.field("logl_delta", pa.float32(), nullable=True),
        pa.field("runner_up_template_id", pa.int64(), nullable=True),
        pa.field("runner_up_identity", pa.float32(), nullable=True),
        pa.field("runner_up_logl_gap", pa.float32(), nullable=True),
        # The M-step's record, historical: voted in its PWM (null where the
        # M-step's record does not say), folded into a homopolymer-equivalent
        # sibling, and its pattern-assignment margin.
        pa.field("mstep_sampled", pa.bool_(), nullable=True),
        pa.field("mstep_folded", pa.bool_(), nullable=True),
        pa.field("mstep_margin", pa.float32(), nullable=True),
    ]
)

DEPARTURES_SCHEMA = pa.schema(
    [
        pa.field("read_idx", pa.int32(), nullable=False),
        pa.field("col", pa.int32(), nullable=False),
        # 0-3 = ACGT, 4 = gap (the read lacks a base the reference carries),
        # 5 = N (the read covers the column with an ambiguous base: no
        # evidence, which is not agreement with the reference), 6 = another
        # byte (an IUPAC code, lower case), kept in `base`.
        pa.field("allele", pa.int8(), nullable=False),
        # The read's own byte at the column (ASCII; '-' for a gap).
        pa.field("base", pa.uint8(), nullable=False),
    ]
)

INSERTIONS_SCHEMA = pa.schema(
    [
        pa.field("read_idx", pa.int32(), nullable=False),
        # The read's bases sit immediately before this column (the space's
        # column count: after the last). For a clip, the span's edge.
        pa.field("before_col", pa.int32(), nullable=False),
        pa.field("length", pa.int32(), nullable=False),
        # True: the bases have PWM columns (voted; the reference just does not
        # carry them). False: the plan reserved no column for them — an
        # unsupported insertion, one longer than its block, or one at the
        # read's own first or last operation — so they never voted. Always
        # False for the store, whose alignments have no PWM.
        pa.field("placed", pa.bool_(), nullable=False),
        # INSERT_*: interior, a clip at either end, or the whole of an
        # unplaced read.
        pa.field("kind", pa.int8(), nullable=False),
        # The read's own bytes; null where the producer does not keep them
        # (replay's projection holds codes, not bytes).
        pa.field("bases", pa.large_binary(), nullable=True),
    ]
)

#: The alleles of departures, by the read's byte.
ALLELE_OF_BYTE = {
    ord("A"): 0,
    ord("C"): 1,
    ord("G"): 2,
    ord("T"): 3,
    ord("-"): 4,
    ord("N"): 5,
}
ALLELE_OTHER = 6


def allele_of_byte(byte: int) -> int:
    """The wire's allele code of a read byte (6 for anything but ACGT-N)."""
    return ALLELE_OF_BYTE.get(int(byte), ALLELE_OTHER)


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
    "ALLELE_OF_BYTE",
    "ALLELE_OTHER",
    "ARCS_SCHEMA",
    "BELOW_FLOOR",
    "EXTENT_REFUSED",
    "EXTENT_UNJUDGED",
    "INSERT_CLIP_3P",
    "INSERT_CLIP_5P",
    "INSERT_INTERIOR",
    "INSERT_UNPLACED",
    "PLACED",
    "ROLE_ABSORBED",
    "ROLE_FOLDED",
    "ROLE_OWN",
    "UNDER_PLACED",
    "WIRE_VERSION",
    "allele_of_byte",
    "COLUMNS_SCHEMA",
    "DEPARTURES_SCHEMA",
    "DIFFERENCES_SCHEMA",
    "INSERTIONS_SCHEMA",
    "READS_SCHEMA",
    "SPACES",
    "SupportTables",
]
