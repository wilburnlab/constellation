"""The atlas's support store, as files (docs/plans/transcriptome-atlas.md, PR1).

Every member read of every final cluster, aligned afresh to the cluster's
consensus, stored so that one cluster is a few memory-mapped slices:

``support/``
  ``reads.arrow``         one row per member, sorted by ``(cluster_id, read_row)``
  ``read_offsets.arrow``  ``n_reads + 1`` rows: where each read's departures and
                          insertions start (int64)
  ``departures.arrow``    ``col``, ``base`` — the read's own byte where it differs
                          from the consensus (``-`` for a gap)
  ``insertions.arrow``    ``before_col``, ``kind``, ``bases`` — interior insertions,
                          the two clips, and an unplaced read whole
  ``clusters.arrow``      one row per cluster: its reads' range
  ``read_index.arrow``    the reads' rows in ``read_id`` order
  ``stamp.json``          written last: format, counts, sizes

Lossless (C3): with the consensus, every member's transcript window is
rebuilt byte for byte from these (:meth:`SupportStore.reconstruct`).
"""

from __future__ import annotations

import pyarrow as pa

from constellation.core.io.schemas import register_schema

#: The store's format. A reader refuses another.
SUPPORT_FORMAT = 1

READS_FILE = "reads.arrow"
READ_OFFSETS_FILE = "read_offsets.arrow"
DEPARTURES_FILE = "departures.arrow"
INSERTIONS_FILE = "insertions.arrow"
CLUSTERS_FILE = "clusters.arrow"
READ_INDEX_FILE = "read_index.arrow"
STAMP_FILE = "stamp.json"
STORE_FILES = (
    READS_FILE,
    READ_OFFSETS_FILE,
    DEPARTURES_FILE,
    INSERTIONS_FILE,
    CLUSTERS_FILE,
    READ_INDEX_FILE,
)

ATLAS_READ_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        pa.field("read_row", pa.int64(), nullable=False),
        pa.field("read_id", pa.string(), nullable=False),
        # With read_id, the transcript window (C1); null in an old corpus.
        pa.field("window_start", pa.int32(), nullable=True),
        pa.field("sample_id", pa.int64(), nullable=True),
        pa.field("dorado_quality", pa.float32(), nullable=True),
        # The transcript window's length (its bytes are clips + span + inserts).
        pa.field("read_length", pa.int32(), nullable=False),
        # wire.ROLE_*: own node, absorbed by the final merge, folded.
        pa.field("role", pa.int8(), nullable=False),
        # The last round's node the read sat in.
        pa.field("source_node", pa.int64(), nullable=True),
        # wire placement bits against this cluster's consensus.
        pa.field("placement", pa.uint8(), nullable=False),
        # The identity floor the read was judged against.
        pa.field("floor", pa.float32(), nullable=True),
        # The alignment (null when unplaced): read [q_start, q_end) on
        # consensus [span_lo, span_hi), and the aligner's counts.
        pa.field("q_start", pa.int32(), nullable=True),
        pa.field("q_end", pa.int32(), nullable=True),
        pa.field("span_lo", pa.int32(), nullable=True),
        pa.field("span_hi", pa.int32(), nullable=True),
        pa.field("n_match", pa.int32(), nullable=True),
        pa.field("aln_len", pa.int32(), nullable=True),
        pa.field("score", pa.int32(), nullable=True),
        pa.field("aln_identity", pa.float32(), nullable=True),
        # What the run recorded of the read (its last round): the E-step's
        # template and account, its runner-up, and the M-step's record.
        pa.field("estep_template_id", pa.int64(), nullable=True),
        pa.field("estep_identity", pa.float32(), nullable=True),
        pa.field("logl_delta", pa.float32(), nullable=True),
        pa.field("runner_up_template_id", pa.int64(), nullable=True),
        pa.field("runner_up_identity", pa.float32(), nullable=True),
        pa.field("runner_up_logl_gap", pa.float32(), nullable=True),
        pa.field("mstep_sampled", pa.bool_(), nullable=True),
        pa.field("mstep_folded", pa.bool_(), nullable=True),
        pa.field("mstep_margin", pa.float32(), nullable=True),
    ],
    metadata={b"schema_name": b"AtlasReadTable"},
)

ATLAS_READ_OFFSETS = pa.schema(
    [
        pa.field("dep_offset", pa.int64(), nullable=False),
        pa.field("ins_offset", pa.int64(), nullable=False),
    ],
    metadata={b"schema_name": b"AtlasReadOffsets"},
)

ATLAS_DEPARTURE_TABLE = pa.schema(
    [
        # A consensus column (0-based) inside the read's span.
        pa.field("col", pa.int32(), nullable=False),
        # The read's byte there; ord('-') where it lacks the consensus's base.
        pa.field("base", pa.uint8(), nullable=False),
    ],
    metadata={b"schema_name": b"AtlasDepartureTable"},
)

ATLAS_INSERTION_TABLE = pa.schema(
    [
        # Interior: the consensus column the bases precede. Clips: the span's
        # edge they hang off. Unplaced: 0.
        pa.field("before_col", pa.int32(), nullable=False),
        # wire.INSERT_*: interior, 5' clip, 3' clip, unplaced read.
        pa.field("kind", pa.int8(), nullable=False),
        pa.field("bases", pa.large_binary(), nullable=False),
    ],
    metadata={b"schema_name": b"AtlasInsertionTable"},
)

ATLAS_CLUSTER_RANGE_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        # Its reads are reads.arrow rows [read_lo, read_hi).
        pa.field("read_lo", pa.int64(), nullable=False),
        pa.field("read_hi", pa.int64(), nullable=False),
    ],
    metadata={b"schema_name": b"AtlasClusterRangeTable"},
)

ATLAS_READ_INDEX = pa.schema(
    [
        # reads.arrow rows in read_id order (ties by row).
        pa.field("row", pa.int64(), nullable=False),
    ],
    metadata={b"schema_name": b"AtlasReadIndex"},
)

#: ``tables/index.parquet``: one narrow row per cluster, sorted by id — what a
#: list, a filter or a sort reads, never a sequence.
ATLAS_INDEX_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        pa.field("n_reads", pa.int32(), nullable=False),
        pa.field("length", pa.int32(), nullable=False),
        pa.field("protein_length", pa.int32(), nullable=False),
        # The run's ORF call, as recorded (C8).
        pa.field("orf_start", pa.int32(), nullable=True),
        pa.field("orf_end", pa.int32(), nullable=True),
        pa.field("orf_strand", pa.string(), nullable=True),
        pa.field("codon_table", pa.int32(), nullable=True),
        pa.field("n_unique_sequences", pa.int32(), nullable=True),
        pa.field("representative_read_id", pa.string(), nullable=True),
        # The round node the cluster is, and how it was finished.
        pa.field("round", pa.int32(), nullable=True),
        pa.field("parent_template_id", pa.int64(), nullable=True),
        pa.field("haplotype_id", pa.int32(), nullable=True),
        pa.field("node_template_id", pa.int64(), nullable=True),
        pa.field("rebuilt", pa.bool_(), nullable=True),
        pa.field("n_absorbed", pa.int32(), nullable=True),
        pa.field("n_folded", pa.int32(), nullable=True),
        # What the sequences are (C1): xxh64 content ids and xxh3-128 digests.
        pa.field("consensus_content_id", pa.int64(), nullable=True),
        pa.field("protein_content_id", pa.int64(), nullable=True),
        pa.field("consensus_digest", pa.binary(16), nullable=False),
        pa.field("protein_digest", pa.binary(16), nullable=True),
        # Its reads in support/reads.arrow, and what the fresh alignment found.
        pa.field("read_lo", pa.int64(), nullable=False),
        pa.field("read_hi", pa.int64(), nullable=False),
        pa.field("n_placed", pa.int32(), nullable=False),
        pa.field("n_admitted", pa.int32(), nullable=False),
        pa.field("n_below_floor", pa.int32(), nullable=False),
        pa.field("n_under_placed", pa.int32(), nullable=False),
        pa.field("n_extent_refused", pa.int32(), nullable=False),
        pa.field("n_unplaced", pa.int32(), nullable=False),
        pa.field("n_absorbed_reads", pa.int32(), nullable=False),
        pa.field("n_folded_reads", pa.int32(), nullable=False),
        pa.field("median_aln_identity", pa.float32(), nullable=True),
        # The M-step evidence mapped onto the cluster (C6); null until built.
        pa.field("evidence_status", pa.string(), nullable=True),
    ],
    metadata={b"schema_name": b"AtlasIndexTable"},
)

#: What each index column is, for a reader that lists them (Explore's column
#: catalogue, docs/plans/explore-v2.md §3.3.1): ``kind`` as a feature
#: descriptor's (``id``, ``count``, ``length``, ``fraction``, ``flag``,
#: ``category``, ``label``, ``digest``, ``offset``), ``units`` where one is
#: declared, ``reducer`` as a feature descriptor's.
ATLAS_INDEX_DESCRIPTORS: dict[str, dict] = {
    "cluster_id": {"kind": "id", "description": "the cluster's id (a position: an id names a cluster only within one population)"},
    "n_reads": {"kind": "count", "units": "reads", "reducer": "sum", "description": "member reads"},
    "length": {"kind": "length", "units": "nt", "reducer": "max", "description": "consensus length"},
    "protein_length": {"kind": "length", "units": "aa", "reducer": "max", "description": "length of the protein the run's ORF call gives (0 without a call)"},
    "orf_start": {"kind": "length", "units": "nt", "description": "the ORF call's start on the consensus (0-based)"},
    "orf_end": {"kind": "length", "units": "nt", "description": "the ORF call's end on the consensus (half-open)"},
    "orf_strand": {"kind": "category", "levels": ["+", "-"], "description": "the ORF call's strand"},
    "codon_table": {"kind": "category", "description": "the NCBI codon table the call used"},
    "n_unique_sequences": {"kind": "count", "units": "reads", "reducer": "sum", "description": "distinct read sequences among the members"},
    "representative_read_id": {"kind": "label", "description": "the cluster's representative read"},
    "round": {"kind": "count", "description": "the EM round the cluster's node is of"},
    "parent_template_id": {"kind": "id", "description": "the template the cluster's node came from"},
    "haplotype_id": {"kind": "id", "description": "the node's haplotype within its template"},
    "node_template_id": {"kind": "id", "description": "the node's id as a template of the next round"},
    "rebuilt": {"kind": "flag", "description": "the final merge rebuilt this consensus from pooled reads"},
    "n_absorbed": {"kind": "count", "reducer": "sum", "description": "clusters the final merge absorbed into this one"},
    "n_folded": {"kind": "count", "reducer": "sum", "description": "clusters the closing fold folded into this one"},
    "consensus_content_id": {"kind": "id", "description": "xxh64 content id of the consensus"},
    "protein_content_id": {"kind": "id", "description": "xxh64 content id of the protein"},
    "consensus_digest": {"kind": "digest", "description": "xxh3-128 digest of the consensus"},
    "protein_digest": {"kind": "digest", "description": "xxh3-128 digest of the protein"},
    "read_lo": {"kind": "offset", "description": "the cluster's first row in support/reads.arrow"},
    "read_hi": {"kind": "offset", "description": "past the cluster's last row in support/reads.arrow"},
    "n_placed": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members the fresh alignment placed"},
    "n_admitted": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members that pass the final rules against the consensus"},
    "n_below_floor": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members placed below the identity floor"},
    "n_under_placed": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members placed over too little of themselves or the consensus"},
    "n_extent_refused": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members whose ends do not agree with the consensus's"},
    "n_unplaced": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members the fresh alignment could not place"},
    "n_absorbed_reads": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members from clusters the final merge absorbed"},
    "n_folded_reads": {"kind": "count", "units": "reads", "reducer": "sum", "description": "members from clusters the closing fold folded in"},
    "median_aln_identity": {"kind": "fraction", "description": "median identity of the placed members to the consensus"},
    "evidence_status": {"kind": "category", "description": "whether the M-step evidence was put on the cluster"},
}


#: ``tables/sequences.parquet``: each cluster's consensus and protein, sorted
#: by id in small row groups, so one cluster is one small read.
ATLAS_SEQUENCE_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        pa.field("consensus", pa.string(), nullable=False),
        pa.field("protein", pa.string(), nullable=True),
    ],
    metadata={b"schema_name": b"AtlasSequenceTable"},
)

#: ``tables/nodes.parquet``: every node of the run's last round (r), sorted
#: by ``node_template_id`` (its id as a round r + 1 template, so node order).
#: A round-r template's nodes are its rows by ``parent_template_id``, and each
#: says the final cluster it ended in: so a read's runner-up template (a
#: round-r template) projects onto clusters through here, even where the
#: runner-up's node was absorbed into another template's survivor.
ATLAS_NODE_TABLE = pa.schema(
    [
        pa.field("node_template_id", pa.int64(), nullable=False),
        pa.field("parent_template_id", pa.int64(), nullable=False),
        pa.field("haplotype_id", pa.int32(), nullable=False),
        # Rows of the round's node membership: every read assigned to the
        # node, sampled or not.
        pa.field("n_reads", pa.int32(), nullable=False),
        # The final cluster it ended in; null where no final cluster names it.
        pa.field("cluster_id", pa.int64(), nullable=True),
        # wire.ROLE_*: the cluster's own node, absorbed by the final merge,
        # folded by the closing fold; null with cluster_id.
        pa.field("role", pa.int8(), nullable=True),
    ],
    metadata={b"schema_name": b"AtlasNodeTable"},
)

#: ``evidence/``: the M-step's evidence for each final cluster (C6). It
#: describes the PARENT template's sample in its last round — siblings
#: included, capped at ``n_members_used`` — not the cluster's own reads, and
#: every row says where it came from and how its columns were mapped.
EVIDENCE_COLUMNS_FILE = "columns.arrow"
EVIDENCE_ARCS_FILE = "arcs.arrow"
EVIDENCE_CLUSTERS_FILE = "clusters.arrow"

#: How a record's frame columns were put on the cluster's consensus:
#: ``replay`` — the verified replay's own mapping (exact); ``replay+aligned``
#: — that, composed through an alignment of the node's consensus to the
#: cluster's (a rebuilt survivor); ``aligned`` — the template's sequence
#: aligned to the cluster's consensus (the replay failed or did not verify).
MAPPINGS = ("replay", "replay+aligned", "aligned")
#: Per column: ``mapped``; ``insertion`` (a column of the frame the
#: consensus does not carry); ``outside`` (beyond the node, or deleted in the
#: alignment).
MAP_STATUSES = ("mapped", "insertion", "outside")

ATLAS_EVIDENCE_COLUMN_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        # The cluster consensus's column; null unless status is mapped.
        pa.field("col", pa.int32(), nullable=True),
        pa.field("status", pa.string(), nullable=False),
        pa.field("frame_col", pa.int32(), nullable=False),
        pa.field("template_col", pa.int32(), nullable=False),
        pa.field("candidate", pa.int32(), nullable=False),
        pa.field("route", pa.int8(), nullable=False),
        pa.field("run_len", pa.int32(), nullable=False),
        pa.field("major", pa.int8(), nullable=False),
        pa.field("minor", pa.int8(), nullable=False),
        pa.field("depth", pa.float64(), nullable=False),
        pa.field("base_cov", pa.float64(), nullable=False),
        pa.field("minor_frac", pa.float64(), nullable=False),
        pa.field("uncov_frac", pa.float64(), nullable=False),
        pa.field("hp_run", pa.int32(), nullable=False),
        pa.field("eps", pa.float64(), nullable=False),
        pa.field("effect", pa.float64(), nullable=False),
        pa.field("p_value", pa.float64(), nullable=False),
        pa.field("kept", pa.bool_(), nullable=False),
        pa.field("signature", pa.int32(), nullable=False),
        pa.field("signature_kind", pa.string(), nullable=True),
        pa.field("resolving", pa.bool_(), nullable=True),
        # Provenance from the round's record (null in a round from before
        # it): the weight of read spans starting or ending at the column,
        # what the error model expected there, and whether the column was
        # inside the co-occurrence budget.
        pa.field("boundary_mass", pa.float64(), nullable=True),
        pa.field("boundary_expected", pa.float64(), nullable=True),
        pa.field("budget_kept", pa.bool_(), nullable=True),
    ],
    metadata={b"schema_name": b"AtlasEvidenceColumnTable"},
)

ATLAS_EVIDENCE_ARC_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        pa.field("u_col", pa.int32(), nullable=True),
        pa.field("v_col", pa.int32(), nullable=True),
        pa.field("u_status", pa.string(), nullable=False),
        pa.field("v_status", pa.string(), nullable=False),
        pa.field("u_frame_col", pa.int32(), nullable=False),
        pa.field("v_frame_col", pa.int32(), nullable=False),
        # The template's columns at the two ends (null where the columns
        # table holds no such candidate).
        pa.field("u_template_col", pa.int32(), nullable=True),
        pa.field("v_template_col", pa.int32(), nullable=True),
        pa.field("self_edge", pa.bool_(), nullable=False),
        pa.field("n11", pa.int64(), nullable=False),
        pa.field("n", pa.int64(), nullable=False),
        pa.field("phi", pa.float64(), nullable=True),
        pa.field("log_odds", pa.float64(), nullable=True),
        pa.field("p_value", pa.float64(), nullable=True),
        # The effect floor refused the pair (an edge the M-step did not use).
        pa.field("below_linkage", pa.bool_(), nullable=True),
    ],
    metadata={b"schema_name": b"AtlasEvidenceArcTable"},
)

ATLAS_EVIDENCE_CLUSTER_TABLE = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        # Where the evidence came from: the round and the template refined.
        pa.field("source_round", pa.int32(), nullable=False),
        pa.field("source_template_id", pa.int64(), nullable=False),
        pa.field("haplotype_id", pa.int32(), nullable=False),
        # The sample it describes: every read the template had, the members
        # its PWM was built from, and their share.
        pa.field("n_assigned", pa.int64(), nullable=False),
        pa.field("n_members_used", pa.int32(), nullable=False),
        pa.field("subsample_fraction", pa.float32(), nullable=False),
        # True: the replay made this cluster's node as the round did (nodes,
        # membership, record and evidence; floats within FLOAT_RTOL, or
        # beyond it and nothing else, when ``detail`` starts
        # ``float_drift``), and the mapping is the node's own: ``replay``,
        # or ``replay+aligned`` onto a consensus rebuilt from it. False: it
        # did not (``detail`` says how) and the template is aligned to the
        # consensus (``aligned``). The values are always the round's.
        pa.field("replay_verified", pa.bool_(), nullable=False),
        pa.field("mapping", pa.string(), nullable=False),
        pa.field("detail", pa.string(), nullable=True),
        # Its rows in columns.arrow and arcs.arrow.
        pa.field("col_lo", pa.int64(), nullable=False),
        pa.field("col_hi", pa.int64(), nullable=False),
        pa.field("arc_lo", pa.int64(), nullable=False),
        pa.field("arc_hi", pa.int64(), nullable=False),
    ],
    metadata={b"schema_name": b"AtlasEvidenceClusterTable"},
)

for _name, _schema in (
    ("AtlasEvidenceColumnTable", ATLAS_EVIDENCE_COLUMN_TABLE),
    ("AtlasEvidenceArcTable", ATLAS_EVIDENCE_ARC_TABLE),
    ("AtlasEvidenceClusterTable", ATLAS_EVIDENCE_CLUSTER_TABLE),
    ("AtlasIndexTable", ATLAS_INDEX_TABLE),
    ("AtlasSequenceTable", ATLAS_SEQUENCE_TABLE),
    ("AtlasNodeTable", ATLAS_NODE_TABLE),
    ("AtlasReadTable", ATLAS_READ_TABLE),
    ("AtlasReadOffsets", ATLAS_READ_OFFSETS),
    ("AtlasDepartureTable", ATLAS_DEPARTURE_TABLE),
    ("AtlasInsertionTable", ATLAS_INSERTION_TABLE),
    ("AtlasClusterRangeTable", ATLAS_CLUSTER_RANGE_TABLE),
    ("AtlasReadIndex", ATLAS_READ_INDEX),
):
    register_schema(_name, _schema)

__all__ = [
    "ATLAS_CLUSTER_RANGE_TABLE",
    "ATLAS_EVIDENCE_ARC_TABLE",
    "ATLAS_EVIDENCE_CLUSTER_TABLE",
    "ATLAS_EVIDENCE_COLUMN_TABLE",
    "EVIDENCE_ARCS_FILE",
    "EVIDENCE_CLUSTERS_FILE",
    "EVIDENCE_COLUMNS_FILE",
    "MAPPINGS",
    "MAP_STATUSES",
    "ATLAS_DEPARTURE_TABLE",
    "ATLAS_INDEX_TABLE",
    "ATLAS_NODE_TABLE",
    "ATLAS_SEQUENCE_TABLE",
    "ATLAS_INSERTION_TABLE",
    "ATLAS_READ_INDEX",
    "ATLAS_READ_OFFSETS",
    "ATLAS_READ_TABLE",
    "CLUSTERS_FILE",
    "DEPARTURES_FILE",
    "INSERTIONS_FILE",
    "READS_FILE",
    "READ_INDEX_FILE",
    "READ_OFFSETS_FILE",
    "STAMP_FILE",
    "STORE_FILES",
    "SUPPORT_FORMAT",
]
