"""The annotation cache's tables: what was found for a protein, and the state
of each (protein, feature set).

Every row is keyed by ``(content_id, seq_digest)`` (``annotation.keys``), so
the cache is shared by every run and knows nothing of an atlas or a cluster.

**States (contract C7, revised 2026-12-07).** The cache holds exactly one
state per (protein, feature set) under an annotator's identity:

======== ============================================== ==================
state    meaning                                         suppresses a rerun
======== ============================================== ==================
hit      a result was found                              yes
no_hit   computed, and nothing found                     yes
refused  permanently refused, with a reason              yes
failed   retryable, with a reason                        no
======== ============================================== ==================

``not_in_scope`` is not a cache state: it belongs to one atlas (its
``--min-reads``), and is added when the cache is projected onto that atlas's
clusters (``sequencing.transcriptome.annotate.export``). A result row exists
only for a ``hit``.

**Results are long-form**, one table per shape:

- scalars: one value per protein and feature (``value`` float64, or ``text``);
- regions: intervals on the canonical protein, 0-based and half-open;
- hits: database matches, ranked from 0 (the best).

Coordinates are residues of the canonical protein; fractions (identity,
coverage) are in [0, 1].
"""

from __future__ import annotations

import pyarrow as pa

from constellation.core.io.schemas import register_schema

HIT = "hit"
NO_HIT = "no_hit"
REFUSED = "refused"
FAILED = "failed"
NOT_IN_SCOPE = "not_in_scope"

#: The states the shared cache holds, in the order a reader prefers them.
CACHE_STATES = (HIT, NO_HIT, REFUSED, FAILED)
#: A state that suppresses a rerun.
TERMINAL_STATES = frozenset({HIT, NO_HIT, REFUSED})
#: The states an export onto one atlas writes: the cache's and ``not_in_scope``.
EXPORT_STATES = (*CACHE_STATES, NOT_IN_SCOPE)
#: A state that needs a reason.
REASONED_STATES = frozenset({REFUSED, FAILED, NOT_IN_SCOPE})
#: The column of a feature table beside each feature set's values.
STATE_SUFFIX = "__state"

_KEY = [
    pa.field("content_id", pa.int64(), nullable=False),
    pa.field("seq_digest", pa.binary(16), nullable=False),
    pa.field("feature_set", pa.string(), nullable=False),
]

ANNOTATION_STATUS_TABLE = pa.schema(
    [
        *_KEY,
        pa.field("state", pa.string(), nullable=False),
        # Why: required for refused and failed, null otherwise.
        pa.field("reason", pa.string(), nullable=True),
        # The batch that committed it (a directory name under the identity).
        pa.field("batch", pa.string(), nullable=False),
        pa.field("completed_at", pa.timestamp("s", tz="UTC"), nullable=False),
    ]
)

ANNOTATION_SCALAR_TABLE = pa.schema(
    [
        *_KEY,
        pa.field("feature", pa.string(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        pa.field("text", pa.string(), nullable=True),
    ]
)

ANNOTATION_REGION_TABLE = pa.schema(
    [
        *_KEY,
        pa.field("feature", pa.string(), nullable=False),
        pa.field("start", pa.int32(), nullable=False),
        pa.field("end", pa.int32(), nullable=False),
        pa.field("score", pa.float64(), nullable=True),
        pa.field("label", pa.string(), nullable=True),
    ]
)

ANNOTATION_HIT_TABLE = pa.schema(
    [
        *_KEY,
        # ``<db>@<release>``, as the databases cache names it.
        pa.field("database", pa.string(), nullable=False),
        pa.field("target", pa.string(), nullable=False),
        pa.field("rank", pa.int16(), nullable=False),
        pa.field("identity", pa.float32(), nullable=False),
        pa.field("aln_length", pa.int32(), nullable=False),
        pa.field("q_start", pa.int32(), nullable=False),
        pa.field("q_end", pa.int32(), nullable=False),
        pa.field("q_len", pa.int32(), nullable=False),
        pa.field("t_start", pa.int32(), nullable=False),
        pa.field("t_end", pa.int32(), nullable=False),
        pa.field("t_len", pa.int32(), nullable=False),
        pa.field("q_cov", pa.float32(), nullable=False),
        pa.field("t_cov", pa.float32(), nullable=False),
        pa.field("evalue", pa.float64(), nullable=False),
        pa.field("bits", pa.float32(), nullable=False),
        pa.field("description", pa.string(), nullable=True),
    ]
)

#: The result tables by shape.
RESULT_SCHEMAS = {
    "scalars": ANNOTATION_SCALAR_TABLE,
    "regions": ANNOTATION_REGION_TABLE,
    "hits": ANNOTATION_HIT_TABLE,
}


class StateError(ValueError):
    """A status table that breaks C7: an unknown state, a missing reason, or
    two states for one (protein, feature set)."""


def check_status(table: pa.Table, *, export: bool = False) -> None:
    """Raise :class:`StateError` unless every row of ``table`` (a status
    table) has a known state (the cache's, or with ``export`` the export's),
    a reason where its state needs one, and is the only row of its
    (protein, feature set)."""
    import pyarrow.compute as pc

    allowed = EXPORT_STATES if export else CACHE_STATES
    states = table.column("state")
    unknown = pc.unique(
        pc.filter(states, pc.invert(pc.is_in(states, pa.array(allowed))))
    )
    if len(unknown):
        raise StateError(f"unknown state(s) {unknown.to_pylist()}; allowed {allowed}")
    needs = pc.is_in(states, pa.array(sorted(REASONED_STATES)))
    missing = pc.and_(needs, pc.is_null(table.column("reason")))
    if pc.any(missing).as_py():
        raise StateError(
            f"{pc.sum(missing).as_py()} row(s) in a state that needs a reason have none"
        )
    keys = table.select(["content_id", "seq_digest", "feature_set"])
    if keys.group_by(keys.column_names).aggregate([]).num_rows != table.num_rows:
        raise StateError("a (protein, feature set) has more than one state")


for _name, _schema in (
    ("AnnotationStatusTable", ANNOTATION_STATUS_TABLE),
    ("AnnotationScalarTable", ANNOTATION_SCALAR_TABLE),
    ("AnnotationRegionTable", ANNOTATION_REGION_TABLE),
    ("AnnotationHitTable", ANNOTATION_HIT_TABLE),
):
    register_schema(_name, _schema)

__all__ = [
    "ANNOTATION_HIT_TABLE",
    "ANNOTATION_REGION_TABLE",
    "ANNOTATION_SCALAR_TABLE",
    "ANNOTATION_STATUS_TABLE",
    "CACHE_STATES",
    "EXPORT_STATES",
    "FAILED",
    "HIT",
    "NOT_IN_SCOPE",
    "NO_HIT",
    "REASONED_STATES",
    "REFUSED",
    "RESULT_SCHEMAS",
    "STATE_SUFFIX",
    "StateError",
    "TERMINAL_STATES",
    "check_status",
]
