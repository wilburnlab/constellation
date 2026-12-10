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
- hits: database matches, ranked from 0 (the best);
- domains: profile matches, one row per domain location (Pfam through
  pyhmmer): the envelope, the alignment, the model's span and both
  E-values, every field a property of the protein alone (each feature
  set's descriptor says which E-value is which);
- terms: identifiers a tool assigns a protein (GO, EC, KEGG, an eggNOG
  orthologous group, a Pfam clan), one row per term, with the producer's
  field it came from.

Coordinates are residues of the canonical protein (a domain's ``hmm_*``,
positions of its model), 0-based and half-open, converted from each
producer's 1-based inclusive; fractions (identity, coverage) are in [0, 1].

**The column a feature set declares its features in** is ``feature`` for
scalars and regions, ``database`` for hits and domains, and ``namespace``
for terms (:data:`FEATURE_COLUMNS`).

A store written before a shape existed has no file of it, and reads as no
rows of it.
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

ANNOTATION_DOMAIN_TABLE = pa.schema(
    [
        *_KEY,
        # The profile database (``pfam``), as the feature set declares it.
        pa.field("database", pa.string(), nullable=False),
        # The model, as the database writes it (``PF00036.39``, ``EF-hand_1``).
        pa.field("accession", pa.string(), nullable=False),
        pa.field("name", pa.string(), nullable=False),
        pa.field("description", pa.string(), nullable=True),
        # Order along the protein, from 0: by envelope start, then accession.
        pa.field("rank", pa.int16(), nullable=False),
        # The envelope: where the domain is.
        pa.field("env_start", pa.int32(), nullable=False),
        pa.field("env_end", pa.int32(), nullable=False),
        # The aligned stretch inside it, and the model's positions it covers.
        pa.field("ali_start", pa.int32(), nullable=True),
        pa.field("ali_end", pa.int32(), nullable=True),
        pa.field("hmm_start", pa.int32(), nullable=True),
        pa.field("hmm_end", pa.int32(), nullable=True),
        pa.field("model_length", pa.int32(), nullable=True),
        # The domain's score and the composition-bias correction taken off it.
        pa.field("bits", pa.float32(), nullable=False),
        pa.field("bias", pa.float32(), nullable=True),
        # Independent and conditional E-values; which the producer gives is
        # in the feature set's descriptor, and a value it cannot give for
        # the protein alone is null.
        pa.field("i_evalue", pa.float64(), nullable=True),
        pa.field("c_evalue", pa.float64(), nullable=True),
        # The whole match of the model to the protein (all its domains).
        pa.field("hit_bits", pa.float32(), nullable=True),
        pa.field("hit_evalue", pa.float64(), nullable=True),
    ]
)

ANNOTATION_TERM_TABLE = pa.schema(
    [
        *_KEY,
        # ``GO``, ``EC``, ``KEGG_ko``, ``eggNOG_OG``, ``COG_category``,
        # ``pfam_clan``, ...: as the feature set declares it.
        pa.field("namespace", pa.string(), nullable=False),
        # The identifier, without a prefix its namespace already says
        # (``K06942``, not ``ko:K06942``).
        pa.field("term", pa.string(), nullable=False),
        # A name for it where the producer gives one (an orthologous
        # group's level, a clan's name).
        pa.field("label", pa.string(), nullable=True),
        # The producer's field it came from (``KEGG_ko``, ``GOs``).
        pa.field("source", pa.string(), nullable=False),
        # Evidence for this term where the producer gives it per term; a
        # filter applied to all of them is in the identity instead.
        pa.field("evidence", pa.string(), nullable=True),
    ]
)

#: The result tables by shape.
RESULT_SCHEMAS = {
    "scalars": ANNOTATION_SCALAR_TABLE,
    "regions": ANNOTATION_REGION_TABLE,
    "hits": ANNOTATION_HIT_TABLE,
    "domains": ANNOTATION_DOMAIN_TABLE,
    "terms": ANNOTATION_TERM_TABLE,
}

#: The column of each shape a feature set's declared features name.
FEATURE_COLUMNS = {
    "scalars": "feature",
    "regions": "feature",
    "hits": "database",
    "domains": "database",
    "terms": "namespace",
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
    ("AnnotationDomainTable", ANNOTATION_DOMAIN_TABLE),
    ("AnnotationTermTable", ANNOTATION_TERM_TABLE),
):
    register_schema(_name, _schema)

__all__ = [
    "ANNOTATION_DOMAIN_TABLE",
    "ANNOTATION_HIT_TABLE",
    "ANNOTATION_REGION_TABLE",
    "ANNOTATION_SCALAR_TABLE",
    "ANNOTATION_STATUS_TABLE",
    "ANNOTATION_TERM_TABLE",
    "CACHE_STATES",
    "EXPORT_STATES",
    "FAILED",
    "FEATURE_COLUMNS",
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
