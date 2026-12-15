"""``annotation.schemas``: C7's states and the long-form result tables,
pinned (PR2 P0; review of 2026-12-07, P5)."""

from __future__ import annotations

from datetime import datetime, timezone

import pyarrow as pa
import pytest

from constellation.annotation import schemas as S
from constellation.core.io.schemas import get_schema


def test_the_cache_holds_four_states_and_the_export_adds_not_in_scope():
    assert S.CACHE_STATES == ("hit", "no_hit", "refused", "failed")
    assert S.EXPORT_STATES == (*S.CACHE_STATES, "not_in_scope")
    assert S.TERMINAL_STATES == {"hit", "no_hit", "refused"}
    assert S.FAILED not in S.TERMINAL_STATES
    assert S.REASONED_STATES == {"refused", "failed", "not_in_scope"}
    assert S.STATE_SUFFIX == "__state"


def test_every_table_is_keyed_by_protein_and_feature_set():
    for schema in (S.ANNOTATION_STATUS_TABLE, *S.RESULT_SCHEMAS.values()):
        assert schema.names[:3] == ["content_id", "seq_digest", "feature_set"]
        assert schema.field("content_id").type == pa.int64()
        assert schema.field("seq_digest").type == pa.binary(16)
        assert not any(schema.field(n).nullable for n in schema.names[:3])


def test_the_schemas_are_registered_under_their_names():
    assert get_schema("AnnotationStatusTable") is S.ANNOTATION_STATUS_TABLE
    assert get_schema("AnnotationScalarTable") is S.ANNOTATION_SCALAR_TABLE
    assert get_schema("AnnotationRegionTable") is S.ANNOTATION_REGION_TABLE
    assert get_schema("AnnotationHitTable") is S.ANNOTATION_HIT_TABLE


def test_the_result_tables_are_pinned():
    assert S.ANNOTATION_SCALAR_TABLE.names[3:] == ["feature", "value", "text"]
    assert S.ANNOTATION_REGION_TABLE.names[3:] == [
        "feature",
        "start",
        "end",
        "score",
        "label",
    ]
    assert S.ANNOTATION_HIT_TABLE.names[3:] == [
        "database",
        "target",
        "rank",
        "identity",
        "aln_length",
        "q_start",
        "q_end",
        "q_len",
        "t_start",
        "t_end",
        "t_len",
        "q_cov",
        "t_cov",
        "evalue",
        "bits",
        "description",
    ]
    assert S.ANNOTATION_STATUS_TABLE.names[3:] == [
        "state",
        "reason",
        "batch",
        "completed_at",
    ]


def _status(rows):
    now = datetime(2026, 12, 8, tzinfo=timezone.utc)
    cols = {n: [] for n in S.ANNOTATION_STATUS_TABLE.names}
    for cid, fs, state, reason in rows:
        cols["content_id"].append(cid)
        cols["seq_digest"].append(cid.to_bytes(16, "little"))
        cols["feature_set"].append(fs)
        cols["state"].append(state)
        cols["reason"].append(reason)
        cols["batch"].append("b0")
        cols["completed_at"].append(now)
    return pa.table(cols, schema=S.ANNOTATION_STATUS_TABLE)


def test_a_sound_status_table_passes():
    S.check_status(
        _status(
            [
                (1, "homology", "hit", None),
                (2, "homology", "no_hit", None),
                (3, "homology", "refused", "longer than the tool's maximum"),
                (4, "homology", "failed", "mmseqs exited 1"),
                (1, "disorder", "hit", None),
            ]
        )
    )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([(1, "homology", "maybe", None)], "unknown state"),
        ([(1, "homology", "not_in_scope", "--min-reads 2")], "unknown state"),
        ([(1, "homology", "refused", None)], "needs a reason"),
        ([(1, "homology", "failed", None)], "needs a reason"),
        (
            [(1, "homology", "hit", None), (1, "homology", "failed", "x")],
            "more than one",
        ),
    ],
)
def test_a_status_table_that_breaks_c7_is_refused(rows, message):
    with pytest.raises(S.StateError, match=message):
        S.check_status(_status(rows))


def test_not_in_scope_is_an_export_state_with_a_reason():
    S.check_status(_status([(1, "homology", "not_in_scope", "1 read")]), export=True)
    with pytest.raises(S.StateError, match="needs a reason"):
        S.check_status(_status([(1, "homology", "not_in_scope", None)]), export=True)
