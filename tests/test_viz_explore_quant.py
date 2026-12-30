"""The quantity definitions on their worked fixture (docs/plans/explore-v2.md
§3.8): the expected values below, nulls included, are the contract."""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa
import pytest

from constellation.viz.modalities.transcriptome.explore import quant as Q

BIG = 2**24 + 1
# Samples: 0 WT, 1 WT, 2 KO, 3 genotype null, 4 KO with no reads at all.
META = pa.table(
    {
        "sample_id": pa.array([0, 1, 2, 3, 4], pa.int64()),
        "genotype": ["WT", "WT", "KO", None, "KO"],
    }
)


@pytest.fixture
def m() -> Q.QuantMatrix:
    rows = [  # cluster, sample, count; -1 is unassigned
        (2, -1, 3),
        (0, 2, 60),
        (1, 3, 4),
        (0, 0, 10),
        (0, -1, 5),
        (1, 2, BIG),
        (0, 1, 30),
    ]
    fq = pa.table(
        {
            "feature_id": pa.array([r[0] for r in rows], pa.int64()),
            "sample_id": pa.array([r[1] for r in rows], pa.int64()),
            "count": pa.array([float(r[2]) for r in rows], pa.float64()),
        }
    )
    return Q.build_matrix(np.array([0, 1, 2]), fq, [0, 1, 2, 3, 4])


def _close(got: pa.Array, want: list) -> None:
    assert len(got) == len(want)
    for g, w in zip(got.to_pylist(), want):
        if w is None:
            assert g is None
        else:
            assert g is not None and math.isclose(g, w, rel_tol=1e-12), (got, want)


def test_counts_are_exact_and_absent_rows_are_zero(m) -> None:
    assert m.assigned.tolist() == [10, 30, 60 + BIG, 4, 0]
    assert Q.sample_count(m, 4).to_pylist() == [0, 0, 0]
    assert Q.sample_count(m, 2).to_pylist() == [60, BIG, 0]
    assert Q.sample_count(m, 2).type == pa.int64()
    assert Q.unassigned_count(m).to_pylist() == [5, 0, 3]


def test_cpm_has_no_value_without_a_denominator(m) -> None:
    _close(Q.sample_cpm(m, 0), [1e6, 0.0, 0.0])
    _close(Q.sample_cpm(m, 4), [None, None, None])
    _close(Q.sample_cpm(m, 2), [60e6 / (60 + BIG), BIG * 1e6 / (60 + BIG), 0.0])


def test_levels(m) -> None:
    wt = Q.level_members(META, "genotype", "WT")
    ko = Q.level_members(META, "genotype", "KO")
    have = Q.with_value(META, "genotype")
    assert (wt, ko, have) == ([0, 1], [2, 4], [0, 1, 2, 4])
    assert Q.level_count(m, wt).to_pylist() == [40, 0, 0]
    assert Q.level_count(m, ko).to_pylist() == [60, BIG, 0]
    # The mean over the level's samples with reads: sample 4 has none.
    _close(Q.level_mean_cpm(m, wt), [1e6, 0.0, 0.0])
    _close(Q.level_mean_cpm(m, ko), [60e6 / (60 + BIG), BIG * 1e6 / (60 + BIG), 0.0])
    # Of the cluster's reads in samples with a genotype; none: null.
    _close(Q.level_fraction(m, wt, have), [0.4, 0.0, None])
    _close(Q.level_fraction(m, ko, have), [0.6, 1.0, None])
    # Reads in samples with no genotype, of all the cluster's assigned reads.
    _close(Q.missing_fraction(m, Q.without_value(META, "genotype")), [0.0, 4 / (BIG + 4), None])
    # A level of samples none of which has reads: every mean null.
    _close(Q.level_mean_cpm(m, [4]), [None, None, None])


def test_levels_of_each_type() -> None:
    t = pa.table(
        {
            "sample_id": pa.array([0, 1, 2], pa.int64()),
            "g": ["b", "a", None],
            "s": ["y", "x", "y"],
            "flag": [True, None, False],
            "age": [1, 2, 3],
        }
    )
    got = Q.metadata_levels(
        {"g": "category", "s": "string", "flag": "bool", "age": "int"}, {"g": ["b", "a"]}, t
    )
    assert got == {"g": ["b", "a"], "s": ["x", "y"], "flag": [False, True]}


def test_a_table_of_other_clusters_or_fractions_is_refused() -> None:
    fq = pa.table({"feature_id": [7], "sample_id": [0], "count": [1.0]})
    with pytest.raises(Q.QuantError, match="does not hold"):
        Q.build_matrix(np.array([0, 1]), fq)
    fq = pa.table({"feature_id": [0], "sample_id": [0], "count": [1.5]})
    with pytest.raises(Q.QuantError, match="whole number"):
        Q.build_matrix(np.array([0, 1]), fq)
