"""Quantities per cluster and sample (docs/plans/explore-v2.md §3.8).

Descriptive values only. The inputs are ``tables/feature_quant.parquet``
(one row per cluster and sample with a count of at least one; an absent row
is a measured zero; unassigned reads under ``sample_id -1``), the samples
and their metadata. A sample's assigned reads, the denominator of its CPM,
is the sum of its counts.

=========================================  ==================================
case                                       value
=========================================  ==================================
a cluster with no row for a sample         count 0
a sample with no assigned reads            count 0, CPM null
unassigned reads (``sample_id -1``)        not a sample: ``unassigned.count``
a sample whose metadata value is null      in no level of that column; in
                                           its ``missing`` fraction
=========================================  ==================================

Measures: per sample ``count`` (int64) and ``cpm``; per level of a metadata
column ``count``, ``mean_cpm`` (the mean of CPM over the level's samples
with a denominator, zeros included) and ``fraction`` (the level's reads
over the cluster's reads in samples with a value for the column); per
column ``missing_fraction`` (reads in samples with a null value over all the
cluster's assigned reads). No ratio, fold change or test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


class QuantError(ValueError):
    """A ``feature_quant`` table that does not fit its atlas."""


@dataclass(frozen=True)
class QuantMatrix:
    """Counts as a dense matrix: one row per cluster (index order), one
    column per sample (``sample_ids``, ascending)."""

    sample_ids: np.ndarray
    counts: np.ndarray  # int64 [clusters, samples]
    unassigned: np.ndarray  # int64 [clusters]

    @property
    def assigned(self) -> np.ndarray:
        """Each sample's assigned reads (int64)."""
        return self.counts.sum(axis=0, dtype=np.int64)

    @property
    def nbytes(self) -> int:
        return int(self.counts.nbytes + self.unassigned.nbytes + self.sample_ids.nbytes)

    def sample(self, sample_id: int) -> int:
        j = int(np.searchsorted(self.sample_ids, sample_id))
        if j >= self.sample_ids.size or int(self.sample_ids[j]) != int(sample_id):
            raise QuantError(f"no sample {sample_id}")
        return j


def build_matrix(cluster_ids: np.ndarray, fq: pa.Table, sample_ids=()) -> QuantMatrix:
    """The matrix of ``fq`` (``feature_id``, ``sample_id``, ``count``) over
    ``cluster_ids`` (ascending) and the samples: ``sample_ids`` and any
    other id >= 0 that ``fq`` names."""
    cluster_ids = np.asarray(cluster_ids, np.int64)
    fid = fq.column("feature_id").to_numpy()
    sid = fq.column("sample_id").to_numpy()
    raw = pc.fill_null(fq.column("count"), 0).to_numpy()
    if raw.size and (np.any(raw < 0) or np.any(raw != np.floor(raw))):
        raise QuantError("feature_quant: a count that is not a whole number >= 0")
    count = raw.astype(np.int64)
    samples = np.unique(np.concatenate([np.asarray(list(sample_ids), np.int64), sid[sid >= 0]]))
    rows = np.searchsorted(cluster_ids, fid)
    bad = (rows >= cluster_ids.size) | (cluster_ids[np.minimum(rows, cluster_ids.size - 1)] != fid)
    if cluster_ids.size == 0 and fid.size:
        bad = np.ones(fid.size, bool)
    if np.any(bad):
        raise QuantError(
            f"feature_quant names {int(bad.sum())} row(s) of clusters the index does not "
            f"hold (e.g. {int(fid[bad][0])})"
        )
    counts = np.zeros((cluster_ids.size, samples.size), np.int64)
    unassigned = np.zeros(cluster_ids.size, np.int64)
    neg = sid < 0
    np.add.at(unassigned, rows[neg], count[neg])
    cols = np.searchsorted(samples, sid[~neg])
    np.add.at(counts, (rows[~neg], cols), count[~neg])
    return QuantMatrix(samples, counts, unassigned)


def _nullable(values: np.ndarray, valid: np.ndarray | bool) -> pa.Array:
    if valid is True or (isinstance(valid, np.ndarray) and valid.all()):
        return pa.array(values)
    mask = ~valid if isinstance(valid, np.ndarray) else np.ones(values.size, bool)
    return pa.array(values, mask=mask)


def sample_count(m: QuantMatrix, sample_id: int) -> pa.Array:
    return pa.array(m.counts[:, m.sample(sample_id)], pa.int64())


def _cpm(m: QuantMatrix, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CPM of every cluster in the samples at ``cols`` (matrix columns), and
    which of them have a denominator. Only those columns: the whole matrix
    as floats would be a copy as large as the matrix."""
    assigned = m.counts[:, cols].sum(axis=0, dtype=np.int64)
    has = assigned > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        cpm = m.counts[:, cols] * 1e6 / np.where(has, assigned, 1)
    return cpm, has


def sample_cpm(m: QuantMatrix, sample_id: int) -> pa.Array:
    j = np.array([m.sample(sample_id)], np.int64)
    cpm, has = _cpm(m, j)
    return _nullable(cpm[:, 0], bool(has[0]))


def _cols(m: QuantMatrix, sample_ids) -> np.ndarray:
    return np.array([m.sample(s) for s in sample_ids if s in set(m.sample_ids.tolist())], np.int64)


def level_count(m: QuantMatrix, members) -> pa.Array:
    j = _cols(m, members)
    return pa.array(m.counts[:, j].sum(axis=1, dtype=np.int64), pa.int64())


def level_mean_cpm(m: QuantMatrix, members) -> pa.Array:
    j = _cols(m, members)
    if j.size == 0:
        return pa.nulls(m.counts.shape[0], pa.float64())
    cpm, has = _cpm(m, j)
    if not has.any():
        return pa.nulls(m.counts.shape[0], pa.float64())
    return pa.array(cpm[:, has].mean(axis=1))


def level_fraction(m: QuantMatrix, members, with_value) -> pa.Array:
    num = m.counts[:, _cols(m, members)].sum(axis=1, dtype=np.int64)
    den = m.counts[:, _cols(m, with_value)].sum(axis=1, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / np.where(den > 0, den, 1)
    return _nullable(out, den > 0)


def missing_fraction(m: QuantMatrix, null_samples) -> pa.Array:
    num = m.counts[:, _cols(m, null_samples)].sum(axis=1, dtype=np.int64)
    den = m.counts.sum(axis=1, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / np.where(den > 0, den, 1)
    return _nullable(out, den > 0)


def unassigned_count(m: QuantMatrix) -> pa.Array:
    return pa.array(m.unassigned, pa.int64())


#: A level value written as itself in a column id: letters, digits, ``_``
#: and ``-`` (no ``.``, the ids' separator), at most 48.
_READABLE_LEVEL = re.compile(r"[A-Za-z0-9_\-]{1,48}")


def level_token(value) -> str:
    """A level's part of a column id, from its typed value, never from its
    place among the levels (Codex, 2026-12-17: levels were numbered in the
    order the metadata TSV first gave them, so ``…genotype.0.fraction``
    meant WT in one file and KO in the same samples' rows reordered).

    ``true`` / ``false`` for a bool; ``v-<value>`` for text that can be
    written so; otherwise ``h-<BLAKE2b-64 of its UTF-8>`` (the standard
    library's, as for viz source ids). The prefixes keep the
    three forms apart, and none is a bare number, so a positional id of
    before (``.0.``) names no column now and is refused, never read as
    another level."""
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if _READABLE_LEVEL.fullmatch(text):
        return f"v-{text}"
    import hashlib

    return f"h-{hashlib.blake2b(text.encode('utf-8'), digest_size=8).hexdigest()}"


def metadata_levels(types: dict[str, str], declared: dict[str, list], table: pa.Table) -> dict[str, list]:
    """Each metadata column's levels: a category's declared levels, a bool's
    ``[False, True]``, a string's distinct values (sorted); numbers have
    none."""
    out: dict[str, list] = {}
    for col, typ in types.items():
        if typ == "category":
            out[col] = list(declared.get(col) or [])
        elif typ == "bool":
            out[col] = [False, True]
        elif typ == "string":
            vals = pc.drop_null(table.column(col)).to_pylist()
            out[col] = sorted(set(vals))
    return out


def level_members(table: pa.Table, col: str, value) -> list[int]:
    """Sample ids whose ``col`` is ``value``."""
    ids = table.column("sample_id").to_pylist()
    return [i for i, v in zip(ids, table.column(col).to_pylist()) if v is not None and v == value]


def with_value(table: pa.Table, col: str) -> list[int]:
    ids = table.column("sample_id").to_pylist()
    return [i for i, v in zip(ids, table.column(col).to_pylist()) if v is not None]


def without_value(table: pa.Table, col: str) -> list[int]:
    ids = table.column("sample_id").to_pylist()
    return [i for i, v in zip(ids, table.column(col).to_pylist()) if v is None]


__all__ = [
    "QuantError",
    "QuantMatrix",
    "build_matrix",
    "level_count",
    "level_fraction",
    "level_mean_cpm",
    "level_members",
    "level_token",
    "metadata_levels",
    "missing_fraction",
    "sample_count",
    "sample_cpm",
    "unassigned_count",
    "with_value",
    "without_value",
]
