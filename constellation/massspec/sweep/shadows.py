"""Shadow channels: how often a channel's m/z would hold a point by chance.

A ladder score asks whether a fragment ion's point is the ion or a point
that happens to lie there (ladder-evidence §1.5). The chance rate is local:
a scan's points crowd onto the peptide mass lattice, where fragment masses
cluster on the mass-defect band, so the average point density understates
it. A cell's **shadows** answer that from the scan itself: the channel's
m/z moved by whole steps of the lattice, ``m + k·Δ/z`` for the channel's
charge ``z`` and ``|k| = 4..23`` (40 positions; ``|k| <= 3`` is left out,
where the ion's own isotopes lie), each matched within ±20 ppm by
:class:`~constellation.massspec.sweep.rules.AnyWithin`. The **chance
count** h is the number of positions that hold a point (0–40), as the
pilot defines it, and the cell is also given the mean intensity of those
positions' most intense points.

The bench defined it otherwise, as the points within ±20 ppm of the ion
itself, capped at 40. That definition is kept as ``count="points"`` for
parity with the bench only.

Shadows are reduced where they are matched, in the map: never cells or
match rows. A sweep that asks for them at a level carries one row per cell
with a hit (:class:`Shadows`, :data:`~constellation.massspec.sweep.schemas.SWEEP_SHADOW_TABLE`),
which travels with the evidence counts to the reducers and onto
:class:`~constellation.massspec.sweep.reduce.Cells` and
:class:`~constellation.massspec.sweep.dense.Dense`. Which cells are given
shadows is a setting: those with a match (``cells="matched"``, scoring),
or every eligible cell, matched or not (``cells="eligible"``, fitting a
chance model). Each row records which positions hit (``hits``, bit j for
the j-th shift), so the shadow matches themselves are not needed for
diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from constellation.massspec.sweep.kernel import match_group
from constellation.massspec.sweep.rules import AnyWithin

__all__ = [
    "MASS_CLUSTER_SPACING",
    "SHADOW_SHIFTS",
    "ShadowSettings",
    "Shadows",
    "shadow_cells",
]

#: Da between neighbouring peptide mass clusters: the period of the peptide
#: mass lattice, on which peptide and fragment masses cluster for the
#: elemental composition of peptides (the lattice ``massspec.mz_axis`` folds
#: points on). The value is protostar's pilot's, ``SPACING`` in
#: ``pipelines/experiments/pilots/pool_dda_frag_ions.py`` (and
#: ``PEPTIDE_DALTON`` in ``step1_standards_dense.py``), which the
#: ladder-evidence plan ports.
MASS_CLUSTER_SPACING: float = 1.000495

#: The pilot's shadow positions, in steps of the lattice: ``|k| = 4..23``.
SHADOW_SHIFTS: tuple[int, ...] = tuple(range(-23, -3)) + tuple(range(4, 24))


@dataclass(frozen=True)
class ShadowSettings:
    """How one level's cells are given shadows."""

    #: ``positions`` (the pilot's: shadow positions holding a point) or
    #: ``points`` (the bench's: points near the channel itself, capped).
    count: Literal["positions", "points"] = "positions"
    #: ``matched`` (cells with a match, for scoring) or ``eligible`` (every
    #: eligible cell, matched or not, for fitting).
    cells: Literal["matched", "eligible"] = "matched"
    #: Half-width of a position's window, in ppm.
    tolerance_ppm: float = 20.0
    #: The positions, in steps of ``spacing`` / the channel's charge.
    shifts: tuple[int, ...] = SHADOW_SHIFTS
    spacing: float = MASS_CLUSTER_SPACING
    #: The most a ``points`` count can be.
    cap: int = 40

    def __post_init__(self) -> None:
        if self.count not in ("positions", "points"):
            raise ValueError(f"shadow count must be 'positions' or 'points', got {self.count!r}")
        if self.cells not in ("matched", "eligible"):
            raise ValueError(f"shadow cells must be 'matched' or 'eligible', got {self.cells!r}")
        shifts = tuple(int(k) for k in self.shifts)
        if not shifts or 0 in shifts or len(set(shifts)) != len(shifts) or len(shifts) > 63:
            raise ValueError("shadow shifts must be 1 to 63 distinct steps, none of them 0")
        object.__setattr__(self, "shifts", shifts)
        if not self.tolerance_ppm > 0 or not self.spacing > 0 or self.cap < 1:
            raise ValueError("a shadow's tolerance, spacing and cap must be positive")

    def describe(self) -> dict:
        """The settings as plain data, for an output's metadata."""
        return {"count": self.count, "cells": self.cells, "tolerance_ppm": self.tolerance_ppm,
                "shifts": list(self.shifts), "spacing": self.spacing, "cap": self.cap}  # fmt: skip


def normalize(shadows) -> dict[int, ShadowSettings]:
    """``{level: ShadowSettings}`` from settings, ``True`` (the defaults) or a dict of fields."""
    out = {}
    for level, value in dict(shadows or {}).items():
        if value is True:
            value = ShadowSettings()
        elif isinstance(value, dict):
            value = ShadowSettings(**value)
        elif not isinstance(value, ShadowSettings):
            raise TypeError(f"shadows at MS{level}: give ShadowSettings, a dict of them, or True")
        out[int(level)] = value
    return out


@dataclass(frozen=True)
class Shadows:
    """One row per cell with a shadow hit."""

    query: np.ndarray  # int64
    level: np.ndarray  # int8
    scan: np.ndarray  # int64
    channel: np.ndarray  # int64, ordinal among the query's channels of the level's kind
    count: np.ndarray  # int64
    intensity: np.ndarray  # float64; NaN counted as points
    hits: np.ndarray  # int64 bit mask over the shifts

    @property
    def n(self) -> int:
        return int(self.query.size)

    @classmethod
    def empty(cls) -> Shadows:
        i = np.empty(0, np.int64)
        return cls(i, np.empty(0, np.int8), i, i, i, np.empty(0, np.float64), i)

    @classmethod
    def concat(cls, parts: list[Shadows]) -> Shadows:
        parts = [p for p in parts if p.n]
        if not parts:
            return cls.empty()
        return cls(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))

    def take(self, idx: np.ndarray) -> Shadows:
        return Shadows(*(getattr(self, f)[idx] for f in _FIELDS))

    def table(self):
        import pyarrow as pa

        from constellation.massspec.sweep.schemas import SWEEP_SHADOW_TABLE

        return pa.table(
            {
                "query": pa.array(self.query.astype(np.int32)),
                "level": pa.array(self.level.astype(np.int8)),
                "scan": pa.array(self.scan.astype(np.int32)),
                "channel": pa.array(self.channel.astype(np.int32)),
                "count": pa.array(self.count.astype(np.int16)),
                "intensity": pa.array(self.intensity.astype(np.float64)),
                "hits": pa.array(self.hits.astype(np.int64)),
            },
            schema=SWEEP_SHADOW_TABLE,
        )

    @classmethod
    def from_table(cls, t) -> Shadows:
        def col(name, dtype):
            return t.column(name).to_numpy().astype(dtype)

        return cls(col("query", np.int64), col("level", np.int8), col("scan", np.int64), col("channel", np.int64),
                   col("count", np.int64), col("intensity", np.float64), col("hits", np.int64))  # fmt: skip


_FIELDS = ("query", "level", "scan", "channel", "count", "intensity", "hits")


def shadow_cells(
    points_mz: np.ndarray,
    points_intensity: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    channel_mz: np.ndarray,
    channel_charge: np.ndarray,
    cell_row: np.ndarray,
    cell_channel: np.ndarray,
    settings: ShadowSettings,
    **kernel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The shadows of cells ``(rows[cell_row], cell_channel)`` of one window
    group (scans ``rows``, channels ``channel_mz`` at ``channel_charge``).
    Returns, for each such cell with a hit, its position in the cells given,
    its count, mean intensity and hit mask. ``kernel`` goes to
    :func:`~constellation.massspec.sweep.kernel.match_group`, whose two
    kernels give the same rows.

    Only the channels some cell names are matched, against every scan of
    the group; what no cell asks for is dropped after."""
    none = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64), np.empty(0, np.int64))
    if cell_row.size == 0:
        return none
    used = np.unique(cell_channel)
    if settings.count == "points":
        m = match_group(points_mz, points_intensity, offsets, rows, channel_mz[used], AnyWithin(),
                        settings.tolerance_ppm, "ppm", **kernel)  # fmt: skip
        g_row, g_channel = m.row, used[m.channel]
        count = np.minimum(m.n_points, settings.cap)
        intensity = np.full(m.n, np.nan)
        hits = np.zeros(m.n, np.int64)
    else:
        shifts = np.asarray(settings.shifts, np.float64)
        k = shifts.size
        charge = np.maximum(np.abs(channel_charge[used].astype(np.float64)), 1.0)
        positions = (channel_mz[used][:, None] + shifts[None, :] * (settings.spacing / charge[:, None])).ravel()
        m = match_group(points_mz, points_intensity, offsets, rows, positions, AnyWithin(),
                        settings.tolerance_ppm, "ppm", **kernel)  # fmt: skip
        if m.n == 0:
            return none
        # Sorted by (row, position): a cell's positions are consecutive.
        cell_of = m.channel // k
        j = m.channel % k
        starts = np.flatnonzero(np.r_[True, (m.row[1:] != m.row[:-1]) | (cell_of[1:] != cell_of[:-1])])
        sizes = np.diff(np.r_[starts, m.n])
        g_row, g_channel = m.row[starts], used[cell_of[starts]]
        count = sizes.astype(np.int64)
        intensity = np.add.reduceat(m.intensity, starts) / sizes
        hits = np.bitwise_or.reduceat(np.left_shift(np.int64(1), j.astype(np.int64)), starts)
    if g_row.size == 0:
        return none
    # The cells asked for, found among the group's hits by one key.
    width = int(channel_mz.size)
    have = g_row.astype(np.int64) * width + g_channel
    want = cell_row.astype(np.int64) * width + cell_channel
    order = np.argsort(have, kind="stable")
    at = np.searchsorted(have[order], want)
    found = (at < have.size) & (have[order][np.minimum(at, have.size - 1)] == want)
    cell = np.flatnonzero(found)
    src = order[at[cell]]
    return cell, count[src], intensity[src], hits[src]
