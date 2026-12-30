"""Matching one window group against its channels, two ways.

A window group is the scans of a block that share an isolation window (or
every MS1 scan of the block), and so share one vector of channels: the
m/z values the group's queries expect signal at. A cell is one channel in
one scan. Either kernel gives every cell's matches for a rule, row for
row the same:

- :func:`match_by_channel` (channel-driven): each channel is searched
  for in each scan's sorted points with :mod:`core.signal`'s kernels, one
  binary search per cell, whether anything is there or not. It is the
  definition of a match: the other kernel is held to it.
- :func:`match_by_point` (point-driven): the channels are sorted by m/z
  once, and every point is searched for in them, collecting each
  (point, channel) pair within tolerance as a candidate before the rule
  decides. A channel with no point near it costs nothing. This is the
  fragment-index direction (as in MSFragger and Sage), with the index
  built per window group.

Which is cheaper depends on the counts (measured, ``docs/plans/sweep.md``).
Channel-driven work follows the cells; point-driven work follows the
points plus the candidates. On centroids (a peak list: about 750 peaks a
scan, about half a peak within 0.35 Da of a channel) point-driven is as
fast or faster from a quarter of a channel per point up, and 2–11× faster
at proteome DIA scale. On profile points (about 19,500 a scan) a profile
peak puts some ten points within tolerance of each channel: point-driven
collects all ten as candidates and ``nearest`` keeps one, so
channel-driven is 2.4× faster there; ``all`` wants every candidate, and
the two tie.

``match_by_point`` takes every candidate within a slightly widened window
and then applies the exact predicate of the rule it stands in for: for
``nearest``, the choice
:func:`~constellation.core.signal.nearest_within_tolerance` makes between
the points either side of the channel (the lower one on a tie), then its
``|q − a| <= half`` test; for ``all`` and ``sum``, the
``q − half <= a <= q + half`` that :func:`~constellation.core.signal.bounds_within_tolerance`
selects (``any`` too, keeping the most intense). A point outside the
widened window is farther from the channel than the window, so it can be
neither the match nor the reason another point is not; that is why the
two agree exactly.

The tolerance is one number for every channel, or an array of one per
channel (in the one unit): a window channel's is its isolation window's
half-width (ladder-evidence §1.5). The point-driven lookup then widens by
the largest and tests each candidate at its own channel's; in ``auto`` a
group whose channels' tolerances differ is matched channel-driven, since
one wide channel would widen every point's lookup (Codex's second review
of §1.5: one 9 Da channel among 0.0001 Da ones took the point-driven
kernel from 0.3 to 72 MB at 1,000 points). The two kernels give the same
rows either way; only the cost differs.

A point whose m/z is not finite (NaN, ±inf) is never a match: both
kernels drop it before matching, keeping the others' positions in their
scans (and so their point ids and features). Until Codex's second review
of §1.5 the channel-driven kernel's binary search took a NaN inside a scan
for a point above everything and the point-driven one skipped it, so
``any`` gave two answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from constellation.core.signal import (
    bounds_within_tolerance,
    nearest_within_tolerance,
    tolerance_window,
)
from constellation.massspec.sweep.rules import MatchRule
from constellation.massspec.sweep.schedule import order_by, ragged_arange

__all__ = ["GroupMatches", "match_by_channel", "match_by_point", "match_group"]

ToleranceUnit = Literal["ppm", "Da"]

#: How much wider than the tolerance the point-driven lookup reaches before
#: the exact test; far above rounding, far below any tolerance.
_WIDEN = 1e-6


@dataclass(frozen=True)
class GroupMatches:
    """Matches of one group, sorted by (row, channel, point)."""

    row: np.ndarray  # position in the group's rows
    channel: np.ndarray  # position in the group's channel vector
    point: np.ndarray  # the point's index within its scan; -1 when aggregated
    n_points: np.ndarray  # points the match stands for
    mz: np.ndarray
    intensity: np.ndarray

    @classmethod
    def empty(cls) -> GroupMatches:
        i, f = np.empty(0, np.int64), np.empty(0, np.float64)
        return cls(i, i, i, i, f, f)

    @property
    def n(self) -> int:
        return int(self.row.size)


def _scan_points(offsets: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat point indices of ``rows``' scans, each point's row, and its index in its scan."""
    counts = offsets[rows + 1] - offsets[rows]
    flat = ragged_arange(offsets[rows], counts)
    row_of = np.repeat(np.arange(rows.size, dtype=np.int64), counts)
    return flat, row_of, flat - np.repeat(offsets[rows], counts)


def _finite_points(points_mz: np.ndarray, points_intensity: np.ndarray, offsets: np.ndarray, rows: np.ndarray):
    """The group's scans without their points of non-finite m/z: (m/z,
    intensity, offsets, rows, position of each kept point in its scan), or
    None when every point is finite. The kept points stay in their scan's
    order, so a scan sorted by m/z stays sorted."""
    flat, row_of, at = _scan_points(offsets, rows)
    keep = np.isfinite(points_mz[flat])
    if keep.all():
        return None
    flat, row_of, at = flat[keep], row_of[keep], at[keep]
    counts = np.bincount(row_of, minlength=rows.size)
    new_offsets = np.zeros(rows.size + 1, np.int64)
    np.cumsum(counts, out=new_offsets[1:])
    return points_mz[flat], points_intensity[flat], new_offsets, np.arange(rows.size, dtype=np.int64), at


def _restore_points(m: GroupMatches, compact) -> GroupMatches:
    """``m`` matched on :func:`_finite_points`' scans, its points named by
    their positions in the scans as stored."""
    if compact is None or m.n == 0:
        return m
    _, _, offsets, _, at = compact
    point = np.where(m.point >= 0, at[offsets[m.row] + np.maximum(m.point, 0)], -1)
    return GroupMatches(m.row, m.channel, point, m.n_points, m.mz, m.intensity)


def _most_intense(
    row: np.ndarray, channel: np.ndarray, point: np.ndarray, mz: np.ndarray, intensity: np.ndarray
) -> GroupMatches:
    """``any``: one match per cell from its (cell, point) pairs, which arrive
    sorted by (row, channel, point): the most intense point (the lower m/z
    on a tie, the first of its cell in point order), with the count."""
    if row.size == 0:
        return GroupMatches.empty()
    starts = np.flatnonzero(np.r_[True, (row[1:] != row[:-1]) | (channel[1:] != channel[:-1])])
    sizes = np.diff(np.r_[starts, row.size])
    # NaN never wins (fmax: a NaN beside a number is the number; maximum gave
    # NaN, and then every point of the cell was "top", until Codex's review
    # of §1.5); a cell of NaNs takes its first point.
    top = np.fmax.reduceat(intensity, starts)
    is_top = (intensity == np.repeat(top, sizes)) | np.repeat(np.isnan(top), sizes)
    at = np.minimum.reduceat(np.where(is_top, np.arange(row.size), row.size), starts)
    return GroupMatches(row[at], channel[at], point[at], sizes.astype(np.int64), mz[at], intensity[at])


def _tolerance_of(tolerance, channels: np.ndarray | slice):
    """The tolerance of ``channels``: the one number, or theirs."""
    return tolerance if np.ndim(tolerance) == 0 else np.asarray(tolerance, np.float64)[channels]


def _half(q: np.ndarray, tolerance, unit: ToleranceUnit) -> np.ndarray:
    tol = torch.from_numpy(np.ascontiguousarray(tolerance, np.float64)) if np.ndim(tolerance) else tolerance
    return tolerance_window(torch.from_numpy(q), tol, unit).numpy()


def _aggregate(
    row: np.ndarray, channel: np.ndarray, point: np.ndarray, mz: np.ndarray, intensity: np.ndarray
) -> GroupMatches:
    """One match per cell from its (cell, point) pairs, which arrive sorted:
    summed intensity, intensity-weighted m/z, summed in m/z order."""
    if row.size == 0:
        return GroupMatches.empty()
    starts = np.flatnonzero(np.r_[True, (row[1:] != row[:-1]) | (channel[1:] != channel[:-1])])
    total = np.add.reduceat(intensity, starts)
    weighted = np.add.reduceat(mz * intensity, starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = np.where(total > 0, weighted / total, np.add.reduceat(mz, starts) / np.diff(np.r_[starts, row.size]))
    return GroupMatches(
        row=row[starts],
        channel=channel[starts],
        point=np.full(starts.size, -1, np.int64),
        n_points=np.diff(np.r_[starts, row.size]).astype(np.int64),
        mz=centre,
        intensity=total,
    )


def match_by_channel(
    points_mz: np.ndarray,
    points_intensity: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    channel_mz: np.ndarray,
    rule: MatchRule,
    tolerance: float | np.ndarray,
    unit: ToleranceUnit,
    *,
    max_elements: int = 1 << 21,
) -> GroupMatches:
    """Channel-driven: every channel searched for in every scan of the
    group, in padded chunks of at most about ``max_elements`` cells and
    points. The scans are copied into a padded matrix first, so even a
    few channels cost a pass over the group's points. ``tolerance``: one
    number, or one per channel."""
    if rows.size == 0 or channel_mz.size == 0:
        return GroupMatches.empty()
    compact = _finite_points(points_mz, points_intensity, offsets, rows)
    if compact is not None:
        m = match_by_channel(*compact[:4], channel_mz, rule, tolerance, unit, max_elements=max_elements)
        return _restore_points(m, compact)
    counts = offsets[rows + 1] - offsets[rows]
    width = max(int(counts.max()), 1)
    n_channels = channel_mz.size
    chunk = max(1, min(n_channels, max_elements // 2))
    parts: list[GroupMatches] = []
    for i0 in range(0, n_channels, chunk):
        q_np = channel_mz[i0 : i0 + chunk]
        m = q_np.size
        per = max(1, max_elements // (width + m))
        for r0 in range(0, rows.size, per):
            sub = rows[r0 : r0 + per]
            b = sub.size
            axis = np.full((b, width), np.inf)
            inten = np.zeros((b, width))
            flat, row_of, at = _scan_points(offsets, sub)
            axis[row_of, at] = points_mz[flat]
            inten[row_of, at] = points_intensity[flat]
            axis_t = torch.from_numpy(axis)
            q = torch.from_numpy(q_np).unsqueeze(0).expand(b, m)
            tol = _tolerance_of(tolerance, slice(i0, i0 + chunk))
            if np.ndim(tol):
                tol = torch.from_numpy(np.ascontiguousarray(tol)).unsqueeze(0).expand(b, m)
            if rule.name == "nearest":
                best, within, _ = nearest_within_tolerance(axis_t, q, tol, unit)
                bi, mi = np.nonzero(within.numpy())
                pk = best.numpy()[bi, mi]
                parts.append(
                    GroupMatches(
                        row=bi.astype(np.int64) + r0,
                        channel=mi.astype(np.int64) + i0,
                        point=pk.astype(np.int64),
                        n_points=np.ones(bi.size, np.int64),
                        mz=axis[bi, pk],
                        intensity=inten[bi, pk],
                    )
                )
                continue
            lo, hi = (x.numpy() for x in bounds_within_tolerance(axis_t, q, tol, unit))
            n = hi - lo
            bi, mi = np.nonzero(n > 0)
            k = n[bi, mi]
            row = np.repeat(bi.astype(np.int64), k)
            ch = np.repeat(mi.astype(np.int64), k)
            pk = ragged_arange(lo[bi, mi], k)
            keep = np.isfinite(axis[row, pk])
            row, ch, pk = row[keep], ch[keep], pk[keep]
            mz, it = axis[row, pk], inten[row, pk]
            if rule.name == "all":
                parts.append(GroupMatches(row + r0, ch + i0, pk, np.ones(row.size, np.int64), mz, it))
            else:
                agg = (_most_intense if rule.name == "any" else _aggregate)(row, ch, pk, mz, it)
                parts.append(
                    GroupMatches(agg.row + r0, agg.channel + i0, agg.point, agg.n_points, agg.mz,
                                 agg.intensity)  # fmt: skip
                )
    return _sorted(_concat(parts))


def _widened(a: np.ndarray, tolerance: float, unit: ToleranceUnit) -> tuple[np.ndarray, np.ndarray]:
    """The channel m/z range that could put each point ``a`` within
    tolerance, a little wider than exact."""
    if unit == "ppm":
        t = tolerance * 1e-6 * (1.0 + _WIDEN) + 1e-12
        return a / (1.0 + t), a / max(1.0 - t, 1e-12)
    if unit == "Da":
        t = tolerance * (1.0 + _WIDEN) + 1e-9
        return a - t, a + t
    raise ValueError(f"unit must be 'ppm' or 'Da', got {unit!r}")


#: The most distinct channel tolerances :func:`match_by_point` matches a
#: set at a time; a group with more is matched channel-driven.
POINT_TOLERANCE_SETS = 16


def match_by_point(
    points_mz: np.ndarray,
    points_intensity: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    channel_mz: np.ndarray,
    rule: MatchRule,
    tolerance: float | np.ndarray,
    unit: ToleranceUnit,
    *,
    sort: bool = True,
    max_elements: int = 1 << 21,
) -> GroupMatches:
    """Point-driven: every point of the group looked up in the channels
    sorted by m/z, giving (point, channel) candidates, then held to the
    rule's exact test. Rows by (row, channel, point), or for ``nearest``
    in no particular order with ``sort=False`` (a caller that sorts its
    matches itself, as the sweep does). ``tolerance``: one number, or one
    per channel. Channels of different tolerances are matched a tolerance
    at a time, each set widened by its own: widened by the largest, one
    9 Da channel among 0.0001 Da ones made a candidate of every (point,
    channel) pair (72 MB for 1,000 channels; Codex's third review of §1.5).
    Past :data:`POINT_TOLERANCE_SETS` distinct tolerances the group is
    matched channel-driven, which gives the same rows, under the caller's
    ``max_elements`` (which the point-driven lookup does not need: until
    Codex's fourth review of §1.5 the fallback dropped it, and 800 scans by
    800 channels went in one chunk of 640,000 cells against a budget of
    4,000)."""
    if rows.size == 0 or channel_mz.size == 0:
        return GroupMatches.empty()
    tol = np.asarray(tolerance, np.float64)
    if tol.ndim and tol.size and float(tol.max()) != float(tol.min()):
        values, of = np.unique(tol, return_inverse=True)
        if values.size > POINT_TOLERANCE_SETS:
            return match_by_channel(points_mz, points_intensity, offsets, rows, channel_mz, rule, tolerance, unit,
                                    max_elements=max_elements)  # fmt: skip
        parts = []
        for i in range(values.size):
            sel = np.flatnonzero(of == i)
            m = match_by_point(points_mz, points_intensity, offsets, rows, channel_mz[sel], rule, float(values[i]),
                               unit, sort=sort, max_elements=max_elements)  # fmt: skip
            parts.append(GroupMatches(m.row, sel[m.channel], m.point, m.n_points, m.mz, m.intensity))
        out = _concat(parts)
        return _sorted(out) if sort or rule.name != "nearest" else out
    compact = _finite_points(points_mz, points_intensity, offsets, rows)
    if compact is not None:
        m = match_by_point(*compact[:4], channel_mz, rule, tolerance, unit, sort=sort, max_elements=max_elements)
        return _restore_points(m, compact)
    order = np.argsort(channel_mz, kind="stable")
    sorted_mz = channel_mz[order]
    flat, row_of, at = _scan_points(offsets, rows)
    widest = float(np.max(tolerance)) if np.ndim(tolerance) else tolerance
    lo_w, hi_w = _widened(points_mz[flat], widest, unit)
    i0 = np.searchsorted(sorted_mz, lo_w, side="left")
    i1 = np.searchsorted(sorted_mz, hi_w, side="right")
    n = i1 - i0
    if rule.name == "nearest":
        return _nearest_by_point(points_mz, points_intensity, offsets, rows, flat, row_of, at, i0, n, order,
                                 sorted_mz, tolerance, unit, sort)  # fmt: skip
    flat_c = np.repeat(flat, n)
    row = np.repeat(row_of, n)
    pk = np.repeat(at, n)
    ch = order[ragged_arange(i0, n)]
    by = order_by(row, ch, pk)
    flat_c, row, pk, ch = flat_c[by], row[by], pk[by], ch[by]
    q = channel_mz[ch]
    a = points_mz[flat_c]
    half = _half(q, _tolerance_of(tolerance, ch), unit)
    keep = (a >= q - half) & (a <= q + half)
    row, ch, pk, flat_c = row[keep], ch[keep], pk[keep], flat_c[keep]
    mz, it = points_mz[flat_c], points_intensity[flat_c]
    if rule.name == "all":
        return GroupMatches(row, ch, pk, np.ones(row.size, np.int64), mz, it)
    return (_most_intense if rule.name == "any" else _aggregate)(row, ch, pk, mz, it)


def _nearest_by_point(points_mz, points_intensity, offsets, rows, flat, row_of, at, i0, n, order, sorted_mz,
                      tolerance, unit, sort=True) -> GroupMatches:  # fmt: skip
    """``nearest`` from (point, channel) candidates with no sort: a cell's
    nearest point is ``R``, its scan's first point at or above the channel,
    or ``L``, the last below it, whichever is nearer (``L`` on a tie), as
    ``core.signal.nearest_within_tolerance`` decides; so a candidate wins
    when it is its channel's ``R`` (its scan's previous point is below the
    channel) and its ``L`` is farther, or its ``L`` and its ``R`` is no
    nearer, both read off the point's two neighbours in the scan. Those
    outside the tolerance cannot change a decision the tolerance then
    accepts. Until 2026-11-09 every candidate was sorted into cells first,
    which cost more than finding them on a proteome-scale run."""
    total = int(n.sum())
    if total == 0:
        return GroupMatches.empty()
    flat_c = np.repeat(flat, n)
    pk = np.repeat(at, n)
    row = np.repeat(row_of, n)
    pos = ragged_arange(i0, n)
    c = sorted_mz[pos]
    a = points_mz[flat_c]
    size = (offsets[rows + 1] - offsets[rows])[row]
    has_prev = pk > 0
    has_next = pk < size - 1
    last = points_mz.size - 1
    prev = points_mz[np.maximum(flat_c - 1, 0)]
    nxt = points_mz[np.minimum(flat_c + 1, last)]
    at_or_above = a >= c
    is_right = at_or_above & (~has_prev | (prev < c))
    is_left = ~at_or_above & (~has_next | (nxt >= c))
    wins = (is_right & (~has_prev | ((a - c) < (c - prev)))) | (is_left & (~has_next | ((c - a) <= (nxt - c))))
    best = np.flatnonzero(wins)
    q = c[best]
    half = _half(q, _tolerance_of(tolerance, order[pos[best]]), unit)
    best = best[np.abs(q - a[best]) <= half]
    row, ch, pk, flat_c = row[best], order[pos[best]], pk[best], flat_c[best]
    if sort:
        by = order_by(row, ch, pk)
        row, ch, pk, flat_c = row[by], ch[by], pk[by], flat_c[by]
    return GroupMatches(
        row=row,
        channel=ch,
        point=pk,
        n_points=np.ones(row.size, np.int64),
        mz=points_mz[flat_c],
        intensity=points_intensity[flat_c],
    )


def match_group(
    points_mz: np.ndarray,
    points_intensity: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    channel_mz: np.ndarray,
    rule: MatchRule,
    tolerance: float | np.ndarray,
    unit: ToleranceUnit,
    *,
    kernel: Literal["auto", "channel", "point"] = "auto",
    crossover: float = 0.25,
    max_elements: int = 1 << 21,
    sort: bool = True,
) -> GroupMatches:
    """Match a group with the cheaper kernel: point-driven once the
    channels exceed ``crossover`` times a scan's mean points, else
    channel-driven.

    Channels per point is the right measure on centroids. For ``nearest``
    on profile points the deciding count is the points within tolerance of
    a channel, which this does not see: profile scans sit below the
    crossover at purified-sample scale, but at proteome scale (over a
    quarter of a channel per point) it would choose point-driven, 3.9×
    slower in a synthetic test. To be settled with the profile rule.

    Channels whose own tolerances differ are matched channel-driven: the
    point-driven lookup widens every point by the largest, so one wide
    channel made a candidate of every (point, channel) pair (Codex's second
    review of §1.5). Both give the same rows."""
    if kernel == "auto":
        tol = np.asarray(tolerance, np.float64)
        if tol.ndim and tol.size and float(tol.max()) != float(tol.min()):
            kernel = "channel"
        else:
            counts = offsets[rows + 1] - offsets[rows]
            mean_points = float(counts.mean()) if counts.size else 0.0
            kernel = "point" if channel_mz.size > crossover * max(mean_points, 1.0) else "channel"
    if kernel == "point":
        return match_by_point(points_mz, points_intensity, offsets, rows, channel_mz, rule, tolerance, unit,
                              sort=sort, max_elements=max_elements)  # fmt: skip
    if kernel == "channel":
        return match_by_channel(
            points_mz, points_intensity, offsets, rows, channel_mz, rule, tolerance, unit,
            max_elements=max_elements,
        )  # fmt: skip
    raise ValueError(f"kernel must be 'auto', 'channel' or 'point', got {kernel!r}")


def _concat(parts: list[GroupMatches]) -> GroupMatches:
    if not parts:
        return GroupMatches.empty()
    if len(parts) == 1:
        return parts[0]
    return GroupMatches(*(np.concatenate([getattr(p, f) for p in parts]) for f in
                          ("row", "channel", "point", "n_points", "mz", "intensity")))  # fmt: skip


def _sorted(m: GroupMatches) -> GroupMatches:
    if m.n == 0:
        return m
    by = order_by(m.row, m.channel, m.point)
    return GroupMatches(m.row[by], m.channel[by], m.point[by], m.n_points[by], m.mz[by], m.intensity[by])
