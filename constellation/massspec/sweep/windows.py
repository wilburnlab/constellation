"""The MS1 an MS2 scan's isolation window transmitted, and the share of
it that was the query's own (ladder-evidence §1.5).

An MS2 scan's window let through everything in its m/z range, the query's
precursor and whatever else was there. How much else is what a co-isolated
spectrum's score has to allow for.

One rule decides which MS1 points are counted, in the total and in the
query's own alike (Codex's second review of §1.5):

- **acquired**: the point lies inside its scan's recorded range and not in
  a gap between its ranges (``Ledger.acquired``). Where the sweep corrects
  the m/z axis, the ranges are corrected with the points
  (``Ledger.on_axis``), and a corrected point is judged against them: the
  same arithmetic on the same stored values, so a point on a bound stays on
  it and the query's own is always part of the total (until Codex's third
  review of §1.5 a point's stored m/z was recovered from its corrected one,
  and the window's coverage, a channel and a shadow position were judged
  corrected against stored bounds);
- **transmitted**: the window's filter gives the point's corrected m/z a
  weight above 0 (the rectangle: inside the window's own bounds);
- and its intensity is a measurement: a counted point whose intensity is
  not finite or is negative makes the sum unknown (null), never a NaN
  share or one below 0. A point that is not counted takes no part in any
  arithmetic.

- **The window totals** (:func:`window_totals`): for every MS2 scan, the
  MS1 intensity counted by that rule in the two MS1 scans that bracket it
  (the last MS1 scan before it and the first after it, in acquisition
  order), on the m/z axis a search names. With the rectangle filter that
  sum is the MS1 the window transmitted, of the part of it the scan
  acquired; a smooth filter would need a weighted sum and is refused until
  one is added. Each total records the share of the window's width its MS1
  scan acquired (``coverage``: its scan range less the gaps between its
  ranges), and is null where the scan acquired none of it. A run whose MS1
  stops short of its outermost windows (RF30's MS1 ends at 1200 Th and its
  top window at 1200.8 in every cycle) keeps those windows' totals, marked
  by their coverage. They depend on no search query, so they are kept
  beside the bundle under a stage key of the run (``engine.run_identity``,
  every byte of its points and scans), the filter and the resolved m/z
  curve's values (``<bundle>/window_totals/<key>/``), reused by every
  search of it, and they carry the run, the curve and the filter they were
  made under: :func:`co_isolation` refuses totals of another run, curve or
  filter, which a join by scan number cannot see.
- **The co-isolation share** ("purity", :func:`co_isolation`): for an
  eligible (query, MS2 scan) pair, the query's own transmitted MS1 over the
  window total, both taken at the **same bracketing scans** (joined by
  scan number, never through a query's own scan axis, which loses a flank
  at its interval's edge), each interpolated in retention time to the MS2
  scan, and then divided: between 1/1 and 0/99 the midpoint is 0.01, not
  the 0.5 of interpolated ratios. The query's own is the precursor's
  signal: the points matched to its channels for the isotopes of its
  envelope with a share of at least the isolation's ``epsilon`` (each
  channel at the envelope's m/z), each counted **once** however many
  channels matched it, by the rule above, the total's own, so the own is
  the total restricted to the query's points. Which of those isotopes the
  window transmits at their theoretical m/z (the isotopes that made the
  pair eligible) decides only whether the share is complete: it is known
  at a bracket only where the query has a channel for every isotope of
  that set, each channel
  at the envelope's m/z within the MS1 tolerance (a supplied precursor m/z
  and a sequence-derived channel can disagree) and acquired by the
  bracket (``Ledger.acquired`` at the channel's m/z, as the cell view
  judges a cell), and the query's MS1 was swept there; otherwise null.
  Channels for other isotopes (an M-1, another charge, one off the
  envelope's mass, one below epsilon) are ignored, so reporting more
  channels never changes the share. A point of the precursor that its
  channel's rule does not take (under ``nearest``, a centroider's split
  peak or an Orbitrap sideband within the tolerance of a point nearer the
  channel) counts as the rest's: a known bias low by its share of the
  isotope (a 5 % satellite of each isotope read 0.952), kept because
  ``all`` would make every point within tolerance the query's own,
  interferers included (the Claude review of §1.5). A query's MS1 cells
  reach both brackets of every MS2 scan it is eligible in when its plan is
  widened by :func:`with_ms1_brackets`, which moves its MS1 interval only.

  The brackets are the MS1 scans of the cycle before and the cycle after
  the MS2 scan that acquired most of its window (:func:`ms1_brackets`): a
  cycle is the MS1 scans back (or forward) from the MS2 scan, other scans
  between them or not, until one whose ranges repeat a candidate's (at most
  ``MAX_CYCLE_MS1``), so a split-range survey interleaved with MS2 scans is
  one cycle (until the second Claude review of §1.5 it was MS1 scans back
  to back, and each interleaved range a survey of its own). Coverage is
  judged on the sweep's m/z axis; coverages equal to the largest (within
  ``COVERAGE_SLACK``, floating-point noise) are a tie, broken by the nearer
  scan, so with one MS1 scan a cycle the brackets are the nearest MS1
  scans, and a scan whose acquired part of the window lies inside another
  candidate's is never preferred to it (until its third pass a tie was
  10⁻³ of the window, and a nearer scan lacking a sliver that held the
  query's M0 was taken). Two candidates that each lack a sliver the other
  acquired are chosen between by coverage alone, blind to where a query's
  isotopes sit, so the one chosen can lack a needed isotope
  (``isotope_not_acquired``) where the other had it (its fourth pass; no
  run on disk has such a cycle; for the PI: stitch a split survey's MS1
  scans instead of choosing one per side). A cycle has no bound in time
  (for the PI).
  :func:`with_ms1_brackets` widens a plan to exactly these brackets, over
  every MS2 scan of a query's interval, given the run's totals or the
  totals' ``mz_axis``; a bracket of positive weight that the query's MS1
  was not swept at says ``not_swept``, and every other unknown share says
  why (``status``). Which isotopes the share needs (``complete``) is the
  transmitted set and every isotope of share ≥ ε that can be observed
  inside the window, observed there whatever its theoretical weight: one
  within its analyzer's error of it (``OBSERVATION_ERROR``, the larger of
  the brackets of positive weight), never wider than the match tolerance
  (until the third pass the tolerance itself). On an axis no curve
  corrects, that error is widened by ``UNCORRECTED_AXIS_ERROR`` (its fourth
  pass: RF30's MS1 reads 0.10–0.15 Th low), or, where the bundle stores a
  curve the sweep does not apply, taken as the hull of that widened reach
  and the one about the curve's shift s at the isotope's m/z,
  ``[min(−U, s) − e, max(U, s) + e]`` with U the uncorrected axis's error
  (its sixth pass: a stored curve never narrows the reach below having
  none; the fifth's ``[min(0, s) − e, max(0, s) + e]`` took an ion trap's
  ±0.25 Th to ±0.1 for a curve near 0, and the fourth's ``[s − e, s + e]``
  was one-sided for an Orbitrap curve too jagged to read as an offset,
  and empty for a shift beyond the tolerance).

  The interpolation weight of the bracket after is
  ``f = (t − t_prev) / (t_next − t_prev)`` (½ where the two share a time).
  A bracket of positive weight that cannot be used makes the share
  unknown; the share is one-sided (``status`` ``prev`` or ``next``) only
  where the other bracket has no weight or the run has none (its start or
  end). A share whose total used covered part of its window is
  ``partial``: it is the share of the acquired part, which is not a bound
  on the share of the whole window (what the part not acquired held is
  unknown, of the query's and of the rest); a consumer that wants whole
  windows filters on it, or on ``coverage_prev`` / ``coverage_next``.

Until Codex's review of §1.5 the totals were a sweep of one MS1 channel
per MS2 scan at the window's centre with its half-width as the channel's
tolerance, which cannot hold a window's bounds exactly in floating point
(401.3 came back as 401.29999999999995), and the share was the sum of
I_k T_k over the reporting channels at the channel's m/z: an isolated M+3
was 0, an M-1 channel's interference was the query's own, and two channels
matching one point counted it twice. Until its second review the share
counted every reporting channel (25 % read 100 % once a channel reached a
point at M+8), clipped the total but not the query's own to the scan's
range, and fell back to one bracket where the other was unusable.

The totals are joined to a search's pairs by MS2 scan number and to its
MS1 cells by the bracketing scans' numbers; they are not written into the
ledger, which a search shares with sweeps that never ask for them.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from constellation.core.io.schemas import register_schema

__all__ = [
    "WINDOW_TOTAL_TABLE",
    "CO_ISOLATION_TABLE",
    "WindowTotals",
    "CoIsolation",
    "ms1_brackets",
    "window_totals",
    "with_ms1_brackets",
    "co_isolation",
]

#: 1 (2026-12-24): the first. 2 (Codex's review of §1.5): summed over the
#: window's own bounds, not a centre and half-width; null unless the MS1
#: scan acquired the whole window; the m/z axis resolved before the key.
#: 3 (the same night): a total over the acquired part of its window, with
#: its ``coverage``, null only where none of it was acquired.
#: 4 (Codex's second review of §1.5): a point counted where its stored m/z
#: was acquired (gaps excluded) and its corrected m/z transmitted; a total
#: with a counted point of no measured intensity is null; keyed by the
#: run's bytes and the curve's values. The share gained ``status``,
#: ``weight_next``, ``coverage_prev`` / ``coverage_next`` and ``complete``.
#: 5 (Codex's third review of §1.5): acquisition, coverage included, judged
#: on the m/z axis the points are on (the scans' ranges corrected,
#: ``Ledger.on_axis``), and nested ranges merged; a share with no
#: precursor m/z to anchor its envelope, or a channel off the envelope's
#: mass, is unknown and not ``complete``.
#: 6 (the Claude review of §1.5): a bracket is the MS1 scan of the run of
#: MS1 scans before (after) the MS2 scan that acquired most of its window,
#: not the nearest in time whatever it acquired; the query's own counts its
#: envelope's points by the total's rule (observed m/z transmitted), not
#: only those of isotopes the window transmits in theory; a share with no
#: bracket that acquired its window says so (``status`` ``not_acquired``).
#: Totals kept under 5 were made by code that read a run's identity once
#: per process, and could hold another run's sums under its key; under 7,
#: by code whose brackets were MS1 scans back to back only, without a tie
#: on coverage (the Claude review of §1.5, its second pass). The share's
#: table (``CoIsolation``) takes the same version: since 7 its status can
#: be ``not_swept`` and its complete set holds isotopes whose tolerance
#: reaches into the window.
#: 8 (the Claude review of §1.5, its third pass): brackets tied only within
#: floating-point noise (``COVERAGE_SLACK``), not 10⁻³ of the window; an
#: isotope outside the window is needed where the analyzer's error, not the
#: match tolerance, reaches into it (``OBSERVATION_ERROR``); every unknown
#: share has a status saying why.
#: 9 (the Claude review of §1.5, its fourth pass): on an axis no curve
#: corrects, that error is widened by ``UNCORRECTED_AXIS_ERROR`` (or moved
#: by a stored curve not applied), and it is judged on the brackets of
#: positive weight only.
#: 10 (its fifth pass): a stored curve not applied widens the reach to
#: span both the uncorrected position and its shift, never moving it.
#: 11 (its sixth pass): that span is the hull of the reach with no curve
#: and the shifted reach, [min(−U, s) − e, max(U, s) + e], so a stored
#: curve never narrows it; a malformed curve refused, never a TypeError.
WINDOW_TOTALS_VERSION = 11

WINDOW_TOTAL_TABLE: pa.Schema = pa.schema(
    [
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        pa.field("isolation_lower", pa.float64(), nullable=False),
        pa.field("isolation_upper", pa.float64(), nullable=False),
        # The bracketing MS1 scans, before and after; null where the run has none.
        pa.field("prev_scan", pa.int32(), nullable=True),
        pa.field("next_scan", pa.int32(), nullable=True),
        pa.field("prev_rt", pa.float64(), nullable=True),
        pa.field("next_rt", pa.float64(), nullable=True),
        # The MS1 intensity counted in the window at each (acquired and
        # transmitted); null where the scan acquired none of it, or a
        # counted point's intensity is not finite or is negative.
        pa.field("prev_total", pa.float64(), nullable=True),
        pa.field("next_total", pa.float64(), nullable=True),
        # The share of the window's width each scan acquired, in [0, 1]; null
        # where there is no bracket.
        pa.field("prev_coverage", pa.float64(), nullable=True),
        pa.field("next_coverage", pa.float64(), nullable=True),
    ],
    metadata={b"schema_name": b"WindowTotal", b"schema_version": str(WINDOW_TOTALS_VERSION).encode()},
)

CO_ISOLATION_TABLE: pa.Schema = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("prev_scan", pa.int32(), nullable=True),
        pa.field("next_scan", pa.int32(), nullable=True),
        # The query's own transmitted MS1 and the window's total at each
        # bracket; null where unknown.
        pa.field("own_prev", pa.float64(), nullable=True),
        pa.field("own_next", pa.float64(), nullable=True),
        pa.field("total_prev", pa.float64(), nullable=True),
        pa.field("total_next", pa.float64(), nullable=True),
        # Both interpolated to the MS2 scan, then divided; null without MS1.
        pa.field("purity_unclipped", pa.float64(), nullable=True),
        pa.field("purity", pa.float64(), nullable=True),
        pa.field("clipped", pa.bool_(), nullable=True),
        # A total used covered only part of its window: the share is of the
        # acquired part, not a bound on the whole window's.
        pa.field("partial", pa.bool_(), nullable=True),
        # Which brackets the share is from: "both", "prev" or "next" (one
        # with no weight, or the run's only one). Where it is unknown, why,
        # the first that holds: "not_acquired" (a bracket of positive weight
        # acquired none of the window), "not_swept" (the query's MS1 was not
        # swept at one: a plan not widened to the totals' brackets, or a
        # bracket outside the sweep's scan range), "no_bracket", "no_isotopes"
        # (nothing to anchor it), "no_channel" (a needed isotope without
        # one), "off_envelope", "isotope_not_acquired" (a bracket did not
        # acquire a needed channel's m/z), "unmeasured", "empty_window".
        # Null only in tables of version 7 and before.
        pa.field("status", pa.string(), nullable=True),
        # The weight of the bracket after, (t - t_prev) / (t_next - t_prev);
        # null where the scan has no bracket.
        pa.field("weight_next", pa.float64(), nullable=True),
        # The totals' coverage at each bracket; null where there is none.
        pa.field("coverage_prev", pa.float64(), nullable=True),
        pa.field("coverage_next", pa.float64(), nullable=True),
        # Every isotope of the share's set had its channel, at the
        # envelope's m/z, acquired at each bracket of positive weight.
        pa.field("complete", pa.bool_(), nullable=False),
    ],
    metadata={b"schema_name": b"CoIsolation", b"schema_version": str(WINDOW_TOTALS_VERSION).encode()},
)

register_schema("WindowTotal", WINDOW_TOTAL_TABLE)
register_schema("CoIsolation", CO_ISOLATION_TABLE)


# ── brackets ──────────────────────────────────────────────────────────


#: Coverages within this of the largest are a tie, broken by time:
#: floating-point noise, so a scan whose acquired part of the window lies
#: inside another candidate's is never the bracket (two that each lack a
#: sliver the other acquired are chosen by coverage alone, module
#: docstring) (the Claude review of §1.5, its third pass: a tie of 1e-3 of the width took a nearer scan that lacked an
#: 8 mTh sliver holding the query's M0, and the share was null; a tie sized
#: to an m/z curve's shift took the scan the curve had moved off M0, where
#: the sliver was the curve's own). A curve's sliver can move a bracket to
#: the next scan of the cycle, which a plan widened with the totals reaches
#: (:func:`with_ms1_brackets`).
COVERAGE_SLACK = 1e-12
#: The most MS1 scans a cycle's candidates hold (:func:`ms1_brackets`), so
#: a run whose MS1 ranges never repeat costs a bounded search per MS2 scan.
MAX_CYCLE_MS1 = 64
#: The most candidates :func:`ms1_brackets` judges at once.
CANDIDATE_BUDGET = 1 << 22


def ms1_brackets(scan, level, rt, *, coverage=None, range_id=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every MS2 scan (level > 1, with a time): its row, and the rows of
    the MS1 scans that bracket it before and after, -1 where there is none.

    Scans are taken in acquisition order (by time, then scan number). The
    candidates for the bracket before are the MS1 scans back from the MS2
    scan, other scans between them or not, until one whose acquired ranges
    (``range_id``, equal for MS1 scans over the same ranges) repeat a
    candidate's: one cycle of the method's MS1 scans, however they are
    interleaved with MS2 scans (a split-range or BoxCar MS1 is several
    scans), and at most :data:`MAX_CYCLE_MS1` of them; the candidates after,
    likewise forward. Of each side's candidates, the one whose
    ``coverage(ms1_rows, ms2_rows)`` (the share of the MS2 scan's window it
    acquired) is largest, coverages within :data:`COVERAGE_SLACK` of it a
    tie broken by the nearer in time. ``coverage`` needs ``range_id`` (a cycle
    is its ranges). Without ``coverage`` they are the nearest MS1 scans in
    time, as with one MS1 scan a cycle, and as every bracket was
    until the Claude review of §1.5, when with two MS1 scans a cycle over
    300–700 and 700–1200 Th the nearer acquired none of a window at 500 Th
    and every share of the run was null. Until its second review the
    candidates were the MS1 scans with no other scan between them, so a
    cycle of MS1 scans interleaved with MS2 scans gave each its own and the
    same failure (every share ``not_acquired``)."""
    if coverage is not None and range_id is None:
        raise ValueError("brackets chosen by coverage need each MS1 scan's ranges (range_id): a cycle is its ranges")
    scan, level, rt = (np.asarray(a) for a in (scan, level, rt))
    if range_id is not None:
        # An integer id per scan, as many as the scans: fractional or NaN
        # ids were cut to equal integers (every cycle one scan), and an array
        # of another length was read in part (the Claude review of §1.5, its
        # third pass).
        range_id = np.asarray(range_id)
        if range_id.shape != scan.shape or not (np.issubdtype(range_id.dtype, np.integer)
                                                or range_id.dtype == np.bool_):  # fmt: skip
            raise ValueError(f"range_id is an integer id per scan ({scan.shape[0]} of them), not "
                             f"{range_id.dtype} of shape {range_id.shape}")  # fmt: skip
    timed = np.flatnonzero(~np.isnan(rt))
    timed = timed[np.lexsort((scan[timed], rt[timed]))]
    is_ms1 = level[timed] == 1
    ms1_at = np.flatnonzero(is_ms1)
    ms2 = np.flatnonzero(~is_ms1)
    rows = timed[ms2].astype(np.int64)
    if ms1_at.size == 0:
        none = np.full(ms2.size, -1, np.int64)
        return rows, none, none.copy()
    m = ms1_at.size
    k = np.searchsorted(ms1_at, ms2)  # MS1 positions before each MS2 scan
    has_p, has_n = k > 0, k < m
    pos = np.arange(m, dtype=np.int64)
    if coverage is None:
        start, stop = pos, pos
    else:
        # Each MS1 position's previous and next of its ranges (-1 / m for
        # none): a cycle back from position j starts after the latest
        # repeat at or before j, forward ends before the earliest at or
        # after it.
        rid = np.asarray(range_id, np.int64)[timed[ms1_at]]
        by = np.lexsort((pos, rid))
        same = np.r_[False, rid[by][1:] == rid[by][:-1]]
        prev_same = np.full(m, -1, np.int64)
        prev_same[by[same]] = by[np.flatnonzero(same) - 1]
        next_same = np.full(m, m, np.int64)
        next_same[by[np.flatnonzero(same) - 1]] = by[same]
        start = np.maximum(np.maximum.accumulate(prev_same + 1), pos - (MAX_CYCLE_MS1 - 1))
        stop = np.minimum(np.minimum.accumulate((next_same - 1)[::-1])[::-1], pos + (MAX_CYCLE_MS1 - 1))

    def choose(has, near, lo, hi, latest):
        out = np.full(ms2.size, -1, np.int64)
        out[has] = timed[ms1_at[near[has]]]
        size = hi - lo + 1
        several = has & (size > 1)
        if not several.any():
            return out
        from constellation.massspec.sweep.schedule import ragged_arange

        which_all = np.flatnonzero(several)
        # A bounded number of candidates at a time (invariant 3): a run whose
        # ranges never repeat has MAX_CYCLE_MS1 a side for every MS2 scan,
        # 127 M coverages and 4.2 GB at a million MS2 scans when all were
        # judged at once (the Claude review of §1.5, its third pass).
        ends = np.cumsum(size[which_all])
        cut = np.searchsorted(ends, np.arange(1, ends[-1] // CANDIDATE_BUDGET + 1) * CANDIDATE_BUDGET, side="left")
        for which in np.split(which_all, np.unique(cut[(cut > 0) & (cut < which_all.size)])):
            n = size[which]
            cand = ragged_arange(lo[which], n)
            at = np.repeat(np.arange(which.size), n)
            ms1_rows = timed[ms1_at[cand]].astype(np.int64)
            c = np.asarray(coverage(ms1_rows, rows[which][at]), np.float64)
            c = np.where(np.isnan(c), -1.0, c)
            best = np.full(which.size, -np.inf)
            np.maximum.at(best, at, c)
            # The largest coverage, within the tie, then the nearest in time:
            # the later before the MS2 scan, the earlier after it.
            tied = c >= best[at] - COVERAGE_SLACK
            near_first = cand if latest else -cand
            by = np.lexsort((near_first, tied, at))
            pick = by[np.r_[at[by][1:] != at[by][:-1], True]]
            out[which] = timed[ms1_at[cand[pick]]]
        return out

    kp, kn = np.maximum(k - 1, 0), np.minimum(k, m - 1)
    return (rows, choose(has_p, kp, start[kp], kp, True), choose(has_n, kn, kn, stop[kn], False))


def _range_ids(ledger) -> np.ndarray:
    """An id per scan of its acquired ranges (its scan range and the gaps
    between its ranges): equal for scans over the same ranges."""
    ids = np.zeros(ledger.n, np.int64)
    seen: dict = {}
    lo, hi = ledger.scan_lower, ledger.scan_upper
    for i in np.flatnonzero(ledger.level == 1):
        key = [lo[i], hi[i]]
        if ledger.gap_offsets is not None:
            a, b = int(ledger.gap_offsets[i]), int(ledger.gap_offsets[i + 1])
            key += [*ledger.gap_lower[a:b], *ledger.gap_upper[a:b]]
        key = tuple(None if np.isnan(v) else float(v) for v in key)
        ids[i] = seen.setdefault(key, len(seen))
    return ids


def _brackets(ledger) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`ms1_brackets` of a ledger's scans, each judged by the share of
    the MS2 scan's window it acquired (``_window_coverage``, on the axis the
    ledger's ranges are on) and its cycle by its ranges."""

    def coverage(ms1_rows, ms2_rows):
        lower, upper = ledger.lower[ms2_rows], ledger.upper[ms2_rows]
        ok = np.isfinite(lower) & np.isfinite(upper) & (upper >= lower)
        out = np.full(ms1_rows.size, np.nan)
        if ok.any():
            out[ok] = _window_coverage(ledger, ms1_rows[ok], lower[ok], upper[ok])
        return out

    return ms1_brackets(ledger.scan, ledger.level, ledger.rt, coverage=coverage, range_id=_range_ids(ledger))


def _windowed_brackets(ledger) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The MS2 scans that have window totals (a window, and a bracket), in
    acquisition order, with their brackets (:func:`_brackets`): the one
    choice of brackets the totals are made with and a plan's MS1 intervals
    widened to (:func:`with_ms1_brackets`)."""
    rows, prev, nxt = _brackets(ledger)
    lower, upper = ledger.lower[rows], ledger.upper[rows]
    keep = np.isfinite(lower) & np.isfinite(upper) & (upper >= lower) & ((prev >= 0) | (nxt >= 0))
    return rows[keep], prev[keep], nxt[keep]


def _range_extreme(values: np.ndarray, first: np.ndarray, last: np.ndarray, op) -> np.ndarray:
    """``op`` (``np.fmin`` or ``np.fmax``: NaN passed over) of ``values`` over
    each inclusive interval ``[first, last]`` (``first <= last``), by a
    sparse table: log2(n) arrays of n, each interval two lookups."""
    table = [np.asarray(values, np.float64)]
    width = 1
    while 2 * width <= values.size:
        prev = table[-1]
        table.append(op(prev[:-width], prev[width:]))
        width *= 2
    length = last - first + 1
    j = np.floor(np.log2(np.maximum(length, 1))).astype(np.int64)
    out = np.full(first.size, np.nan)
    for level in np.unique(j):
        at = j == level
        t = table[int(level)]
        out[at] = op(t[first[at]], t[last[at] - (1 << int(level)) + 1])
    return out


def with_ms1_brackets(plan, scans, *, mz_axis: str | None = None):
    """``plan`` with each query's MS1 interval widened to every MS1 scan that
    brackets an MS2 scan of its interval, so that its MS1 cells reach both
    brackets of every MS2 scan it can be matched in. Its MS2 interval, and
    so its MS2 cells, are unchanged.

    ``scans``: the run's :class:`WindowTotals` (their brackets, which is
    the way to widen a plan for them: the brackets are theirs by
    construction); or its bundle, which must number a run's scans in time
    (``bundle.require_scans``: an average's spectra are kinds of scan, and
    had brackets made of them until Codex's second review), with the m/z
    axis the totals are made on (``mz_axis``, resolved as
    :func:`window_totals` resolves it); or a ``Ledger`` of it, on that axis.
    Brackets are chosen by the share of the window each MS1 scan acquired,
    on the axis given, so a plan widened on another axis than its totals'
    can miss a bracket they name (the Claude review of §1.5, its second
    pass: a curve broke a tie, the totals took a scan outside the plan's
    MS1 interval, and the share was null)."""
    if isinstance(scans, WindowTotals):
        if mz_axis is not None:
            raise ValueError("window totals carry their own m/z axis: give no mz_axis with them")
        t = scans.table
        scan = t.column("scan").to_numpy().astype(np.int64)
        rt2 = t.column("rt").to_numpy().astype(np.float64)
        order = np.lexsort((scan, rt2))
        rt2 = rt2[order]
        prev_rt = t.column("prev_rt").fill_null(np.nan).to_numpy().astype(np.float64)[order]
        next_rt = t.column("next_rt").fill_null(np.nan).to_numpy().astype(np.float64)[order]
    else:
        if isinstance(scans, (str, Path)):
            from constellation.massspec.bundle import read_bundle_manifest, require_scans
            from constellation.massspec.sweep.engine import _scan_metadata

            bundle = Path(scans)
            require_scans(read_bundle_manifest(bundle), bundle, "MS1 brackets")
            axis = None
            if mz_axis is not None:
                from constellation.massspec.mz_axis import load_mz_axis

                axis = load_mz_axis(bundle, mz_axis)
                if axis is None:
                    raise ValueError(f"{bundle.name} has no measured m/z axis to apply")
                axis.check_level(1)
            scans = _scan_metadata(bundle, source=None, axis=axis)
        elif mz_axis is not None:
            raise ValueError("a ledger's ranges are on the axis it was made on: give no mz_axis with it")
        rows, prev, nxt = _windowed_brackets(scans)
        rt2 = scans.rt[rows]  # ascending: the rows come in acquisition order
        prev_rt = np.where(prev >= 0, scans.rt[np.maximum(prev, 0)], np.nan)
        next_rt = np.where(nxt >= 0, scans.rt[np.maximum(nxt, 0)], np.nan)
    lo, hi = plan.rt_lo.astype(np.float64), plan.rt_hi.astype(np.float64)
    # Widened from the MS1 interval the plan has (its own where it has one):
    # a union, never narrower (Codex's third review of §1.5: an interval of
    # [-10, 40] became the brackets' [0, 10]).
    have_lo, have_hi = (np.asarray(b, np.float64) for b in plan.rt_bounds(1))
    ms1_lo, ms1_hi = have_lo.copy(), have_hi.copy()
    if rt2.size:
        first = np.searchsorted(rt2, lo, side="left")
        last = np.searchsorted(rt2, hi, side="right") - 1
        has = (first <= last) & (first < rt2.size) & (last >= 0)
        la = np.clip(last, 0, rt2.size - 1)
        f = np.minimum(np.clip(first, 0, rt2.size - 1), la)
        # Every bracket's time over every MS2 scan of the interval: chosen by
        # coverage, brackets are not in time order with their MS2 scans (an
        # MS2 scan can take its cycle's later MS1 scan, the next MS2 scan the
        # earlier one), so the first and last MS2 scans' brackets are not the
        # extremes (the Claude review of §1.5, its second pass: a lone
        # peptide's share null wherever its RT interval was narrower than
        # the run). Both brackets of each scan, as Codex's fourth review of
        # §1.5 asked of the ends: a scan with no MS1 before it has its next
        # one as its earliest.
        earliest = _range_extreme(np.fmin(prev_rt, next_rt), f, la, np.fmin)
        latest = _range_extreme(np.fmax(prev_rt, next_rt), f, la, np.fmax)
        ms1_lo = np.where(has & ~np.isnan(earliest), np.fmin(have_lo, earliest), have_lo)
        ms1_hi = np.where(has & ~np.isnan(latest), np.fmax(have_hi, latest), have_hi)
    # Where the queries are looked for, not their chemistry: the plan stays
    # verified (``QueryPlan._with_where``).
    return plan._with_where(ms1_rt_lo=ms1_lo, ms1_rt_hi=ms1_hi)


# ── which points are counted ─────────────────────────────────────────


def _counted(ledger, rows: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """Whether each MS1 point (corrected m/z ``mz``, of scans ``rows``) was
    acquired: inside its scan's range and not in a gap, both on the axis
    the points are on (``Ledger.on_axis``). Until Codex's third review of
    §1.5 a point's stored m/z was recovered from its corrected one by four
    steps of a fixed point, which put a point on its scan's first m/z
    1.9e-12 Th below it, and out of the query's own (own 0, total 75)."""
    return ledger.acquired(rows, mz)


def _measured(intensity: np.ndarray) -> np.ndarray:
    """An intensity that can be summed: finite and not negative."""
    return np.isfinite(intensity) & (intensity >= 0)


# ── the window totals ─────────────────────────────────────────────────


def _check_filter(isolation) -> None:
    name = isolation.transmission.identity().get("name")
    if name != "rectangle":
        raise ValueError(f"window totals are a sum over the window, which is the transmitted MS1 under the "
                         f"rectangle filter only, not {name!r}: a smooth filter needs a weighted sum")  # fmt: skip


def _totals_key(source: str, isolation, axis_key: str | None, axis_digest: str | None) -> str:
    from constellation.core import stages

    return stages.stage_key(
        stage="window_totals", version=WINDOW_TOTALS_VERSION, rule="sum",
        transmission=isolation.transmission.identity(), mz_axis=axis_key, mz_axis_digest=axis_digest,
        run=source,
    )  # fmt: skip


_SOURCE_KEY = b"x.massspec.sweep.run"
_AXIS_KEY = b"x.massspec.sweep.mz_axis"
_AXIS_DIGEST_KEY = b"x.massspec.sweep.mz_axis_digest"
_TRANSMISSION_KEY = b"x.massspec.sweep.transmission"


def window_totals(bundle, *, isolation=None, mz_axis: str | None = None, store: bool = True,
                  block_rows: int = 1 << 20, recompute: bool = False) -> WindowTotals:  # fmt: skip
    """Every MS2 scan's window total at its bracketing MS1 scans
    (:data:`WINDOW_TOTAL_TABLE`), from the bundle's own store when it has
    them under the same key, else summed and (``store``) kept there.
    ``mz_axis`` is resolved first (``latest`` names the newest curve now),
    and the key takes the curve's values (``MzAxis.content_digest``), so a
    curve saved since, or saved again under its key with other values,
    makes another key, never the older totals. ``recompute`` sums them
    though they are kept (for measuring the sum), and keeps nothing."""
    from constellation.core import stages
    from constellation.massspec.bundle import read_bundle_manifest, require_scans
    from constellation.massspec.precursor_major import read_bundle
    from constellation.massspec.sweep.engine import _scan_metadata, run_identity, verify_run
    from constellation.massspec.sweep.isolation import Isolation

    # Absolute, so the file they are kept in is found from a worker or after
    # a change of directory (Codex's fourth review of §1.5: totals made from
    # a relative name broke a two-worker sweep run from elsewhere).
    bundle = Path(os.path.abspath(bundle))
    require_scans(read_bundle_manifest(bundle), bundle, "window totals")
    isolation = isolation or Isolation()
    _check_filter(isolation)
    axis = None
    if mz_axis is not None:
        from constellation.massspec.mz_axis import load_mz_axis

        axis = load_mz_axis(bundle, mz_axis)
        if axis is None:
            raise ValueError(f"{bundle.name} has no measured m/z axis to apply")
        axis.check_level(1)
    axis_key = None if axis is None else axis.key
    axis_digest = None if axis is None else axis.content_digest()
    unapplied = _unapplied_axis(bundle) if axis is None else None
    # The run's bytes, hashed once for the key and the totals (Codex's third
    # review of §1.5: three times, and again by every shard of a sweep), and
    # their files' stat as read, compared again once they are summed (the
    # Claude review of §1.5, its second pass: a part replaced by a new file
    # of the same bytes while they were summed passed).
    read = read_bundle(bundle)
    source = run_identity(bundle, read=read)
    key = _totals_key(source, isolation, axis_key, axis_digest)
    where = bundle / "window_totals" / key
    transmission = isolation.transmission.identity()
    if recompute:
        store = False
    elif stages.is_done(where, key):
        table = pq.read_table(where / "totals.parquet", partitioning=None)
        meta = table.schema.metadata or {}
        return _kept(WindowTotals(table, key, source=meta[_SOURCE_KEY].decode(), mz_axis=axis_key,
                                  transmission=json.loads(meta[_TRANSMISSION_KEY]), mz_axis_digest=axis_digest,
                                  axis=axis, unapplied_axis=unapplied), where / "totals.parquet")  # fmt: skip
    ledger = _scan_metadata(bundle, source=source, axis=axis)
    table = _assemble(bundle, ledger, axis, block_rows)
    # Summed from the run hashed: read again before they are kept or given
    # (Codex's fourth review of §1.5: peaks replaced between the hash and
    # the sum were kept under the first run's key, 22 over its 21).
    verify_run(bundle, source, "its window totals", read=read)
    if store and not os.access(bundle, os.W_OK):
        # A bundle one cannot write to: the totals are made and not kept.
        warnings.warn(f"{bundle} is not writable: its window totals are not kept", stacklevel=2)
        store = False
    path = None
    if store:

        def build(tmp: Path) -> None:
            pq.write_table(table.replace_schema_metadata({**WINDOW_TOTAL_TABLE.metadata,
                                                          b"x.massspec.sweep.window_totals_key": key.encode(),
                                                          _SOURCE_KEY: source.encode(),
                                                          _AXIS_KEY: (axis_key or "").encode(),
                                                          _AXIS_DIGEST_KEY: (axis_digest or "").encode(),
                                                          _TRANSMISSION_KEY: json.dumps(transmission).encode(),
                                                          b"x.massspec.sweep.isolation": json.dumps(
                                                              isolation.describe()).encode()}),
                           tmp / "totals.parquet")  # fmt: skip

        stages.stamped_build(where, key, build)
        path = where / "totals.parquet"
    return _kept(WindowTotals(table, key, source=source, mz_axis=axis_key, transmission=transmission,
                              mz_axis_digest=axis_digest, axis=axis, unapplied_axis=unapplied), path)  # fmt: skip


def _unapplied_axis(bundle: Path):
    """The newest curve ``bundle`` stores, when its MS1 branch is determined
    and it has MS1 knots, else None (a curve refused on reading, too: the
    axis is then taken as uncorrected, :data:`UNCORRECTED_AXIS_ERROR`)."""
    from constellation.massspec.mz_axis import load_mz_axis

    # Judged inside the try (the sixth pass): a curve whose parameters only
    # its methods read wrongly is refused there too, never a TypeError.
    try:
        stored = load_mz_axis(bundle)
        if stored is None or not stored.is_determined(1) or stored.knots(1)[0].size == 0:
            return None
    except (ValueError, OSError):
        return None
    return stored


def _kept(totals: WindowTotals, path: Path | None) -> WindowTotals:
    object.__setattr__(totals, "path", path)
    return totals


def _window_coverage(ledger, rows: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """The share of each window ``[lower, upper]`` that its MS1 scan (ledger
    ``rows``) acquired: the window's overlap with the scan's range, less the
    gaps between the scan's ranges, over its width (1 or 0 for a window of
    no width, by whether its m/z was acquired). A scan with no recorded
    range acquired everything."""
    lo, hi = ledger.scan_lower[rows], ledger.scan_upper[rows]
    lo = np.where(np.isnan(lo), -np.inf, lo)
    hi = np.where(np.isnan(hi), np.inf, hi)
    a, z = np.maximum(lower, lo), np.minimum(upper, hi)
    seen = np.maximum(z - a, 0.0)
    if ledger.gap_offsets is not None and rows.size:
        from constellation.massspec.sweep.schedule import ragged_arange

        # The gaps are disjoint (``gaps_from_windows`` merges the ranges), so
        # their cuts add up.
        count = ledger.gap_offsets[rows + 1] - ledger.gap_offsets[rows]
        element = np.repeat(np.arange(rows.size), count)
        gap = ragged_arange(ledger.gap_offsets[rows], count)
        cut = np.maximum(np.minimum(ledger.gap_upper[gap], z[element]) - np.maximum(ledger.gap_lower[gap], a[element]), 0.0)
        np.subtract.at(seen, element, cut)
    width = upper - lower
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(width > 0, seen / np.where(width > 0, width, 1.0), ledger.acquired(rows, lower).astype(float))
    return np.clip(share, 0.0, 1.0)


def _window_sums(bundle: Path, ledger, axis, ms1: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                 block_rows: int) -> np.ndarray:  # fmt: skip
    """The MS1 intensity counted in ``[lower, upper]`` (inclusive, the
    window's own bounds, on ``axis`` where one is given) in each MS1 scan
    (ledger rows ``ms1``): the points it acquired (module docstring) and the
    window transmits; NaN where such a point's intensity is not a
    measurement; 0 for a scan with no points."""
    from constellation.massspec.bundle import iter_scan_blocks

    total = np.zeros(ms1.size)
    if ms1.size == 0:
        return total
    order = np.argsort(ms1, kind="stable")
    by_row = ms1[order]
    for b in iter_scan_blocks(bundle, block_rows=block_rows):
        rows = ledger.scan_rows(b.scan)
        lo_at = np.searchsorted(by_row, rows, side="left")
        hi_at = np.searchsorted(by_row, rows, side="right")
        for i in np.flatnonzero(hi_at > lo_at):
            a, z = int(b.offsets[i]), int(b.offsets[i + 1])
            mz = np.asarray(b.columns["mz"][a:z], np.float64)
            intensity = np.asarray(b.columns["intensity"][a:z], np.float64)
            if axis is not None:
                mz = axis.corrected(1, mz)
            seen = _counted(ledger, np.full(mz.size, rows[i], np.int64), mz)
            by = np.argsort(mz, kind="stable")
            mz, intensity, seen = mz[by], intensity[by], seen[by]
            value = np.where(seen, intensity, 0.0)
            bad = seen & ~_measured(intensity)
            asked = order[lo_at[i]:hi_at[i]]
            first = np.searchsorted(mz, lower[asked], side="left")
            last = np.searchsorted(mz, upper[asked], side="right")
            total[asked] = [np.nan if bad[f:t].any() else value[f:t].sum() for f, t in zip(first, last)]
    return total


def _assemble(bundle: Path, ledger, axis, block_rows: int) -> pa.Table:
    """One row per MS2 scan with a window and a bracketing MS1 scan, by
    scan number: its window, its brackets and the total at each."""
    rows, prev, nxt = _windowed_brackets(ledger)
    lower, upper = ledger.lower[rows], ledger.upper[rows]
    # Both brackets' requests at once: (MS1 row, window).
    side = np.r_[prev, nxt]
    lo2, hi2 = np.r_[lower, lower], np.r_[upper, upper]
    has = side >= 0
    coverage = np.full(side.size, np.nan)
    coverage[has] = _window_coverage(ledger, side[has], lo2[has], hi2[has])
    known = has & (coverage > 0)
    total = np.full(side.size, np.nan)
    # The window's own bounds; which points of it count is the scan's
    # acquired range, judged point by point (``_counted``), gaps included.
    total[known] = _window_sums(bundle, ledger, axis, side[known], lo2[known], hi2[known], block_rows)
    p_tot, n_tot = total[: rows.size], total[rows.size :]
    p_cov, n_cov = coverage[: rows.size], coverage[rows.size :]
    prev_scan = np.where(prev >= 0, ledger.scan[np.maximum(prev, 0)], -1)
    next_scan = np.where(nxt >= 0, ledger.scan[np.maximum(nxt, 0)], -1)
    prev_rt = np.where(prev >= 0, ledger.rt[np.maximum(prev, 0)], np.nan)
    next_rt = np.where(nxt >= 0, ledger.rt[np.maximum(nxt, 0)], np.nan)

    def opt(values, invalid):
        return pa.array(values, mask=invalid)

    t = pa.table(
        {
            "scan": pa.array(ledger.scan[rows].astype(np.int32)),
            "rt": pa.array(ledger.rt[rows]),
            "isolation_lower": pa.array(lower),
            "isolation_upper": pa.array(upper),
            "prev_scan": opt(prev_scan.astype(np.int32), prev < 0),
            "next_scan": opt(next_scan.astype(np.int32), nxt < 0),
            "prev_rt": opt(prev_rt, prev < 0),
            "next_rt": opt(next_rt, nxt < 0),
            "prev_total": opt(p_tot, np.isnan(p_tot)),
            "next_total": opt(n_tot, np.isnan(n_tot)),
            "prev_coverage": opt(p_cov, np.isnan(p_cov)),
            "next_coverage": opt(n_cov, np.isnan(n_cov)),
        },
        schema=WINDOW_TOTAL_TABLE,
    )
    return t.take(pa.array(np.argsort(ledger.scan[rows], kind="stable")))


@dataclass(frozen=True)
class WindowTotals:
    """Every MS2 scan's window totals (:data:`WINDOW_TOTAL_TABLE`), sorted
    by scan, the stage key they were made under, and what they are of: the
    run (``engine.run_identity``), the resolved m/z curve (its key, None for
    none, and its values' digest) and the transmission filter. ``axis`` is
    the curve itself; ``path`` the file they are kept in, when they are.

    Sent to a worker process (a reducer holding them is sent with every
    task), totals kept in a file travel as its path and are read once per
    process, checked by their key; until Codex's third review of §1.5 each
    task carried the whole table again (842 kB for 10,000 MS2 scans, 1.56 MB
    with the arrays a lookup makes) and made its arrays again."""

    table: pa.Table
    key: str = ""
    source: str | None = None
    mz_axis: str | None = None
    transmission: dict | None = None
    mz_axis_digest: str | None = None
    axis: object | None = field(default=None, compare=False, repr=False)
    #: The curve the bundle stores, when the totals are on none
    #: (``mz_axis`` None) and it has one whose MS1 branch is determined: not
    #: applied, but an MS1 point may lie at its shift as well as where no
    #: curve moves it (:func:`co_isolation`, whose reach on none is widened
    #: by :data:`UNCORRECTED_AXIS_ERROR` either way, and with a stored curve
    #: spans its shift too). Found again by every
    #: :func:`window_totals`, so it is not in the totals' key.
    unapplied_axis: object | None = field(default=None, compare=False, repr=False)
    #: Set by :func:`window_totals` alone, so a copy with another table
    #: (``dataclasses.replace``) has none and travels whole.
    path: Path | None = field(default=None, init=False, compare=False, repr=False)

    def __getstate__(self) -> dict:
        state = {f: getattr(self, f) for f in ("key", "source", "mz_axis", "transmission", "mz_axis_digest",
                                                 "axis", "unapplied_axis", "path")}  # fmt: skip
        # Sent by its path while the file is there; whole when it is not
        # (removed, or the totals moved), so a worker never looks for it.
        state["table"] = None if self.path is not None and Path(self.path).is_file() else self.table
        if state["table"] is not None:
            state["path"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        if state["table"] is None:
            state = {**state, "table": _kept_table(Path(state["path"]), state["key"])}
        for name, value in state.items():
            object.__setattr__(self, name, value)

    def check(self, batch) -> None:
        """Refuse a batch these totals are not of: another run, which a
        join by scan number would take for this one when its scans are
        numbered alike, another m/z curve (by key or by its values: a curve
        saved again under its key), a ledger whose acquired ranges are on
        another curve, or another filter."""
        if batch.scans.source is None:
            raise ValueError("the sweep read no run identity for these window totals to be checked against: a "
                             "table of points names no run (sweep the bundle), and a sweep of a bundle reads it only "
                             "for a reducer with a true joins_by_run (sweep.engine.joins_by_run)")  # fmt: skip
        if self.source is None or self.source != batch.scans.source:
            raise ValueError("these window totals are of another run (or of none recorded) than the sweep's: "
                             "a join by scan number would take one run's windows for another's")  # fmt: skip
        if self.mz_axis != batch.settings.mz_axis:
            raise ValueError(f"these window totals are on m/z axis {self.mz_axis!r} and the sweep on "
                             f"{batch.settings.mz_axis!r}: make them on the sweep's axis")  # fmt: skip
        mine = getattr(batch.settings, "_mz_axis_digest", None)
        if self.mz_axis is not None and (self.mz_axis_digest is None or self.mz_axis_digest != mine):
            raise ValueError(f"these window totals are on another curve than the sweep's m/z axis "
                             f"{self.mz_axis!r} (its values differ: it was saved again under its key): make them "
                             "again on the curve the sweep read")  # fmt: skip
        if batch.scans.mz_axis_digest != self.mz_axis_digest:
            raise ValueError("the sweep's ledger states its acquired ranges on another m/z curve than these "
                             "window totals were made on")  # fmt: skip
        mine = batch.plan.isolation.transmission.identity()
        if self.transmission is not None and self.transmission != mine:
            raise ValueError(f"these window totals are under the filter {self.transmission} and the plan "
                             f"under {mine}")  # fmt: skip

    @property
    def _columns(self) -> dict[str, np.ndarray]:
        """The table's columns as arrays, made once per process for totals
        kept in a file (by their path and key), else once per object (every
        lookup made each one again until Codex's second review of §1.5)."""
        if self.path is not None:
            token = (str(self.path), self.key)
            found = _COLUMNS.get(token)
            if found is None:
                found = _COLUMNS[token] = _columns_of(self.table)
                while len(_COLUMNS) > _KEPT:
                    _COLUMNS.pop(next(iter(_COLUMNS)))
            return found
        found = self.__dict__.get("_own_columns")
        if found is None:
            found = _columns_of(self.table)
            object.__setattr__(self, "_own_columns", found)
        return found

    def lookup(self, scans: np.ndarray) -> dict[str, np.ndarray]:
        """The rows of MS2 ``scans``: brackets (-1 for none), their times and
        totals (NaN for none), and whether the scan has a row; only the rows
        asked are gathered."""
        c = self._columns
        have = c["scan"]
        scans = np.asarray(scans, np.int64)
        at = np.searchsorted(have, scans)
        at_c = np.minimum(at, max(have.size - 1, 0))
        found = (at < have.size) & (have[at_c] == scans) if have.size else np.zeros(scans.size, bool)
        out = {"found": found}
        for name, v in c.items():
            if name == "scan":
                continue
            fill = -1 if v.dtype.kind == "i" else np.nan
            out[name] = np.where(found, v[at_c], fill) if v.size else np.full(scans.size, fill, v.dtype)
        return out


#: Per process: totals read from their files, and their arrays, by (path,
#: key); a few runs at most.
_TABLES: dict[tuple[str, str], pa.Table] = {}
_COLUMNS: dict[tuple[str, str], dict[str, np.ndarray]] = {}
_KEPT = 4


def _kept_table(path: Path, key: str) -> pa.Table:
    """Totals kept in ``path`` under ``key``, read once per process; a file
    holding totals of another key is refused."""
    token = (str(path), key)
    found = _TABLES.get(token)
    if found is None:
        found = pq.read_table(path, partitioning=None)
        if (found.schema.metadata or {}).get(b"x.massspec.sweep.window_totals_key", b"").decode() != key:
            raise ValueError(f"{path} holds window totals of another key than {key}")
        _TABLES[token] = found
        while len(_TABLES) > _KEPT:
            _TABLES.pop(next(iter(_TABLES)))
    return found


def _columns_of(t: pa.Table) -> dict[str, np.ndarray]:
    def col(name, fill, dtype):
        return t.column(name).fill_null(fill).to_numpy().astype(dtype)

    return {"scan": col("scan", -1, np.int64),
            "prev_scan": col("prev_scan", -1, np.int64), "next_scan": col("next_scan", -1, np.int64),
            "prev_rt": col("prev_rt", np.nan, np.float64), "next_rt": col("next_rt", np.nan, np.float64),
            "prev_total": col("prev_total", np.nan, np.float64),
            "next_total": col("next_total", np.nan, np.float64),
            "prev_coverage": col("prev_coverage", np.nan, np.float64),
            "next_coverage": col("next_coverage", np.nan, np.float64)}  # fmt: skip


# ── the co-isolation share ────────────────────────────────────────────

#: A share is flagged as clipped above 1 by more than rounding: the query's
#: own points are among the total's, so only a sum's order can take it there.
_CLIP_SLACK = 1e-9


@dataclass(frozen=True)
class CoIsolation:
    """Per eligible (query, MS2 scan) pair (:func:`co_isolation`)."""

    query: np.ndarray
    row: np.ndarray
    prev_scan: np.ndarray
    next_scan: np.ndarray
    own_prev: np.ndarray
    own_next: np.ndarray
    total_prev: np.ndarray
    total_next: np.ndarray
    purity_unclipped: np.ndarray
    purity: np.ndarray
    clipped: np.ndarray
    partial: np.ndarray
    #: "both", "prev" or "next"; "not_acquired" where a bracket of
    #: positive weight acquired none of the window; "not_swept" where the
    #: query's MS1 was not swept at one; None where otherwise unknown
    #: (object array).
    status: np.ndarray
    weight_next: np.ndarray
    coverage_prev: np.ndarray
    coverage_next: np.ndarray
    complete: np.ndarray
    #: What the shares are of (:func:`co_isolation_binding`): the batch's
    #: run, MS1 matching and isolation, and its pairs by global query and
    #: scan. A consumer handed a share checks it against its own batch
    #: (Codex's third review of PR A, M2: a share of a 30 ppm sweep scored a
    #: 10 ppm batch, whose local query and row numbers it shared).
    binding: str | None = None

    def table(self, plan, scans) -> pa.Table:
        def opt(values):
            return pa.array(values, mask=np.isnan(values))

        missing = np.isnan(self.purity)
        return pa.table(
            {
                "query": pa.array(plan.global_query(self.query).astype(np.int32)),
                "scan": pa.array(scans.scan[self.row].astype(np.int32)),
                "prev_scan": pa.array(self.prev_scan.astype(np.int32), mask=self.prev_scan < 0),
                "next_scan": pa.array(self.next_scan.astype(np.int32), mask=self.next_scan < 0),
                "own_prev": opt(self.own_prev), "own_next": opt(self.own_next),
                "total_prev": opt(self.total_prev), "total_next": opt(self.total_next),
                "purity_unclipped": opt(self.purity_unclipped), "purity": opt(self.purity),
                "clipped": pa.array(self.clipped, mask=missing),
                "partial": pa.array(self.partial, mask=missing),
                "status": pa.array(list(self.status), pa.string()),
                "weight_next": opt(self.weight_next),
                "coverage_prev": opt(self.coverage_prev), "coverage_next": opt(self.coverage_next),
                "complete": pa.array(self.complete.astype(bool)),
            },
            schema=CO_ISOLATION_TABLE,
        )  # fmt: skip


#: MS1 rules whose matches name their points, so that a point matched by
#: two channels is counted once: ``sum`` and ``any`` keep no point identity.
_POINT_RULES = frozenset({"nearest", "all"})


def _member(values: np.ndarray, sorted_ids: np.ndarray) -> np.ndarray:
    """Whether each of ``values`` is one of ``sorted_ids`` (ascending,
    unique), at the cost of the two."""
    if sorted_ids.size == 0:
        return np.zeros(values.size, bool)
    at = np.minimum(np.searchsorted(sorted_ids, values), sorted_ids.size - 1)
    return sorted_ids[at] == values


def _check_unique_isotopes(iso, ch: np.ndarray, ch_query: np.ndarray) -> None:
    """Refuse a query with two channels of one (charge, isotope): which of
    them is the isotope's would be a guess, and both were counted (Codex's
    third review of §1.5: an M+6 channel relabelled M0 added its 75 to the
    query's own). Compiled plans never have one."""
    if ch.size < 2:
        return
    from constellation.massspec.sweep.schedule import order_by

    key = (ch_query, iso.precursor_charge[ch].astype(np.int64) + 128, iso.isotope[ch].astype(np.int64) + 128)
    by = order_by(*key)
    a, b, c = (x[by] for x in key)
    same = (a[1:] == a[:-1]) & (b[1:] == b[:-1]) & (c[1:] == c[:-1])
    if same.any():
        raise ValueError("a query has two MS1 channels of one charge and isotope: the co-isolation share cannot "
                         "say which is the isotope's")  # fmt: skip


#: How far an MS1 point's observed m/z can lie from its ion's, by the
#: analyzer that measured it (``Ledger.analyzer``, Thermo's filter-string
#: names): a centroid's scatter about its ion, on an axis a curve has
#: corrected or one that is right. The ion trap's 0.1 Th is about two of its
#: standard deviations on RF30 (σ ≈ 0.048 Th, measured from the spacing of
#: its MS1 isotopes, in which an offset cancels; the Claude review of §1.5,
#: its fourth pass: "about three" until then). It decides which isotopes
#: outside a window can be observed inside it (:func:`co_isolation`), never
#: wider than the match tolerance. Unrecorded analyzers (an imported
#: ``.dia``), quadrupoles and others take :data:`UNKNOWN_OBSERVATION_ERROR`,
#: the ion trap's. On an axis no curve corrects, the analyzer's error is
#: widened by :data:`UNCORRECTED_AXIS_ERROR`.
OBSERVATION_ERROR: dict[str, tuple[float, str]] = {
    "FTMS": (5.0, "ppm"),
    "TOFMS": (10.0, "ppm"),
    "ITMS": (0.1, "Da"),
}
UNKNOWN_OBSERVATION_ERROR: tuple[float, str] = (0.1, "Da")
#: How far an axis no curve corrects can read off, by analyzer, added to
#: :data:`OBSERVATION_ERROR` whenever the sweep is on no curve, whether or
#: not the bundle stores one (a stored curve, not applied, adds its shift to
#: the reach, never narrowing it: :func:`co_isolation`).
#: The ion trap's is measured: RF30's MS1 reads 0.103 to 0.153 Th low
#: (``estimate_mz_axis``; the Claude review of §1.5, its fourth pass, where
#: an uncorrected RF30 left about 84 of 1,820 complete shares counting an
#: isotope with no channel, observed inside the window, as interference).
#: No measurement supports more than the analyzer's error for an Orbitrap
#: or a TOF (an Orbitrap run's curve was too jagged to read as an offset),
#: so theirs is 0; unrecorded and other analyzers take the ion trap's
#: (:data:`UNKNOWN_UNCORRECTED_AXIS_ERROR`). Decided in the review round, for
#: the PI to confirm.
UNCORRECTED_AXIS_ERROR: dict[str, tuple[float, str]] = {
    "FTMS": (0.0, "Da"),
    "TOFMS": (0.0, "Da"),
    "ITMS": (0.15, "Da"),
}
UNKNOWN_UNCORRECTED_AXIS_ERROR: tuple[float, str] = (0.15, "Da")


def _analyzer_half(scans, bracket_rows: list[np.ndarray], mz: np.ndarray, table: dict[str, tuple[float, str]],
                   unknown: tuple[float, str]) -> np.ndarray:  # fmt: skip
    """``table``'s error at each ``mz`` (in Th), the larger of its brackets'
    (ledger rows, -1 for none or for a bracket of no weight); ``unknown``
    for an analyzer the table does not name, and where no bracket is
    given."""
    from constellation.massspec.sweep.kernel import _half

    out = np.full(mz.size, -1.0)
    names = tuple(scans.analyzers) if scans.analyzer is not None else ()
    for rows in bracket_rows:
        has = rows >= 0
        code = np.where(has, scans.analyzer[np.maximum(rows, 0)], -1) if scans.analyzer is not None else \
            np.full(mz.size, -1)  # fmt: skip
        for c in np.unique(code[has]):
            error = table.get(names[c], unknown) if c >= 0 else unknown
            at = has & (code == c)
            out[at] = np.fmax(out[at], _half(mz[at], *error))
    none = out < 0
    if none.any():
        out[none] = _half(mz[none], *unknown)
    return out


def _observed_half(scans, bracket_rows: list[np.ndarray], mz: np.ndarray) -> np.ndarray:
    """:data:`OBSERVATION_ERROR` at each ``mz`` (in Th), the larger of its
    brackets' (ledger rows, -1 for none or for a bracket of no weight);
    unknown where neither is known."""
    return _analyzer_half(scans, bracket_rows, mz, OBSERVATION_ERROR, UNKNOWN_OBSERVATION_ERROR)


def _uncorrected_half(scans, bracket_rows: list[np.ndarray], mz: np.ndarray) -> np.ndarray:
    """:data:`UNCORRECTED_AXIS_ERROR` at each ``mz`` (in Th), as
    :func:`_observed_half`."""
    return _analyzer_half(scans, bracket_rows, mz, UNCORRECTED_AXIS_ERROR, UNKNOWN_UNCORRECTED_AXIS_ERROR)


def co_isolation(batch, totals: WindowTotals, *, level: int = 2, queries: np.ndarray | None = None) -> CoIsolation:
    """The co-isolation share of every eligible (query, MS2 scan) pair of
    ``batch`` (module docstring). Needs the batch's MS1 cells at both
    brackets (a plan widened by :func:`with_ms1_brackets`), matched by a
    rule that names their points (``nearest`` or ``all``), with a channel
    for every isotope of the share's set; where a bracket or an isotope is
    missing, or the query's envelope is not known (under
    ``envelope="isotopes"``), the query's own MS1 there is unknown. Under
    ``envelope="monoisotopic"`` the share's set is M0 alone, by design. The work is the batch's
    queries' (their channels, cells and pairs), never the whole plan's."""
    from constellation.massspec.sweep.kernel import _half
    from constellation.massspec.sweep.reduce import _find_cells
    from constellation.massspec.sweep.schedule import order_by, ragged_arange

    plan = batch.plan
    if 1 not in plan.levels or plan.isotopes is None:
        raise ValueError("the co-isolation share needs the queries' MS1 isotope cells: sweep level 1 too")
    _check_filter(plan.isolation)
    totals.check(batch)
    rule = batch.settings.rule_for(1)
    if rule.name not in _POINT_RULES:
        raise ValueError(f"the co-isolation share counts each MS1 point once, which needs a rule that names "
                         f"its points (nearest or all), not {rule.name!r}")  # fmt: skip
    iso = plan.isotopes
    scans = batch.scans
    tr = batch.transmission(level, queries)
    q, r = tr.query, tr.row
    w = totals.lookup(scans.scan[r])
    n_pairs = q.size
    # The batch's queries' channels alone (each a global index into ``iso``).
    mine = np.unique(q)
    n_ch = iso.offsets[mine + 1] - iso.offsets[mine]
    ch = ragged_arange(iso.offsets[mine], n_ch)
    ch_query = np.repeat(mine, n_ch)
    charge = plan.precursor_charge[ch_query]
    if np.any((charge > 0) & (iso.precursor_charge[ch] != charge)):
        raise ValueError("the co-isolation share takes a query's isotopes at its own charge: compile MS1 "
                         "without a charge range")  # fmt: skip

    # The share's isotopes for each pair: its envelope's with share >= epsilon
    # that its window transmits (the isotopes that made it eligible).
    env = plan.isolation_envelope
    n_iso = np.diff(tr.offsets)
    pair = np.repeat(np.arange(n_pairs, dtype=np.int64), n_iso)
    k = ragged_arange(np.zeros(n_pairs, np.int64), n_iso)
    share = env.share[env.offsets[q[pair]] + k]
    _check_unique_isotopes(iso, ch, ch_query)
    shift = max(0, -int(iso.isotope[ch].min())) if ch.size else 0  # keys are non-negative
    # And those the window can transmit as observed: an isotope of share >=
    # epsilon outside the window in theory whose point can be observed
    # inside it, and is then in the total and, with a channel, the query's
    # own (the Claude review of §1.5, its second pass: a lone peptide's M+3
    # with no channel, 3 ppm beyond the bound and observed 6 ppm inside it,
    # read as interference, a share of 0.980 complete). How far a point can
    # lie from its ion is the brackets' analyzer's error (``_observed_half``),
    # never wider than the match tolerance (its channel's, or the level's
    # where it has none; with tolerances per channel, the largest of them):
    # the tolerance is how far a search looks, not how far a point lies (its
    # third pass: at an ion trap's 0.35 Da an M+3 0.2 Th beyond the window
    # made a third of RF30's exact shares unknown).
    # The bracket after weighs f = (t - t_prev) / (t_next - t_prev); a scan
    # with one bracket in the run is one-sided. Taken here, before the
    # share's isotopes, so that where a point can lie is judged by the
    # brackets the share uses alone (the Claude review of §1.5, its fourth
    # pass: an ion trap's bracket of no weight widened an Orbitrap's).
    rows_p = scans.scan_rows(w["prev_scan"])
    rows_n = scans.scan_rows(w["next_scan"])
    has_p, has_n = rows_p >= 0, rows_n >= 0
    t = scans.rt[r]
    span = w["next_rt"] - w["prev_rt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        between = np.where(span > 0, np.clip((t - w["prev_rt"]) / np.where(span > 0, span, 1.0), 0.0, 1.0), 0.5)
    f = np.where(has_p & has_n, between, np.where(has_n, 1.0, np.where(has_p, 0.0, np.nan)))
    use_p = has_p & (f < 1.0)
    use_n = has_n & (f > 0.0)
    near = (share >= plan.isolation.epsilon) & (tr.weight <= 0)
    reach_ok = np.zeros(pair.size, bool)
    if near.any():
        a_pair, a_k = pair[near], k[near]
        a_mz = env.mz[env.offsets[q[a_pair]] + a_k]
        if iso.tolerance is not None:
            a_ch = _find_cells((ch_query, iso.isotope[ch].astype(np.int64) + shift), (q[a_pair], a_k + shift))
            widest = float(np.max(iso.tolerance)) if iso.tolerance.size else 0.0
            a_tol = np.where(a_ch >= 0, iso.tolerance[ch[np.maximum(a_ch, 0)]] if ch.size else widest, widest)
            a_half = _half(a_mz, a_tol, iso.tolerance_unit)
        else:
            a_half = _half(a_mz, *batch.settings.tolerance(1))
        used = [np.where(use[a_pair], rows[a_pair], -1) for use, rows in ((use_p, rows_p), (use_n, rows_n))]
        error = _observed_half(scans, used, a_mz)
        # Where the point lies from its ion: on a curve the sweep applies,
        # the analyzer's scatter alone; on none, the analyzer's error widened
        # by how far an uncorrected axis can read off, and with a curve the
        # bundle stores, by its shift as well (observed = true + shift; the
        # rule below) (the Claude review of §1.5, its fourth pass: RF30's MS1 reads
        # 0.10–0.15 Th low, beyond the ion trap's 0.1 Th, and an M+3 0.1 to
        # 0.2 Th beyond the window, observed inside it, was the rest's in a
        # share called complete).
        # A curve stored and not applied is not trusted at face value: the
        # point may lie at the shifted position or at the uncorrected one, so
        # the reach spans both, [min(0, s) − e, max(0, s) + e] (the Claude
        # review of §1.5, its fifth pass: an Orbitrap curve of ±0.03 Th, too
        # jagged to read as an offset, moved a 5 ppm reach wholly to one side,
        # and a shift beyond the tolerance emptied it, so an M+3 observed
        # inside the window was the rest's in a share called complete).
        # The sixth pass: the uncorrected position is itself uncertain by U
        # (UNCORRECTED_AXIS_ERROR), curve or none, so the reach of a stored
        # curve is the hull of the reach without one and the shifted reach,
        # [min(−U, s) − e, max(U, s) + e]: a stored curve never narrows the
        # reach below having none (an ion-trap curve near 0 had taken ±0.25 Th
        # to ±0.1, and an M+3 the no-curve reach needed was left out).
        lo_c = hi_c = np.zeros(a_mz.size)
        if totals.mz_axis is None:
            unc = _uncorrected_half(scans, used, a_mz)
            moved = (totals.unapplied_axis.shift(1, a_mz) if totals.unapplied_axis is not None
                     else np.zeros(a_mz.size))  # fmt: skip
            lo_c, hi_c = np.minimum(-unc, moved), np.maximum(unc, moved)
        # Never empty: the uncorrected position (0) is always in it, so the
        # guard against low > high a reach about s alone needed is gone.
        low = np.maximum(-a_half, lo_c - error)
        high = np.minimum(a_half, hi_c + error)
        reach_ok[near] = (a_mz + high >= scans.lower[r[a_pair]]) & (a_mz + low <= scans.upper[r[a_pair]])
    need = (share >= plan.isolation.epsilon) & ((tr.weight > 0) | reach_ok)
    pair, k = pair[need], k[need]
    if k.size and int(k.max()) > 62:
        raise ValueError("the co-isolation share holds a query's isotopes M0 to M+62 at most")
    need_mask = np.zeros(n_pairs, np.int64)
    np.bitwise_or.at(need_mask, pair, np.left_shift(np.int64(1), k))
    found = _find_cells((ch_query, iso.isotope[ch].astype(np.int64) + shift), (q[pair], k + shift)) if pair.size \
        else np.empty(0, np.int64)  # fmt: skip
    # A pair with no isotope to count has nothing to anchor its share: a
    # query without a precursor m/z has no envelope (Codex's third review
    # of §1.5: own 0 of a total, "complete", where its channels had all of
    # it). Unknown, not 0.
    covered = need_mask != 0
    covered[pair[found < 0]] = False
    # A query whose envelope is not known (selenium, whose lightest isotope is
    # not its monoisotopic one: M0 alone, share 1, not modelled) has isotopes
    # beside M0 that no channel can be asked for, so how much of its MS1 the
    # window took is unknown (Codex's re-review of §1.3: purity 0.5, not
    # partial, from M0 alone). A plan gated on M0 alone (``envelope=
    # "monoisotopic"``) asks for M0's share by design, and is given it.
    if plan.isolation.envelope != "monoisotopic":
        covered &= env.modelled[q]
    req_pair = pair[found >= 0]
    req_ch = ch[found[found >= 0]]
    req_mz = iso.mz[req_ch]
    # One mass convention: each channel at its isotope's envelope m/z within
    # the MS1 tolerance (a supplied precursor m/z anchors the envelope, a
    # sequence the channel; Codex's second review).
    env_mz = env.mz[env.offsets[q[req_pair]] + k[found >= 0]]
    if iso.tolerance is not None:
        tol, unit = iso.tolerance[req_ch], iso.tolerance_unit
    else:
        tol, unit = batch.settings.tolerance(1)
    agrees = np.abs(req_mz - env_mz) <= _half(req_mz, tol, unit) if req_mz.size else np.ones(0, bool)
    convention = np.ones(n_pairs, bool)
    convention[req_pair[~agrees]] = False
    # The query's own points are those of the isotopes of its envelope with
    # a share of at least epsilon, each at its charge with its channel at the
    # envelope's m/z, counted by the total's own rule (acquired, and
    # transmitted at the point's m/z, wherever the isotope's theoretical m/z
    # lies): which of them the window transmits in theory (above) decides
    # only whether the share is complete. Until the Claude review of §1.5 the
    # own counted only those transmitted in theory, so an M+1 3 ppm beyond
    # the window's bound, observed 6 ppm inside it, was in the total and not
    # the own: a lone peptide's share 0.667, complete. An isotope below
    # epsilon is not the query's (Codex's second review: 75 at M+6, a share
    # of 6e-4, is interference), so its point is in the total alone.
    n_env = env.offsets[mine + 1] - env.offsets[mine]
    e_query = np.repeat(mine, n_env)
    e_k = ragged_arange(np.zeros(mine.size, np.int64), n_env)
    e_at = ragged_arange(env.offsets[mine], n_env)
    e_mz = env.mz[e_at]
    keep = (e_k <= 62) & (env.share[e_at] >= plan.isolation.epsilon)
    e_query, e_k, e_mz = e_query[keep], e_k[keep], e_mz[keep]
    e_found = _find_cells((ch_query, iso.isotope[ch].astype(np.int64) + shift), (e_query, e_k + shift)) \
        if e_k.size else np.empty(0, np.int64)  # fmt: skip
    e_has = e_found >= 0
    e_ch = ch[e_found[e_has]]
    if iso.tolerance is not None:
        e_tol, e_unit = iso.tolerance[e_ch], iso.tolerance_unit
    else:
        e_tol, e_unit = batch.settings.tolerance(1)
    e_mz_ch = iso.mz[e_ch]
    e_agrees = np.abs(e_mz_ch - e_mz[e_has]) <= _half(e_mz_ch, e_tol, e_unit) if e_ch.size else np.ones(0, bool)
    own_mask = np.zeros(mine.size, np.int64)
    np.bitwise_or.at(own_mask, np.searchsorted(mine, e_query[e_has][e_agrees]),
                     np.left_shift(np.int64(1), e_k[e_has][e_agrees]))  # fmt: skip
    own_bits = own_mask[np.searchsorted(mine, q)] if q.size else np.empty(0, np.int64)
    # The channels whose points are counted: those of the own isotopes. A
    # point matched by another channel (another charge, M-1, an isotope off
    # the envelope's mass) is not counted. (Held as the sorted ids of the
    # batch's channels, not a mask over the plan's: Codex's third review.)
    counted_ch = np.unique(e_ch[e_agrees])

    # The points matched to each query's channels, each once, with the
    # isotopes whose channels matched it (bit k for M+k; M-1 and the rest
    # below 0 are not the precursor's).
    cells = batch.cells(1, queries=mine)
    iso_of = iso.isotope[cells.channel_index].astype(np.int64)
    matched = cells.matched & (iso_of >= 0) & (iso_of <= 62) & _member(cells.channel_index, counted_ch)
    if np.any(cells.point_index[matched] < 0):
        raise ValueError("an MS1 match stands for several points: the co-isolation share needs each point")
    pq_, pr_, pp_ = cells.query[matched], cells.row[matched], cells.point_index[matched]
    bits = np.left_shift(np.int64(1), iso_of[matched])
    by = order_by(pq_, pr_, pp_) if pq_.size else np.empty(0, np.int64)
    pq_, pr_, pp_, bits = pq_[by], pr_[by], pp_[by], bits[by]
    first = np.r_[True, (pq_[1:] != pq_[:-1]) | (pr_[1:] != pr_[:-1]) | (pp_[1:] != pp_[:-1])] if pq_.size else \
        np.empty(0, bool)  # fmt: skip
    starts = np.flatnonzero(first)
    point_bits = np.bitwise_or.reduceat(bits, starts) if starts.size else np.empty(0, np.int64)
    width = max(scans.n, 1)
    point_key = pq_[first] * width + pr_[first]
    point_intensity = cells.intensity[matched][by][first]
    point_mz = cells.mz_observed[matched][by][first]
    point_row = pr_[first]
    point_seen = _counted(scans, point_row, point_mz)
    lower, upper = scans.lower[r], scans.upper[r]
    transmission = plan.isolation.transmission
    # The pairs the query's MS1 was swept in.
    eq, er = batch.eligible(1, mine)

    def own(bracket_scan: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The query's own at one bracket, whether its set was complete
        there, and whether the bracket exists."""
        bracket = scans.scan_rows(bracket_scan)
        exists = bracket >= 0
        b = np.maximum(bracket, 0)
        swept = exists & (_find_cells((eq, er), (q, b)) >= 0)
        acquired = np.ones(n_pairs, bool)
        if req_pair.size:
            acquired[req_pair[~scans.acquired(b[req_pair], req_mz)]] = False
        complete = covered & acquired & exists
        want = q * width + b
        a = np.searchsorted(point_key, want, side="left")
        n = np.where(exists, np.searchsorted(point_key, want, side="right") - a, 0)
        at = np.repeat(np.arange(n_pairs, dtype=np.int64), n)
        pt = ragged_arange(a, n)
        # Counted: of the query's own isotopes, acquired, and transmitted at
        # its own m/z, the window total's rule (it is then among the total).
        # What is not counted takes no part in the arithmetic (a NaN beside
        # the window poisoned it).
        weight = transmission.weight(lower[at], upper[at], point_mz[pt])
        count = ((point_bits[pt] & own_bits[at]) != 0) & point_seen[pt] & (weight > 0)
        at, pt, weight = at[count], pt[count], weight[count]
        value = point_intensity[pt]
        bad = np.zeros(n_pairs, bool)
        bad[at[~_measured(value)]] = True
        total = np.zeros(n_pairs)
        good = _measured(value)
        np.add.at(total, at[good], value[good] * weight[good])
        ok = swept & complete & convention & ~bad
        return np.where(ok, total, np.nan), complete, exists, swept, acquired, bad

    own_prev, complete_p, has_p, swept_p, acquired_p, bad_p = own(w["prev_scan"])
    own_next, complete_n, has_n, swept_n, acquired_n, bad_n = own(w["next_scan"])
    ok_p = ~np.isnan(own_prev) & ~np.isnan(w["prev_total"])
    ok_n = ~np.isnan(own_next) & ~np.isnan(w["next_total"])
    usable = (use_p | use_n) & (~use_p | ok_p) & (~use_n | ok_n)
    both = use_p & use_n
    with np.errstate(invalid="ignore"):
        own_t = np.where(both, own_prev + f * (own_next - own_prev), np.where(use_p, own_prev, own_next))
        tot_t = np.where(both, w["prev_total"] + f * (w["next_total"] - w["prev_total"]),
                         np.where(use_p, w["prev_total"], w["next_total"]))  # fmt: skip
    usable &= tot_t > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(usable, own_t / tot_t, np.nan)
    status = np.full(n_pairs, None, object)
    status[usable & both] = "both"
    status[usable & use_p & ~use_n] = "prev"
    status[usable & use_n & ~use_p] = "next"
    # A bracket of positive weight that acquired none of the window: the
    # share is unknown because the window was not measured, and says so (a
    # run whose MS1 scans cover none of a window is a fact of its method).
    unmeasured = (use_p & (w["prev_coverage"] == 0)) | (use_n & (w["next_coverage"] == 0))
    status[~usable & unmeasured] = "not_acquired"
    # A bracket of positive weight at which the query's MS1 was not swept:
    # its plan not widened to these totals' brackets (:func:`with_ms1_brackets`),
    # or the bracket outside the sweep's scan range. Unknown, and says why
    # (the Claude review of §1.5, its second pass: a bare null).
    unswept = (use_p & ~swept_p) | (use_n & ~swept_n)
    status[~usable & ~unmeasured & unswept] = "not_swept"
    # Every other unknown share says why too, the first of these that holds
    # (the Claude review of §1.5, its third pass: a bracket that lacked a
    # channel's m/z gave a bare null).
    reasons = (
        # No MS1 scan before or after it in the run.
        ("no_bracket", ~(has_p | has_n)),
        # No isotope to anchor its share (a query without a precursor m/z).
        ("no_isotopes", need_mask == 0),
        # An isotope it needs (transmitted, or observable inside) has no channel.
        ("no_channel", ~covered),
        # A channel off its isotope's envelope m/z.
        ("off_envelope", ~convention),
        # A bracket of positive weight did not acquire a needed channel's m/z.
        ("isotope_not_acquired", (use_p & ~acquired_p) | (use_n & ~acquired_n)),
        # A counted point, or a total, without a measured intensity.
        ("unmeasured", (use_p & (bad_p | np.isnan(w["prev_total"]))) | (use_n & (bad_n | np.isnan(w["next_total"])))),
        # Nothing transmitted at all: a total of 0.
        ("empty_window", np.ones(n_pairs, bool)),
    )
    unknown = ~usable & (status == None)  # noqa: E711 (an object array)
    for name, why in reasons:
        at = unknown & why
        status[at] = name
        unknown &= ~at
    # Partial: a total used (of positive weight) covered part of its window.
    partial = usable & ((use_p & (w["prev_coverage"] < 1.0)) | (use_n & (w["next_coverage"] < 1.0)))
    # A channel off the envelope's mass is not the isotope the share needs:
    # not complete (Codex's third review of §1.5 found it null and complete).
    complete = covered & convention & (use_p | use_n) & (~use_p | complete_p) & (~use_n | complete_n)
    return CoIsolation(query=q, row=r, prev_scan=w["prev_scan"], next_scan=w["next_scan"], own_prev=own_prev,
                       own_next=own_next, total_prev=w["prev_total"], total_next=w["next_total"],
                       purity_unclipped=raw, purity=np.minimum(raw, 1.0),
                       clipped=usable & (raw > 1.0 + _CLIP_SLACK), partial=partial, status=status, weight_next=f,
                       coverage_prev=w["prev_coverage"], coverage_next=w["next_coverage"],
                       complete=complete, binding=co_isolation_binding(batch, q, r))  # fmt: skip


def co_isolation_binding(batch, query: np.ndarray, row: np.ndarray) -> str:
    """A digest of what a batch's co-isolation shares are of: the run
    (``Ledger.source``), the MS1 tolerance, rule and any per-channel
    tolerance unit, the isolation, and the pairs by global query id and scan
    number. Two batches that agree on all of it read the same MS1 at the
    same tolerance for the same pairs; local query and row numbers, which
    repeat across sweeps, are not compared."""
    import hashlib

    plan, scans, settings = batch.plan, batch.scans, batch.settings
    iso = plan.isotopes
    tol = settings.tolerances.get(1)
    head = json.dumps({
        "run": scans.source,
        "ms1": None if tol is None else [float(tol[0]), str(tol[1])],
        "rule": settings.rule_for(1).name if tol is not None else None,
        "own_tolerance": None if iso is None or iso.tolerance is None else str(iso.tolerance_unit),
        "isolation": plan.isolation.describe(),
    }, sort_keys=True, default=str)  # fmt: skip
    h = hashlib.blake2b(head.encode(), digest_size=16)
    h.update(np.ascontiguousarray(plan.global_query(np.asarray(query, np.int64)), np.int64).tobytes())
    h.update(np.ascontiguousarray(scans.scan[np.asarray(row, np.int64)], np.int64).tobytes())
    return h.hexdigest()
