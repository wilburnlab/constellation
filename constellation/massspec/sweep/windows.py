"""The MS1 an MS2 scan's isolation window transmitted, and the share of
it that was the query's own (ladder-evidence §1.5).

An MS2 scan's window let through everything in its m/z range, the query's
precursor and whatever else was there. How much else is what a co-isolated
spectrum's score has to allow for.

One rule decides which MS1 points are counted, in the total and in the
query's own alike (Codex's second review of §1.5):

- **acquired**: the point lies inside its scan's recorded range and not in
  a gap between its ranges (``Ledger.acquired``), judged on the m/z the
  instrument stored, which the range was recorded on. Where the sweep
  corrects the m/z axis, the stored m/z is the corrected one taken back
  through the curve (to within rounding), the same function of the same
  value in both sums, so the query's own is always part of the total;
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
  signal over a fixed set of its isotopes: those of its envelope with a
  share of at least the isolation's ``epsilon`` that the window transmits
  (the isotopes that made the pair eligible). It is the points matched to
  its channels for those isotopes, each counted **once** however many
  channels matched it, by the rule above. It is known at a bracket only
  where the query has a channel for every isotope of the set, each channel
  at the envelope's m/z within the MS1 tolerance (a supplied precursor m/z
  and a sequence-derived channel can disagree) and acquired by the
  bracket (``Ledger.acquired`` at the channel's m/z, as the cell view
  judges a cell), and the query's MS1 was swept there; otherwise null.
  Channels for other isotopes (more of the envelope, an M-1) are ignored,
  so reporting more channels never changes the share. A query's MS1 cells
  reach both brackets of every MS2 scan it is eligible in when its plan is
  widened by :func:`with_ms1_brackets`, which moves its MS1 interval only.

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
from dataclasses import dataclass, field, replace
from functools import cached_property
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
WINDOW_TOTALS_VERSION = 4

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
        # with no weight, or the run's only one); null where unknown.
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


def ms1_brackets(scan, level, rt) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every MS2 scan (level > 1, with a time): its row, and the rows of
    the last MS1 scan before it and the first after it in acquisition order
    (by time, then scan number), -1 where there is none."""
    scan, level, rt = (np.asarray(a) for a in (scan, level, rt))
    timed = np.flatnonzero(~np.isnan(rt))
    timed = timed[np.lexsort((scan[timed], rt[timed]))]
    is_ms1 = level[timed] == 1
    ms1_at = np.flatnonzero(is_ms1)
    ms2 = np.flatnonzero(~is_ms1)
    k = np.searchsorted(ms1_at, ms2)
    prev = np.where(k > 0, timed[ms1_at[np.maximum(k - 1, 0)]] if ms1_at.size else -1, -1)
    nxt = np.where(k < ms1_at.size, timed[ms1_at[np.minimum(k, max(ms1_at.size - 1, 0))]] if ms1_at.size else -1, -1)
    return timed[ms2].astype(np.int64), prev.astype(np.int64), nxt.astype(np.int64)


def with_ms1_brackets(plan, ledger):
    """``plan`` with each query's MS1 interval widened to the MS1 scans that
    bracket the first and last MS2 scans of its interval, so that its MS1
    cells reach both brackets of every MS2 scan it can be matched in. Its
    MS2 interval, and so its MS2 cells, are unchanged. ``ledger``: the
    run's scans (a ``Ledger``), or its bundle, which must number a run's
    scans in time (``bundle.require_scans``: an average's spectra are kinds
    of scan, and had brackets made of them until Codex's second review)."""
    if isinstance(ledger, (str, Path)):
        from constellation.massspec.bundle import read_bundle_manifest, require_scans
        from constellation.massspec.sweep.engine import _scan_metadata

        bundle = Path(ledger)
        require_scans(read_bundle_manifest(bundle), bundle, "MS1 brackets")
        ledger = _scan_metadata(bundle)
    rows, prev, nxt = ms1_brackets(ledger.scan, ledger.level, ledger.rt)
    lo, hi = plan.rt_lo.astype(np.float64), plan.rt_hi.astype(np.float64)
    ms1_lo, ms1_hi = lo.copy(), hi.copy()
    if rows.size:
        rt2 = ledger.rt[rows]  # ascending: the rows come in acquisition order
        prev_rt = np.where(prev >= 0, ledger.rt[np.maximum(prev, 0)], np.nan)
        next_rt = np.where(nxt >= 0, ledger.rt[np.maximum(nxt, 0)], np.nan)
        first = np.searchsorted(rt2, lo, side="left")
        last = np.searchsorted(rt2, hi, side="right") - 1
        has = (first <= last) & (first < rt2.size) & (last >= 0)
        f, la = np.minimum(first, rt2.size - 1), np.maximum(last, 0)
        ms1_lo = np.where(has & ~np.isnan(prev_rt[f]), np.fmin(lo, prev_rt[f]), lo)
        ms1_hi = np.where(has & ~np.isnan(next_rt[la]), np.fmax(hi, next_rt[la]), hi)
    return replace(plan, ms1_rt_lo=ms1_lo, ms1_rt_hi=ms1_hi)


# ── which points are counted ─────────────────────────────────────────


def _stored_mz(axis, mz: np.ndarray) -> np.ndarray:
    """The m/z the instrument stored for a point of corrected MS1 m/z
    ``mz``: itself without a curve; with one, the curve's correction taken
    back by a fixed point (``s = c + shift(s)``; the shift is interpolated
    between knots and changes slowly, so a few steps reach rounding). The
    one function both sums judge acquisition by."""
    mz = np.asarray(mz, np.float64)
    if axis is None or mz.size == 0:
        return mz
    stored = mz.copy()
    for _ in range(4):
        stored = mz + axis.shift(1, stored)
    return stored


def _counted(ledger, rows: np.ndarray, mz: np.ndarray, axis) -> np.ndarray:
    """Whether each MS1 point (corrected m/z ``mz``, of scans ``rows``) was
    acquired: its stored m/z inside its scan's range and not in a gap."""
    return ledger.acquired(rows, _stored_mz(axis, mz))


def _measured(intensity: np.ndarray) -> np.ndarray:
    """An intensity that can be summed: finite and not negative."""
    return np.isfinite(intensity) & (intensity >= 0)


# ── the window totals ─────────────────────────────────────────────────


def _check_filter(isolation) -> None:
    name = isolation.transmission.identity().get("name")
    if name != "rectangle":
        raise ValueError(f"window totals are a sum over the window, which is the transmitted MS1 under the "
                         f"rectangle filter only, not {name!r}: a smooth filter needs a weighted sum")  # fmt: skip


def _totals_key(bundle: Path, isolation, axis_key: str | None, axis_digest: str | None) -> str:
    from constellation.core import stages
    from constellation.massspec.sweep.engine import run_identity

    return stages.stage_key(
        stage="window_totals", version=WINDOW_TOTALS_VERSION, rule="sum",
        transmission=isolation.transmission.identity(), mz_axis=axis_key, mz_axis_digest=axis_digest,
        run=run_identity(bundle),
    )  # fmt: skip


_SOURCE_KEY = b"x.massspec.sweep.run"
_AXIS_KEY = b"x.massspec.sweep.mz_axis"
_AXIS_DIGEST_KEY = b"x.massspec.sweep.mz_axis_digest"
_TRANSMISSION_KEY = b"x.massspec.sweep.transmission"


def window_totals(bundle, *, isolation=None, mz_axis: str | None = None, store: bool = True,
                  block_rows: int = 1 << 20) -> WindowTotals:  # fmt: skip
    """Every MS2 scan's window total at its bracketing MS1 scans
    (:data:`WINDOW_TOTAL_TABLE`), from the bundle's own store when it has
    them under the same key, else summed and (``store``) kept there.
    ``mz_axis`` is resolved first (``latest`` names the newest curve now),
    and the key takes the curve's values (``MzAxis.content_digest``), so a
    curve saved since, or saved again under its key with other values,
    makes another key, never the older totals."""
    from constellation.core import stages
    from constellation.massspec.bundle import read_bundle_manifest, require_scans
    from constellation.massspec.sweep.engine import _scan_metadata, run_identity
    from constellation.massspec.sweep.isolation import Isolation

    bundle = Path(bundle)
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
    key = _totals_key(bundle, isolation, axis_key, axis_digest)
    where = bundle / "window_totals" / key
    transmission = isolation.transmission.identity()
    if stages.is_done(where, key):
        table = pq.read_table(where / "totals.parquet")
        meta = table.schema.metadata or {}
        return WindowTotals(table, key, source=meta[_SOURCE_KEY].decode(), mz_axis=axis_key,
                            transmission=json.loads(meta[_TRANSMISSION_KEY]), mz_axis_digest=axis_digest,
                            axis=axis)  # fmt: skip
    ledger = _scan_metadata(bundle)
    table = _assemble(bundle, ledger, axis, block_rows)
    source = run_identity(bundle)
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
    return WindowTotals(table, key, source=source, mz_axis=axis_key, transmission=transmission,
                        mz_axis_digest=axis_digest, axis=axis)  # fmt: skip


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
            seen = _counted(ledger, np.full(mz.size, rows[i], np.int64), mz, axis)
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
    rows, prev, nxt = ms1_brackets(ledger.scan, ledger.level, ledger.rt)
    lower, upper = ledger.lower[rows], ledger.upper[rows]
    keep = np.isfinite(lower) & np.isfinite(upper) & (upper >= lower) & ((prev >= 0) | (nxt >= 0))
    rows, prev, nxt, lower, upper = rows[keep], prev[keep], nxt[keep], lower[keep], upper[keep]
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
    the curve itself, which the share needs to judge a point's stored m/z
    as the totals did."""

    table: pa.Table
    key: str = ""
    source: str | None = None
    mz_axis: str | None = None
    transmission: dict | None = None
    mz_axis_digest: str | None = None
    axis: object | None = field(default=None, compare=False, repr=False)

    def check(self, batch) -> None:
        """Refuse a batch these totals are not of: another run, which a
        join by scan number would take for this one when its scans are
        numbered alike, another m/z curve (by key or by its values: a curve
        saved again under its key), or another filter."""
        if self.source is None or batch.scans.source is None or self.source != batch.scans.source:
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
        if self.mz_axis is not None and self.axis is None:
            raise ValueError("these window totals do not hold their m/z curve: make them with window_totals()")
        mine = batch.plan.isolation.transmission.identity()
        if self.transmission is not None and self.transmission != mine:
            raise ValueError(f"these window totals are under the filter {self.transmission} and the plan "
                             f"under {mine}")  # fmt: skip

    @cached_property
    def _columns(self) -> dict[str, np.ndarray]:
        """The table's columns as arrays, made once (every lookup made each
        one again until Codex's second review of §1.5)."""
        t = self.table

        def col(name, fill, dtype):
            return t.column(name).fill_null(fill).to_numpy().astype(dtype)

        return {"scan": col("scan", -1, np.int64),
                "prev_scan": col("prev_scan", -1, np.int64), "next_scan": col("next_scan", -1, np.int64),
                "prev_rt": col("prev_rt", np.nan, np.float64), "next_rt": col("next_rt", np.nan, np.float64),
                "prev_total": col("prev_total", np.nan, np.float64),
                "next_total": col("next_total", np.nan, np.float64),
                "prev_coverage": col("prev_coverage", np.nan, np.float64),
                "next_coverage": col("next_coverage", np.nan, np.float64)}  # fmt: skip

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
    #: "both", "prev" or "next", None where unknown (object array).
    status: np.ndarray
    weight_next: np.ndarray
    coverage_prev: np.ndarray
    coverage_next: np.ndarray
    complete: np.ndarray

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


def co_isolation(batch, totals: WindowTotals, *, level: int = 2, queries: np.ndarray | None = None) -> CoIsolation:
    """The co-isolation share of every eligible (query, MS2 scan) pair of
    ``batch`` (module docstring). Needs the batch's MS1 cells at both
    brackets (a plan widened by :func:`with_ms1_brackets`), matched by a
    rule that names their points (``nearest`` or ``all``), with a channel
    for every isotope of the share's set; where a bracket or an isotope is
    missing, the query's own MS1 there is unknown. The work is the batch's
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
    need = (share >= plan.isolation.epsilon) & (tr.weight > 0)
    pair, k = pair[need], k[need]
    if k.size and int(k.max()) > 62:
        raise ValueError("the co-isolation share holds a query's isotopes M0 to M+62 at most")
    need_mask = np.zeros(n_pairs, np.int64)
    np.bitwise_or.at(need_mask, pair, np.left_shift(np.int64(1), k))
    shift = max(0, -int(iso.isotope[ch].min())) if ch.size else 0  # keys are non-negative
    found = _find_cells((ch_query, iso.isotope[ch].astype(np.int64) + shift), (q[pair], k + shift)) if pair.size \
        else np.empty(0, np.int64)  # fmt: skip
    covered = np.ones(n_pairs, bool)
    covered[pair[found < 0]] = False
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

    # The points matched to each query's channels, each once, with the
    # isotopes whose channels matched it (bit k for M+k; M-1 and the rest
    # below 0 are not the precursor's).
    cells = batch.cells(1, queries=mine)
    iso_of = iso.isotope[cells.channel_index].astype(np.int64)
    matched = cells.matched & (iso_of >= 0) & (iso_of <= 62)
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
    point_seen = _counted(scans, point_row, point_mz, totals.axis)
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
        # Counted: of the share's isotopes, acquired, and transmitted at its
        # own m/z (it is then among the window's total). What is not counted
        # takes no part in the arithmetic (a NaN beside the window poisoned it).
        weight = transmission.weight(lower[at], upper[at], point_mz[pt])
        count = ((point_bits[pt] & need_mask[at]) != 0) & point_seen[pt] & (weight > 0)
        at, pt, weight = at[count], pt[count], weight[count]
        value = point_intensity[pt]
        bad = np.zeros(n_pairs, bool)
        bad[at[~_measured(value)]] = True
        total = np.zeros(n_pairs)
        good = _measured(value)
        np.add.at(total, at[good], value[good] * weight[good])
        ok = swept & complete & convention & ~bad
        return np.where(ok, total, np.nan), complete, exists

    own_prev, complete_p, has_p = own(w["prev_scan"])
    own_next, complete_n, has_n = own(w["next_scan"])
    # The bracket after weighs f = (t - t_prev) / (t_next - t_prev); a scan
    # with one bracket in the run is one-sided.
    t = scans.rt[r]
    span = w["next_rt"] - w["prev_rt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        between = np.where(span > 0, np.clip((t - w["prev_rt"]) / np.where(span > 0, span, 1.0), 0.0, 1.0), 0.5)
    f = np.where(has_p & has_n, between, np.where(has_n, 1.0, np.where(has_p, 0.0, np.nan)))
    use_p = has_p & (f < 1.0)
    use_n = has_n & (f > 0.0)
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
    # Partial: a total used (of positive weight) covered part of its window.
    partial = usable & ((use_p & (w["prev_coverage"] < 1.0)) | (use_n & (w["next_coverage"] < 1.0)))
    complete = covered & (use_p | use_n) & (~use_p | complete_p) & (~use_n | complete_n)
    return CoIsolation(query=q, row=r, prev_scan=w["prev_scan"], next_scan=w["next_scan"], own_prev=own_prev,
                       own_next=own_next, total_prev=w["prev_total"], total_next=w["next_total"],
                       purity_unclipped=raw, purity=np.minimum(raw, 1.0),
                       clipped=usable & (raw > 1.0 + _CLIP_SLACK), partial=partial, status=status, weight_next=f,
                       coverage_prev=w["prev_coverage"], coverage_next=w["next_coverage"],
                       complete=complete)  # fmt: skip
