"""The MS1 an MS2 scan's isolation window transmitted, and the share of
it that was the query's own (ladder-evidence §1.5).

An MS2 scan's window let through everything in its m/z range, the query's
precursor and whatever else was there. How much else is what a co-isolated
spectrum's score has to allow for.

- **The window totals** (:func:`window_totals`): for every MS2 scan, the
  MS1 intensity inside its isolation window, inclusive at both of the
  window's own bounds, in the two MS1 scans that bracket it (the last MS1
  scan before it and the first after it, in acquisition order), on the m/z
  axis a search names. With the rectangle filter that sum is the MS1 the
  window transmitted; a smooth filter would need a weighted sum and is
  refused until one is added. Each total records the share of the window's
  width its MS1 scan acquired (``coverage``: its scan range less the gaps
  between its ranges); a total over part of a window is the MS1 of that
  part, and null only where the scan acquired none of it. A run whose MS1
  stops short of its outermost windows (RF30's MS1 ends at 1200 Th and its
  top window at 1200.8 in every cycle) keeps those windows' totals, marked
  as partial. They depend on no search query, so they are
  kept beside the bundle under a stage key of its bytes, the filter and
  the resolved m/z axis (``<bundle>/window_totals/<key>/``) and reused by
  every search of it, and they carry the run, the axis and the filter they
  were made under: :func:`co_isolation` refuses totals of another run, axis
  or filter, which a join by scan number cannot see.
- **The co-isolation share** ("purity", :func:`co_isolation`): for an
  eligible (query, MS2 scan) pair, the query's own transmitted MS1 over the
  window total, both taken at the **same bracketing scans** (joined by
  scan number, never through a query's own scan axis, which loses a flank
  at its interval's edge), each interpolated in retention time to the MS2
  scan, and then divided: between 1/1 and 0/99 the midpoint is 0.01, not
  the 0.5 of interpolated ratios. The query's own is the precursor's
  signal, not its reporting channels: every point matched to one of its
  isotope channels (M0 and above, at its charge; a diagnostic M-1 is not
  its signal) counted **once**, however many channels matched it, and only
  if the point's own m/z lies in the window, so that it is part of the
  total it is divided by. It is known at a bracket only where the query
  has a channel, acquired there, for every isotope of its envelope the
  window transmits with a share of at least the isolation's ``epsilon``
  (the isotopes that made the pair eligible); otherwise it is null, never
  a share of the isotopes it happened to report. A query's MS1 cells reach
  both brackets of every MS2 scan it is eligible in when its plan is
  widened by :func:`with_ms1_brackets`, which moves its MS1 interval only.
  A share whose total covered part of its window is ``partial``: the MS1
  outside the acquired part is unseen, so the share is an upper bound (the
  query's own isotopes are all inside it, or the share is unknown).

Until Codex's review of §1.5 the totals were a sweep of one MS1 channel
per MS2 scan at the window's centre with its half-width as the channel's
tolerance, which cannot hold a window's bounds exactly in floating point
(401.3 came back as 401.29999999999995), and the share was the sum of
I_k T_k over the reporting channels at the channel's m/z: an isolated M+3
was 0, an M-1 channel's interference was the query's own, and two channels
matching one point counted it twice.

The totals are joined to a search's pairs by MS2 scan number and to its
MS1 cells by the bracketing scans' numbers; they are not written into the
ledger, which a search shares with sweeps that never ask for them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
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
WINDOW_TOTALS_VERSION = 3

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
        # The MS1 intensity summed over the window at each; null where the
        # scan acquired none of it.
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
        # The query's own transmitted MS1 (Σ I_k·T_k) and the window's total
        # at each bracket; null where unknown.
        pa.field("own_prev", pa.float64(), nullable=True),
        pa.field("own_next", pa.float64(), nullable=True),
        pa.field("total_prev", pa.float64(), nullable=True),
        pa.field("total_next", pa.float64(), nullable=True),
        # Both interpolated to the MS2 scan, then divided; null without MS1.
        pa.field("purity_unclipped", pa.float64(), nullable=True),
        pa.field("purity", pa.float64(), nullable=True),
        pa.field("clipped", pa.bool_(), nullable=True),
        # A total used covered only part of its window: the share is an upper bound.
        pa.field("partial", pa.bool_(), nullable=True),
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
    run's scans (a ``Ledger``), or its bundle."""
    if isinstance(ledger, (str, Path)):
        from constellation.massspec.sweep.engine import _scan_metadata

        ledger = _scan_metadata(Path(ledger))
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


# ── the window totals ─────────────────────────────────────────────────


def _check_filter(isolation) -> None:
    name = isolation.transmission.identity().get("name")
    if name != "rectangle":
        raise ValueError(f"window totals are a sum over the window, which is the transmitted MS1 under the "
                         f"rectangle filter only, not {name!r}: a smooth filter needs a weighted sum")  # fmt: skip


def _totals_key(bundle: Path, isolation, axis_key: str | None) -> str:
    from constellation.core import stages
    from constellation.massspec.bundle import peak_paths
    from constellation.massspec.precursor_major import content_digest

    return stages.stage_key(
        stage="window_totals", version=WINDOW_TOTALS_VERSION, rule="sum",
        transmission=isolation.transmission.identity(), mz_axis=axis_key,
        peaks=[[p.name, content_digest(p)] for p in peak_paths(bundle)],
        scan_metadata=content_digest(bundle / "scan_metadata.parquet"),
    )  # fmt: skip


_SOURCE_KEY = b"x.massspec.sweep.run"
_AXIS_KEY = b"x.massspec.sweep.mz_axis"
_TRANSMISSION_KEY = b"x.massspec.sweep.transmission"


def window_totals(bundle, *, isolation=None, mz_axis: str | None = None, store: bool = True,
                  block_rows: int = 1 << 20) -> WindowTotals:  # fmt: skip
    """Every MS2 scan's window total at its bracketing MS1 scans
    (:data:`WINDOW_TOTAL_TABLE`), from the bundle's own store when it has
    them under the same key, else summed and (``store``) kept there.
    ``mz_axis`` is resolved first (``latest`` names the newest curve now),
    so a curve saved since makes another key, never the older totals."""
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
    key = _totals_key(bundle, isolation, axis_key)
    where = bundle / "window_totals" / key
    transmission = isolation.transmission.identity()
    if stages.is_done(where, key):
        table = pq.read_table(where / "totals.parquet")
        meta = table.schema.metadata or {}
        return WindowTotals(table, key, source=meta[_SOURCE_KEY].decode(), mz_axis=axis_key,
                            transmission=json.loads(meta[_TRANSMISSION_KEY]))  # fmt: skip
    ledger = _scan_metadata(bundle)
    table = _assemble(bundle, ledger, axis, block_rows)
    source = run_identity(bundle)
    if store:

        def build(tmp: Path) -> None:
            pq.write_table(table.replace_schema_metadata({**WINDOW_TOTAL_TABLE.metadata,
                                                          b"x.massspec.sweep.window_totals_key": key.encode(),
                                                          _SOURCE_KEY: source.encode(),
                                                          _AXIS_KEY: (axis_key or "").encode(),
                                                          _TRANSMISSION_KEY: json.dumps(transmission).encode(),
                                                          b"x.massspec.sweep.isolation": json.dumps(
                                                              isolation.describe()).encode()}),
                           tmp / "totals.parquet")  # fmt: skip

        stages.stamped_build(where, key, build)
    return WindowTotals(table, key, source=source, mz_axis=axis_key, transmission=transmission)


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
    """The MS1 intensity in ``[lower, upper]`` (inclusive, the window's own
    bounds) in each MS1 scan (ledger rows ``ms1``), its points on ``axis``
    where one is given; 0 for a scan with no points."""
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
            by = np.argsort(mz, kind="stable")
            mz, intensity = mz[by], intensity[by]
            asked = order[lo_at[i]:hi_at[i]]
            first = np.searchsorted(mz, lower[asked], side="left")
            last = np.searchsorted(mz, upper[asked], side="right")
            total[asked] = [intensity[f:t].sum() for f, t in zip(first, last)]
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
    # Summed over the acquired part only: a point stored outside its scan's
    # range is not of the part the coverage measures.
    in_lo = np.fmax(lo2, ledger.scan_lower[np.maximum(side, 0)])
    in_hi = np.fmin(hi2, ledger.scan_upper[np.maximum(side, 0)])
    total[known] = _window_sums(bundle, ledger, axis, side[known], in_lo[known], in_hi[known], block_rows)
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
    run (``engine.run_identity``), the resolved m/z axis (None for none)
    and the transmission filter."""

    table: pa.Table
    key: str = ""
    source: str | None = None
    mz_axis: str | None = None
    transmission: dict | None = None

    def check(self, batch) -> None:
        """Refuse a batch these totals are not of: another run, which a
        join by scan number would take for this one when its scans are
        numbered alike, another m/z axis, or another filter."""
        if self.source is None or batch.scans.source is None or self.source != batch.scans.source:
            raise ValueError("these window totals are of another run (or of none recorded) than the sweep's: "
                             "a join by scan number would take one run's windows for another's")  # fmt: skip
        if self.mz_axis != batch.settings.mz_axis:
            raise ValueError(f"these window totals are on m/z axis {self.mz_axis!r} and the sweep on "
                             f"{batch.settings.mz_axis!r}: make them on the sweep's axis")  # fmt: skip
        mine = batch.plan.isolation.transmission.identity()
        if self.transmission is not None and self.transmission != mine:
            raise ValueError(f"these window totals are under the filter {self.transmission} and the plan "
                             f"under {mine}")  # fmt: skip

    def lookup(self, scans: np.ndarray) -> dict[str, np.ndarray]:
        """The rows of MS2 ``scans``: brackets (-1 for none), their times and
        totals (NaN for none), and whether the scan has a row."""
        t = self.table
        have = t.column("scan").to_numpy().astype(np.int64)
        scans = np.asarray(scans, np.int64)
        at = np.searchsorted(have, scans)
        at_c = np.minimum(at, max(have.size - 1, 0))
        found = (at < have.size) & (have[at_c] == scans) if have.size else np.zeros(scans.size, bool)

        def col(name, fill, dtype):
            v = t.column(name).fill_null(fill).to_numpy().astype(dtype)
            return np.where(found, v[at_c] if v.size else fill, fill)

        return {"found": found, "prev_scan": col("prev_scan", -1, np.int64), "next_scan": col("next_scan", -1, np.int64),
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
    for every isotope a window transmits; where a bracket or an isotope is
    missing, the query's own MS1 there is unknown."""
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
    counts = iso.counts()
    ch_query = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    ch_ordinal = ragged_arange(np.zeros(counts.size, np.int64), counts)
    charge = plan.precursor_charge[ch_query]
    if np.any((charge > 0) & (iso.precursor_charge != charge)):
        raise ValueError("the co-isolation share takes a query's isotopes at its own charge: compile MS1 "
                         "without a charge range")  # fmt: skip
    scans = batch.scans
    tr = batch.transmission(level, queries)
    q, r = tr.query, tr.row
    w = totals.lookup(scans.scan[r])

    # The isotopes each pair's window transmits that made it eligible, and
    # the query's channel for each (-1 where it has none).
    env = plan.isolation_envelope
    n_iso = np.diff(tr.offsets)
    pair = np.repeat(np.arange(q.size, dtype=np.int64), n_iso)
    k = ragged_arange(np.zeros(q.size, np.int64), n_iso)
    share = env.share[env.offsets[q[pair]] + k]
    need = (share >= plan.isolation.epsilon) & (tr.weight > 0)
    pair, k = pair[need], k[need]
    shift = max(0, -int(iso.isotope.min())) if iso.isotope.size else 0  # keys are non-negative
    found = _find_cells((ch_query, iso.isotope.astype(np.int64) + shift), (q[pair], k + shift)) if pair.size else \
        np.empty(0, np.int64)  # fmt: skip
    covered = np.ones(q.size, bool)
    covered[pair[found < 0]] = False
    pair, ordinal = pair[found >= 0], ch_ordinal[np.maximum(found[found >= 0], 0)]

    cells = batch.cells(1, queries=queries)
    have = (cells.query, cells.row, cells.channel)
    # The points matched to the query's isotope channels, M0 and above, each once.
    mine = cells.matched & (iso.isotope[cells.channel_index] >= 0)
    if np.any(cells.point_index[mine] < 0):
        raise ValueError("an MS1 match stands for several points: the co-isolation share needs each point")
    pq_, pr_, pp_ = cells.query[mine], cells.row[mine], cells.point_index[mine]
    by = order_by(pq_, pr_, pp_) if pq_.size else np.empty(0, np.int64)
    pq_, pr_, pp_ = pq_[by], pr_[by], pp_[by]
    first = np.r_[True, (pq_[1:] != pq_[:-1]) | (pr_[1:] != pr_[:-1]) | (pp_[1:] != pp_[:-1])] if pq_.size else \
        np.empty(0, bool)  # fmt: skip
    point_key = pq_[first] * max(scans.n, 1) + pr_[first]
    point_intensity = cells.intensity[mine][by][first]
    point_mz = cells.mz_observed[mine][by][first]
    lower, upper = scans.lower[r], scans.upper[r]
    transmission = plan.isolation.transmission

    def own(bracket_scan: np.ndarray) -> np.ndarray:
        bracket = scans.scan_rows(bracket_scan)
        # Known: every transmitted isotope has a channel, and each was acquired there.
        ok = covered & (bracket >= 0)
        if pair.size:
            cell = _find_cells(have, (q[pair], np.maximum(bracket[pair], 0), ordinal))
            ok[pair[(cell < 0) | (bracket[pair] < 0)]] = False
        want = q * max(scans.n, 1) + np.maximum(bracket, 0)
        a = np.searchsorted(point_key, want, side="left")
        n = np.where(bracket >= 0, np.searchsorted(point_key, want, side="right") - a, 0)
        at = np.repeat(np.arange(q.size, dtype=np.int64), n)
        pt = ragged_arange(a, n)
        # A point counts where the window transmits its own m/z: it is then
        # among the window's total.
        weight = transmission.weight(lower[at], upper[at], point_mz[pt])
        total = np.zeros(q.size)
        np.add.at(total, at, point_intensity[pt] * weight)
        return np.where(ok, total, np.nan)

    own_prev, own_next = own(w["prev_scan"]), own(w["next_scan"])
    t = scans.rt[r]
    ok_p = ~np.isnan(own_prev) & ~np.isnan(w["prev_total"])
    ok_n = ~np.isnan(own_next) & ~np.isnan(w["next_total"])
    span = w["next_rt"] - w["prev_rt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(ok_p & ok_n & (span > 0), (t - w["prev_rt"]) / span, 0.0)
    f = np.clip(f, 0.0, 1.0)
    own_t = np.where(ok_p & ok_n, own_prev + f * (own_next - own_prev), np.where(ok_p, own_prev, own_next))
    tot_t = np.where(ok_p & ok_n, w["prev_total"] + f * (w["next_total"] - w["prev_total"]),
                     np.where(ok_p, w["prev_total"], w["next_total"]))  # fmt: skip
    usable = (ok_p | ok_n) & (tot_t > 0)
    # A total used that covered part of its window makes the share an upper bound.
    partial = (ok_p & (w["prev_coverage"] < 1.0)) | (ok_n & (w["next_coverage"] < 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(usable, own_t / tot_t, np.nan)
    return CoIsolation(query=q, row=r, prev_scan=w["prev_scan"], next_scan=w["next_scan"], own_prev=own_prev,
                       own_next=own_next, total_prev=w["prev_total"], total_next=w["next_total"],
                       purity_unclipped=raw, purity=np.minimum(raw, 1.0),
                       clipped=usable & (raw > 1.0 + _CLIP_SLACK), partial=usable & partial)  # fmt: skip
