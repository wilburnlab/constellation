"""After the sweep: a bucket of queries with everything matched for them.

The sweep's map reads scans and writes matches; once it is done, each
query's matches are complete, whichever scans (and workers) they came
from, and a :class:`Reducer` turns a :class:`QueryBatch` of them into one
table or several. This is the hook the scorer plugs into. What a reducer
reads: :meth:`QueryBatch.cells`, every cell a query could have matched in
(its channels in each scan it was eligible for and that acquired them)
with what matched there, each channel's identity and abundance, and each
scan's time, TIC and injection time; :meth:`QueryBatch.dense`, the same
cells as padded ``[queries, scans, channels]`` tensors with masks, each
MS2 scan linked to its parent MS1 scan (``sweep.dense``);
:meth:`QueryBatch.eligible` for the (scan, query) pairs alone, from the
same schedule the map used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.sweep.evidence import Decision, Evidence
from constellation.massspec.sweep.shadows import Shadows
from constellation.massspec.sweep.header import HeaderMatch, header_match
from constellation.massspec.sweep.queries import Channels, QueryPlan
from constellation.massspec.sweep.schedule import (
    WindowIndex,
    eligible_pairs,
    order_by,
    pair_eligible,
    ragged_arange,
    window_index,
)
from constellation.massspec.sweep.schemas import (
    SWEEP_CELL_TABLE,
    SWEEP_MATCH_TABLE,
    SWEEP_QUERY_SUMMARY_TABLE,
    SWEEP_SCAN_TABLE,
)

if TYPE_CHECKING:
    from constellation.massspec.sweep.engine import SweepSettings

__all__ = ["Cells", "FragmentationMode", "Transmission", "Ledger", "Matches", "QueryBatch", "Reducer",
           "QuerySummaryReducer", "FLOOR_NONE", "FLOOR_RECORDED", "FLOOR_MAP", "encode_strings",
           "gaps_from_windows"]

#: Where a scan's floor came from (``Ledger.floor_source``).
FLOOR_NONE, FLOOR_RECORDED, FLOOR_MAP = 0, 1, 2


class FragmentationMode(NamedTuple):
    """How a scan's fragments were made and measured: the mass analyzer, the
    primary activation and the collision energy rounded to a whole number
    (half up). A ladder model is fitted per mode (ladder-evidence plan
    §1.1); the prototype parsed it from the file name."""

    analyzer: str
    activation: str
    energy: int


def encode_strings(values: pa.Array | pa.ChunkedArray) -> tuple[np.ndarray, tuple[str, ...]]:
    """A string column as int16 codes into its sorted distinct values (-1
    for null), the way the ledger holds a scan's centroider, analyzer and
    activation."""
    vocabulary = tuple(sorted(v for v in pc.unique(values).to_pylist() if v is not None))
    codes = pc.index_in(values, value_set=pa.array(vocabulary, pa.string())).fill_null(-1)
    return np.asarray(codes.to_numpy(zero_copy_only=False), np.int16).reshape(len(values)), vocabulary


def _decode(codes: np.ndarray, vocabulary: tuple[str, ...]) -> pa.Array:
    return pa.array([vocabulary[c] if c >= 0 else None for c in codes.tolist()], pa.string())


def gaps_from_windows(windows: list) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """``Ledger`` gaps (offsets, lower, upper) from each scan's list of
    ``(lower, upper)`` ranges (None, or a list of one, for a scan of one
    range): None offsets when no scan has several. A gap is what no range
    covers between the lowest and the highest: the ranges are merged first
    (by the highest upper bound so far), so a range inside another makes no
    gap (Codex's third review of §1.5: [-2, 5], [-1, 1], [6, 8] made a gap
    from 1 to 6 and a coverage of 0.5 where it was 0.9). The gaps are
    disjoint and in order."""
    if not any(w is not None and len(w) > 1 for w in windows):
        return None, np.empty(0), np.empty(0)
    offsets = [0]
    lower: list[float] = []
    upper: list[float] = []
    for w in windows:
        if w is not None and len(w) > 1:
            ranges = sorted((float(r["lower"] if isinstance(r, dict) else r[0]),
                             float(r["upper"] if isinstance(r, dict) else r[1])) for r in w)  # fmt: skip
            reach = ranges[0][1]
            for lo, hi in ranges[1:]:
                if lo > reach:
                    lower.append(reach)
                    upper.append(lo)
                reach = max(reach, hi)
        offsets.append(len(lower))
    return np.asarray(offsets, np.int64), np.asarray(lower, np.float64), np.asarray(upper, np.float64)

#: The run a ledger's table is of (``Ledger.source``), in its schema metadata.
RUN_KEY = b"x.massspec.sweep.run"
#: The m/z curve a ledger's acquired ranges are on (``Ledger.mz_axis_digest``).
AXIS_DIGEST_KEY = b"x.massspec.sweep.ledger_mz_axis_digest"

#: The steepest a curve's shift may rise between knots, in Th per Th, for
#: its correction to keep the order of m/z values (``Ledger.on_axis``): a
#: measured curve moves by hundredths of a Th over tens of Th.
_STEEPEST_SHIFT = 0.5


@dataclass(frozen=True)
class Ledger:
    """The scans the sweep read, in stored order, those without points included."""

    scan: np.ndarray  # int64
    level: np.ndarray  # int8
    rt: np.ndarray  # float64
    #: The isolation bounds (NaN without): for a Thermo scan the window the
    #: instrument isolated, ``target + offset ± width / 2``, with the scan
    #: event's width and its isolation offset applied
    #: (``readers.thermo._scans``); for a ``.dia`` import the file's bounds.
    #: The 2026-12-24 survey of two real DIA runs (Orbitrap and Stellar)
    #: found every offset 0 and every window centred on ``precursor_mz``.
    lower: np.ndarray  # float64
    upper: np.ndarray
    n_points: np.ndarray  # int64
    #: Each scan's total ion current and ion injection time (ms), NaN where
    #: the bundle records none (and for a table of points).
    tic: np.ndarray | None = None
    iit: np.ndarray | None = None
    #: Each scan's acquired m/z range (``scan_window_lower/upper`` of the
    #: bundle's scan metadata), NaN where it records none: a channel outside
    #: it was never measured, which is not the same as measured and empty.
    scan_lower: np.ndarray | None = None
    scan_upper: np.ndarray | None = None
    #: The ledger row of the scan one level down each scan was taken from
    #: (``acquisition_structure.parent_scans``), -1 for none.
    parent: np.ndarray | None = None
    #: How many points the bundle holds for each scan (scan metadata's
    #: ``peak_count``), -1 where it does not say; and whether the sweep read
    #: the scan (inside its ``scan_range`` / ``rt_range``). A scan read and
    #: holding no points was measured and found nothing, so it is a slot of
    #: zeros on its queries' axes; one not read is no slot (review V3).
    peak_count: np.ndarray | None = None
    read: np.ndarray | None = None
    #: Which injection times were estimated, not recorded
    #: (``acquisition_structure.impute_injection_times``).
    iit_imputed: np.ndarray | None = None
    #: Each scan's lowest stored intensity (NaN unknown), and where it came
    #: from: :data:`FLOOR_NONE`, :data:`FLOOR_RECORDED` (scan metadata's
    #: ``intensity_floor``) or :data:`FLOOR_MAP` (found by the map in the
    #: points it read whole).
    floor: np.ndarray | None = None
    floor_source: np.ndarray | None = None
    #: What made each scan's peaks, as a code into ``centroiders`` (-1 not
    #: recorded): scan metadata's ``centroider``.
    centroider: np.ndarray | None = None
    centroiders: tuple[str, ...] = ()
    #: The gaps of scans acquired over several ranges, ragged: scan ``i``'s
    #: gaps are ``gap_lower/upper[gap_offsets[i]:gap_offsets[i + 1]]``, open
    #: intervals between its ranges (None when no scan has several).
    gap_offsets: np.ndarray | None = None
    gap_lower: np.ndarray | None = None
    gap_upper: np.ndarray | None = None
    #: The scan's description from its header (scan metadata's columns of
    #: the same names; ladder-evidence plan §1.1). ``analyzer`` and
    #: ``activation`` are codes into ``analyzers`` / ``activations`` (-1 not
    #: recorded: MS1 has no activation, a ``.dia`` import neither);
    #: ``collision_energy`` NaN where not recorded.
    analyzer: np.ndarray | None = None
    analyzers: tuple[str, ...] = ()
    activation: np.ndarray | None = None
    activations: tuple[str, ...] = ()
    collision_energy: np.ndarray | None = None
    #: ``precursor_mz`` is what the bundle stores: the instrument's
    #: monoisotopic m/z where it assigned one, else the isolation target (a
    #: ``.dia`` import's is always the target). ``monoisotopic_mz`` is the
    #: assignment alone (scan metadata's ``monoisotopic_mz_override``), NaN
    #: where the instrument made none, so anything judged against the
    #: instrument's assignment is unknown there, not false.
    #: ``precursor_charge`` is 0 where none is recorded. Both are the
    #: header's as recorded; whether they are an assignment is
    #: ``dependent``'s to say (:meth:`assignment`): an Orbitrap DIA method
    #: records its default charge state on every MS2 scan.
    precursor_mz: np.ndarray | None = None
    precursor_charge: np.ndarray | None = None
    monoisotopic_mz: np.ndarray | None = None
    #: Whether the instrument chose the scan's precursor from data (1, a
    #: data-dependent scan), the method fixed it (0: a DIA window, an MS1
    #: scan) or nothing says (-1: an imported ``.dia``, a bundle with no
    #: filter strings): scan by scan, from the scan event or filter string,
    #: never from a test of the whole run.
    dependent: np.ndarray | None = None
    #: The run the scans are of (``engine.run_identity``: its scan metadata's
    #: bytes and its peak parts), so that something made of one run (window
    #: totals) is never joined to another's by scan number; None for a
    #: table of points.
    source: str | None = None
    #: The m/z curve (``MzAxis.content_digest``) the acquired ranges
    #: (``scan_lower`` / ``scan_upper`` and the gaps) are on, None for the
    #: m/z the instrument stored (:meth:`on_axis`).
    mz_axis_digest: str | None = None
    #: Built on first use: each level's WindowIndex (eligibility is
    #: decided on it at every call, so it is built once, not regrouped).
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("tic", "iit", "scan_lower", "scan_upper"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.full(self.scan.size, np.nan))
        if self.parent is None:
            object.__setattr__(self, "parent", np.full(self.scan.size, -1, np.int64))
        if self.peak_count is None:
            object.__setattr__(self, "peak_count", np.full(self.scan.size, -1, np.int64))
        if self.read is None:
            object.__setattr__(self, "read", np.ones(self.scan.size, bool))
        if self.iit_imputed is None:
            object.__setattr__(self, "iit_imputed", np.zeros(self.scan.size, bool))
        if self.floor is None:
            object.__setattr__(self, "floor", np.full(self.scan.size, np.nan))
        if self.floor_source is None:
            source = np.where(np.isnan(self.floor), FLOOR_NONE, FLOOR_RECORDED).astype(np.int8)
            object.__setattr__(self, "floor_source", source)
        for name in ("centroider", "analyzer", "activation"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.full(self.scan.size, -1, np.int16))
        for name in ("collision_energy", "precursor_mz", "monoisotopic_mz"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.full(self.scan.size, np.nan))
        if self.precursor_charge is None:
            object.__setattr__(self, "precursor_charge", np.zeros(self.scan.size, np.int8))
        if self.dependent is None:
            object.__setattr__(self, "dependent", np.full(self.scan.size, -1, np.int8))

    def assignment(self) -> np.ndarray:
        """Whether each scan's header names its precursor: 1 where the
        scan was data-dependent and records a charge or a monoisotopic m/z
        (the instrument's assignment), -1 where it records one and nothing
        says whether the scan was data-dependent (unknown, not false), 0
        otherwise (a scan the method fixed, whatever its header carries,
        or one recording neither)."""
        recorded = (self.precursor_charge > 0) | np.isfinite(self.monoisotopic_mz)
        return np.where(recorded, np.where(self.dependent < 0, -1, (self.dependent > 0).astype(np.int8)), 0).astype(np.int8)

    def assigned_charge(self) -> np.ndarray:
        """The precursor charge where the header assigns one (:meth:`assignment`
        1), else 0."""
        return np.where(self.assignment() == 1, self.precursor_charge, 0).astype(np.int8)

    def assigned_monoisotopic_mz(self) -> np.ndarray:
        """The instrument's monoisotopic m/z where the header assigns one
        (:meth:`assignment` 1), else NaN."""
        return np.where(self.assignment() == 1, self.monoisotopic_mz, np.nan)

    def fragmentation_modes(self) -> tuple[np.ndarray, tuple[FragmentationMode, ...]]:
        """Each scan's :class:`FragmentationMode` as an int32 code into the
        sorted modes returned with it: -1 for an MS1 scan and for one whose
        analyzer, activation or collision energy is not recorded (a ``.dia``
        import records none of them)."""
        found = self._cache.get("modes")
        if found is not None:
            return found
        known = (self.level >= 2) & (self.analyzer >= 0) & (self.activation >= 0) & np.isfinite(self.collision_energy)
        energy = np.floor(np.where(known, self.collision_energy, 0.0) + 0.5).astype(np.int64)
        modes = sorted({FragmentationMode(self.analyzers[a], self.activations[c], int(e))
                        for a, c, e in zip(self.analyzer[known], self.activation[known], energy[known], strict=True)})  # fmt: skip
        index = {m: i for i, m in enumerate(modes)}
        codes = np.full(self.n, -1, np.int32)
        rows = np.flatnonzero(known)
        codes[rows] = [index[FragmentationMode(self.analyzers[self.analyzer[r]], self.activations[self.activation[r]],
                                               int(energy[r]))] for r in rows]  # fmt: skip
        found = (codes, tuple(modes))
        self._cache["modes"] = found
        return found

    def one_analyzer(self, level: int, where: str) -> str | None:
        """The one mass analyzer of the scans read at ``level``, None when
        none records one. A run that measures a level with several analyzers
        (an ion trap and an Orbitrap) is refused: a tolerance, and a ladder
        model, belong to one analyzer, and keying them by analyzer waits on
        the global-extraction plan's GE-3. So is a run where only some
        scans say which analyzer they used."""
        at = (self.level == level) & self.read
        codes = np.unique(self.analyzer[at])
        named = [self.analyzers[c] for c in codes if c >= 0]
        if len(named) > 1:
            raise ValueError(f"{where}: MS{level} was measured with several analyzers ({', '.join(named)}); "
                             f"split the run by analyzer first.")  # fmt: skip
        if named and codes[0] < 0:
            raise ValueError(f"{where}: some MS{level} scans record their analyzer ({named[0]}) and some do not.")
        return named[0] if named else None

    @property
    def range_known(self) -> np.ndarray:
        """Whether each scan records the m/z range it acquired (one that
        does not counts as having acquired every m/z)."""
        return ~(np.isnan(self.scan_lower) | np.isnan(self.scan_upper))

    def fill_floor(self, rows: np.ndarray, floor: np.ndarray) -> None:
        """Floors the map found (``FLOOR_MAP``) for scans with none recorded."""
        rows = np.asarray(rows, np.int64)
        todo = self.floor_source[rows] == FLOOR_NONE
        self.floor[rows[todo]] = np.asarray(floor, np.float64)[todo]
        self.floor_source[rows[todo]] = FLOOR_MAP

    def in_gap(self, rows: np.ndarray, mz: np.ndarray) -> np.ndarray:
        """Whether each m/z falls between two of its scan's (``rows``)
        acquired ranges: never measured, though inside the envelope."""
        rows = np.asarray(rows, np.int64)
        mz = np.asarray(mz, np.float64)
        out = np.zeros(mz.shape, bool)
        if self.gap_offsets is None or mz.size == 0:
            return out
        flat_rows = np.broadcast_to(rows, mz.shape).reshape(-1)
        flat_mz = mz.reshape(-1)
        count = self.gap_offsets[flat_rows + 1] - self.gap_offsets[flat_rows]
        has = np.flatnonzero(count > 0)
        if has.size == 0:
            return out
        n = count[has]
        element = np.repeat(has, n)
        gap = np.repeat(self.gap_offsets[flat_rows[has]], n) + ragged_arange(np.zeros(has.size, np.int64), n)
        inside = (flat_mz[element] > self.gap_lower[gap]) & (flat_mz[element] < self.gap_upper[gap])
        hit = np.zeros(flat_mz.size, bool)
        np.logical_or.at(hit, element[inside], True)
        return hit.reshape(mz.shape)

    @property
    def present(self) -> np.ndarray:
        """Each scan can be a slot: it has points, or it was read and holds
        none (an empty scan, a measured zero). Until 2026-11-11 only scans
        with points were, so an empty scan was a gap in every trace and an
        MS2 slot whose parent was empty had none."""
        return (self.n_points > 0) | (self.read & (self.peak_count == 0))

    @property
    def n(self) -> int:
        return int(self.scan.size)

    def window_index(self, level: int) -> WindowIndex:
        """The level's scans that can be slots (:attr:`present`) and have a
        time, by isolation window (MS1 as one unbounded window). Keyed by
        the points the map has recorded, so an index is never used before
        they are all in."""
        present = self.present
        key = ("windows", int(level), int(self.n_points.sum()), int(present.sum()), self.n)
        found = self._cache.get(key)
        if found is None:
            found = window_index(self.scan, self.level, self.rt, self.lower, self.upper, present,
                                 int(level), gate=level > 1)  # fmt: skip
            self._cache[key] = found
        return found

    def _by_scan(self) -> np.ndarray:
        """The ledger rows sorted by scan number, built once (every search
        by scan number sorted the whole ledger again; review V7)."""
        found = self._cache.get("by_scan")
        if found is None:
            found = np.argsort(self.scan, kind="stable")
            self._cache["by_scan"] = found
        return found

    def scan_rows(self, scans: np.ndarray) -> np.ndarray:
        """Ledger row of each scan number, -1 for one not in the ledger or
        negative (no scan)."""
        scans = np.asarray(scans, dtype=np.int64)
        by = self._by_scan()
        pos = np.searchsorted(self.scan[by], scans)
        at = by[np.minimum(pos, max(by.size - 1, 0))] if by.size else np.zeros(scans.size, np.int64)
        found = (scans >= 0) & (pos < by.size) & (self.scan[at] == scans) if by.size else np.zeros(scans.size, bool)
        return np.where(found, at, -1).astype(np.int64)

    def order(self) -> np.ndarray:
        """Each scan's rank by (retention time, scan number): the order a
        query's rows come in."""
        found = self._cache.get("order")
        if found is None:
            found = np.empty(self.n, dtype=np.int64)
            found[np.lexsort((self.scan, self.rt))] = np.arange(self.n, dtype=np.int64)
            found.setflags(write=False)
            self._cache["order"] = found
        return found

    def rows_of(self, scans: np.ndarray) -> np.ndarray:
        """Ledger rows of scan numbers (all of which must be in it)."""
        by = self._by_scan()
        return by[np.searchsorted(self.scan[by], scans)]

    def table(self) -> pa.Table:
        parent = np.where(self.parent >= 0, self.scan[np.maximum(self.parent, 0)], -1) if self.n else self.parent
        table = pa.table(
            {
                "scan": pa.array(self.scan.astype(np.int32)),
                "level": pa.array(self.level.astype(np.int8)),
                "rt": pa.array(self.rt),
                "isolation_lower": pa.array(self.lower, mask=np.isnan(self.lower)),
                "isolation_upper": pa.array(self.upper, mask=np.isnan(self.upper)),
                "n_points": pa.array(self.n_points.astype(np.int32)),
                "tic": pa.array(self.tic, mask=np.isnan(self.tic)),
                "iit": pa.array(self.iit, mask=np.isnan(self.iit)),
                "scan_window_lower": pa.array(self.scan_lower, mask=np.isnan(self.scan_lower)),
                "scan_window_upper": pa.array(self.scan_upper, mask=np.isnan(self.scan_upper)),
                "parent_scan": pa.array(parent.astype(np.int32), mask=parent < 0),
                "peak_count": pa.array(self.peak_count.astype(np.int64), mask=self.peak_count < 0),
                "read": pa.array(self.read.astype(bool)),
                "iit_imputed": pa.array(self.iit_imputed.astype(bool)),
                "intensity_floor": pa.array(self.floor, mask=np.isnan(self.floor)),
                "floor_source": pa.array(self.floor_source.astype(np.int8)),
                "centroider": _decode(self.centroider, self.centroiders),
                "scan_windows": self._windows_column(),
                "analyzer": _decode(self.analyzer, self.analyzers),
                "activation_type": _decode(self.activation, self.activations),
                "collision_energy": pa.array(self.collision_energy.astype(np.float32),
                                             mask=np.isnan(self.collision_energy)),
                "precursor_mz": pa.array(self.precursor_mz, mask=np.isnan(self.precursor_mz)),
                "precursor_charge": pa.array(self.precursor_charge.astype(np.int8), mask=self.precursor_charge <= 0),
                "monoisotopic_mz_override": pa.array(self.monoisotopic_mz, mask=np.isnan(self.monoisotopic_mz)),
                "dependent": pa.array(self.dependent > 0, mask=self.dependent < 0),
            },
            schema=SWEEP_SCAN_TABLE,
        )
        meta = dict(table.schema.metadata or {})
        if self.source is not None:
            meta[RUN_KEY] = self.source.encode()
        if self.mz_axis_digest is not None:
            meta[AXIS_DIGEST_KEY] = self.mz_axis_digest.encode()
        return table.replace_schema_metadata(meta)

    def _windows_column(self) -> pa.Array:
        """Each scan's ranges when it has several (null otherwise), from its
        envelope and gaps."""
        windows_type = SWEEP_SCAN_TABLE.field("scan_windows").type
        if self.gap_offsets is None:
            return pa.nulls(self.n, windows_type)
        out = []
        for i in range(self.n):
            a, b = int(self.gap_offsets[i]), int(self.gap_offsets[i + 1])
            if a == b:
                out.append(None)
                continue
            edges = [self.scan_lower[i], *np.ravel(np.stack([self.gap_lower[a:b], self.gap_upper[a:b]], 1)),
                     self.scan_upper[i]]  # fmt: skip
            out.append([{"lower": float(lo), "upper": float(hi)} for lo, hi in zip(edges[0::2], edges[1::2])])
        return pa.array(out, windows_type)

    def on_axis(self, axis) -> Ledger:
        """This ledger with its scans' acquired ranges (the scan range and
        the gaps between ranges) taken through ``axis``'s correction at each
        scan's level, so that a corrected point, a theoretical channel and
        a shadow position are judged against the range on the axis they are
        on (Codex's third review of §1.5: coverage, channels and shadows
        were judged corrected against stored bounds, and a point's stored
        m/z recovered from its corrected one by a fixed point that lost a
        point on a bound by 1.9e-12 Th). A level whose curve is undetermined
        keeps its stored ranges (a sweep refuses to correct it). The curve
        must keep the order of m/z values (its shift rising by less than
        half a Th per Th), so a corrected point lies inside a corrected range
        exactly where its stored m/z lies inside the stored one, up to a
        tie within one floating step of a bound; and the point and the bound
        go through the same arithmetic, so a point on a bound stays on it.
        The ranges recorded are those of the ledger given, never corrected
        twice."""
        if self.mz_axis_digest is not None:
            raise ValueError("this ledger's acquired ranges are already on an m/z axis")
        levels = [int(lv) for lv in np.unique(self.level) if axis.is_determined(int(lv))]
        for lv in levels:
            xs, ys = axis.knots(lv)
            xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
            # Every knot is a finite m/z and shift (``MzAxis`` refuses another
            # where it is made; Codex's fourth review of §1.5 found one of NaN
            # read as acquiring everything and counting nothing).
            if xs.size > 1:
                with np.errstate(divide="ignore", invalid="ignore"):
                    slope = np.diff(ys) / np.diff(xs)
                if not (np.all(np.diff(xs) > 0) and np.all(np.isfinite(slope)) and np.all(slope < _STEEPEST_SHIFT)):
                    raise ValueError(f"m/z axis {axis.key!r}: its MS{lv} curve does not keep the order of m/z values "
                                     f"(knots out of order, or a shift rising by {_STEEPEST_SHIFT} Th per Th or more)")  # fmt: skip
        # In float64 whatever they were given in: a float32 bound kept its
        # dtype, and corrected in it lay below the corrected point it was
        # recorded at (an integer one lost its fraction, 464 for 464.997;
        # Codex's fourth review of §1.5).
        lower, upper = (np.array(v, np.float64) for v in (self.scan_lower, self.scan_upper))
        gap_lower = None if self.gap_lower is None else np.array(self.gap_lower, np.float64)
        gap_upper = None if self.gap_upper is None else np.array(self.gap_upper, np.float64)
        gap_level = (np.repeat(self.level, np.diff(self.gap_offsets)) if self.gap_offsets is not None
                     else np.empty(0, self.level.dtype))  # fmt: skip
        for lv in levels:
            at = self.level == lv
            for values in (lower, upper):
                known = at & ~np.isnan(values)
                values[known] = axis.corrected(lv, values[known])
            if self.gap_offsets is not None:
                g = gap_level == lv
                gap_lower[g] = axis.corrected(lv, gap_lower[g])
                gap_upper[g] = axis.corrected(lv, gap_upper[g])
        out = replace(self, scan_lower=lower, scan_upper=upper, gap_lower=gap_lower, gap_upper=gap_upper,
                      mz_axis_digest=axis.content_digest(), _cache={})  # fmt: skip
        return out

    def acquired(self, rows: np.ndarray, mz: np.ndarray) -> np.ndarray:
        """Whether each m/z lies inside its scan's (ledger ``rows``)
        acquired range, inclusive, and not between two of its ranges; a
        scan with no recorded range counts as having acquired everything
        (:attr:`range_known` says which do). An m/z that is not finite was
        acquired nowhere (no comparison with it is true, so it passed for
        acquired, and a channel of NaN m/z had 40 of 40 shadow positions
        exposed and none hit: the Claude review of §1.5)."""
        lo, hi = self.scan_lower[rows], self.scan_upper[rows]
        inside = np.isfinite(mz) & ~((mz < lo) | (mz > hi))
        if self.gap_offsets is not None:
            inside &= ~self.in_gap(rows, mz)
        return inside


_MATCH_FIELDS = ("query", "level", "scan", "channel", "point_index", "mz", "intensity", "n_points")
#: A point feature's column in a table of matches (``sweep.features``).
FEATURE_PREFIX = "feature_"


@dataclass(frozen=True)
class Matches:
    """Matched cells, one row per (cell, point). ``channel`` is the channel's
    position among its query's channels of the level's kind; ``point_index``
    the point's position in its scan's stored order, -1 when a rule
    aggregated several. ``features`` holds the point features the sweep
    carries (``SweepSettings.point_features``), float64 per match, NaN
    where the match's level carries none or a rule aggregated."""

    query: np.ndarray  # int64
    level: np.ndarray  # int8
    scan: np.ndarray  # int64
    channel: np.ndarray  # int64
    point_index: np.ndarray  # int64
    mz: np.ndarray  # float64
    intensity: np.ndarray  # float64
    n_points: np.ndarray  # int64
    features: Mapping[str, np.ndarray] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.query.size)

    @classmethod
    def empty(cls) -> Matches:
        i, f = np.empty(0, np.int64), np.empty(0, np.float64)
        return cls(i, np.empty(0, np.int8), i, i, i, f, f, i)

    @classmethod
    def concat(cls, parts: list[Matches]) -> Matches:
        """The parts one after another; a feature some part lacks is NaN
        there (matches of a level that carries none)."""
        parts = [p for p in parts if p.n]
        if not parts:
            return cls.empty()
        if len(parts) == 1:
            return parts[0]
        names = _feature_names(parts)
        features = {name: np.concatenate([p.feature(name) for p in parts]) for name in names}
        return cls(*(np.concatenate([getattr(p, f) for p in parts]) for f in _MATCH_FIELDS), features=features)

    def feature(self, name: str) -> np.ndarray:
        """A feature's values, NaN throughout when it is not held."""
        return self.features[name] if name in self.features else np.full(self.n, np.nan)

    def with_features(self, names: Sequence[str]) -> Matches:
        """These matches holding exactly ``names``, in that order (NaN for
        one not held): what a reducer gets whichever levels matched and
        whether the sweep ran in memory or on disk (Codex's review B3)."""
        if tuple(self.features) == tuple(names):
            return self
        return replace(self, features={name: self.feature(name) for name in names})

    def take(self, idx: np.ndarray) -> Matches:
        return Matches(*(getattr(self, f)[idx] for f in _MATCH_FIELDS),
                       features={k: v[idx] for k, v in self.features.items()})  # fmt: skip

    def sorted(self, scan_order: np.ndarray) -> Matches:
        """Sorted by (query, level, scan order, channel, point); ``scan_order``
        is each match's scan's rank."""
        by = order_by(self.query, self.level, scan_order, self.channel, self.point_index)
        return self.take(by)

    def table(self, features: Sequence[str] = ()) -> pa.Table:
        """As ``SWEEP_MATCH_TABLE``, then a nullable float64 column
        ``feature_<name>`` for each of ``features``, in that order, and
        each other feature held (null where none): runs written with one
        sweep's whole set of features have one schema whichever levels they
        hold (until Codex's review A1 the features held came first, so a
        run's columns were in the order its own matches gave them)."""
        names = [*features, *(n for n in self.features if n not in features)]
        schema = SWEEP_MATCH_TABLE
        for name in names:
            schema = schema.append(pa.field(FEATURE_PREFIX + name, pa.float64(), nullable=True))
        columns = {
            "query": pa.array(self.query.astype(np.int32)),
            "level": pa.array(self.level.astype(np.int8)),
            "scan": pa.array(self.scan.astype(np.int32)),
            "channel": pa.array(self.channel.astype(np.int32)),
            "point_index": pa.array(self.point_index.astype(np.int32), mask=self.point_index < 0),
            "mz_observed": pa.array(self.mz),
            "intensity": pa.array(self.intensity),
            "n_points": pa.array(self.n_points.astype(np.int32)),
        }
        for name in names:
            values = self.feature(name)
            columns[FEATURE_PREFIX + name] = pa.array(values, pa.float64(), mask=np.isnan(values))
        return pa.table(columns, schema=schema)

    @classmethod
    def from_table(cls, t: pa.Table) -> Matches:
        def col(name, dtype, fill=None):
            c = t.column(name)
            if fill is not None:
                c = c.fill_null(fill)
            return c.to_numpy().astype(dtype)

        return cls(
            query=col("query", np.int64),
            level=col("level", np.int8),
            scan=col("scan", np.int64),
            channel=col("channel", np.int64),
            point_index=col("point_index", np.int64, -1),
            mz=col("mz_observed", np.float64),
            intensity=col("intensity", np.float64),
            n_points=col("n_points", np.int64),
            features={name[len(FEATURE_PREFIX):]: col(name, np.float64, np.nan)
                      for name in t.column_names if name.startswith(FEATURE_PREFIX)},  # fmt: skip
        )


def _feature_names(parts: Sequence[Matches]) -> list[str]:
    """The features any of ``parts`` holds, in first-seen order."""
    names: list[str] = []
    for p in parts:
        names += [n for n in p.features if n not in names]
    return names


def _eligible_ranges(plan: QueryPlan, s: Ledger, level: int, queries: np.ndarray):
    """The (scan, query) pairs ``level`` could match ``queries`` in, as
    ranges: the level's ledger rows by window and (retention time, scan)
    (:meth:`Ledger.window_index`), and for each (window, query) pair its
    query, the first of those rows inside its interval and how many are.
    A query with an assigned scan (fragments) has that one row or none.
    So the pairs are never built as a queries × scans product: what is
    built is only what is eligible, and counting needs nothing built at
    all. Until 2026-11-07 the windows were regrouped at every call, which
    cost windows × scans (5.4 s a call on a 100,000-scan DDA run).

    The interval test is :func:`pair_eligible`'s, inclusive at both ends
    (bounds are never NaN; a scan without a time is not in the index)."""
    channels = plan.channels_for_level(level)
    if channels is None or queries.size == 0:
        return
    # The queries' own counts, not the plan's (a batch's cost is its own).
    queries = queries[channels.offsets[queries + 1] > channels.offsets[queries]]
    index = s.window_index(level)
    fragments = level > 1
    assigned = plan.assigned_scan if fragments else None
    # Each query's assigned scan as a ledger row, looked up for the pairs
    # that need it (the whole plan's were, for every batch, until Codex's
    # third review of §1.5).
    scan_rows = (lambda qs: s.scan_rows(plan.assigned_scan[qs])) if fragments else None
    rt_lo, rt_hi = plan.rt_bounds(level)
    q, start, count = eligible_pairs(index, queries, plan.isolation_points if fragments else None, rt_lo,
                                     rt_hi, assigned, gate=fragments, isolation=plan.isolation,
                                     scan_rows=scan_rows)  # fmt: skip
    if q.size:
        yield q, index.rows, start, count


#: The most (window, query) pairs :func:`eligible_counts` builds at once.
PAIR_BUDGET = 1 << 22


def eligible_counts(plan: QueryPlan, s: Ledger, level: int, queries: np.ndarray) -> np.ndarray:
    """Per query of ``queries`` (ascending), how many (scan, query) pairs
    ``level`` could match it in, without building them. The (window,
    query) pairs the count is made from are built for chunks of queries of
    at most about :data:`PAIR_BUDGET` pairs: on a DDA run every scan is a
    window of its own, and building them for every query at once was
    killed at 10.3 GB (until 2026-11-09)."""
    out = np.zeros(queries.size, np.int64)
    if queries.size == 0 or plan.channels_for_level(level) is None:
        return out
    windows = _windows_per_query(plan, s, level, queries)
    cum = np.cumsum(np.maximum(windows, 1))
    edges = [0]
    while edges[-1] < queries.size:
        base = cum[edges[-1] - 1] if edges[-1] else 0
        edges.append(max(int(np.searchsorted(cum, base + PAIR_BUDGET, side="right")), edges[-1] + 1))
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        chunk = queries[a:b]
        for q, _, _, count in _eligible_ranges(plan, s, level, chunk):
            out[a:b] += np.bincount(np.searchsorted(chunk, q), weights=count, minlength=chunk.size).astype(np.int64)
    return out


def _windows_per_query(plan: QueryPlan, s: Ledger, level: int, queries: np.ndarray) -> np.ndarray:
    """How many (window, isotope) hits building each query's (window,
    query) pairs costs (``isolation.windows_per_query``), counted from the
    windows' sorted bounds alone."""
    from constellation.massspec.sweep.isolation import windows_per_query

    index = s.window_index(level)
    if level == 1:
        return np.full(queries.size, index.n_windows, np.int64)
    return windows_per_query(np.where(index.unbounded, np.nan, index.lower),
                             np.where(index.unbounded, np.nan, index.upper), plan.isolation_points,
                             np.asarray(queries, np.int64), plan.isolation)  # fmt: skip


@dataclass(frozen=True)
class Transmission:
    """:meth:`QueryBatch.transmission`: per eligible (query, ledger row)
    pair, sorted as :meth:`QueryBatch.eligible` sorts them, each isotope's
    transmission ``weight[offsets[i]:offsets[i + 1]]`` and the transmitted
    share ``share[i]``."""

    query: np.ndarray
    row: np.ndarray
    offsets: np.ndarray
    weight: np.ndarray
    share: np.ndarray


@dataclass(frozen=True)
class QueryBatch:
    """Queries, ascending, and everything the sweep matched for them, sorted
    by (query, level, scan order, channel, point). Its plan may be one
    taken for the batch (``QueryPlan.take``): the queries are then that
    plan's, and an output names them by ``plan.global_query``."""

    plan: QueryPlan
    queries: np.ndarray  # the batch's queries, ascending
    matches: Matches
    scans: Ledger
    scan_order: np.ndarray  # rank of each ledger row
    settings: SweepSettings
    #: Evidence counts of these queries, sorted by (query, scan); with a gate.
    evidence: Evidence | None = None
    #: Per query, its matches whose point another query claimed; with claims.
    shared: np.ndarray | None = None
    #: The gate's verdict per query; with a gate.
    decision: Decision | None = None
    #: Whether the sweep sized this batch by its cells (some reducer
    #: declares ``zero_fills``), as a dense or filled view needs: without
    #: it a bucket is sized by matches alone and its dense views can be
    #: many times larger (5× in a test; review V6).
    sized_for_cells: bool = True
    #: Shadow counts of these queries' cells, sorted by (query, level, scan,
    #: channel); at the levels ``SweepSettings.shadows`` names.
    shadows: Shadows = field(default_factory=Shadows.empty)
    #: Built on first use (not copied by ``replace``): facts about the
    #: matches a dense view asks again at every call.
    _cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def passing(self) -> QueryBatch:
        """The batch narrowed to the queries the gate passed (all of them
        without a gate)."""
        if self.decision is None:
            return self
        keep = self.decision.passed
        kept = self.queries[keep]
        m = self.matches
        e = self.evidence
        return replace(
            self,
            queries=kept,
            matches=m.take(np.flatnonzero(np.isin(m.query, kept))),
            evidence=None if e is None else e.take(np.flatnonzero(np.isin(e.query, kept))),
            shadows=self.shadows.take(np.flatnonzero(np.isin(self.shadows.query, kept))),
            shared=None if self.shared is None else self.shared[keep],
            decision=Decision(*(getattr(self.decision, f)[keep] for f in
                                ("applicable", "passed", "n_evidence_scans", "longest_run",
                                 "best_scan", "best_rt", "best_n"))),  # fmt: skip
        )

    def match_rows(self) -> np.ndarray:
        """Ledger row of each match's scan."""
        return self.scans.rows_of(self.matches.scan)

    def eligible(self, level: int, queries: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(query, ledger row) of every (scan, query) pair the sweep matched
        for this batch at ``level`` (or for ``queries``, an ascending subset
        of it), whether or not anything was found: scans of the level with
        points, inside the query's interval and isolation window, and its
        assigned scan for fragments. Sorted by (query, scan order). Each pair
        stands for the query's cells in that scan. Only eligible pairs are
        built, so the cost is theirs, not the batch's queries × scans."""
        s = self.scans
        queries = self._subset(queries, "eligible")
        qs = self.queries if queries is None else queries
        q_parts, r_parts = [], []
        for q, r, start, count in _eligible_ranges(self.plan, s, level, qs):
            qq = np.repeat(q, count)
            rr = r[ragged_arange(start, count)]
            # The ranges are the map's test; held to it rather than trusted.
            ok = pair_eligible(qq, s.rt[rr], s.scan[rr], *self.plan.rt_bounds(level),
                               self.plan.assigned_scan if level > 1 else None)  # fmt: skip
            q_parts.append(qq[ok])
            r_parts.append(rr[ok])
        if not q_parts:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        q = np.concatenate(q_parts)
        r = np.concatenate(r_parts)
        by = order_by(q, self.scan_order[r])
        return q[by], r[by]

    def transmission(self, level: int, queries: np.ndarray | None = None) -> Transmission:
        """What each eligible (query, scan) pair's window transmitted of the
        query's precursor (ladder-evidence plan §1.2): the pairs of
        :meth:`eligible`, each isotope's transmission T_k (ragged by pair,
        aligned with the query's ``plan.isolation_envelope``) and the
        transmitted share S = Σ_k p_k T_k. At MS1, which isolates nothing,
        every T is 1."""
        from constellation.massspec.sweep.isolation import transmission

        q, r = self.eligible(level, self._subset(queries, "transmission"))
        lower = self.scans.lower[r] if level > 1 else np.full(r.size, np.nan)
        upper = self.scans.upper[r] if level > 1 else np.full(r.size, np.nan)
        weight, offsets, share = transmission(self.plan.isolation_envelope, self.plan.isolation, q, lower, upper)
        return Transmission(query=q, row=r, offsets=offsets, weight=weight, share=share)

    def fragment_envelope(self, level: int = 2, queries: np.ndarray | None = None):
        """Each fragment channel's isotope share given what each eligible
        scan transmitted (ladder-evidence plan §1.3;
        ``sweep.fragment_envelope``): the pairs of :meth:`transmission`, and
        per pair each of the query's fragment channels, the joint share
        J_F(i) = P_F(i) · Σ_k T_k P_C(k − i) of the channel's isotope i and
        the pair's transmitted share S. NaN where not modelled (a query
        without a modelled precursor envelope; a channel that is not a b or
        y ion without a loss). Computed from the plan as it stands (no plan
        column), so every layout and worker count gives the same values.
        ``.to_dense(self.dense(level))`` lays it onto the dense view. It
        builds an entry for every eligible cell, so a reducer calling it
        declares ``zero_fills``, as for :meth:`dense`; ``queries`` is an
        ascending subset of the batch's."""
        from constellation.massspec.sweep.fragment_envelope import fragment_envelope_rows

        return fragment_envelope_rows(self, level, queries)

    def _subset(self, queries: np.ndarray | None, what: str) -> np.ndarray | None:
        """``queries`` checked as a strictly ascending subset of the batch's
        (None stays None: all of them). Until Codex's review of §1.3
        :meth:`fragment_envelope` took any numbers, so a reducer could read
        queries outside its batch, and -1 gave rows of query 0; until the
        Claude review of §1.3 (L2) :meth:`eligible`, :meth:`header`,
        :meth:`cells` and :meth:`shadows_of` did the same."""
        if queries is None:
            return None
        qs = np.asarray(queries)
        if qs.ndim != 1 or (qs.size and not np.issubdtype(qs.dtype, np.integer)):
            raise ValueError(f"{what}(queries=...) takes a one-dimensional array of the batch's query numbers")
        qs = qs.astype(np.int64)
        if qs.size > 1 and not (np.diff(qs) > 0).all():
            raise ValueError(f"{what}(queries=...) takes the batch's queries in strictly ascending order")
        at = np.searchsorted(self.queries, qs)
        if qs.size and ((at >= self.queries.size).any()
                        or (self.queries[np.minimum(at, max(self.queries.size - 1, 0))] != qs).any()):  # fmt: skip
            raise ValueError(f"{what}(queries=...) takes queries of the batch only")
        return qs

    def header(self, level: int = 2, queries: np.ndarray | None = None) -> HeaderMatch:
        """Whether each eligible (query, scan) pair's scan header names the
        query's precursor (ladder-evidence plan §1.2; ``sweep.header``): the
        pairs of :meth:`eligible` at MS2, a reported flag that gates
        nothing, unknown where the scan was not data-dependent or nothing
        says. ``HeaderMatch.matches(tolerance_ppm)`` gives the flag."""
        if level != 2:
            raise ValueError(f"a scan's header names a query's precursor at MS2, not MS{level}")
        q, r = self.eligible(level, self._subset(queries, "header"))
        return header_match(self.scans, self.plan.precursor_mz, self.plan.precursor_charge, q, r)

    def eligible_counts(self, level: int) -> np.ndarray:
        """Per query of the batch, how many (scan, query) pairs ``level``
        could match it in: the sizes of :meth:`eligible`, without building it."""
        return eligible_counts(self.plan, self.scans, level, self.queries)

    def dense(self, level: int, *, queries: np.ndarray | None = None, dtype=None):
        """The batch's queries (or ``queries``, an ascending subset) at
        ``level`` as padded ``[queries, scans, channels]`` tensors with
        masks (``sweep.dense.Dense``): the same cells as :meth:`cells`, laid
        out for a scorer. A reducer that builds it declares ``zero_fills``,
        so buckets are sized by the cells it holds; :meth:`dense_chunks`
        cuts a batch into runs of queries under a budget."""
        import torch

        from constellation.massspec.sweep.dense import dense_view

        self._check_sized_for_cells("dense")
        return dense_view(self, level, queries=queries, dtype=torch.float32 if dtype is None else dtype)

    def _check_sized_for_cells(self, what: str) -> None:
        if not self.sized_for_cells:
            raise ValueError(
                f"QueryBatch.{what}() builds every cell, but no reducer of this sweep declares zero_fills, "
                "so its buckets were sized by matches alone: set zero_fills = True on the reducer that builds it"
            )

    def _match_rows(self, queries: np.ndarray, level: int) -> np.ndarray:
        """Rows of ``matches`` of ``queries`` (ascending) at ``level``: the
        matches are sorted by (query, level, ...), so each query's at a
        level is one range, found by a search."""
        m = self.matches
        if m.n == 0 or queries.size == 0:
            return np.empty(0, np.int64)
        ordered = self._cache.get("matches_by_query")
        if ordered is None:
            ordered = self._cache["matches_by_query"] = bool((np.diff(m.query) >= 0).all())
        if not ordered:  # not sorted: the general form
            return np.flatnonzero((m.level == level) & np.isin(m.query, queries))
        lo = np.searchsorted(m.query, queries, side="left")
        hi = np.searchsorted(m.query, queries, side="right")
        rows = np.repeat(lo, hi - lo) + ragged_arange(np.zeros(lo.size, np.int64), hi - lo)
        return rows[m.level[rows] == level]

    def dense_chunks(self, max_cells: int, levels=None):
        """The batch's queries in contiguous ascending runs whose dense views
        (padded, summed over ``levels``) hold at most ``max_cells`` cells
        each (``sweep.dense.dense_chunks``)."""
        from constellation.massspec.sweep.dense import dense_chunks

        self._check_sized_for_cells("dense_chunks")
        return dense_chunks(self, max_cells, levels)

    def eligible_cells(self, level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(query, ledger row, channel) of every eligible cell its scan
        acquired, in output order: query, scan order, channel. A cell whose
        channel lies outside its scan's acquired m/z range was never
        measured, so it is not a cell to fill with a zero (until
        2026-11-10 it was: 31% of the MS1 cells at charges 1–4 of a
        350–1250 scan); one with no recorded range counts as acquired."""
        q, r = self.eligible(level)
        return self._acquired_cells(level, q, r)

    def _acquired_cells(self, level: int, q: np.ndarray, r: np.ndarray):
        channels = self.plan.channels_for_level(level)
        n = channels.offsets[q + 1] - channels.offsets[q]
        channel = ragged_arange(np.zeros(q.size, np.int64), n)
        cq, cr = np.repeat(q, n), np.repeat(r, n)
        keep = self.scans.acquired(cr, channels.mz[channels.offsets[cq] + channel])
        if keep.all():
            return cq, cr, channel
        return cq[keep], cr[keep], channel[keep]

    def cells(self, level: int, *, fill: bool = True, queries: np.ndarray | None = None) -> Cells:
        """The batch's cells at ``level`` (:class:`Cells`), for its queries
        or ``queries`` (an ascending subset): one row per match, and with
        ``fill`` one per eligible cell that nothing matched, so a trace is
        dense over the scans each query could have been matched in (a cell
        outside its scan's acquired m/z range is not one: it was never
        measured; :meth:`eligible_cells`). A rule
        that gives several points a cell (``all``) gives several rows, each
        with what the cell has (its shadows among them)."""
        cells = self._with_shadows(self._cells(level, fill=fill, queries=self._subset(queries, "cells")))
        # A plan with fragment isotope channels names each fragment's isotope.
        return replace(cells, fragment_isotopes=True) if self.plan.settings.fragment_isotopes > 1 else cells

    def shadows_of(self, level: int, queries: np.ndarray | None = None) -> Shadows:
        """The shadow rows at ``level`` (of ``queries``, an ascending subset)."""
        queries = self._subset(queries, "shadows_of")
        sh = self.shadows
        keep = sh.level == level
        if queries is not None:
            keep &= np.isin(sh.query, queries)
        return sh.take(np.flatnonzero(keep))

    def _with_shadows(self, cells: Cells) -> Cells:
        """``cells`` with their shadows (``sweep.shadows``), where the level has
        them: each row its cell's chance count, mean hit intensity, hit mask
        and the positions its scan acquired. A cell given shadows with no
        row has none (0, NaN, 0, and its exposure); with ``cells="matched"``
        an unmatched cell was given none (-1, NaN, 0, -1), nor was a cell
        whose channel its scan did not acquire (a match there is kept as a
        cell, but no shadow is judged around a channel never measured)."""
        from constellation.massspec.sweep.shadows import exposure, isotope_bounds, own_positions

        shadowed = self.settings.shadows_for(cells.level)
        if shadowed is None:
            return cells
        sh = self.shadows_of(cells.level)
        at = _find_cells((sh.query, sh.scan, sh.channel), (cells.query, cells.scan, cells.channel))
        found = at >= 0
        src = np.maximum(at, 0)
        defined = cells.matched if shadowed.cells == "matched" else np.ones(cells.n, bool)
        defined = defined & self.scans.acquired(cells.row, cells.mz_theoretical)
        count = np.where(found, sh.count[src] if sh.n else 0, np.where(defined, 0, -1)).astype(np.int64)
        intensity = np.where(found, sh.intensity[src] if sh.n else np.nan, np.nan)
        hits = np.where(found, sh.hits[src] if sh.n else 0, 0).astype(np.int64)
        exposed = np.full(cells.n, -1, np.int64)
        exposed_hits = np.where(defined & ~found, 0, -1).astype(np.int64)
        if found.any():
            exposed[found] = sh.exposed[src[found]]
            exposed_hits[found] = sh.exposed_hits[src[found]]
        rest = np.flatnonzero(defined & ~found)
        if rest.size:
            kind = "fragment_charge" if cells.level > 1 else "precursor_charge"
            idx = cells.channel_index[rest]
            charge = getattr(cells.channels, kind)[idx]
            bottom, top = isotope_bounds(cells.channels, idx, self.plan.settings.fragment_isotopes)
            own = own_positions(cells.channels.isotope[idx], bottom, top, cells.channels.mz[idx], charge, shadowed)
            exposed[rest] = exposure(self.scans, cells.row[rest], cells.channels.mz[idx], charge, shadowed,
                                     own=own)  # fmt: skip
        return replace(cells, shadow_count=count, shadow_intensity=intensity, shadow_hits=hits,
                       shadow_exposed=exposed, shadow_exposed_hits=exposed_hits)  # fmt: skip

    def _cells(self, level: int, *, fill: bool = True, queries: np.ndarray | None = None) -> Cells:
        channels = self.plan.channels_for_level(level)
        if channels is None:
            raise ValueError(f"the plan has no channels at MS{level}")
        m = self.matches
        sel = m.level == level
        if queries is not None:
            sel &= np.isin(m.query, queries)
        at = np.flatnonzero(sel)
        mq, mr, mc = m.query[at], self.scans.rows_of(m.scan[at]), m.channel[at]
        parts = dict(query=mq, row=mr, channel=mc, matched=np.ones(at.size, dtype=bool),
                     point_index=m.point_index[at], n_points=m.n_points[at], mz_observed=m.mz[at],
                     intensity=m.intensity[at])  # fmt: skip
        # The level's point features ride with the rest, NaN for an empty cell.
        for name in self.settings.features_for(level):
            values = m.features.get(name)
            parts[FEATURE_PREFIX + name] = values[at] if values is not None else np.full(at.size, np.nan)
        order = self.scan_order
        # Matches come sorted by (query, scan order, channel, point) and the
        # eligible cells by (query, scan order, channel): a cell key makes
        # both one sequence, and the unmatched cells are merged in by one
        # search (until 2026-11-09 both were re-sorted on four keys, twice).
        sub = self.queries if queries is None else queries
        # The batch's own widest query (the plan's, until Codex's second
        # review of §1.5, cost a pass over the whole plan per call).
        own = channels.offsets[sub + 1] - channels.offsets[sub] if sub.size else np.zeros(1, np.int64)
        width = int(own.max()) + 1 if channels.n and own.size else 1
        span = int(order.max()) + 1 if order.size else 1
        fits = float(sub.size + 1) * span * width < 2.0**62

        def cell_key(q, r, c):
            return (np.searchsorted(sub, q).astype(np.int64) * span + order[r]) * width + c

        mk = cell_key(mq, mr, mc) if fits else None
        in_order = fits and bool(np.all(np.diff(mk) >= 0)) and bool(
            np.all((np.diff(mk) > 0) | (np.diff(parts["point_index"]) >= 0)))  # fmt: skip
        if fill:
            cq, cr, ci = self.eligible_cells_of(level, sub)
            if in_order:
                ck = cell_key(cq, cr, ci)
                at = np.searchsorted(mk, ck, side="left")
                hit = (at < mk.size) & (mk[np.minimum(at, mk.size - 1)] == ck) if mk.size else np.zeros(ck.size, bool)
                empty = np.flatnonzero(~hit)
                # Each unmatched cell lands before the first match after it.
                dest = at[empty] + np.arange(empty.size)
                n_out = mq.size + empty.size
                is_cell = np.zeros(n_out, dtype=bool)
                is_cell[dest] = True
                src = np.empty(n_out, dtype=np.int64)
                src[~is_cell] = np.arange(mq.size)
                src[is_cell] = mq.size + np.arange(empty.size)
                columns = {
                    "query": np.concatenate([mq, cq[empty]]), "row": np.concatenate([mr, cr[empty]]),
                    "channel": np.concatenate([mc, ci[empty]]),
                    "matched": np.concatenate([parts["matched"], np.zeros(empty.size, bool)]),
                    "point_index": np.concatenate([parts["point_index"], np.full(empty.size, -1, np.int64)]),
                    "n_points": np.concatenate([parts["n_points"], np.zeros(empty.size, np.int64)]),
                    "mz_observed": np.concatenate([parts["mz_observed"], np.full(empty.size, np.nan)]),
                    "intensity": np.concatenate([parts["intensity"], np.zeros(empty.size)]),
                    **_unmatched_features(parts, empty.size),
                }  # fmt: skip
                return _cells(level, channels, self.scans, self.plan.query_ids,
                              {k: np.asarray(v)[src] for k, v in columns.items()})  # fmt: skip
            return self._cells_by_sort(level, channels, parts, cq, cr, ci)
        if in_order:
            return _cells(level, channels, self.scans, self.plan.query_ids, {k: np.asarray(v) for k, v in parts.items()})
        by = order_by(parts["query"], order[parts["row"]], parts["channel"], parts["point_index"])
        return _cells(level, channels, self.scans, self.plan.query_ids,
                      {k: np.asarray(v)[by] for k, v in parts.items()})  # fmt: skip

    def _cells_by_sort(self, level, channels, parts, cq, cr, ci) -> Cells:
        """:meth:`cells` by sorting, for matches out of order or keys too
        wide to combine (the general form the merge is held to)."""
        order = self.scan_order
        mq, mr, mc = parts["query"], parts["row"], parts["channel"]
        key_q = np.concatenate([mq, cq])
        key_s = np.concatenate([order[mr], order[cr]])
        key_c = np.concatenate([mc, ci])
        is_cell = np.concatenate([np.zeros(mq.size, bool), np.ones(cq.size, bool)])
        by = order_by(key_q, key_s, key_c, is_cell)
        kq, ks, kc, flag = key_q[by], key_s[by], key_c[by], is_cell[by]
        new = np.r_[True, (kq[1:] != kq[:-1]) | (ks[1:] != ks[:-1]) | (kc[1:] != kc[:-1])] if by.size else by.astype(bool)
        group = np.cumsum(new) - 1
        has_match = np.zeros(int(new.sum()), dtype=bool)
        np.logical_or.at(has_match, group[~flag], True)
        empty = flag & ~has_match[group]
        take = by[empty] - mq.size
        parts = {
            "query": np.concatenate([mq, cq[take]]), "row": np.concatenate([mr, cr[take]]),
            "channel": np.concatenate([mc, ci[take]]),
            "matched": np.concatenate([parts["matched"], np.zeros(take.size, bool)]),
            "point_index": np.concatenate([parts["point_index"], np.full(take.size, -1, np.int64)]),
            "n_points": np.concatenate([parts["n_points"], np.zeros(take.size, np.int64)]),
            "mz_observed": np.concatenate([parts["mz_observed"], np.full(take.size, np.nan)]),
            "intensity": np.concatenate([parts["intensity"], np.zeros(take.size)]),
            **_unmatched_features(parts, take.size),
        }  # fmt: skip
        by = order_by(parts["query"], order[parts["row"]], parts["channel"], parts["point_index"])
        return _cells(level, channels, self.scans, self.plan.query_ids,
                      {k: np.asarray(v)[by] for k, v in parts.items()})  # fmt: skip

    def eligible_cells_of(self, level: int, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`eligible_cells` for ``queries``, an ascending subset."""
        q, r = self.eligible(level, self._subset(queries, "eligible_cells_of"))
        return self._acquired_cells(level, q, r)


def _unmatched_features(parts: Mapping[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """The feature columns of ``parts`` extended by ``n`` empty cells (NaN)."""
    return {k: np.concatenate([v, np.full(n, np.nan)]) for k, v in parts.items() if k.startswith(FEATURE_PREFIX)}


def _find_cells(have: tuple[np.ndarray, ...], want: tuple[np.ndarray, ...]) -> np.ndarray:
    """For each key of ``want`` (columns of non-negative integers), its row
    in ``have`` (unique keys), or -1."""
    n = want[0].size
    if have[0].size == 0 or n == 0:
        return np.full(n, -1, np.int64)
    width = [int(max(h.max(), w.max())) + 1 for h, w in zip(have, want)]
    if float(np.prod([float(x) for x in width])) < 2.0**62:
        def key(cols):
            k = np.zeros(cols[0].size, np.int64)
            for c, w in zip(cols, width):
                k = k * w + c.astype(np.int64)
            return k

        hk, wk = key(have), key(want)
    else:
        _, inverse = np.unique(np.concatenate([np.c_[have], np.c_[want]]), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        hk, wk = inverse[: have[0].size], inverse[have[0].size :]
    order = np.argsort(hk, kind="stable")
    at = np.searchsorted(hk[order], wk)
    at_c = np.minimum(at, hk.size - 1)
    return np.where((at < hk.size) & (hk[order][at_c] == wk), order[at_c], -1)


def _cells(level: int, channels: Channels, scans: Ledger, query_ids, columns: Mapping[str, np.ndarray]) -> Cells:
    """A :class:`Cells` from its columns, the feature columns gathered."""
    features = {k[len(FEATURE_PREFIX):]: v for k, v in columns.items() if k.startswith(FEATURE_PREFIX)}
    rest = {k: v for k, v in columns.items() if not k.startswith(FEATURE_PREFIX)}
    return Cells(level=int(level), channels=channels, scans=scans, query_ids=query_ids, features=features, **rest)


@dataclass(frozen=True)
class Cells:
    """A batch's cells at one level (:meth:`QueryBatch.cells`): one row per
    match of a cell, and, with ``fill``, one per eligible cell with none
    (``matched`` false). Rows in output order: query, scan order, channel,
    point. What is stored is what the sweep found; the rest (the channel's
    identity and abundance, the scan's time and context, the m/z error) is
    looked up as asked."""

    level: int
    query: np.ndarray  # int64
    row: np.ndarray  # int64, ledger row of the scan
    channel: np.ndarray  # int64, ordinal among the query's channels of this kind
    matched: np.ndarray  # bool
    point_index: np.ndarray  # int64, -1 when unmatched or aggregated
    n_points: np.ndarray  # int64, points the match stands for (0 unmatched)
    mz_observed: np.ndarray  # float64, NaN unmatched
    intensity: np.ndarray  # float64, 0 unmatched
    channels: Channels
    scans: Ledger
    #: Each query's number in the whole plan, for a batch of a plan taken
    #: from it (``QueryPlan.query_ids``); None: the numbers are the plan's.
    query_ids: np.ndarray | None = None
    #: The level's point features (``SweepSettings.point_features``), float64
    #: per row, NaN for an empty cell or an aggregated match.
    features: Mapping[str, np.ndarray] = field(default_factory=dict)
    #: The cell's shadows (``SweepSettings.shadows``, ``sweep.shadows``;
    #: ladder-evidence §1.5), None at a level without them: the chance
    #: count h (-1 for a cell not given shadows: unmatched, under
    #: ``cells="matched"``), the mean intensity of the positions hit (NaN
    #: with none, or counted as points), and which positions hit (bit j for
    #: the j-th shift).
    shadow_count: np.ndarray | None = None
    shadow_intensity: np.ndarray | None = None
    shadow_hits: np.ndarray | None = None
    #: Whether the plan makes fragment isotope channels
    #: (``ChannelSettings.fragment_isotopes`` above 1): then :meth:`table`
    #: writes a fragment's isotope, and null otherwise, as before them.
    fragment_isotopes: bool = False
    #: How many of the cell's shadow positions its scan acquired (inside its
    #: range and not in a gap; -1 for a cell not given shadows): what a
    #: chance model divides ``shadow_count`` by, which is out of every
    #: position, the pilot's (Codex's second review of §1.5).
    shadow_exposed: np.ndarray | None = None
    #: How many of those acquired positions were hit (-1 for a cell not
    #: given shadows): a chance rate is ``shadow_exposed_hits /
    #: shadow_exposed``, and there is none where ``shadow_exposed`` is 0
    #: (Codex's third review of §1.5: ``shadow_count`` counts a position its
    #: scan did not acquire when a point within its tolerance was).
    shadow_exposed_hits: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.query.size)

    @property
    def global_query(self) -> np.ndarray:
        """Each row's query by its number in the whole plan."""
        return self.query if self.query_ids is None else self.query_ids[self.query]

    @property
    def channel_index(self) -> np.ndarray:
        """Each row's channel as an index into :attr:`channels`' arrays."""
        return self.channels.offsets[self.query] + self.channel

    def _of(self, name: str) -> np.ndarray:
        return getattr(self.channels, name)[self.channel_index]

    @property
    def mz_theoretical(self) -> np.ndarray:
        return self._of("mz")

    @property
    def abundance(self) -> np.ndarray:
        return self._of("abundance")

    @property
    def evidence_key(self) -> np.ndarray:
        return self._of("evidence_key")

    @property
    def mz_error_da(self) -> np.ndarray:
        """Observed − theoretical, NaN where unmatched."""
        return np.where(self.matched, self.mz_observed - self.mz_theoretical, np.nan)

    @property
    def mz_error_ppm(self) -> np.ndarray:
        theo = self.mz_theoretical
        return np.where(self.matched, (self.mz_observed - theo) / theo * 1e6, np.nan)

    @property
    def scan(self) -> np.ndarray:
        return self.scans.scan[self.row]

    @property
    def rt(self) -> np.ndarray:
        return self.scans.rt[self.row]

    @property
    def tic(self) -> np.ndarray:
        return self.scans.tic[self.row]

    @property
    def iit(self) -> np.ndarray:
        return self.scans.iit[self.row]

    def table(self) -> pa.Table:
        """The cells as :data:`SWEEP_CELL_TABLE` rows."""
        g = self.channel_index
        c = self.channels
        frag = self.level > 1
        none = np.ones(self.n, dtype=bool)
        names = np.array([None, *c.loss_ids], dtype=object)
        tic, iit = self.tic, self.iit
        return pa.table(
            {
                "query": pa.array(self.global_query.astype(np.int32)),
                "level": pa.array(np.full(self.n, self.level, np.int8)),
                "scan": pa.array(self.scan.astype(np.int32)),
                "rt": pa.array(self.rt),
                "tic": pa.array(tic, mask=np.isnan(tic)),
                "iit": pa.array(iit, mask=np.isnan(iit)),
                "channel": pa.array(self.channel.astype(np.int32)),
                "precursor_charge": pa.array(c.precursor_charge[g].astype(np.int8)),
                "isotope": pa.array(c.isotope[g], mask=none if frag and not self.fragment_isotopes else None),
                "ion_type": pa.array(c.ion_type[g], mask=None if frag else none),
                "position": pa.array(c.position[g], mask=None if frag else none),
                "fragment_charge": pa.array(c.fragment_charge[g], mask=None if frag else none),
                "loss_id": pa.array(names[c.loss[g]] if frag else [None] * self.n, pa.string()),
                "abundance": pa.array(c.abundance[g], mask=np.isnan(c.abundance[g])),
                "evidence_key": pa.array(c.evidence_key[g].astype(np.int32)),
                "mz_theoretical": pa.array(c.mz[g]),
                "matched": pa.array(self.matched),
                "point_index": pa.array(self.point_index.astype(np.int32), mask=self.point_index < 0),
                "n_points": pa.array(self.n_points.astype(np.int32)),
                "mz_observed": pa.array(self.mz_observed),
                "intensity": pa.array(self.intensity),
                "mz_error_da": pa.array(self.mz_error_da),
                "mz_error_ppm": pa.array(self.mz_error_ppm),
            },
            schema=SWEEP_CELL_TABLE,
        )


class Reducer(Protocol):
    """Turns a bucket of queries' matches into a table, or several: a
    reducer of one output has ``name`` and ``schema`` and returns a table;
    one of several also has ``outputs`` (output name → schema) and returns
    a mapping of output name → table (one pass of a scorer can write its
    candidates, its per-ion quantities and its verdicts). Every table is
    held to its schema by column name. ``gated`` reducers see only the
    queries that passed the evidence gate. A reducer that builds a row for
    every eligible cell (zero-filling, or the dense view) says so with a
    true ``zero_fills`` attribute, so that a sweep sizes its buckets by
    those rows rather than by matches alone, in memory and on disk. A
    reducer that joins its batch to something else of the run by scan
    number (window totals) says so with a true ``joins_by_run``
    (``engine.joins_by_run``): only then is the run's identity read and
    given to the ledger (``Ledger.source``).

    A query's rows may depend only on that query (and the scans), never on
    which other queries share its batch: batches are cut by size, and a
    precursor-major sweep cuts them by precursor m/z. Name queries in an
    output by ``batch.plan.global_query`` (or a target column)."""

    name: str
    schema: pa.Schema
    gated: bool

    def reduce(self, batch: QueryBatch) -> pa.Table | Mapping[str, pa.Table]: ...


@dataclass(frozen=True)
class QuerySummaryReducer:
    """One row per query: the gate's verdict, the scans each level could
    have matched it in, the cells it matched, and how many of its matches
    another query claimed too."""

    name: str = "query_summary"
    schema: pa.Schema = SWEEP_QUERY_SUMMARY_TABLE
    gated: bool = False

    def reduce(self, batch: QueryBatch) -> pa.Table:
        plan, q = batch.plan, batch.queries
        n = q.size
        frag = next((lv for lv in plan.levels if lv > 1), None)

        def per_query(values: np.ndarray) -> np.ndarray:
            return np.bincount(np.searchsorted(q, values), minlength=n).astype(np.int32)

        def eligible(level: int | None) -> np.ndarray:
            if level is None or level not in plan.levels:
                return np.zeros(n, np.int32)
            return batch.eligible_counts(level).astype(np.int32)

        m = batch.matches
        matched = {
            lv: per_query(m.query[m.level == lv]) if lv in plan.levels else np.zeros(n, np.int32)
            for lv in (1, frag)
        }
        d = batch.decision
        none = np.ones(n, dtype=bool)
        charge = plan.precursor_charge[q]
        query = pa.array(q)

        def opt(values, dtype, missing=None):
            mask = none if d is None else (missing if missing is not None else None)
            return pa.array(np.zeros(n, dtype) if d is None else values.astype(dtype), mask=mask)

        return pa.table(
            {
                "acquisition_id": pa.array(np.full(n, batch.settings.acquisition_id, np.int64)),
                "target_id": plan.targets.column("target_id").take(query),
                "query": pa.array(plan.global_query(q).astype(np.int32)),
                "modified_sequence": plan.targets.column("modified_sequence").take(query),
                "precursor_charge": pa.array(charge.astype(np.int8), mask=charge < 0),
                "is_decoy": plan.targets.column("is_decoy").take(query),
                "decoy_set": plan.targets.column("decoy_set").take(query),
                "gate_applicable": pa.array(d.applicable if d is not None else np.zeros(n, bool),
                                            mask=none if d is None else None),  # fmt: skip
                "passed": pa.array(d.passed if d is not None else np.zeros(n, bool),
                                   mask=none if d is None else None),  # fmt: skip
                "n_evidence_scans": opt(d.n_evidence_scans if d else None, np.int32),
                "longest_run": opt(d.longest_run if d else None, np.int32),
                "best_scan": opt(d.best_scan if d else None, np.int32,
                                 None if d is None else d.best_scan < 0),  # fmt: skip
                "best_rt": opt(d.best_rt if d else None, np.float64,
                               None if d is None else np.isnan(d.best_rt)),  # fmt: skip
                "best_n_keys": opt(d.best_n if d else None, np.int32),
                "n_eligible_ms1": pa.array(eligible(1)),
                "n_eligible_ms2": pa.array(eligible(frag)),
                "n_matched_ms1": pa.array(matched[1]),
                "n_matched_ms2": pa.array(matched[frag]),
                "n_shared_matches": pa.array(
                    np.zeros(n, np.int32) if batch.shared is None else batch.shared.astype(np.int32),
                    mask=none if batch.shared is None else None,
                ),
            },
            schema=SWEEP_QUERY_SUMMARY_TABLE,
        )
