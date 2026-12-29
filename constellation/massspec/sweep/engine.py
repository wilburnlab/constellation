"""Running a sweep: the map over scans and the reduce over queries.

The map streams the acquisition's scans in stored order, a block of whole
scans at a time (:func:`~constellation.massspec.bundle.iter_scan_blocks`).
For each level in a block it finds the active queries, groups the scans
by isolation window into window groups, matches each group's points
against its queries' channels with whichever kernel is cheaper for it,
and keeps the matches whose cell is eligible (its scan inside the query's
retention-time interval, and the assigned scan for fragments). It also
records every scan it read, in the ledger.

The reduce then sorts the matches by (query, level, scan order, channel,
point), where a scan's order is its rank by (retention time, scan
number), and hands them to each reducer as a :class:`~constellation.massspec.sweep.reduce.QueryBatch`.

A source is a converted acquisition (a bundle directory) or an in-memory
table of points (a peak list's rows). A table is sorted by (rt, scan,
m/z) and its scans' retention time and isolation bounds are taken from
each scan's first row, as the scan-major extractor took them. Terms
(point, peak, query, channel, cell, match) as in ``docs/plans/sweep.md``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import uuid
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core.progress import ProgressCallback, emit_done, emit_progress, emit_start
from constellation.massspec.bundle import (
    ScanBlock,
    iter_scan_blocks,
    peak_paths,
    read_bundle_manifest,
    require_scans,
    scan_range_shards,
)
from constellation.massspec.sweep.claims import Claims, claims_table, find_claims
from constellation.massspec.sweep.evidence import Evidence, EvidenceGate, count_evidence, decide, possible_channels
from constellation.massspec.sweep.kernel import match_group
from constellation.massspec.sweep.queries import (
    _EXPERIMENTAL_WARNED,
    EXPERIMENTAL_KEY,
    FRAGMENTS,
    QueryPlan,
    custom_registrations,
    begin_experimental,
)
from constellation.massspec.sweep.reduce import (
    AXIS_DIGEST_KEY,
    RUN_KEY,
    Ledger,
    Matches,
    QueryBatch,
    Reducer,
    eligible_counts,
    encode_strings,
    gaps_from_windows,
)
from constellation.massspec.sweep.rules import WINDOW_RULES, AllWithin, MatchRule, Nearest, rule_named
from constellation.massspec.sweep.schemas import SWEEP_EVIDENCE_TABLE, SWEEP_POINT_CLAIM_TABLE
from constellation.massspec.sweep.shadows import ShadowSettings, Shadows, shadow_cells
from constellation.massspec.sweep.schedule import (
    active_queries,
    isolation_groups,
    order_by,
    pair_eligible,
    ragged_arange,
)

__all__ = ["SweepSettings", "SweepResult", "sweep", "CLAIMS", "LAYOUTS"]

_LOG = logging.getLogger(__name__)

#: Bytes a spilled row (a match, an evidence count, a claim) takes on disk,
#: compressed, for the free-space check before a spill: about what a run
#: file of matches measures (eight columns, two of them float64).
SPILL_BYTES_PER_ROW = 48


def _spill_bytes_per_row(settings: SweepSettings, levels: Iterable[int]) -> int:
    """:data:`SPILL_BYTES_PER_ROW` and a float64 for each point feature the
    matches carry, their columns being in every run (Codex's review B4;
    feature values compress little, and an instrument's not at all)."""
    return SPILL_BYTES_PER_ROW + 8 * len(_carried(settings, levels))

#: How a sweep reads a bundle: ``scan_major`` (its scan-ordered peaks in
#: scan ranges, every match written and shuffled to the reducers) or
#: ``precursor_major`` (its precursor-major layout a unit of queries at a
#: time, reduced where read; ``sweep.precursor_major``).
LAYOUTS = ("scan_major", "precursor_major")

#: The name of the claims output, beside the reducers'.
CLAIMS = "point_claims"

Tolerance = tuple[float, Literal["ppm", "Da"]]


@dataclass(frozen=True)
class SweepSettings:
    """How a sweep matches."""

    #: Tolerance per MS level; a level above 2 without its own uses level 2's.
    tolerances: Mapping[int, Tolerance]
    #: The match rule of every level without one in ``rules``.
    rule: MatchRule = Nearest()
    #: Count evidence and decide which queries gated reducers see.
    gate: EvidenceGate | None = None
    #: Record points claimed by more than one cell (the ``point_claims`` output).
    claims: bool = False
    #: ``channel`` (channel-driven), ``point`` (point-driven) or ``auto``:
    #: point-driven once a group's channels exceed ``crossover`` times its
    #: scans' mean points. Measured on centroids (docs/plans/sweep.md):
    #: point-driven is as fast or faster from a quarter of a channel per
    #: point up, 2–11× at proteome DIA scale.
    kernel: Literal["auto", "channel", "point"] = "auto"
    crossover: float = 0.25
    #: A measured m/z axis of the bundle to correct observed m/z with.
    mz_axis: str | None = None
    acquisition_id: int = 0
    block_rows: int = 1 << 20
    #: Padded cells and points per call of the channel-driven kernel.
    kernel_elements: int = 1 << 21
    #: Points per map shard when the sweep runs on disk.
    shard_rows: int = 16 << 20
    #: Rows a reduce bucket builds (``_reduce_weights``: matches, gate pairs,
    #: and every eligible cell for a reducer that ``zero_fills``), on disk and
    #: in memory alike.
    reduce_rows: int = 1 << 22
    #: Matches a map shard holds before writing them out as a sorted run.
    run_rows: int = 4 << 20
    #: Rows per row group of a sorted run. A bucket reads, from every run,
    #: the row groups its query range overlaps: whole 2^18-row groups made
    #: each bucket decode far more than its own rows, growing with the
    #: square of the matches (an estimated 8-15x at 476M; review of
    #: 2026-11-06).
    run_row_group_rows: int = 1 << 15
    #: Rows (matches, evidence counts and claims) a sweep in memory holds
    #: before it carries on on disk, tested after every window group. A held
    #: match costs some 200–500 bytes at peak (sorting, the reducers' tables),
    #: so this keeps an in-memory sweep near a disk worker's 3 GB. Until
    #: 2026-11-10 it was tested after a whole block of points and counted
    #: matches alone (a GPF fraction makes about 61 matches a point).
    memory_rows: int = 8 << 20
    #: Eligible cells per unit of a precursor-major sweep: a run of queries
    #: in precursor m/z order, read and reduced in one task. Bounds the
    #: queries a task holds; what it reads is the scans they can match in.
    unit_cells: int = 1 << 28
    #: Eligible cells per batch inside a unit: what bounds a task's matches
    #: and the reducers' input at once.
    batch_cells: int = 1 << 22
    #: In a precursor-major sweep whose reducers are all gated, count each
    #: batch's evidence and decide the gate first, then match only the
    #: queries it passed (the two-pass gate, in one pass over the points it
    #: has in memory). The outputs are the same either way.
    gate_first: bool = True
    #: What each MS level's matches carry of their points beyond m/z and
    #: intensity ({level: names}, ``sweep.features``; ladder-evidence §1.4):
    #: instrument columns as stored and features derived from the point's
    #: scan. None by default, and a feature not named is never read.
    point_features: Mapping[int, Sequence[str]] = field(default_factory=dict)
    #: A level's own rule ({level: rule or its name}; ladder-evidence §1.5):
    #: ``all`` for E's fragments beside ``nearest`` or ``sum`` at MS1, whose
    #: dense view a sweep-wide ``all`` refused. After the fields before it, so
    #: a positional call of the earlier settings means what it did (Codex's
    #: review of §1.5: ``rules`` before ``gate`` took a gate as rules).
    rules: Mapping[int, MatchRule | str] = field(default_factory=dict)
    #: Which levels' cells are given shadows ({level: ShadowSettings, a dict
    #: of its fields, or True for its defaults}; ``sweep.shadows``,
    #: ladder-evidence §1.5): a chance count per cell from the scan's points
    #: at the channel's m/z moved along the mass lattice. None by default,
    #: and then nothing is matched for them.
    shadows: Mapping[int, ShadowSettings | Mapping | bool] = field(default_factory=dict)
    #: A digest of the m/z curve's values (``MzAxis.content_digest``), set by
    #: :func:`sweep` where it resolves ``mz_axis`` to the curve's key, so what
    #: was made on one curve is known from what was made on another saved
    #: under the same key (``sweep.windows.WindowTotals.check``). Not a
    #: setting: whatever a caller gives is replaced. Kept here, not on the
    #: ledger, because the curve is how this sweep reads the run, not the run.
    _mz_axis_digest: str | None = field(default=None, repr=False)
    #: The curve itself, as :func:`sweep` read it once: every reader of
    #: either layout, workers included, corrects by this copy and never
    #: loads the curve again by its key, which a curve saved meanwhile under
    #: that key would have changed under the digest (Codex's third review of
    #: §1.5: 0.25 read 0). Not a setting, as the digest.
    _mz_axis_curve: object | None = field(default=None, repr=False, compare=False)
    #: The run the sweep reads (``run_identity``), hashed once by
    #: :func:`sweep` and handed to every reader (each shard hashed the bundle
    #: again, until Codex's third review of §1.5). Not a setting.
    _run: str | None = field(default=None, repr=False, compare=False)
    #: The experimental paths the sweep's whole plan takes
    #: (``QueryPlan.experimental_paths``, as :func:`begin_experimental`
    #: finds them), set once by :func:`sweep` and handed to every batch: a
    #: reducer marks its rows by the sweep's plan, not its batch's, which
    #: under precursor-major is a unit's (ladder-evidence D63). Not a
    #: setting.
    _experimental: tuple[str, ...] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        from constellation.massspec.sweep.features import normalize
        from constellation.massspec.sweep.shadows import normalize as normalize_shadows

        object.__setattr__(self, "point_features", normalize(self.point_features))
        object.__setattr__(self, "shadows", normalize_shadows(self.shadows))
        if isinstance(self.rule, str):
            object.__setattr__(self, "rule", rule_named(self.rule))
        object.__setattr__(self, "rules", {int(lv): rule_named(r) if isinstance(r, str) else r
                                           for lv, r in self.rules.items()})  # fmt: skip

    def rule_for(self, level: int) -> MatchRule:
        """The rule ``level``'s cells are matched by."""
        return self.rules.get(int(level), self.rule)

    def shadows_for(self, level: int) -> ShadowSettings | None:
        """How ``level``'s cells are given shadows; None when they are not."""
        return self.shadows.get(int(level))

    def features_for(self, level: int) -> tuple[str, ...]:
        """The point features ``level``'s matches carry."""
        return self.point_features.get(int(level), ())

    def tolerance(self, level: int) -> Tolerance:
        if level in self.tolerances:
            return self.tolerances[level]
        if level > 2 and 2 in self.tolerances:
            return self.tolerances[2]
        raise ValueError(f"no tolerance for MS{level}: given {dict(self.tolerances)}")


@dataclass
class SweepResult:
    """What a sweep found: the scans it read, its matches in reduce order
    (in memory only; on disk they stay in the work directory), and each
    reducer's output by name: a table, or on disk its parts in query order."""

    scans: Ledger
    matches: Matches | None
    tables: dict[str, pa.Table] = field(default_factory=dict)
    parts: dict[str, list[Path]] = field(default_factory=dict)
    schemas: dict[str, pa.Schema] = field(default_factory=dict)
    mz_axis: str | None = None
    #: Schema metadata of an output beyond its schema's own (such as the
    #: tolerances a trace was extracted at), carried by ``table`` and ``write``.
    metadata: dict[str, dict[bytes, bytes]] = field(default_factory=dict)
    #: The directory this sweep wrote, its own (under a ``work_dir``, a
    #: ``sweep-<id>/`` that no later sweep touches); None in memory.
    work: Path | None = None

    def table(self, name: str) -> pa.Table:
        """A reducer's whole output, read into memory from its parts if the
        sweep ran on disk: a terminal table, for a caller to keep."""
        if name not in self.tables:
            files = self.parts[name]
            schema = self.schemas[name]
            self.tables[name] = (
                pq.read_table(files[0], partitioning=None) if len(files) == 1
                else pa.concat_tables([pq.read_table(f, partitioning=None) for f in files])
                if files else schema.empty_table()
            )  # fmt: skip
        table = self.tables[name]
        if self.metadata.get(name):
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), **self.metadata[name]})
        return table

    def write(self, name: str, path: Path | str, *, metadata: Mapping[bytes, bytes] | None = None) -> Path:
        """Write a reducer's output to one Parquet file, part by part, with
        the result's metadata for it and then ``metadata`` added to its
        schema's."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if name in self.tables or not self.parts.get(name):
            table = self.table(name)
            if metadata:
                table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
            pq.write_table(table, out)
            return out
        schema = self.schemas[name]
        schema = schema.with_metadata(
            {**(schema.metadata or {}), **self.metadata.get(name, {}), **(metadata or {})}
        )
        tmp = out.with_name(f".{out.name}.tmp")
        with pq.ParquetWriter(tmp, schema) as writer:
            for f in self.parts[name]:
                for batch in pq.ParquetFile(f).iter_batches():
                    # By name, not position.
                    writer.write_batch(
                        pa.RecordBatch.from_arrays([batch.column(c.name).cast(c.type) for c in schema], schema=schema)
                    )
        tmp.replace(out)
        return out


# ── blocks of scans ───────────────────────────────────────────────────


@dataclass(frozen=True)
class _Block:
    scan: np.ndarray  # int64, per scan
    level: np.ndarray  # int8
    rt: np.ndarray  # float64
    lower: np.ndarray  # float64, NaN without bounds
    upper: np.ndarray
    offsets: np.ndarray  # (n_scans + 1,)
    mz: np.ndarray  # per point, sorted within each scan
    intensity: np.ndarray
    point_index: np.ndarray  # each point's position in its scan's stored order
    #: The point features the sweep carries at any level (``sweep.features``),
    #: one float64 per point in the block's order.
    features: Mapping[str, np.ndarray] = field(default_factory=dict)
    #: The ledger the scans are rows of, and each scan's row in it: what a
    #: scan acquired (``Ledger.acquired``), which a shadow is judged by.
    ledger: Ledger | None = None
    ledger_rows: np.ndarray | None = None


def _carried(settings: SweepSettings, levels: Iterable[int] | None) -> tuple[str, ...]:
    """The point features any of ``levels`` carries (every level named in
    the settings, when not given), in the registry's order."""
    from constellation.massspec.sweep.features import POINT_FEATURES

    wanted = {n for lv, names in settings.point_features.items() if levels is None or lv in set(levels)
              for n in names}  # fmt: skip
    return tuple(n for n in POINT_FEATURES if n in wanted)


def _by_level(settings: SweepSettings, levels: Iterable[int] | None) -> dict[int, tuple[str, ...]]:
    """The point features each of ``levels`` asks for (every level named,
    when not given)."""
    keep = None if levels is None else {int(lv) for lv in levels}
    return {lv: names for lv, names in settings.point_features.items() if keep is None or lv in keep}


def _block_features(by_level: Mapping[int, Sequence[str]], level: np.ndarray, offsets: np.ndarray,
                    intensity: np.ndarray, columns: Mapping[str, np.ndarray], tic: np.ndarray,
                    iit: np.ndarray) -> dict[str, np.ndarray]:  # fmt: skip
    """Each level's point features over that level's scans of a block only,
    NaN at the other points: until Codex's review B1 the union of every
    level's features was computed over every scan (an MS2 percentile ranked
    each MS1 scan too, and a bad MS1 TIC could stop a sweep of MS2)."""
    from constellation.massspec.sweep.features import POINT_FEATURES, compute

    n = int(offsets[-1] - offsets[0])
    union = {name for names in by_level.values() for name in names}
    out = {name: np.full(n, np.nan) for name in POINT_FEATURES if name in union}
    counts = np.diff(offsets)
    for lv, names in by_level.items():
        sel = level == lv
        if not names or not sel.any():
            continue
        if sel.all():
            out.update(compute(names, offsets - offsets[0], intensity, columns, tic, iit))
            continue
        sub = counts[sel]
        at = ragged_arange(offsets[:-1][sel] - offsets[0], sub)
        got = compute(names, np.r_[0, np.cumsum(sub)], intensity[at], {c: v[at] for c, v in columns.items()},
                      tic[sel], iit[sel])  # fmt: skip
        for name, values in got.items():
            out[name][at] = values
    return out


def _point_kw(names: Sequence[str]) -> dict:
    """What a sweep reads of a bundle's points: m/z and intensity, and the
    instrument columns ``names`` need, each peak part's where it has them
    (NaN where not: a ``.dia`` import, another reader's part)."""
    from constellation.massspec.sweep.features import columns_for

    return dict(columns=("mz", "intensity"), optional=columns_for(names))


def _f64(col: pa.ChunkedArray) -> np.ndarray:
    return col.to_numpy(zero_copy_only=False).astype(np.float64)


#: Scan metadata the ledger carries beyond its own columns, when a bundle has them.
_SCAN_CONTEXT = ("tic", "iit", "scan_window_lower", "scan_window_upper", "precursor_scan", "faims_cv", "peak_count",
                 "intensity_floor", "centroider", "scan_windows", "filter_string", "analyzer", "activation_type",
                 "collision_energy", "precursor_mz", "precursor_charge", "monoisotopic_mz_override", "dependent")


def _dependent_scans(t: pa.Table, context: list[str]) -> np.ndarray:
    """Each scan's ``Ledger.dependent``: scan metadata's ``dependent`` where
    it says (v6), else its Thermo filter string's ``d`` token, else -1. Per
    scan, never from the run: until Codex's review (2026-12-24) a run the
    acquisition test called DIA (ten visits per window) lost every scan's
    charge, so a planted DIA run kept its default charge at nine cycles and
    lost it at ten, and a targeted run could lose real assignments."""
    from constellation.massspec.readers.thermo._filter import dependent_from_filter

    out = np.full(t.num_rows, -1, np.int8)
    if "dependent" in context:
        col = t.column("dependent")
        said = np.asarray(col.is_valid().to_numpy(zero_copy_only=False), bool)
        out[said] = np.asarray(col.fill_null(False).to_numpy(zero_copy_only=False), bool)[said]
    if "filter_string" in context and (out < 0).any():
        filters = t.column("filter_string")
        distinct = pc.unique(filters).to_pylist()
        said = {f: dependent_from_filter(f) for f in distinct}
        codes = np.array([-1 if said[f] is None else int(said[f]) for f in distinct], np.int8)
        at = pc.index_in(filters, value_set=pa.array(distinct, pa.string())).fill_null(-1).to_numpy()
        from_filter = np.where(at >= 0, codes[np.maximum(at, 0)] if codes.size else -1, -1).astype(np.int8)
        out = np.where(out < 0, from_filter, out).astype(np.int8)
    return out


def _refuse_several_voltages(where: str, cv: np.ndarray | None) -> None:
    """A run of several FAIMS compensation voltages is refused: the sweep
    keys a scan's window by its isolation bounds alone, so both voltages'
    scans would be one window, and a peptide transmitted at one shows
    evidence in every other scan of it (the gate passed 0 of 6 planted
    peptides with two voltages, 6 of 6 with one; review of 2026-11-09, A1).
    Keying windows by voltage would not be enough: a query stays eligible
    at both, and its evidence runs would still interleave."""
    if cv is None:
        return
    seen = np.unique(cv[~np.isnan(cv)])
    if seen.size > 1:
        raise ValueError(
            f"{where} is a multi-CV FAIMS run (compensation voltages {', '.join(f'{v:g}' for v in seen)}); "
            f"the sweep does not separate voltages yet. Split it by CV first."
        )


#: ``_scan_metadata``'s default: hash the bundle for its run identity.
_HASH = object()


def _scan_metadata(bundle: Path, window: tuple[int, int] | None = None, *, source=_HASH, axis=None) -> Ledger:
    """The bundle's scans as a ledger, with no points counted yet; a scan
    outside ``window`` (the half-open scan range a sweep reads) is marked
    not read. ``source`` is the run's identity when the caller has it (a
    sweep's parent hashes the bundle once and hands it on, Codex's third
    review of §1.5), None where nothing will join by it; by default it is
    hashed here. With ``axis`` (an ``MzAxis``) the acquired ranges are on
    its corrected m/z (``Ledger.on_axis``)."""
    path = bundle / "scan_metadata.parquet"
    context = [c for c in _SCAN_CONTEXT if c in pq.read_schema(path).names]
    t = pq.read_table(path, columns=["scan", "level", "rt", "isolation_lower", "isolation_upper", *context], partitioning=None).sort_by("scan")
    n = t.num_rows

    def opt(name):
        return _f64(t.column(name).cast(pa.float64()).fill_null(np.nan)) if name in context else None

    cv = opt("faims_cv")
    from constellation.massspec.acquisition_structure import impute_injection_times, refuse_unsupported

    # The one test the browser and the .dia export use too (review A13).
    refuse_unsupported(t, f"{bundle} cannot be swept")
    scan = t.column("scan").to_numpy().astype(np.int64)
    level = t.column("level").to_numpy().astype(np.int8)
    tic, iit = opt("tic"), opt("iit")
    imputed = None
    if iit is not None and tic is not None:
        iit, imputed = impute_injection_times(level, iit, tic)
    floor = opt("intensity_floor")

    def strings(name):
        return encode_strings(t.column(name)) if name in context else (None, ())

    centroider, vocabulary = strings("centroider")
    analyzer, analyzers = strings("analyzer")
    activation, activations = strings("activation_type")
    gaps = gaps_from_windows(t.column("scan_windows").to_pylist()) if "scan_windows" in context else (None, None, None)
    charge = (t.column("precursor_charge").cast(pa.int8()).fill_null(0).to_numpy().astype(np.int8)
              if "precursor_charge" in context else None)
    monoisotopic = opt("monoisotopic_mz_override")
    dependent = _dependent_scans(t, context)
    ledger = Ledger(
        scan=scan,
        level=level,
        rt=_f64(t.column("rt")),
        lower=_f64(t.column("isolation_lower")),
        upper=_f64(t.column("isolation_upper")),
        n_points=np.zeros(n, dtype=np.int64),
        tic=tic,
        iit=iit,
        scan_lower=opt("scan_window_lower"),
        scan_upper=opt("scan_window_upper"),
        parent=_parent_rows(scan, level, opt("precursor_scan"), cv),
        peak_count=(t.column("peak_count").cast(pa.int64()).fill_null(-1).to_numpy().astype(np.int64)
                    if "peak_count" in context else None),
        read=None if window is None else (scan >= window[0]) & (scan < window[1]),
        iit_imputed=imputed,
        floor=floor,
        centroider=centroider,
        centroiders=vocabulary,
        gap_offsets=gaps[0],
        gap_lower=gaps[1],
        gap_upper=gaps[2],
        analyzer=analyzer,
        analyzers=analyzers,
        activation=activation,
        activations=activations,
        collision_energy=opt("collision_energy"),
        precursor_mz=opt("precursor_mz"),
        precursor_charge=charge,
        monoisotopic_mz=monoisotopic,
        dependent=dependent,
        source=run_identity(bundle) if source is _HASH else source,
    )
    return ledger if axis is None else ledger.on_axis(axis)


#: A file earlier sweeps kept beside a bundle's points, holding its run
#: identity under each file's name, size and modification time. No longer
#: read or written (Codex's third review of §1.5): a stat cannot say that a
#: file's bytes are the ones hashed.
RUN_IDENTITY_FILE = ".run_identity.json"


def run_identity(bundle: Path, *, read=None) -> str:
    """The run a bundle's scans are of (``Ledger.source``): an xxh3-128
    digest over the content digests (``precursor_major.read_bundle``, every
    byte) of its peak parts and scan metadata, so two bundles are one run
    only when their points and scans are. Read afresh at every call (or
    from ``read``, the bundle's files read already by the caller): a
    sweep asks once, in its parent, hands its workers the identity, and
    reads the files again before it returns (:func:`verify_run`), as window
    totals do before they are kept. On RF30 (4.5 GB of peaks) a read is 4
    to 20 s by the machine's load.

    Until Codex's second review of §1.5 it digested the peak parts' names
    and sizes only: two peak lists of equal size and scan metadata,
    intensities [100, 21, 79] and [100, 22, 78], were one run, and one's
    window totals gave the other a share of 0.955 where its own gave 1.
    Until its third review the digest was kept in ``.run_identity.json``
    and read again while each file's name, size and modification time were
    unchanged. Until its fourth review the process kept the identities it
    had hashed while every file's device, inode, size and times were
    unchanged, and a file written through a writable memory mapping keeps
    all of those: its old identity was taken for its new points, and the
    old run's totals with them (21 over 22, a share of 0.955 where its own
    gave 1). No stat says that a file's bytes are the ones read, so none is
    trusted to."""
    import xxhash

    from constellation.massspec.precursor_major import bundle_files, check_digests, read_bundle

    bundle = Path(bundle)
    if read is None:
        read = read_bundle(bundle)
    # Given, it must be current, and read_bundle's (its stat sealed with it).
    check_digests(bundle, read)
    names = [f.relative_to(bundle).as_posix() for f in bundle_files(bundle)]
    described = json.dumps({"files": [[name, d] for name, (_, d) in zip(names, read.digests, strict=True)]})
    return xxhash.xxh3_128_hexdigest(described.encode())


def verify_run(bundle: Path, identity: str, what: str, *, read=None) -> None:
    """Refuse a bundle whose files are no longer the run ``identity`` was
    read from: what was made from them (``what``) mixes two states of it.
    Codex's fourth review of §1.5 replaced the peak parts after a sweep's
    parent had hashed them and before its workers read them, and after
    window totals had been hashed and before they were summed: each result
    named one run and held another's points (22 over 21), and the totals
    were kept under the first run's key, where a later sweep of it found
    them. ``read`` (``precursor_major.read_bundle``'s, taken when the
    identity was read): the files' stat it holds must also be unchanged: a rewrite through new files
    that ends in the same bytes (``convert --force`` replaces each part)
    can have been read half-way by a worker and still give the same
    digests (the Claude review of §1.5)."""
    from constellation.massspec.precursor_major import stat_stamp

    if read is not None and stat_stamp(bundle) != read.stamp:
        raise ValueError(f"{bundle}: its peak parts or scan metadata changed during {what} (their files were "
                         f"replaced or their times changed), so it may hold points of two states of the run: run it "
                         f"again on a bundle no one is writing")  # fmt: skip
    if run_identity(bundle) != identity:
        raise ValueError(f"{bundle}: its peak parts or scan metadata changed during {what}, so it would hold one "
                         f"run's points under another's identity: run it again on a bundle no one is writing")  # fmt: skip


def _parent_rows(scan: np.ndarray, level: np.ndarray, recorded, cv) -> np.ndarray:
    """Each scan's parent (``parent_scans``) as a row of a ledger of
    ``scan`` (in scan order), -1 for none or one not in it."""
    from constellation.massspec.acquisition_structure import parent_scans

    parent = parent_scans(scan, level, recorded, cv)
    pos = np.searchsorted(scan, parent)
    pos_c = np.minimum(pos, max(scan.size - 1, 0))
    found = (parent >= 0) & (pos < scan.size) & (scan[pos_c] == parent) if scan.size else parent >= 0
    return np.where(found, pos_c, -1).astype(np.int64)


def _sorted_within_scans(offsets: np.ndarray, mz: np.ndarray) -> np.ndarray | None:
    """A permutation that sorts each scan's points by m/z (stably), or None
    when they already are."""
    if mz.size < 2:
        return None
    # Not ascending, a NaN among them included (NaN sorts last): a NaN
    # compared as never less, so [500, NaN, 400] was taken as sorted and
    # its finite points left out of order (Codex's second review of §1.5).
    with np.errstate(invalid="ignore"):
        down = np.flatnonzero(~(np.diff(mz) >= 0))
    if down.size == 0:
        return None
    starts = offsets[1:-1]
    # A drop across a scan boundary is not disorder.
    inner = down[~np.isin(down + 1, starts)]
    if inner.size == 0:
        return None
    row = np.repeat(np.arange(offsets.size - 1), np.diff(offsets))
    return np.lexsort((mz, row))


def _bundle_blocks(
    bundle: Path, meta: Ledger, settings: SweepSettings, axis, *, blocks: Iterable[ScanBlock] | None = None,
    levels: Sequence[int] | None = None,
) -> Iterator[_Block]:
    names = _carried(settings, levels)
    if blocks is None:
        blocks = iter_scan_blocks(bundle, **_point_kw(names), block_rows=settings.block_rows)
    from constellation.massspec.sweep.features import columns_for

    wanted = columns_for(names)
    for b in blocks:
        at = np.searchsorted(meta.scan, b.scan)
        at_c = np.minimum(at, meta.n - 1)
        missing = meta.scan[at_c] != b.scan
        if missing.any():
            raise ValueError(
                f"{bundle}: points of scan {int(b.scan[missing][0])} have no row in scan_metadata.parquet"
            )
        counts = np.diff(b.offsets)
        meta.n_points[at] = counts
        _fill_floors(meta, at, b.offsets, b.columns["intensity"])
        n = int(b.offsets[-1])
        columns = {c: b.columns[c] if c in b.columns else np.full(n, np.nan) for c in wanted}
        yield _make_block(meta, at, b.scan, b.offsets, b.columns["mz"], b.columns["intensity"],
                          ragged_arange(np.zeros(b.n_scans, np.int64), counts), axis, levels,
                          features=_by_level(settings, levels), columns=columns)  # fmt: skip


def _fill_floors(meta: Ledger, at: np.ndarray, offsets: np.ndarray, intensity: np.ndarray) -> None:
    """Each whole scan's lowest intensity, for scans whose bundle recorded
    none (``Ledger.fill_floor``)."""
    counts = np.diff(offsets)
    has = counts > 0
    if not has.any() or not (meta.floor_source[at[has]] == 0).any():
        return
    lowest = np.minimum.reduceat(np.asarray(intensity, np.float64), offsets[:-1][has])
    meta.fill_floor(at[has], lowest)


def _placed(offsets: np.ndarray, mz: np.ndarray, intensity: np.ndarray, point_index: np.ndarray,
            columns: Mapping[str, np.ndarray]):  # fmt: skip
    """A block's points without those of non-finite m/z, each kept point
    with its stored position (``point_index``): a point with no m/z is no
    measurement, so it takes no part in anything a sweep does with a scan's
    points, among them choosing its most intense (the evidence gate's top
    peaks), ranking them (``percentile``) and matching. Until Codex's third
    review of §1.5 only the kernels dropped them, after the gate had ranked
    them: a NaN of intensity 2 put the one valid fragment out of the top
    peak, and the query failed the gate."""
    finite = np.isfinite(mz)
    if finite.all():
        return offsets, mz, intensity, point_index, columns
    n_scans = offsets.size - 1
    scan_of = np.repeat(np.arange(n_scans, dtype=np.int64), np.diff(offsets))
    kept = np.zeros(n_scans + 1, np.int64)
    np.cumsum(np.bincount(scan_of[finite], minlength=n_scans), out=kept[1:])
    return kept, mz[finite], intensity[finite], point_index[finite], {c: v[finite] for c, v in columns.items()}


def _make_block(meta: Ledger, at: np.ndarray, scan: np.ndarray, offsets: np.ndarray, mz: np.ndarray,
                intensity: np.ndarray, point_index: np.ndarray, axis,
                levels: Sequence[int] | None = None, *, features: Mapping[int, Sequence[str]] | None = None,
                columns: Mapping[str, np.ndarray] | None = None) -> _Block:  # fmt: skip
    """A block of whole scans (ledger rows ``at``), each scan's points in
    stored order: the m/z axis corrected and each scan's points sorted by
    the corrected m/z, each keeping its stored position. Only ``levels``
    (all, when not given) are corrected, the levels a plan matches: the
    others are never matched, and correcting them refused a sweep of MS2
    whose curve could not be applied at MS1 (Codex, 2026-11-10).
    ``features`` ({level: names}) are computed for each level's points once
    its scans are sorted, from ``columns`` (the instrument columns they
    read, in stored order) and the ledger's TIC and injection time."""
    mz = mz.astype(np.float64, copy=False)
    intensity = intensity.astype(np.float64, copy=False)
    level = meta.level[at]
    if axis is not None:
        point_level = np.repeat(level, np.diff(offsets))
        mz = mz.copy()
        for lvl in np.unique(level):
            if levels is not None and int(lvl) not in levels:
                continue
            sel = point_level == lvl
            mz[sel] = axis.corrected(int(lvl), mz[sel])
    columns = dict(columns or {})
    offsets, mz, intensity, point_index, columns = _placed(offsets, mz, intensity, point_index, columns)
    perm = _sorted_within_scans(offsets, mz)
    if perm is not None:
        mz, intensity, point_index = mz[perm], intensity[perm], point_index[perm]
        columns = {c: v[perm] for c, v in columns.items()}
    computed = {}
    if features:
        n_scans = at.size
        tic = meta.tic[at] if meta.tic is not None else np.full(n_scans, np.nan)
        iit = meta.iit[at] if meta.iit is not None else np.full(n_scans, np.nan)
        computed = _block_features(features, level, offsets, intensity, columns, tic, iit)
    return _Block(
        scan=scan,
        level=level,
        rt=meta.rt[at],
        lower=meta.lower[at],
        upper=meta.upper[at],
        offsets=offsets,
        mz=mz,
        intensity=intensity,
        point_index=point_index,
        features=computed,
        ledger=meta,
        ledger_rows=np.asarray(at, np.int64),
    )


def _table_blocks(table: pa.Table, block_rows: int, levels: Sequence[int],
                  features: Mapping[int, Sequence[str]] | None = None) -> tuple[list[_Block], Ledger]:  # fmt: skip
    names = set(table.column_names)
    # Only the levels matched are sorted: a scan of another level is never read.
    t = table.filter(pc.is_in(table.column("level"), pa.array(list(levels), table.schema.field("level").type)))
    t = t.sort_by([("rt", "ascending"), ("scan", "ascending"), ("mz", "ascending")])
    n = t.num_rows
    if n == 0:
        empty = np.empty(0)
        return [], Ledger(empty.astype(np.int64), empty.astype(np.int8), empty, empty, empty,
                          empty.astype(np.int64))  # fmt: skip
    scan = t.column("scan").to_numpy(zero_copy_only=False).astype(np.int64)
    starts = np.r_[0, np.flatnonzero(scan[1:] != scan[:-1]) + 1]
    offsets = np.r_[starts, n].astype(np.int64)
    nan = np.full(n, np.nan)
    lower = _f64(t.column("isolation_lower")) if "isolation_lower" in names else nan
    upper = _f64(t.column("isolation_upper")) if "isolation_upper" in names else nan
    cv = _f64(t.column("faims_cv").cast(pa.float64()).fill_null(np.nan))[starts] if "faims_cv" in names else None
    _refuse_several_voltages("the table of points", cv)
    level = t.column("level").to_numpy(zero_copy_only=False).astype(np.int8)[starts]
    # The table's scans are in time order; the parent rule wants scan order.
    by_scan = np.argsort(scan[starts], kind="stable")
    parent = np.full(starts.size, -1, np.int64)
    rows = _parent_rows(scan[starts][by_scan], level[by_scan], None, None if cv is None else cv[by_scan])
    parent[by_scan] = np.where(rows >= 0, by_scan[np.maximum(rows, 0)], -1)
    ledger = Ledger(
        scan=scan[starts],
        level=level,
        rt=_f64(t.column("rt"))[starts],
        lower=lower[starts],
        upper=upper[starts],
        n_points=np.diff(offsets),
        parent=parent,
    )
    if starts.size:
        ledger.fill_floor(np.arange(starts.size), np.minimum.reduceat(_f64(t.column("intensity")), starts))
    mz = _f64(t.column("mz"))
    intensity = _f64(t.column("intensity"))
    point_index = ragged_arange(np.zeros(starts.size, np.int64), np.diff(offsets))
    from constellation.massspec.sweep.features import columns_for

    # A table has no TIC or injection time: those features are null.
    features = features or {}
    columns = {c: _f64(t.column(c).cast(pa.float64()).fill_null(np.nan)) if c in names else nan
               for c in columns_for([n for names_ in features.values() for n in names_])}  # fmt: skip
    blocks = []
    s0 = 0
    while s0 < starts.size:
        s1 = int(np.searchsorted(offsets, offsets[s0] + block_rows, side="left"))
        s1 = min(max(s1, s0 + 1), starts.size)
        a, z = offsets[s0], offsets[s1]
        b_offsets, b_mz, b_intensity, b_point, b_columns = _placed(
            offsets[s0 : s1 + 1] - a, mz[a:z], intensity[a:z], point_index[a:z],
            {c: v[a:z] for c, v in columns.items()})  # fmt: skip
        blocks.append(
            _Block(
                scan=ledger.scan[s0:s1],
                level=ledger.level[s0:s1],
                rt=ledger.rt[s0:s1],
                lower=ledger.lower[s0:s1],
                upper=ledger.upper[s0:s1],
                offsets=b_offsets,
                mz=b_mz,
                intensity=b_intensity,
                point_index=b_point,
                features=_block_features(features, ledger.level[s0:s1], b_offsets, b_intensity, b_columns,
                                         np.full(s1 - s0, np.nan), np.full(s1 - s0, np.nan))
                if features else {},  # fmt: skip
                ledger=ledger,
                ledger_rows=np.arange(s0, s1, dtype=np.int64),
            )
        )
        s0 = s1
    return blocks, ledger


# ── the map ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _MapOut:
    matches: Matches
    evidence: Evidence
    claims: Claims
    #: The marker that follows a block's last window group (an empty part).
    ends_block: bool = False
    #: The cells this part's window group could match: its queries'
    #: channels times its scans, ignoring retention-time intervals (the
    #: spill's estimate scales by them; :func:`_cells_by_window`).
    cells: int = 0
    #: Shadow counts of the cells the settings give them (``sweep.shadows``).
    shadows: Shadows = field(default_factory=Shadows.empty)

    @classmethod
    def concat(cls, parts: list[_MapOut]) -> _MapOut:
        return cls(
            Matches.concat([p.matches for p in parts]),
            Evidence.concat([p.evidence for p in parts]),
            Claims.concat([p.claims for p in parts]),
            cells=sum(p.cells for p in parts),
            shadows=Shadows.concat([p.shadows for p in parts]),
        )

    @property
    def rows(self) -> int:
        """What it holds, in rows: matches, evidence counts, claims and shadows."""
        return self.matches.n + self.evidence.n + self.claims.n + self.shadows.n


def _map_block(block: _Block, plan: QueryPlan, settings: SweepSettings, *, matches: bool = True,
               evidence: bool = True, only: np.ndarray | None = None) -> _MapOut:  # fmt: skip
    """A block's matches, evidence and claims, all its window groups at once."""
    return _MapOut.concat(list(_map_block_parts(block, plan, settings, matches=matches, evidence=evidence,
                                                only=only)))  # fmt: skip


def _map_parts(blocks: Iterable[_Block], plan: QueryPlan, settings: SweepSettings) -> Iterator[_MapOut]:
    """Every block's matches, evidence and claims, a window group at a time:
    one stream, so a sweep that has to stop holding them part way through a
    block hands the rest of it on (to the disk map) instead of finishing the
    block in memory first."""
    for block in blocks:
        yield from _map_block_parts(block, plan, settings)
        yield _BLOCK_END


_BLOCK_END = _MapOut(Matches.concat([]), Evidence.concat([]), Claims.empty(), ends_block=True)


def _map_block_parts(block: _Block, plan: QueryPlan, settings: SweepSettings, *, matches: bool = True,
                     evidence: bool = True, only: np.ndarray | None = None) -> Iterator[_MapOut]:  # fmt: skip
    """A block's matches, evidence and claims one window group at a time, so
    a caller can write them out before the next group's are made: a block
    is sized in points, and at proteome scale its matches (61 per point on
    a GPF run) outgrew any run size until 2026-11-09. ``matches`` and
    ``evidence`` say which to make (claims come with matches); ``only`` (a
    mask over the plan's queries) matches those queries alone, as when the
    gate has already been decided."""
    gate = settings.gate if evidence else None
    want_matches = matches
    for level in plan.levels:
        channels = plan.channels_for_level(level)
        if channels is None or channels.n == 0:
            continue
        rows = np.flatnonzero(block.level == level)
        timed = rows[~np.isnan(block.rt[rows])]
        if timed.size == 0:
            # A scan without a retention time is never eligible
            # (pair_eligible); one of them used to make min/max NaN and
            # leave every scan of the level in the block unmatched.
            continue
        tolerance, unit = settings.tolerance(level)
        # A gate over channels of their own tolerances is refused before any
        # layout reads a scan (``_check_gate``).
        own_tolerance = channels.tolerance is not None
        rule = settings.rule_for(level)
        counts = channels.counts()
        rt_lo, rt_hi = plan.rt_bounds(level)
        active = active_queries(
            rt_lo, rt_hi, counts > 0 if only is None else (counts > 0) & only,
            float(block.rt[timed].min()), float(block.rt[timed].max()),
        )  # fmt: skip
        groups = isolation_groups(
            active, block.lower[rows], block.upper[rows], rows, gate=level > 1,
            points=plan.isolation_points if level > 1 else None, isolation=plan.isolation,
        )
        assigned = plan.assigned_scan if level > 1 else None

        def eligible(query: np.ndarray, row: np.ndarray) -> np.ndarray:
            return pair_eligible(query, block.rt[row], block.scan[row], rt_lo, rt_hi, assigned)

        def stored(row: np.ndarray, point: np.ndarray) -> np.ndarray:
            at = block.offsets[row] + np.maximum(point, 0)
            return np.where(point >= 0, block.point_index[at], -1)

        carried = settings.features_for(level)
        shadowed = settings.shadows_for(level) if want_matches else None
        charge_of = channels.fragment_charge if channels.kind == FRAGMENTS else channels.precursor_charge

        def features_of(row: np.ndarray, point: np.ndarray) -> dict[str, np.ndarray]:
            """The level's point features of each match's point; NaN where a
            rule aggregated several points."""
            at = block.offsets[row] + np.maximum(point, 0)
            return {name: np.where(point >= 0, block.features[name][at], np.nan) for name in carried}

        for g in groups:
            matches_out, evidence_out, claims, shadows_out = [], [], [], []
            n = counts[g.queries]
            channel_at = ragged_arange(channels.offsets[g.queries], n)
            channel_query = np.repeat(g.queries, n)
            channel_mz = channels.mz[channel_at]
            # A channel's own tolerance where it has one (window channels, §1.5).
            tol, tol_unit = (channels.tolerance[channel_at], channels.tolerance_unit) if own_tolerance \
                else (tolerance, unit)  # fmt: skip
            kw = dict(kernel=settings.kernel, crossover=settings.crossover,
                      max_elements=settings.kernel_elements)  # fmt: skip
            m = (match_group(block.mz, block.intensity, block.offsets, g.rows, channel_mz, rule,
                             tol, tol_unit, **kw) if want_matches else None)  # fmt: skip
            if m is not None and m.n:
                row = g.rows[m.row]
                query = channel_query[m.channel]
                ok = eligible(query, row)
                if ok.any():
                    row, query, sel = row[ok], query[ok], np.flatnonzero(ok)
                    channel = channel_at[m.channel[sel]] - channels.offsets[query]
                    point = stored(row, m.point[sel])
                    matches_out.append(
                        Matches(query=query, level=np.full(sel.size, level, np.int8),
                                scan=block.scan[row], channel=channel, point_index=point, mz=m.mz[sel],
                                intensity=m.intensity[sel], n_points=m.n_points[sel],
                                features=features_of(row, m.point[sel]))  # fmt: skip
                    )
                    if settings.claims and rule.name not in WINDOW_RULES:
                        claims.append(find_claims(level, block.scan[row], point, query, channel,
                                                  m.mz[sel], m.intensity[sel]))  # fmt: skip
            if shadowed is not None:
                # Each channel's positions on its ion's own isotopes (neither
                # a hit nor exposed: M7, M2, S2; the plan's one rule for every
                # path, ``QueryPlan.own_positions_at``).
                own = plan.own_positions_at(level, channel_at, shadowed)
                shadows_out.append(_group_shadows(block, g.rows, channel_mz, charge_of[channel_at], channel_query,
                                                  channel_at - channels.offsets[channel_query], m, eligible,
                                                  shadowed, level, kw, (rt_lo, rt_hi), assigned, own))  # fmt: skip
            if want_matches and settings.claims and rule.name in WINDOW_RULES:
                # A sum (or any) is one match per window; its claims are the window's points.
                a = match_group(block.mz, block.intensity, block.offsets, g.rows, channel_mz,
                                AllWithin(), tol, tol_unit, **kw)  # fmt: skip
                row = g.rows[a.row]
                query = channel_query[a.channel]
                ok = eligible(query, row)
                row, query, sel = row[ok], query[ok], np.flatnonzero(ok)
                claims.append(find_claims(level, block.scan[row], stored(row, a.point[sel]), query,
                                          channel_at[a.channel[sel]] - channels.offsets[query], a.mz[sel],
                                          a.intensity[sel]))  # fmt: skip
            if gate is not None and (level > 1 or gate.min_isotopes is not None):
                ev_at, ev_query = channel_at, channel_query
                if level > 1:
                    # A fragment isotope its window could not have sent is no
                    # evidence (``evidence.possible_channels``; Codex's review of §1.3).
                    can = possible_channels(plan, channels, channel_at, channel_query, block.lower[g.rows[0]],
                                            block.upper[g.rows[0]])  # fmt: skip
                    if not can.all():
                        ev_at, ev_query = channel_at[can], channel_query[can]
                evidence_out.append(
                    count_evidence(block.mz, block.intensity, block.offsets, g.rows, block.scan, channels,
                                   ev_at, ev_query, eligible, tolerance, unit, gate.top_peaks,
                                   by_charge=level == 1)  # fmt: skip
                )
            yield _MapOut(Matches.concat(matches_out), Evidence.concat(evidence_out), Claims.concat(claims),
                          cells=int(counts[g.queries].sum()) * int(g.rows.size),
                          shadows=Shadows.concat(shadows_out))  # fmt: skip


def _group_shadows(block, rows, channel_mz, charge, channel_query, ordinal, m, eligible, shadowed: ShadowSettings,
                   level: int, kw, bounds: tuple[np.ndarray, np.ndarray],
                   assigned: np.ndarray | None = None,
                   own: np.ndarray | None = None) -> Shadows:  # fmt: skip
    """One window group's shadows (``sweep.shadows``): of its matched cells
    (``m``, the level's matches, held to eligibility), or of every eligible
    cell, matched or not. Eligible cells are found from each query's
    interval (``bounds``, its retention-time bounds at the level), or for a
    query with an assigned scan (``assigned``, fragments) from that scan
    alone, and expanded to its channels a chunk of ``max_elements`` cells at
    a time: until Codex's review of §1.5 every scan of the group was paired
    with every channel first (1.6 GB of indices for 1,000 scans and 100,000
    channels) and held to eligibility after, and until its third review a
    query with an assigned scan was paired with every scan of its interval
    first (132 MB for 2,000 such queries over one window). The (query, scan)
    pairs are built a budget of them at a time too. Each cell is matched in
    its own scan alone (:func:`_shadow_rows`)."""
    # The group's measured points, made once for every chunk of its cells
    # (Codex's second re-review of PR A, C: made per chunk, a growing group
    # was compacted once per budget of cells, quadratic in its scans).
    points = None

    def group_points():
        nonlocal points
        if points is None:
            points = _shadow_points(block, rows, shadowed)
        return points

    if shadowed.cells == "matched":
        if m is None or m.n == 0:
            return Shadows.empty()
        ok = eligible(channel_query[m.channel], rows[m.row])
        cell_row, cell_channel = m.row[ok], m.channel[ok]
        # A rule giving a cell several points gives it one shadow.
        if cell_row.size:
            keep = np.r_[True, (cell_row[1:] != cell_row[:-1]) | (cell_channel[1:] != cell_channel[:-1])]
            cell_row, cell_channel = cell_row[keep], cell_channel[keep]
        return _shadow_rows(block, rows, channel_mz, charge, channel_query, ordinal, cell_row, cell_channel,
                            shadowed, level, kw, own, points=group_points())  # fmt: skip
    if channel_query.size == 0 or rows.size == 0:
        return Shadows.empty()
    # The group's queries, each with its channels together.
    start = np.flatnonzero(np.r_[True, channel_query[1:] != channel_query[:-1]])
    n_ch = np.diff(np.r_[start, channel_query.size])
    queries = channel_query[start]
    budget = _shadow_budget(shadowed, kw)
    out: list[Shadows] = []

    def emit(pair_q: np.ndarray, pair_row: np.ndarray) -> None:
        """The cells of (query, row) pairs, held to the whole rule, a chunk
        of the budget at a time."""
        ok = eligible(queries[pair_q], rows[pair_row])
        pair_q, pair_row = pair_q[ok], pair_row[ok]
        ends = np.cumsum(n_ch[pair_q])
        done, at = 0, 0
        while at < pair_q.size:
            stop = max(int(np.searchsorted(ends, done + budget, side="right")), at + 1)
            q = pair_q[at:stop]
            n = n_ch[q]
            out.append(_shadow_rows(block, rows, channel_mz, charge, channel_query, ordinal,
                                    np.repeat(pair_row[at:stop], n), ragged_arange(start[q], n), shadowed, level,
                                    kw, own, points=group_points()))  # fmt: skip
            done, at = int(ends[stop - 1]), stop

    fixed = np.zeros(queries.size, bool) if assigned is None else assigned[queries] >= 0
    if fixed.any():
        # A query with an assigned scan has that scan's row of the group, or none.
        f = np.flatnonzero(fixed)
        scans = block.scan[rows]
        by_scan = np.argsort(scans, kind="stable")
        want = assigned[queries[f]]
        at = np.minimum(np.searchsorted(scans[by_scan], want), max(rows.size - 1, 0))
        hit = scans[by_scan[at]] == want
        emit(f[hit].astype(np.int64), by_scan[at[hit]].astype(np.int64))
    free = np.flatnonzero(~fixed)
    if free.size:
        # Each query's scans by its interval, a budget of pairs at a time.
        rt = block.rt[rows]
        by_rt = np.argsort(rt, kind="stable")  # NaN last, never inside an interval
        rt_sorted = rt[by_rt]
        lo, hi = bounds
        first = np.searchsorted(rt_sorted, lo[queries[free]], side="left")
        n_rows = np.maximum(np.searchsorted(rt_sorted, hi[queries[free]], side="right") - first, 0)
        cum = np.cumsum(n_rows)
        a = 0
        while a < free.size:
            done = int(cum[a - 1]) if a else 0
            b = max(int(np.searchsorted(cum, done + budget, side="right")), a + 1)
            k = n_rows[a:b]
            emit(np.repeat(free[a:b], k).astype(np.int64), by_rt[ragged_arange(first[a:b], k)])
            a = b
    return Shadows.concat(out)


def _shadow_budget(shadowed: ShadowSettings, kw) -> int:
    """Cells per call of :func:`shadow_cells`: each is looked for at every
    shift, and a call holds about :data:`_SHADOW_ARRAYS` arrays of its
    positions at once (the binary search's bounds, targets and steps), so
    all of them together stay within the kernel's elements."""
    per_cell = 1 if shadowed.count == "points" else len(shadowed.shifts)
    return max(int(kw.get("max_elements") or (1 << 21)) // (per_cell * _SHADOW_ARRAYS), 1)


#: How many position-sized arrays :func:`shadows.shadow_cells` holds at once.
_SHADOW_ARRAYS = 8


def _shadow_points(block, rows, shadowed: ShadowSettings) -> tuple:
    """The points a group's shadows are looked for among: its scans' points
    (m/z, intensity, offsets, rows), under ``measured`` without those of no
    measured intensity (``shadows.measured_points``, the rows then
    renumbered 0.. in ``rows``' order)."""
    from constellation.massspec.sweep.shadows import measured_points

    points = (block.mz, block.intensity, block.offsets, rows)
    if shadowed.measured:
        points = measured_points(block.mz, block.intensity, block.offsets, rows) or points
    return points


def _shadow_rows(block, rows, channel_mz, charge, channel_query, ordinal, cell_row, cell_channel,
                 shadowed: ShadowSettings, level: int, kw, own: np.ndarray | None = None, *,
                 points: tuple | None = None) -> Shadows:  # fmt: skip
    """The shadows of the cells (``cell_row``, ``cell_channel``) that have
    any, a bounded chunk of them at a time, each cell's positions matched in
    its own scan alone (``shadows.shadow_cells``). A cell whose channel its
    scan did not acquire (``Ledger.acquired``, as the cell view judges it)
    is given none (Codex's second review of §1.5 found a shadow row for one
    the cell view did not have). Each row carries how many of its positions
    the scan acquired (``exposed``) and how many of those were hit
    (``exposed_hits``: a hit at a position not acquired, from a point within
    the tolerance of it but inside the range, is in the pilot's ``count``
    and not in a rate over ``exposed``; Codex's third review of §1.5 found
    40 hits over 39 exposed). A position on the cell's ion's own isotopes
    (``own``: each channel's ``shadows.own_positions`` bit mask, from
    ``QueryPlan.own_positions_at``) is neither (M7, M2, S2). ``points`` are
    the group's (:func:`_shadow_points`), made once by the caller for all
    its calls."""
    from constellation.massspec.sweep.shadows import exposure

    budget = _shadow_budget(shadowed, kw)
    ledger = getattr(block, "ledger", None)
    ledger_rows = getattr(block, "ledger_rows", None)
    if points is None:
        points = _shadow_points(block, rows, shadowed)
    out = []
    for a in range(0, cell_row.size, budget):
        cr, cc = cell_row[a : a + budget], cell_channel[a : a + budget]
        if ledger is not None and ledger_rows is not None:
            seen = ledger.acquired(ledger_rows[rows[cr]], channel_mz[cc])
            if not seen.all():
                cr, cc = cr[seen], cc[seen]
        mine = None if own is None else np.asarray(own, np.int64)[cc]
        at, count, intensity, hits = shadow_cells(*points, channel_mz, charge, cr, cc, shadowed, finite=True,
                                                  measured=shadowed.measured, own=mine,
                                                  max_elements=kw.get("max_elements"))  # fmt: skip
        if at.size == 0:
            continue
        c = cc[at]
        row = rows[cr[at]]
        exposed, acquired = exposure(ledger if ledger_rows is not None else None,
                                     ledger_rows[row] if ledger_rows is not None else row, channel_mz[c], charge[c],
                                     shadowed, mask=True, own=None if mine is None else mine[at])  # fmt: skip
        out.append(Shadows(query=channel_query[c], level=np.full(at.size, level, np.int8),
                           scan=block.scan[row], channel=ordinal[c], count=count, intensity=intensity, hits=hits,
                           exposed=exposed, exposed_hits=_exposed_hits(shadowed, count, hits, acquired)))  # fmt: skip
    return Shadows.concat(out)


def _exposed_hits(shadowed: ShadowSettings, count: np.ndarray, hits: np.ndarray, acquired: np.ndarray) -> np.ndarray:
    """The hits at positions acquired: the bits of ``hits`` in ``acquired``,
    or under ``points`` (one position, the channel's own) the count where it
    was acquired."""
    if shadowed.count == "points":
        # One position, hit or not: the occupancy is 1 where it holds any
        # point, whatever the count (the bench's h, kept in ``count``). The
        # count was put over an exposure of 1 until Codex's fourth review of
        # §1.5, a "rate" of 3 for three points near the ion.
        return np.where((acquired & 1) & (count > 0), 1, 0).astype(np.int64)
    both = np.ascontiguousarray(hits & acquired, np.int64)
    if hasattr(np, "bitwise_count"):  # numpy 2
        return np.bitwise_count(both).astype(np.int64)
    return np.unpackbits(both.view(np.uint8)).reshape(-1, 64).sum(axis=1).astype(np.int64)
def _load_axis(bundle: Path, settings: SweepSettings):
    """The m/z curve a sweep corrects by: the copy :func:`sweep` read
    (``_mz_axis_curve``) where it has one, else read from the bundle, and
    refused if its values are not the ones the sweep resolved
    (``_mz_axis_digest``)."""
    if settings.mz_axis is None:
        return None
    if settings._mz_axis_curve is not None:
        return settings._mz_axis_curve
    from constellation.massspec.mz_axis import load_mz_axis

    axis = load_mz_axis(bundle, settings.mz_axis)
    if axis is None:
        raise ValueError(f"{bundle.name} has no measured m/z axis to apply")
    if settings._mz_axis_digest is not None and axis.content_digest() != settings._mz_axis_digest:
        raise ValueError(f"{bundle.name}: m/z axis {settings.mz_axis!r} was saved again during the sweep "
                         "(its values are not the ones the sweep resolved)")  # fmt: skip
    return axis


def _fragment_level(plan: QueryPlan) -> int | None:
    return next((lv for lv in plan.levels if lv > 1), None)


def _sorted_shadows(sh: Shadows) -> Shadows:
    """Shadow rows by (query, level, scan, channel): one order for every path."""
    return sh.take(order_by(sh.query, sh.level, sh.scan, sh.channel)) if sh.n else sh


def _batch(plan, queries, out: _MapOut, ledger, order, settings, shared, *, presorted: bool = False,
           sized_for_cells: bool = True) -> QueryBatch:  # fmt: skip
    """A bucket's batch: matches sorted for reducers, and the gate decided.
    ``presorted``: the matches and evidence already are (a slice of a
    sweep's sorted whole), so they are not sorted again.
    ``sized_for_cells``: whether the bucket was sized by its cells
    (``QueryBatch.sized_for_cells``)."""
    if presorted:
        matches, evidence, shadows = out.matches, out.evidence, out.shadows
    else:
        matches = out.matches.sorted(order[ledger.rows_of(out.matches.scan)])
        evidence = out.evidence.take(order_by(out.evidence.query, out.evidence.scan))
        shadows = _sorted_shadows(out.shadows)
    # Every feature the plan's levels carry, whichever levels matched here
    # and whether the matches came from memory or from runs on disk.
    matches = matches.with_features(_carried(settings, plan.levels))
    batch = QueryBatch(plan=plan, queries=queries, matches=matches, scans=ledger, scan_order=order,
                       settings=settings, evidence=evidence, shared=shared,
                       sized_for_cells=sized_for_cells, shadows=shadows)  # fmt: skip
    if settings.gate is None:
        return batch
    frag = _fragment_level(plan)
    has = (
        plan.fragments.counts(queries) > 0
        if plan.fragments is not None and frag is not None
        else np.zeros(queries.size, dtype=bool)
    )
    empty = (np.empty(0, np.int64), np.empty(0, np.int64))
    # Only a query with evidence has a run to find; the rest decide on
    # nothing, so their pairs are not built (a global query's are every scan).
    with_fragments = np.unique(evidence.query[evidence.group == 0])
    with_isotopes = np.unique(evidence.query[evidence.group != 0])
    decision = decide(
        settings.gate, queries, has,
        (lambda: batch.eligible(frag, with_fragments)) if frag is not None else (lambda: empty),
        (lambda: batch.eligible(1, with_isotopes)) if 1 in plan.levels else (lambda: empty),
        evidence, ledger,
    )  # fmt: skip
    return replace(batch, decision=decision)


def _conform(table: pa.Table, schema: pa.Schema, who: str) -> pa.Table:
    """``table`` as ``schema``: the same column names, in its order and
    types. A missing or extra column is the reducer's mistake and is
    refused, naming it; columns are matched by name, never by position
    (a reducer returning two columns in another order had them written
    swapped until 2026-11-07)."""
    names, want = set(table.column_names), set(schema.names)
    if names != want:
        missing, extra = sorted(want - names), sorted(names - want)
        raise ValueError(
            f"reducer {who!r} returned a table that is not its schema"
            + (f"; missing {missing}" if missing else "")
            + (f"; not in its schema {extra}" if extra else "")
        )
    try:
        return pa.table([table.column(f.name).cast(f.type) for f in schema], schema=schema)
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as exc:
        raise ValueError(f"reducer {who!r} returned columns its schema does not take: {exc}") from exc


def outputs_of(reducer: Reducer) -> dict[str, pa.Schema]:
    """A reducer's outputs, by name: its ``outputs``, or the one named
    ``name`` of ``schema`` (a reducer of one table)."""
    outputs = getattr(reducer, "outputs", None)
    if outputs is not None:
        return dict(outputs)
    return {reducer.name: reducer.schema}


def joins_by_run(reducer: Reducer) -> bool:
    """Whether a reducer joins what it is given to something else of the
    run by scan number (window totals, ``sweep.windows``), and so needs the
    ledger to name the run (``Ledger.source``, ``run_identity``): its true
    ``joins_by_run`` attribute. Only then does a sweep read the run's
    identity, every byte of its peak parts and scan metadata, before and
    after; a reducer that joins without saying so is refused by what it
    joins (``WindowTotals.check``: a ledger of no run)."""
    return bool(getattr(reducer, "joins_by_run", False))


def _reduce(batch: QueryBatch, reducers: Sequence[Reducer]) -> list[dict[str, pa.Table]]:
    """Each reducer's output tables by name, each held to its schema."""
    passing = batch.passing() if any(r.gated for r in reducers) else None
    out = []
    for r in reducers:
        got = r.reduce(passing if r.gated else batch)
        schemas = outputs_of(r)
        if isinstance(got, pa.Table):
            if len(schemas) != 1:
                raise ValueError(f"reducer {r.name!r} declares outputs {sorted(schemas)} but returned one table")
            got = {next(iter(schemas)): got}
        if set(got) != set(schemas):
            raise ValueError(f"reducer {r.name!r} returned outputs {sorted(got)}, not its {sorted(schemas)}")
        out.append({name: _conform(got[name], schemas[name], f"{r.name}:{name}" if name != r.name else name)
                    for name in schemas})  # fmt: skip
    return out


def _check_outputs(reducers: Sequence[Reducer], settings: SweepSettings) -> None:
    """Output names are unique across reducers, and not the claims'."""
    seen: dict[str, str] = {}
    for r in reducers:
        for name in outputs_of(r):
            if name == CLAIMS and settings.claims:
                raise ValueError(f"reducer {r.name!r} names an output {CLAIMS!r}, the claims' own")
            if name in seen:
                raise ValueError(f"reducers {seen[name]!r} and {r.name!r} both name an output {name!r}")
            seen[name] = r.name


def _check_gate(plan: QueryPlan, settings: SweepSettings) -> None:
    """Refuse a gate no query could pass: the gate counts distinct fragment
    ions, so a plan keeping fewer than ``min_fragments`` channels per query
    passes nothing (until 2026-11-09 a top 5 passed 0 of 1,756 targets
    with no word)."""
    gate = settings.gate
    if gate is None:
        return
    # The gate counts by each level's tolerance, not a channel's own. Asked
    # here, before either layout reads anything: inside the map, a sweep
    # refused it only where a block held a scan of the level, so the
    # precursor-major one accepted what the scan-major one refused (Codex's
    # second review of §1.5).
    for level in plan.levels:
        channels = plan.channels_for_level(level)
        if channels is not None and channels.tolerance is not None and (level > 1 or gate.min_isotopes is not None):
            raise ValueError(f"MS{level}'s channels have tolerances of their own, which the evidence gate "
                             "does not count by: sweep them without a gate")  # fmt: skip
    top = getattr(plan.settings, "top_fragments", None)
    if top is None or not any(level > 1 for level in plan.levels):
        return
    if top < gate.min_fragments:
        raise ValueError(
            f"the plan keeps the top {top} fragments of each query, fewer than the gate's min_fragments "
            f"{gate.min_fragments}: no query could pass"
        )


def sweep(
    source: Path | str | pa.Table,
    plan: QueryPlan,
    settings: SweepSettings,
    *,
    reducers: Sequence[Reducer] = (),
    workers: int = 1,
    work_dir: Path | str | None = None,
    progress: ProgressCallback | None = None,
    scan_range: tuple[int, int] | None = None,
    rt_range: tuple[float, float] | None = None,
    layout: str = "scan_major",
    spill_dir: Path | str | None = None,
) -> SweepResult:
    """Sweep ``source`` for ``plan``'s queries and reduce the matches.

    In memory unless ``workers > 1`` or a ``work_dir`` is given, or what the
    map holds outgrows ``settings.memory_rows`` (tested after every window
    group). In memory the queries are still reduced in buckets of about
    ``settings.reduce_rows`` built rows, as on disk; the outputs are held.
    On disk the bundle is cut into
    scan ranges (from its footers, so the cut does not depend on
    ``workers``), each range's matches are written to ``work_dir`` in sorted
    runs of at most ``settings.run_rows``, and each bucket of queries is
    reduced from them, ``workers`` processes at a time for both. The outputs
    are the same tables either way, and the same bytes whatever the number
    of workers; a file written from a sweep on disk keeps its parts' row
    groups, so it differs from an in-memory sweep's file in those alone.
    Each sweep writes a directory of its own, ``work_dir/sweep-<id>/``
    (``SweepResult.work``), which no later sweep into the same
    ``work_dir`` removes or rewrites; it is the caller's to remove. Without
    a ``work_dir`` a temporary one is made in ``spill_dir`` (the system's
    temporary directory by default), kept while the result is, so its
    outputs are read as asked; a spill the directory has no room for is
    refused before it starts. With ``settings.claims`` the
    claims table is the ``point_claims`` output. A reducer gives one output
    (``name``, ``schema``) or several (``outputs``, a name → schema mapping,
    with ``reduce`` returning a name → table mapping); output names are
    unique across reducers.

    ``scan_range=(first, last)`` or ``rt_range=(t0, t1)`` (inclusive) sweeps
    part of the run: only those scans are read, so only they are eligible
    (zero-filled, gated, counted); an RT range reads the scans between the
    first and last whose time falls in it. The range is recorded in every
    output's metadata (``x.massspec.sweep.scan_range``).

    ``layout='precursor_major'`` reads the bundle's precursor-major layout
    a unit of queries at a time and reduces each unit where it is read
    (``sweep.precursor_major``): no match is written, so a search's sweep
    costs its reducers' rows and not its matches. A query's rows are the
    ones the scan-major sweep gives it; an output's parts come in units of
    queries in precursor m/z order (``x.massspec.sweep.layout`` in its
    metadata), and the in-memory matches are not kept (``matches`` None).
    """
    if not isinstance(source, pa.Table):  # either layout: a sweep matches a run's scans in time
        require_scans(read_bundle_manifest(Path(source)), source, "a sweep")
    _check_outputs(reducers, settings)
    # A plan made or edited otherwise than by compile_queries is held to its
    # queries' chemistry here, as writing it for the workers holds it, so a
    # sweep in memory and one on disk take and refuse the same plans (the
    # third Claude review of §1.3, M-1).
    plan._verify()
    _check_gate(plan, settings)
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, not {layout!r}")
    if scan_range is not None and rt_range is not None:
        raise ValueError("give a scan_range or an rt_range, not both")
    window = _window(source, scan_range, rt_range)
    if settings.mz_axis is not None and not isinstance(source, pa.Table):
        # A curve that cannot be applied at a level the plan matches is refused
        # here, before any work, not from inside a worker.
        axis = _load_axis(Path(source), settings)
        for level in plan.levels:
            axis.check_level(level)
        # Resolved once, here: every worker of either layout and the result
        # name the same curve. Scan-major resolved ``latest`` again in each
        # worker, so a curve saved mid-sweep was named on a result corrected
        # with the older one (until 2026-11-11; review E10).
        # And its contents: a curve saved again under its key holds other
        # values, which totals made on the earlier one must not be taken for
        # (``sweep.windows``; Codex's second review of §1.5).
        settings = replace(settings, mz_axis=axis.key, _mz_axis_digest=axis.content_digest(), _mz_axis_curve=axis)
    elif settings.mz_axis is None:
        settings = replace(settings, _mz_axis_digest=None, _mz_axis_curve=None)
    # The run, read once here for every reader (none for a table of points),
    # and only where a reducer joins what it is given to something else of
    # the run by scan (``joins_by_run``: window totals); its files' digests
    # are also the precursor-major layout's key (Codex's fourth review of
    # §1.5: they were read once for each). Every sweep of a bundle read the
    # whole of it twice for an identity nothing else uses, 5–38 s on RF30
    # for a sweep of one scan (the Claude review of §1.5).
    # Precursor-major reads its layout and the scan metadata, never the
    # peaks, so what it read is held by those files' stat (``layout_stamp``)
    # rather than by the peaks read again: the layout's key held it to the
    # run when it was found current, and a layout rebuilt under the sweep
    # changes its files (the Claude review of §1.5: the peaks, which it does
    # not read, were read again, and the layout it read was not checked).
    bundle_read, read = None, None
    if not isinstance(source, pa.Table) and (layout == "precursor_major" or any(map(joins_by_run, reducers))):
        from constellation.massspec.precursor_major import layout_stamp, read_bundle

        bundle_read = read_bundle(Path(source))
        if layout == "precursor_major":
            read = layout_stamp(Path(source))
            # The scan metadata the layout's stat holds is the one digested:
            # its stat when digested (the last of ``stamp``) and now (the
            # first of ``read``) agree (the Claude review of §1.5, its second
            # pass: a scan metadata replaced between the two was read by the
            # workers under the first's identity).
            if read[0] != bundle_read.stamp[-1]:
                raise ValueError(f"{source}: its scan metadata changed as the sweep began: run it again on a "
                                 f"bundle no one is writing")  # fmt: skip
    joined = bundle_read is not None and any(map(joins_by_run, reducers))
    settings = replace(settings, _run=run_identity(Path(source), read=bundle_read) if joined else None)
    # A labelled plan takes experimental paths (PI, 2026-12-26: no labelled
    # test data): warned once a sweep, here, and named in every output's
    # metadata; its parts and workers do not warn again.
    shadowed = any(lv in plan.levels and sh.exclude_own for lv, sh in (settings.shadows or {}).items())
    experimental, warned = begin_experimental(plan, shadowed)
    settings = replace(settings, _experimental=tuple(plan.experimental_paths(levels=plan.levels, shadows=shadowed)))
    try:
        if layout == "precursor_major":
            from constellation.massspec.sweep.precursor_major import sweep_precursor_major

            result = sweep_precursor_major(source, plan, settings, reducers, workers, work_dir, progress, window,
                                           spill_dir=spill_dir, read=bundle_read)  # fmt: skip
        else:
            result = _sweep(source, plan, settings, reducers, workers, work_dir, progress, window,
                            spill_dir=spill_dir)  # fmt: skip
    finally:
        if warned is not None:
            _EXPERIMENTAL_WARNED.reset(warned)
    if read is not None or settings._run is not None:
        # The points read are the run named: read again, after the workers
        # (Codex's fourth review of §1.5: points replaced after the parent
        # read them gave a result naming one run and holding another's),
        # and their files the ones read (a rewrite ending in the same bytes).
        # Precursor-major: the files it read unchanged (above), and where a
        # reducer joins by run, the scan metadata it read (the run's scans,
        # under the identity) read again by its bytes, which a write through
        # a memory mapping changes and its stat does not (the Claude review
        # of §1.5, its second pass); the peaks it does not read.
        try:
            if read is not None:
                from constellation.massspec.precursor_major import content_digest, layout_stamp

                if layout_stamp(Path(source)) != read:
                    raise ValueError(f"{source}: its precursor-major layout or scan metadata changed during the "
                                     f"sweep, so it may hold points of two states of the run: run it again on a "
                                     f"bundle no one is writing")  # fmt: skip
                if settings._run is not None and content_digest(Path(source) / "scan_metadata.parquet") != \
                        bundle_read.digests[-1][1]:  # fmt: skip
                    raise ValueError(f"{source}: its scan metadata changed during the sweep, so the scans read "
                                     f"are not the run named: run it again on a bundle no one is writing")  # fmt: skip
            else:
                verify_run(Path(source), settings._run, "the sweep", read=bundle_read)
        except BaseException:
            if result.work is not None:
                shutil.rmtree(result.work, ignore_errors=True)
            raise
    stamp = {}
    if window is not None:
        stamp[b"x.massspec.sweep.scan_range"] = f"{window[0]},{window[1] - 1}".encode()
        if rt_range is not None:
            stamp[b"x.massspec.sweep.rt_range"] = f"{float(rt_range[0])!r},{float(rt_range[1])!r}".encode()
    if settings.point_features:
        # The features its reducers were given, level by level (§1.4); a
        # sweep asking none is stamped as before.
        from constellation.massspec.sweep.features import describe

        stamp[b"x.massspec.sweep.point_features"] = json.dumps(describe(settings.point_features)).encode()
    if settings.rules:
        # A level's own rule (§1.5): the rule every level swept was matched
        # by, the default's included (only the levels given were, until
        # Codex's second review of §1.5, so a changed default left the
        # stamp alone); a sweep of one rule is stamped as before.
        stamp[b"x.massspec.sweep.rules"] = json.dumps(
            {str(lv): settings.rule_for(lv).name for lv in sorted(set(plan.levels))}).encode()  # fmt: skip
    if experimental:
        stamp[EXPERIMENTAL_KEY] = json.dumps(experimental).encode()
    if settings.shadows:
        stamp[b"x.massspec.sweep.shadows"] = json.dumps(
            {str(lv): sh.describe() for lv, sh in sorted(settings.shadows.items())}).encode()  # fmt: skip
    if stamp:
        for name in result.schemas:
            result.metadata[name] = {**result.metadata.get(name, {}), **stamp}
            _merge_experimental(result, name)
    return result


def experimental_union(*raws: bytes | None) -> bytes | None:
    """The experimental paths several marks name (``EXPERIMENTAL_KEY``
    values, JSON lists), each once, in the order first named; None for none."""
    paths: list[str] = []
    for raw in raws:
        for path in [] if raw is None else json.loads(raw):
            if path not in paths:
                paths.append(path)
    return json.dumps(paths).encode() if paths else None


def _merge_experimental(result: SweepResult, name: str) -> None:
    """The output ``name``'s experimental mark, as the result's metadata
    carries it to ``table`` and ``write``: the reducer's own (its output
    schema's, which may name paths beyond the sweep's, D63) and the sweep's,
    in that order (Codex's third review of PR A, M4: the sweep's stamp
    replaced the reducer's, so its part files named three paths and its
    table two)."""
    own = (result.schemas[name].metadata or {}).get(EXPERIMENTAL_KEY)
    stamped = result.metadata.get(name, {}).get(EXPERIMENTAL_KEY)
    merged = experimental_union(own, stamped)
    if merged is not None:
        result.metadata[name] = {**result.metadata.get(name, {}), EXPERIMENTAL_KEY: merged}


def _window(source, scan_range, rt_range) -> tuple[int, int] | None:
    """The half-open scan range ``[lo, hi)`` a sweep reads, or None for all."""
    if scan_range is None and rt_range is None:
        return None
    if scan_range is not None:
        first, last = (int(x) for x in scan_range)
        if last < first:
            raise ValueError(f"scan_range must be (first, last) with first <= last; got {scan_range!r}")
        return first, last + 1
    t0, t1 = (float(x) for x in rt_range)
    if t1 < t0:
        raise ValueError(f"rt_range must be (start, end) with start <= end; got {rt_range!r}")
    if isinstance(source, pa.Table):
        scan, rt = source.column("scan").to_numpy(), _f64(source.column("rt"))
    else:
        meta = pq.read_table(Path(source) / "scan_metadata.parquet", columns=["scan", "rt"], partitioning=None)
        scan, rt = meta.column("scan").to_numpy(), _f64(meta.column("rt"))
    inside = scan[(rt >= t0) & (rt <= t1)]
    if inside.size == 0:
        return 0, 0
    return int(inside.min()), int(inside.max()) + 1


def _sweep(source, plan, settings, reducers, workers, work_dir, progress, window, *, spill_dir=None) -> SweepResult:
    if isinstance(source, pa.Table):
        if window is not None:
            scans = source.column("scan")
            source = source.filter(pc.and_(pc.greater_equal(scans, window[0]), pc.less(scans, window[1])))
        if settings.mz_axis is not None:
            raise ValueError("an m/z axis belongs to a bundle; a table of points has none to apply")
        if workers > 1 or work_dir is not None:
            raise ValueError("a table of points is swept in memory; give a bundle to use workers")
        blocks, ledger = _table_blocks(source, settings.block_rows, plan.levels, _by_level(settings, plan.levels))
        parts, held = [], 0
        for part in _map_parts(blocks, plan, settings):
            parts.append(part)
            held += part.rows
            if held > settings.memory_rows:
                # A table of points has no disk path to carry on along.
                raise MemoryError(
                    f"over {settings.memory_rows} rows (matches, evidence, claims) from a table of points, "
                    f"which is swept in memory: write it as a bundle to sweep it on disk, or raise memory_rows"
                )
        out = _MapOut.concat(parts)
        return _reduce_in_memory(out, plan, ledger, settings, reducers, None, spill_dir=spill_dir)
    bundle = Path(source)
    read_bundle_manifest(bundle)
    if workers <= 1 and work_dir is None:
        axis = _load_axis(bundle, settings)
        ledger = _scan_metadata(bundle, window, source=settings._run, axis=axis)
        emit_start(progress, "sweep", total=0, message=bundle.name)
        parts, held, matched_cells = [], 0, 0
        stream = (
            iter_scan_blocks(bundle, **_point_kw(_carried(settings, plan.levels)),
                             block_rows=settings.block_rows, scan_range=window)
            if window is not None
            else None
        )
        mapped = _map_parts(_bundle_blocks(bundle, ledger, settings, axis, blocks=stream, levels=plan.levels),
                            plan, settings)  # fmt: skip
        for part in mapped:
            parts.append(part)
            held += part.rows
            matched_cells += part.cells
            if held > settings.memory_rows:
                # Too much to hold: what is held becomes the first run of a
                # sweep on disk, which carries on from the next window group
                # (until 2026-11-10, from the next whole block).
                need = _spill_estimate(bundle, ledger, held, window, matched_cells, plan,
                                       per_row=_spill_bytes_per_row(settings, plan.levels))  # fmt: skip
                emit_done(progress, "sweep", message=f"over {settings.memory_rows} rows; on disk")
                return _on_temporary_disk(bundle, plan, settings, reducers, 1, progress,
                                          resume=(ledger, mapped, parts), window=window, spill_dir=spill_dir,
                                          need=need)  # fmt: skip
        out = _MapOut.concat(parts)
        result = _reduce_in_memory(out, plan, ledger, settings, reducers, axis, spill_dir=spill_dir)
        emit_done(progress, "sweep", message=f"{out.matches.n} matches")
        return result
    if work_dir is None:
        return _on_temporary_disk(bundle, plan, settings, reducers, workers, progress, window=window,
                                  spill_dir=spill_dir)  # fmt: skip
    return _sweep_on_disk(bundle, plan, settings, reducers, workers, own_dir(work_dir), progress, window=window)


def own_dir(work_dir: Path | str) -> Path:
    """A new directory under ``work_dir`` for one sweep: ``sweep-<id>/``. A
    sweep writes only there, so a later sweep into the same ``work_dir``
    never removes or rewrites what an earlier result reads (until
    2026-11-10 both layouts cleared and reused ``work_dir`` itself, so an
    earlier result read the later sweep's rows). Absolute, so a result
    reads its parts after a change of directory (the Claude review of §1.5:
    a relative ``work_dir`` gave parts no ``table()`` found after a chdir)."""
    work = Path(os.path.abspath(work_dir)) / f"sweep-{uuid.uuid4().hex[:16]}"
    work.mkdir(parents=True)
    return work


def _cells_by_window(plan: QueryPlan, ledger: Ledger, rows: np.ndarray) -> int:
    """The cells the plan could match in ledger ``rows`` (a mask): per level
    and isolation window, its queries' channels times its scans, retention
    -time intervals ignored. A rough measure of the matches a stretch of
    the run will give, for the spill's estimates: matches follow the queries
    a window holds, not its points (scaling by points put a spill at 300×
    what it wrote where most windows held no query)."""
    total = 0
    for level in plan.levels:
        channels = plan.channels_for_level(level)
        if channels is None:
            continue
        counts = channels.counts().astype(np.int64)
        at = np.flatnonzero(rows & (ledger.level == level) & ~np.isnan(ledger.rt))
        if at.size == 0:
            continue
        if level == 1:
            total += int(counts.sum()) * int(at.size)
            continue
        lo, hi = ledger.lower[at], ledger.upper[at]
        free = np.isnan(lo) | np.isnan(hi)
        total += int(counts.sum()) * int(free.sum())
        if (~free).any():
            # A window counts the channels of each query whose eligible
            # isotopes' extent its support overlaps (a window falling between
            # two isotopes of one query counts it too: an estimate).
            pairs, n_scans = np.unique(np.stack([lo[~free], hi[~free]], axis=1), axis=0, return_counts=True)
            q_lo, q_hi, has, none = _isotope_extents(plan)
            by_lo, by_hi = np.argsort(q_lo[has]), np.argsort(q_hi[has])
            weight = counts[has]
            cum_lo = np.r_[0, np.cumsum(weight[by_lo])]
            cum_hi = np.r_[0, np.cumsum(weight[by_hi])]
            s_lo, s_hi = plan.isolation.transmission.support(pairs[:, 0], pairs[:, 1])
            starting = cum_lo[np.searchsorted(q_lo[has][by_lo], s_hi, side="right")]
            ended = cum_hi[np.searchsorted(q_hi[has][by_hi], s_lo, side="left")]
            per_window = starting - ended + int(counts[none].sum())
            total += int((per_window * n_scans).sum())
    return total


def _isotope_extents(plan: QueryPlan) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each query's lowest and highest eligible isotope m/z, which queries
    have one, and the queries with none (no precursor m/z)."""
    pt_q, pt_mz, none = plan.isolation_points
    q_lo = np.full(plan.n_queries, np.inf)
    q_hi = np.full(plan.n_queries, -np.inf)
    np.minimum.at(q_lo, pt_q, pt_mz)
    np.maximum.at(q_hi, pt_q, pt_mz)
    return q_lo, q_hi, np.isfinite(q_lo), none


def _spill_estimate(bundle: Path, ledger: Ledger, held: int, window, matched_cells: int | None = None,
                    plan: QueryPlan | None = None, *, per_row: int = SPILL_BYTES_PER_ROW) -> int:  # fmt: skip
    """Bytes a spilled sweep is likely to write: the rows held so far, scaled
    by the cells the plan could match in the scans read (:func:`_cells_by_window`)
    against those of the window groups matched so far (``matched_cells``),
    at ``per_row`` bytes (:func:`_spill_bytes_per_row`). An estimate for a free-space check, not
    a bound. Until 2026-11-11 it scaled by the points read, which a whole
    block counts before its window groups are matched and which include
    levels the plan does not match: a spill early in a block was estimated
    at 0.16 of what it wrote (review E9)."""
    if matched_cells and plan is not None:
        total = _cells_by_window(plan, ledger, ledger.read)
        return int(held * max(total / matched_cells, 1.0) * per_row)
    read = int(ledger.n_points.sum())
    total = None
    path = bundle / "scan_metadata.parquet"
    if "peak_count" in pq.read_schema(path).names:
        t = pq.read_table(path, columns=["scan", "peak_count"], partitioning=None)
        scan = t.column("scan").to_numpy().astype(np.int64)
        count = t.column("peak_count").to_numpy(zero_copy_only=False)
        if not np.isnan(count.astype(np.float64)).any():
            inside = np.ones(scan.size, bool) if window is None else (scan >= window[0]) & (scan < window[1])
            total = int(count[inside].astype(np.int64).sum())
    if total is None:
        total = sum(pq.read_metadata(p).num_rows for p in peak_paths(bundle))
    scale = max(total / max(read, 1), 1.0)
    return int(held * scale * per_row)


def _check_room_on_disk(work: Path, ledger: Ledger, shards, done: int, plan: QueryPlan) -> None:
    """A sweep on disk, once its first shard has written: the bytes written
    so far, scaled by the cells the plan could match in the run against
    those in that shard (:func:`_cells_by_window`), checked against the
    room left (until 2026-11-11 a sweep on disk was never checked; review
    E9)."""
    if shards[done] is None:
        return
    lo, hi = shards[done]
    in_shard = ledger.read & (ledger.scan >= lo) & (ledger.scan < hi)
    shard_cells = _cells_by_window(plan, ledger, in_shard)
    total = _cells_by_window(plan, ledger, ledger.read)
    written = sum(f.stat().st_size for kind in ("matches", "evidence", "claims", "shadows")
                  for f in (work / kind).glob("*.parquet"))  # fmt: skip
    if shard_cells == 0 or written == 0:
        return
    _check_room(work, int(written * total / shard_cells) - written)


def _check_room(where: Path, need: int) -> None:
    """Refuse a spill ``where`` has no room for, before it starts: a spill
    at GPF scale is about 100 GB, and a disk filled part way leaves a
    sweep's files behind with nothing to show for them."""
    free = shutil.disk_usage(where).free
    if need > free:
        raise OSError(
            f"a sweep that no longer fits in memory would spill about {need / 1e9:.1f} GB to {where}, "
            f"which has {free / 1e9:.1f} GB free: pass spill_dir= (or work_dir=) on a disk with room, "
            f"a narrower plan, or a larger memory_rows"
        )


def _on_temporary_disk(bundle, plan, settings, reducers, workers, progress, resume=None, window=None, *,
                       spill_dir=None, need: int | None = None) -> SweepResult:  # fmt: skip
    """A sweep on disk in a temporary directory (in ``spill_dir``, else the
    system's), which lives as long as its result: outputs are read from it
    as asked, and it is removed after. ``resume`` is (ledger, the rest of
    the map's stream of window groups, what is held) of an in-memory sweep
    to carry on, as one shard; ``need`` the bytes it is expected to write,
    checked against the directory's free space first."""
    where = Path(spill_dir) if spill_dir is not None else Path(tempfile.gettempdir())
    where.mkdir(parents=True, exist_ok=True)
    if need is not None:
        _check_room(where, need)
    tmp = Path(tempfile.mkdtemp(prefix="sweep-", dir=where))
    _LOG.info("sweep on disk in %s", tmp)
    try:
        result = _sweep_on_disk(bundle, plan, settings, reducers, workers, tmp, progress, resume=resume, window=window)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    weakref.finalize(result, shutil.rmtree, tmp, True)
    return result


def _sum_levels(settings: SweepSettings, levels: Iterable[int]) -> frozenset[int]:
    """Which of ``levels`` the sweep matches a window at a time (``sum``, ``any``)."""
    return frozenset(int(lv) for lv in levels if settings.rule_for(lv).name in WINDOW_RULES)


def _shared_counts(claims: Claims, n_queries: int, *, sum_levels: frozenset[int] = frozenset()) -> np.ndarray:
    """Per query, its matches whose point another query also claimed. A
    claim is a (point, cell) pair, which is one match under ``nearest`` and
    ``all``; at a level matched with ``sum`` (``sum_levels``) a match is a
    cell over several points, and counts once however many of them are
    shared. A scan's claims are made together, so every claim of a cell is
    in ``claims``."""
    shared = claims.take(np.flatnonzero(claims.n_queries >= 2))
    if not shared.n:
        return np.zeros(n_queries, np.int64)
    summed = np.isin(shared.level, list(sum_levels))
    counts = np.bincount(shared.query[~summed], minlength=n_queries).astype(np.int64)
    if summed.any():
        s = shared.take(np.flatnonzero(summed))
        by = np.lexsort((s.channel, s.query, s.scan, s.level))
        key = [v[by] for v in (s.level, s.scan, s.query, s.channel)]
        first = np.r_[True, np.any([k[1:] != k[:-1] for k in key], axis=0)]
        counts += np.bincount(key[2][first], minlength=n_queries)
    return counts


def _reduce_in_memory(out: _MapOut, plan, ledger, settings, reducers, axis, *, spill_dir=None) -> SweepResult:
    """Reduce what an in-memory sweep matched, in buckets of queries of about
    ``settings.reduce_rows`` built rows (:func:`_reduce_weights`), as a
    sweep on disk does. Buckets are contiguous ascending query ranges and a
    query's rows depend only on that query, so each output is the one call's
    over the whole plan, row for row; what a call builds is bounded. Until
    2026-11-10 the whole plan went to the reducers at once (1,962,000 cells
    in one call where the disk path's largest was 48,000).

    The outputs are held while they fit ``settings.memory_rows`` rows in
    all; past it they are written as parts to a temporary directory (in
    ``spill_dir``, else the system's), which lives as long as the result,
    and every later bucket's are written there too. Until 2026-11-11 they
    were held whole, so a per-cell output outgrew the bound the map is held
    to (1.11 GB held at 5 % of ``memory_rows`` on real data; review E7)."""
    order = ledger.order()
    shared = (_shared_counts(out.claims, plan.n_queries, sum_levels=_sum_levels(settings, plan.levels))
              if settings.claims else None)  # fmt: skip
    matches = out.matches.sorted(order[ledger.rows_of(out.matches.scan)])
    evidence = out.evidence.take(order_by(out.evidence.query, out.evidence.scan))
    shadows = _sorted_shadows(out.shadows)
    counts = np.bincount(matches.query, minlength=plan.n_queries).astype(np.int64)
    buckets = _buckets(_reduce_weights(plan, ledger, settings, reducers, counts), settings.reduce_rows)
    result = SweepResult(scans=ledger, matches=matches, mz_axis=None if axis is None else axis.key)
    collected: list[dict[str, list[pa.Table]]] = [{name: [] for name in outputs_of(r)} for r in reducers]
    spill = _OutputSpill(settings.memory_rows, spill_dir)
    for q0, q1 in buckets or [(0, 0)]:
        m0, m1 = np.searchsorted(matches.query, [q0, q1], side="left")
        e0, e1 = np.searchsorted(evidence.query, [q0, q1], side="left")
        s0, s1 = np.searchsorted(shadows.query, [q0, q1], side="left")
        part = _MapOut(matches.take(np.arange(m0, m1)), evidence.take(np.arange(e0, e1)), Claims.empty(),
                       shadows=shadows.take(np.arange(s0, s1)))  # fmt: skip
        batch = _batch(plan, np.arange(q0, q1, dtype=np.int64), part, ledger, order, settings,
                       None if shared is None else shared[q0:q1], presorted=True,
                       sized_for_cells=_fills(reducers))  # fmt: skip
        for into, tables in zip(collected, _reduce(batch, reducers)):
            for name, table in tables.items():
                into[name].append(table)
        spill.offer(collected)
    for reducer, tables in zip(reducers, collected):
        schemas = outputs_of(reducer)
        for name, parts in tables.items():
            result.schemas[name] = schemas[name]
            if spill.directory is not None:
                result.parts[name] = spill.parts[name]
                continue
            # The caller's in-memory result: a terminal table, made of one
            # bucket's table after another.
            result.tables[name] = parts[0] if len(parts) == 1 else pa.concat_tables(parts)
    if spill.directory is not None:
        result.work = spill.directory
        weakref.finalize(result, shutil.rmtree, spill.directory, True)
    if settings.claims:
        result.tables[CLAIMS] = claims_table(out.claims, plan, ledger, settings.acquisition_id)
        result.schemas[CLAIMS] = SWEEP_POINT_CLAIM_TABLE
    return result


class _OutputSpill:
    """The reducers' outputs of an in-memory sweep, held until they pass
    ``limit`` rows in all and then written as parts (``_reduce_in_memory``)."""

    def __init__(self, limit: int, spill_dir) -> None:
        self.limit = int(limit)
        self.spill_dir = spill_dir
        self.directory: Path | None = None
        self.parts: dict[str, list[Path]] = {}
        self._n = 0

    def offer(self, collected: list[dict[str, list[pa.Table]]]) -> None:
        """After a bucket: write what is held, if it is too much or the
        outputs are already being written."""
        held = sum(t.num_rows for tables in collected for ts in tables.values() for t in ts)
        if self.directory is None and held <= self.limit:
            return
        if self.directory is None:
            where = Path(self.spill_dir) if self.spill_dir is not None else Path(tempfile.gettempdir())
            where.mkdir(parents=True, exist_ok=True)
            self.directory = Path(tempfile.mkdtemp(prefix="sweep-outputs-", dir=where))
            _LOG.info("sweep outputs over %d rows; written to %s", self.limit, self.directory)
        for tables in collected:
            for name, ts in tables.items():
                if not ts:
                    continue
                path = self.directory / name / f"part-{self._n:05d}.parquet"
                _write(ts[0] if len(ts) == 1 else pa.concat_tables(ts), path)
                self.parts.setdefault(name, []).append(path)
                ts.clear()
        self._n += 1


# ── on disk ───────────────────────────────────────────────────────────
#
# A sweep's own directory (work_dir/sweep-<id>/, or a temporary one):
# plan/{queries,channels}.parquet        the plan, read by every worker
# matches/shard-SSSSS-RRRR.parquet       a shard's matches, in runs sorted by query
# evidence/shard-SSSSS-RRRR.parquet      its evidence counts, sorted by query
# shadows/shard-SSSSS-RRRR.parquet       its shadow counts, sorted by query
# claims/shard-SSSSS-RRRR.parquet        its claims, each run sorted by scan and point
# shared/shard-SSSSS.parquet             its shared matches per query
# scans/shard-SSSSS.parquet              the scans a shard read, with points
# scans.parquet                          the ledger, written after the map
# reduce/<name>/part-BBBBB.parquet       a bucket's output per reducer
# reduce/point_claims/part-SSSSS.parquet a shard's claims, sorted as one

_WORKER: dict[str, object] = {}


def _init_worker(registrations=None) -> None:
    import torch

    torch.set_num_threads(1)
    _die_with_parent()
    # The run's experimental warning is the parent's, given once.
    import warnings

    from constellation.core.warnings import ExperimentalWarning

    warnings.simplefilter("ignore", ExperimentalWarning)
    # The caller's custom modifications and losses, which a spawned process
    # does not run (the third Claude review of §1.3, L-1).
    if registrations is not None:
        from constellation.massspec.sweep.queries import register_custom_chemistry

        register_custom_chemistry(registrations)


def _die_with_parent() -> None:
    """Have the kernel stop this worker if the sweep's process dies (Linux
    ``PR_SET_PDEATHSIG``): a sweep killed outright left its spawned workers
    running (until 2026-11-11; review E12). Elsewhere a no-op."""
    import signal
    import sys

    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        pr_set_pdeathsig = 1
        libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)
    except OSError:  # no libc to ask: the parent's own cleanup still runs
        pass


def stop_pool(executor) -> None:
    """Stop a pool now, on a failure or an interrupt: queued work is
    cancelled and running workers are terminated, so nothing keeps working
    for a sweep that will not use it (until 2026-11-11 the pool's exit
    waited for every running task, and a KeyboardInterrupt left the workers
    running; review E12). An inline pool has nothing to stop."""
    if not isinstance(executor, ProcessPoolExecutor):
        return
    processes = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for p in processes:
        if p.is_alive():
            p.terminate()
    for p in processes:
        p.join(timeout=10)


def _worker_plan(work: Path) -> QueryPlan:
    key = f"plan:{work}"
    if key not in _WORKER:
        _WORKER.clear()
        _WORKER[key] = QueryPlan.read(work / "plan")
    return _WORKER[key]  # type: ignore[return-value]


def _read_ledger(path: Path) -> Ledger:
    t = pq.read_table(path, partitioning=None)
    scan = t.column("scan").to_numpy().astype(np.int64)
    ledger = Ledger(
        scan=scan,
        level=t.column("level").to_numpy().astype(np.int8),
        rt=t.column("rt").to_numpy(),
        lower=_f64(t.column("isolation_lower")),
        upper=_f64(t.column("isolation_upper")),
        n_points=t.column("n_points").to_numpy().astype(np.int64),
        tic=_f64(t.column("tic").fill_null(np.nan)),
        iit=_f64(t.column("iit").fill_null(np.nan)),
        scan_lower=_f64(t.column("scan_window_lower").fill_null(np.nan)),
        scan_upper=_f64(t.column("scan_window_upper").fill_null(np.nan)),
        peak_count=t.column("peak_count").fill_null(-1).to_numpy().astype(np.int64),
        read=t.column("read").to_numpy(zero_copy_only=False).astype(bool),
        iit_imputed=t.column("iit_imputed").to_numpy(zero_copy_only=False).astype(bool),
        floor=_f64(t.column("intensity_floor").fill_null(np.nan)),
        floor_source=t.column("floor_source").to_numpy().astype(np.int8),
        collision_energy=_f64(t.column("collision_energy").cast(pa.float64()).fill_null(np.nan)),
        precursor_mz=_f64(t.column("precursor_mz").fill_null(np.nan)),
        precursor_charge=t.column("precursor_charge").fill_null(0).to_numpy().astype(np.int8),
        monoisotopic_mz=_f64(t.column("monoisotopic_mz_override").fill_null(np.nan)),
        dependent=np.asarray(t.column("dependent").cast(pa.int8()).fill_null(-1).to_numpy(), np.int8),
        source=(t.schema.metadata or {}).get(RUN_KEY, b"").decode() or None,
        mz_axis_digest=(t.schema.metadata or {}).get(AXIS_DIGEST_KEY, b"").decode() or None,
    )
    for column, codes, vocabulary in (("centroider", "centroider", "centroiders"), ("analyzer", "analyzer", "analyzers"),
                                      ("activation_type", "activation", "activations")):  # fmt: skip
        found = encode_strings(t.column(column))
        object.__setattr__(ledger, codes, found[0])
        object.__setattr__(ledger, vocabulary, found[1])
    gaps = gaps_from_windows(t.column("scan_windows").to_pylist())
    for name, value in (("gap_offsets", gaps[0]), ("gap_lower", gaps[1]), ("gap_upper", gaps[2])):
        object.__setattr__(ledger, name, value)
    parent = t.column("parent_scan").fill_null(-1).to_numpy().astype(np.int64)
    rows = ledger.scan_rows(parent)
    object.__setattr__(ledger, "parent", np.where(parent >= 0, rows, -1).astype(np.int64))
    return ledger


def _worker_ledger(work: Path) -> tuple[Ledger, np.ndarray]:
    key = f"ledger:{work}"
    if key not in _WORKER:
        ledger = _read_ledger(work / "scans.parquet")
        _WORKER[key] = (ledger, ledger.order())
    return _WORKER[key]  # type: ignore[return-value]


def _shard_name(i: int) -> str:
    return f"shard-{i:05d}.parquet"


def _evidence_table(e: Evidence) -> pa.Table:
    return pa.table(
        {
            "query": pa.array(e.query.astype(np.int32)),
            "group": pa.array(e.group.astype(np.int8)),
            "scan": pa.array(e.scan.astype(np.int32)),
            "n_keys": pa.array(e.n_keys.astype(np.int16)),
            "n_peaks": pa.array(e.n_peaks.astype(np.int16)),
            "n_channels": pa.array(e.n_channels.astype(np.int16)),
            "intensity": pa.array(e.intensity),
        },
        schema=SWEEP_EVIDENCE_TABLE,
    )


def _evidence_from(t: pa.Table) -> Evidence:
    def col(name, dtype):
        return t.column(name).to_numpy().astype(dtype)

    return Evidence(col("query", np.int64), col("group", np.int8), col("scan", np.int64),
                    col("n_keys", np.int64), col("n_peaks", np.int64), col("n_channels", np.int64),
                    col("intensity", np.float64))  # fmt: skip


def _run_name(shard: int, run: int) -> str:
    return f"shard-{shard:05d}-{run:04d}.parquet"


def _map_shard(bundle: str, work: str, index: int, scan_range: tuple[int, int], settings: SweepSettings) -> int:
    """Sweep one scan range; write its matches, evidence and claims as
    sorted runs of at most ``settings.run_rows`` matches, and the scans it
    read. Returns the number of matches."""
    b, w = Path(bundle), Path(work)
    axis = _load_axis(b, settings)
    # The map writes no ledger of its own (the parent's is the run's), so it
    # needs no identity: a shard hashed the whole bundle until Codex's third
    # review of §1.5.
    meta = _scan_metadata(b, source=None, axis=axis)
    plan = _worker_plan(w)
    blocks = iter_scan_blocks(
        b, **_point_kw(_carried(settings, plan.levels)), block_rows=settings.block_rows,
        scan_range=scan_range,
    )
    parts = _map_parts(_bundle_blocks(b, meta, settings, axis, blocks=blocks, levels=plan.levels), plan, settings)
    return _map_stream(w, index, plan, meta, parts, settings)


def _map_stream(
    w: Path,
    index: int,
    plan: QueryPlan,
    meta: Ledger,
    parts: Iterable[_MapOut],
    settings: SweepSettings,
    pending: list[_MapOut] | None = None,
) -> int:
    """Write the stream of window groups ``parts`` (whose scans ``meta``
    counts the points of, as they are read) as shard ``index``, starting
    from ``pending`` parts already made, and the shard's scans. A run is
    written once ``run_rows`` rows are held (matches, evidence and claims
    alike). Returns the number of matches.

    Claims are written with the rest, as sorted runs. A block's window
    groups interleave scan numbers, so runs are not in scan order with one
    another: the claims stage merges them (:func:`_claims_part`). Every
    claim of a point comes in one window group, so each run's shared
    counts are whole. Until 2026-11-11 a whole block's claims were held,
    whatever ``run_rows`` said (14.9× it in a test; review E8)."""
    shared = np.zeros(plan.n_queries, dtype=np.int64) if settings.claims else None
    # The caller's list is emptied as it is written, so what was held in
    # memory is freed rather than kept for the rest of the shard.
    given = pending if pending is not None else []
    pending: list[_MapOut] = []
    held = total = run = 0

    def take(part: _MapOut) -> None:
        nonlocal held, total
        held += part.rows
        total += part.matches.n
        pending.append(part)

    def flush() -> None:
        nonlocal held, run
        if not pending:
            return
        out = _MapOut.concat(pending)
        claims = out.claims
        pending.clear()
        held = 0
        name = _run_name(index, run)
        m = out.matches
        m = m.take(order_by(m.query, m.level, m.scan, m.channel, m.point_index))
        # Sorted runs of at most run_rows each (one window group can hold more).
        for start in range(0, max(m.n, 1), settings.run_rows):
            stop = min(start + settings.run_rows, m.n)
            # Every run with the sweep's whole set of features: one schema.
            _write(m.take(np.arange(start, stop)).table(_carried(settings, plan.levels)),
                   w / "matches" / _run_name(index, run),
                   row_group_size=settings.run_row_group_rows)  # fmt: skip
            run += 1
        if settings.gate is not None:
            e = out.evidence
            _write(_evidence_table(e.take(order_by(e.query, e.group, e.scan))),
                   w / "evidence" / name, row_group_size=settings.run_row_group_rows)  # fmt: skip
        if settings.shadows:
            _write(_sorted_shadows(out.shadows).table(), w / "shadows" / name,
                   row_group_size=settings.run_row_group_rows)  # fmt: skip
        if settings.claims and claims.n:
            _write(claims.sorted().table(), w / "claims" / name, row_group_size=1 << 18)
            shared[:] += _shared_counts(claims, plan.n_queries, sum_levels=_sum_levels(settings, plan.levels))

    for part in given:
        take(part)
    given.clear()
    for part in parts:
        take(part)
        if held >= settings.run_rows:
            flush()
    flush()
    if settings.claims:
        at = np.flatnonzero(shared)
        _write(pa.table({"query": pa.array(at.astype(np.int32)), "n": pa.array(shared[at])}),
               w / "shared" / _shard_name(index))  # fmt: skip
    seen = meta.n_points > 0
    found = seen & (meta.floor_source == 2)
    _write(
        pa.table(
            {
                "scan": pa.array(meta.scan[seen].astype(np.int32)),
                "n_points": pa.array(meta.n_points[seen].astype(np.int32)),
                # A floor the map found, where the bundle records none.
                "floor": pa.array(meta.floor[seen], mask=~found[seen]),
            }
        ),
        w / "scans" / _shard_name(index),
    )
    return total


def _write(table: pa.Table, path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, tmp, **kw)
    tmp.replace(path)


#: Rows a reduce has decoded from sorted runs, in this process (for tests
#: and benchmarks of how much more than its own rows a bucket reads).
READ_STATS = {"rows_decoded": 0, "claims_held": 0}


def _footer(path: Path):
    """A run's footer, read once per process."""
    key = f"footer:{path}"
    if key not in _WORKER:
        _WORKER[key] = pq.read_metadata(path)
    return _WORKER[key]


def _read_range(files: list[Path], q0: int, q1: int) -> pa.Table | None:
    """The rows of queries ``[q0, q1)`` from sorted runs: in each run, only
    the row groups whose ``query`` statistics overlap the range are read."""
    if not files:
        return None
    parts = []
    schema = None
    for f in files:
        meta = _footer(f)
        schema = schema or meta.schema.to_arrow_schema()
        column = meta.schema.to_arrow_schema().get_field_index("query")
        groups = []
        for i in range(meta.num_row_groups):
            stats = meta.row_group(i).column(column).statistics
            if stats is None or not stats.has_min_max or (stats.max >= q0 and stats.min < q1):
                groups.append(i)
        if groups:
            table = pq.ParquetFile(f, metadata=meta).read_row_groups(groups)
            READ_STATS["rows_decoded"] += table.num_rows
            q = table.column("query")
            parts.append(table.filter(pc.and_(pc.greater_equal(q, q0), pc.less(q, q1))))
    # One bucket's rows, for one reducer call: not a hand-off between stages.
    return pa.concat_tables(parts) if parts else schema.empty_table()


def _reduce_bucket(
    work: str, index: int, q0: int, q1: int, reducers: Sequence[Reducer], settings: SweepSettings
) -> list[str]:
    """Reduce queries ``[q0, q1)`` from every shard's outputs; write each
    reducer's part and return their paths."""
    w = Path(work)
    plan = _worker_plan(w)
    ledger, order = _worker_ledger(w)

    def shards(kind: str) -> list[Path]:
        return sorted((w / kind).glob("shard-*.parquet"))

    m = _read_range(shards("matches"), q0, q1)
    matches = Matches.from_table(m) if m is not None else Matches.empty()  # no shard matched anything
    ev = _read_range(shards("evidence"), q0, q1)
    evidence = _evidence_from(ev) if ev is not None else Evidence.empty()
    sh = _read_range(shards("shadows"), q0, q1)
    shadows = Shadows.from_table(sh) if sh is not None else Shadows.empty()
    shared = None
    if settings.claims:
        shared = np.zeros(q1 - q0, dtype=np.int64)
        t = _read_range(shards("shared"), q0, q1)
        if t is not None and t.num_rows:
            np.add.at(shared, t.column("query").to_numpy() - q0, t.column("n").to_numpy())
    queries = np.arange(q0, q1, dtype=np.int64)
    batch = _batch(plan, queries, _MapOut(matches, evidence, Claims.empty(), shadows=shadows), ledger, order,
                   settings, shared, sized_for_cells=_fills(reducers))  # fmt: skip
    out: dict[str, str] = {}
    for tables in _reduce(batch, reducers):
        for name, table in tables.items():
            path = w / "reduce" / name / f"part-{index:05d}.parquet"
            _write(table, path)
            out[name] = str(path)
    return out


#: Rows a claims run is read in, while the runs are merged.
CLAIMS_MERGE_ROWS = 1 << 16


def _claims_part(work: str, index: int, acquisition_id: int) -> list[str]:
    """A shard's claims with their claimants, in scan order, a part per
    merged chunk.

    Each run is sorted (``_map_stream``) but runs interleave scans, so they
    are merged: each run is read :data:`CLAIMS_MERGE_ROWS` rows at a time,
    and every row up to the lowest (scan, point) any run's batch ends on is
    taken, sorted and written. So what is held is a batch per run, never a
    run or the shard (holding them all to sort them as one undid the
    memory bound of a sweep spilled to disk, 2026-11-10). A point's claims
    are all in one run, so the merge on (scan, point) is the full order."""
    w = Path(work)
    plan = _worker_plan(w)
    ledger, _ = _worker_ledger(w)
    out = []
    for n, claims in enumerate(_merged_claims(_shard_runs(w / "claims", index))):
        READ_STATS["claims_held"] = max(READ_STATS["claims_held"], claims.n)
        path = w / "reduce" / CLAIMS / f"part-{index:05d}-{n:04d}.parquet"
        _write(claims_table(claims, plan, ledger, acquisition_id), path)
        out.append(str(path))
    return out


def _merged_claims(files: Sequence[Path]) -> Iterator[Claims]:
    """Claims runs (each sorted, ``Claims.sorted``) merged into one sorted
    stream of chunks (:func:`_claims_part`)."""
    readers = [pq.ParquetFile(f).iter_batches(batch_size=CLAIMS_MERGE_ROWS) for f in files]
    buffers: list[Claims | None] = [None] * len(readers)

    def refill(i: int) -> None:
        while buffers[i] is None or buffers[i].n == 0:
            batch = next(readers[i], None)
            if batch is None:
                buffers[i] = None
                return
            buffers[i] = Claims.from_table(pa.Table.from_batches([batch]))

    def key(c: Claims) -> np.ndarray:
        return (c.scan.astype(np.int64) << 32) | c.point_index.astype(np.int64)

    for i in range(len(readers)):
        refill(i)
    while any(b is not None for b in buffers):
        frontier = min(int(key(b)[-1]) for b in buffers if b is not None)
        taken = []
        for i, b in enumerate(buffers):
            if b is None:
                continue
            k = key(b)
            cut = int(np.searchsorted(k, frontier, side="right"))
            if cut:
                taken.append(b.take(np.arange(cut)))
                buffers[i] = b.take(np.arange(cut, b.n))
                refill(i)
        yield Claims.concat(taken).sorted()


def _shard_runs(directory: Path, index: int) -> list[Path]:
    """A shard's runs in ``directory``, in the order they were written."""
    return sorted(directory.glob(f"shard-{index:05d}-*.parquet"), key=lambda f: int(f.stem.rsplit("-", 1)[1]))


def _fills(reducers) -> bool:
    """Whether a reducer of the sweep builds every cell (declares ``zero_fills``)."""
    return any(getattr(r, "zero_fills", False) for r in reducers)


def _reduce_weights(plan: QueryPlan, ledger: Ledger, settings: SweepSettings, reducers, matches: np.ndarray) -> np.ndarray:
    """Per query, the rows reducing it builds: its matches; with a gate, the
    (scan, query) pairs of a query with matches, whose evidence is walked
    over them; with a reducer that zero-fills, every eligible cell; and its
    shadow rows (one per matched cell, or per eligible cell). So a
    bucket is bounded by what is built, not only by what matched: a
    thousand unmatched global queries cost nothing to gate, and their
    zero-filled trace is sized as the trace it is."""
    weight = matches.astype(np.int64).copy()
    fills = _fills(reducers)
    eligible_shadows = any(sh.cells == "eligible" for sh in settings.shadows.values())
    if any(sh.cells == "matched" for sh in settings.shadows.values()):
        # At most one shadow row per matched cell, and so per match.
        weight += matches.astype(np.int64)
    if settings.gate is None and not fills and not eligible_shadows:
        return weight
    every = np.arange(plan.n_queries, dtype=np.int64)
    for level in plan.levels:
        channels = plan.channels_for_level(level)
        if channels is None:
            continue
        pairs = eligible_counts(plan, ledger, level, every)
        if settings.gate is not None:
            weight += np.where(matches > 0, pairs, 0)
        shadowed = settings.shadows_for(level)
        if fills or (shadowed is not None and shadowed.cells == "eligible"):
            # Every eligible cell, built once by a zero-filling reducer or a
            # shadow row each; both when both (Codex's review of §1.5: the
            # shadows were not counted).
            both = fills and shadowed is not None and shadowed.cells == "eligible"
            weight += pairs * channels.counts() * (2 if both else 1)
    return weight


def _buckets(weights: np.ndarray, target: int) -> list[tuple[int, int]]:
    """Contiguous query ranges of about ``target`` rows each (at least one
    query each), from per-query row counts (:func:`_reduce_weights`)."""
    n = weights.size
    if n == 0:
        return []
    weight = weights.astype(np.int64) + 1
    cum = np.cumsum(weight)
    edges = [0]
    while edges[-1] < n:
        base = cum[edges[-1] - 1] if edges[-1] else 0
        nxt = int(np.searchsorted(cum, base + target, side="right"))
        edges.append(min(max(nxt, edges[-1] + 1), n))
    return list(zip(edges[:-1], edges[1:]))


def _run(executor, fn, jobs, progress, stage, *, first=None) -> list:
    """Run ``jobs`` in ``executor``; ``first`` (if given) is called with the
    first job to finish's index and result, before the rest are waited on."""
    futures = [executor.submit(fn, *job) for job in jobs]
    emit_start(progress, stage, total=len(futures))
    for done, future in enumerate(as_completed(futures), 1):
        if done == 1 and first is not None:
            first(futures.index(future), future.result())
        emit_progress(progress, stage, done, len(futures))
    results = [f.result() for f in futures]
    emit_done(progress, stage, completed=len(futures), total=len(futures))
    return results


class _Inline:
    """The pool's interface, running each task as it is submitted."""

    def submit(self, fn, *args):
        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:  # noqa: BLE001 - handed to the caller, as a pool would
            future.set_exception(exc)
        return future

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _sweep_on_disk(bundle, plan, settings, reducers, workers, work: Path, progress, resume=None,
                   window=None) -> SweepResult:  # fmt: skip
    _WORKER.clear()  # an inline sweep reads its plan through the same cache
    # ``work`` is this sweep's own new directory (``own_dir``, or a temporary
    # one): nothing in it to clear, and nothing of another sweep's to touch.
    plan.write(work / "plan")
    axis = _load_axis(bundle, settings)
    # Read (and checked: a multi-CV run is refused) before any worker starts;
    # its point counts are the shards', filled in after the map.
    ledger = _scan_metadata(bundle, window, source=settings._run, axis=axis)
    # A range is cut into shards of its own (until 2026-11-09 the whole run's
    # shards were trimmed to it, so a range inside one shard ran in one process).
    shards = (
        scan_range_shards(bundle, target_rows=settings.shard_rows, scan_range=window) if resume is None else [None]
    )
    pool = (
        ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init_worker,
                            initargs=(custom_registrations(),))  # fmt: skip
        if workers > 1
        else _Inline()
    )
    try:
        with pool as executor:
            try:
                paths, claim_parts = _on_disk_stages(executor, bundle, plan, settings, reducers, work, progress,
                                                     resume, ledger, shards)  # fmt: skip
            except BaseException:
                stop_pool(executor)
                raise
    except BaseException:
        # Nothing will read a failed sweep's directory: it is this sweep's
        # own (``own_dir``, or a temporary one), so it is removed.
        shutil.rmtree(work, ignore_errors=True)
        raise
    _WORKER.clear()
    result = SweepResult(scans=ledger, matches=None, mz_axis=None if axis is None else axis.key, work=work)
    for reducer in reducers:
        for name, schema in outputs_of(reducer).items():
            result.parts[name] = [Path(p[name]) for p in paths]
            result.schemas[name] = schema
    if settings.claims:
        result.parts[CLAIMS] = [Path(p) for part in claim_parts for p in part]
        result.schemas[CLAIMS] = SWEEP_POINT_CLAIM_TABLE
    return result


def _on_disk_stages(executor, bundle, plan, settings, reducers, work: Path, progress, resume, ledger, shards):
    """The on-disk sweep's map, reduce and claims stages, in ``executor``:
    each reducer's part paths per bucket, and the claims' parts."""
    if resume is None:
        _run(executor, _map_shard,
             [(str(bundle), str(work), i, r, settings) for i, r in enumerate(shards)],
             progress, "sweep: matching", first=lambda i, _: _check_room_on_disk(work, ledger, shards, i, plan))  # fmt: skip
    else:
        meta, blocks, held = resume
        _map_stream(work, 0, plan, meta, blocks, settings, pending=held)
    for f in sorted((work / "scans").glob("shard-*.parquet")):
        t = pq.read_table(f, partitioning=None)
        rows = ledger.rows_of(t.column("scan").to_numpy().astype(np.int64))
        ledger.n_points[rows] = t.column("n_points").to_numpy()
        found = pc.is_valid(t.column("floor")).to_numpy(zero_copy_only=False)
        if found.any():
            ledger.fill_floor(rows[found], t.column("floor").to_numpy(zero_copy_only=False)[found])
    _write(ledger.table(), work / "scans.parquet")
    counts = np.zeros(plan.n_queries, dtype=np.int64)
    for f in sorted((work / "matches").glob("shard-*.parquet")):
        q = pq.read_table(f, columns=["query"], partitioning=None).column("query").to_numpy()
        counts += np.bincount(q, minlength=plan.n_queries)
    buckets = _buckets(_reduce_weights(plan, ledger, settings, reducers, counts), settings.reduce_rows)
    paths = _run(executor, _reduce_bucket,
                 [(str(work), i, q0, q1, tuple(reducers), settings) for i, (q0, q1) in enumerate(buckets)],
                 progress, "sweep: reducing")  # fmt: skip
    claim_parts = (
        _run(executor, _claims_part,
             [(str(work), i, settings.acquisition_id) for i in range(len(shards))],
             progress, "sweep: claims")  # fmt: skip
        if settings.claims
        else []
    )
    return paths, claim_parts
