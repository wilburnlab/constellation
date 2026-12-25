"""The ladder scorer as sweep reducers (ladder-evidence plan §3.4, §3.6).

:class:`LadderScorer` writes one row of :data:`LADDER_EVIDENCE_TABLE` per
eligible (query, MS2 scan), and with ``per_ion`` each in-range ion's
selected row and LLR (:data:`LADDER_ION_TABLE`). :class:`LadderIonReducer`
writes every candidate within the sweep's raw tolerance and every empty
in-range cell, unscored: what a fit reads. :func:`score_ladder` compiles a
run's queries, sweeps it with the scorer and stamps its outputs;
:func:`ladder_precursor_scores` gives ``PRECURSOR_SCORE_TABLE`` rows.

The sweep a scorer needs (:func:`ladder_sweep_settings`): MS2 of one
analyzer, matched by ``all`` at a finite raw tolerance R ≥ max(10 ppm,
W + |μ|) in ppm, the point feature ``percentile`` and the pilot's shadows at
MS2 (40 positions, 1.000495/z, ±20 ppm); the ladder of
``ChannelSettings.for_ladder()``; for a purity g, MS1 matched by ``nearest``
or ``all`` with its window totals. Each reducer checks all of it, and each
batch's targets (a parsed sequence, a positive charge, a population, a
channel), before it scores anything (Codex's review of PR A; plan §3.7,
D8–D25).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.search.ladder.evidence import (
    LadderCells,
    LadderContext,
    check_raw_tolerance,
    ladder_cells,
    sequence_facts,
)
from constellation.massspec.search.ladder.model import N_SHIFTS, SHADOW_PPM, SHADOW_SHIFTS, SHADOW_SPACING
from constellation.massspec.search.ladder.parameters import ParameterSet
from constellation.massspec.search.ladder.schemas import LADDER_EVIDENCE_TABLE, LADDER_ION_TABLE

__all__ = [
    "FEATURE_SET",
    "LadderScorer",
    "LadderIonReducer",
    "ladder_sweep_settings",
    "score_ladder",
    "ladder_precursor_scores",
]

FEATURE_SET = {"name": "ladder-evidence", "version": 1}
#: The sweep's raw MS2 tolerance by default (ppm): the prototype's nearest
#: window, wider than any scoring window so an offset can be applied after.
DEFAULT_RAW_PPM = 30.0
_IDENTITY_COLUMNS = ("target_id", "precursor_id", "peptide_id", "modified_sequence", "is_decoy", "decoy_set")
#: What the ladder's channels are (``ChannelSettings.for_ladder``): the
#: model's classes are of b and y ions without losses at fragment charges
#: 1..min(2, max(1, z − 1)), every one of them (Codex's review of PR A, M6).
_LADDER_FRAGMENTS = {"ion_types": ["B", "Y"], "max_fragment_charge": 2, "fragment_charge_below_precursor": 1,
                     "neutral_losses": None, "top_fragments": None, "min_fragment_mz": None,
                     "precursor_exclusion_th": None}  # fmt: skip


def _check_channels(plan, *, channels: bool = True) -> None:
    """Refuse a plan whose fragment channels are not the ladder the model
    was fitted on (M6): other series, losses (which took the intact ions'
    classes), a floor, an exclusion or a top N (which removed ions the
    model scores as misses), per-channel tolerances (H7). ``channels``
    checks the channels themselves too (a pass over them: a chunk's plan,
    never the whole plan per batch)."""
    d = plan.settings.to_dict()
    got = {k: (sorted(d[k]) if k == "ion_types" else d[k]) for k in _LADDER_FRAGMENTS}
    if got != _LADDER_FRAGMENTS:
        diff = {k: got[k] for k in got if got[k] != _LADDER_FRAGMENTS[k]}
        raise ValueError(f"the ladder model scores the b/y ladder of ChannelSettings.for_ladder(); this plan's "
                         f"fragments differ: {diff}")  # fmt: skip
    fr = plan.fragments
    if fr is None:
        raise ValueError("the ladder scorer needs fragment channels: compile MS2")
    if fr.tolerance is not None:
        raise ValueError("the ladder scorer matches every fragment at the sweep's one raw tolerance: the plan "
                         "gives its channels tolerances of their own")  # fmt: skip
    if channels and fr.n and (np.any(fr.loss != 0) or not np.all((fr.ion_type == 1) | (fr.ion_type == 4))):
        raise ValueError("the ladder's channels are b and y ions without losses")


def check_sweep(batch, ctx: LadderContext) -> None:
    """Refuse a sweep the model was not built for (module docstring), before
    anything is chosen: its MS2 analyzers (H1), its raw tolerance (H7), its
    rule, point features and shadows (M6), and its channels (M6)."""
    settings = batch.settings
    batch.scans.one_analyzer(2, "the ladder scorer")
    tol = settings.tolerances.get(2) if hasattr(settings, "tolerances") else None
    if tol is None:
        raise ValueError("the ladder scorer needs MS2: sweep level 2")
    check_raw_tolerance(batch, ctx.window_ppm, np.zeros(1), ctx.tight_ppm)
    rule = settings.rule_for(2)
    if rule.name != "all":
        raise ValueError(f"the ladder scorer selects among every point within the tolerance: match MS2 by 'all', "
                         f"not {rule.name!r}")  # fmt: skip
    if "percentile" not in settings.features_for(2):
        raise ValueError("the ladder scorer needs the MS2 point feature 'percentile' (SweepSettings.point_features)")
    sh = settings.shadows_for(2)
    if sh is None:
        raise ValueError("the ladder scorer needs MS2 shadows (SweepSettings.shadows)")
    if (sh.count != "positions" or tuple(sh.shifts) != SHADOW_SHIFTS or float(sh.spacing) != SHADOW_SPACING
            or float(sh.tolerance_ppm) != SHADOW_PPM):  # fmt: skip
        raise ValueError(f"the ladder model's chance rate assumes the pilot's shadows ({N_SHIFTS} positions at "
                         f"steps {SHADOW_SHIFTS[0]}..{SHADOW_SHIFTS[-1]} of {SHADOW_SPACING}/z, ±{SHADOW_PPM} ppm, "
                         f"counted by position)")  # fmt: skip
    _check_channels(batch.plan, channels=False)


def check_population(plan, queries: np.ndarray) -> None:
    """Refuse queries of no population or no ladder (Codex's review of PR A,
    H6, M6), at reduce time, so a reducer used directly holds the wrapper's
    rule: a sequence that parses to residues, a positive charge, a non-null
    ``is_decoy`` (an unknown is never made a target), and at least one
    channel."""
    if not queries.size:
        return
    _check_channels(plan, channels=plan.n_queries == queries.size)
    t = plan.targets.take(pa.array(queries))
    for name in ("modified_sequence", "precursor_charge", "is_decoy"):
        if t.column(name).null_count:
            raise ValueError(f"every ladder target needs {name!r}: a b/y ladder is a sequence's at a charge, and "
                             f"a score belongs to targets or to decoys")  # fmt: skip
    if np.any(plan.precursor_charge[queries] < 1):
        raise ValueError("every ladder target needs a positive precursor charge")
    for seq in dict.fromkeys(t.column("modified_sequence").to_pylist()):
        if not seq or sequence_facts(seq)[0] < 1:
            raise ValueError(f"a ladder target's sequence {seq!r} has no residues")
    offsets = plan.fragments.offsets
    empty = np.flatnonzero(offsets[queries + 1] == offsets[queries])
    if empty.size:
        tid = t.column("target_id")[int(empty[0])].as_py()
        raise ValueError(f"target {tid}: its ladder compiled to no channel, so nothing could score it")


def _check_max_queries(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"max_queries must be an integer >= 1; got {value!r}")
    return int(value)


def _identity(plan, local: np.ndarray, acquisition_id: int, pass_: int, role: str) -> dict[str, pa.Array]:
    at = pa.array(local)
    targets = plan.targets
    return {
        "acquisition_id": pa.array(np.full(local.size, acquisition_id, np.int64)),
        "query": pa.array(plan.global_query(local).astype(np.int64)),
        **{name: targets.column(name).take(at) for name in _IDENTITY_COLUMNS},
        "precursor_charge": pa.array(plan.precursor_charge[local].astype(np.int8), mask=plan.precursor_charge[local] < 1),
        "pass": pa.array(np.full(local.size, pass_, np.int8)),
        "role": pa.array([role] * local.size, pa.string()),
    }  # fmt: skip


def _opt(values: np.ndarray, typ: pa.DataType | None = None) -> pa.Array:
    values = np.asarray(values, np.float64)
    return pa.array(values, typ or pa.float64(), mask=np.isnan(values))


def _evidence_rows(batch, lc: LadderCells, ctx: LadderContext, acquisition_id: int, pass_: int, role: str,
                   parameters: str) -> pa.Table:  # fmt: skip
    scans = batch.scans
    n = lc.query.size
    hdr = np.asarray(lc.header_match)
    no_purity = np.isnan(lc.purity)
    col = {
        **_identity(batch.plan, lc.query, acquisition_id, pass_, role),
        "scan": pa.array(scans.scan[lc.row].astype(np.int64)),
        "rt": pa.array(scans.rt[lc.row].astype(np.float64)),
        "mode": pa.array([None if m == "*" else m for m in lc.mode.tolist()], pa.string()),
        "parameter_mode": pa.array(lc.parameter_mode.tolist(), pa.string()),
        "fold": pa.array(np.full(n, lc.fold, np.int8)),
        "evidence": pa.array(lc.evidence.astype(np.float64)),
        "n_ions": pa.array(lc.n_ions.astype(np.int32)),
        "n_in_range": pa.array(lc.n_in_range.astype(np.int32)),
        "n_matched": pa.array(lc.n_matched.astype(np.int32)),
        "n_tight": pa.array(lc.n_tight.astype(np.int32)),
        "n_shared": pa.array(lc.n_shared.astype(np.int32)),
        "transmitted_share": _opt(lc.transmitted_share),
        "purity": _opt(lc.purity),
        "purity_unclipped": _opt(lc.purity_unclipped),
        "purity_partial": pa.array(lc.purity_partial, mask=no_purity),
        "purity_complete": pa.array(lc.purity_complete, mask=np.full(n, not lc.co_isolated)),
        "header_match": pa.array(hdr.astype(np.int8), mask=hdr < 0),
        "header_isotope": pa.array(np.asarray(lc.header_isotope).astype(np.int8), mask=hdr != 1),
        "g": _opt(lc.g),
        "g_bin": pa.array(lc.g_bin.astype(np.int8)),
        "g_source": pa.array(lc.g_source.tolist(), pa.string()),
        "mu_run": pa.array(np.asarray(lc.mu_run, np.float64)),
        "mu_source": pa.array([lc.mu_source] * n, pa.string()),
        "parameters": pa.array([parameters] * n, pa.string()),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_EVIDENCE_TABLE}, schema=LADDER_EVIDENCE_TABLE)


def _ion_rows(batch, lc: LadderCells, ctx: LadderContext, acquisition_id: int, pass_: int, role: str, *,
              candidates: bool, pairs: np.ndarray | None = None) -> pa.Table:  # fmt: skip
    """The selected row of every in-range cell, or (``candidates``) every
    candidate and every empty cell, unscored; each with its pair's identity
    and covariates (M5). ``pairs`` (a mask over ``lc``'s pairs) keeps the
    rows of those pairs alone, before any row is made (competition's
    leaders: Codex's review of PR C, H2)."""
    plan, scans = batch.plan, batch.scans
    window_ppm = ctx.window_ppm
    ch = plan.fragments
    if candidates:
        cell = lc.cand_cell
        point = lc.cand_point
        x = lc.cand_error_raw
        mz_obs, intensity, pct = lc.cand_mz_observed, lc.cand_intensity, lc.cand_percentile
        selected = lc.cand_selected
        err = lc.cand_error
        with np.errstate(invalid="ignore"):
            matched = (point >= 0) & (np.abs(err) <= window_ppm)
        shared = np.where(selected, lc.cell_shared[cell], False)
        llr = np.full(cell.size, np.nan)
    else:
        cell = np.arange(lc.cell_pair.size)
        point, x, mz_obs = lc.cell_point, lc.cell_error_raw, lc.cell_mz_observed
        intensity, pct = lc.cell_intensity, lc.cell_percentile
        selected = np.ones(cell.size, bool)
        err, matched, shared, llr = lc.cell_error, lc.cell_matched, lc.cell_shared, lc.cell_llr
    if pairs is not None:
        sel = np.asarray(pairs, bool)[lc.cell_pair[cell]]
        cell, point, x, mz_obs, intensity, pct, selected, err, matched, shared, llr = (
            np.asarray(a)[sel] for a in (cell, point, x, mz_obs, intensity, pct, selected, err, matched, shared, llr)
        )
    pair = lc.cell_pair[cell]
    q = lc.query[pair]
    chi = lc.cell_channel_index[cell]
    has = point >= 0
    chance = np.asarray(lc.cell_chance_count)[cell]
    ident = _identity(plan, q, acquisition_id, pass_, role)
    col = {
        **ident,
        "scan": pa.array(scans.scan[lc.row[pair]].astype(np.int64)),
        "mode": pa.array([None if m == "*" else m for m in lc.mode[pair].tolist()], pa.string()),
        "channel": pa.array(lc.cell_channel[cell].astype(np.int32)),
        "ion_type": pa.array(ch.ion_type[chi].astype(np.int8)),
        "ion_number": pa.array(lc.cell_ion_number[cell].astype(np.int16)),
        "fragment_charge": pa.array(ch.fragment_charge[chi].astype(np.int8)),
        "ion_class": pa.array(lc.cell_class[cell].astype(np.int16)),
        "mz_theoretical": pa.array(ch.mz[chi].astype(np.float64)),
        "point_index": pa.array(np.where(has, point, 0).astype(np.int32), mask=~has),
        "mz_observed": pa.array(np.asarray(mz_obs, np.float64), mask=~has),
        "error_raw": pa.array(np.asarray(x, np.float64), mask=~has),
        "intensity": pa.array(np.asarray(intensity, np.float64), mask=~has),
        "percentile": pa.array(np.asarray(pct, np.float64), mask=~has),
        "selected": pa.array(selected),
        "error": pa.array(np.asarray(err, np.float64), mask=~has),
        "matched": pa.array(np.asarray(matched, bool)),
        "shared": pa.array(np.asarray(shared, bool)),
        "chance_count": pa.array(np.where(chance < 0, 0, chance).astype(np.int16), mask=chance < 0),
        "g_bin": pa.array(lc.g_bin[pair].astype(np.int8)),
        "g_source": pa.array(lc.g_source[pair].tolist(), pa.string()),
        "fold": pa.array(np.full(cell.size, lc.fold, np.int8)),
        "mu_run": pa.array(np.asarray(lc.mu_run, np.float64)[pair]),
        "llr": _opt(llr),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_ION_TABLE}, schema=LADDER_ION_TABLE)


def _sub_batch(batch, chunk: np.ndarray):
    """``batch`` narrowed to ``chunk`` (an ascending subset of its queries)
    on a plan taken for it (``QueryPlan.take``), its matches and shadows
    renumbered: what a chunk is scored on, so the sweep's per-call work is
    the chunk's and not the whole plan's (Codex's review of PR A, M9). The
    outputs name queries by ``plan.global_query``, as before."""
    from dataclasses import replace as _replace

    from constellation.massspec.sweep.reduce import QueryBatch
    from constellation.massspec.sweep.schedule import ragged_arange

    if chunk.size == batch.plan.n_queries:
        return batch

    def rows_of(query: np.ndarray) -> np.ndarray:
        if query.size == 0:
            return np.empty(0, np.int64)
        if bool((np.diff(query) >= 0).all()):
            lo = np.searchsorted(query, chunk, side="left")
            hi = np.searchsorted(query, chunk, side="right")
            return ragged_arange(lo, hi - lo)
        return np.flatnonzero(np.isin(query, chunk))

    m = batch.matches
    mt = m.take(rows_of(m.query))
    mt = _replace(mt, query=np.searchsorted(chunk, mt.query).astype(np.int64))
    sh = batch.shadows
    st = sh.take(rows_of(sh.query))
    st = _replace(st, query=np.searchsorted(chunk, st.query).astype(np.int64))
    return QueryBatch(plan=batch.plan.take(chunk), queries=np.arange(chunk.size, dtype=np.int64), matches=mt,
                      scans=batch.scans, scan_order=batch.scan_order, settings=batch.settings,
                      sized_for_cells=batch.sized_for_cells, shadows=st)  # fmt: skip


def _chunks(batch, size: int):
    """The batch's queries in runs of at most ``size``, each as a batch of
    its own (:func:`_sub_batch`)."""
    queries = batch.queries
    for start in range(0, queries.size, size):
        yield _sub_batch(batch, queries[start : start + size])


def _co_isolation(sub, totals):
    if totals is None:
        return None
    from constellation.massspec.sweep.windows import co_isolation

    return co_isolation(sub, totals)


@dataclass(frozen=True)
class LadderScorer:
    """E per eligible (query, MS2 scan) as a sweep reducer (module
    docstring). ``totals`` (``sweep.windows.WindowTotals`` of the run) is
    needed for a purity g; ``per_ion`` adds the ion rows; ``max_queries``
    bounds the queries scored at once."""

    context: LadderContext
    totals: Any = None
    acquisition_id: int = 0
    pass_: int = 1
    role: str = "search"
    per_ion: bool = False
    max_queries: int = 2048
    name: ClassVar[str] = "ladder_scorer"
    schema: ClassVar[pa.Schema] = LADDER_EVIDENCE_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True
    _key: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.context.parameters is None:
            raise ValueError("the ladder scorer scores with parameters; LadderIonReducer writes rows for a fit")
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")
        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        object.__setattr__(self, "_key", self.context.parameters.key())

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        out = {"ladder_evidence": LADDER_EVIDENCE_TABLE}
        if self.per_ion:
            out["ladder_ions"] = LADDER_ION_TABLE
        return out

    def reduce(self, batch) -> dict[str, pa.Table]:
        check_sweep(batch, self.context)
        evidence, ions = [], []
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            evidence.append(_evidence_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role,
                                           self._key))  # fmt: skip
            if self.per_ion:
                ions.append(_ion_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role,
                                      candidates=False))  # fmt: skip
        out = {"ladder_evidence": pa.concat_tables(evidence) if evidence else LADDER_EVIDENCE_TABLE.empty_table()}
        if self.per_ion:
            out["ladder_ions"] = pa.concat_tables(ions) if ions else LADDER_ION_TABLE.empty_table()
        return out


@dataclass(frozen=True)
class LadderIonReducer:
    """Every candidate within the sweep's raw tolerance and every empty
    in-range cell of every eligible pair, unscored (LLR null): the rows a
    fit reads (§3.6 B). Every cell needs a chance count, so the sweep's MS2
    shadows are on every eligible cell (``cells="eligible"``)."""

    context: LadderContext
    totals: Any = None
    acquisition_id: int = 0
    max_queries: int = 2048
    pass_: int = 1
    role: str = "search"
    name: ClassVar[str] = "ladder_ions"
    schema: ClassVar[pa.Schema] = LADDER_ION_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("a purity g needs the run's window totals (totals=...)")

    def reduce(self, batch) -> pa.Table:
        check_sweep(batch, self.context)
        if batch.settings.shadows_for(2).cells != "eligible":
            raise ValueError("the ion rows of a fit need a chance count on every cell: MS2 shadows with "
                             "cells='eligible'")  # fmt: skip
        parts = []
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            parts.append(_ion_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role,
                                   candidates=True))  # fmt: skip
        return pa.concat_tables(parts) if parts else LADDER_ION_TABLE.empty_table()


def ladder_sweep_settings(
    *,
    raw_ppm: float = DEFAULT_RAW_PPM,
    acquisition_id: int = 0,
    purity: bool = False,
    ms1_tolerance: tuple[float, str] = (10.0, "ppm"),
    shadow_cells: str = "matched",
    **extra,
):
    """The ``SweepSettings`` a ladder scorer reads (module docstring)."""
    from constellation.massspec.sweep.engine import SweepSettings
    from constellation.massspec.sweep.shadows import ShadowSettings

    tolerances = {2: (float(raw_ppm), "ppm")}
    rules = {2: "all"}
    if purity:
        tolerances[1] = tuple(ms1_tolerance)
        rules[1] = "nearest"
    shadows = ShadowSettings(cells=shadow_cells, shifts=SHADOW_SHIFTS, spacing=SHADOW_SPACING, tolerance_ppm=SHADOW_PPM)
    return SweepSettings(tolerances=tolerances, rules=rules, point_features={2: ("percentile",)},
                         shadows={2: shadows}, acquisition_id=acquisition_id, **extra)  # fmt: skip


def _check_targets(targets: pa.Table) -> None:
    """A ladder needs a sequence and a charge, and a precursor score needs a
    population: refuse targets without them (Codex's design review, L1; an
    empty sequence too, its review of PR A, H6). The reducers check again,
    on each batch's parsed sequences."""
    for name in ("modified_sequence", "precursor_charge", "is_decoy"):
        if name not in targets.column_names or targets.column(name).null_count:
            raise ValueError(f"every ladder target needs {name!r}: a b/y ladder is a sequence's at a charge, and "
                             f"a score belongs to targets or to decoys")  # fmt: skip
    if pc.any(pc.less(targets.column("precursor_charge"), 1)).as_py():
        raise ValueError("every ladder target needs a positive precursor charge")
    if pc.any(pc.equal(pc.utf8_length(targets.column("modified_sequence")), 0)).as_py():
        raise ValueError("every ladder target needs a non-empty modified_sequence")


def _isotopes_needed(plan) -> int:
    """How many isotopes M+0.. a query's MS1 needs for its co-isolation set:
    every one of its envelope with a share of at least the isolation's
    epsilon, the most over the plan (H3)."""
    env = plan.isolation_envelope
    n = np.diff(env.offsets)
    if not n.size or not n.sum():
        return 1
    k = np.arange(env.share.size) - np.repeat(env.offsets[:-1], n)
    keep = env.share >= plan.isolation.epsilon
    return int(k[keep].max()) + 1 if keep.any() else 1


def _digest_arrays(h, *arrays) -> None:
    for a in arrays:
        if a is None:
            h.update(b"\x00none")
            continue
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())


def _plan_digest(plan) -> str:
    """A digest of what the plan's queries are (H4): every target column
    (each value and null, the population and RT bounds among them), and the
    compiled charges, m/z, RT intervals, assigned scans and MS1 brackets."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    t = plan.targets
    for name in t.column_names:
        col = t.column(name).combine_chunks() if t.num_rows else pa.array([], t.schema.field(name).type)
        h.update(name.encode() + b"\x00" + str(col.type).encode())
        nulls = col.is_null().to_numpy(zero_copy_only=False)
        h.update(np.packbits(nulls).tobytes())
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type) or pa.types.is_binary(col.type):
            for v in col.to_pylist():
                b = b"" if v is None else (v.encode() if isinstance(v, str) else bytes(v))
                h.update(len(b).to_bytes(8, "little") + b)
        else:
            filled = col.fill_null(0) if col.null_count else col
            _digest_arrays(h, filled.to_numpy(zero_copy_only=False))
    _digest_arrays(h, plan.precursor_charge, plan.precursor_mz, plan.rt_lo, plan.rt_hi, plan.assigned_scan,
                   plan.ms1_rt_lo, plan.ms1_rt_hi, plan.query_ids)  # fmt: skip
    return h.hexdigest()


def _sweep_record(settings, metadata: dict) -> dict:
    """The sweep's settings that make its rows (H4): tolerances, rules,
    point features, shadows, the m/z axis and its digest, and the stamps it
    put on its outputs (scan and RT range among them)."""
    from constellation.massspec.sweep.features import describe

    return {
        "tolerances": {str(k): [float(v[0]), str(v[1])] for k, v in sorted(settings.tolerances.items())},
        "rule": repr(settings.rule),
        "rules": {str(k): repr(v) for k, v in sorted(settings.rules.items())},
        "point_features": describe(settings.point_features),
        "shadows": {str(k): v.describe() for k, v in sorted(settings.shadows.items())},
        "gate": None if settings.gate is None else repr(settings.gate),
        "mz_axis": settings.mz_axis,
        "mz_axis_digest": getattr(settings, "_mz_axis_digest", None),
        "stamps": {k.decode(): v.decode() for k, v in sorted(metadata.items()) if k.startswith(b"x.massspec.sweep.")},
    }


def score_ladder(
    bundle: Path | str,
    targets: pa.Table,
    parameters: ParameterSet,
    *,
    configuration: str | None = None,
    acquisition_id: int = 0,
    raw_ppm: float = DEFAULT_RAW_PPM,
    channels=None,
    rt_window: float | None = None,
    isolation=None,
    mu_run: float | None = None,
    mu_source: str = "given",
    parity_offset=None,
    fold: int | None = None,
    per_ion: bool = False,
    layout: str = "precursor_major",
    workers: int = 1,
    work_dir: Path | str | None = None,
    spill_dir: Path | str | None = None,
    pass_: int = 1,
    role: str = "search",
    ms1_tolerance: tuple[float, str] = (10.0, "ppm"),
):
    """Score ``targets`` in one acquisition with ``parameters`` (module
    docstring): compile their MS2 queries with ``channels``
    (``ChannelSettings.for_ladder()`` by default), and their MS1 isotopes
    with each query's MS1 interval widened to its MS2 scans' brackets where
    the parameters' g is the purity's (by default with as many isotopes as
    the widest envelope's co-isolation set needs; a plan given fewer marks
    its pairs ``purity_complete`` false); sweep ``bundle`` with
    :class:`LadderScorer`; return the ``SweepResult`` whose outputs carry
    the feature set, the configuration, the parameters' key and the sweep's
    settings (and a ``core.stages`` key over them, the targets, the run, its
    analyzer, the offset applied and the scoring fold: Codex's review of
    PR A, H4) in their metadata. ``configuration`` is the parameters'
    objective by default."""
    setup = _ladder_setup(bundle, targets, parameters, configuration=configuration, acquisition_id=acquisition_id,
                          raw_ppm=raw_ppm, channels=channels, rt_window=rt_window, isolation=isolation, mu_run=mu_run,
                          mu_source=mu_source, parity_offset=parity_offset, fold=fold, ms1_tolerance=ms1_tolerance)  # fmt: skip
    scorer = LadderScorer(context=setup.context, totals=setup.totals, acquisition_id=acquisition_id, pass_=pass_,
                          role=role, per_ion=per_ion)  # fmt: skip
    return _ladder_run(bundle, setup, scorer, layout=layout, workers=workers, work_dir=work_dir, spill_dir=spill_dir,
                       extra={"pass": pass_, "role": role})  # fmt: skip


@dataclass(frozen=True)
class _Setup:
    context: LadderContext
    plan: Any
    totals: Any
    settings: Any
    record: dict


def _ladder_setup(bundle, targets, parameters, *, configuration, acquisition_id, raw_ppm, channels, rt_window,
                  isolation, mu_run, mu_source, parity_offset, fold, ms1_tolerance) -> _Setup:  # fmt: skip
    """The context, plan, window totals, sweep settings and the part of the
    provenance record known before the sweep, for a scoring sweep of
    ``targets`` in ``bundle`` (shared by :func:`score_ladder` and
    ``compete.compete_ladder``)."""
    from constellation.massspec.peptide.channels import ChannelSettings
    from constellation.massspec.search.ladder.parameters import ALL_FOLDS
    from constellation.massspec.sweep import compile_queries
    from constellation.massspec.sweep.windows import window_totals, with_ms1_brackets

    configuration = configuration or parameters.objective
    _check_targets(targets)
    ctx = LadderContext(parameters=parameters, configuration=configuration, mu_run=mu_run, mu_source=mu_source,
                        parity_offset=parity_offset, fold=ALL_FOLDS if fold is None else int(fold))  # fmt: skip
    raw_ppm = float(raw_ppm)
    if not (np.isfinite(raw_ppm) and raw_ppm >= max(ctx.window_ppm, ctx.tight_ppm)):
        raise ValueError(f"raw_ppm ({raw_ppm}) must be finite and at least the matching window ({ctx.window_ppm} "
                         f"ppm) and the tight window ({ctx.tight_ppm} ppm)")  # fmt: skip
    purity = ctx.g == "purity"
    given = channels is not None
    channels = channels or ChannelSettings.for_ladder()
    levels = [1, 2] if purity else [2]
    # Every ion of the ladder is a channel (no top N, so no acquired ranges):
    # one outside its scan's range has no cell and scores 0.
    plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window, isolation=isolation)
    if purity and not given:
        need = _isotopes_needed(plan)
        if need > len(channels.offsets()):
            channels = ChannelSettings.for_ladder(n_isotopes=need)
            plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window,
                                   isolation=isolation)  # fmt: skip
    _check_channels(plan)
    totals = None
    if purity:
        plan = with_ms1_brackets(plan, Path(bundle))
        totals = window_totals(bundle, isolation=plan.isolation)
    settings = ladder_sweep_settings(raw_ppm=raw_ppm, acquisition_id=acquisition_id, purity=purity,
                                     ms1_tolerance=ms1_tolerance)  # fmt: skip
    record = {
        "feature_set": FEATURE_SET,
        "context": ctx.describe(),
        "acquisition_id": int(acquisition_id),
        "targets": _plan_digest(plan),
        "channels": channels.to_dict(),
        "raw_ppm": raw_ppm,
        "ms1_tolerance": list(ms1_tolerance) if purity else None,
        "window_totals": None if totals is None else totals.key,
        "isolation": plan.isolation.describe(),
        "rt_window": rt_window,
    }
    return _Setup(ctx, plan, totals, settings, record)


def _ladder_run(bundle, setup: _Setup, reducer, *, layout, workers, work_dir, spill_dir, extra: dict):
    """Sweep ``bundle`` with ``reducer`` and stamp its outputs with the
    feature set, the record completed by what the sweep read (the run, its
    analyzer, the offset applied, the scoring fold, the sweep's settings and
    stamps, the outputs' versions), ``extra``, and a ``core.stages`` key."""
    from constellation.core.stages import stage_key
    from constellation.massspec.sweep.engine import sweep

    result = sweep(bundle, setup.plan, setup.settings, reducers=[reducer], layout=layout, workers=workers,
                   work_dir=work_dir, spill_dir=spill_dir)  # fmt: skip
    ctx = setup.context
    parameters = ctx.parameters
    scans = result.scans
    analyzer = scans.one_analyzer(2, "the ladder scorer")
    if ctx.configuration == "parity":
        applied = {"parity_offset": ctx.describe()["parity_offset"]}
    else:
        mu, source = ctx.mu_run, ctx.mu_source
        if mu is None:
            mu = parameters.offset(scans.source, analyzer)
            source = "fitted" if mu is not None else "none"
        applied = {"mu_run": 0.0 if mu is None else float(mu), "mu_source": source}
    names = reducer.outputs if hasattr(reducer, "outputs") else {reducer.name: reducer.schema}
    record = {
        **setup.record,
        "run": scans.source,
        "analyzer": analyzer,
        "offset": applied,
        "scoring_fold": parameters.scoring_fold(ctx.fold, scans.source, analyzer),
        "sweep": _sweep_record(setup.settings, result.metadata.get(reducer.name, {})),
        "outputs": {name: schema.metadata[b"schema_version"].decode() for name, schema in names.items()},
        **extra,
    }
    stamp = {
        b"x.massspec.feature_set": json.dumps(FEATURE_SET).encode(),
        b"x.massspec.ladder": json.dumps(record, default=str).encode(),
        b"x.massspec.ladder.key": stage_key(**json.loads(json.dumps(record, default=str))).encode(),
    }
    for name in names:
        result.metadata[name] = {**result.metadata.get(name, {}), **stamp}
    return result


def _write_parts(result, name: str, out: Path) -> Path:
    """Write a reducer's output into ``out`` as it came: one Parquet file
    per sweep part when the sweep ran on disk (never one consolidated file
    between stages, invariant 3), or ``part-00000`` from memory; each with the
    result's metadata for it. Returns ``out``."""
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=True)
    if name in result.tables or not result.parts.get(name):
        result.write(name, out / "part-00000.parquet")
        return out
    schema = result.schemas[name]
    schema = schema.with_metadata({**(schema.metadata or {}), **result.metadata.get(name, {})})
    for i, f in enumerate(result.parts[name]):
        dest = out / f"part-{i:05d}.parquet"
        tmp = dest.with_name(f".{dest.name}.tmp")
        with pq.ParquetWriter(tmp, schema) as writer:
            for batch in pq.ParquetFile(f).iter_batches():
                writer.write_batch(
                    pa.RecordBatch.from_arrays([batch.column(c.name).cast(c.type) for c in schema], schema=schema)
                )
        tmp.replace(dest)
    return out


def ladder_ion_rows(
    bundle: Path | str,
    targets: pa.Table,
    out: Path | str,
    *,
    acquisition_id: int = 0,
    raw_ppm: float = DEFAULT_RAW_PPM,
    window_ppm: float = 20.0,
    supply: str = "scan",
    channels=None,
    rt_window: float | None = None,
    isolation=None,
    layout: str = "precursor_major",
    workers: int = 1,
    work_dir: Path | str | None = None,
    spill_dir: Path | str | None = None,
    pass_: int = 1,
    role: str = "search",
    ms1_tolerance: tuple[float, str] = (10.0, "ppm"),
) -> Path:
    """The ion rows a fit reads (``fit.fit_ladder``): sweep ``bundle`` for
    ``targets`` with :class:`LadderIonReducer` (every candidate within
    ``raw_ppm``, MS2 shadows on every eligible cell) and write them into the
    directory ``out``, part by part, each part stamped as
    :func:`score_ladder` stamps its outputs: the run, its analyzer, the
    acquisition, a digest of the compiled targets, the channels and the
    sweep's settings, under a ``core.stages`` key (Codex's re-review of
    PR B, #3 and #9). Returns ``out``. ``raw_ppm`` must exceed
    ``window_ppm`` by the largest offset the fit may find (R − W)."""
    from constellation.core.stages import stage_key
    from constellation.massspec.peptide.channels import ChannelSettings
    from constellation.massspec.sweep import compile_queries
    from constellation.massspec.sweep.engine import sweep
    from constellation.massspec.sweep.windows import window_totals, with_ms1_brackets

    _check_targets(targets)
    raw_ppm = float(raw_ppm)
    ctx = LadderContext(parameters=None, configuration="production", window=float(window_ppm), supply=supply)
    if not (np.isfinite(raw_ppm) and raw_ppm > ctx.window_ppm and raw_ppm >= ctx.tight_ppm):
        raise ValueError(f"raw_ppm ({raw_ppm}) must be finite, exceed the window ({ctx.window_ppm} ppm; a run's "
                         f"offset lives in ±(R − W)) and be at least the tight window ({ctx.tight_ppm} ppm)")  # fmt: skip
    purity = ctx.g == "purity"
    given = channels is not None
    channels = channels or ChannelSettings.for_ladder()
    levels = [1, 2] if purity else [2]
    plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window, isolation=isolation)
    if purity and not given:
        need = _isotopes_needed(plan)
        if need > len(channels.offsets()):
            channels = ChannelSettings.for_ladder(n_isotopes=need)
            plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window,
                                   isolation=isolation)  # fmt: skip
    _check_channels(plan)
    totals = None
    if purity:
        plan = with_ms1_brackets(plan, Path(bundle))
        totals = window_totals(bundle, isolation=plan.isolation)
    settings = ladder_sweep_settings(raw_ppm=raw_ppm, acquisition_id=acquisition_id, purity=purity,
                                     ms1_tolerance=ms1_tolerance, shadow_cells="eligible")  # fmt: skip
    reducer = LadderIonReducer(context=ctx, totals=totals, acquisition_id=acquisition_id, pass_=pass_, role=role)
    result = sweep(bundle, plan, settings, reducers=[reducer], layout=layout, workers=workers, work_dir=work_dir,
                   spill_dir=spill_dir)  # fmt: skip
    scans = result.scans
    record = {
        "feature_set": FEATURE_SET,
        "context": ctx.describe(),
        "run": scans.source,
        "analyzer": scans.one_analyzer(2, "the ladder ion rows"),
        "acquisition_id": int(acquisition_id),
        "targets": _plan_digest(plan),
        "channels": channels.to_dict(),
        "raw_ppm": raw_ppm,
        "ms1_tolerance": list(ms1_tolerance) if purity else None,
        "window_totals": None if totals is None else totals.key,
        "isolation": plan.isolation.describe(),
        "rt_window": rt_window,
        "sweep": _sweep_record(settings, result.metadata.get(reducer.name, {})),
        "outputs": {reducer.name: LADDER_ION_TABLE.metadata[b"schema_version"].decode()},
        "pass": pass_,
        "role": role,
    }
    stamp = {
        b"x.massspec.feature_set": json.dumps(FEATURE_SET).encode(),
        b"x.massspec.ladder": json.dumps(record, default=str).encode(),
        b"x.massspec.ladder.key": stage_key(**json.loads(json.dumps(record, default=str))).encode(),
    }
    result.metadata[reducer.name] = {**result.metadata.get(reducer.name, {}), **stamp}
    return _write_parts(result, reducer.name, Path(out))


_SCORE_COLUMNS = ("acquisition_id", "pass", "role", "precursor_id", "modified_sequence", "precursor_charge",
                  "is_decoy", "decoy_set", "evidence", "scan")  # fmt: skip


def _batches(evidence, columns: list[str]):
    """Record batches of ``evidence``: a table, a dataset, or a path to a
    Parquet file or directory, read column-projected (M10)."""
    import pyarrow.dataset as ds

    if isinstance(evidence, (str, Path)):
        evidence = ds.dataset(evidence, format="parquet")
    if not isinstance(evidence, (pa.Table, ds.Dataset)):
        raise TypeError(f"precursor scores read a table, a dataset or a path, not {type(evidence).__name__}")
    absent = [c for c in columns if c not in evidence.schema.names]
    if absent == ["parameters"]:
        raise ValueError("the evidence rows name no parameters (no 'parameters' column): give engine=")
    if absent:
        raise ValueError(f"not ladder evidence rows: no {', '.join(absent)}")
    if isinstance(evidence, pa.Table):
        yield from evidence.select(columns).to_batches()
    else:
        yield from evidence.to_batches(columns=columns)


def _best_per_key(t: pa.Table, keys: list[str]) -> pa.Table:
    """The row of each key with the greatest E, ties to the earliest scan."""
    if t.num_rows == 0:
        return t
    order = pc.sort_indices(t, [(k, "ascending") for k in keys] + [("evidence", "descending"), ("scan", "ascending")])
    t = t.take(order)
    first = np.zeros(t.num_rows, bool)
    first[0] = True
    for k in keys:
        col = t.column(k).combine_chunks()
        nulls = col.is_null().to_numpy(zero_copy_only=False)
        if pa.types.is_string(col.type):
            vals = np.asarray(col.fill_null("").to_pylist(), dtype=object)
        else:
            vals = col.fill_null(False if pa.types.is_boolean(col.type) else 0).to_numpy(zero_copy_only=False)
        first[1:] |= (vals[1:] != vals[:-1]) | (nulls[1:] != nulls[:-1])
    return t.filter(pa.array(first))


def ladder_precursor_scores(evidence, *, engine: str | None = None, max_rows: int = 1 << 20) -> pa.Table:
    """``PRECURSOR_SCORE_TABLE`` rows from :data:`LADDER_EVIDENCE_TABLE` rows
    (a table, a dataset, or a Parquet file or directory, streamed by record
    batch and reduced to one row per key as it is read; M10): one per
    ``search.PRECURSOR_SCORE_KEY``, its score the best E over its rows (ties
    to the earlier scan), q-value and PEP null. A query whose every pair is
    out of range still has E = 0.

    The engine is ``ladder-evidence:<parameters' key>``, read row by row from
    the ``parameters`` column, or ``engine`` when given: rows of several
    parameter sets are never relabelled as one (M4). Refused (H5, H6): a
    row of unknown population, rows lacking the ``parameters`` column with
    no ``engine``, and one key that names two precursors."""
    from constellation.massspec.search.schemas import PRECURSOR_SCORE_TABLE
    from constellation.massspec.search.search import PRECURSOR_SCORE_KEY

    keys = ["modified_sequence", "precursor_charge", "acquisition_id", "engine", "is_decoy", "decoy_set", "pass",
            "role"]  # fmt: skip
    assert len(keys) == len(PRECURSOR_SCORE_KEY)
    columns = list(_SCORE_COLUMNS) + ([] if engine is not None else ["parameters"])
    held: list[pa.Table] = []
    n_held = 0

    def reduce_held() -> pa.Table:
        return _best_per_key(pa.concat_tables(held), keys + ["precursor_id"])

    for b in _batches(evidence, columns):
        t = pa.Table.from_batches([b])
        if t.num_rows == 0:
            continue
        if t.column("is_decoy").null_count:
            raise ValueError("an evidence row has no population (is_decoy null): a score belongs to targets or to "
                             "decoys")  # fmt: skip
        eng = (pa.array([engine] * t.num_rows, pa.string()) if engine is not None else
               pc.binary_join_element_wise(FEATURE_SET["name"], t.column("parameters"), ":"))  # fmt: skip
        if eng.null_count:
            raise ValueError("an evidence row names no parameters: give engine=")
        t = t.append_column("engine", eng).drop_columns([c for c in ("parameters",) if c in t.column_names])
        held.append(_best_per_key(t, keys + ["precursor_id"]))
        n_held += held[-1].num_rows
        if n_held > max_rows:
            held = [reduce_held()]
            n_held = held[0].num_rows
    if not held:
        return PRECURSOR_SCORE_TABLE.empty_table()
    per_precursor = reduce_held()
    best = _best_per_key(per_precursor, keys)
    if best.num_rows != per_precursor.num_rows:
        raise ValueError("one precursor score key (sequence, charge, acquisition, engine, population, pass, role) "
                         "names several precursor_ids: score them apart or give them distinct keys")  # fmt: skip
    n = best.num_rows
    col = {
        "precursor_id": best.column("precursor_id"),
        "acquisition_id": best.column("acquisition_id"),
        "modified_sequence": best.column("modified_sequence"),
        "charge": pc.cast(best.column("precursor_charge"), pa.int32()),
        "score": best.column("evidence"),
        "qvalue": pa.nulls(n, pa.float64()),
        "pep": pa.nulls(n, pa.float64()),
        "is_decoy": best.column("is_decoy"),
        "engine": best.column("engine"),
        "pass": best.column("pass"),
        "role": best.column("role"),
        "decoy_set": best.column("decoy_set"),
    }
    names = PRECURSOR_SCORE_TABLE.names
    missing = [f.name for f in PRECURSOR_SCORE_TABLE if f.name not in col]
    for name in missing:
        col[name] = pa.nulls(n, PRECURSOR_SCORE_TABLE.field(name).type)
    out = pa.table({name: pc.cast(col[name], PRECURSOR_SCORE_TABLE.field(name).type) for name in names},
                   schema=PRECURSOR_SCORE_TABLE)  # fmt: skip
    sort = [("acquisition_id", "ascending"), ("pass", "ascending"), ("role", "ascending"),
            ("modified_sequence", "ascending"), ("charge", "ascending"), ("is_decoy", "ascending"),
            ("decoy_set", "ascending"), ("engine", "ascending")]  # fmt: skip
    return out.sort_by(sort)
