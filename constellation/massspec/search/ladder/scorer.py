"""The ladder scorer as sweep reducers (ladder-evidence plan §3.4, §3.6).

:class:`LadderScorer` writes one row of :data:`LADDER_EVIDENCE_TABLE` per
eligible (query, MS2 scan), and with ``per_ion`` each in-range ion's
selected row and LLR (:data:`LADDER_ION_TABLE`). :class:`LadderIonReducer`
writes every candidate within the sweep's raw tolerance and every empty
in-range cell, unscored: what a fit reads. :func:`score_ladder` compiles a
run's queries, sweeps it with the scorer and stamps its outputs;
:func:`ladder_precursor_scores` gives ``PRECURSOR_SCORE_TABLE`` rows.

The sweep a scorer needs (:func:`ladder_sweep_settings`): MS2 matched by
``all`` at a raw tolerance R ≥ W in ppm, the point feature ``percentile``
and the pilot's shadows at MS2; for a purity g, MS1 matched by ``nearest``
or ``all`` with its window totals.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.search.ladder.evidence import LadderCells, LadderContext, ladder_cells
from constellation.massspec.search.ladder.model import N_SHIFTS, SHADOW_PPM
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


def check_sweep(batch, ctx: LadderContext) -> None:
    """Refuse a sweep the model was not built for (module docstring)."""
    settings = batch.settings
    tol = settings.tolerances.get(2) if hasattr(settings, "tolerances") else None
    if tol is None:
        raise ValueError("the ladder scorer needs MS2: sweep level 2")
    value, unit = float(tol[0]), str(tol[1])
    if unit != "ppm":
        raise ValueError(f"the ladder scorer's MS2 tolerance is in ppm (its window is), not {unit!r}")
    if value < ctx.window_ppm:
        raise ValueError(f"the sweep's MS2 tolerance ({value} ppm) is narrower than the matching window "
                         f"({ctx.window_ppm} ppm): candidates past the tolerance would be lost")  # fmt: skip
    rule = settings.rule_for(2)
    if rule.name != "all":
        raise ValueError(f"the ladder scorer selects among every point within the tolerance: match MS2 by 'all', "
                         f"not {rule.name!r}")  # fmt: skip
    if "percentile" not in settings.features_for(2):
        raise ValueError("the ladder scorer needs the MS2 point feature 'percentile' (SweepSettings.point_features)")
    sh = settings.shadows_for(2)
    if sh is None:
        raise ValueError("the ladder scorer needs MS2 shadows (SweepSettings.shadows)")
    if sh.count != "positions" or len(sh.shifts) != N_SHIFTS or float(sh.tolerance_ppm) != SHADOW_PPM:
        raise ValueError(f"the ladder model's chance rate assumes the pilot's shadows ({N_SHIFTS} positions at "
                         f"±{SHADOW_PPM} ppm, counted by position)")  # fmt: skip


def _identity(batch, local: np.ndarray, acquisition_id: int, pass_: int, role: str) -> dict[str, pa.Array]:
    plan = batch.plan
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


def _evidence_rows(batch, lc: LadderCells, ctx: LadderContext, acquisition_id: int, pass_: int, role: str) -> pa.Table:
    scans = batch.scans
    n = lc.query.size
    hdr = np.asarray(lc.header_match)
    col = {
        **_identity(batch, lc.query, acquisition_id, pass_, role),
        "scan": pa.array(scans.scan[lc.row].astype(np.int64)),
        "rt": pa.array(scans.rt[lc.row].astype(np.float64)),
        "mode": pa.array([None if m == "*" else m for m in lc.mode.tolist()], pa.string()),
        "parameter_mode": pa.array(lc.parameter_mode.tolist(), pa.string()),
        "fold": pa.array(np.full(n, ctx.fold, np.int8)),
        "evidence": pa.array(lc.evidence.astype(np.float64)),
        "n_ions": pa.array(lc.n_ions.astype(np.int32)),
        "n_in_range": pa.array(lc.n_in_range.astype(np.int32)),
        "n_matched": pa.array(lc.n_matched.astype(np.int32)),
        "n_tight": pa.array(lc.n_tight.astype(np.int32)),
        "n_shared": pa.array(lc.n_shared.astype(np.int32)),
        "transmitted_share": _opt(lc.transmitted_share),
        "purity": _opt(lc.purity),
        "purity_unclipped": _opt(lc.purity_unclipped),
        "purity_partial": pa.array(lc.purity_partial, mask=np.isnan(lc.purity)),
        "header_match": pa.array(hdr.astype(np.int8), mask=hdr < 0),
        "header_isotope": pa.array(np.asarray(lc.header_isotope).astype(np.int8), mask=hdr != 1),
        "g": _opt(lc.g),
        "g_bin": pa.array(lc.g_bin.astype(np.int8)),
        "g_source": pa.array(lc.g_source.tolist(), pa.string()),
        "mu_run": _opt(lc.mu_run),
        "mu_source": pa.array([lc.mu_source] * n, pa.string()),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_EVIDENCE_TABLE}, schema=LADDER_EVIDENCE_TABLE)


def _ion_rows(batch, lc: LadderCells, acquisition_id: int, *, candidates: bool, window_ppm: float) -> pa.Table:
    """The selected row of every in-range cell, or (``candidates``) every
    candidate and every empty cell, unscored."""
    plan, scans = batch.plan, batch.scans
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
    pair = lc.cell_pair[cell]
    q = lc.query[pair]
    chi = lc.cell_channel_index[cell]
    has = point >= 0
    chance = np.asarray(lc.cell_chance_count)[cell]
    col = {
        "acquisition_id": pa.array(np.full(cell.size, acquisition_id, np.int64)),
        "query": pa.array(plan.global_query(q).astype(np.int64)),
        "target_id": plan.targets.column("target_id").take(pa.array(q)),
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
        "llr": _opt(llr),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_ION_TABLE}, schema=LADDER_ION_TABLE)


def _chunks(queries: np.ndarray, size: int):
    for start in range(0, queries.size, size):
        yield queries[start : start + size]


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

    def __post_init__(self) -> None:
        if self.context.parameters is None:
            raise ValueError("the ladder scorer scores with parameters; LadderIonReducer writes rows for a fit")
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")
        if int(self.max_queries) < 1:
            raise ValueError("max_queries must be >= 1")

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        out = {"ladder_evidence": LADDER_EVIDENCE_TABLE}
        if self.per_ion:
            out["ladder_ions"] = LADDER_ION_TABLE
        return out

    def reduce(self, batch) -> dict[str, pa.Table]:
        check_sweep(batch, self.context)
        evidence, ions = [], []
        for chunk in _chunks(batch.queries, int(self.max_queries)):
            co = None
            if self.totals is not None:
                from constellation.massspec.sweep.windows import co_isolation

                co = co_isolation(batch, self.totals, queries=chunk)
            lc = ladder_cells(batch, self.context, co_isolation=co, queries=chunk)
            evidence.append(_evidence_rows(batch, lc, self.context, self.acquisition_id, self.pass_, self.role))
            if self.per_ion:
                ions.append(_ion_rows(batch, lc, self.acquisition_id, candidates=False,
                                     window_ppm=self.context.window_ppm))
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
    name: ClassVar[str] = "ladder_ions"
    schema: ClassVar[pa.Schema] = LADDER_ION_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True

    def reduce(self, batch) -> pa.Table:
        check_sweep(batch, self.context)
        if batch.settings.shadows_for(2).cells != "eligible":
            raise ValueError("the ion rows of a fit need a chance count on every cell: MS2 shadows with "
                             "cells='eligible'")  # fmt: skip
        parts = []
        for chunk in _chunks(batch.queries, int(self.max_queries)):
            co = None
            if self.totals is not None:
                from constellation.massspec.sweep.windows import co_isolation

                co = co_isolation(batch, self.totals, queries=chunk)
            lc = ladder_cells(batch, self.context, co_isolation=co, queries=chunk)
            parts.append(_ion_rows(batch, lc, self.acquisition_id, candidates=True,
                                   window_ppm=self.context.window_ppm))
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
    return SweepSettings(tolerances=tolerances, rules=rules, point_features={2: ("percentile",)},
                         shadows={2: ShadowSettings(cells=shadow_cells)}, acquisition_id=acquisition_id,
                         **extra)  # fmt: skip


def _check_targets(targets: pa.Table) -> None:
    """A ladder needs a sequence and a charge, and a precursor score needs a
    population: refuse targets without them (Codex's design review, L1)."""
    for name in ("modified_sequence", "precursor_charge", "is_decoy"):
        if name not in targets.column_names or targets.column(name).null_count:
            raise ValueError(f"every ladder target needs {name!r}: a b/y ladder is a sequence's at a charge, and "
                             f"a score belongs to targets or to decoys")  # fmt: skip
    if pc.any(pc.less(targets.column("precursor_charge"), 1)).as_py():
        raise ValueError("every ladder target needs a positive precursor charge")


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
    the parameters' g is the purity's; sweep ``bundle`` with
    :class:`LadderScorer`; return the ``SweepResult`` whose outputs carry
    the feature set, the configuration, the parameters' key and the sweep's
    settings (and a ``core.stages`` key over them) in their metadata.
    ``configuration`` is the parameters' objective by default."""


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
    """The context, plan, window totals, sweep settings and provenance
    record a scoring sweep of ``targets`` in ``bundle`` uses (shared by
    :func:`score_ladder` and ``compete.compete_ladder``)."""
    from constellation.massspec.peptide.channels import ChannelSettings
    from constellation.massspec.search.ladder.parameters import ALL_FOLDS
    from constellation.massspec.sweep import compile_queries
    from constellation.massspec.sweep.windows import window_totals, with_ms1_brackets

    configuration = configuration or parameters.objective
    _check_targets(targets)
    ctx = LadderContext(parameters=parameters, configuration=configuration, mu_run=mu_run, mu_source=mu_source,
                        parity_offset=parity_offset, fold=ALL_FOLDS if fold is None else int(fold))  # fmt: skip
    if float(raw_ppm) < ctx.window_ppm:
        raise ValueError(f"raw_ppm ({raw_ppm}) must be at least the matching window ({ctx.window_ppm} ppm)")
    purity = ctx.g == "purity"
    channels = channels or ChannelSettings.for_ladder()
    levels = [1, 2] if purity else [2]
    # Every ion of the ladder is a channel (no top N, so no acquired ranges):
    # one outside its scan's range has no cell and scores 0.
    plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window, isolation=isolation)
    totals = None
    if purity:
        plan = with_ms1_brackets(plan, Path(bundle))
        totals = window_totals(bundle, isolation=plan.isolation)
    settings = ladder_sweep_settings(raw_ppm=raw_ppm, acquisition_id=acquisition_id, purity=purity,
                                     ms1_tolerance=ms1_tolerance)  # fmt: skip
    record = {
        "feature_set": FEATURE_SET,
        "context": ctx.describe(),
        "channels": channels.as_dict() if hasattr(channels, "as_dict") else repr(channels),
        "raw_ppm": float(raw_ppm),
        "ms1_tolerance": list(ms1_tolerance) if purity else None,
        "window_totals": None if totals is None else totals.key,
        "isolation": plan.isolation.describe(),
        "rt_window": rt_window,
    }
    return _Setup(ctx, plan, totals, settings, record)


def _ladder_run(bundle, setup: _Setup, reducer, *, layout, workers, work_dir, spill_dir, extra: dict):
    """Sweep ``bundle`` with ``reducer`` and stamp its outputs with the
    feature set, the record (plus ``extra``) and a ``core.stages`` key."""
    from constellation.core.stages import stage_key
    from constellation.massspec.sweep.engine import sweep

    result = sweep(bundle, setup.plan, setup.settings, reducers=[reducer], layout=layout, workers=workers,
                   work_dir=work_dir, spill_dir=spill_dir)  # fmt: skip
    record = {**setup.record, **extra}
    stamp = {
        b"x.massspec.feature_set": json.dumps(FEATURE_SET).encode(),
        b"x.massspec.ladder": json.dumps(record, default=str).encode(),
        b"x.massspec.ladder.key": stage_key(**json.loads(json.dumps(record, default=str))).encode(),
    }
    names = reducer.outputs if hasattr(reducer, "outputs") else {reducer.name: reducer.schema}
    for name in names:
        result.metadata[name] = {**result.metadata.get(name, {}), **stamp}
    return result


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
    ms1_tolerance: tuple[float, str] = (10.0, "ppm"),
) -> Path:
    """The ion rows a fit reads (``fit.fit_ladder``): sweep ``bundle`` for
    ``targets`` with :class:`LadderIonReducer` (every candidate within
    ``raw_ppm``, MS2 shadows on every eligible cell) and write them to
    ``out/part-00000.parquet``, stamped as :func:`score_ladder` stamps its
    outputs. Returns the file. ``raw_ppm`` must exceed ``window_ppm`` by the
    largest offset the fit may find (R − W)."""
    from constellation.core.stages import stage_key
    from constellation.massspec.peptide.channels import ChannelSettings
    from constellation.massspec.sweep import compile_queries
    from constellation.massspec.sweep.engine import sweep
    from constellation.massspec.sweep.windows import window_totals, with_ms1_brackets

    _check_targets(targets)
    if not float(raw_ppm) > float(window_ppm):
        raise ValueError(f"raw_ppm ({raw_ppm}) must exceed the window ({window_ppm} ppm): a run's offset lives in ±(R − W)")
    ctx = LadderContext(parameters=None, configuration="production", window=float(window_ppm), supply=supply)
    purity = supply == "purity"
    channels = channels or ChannelSettings.for_ladder()
    plan = compile_queries(targets, levels=[1, 2] if purity else [2], channels=channels, rt_window=rt_window,
                           isolation=isolation)  # fmt: skip
    totals = None
    if purity:
        plan = with_ms1_brackets(plan, Path(bundle))
        totals = window_totals(bundle, isolation=plan.isolation)
    settings = ladder_sweep_settings(raw_ppm=raw_ppm, acquisition_id=acquisition_id, purity=purity,
                                     ms1_tolerance=ms1_tolerance, shadow_cells="eligible")  # fmt: skip
    reducer = LadderIonReducer(context=ctx, totals=totals, acquisition_id=acquisition_id)
    result = sweep(bundle, plan, settings, reducers=[reducer], layout=layout, workers=workers, work_dir=work_dir,
                   spill_dir=spill_dir)  # fmt: skip
    record = {
        "feature_set": FEATURE_SET,
        "context": ctx.describe(),
        "channels": channels.as_dict() if hasattr(channels, "as_dict") else repr(channels),
        "raw_ppm": float(raw_ppm),
        "ms1_tolerance": list(ms1_tolerance) if purity else None,
        "window_totals": None if totals is None else totals.key,
        "isolation": plan.isolation.describe(),
        "rt_window": rt_window,
    }
    stamp = {
        b"x.massspec.feature_set": json.dumps(FEATURE_SET).encode(),
        b"x.massspec.ladder": json.dumps(record, default=str).encode(),
        b"x.massspec.ladder.key": stage_key(**json.loads(json.dumps(record, default=str))).encode(),
    }
    result.metadata[reducer.name] = {**result.metadata.get(reducer.name, {}), **stamp}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Part by part when the sweep ran on disk: never the whole output in
    # memory between the sweep and the fit (invariant 3).
    return result.write(reducer.name, out / "part-00000.parquet")


def ladder_precursor_scores(evidence: pa.Table, *, engine: str | None = None) -> pa.Table:
    """``PRECURSOR_SCORE_TABLE`` rows from :data:`LADDER_EVIDENCE_TABLE` rows:
    one per (acquisition, pass, role, query), its score the best E over its scans (ties
    to the earlier scan), engine ``ladder-evidence:<parameters' key>`` (read
    from the table's stamp unless given), q-value and PEP null. A query
    whose every pair is out of range still has E = 0."""
    from constellation.massspec.search.schemas import PRECURSOR_SCORE_TABLE

    if engine is None:
        raw = (evidence.schema.metadata or {}).get(b"x.massspec.ladder")
        key = json.loads(raw)["context"]["parameters"] if raw else None
        engine = f"{FEATURE_SET['name']}:{key}" if key else FEATURE_SET["name"]
    if evidence.num_rows == 0:
        return PRECURSOR_SCORE_TABLE.empty_table()
    order = pc.sort_indices(evidence, [("acquisition_id", "ascending"), ("pass", "ascending"), ("role", "ascending"),
                                       ("query", "ascending"), ("evidence", "descending"), ("scan", "ascending")])  # fmt: skip
    t = evidence.take(order)
    keys = [t.column(k).to_numpy(zero_copy_only=False) for k in ("acquisition_id", "pass", "role", "query")]
    first = np.ones(t.num_rows, bool)
    if t.num_rows > 1:
        first[1:] = np.any([k[1:] != k[:-1] for k in keys], axis=0)
    best = t.filter(pa.array(first))
    n = best.num_rows
    col = {
        "precursor_id": best.column("precursor_id"),
        "acquisition_id": best.column("acquisition_id"),
        "modified_sequence": best.column("modified_sequence"),
        "charge": pc.cast(best.column("precursor_charge"), pa.int32()),
        "score": best.column("evidence"),
        "qvalue": pa.nulls(n, pa.float64()),
        "pep": pa.nulls(n, pa.float64()),
        "is_decoy": pc.fill_null(best.column("is_decoy"), False),
        "engine": pa.array([engine] * n, pa.string()),
        "pass": best.column("pass"),
        "role": best.column("role"),
        "decoy_set": best.column("decoy_set"),
    }
    names = PRECURSOR_SCORE_TABLE.names
    missing = [f.name for f in PRECURSOR_SCORE_TABLE if f.name not in col]
    for name in missing:
        col[name] = pa.nulls(n, PRECURSOR_SCORE_TABLE.field(name).type)
    return pa.table({name: col[name] for name in names}, schema=PRECURSOR_SCORE_TABLE)

