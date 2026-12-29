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
at the parameters' MS1 tolerance, with its window totals. Each reducer
checks all of it, and each batch's targets (a parsed sequence, a positive
charge, a population, a channel), before it scores anything (Codex's review
of PR A; plan §3.7, D8–D25, D44).

E is a ranking statistic, not calibrated evidence (plan §3.7, D39, D45):
its terms are the model's log-likelihood ratios under approximations the
fit has not yet validated, so it orders candidates and is never read as a
likelihood ratio, a probability or a PEP. ``FEATURE_SET["calibrated"]`` says
so on every output.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.search.ladder.evidence import (
    _LADDER_FRAGMENTS,
    LadderCells,
    LadderContext,
    _check_channels,
    _finite_positive,
    _ladder_cells,
    check_population,
    check_sweep,
    ladder_cells,
    ladder_shadows,
)
from constellation.massspec.search.ladder.model import thaw_json
from constellation.massspec.search.ladder.parameters import (
    ALL_FOLDS,
    DEFAULT_MS1_TOLERANCE,
    ParameterSet,
    check_fold,
    check_ms1_tolerance,
)
from constellation.massspec.search.ladder.schemas import LADDER_EVIDENCE_TABLE, LADDER_ION_TABLE

__all__ = [
    "FEATURE_SET",
    "check_feature_set",
    "LadderScorer",
    "LadderIonReducer",
    "check_population",
    "check_sweep",
    "ladder_cells",
    "ladder_engine",
    "ladder_plan",
    "ladder_shadows",
    "ladder_sweep_settings",
    "score_ladder",
    "ladder_precursor_scores",
]

#: The feature definition the rows are of. v2 (Codex's re-review of PR A,
#: #4 and #5): production's chance rate is over the shadow positions the
#: scan acquired, and only a point of measured intensity is a shadow hit. v3
#: (plan §3.7, D46): an MS2 scan with one MS1 bracket takes its MS1 there
#: (``sweep.windows.with_ms1_brackets``, §1.5's fourth review), which
#: changes a purity g. v4 (§1.3, the fragment envelope, merged under PR A):
#: a shadow position on the ion's own isotopes is neither a hit nor exposed
#: (M7), its own positions those whose summed share passes
#: ``ShadowSettings.own_floor`` (10⁻⁶), a label's at its enrichment (99 %
#: by default) and every form to ``FORM_TAIL``; an unlabelled ion's upper
#: shifts (k ≥ 4) can be its own, so its chance count and exposure, and E,
#: change. v5 (the Claude review of PR A after the §1.3 merge, science F2,
#: D50): under parity the own isotopes are counted again, every one of the
#: 40 positions as the pilot counted it, so parity's h and E change (v4
#: under parity had excluded them from h while its rate stayed over 40).
#: ``calibrated`` False: E ranks, it is not evidence (D39, D45).
FEATURE_SET = {"name": "ladder-evidence", "version": 5, "calibrated": False}
#: The sweep's raw MS2 tolerance by default (ppm): the prototype's nearest
#: window, wider than any scoring window so an offset can be applied after.
DEFAULT_RAW_PPM = 30.0
_IDENTITY_COLUMNS = ("target_id", "precursor_id", "peptide_id", "modified_sequence", "is_decoy", "decoy_set")
assert _LADDER_FRAGMENTS  # re-exported for the fit and competition


def _check_max_queries(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"max_queries must be an integer >= 1; got {value!r}")
    return int(value)


def _check_role(pass_, role) -> tuple[int, str]:
    """A row's pass and role, refused unless a pass ≥ 1 and a named role
    (Codex's re-review of PR A, #13: a role of None was written in memory
    and refused on disk)."""
    if isinstance(pass_, (bool, np.bool_)) or not isinstance(pass_, (int, np.integer)) or not 1 <= int(pass_) <= 127:
        raise ValueError(f"pass_ must be an integer in 1..127; got {pass_!r}")
    if not isinstance(role, str) or not role:
        raise ValueError(f"role must name the rows' role; got {role!r}")
    return int(pass_), role


def _check_acquisition(value, *, required: bool = False) -> int | None:
    """An acquisition id, exactly: an integer (not a bool, not a float)
    within int64 (Codex's second re-review of PR A, E: 1.7 and True were
    written as acquisition 1). None only where a reducer takes the sweep's
    (not ``required``); a sweep's own is required (D43: None failed deep in
    the reducer)."""
    if value is None:
        if required:
            raise ValueError("acquisition_id must be an integer; got None: one acquisition, one id")
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"acquisition_id must be an integer; got {value!r}")
    v = int(value)
    if not -(1 << 63) <= v < (1 << 63):
        raise ValueError(f"acquisition_id {v} does not fit int64")
    return v


def _acquisition(batch, given: int | None) -> int:
    """The acquisition id of a batch's rows: the sweep's own (what its claims
    carry), which a reducer's, when given, must equal (Codex's re-review of
    PR A, #1: a sweep of acquisition 72 wrote fit rows of acquisition 0).
    The sweep's is checked as exactly (E)."""
    swept = _check_acquisition(batch.settings.acquisition_id, required=True)
    if given is not None and given != swept:
        raise ValueError(f"the reducer's acquisition_id ({given}) is not the sweep's ({swept}): one acquisition, one "
                         "id")  # fmt: skip
    return swept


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
                   parameters: str, experimental: str | None = None) -> pa.Table:  # fmt: skip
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
        "feature_version": pa.array(np.full(n, FEATURE_SET["version"], np.int16)),
        "experimental": pa.array([experimental] * n, pa.string()),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_EVIDENCE_TABLE}, schema=LADDER_EVIDENCE_TABLE)


def _ion_rows(batch, lc: LadderCells, ctx: LadderContext, acquisition_id: int, pass_: int, role: str, *,
              candidates: bool, parameters: str | None, pairs: np.ndarray | None = None) -> pa.Table:  # fmt: skip
    """The selected row of every in-range cell, or (``candidates``) every
    candidate and every empty cell, unscored; each with its pair's identity
    and covariates (M5), and its regime: the fold, the feature version and
    the parameters' key (null for unscored rows made without parameters;
    D42). ``pairs`` (a mask over ``lc``'s pairs) keeps the rows of those
    pairs alone, before any row is made (competition's leaders: Codex's
    review of PR C, H2)."""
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
    exposed = np.asarray(lc.cell_exposed)[cell]
    exposed_hits = np.asarray(lc.cell_exposed_hits)[cell]
    exposable = np.asarray(lc.cell_exposable)[cell]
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
        "shadow_exposed": pa.array(np.where(exposed < 0, 0, exposed).astype(np.int16), mask=exposed < 0),
        "shadow_exposed_hits": pa.array(np.where(exposed_hits < 0, 0, exposed_hits).astype(np.int16),
                                        mask=exposed_hits < 0),  # fmt: skip
        "shadow_exposable": pa.array(np.where(exposable < 0, 0, exposable).astype(np.int16), mask=exposable < 0),
        "g_bin": pa.array(lc.g_bin[pair].astype(np.int8)),
        "g_source": pa.array(lc.g_source[pair].tolist(), pa.string()),
        "fold": pa.array(np.full(cell.size, lc.fold, np.int8)),
        "mu_run": pa.array(np.asarray(lc.mu_run, np.float64)[pair]),
        "llr": _opt(llr),
        "parameters": pa.array([parameters] * cell.size, pa.string()),
        "feature_version": pa.array(np.full(cell.size, FEATURE_SET["version"], np.int16)),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_ION_TABLE}, schema=LADDER_ION_TABLE)


class _RowsByQuery:
    """The rows of a column of query numbers, found a chunk of queries at a
    time with the work of the chunk only (Codex's re-review of PR A, #12:
    each chunk took a whole-column ``diff``, 100 chunks of one query 100
    passes over every match). Whether the column is sorted is decided once;
    an unsorted one is ordered once (stably), so each chunk is two binary
    searches and its rows."""

    def __init__(self, query: np.ndarray) -> None:
        query = np.asarray(query, np.int64)
        self.order = None
        if query.size > 1 and not bool((query[1:] >= query[:-1]).all()):
            self.order = np.argsort(query, kind="stable")
            query = query[self.order]
        self.sorted = query

    def rows(self, chunk: np.ndarray) -> np.ndarray:
        from constellation.massspec.sweep.schedule import ragged_arange

        if self.sorted.size == 0:
            return np.empty(0, np.int64)
        lo = np.searchsorted(self.sorted, chunk, side="left")
        hi = np.searchsorted(self.sorted, chunk, side="right")
        at = ragged_arange(lo, hi - lo)
        if self.order is None:
            return at
        return np.sort(self.order[at])  # the rows in their stored order, as a whole-column mask gives them


def _sub_batch(batch, chunk: np.ndarray, found=None):
    """``batch`` narrowed to ``chunk`` (an ascending subset of its queries)
    on a plan taken for it (``QueryPlan.take``), its matches and shadows
    renumbered: what a chunk is scored on, so the sweep's per-call work is
    the chunk's and not the whole plan's (Codex's review of PR A, M9). The
    outputs name queries by ``plan.global_query``, as before. ``found`` is
    the (matches, shadows) :class:`_RowsByQuery` of the batch, made once."""
    from dataclasses import replace as _replace

    from constellation.massspec.sweep.reduce import QueryBatch

    if chunk.size == batch.plan.n_queries:
        return batch
    m, sh = batch.matches, batch.shadows
    if found is None:
        found = (_RowsByQuery(m.query), _RowsByQuery(sh.query))
    mt = m.take(found[0].rows(chunk))
    mt = _replace(mt, query=np.searchsorted(chunk, mt.query).astype(np.int64))
    st = sh.take(found[1].rows(chunk))
    st = _replace(st, query=np.searchsorted(chunk, st.query).astype(np.int64))
    return QueryBatch(plan=batch.plan.take(chunk), queries=np.arange(chunk.size, dtype=np.int64), matches=mt,
                      scans=batch.scans, scan_order=batch.scan_order, settings=batch.settings,
                      sized_for_cells=batch.sized_for_cells, shadows=st)  # fmt: skip


def _chunks(batch, size: int):
    """The batch's queries in runs of at most ``size``, each as a batch of
    its own (:func:`_sub_batch`); the batch's rows are indexed by query
    once, not per chunk."""
    queries = batch.queries
    if queries.size <= size and queries.size == batch.plan.n_queries:
        yield batch
        return
    found = (_RowsByQuery(batch.matches.query), _RowsByQuery(batch.shadows.query))
    for start in range(0, queries.size, size):
        yield _sub_batch(batch, queries[start : start + size], found)


def _check_unchanged(parameters: ParameterSet | None, key: str) -> None:
    """Refuse parameters that are no longer those a reducer took the key of
    (Codex's second re-review of PR A, B; plan §3.7, D40). A set cannot be
    changed through its API (read-only mappings, arrays that cannot be made
    writable, a pickled copy rebuilt by its constructor), so this is the
    backstop: before every batch the set's invariants are checked again
    (``ParameterSet.check``: one window, g and objective for every mode) and
    the set must still be the one keyed (a set replaced on the context is
    refused). The key is taken once per set, not per batch."""
    if parameters is None:
        return
    parameters.check()
    if parameters.key() != key:
        raise ValueError("the reducer's parameters changed after it took their key: E would be written under a "
                         "key that is not its parameters'; make a new reducer")  # fmt: skip


def check_feature_set(parameters: ParameterSet, *, scoring: bool = True) -> None:
    """Refuse production parameters fitted to another feature set's rows
    (the Claude review of PR B, M3): a fit models the features of one
    version (``meta["feature_set"]``, what ``fit_ladder`` records), and its
    parameters scoring another version's features would give an E that is
    neither's. A production set without the record is refused too. The
    pilot's parameters (``fit == "pilot"``) are the prototype's, which its
    own replay scores, and a set built by hand records no fit."""
    if parameters.meta.get("fit") != "production":
        return
    raw = parameters.meta.get("feature_set")
    have = thaw_json(raw) if raw is not None else None
    if have != FEATURE_SET:
        raise ValueError(f"these parameters were fitted to the features of {have or 'an unrecorded feature set'}, "
                         f"not this code's {FEATURE_SET}: they are of an older version; fit them again on ion rows "
                         "of this version")  # fmt: skip
    # A production set records the feature version of the rows it was
    # fitted on (D53, D54): one that records none was fitted on rows that
    # recorded none (D59), whose version is not known, and does not score
    # (``scoring``; offsets can still be fitted for it).
    fv = getattr(parameters, "feature_version", None)
    if fv is None and scoring:
        raise ValueError("these production parameters record no feature version: they were fitted on ion rows "
                         "that record none (unverified rows without the feature_version column), whose features "
                         f"may not be version {FEATURE_SET['version']}'s; fit them again on rows that record it")  # fmt: skip
    if fv is not None and fv != FEATURE_SET["version"]:
        raise ValueError(f"these parameters were fitted on ladder features of version {fv}; this code's are "
                         f"version {FEATURE_SET['version']}: fit them again on its rows")  # fmt: skip


def parameter_experimental(parameters: ParameterSet | None) -> list[str]:
    """The experimental paths a set's fit took (``meta["experimental"]``,
    D54): scores made with it took them too (the Claude review of PR B
    after the PR A merge, science F2, D60)."""
    if parameters is None:
        return []
    from constellation.massspec.sweep.queries import experimental_paths_of

    return experimental_paths_of(thaw_json(parameters.meta.get("experimental")), "the parameters")


def _co_isolation(sub, totals):
    if totals is None:
        return None
    from constellation.massspec.sweep.windows import co_isolation

    return co_isolation(sub, totals)


def _check_experimental(value) -> tuple[str, ...] | None:
    """A reducer's ``experimental``: None (the sweep's whole plan says), or
    the paths the sweep's whole plan takes (``QueryPlan.experimental_paths``)
    as a tuple or list of distinct non-empty strings, in order. Nothing else
    (D63, the Claude review of PR C after the merges, boundaries F3: a
    generator was consumed by the check and became (), a dict was taken as
    its keys, a set in hash order)."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or not all(isinstance(x, str) and x for x in value):
        raise ValueError("experimental names the experimental paths a sweep takes, as a tuple or list of strings, "
                         f"or None, not {value!r}")  # fmt: skip
    out = tuple(value)
    if len(set(out)) != len(out):
        raise ValueError("experimental names a path twice")
    return out


def _batch_experimental(batch, given: tuple[str, ...] | None, fitted: Sequence[str] = ()) -> tuple[str, ...]:
    """The experimental paths of the sweep a batch is of (D63), then those
    the parameters' fit took (``fitted``, D60) not among them. The sweep's
    are its whole plan's (``SweepSettings._experimental``, which
    :func:`sweep` hands every batch), else, for a batch made outside a
    sweep, the batch's own plan's at its levels, with the MS2 shadows' own
    isotopes where they are excluded (``sweep.queries.begin_experimental``'s
    rule). Never the batch's plan inside a sweep: under precursor-major that
    is a unit's, and a labelled query in no unit's reach left one layout's
    rows unmarked (the Claude review of PR C after the merges, science F1).
    ``given`` (the whole plan's, from :func:`score_ladder`) is taken when it
    names every path the sweep's plan takes, and refused otherwise
    (boundaries F3: () or another path wrote unmarked rows of an
    experimental sweep); a path beyond them only marks more."""
    whole = getattr(batch.settings, "_experimental", None)
    if whole is None:
        plan = batch.plan
        sh = batch.settings.shadows_for(2)
        whole = tuple(plan.experimental_paths(levels=plan.levels, shadows=sh is not None and sh.exclude_own))
    if given is None:
        paths = list(whole)
    else:
        missing = [p for p in whole if p not in given]
        if missing:
            raise ValueError(f"experimental={list(given)!r} leaves out {missing}, which the sweep's plan takes: "
                             "give the plan's experimental_paths, or None")  # fmt: skip
        paths = list(given)
    return tuple(paths + [p for p in fitted if p not in paths])

def _output_experimental(given: tuple[str, ...] | None, fitted: Sequence[str]) -> tuple[str, ...] | None:
    """What a reducer's output schemas name: ``given`` and the paths its
    parameters' fit took (D60); with ``given`` None (the sweep's plan's, D63)
    the latter alone, which every batch's rows name."""
    if given is None:
        return tuple(fitted) or None
    return tuple(list(given) + [p for p in fitted if p not in given])


def _warn_fitted(parameters) -> None:
    """The experimental warning for parameters whose fit took an
    experimental path (D60): their scores are experimental whatever the
    plan they score."""
    paths = parameter_experimental(parameters)
    if paths:
        import warnings

        from constellation.core.warnings import ExperimentalWarning

        warnings.warn(f"EXPERIMENTAL; needs SILAC test data: these parameters were fitted on labelled rows, which "
                      f"took {'; '.join(paths)}; every score made with them is marked so",
                      ExperimentalWarning, stacklevel=4)  # fmt: skip


def _stamped(schema: pa.Schema, experimental: tuple[str, ...] | None) -> pa.Schema:
    """``schema`` with the feature set and, when known and not empty, the
    experimental mark in its metadata: what a sweep's part files of the
    output carry (``sweep.engine.outputs_of``; the Claude review of PR A
    after the §1.3 merge, F4, D52)."""
    from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

    extra = {b"x.massspec.feature_set": json.dumps(FEATURE_SET).encode()}
    if experimental:
        extra[EXPERIMENTAL_KEY] = json.dumps(list(experimental)).encode()
    return schema.with_metadata({**(schema.metadata or {}), **extra})


@dataclass(frozen=True)
class LadderScorer:
    """E per eligible (query, MS2 scan) as a sweep reducer (module
    docstring). ``totals`` (``sweep.windows.WindowTotals`` of the run) is
    needed for a purity g; ``per_ion`` adds the ion rows; ``max_queries``
    bounds the queries scored at once. ``experimental`` is the paths the
    sweep's whole plan takes (``QueryPlan.experimental_paths``, which
    :func:`score_ladder` gives): every evidence row and the outputs' schemas
    name them; None takes each batch's plan's (D51, D52)."""

    context: LadderContext
    totals: Any = None
    acquisition_id: int | None = None
    pass_: int = 1
    role: str = "search"
    per_ion: bool = False
    max_queries: int = 2048
    experimental: tuple[str, ...] | None = None
    name: ClassVar[str] = "ladder_scorer"
    schema: ClassVar[pa.Schema] = LADDER_EVIDENCE_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True
    _key: str = field(default="", init=False, repr=False, compare=False)

    @property
    def joins_by_run(self) -> bool:
        """The sweep reads the run's identity (``sweep.engine.joins_by_run``)
        when a batch is joined to the run's window totals by scan number, or
        when the run's offset is looked up in the parameters by the run
        (``LadderContext.needs_run``)."""
        return self.totals is not None or self.context.needs_run

    def __post_init__(self) -> None:
        from dataclasses import replace as _replace

        if self.context.parameters is None:
            raise ValueError("the ladder scorer scores with parameters; LadderIonReducer writes rows for a fit")
        check_feature_set(self.context.parameters)
        _warn_fitted(self.context.parameters)
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")
        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        object.__setattr__(self, "acquisition_id", _check_acquisition(self.acquisition_id))
        object.__setattr__(self, "experimental", _check_experimental(self.experimental))
        pass_, role = _check_role(self.pass_, self.role)
        object.__setattr__(self, "pass_", pass_)
        object.__setattr__(self, "role", role)
        # The scorer's own copy of the parameters, read back from their table
        # (checked whole), and the key of that copy: what scores is what the
        # rows name, whatever the caller changes afterwards (Codex's
        # re-review of PR A, #6).
        snapshot = self.context.parameters.snapshot()
        object.__setattr__(self, "context", _replace(self.context, parameters=snapshot))
        object.__setattr__(self, "_key", snapshot.key())

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        named = _output_experimental(self.experimental, parameter_experimental(self.context.parameters))
        out = {"ladder_evidence": _stamped(LADDER_EVIDENCE_TABLE, named)}
        if self.per_ion:
            out["ladder_ions"] = _stamped(LADDER_ION_TABLE, named)
        return out

    def reduce(self, batch) -> dict[str, pa.Table]:
        _check_unchanged(self.context.parameters, self._key)
        check_sweep(batch, self.context)
        acq = _acquisition(batch, self.acquisition_id)
        paths = _batch_experimental(batch, self.experimental, parameter_experimental(self.context.parameters))
        mark = json.dumps(list(paths)) if paths else None
        evidence, ions = [], []
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = _ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            evidence.append(_evidence_rows(sub, lc, self.context, acq, self.pass_, self.role, self._key, mark))
            if self.per_ion:
                ions.append(_ion_rows(sub, lc, self.context, acq, self.pass_, self.role, candidates=False,
                                      parameters=self._key))  # fmt: skip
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
    acquisition_id: int | None = None
    max_queries: int = 2048
    pass_: int = 1
    role: str = "search"
    #: As :class:`LadderScorer`'s: the paths the outputs' schemas name.
    experimental: tuple[str, ...] | None = None
    name: ClassVar[str] = "ladder_ions"
    schema: ClassVar[pa.Schema] = LADDER_ION_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True
    _key: str = field(default="", init=False, repr=False, compare=False)

    @property
    def joins_by_run(self) -> bool:
        """Always: ion rows are a fit's, which keys every run's offset and
        fold by the run's identity, so their stamp names the run (F26; the
        sweep reads it only for a reducer that joins by run since §1.5's
        Claude review, and the stamp's run had become null)."""
        return True

    def __post_init__(self) -> None:
        from dataclasses import replace as _replace

        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        object.__setattr__(self, "acquisition_id", _check_acquisition(self.acquisition_id))
        object.__setattr__(self, "experimental", _check_experimental(self.experimental))
        pass_, role = _check_role(self.pass_, self.role)
        object.__setattr__(self, "pass_", pass_)
        object.__setattr__(self, "role", role)
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("a purity g needs the run's window totals (totals=...)")
        if self.context.parameters is not None:
            check_feature_set(self.context.parameters)
            _warn_fitted(self.context.parameters)
            snapshot = self.context.parameters.snapshot()
            object.__setattr__(self, "context", _replace(self.context, parameters=snapshot))
            object.__setattr__(self, "_key", snapshot.key())

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        return {self.name: _stamped(LADDER_ION_TABLE, _output_experimental(
            self.experimental, parameter_experimental(self.context.parameters)))}  # fmt: skip

    def reduce(self, batch) -> pa.Table:
        _check_unchanged(self.context.parameters, self._key)
        check_sweep(batch, self.context)
        if batch.settings.shadows_for(2).cells != "eligible":
            raise ValueError("the ion rows of a fit need a chance count on every cell: MS2 shadows with "
                             "cells='eligible'")  # fmt: skip
        # Its outputs name ``experimental``: refused short of the sweep's
        # plan's paths, as the scorer's (D63).
        _batch_experimental(batch, self.experimental)
        acq = _acquisition(batch, self.acquisition_id)
        parts = []
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = _ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            parts.append(_ion_rows(sub, lc, self.context, acq, self.pass_, self.role, candidates=True,
                                   parameters=self._key or None))  # fmt: skip
        return pa.concat_tables(parts) if parts else LADDER_ION_TABLE.empty_table()


def _check_ms1_tolerance(ms1_tolerance) -> tuple[float, str]:
    """An MS1 tolerance (value, unit): ``parameters.check_ms1_tolerance``,
    the one check (Codex's re-review of PR A, #8)."""
    return check_ms1_tolerance(ms1_tolerance)


def ladder_sweep_settings(
    *,
    raw_ppm: float = DEFAULT_RAW_PPM,
    acquisition_id: int = 0,
    purity: bool = False,
    ms1_tolerance: tuple[float, str] = DEFAULT_MS1_TOLERANCE,
    shadow_cells: str = "matched",
    configuration: str = "production",
    **extra,
):
    """The ``SweepSettings`` a ladder scorer reads (module docstring): its
    shadows count only points of measured intensity (``measured``, D27), and
    under the ``"parity"`` configuration count the ion's own isotopes as the
    pilot did (``evidence.ladder_shadows``; D50).
    For a purity g, MS1 at ``ms1_tolerance``, which must be the parameters'
    (``ParameterSet.ms1_tolerance``; D44)."""
    from constellation.massspec.sweep.engine import SweepSettings

    acquisition_id = _check_acquisition(acquisition_id, required=True)
    tolerances = {2: (_finite_positive("raw_ppm", raw_ppm), "ppm")}
    rules = {2: "all"}
    if purity:
        tolerances[1] = _check_ms1_tolerance(ms1_tolerance)
        rules[1] = "nearest"
    shadows = ladder_shadows(configuration, cells=shadow_cells)
    return SweepSettings(tolerances=tolerances, rules=rules, point_features={2: ("percentile",)},
                         shadows={2: shadows}, acquisition_id=acquisition_id, **extra)  # fmt: skip


def _check_targets(targets: pa.Table) -> None:
    """A ladder needs a sequence and a charge, a row its target, and a
    precursor score a population: refuse targets without them (Codex's
    design review, L1; an empty sequence too, its review of PR A, H6; a
    null target id, its re-review, #13). The reducers check again, on each
    batch's parsed sequences."""
    for name in ("target_id", "modified_sequence", "precursor_charge", "is_decoy"):
        if name not in targets.column_names or targets.column(name).null_count:
            raise ValueError(f"every ladder target needs {name!r}: a b/y ladder is a sequence's at a charge, a "
                             f"row names its target, and a score belongs to targets or to decoys")  # fmt: skip
    # A population is a boolean, read as given (Codex's third review of PR A,
    # M3: a NaN float was cast to True and scored as a decoy, and 2 and 1 to
    # True, True).
    if not pa.types.is_boolean(targets.schema.field("is_decoy").type):
        raise ValueError(f"a ladder target's is_decoy is a boolean, not {targets.schema.field('is_decoy').type}: "
                         "a score belongs to targets or to decoys, nothing else")  # fmt: skip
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


#: Stamps of a sweep's output that say how it was laid out, not what its
#: rows are: kept out of the ladder's stage key, which is the same for
#: either layout (Codex's re-review of PR A, #15).
_PHYSICAL_STAMPS = (b"x.massspec.sweep.layout",)


def _sweep_record(settings, metadata: dict) -> dict:
    """The sweep's settings that make its rows (H4): tolerances, rules,
    point features, shadows, the m/z axis and its digest, and the stamps it
    put on the output (``metadata``, the scorer's evidence output's: until
    Codex's re-review of PR A, #15, the reducer's name was looked up, which
    is no output, and the stamps were always empty), less those of layout."""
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
        "stamps": {k.decode(): v.decode() for k, v in sorted(metadata.items())
                   if k.startswith(b"x.massspec.sweep.") and k not in _PHYSICAL_STAMPS},  # fmt: skip
    }


@dataclass(frozen=True)
class LadderPlan:
    """What :func:`ladder_plan` compiled: the plan, the channels it was
    compiled with, the run's window totals (a purity g), and its isotopes:
    how many the co-isolation sets need, how many the channels have, and
    whether the caller gave the channels (a narrower plan then marks its
    pairs ``purity_complete`` false, D10)."""

    plan: Any
    channels: Any
    totals: Any
    isotopes: dict


def ladder_plan(bundle: Path | str, targets: pa.Table, *, supply: str = "scan", channels=None,
                rt_window: float | None = None, isolation=None) -> LadderPlan:  # fmt: skip
    """The plan a ladder scorer or a fit sweeps one acquisition with, made
    one way for both (Codex's re-review of PR A, #10: the fit's documented
    preset compiled six isotopes where the scorer widened them, so one pair
    took purity bin 3 to score and the incomplete bin 10 to fit): MS2 with
    ``channels`` (``ChannelSettings.for_ladder()`` by default); for a
    ``supply`` of ``"purity"`` also MS1, with as many isotopes as the widest
    envelope's co-isolation set needs unless ``channels`` are given, each
    query's MS1 interval widened to its MS2 scans' brackets, and the run's
    window totals. ``rt_window`` is a finite positive half-width (s)."""
    from constellation.massspec.peptide.channels import ChannelSettings
    from constellation.massspec.sweep import compile_queries
    from constellation.massspec.sweep.windows import window_totals, with_ms1_brackets

    if supply not in ("scan", "purity"):
        raise ValueError(f"supply must be 'scan' or 'purity', got {supply!r}")
    if rt_window is not None:
        rt_window = _finite_positive("rt_window", rt_window)
    _check_targets(targets)
    purity = supply == "purity"
    given = channels is not None
    channels = channels or ChannelSettings.for_ladder()
    levels = [1, 2] if purity else [2]
    # Every ion of the ladder is a channel (no top N, so no acquired ranges):
    # one outside its scan's range has no cell and scores 0.
    plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window, isolation=isolation)
    need = None
    if purity:
        need = _isotopes_needed(plan)
        if not given and need > len(channels.offsets()):
            channels = ChannelSettings.for_ladder(n_isotopes=need)
            plan = compile_queries(targets, levels=levels, channels=channels, rt_window=rt_window,
                                   isolation=isolation)  # fmt: skip
    _check_channels(plan)
    totals = None
    if purity:
        plan = with_ms1_brackets(plan, Path(bundle))
        totals = window_totals(bundle, isolation=plan.isolation)
    isotopes = {"given": given, "needed": need, "compiled": len(channels.offsets()) if purity else None}
    return LadderPlan(plan=plan, channels=channels, totals=totals, isotopes=isotopes)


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
    ms1_tolerance: tuple[float, str] | None = None,
):
    """Score ``targets`` in one acquisition with ``parameters`` (module
    docstring): compile their queries (:func:`ladder_plan`, the plan a fit
    makes too); sweep ``bundle`` with :class:`LadderScorer`; return the
    ``SweepResult`` whose outputs carry the feature set, the configuration,
    the parameters' key and the sweep's settings (and a ``core.stages`` key
    over them, the targets, the run, its analyzer, the offset applied and the
    scoring fold: Codex's review of PR A, H4) in their metadata.
    ``configuration`` is the parameters' objective by default. ``fold`` is
    the fold the run's pairs are held out of (scored by the parameters fitted
    without it); None, the default, is pooled deployment (``ALL_FOLDS``,
    D28). A purity g's MS1 is swept at the parameters' MS1 tolerance;
    ``ms1_tolerance``, when given, must be it (D44)."""
    setup = _ladder_setup(bundle, targets, parameters, configuration=configuration, acquisition_id=acquisition_id,
                          raw_ppm=raw_ppm, channels=channels, rt_window=rt_window, isolation=isolation, mu_run=mu_run,
                          mu_source=mu_source, parity_offset=parity_offset, fold=fold, ms1_tolerance=ms1_tolerance)  # fmt: skip
    scorer = LadderScorer(context=setup.context, totals=setup.totals, acquisition_id=setup.acquisition_id,
                          pass_=pass_, role=role, per_ion=per_ion, experimental=setup.experimental)  # fmt: skip
    return _ladder_run(bundle, setup, scorer, layout=layout, workers=workers, work_dir=work_dir, spill_dir=spill_dir,
                       extra={"pass": scorer.pass_, "role": scorer.role})  # fmt: skip


@dataclass(frozen=True)
class _Setup:
    context: LadderContext
    plan: Any
    totals: Any
    settings: Any
    acquisition_id: int
    record: dict
    #: The plan's experimental paths (D51), which every ladder reducer names.
    experimental: tuple[str, ...] = ()


def _ladder_setup(bundle, targets, parameters, *, configuration, acquisition_id, raw_ppm, channels, rt_window,
                  isolation, mu_run, mu_source, parity_offset, fold, ms1_tolerance) -> _Setup:  # fmt: skip
    """The context, plan, window totals, sweep settings and the part of the
    provenance record known before the sweep, for a scoring sweep of
    ``targets`` in ``bundle`` (shared by :func:`score_ladder` and
    ``compete.compete_ladder``)."""

    configuration = configuration or parameters.objective
    _check_targets(targets)
    acquisition_id = _check_acquisition(acquisition_id)
    if acquisition_id is None:
        raise ValueError("score_ladder needs the acquisition's id")
    ctx = LadderContext(parameters=parameters, configuration=configuration, mu_run=mu_run, mu_source=mu_source,
                        parity_offset=parity_offset, fold=ALL_FOLDS if fold is None else fold)  # fmt: skip
    raw_ppm = _finite_positive("raw_ppm", raw_ppm)
    if raw_ppm < max(ctx.window_ppm, ctx.tight_ppm):
        raise ValueError(f"raw_ppm ({raw_ppm}) must be finite and at least the matching window ({ctx.window_ppm} "
                         f"ppm) and the tight window ({ctx.tight_ppm} ppm)")  # fmt: skip
    purity = ctx.g == "purity"
    if ms1_tolerance is None:
        ms1_tolerance = parameters.ms1_tolerance if purity else DEFAULT_MS1_TOLERANCE
    ms1_tolerance = _check_ms1_tolerance(ms1_tolerance)
    lp = ladder_plan(bundle, targets, supply=ctx.g, channels=channels, rt_window=rt_window, isolation=isolation)
    plan, channels, totals = lp.plan, lp.channels, lp.totals
    settings = ladder_sweep_settings(raw_ppm=raw_ppm, acquisition_id=acquisition_id, purity=purity,
                                     ms1_tolerance=ms1_tolerance, configuration=ctx.configuration)  # fmt: skip
    # The paths the sweep's whole plan takes, as the sweep finds them
    # (``sweep.queries.begin_experimental``; the plan's labels are resolved
    # once, here and in the sweep), named by every row and part file (D51,
    # D52), whichever ladder reducer the sweep runs.
    experimental = tuple(plan.experimental_paths(levels=plan.levels, shadows=settings.shadows_for(2).exclude_own))
    record = {
        "feature_set": FEATURE_SET,
        "acquisition_id": int(acquisition_id),
        "targets": _plan_digest(plan),
        "channels": channels.to_dict(),
        "isotopes": lp.isotopes,
        "raw_ppm": raw_ppm,
        "ms1_tolerance": list(ms1_tolerance) if purity else None,
        "window_totals": None if totals is None else totals.key,
        "isolation": plan.isolation.describe(),
        "rt_window": None if rt_window is None else float(rt_window),
        # The chemistry its masses, channels, envelopes and own isotopes were
        # computed under (the plan's own key: the code's revision and the
        # data its sequences and losses name), as ``search.score`` records
        # it (the Claude review of §1.3, L1): a revision of it changes the
        # shadows' own positions.
        "chemistry": dict(zip(("revision", "data"), plan._chemistry_key(), strict=True)),
    }
    return _Setup(ctx, plan, totals, settings, acquisition_id, record, experimental)


def _ladder_run(bundle, setup: _Setup, reducer, *, layout, workers, work_dir, spill_dir, extra: dict):
    """Sweep ``bundle`` with ``reducer`` and stamp its outputs with the
    feature set, the record completed by what the sweep read (the context as
    the reducer holds it, the run, its analyzer, the offset applied, the
    scoring fold, the sweep's settings and stamps, the outputs' versions),
    ``extra``, and a ``core.stages`` key."""
    from constellation.core.stages import stage_key
    from constellation.massspec.sweep.engine import sweep

    # ``extra`` is plain JSON, never coerced: a numpy or bool pass written by
    # ``default=str`` was another key for the same rows (the Claude review of
    # PR C, F3).
    extra = json.loads(json.dumps(extra, allow_nan=False))
    result = sweep(bundle, setup.plan, setup.settings, reducers=[reducer], layout=layout, workers=workers,
                   work_dir=work_dir, spill_dir=spill_dir)  # fmt: skip
    ctx = getattr(reducer, "context", setup.context)
    parameters = ctx.parameters
    scans = result.scans
    analyzer = scans.one_analyzer(2, "the ladder scorer")
    if ctx.configuration == "parity":
        applied = {"parity_offset": ctx.describe()["parity_offset"]}
    else:
        mu, source = ctx.mu_run, ctx.mu_source
        if mu is None:
            # The reducer refuses a run without an identity (evidence.py,
            # ``_ladder_cells``), and every ladder reducer is reduced for each
            # query, matched or not (``zero_fills``), so it is reached before
            # this: the backstop that stood here could not be (the Claude
            # review of PR C, execution F4; removed as PR B removed its own).
            mu = parameters.offset(scans.source, analyzer)
            source = "fitted" if mu is not None else "none"
        applied = {"mu_run": 0.0 if mu is None else float(mu) + 0.0, "mu_source": source}
    names = reducer.outputs if hasattr(reducer, "outputs") else {reducer.name: reducer.schema}
    record = {
        **setup.record,
        "context": ctx.describe(),
        "run": scans.source,
        "analyzer": analyzer,
        "offset": applied,
        "scoring_fold": parameters.scoring_fold(ctx.fold, scans.source, analyzer),
        # The sweep's stamps are kept per output (a reducer's name is not one:
        # Codex's re-review of PR A, #15).
        "sweep": _sweep_record(setup.settings, result.metadata.get(next(iter(names)), {})),
        "outputs": {name: schema.metadata[b"schema_version"].decode() for name, schema in names.items()},
        **extra,
    }
    stamp = {
        b"x.massspec.feature_set": json.dumps(FEATURE_SET).encode(),
        b"x.massspec.ladder": json.dumps(record, default=str).encode(),
        b"x.massspec.ladder.key": stage_key(**json.loads(json.dumps(record, default=str))).encode(),
    }
    # The outputs' mark names the parameters' fit's paths too, after the
    # sweep's own (D60): the sweep stamps only its plan's.
    named = _output_experimental(setup.experimental, parameter_experimental(parameters))
    if named:
        from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

        stamp[EXPERIMENTAL_KEY] = json.dumps(list(named)).encode()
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
    ``raw_ppm``, MS2 shadows on every eligible cell) and write them into
    ``out``, a new or empty directory (another is refused), part by part, each part stamped as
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
    # A new directory, or an empty one, as a bundle's (``bundle.
    # _check_replaceable``): parts of an earlier extraction left beside this
    # one's were read as its rows by a fit, which reads every Parquet file
    # below a directory (Codex's review of PR B after the PR A merge, H3).
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is there and not empty: ion rows are written into a new or empty directory "
                              "(a fit reads every Parquet file below it); choose another, or remove it yourself")  # fmt: skip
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
    return _write_parts(result, reducer.name, out)


_SCORE_COLUMNS = ("acquisition_id", "pass", "role", "precursor_id", "modified_sequence", "precursor_charge",
                  "is_decoy", "decoy_set", "evidence", "scan", "fold", "feature_version")  # fmt: skip
def ladder_engine(parameters: str, fold: int, feature_version: int) -> str:
    """The engine a precursor score of ladder evidence is written under:
    ``ladder-evidence/v<feature version>/<held-out|pooled>:<parameters'
    key>`` (D42). Scores of two regimes are never under one name, so tables
    reduced apart and joined later cannot mix them; held-out scores of
    different folds (different acquisitions, cross-fitted) share one, as
    cross-validation pools them."""
    regime = "pooled" if check_fold(fold) == ALL_FOLDS else "held-out"
    return f"{FEATURE_SET['name']}/v{int(feature_version)}/{regime}:{parameters}"


def _engines(t: pa.Table) -> pa.Array:
    """:func:`ladder_engine` of every row of ``t`` (its ``parameters``,
    ``fold`` and ``feature_version``)."""
    regime = pc.if_else(pc.equal(t.column("fold"), ALL_FOLDS), "pooled", "held-out")
    version = pc.cast(t.column("feature_version"), pa.string())
    return pc.binary_join_element_wise(f"{FEATURE_SET['name']}/v", version, "/", regime, ":",
                                       t.column("parameters"), "")  # fmt: skip


def _sources(evidence) -> list:
    """``evidence`` as a list of tables and datasets: a table, a dataset, a
    path to a Parquet file or directory, or a list or tuple of them (read
    one after another, each with its own metadata: D51)."""
    import pyarrow.dataset as ds

    items = list(evidence) if isinstance(evidence, (list, tuple)) else [evidence]
    if not items:
        raise ValueError("precursor scores read at least one table, dataset or path; got an empty list")
    out = []
    for item in items:
        if isinstance(item, (str, Path)):
            item = ds.dataset(item, format="parquet")
        if not isinstance(item, (pa.Table, ds.Dataset)):
            raise TypeError(f"precursor scores read a table, a dataset, a path or a list of them, not "
                            f"{type(item).__name__}")  # fmt: skip
        out.append(item)
    return out


def _batches(evidence, columns: list[str], max_rows: int):
    """Record batches of ``evidence`` (one of :func:`_sources`), read
    column-projected (M10), none longer than ``max_rows`` (Codex's re-review
    of PR A, #11: a table went through whole)."""
    absent = [c for c in columns if c not in evidence.schema.names]
    if absent == ["parameters"]:
        raise ValueError("the evidence rows name no parameters (no 'parameters' column): give engine=")
    if "feature_version" in absent or "fold" in absent:
        raise ValueError("evidence rows without the fold and feature version of each row (LadderEvidenceTable v3): "
                         "rows of another feature definition or fold cannot be told apart, so are not reduced")  # fmt: skip
    if absent:
        raise ValueError(f"not ladder evidence rows: no {', '.join(absent)}")
    if isinstance(evidence, pa.Table):
        # A reader, not ``to_batches`` (a list of every batch at once: Codex's
        # second re-review of PR A, J).
        source = evidence.select(columns).to_reader(max_chunksize=max_rows)
    else:
        source = evidence.to_batches(columns=columns, batch_size=max_rows)
    for b in source:
        for start in range(0, b.num_rows, max_rows):
            yield b.slice(start, max_rows)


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


def _check_score_rows(t: pa.Table) -> None:
    """Refuse evidence rows no precursor score can be written from (Codex's
    review of PR A, H5, H6; its re-review, #14; its second re-review, F: a
    null sequence or charge passed the reduction and failed the Parquet
    write, and a role of None and a pass of 0 survived): every field the
    destination requires, and the row's regime, valid."""
    if t.column("is_decoy").null_count:
        raise ValueError("an evidence row has no population (is_decoy null): a score belongs to targets or to "
                         "decoys")  # fmt: skip
    # Each field in its own type, before any grouping or cast (Codex's third
    # review of PR A, M3: is_decoy 1 and 2 were grouped apart and cast to two
    # rows of one key; a fold of 0.5 was a held-out fold and a feature
    # version of 1.5 an engine "v1.5").
    if not pa.types.is_boolean(t.schema.field("is_decoy").type):
        raise ValueError(f"an evidence row's is_decoy is a boolean, not {t.schema.field('is_decoy').type}")
    for name in ("acquisition_id", "precursor_charge", "pass", "fold", "feature_version", "scan"):
        typ = t.schema.field(name).type
        if not pa.types.is_integer(typ):
            raise ValueError(f"an evidence row's {name} is a whole number, not {typ}")
    ev = t.column("evidence")
    if ev.null_count or not pc.all(pc.is_finite(ev)).as_py():
        raise ValueError("an evidence row's E is null or not finite: no score is made of it")
    for name in ("acquisition_id", "modified_sequence", "precursor_charge", "pass", "role", "fold",
                 "feature_version"):  # fmt: skip
        if t.column(name).null_count:
            raise ValueError(f"an evidence row has no {name}: no precursor score is written of it")
    if pc.any(pc.equal(pc.utf8_length(t.column("modified_sequence")), 0)).as_py():
        raise ValueError("an evidence row's modified_sequence is empty")
    if pc.any(pc.less(t.column("precursor_charge"), 1)).as_py():
        raise ValueError("an evidence row's precursor charge is not positive")
    p = t.column("pass")
    if pc.any(pc.or_(pc.less(p, 1), pc.greater(p, 127))).as_py():
        raise ValueError("an evidence row's pass is not in 1..127")
    if pc.any(pc.equal(pc.utf8_length(t.column("role")), 0)).as_py():
        raise ValueError("an evidence row names no role")
    f = t.column("fold")
    if pc.any(pc.or_(pc.less(f, -1), pc.greater(f, 127))).as_py():
        raise ValueError("an evidence row's fold is not -1 (pooled) or 0..127")
    if pc.any(pc.less(t.column("feature_version"), 1)).as_py():
        raise ValueError("an evidence row's feature version is not positive")


def ladder_precursor_scores(evidence, *, engine: str | None = None, max_rows: int = 1 << 20) -> pa.Table:
    """``PRECURSOR_SCORE_TABLE`` rows from :data:`LADDER_EVIDENCE_TABLE` rows
    (a table, a dataset, or a Parquet file or directory, streamed by record
    batches of at most ``max_rows`` and reduced to one row per key as it is
    read; M10): one per ``search.PRECURSOR_SCORE_KEY``, its score the best E
    over its rows (ties to the earlier scan), q-value and PEP null. A query
    whose every pair is out of range still has E = 0. The score is a ranking
    statistic (module docstring; D39, D45), as its engine's feature set says.

    The rows held are reduced again whenever they reach twice what the last
    reduction left (and at least ``max_rows``), so each row is sorted a
    bounded number of times however many keys there are (Codex's re-review
    of PR A, #11: past ``max_rows`` keys every batch re-sorted every winner,
    quadratic in the keys).

    The engine names the parameters and the regime, row by row
    (:func:`ladder_engine`; D42): rows of several parameter sets are never
    relabelled as one (M4), and a held-out and a pooled score, or two
    feature versions, never share a name. ``engine``, when given, is the
    name of every row; its rows must then be of one parameter set (Codex's
    review of PR A, M4: rows of two were relabelled and the max taken
    across them). Refused (H5, H6, #14): a row of unknown population, an E
    that is not finite, rows lacking the ``parameters`` column with no
    ``engine``, an empty parameters key or engine, and one key that names
    two precursors.

    One acquisition is scored in one regime by each parameter set (or under
    each given engine): one fold (a held-out k, or pooled deployment) and one
    feature version, across its targets and decoys, passes and roles, every
    batch and file (Codex's second re-review of PR A, A, and D42: a target
    held out of fold 0 and its decoy scored pooled were ranked against each
    other). Different acquisitions may be of different folds. Every field
    the destination requires is checked before any row is sorted (F).

    Rows of a sweep that took an experimental path (a labelled plan, §1.3)
    keep its mark: the output's metadata names every path any row names
    (``experimental``, evidence v4) and any input table's, dataset's,
    child's or file's metadata names (``sweep.queries.EXPERIMENTAL_KEY``;
    :func:`_experimental_paths`), the empty result's too (D51). ``evidence``
    may be a list of tables, datasets and paths, each read with its own
    metadata."""

    from constellation.massspec.search.schemas import PRECURSOR_SCORE_TABLE
    from constellation.massspec.search.search import PRECURSOR_SCORE_KEY

    if isinstance(max_rows, bool) or not isinstance(max_rows, (int, np.integer)) or int(max_rows) < 1:
        raise ValueError(f"max_rows must be an integer >= 1; got {max_rows!r}")
    max_rows = int(max_rows)
    if engine is not None and (not isinstance(engine, str) or not engine):
        raise ValueError("engine must name the engine; got an empty one")
    keys = ["modified_sequence", "precursor_charge", "acquisition_id", "engine", "is_decoy", "decoy_set", "pass",
            "role"]  # fmt: skip
    assert len(keys) == len(PRECURSOR_SCORE_KEY)
    sources = _sources(evidence)
    # Whether each source names its rows' parameters, decided source by
    # source, over every file of a dataset (Codex's third review of PR A, H2:
    # one empty table without the column dropped it from every source, and
    # two parameter sets under one engine= were taken as one).
    named = [_names_parameters(src) for src in sources]
    held: list[pa.Table] = []
    n_held = 0
    reduced = 0
    regimes: dict[tuple, tuple] = {}  # (acquisition, parameters or engine) -> (fold, feature version)
    given_parameters: set[str] = set()
    per = keys + ["precursor_id"]

    def reduce_held() -> pa.Table:
        return _best_per_key(pa.concat_tables(held), per)

    marks: list[str] = []
    seen_marks: set[str] = set()
    identified = unidentified = False

    def read():
        for src, has in zip(sources, named, strict=True):
            columns = list(_SCORE_COLUMNS) + (["parameters"] if engine is None or has else [])
            columns += ["experimental"] if "experimental" in src.schema.names else []
            yield from _batches(src, columns, max_rows)

    for b in read():
        t = pa.Table.from_batches([b])
        if t.num_rows == 0:
            continue
        # Under a caller's engine, rows that name their parameters and rows
        # that name none are not reduced together: the second could be of
        # any set (H2). Empty inputs carry no weight either way.
        if engine is not None:
            if "parameters" in t.column_names:
                identified = True
            else:
                unidentified = True
            if identified and unidentified:
                raise ValueError(f"engine={engine!r} would name rows that name their parameters and rows that name "
                                 "none as one: score them apart")  # fmt: skip
        if "experimental" in t.column_names:
            # The rows' own mark (D51), whatever metadata the input kept.
            for raw in pc.unique(t.column("experimental").drop_null()).to_pylist():
                if raw not in seen_marks:
                    seen_marks.add(raw)
                    marks.append(raw)
            t = t.drop_columns(["experimental"])
        _check_score_rows(t)
        if "parameters" in t.column_names:
            params = t.column("parameters")
            if params.null_count or pc.any(pc.equal(pc.utf8_length(params), 0)).as_py():
                raise ValueError("an evidence row names no parameters (null or empty): give engine= only for rows "
                                 "without the column")  # fmt: skip
        if engine is not None:
            eng = pa.array([engine] * t.num_rows, pa.string())
            if "parameters" in t.column_names:
                given_parameters.update(pc.unique(t.column("parameters")).to_pylist())
                if len(given_parameters) > 1:
                    raise ValueError(f"engine={engine!r} would name rows of {len(given_parameters)} parameter sets "
                                     "as one: score them apart, or leave engine= out so each is named by its "
                                     "parameters")  # fmt: skip
        else:
            eng = _engines(t)
        base = eng if engine is not None else t.column("parameters")
        seen = pa.table({"a": t.column("acquisition_id"), "b": base, "f": t.column("fold"),
                         "v": t.column("feature_version")}).group_by(["a", "b", "f", "v"]).aggregate([])  # fmt: skip
        for a, bb, f, v in zip(*(seen.column(c).to_pylist() for c in ("a", "b", "f", "v")), strict=True):
            was = regimes.setdefault((a, bb), (f, v))
            if was != (f, v):
                raise ValueError(f"acquisition {a} holds rows of several folds or feature versions under one "
                                 f"parameter set (fold {was[0]}, version {was[1]} and fold {f}, version {v}): a "
                                 "held-out fold's, pooled deployment's or two feature definitions' scores of one "
                                 "acquisition are not ranked together; reduce them apart")  # fmt: skip
        t = t.append_column("engine", eng).drop_columns([c for c in ("parameters",) if c in t.column_names])
        held.append(_best_per_key(t, per))
        n_held += held[-1].num_rows
        if n_held > max(max_rows, 2 * reduced):
            held = [reduce_held()]
            n_held = reduced = held[0].num_rows
    marked = _experimental_metadata(sources, marks)
    if not held:
        return _with_metadata(PRECURSOR_SCORE_TABLE.empty_table(), marked)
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
    # One row per destination key, as written (M3): nothing the casts made
    # equal may reach the table twice.
    dest = [k if k != "precursor_charge" else "charge" for k in keys]
    if out.group_by(dest, use_threads=False).aggregate([]).num_rows != out.num_rows:
        raise ValueError("two precursor scores share one PRECURSOR_SCORE_KEY after their types were made the "
                         "table's: their rows differed only in how a field was spelled")  # fmt: skip
    sort = [("acquisition_id", "ascending"), ("pass", "ascending"), ("role", "ascending"),
            ("modified_sequence", "ascending"), ("charge", "ascending"), ("is_decoy", "ascending"),
            ("decoy_set", "ascending"), ("engine", "ascending")]  # fmt: skip
    return _with_metadata(out.sort_by(sort), marked)


def _parts(src) -> list[tuple[pa.Schema, int]]:
    """(schema, rows) of every part of ``src``: a table; each file of a file
    dataset (its physical schema), each child of a union, an in-memory
    dataset whole."""
    import pyarrow.dataset as ds

    if isinstance(src, pa.Table):
        return [(src.schema, src.num_rows)]
    if isinstance(src, ds.UnionDataset):
        return [part for child in src.children for part in _parts(child)]
    if isinstance(src, ds.FileSystemDataset):
        return [(f.physical_schema, f.count_rows()) for f in src.get_fragments()]
    return [(src.schema, src.count_rows())]


def _names_parameters(src) -> bool:
    """Whether ``src``'s rows name their parameters (a ``parameters``
    column), refused when its parts with rows disagree: a dataset's schema
    is one file's, and a file whose column differs from it was read with
    nulls or without the column (H2)."""
    declared = "parameters" in src.schema.names
    if any(rows and ("parameters" in schema.names) != declared for schema, rows in _parts(src)):
        raise ValueError("the evidence's files differ in whether they name their parameters ('parameters' "
                         "column): read them as separate inputs")  # fmt: skip
    return declared


def _metadata_of(src) -> list:
    """The schema metadata of every part of ``src``: a table's; a
    dataset's own and each of its files' or children's, recursively (D51:
    a union dataset's children and an in-memory dataset were read by their
    first table's alone). An in-memory dataset's fragments hold its first
    table's metadata whatever the others' (Arrow's), so its tables' marks
    are read from the rows (``experimental``)."""
    import pyarrow.dataset as ds

    if isinstance(src, pa.Table):
        return [src.schema.metadata]
    out = [src.schema.metadata]
    if isinstance(src, ds.UnionDataset):
        for child in src.children:
            out += _metadata_of(child)
    elif isinstance(src, ds.FileSystemDataset):
        out += [f.physical_schema.metadata for f in src.get_fragments()]
    return out


def _experimental_paths(sources, marks: list[str] = ()) -> list[str]:
    """The experimental paths the sweeps of ``sources`` took: those the rows
    name (``experimental``, D51), and those any table's, dataset's, child's
    or file's metadata names (:func:`_metadata_of`; an empty marked file has
    no rows to name them); each mark checked (D57), the union sorted (D56);
    none for unlabelled rows."""
    from constellation.massspec.sweep.queries import (
        EXPERIMENTAL_KEY,
        canonical_experimental,
        experimental_paths_of,
    )

    raws = [("a row's experimental column", m) for m in marks]
    raws += [("an input's metadata", m.get(EXPERIMENTAL_KEY)) for src in _sources(sources)
             for m in _metadata_of(src) if m]  # fmt: skip
    return canonical_experimental(*(experimental_paths_of(raw, where) for where, raw in raws))


def _experimental_metadata(sources, marks: list[str] = ()) -> dict[bytes, bytes]:
    from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

    paths = _experimental_paths(sources, marks)
    return {EXPERIMENTAL_KEY: json.dumps(paths).encode()} if paths else {}


def _with_metadata(table: pa.Table, extra: dict[bytes, bytes]) -> pa.Table:
    if not extra:
        return table
    return table.replace_schema_metadata({**(table.schema.metadata or {}), **extra})
