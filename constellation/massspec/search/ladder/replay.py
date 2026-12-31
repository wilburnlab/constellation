"""Parity: the ported model on the prototype's own frozen rows (ladder-
evidence plan §6.1; Codex's design review of §3.6, H1–H5).

The prototype's E per (query, scan) depends on a pair population, scan
bounds, ranks, folds and modes that a sweep does not reproduce: its pairs
came from an older XIC producer, its scan bounds and percentiles are
float32, its ties follow NumPy's sort, its folds are a pool's index in a
sorted list and its modes an injection name. Parity is therefore held here,
on those frozen inputs, to 1e-6; the sweep path (``evidence``,
``scorer``) is production, and its ``parity`` configuration only applies
the prototype's rules (raw nearest, float32 offset and bins, unimputed
injection times) for measuring the departures.

Inputs, the pilot's columns (``pool_dda_frag_ions.py``):

- ``pairs``: ``run``, ``pair``, ``modified_sequence``, ``L``, ``qz``,
  ``tic``, ``iit_s``, ``win_lo``, ``win_hi`` (float32), ``mode``, ``fold``
  (the fold the pair is scored in);
- ``ions``: ``run``, ``pair``, ``ion_type``, ``ion_number``, ``frag_z``,
  ``mz``, ``err``, ``inten``, ``pct`` (float32), ``shift_hits`` and
  ``offset`` (the run's float32 offset at the pair's RT).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.search.ladder.model import ion_classes, ion_llr, supply_bins
from constellation.massspec.search.ladder.parameters import ParameterSet, check_fold

__all__ = ["PilotRows", "pilot_rows", "replay_pilot", "pilot_terminal"]

#: The prototype strips modifications with this pattern only.
_PILOT_TOKEN = re.compile(r"\[[^\]]*\]")


def pilot_terminal(modified_sequence: str) -> int:
    """The prototype's terminal class: its own bracket stripping, then 0 for
    a C-terminal K/R, 1 for an N-terminal K/R, 2 for neither."""
    res = _PILOT_TOKEN.sub("", modified_sequence)
    return 0 if res[-1:] in ("K", "R") and res else (1 if res[:1] in ("K", "R") and res else 2)


def _np(table: pa.Table, name: str, dtype=None) -> np.ndarray:
    values = table.column(name).to_numpy(zero_copy_only=False)
    return values if dtype is None else values.astype(dtype)


@dataclass(frozen=True)
class PilotRows:
    """The prototype's ion rows made ready for its arithmetic: each ion's
    pair (``g``), in-window flag, residual (``inf`` for a miss or an ion out
    of window), class, supply bin, float32 intensity and percentile, chance
    count, and its pair's mode and fold."""

    g: np.ndarray
    inwin: np.ndarray
    e: np.ndarray
    cls: np.ndarray
    gb: np.ndarray
    inten: np.ndarray
    pct: np.ndarray
    h: np.ndarray
    mode: np.ndarray
    fold: np.ndarray


def pilot_rows(pairs: pa.Table, ions: pa.Table) -> PilotRows:
    """:class:`PilotRows` of the pilot's frozen ``pairs`` and ``ions``
    (module docstring), step for step as the prototype makes them."""
    p_run = pairs.column("run").to_pylist()
    p_pair = _np(pairs, "pair", np.int64)
    index = {(r, int(p)): i for i, (r, p) in enumerate(zip(p_run, p_pair, strict=True))}
    if len(index) != pairs.num_rows:
        raise ValueError("pairs repeat a (run, pair)")
    i_run = ions.column("run").to_pylist()
    i_pair = _np(ions, "pair", np.int64)
    try:
        g = np.fromiter((index[(r, int(p))] for r, p in zip(i_run, i_pair, strict=True)), np.int64, ions.num_rows)
    except KeyError as exc:
        raise ValueError(f"an ion row has no pair: {exc}") from None

    # The scan window, compared in float32 with NaN never outside.
    mz = _np(ions, "mz", np.float32)
    lo = _np(pairs, "win_lo", np.float32)[g]
    hi = _np(pairs, "win_hi", np.float32)[g]
    inwin = ~((mz < lo) | (mz > hi))
    # e = float32(err) − float32(offset), widened; non-finite is a miss.
    e = (_np(ions, "err", np.float32) - _np(ions, "offset", np.float32)).astype(np.float64)
    e = np.where(np.isfinite(e), e, np.inf)
    e = np.where(inwin, e, np.inf)

    # Classes from the pilot's own sequence handling and its ion numbers.
    L = _np(pairs, "L", np.int64)[g]
    term = np.array([pilot_terminal(s) for s in pairs.column("modified_sequence").to_pylist()], np.int64)[g]
    ion_type = _np(ions, "ion_type", np.int64)
    number = _np(ions, "ion_number", np.int64)
    position = np.where(ion_type == 4, L - 1 - number, number - 1)
    cls = ion_classes(term, ion_type, _np(ions, "frag_z", np.int64), _np(pairs, "qz", np.int64)[g], position, L)

    # g: log10 of the raw supply, a non-finite one in bin 2.
    with np.errstate(invalid="ignore"):
        log_ions = np.log10(np.maximum(_np(pairs, "tic", np.float64) * _np(pairs, "iit_s", np.float64), 1.0))
    gb = supply_bins(log_ions)[g]
    # A fold exactly (Codex's second re-review of PR A, E: a float fold of
    # 0.99 was truncated to fold 0), every pair's, in its own type before any
    # narrowing (its third review, M5: a uint64 fold of 2⁶⁴ − 1 became −1,
    # pooled).
    fold_col = pairs.column("fold")
    if not pa.types.is_integer(fold_col.type) or fold_col.null_count:
        raise ValueError(f"the pairs' fold must be an integer column without nulls, not {fold_col.type}")
    for f in pc.unique(fold_col).to_pylist():
        check_fold(f, "a pair's fold")
    return PilotRows(
        g=g, inwin=inwin, e=e, cls=cls.astype(np.int64), gb=gb.astype(np.int64), inten=_np(ions, "inten", np.float32),
        pct=_np(ions, "pct", np.float32), h=_shift_hits(ions),
        mode=_modes(pairs), fold=_np(pairs, "fold", np.int64),
    )  # fmt: skip


def _shift_hits(ions: pa.Table) -> np.ndarray:
    """The ions' chance counts, whole numbers of positions read in their own
    type (Codex's third review of PR A, M5: 0.75 added to every count was
    truncated away before ``chance_rate`` could refuse it): an integer
    column, or a float one of finite whole values; never null."""
    col = ions.column("shift_hits")
    if col.null_count:
        raise ValueError("an ion's shift_hits is null")
    if pa.types.is_integer(col.type):
        return pc.cast(col, pa.int64()).to_numpy()
    if not pa.types.is_floating(col.type):
        raise ValueError(f"the ions' shift_hits must be whole numbers, not {col.type}")
    values = col.to_numpy().astype(np.float64)
    if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
        raise ValueError("an ion's shift_hits is not a whole number of positions")
    return values.astype(np.int64)


def _modes(pairs: pa.Table) -> np.ndarray:
    """Each pair's mode; an unknown (null) mode is "*", grouped and resolved
    as one (Codex's review of PR A, M1: ``str(None)`` was grouped and then
    compared with None, and its pairs scored 0)."""
    return np.asarray(["*" if m is None else str(m) for m in pairs.column("mode").to_pylist()], dtype=object)


def replay_pilot(pairs: pa.Table, ions: pa.Table, parameters: ParameterSet) -> np.ndarray:
    """E of every row of ``pairs`` (module docstring), in ``pairs`` order:
    the prototype's arithmetic, step for step, with the ported model. A pair
    of a mode and fold the fit skipped (``meta["skipped"]``) has E = 0, as
    in the prototype."""
    from constellation.massspec.search.ladder.evidence import check_feature_version

    if parameters.objective != "parity":
        raise ValueError("the pilot's rows are replayed with parameters fitted under the parity objective")
    # The context's own check (Codex's third review of PR A, M5: a set of
    # feature version 4 was replayed).
    check_feature_version(parameters)
    W = parameters.window_ppm
    rows = pilot_rows(pairs, ions)
    matched = np.abs(rows.e) <= W
    llr = np.zeros(ions.num_rows)
    mode, fold = rows.mode[rows.g], rows.fold[rows.g]
    # A mode and fold the fit skipped is unscored, E = 0 as in the
    # prototype; any other missing parameters are an error.
    skipped = {(str(m), int(f)) for m, f, *_ in parameters.meta.get("skipped", [])}
    for m, f in sorted({(a, int(b)) for a, b in zip(mode, fold, strict=True)}):
        if (m, f) in skipped:
            continue
        at = np.flatnonzero((mode == m) & (fold == f))
        _, prm = parameters.resolve(m, f)
        llr[at] = ion_llr(prm, cls=rows.cls[at], g_bin=rows.gb[at], matched=matched[at], error=rows.e[at],
                          intensity=rows.inten[at], percentile=rows.pct[at], chance_count=rows.h[at])  # fmt: skip
    llr[~rows.inwin] = 0.0
    return np.bincount(rows.g, llr, pairs.num_rows) / math.log(10)
