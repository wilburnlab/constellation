"""The one feature function (ladder-evidence plan §3.4, §3.6): a batch's MS2
cells, matched by ``all`` within a raw tolerance R, to one selected point per
cell, each ion's LLR, and E per eligible (query, MS2 scan).

A cell is in range where its scan acquired the channel's theoretical m/z
(``Ledger.acquired``, gaps excluded), whether matched or not; a channel out
of range scores 0, a cell in range with no candidate is unmatched.
Selection, per cell, among its candidates within R:

- **production**: the nearest after the run's offset, |x − μ_run|; ties to
  the lower observed m/z, then the lower point index;
- **parity rules**: the nearest on the raw error |x| (the prototype's
  ``nearest``: ties to the lower m/z), then e = float32(x) −
  float32(offset(RT)), and intensity and percentile binned in float32. These
  are the prototype's rules applied to a sweep, for measuring how far the
  sweep departs from it; 1e-6 parity is held on the prototype's own frozen
  rows (``replay``), since a sweep's pairs, bounds and ranks are not the
  prototype's.

An ion is matched when |e| ≤ W, and R ≥ W + |μ| is required. Two ions of one
query served by one point in a scan are each counted and flagged
(``shared``), as the prototype counts them.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from constellation.massspec.search.ladder.model import (
    TIGHT_PPM,
    Configuration,
    ion_classes,
    ion_llr,
    purity_supply_bins,
    supply_bins,
    terminal_residue,
)
from constellation.massspec.search.ladder.parameters import ALL_FOLDS, ParameterSet, mode_key

__all__ = ["LadderContext", "ParityOffset", "LadderCells", "ladder_cells", "residues"]

_MODS = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}")


def residues(modified_sequence: str) -> str:
    """The residues of a ProForma string: modifications, global labels and
    the terminal dashes removed, the charge suffix dropped."""
    s = _MODS.sub("", modified_sequence.split("/", 1)[0])
    return s.replace("-", "").upper()


@dataclass(frozen=True)
class ParityOffset:
    """The prototype's per-run offset: ``np.interp`` of the scan's RT over a
    grid of RT bin medians (flat beyond the ends), in ppm."""

    rt: tuple[float, ...]
    offset: tuple[float, ...]

    def __call__(self, rt: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(rt, np.float64), np.asarray(self.rt, np.float64),
                         np.asarray(self.offset, np.float64))  # fmt: skip


@dataclass(frozen=True)
class LadderContext:
    """How a batch is scored: the ``configuration``, the parameters, the
    run's offset and the fold the run's pairs are in.

    The offset: in parity, ``parity_offset``, a function of RT (the
    prototype's grid of medians). In production, ``mu_run`` (ppm) when given
    (``mu_source`` says from where, "given" by default); else the
    parameters' offset for the run (``ParameterSet.run_offsets``, keyed by
    ``Ledger.source`` and the MS2 analyzer: "fitted"); else 0 ("none").

    Without ``parameters`` (the ion-row reducer, which feeds a fit) nothing
    is scored: ``window_ppm`` and ``g`` are then given, and the LLR is NaN."""

    parameters: ParameterSet | None = None
    configuration: Configuration = "production"
    mu_run: float | None = None
    mu_source: str = "given"
    parity_offset: Callable[[np.ndarray], np.ndarray] | None = None
    fold: int = ALL_FOLDS
    header_tolerance_ppm: float = 10.0
    tight_ppm: float = TIGHT_PPM
    window: float | None = None
    supply: Literal["scan", "purity"] | None = None

    def __post_init__(self) -> None:
        if self.configuration not in ("parity", "production"):
            raise ValueError(f"configuration must be 'parity' or 'production', got {self.configuration!r}")
        p = self.parameters
        if p is not None:
            if self.configuration != p.objective:
                raise ValueError(f"{self.configuration} scoring needs parameters fitted under the same objective; "
                                 f"these were fitted under {p.objective!r}")  # fmt: skip
            if self.window is not None and float(self.window) != p.window_ppm:
                raise ValueError(f"the window ({self.window} ppm) is not the parameters' ({p.window_ppm} ppm)")
            if self.supply is not None and self.supply != p.g:
                raise ValueError(f"the supply covariate ({self.supply!r}) is not the parameters' ({p.g!r})")
        elif self.window is None or self.supply is None:
            raise ValueError("without parameters, give the matching window (window) and the supply covariate (supply)")
        if self.supply not in (None, "scan", "purity"):
            raise ValueError(f"supply must be 'scan' or 'purity', got {self.supply!r}")
        if self.window is not None and not float(self.window) > 0:
            raise ValueError("the matching window must be positive")
        if self.configuration == "parity":
            if self.parity_offset is None:
                raise ValueError("parity scoring needs the prototype's offset function (parity_offset)")
            if self.mu_run is not None:
                raise ValueError("parity scoring takes its offset from parity_offset, not mu_run")
        elif self.parity_offset is not None:
            raise ValueError("production scoring corrects by mu_run; parity_offset is the parity configuration's")
        if self.mu_run is not None and not math.isfinite(float(self.mu_run)):
            raise ValueError("mu_run must be finite")

    @property
    def window_ppm(self) -> float:
        return self.parameters.window_ppm if self.parameters is not None else float(self.window)

    @property
    def g(self) -> str:
        return self.parameters.g if self.parameters is not None else str(self.supply)

    def describe(self) -> dict:
        """Everything but the parameters and the offset function, as plain
        data (the parameters by their key; the offset function by its
        grid when it is a :class:`ParityOffset`)."""
        po = self.parity_offset
        return {
            "configuration": self.configuration,
            "parameters": None if self.parameters is None else self.parameters.key(),
            "window_ppm": self.window_ppm,
            "g": self.g,
            "mu_run": self.mu_run,
            "mu_source": self.mu_source if self.mu_run is not None else None,
            "parity_offset": ({"rt": list(po.rt), "offset": list(po.offset)} if isinstance(po, ParityOffset)
                              else (None if po is None else repr(po))),
            "fold": self.fold,
            "header_tolerance_ppm": self.header_tolerance_ppm,
            "tight_ppm": self.tight_ppm,
        }  # fmt: skip


@dataclass(frozen=True)
class LadderCells:
    """What :func:`ladder_cells` found in a batch.

    Per pair (the scored eligible pairs, sorted as ``QueryBatch.eligible``):
    ``query``, ``row``, ``evidence`` (E), ``n_ions`` … ``n_shared``,
    ``transmitted_share``, ``purity`` and its parts, the header flag, ``g``,
    its bin and source, the offset, the mode and the parameters' mode.

    Per cell with a cell (the selected candidate): ``cell_pair`` (into the
    pairs), its channel, point, raw error, residual, intensity, percentile,
    chance count, class, ``matched``, ``shared`` and ``llr``.

    Per candidate (every row of the cells, for the ion-row reducer):
    ``cand_cell`` (into the cells) and ``cand_selected``; the cells' arrays
    are indexed through it."""

    # pairs
    query: np.ndarray
    row: np.ndarray
    evidence: np.ndarray
    n_ions: np.ndarray
    n_in_range: np.ndarray
    n_matched: np.ndarray
    n_tight: np.ndarray
    n_shared: np.ndarray
    transmitted_share: np.ndarray
    purity: np.ndarray
    purity_unclipped: np.ndarray
    purity_partial: np.ndarray
    header_match: np.ndarray
    header_isotope: np.ndarray
    g: np.ndarray
    g_bin: np.ndarray
    g_source: np.ndarray
    mu_run: np.ndarray
    mode: np.ndarray
    parameter_mode: np.ndarray
    mu_source: str
    # cells (selected candidates)
    cell_pair: np.ndarray
    cell_channel: np.ndarray
    cell_channel_index: np.ndarray
    cell_point: np.ndarray
    cell_mz_observed: np.ndarray
    cell_error_raw: np.ndarray
    cell_error: np.ndarray
    cell_intensity: np.ndarray
    cell_percentile: np.ndarray
    cell_chance_count: np.ndarray
    cell_class: np.ndarray
    cell_ion_number: np.ndarray
    cell_matched: np.ndarray
    cell_shared: np.ndarray
    cell_llr: np.ndarray
    # candidates
    cand_cell: np.ndarray
    cand_selected: np.ndarray
    cand_point: np.ndarray
    cand_mz_observed: np.ndarray
    cand_error_raw: np.ndarray
    cand_error: np.ndarray
    cand_intensity: np.ndarray
    cand_percentile: np.ndarray


def _first_of_groups(group: np.ndarray, *keys: np.ndarray) -> np.ndarray:
    """The row of each group (``group`` ascending) with the smallest keys, in
    order (``keys`` most significant first)."""
    order = np.lexsort((*reversed(keys), group))
    g = group[order]
    first = np.ones(order.size, bool)
    if order.size:
        first[1:] = g[1:] != g[:-1]
    return order[first]


def _supply(scans, rows: np.ndarray, *, imputed: bool) -> np.ndarray:
    """TIC × injection time (s) of each MS2 scan: what the prototype's g is
    the log of. An injection time the ledger imputed is used only when
    ``imputed`` (production); the prototype read none, so parity's g is
    then missing (NaN, bin 2)."""
    iit = scans.iit[rows] / 1000.0
    if not imputed and scans.iit_imputed is not None:
        iit = np.where(scans.iit_imputed[rows], np.nan, iit)
    return scans.tic[rows] * iit


def ladder_cells(batch, ctx: LadderContext, *, co_isolation=None, queries: np.ndarray | None = None) -> LadderCells:
    """The ladder evidence of ``batch`` (module docstring): every §1.2
    eligible (query, MS2 scan) pair, each with its header flag (the
    prototype scored only pairs whose flag named the query; a consumer that
    wants those filters on ``header_match``, and the off-target pairs stay
    for the ladder score's p0). ``co_isolation`` (``sweep.windows.
    CoIsolation`` of the same batch, the same eligible pairs) gives the
    production g its purity."""
    from constellation.massspec.sweep.reduce import _find_cells

    plan, scans = batch.plan, batch.scans
    W = ctx.window_ppm
    tr = batch.transmission(2, queries)
    q, r = tr.query, tr.row
    hm = batch.header(2, queries)
    header = hm.matches(ctx.header_tolerance_ppm)
    n_pairs = q.size
    production = ctx.configuration == "production"

    # The pairs' modes, and the parameters each is scored with.
    codes, modes = scans.fragmentation_modes()
    names = np.array([mode_key(m) for m in modes] + ["*"], dtype=object)
    pair_mode = names[np.where(codes[r] >= 0, codes[r], len(modes))] if n_pairs else np.empty(0, object)
    resolved_by_name: dict = {}
    if ctx.parameters is not None:
        resolved = {m: ctx.parameters.resolve(m, ctx.fold) for m in dict.fromkeys(pair_mode.tolist())}
        param_mode = np.array([resolved[m][0] for m in pair_mode.tolist()], dtype=object)
        resolved_by_name = {name: prm for name, prm in resolved.values()}
    else:
        param_mode = np.full(n_pairs, None, dtype=object)

    # The supply covariate g per pair (§3.3). Parity's (and a scan g's) is
    # log10(TIC·iit). Production's purity g is log10(purity·TIC·iit) where
    # the purity is certain (known, its windows acquired whole, every
    # transmitted isotope given a channel); elsewhere the scan's own supply
    # in bins of its own (``purity_supply_bins``), with the reason in
    # ``g_source``. An imputed injection time is used only in production.
    supply = _supply(scans, r, imputed=production)
    purity = np.full(n_pairs, np.nan)
    purity_raw = np.full(n_pairs, np.nan)
    partial = np.zeros(n_pairs, bool)
    complete = np.ones(n_pairs, bool)
    if co_isolation is not None:
        if not (np.array_equal(co_isolation.query, q) and np.array_equal(co_isolation.row, r)):
            raise ValueError("the co-isolation share is not of this batch's eligible pairs")
        purity = np.asarray(co_isolation.purity, np.float64)
        purity_raw = np.asarray(co_isolation.purity_unclipped, np.float64)
        partial = np.asarray(co_isolation.partial, bool)
        if getattr(co_isolation, "complete", None) is not None:
            complete = np.asarray(co_isolation.complete, bool)
    use_purity = ctx.g == "purity"
    if use_purity and co_isolation is None:
        raise ValueError("these parameters' g is the purity's: score with the co-isolation share (MS1 and window totals)")
    with np.errstate(invalid="ignore", divide="ignore"):
        g_scan = np.log10(np.maximum(supply, 1.0))
        g_pur = np.log10(np.maximum(purity * supply, 1.0))
    if use_purity:
        known = ~np.isnan(purity)
        certain = known & ~partial & complete & np.isfinite(g_pur)
        g = np.where(certain, g_pur, g_scan)
        g_source = np.where(certain, "purity", np.where(~known, "scan:unknown",
                            np.where(partial, "scan:partial", "scan:incomplete"))).astype(object)  # fmt: skip
        g_bin = purity_supply_bins(g_pur, certain, g_scan)
    else:
        g = g_scan
        g_source = np.full(n_pairs, "scan", dtype=object)
        g_bin = supply_bins(g)

    # The offset per pair. The sweep's raw tolerance R must hold every
    # candidate the corrected window can select: R ≥ W + |μ|.
    if ctx.configuration == "parity":
        mu_pair = np.asarray(ctx.parity_offset(scans.rt[r]), np.float64)
        mu_source = "parity"
    else:
        mu, mu_source = ctx.mu_run, ctx.mu_source
        if mu is None:
            analyzer = scans.one_analyzer(2, "the ladder scorer")
            mu = None if ctx.parameters is None else ctx.parameters.offset(scans.source, analyzer)
            mu_source = "fitted" if mu is not None else "none"
        mu_pair = np.full(n_pairs, 0.0 if mu is None else float(mu))
    raw_tol = float(batch.settings.tolerances[2][0])
    if n_pairs and not np.all(np.isfinite(mu_pair)):
        raise ValueError("the run's offset is not finite")
    if n_pairs and raw_tol < W + float(np.max(np.abs(mu_pair))) - 1e-9:
        raise ValueError(f"the sweep's raw tolerance ({raw_tol} ppm) is narrower than the window plus the run's "
                         f"offset ({W} + {float(np.max(np.abs(mu_pair))):.3f} ppm): widen it and sweep again")  # fmt: skip

    # The cells of the scored pairs.
    # A cell is in range where its scan acquired the channel's theoretical
    # m/z (``Ledger.acquired``), matched or not: a match whose point lies
    # inside the range for a channel just outside it is not counted.
    cells = batch.cells(2, fill=True, queries=queries)
    cell_pair_all = _find_cells((q, r), (cells.query, cells.row)) if n_pairs else np.full(cells.n, -1)
    if cells.n:
        acquired = scans.acquired(cells.row, cells.channels.mz[cells.channel_index])
        cell_pair_all = np.where(acquired, cell_pair_all, -1)
    rows = np.flatnonzero(cell_pair_all >= 0)
    cq, cr, cc = cells.query[rows], cells.row[rows], cells.channel[rows]
    pair_of_row = cell_pair_all[rows]
    new = np.ones(rows.size, bool)
    if rows.size:
        new[1:] = (cq[1:] != cq[:-1]) | (cr[1:] != cr[:-1]) | (cc[1:] != cc[:-1])
    group = np.cumsum(new) - 1
    n_cells = int(new.sum())
    matched_row = cells.matched[rows]
    x = cells.mz_error_ppm[rows]
    mz_obs = cells.mz_observed[rows]
    point = cells.point_index[rows]
    mu_row = mu_pair[pair_of_row]
    key = np.abs(x) if ctx.configuration == "parity" else np.abs(x - mu_row)
    key = np.where(matched_row, key, np.inf)
    sel_rows = _first_of_groups(group, key, np.where(matched_row, mz_obs, np.inf), point)
    sel_mask = np.zeros(rows.size, bool)
    sel_mask[sel_rows] = True

    cell_pair = pair_of_row[sel_rows]
    s_matched = matched_row[sel_rows]
    s_x = x[sel_rows]
    if ctx.configuration == "parity":
        e_row = (x.astype(np.float32) - mu_row.astype(np.float32)).astype(np.float64)
    else:
        e_row = x - mu_row
    s_e = e_row[sel_rows]
    with np.errstate(invalid="ignore"):
        hit = s_matched & (np.abs(s_e) <= W)
    abs_x = np.where(matched_row, np.abs(x), np.inf)
    best_raw = np.full(n_cells, np.inf)
    np.minimum.at(best_raw, group, abs_x)
    tight = best_raw <= ctx.tight_ppm

    # Two ions of a query sharing a point in a scan: each counted, flagged.
    s_point = point[sel_rows]
    shared = np.zeros(n_cells, bool)
    if hit.any():
        h_at = np.flatnonzero(hit & (s_point >= 0))
        by = np.lexsort((s_point[h_at], cell_pair[h_at]))
        hp, pp = cell_pair[h_at][by], s_point[h_at][by]
        dup = np.zeros(by.size, bool)
        if by.size > 1:
            same = (hp[1:] == hp[:-1]) & (pp[1:] == pp[:-1])
            dup[1:] |= same
            dup[:-1] |= same
        shared[h_at[by][dup]] = True

    # Classes.
    ch = cells.channel_index[rows][sel_rows]
    channels = cells.channels
    targets = plan.targets
    local_q = np.unique(q)
    seqs = targets.column("modified_sequence").take(np.asarray(local_q)).to_pylist() if local_q.size else []
    res = [residues(s or "") for s in seqs]
    term_of = np.zeros(plan.precursor_charge.size, np.int64)
    len_of = np.zeros(plan.precursor_charge.size, np.int64)
    term_of[local_q] = [terminal_residue(s) for s in res]
    len_of[local_q] = [len(s) for s in res]
    cq_sel = q[cell_pair]
    cls = ion_classes(term_of[cq_sel], channels.ion_type[ch], channels.fragment_charge[ch],
                      plan.precursor_charge[cq_sel], channels.position[ch], len_of[cq_sel]) if ch.size else \
        np.empty(0, np.int16)  # fmt: skip
    is_y = channels.ion_type[ch] == 4
    ion_number = np.where(is_y, len_of[cq_sel] - 1 - channels.position[ch], channels.position[ch] + 1)

    intensity = cells.intensity[rows][sel_rows]
    pct_all = cells.features.get("percentile")
    if pct_all is None:
        raise ValueError("the ladder scorer needs the MS2 point feature 'percentile' (SweepSettings.point_features)")
    percentile = pct_all[rows][sel_rows]
    h_all = cells.shadow_count
    if h_all is None:
        raise ValueError("the ladder scorer needs MS2 shadows (SweepSettings.shadows)")
    chance = h_all[rows][sel_rows]

    # Each cell's LLR, by the parameters of its pair's mode. The prototype's
    # ion rows hold intensity and percentile in float32, and it bins them so
    # (a float32 log10); its rule does too.
    if ctx.configuration == "parity":
        llr_int = intensity.astype(np.float32)
        llr_pct = percentile.astype(np.float32)
    else:
        llr_int, llr_pct = intensity, percentile
    llr = np.zeros(n_cells) if ctx.parameters is not None else np.full(n_cells, np.nan)
    cell_param = param_mode[cell_pair] if n_cells else np.empty(0, object)
    for m in (dict.fromkeys(cell_param.tolist()) if ctx.parameters is not None else ()):
        at = np.flatnonzero(cell_param == m)
        prm = resolved_by_name[m]
        llr[at] = ion_llr(prm, cls=cls[at], g_bin=g_bin[cell_pair[at]], matched=hit[at], error=s_e[at],
                          intensity=llr_int[at], percentile=llr_pct[at], chance_count=chance[at],
                          mu=None if ctx.configuration == "parity" else 0.0)  # fmt: skip

    def per_pair(values) -> np.ndarray:
        return np.bincount(cell_pair, weights=values, minlength=n_pairs)

    evidence = per_pair(llr) / math.log(10)
    n_ions = np.diff(plan.fragments.offsets)[q].astype(np.int64)
    return LadderCells(
        query=q, row=r, evidence=evidence, n_ions=n_ions,
        n_in_range=np.bincount(cell_pair, minlength=n_pairs), n_matched=per_pair(hit).astype(np.int64),
        n_tight=per_pair(tight).astype(np.int64), n_shared=per_pair(shared).astype(np.int64),
        transmitted_share=tr.share, purity=purity, purity_unclipped=purity_raw, purity_partial=partial,
        header_match=header, header_isotope=hm.isotope, g=g, g_bin=g_bin, g_source=g_source,
        mu_run=mu_pair if mu_source != "none" else np.full(n_pairs, np.nan),
        mode=pair_mode, parameter_mode=param_mode, mu_source=mu_source,
        cell_pair=cell_pair, cell_channel=cc[sel_rows], cell_channel_index=ch, cell_point=s_point,
        cell_mz_observed=mz_obs[sel_rows], cell_error_raw=s_x, cell_error=s_e, cell_intensity=intensity,
        cell_percentile=percentile, cell_chance_count=chance, cell_class=cls, cell_ion_number=ion_number,
        cell_matched=hit, cell_shared=shared, cell_llr=llr,
        cand_cell=group, cand_selected=sel_mask, cand_point=point, cand_mz_observed=mz_obs, cand_error_raw=x, cand_error=e_row,
        cand_intensity=cells.intensity[rows], cand_percentile=pct_all[rows],
    )  # fmt: skip
