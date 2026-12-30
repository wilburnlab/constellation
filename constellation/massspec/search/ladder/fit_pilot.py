"""The prototype's fit, ported step for step (ladder-evidence plan §3.2,
§3.8, parity): ``pool_confident_replicate.fit``, ``fit_pi``, ``fit_a`` and
``pool_dda_frag_score.fit_kappa`` / ``hist_density``, on the pilot's frozen
row shape (``replay.pilot_rows``).

This is parity, so it keeps the prototype's arithmetic in NumPy float64
over its float32 rows, its fixed iteration counts and its bracket ends; the
production fit is ``fit`` (PR B's production half). Every EM iteration and
every bracketed solve is written to a ``core.stats.fit_trace.FitTrace``.

The driver, :func:`fit_pilot`, is the prototype's per-mode, per-fold loop:
the reference mode first; parameters that score fold k are trained on the
other fold; a mode with fewer than 500 training pairs takes the reference
mode's parameters of the same fold (none: it is skipped, and its pairs are
unscored); one with fewer than 50,000 control ions borrows κ and f_N from
the reference of the same fold, if there is one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from constellation.core.stats.fit_trace import FitTrace
from constellation.massspec.search.ladder.model import (
    INT_EDGES,
    N_CLASSES,
    N_G,
    N_SHIFTS,
    PCT_EDGES,
    SHADOW_PPM,
    LadderParameters,
    intensity_bins,
)
from constellation.massspec.search.ladder.parameters import ParameterSet
from constellation.massspec.search.ladder.replay import PilotRows, pilot_rows

__all__ = ["PilotFit", "fit_pilot", "fit_pilot_mode"]

_NI = INT_EDGES.size + 1
_LO, _HI = -12.0, 12.0


def _sig(x):
    return 1 / (1 + np.exp(-x))


def _chance_rate(h: np.ndarray, W: float) -> np.ndarray:
    p = (h + 0.5) / (N_SHIFTS + 1)
    return -np.log1p(-p) * W / SHADOW_PPM


def _qprob(rate, kappa):
    return np.clip(1 - np.exp(-kappa * rate), 1e-4, 0.98)


def _hist_density(x, w, edges):
    h, _ = np.histogram(x, edges, weights=w)
    h = h + 1e-3 * max(h.sum(), 1)
    return h / h.sum() / np.diff(edges)


def _fit_kappa(rate, hit, cls, *, min_n: int = 2000, trace: FitTrace | None = None, group: str = "") -> np.ndarray:
    """κ_c with Σ q = matches (+0.5 for a class's own); global κ for a class
    with fewer than ``min_n`` ions. Bisection on log κ in [−6, 6], 60 steps."""

    def solve(r, k, name, index):
        lo, hi = -6.0, 6.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _qprob(r, np.exp(mid)).sum() < k else (lo, mid)
        out = np.exp((lo + hi) / 2)
        if trace is not None:
            trace.solve("chance", f"{group}|{name}{index}", 0, "log_kappa", np.log(out),
                        residual=float(_qprob(r, out).sum() - k), bracket=hi - lo, lower=-6.0, upper=6.0)  # fmt: skip
        return out

    g = solve(rate, hit.sum(), "global", "")
    out = np.full(N_CLASSES, g)
    for c in range(N_CLASSES):
        m = cls == c
        if m.sum() >= min_n:
            out[c] = solve(rate[m], hit[m].sum() + 0.5, "class", c)
    return out


def _fit_a(r_c, ch_c, ch_g, b, nC, prior_a=None, k=0.0, *, trace=None, group="", stage=""):
    lo, hi = np.full(nC, _LO), np.full(nC, _HI)
    tgt = r_c + (k * _sig(prior_a) if prior_a is not None else 0.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        got = np.bincount(ch_c, _sig(mid[ch_c] + b[ch_g]), nC) + (k * _sig(mid) if prior_a is not None else 0.0)
        up = got < tgt
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    a = (lo + hi) / 2
    if trace is not None:
        got = np.bincount(ch_c, _sig(a[ch_c] + b[ch_g]), nC) + (k * _sig(a) if prior_a is not None else 0.0)
        trace.solve("pi", group, 0, stage, a, residual=got - tgt, bracket=hi - lo, lower=_LO, upper=_HI)
    return a


def _fit_pi(r_ion, cls_m, gb_m, cls_t, gb_t, k, *, trace=None, group=""):
    def p2(c):
        return ((c % 120) // 30) * 6 + (c % 6)

    def p1(c):
        return c % 120

    b = np.zeros(N_G)
    a2 = np.zeros(24)
    for it in range(4):
        a2 = _fit_a(np.bincount(p2(cls_m), r_ion, 24) + 0.5, p2(cls_t), gb_t, b, 24, trace=trace, group=group,
                    stage=f"a24.{it}")  # fmt: skip
        lo, hi = np.full(N_G, _LO), np.full(N_G, _HI)
        tgt = np.bincount(gb_m, r_ion, N_G) + 0.5
        for _ in range(50):
            mid = (lo + hi) / 2
            got = np.bincount(gb_t, _sig(a2[p2(cls_t)] + mid[gb_t]), N_G)
            up = got < tgt
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        b = (lo + hi) / 2
        if trace is not None:
            got = np.bincount(gb_t, _sig(a2[p2(cls_t)] + b[gb_t]), N_G)
            trace.solve("pi", group, 0, f"beta.{it}", b, residual=got - tgt, bracket=hi - lo, lower=_LO, upper=_HI)
    a1 = _fit_a(np.bincount(p1(cls_m), r_ion, 120), p1(cls_t), gb_t, b, 120, a2[p2(np.arange(120))], k,
                trace=trace, group=group, stage="a120")  # fmt: skip
    a0 = _fit_a(np.bincount(cls_m, r_ion, N_CLASSES), cls_t, gb_t, b, N_CLASSES, a1[p1(np.arange(N_CLASSES))], k,
                trace=trace, group=group, stage="a360")  # fmt: skip
    return a0, b


def fit_pilot_mode(
    rows: PilotRows,
    sel: np.ndarray,
    train_pairs: np.ndarray,
    ctl_pairs: np.ndarray,
    *,
    window_ppm: float = 20.0,
    borrow: LadderParameters | None = None,
    min_ctl_ions: int = 50000,
    prior_k: float = 100.0,
    n_iter: int = 60,
    min_kappa_ions: int = 2000,
    trace: FitTrace | None = None,
    group: str = "",
) -> LadderParameters:
    """The prototype's ``fit`` for one mode and training fold: ``sel`` the
    ion rows it reads, ``train_pairs`` / ``ctl_pairs`` per pair (already
    restricted to the training fold)."""
    _check_masks(rows, sel, train_pairs, ctl_pairs)
    n_iter = _check_iterations(n_iter)
    W = float(window_ppm)
    gid = rows.g[sel]
    e = rows.e[sel]
    cls = rows.cls[sel]
    inwin = rows.inwin[sel]
    pct, inten, h = rows.pct[sel], rows.inten[sel], rows.h[sel]
    matched = np.abs(e) <= W
    c_ion = ctl_pairs[gid] & inwin
    if c_ion.sum() >= min_ctl_ions or borrow is None:
        kappa = _fit_kappa(_chance_rate(h[c_ion], W), matched[c_ion], cls[c_ion], min_n=min_kappa_ions, trace=trace,
                           group=group)  # fmt: skip
        fN = _hist_density(pct[c_ion & matched], None, PCT_EDGES)
        chance_from = "own"
    else:
        kappa, fN, chance_from = np.asarray(borrow.kappa), np.asarray(borrow.f_null), "borrowed"
    t_ion = train_pairs[gid] & inwin
    m = t_ion & matched
    ee, cc = e[m], cls[m]
    ib = intensity_bins(inten[m])  # the same float32 log10 on every CPU (D65)
    pb = np.clip(np.searchsorted(PCT_EDGES, pct[m], side="right") - 1, 0, 9)
    lam, mu, sg, fR = np.full(N_CLASSES, 0.5), 0.0, np.full(_NI, 3.0), np.ones(10)
    r = np.zeros(ee.size)
    def terms(lam, mu, sg, fR):
        a = lam[cc] * np.exp(-0.5 * ((ee - mu) / sg[ib]) ** 2) / (np.sqrt(2 * np.pi) * sg[ib]) * fR[pb]
        return a, (1 - lam[cc]) / (2 * W) * fN[pb]

    for it in range(n_iter):
        a, bb = terms(lam, mu, sg, fR)
        r = a / (a + bb)
        objective = float(np.sum(np.log(a + bb)))
        before = (lam, mu, sg, fR)
        old = np.concatenate([lam, [mu], sg, fR])
        lam = (np.bincount(cc, r, N_CLASSES) + 1) / (np.bincount(cc, None, N_CLASSES) + 2)
        mu = float(np.sum(r * ee) / r.sum())
        v = np.bincount(ib, r * (ee - mu) ** 2, _NI) / np.maximum(np.bincount(ib, r, _NI), 1e-9)
        sg = np.sqrt(np.clip(v, 0.25, 100))
        fR = _hist_density(pct[m], r, PCT_EDGES)
        if trace is not None:
            # Each iteration's row holds the parameters its objective was
            # evaluated at, before the step's update, and the step's change,
            # as the production fit records them (Codex's review of PR B
            # after the PR A merge, L3: the objective had been paired with
            # the updated parameters).
            new = np.concatenate([lam, [mu], sg, fR])
            change = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), 1e-9)))
            trace.record("em", group, it, objective=objective, max_rel_change=change, lam=before[0], mu=before[1],
                         sigma=before[2], f_real=before[3])  # fmt: skip
    if trace is not None:
        # The returned parameters and their own objective (the prototype's
        # update count and parameters unchanged: this is evaluated only).
        a_end, bb_end = terms(lam, mu, sg, fR)
        trace.record("em", group, n_iter, objective=float(np.sum(np.log(a_end + bb_end))), lam=lam, mu=mu,
                     sigma=sg, f_real=fR)  # fmt: skip
        trace.end("em", group, n_iter, converged=False, stop_reason="fixed iterations (the prototype's 60)")
    gb = rows.gb[sel]
    a_c, b_g = _fit_pi(r, cc, gb[m], cls[t_ion], gb[t_ion], prior_k, trace=trace, group=group)
    return LadderParameters(
        a=a_c, beta=b_g, kappa=kappa, f_real=fR, f_null=fN, mu=mu, sigma=sg, window_ppm=W, g="scan",
        objective="parity", lam=lam, note=chance_from,
        extra={"n_train_pairs": int(train_pairs.sum()), "n_ctl_ions": int(c_ion.sum()),
               "sig_n": np.bincount(ib, r, _NI).tolist(), "n_ch": np.bincount(cls[t_ion], None, N_CLASSES).tolist()},
    )  # fmt: skip


def _check_masks(rows: PilotRows, sel, train_pairs, ctl_pairs) -> None:
    """``fit_pilot_mode``'s masks, as :func:`fit_pilot` checks its own
    (Codex's review of PR B after the PR A merge, M7): boolean flags, one per
    ion row (``sel``) or per pair, the training and control pairs disjoint.
    An integer 0/1 mask had been read as indices, changing the fit under
    the same reported counts."""
    n_pairs = np.asarray(rows.mode).shape[0]
    for name, m, n, what in (("sel", sel, np.asarray(rows.g).shape[0], "ion row"),
                             ("train_pairs", train_pairs, n_pairs, "pair"),
                             ("ctl_pairs", ctl_pairs, n_pairs, "pair")):  # fmt: skip
        m = np.asarray(m)
        if m.dtype != np.bool_:
            raise ValueError(f"{name} is boolean flags, not {m.dtype}")
        if m.shape != (n,):
            raise ValueError(f"{name} has shape {m.shape}: one flag per {what} ({n})")
    both = np.asarray(train_pairs) & np.asarray(ctl_pairs)
    if both.any():
        raise ValueError(f"{int(both.sum())} pair(s) are both training and control pairs: a pair is one or the other")


def _check_iterations(n_iter) -> int:
    """A positive whole number of EM iterations (0 returned the starting
    widths and μ = 0 as fitted)."""
    if isinstance(n_iter, (bool, np.bool_)) or not isinstance(n_iter, (int, np.integer)) or int(n_iter) < 1:
        raise ValueError(f"n_iter is a whole number ≥ 1, not {n_iter!r}")
    return int(n_iter)


@dataclass(frozen=True)
class PilotFit:
    """What :func:`fit_pilot` gives: the parameters (by mode and the fold
    they score), the modes and folds skipped (no parameters: their pairs
    are unscored, E = 0 in the prototype), and the trace."""

    parameters: ParameterSet
    skipped: tuple[tuple[str, int, str], ...]
    trace: pa.Table


def fit_pilot(
    pairs: pa.Table,
    ions: pa.Table,
    *,
    train: np.ndarray,
    control: np.ndarray,
    reference_mode: str = "DDA/28",
    window_ppm: float = 20.0,
    min_train_pairs: int = 500,
    min_ctl_ions: int = 50000,
    prior_k: float = 100.0,
    n_iter: int = 60,
) -> PilotFit:
    """The prototype's per-mode, per-fold fit (module docstring) over the
    pilot's frozen rows; ``train`` and ``control`` mark pairs (the pilot:
    in-pool pairs with s ≥ 4, and control pairs). A skipped mode and fold
    is recorded (``skipped``, ``meta["skipped"]``) and replays as E = 0;
    when every one is skipped the fit is refused rather than returned (the
    prototype would score every pair 0, and a parameter set holds at least
    one mode's parameters)."""
    from constellation.core.stats.fit_trace import trace_key

    rows = pilot_rows(pairs, ions)
    # Flags, not numbers cast to flags: np.asarray(x, bool) made a NaN, a 2
    # or a −1 a True (the Claude review of PR B, L8).
    train, control = np.asarray(train), np.asarray(control)
    if train.dtype != np.bool_ or control.dtype != np.bool_:
        raise ValueError(f"train and control are boolean flags, not {train.dtype} and {control.dtype}")
    if train.shape != (pairs.num_rows,) or control.shape != (pairs.num_rows,):
        raise ValueError("train and control mark the pairs, one flag each")
    if (train & control).any():
        raise ValueError(f"{int((train & control).sum())} pair(s) are both training and control pairs")
    n_iter = _check_iterations(n_iter)
    mode, fold = rows.mode, rows.fold
    if not np.isin(fold, (0, 1)).all():
        bad = sorted({str(x) for x in np.asarray(fold)[~np.isin(fold, (0, 1))]})[:5]
        raise ValueError(f"a pilot fold is 0 or 1, not {bad}: a fit trained on the other fold has no other fold")
    mode_i, fold_i = mode[rows.g], fold[rows.g]
    modes = sorted({str(x) for x in mode}, key=lambda m: (m != reference_mode, m))
    trace = FitTrace("ladder-pilot")
    params: dict[tuple[str, int], LadderParameters] = {}
    base: dict[int, LadderParameters] = {}
    skipped = []
    for md in modes:
        for k in (0, 1):
            fitset = (mode == md) & (fold != k)
            sel_fit = (mode_i == md) & (fold_i != k)
            n_train = int((train & fitset).sum())
            if fitset.sum() == 0 or n_train < min_train_pairs:
                prm = base.get(k) if md != reference_mode else None
                if prm is None:
                    skipped.append((md, k, f"too few training pairs ({n_train}) and no reference parameters"))
                    continue
                prm = LadderParameters(**{**prm.__dict__, "note": f"too few training pairs ({n_train}); "
                                                                  f"{reference_mode} parameters"})  # fmt: skip
            else:
                prm = fit_pilot_mode(rows, sel_fit, train & fitset, control & fitset, window_ppm=window_ppm,
                                     borrow=base.get(k), min_ctl_ions=min_ctl_ions, prior_k=prior_k, n_iter=n_iter,
                                     trace=trace, group=f"{md}|{k}")  # fmt: skip
            if md == reference_mode:
                base[k] = prm
            params[(md, k)] = prm
    if not params:
        raise ValueError("no mode had enough training pairs, and there were no reference parameters")
    table = trace.table()
    ps = ParameterSet(params, meta={"fit": "pilot", "reference_mode": reference_mode, "trace": trace_key(table),
                                    "skipped": [list(x) for x in skipped],
                                    "fold_rule": "frozen (the pilot's pool index in its sorted pool list, mod 2)",
                                    "trained_on": "the other fold"})  # fmt: skip
    return PilotFit(parameters=ps, skipped=tuple(skipped), trace=table)
