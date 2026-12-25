"""The production ladder fit (ladder-evidence plan §3.8): offsets calibrated
on raw candidate groups, then the selected-channel model that production
scoring evaluates, streamed over the ion rows of a fitting sweep.

**Inputs.**
- ``ions``: :data:`LADDER_ION_TABLE` rows written by ``LadderIonReducer``
  (every candidate within ±R, one row per empty in-range cell, a chance
  count on every cell), as Parquet files or directories.
- ``pairs``: the caller's membership: ``acquisition_id``, ``query``, ``scan``
  and ``role``, ``train`` or ``null``.
- ``runs``: per acquisition, its ``group`` (the key folds are drawn from,
  e.g. a pool), its ``source`` (``Ledger.source``, which keys its offset at
  scoring) and its MS2 ``analyzer``.

**Folds.** fold = xxh64(``"<namespace>:<group>"``, seed 0) & 1. Parameters
stored under fold k score fold k and were trained on the other fold's runs.

**Stage 1, calibration.** Each training cell with n ≥ 1 candidates is a
group with likelihood, relative to all background,
(1 − λ_c) + (λ_c/n) Σ_j A_j / B_j, where A_j is the Gaussian of
x_j − μ_run with width σ_b(I_j) normalized on the candidate window ±R, times
f_R(r_j), and B_j = f_N(r_j)/(2R). ECM: λ_c (Beta(2, 2) prior), then each
run's μ_run (a bounded scalar solve of the exact truncated likelihood), then
each intensity bin's σ_b, then f_R (Dirichlet(2) prior). The objective,
prior included, cannot decrease. f_N is the null cells' candidates'. Groups
whose point another cell of the same pair also holds are left out. A run
with fewer than ``min_anchors`` effective anchors (Σ weights) gets μ_run = 0,
flagged; |μ_run| > R − W is an error.

**Stage 2, the selected-channel model.** With the offsets frozen, every cell
selects its nearest candidate after the offset and tests |e| ≤ W, as
production scoring does. Null cells give κ (Σ q = hits, per class with at
least ``min_kappa_cells`` cells, +0.5, else one κ) and f_N (their hits'
percentiles). Training cells give the EM: on a hit, r = π A_W f_R / (π A_W
f_R + (1 − π) q B_W f_N), on a miss r = 0; π by the prototype's hierarchy
(``fit_pilot._fit_pi`` arithmetic on per class × supply counts), σ_b by the
truncated MLE on ±W, f_R with a Dirichlet(2) prior. The objective is
recorded; the hierarchy's shrinkage is not an exact M-step, so a decrease is
a warning (an error under ``strict``).

**Held-out offsets.** Each run's μ_run for scoring is solved with the
calibration that scores its fold frozen (trained on the other fold), over
its own training cells, starting from its joint μ_run. These are the
offsets ``ParameterSet.run_offsets`` keeps, keyed by the runs table's
``source`` (``sweep.engine.run_identity``) and ``analyzer``; a weak run
keeps none, and is scored with μ_run = 0 (``mu_source`` "none").

**Objective.** The calibration's is exact ECM and must not fall (an error
under ``strict``, otherwise a warning). The selected model's π shrinkage is
not an exact M-step, so its dips are counted in each parameter's
``extra`` (``objective_dips``, ``objective_max_dip``), an error only
under ``strict``.

**Streaming.** A first pass projects the fit's columns of the training and
null rows into ``work_dir/working/part-NNNNN.parquet`` (one per input file,
in path order); every iteration streams those parts and sums its sufficient
statistics in float64, so memory is bounded by the largest part.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from constellation.core.stats.fit_trace import FitTrace, trace_key
from constellation.massspec.search.ladder.model import (
    INT_EDGES,
    N_CLASSES,
    N_G,
    N_G_PURITY,
    N_PCT,
    PCT_EDGES,
    LadderParameters,
    chance_rate,
    intensity_bins,
    percentile_bins,
)
from constellation.massspec.search.ladder.parameters import ParameterSet

__all__ = ["FitSettings", "LadderFit", "fold_of", "fit_ladder", "fit_offsets", "ladder_p0"]

_NI = INT_EDGES.size + 1
_SIG_BOUNDS = (0.25, 15.0)
_WIDTH = np.diff(PCT_EDGES)


def fold_of(group: str, namespace: str = "pool") -> int:
    """A group's fold: the low bit of xxh64(``namespace:group``, seed 0)."""
    import xxhash

    if not isinstance(group, str) or not group:
        raise ValueError(f"a fold needs a non-empty group key, got {group!r}")
    return int(xxhash.xxh64(f"{namespace}:{group}".encode(), seed=0).intdigest() & 1)


@dataclass(frozen=True)
class FitSettings:
    """The production fit's settings (module docstring)."""

    window_ppm: float = 20.0
    raw_ppm: float = 30.0
    supply: str = "scan"
    namespace: str = "pool"
    reference_mode: str | None = None
    min_train_pairs: int = 500
    min_null_cells: int = 50000
    min_kappa_cells: int = 2000
    min_anchors: float = 50.0
    prior_k: float = 100.0
    tolerance: float = 1e-6
    max_iter: int = 200
    strict: bool = False

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class LadderFit:
    """What :func:`fit_ladder` gives."""

    parameters: ParameterSet
    trace: pa.Table
    skipped: tuple[tuple[str, int, str], ...] = ()
    weak_runs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)


# ── the working set ────────────────────────────────────────────────────

_WORK_COLUMNS = (
    "fit",
    "run",
    "role",
    "cell",
    "cls",
    "gbin",
    "ib",
    "pb",
    "x",
    "h",
    "has",
    "shared",
)


def _sources(ions) -> list[Path]:
    paths = [ions] if isinstance(ions, (str, Path)) else list(ions)
    out = []
    for p in map(Path, paths):
        out += sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
    if not out:
        raise ValueError("no ion rows to fit")
    return out


def _membership(pairs: pa.Table) -> pa.Table:
    """The pairs as (acquisition_id, query, scan, role code: 0 train, 1
    null), one row per pair; a pair named twice with one role is one row,
    with two roles an error."""
    role = pairs.column("role")
    bad = set(pc.unique(role).to_pylist()) - {"train", "null"}
    if bad:
        raise ValueError(f"a pair's role is 'train' or 'null', not {sorted(map(str, bad))}")
    t = pa.table({
        "acquisition_id": pc.cast(pairs.column("acquisition_id"), pa.int64()),
        "query": pc.cast(pairs.column("query"), pa.int64()),
        "scan": pc.cast(pairs.column("scan"), pa.int64()),
        "_role": pc.cast(pc.equal(role, "null"), pa.int8()),
    })  # fmt: skip
    g = t.group_by(["acquisition_id", "query", "scan"]).aggregate([("_role", "min"), ("_role", "max")])
    conflict = pc.not_equal(g.column("_role_min"), g.column("_role_max"))
    if pc.any(conflict).as_py():
        k = g.filter(conflict).slice(0, 1).to_pylist()[0]
        raise ValueError(f"pair {(k['acquisition_id'], k['query'], k['scan'])} is both a training and a null pair")
    return pa.table({"acquisition_id": g.column("acquisition_id"), "query": g.column("query"),
                     "scan": g.column("scan"), "_role": g.column("_role_min")})  # fmt: skip


def _project(sources, member: pa.Table, run_index, fold, mode_index, work: Path, n_fit: int):
    """Write the fit's columns of the training and null rows, one part per
    source file, sorted by (run, query, scan, channel, point); and count the
    training pairs per fit. A pair's rows are in one file (the reducer
    writes a pair in one batch); a pair seen in two files is an error."""
    work.mkdir(parents=True, exist_ok=True)
    parts = []
    n_pairs = np.zeros(n_fit, np.int64)
    pair_keys = []
    cell_base = 0
    run_acq = np.array(sorted(run_index), np.int64)
    run_of = np.array([run_index[a] for a in run_acq], np.int32)
    mode_names = pa.array(sorted(mode_index, key=mode_index.get), pa.string())
    cols = ["acquisition_id", "query", "scan", "mode", "channel", "ion_class", "g_bin", "point_index",
            "error_raw", "intensity", "percentile", "chance_count"]  # fmt: skip
    for i, src in enumerate(sources):
        t = pq.read_table(src, columns=cols)
        if t.num_rows == 0:
            continue
        t = t.join(member, keys=["acquisition_id", "query", "scan"], join_type="inner")
        if t.num_rows == 0:
            continue
        acq = t.column("acquisition_id").to_numpy()
        at = np.searchsorted(run_acq, acq)
        known = (at < run_acq.size) & (run_acq[np.minimum(at, run_acq.size - 1)] == acq)
        if not known.all():
            raise ValueError(f"ion rows of acquisitions the runs table does not name: {sorted(set(acq[~known].tolist()))}")
        run = run_of[at]
        role = t.column("_role").to_numpy().astype(np.int8)
        q = t.column("query").to_numpy()
        sc = t.column("scan").to_numpy()
        mode = pc.index_in(t.column("mode"), value_set=mode_names).to_numpy(zero_copy_only=False)
        if np.isnan(np.asarray(mode, np.float64)).any():
            raise ValueError("ion rows of modes with no name or no fit")
        mode = np.asarray(mode, np.int64).astype(np.int32)
        ch = t.column("channel").to_numpy()
        has = ~t.column("point_index").is_null().to_numpy(zero_copy_only=False)
        pt = pc.fill_null(t.column("point_index"), -1).to_numpy().astype(np.int64)
        f = mode * 2 + fold[run]
        order = np.lexsort((pt, ch, sc, q, run))
        run, q, sc, ch, pt, has, role, f = (
            a[order] for a in (run, q, sc, ch, pt, has, role, f)
        )
        t = t.take(pa.array(order))
        new = np.ones(order.size, bool)
        new[1:] = (
            (run[1:] != run[:-1])
            | (q[1:] != q[:-1])
            | (sc[1:] != sc[:-1])
            | (ch[1:] != ch[:-1])
        )
        cell = cell_base + np.cumsum(new) - 1
        cell_base = int(cell[-1]) + 1
        pnew = np.ones(order.size, bool)
        pnew[1:] = (run[1:] != run[:-1]) | (q[1:] != q[:-1]) | (sc[1:] != sc[:-1])
        starts = np.flatnonzero(pnew)
        pair_keys.append(np.stack([run[starts].astype(np.int64), q[starts], sc[starts]], 1))
        tr = starts[role[starts] == 0]
        np.add.at(n_pairs, f[tr], 1)
        # A point two cells of one pair hold (in one scan): those cells are
        # left out of the calibration.
        shared = np.zeros(order.size, bool)
        at = np.flatnonzero(has)
        if at.size:
            key = np.lexsort((pt[at], sc[at], q[at], run[at]))
            a2 = at[key]
            same = (run[a2][1:] == run[a2][:-1]) & (q[a2][1:] == q[a2][:-1]) & (sc[a2][1:] == sc[a2][:-1]) & \
                (pt[a2][1:] == pt[a2][:-1])  # fmt: skip
            dup = np.zeros(a2.size, bool)
            dup[1:] |= same
            dup[:-1] |= same
            bad_cells = np.unique(cell[a2[dup]])
            shared = np.isin(cell, bad_cells)
        inten = t.column("intensity").to_numpy(zero_copy_only=False).astype(np.float64)
        pct = t.column("percentile").to_numpy(zero_copy_only=False).astype(np.float64)
        x = t.column("error_raw").to_numpy(zero_copy_only=False).astype(np.float64)
        h = t.column("chance_count").to_numpy(zero_copy_only=False)
        if t.column("chance_count").null_count:
            raise ValueError("a cell has no chance count: fit from a sweep with MS2 shadows on every cell "
                             "(cells='eligible')")  # fmt: skip
        out = pa.table({
            "fit": pa.array(f.astype(np.int32)),
            "run": pa.array(run),
            "role": pa.array(role),
            "cell": pa.array(cell.astype(np.int64)),
            "cls": pa.array(t.column("ion_class").to_numpy().astype(np.int16)),
            "gbin": pa.array(t.column("g_bin").to_numpy().astype(np.int8)),
            "ib": pa.array(np.where(has, intensity_bins(np.where(has, inten, 1.0)), 0).astype(np.int8)),
            "pb": pa.array(np.where(has, percentile_bins(np.where(has, pct, 0.0)), 0).astype(np.int8)),
            "x": pa.array(np.where(has, x, 0.0)),
            "h": pa.array(np.asarray(h, np.int16)),
            "has": pa.array(has),
            "shared": pa.array(shared),
        })  # fmt: skip
        path = work / f"part-{i:05d}.parquet"
        pq.write_table(out, path)
        parts.append(path)
    if not parts:
        raise ValueError("none of the ion rows belong to a training or null pair")
    keys = np.concatenate(pair_keys)
    o = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    k = keys[o]
    dup = np.flatnonzero(np.all(k[1:] == k[:-1], axis=1))
    if dup.size:
        raise ValueError(f"the rows of pair {tuple(k[dup[0]].tolist())} are in more than one file")
    return parts, n_pairs


def _read(path: Path) -> dict[str, np.ndarray]:
    t = pq.read_table(path)
    return {
        name: t.column(name).to_numpy(zero_copy_only=False) for name in _WORK_COLUMNS
    }


# ── densities ──────────────────────────────────────────────────────────


def _log_trunc_norm(d, sigma, lo, hi):
    """log of a Gaussian density of ``d`` with width ``sigma``, normalized
    on the interval of d [lo, hi]."""
    z = ndtr(hi / sigma) - ndtr(lo / sigma)
    return -0.5 * (d / sigma) ** 2 - np.log(np.sqrt(2 * np.pi) * sigma) - np.log(z)


def _dirichlet_density(weights: np.ndarray) -> np.ndarray:
    """A percentile density from bin weights with a Dirichlet(2) prior."""
    w = np.asarray(weights, np.float64) + 1.0
    return w / w.sum() / _WIDTH


def _qprob(rate, kappa):
    return np.clip(1 - np.exp(-kappa * rate), 1e-4, 0.98)


# ── stage 1: calibration ──────────────────────────────────────────────


@dataclass
class _Calibration:
    lam: np.ndarray  # [fits, classes]
    sigma: np.ndarray  # [fits, intensity bins]
    f_real: np.ndarray  # [fits, 10]
    f_null: np.ndarray  # [fits, 10]
    mu: np.ndarray  # [runs]


def _null_candidate_density(parts, n_fit) -> np.ndarray:
    counts = np.zeros((n_fit, N_PCT))
    for path in parts:
        w = _read(path)
        at = (w["role"] == 1) & w["has"]
        np.add.at(counts, (w["fit"][at], w["pb"][at]), 1.0)
    return np.stack([_dirichlet_density(c) for c in counts])


def _calibration_pass(parts, cal: _Calibration, R: float):
    """One pass: the objective and the sufficient statistics of every
    M-step at the current parameters."""
    n_fit, n_run = cal.lam.shape[0], cal.mu.size
    s = {
        "objective": 0.0,
        "w_cls": np.zeros((n_fit, N_CLASSES)),
        "n_cls": np.zeros((n_fit, N_CLASSES)),
        # per (fit, bin, run): Σw, Σw·x, Σw·x²
        "w0": np.zeros((n_fit, _NI, n_run)),
        "w1": np.zeros((n_fit, _NI, n_run)),
        "w2": np.zeros((n_fit, _NI, n_run)),
        "w_pct": np.zeros((n_fit, N_PCT)),
        "w_run": np.zeros(n_run),
    }
    for path in parts:
        w = _read(path)
        cell = w["cell"]
        use = (w["role"] == 0) & w["has"] & ~w["shared"]
        if not use.any():
            continue
        f, run, cls, ib, pb, x = (
            w[k][use] for k in ("fit", "run", "cls", "ib", "pb", "x")
        )
        cid = cell[use]
        first = np.ones(cid.size, bool)
        first[1:] = cid[1:] != cid[:-1]
        grp = np.cumsum(first) - 1
        n_grp = int(grp[-1]) + 1
        n = np.bincount(grp, minlength=n_grp).astype(np.float64)
        sig = cal.sigma[f, ib]
        mu = cal.mu[run]
        log_a = _log_trunc_norm(x - mu, sig, -R - mu, R - mu) + np.log(
            cal.f_real[f, pb]
        )
        log_b = np.log(cal.f_null[f, pb] / (2 * R))
        ratio = np.exp(log_a - log_b)
        g_f, g_c = f[first], cls[first]
        lam = cal.lam[g_f, g_c]
        sum_ratio = np.bincount(grp, ratio, n_grp)
        like = (1 - lam) + lam / n * sum_ratio
        s["objective"] += float(np.sum(np.log(like)))
        wj = (lam / n / like)[grp] * ratio
        post = np.bincount(grp, wj, n_grp)  # P(real) per group
        np.add.at(s["w_cls"], (g_f, g_c), post)
        np.add.at(s["n_cls"], (g_f, g_c), 1.0)
        np.add.at(s["w0"], (f, ib, run), wj)
        np.add.at(s["w1"], (f, ib, run), wj * x)
        np.add.at(s["w2"], (f, ib, run), wj * x * x)
        np.add.at(s["w_pct"], (f, pb), wj)
        np.add.at(s["w_run"], run, wj)
    return s


def _calibration_prior(cal: _Calibration) -> float:
    with np.errstate(divide="ignore"):
        lp = np.sum(np.log(cal.lam) + np.log1p(-cal.lam))
        lp += np.sum(np.log(cal.f_real * _WIDTH))  # Dirichlet(2) on the bin masses
    return float(lp)


def _sigma_objective(sig, w0, w1, w2, mu, R):
    """Σ_run Σ w log N_trunc(x − μ_run; σ) on [−R − μ, R − μ], from the
    per-run sufficient statistics of one bin."""
    ss = w2 - 2 * mu * w1 + mu * mu * w0
    z = ndtr((R - mu) / sig) - ndtr((-R - mu) / sig)
    return float(
        np.sum(-0.5 * ss / sig**2 - w0 * (np.log(np.sqrt(2 * np.pi) * sig) + np.log(z)))
    )


def _mu_objective(mu, w0, w1, w2, sig, R):
    """Σ_bins Σ w log N_trunc(x − μ; σ_bin) for one run (μ scalar)."""
    ss = w2 - 2 * mu * w1 + mu * mu * w0
    z = ndtr((R - mu) / sig) - ndtr((-R - mu) / sig)
    return float(np.sum(-0.5 * ss / sig**2 - w0 * np.log(z)))


def _offset_start(parts, n_run: int, s: FitSettings) -> np.ndarray:
    """Each run's starting μ_run: the mode of its training candidates' raw
    errors within ±(R − W), on a 0.25 ppm grid smoothed by a 2 ppm Gaussian
    (0 for a run with none). The EM's answer is the likelihood's; this only
    puts it within reach of a narrow σ, which μ = 0 need not be."""
    R, W = float(s.raw_ppm), float(s.window_ppm)
    edges = np.arange(-(R - W), (R - W) + 1e-9, 0.25)
    centres = (edges[:-1] + edges[1:]) / 2
    counts = np.zeros((n_run, centres.size))
    for path in parts:
        w = _read(path)
        use = (w["role"] == 0) & w["has"] & ~w["shared"]
        x, run = w["x"][use], w["run"][use]
        inside = np.abs(x) < (R - W)
        b = np.clip(np.searchsorted(edges, x[inside], side="right") - 1, 0, centres.size - 1)
        np.add.at(counts, (run[inside], b), 1.0)
    k = np.arange(-24, 25) * 0.25
    kernel = np.exp(-0.5 * (k / 2.0) ** 2)
    out = np.zeros(n_run)
    for r in range(n_run):
        if counts[r].sum() > 0:
            sm = np.convolve(counts[r], kernel, mode="same")
            out[r] = float(centres[int(np.argmax(sm))])
    return out


def _calibrate(
    parts, n_fit, n_run, s: FitSettings, trace: FitTrace
) -> tuple[_Calibration, np.ndarray]:
    R, W = float(s.raw_ppm), float(s.window_ppm)
    cal = _Calibration(lam=np.full((n_fit, N_CLASSES), 0.5), sigma=np.full((n_fit, _NI), 3.0),
                       f_real=np.full((n_fit, N_PCT), 1.0), f_null=_null_candidate_density(parts, n_fit),
                       mu=_offset_start(parts, n_run, s))  # fmt: skip
    last = -np.inf
    weak = np.zeros(n_run, bool)
    converged = False
    it = 0
    for it in range(s.max_iter):
        st = _calibration_pass(parts, cal, R)
        objective = st["objective"] + _calibration_prior(cal)
        if objective < last - 1e-7 * max(1.0, abs(last)):
            msg = f"the calibration's objective fell at iteration {it} ({last} → {objective})"
            if s.strict:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        old = np.concatenate(
            [cal.lam.ravel(), cal.sigma.ravel(), cal.f_real.ravel(), cal.mu]
        )
        # λ_c: Beta(2, 2).
        cal.lam = (st["w_cls"] + 1.0) / (st["n_cls"] + 2.0)
        # μ_run: the exact truncated likelihood, bins pooled over the run's fits.
        w0r, w1r, w2r = st["w0"], st["w1"], st["w2"]
        for r in range(n_run):
            if st["w_run"][r] < s.min_anchors:
                weak[r] = True
                cal.mu[r] = 0.0
                continue
            weak[r] = False
            a0, a1, a2 = w0r[:, :, r], w1r[:, :, r], w2r[:, :, r]
            sig = cal.sigma
            res = minimize_scalar(lambda m, a0=a0, a1=a1, a2=a2, sig=sig: -_mu_objective(m, a0, a1, a2, sig, R),
                                  bounds=(-(R - W), R - W), method="bounded", options={"xatol": 1e-9})  # fmt: skip
            cal.mu[r] = float(res.x)
        # σ_b per fit and bin, given the offsets.
        for fi in range(n_fit):
            for b in range(_NI):
                a0, a1, a2 = w0r[fi, b], w1r[fi, b], w2r[fi, b]
                if a0.sum() < 1e-9:
                    continue
                res = minimize_scalar(lambda sg, a0=a0, a1=a1, a2=a2: -_sigma_objective(sg, a0, a1, a2, cal.mu, R),
                                      bounds=_SIG_BOUNDS, method="bounded", options={"xatol": 1e-9})  # fmt: skip
                cal.sigma[fi, b] = float(res.x)
        cal.f_real = np.stack([_dirichlet_density(c) for c in st["w_pct"]])
        new = np.concatenate(
            [cal.lam.ravel(), cal.sigma.ravel(), cal.f_real.ravel(), cal.mu]
        )
        scale = np.concatenate([np.full(old.size - n_run, 1e-9), np.full(n_run, 1e-3)])
        change = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), scale)))
        trace.record("calibration", "all", it, objective=objective, max_rel_change=change, mu_run=cal.mu,
                     sigma=cal.sigma.ravel())  # fmt: skip
        last = objective
        if change <= s.tolerance:
            converged = True
            break
    trace.end("calibration", "all", it, converged=converged,
              stop_reason="tolerance" if converged else f"max_iter ({s.max_iter})")  # fmt: skip
    if np.any(np.abs(cal.mu) >= (R - W) - 1e-6):
        raise ValueError(
            f"a run's offset reached R − W ({R - W} ppm): sweep again with a wider raw tolerance"
        )
    return cal, weak


# ── stage 2: the selected-channel model ───────────────────────────────


def _selected(w, mu_run: np.ndarray):
    """Per cell: its selected candidate's residual, hit, bins, and the
    cell's class, supply bin, chance count, role and fit."""
    cell = w["cell"]
    first = np.ones(cell.size, bool)
    first[1:] = cell[1:] != cell[:-1]
    grp = np.cumsum(first) - 1
    n_grp = int(grp[-1]) + 1 if cell.size else 0
    e = np.where(w["has"], w["x"] - mu_run[w["run"]], np.inf)
    key = np.abs(e)
    # nearest after the offset; ties to the lower x (the lower m/z), then
    # the row order (the lower point index).
    order = np.lexsort((np.arange(cell.size), w["x"], key, grp))
    pick = order[np.r_[True, grp[order][1:] != grp[order][:-1]]] if cell.size else order
    return {
        k: w[k][pick] for k in ("fit", "run", "role", "cls", "gbin", "ib", "pb", "h")
    } | {"e": e[pick]}, n_grp


def _kappa_solve(counts_h: np.ndarray, hits: float, rate: np.ndarray) -> float:
    lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (
            (mid, hi)
            if float(np.sum(counts_h * _qprob(rate, np.exp(mid)))) < hits
            else (lo, mid)
        )
    return math.exp((lo + hi) / 2)


def _sigma_w_objective(sig, s0, s2, W):
    return float(
        -0.5 * s2 / sig**2
        - s0 * (np.log(np.sqrt(2 * np.pi) * sig) + np.log(2 * ndtr(W / sig) - 1))
    )


def _selected_model(parts, cal, n_fit, n_g, s: FitSettings, trace: FitTrace, fit_names):
    W = float(s.window_ppm)
    rate = chance_rate(np.arange(41), W)
    # Null cells: κ and f_N.
    h_counts = np.zeros((n_fit, N_CLASSES, 41))
    hits = np.zeros((n_fit, N_CLASSES))
    null_pct = np.zeros((n_fit, N_PCT))
    n_null = np.zeros(n_fit)
    for path in parts:
        sel, _ = _selected(_read(path), cal.mu)
        at = sel["role"] == 1
        hit = at & (np.abs(sel["e"]) <= W)
        np.add.at(
            h_counts,
            (sel["fit"][at], sel["cls"][at], np.clip(sel["h"][at], 0, 40)),
            1.0,
        )
        np.add.at(hits, (sel["fit"][hit], sel["cls"][hit]), 1.0)
        np.add.at(null_pct, (sel["fit"][hit], sel["pb"][hit]), 1.0)
        np.add.at(n_null, sel["fit"][at], 1.0)
    kappa = np.zeros((n_fit, N_CLASSES))
    for fi in range(n_fit):
        g = _kappa_solve(h_counts[fi].sum(0), hits[fi].sum(), rate)
        kappa[fi] = g
        for c in range(N_CLASSES):
            if h_counts[fi, c].sum() >= s.min_kappa_cells:
                kappa[fi, c] = _kappa_solve(h_counts[fi, c], hits[fi, c] + 0.5, rate)
        trace.record(
            "chance",
            fit_names[fi],
            0,
            kappa=kappa[fi],
            n_null=n_null[fi],
            hits=hits[fi].sum(),
        )
    f_null = np.stack([_dirichlet_density(c) for c in null_pct])

    # Training cells: the EM.
    a = np.zeros((n_fit, N_CLASSES))
    beta = np.zeros((n_fit, n_g))
    sigma = cal.sigma.copy()
    f_real = cal.f_real.copy()
    last = np.full(n_fit, -np.inf)
    drops = np.zeros(n_fit, np.int64)
    max_drop = np.zeros(n_fit)
    converged = np.zeros(n_fit, bool)
    it = 0
    for it in range(s.max_iter):
        r_cls_g = np.zeros((n_fit, N_CLASSES, n_g))
        n_cls_g = np.zeros((n_fit, N_CLASSES, n_g))
        s0 = np.zeros((n_fit, _NI))
        s2 = np.zeros((n_fit, _NI))
        r_pct = np.zeros((n_fit, N_PCT))
        objective = np.zeros(n_fit)
        for path in parts:
            sel, _ = _selected(_read(path), cal.mu)
            at = sel["role"] == 0
            f, c, gb, ib, pb, h, e = (
                sel[k][at] for k in ("fit", "cls", "gbin", "ib", "pb", "h", "e")
            )
            pi = np.clip(1 / (1 + np.exp(-(a[f, c] + beta[f, gb]))), 1e-3, 0.98)
            q = _qprob(rate[np.clip(h, 0, 40)], kappa[f, c])
            hit = np.abs(e) <= W
            sg = sigma[f, ib]
            ez = np.where(hit, e, 0.0)
            log_aw = (
                -0.5 * (ez / sg) ** 2
                - np.log(np.sqrt(2 * np.pi) * sg)
                - np.log(2 * ndtr(W / sg) - 1)
            )
            num = pi * np.exp(log_aw) * f_real[f, pb]
            bg = (1 - pi) * q / (2 * W) * f_null[f, pb]
            like = np.where(hit, num + bg, (1 - pi) * (1 - q))
            r = np.where(hit, num / (num + bg), 0.0)
            np.add.at(objective, f, np.log(like))
            np.add.at(r_cls_g, (f, c, gb), r)
            np.add.at(n_cls_g, (f, c, gb), 1.0)
            np.add.at(s0, (f, ib), r)
            np.add.at(s2, (f, ib), r * ez * ez)
            np.add.at(r_pct, (f, pb), r)
        old = np.concatenate([a.ravel(), beta.ravel(), sigma.ravel(), f_real.ravel()])
        for fi in range(n_fit):
            if objective[fi] < last[fi] - 1e-7 * max(1.0, abs(last[fi])):
                # π's shrinkage is not an exact M-step: a dip is recorded
                # (the parameters' provenance), an error only when strict.
                if s.strict:
                    raise RuntimeError(
                        f"{fit_names[fi]}: the selected model's objective fell at iteration {it}"
                    )
                drops[fi] += 1
                max_drop[fi] = max(
                    max_drop[fi], (last[fi] - objective[fi]) / max(1.0, abs(last[fi]))
                )
            a[fi], beta[fi] = _pi_from_counts(r_cls_g[fi], n_cls_g[fi], n_g, s.prior_k)
            for b in range(_NI):
                if s0[fi, b] < 1e-9:
                    continue
                res = minimize_scalar(lambda sg, b=b, fi=fi: -_sigma_w_objective(sg, s0[fi, b], s2[fi, b], W),
                                      bounds=_SIG_BOUNDS, method="bounded", options={"xatol": 1e-9})  # fmt: skip
                sigma[fi, b] = float(res.x)
            f_real[fi] = _dirichlet_density(r_pct[fi])
        new = np.concatenate([a.ravel(), beta.ravel(), sigma.ravel(), f_real.ravel()])
        change = np.abs(new - old) / np.maximum(np.abs(old), 1e-9)
        per_fit = change.reshape(-1)  # one change for all fits (they iterate together)
        for fi in range(n_fit):
            trace.record("selected", fit_names[fi], it, objective=float(objective[fi]),
                         max_rel_change=float(per_fit.max()), beta=beta[fi], sigma=sigma[fi], f_real=f_real[fi])  # fmt: skip
        last = objective
        if per_fit.max() <= s.tolerance:
            converged[:] = True
            break
    for fi in range(n_fit):
        trace.end("selected", fit_names[fi], it, converged=bool(converged[fi]),
                  stop_reason="tolerance" if converged[fi] else f"max_iter ({s.max_iter})")  # fmt: skip
    return {"a": a, "beta": beta, "kappa": kappa, "f_real": f_real, "f_null": f_null, "sigma": sigma,
            "n_train": n_cls_g.sum((1, 2)), "n_null": n_null, "drops": drops, "max_drop": max_drop}  # fmt: skip


def _pi_from_counts(
    r_cg: np.ndarray, n_cg: np.ndarray, n_g: int, k: float
) -> tuple[np.ndarray, np.ndarray]:
    """The prototype's hierarchical π on per (class, supply bin) counts:
    channels expanded as (class, bin) pairs weighted by their counts."""
    cls_t, gb_t = np.nonzero(n_cg)
    weight = n_cg[cls_t, gb_t]
    cls_m, gb_m = np.nonzero(r_cg)
    r = r_cg[cls_m, gb_m]
    # _fit_pi sums a sigmoid per channel: a weighted channel stands for its
    # count of channels (np.bincount with weights), so pass them repeated by
    # weight through an equivalent weighted form.
    return _fit_pi_weighted(r, cls_m, gb_m, cls_t, gb_t, weight, n_g, k)


def _fit_pi_weighted(r_ion, cls_m, gb_m, cls_t, gb_t, w_t, n_g, k):
    """``fit_pilot._fit_pi`` with each training channel weighted (a (class,
    bin) cell standing for its count of channels)."""

    def sig(x):
        return 1 / (1 + np.exp(-x))

    def p2(c):
        return ((c % 120) // 30) * 6 + (c % 6)

    def p1(c):
        return c % 120

    def fit_a(r_c, ch_c, ch_g, b, nC, prior_a=None, kk=0.0):
        lo, hi = np.full(nC, -12.0), np.full(nC, 12.0)
        tgt = r_c + (kk * sig(prior_a) if prior_a is not None else 0.0)
        for _ in range(50):
            mid = (lo + hi) / 2
            got = np.bincount(ch_c, w_t * sig(mid[ch_c] + b[ch_g]), nC) + (
                kk * sig(mid) if prior_a is not None else 0.0
            )
            up = got < tgt
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return (lo + hi) / 2

    b = np.zeros(n_g)
    a2 = np.zeros(24)
    for _ in range(4):
        a2 = fit_a(np.bincount(p2(cls_m), r_ion, 24) + 0.5, p2(cls_t), gb_t, b, 24)
        lo, hi = np.full(n_g, -12.0), np.full(n_g, 12.0)
        tgt = np.bincount(gb_m, r_ion, n_g) + 0.5
        for _ in range(50):
            mid = (lo + hi) / 2
            got = np.bincount(gb_t, w_t * sig(a2[p2(cls_t)] + mid[gb_t]), n_g)
            up = got < tgt
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        b = (lo + hi) / 2
    a1 = fit_a(
        np.bincount(p1(cls_m), r_ion, 120),
        p1(cls_t),
        gb_t,
        b,
        120,
        a2[p2(np.arange(120))],
        k,
    )
    a0 = fit_a(
        np.bincount(cls_m, r_ion, N_CLASSES),
        cls_t,
        gb_t,
        b,
        N_CLASSES,
        a1[p1(np.arange(N_CLASSES))],
        k,
    )
    return a0, b


# ── held-out offsets ──────────────────────────────────────────────────


def _held_out_offsets(
    parts, cal: _Calibration, n_run: int, s: FitSettings, trace: FitTrace
) -> tuple[np.ndarray, np.ndarray]:
    """Each run's μ_run for scoring: the calibration that scores its fold
    (trained on the other fold's runs: fit index ``fit ^ 1``) held fixed,
    μ_run alone by EM over the run's own training cells, from the joint
    calibration's μ_run (the same run's offset on the same cells: a start
    within the other fold's σ of the answer, which μ = 0 need not be)."""
    R, W = float(s.raw_ppm), float(s.window_ppm)
    n_fit = cal.sigma.shape[0]
    mu = cal.mu.copy()
    weak = np.zeros(n_run, bool)
    it = 0
    for it in range(s.max_iter):
        acc = np.zeros((3, n_run, n_fit, _NI))
        for path in parts:
            w = _read(path)
            use = (w["role"] == 0) & w["has"] & ~w["shared"]
            if not use.any():
                continue
            f = w["fit"][use] ^ 1
            run, cls, ib, pb, x = (w[k][use] for k in ("run", "cls", "ib", "pb", "x"))
            cid = w["cell"][use]
            first = np.ones(cid.size, bool)
            first[1:] = cid[1:] != cid[:-1]
            grp = np.cumsum(first) - 1
            n_grp = int(grp[-1]) + 1
            n = np.bincount(grp, minlength=n_grp).astype(np.float64)
            m = mu[run]
            log_a = _log_trunc_norm(x - m, cal.sigma[f, ib], -R - m, R - m) + np.log(
                cal.f_real[f, pb]
            )
            ratio = np.exp(log_a - np.log(cal.f_null[f, pb] / (2 * R)))
            lam = cal.lam[f[first], cls[first]]
            like = (1 - lam) + lam / n * np.bincount(grp, ratio, n_grp)
            wj = (lam / n / like)[grp] * ratio
            for k, v in enumerate((wj, wj * x, wj * x * x)):
                np.add.at(acc[k], (run, f, ib), v)
        new = np.zeros(n_run)
        for r in range(n_run):
            if acc[0, r].sum() < s.min_anchors:
                weak[r] = True
                continue
            weak[r] = False
            res = minimize_scalar(lambda m, r=r: -_mu_objective(m, acc[0, r], acc[1, r], acc[2, r], cal.sigma, R),
                                  bounds=(-(R - W), R - W), method="bounded", options={"xatol": 1e-9})  # fmt: skip
            new[r] = float(res.x)
        change = float(np.max(np.abs(new - mu))) if n_run else 0.0
        mu = new
        trace.record("held-out offsets", "all", it, max_rel_change=change, mu_run=mu)
        if change <= 1e-6:
            break
    trace.end("held-out offsets", "all", it, converged=change <= 1e-6,
              stop_reason="tolerance" if change <= 1e-6 else f"max_iter ({s.max_iter})")  # fmt: skip
    if np.any(np.abs(mu) >= (R - W) - 1e-6):
        raise ValueError(
            f"a run's offset reached R − W ({R - W} ppm): sweep again with a wider raw tolerance"
        )
    return mu, weak


# ── the driver ─────────────────────────────────────────────────────────


def _runs(runs: pa.Table, s: FitSettings):
    need = {"acquisition_id", "group", "source", "analyzer"}
    missing = need - set(runs.column_names)
    if missing:
        raise ValueError(
            f"the runs table needs {sorted(need)}; missing {sorted(missing)}"
        )
    acq = [int(a) for a in runs.column("acquisition_id").to_pylist()]
    if len(set(acq)) != len(acq):
        raise ValueError("the runs table names an acquisition twice")
    groups = runs.column("group").to_pylist()
    fold = np.array([fold_of(g, s.namespace) for g in groups], np.int64)
    sources = [str(x) for x in runs.column("source").to_pylist()]
    analyzers = [str(x) for x in runs.column("analyzer").to_pylist()]
    return acq, groups, fold, sources, analyzers


def fit_ladder(ions, pairs: pa.Table, runs: pa.Table, *, settings: FitSettings | None = None,
               work_dir: Path | str) -> LadderFit:  # fmt: skip
    """The production fit (module docstring). ``work_dir`` holds the
    projected working parts; the caller removes it."""
    s = settings or FitSettings()
    if s.supply not in ("scan", "purity"):
        raise ValueError(f"supply must be 'scan' or 'purity', got {s.supply!r}")
    if not s.raw_ppm > s.window_ppm:
        raise ValueError(
            "the raw tolerance R must exceed the window W (offsets live in ±(R − W))"
        )
    n_g = N_G_PURITY if s.supply == "purity" else N_G
    sources = _sources(ions)
    member = _membership(pairs)
    acq, groups, run_fold, run_source, run_analyzer = _runs(runs, s)
    run_index = {a: i for i, a in enumerate(acq)}
    if len(set(run_fold.tolist())) < 2:
        raise ValueError(
            "every run is in one fold: cross-fitting needs runs of both folds (more groups)"
        )

    names: set = set()
    for src in sources:
        names |= set(
            pq.read_table(src, columns=["mode"]).column("mode").unique().to_pylist()
        )
    if None in names:
        raise ValueError(
            "ion rows of scans with no fragmentation mode: the fit is keyed by mode"
        )
    modes = sorted(names)
    if s.reference_mode is not None and s.reference_mode not in modes:
        raise ValueError(
            f"the reference mode {s.reference_mode!r} is not among the rows' modes {modes}"
        )
    mode_index = {m: i for i, m in enumerate(modes)}
    n_fit = 2 * len(modes)
    parts, n_pairs = _project(
        sources,
        member,
        run_index,
        run_fold,
        mode_index,
        Path(work_dir) / "working",
        n_fit,
    )
    # fit index = mode * 2 + the fold its training runs are in; its
    # parameters score the other fold.
    fit_names = [f"{modes[i // 2]}|trained on fold {i % 2}" for i in range(n_fit)]
    trace = FitTrace("ladder-production")

    cal, _ = _calibrate(parts, n_fit, len(acq), s, trace)
    sel = _selected_model(parts, cal, n_fit, n_g, s, trace, fit_names)
    mu_held, weak = _held_out_offsets(parts, cal, len(acq), s, trace)

    # Fallbacks: a fit with too few training pairs takes the reference
    # mode's (same fold); one with too few null cells borrows κ and f_N.
    ref = s.reference_mode
    params: dict[tuple[str, int], LadderParameters] = {}
    skipped: list[tuple[str, int, str]] = []
    fallbacks: dict[str, str] = {}
    notes: list[str] = []
    for i, m in enumerate(modes):
        for trained in (0, 1):
            fi = 2 * i + trained
            scores = 1 - trained
            if n_pairs[fi] < s.min_train_pairs:
                if (
                    ref is not None
                    and m != ref
                    and n_pairs[2 * mode_index[ref] + trained] >= s.min_train_pairs
                ):
                    fallbacks[m] = ref
                    notes.append(
                        f"{m} fold {scores}: {n_pairs[fi]} training pairs; takes {ref}'s parameters"
                    )
                else:
                    skipped.append(
                        (
                            m,
                            scores,
                            f"{int(n_pairs[fi])} training pairs (< {s.min_train_pairs})",
                        )
                    )
                continue
            kappa, f_null, note = sel["kappa"][fi], sel["f_null"][fi], ""
            if sel["n_null"][fi] < s.min_null_cells:
                rfi = 2 * mode_index[ref] + trained if ref is not None else None
                if (
                    rfi is not None
                    and rfi != fi
                    and sel["n_null"][rfi] >= s.min_null_cells
                ):
                    kappa, f_null = sel["kappa"][rfi], sel["f_null"][rfi]
                    note = f"κ and f_N from {ref} ({int(sel['n_null'][fi])} null cells)"
                else:
                    note = f"{int(sel['n_null'][fi])} null cells (< {s.min_null_cells}); κ and f_N its own"
            params[(m, scores)] = LadderParameters(
                a=sel["a"][fi], beta=sel["beta"][fi], kappa=kappa, f_real=sel["f_real"][fi], f_null=f_null, mu=0.0,
                sigma=sel["sigma"][fi], window_ppm=s.window_ppm, g=s.supply, objective="production", lam=cal.lam[fi],
                note=note,
                extra={"trained_on_fold": trained, "n_train_pairs": int(n_pairs[fi]),
                       "n_train_cells": float(sel["n_train"][fi]), "n_null_cells": float(sel["n_null"][fi]),
                       "objective_dips": int(sel["drops"][fi]), "objective_max_dip": float(sel["max_drop"][fi]),
                       "calibration": {"sigma": cal.sigma[fi].tolist(), "f_real": cal.f_real[fi].tolist(),
                                       "f_null": cal.f_null[fi].tolist(), "raw_ppm": s.raw_ppm}},
            )  # fmt: skip
    # A fallback must be to a mode with parameters for every fold it serves.
    for m, to in list(fallbacks.items()):
        if not any(k[0] == to for k in params):
            del fallbacks[m]
    if not params:
        raise ValueError("no mode and fold had enough training pairs to fit")

    run_offsets: dict[str, dict[str, float]] = {}
    for r in range(len(acq)):
        if not weak[r]:
            run_offsets.setdefault(run_source[r], {})[run_analyzer[r]] = float(
                mu_held[r]
            )
    table = trace.table()
    digest = hashlib.blake2b(digest_size=16)
    order = pc.sort_indices(
        pairs, [(k, "ascending") for k in ("acquisition_id", "query", "scan")]
    )
    for name in ("acquisition_id", "query", "scan", "role"):
        digest.update(
            json.dumps(pairs.column(name).take(order).to_pylist(), default=str).encode()
        )
    meta = {
        "fit": "production",
        "settings": s.as_dict(),
        "trace": trace_key(table),
        "membership": digest.hexdigest(),
        "fold_rule": f"xxh64('{s.namespace}:<group>', seed 0) & 1; parameters of fold k trained on the other",
        "folds": {str(a): int(f) for a, f in zip(acq, run_fold, strict=True)},
        "groups": {str(a): str(g) for a, g in zip(acq, groups, strict=True)},
        "weak_runs": [run_source[r] for r in range(len(acq)) if weak[r]],
        "notes": notes,
    }
    ps = ParameterSet(params, fallbacks=fallbacks, run_offsets=run_offsets, meta=meta)
    return LadderFit(parameters=ps, trace=table, skipped=tuple(skipped), weak_runs=tuple(meta["weak_runs"]),
                     warnings=tuple(notes))  # fmt: skip


def fit_offsets(ions, pairs: pa.Table, runs: pa.Table, parameters: ParameterSet, *,
                settings: FitSettings | None = None, work_dir: Path | str) -> tuple[ParameterSet, tuple[str, ...]]:  # fmt: skip
    """The offsets of runs a fit did not see (§3.8, ``fit_offsets``): each
    run's μ_run by the held-out E-step of :func:`fit_ladder`, with the
    calibration of the parameters that score its fold (``extra
    ["calibration"]`` and ``lam``) frozen, over the run's own training cells
    (``pairs`` with role ``train``; null pairs are ignored). Returns the
    parameter set with those offsets added (a run already there is
    replaced) and the runs too weak to have one."""
    import dataclasses

    s = settings or FitSettings()
    if parameters.objective != "production":
        raise ValueError("offsets are fitted for production parameters (parity's offset is a function of RT)")
    sources = _sources(ions)
    member = _membership(pairs)
    acq, _, run_fold, run_source, run_analyzer = _runs(runs, s)
    run_index = {a: i for i, a in enumerate(acq)}
    names: set = set()
    for src in sources:
        names |= set(pq.read_table(src, columns=["mode"]).column("mode").unique().to_pylist())
    if None in names:
        raise ValueError("ion rows of scans with no fragmentation mode: the fit is keyed by mode")
    modes = sorted(names)
    mode_index = {m: i for i, m in enumerate(modes)}
    n_fit = 2 * len(modes)
    # Index mode*2 + t holds the calibration trained on fold t, i.e. the
    # parameters that score fold 1 − t; a run of fold k reads index
    # mode*2 + (1 − k) (``fit ^ 1``), the parameters that score fold k.
    lam = np.zeros((n_fit, N_CLASSES))
    sigma = np.zeros((n_fit, _NI))
    f_real = np.zeros((n_fit, N_PCT))
    f_null = np.zeros((n_fit, N_PCT))
    raw = set()
    for i, m in enumerate(modes):
        for t in (0, 1):
            _, p = parameters.resolve(m, 1 - t)
            c = p.extra.get("calibration")
            if c is None or p.lam is None:
                raise ValueError(f"the parameters for {m!r} carry no calibration: fit them with fit_ladder")
            lam[2 * i + t], sigma[2 * i + t] = p.lam, c["sigma"]
            f_real[2 * i + t], f_null[2 * i + t] = c["f_real"], c["f_null"]
            raw.add(float(c["raw_ppm"]))
    if raw != {float(s.raw_ppm)}:
        raise ValueError(f"the parameters were calibrated on ±{sorted(raw)} ppm, not ±{s.raw_ppm}: give the same R")
    if parameters.window_ppm != s.window_ppm:
        raise ValueError(f"the parameters' window is {parameters.window_ppm} ppm, not {s.window_ppm}")
    parts, _ = _project(sources, member, run_index, run_fold, mode_index, Path(work_dir) / "working", n_fit)
    # The held-out E-step reads index ``fit ^ 1``; _project wrote
    # mode*2 + fold, so the index it reads is mode*2 + (1 − fold): trained
    # on the other fold, scoring this one.
    cal = _Calibration(lam=lam, sigma=sigma, f_real=f_real, f_null=f_null, mu=_offset_start(parts, len(acq), s))
    trace = FitTrace("ladder-offsets")
    mu, weak = _held_out_offsets(parts, cal, len(acq), s, trace)
    offsets = {k: dict(v) for k, v in parameters.run_offsets.items()}
    for r in range(len(acq)):
        offsets.get(run_source[r], {}).pop(run_analyzer[r], None)
        if not weak[r]:
            offsets.setdefault(run_source[r], {})[run_analyzer[r]] = float(mu[r])
    offsets = {k: v for k, v in offsets.items() if v}
    meta = {**parameters.meta, "offsets_added": sorted({run_source[r] for r in range(len(acq)) if not weak[r]})}
    out = dataclasses.replace(parameters, run_offsets=offsets, meta=meta)
    return out, tuple(run_source[r] for r in range(len(acq)) if weak[r])


def ladder_p0(evidence: pa.Table, null: np.ndarray | pa.Array | None = None, *, min_channels: int = 1000,
              pooled: float | None = None) -> tuple[float, str]:  # fmt: skip
    """The ladder score's chance rate p0 (§3.8): Σ n_tight / Σ n_in_range
    over the ``null`` rows of ``evidence`` (a mask) when they hold at least
    ``min_channels`` channels; else over the off-target rows
    (``header_match == 0``); else ``pooled``; else an error. Returns p0 and
    which it was (``null`` / ``off-target`` / ``pooled``)."""
    n_tight = evidence.column("n_tight").to_numpy().astype(np.float64)
    n_in = evidence.column("n_in_range").to_numpy().astype(np.float64)
    if null is not None:
        m = np.asarray(null.to_numpy(zero_copy_only=False) if isinstance(null, (pa.Array, pa.ChunkedArray)) else null,
                       bool)  # fmt: skip
        if m.shape != n_in.shape:
            raise ValueError("the null mask must have one value per evidence row")
        if n_in[m].sum() >= min_channels:
            return float(n_tight[m].sum() / n_in[m].sum()), "null"
    off = pc.fill_null(pc.equal(evidence.column("header_match"), 0), False).to_numpy(zero_copy_only=False)
    if n_in[off].sum() >= min_channels:
        return float(n_tight[off].sum() / n_in[off].sum()), "off-target"
    if pooled is not None:
        if not 0 < pooled < 1:
            raise ValueError(f"a pooled p0 is a rate in (0, 1), got {pooled}")
        return float(pooled), "pooled"
    raise ValueError(f"fewer than {min_channels} null or off-target channels and no pooled p0")
