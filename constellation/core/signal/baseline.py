"""Batched, masked baselines of traces along their last axis.

A baseline is the level a trace returns to between its peaks: background
in a chromatogram, the drift under an HPLC trace, the roll under an NMR
spectrum. Each function takes ``y [..., N]`` and ``valid [..., N]`` and
returns the baseline ``[..., N]`` (NaN where a sample is invalid), by
sample index; subtracting it is the caller's.

Filters, no fit:

- :func:`rolling_quantile`: the q-quantile of the valid samples in a
  window; the moving median at ``q=0.5`` (what EncyclopeDIA subtracts, over
  ``10·w`` scans).
- :func:`opening`: morphological opening, the largest curve under the
  trace that a flat element of the window's width can trace (a min filter
  then a max filter; Perez-Pueyo et al. 2010).
- :func:`snip`: statistics-sensitive non-linear iterative peak clipping
  (Ryan et al. 1988; Morháč 2009), on the log-log-square-root transform by
  default.

Fits, through samples weighted as baseline:

- :func:`polynomial`: a least-squares polynomial in the sample index.
- :func:`whittaker`: the Whittaker smoother (Eilers 2003), penalized least
  squares with a second-difference penalty: a smoothing spline, so it runs
  through a gap without weighted samples as a natural cubic spline does,
  and averages the noise of the samples it is fitted to instead of
  following it.
- :func:`arpls`: asymmetrically reweighted penalized least squares (Baek
  et al. 2015): the Whittaker smoother refitted with weights that fall
  away on points above the curve, so it needs no baseline regions.
- :func:`baseline_anchors`: the samples that look like baseline, as weights
  for the first two (Golotvin and Williams 2000).

The penalized fits are banded least squares, solved row by row by LAPACK's
banded LU (``scipy.linalg.solve_banded``; torch has no banded solver) in the
form ``_penalized_solve`` describes, O(N) a row and a reweighting step.

**Stiffness.** ``lam`` weighs second differences between samples, so what it
means depends on the sampling: the curve bends over about ``lam ** 0.25``
samples, and a fit to the same trace interpolated to twice the points needs
16 times the ``lam``. :func:`stiffness_for_period` gives the ``lam`` of a
shortest period in samples; a caller that knows its axis should use it.

References:
    Baek, S.-J., Park, A., Ahn, Y.-J., & Choo, J. (2015). Baseline
    correction using asymmetrically reweighted penalized least squares
    smoothing. *Analyst*, 140(1), 250-257. DOI: 10.1039/C4AN01061B
    Eilers, P. H. C. (2003). A perfect smoother. *Analytical Chemistry*,
    75(14), 3631-3636.
    Golotvin, S., & Williams, A. (2000). Improved baseline recognition and
    modeling of FT NMR spectra. *Journal of Magnetic Resonance*, 146(1),
    122-125.
"""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

from constellation.core.validate import finite, integral

__all__ = [
    "rolling_quantile",
    "opening",
    "snip",
    "polynomial",
    "whittaker",
    "arpls",
    "baseline_anchors",
    "stiffness_for_period",
    "stiffness_for_gaps",
]


def _ok(y: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    return torch.isfinite(y) if valid is None else (valid.bool() & torch.isfinite(y))


def _windows(v: torch.Tensor, window: int, max_elements: int):
    """``((rows, columns), windows [r, c, window])`` over ``v [R, N]``, NaN
    past its ends, no piece of more than ``max_elements`` values (or one
    window's, if that is more)."""
    n, h = v.shape[-1], window // 2
    padded = F.pad(v, (h, h), value=float("nan"))
    rows = max(1, max_elements // max(n * window, 1))
    columns = min(n, max(1, max_elements // (rows * window)))
    for a in range(0, v.shape[0], rows):
        unfolded = padded[a : a + rows].unfold(-1, window, 1)
        for c in range(0, n, columns):
            yield (slice(a, a + rows), slice(c, c + columns)), unfolded[:, c : c + columns]


def rolling_quantile(
    y: torch.Tensor,
    window: int,
    q: float = 0.5,
    *,
    valid: torch.Tensor | None = None,
    max_elements: int = 1 << 26,
) -> torch.Tensor:
    """The ``q``-quantile of each sample's window of ``window`` (odd)
    samples, over the valid ones (linear interpolation between order
    statistics, as ``torch.nanquantile``), at most ``max_elements``
    unfolded values at a time."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, not {window}")
    if y.numel() == 0:
        return y.clone()
    shape = tuple(y.shape)
    ok = _ok(y, valid)
    v = torch.where(ok, y, torch.full_like(y, float("nan"))).to(torch.float64).reshape(-1, shape[-1])
    out = torch.empty_like(v)
    for at, windows in _windows(v, window, max_elements):
        out[at] = torch.nanquantile(windows, q, dim=-1)
    out = out.reshape(shape)
    return torch.where(ok, out, torch.full_like(out, float("nan"))).to(y.dtype if y.is_floating_point() else torch.float64)


def opening(y: torch.Tensor, window: int, *, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Morphological opening with a flat element of ``window`` (odd)
    samples: each sample's minimum over its window, then the maximum of
    those over its window. Invalid samples are ignored by both."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, not {window}")
    if y.numel() == 0:
        return y.clone()
    shape = tuple(y.shape)
    ok = _ok(y, valid).reshape(-1, 1, shape[-1])
    v = y.to(torch.float64).reshape(-1, 1, shape[-1])
    h = window // 2
    eroded = -F.max_pool1d(torch.where(ok, -v, torch.full_like(v, float("-inf"))), window, 1, padding=h)
    eroded = torch.where(ok, eroded, torch.full_like(eroded, float("-inf")))
    dilated = F.max_pool1d(eroded, window, 1, padding=h)
    out = torch.where(ok, dilated, torch.full_like(dilated, float("nan"))).reshape(shape)
    return out.to(y.dtype if y.is_floating_point() else torch.float64)


def snip(
    y: torch.Tensor,
    iterations: int,
    *,
    valid: torch.Tensor | None = None,
    transform: bool = True,
    decreasing: bool = True,
) -> torch.Tensor:
    """SNIP baseline: ``iterations`` passes of ``b[i] = min(b[i], (b[i-k] +
    b[i+k]) / 2)``, ``k`` from ``iterations`` down to 1 (``decreasing``,
    Morháč's order) or up. With ``transform`` the clipping runs on
    ``log(log(sqrt(y + 1) + 1) + 1)`` and the result is transformed back,
    which keeps it from cutting into peaks of very different heights. A
    sample whose neighbours at ``±k`` are not both valid keeps its value at
    that pass. The transform needs non-negative values, so a row with
    negative ones is raised by its minimum first and the baseline lowered by
    it again (until 2026-12-31 they were clamped to 0, and a trace on a
    baseline of -50 got a baseline of 0)."""
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, not {iterations}")
    if y.numel() == 0:
        return y.clone()
    shape = tuple(y.shape)
    ok = _ok(y, valid).reshape(-1, shape[-1])
    b = y.to(torch.float64).reshape(-1, shape[-1])
    if transform:
        lowest = torch.where(ok, b, torch.zeros_like(b)).amin(-1, keepdim=True).clamp(max=0)
        b = torch.log(torch.log(torch.sqrt((b - lowest).clamp(min=0) + 1) + 1) + 1)
    b = torch.where(ok, b, torch.zeros_like(b))
    n = shape[-1]
    order = range(iterations, 0, -1) if decreasing else range(1, iterations + 1)
    for k in order:
        if k >= n:
            continue
        left = F.pad(b, (k, 0))[:, :n]
        right = F.pad(b, (0, k))[:, k:]
        left_ok = F.pad(ok, (k, 0), value=False)[:, :n]
        right_ok = F.pad(ok, (0, k), value=False)[:, k:]
        both = ok & left_ok & right_ok
        b = torch.where(both, torch.minimum(b, 0.5 * (left + right)), b)
    if transform:
        b = (torch.exp(torch.exp(b) - 1) - 1) ** 2 - 1 + lowest
    out = torch.where(ok, b, torch.full_like(b, float("nan"))).reshape(shape)
    return out.to(y.dtype if y.is_floating_point() else torch.float64)


# ── Fits: polynomial, Whittaker, arPLS ────────────────────────────────


def _require_real(y: torch.Tensor) -> None:
    if y.is_complex():
        raise TypeError("a baseline is fitted to a real trace; pass the real part")


def _weights(y: torch.Tensor, valid: torch.Tensor | None, weights: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(ok, w)``: validity and float64 weights, zero where a sample is
    invalid. Refuses complex values, and weights that are negative or not
    finite (at an invalid sample too)."""
    _require_real(y)
    ok = _ok(y, valid)
    if weights is None:
        w = torch.ones(y.shape, dtype=torch.float64, device=y.device)
    else:
        w = weights.to(dtype=torch.float64, device=y.device).expand(y.shape)
    if not bool((torch.isfinite(w) & (w >= 0)).all()):
        raise ValueError("weights must be finite and non-negative")
    return ok, torch.where(ok, w, torch.zeros_like(w))


def _as_output(base: torch.Tensor, ok: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """NaN where a sample is invalid, on ``y``'s device, in its float dtype."""
    base = base.to(ok.device)
    out = torch.where(ok, base, torch.full_like(base, float("nan")))
    return out.to(y.dtype if y.is_floating_point() else torch.float64)


def polynomial(
    y: torch.Tensor,
    degree: int = 4,
    *,
    valid: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[..., N]``: each row's weighted least-squares polynomial of
    ``degree`` in the sample index (scaled to ``[-1, 1]`` for conditioning),
    over its valid samples. ``weights`` (default 1; a ``baseline_anchors``
    mask for a region-based baseline) weigh the samples. NaN where a sample
    is invalid, for a row with no more weighted samples than coefficients,
    and where the weighted samples do not hold the curve: far outside them,
    or in a wide gap, a polynomial swings by hundreds of line heights. That
    is where its variance (for independent noise) is over that of one sample
    of the row's largest weight. (Not exported at ``core.signal``'s top, where the name
    would read as something other than a baseline.)"""
    degree = integral("degree", degree, lo=0)
    shape = tuple(y.shape)
    n = shape[-1]
    ok, w = _weights(y, valid, weights)
    if y.numel() == 0:
        return _as_output(w, ok, y)
    yy = torch.where(ok, y.to(torch.float64), torch.zeros_like(w)).reshape(-1, n)
    w = w.reshape(-1, n)
    u = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=y.device)
    vander = u.unsqueeze(-1) ** torch.arange(degree + 1, dtype=torch.float64, device=y.device)  # [N, P]
    sw = w.sqrt()
    base = torch.empty_like(yy)
    for r in range(yy.shape[0]):  # one by one: a batched solve gives a row other bits than it gets alone
        design = sw[r].unsqueeze(-1) * vander
        z = vander @ torch.linalg.lstsq(design, (sw[r] * yy[r]).unsqueeze(-1)).solution[:, 0]
        # The curve's variance at each sample, for a variance of 1 at weight 1.
        upper = torch.linalg.qr(design, mode="r").R
        if upper.shape[0] <= degree or not bool((upper.diagonal() != 0).all()):
            base[r] = float("nan")
            continue
        spread = torch.linalg.solve_triangular(upper.T, vander.T, upper=False).square().sum(0)
        base[r] = torch.where(spread * w[r].amax() <= 1.0 + 1e-6, z, torch.full_like(z, float("nan")))
    enough = ((w > 0).sum(-1) > degree + 1).unsqueeze(-1)
    base = torch.where(enough, base, torch.full_like(base, float("nan")))
    return _as_output(base.reshape(shape), ok, y)


#: A weight under this share of its row's largest is no weight: the solve
#: could not tell it from round-off.
_NEGLIGIBLE = 1e-14
#: The least ``lam`` taken, over a row's largest weight: under it the penalty
#: that joins the samples across a gap is lost to round-off (at 1e-20 the
#: answer was half wrong), and at it a curve already runs through them.
_LEAST_STIFFNESS = 1e-12


def _penalized_solve(lam: float, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``z [N]`` minimizing ``Σ wᵢ (yᵢ − zᵢ)² + lam Σ (Δ²zᵢ)²`` for one row on
    the CPU (float64), NaN with under two (non-negligible) weights.

    The normal equations ``(W + lam DᵀD) z = W y`` are the textbook form, but
    their condition number grows as the fourth power of a gap without
    weights: at 64k points a banded Cholesky of them raised, or returned
    values off by hundreds on a straight line. So, in order:

    1. A straight line costs no penalty, so the weighted least-squares line
       is subtracted first and added back: a straight baseline comes back
       to round-off, whatever ``lam`` and the gaps.
    2. Outside the first and last weighted samples nothing holds the curve
       but the penalty, and the minimum is a straight continuation. Only the
       span between them is solved.
    3. The span is solved in the augmented form, ``W z + s Dᵀu = W y``,
       ``s D z − u = 0`` with ``s = √lam``, by a banded LU with pivoting.
       Its error follows the condition number of the least-squares problem,
       not its square.

    Torch has no banded solver, so this is the one crossing to numpy."""
    import numpy as np
    from scipy.linalg import LinAlgError, solve_banded

    wt, yt = w.numpy(), y.numpy()
    out = np.full(yt.shape, np.nan)
    top = float(wt.max(initial=0.0))
    held = np.flatnonzero(wt > _NEGLIGIBLE * top) if top > 0 else np.empty(0, dtype=np.int64)
    if held.size < 2:
        return torch.from_numpy(out)
    a, b = int(held[0]), int(held[-1]) + 1
    n = b - a
    ww, s = wt[a:b] / top, math.sqrt(lam / top)
    t = np.linspace(-1.0, 1.0, n)
    total = ww.sum()
    t0, y0 = (ww @ t) / total, (ww @ yt[a:b]) / total
    slope = (ww * (t - t0)) @ (yt[a:b] - y0) / ((ww * (t - t0)) @ (t - t0))
    line = y0 + slope * (t - t0)
    z = line
    if n >= 3 and math.isfinite(s):
        # z_j is unknown 2j and u_j, which couples z_j, z_{j+1} and z_{j+2},
        # is 2j + 3: three bands each side. Slots 1 and 2n + 1.. are idle.
        ab = np.zeros((7, 2 * n))
        rhs = np.zeros(2 * n)
        ab[3, 0::2] = ww
        ab[3, 1::2] = -1.0
        rhs[0::2] = ww * (yt[a:b] - line)
        j = 2 * np.arange(n - 2)
        for shift, c in ((0, 1.0), (2, -2.0), (4, 1.0)):
            iz, iu = j + shift, j + 3
            ab[3 + iu - iz, iz] += s * c
            ab[3 + iz - iu, iu] += s * c
        try:
            z = line + solve_banded((3, 3), ab, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)[0::2]
        except LinAlgError:  # undefined for this row, not an error for its batch
            return torch.from_numpy(out)
    out[a:b] = z
    out[:a] = z[0] + (z[0] - z[1]) * np.arange(a, 0, -1)
    out[b:] = z[-1] + (z[-1] - z[-2]) * np.arange(1, yt.size - b + 1)
    return torch.from_numpy(out)


def stiffness_for_period(period: float) -> float:
    """The ``lam`` that keeps half the amplitude of a sinusoid of ``period``
    samples: slower ones pass into the curve, faster ones stay out. The
    Whittaker smoother's gain is ``1 / (1 + lam (2 sin(π/period))⁴)``, with
    ``2 sin(π/period) ≈ 2π/period`` for a period of many samples."""
    return (finite("period", period, above=0, hi=1e60) / (2.0 * math.pi)) ** 4


def stiffness_for_gaps(weights: torch.Tensor, floor: float = 1e5) -> torch.Tensor:
    """``[...]``: per row, a ``lam`` stiff enough for the row's widest run
    without weights, and at least ``floor``.

    Across a gap the curve is held only by its value and slope at the two
    ends. A curve that bends over ``L = lam ** 0.25`` samples has a slope
    uncertain by about ``σ / L^1.5``, which a gap of ``g`` samples turns into
    ``≈ 0.18 g σ / L^1.5`` at its middle; ``L = (0.35 g)^(2/3)`` keeps that
    near half the noise. A run at an end of the row (a solvent front, a line
    at the edge) is held on one side only and the curve goes straight on, so
    the same slope is ``≈ g σ / L^1.5`` out at its far end: it takes
    ``L = (0.92 g)^(2/3)`` to keep that near the noise. A row without
    weights gets ``floor``. Weights are finite and non-negative, as
    :func:`whittaker` takes them."""
    floor = finite("floor", floor, above=0)
    shape = tuple(weights.shape)
    if weights.numel() == 0:
        return torch.full(shape[:-1], floor, dtype=torch.float64, device=weights.device)
    if weights.dtype != torch.bool and not bool((torch.isfinite(weights) & (weights >= 0)).all()):
        raise ValueError("weights must be finite and non-negative")
    held = weights.reshape(-1, shape[-1]) > 0
    n = shape[-1]
    idx = torch.arange(n, device=weights.device).expand(held.shape)
    # The weighted sample before each one (-1 for none): the distance to it.
    before = torch.cummax(torch.where(held, idx, torch.full_like(idx, -1)), dim=-1).values
    last = before[:, -1]
    before = F.pad(before, (1, 0), value=-1)[:, :-1]
    gap = torch.where(held & (before >= 0), idx - before - 1, torch.zeros_like(idx)).amax(-1)
    first = torch.where(held, idx, torch.full_like(idx, n)).amin(-1)
    end = torch.where(last >= 0, torch.maximum(first, n - 1 - last), torch.zeros_like(last))
    reach = torch.maximum(0.35 * gap.to(torch.float64), 0.92 * end.to(torch.float64))
    return (reach ** (8.0 / 3.0)).clamp(min=floor).reshape(shape[:-1])


def whittaker(
    y: torch.Tensor,
    lam: float | torch.Tensor = 1e5,
    *,
    valid: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[..., N]``: each row's Whittaker smoother (Eilers 2003), the ``z``
    minimizing ``Σ wᵢ (yᵢ − zᵢ)² + lam · Σ (Δ²zᵢ)²`` by sample index
    (``lam`` one value, or one per row ``[...]``; at least 1e-12 of the
    row's largest weight).

    ``weights`` (default 1) are zero where a sample is invalid; with a
    ``baseline_anchors`` mask as weights this is a region-based baseline,
    ``z`` running through the regions' gaps as a discrete natural cubic
    spline and averaging the noise inside them (a larger ``lam``, a
    stiffer curve). In a wide gap a soft curve carries the noise at its
    edges far: at 64k points the default swings by tens of σ (3 to 140 over
    36 rows) across gaps of 16k to 48k samples, where :func:`stiffness_for_gaps` keeps it near
    the noise. NaN where a sample is invalid, and for a row of under three
    samples or under two weighted ones (a weight under 1e-14 of its row's
    largest counts as none), where a straight line through them is not
    determined. Solved on the CPU (``_penalized_solve``) and returned on
    ``y``'s device."""
    shape = tuple(y.shape)
    n = shape[-1]
    ok, w = _weights(y, valid, weights)
    if isinstance(lam, torch.Tensor) and lam.ndim:
        lams = [finite("lam", v, above=0) for v in lam.expand(shape[:-1]).reshape(-1).tolist()]
    else:
        lams = [finite("lam", lam, above=0)] * max(1, math.prod(shape[:-1]))
    if y.numel() == 0:
        return _as_output(w, ok, y)
    yy = torch.where(ok, y.to(torch.float64), torch.zeros_like(w)).reshape(-1, n).cpu()
    ww = w.reshape(-1, n).cpu()
    for value, top in zip(lams, ww.amax(-1).tolist(), strict=True):
        if value < _LEAST_STIFFNESS * top:
            raise ValueError(f"lam must be at least {_LEAST_STIFFNESS:g} of the largest weight ({top:g}); got {value:g}")
    out = torch.full_like(yy, float("nan"))
    if n >= 3:
        for r in range(out.shape[0]):
            out[r] = _penalized_solve(lams[r], ww[r], yy[r])
    return _as_output(out.reshape(shape), ok, y)


def arpls(
    y: torch.Tensor,
    lam: float = 1e5,
    *,
    valid: torch.Tensor | None = None,
    tol: float = 1e-3,
    max_iter: int = 50,
    start: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[..., N]``: each row's arPLS baseline (Baek et al. 2015).

    The Whittaker smoother (:func:`whittaker`) is fitted with weights ``w``
    (1 to begin with), the residual ``d = y − z`` is taken, and the weights
    are replaced by the logistic ``w = 1 / (1 + exp(2 (d − (2s − m)) / s))``
    of it, ``m`` and ``s`` the mean and standard deviation of the row's
    negative residuals (which are baseline noise): a point well above the
    curve (a peak) loses its weight, noise about it keeps it. The fit is
    repeated until the weights change by under ``tol`` (relative L2),
    a row has fewer than two negative residuals, or ``max_iter`` fits, and
    the last ``z`` is returned (Baek's Algorithm 1).

    The first fit, with every weight 1, is never the answer: in a sparse
    spectrum the first reweighting changes few weights, and a loose ``tol``
    used to stop there, returning a smooth of the whole spectrum that
    absorbed most of each peak. At least one reweighted fit is made (so
    ``max_iter`` is at least 2), and ``tol`` defaults to 1e-3 (pybaselines' default; 0.05, this function's
    first default, stopped early on sparse NMR spectra). A row whose curve is
    still moving after ``max_iter`` fits is warned of. A baseline that bends
    faster than ``lam`` allows makes the curve run away: the crests it misses
    lose their weight, and it ends as a straight line far below.

    **Where it starts matters.** The fits can settle on more than one curve.
    From weights of 1 the first lies halfway up a crowded spectrum, and where
    lines fill about half of the row or more it often settles there, or is
    still on its way down when it stops: 10 to 45 % of the area was kept, on
    clean synthetic spectra. ``start`` (``[..., N]``, finite and
    non-negative) gives the first fit's weights instead, and a
    :func:`baseline_anchors` mask kept 72 to 97 % of such spectra. That
    fit is at least as stiff as the gaps in ``start`` ask
    (:func:`stiffness_for_gaps`); a row with under three samples of it
    starts from 1.

    ``lam`` sets the stiffness: the curve bends over about ``lam ** 0.25``
    samples (18 at the default), which should be many times a line's width.
    Too soft a curve rides up the tails of a line and takes its area: at the
    default, 8 to 47 % of a line 67 samples wide, more the noisier it is.
    :func:`stiffness_for_period` sets it from the axis.

    Peaks are taken to be positive. A line below the baseline counts as
    baseline: a soft curve follows it down and removes it, a stiff one is
    pulled toward it. For a trace with lines of both signs use
    :func:`whittaker` through :func:`baseline_anchors`. NaN where a sample is
    invalid, and for a row of under three valid samples. Solved on the CPU
    and returned on ``y``'s device."""
    lam = finite("lam", lam, lo=_LEAST_STIFFNESS)
    tol = finite("tol", tol, lo=0)
    max_iter = integral("max_iter", max_iter, lo=2)
    _require_real(y)
    shape = tuple(y.shape)
    n = shape[-1]
    ok, first = _weights(y, valid, start)
    if y.numel() == 0:
        return _as_output(y.to(torch.float64), ok, y)
    stiff = stiffness_for_gaps(first).reshape(-1).cpu()
    first = first.reshape(-1, n).cpu()
    unsettled = 0
    yy = torch.where(ok, y.to(torch.float64), torch.zeros(shape, dtype=torch.float64, device=y.device))
    yy = yy.reshape(-1, n).cpu()
    oks = ok.reshape(-1, n).cpu()
    out = torch.full_like(yy, float("nan"))
    if n >= 3:
        for r in range(out.shape[0]):
            yr, okr = yy[r], oks[r]
            if int(okr.sum()) < 3:
                continue
            w, held = okr.to(torch.float64), start is not None and int((first[r] > 0).sum()) >= 3
            if held:
                w = first[r]
            z = moved = torch.zeros_like(yr)
            for it in range(max_iter):
                previous = z
                z = _penalized_solve(max(lam, float(stiff[r])) if held and it == 0 else lam, w, yr)
                d = yr - z
                moved = (z - previous).abs().max()
                neg = d[okr & (d < 0)]
                if neg.numel() < 2:
                    break
                m, s = neg.mean(), neg.std()
                if not s > 0:
                    break
                arg = torch.clamp(2.0 * (d - (2.0 * s - m)) / s, -500.0, 500.0)
                w_new = torch.where(okr, torch.sigmoid(-arg), torch.zeros_like(d))
                change = torch.linalg.norm(w_new - w) / torch.linalg.norm(w)
                w = w_new
                if it >= 1 and change < tol:
                    break
                if int((w > _NEGLIGIBLE * w.max()).sum()) < 2:
                    break
            else:  # weights that flicker without moving the curve have settled
                unsettled += bool(moved > 0.01 * s) and bool(moved > 1e-6 * d.abs().max())
            out[r] = z
    if unsettled:
        warnings.warn(
            f"arPLS stopped after {max_iter} fits with the curve of {unsettled} of {out.shape[0]} rows still moving; "
            "its baseline there is not the one it was going to (raise max_iter)",
            stacklevel=2,
        )
    return _as_output(out.reshape(shape), ok, y)


def baseline_anchors(
    y: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    window: int = 33,
    k: float = 2.0,
    min_width: int = 10,
    max_elements: int = 1 << 26,
) -> torch.Tensor:
    """``[..., N]`` bool: the samples that look like baseline, as weights
    for :func:`polynomial` or :func:`whittaker`.

    A sample is baseline where the standard deviation of the valid samples
    in its window of ``window`` (odd) samples is at most ``k`` times the
    row's noise sigma, in runs of at least ``min_width`` samples (Golotvin
    and Williams 2000). A peak of either sign narrower than the window, and
    the flanks of a wider one, spread their windows; a flat or slowly
    curving baseline at any offset does not; one that climbs by several
    sigmas within a window does (take a first curve off, as the ``arpls`` and
    ``whittaker`` stages do). A ``k`` of 1.5 keeps more weak crowded lines
    out, and more of a slope with them. The top of a peak much wider
    than the window can pass, so the window should be about a peak's width.
    False where a sample is invalid.

    Sigma is ``noise.segment_sd`` over segments of at least two windows: a
    standard deviation of samples together, as the window's is. It is one
    number a row, so where the noise grows along it (counting noise over a
    rising background) the noisier part has no anchors, and a fit is
    carried into it from the quieter one: :func:`arpls` needs none. A
    stretch of one value (dead time, a blanked solvent) is as flat as a
    baseline can be and passes; mark it invalid if it is not one. (Until
    2026-12-31 it was ``diff_mad``, which takes neighbouring samples to be
    independent. Line broadening and zero-filling correlate them, and at
    1 Hz and twice the points a tenth of a spectrum of pure noise was
    called baseline.)"""
    from constellation.core.signal.noise import segment_sd

    window = integral("window", window, lo=3)
    if window % 2 == 0:
        raise ValueError(f"window must be odd and at least 3, not {window}")
    k = finite("k", k, above=0)
    min_width = integral("min_width", min_width, lo=1)
    _require_real(y)
    shape = tuple(y.shape)
    n = shape[-1]
    ok = _ok(y, valid)
    if y.numel() == 0:
        return ok
    f64, dev = torch.float64, y.device
    v = torch.where(ok, y.to(f64), torch.full(shape, float("nan"), dtype=f64, device=dev)).reshape(-1, n)
    sigma = segment_sd(v, min_samples=2 * window).unsqueeze(-1)
    # A trace without noise has a sigma of 0 and flat windows of round-off.
    limit = k * sigma + 1e-12 * torch.nan_to_num(v).abs().amax(-1, keepdim=True)
    spread = torch.empty_like(v)
    for at, win in _windows(v, window, max_elements):
        present = ~torch.isnan(win)
        count = present.sum(-1)
        mean = torch.nansum(win, -1) / count.clamp(min=1)
        var = torch.nansum((win - mean.unsqueeze(-1)) ** 2, -1) / (count - 1).clamp(min=1)
        spread[at] = torch.where(count >= 3, var.sqrt(), torch.full_like(var, float("inf")))
    cand = ok.reshape(-1, n) & (spread <= limit)
    prev = F.pad(cand, (1, 0), value=False)[:, :-1]
    run = torch.cumsum((cand & ~prev).to(torch.int64), dim=-1) * cand  # 1.. per row, 0 outside
    length = torch.zeros(cand.shape[0], n + 1, dtype=torch.int64, device=dev)
    length = length.scatter_add_(1, run, cand.to(torch.int64))
    return (cand & (torch.gather(length, 1, run) >= min_width)).reshape(shape)
