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

The penalized solves are pentadiagonal and symmetric positive definite;
torch has no banded solver, so each row is solved by LAPACK's banded
Cholesky (``scipy.linalg.solveh_banded``, the CPU fallback named in
``docs/plans/peak-detection.md``), O(N) a row and a reweighting step.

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

import torch
import torch.nn.functional as F

__all__ = [
    "rolling_quantile",
    "opening",
    "snip",
    "polynomial",
    "whittaker",
    "arpls",
    "baseline_anchors",
]


def _ok(y: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    return torch.isfinite(y) if valid is None else (valid.bool() & torch.isfinite(y))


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
    statistics, as ``torch.nanquantile``). Rows are taken in chunks so a
    window's unfolded values stay under ``max_elements``."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, not {window}")
    shape = tuple(y.shape)
    ok = _ok(y, valid)
    v = torch.where(ok, y, torch.full_like(y, float("nan"))).to(torch.float64).reshape(-1, shape[-1])
    h = window // 2
    padded = F.pad(v, (h, h), value=float("nan"))
    rows = max(1, max_elements // max(shape[-1] * window, 1))
    out = torch.empty_like(v)
    for a in range(0, v.shape[0], rows):
        windows = padded[a : a + rows].unfold(-1, window, 1)  # [r, N, window]
        out[a : a + rows] = torch.nanquantile(windows, q, dim=-1)
    out = out.reshape(shape)
    return torch.where(ok, out, torch.full_like(out, float("nan"))).to(y.dtype if y.is_floating_point() else torch.float64)


def opening(y: torch.Tensor, window: int, *, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Morphological opening with a flat element of ``window`` (odd)
    samples: each sample's minimum over its window, then the maximum of
    those over its window. Invalid samples are ignored by both."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, not {window}")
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
    that pass. ``y`` must be non-negative with ``transform``."""
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, not {iterations}")
    shape = tuple(y.shape)
    ok = _ok(y, valid).reshape(-1, shape[-1])
    b = y.to(torch.float64).reshape(-1, shape[-1])
    if transform:
        b = torch.log(torch.log(torch.sqrt(b.clamp(min=0) + 1) + 1) + 1)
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
        b = (torch.exp(torch.exp(b) - 1) - 1) ** 2 - 1
    out = torch.where(ok, b, torch.full_like(b, float("nan"))).reshape(shape)
    return out.to(y.dtype if y.is_floating_point() else torch.float64)


# ── Fits: polynomial, Whittaker, arPLS ────────────────────────────────


def _weights(y: torch.Tensor, valid: torch.Tensor | None, weights: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(ok, w)``: validity and float64 weights, zero where a sample is invalid."""
    ok = _ok(y, valid)
    if weights is None:
        w = torch.ones(y.shape, dtype=torch.float64, device=y.device)
    else:
        w = weights.to(dtype=torch.float64, device=y.device).expand(y.shape)
    if bool((w < 0).any()):
        raise ValueError("weights must be non-negative")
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
    is invalid and for a row with no more weighted samples than
    coefficients. (Not exported at ``core.signal``'s top, where the name
    would read as something other than a baseline.)"""
    if degree < 0:
        raise ValueError(f"degree must be non-negative, not {degree}")
    shape = tuple(y.shape)
    n = shape[-1]
    ok, w = _weights(y, valid, weights)
    yy = torch.where(ok, y.to(torch.float64), torch.zeros_like(w)).reshape(-1, n)
    w = w.reshape(-1, n)
    u = torch.linspace(-1.0, 1.0, n, dtype=torch.float64, device=y.device)
    vander = u.unsqueeze(-1) ** torch.arange(degree + 1, dtype=torch.float64, device=y.device)  # [N, P]
    sw = w.sqrt()
    coef = torch.linalg.lstsq(sw.unsqueeze(-1) * vander, (sw * yy).unsqueeze(-1)).solution  # [R, P, 1]
    base = (vander @ coef).squeeze(-1)
    enough = ((w > 0).sum(-1) > degree + 1).unsqueeze(-1)
    base = torch.where(enough, base, torch.full_like(base, float("nan")))
    return _as_output(base.reshape(shape), ok, y)


def _dtd_bands(n: int) -> torch.Tensor:
    """``DᵀD`` for the ``(n-2) × n`` second-difference operator ``D``, in
    LAPACK's lower banded storage: ``bands[k, j] = (DᵀD)[j + k, j]``,
    ``k = 0, 1, 2`` (``n ≥ 3``). Row ``j`` of ``D`` holds ``(1, -2, 1)``
    at columns ``j .. j + 2``, so each pair of its entries adds their
    product to one band."""
    d = (1.0, -2.0, 1.0)
    m = n - 2
    bands = torch.zeros(3, n, dtype=torch.float64)
    for a in range(3):
        for b in range(a, 3):
            bands[b - a, a : a + m] += d[a] * d[b]
    return bands


def _penalized_solve(lam_bands: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``z [N]`` solving ``(diag(w) + λ DᵀD) z = w·y`` for one row on the CPU.

    Torch has no banded solver, so this is the one crossing to numpy, for
    LAPACK's banded Cholesky (``scipy.linalg.solveh_banded``). The caller
    makes sure at least two samples are weighted, which makes the system
    positive definite."""
    from scipy.linalg import solveh_banded

    ab = lam_bands.clone()
    ab[0] += w
    z = solveh_banded(ab.numpy(), (w * y).numpy(), lower=True, check_finite=False)
    return torch.from_numpy(z)


def whittaker(
    y: torch.Tensor,
    lam: float = 1e5,
    *,
    valid: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[..., N]``: each row's Whittaker smoother (Eilers 2003), the ``z``
    minimizing ``Σ wᵢ (yᵢ − zᵢ)² + lam · Σ (Δ²zᵢ)²`` by sample index.

    ``weights`` (default 1) are zero where a sample is invalid; with a
    ``baseline_anchors`` mask as weights this is a region-based baseline,
    ``z`` running through the regions' gaps as a discrete natural cubic
    spline and averaging the noise inside them (a larger ``lam``, a
    stiffer curve). NaN where a sample is invalid, and for a row of under
    three samples or under two weighted ones (where a straight line through
    them is not determined). Solved on the CPU (``_penalized_solve``) and
    returned on ``y``'s device."""
    if not lam > 0:
        raise ValueError(f"lam must be positive, not {lam}")
    shape = tuple(y.shape)
    n = shape[-1]
    ok, w = _weights(y, valid, weights)
    yy = torch.where(ok, y.to(torch.float64), torch.zeros_like(w)).reshape(-1, n).cpu()
    ww = w.reshape(-1, n).cpu()
    out = torch.full(yy.shape, float("nan"), dtype=torch.float64)
    if n >= 3:
        lam_bands = lam * _dtd_bands(n)
        for r in range(out.shape[0]):
            if int((ww[r] > 0).sum()) >= 2:
                out[r] = _penalized_solve(lam_bands, ww[r], yy[r])
    return _as_output(out.reshape(shape), ok, y)


def arpls(
    y: torch.Tensor,
    lam: float = 1e5,
    *,
    valid: torch.Tensor | None = None,
    tol: float = 1e-3,
    max_iter: int = 50,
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
    absorbed most of each peak. At least one reweighted fit is made, and
    ``tol`` defaults to 1e-3 (pybaselines' default; 0.05, this function's
    first default, stopped early on sparse NMR spectra).

    ``lam`` sets the stiffness: the curve bends over about ``lam ** 0.25``
    samples, so it should be several times a line's width there. Too soft
    a curve rides up the Lorentzian tails of a tall line; for NMR spectra of
    4–64k points ``lam`` of 1e5–1e10 is typical. NaN where a sample is
    invalid, and for a row of under three valid samples. Solved on the CPU
    and returned on ``y``'s device."""
    if not lam > 0:
        raise ValueError(f"lam must be positive, not {lam}")
    shape = tuple(y.shape)
    n = shape[-1]
    ok = _ok(y, valid)
    yy = torch.where(ok, y.to(torch.float64), torch.zeros(shape, dtype=torch.float64, device=y.device))
    yy = yy.reshape(-1, n).cpu()
    oks = ok.reshape(-1, n).cpu()
    out = torch.full(yy.shape, float("nan"), dtype=torch.float64)
    if n >= 3:
        lam_bands = lam * _dtd_bands(n)
        for r in range(out.shape[0]):
            yr, okr = yy[r], oks[r]
            if int(okr.sum()) < 3:
                continue
            w = okr.to(torch.float64)
            for it in range(max_iter):
                z = _penalized_solve(lam_bands, w, yr)
                d = yr - z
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
                if int((w > 0).sum()) < 2:
                    break
            out[r] = z
    return _as_output(out.reshape(shape), ok, y)


def baseline_anchors(
    y: torch.Tensor,
    *,
    valid: torch.Tensor | None = None,
    window: int = 33,
    k: float = 3.0,
    min_width: int = 10,
    max_elements: int = 1 << 26,
) -> torch.Tensor:
    """``[..., N]`` bool: the samples that look like baseline, as weights
    for :func:`polynomial` or :func:`whittaker`.

    A sample is baseline where the standard deviation of the valid samples
    in its window of ``window`` (odd) samples is under ``k`` times the
    row's noise sigma (``noise.diff_mad``, from first differences, so blind
    to the baseline's level and slow roll), in runs of at least
    ``min_width`` samples (Golotvin and Williams 2000). A peak narrower than
    the window, and the flanks of a wider one, spread their windows; a flat
    or slowly curving baseline at any offset does not. The top of a peak
    much wider than the window can pass, so the window should be about a
    peak's width. False where a sample is invalid."""
    from constellation.core.signal.noise import diff_mad

    if window < 3 or window % 2 == 0:
        raise ValueError(f"window must be odd and at least 3, not {window}")
    shape = tuple(y.shape)
    n = shape[-1]
    ok = _ok(y, valid)
    v = torch.where(ok, y.to(torch.float64), torch.full(shape, float("nan"), dtype=torch.float64)).reshape(-1, n)
    sigma = diff_mad(y, valid=ok).reshape(-1, 1).to(torch.float64)
    h = window // 2
    padded = F.pad(v, (h, h), value=float("nan"))
    spread = torch.empty_like(v)
    rows = max(1, max_elements // max(n * window, 1))
    for a in range(0, v.shape[0], rows):
        win = padded[a : a + rows].unfold(-1, window, 1)  # [r, N, window]
        present = ~torch.isnan(win)
        count = present.sum(-1)
        mean = torch.nansum(win, -1) / count.clamp(min=1)
        var = torch.nansum((win - mean.unsqueeze(-1)) ** 2, -1) / (count - 1).clamp(min=1)
        spread[a : a + rows] = torch.where(count >= 3, var.sqrt(), torch.full_like(var, float("inf")))
    cand = ok.reshape(-1, n) & (spread < k * sigma)
    prev = F.pad(cand, (1, 0), value=False)[:, :-1]
    run = torch.cumsum((cand & ~prev).to(torch.int64), dim=-1) * cand  # 1.. per row, 0 outside
    length = torch.zeros(cand.shape[0], n + 1, dtype=torch.int64).scatter_add_(1, run, cand.to(torch.int64))
    return (cand & (torch.gather(length, 1, run) >= min_width)).reshape(shape)
