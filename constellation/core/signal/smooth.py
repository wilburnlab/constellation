"""Batched, masked smoothing of traces along their last axis.

Every function takes values ``y [..., N]`` and an optional validity mask
``valid [..., N]`` (default: finite values) and smooths each row on its own,
by sample index. A missing sample is not a zero: each output is a weighted
average (or a local least-squares fit) over the valid samples of its window
alone, so padding and gaps never pull a value down. Outputs are NaN where a
sample is not valid. Windows are in samples; a caller with an irregular
axis converts a width in x to samples first (by the median spacing of the
run, never of a batch, so a row's result does not depend on its neighbours).

``savitzky_golay`` is the local polynomial regression Savitzky and Golay
(1964) tabulated, done exactly on whatever samples a window holds: in the
interior of a fully valid row it is ``scipy.signal.savgol_filter``; at an
edge or a gap the polynomial is fitted to the samples there, where a
tabulated filter would assume samples that are not.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["moving_average", "gaussian", "savitzky_golay", "normalized_convolution"]


def _rows(y: torch.Tensor, valid: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """``y`` and its weights as ``[B, 1, N]`` float64 (invalid values 0)."""
    shape = tuple(y.shape)
    ok = torch.isfinite(y) if valid is None else (valid.bool() & torch.isfinite(y))
    v = torch.where(ok, y, torch.zeros_like(y)).to(torch.float64).reshape(-1, 1, shape[-1])
    w = ok.to(torch.float64).reshape(-1, 1, shape[-1])
    return v, w, shape


def _nothing(y: torch.Tensor) -> torch.Tensor:
    """What an empty ``y`` is smoothed to."""
    return y.clone() if y.is_floating_point() else y.to(torch.float64)


def normalized_convolution(
    y: torch.Tensor, kernel: torch.Tensor, *, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """``Σ k·w·y / Σ k·w`` over each sample's window (``kernel`` odd-length,
    centred): a weighted average that ignores invalid samples. NaN where a
    sample is invalid or its window holds no weight."""
    if not y.numel():
        return _nothing(y)
    v, w, shape = _rows(y, valid)
    k = kernel.to(dtype=torch.float64, device=y.device).reshape(1, 1, -1)
    h = k.shape[-1] // 2
    num = F.conv1d(v * w, k, padding=h)
    den = F.conv1d(w, k, padding=h)
    out = torch.where((den > 0) & (w > 0), num / torch.where(den > 0, den, torch.ones_like(den)),
                      torch.full_like(num, float("nan")))  # fmt: skip
    return out.reshape(shape).to(y.dtype if y.is_floating_point() else torch.float64)


def moving_average(y: torch.Tensor, window: int, *, valid: torch.Tensor | None = None) -> torch.Tensor:
    """The mean of the valid samples within ``window`` (odd) samples."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, not {window}")
    return normalized_convolution(y, torch.ones(window, dtype=torch.float64, device=y.device), valid=valid)


def gaussian(y: torch.Tensor, sigma: float, *, valid: torch.Tensor | None = None, truncate: float = 4.0) -> torch.Tensor:
    """A Gaussian-weighted average of the valid samples, ``sigma`` in
    samples, the kernel cut at ``truncate`` sigma."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, not {sigma}")
    h = max(int(math.ceil(truncate * sigma)), 1)
    u = torch.arange(-h, h + 1, dtype=torch.float64, device=y.device)
    return normalized_convolution(y, torch.exp(-0.5 * (u / sigma) ** 2), valid=valid)


def _poor(a: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    """Which windows of ``cut`` have a normal matrix ``a`` too near singular:
    the index of each whose smallest squared pivot, its diagonal scaled to 1,
    is under 1e-7 (an error of about 1e-9 of the values)."""
    at = torch.nonzero(cut).squeeze(-1)
    if not at.numel():
        return at
    a = a[at]
    root = torch.diagonal(a, dim1=-2, dim2=-1).clamp(min=1e-300).sqrt()
    chol, info = torch.linalg.cholesky_ex(a / root.unsqueeze(-1) / root.unsqueeze(-2))
    pivot = torch.diagonal(chol, dim1=-2, dim2=-1).square().amin(-1)
    return at[(info != 0) | ~(pivot >= 1e-7)]


def _refitted(values: torch.Tensor, w: torch.Tensor, at: torch.Tensor, h: int, p: int, derivative: int) -> torch.Tensor:
    """:func:`savitzky_golay`'s value at the samples ``at`` (flat over
    ``[B, 1, N]``), by an SVD of each window's own design, its offsets scaled
    to the span of its samples. On the CPU: CUDA's ``lstsq`` has no SVD."""
    n = w.shape[-1]
    offsets = torch.arange(-h, h + 1, device="cpu")
    powers = torch.arange(p, dtype=torch.float64, device="cpu")
    values, w, at = values.reshape(-1, n).cpu(), w.reshape(-1, n).cpu(), at.cpu()
    out = []
    for some in at.split(max(1, 4_000_000 // ((2 * h + 1) * p))):
        i = (some % n).unsqueeze(-1) + offsets
        row, inside = (some // n).unsqueeze(-1), (i >= 0) & (i < n)
        i = i.clamp(0, n - 1)
        held = inside & (w[row, i] > 0)
        u = offsets.to(torch.float64).expand_as(i)
        lo = torch.where(held, u, torch.inf).amin(-1, keepdim=True)
        hi = torch.where(held, u, -torch.inf).amax(-1, keepdim=True)
        half = (0.5 * (hi - lo)).clamp(min=0.5)
        mid = 0.5 * (hi + lo)
        design = torch.where(held.unsqueeze(-1), ((u - mid) / half).unsqueeze(-1) ** powers, 0.0)
        y = torch.where(held, values[row, i], 0.0)
        coef = torch.linalg.lstsq(design, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        # The derivative of t^m at the sample itself, t = -mid / half.
        fall = torch.tensor([math.perm(m, derivative) for m in range(p)], dtype=torch.float64, device="cpu")
        term = fall * (-mid / half) ** (powers - derivative).clamp(min=0)
        out.append((coef * term).sum(-1) / half.squeeze(-1) ** derivative)
    return torch.cat(out)


def savitzky_golay(
    y: torch.Tensor,
    window: int,
    degree: int = 2,
    *,
    derivative: int = 0,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """The value (or ``derivative``-th derivative, per sample) at each sample
    of the least-squares polynomial of ``degree`` through the valid samples
    of its ``window`` (odd) samples (module docstring). Where a window holds
    too few samples for the polynomial, the value is their mean (and a
    derivative NaN); NaN where the sample itself is invalid.

    It solves normal equations in the offsets, which lose the high degrees
    where a window is cut (a row's ends, holes). A cut window whose smallest
    pivot squared, its columns at unit norm, is under 1e-7 is solved again as
    a least-squares problem over the span of its own samples (2026-12-31;
    until then a degree of 4 through 5 of 1,001 samples was wrong by more
    than their range, and one of 12 at a row's ends by more than the noise)."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, not {window}")
    if not 0 <= degree < window:
        raise ValueError(f"degree must be in [0, window), not {degree}")
    if not 0 <= derivative <= degree:
        raise ValueError(f"derivative must be in [0, degree], not {derivative}")
    if not y.numel():
        return _nothing(y)
    v, w, shape = _rows(y, valid)
    h = window // 2
    p = degree + 1
    u = torch.arange(-h, h + 1, dtype=torch.float64, device=y.device)
    # Moments of the weights, Σ w u^m (m < 2p - 1), and of the weighted
    # values, Σ w y u^j (j < p), for every window at once.
    powers_w = torch.stack([u**m for m in range(2 * p - 1)]).unsqueeze(1)
    powers_y = torch.stack([u**j for j in range(p)]).unsqueeze(1)
    moments = F.conv1d(w, powers_w, padding=h)  # [B, 2p-1, N]
    rhs = F.conv1d(v * w, powers_y, padding=h)  # [B, p, N]
    n_rows, _, n = moments.shape
    hankel = torch.stack([moments[:, i : i + p, :] for i in range(p)], dim=1)  # [B, p, p, N]
    a = hankel.permute(0, 3, 1, 2).reshape(-1, p, p)
    b = rhs.permute(0, 2, 1).reshape(-1, p, 1)
    count = moments[:, 0, :].reshape(-1)
    enough = count >= p
    eye = torch.eye(p, dtype=torch.float64, device=y.device)
    solution, info = torch.linalg.solve_ex(torch.where(enough[:, None, None], a, eye.expand_as(a)), b)
    solved = enough & (info == 0)
    coef = solution[:, derivative, 0] * math.factorial(derivative)
    mean = torch.where(count > 0, b[:, 0, 0] / torch.where(count > 0, count, torch.ones_like(count)),
                       torch.full_like(count, float("nan")))  # fmt: skip
    fallback = mean if derivative == 0 else torch.full_like(mean, float("nan"))
    out = torch.where(solved, coef, fallback)
    poor = _poor(a, enough & (count < window) & (w.reshape(-1) > 0))
    if poor.numel():
        out[poor] = _refitted(v * w, w, poor, h, p, derivative).to(out.device)
    out = out.reshape(n_rows, n)
    out = torch.where(w[:, 0, :] > 0, out, torch.full_like(out, float("nan")))
    return out.reshape(shape).to(y.dtype if y.is_floating_point() else torch.float64)
