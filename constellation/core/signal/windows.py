"""Window functions, and the multiplication that applies one to a trace.

The window shapes return bare length-``n`` tensors; :func:`apodize`
multiplies one into a trace. Keeping the two apart lets a caller build a
window once, apply it to many traces, or take products of windows.

- :func:`sine_bell`: the NMR sine bell, from ``off·π`` to ``end·π``, to a
  power (nmrglue's and NMRPipe's ``SP``).
- :func:`tukey`: a cosine-tapered rectangle (torch has no Tukey window).

The classical DSP windows (Hann, Hamming, Blackman, Kaiser, Gaussian, ...)
are torch's own, ``torch.signal.windows``; they are not wrapped here.
Windows with a physical parametrization (NMR's exponential line broadening
in Hz, its Lorentz-to-Gauss window) are built by the domain module that
knows the parametrization (``nmr.processing.apodization``).
"""

from __future__ import annotations

import torch

from constellation.core.validate import finite, integral

__all__ = ["apodize", "sine_bell", "tukey"]


def apodize(trace: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """``trace [..., N]`` times ``window [N]`` along its last axis.

    A floating or complex trace keeps its dtype (a real window weighs the
    real and imaginary parts of a complex trace alike); an integer trace
    takes the window's, since a window cast to integers is 0 or 1. Refuses a
    window that is not finite."""
    if window.shape[-1] != trace.shape[-1]:
        raise ValueError(f"window has {window.shape[-1]} samples, the trace {trace.shape[-1]}")
    if not bool(torch.isfinite(window).all()):
        raise ValueError("the window is not finite; its parameters overflow or are undefined over the trace")
    keep = trace.is_complex() or (trace.is_floating_point() and not window.is_complex())
    dtype = trace.dtype if keep else torch.result_type(trace, window)
    return trace.to(dtype) * window.to(dtype=dtype, device=trace.device)


def sine_bell(
    n: int,
    off: float = 0.0,
    end: float = 1.0,
    power: int = 1,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """``w[i] = sin(off·π + i/(n−1)·(end − off)·π) ** power``, ``i = 0 .. n−1``.

    ``off=0, end=1``: the pure sine bell (zero at both ends, 1 at the
    middle); ``off=0.5, end=1``: shifted to start at its peak and decay;
    ``power=2``: the squared sine bell. A window of one sample is its
    first value, ``sin(off·π) ** power``."""
    n, power = integral("`n`", n, lo=1), integral("power", power, lo=0)
    off, end = finite("off", off), finite("end", end)
    if n == 1:
        return torch.sin(torch.tensor([off * torch.pi], dtype=dtype)) ** power
    i = torch.arange(n, dtype=dtype)
    phase = off * torch.pi + (i / (n - 1)) * (end - off) * torch.pi
    return torch.sin(phase) ** power


def tukey(n: int, alpha: float = 0.5, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """The Tukey window: a cosine taper ``α·(n−1)/2`` samples long at each
    end, flat at 1 between (scipy's ``tukey(n, alpha, sym=True)``).
    ``alpha ≤ 0`` is a rectangle and ``alpha ≥ 1`` the Hann window; a
    window of one sample is 1."""
    n, alpha = integral("`n`", n, lo=1), finite("alpha", alpha)
    if n == 1 or alpha <= 0.0:
        return torch.ones(n, dtype=dtype)
    if alpha >= 1.0:
        return torch.signal.windows.hann(n, sym=True, dtype=dtype)
    i = torch.arange(n, dtype=dtype)
    width = alpha * (n - 1) / 2.0  # length of each cosine taper
    w = torch.ones(n, dtype=dtype)
    w = torch.where(i < width, 0.5 * (1.0 + torch.cos(torch.pi * (i / width - 1.0))), w)
    tail = i > (n - 1 - width)
    return torch.where(tail, 0.5 * (1.0 + torch.cos(torch.pi * ((i - (n - 1 - width)) / width))), w)
