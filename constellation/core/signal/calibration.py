"""The apex of the tallest peak in a window of a trace: where a calibrant is.

One-point calibration finds a known compound in a trace (an NMR reference
peak, an HPLC internal standard, a lock mass) near where it is expected and
reads its position. :func:`find_peak_in_window` is that reading: the
tallest valid sample in ``expected ± half_width``, refined to the vertex of
the parabola through it and its neighbours (``peaks.refine.Parabolic``).
The map from the observed position to the calibrated axis is the caller's
(for NMR ppm, ``core.stats.monotone.LinearMap``); for a calibration from
many points see ``core.signal.alignment``.
"""

from __future__ import annotations

import torch

__all__ = ["find_peak_in_window"]


def find_peak_in_window(
    trace: torch.Tensor,
    axis: torch.Tensor,
    expected_position: float,
    search_half_width: float,
    *,
    refine: bool = True,
) -> float:
    """The axis position of the tallest point of ``trace [N]`` with
    ``|axis − expected_position| ≤ search_half_width``.

    With ``refine`` (default) it is the vertex of the parabola through that
    sample and its two neighbours, kept within half a sample of it; at the
    window's edge, or where the three are not concave, the sample's own
    position. ``axis`` may be ascending or descending. Raises
    ``ValueError`` when the window holds no finite sample."""
    from constellation.core.signal.peaks._types import Trace
    from constellation.core.signal.peaks.refine import Parabolic

    trace = trace.to(torch.float64)
    axis = axis.to(torch.float64)
    if trace.shape != axis.shape or trace.dim() != 1:
        raise ValueError(f"trace and axis must be 1-D of one length, got {tuple(trace.shape)} and {tuple(axis.shape)}")
    lo, hi = expected_position - search_half_width, expected_position + search_half_width
    inside = (axis >= lo) & (axis <= hi) & torch.isfinite(trace)
    if not bool(inside.any()):
        raise ValueError(
            f"Search window [{lo:.6g}, {hi:.6g}] contains no finite trace points; "
            f"the axis spans [{float(axis.min()):.6g}, {float(axis.max()):.6g}]."
        )
    idx = torch.nonzero(inside).squeeze(-1)
    order = torch.argsort(axis[idx])
    x, y = axis[idx][order], trace[idx][order]
    apex = int(torch.argmax(y))
    if not refine:
        return float(x[apex])
    window = Trace(y=y.unsqueeze(0), x=x.unsqueeze(0), valid=torch.ones(1, y.numel(), dtype=torch.bool),
                   count=torch.tensor([y.numel()]))  # fmt: skip
    a = torch.tensor([[apex]])
    vertex, _ = Parabolic()(window, a, a, a, window.valid)
    return float(vertex[0, 0])
