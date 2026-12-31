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
    """The axis position of the peak of ``trace [N]`` whose apex is the
    tallest point with ``|axis − expected_position| ≤ search_half_width``.

    With ``refine`` (default) it is the vertex of the parabola through that
    sample and its two neighbours, kept within half a sample of it; else the
    sample's own position. ``axis`` may be ascending or descending. Raises
    ``ValueError`` when the window holds no finite sample, and when its
    tallest one is not the top of a peak: the trace goes on rising past the
    window's edge (the flank of a line outside it), ends there, or is flat
    out to the window's edge or up to a rise. The edge itself used to be
    returned, a calibration to nothing. A peak with a flat top (a clipped
    line) is read at the top's middle."""
    from constellation.core.signal.peaks._types import Trace
    from constellation.core.signal.peaks.refine import Parabolic
    from constellation.core.validate import finite

    if trace.is_complex():
        raise TypeError("a peak is found in a real trace; pass the real part or the magnitude")
    trace = trace.to(torch.float64)
    axis = axis.to(torch.float64)
    if trace.shape != axis.shape or trace.dim() != 1:
        raise ValueError(f"trace and axis must be 1-D of one length, got {tuple(trace.shape)} and {tuple(axis.shape)}")
    expected_position = finite("expected_position", expected_position)
    search_half_width = finite("search_half_width", search_half_width, above=0)
    lo, hi = expected_position - search_half_width, expected_position + search_half_width
    inside = (axis >= lo) & (axis <= hi) & torch.isfinite(trace)
    if not bool(inside.any()):
        raise ValueError(
            f"Search window [{lo:.6g}, {hi:.6g}] contains no finite trace points; "
            f"the axis spans [{float(axis.min()):.6g}, {float(axis.max()):.6g}]."
        )
    # Every finite sample, by position: the apex is judged and refined with
    # its neighbours in the trace, inside the window or not.
    idx = torch.nonzero(torch.isfinite(trace)).squeeze(-1)
    idx = idx[torch.argsort(axis[idx])]
    x, y = axis[idx], trace[idx]
    apex = int(torch.argmax(torch.where(inside[idx], y, torch.full_like(y, float("-inf")))))
    top, last = float(y[apex]), y.numel() - 1
    # The samples level with it, whichever of them argmax gave: a peak's top
    # falls away on both sides, and lies wholly inside the window.
    first = end = apex
    while first > 0 and float(y[first - 1]) == top:
        first -= 1
    while end < last and float(y[end + 1]) == top:
        end += 1
    peak = first > 0 and end < last and float(y[first - 1]) < top and float(y[end + 1]) < top
    if not peak or not bool(inside[idx][first] & inside[idx][end]):
        raise ValueError(
            f"no peak in the window [{lo:.6g}, {hi:.6g}]: its tallest point, at {float(x[apex]):.6g}, is not a local "
            "maximum (the trace is flat there, ends there, or rises to a line outside the window). "
            "Check the expected position and the phase, or change the window."
        )
    apex = (first + end) // 2
    if not refine:
        return float(x[apex])
    if end - first >= 2:  # flat over three samples or more: no vertex to find
        return 0.5 * (float(x[first]) + float(x[end]))
    ok = torch.ones(1, y.numel(), dtype=torch.bool, device=y.device)
    window = Trace(y=y.unsqueeze(0), x=x.unsqueeze(0), valid=ok, count=torch.tensor([y.numel()], device=y.device))
    a = torch.tensor([[apex]], device=y.device)
    vertex, _ = Parabolic()(window, a, a, a, torch.ones_like(a, dtype=torch.bool))
    return float(vertex[0, 0])
