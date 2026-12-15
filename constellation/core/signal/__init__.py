"""Heuristic 1D-trace operations, sorted-axis matching and monotone alignment.

`core.signal` ships operations that act on a single 1D trace (intensity-vs-x)
and are not modality-specific. Per the project-wide import DAG, `signal` sits
between `stats` and `structure`; it is torch-native and imports `core.stats`
only for ppm/Da conversions (and, later, `Parametric` peak fits).

Residents:
    baseline      polynomial, spline, arpls (peak-aware penalized LS)
    calibration   find_peak_in_window, linear_axis_calibration
    windows       sine_bell + DSP standards (hann/hamming/blackman/tukey)
    phase         PhaseFold / WindowPhase — the phase of one periodic
                  component of a signal on a continuous axis (the m/z
                  axis's generic core, `massspec.mz_axis`)
    phase_correction
                  apply_polynomial_phase (arbitrary order; NMR's 0+1 is
                  the special case [c0, c1])
    matching      the tolerance-gated matching kernel shared by MS
                  chromatogram extraction, peak annotation, and search
    decimate      M4 trace decimation for drawing
    modal_path    monotone paths through the mode of a gridded density
                  (EncyclopeDIA's greedy walk and a globally optimal
                  dynamic-programming path)
    alignment     monotone alignment of one axis onto another through
                  their joint density (the retention-time alignment's
                  generic core)

Top-level export:
    apodize(trace, window)  — the canonical name for the multiply-trace-by-
                              window operation. One line, but named at the
                              package root so the call site reads identically
                              across NMR apodization, future chromatography
                              prefiltering, and anywhere else windowing
                              applies.

Modality-specific wrappers (NMR-conventional Hz parametrization, ppm
referencing, degrees-vs-radians phase, etc.) live in the corresponding
domain module (`constellation.nmr.processing.*`) and compose these
primitives. Smoothing / prominence peak-picking land here as they are ported.

Batched, masked trace operations (2026-11-11; rows of ``[..., N]`` with a
validity mask, irregular axes allowed): ``smooth`` (moving average,
Gaussian, an exact masked Savitzky–Golay), ``baseline`` (rolling quantile,
morphological opening, SNIP), ``noise`` (robust MADs), ``consensus``
(several traces made one), ``interpolate`` (brackets and per-row
interpolation), and ``peaks``, peak detection as interchangeable stages
composed by a ``PeakPicker`` (``docs/plans/peak-detection.md``).
Torch-native; imports ``core.stats`` for ppm/Da conversions and peak forms,
and ``core.optim`` for fits.
"""

from __future__ import annotations

import torch

from constellation.core.signal.baseline import opening, rolling_quantile, snip
from constellation.core.signal.consensus import collapse
from constellation.core.signal.interpolate import Bracket, bracket, interp_rows
from constellation.core.signal.noise import diff_mad, residual_mad, rolling_mad
from constellation.core.signal.smooth import gaussian, moving_average, savitzky_golay
from constellation.core.signal.alignment import (
    GlobalPathOptions,
    GreedyOptions,
    MonotoneAlignment,
    RefineOptions,
    fit_monotone_alignment,
    quantile_band,
    theil_sen,
)
from constellation.core.signal.baseline import (
    arpls,
    detect_baseline_regions,
    polynomial,
    spline,
)
from constellation.core.signal.calibration import (
    find_peak_in_window,
    linear_axis_calibration,
)
from constellation.core.signal.decimate import decimate_trace
from constellation.core.signal.matching import (
    bounds_within_tolerance,
    nearest_within_tolerance,
    tolerance_window,
)
from constellation.core.signal.modal_path import PathPosterior, greedy_walk, monotone_path
from constellation.core.signal.phase import PhaseFold, WindowPhase
from constellation.core.signal.phase_correction import apply_polynomial_phase
from constellation.core.signal.windows import blackman, hamming, hann, sine_bell, tukey


def apodize(trace: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Multiply a 1D trace by a window function.

    The window is cast to the trace's dtype before multiplying, so a
    real-valued window can be applied to a complex-valued trace
    (multiplies both real and imaginary parts identically).

    Parameters
    ----------
    trace : torch.Tensor
        1D signal (real or complex).
    window : torch.Tensor
        Real-valued window function, same length as `trace`.

    Returns
    -------
    torch.Tensor
        Apodized trace, same shape and dtype as `trace`.
    """
    return trace * window.to(trace.dtype)


__all__ = [
    "apodize",
    # baseline
    "arpls",
    "detect_baseline_regions",
    "polynomial",
    "spline",
    # calibration
    "find_peak_in_window",
    "linear_axis_calibration",
    # phase
    "PhaseFold",
    "WindowPhase",
    # phase_correction
    "apply_polynomial_phase",
    # windows
    "blackman",
    "hamming",
    "hann",
    "sine_bell",
    "tukey",
    # decimate
    "decimate_trace",
    # matching
    "nearest_within_tolerance",
    "bounds_within_tolerance",
    "tolerance_window",
    # modal_path
    "greedy_walk",
    "monotone_path",
    "PathPosterior",
    # alignment
    "fit_monotone_alignment",
    "MonotoneAlignment",
    "GreedyOptions",
    "GlobalPathOptions",
    "RefineOptions",
    "quantile_band",
    "theil_sen",
    "moving_average",
    "gaussian",
    "savitzky_golay",
    "rolling_quantile",
    "opening",
    "snip",
    "diff_mad",
    "residual_mad",
    "rolling_mad",
    "collapse",
    "bracket",
    "Bracket",
    "interp_rows",
]
