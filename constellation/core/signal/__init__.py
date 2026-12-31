"""Heuristic 1D-trace operations, sorted-axis matching and monotone alignment.

Residents: the tolerance-gated matching kernel (``matching``) shared by MS
chromatogram extraction, peak annotation, and search; M4 trace
decimation for drawing (``decimate``); monotone paths through the mode
of a gridded density (``modal_path``: EncyclopeDIA's greedy walk and a
globally optimal dynamic-programming path); and monotone alignment of
one axis onto another through their joint density (``alignment``), the
retention-time alignment's generic core; the phase of one periodic
component of a signal (``phase``), the m/z axis's generic core; a
polynomial phase applied to a complex signal (``phase_correction``, NMR's
zero- and first-order phase); window shapes and ``apodize``
(``windows``); and the apex of the tallest peak in a window, where a
calibrant is (``calibration``).

Batched, masked trace operations (2026-11-11; rows of ``[..., N]`` with a
validity mask, irregular axes allowed): ``smooth`` (moving average,
Gaussian, an exact masked Savitzky–Golay), ``baseline`` (rolling quantile,
morphological opening, SNIP; polynomial, Whittaker and arPLS fits, and
the samples that look like baseline), ``noise`` (robust MADs), ``consensus``
(several traces made one), ``interpolate`` (brackets and per-row
interpolation), and ``peaks``, peak detection as interchangeable stages
composed by a ``PeakPicker`` (``docs/plans/peak-detection.md``).
The tensors of one call are on one device (torch raises where they meet),
and so is the result; the monotone alignment and ``PhaseFold`` compute on
the CPU and take any. CPU and CUDA agree to round-off, a shape
fitted to noise less well. Where samples tie exactly (ion counts, once
smoothed), round-off decides which of them is a peak's apex or bounds it, so
those can differ between devices, as they do on one device when the input
moves by its last bit.
Torch-native; imports ``core.stats`` for ppm/Da conversions and peak forms,
and ``core.optim`` for fits.
"""

from __future__ import annotations

from constellation.core.signal.baseline import (
    arpls,
    baseline_anchors,
    opening,
    rolling_quantile,
    snip,
    stiffness_for_gaps,
    stiffness_for_period,
    whittaker,
)
from constellation.core.signal.consensus import collapse
from constellation.core.signal.interpolate import Bracket, bracket, interp_rows
from constellation.core.signal.noise import diff_mad, residual_mad, rolling_mad, segment_sd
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
from constellation.core.signal.calibration import find_peak_in_window
from constellation.core.signal.decimate import decimate_trace
from constellation.core.signal.matching import (
    bounds_within_tolerance,
    nearest_within_tolerance,
    tolerance_window,
)
from constellation.core.signal.modal_path import PathPosterior, greedy_walk, monotone_path
from constellation.core.signal.phase import PhaseFold, WindowPhase
from constellation.core.signal.phase_correction import apply_polynomial_phase
from constellation.core.signal.windows import apodize, sine_bell, tukey

__all__ = [
    "decimate_trace",
    "nearest_within_tolerance",
    "bounds_within_tolerance",
    "tolerance_window",
    "greedy_walk",
    "monotone_path",
    "PathPosterior",
    "fit_monotone_alignment",
    "MonotoneAlignment",
    "GreedyOptions",
    "GlobalPathOptions",
    "RefineOptions",
    "quantile_band",
    "theil_sen",
    "PhaseFold",
    "WindowPhase",
    "moving_average",
    "gaussian",
    "savitzky_golay",
    "rolling_quantile",
    "opening",
    "snip",
    "arpls",
    "whittaker",
    "baseline_anchors",
    "stiffness_for_gaps",
    "stiffness_for_period",
    "find_peak_in_window",
    "apply_polynomial_phase",
    "apodize",
    "sine_bell",
    "tukey",
    "diff_mad",
    "segment_sd",
    "residual_mad",
    "rolling_mad",
    "collapse",
    "bracket",
    "Bracket",
    "interp_rows",
]
