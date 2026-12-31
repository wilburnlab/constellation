"""Baseline correction of an NMR spectrum, by any registered baseline stage.

The methods are ``core.signal.baseline``'s, through the peak-detection
stage registry (``core.signal.peaks.BASELINES``): ``arpls`` (the default;
no baseline regions needed), ``whittaker`` and ``polynomial`` (through the
samples ``baseline_anchors`` finds), ``rolling_quantile``, ``opening``,
``snip`` (which count samples, so their ``window`` or ``iterations`` must
be given), or any stage registered later. :func:`subtract_baseline` fits
the chosen stage to the absorption-mode (real) spectrum, subtracts it from
the real part, and records the stage's ``identity()`` in the processing
history, so a baseline step is as reproducible as the steps before it.

**Stiffness.** The penalized fits (``arpls``, ``whittaker``) take a stiffness
``lam`` by sample, whose effect changes with every zero-fill, so a stage
asked for by name gets it from the sweep instead: by default the curve
follows rolls of up to ``cycles = 8`` periods across the sweep width
(half their amplitude at 8, 94 % at 4). That is the shape of the usual
cause: an error in the FID's sample ``j`` is a sinusoid of ``j`` periods
across the sweep, and it is the first few samples that the receiver and
the pulse corrupt. Zero-filling adds points and leaves the periods alone. On
a 10 kHz sweep it keeps 99 % of the area of a line 10 Hz wide and 97 % of
one 20 Hz wide, however far the FID was zero-filled (a stiffness fixed by
sample loses more with each fill). Broader lines need fewer ``cycles``.
The window in which ``whittaker`` and ``polynomial`` look for baseline
samples is set the same way, from the sweep and the points measured.

**Lines of both signs.** ``arpls`` takes everything below its curve for
baseline. In a spectrum with negative lines (DEPT, APT, NOE differences) it
loses part of their area and of the positive ones' too, so
:func:`subtract_baseline` warns when it sees lines below the curve, and logs
how many samples they cover. It cannot see them all: one so broad that the
curve follows it down (hundreds of Hz), or under 1e-3 of the tallest line,
passes without a warning. ``"whittaker"`` treats both signs alike. It
takes more of a broad line's tails than ``arpls`` does, though (it keeps
92 % of a 20 Hz line), being fitted to every sample that is not visibly on
a line.

The imaginary part is left as it is: a baseline is fitted to the
absorption spectrum after phasing, and the dispersion part no longer
pairs with it.
"""

from __future__ import annotations

import warnings

import pyarrow as pa
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.core.validate import finite, integral
from constellation.nmr.io.schemas import (
    acquisition_value,
    fid_shape,
    fid_to_complex,
    log_step,
    replace_fid_data,
    require_domain,
)


#: Periods across the sweep width that the default stiffness half keeps.
DEFAULT_CYCLES = 8.0
#: The window ``baseline_anchors`` judges the noise in, for the stages that
#: are fitted through its samples: at least this wide, in Hz (about a broad
#: line), and at least this many measured points (enough to tell the
#: spread of noise by).
_ANCHOR_HZ, _ANCHOR_POINTS = 20.0, 32
#: Parameters that count samples, of the stages that have no default here.
_BY_SAMPLE = ("window", "iterations")
#: Samples this many noise sigmas under an arPLS baseline are a line.
_BELOW_SIGMA = 8.0


def subtract_baseline(table: pa.Table, stage="arpls", *, cycles: float | None = None, **parameters) -> pa.Table:
    """The spectrum less a baseline of its real part.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` holding a phased spectrum (frequency domain).
    stage : str or Stage
        A ``core.signal.peaks.BASELINES`` stage, or its name, made with
        ``parameters`` (e.g. ``subtract_baseline(t, "arpls", lam=1e6)``).
    cycles : float, optional
        For a stage named that takes ``lam``: how many periods across the
        sweep width the curve follows at half amplitude (default 8; module
        docstring), at most half the spectrum's points. Not with a ``lam`` of
        your own.

    Returns
    -------
    pa.Table
        The corrected spectrum, the stage's identity logged as
        ``baseline.subtract_baseline`` (with the ``lam`` that ``cycles``
        gave).

    Warns
    -----
    UserWarning
        When ``arpls`` leaves lines below the baseline (module docstring).
    """
    import dataclasses
    import math

    from constellation.core.signal.baseline import stiffness_for_period
    from constellation.core.signal.peaks.stages import BASELINES, Stage, make_stage

    require_domain(table, "freq", "baseline.subtract_baseline")
    if isinstance(stage, str):
        fields = {f.name for f in dataclasses.fields(BASELINES[stage])} if stage in BASELINES else set()
        takes_lam = "lam" in fields
        if cycles is not None and (not takes_lam or "lam" in parameters):
            raise ValueError(f"cycles sets the lam of a stage that takes one, not beside a lam given ({stage!r})")
        if takes_lam and "lam" not in parameters:
            n = fid_shape(table)[-1]
            cycles = finite("cycles", DEFAULT_CYCLES if cycles is None else cycles, above=0, hi=n / 2)
            parameters["lam"] = stiffness_for_period(n / cycles)
        if "min_width" in fields:  # fitted through baseline_anchors
            half = _anchor_half_window(table)
            parameters = {"window": 2 * half + 1, "min_width": max(1, math.ceil(half * 0.625)), **parameters}
        elif missing := [name for name in _BY_SAMPLE if name in fields and name not in parameters]:
            raise ValueError(
                f"{stage!r} counts samples, whose width in Hz changes with every zero-fill: give {missing[0]}= "
                "for this spectrum (many times a line's width)"
            )
        stage = make_stage("baseline", stage, **parameters)
    elif parameters or cycles is not None:
        raise ValueError("parameters are given to a stage by name; a Stage carries its own")
    if not isinstance(stage, Stage) or stage.kind != "baseline":
        raise ValueError(f"not a baseline stage: {stage!r}")

    spectrum = fid_to_complex(table)
    real = spectrum.real.reshape(-1, spectrum.shape[-1])
    base = stage(real, torch.isfinite(real))
    if bool(torch.isnan(base).any()):
        raise ValueError(f"the {stage.name} baseline is undefined at some samples; see its documentation")
    params = {"stage": stage.identity()}
    if stage.name == "arpls":
        params["samples_below"] = below = _samples_below(real - base)
        if below:
            warnings.warn(
                f"{below} samples lie more than {_BELOW_SIGMA:g} times the noise below the arPLS baseline: lines of "
                "both signs, a phase error, or the ripple of a truncated FID. arPLS biases the areas of such a "
                'spectrum; stage="whittaker" treats both signs alike.',
                stacklevel=2,
            )
    corrected = torch.complex(spectrum.real - base.reshape(spectrum.shape), spectrum.imag)
    out = replace_fid_data(table, corrected)
    return log_step(out, "baseline.subtract_baseline", **params)


def _anchor_half_window(table: pa.Table) -> int:
    """Samples each side of the window ``baseline_anchors`` judges: from the
    sweep and the points measured (``x.nmr.points_acquired``, which a
    zero-fill stamps), so that it covers the same Hz and the same measured
    points however far the FID was zero-filled."""
    n = fid_shape(table)[-1]
    recorded = unpack_metadata(table.schema.metadata).get("x.nmr.points_acquired", n)
    acquired = min(n, integral("x.nmr.points_acquired", recorded, lo=1))
    hz_per_sample = acquisition_value(table, "x.nmr.sw_hz") / n
    return round(0.5 * max(_ANCHOR_POINTS * n / acquired, _ANCHOR_HZ / hz_per_sample))


def _samples_below(residual: torch.Tensor) -> int:
    """Samples of ``residual [R, N]`` that lie under a baseline of 0 by more
    than its noise can. The noise is the residual's own (``segment_sd``),
    with a floor of 1e-3 of the row's tallest point, for a spectrum
    without noise. The ripple of an FID cut off before it decayed can pass
    both."""
    from constellation.core.signal.noise import segment_sd

    limit = (_BELOW_SIGMA * segment_sd(residual)).clamp(min=0) + 1e-3 * residual.abs().amax(-1)
    return int((residual < -limit.unsqueeze(-1)).sum())


__all__ = ["DEFAULT_CYCLES", "subtract_baseline"]
