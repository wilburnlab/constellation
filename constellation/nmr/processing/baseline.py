"""Baseline correction of an NMR spectrum, by any registered baseline stage.

The methods are ``core.signal.baseline``'s, through the peak-detection
stage registry (``core.signal.peaks.BASELINES``): ``arpls`` (the default;
no baseline regions needed), ``whittaker`` and ``polynomial`` (through the
samples ``baseline_anchors`` finds), ``rolling_quantile``, ``opening``,
``snip``, or any stage registered later. :func:`subtract_baseline` fits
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
one 20 Hz wide (the per-sample default it replaced kept 85 % and 73 %, and
less after a zero-fill). Broader lines need fewer ``cycles``.

**Lines of both signs.** ``arpls`` takes everything below its curve for
baseline. In a spectrum with negative lines (DEPT, APT, NOE differences) it
loses part of their area and of the positive ones' too, so
:func:`subtract_baseline` warns when it sees lines below the curve, and logs
how many samples they cover; ``"whittaker"`` treats both signs alike. It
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

from constellation.core.validate import finite
from constellation.nmr.io.schemas import fid_shape, fid_to_complex, log_step, replace_fid_data, require_domain


#: Periods across the sweep width that the default stiffness half keeps.
DEFAULT_CYCLES = 8.0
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
        docstring). Not with a ``lam`` of your own.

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

    from constellation.core.signal.baseline import stiffness_for_period
    from constellation.core.signal.peaks.stages import BASELINES, Stage, make_stage

    require_domain(table, "freq", "baseline.subtract_baseline")
    if isinstance(stage, str):
        takes_lam = stage in BASELINES and "lam" in {f.name for f in dataclasses.fields(BASELINES[stage])}
        if cycles is not None and (not takes_lam or "lam" in parameters):
            raise ValueError(f"cycles sets the lam of a stage that takes one, not beside a lam given ({stage!r})")
        if takes_lam and "lam" not in parameters:
            cycles = finite("cycles", DEFAULT_CYCLES if cycles is None else cycles, above=0)
            parameters["lam"] = stiffness_for_period(fid_shape(table)[-1] / cycles)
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
