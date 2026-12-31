"""Baseline correction of an NMR spectrum, by any registered baseline stage.

The methods are ``core.signal.baseline``'s, through the peak-detection
stage registry (``core.signal.peaks.BASELINES``): ``arpls`` (no baseline
regions needed), ``whittaker`` and ``polynomial`` (through the
samples ``baseline_anchors`` finds), ``rolling_quantile``, ``opening``,
``snip`` (which count samples, so their ``window`` or ``iterations`` must
be given), or any stage registered later. :func:`subtract_baseline` fits
the chosen stage to the absorption-mode (real) spectrum, subtracts it from
the real part, and records the stage's ``identity()`` in the processing
history, so a baseline step is as reproducible as the steps before it.

**None is a default, because none can be trusted on a protein.** On 37 real
proton spectra of proteins in water (0.13 s acquired), the amide region
(6.2 to 10.2 ppm) kept this much of its area, measured against a straight
line between the empty stretches beside it (drawn between other parts of
them, the medians move by up to 7 points):

==============  ======  ============  ==================
Stage           Median  Range         Warned or refused
==============  ======  ============  ==================
``arpls``       1 %     0 to 34 %     37 of 37
``whittaker``   22 %    -47 to 95 %   0 of 37
``polynomial``  37 %    1 to 101 %    4 of 37 (refused)
==============  ======  ============  ==================

``cycles`` of 1 to 4 (``arpls``) or 2 and 4 (``whittaker``) did not mend
it, nor did a window wider than the default (250 Hz at this acquisition) of
500, 700 or 1,000 Hz: ``whittaker`` kept a median of 31, 38 and 9 %, warned
of once, and ``arpls`` 1 % at each. The lines overlap
into an envelope so smooth that ``baseline_anchors`` takes much of it (a
median of 42 % of the amide samples) for baseline. **Compare the corrected
spectrum with the uncorrected one before using any area from it**; a method
that holds on such spectra is issue #145. The figures below are from
simulated spectra, whose separate or random lines are kinder.

**Stiffness.** The penalized fits (``arpls``, ``whittaker``) take a stiffness
``lam`` by sample, whose effect changes with every zero-fill, so a stage
asked for by name gets it from the sweep instead: by default the curve
follows rolls of up to ``cycles = 8`` periods across the sweep width
(half their amplitude at 8, 94 % at 4). That is the shape of the usual
cause: an error in the FID's sample ``j`` is a sinusoid of ``j`` periods
across the sweep, and it is the first few samples that the receiver and
the pulse corrupt. Zero-filling adds points and leaves the periods alone.
The window in which the fits look for baseline samples is set the same way,
from the sweep and the points measured.

**What a line loses.** A curve that follows a baseline follows some of a
broad line too, and more of it the nearer the line is to the noise. On a
10 kHz sweep, zero-filled or not, a line on its own keeps, within ten widths
of it (the least and the most of 12 spectra each; ``--single`` below):

======  ==============  ============  ============  ============
Width   Stage           20x noise     100x noise    1000x noise
======  ==============  ============  ============  ============
10 Hz   ``arpls``       98 to 106 %   98 to 99 %    99 %
10 Hz   ``whittaker``   94 to 100 %   98 %          99 %
20 Hz   ``arpls``       93 to 98 %    96 %          98 %
20 Hz   ``whittaker``   90 to 95 %    94 to 95 %    97 %
40 Hz   ``arpls``       86 to 88 %    91 to 92 %    97 %
40 Hz   ``whittaker``   80 to 84 %    87 to 89 %    93 to 94 %
======  ==============  ============  ============  ============

Broader lines need fewer ``cycles``.

**Crowded spectra.** On synthetic protein-like spectra (300 to 3,000 lines
of 10 to 20 Hz over 10 of 12.5 to 16 ppm at 600 MHz, acquired for 0.25 to
4 s; ``scripts/bench-nmr-baseline.py``, 225 spectra at each noise level),
``arpls`` keeps 70 to 97 % of the area and ``"whittaker"`` 76 to 98 % when
the lines are on average 10 or 30 times the noise. Part of what is lost is
the overlap of the lines' tails, which no sample shows apart from a baseline.
``arpls`` starts from the samples that look like baseline: from every sample
alike, as published, it kept as little as 9 %. **Lines only about three times
the noise are taken for noise in part, and either stage can lose most of
them:** ``arpls`` kept 20 to 93 % there and ``"whittaker"`` 18 to 104 %,
mostly without a warning. Do not integrate a crowd that weak after an
automatic baseline.

**Weak crowds of broad lines need a wider window.** Baseline samples are
looked for in a window 60 Hz wide, or 32 measured points if that is wider (on sweeps under 3 kHz a fiftieth of the
sweep, and at least 20 Hz), and where it is under three line widths the tops
of a weak crowd can pass for baseline. Of 500 to 1,000 lines of 40 or 60 Hz
on a sweep of 8.4 kHz, ten times the noise, ``arpls`` kept as little as 6 %
of the area on some spectra and ``"whittaker"`` nothing, the latter mostly
**without a warning**. With ``window=`` (in samples, odd) three line widths
wide they kept 73 to 90 % and 84 to 93 % (20 spectra of each kind). On a sweep
of 1 to 2 kHz such crowds are not kept well by either: of lines of 10 to
20 Hz, ``arpls`` keeps 43 to 82 % and ``"whittaker"`` 70 to 92 % at best, with
a window of 60 Hz.

``"polynomial"`` is refused where its baseline samples do
not hold it across the sweep.

**A roll too quick for the curve** (100 times the noise at 3 cycles across
the sweep, with the default ``cycles``) makes ``arpls`` run away: it ends as
a straight line far below the spectrum. A fitted baseline that misses the
samples that look like plain noise is warned of; give more ``cycles``. (In a
simulated spectrum without noise any distance is over the noise, so a good
baseline can be warned of too.)

**Lines of both signs.** ``arpls`` takes everything below its curve for
baseline. In a spectrum with negative lines (DEPT, APT, NOE differences) it
loses part of their area and of the positive ones' too, so
:func:`subtract_baseline` warns when it sees lines below the curve, and logs
how many samples they cover. It cannot see them all: one so broad that the
curve follows it down (hundreds of Hz), or under 1e-3 of the tallest line,
passes without a warning. ``"whittaker"`` treats both signs alike. It
takes more of a broad line's tails than ``arpls`` does, though (the table
above), being fitted to every sample that is not visibly on a line.

The imaginary part is left as it is: a baseline is fitted to the
absorption spectrum after phasing, and the dispersion part no longer
pairs with it.
"""

from __future__ import annotations

import math
import warnings

import pyarrow as pa
import torch

from constellation.core.validate import finite
from constellation.nmr.io.schemas import (
    acquisition_value,
    fid_shape,
    fid_to_complex,
    log_step,
    noise_segment,
    points_acquired,
    replace_fid_data,
    require_domain,
)


#: Periods across the sweep width that the default stiffness half keeps.
DEFAULT_CYCLES = 8.0
#: The window ``baseline_anchors`` judges the noise in, for the stages that
#: are fitted through its samples: at least this wide, in Hz (a few broad
#: lines: at one line's width, 20 Hz, the stretches between the tops of
#: crowded lines passed for baseline), and at least this many measured points
#: (enough to tell the spread of noise by).
_ANCHOR_HZ, _ANCHOR_POINTS = 60.0, 32
#: On a sweep narrower than 3 kHz that width is this share of it, down to the
#: other in Hz: a roll spreads a window that is several percent of the sweep,
#: and at 1 % the tops of a crowd of 20 Hz lines passed for baseline.
_ANCHOR_SHARE, _ANCHOR_LEAST_HZ = 0.02, 20.0
#: The spread that window may have, in noise sigmas.
_ANCHOR_K = 1.5
#: Parameters that count samples, of the stages that have no default here.
_BY_SAMPLE = ("window", "iterations")
#: Samples this many noise sigmas under an arPLS baseline are a line.
_BELOW_SIGMA = 8.0
#: How far from a baseline the samples that look like noise may lie, by
#: their median, in noise sigmas (0.67 where it runs through them).
_MISS_SIGMA = 1.0
#: Beside no noise at all, the share of the tallest point that is no miss.
_FLOOR = 1e-8
#: The stages that run through the noise. The others follow its lower edge or
#: a quantile, and lie off its middle by design.
_FITS = ("arpls", "whittaker", "polynomial")


def subtract_baseline(table: pa.Table, stage, *, cycles: float | None = None, **parameters) -> pa.Table:
    """The spectrum less a baseline of its real part.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` holding a phased spectrum (frequency domain).
    stage : str or Stage
        A ``core.signal.peaks.BASELINES`` stage, or its name, made with
        ``parameters`` (e.g. ``subtract_baseline(t, "arpls", lam=1e6)``).
        There is no default: ``arpls``, ``whittaker`` and ``polynomial``
        lose the area of real protein spectra, and the others have not been
        tried on them (module docstring).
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
        When ``arpls`` leaves lines below the baseline, when a fitted
        baseline misses the samples that look like noise, and when ``arpls``
        stops before it has settled.
    """
    import dataclasses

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
            parameters = {"window": 2 * half + 1, "min_width": max(1, math.ceil(half * 0.625)), "k": _ANCHOR_K, **parameters}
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
        params["samples_below"] = below = _samples_below(real - base, noise_segment(table))
        if below:
            warnings.warn(
                f"{below} samples lie more than {_BELOW_SIGMA:g} times the noise below the arPLS baseline: lines of "
                "both signs, a phase error, the ripple of a truncated FID, or crowded lines that it runs through. "
                'arPLS biases the areas of such a spectrum. For lines of both signs, stage="whittaker" treats them '
                "alike; no stage is safe on crowded lines: compare with the uncorrected spectrum.",
                stacklevel=2,
            )
    if stage.name in _FITS:
        params["misses_baseline"] = misses = _misses_baseline(table, real - base)
        if misses:
            warnings.warn(
                f"the {stage.name} baseline misses the parts of this spectrum that look like plain noise. It bends "
                "faster than the curve can follow (give more cycles=), or lines crowd most of the sweep and it runs "
                "through them (no stage is safe there: compare with the uncorrected spectrum), or the ripple "
                "of an FID cut off before it decayed is taken for noise.",
                stacklevel=2,
            )
    corrected = torch.complex(spectrum.real - base.reshape(spectrum.shape), spectrum.imag)
    out = replace_fid_data(table, corrected)
    return log_step(out, "baseline.subtract_baseline", **params)


def _anchor_half_window(table: pa.Table) -> int:
    """Samples each side of the window ``baseline_anchors`` judges: from the
    sweep and the points measured (``x.nmr.points_acquired``, which a
    zero-fill stamps), so that it covers the same Hz and the same measured
    points however far the FID was zero-filled; at most an eighth of the
    spectrum, for an FID of under 256 points."""
    n = fid_shape(table)[-1]
    sweep = acquisition_value(table, "x.nmr.sw_hz")
    hz = min(_ANCHOR_HZ, max(_ANCHOR_LEAST_HZ, _ANCHOR_SHARE * sweep))
    half = round(0.5 * max(_ANCHOR_POINTS * n / points_acquired(table), hz * n / sweep))
    # Eight windows to a row, or its noise has too few segments to compare.
    return max(1, min(half, (n // 8 - 1) // 2))


def _misses_baseline(table: pa.Table, residual: torch.Tensor) -> bool:
    """Whether a baseline misses a row's plain noise: the samples of
    ``residual [R, N]`` that look like baseline lie, by their median, further
    from it than ``_MISS_SIGMA`` (0.67 where it runs through them), or there
    are none to say."""
    from constellation.core.signal.baseline import baseline_anchors
    from constellation.core.signal.noise import segment_sd

    half = _anchor_half_window(table)
    plain = baseline_anchors(residual, window=2 * half + 1, k=_ANCHOR_K, min_width=max(1, math.ceil(half * 0.625)))
    off = torch.nanmedian(torch.where(plain, residual.abs(), torch.full_like(residual, float("nan"))), dim=-1).values
    limit = _MISS_SIGMA * segment_sd(residual, min_samples=noise_segment(table)) + _FLOOR * residual.abs().amax(-1)
    return not bool((off <= limit).all())


def _samples_below(residual: torch.Tensor, min_samples: int = 66) -> int:
    """Samples of ``residual [R, N]`` that lie under a baseline of 0 by more
    than its noise can. The noise is the residual's own (``segment_sd``),
    with a floor of 1e-3 of the row's tallest point, for a spectrum
    without noise. The ripple of an FID cut off before it decayed can pass
    both."""
    from constellation.core.signal.noise import segment_sd

    limit = (_BELOW_SIGMA * segment_sd(residual, min_samples=min_samples)).clamp(min=0) + 1e-3 * residual.abs().amax(-1)
    return int((residual < -limit.unsqueeze(-1)).sum())


__all__ = ["DEFAULT_CYCLES", "subtract_baseline"]
