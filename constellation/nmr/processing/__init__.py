"""NMR-specific processing wrappers.

Thin layer over :mod:`constellation.core.signal` that converts
NMR-conventional parameters (Hz line-broadening, dwell-time spacing,
degrees-of-phase, ppm) into the natural units of the core primitives and
stamps NMR metadata on the resulting Arrow tables. Each step records
itself in ``x.nmr.processing_history`` and refuses data in the wrong
domain (a time-domain step on a spectrum, or the reverse).

Each wrapper takes an ``NMR_FID_TABLE``-shaped table in and returns
an ``NMR_FID_TABLE`` out. Per-axis FT state lives in the
``x.nmr.axis_domain`` metadata key: the FFT transitions ``"time"`` →
``"freq"`` on the relevant axis, other operations preserve it.

Modules:
    digital_filter  remove_digital_filter — discards the Bruker AVANCE
                    digital filter's group delay (run first on Bruker data)
    apodization     em, gaussian, sine_bell — window-based FID weighting
    zerofill        zero-fill before FFT — interpolates the frequency axis
    fourier         fft / ifft with the first-point correction
    phase           ph0 + ph1 phase correction in degrees (NMR convention)
    baseline        subtract_baseline — any registered baseline stage
    reference       SOLVENT_PPM (¹H) + set_ppm_scale + hz_axis / ppm_map / ppm_axis
"""

from __future__ import annotations

from constellation.nmr.processing import (  # noqa: F401
    apodization,
    baseline,
    digital_filter,
    fourier,
    phase,
    reference,
    zerofill,
)

__all__ = [
    "apodization",
    "baseline",
    "digital_filter",
    "fourier",
    "phase",
    "reference",
    "zerofill",
]
