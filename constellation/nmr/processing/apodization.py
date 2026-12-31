"""NMR-conventional apodization wrappers.

Each function takes an ``NMR_FID_TABLE`` in the time domain, its digital
filter delay removed (``digital_filter.remove_digital_filter``; a window
applied before would land ``GRPDLY`` samples out of place), and returns
one, the FID multiplied by a window along the direct dimension
(:func:`constellation.core.signal.apodize`). The sine bell is
:func:`constellation.core.signal.windows.sine_bell`; ``em`` and
``gaussian`` are built here, because their parameters are NMR's: line
broadenings in Hz on the time axis ``t = i / sw_hz``.

Mathematical content:

    em(lb)              w(t) = exp(-π·lb·t)
                        FT-dual: Lorentzian of FWHM lb Hz (TopSpin's EM,
                        NMRPipe's EM)
    gaussian(lb, gb)    w(t) = exp(-π·lb·t) · exp(-(π·gb·t)² / (4·ln 2))
                        FT-dual: convolution of a Lorentzian (from lb)
                        and a Gaussian of FWHM gb in frequency
    sine_bell(off,end,power)
                        w[i] = sin(off·π + i/(N-1)·(end-off)·π) ^ power
                        purely geometric window — no distribution kin

Apodization works on the direct dimension only in the 1D-port phase.
For 2D and higher, separate apodization passes apply to the indirect
dimensions; that lands when the 2D reader does.
"""

from __future__ import annotations

import math

import pyarrow as pa
import torch

from constellation.core.signal.windows import apodize as _apodize
from constellation.core.signal.windows import sine_bell as _sine_bell_window
from constellation.core.validate import finite, integral
from constellation.nmr.io.schemas import (
    acquisition_value,
    fid_shape,
    fid_to_complex,
    log_step,
    replace_fid_data,
    require_domain,
)
from constellation.nmr.processing.digital_filter import require_filter_removed


def _time_axis_seconds(table: pa.Table) -> torch.Tensor:
    """Reconstruct the direct-dimension time axis from table metadata.

    ``t[i] = i / sw_hz`` for ``i = 0..N-1`` where N is the direct
    dimension size (``x.nmr.shape[-1]``) and ``sw_hz`` is the direct
    sweep width.
    """
    n_direct = fid_shape(table)[-1]
    dwell_s = 1.0 / acquisition_value(table, "x.nmr.sw_hz")
    return torch.arange(n_direct, dtype=torch.float64) * dwell_s


def em(table: pa.Table, lb: float) -> pa.Table:
    """Exponential-multiplication apodization.

    Multiplies the time-domain FID by ``exp(-π·lb·t)``, broadening
    spectral lineshapes via Fourier duality (the FT of an exponential
    decay is a Lorentzian; the FT-dual of multiplying by an exponential
    in time is convolving with a Lorentzian in frequency). ``lb`` is
    that Lorentzian's full width at half maximum in Hz: ``lb = 1.0``
    widens every line by 1 Hz (TopSpin's and NMRPipe's convention).

    Positive ``lb`` broadens (sacrifices resolution for SNR by
    down-weighting the noisy tail of the FID); negative ``lb`` sharpens
    (resolution enhancement, amplifies noise).

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` carrying the time-domain FID and metadata.
    lb : float
        Line-broadening parameter in Hz. Default for protein 1D ¹H is
        typically 0.3 - 1.0 Hz.

    Returns
    -------
    pa.Table
        Apodized FID, same schema and metadata (shape unchanged).
    """
    lb = finite("lb", lb)
    require_domain(table, "time", "apodization.em")
    require_filter_removed(table, "apodization.em")
    t = _time_axis_seconds(table)
    window = torch.exp(-torch.pi * lb * t)
    fid = fid_to_complex(table)
    out = replace_fid_data(table, _apodize(fid, window))
    return log_step(out, "apodization.em", lb=lb)


def gaussian(table: pa.Table, lb: float, gb: float) -> pa.Table:
    """Combined exponential + Gaussian apodization (resolution enhancement).

    Window: ``exp(-π·lb·t) · exp(-(π·gb·t)² / (4·ln 2))``.

    The exponential term is the same as :func:`em` and is typically
    used with negative ``lb`` here (resolution enhancement). The
    Gaussian term provides a smooth taper that prevents the noise
    blow-up that would otherwise come from sharpening with ``em``
    alone; ``gb`` is the FWHM of the resulting Gaussian convolution
    kernel in frequency, expressed as a Hz line-broadening.

    The conversion between Hz line-broadening and time-domain
    Gaussian σ is the standard FT relationship for a Gaussian:
    ``σ_t = √(2·ln 2) / (π·gb)``, the factor in time being
    ``exp(-t² / (2·σ_t²))``, centred at t = 0.

    This is not TopSpin's ``GM``, whose ``GB`` is the fraction of the
    acquisition time at which the window peaks and whose ``LB`` must be
    negative; TopSpin parameters do not carry over. It is NMRPipe's ``GM``
    with its centre ``g3 = 0``, ``lb`` its inverse-exponential width ``-g1``
    and ``gb`` its Gaussian width ``g2``.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` carrying the time-domain FID.
    lb : float
        Exponential line-broadening in Hz. Often negative here
        (resolution enhancement); positive falls back toward `em()`.
    gb : float
        Gaussian line-broadening (FWHM) in Hz. Must be positive.

    Returns
    -------
    pa.Table
        Apodized FID, same schema and metadata.

    Raises
    ------
    ValueError
        If ``gb <= 0``.
    """
    lb, gb = finite("lb", lb), finite("`gb`", gb, above=0)
    require_domain(table, "time", "apodization.gaussian")
    require_filter_removed(table, "apodization.gaussian")
    t = _time_axis_seconds(table)
    exp_term = torch.exp(-torch.pi * lb * t)
    # Gaussian: exp(-(π·gb·t)² / (4·ln 2)) = exp(-t² / (2·σ_t²))
    # where σ_t = √(2·ln 2) / (π·gb).
    sigma_t = math.sqrt(2.0 * math.log(2.0)) / (math.pi * gb)
    gauss_term = torch.exp(-0.5 * (t / sigma_t) ** 2)
    window = exp_term * gauss_term
    fid = fid_to_complex(table)
    out = replace_fid_data(table, _apodize(fid, window))
    return log_step(out, "apodization.gaussian", lb=lb, gb=gb)


def sine_bell(
    table: pa.Table,
    off: float = 0.0,
    end: float = 1.0,
    power: int = 1,
) -> pa.Table:
    """Sine-bell apodization — classical NMR DSP window.

    Forwards to :func:`constellation.core.signal.windows.sine_bell` and
    multiplies into the FID. Common parametrizations:

        ``off=0, end=1, power=1``    pure sine bell — zero at both ends,
                                     peak at midpoint.
        ``off=0.5, end=1, power=1``  shifted sine bell — starts at peak,
                                     decays. Similar to exponential
                                     apodization without an explicit lb.
        ``power=2``                  squared sine bell — sharper taper;
                                     common in 2D processing.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` carrying the time-domain FID.
    off : float
        Starting phase as a fraction of π. Default 0.0.
    end : float
        Ending phase as a fraction of π. Default 1.0.
    power : int
        Sine exponent. Default 1 (pure sine bell); 2 = squared sine bell.

    Returns
    -------
    pa.Table
        Apodized FID, same schema and metadata.
    """
    off, end, power = finite("off", off), finite("end", end), integral("power", power, lo=0)
    require_domain(table, "time", "apodization.sine_bell")
    require_filter_removed(table, "apodization.sine_bell")
    n_direct = fid_shape(table)[-1]
    window = _sine_bell_window(n_direct, off=off, end=end, power=power)
    fid = fid_to_complex(table)
    out = replace_fid_data(table, _apodize(fid, window))
    return log_step(out, "apodization.sine_bell", off=off, end=end, power=power)


__all__ = ["em", "gaussian", "sine_bell"]
