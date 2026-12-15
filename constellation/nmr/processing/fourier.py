"""Fourier transform with the first-point (half-box) correction.

The classical FFT is one line (``torch.fft.fft``). What earns
``fourier.py`` its NMR-specific seat is the **first-point correction**
on the time-domain side:

    The DFT is the rectangular-rule approximation to the continuous FT
    integral ``∫ x(t) · exp(-i·2π·f·t) dt``. Under the rectangular rule
    every sample gets equal weight ``dt``; the trapezoidal rule gives
    the endpoints half-weight ``dt/2``. For a causal FID the only
    endpoint that matters is ``t = 0`` because the FID has decayed
    near zero by the end of acquisition. Multiplying ``fid[..., 0]``
    by ``0.5`` upgrades the DFT from rectangular- to trapezoidal-rule
    integration at the t=0 boundary. Without it, ``fid[0]`` contributes
    ``fid[0] / N`` as a uniform DC offset to every spectral point —
    visible as a constant baseline lift, particularly noticeable in
    quantitative work where ``fid[0]`` is the largest sample.

The Bruker AVANCE digital-filter GRPDLY correction is *not* applied
here. It lives in
:mod:`constellation.nmr.processing.digital_filter` as its own
explicit pipeline step (time-domain truncation of the filter
pre-ringing). The expected 1D pipeline order is therefore:

    BrukerReader().read   # raw FID, including filter pre-ringing
        ↓
    digital_filter.remove_digital_filter   # drops pre-ringing, pads
        ↓
    apodization.em / gaussian / sine_bell  # window-based FID weighting
        ↓
    zerofill.to_next_power_of_two / double # frequency-axis interpolation
        ↓
    fourier.fft   # first-point correction + FFT + fftshift

With the digital filter removed upstream, ``fid[..., 0]`` here is the
genuine ``t = 0`` sample and the first-point correction operates on
the right sample.

After FFT, the table's ``x.nmr.axis_domain`` flips from ``["time"]``
to ``["freq"]`` for the affected axis. Other metadata (sweep width,
carrier frequency, ``x.nmr.grpdly``, ``x.nmr.digital_filter_removed``)
is preserved — those describe the data's *origin* and remain
meaningful in the frequency domain.

The 2D / nD extension lands with the 2D reader. The first-point
correction generalizes to the indirect dimension(s) in principle, but
the specifics depend on quadrature encoding (States / States-TPPI /
echo-antiecho) and on how the hypercomplex transpose interacts with
the "multiply index 0 by 0.5" operation. Those details are deferred
to the 2D port — this module is 1D-only today.
"""

from __future__ import annotations

import pyarrow as pa
import torch

from constellation.core.io.schemas import (
    unpack_metadata,
    with_metadata,
)
from constellation.nmr.io.schemas import fid_to_complex, log_step, replace_fid_data


def fft(table: pa.Table, apply_first_point: bool = True) -> pa.Table:
    """Forward FFT of an NMR FID, with the first-point correction.

    Pipeline:

        1. Extract the complex FID from the table.
        2. If ``apply_first_point``: multiply ``fid[..., 0]`` by 0.5
           (trapezoidal-rule weighting at the t=0 endpoint; removes
           the ``fid[0] / N`` DC offset that the rectangular-rule DFT
           would otherwise impose on every spectral point).
        3. ``torch.fft.fft`` along the direct (innermost) dimension.
        4. ``torch.fft.fftshift`` so the carrier sits at the centre
           of the spectrum (standard NMR display convention).
        5. Stamp ``x.nmr.axis_domain`` to mark the direct axis as
           ``"freq"``.

    The Bruker digital-filter GRPDLY pre-ringing is *not* corrected
    here — call
    :func:`constellation.nmr.processing.digital_filter.remove_digital_filter`
    upstream of this function for that. With the filter removed, the
    sample at index 0 is the physical t=0 of the FID and the
    first-point correction operates on the right sample.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` with time-domain data and the standard
        ``x.nmr.*`` metadata.
    apply_first_point : bool
        Apply the first-point (half-box / trapezoidal-rule)
        correction in the time domain. Default ``True``. Set
        ``False`` for FIDs where the correction has already been
        applied upstream, or for analyses that explicitly want the
        uncorrected DFT (matched-filter studies, certain
        round-trip-equivalence checks).

    Returns
    -------
    pa.Table
        ``NMR_FID_TABLE`` carrying the complex spectrum (same schema
        re-used; ``x.nmr.axis_domain[-1]`` is now ``"freq"``).
    """
    fid = fid_to_complex(table)
    meta = unpack_metadata(table.schema.metadata)

    # First-point correction (time domain): half the t=0 sample so
    # the DFT integrates trapezoidally at the start of the FID
    # instead of rectangularly. Clone before mutating so the caller's
    # tensor (and any downstream re-use of the same FID) stays
    # untouched.
    if apply_first_point:
        fid = fid.clone()
        fid[..., 0] *= 0.5

    # FFT and fftshift on the direct (last) dimension.
    spectrum = torch.fft.fft(fid, dim=-1)
    spectrum = torch.fft.fftshift(spectrum, dim=-1)

    out = replace_fid_data(table, spectrum)

    # Mark the direct axis as frequency-domain. axis_domain is a list
    # in outer→inner order, so the direct (last-dim) state is index -1.
    axis_domain = list(meta.get("x.nmr.axis_domain", ["time"]))
    axis_domain[-1] = "freq"
    out = with_metadata(out, {"x.nmr.axis_domain": axis_domain})
    return log_step(out, "fourier.fft", apply_first_point=apply_first_point)


def ifft(table: pa.Table, apply_first_point: bool = True) -> pa.Table:
    """Inverse FFT of an NMR spectrum back to time domain.

    Inverse pipeline: ``ifftshift``, ``torch.fft.ifft`` along the
    direct dimension, undo first-point (multiply ``fid[..., 0]`` by
    2.0), flip ``axis_domain[-1]`` back to ``"time"``. The round
    trip ``ifft(fft(fid))`` recovers the input to numerical precision
    when the ``apply_first_point`` flags match.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` carrying the frequency-domain spectrum.
    apply_first_point : bool
        Undo the first-point correction. Match the value used on the
        forward FFT.

    Returns
    -------
    pa.Table
        ``NMR_FID_TABLE`` carrying the time-domain FID.
    """
    spectrum = fid_to_complex(table)
    meta = unpack_metadata(table.schema.metadata)

    fid = torch.fft.ifftshift(spectrum, dim=-1)
    fid = torch.fft.ifft(fid, dim=-1)

    # Undo the first-point correction: multiply fid[..., 0] by 2.0
    # so the forward+inverse pair round-trips exactly when both
    # flags match.
    if apply_first_point:
        fid = fid.clone()
        fid[..., 0] *= 2.0

    out = replace_fid_data(table, fid)
    axis_domain = list(meta.get("x.nmr.axis_domain", ["freq"]))
    axis_domain[-1] = "time"
    out = with_metadata(out, {"x.nmr.axis_domain": axis_domain})
    return log_step(out, "fourier.ifft", apply_first_point=apply_first_point)


__all__ = ["fft", "ifft"]
