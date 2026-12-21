"""Fourier transform of the direct dimension, with the first-point correction.

``torch.fft.fft`` then ``fftshift``: index ``k`` of the result holds the
frequency offset ``(k − N//2) · sw_hz / N`` from the carrier, ascending
(``reference.hz_axis``). That is the reverse of the order TopSpin displays
and nmrglue's unit conversion indexes (index 0 the highest ppm), which
matters when a first-order phase is copied from those programs
(``phase.phase_correct``). Whether Bruker's quadrature sense puts a
positive offset at higher ppm has not yet been checked against TopSpin on
real data (``docs/plans/nmrwelder-port.md``).

**The first-point correction.** The DFT is the rectangle rule for the
integral ``∫ x(t) exp(−2πift) dt``; the trapezoid rule gives the end
points half weight, and for a causal FID only ``t = 0`` matters (the FID
has decayed by the end). Without it, the first sample adds ``x(0)/2`` too
much to every spectral point: a constant offset of the baseline. Whether
to halve the first sample depends on what it is:

- Data without a digital filter: the first sample is ``x(0)``; halve it.
- Data whose filter delay ``digital_filter.remove_digital_filter`` has
  removed: the first sample kept is the filter's response half way up its
  step, already about ``0.5·x(0)``; halving it again would leave a
  negative offset as large as the one the correction removes. Not halved
  (TopSpin likewise does not apply its first-point factor to digitally
  filtered data).

``fft`` decides this from ``x.nmr.digital_filter_removed`` unless told,
records the factor it used as ``x.nmr.first_point_scale``, and ``ifft``
divides it back out, so the pair round-trips. ``fft`` refuses an FID that
still carries a recorded filter delay, which would put the filter's
settling into the spectrum as a first-order phase of hundreds of turns.

The expected 1D order is ``BrukerReader().read`` →
``digital_filter.remove_digital_filter`` → ``apodization`` → ``zerofill``
→ ``fourier.fft`` → ``phase.phase_correct`` → ``baseline.subtract_baseline``
→ ``reference.set_ppm_scale``. 2D (the indirect dimensions' quadrature
schemes) is not implemented.
"""

from __future__ import annotations

import pyarrow as pa
import torch

from constellation.core.io.schemas import unpack_metadata, with_metadata
from constellation.nmr.io.schemas import fid_to_complex, log_step, replace_fid_data, require_domain
from constellation.nmr.processing.digital_filter import digital_filter_pending


def fft(table: pa.Table, apply_first_point: bool | None = None, *, check_filter: bool = True) -> pa.Table:
    """Forward FFT of the direct dimension: first-point factor, ``fft``,
    ``fftshift``, and ``x.nmr.axis_domain[-1]`` set to ``"freq"``.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` in the time domain.
    apply_first_point : bool, optional
        Halve the first sample (module docstring). By default, yes unless
        ``x.nmr.digital_filter_removed`` is set.
    check_filter : bool
        Refuse an FID that still carries a recorded digital-filter delay
        (default). ``False`` transforms it as it is.

    Returns
    -------
    pa.Table
        The spectrum, ``x.nmr.first_point_scale`` recording the factor
        applied to the first sample (0.5 or 1.0).
    """
    require_domain(table, "time", "fourier.fft")
    if check_filter and digital_filter_pending(table):
        raise ValueError(
            "This FID still carries the digital filter's group delay; run "
            "digital_filter.remove_digital_filter first (or pass check_filter=False)."
        )
    meta = unpack_metadata(table.schema.metadata)
    if apply_first_point is None:
        apply_first_point = not bool(meta.get("x.nmr.digital_filter_removed", False))
    scale = 0.5 if apply_first_point else 1.0

    fid = fid_to_complex(table).clone()
    fid[..., 0] *= scale
    spectrum = torch.fft.fftshift(torch.fft.fft(fid, dim=-1), dim=-1)

    axis_domain = list(meta.get("x.nmr.axis_domain", ["time"]))
    axis_domain[-1] = "freq"
    out = with_metadata(replace_fid_data(table, spectrum),
                        {"x.nmr.axis_domain": axis_domain, "x.nmr.first_point_scale": scale})  # fmt: skip
    return log_step(out, "fourier.fft", apply_first_point=apply_first_point)


def ifft(table: pa.Table, apply_first_point: bool | None = None) -> pa.Table:
    """Inverse of :func:`fft`: ``ifftshift``, ``ifft``, the first sample
    divided by the factor ``fft`` applied, and ``x.nmr.axis_domain[-1]``
    set back to ``"time"``.

    ``apply_first_point`` overrides the recorded ``x.nmr.first_point_scale``
    (``True``: the forward transform halved the first sample; ``False``:
    it did not). With neither, the first sample is left as it is."""
    require_domain(table, "freq", "fourier.ifft")
    meta = unpack_metadata(table.schema.metadata)
    if apply_first_point is None:
        scale = float(meta.get("x.nmr.first_point_scale", 1.0))
    else:
        scale = 0.5 if apply_first_point else 1.0

    fid = torch.fft.ifft(torch.fft.ifftshift(fid_to_complex(table), dim=-1), dim=-1)
    fid[..., 0] /= scale

    axis_domain = list(meta.get("x.nmr.axis_domain", ["freq"]))
    axis_domain[-1] = "time"
    out = with_metadata(replace_fid_data(table, fid), {"x.nmr.axis_domain": axis_domain})
    return log_step(out, "fourier.ifft", first_point_scale=scale)


__all__ = ["fft", "ifft"]
