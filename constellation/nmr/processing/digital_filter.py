"""Time-domain removal of the Bruker AVANCE digital filter pre-ringing.

Modern Bruker AVANCE spectrometers oversample at the receiver and apply
a digital decimation filter before writing the FID. The filter has a
finite impulse response whose *pre-ringing* sits at the start of the
recorded FID — the first ``ceil(GRPDLY)`` samples are the filter
response settling, not physical NMR signal. The genuine t=0 of the FID
lives at (or a sub-sample before) index ``ceil(GRPDLY)`` in the raw file.

This module implements **time-domain truncation**: discard the
filter-pre-ringing samples and pad with zeros at the end to keep the
FID array length consistent with ``x.nmr.shape``. The trailing zeros
sit at ``t ≫ T₂*`` where the genuine FID has already decayed, so
adding them is operationally benign — and the resulting FID array
satisfies ``fid[0] = (physical t = 0 sample)``, which every other
time-domain operation in the pipeline (apodization windows, the
first-point correction in :func:`fourier.fft`, future linear-prediction
extrapolation, time-domain solvent suppression) was designed against.

A strictly more accurate alternative exists — inverting the digital
filter's impulse response to recover the true t=0 sample rather than
discarding it. That requires the exact filter parameters
(``DSPFVS``, ``DECIM``, etc.) from the acqus file and a vintage-specific
filter table. It is deferred to a future enhancement; truncation is
the practical near-best given how little signal sits in the discarded
region (well under 1% of the acquisition time, almost all of which is
filter response rather than NMR signal anyway).

Non-Bruker data and Bruker datasets with ``GRPDLY = 0`` (no digital
filter applied, e.g. older AVANCE or some experiment classes) are
handled by short-circuiting to a no-op — the function is safe to call
on any ``NMR_FID_TABLE`` regardless of vendor.
"""

from __future__ import annotations

import math

import pyarrow as pa
import torch

from constellation.core.io.schemas import unpack_metadata, with_metadata
from constellation.nmr.io.schemas import fid_to_complex, log_step, replace_fid_data


def remove_digital_filter(table: pa.Table) -> pa.Table:
    """Truncate the Bruker digital-filter pre-ringing from the start of the FID.

    Reads ``x.nmr.grpdly`` from the table's metadata. If it is present
    and positive, discards the first ``ceil(grpdly)`` samples,
    pads the end of the FID with zeros to preserve the
    direct-dimension length recorded in ``x.nmr.shape``, and stamps
    ``x.nmr.digital_filter_removed = True`` so downstream stages know
    the filter has already been handled.

    If ``x.nmr.grpdly`` is missing, zero, negative, or
    ``x.nmr.digital_filter_removed`` is already ``True``, this is a
    no-op (the table is returned unchanged apart from the
    processing-history log entry).

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` in the time domain.

    Returns
    -------
    pa.Table
        ``NMR_FID_TABLE`` of the same shape, with the filter
        pre-ringing replaced by trailing zeros.

    Raises
    ------
    ValueError
        If the table is not in the time domain, or if ``x.nmr.grpdly``
        is implausibly large (≥ FID length).
    """
    meta = unpack_metadata(table.schema.metadata)

    # Refuse to operate on frequency-domain data; the truncation is
    # only meaningful on a time-domain FID.
    axis_domain = meta.get("x.nmr.axis_domain", ["time"])
    if isinstance(axis_domain, list) and axis_domain[-1] != "time":
        raise ValueError(
            "remove_digital_filter expects a time-domain FID; got "
            f"axis_domain[-1] = {axis_domain[-1]!r}. "
            "Run before fourier.fft."
        )

    grpdly = float(meta.get("x.nmr.grpdly", 0.0))
    already_removed = bool(meta.get("x.nmr.digital_filter_removed", False))

    # No-op cases — still log the call so the processing history
    # records the user's intent (helpful when diagnosing a stale
    # pipeline).
    # Bruker writes GRPDLY <= 0 (0 or -1) when no delay is recorded.
    if grpdly <= 0.0 or already_removed:
        return log_step(
            table, "digital_filter.remove_digital_filter",
            grpdly=grpdly, n_discarded=0, no_op=True,
        )

    # Keep the first recorded sample at or after the physical t=0:
    # index 68 for GRPDLY = 67.98, index 76 for GRPDLY = 76. Both occur
    # on real AVANCE data. Integer values need ceil, not floor + 1,
    # which would drop the t=0 sample itself and add a 360 degree
    # first-order phase across the spectrum. For fractional values the
    # leftover offset, ceil(grpdly) - grpdly, is a small linear phase
    # that ph1 absorbs.
    #
    # This differs from nmrglue's rm_dig_filter, which by default shifts
    # circularly by floor(grpdly) via the frequency domain, folds part of
    # the wrapped pre-ringing back onto the start, and trims the end.
    n_discarded = math.ceil(grpdly)
    fid = fid_to_complex(table)
    n = fid.shape[-1]

    if n_discarded >= n:
        raise ValueError(
            f"Refusing to discard {n_discarded} samples from an FID of "
            f"length {n}; x.nmr.grpdly = {grpdly!r} is implausibly large."
        )

    # Truncate the leading filter pre-ringing; pad with zeros at the
    # tail so the array length (and therefore x.nmr.shape) is preserved.
    truncated = fid[..., n_discarded:]
    pad = torch.zeros(
        (*fid.shape[:-1], n_discarded), dtype=fid.dtype, device=fid.device
    )
    new_fid = torch.cat([truncated, pad], dim=-1)

    out = replace_fid_data(table, new_fid)
    out = with_metadata(out, {"x.nmr.digital_filter_removed": True})
    return log_step(
        out, "digital_filter.remove_digital_filter",
        grpdly=grpdly, n_discarded=n_discarded, no_op=False,
    )


__all__ = ["remove_digital_filter"]
