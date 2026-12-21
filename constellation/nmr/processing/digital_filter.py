"""Time-domain removal of the Bruker AVANCE digital filter's group delay.

Bruker AVANCE spectrometers oversample at the receiver and decimate through
a linear-phase digital filter before writing the FID. The filter delays the
signal by its group delay, ``GRPDLY`` points: the first ``GRPDLY`` samples
are the filter settling, and the signal's t = 0 sits at (or a fraction of a
sample before) index ``ceil(GRPDLY)``.

:func:`remove_digital_filter` discards the first ``ceil(GRPDLY)`` samples
and pads the end with zeros, keeping the length in ``x.nmr.shape``. The
zeros sit at t ≫ T₂*, where the FID has decayed; a fractional delay leaves
``ceil(GRPDLY) − GRPDLY`` of a sample, a small linear phase that ``ph1``
absorbs. This differs from nmrglue's ``rm_dig_filter`` (a circular shift by
``floor(GRPDLY)`` through the frequency domain), so expect a small
first-order phase difference between the two.

The first sample kept is not the FID's t = 0 value. A linear-phase filter's
response to a signal switched on at t = 0 is half its step at the group
delay, so that sample is about ``0.5·x(0)``: the data already carry the
trapezoid rule's half weight at t = 0, and :func:`fourier.fft` does not
halve it again when ``x.nmr.digital_filter_removed`` is set.

Where the delay comes from:

- ``GRPDLY > 0`` (DSPFVS ≥ 20 firmware): that value.
- ``GRPDLY`` of 0 or -1 with a digital filter recorded (``DIGMOD`` not 0,
  ``DECIM`` > 1): firmware older than DSPFVS 20, whose delay is read from a
  table indexed by ``DSPFVS`` and ``DECIM``. That table is not implemented
  here, so such data are refused rather than passed on with the filter in
  place; give the delay as ``grpdly=``.
- No filter recorded (analogue data, ``DECIM`` 1, or a non-Bruker table
  without these keys): nothing to remove; the call is a logged no-op.

Inverting the filter to recover the true t = 0 sample, instead of
discarding the settling samples, needs the filter's coefficients and is
deferred.
"""

from __future__ import annotations

import math

import pyarrow as pa
import torch

from constellation.core.io.schemas import unpack_metadata, with_metadata
from constellation.nmr.io.schemas import fid_to_complex, log_step, replace_fid_data, require_domain


def _filter_recorded(meta: dict) -> bool:
    """Whether the acquisition parameters say a digital filter was applied."""
    digmod = meta.get("x.nmr.digmod")
    decim = meta.get("x.nmr.decim")
    if digmod is not None and float(digmod) == 0.0:
        return False
    return decim is not None and float(decim) > 1.0


def remove_digital_filter(table: pa.Table, *, grpdly: float | None = None) -> pa.Table:
    """Discard the digital filter's group delay from the start of the FID.

    Discards the first ``ceil(grpdly)`` samples of the direct dimension,
    pads its end with as many zeros (``x.nmr.shape`` unchanged), and stamps
    ``x.nmr.digital_filter_removed = True``. A logged no-op when that flag
    is already set or no filter is recorded (module docstring).

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` in the time domain.
    grpdly : float, optional
        The group delay in points, overriding ``x.nmr.grpdly``; needed for
        filtered data from DSPFVS < 20 firmware, which record ``GRPDLY = -1``.

    Raises
    ------
    ValueError
        If the table is not in the time domain; if a digital filter is
        recorded but its delay is not (and ``grpdly`` is not given); or if
        the delay is at least the FID's length.
    """
    require_domain(table, "time", "remove_digital_filter")
    meta = unpack_metadata(table.schema.metadata)
    delay = float(meta.get("x.nmr.grpdly", 0.0)) if grpdly is None else float(grpdly)

    if bool(meta.get("x.nmr.digital_filter_removed", False)):
        return log_step(table, "digital_filter.remove_digital_filter", grpdly=delay, n_discarded=0, no_op=True)
    if delay <= 0.0:
        if _filter_recorded(meta):
            raise ValueError(
                f"A digital filter is recorded (DECIM = {meta.get('x.nmr.decim')}, DSPFVS = "
                f"{meta.get('x.nmr.dspfvs')}) but its group delay is not (GRPDLY = "
                f"{meta.get('x.nmr.grpdly')}): firmware before DSPFVS 20 takes it from a table "
                "this module does not implement. Pass the delay in points as grpdly=."
            )
        return log_step(table, "digital_filter.remove_digital_filter", grpdly=delay, n_discarded=0, no_op=True)

    # Keep the first sample at or after t = 0: index 68 for GRPDLY = 67.98,
    # index 76 for GRPDLY = 76 (both occur on AVANCE data). For an integer
    # delay floor + 1 would drop the t = 0 sample itself.
    n_discarded = math.ceil(delay)
    fid = fid_to_complex(table)
    n = fid.shape[-1]
    if n_discarded >= n:
        raise ValueError(
            f"Refusing to discard {n_discarded} samples from an FID of length {n}; "
            f"a group delay of {delay!r} points is implausibly large."
        )
    pad = torch.zeros((*fid.shape[:-1], n_discarded), dtype=fid.dtype, device=fid.device)
    new_fid = torch.cat([fid[..., n_discarded:], pad], dim=-1)

    out = replace_fid_data(table, new_fid)
    out = with_metadata(out, {"x.nmr.digital_filter_removed": True})
    return log_step(out, "digital_filter.remove_digital_filter", grpdly=delay, n_discarded=n_discarded, no_op=False)


def digital_filter_pending(table: pa.Table) -> bool:
    """Whether the FID still carries a digital filter's group delay: one is
    recorded (``GRPDLY > 0``, or ``DIGMOD``/``DECIM`` say so) and
    :func:`remove_digital_filter` has not run."""
    meta = unpack_metadata(table.schema.metadata)
    if bool(meta.get("x.nmr.digital_filter_removed", False)):
        return False
    return float(meta.get("x.nmr.grpdly", 0.0)) > 0.0 or _filter_recorded(meta)


__all__ = ["digital_filter_pending", "remove_digital_filter"]
