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
- ``GRPDLY`` of 0 or -1 with a digital filter recorded (``DECIM`` > 1):
  firmware older than DSPFVS 20, whose delay is read from a table indexed
  by ``DSPFVS`` and ``DECIM``. That table is not implemented here, so such
  data are refused rather than passed on with the filter in place; give
  the delay as ``grpdly=``.
- ``DIGMOD = 0`` (analogue acquisition): no filter, whatever ``GRPDLY``
  holds; likewise ``DECIM`` 1 or a non-Bruker table without these keys.
  Nothing to remove; the call is a logged no-op.

The time-domain steps (apodization, zero-fill, ``fourier.fft``) refuse an
FID whose filter delay is still in place (:func:`require_filter_removed`),
since a window applied before the delay is removed lands ``GRPDLY``
samples out of place.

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


def _filter_state(meta: dict, grpdly: float | None = None) -> tuple[bool, float | None]:
    """``(applies, delay)``: whether a digital filter's delay is in the FID,
    and the delay in points (None where one applies but is not recorded).

    The one rule every step uses: an explicit ``grpdly`` is taken as given;
    otherwise ``DIGMOD = 0`` (analogue) means no filter, whatever ``GRPDLY``
    says; otherwise ``GRPDLY > 0`` is the delay; otherwise ``DECIM > 1``
    means a filter whose delay is not recorded (DSPFVS < 20 firmware)."""
    if grpdly is not None:
        return (grpdly > 0.0), (float(grpdly) if grpdly > 0.0 else None)
    digmod = meta.get("x.nmr.digmod")
    if digmod is not None and float(digmod) == 0.0:
        return False, None
    delay = float(meta.get("x.nmr.grpdly", 0.0))
    if delay > 0.0:
        return True, delay
    decim = meta.get("x.nmr.decim")
    return (decim is not None and float(decim) > 1.0), None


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
    applies, delay = _filter_state(meta, grpdly)
    recorded = float(meta.get("x.nmr.grpdly", 0.0)) if grpdly is None else float(grpdly)

    if bool(meta.get("x.nmr.digital_filter_removed", False)) or not applies:
        return log_step(table, "digital_filter.remove_digital_filter", grpdly=recorded, n_discarded=0, no_op=True)
    if delay is None:
        raise ValueError(
            f"A digital filter is recorded (DECIM = {meta.get('x.nmr.decim')}, DSPFVS = "
            f"{meta.get('x.nmr.dspfvs')}) but its group delay is not (GRPDLY = "
            f"{meta.get('x.nmr.grpdly')}): firmware before DSPFVS 20 takes it from a table "
            "this module does not implement. Pass the delay in points as grpdly=."
        )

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
    """Whether the FID still carries a digital filter's group delay
    (``_filter_state``) that :func:`remove_digital_filter` has not removed."""
    meta = unpack_metadata(table.schema.metadata)
    if bool(meta.get("x.nmr.digital_filter_removed", False)):
        return False
    return _filter_state(meta)[0]


def require_filter_removed(table: pa.Table, operation: str) -> None:
    """Refuse ``operation`` on an FID still carrying its filter delay: a
    window or zero-fill applied before the delay is removed lands
    ``GRPDLY`` samples out of place, and an FFT of it turns the delay into
    a first-order phase of hundreds of turns."""
    if digital_filter_pending(table):
        raise ValueError(
            f"{operation}: this FID still carries the digital filter's group delay; "
            "run digital_filter.remove_digital_filter first."
        )


__all__ = ["digital_filter_pending", "remove_digital_filter", "require_filter_removed"]
