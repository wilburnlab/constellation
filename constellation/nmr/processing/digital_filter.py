"""Time-domain removal of the Bruker AVANCE digital filter's group delay.

Bruker AVANCE spectrometers oversample at the receiver and decimate through
a linear-phase digital filter before writing the FID. The filter delays the
signal by its group delay, ``GRPDLY`` points: the first ``GRPDLY`` samples
are the filter settling, and the signal's t = 0 sits at index ``GRPDLY``,
between two samples where the delay is fractional.

:func:`remove_digital_filter` moves t = 0 to index 0: the fraction of a
sample by a linear phase in the frequency domain (on the FID zero-filled to
twice its length, so the end does not wrap onto the start), the whole
samples by discarding them. The end is padded with ``ceil(GRPDLY)`` zeros,
keeping the length in ``x.nmr.shape``; they sit at t ≫ T₂*, where the FID
has decayed. A whole delay moves no sample's value. Until 2026-12-31 the
first ``ceil(GRPDLY)`` samples were discarded and the fraction left in: up
to 360° of ``ph1``, and a first sample that was no longer half of x(0) (1.05
of it for a delay just above a whole number), which put a baseline offset
as large as ``0.58·x(0)`` under the spectrum. nmrglue's ``rm_dig_filter``
shifts by ``floor(GRPDLY)`` by default, so expect a first-order phase
difference of the fraction between the two.

The first sample kept is not the FID's t = 0 value. A linear-phase filter's
response to a signal switched on at t = 0 is half its step at the group
delay, so that sample is about ``0.5·x(0)``: the data already carry the
trapezoid rule's half weight at t = 0, and :func:`fourier.fft` does not
halve it again when ``x.nmr.digital_filter_removed`` is set.

Where the delay comes from:

- ``grpdly=``, when given: that value, 0 meaning that no filter was applied
  (recorded as ``x.nmr.digital_filter_absent``, so the later steps know).
- ``GRPDLY > 0`` (DSPFVS ≥ 20 firmware): that value.
- ``DIGMOD = 0`` (analogue acquisition): no filter, whatever ``GRPDLY``
  holds; likewise a recorded ``DECIM`` of 1, a ``GRPDLY`` of 0 with none of
  the other keys, or a non-Bruker table without any of them.
  Nothing to remove; the call is a logged no-op.
- Anything else, any of the four keys recorded but none saying that there
  was no filter (``GRPDLY`` of -1, or 0 beside a ``DSPFVS``, or a value that
  is not a number): the delay is not known. Firmware older than DSPFVS 20
  writes ``GRPDLY = -1`` and takes the delay from a table indexed by
  ``DSPFVS`` and ``DECIM``, which is not implemented here, so such data are
  refused rather than passed on with the filter in place; give the delay as
  ``grpdly=``.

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
from constellation.core.validate import finite
from constellation.nmr.io.schemas import fid_to_complex, log_step, replace_fid_data, require_domain


def _filter_state(meta: dict, grpdly: float | None = None) -> tuple[bool, float | None]:
    """``(applies, delay)``: whether a digital filter's delay is in the FID,
    and the delay in points (None where one applies but is not recorded).

    The one rule every step uses. No filter takes positive evidence: an
    explicit ``grpdly`` of 0, now or in an earlier
    ``remove_digital_filter(grpdly=0)``; ``DIGMOD = 0`` (analogue), whatever
    ``GRPDLY`` says; ``DECIM = 1`` without a delay; a ``GRPDLY`` of 0 alone;
    or none of the keys, a table that is not Bruker's. A finite
    ``GRPDLY > 0`` is the delay. Anything else recorded is a filter whose
    delay is not known (DSPFVS < 20 firmware writes ``GRPDLY = -1``)."""
    if grpdly is not None:
        return (grpdly > 0.0), (float(grpdly) if grpdly > 0.0 else None)
    if meta.get("x.nmr.digital_filter_absent") is True:
        return False, None
    recorded = {key for key in ("digmod", "grpdly", "decim", "dspfvs") if f"x.nmr.{key}" in meta}
    digmod, delay, decim = (_number(meta.get(f"x.nmr.{key}")) for key in ("digmod", "grpdly", "decim"))
    if digmod == 0.0:
        return False, None
    if delay is not None and delay > 0.0:
        return True, delay
    if decim == 1.0 or not recorded or (recorded == {"grpdly"} and delay == 0.0):
        return False, None
    return True, None


def _number(value) -> float | None:
    """A recorded number, None where it is missing, not a number or not
    finite (unknown)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def remove_digital_filter(table: pa.Table, *, grpdly: float | None = None) -> pa.Table:
    """Take the digital filter's group delay off the start of the FID.

    Moves the direct dimension ``grpdly`` samples earlier (module
    docstring), pads its end with ``ceil(grpdly)`` zeros (``x.nmr.shape``
    unchanged), and stamps ``x.nmr.digital_filter_removed = True`` and the
    delay as ``x.nmr.grpdly_removed``. A logged no-op when it has been
    removed already or no filter is recorded.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` in the time domain.
    grpdly : float, optional
        The group delay in points, overriding ``x.nmr.grpdly``; needed for
        filtered data from DSPFVS < 20 firmware, which record ``GRPDLY = -1``.
        0 states that no filter was applied, and later steps accept the FID.

    Raises
    ------
    ValueError
        If the table is not in the time domain; if ``grpdly`` is negative or
        not finite; if a digital filter is recorded, or cannot be ruled out,
        and its delay is not (and ``grpdly`` is not given); if another delay than ``grpdly`` has
        been removed already; or if the delay is at least the FID's length.
    """
    grpdly = None if grpdly is None else finite("grpdly", grpdly, lo=0)
    require_domain(table, "time", "remove_digital_filter")
    meta = unpack_metadata(table.schema.metadata)
    applies, delay = _filter_state(meta, grpdly)
    recorded = _number(meta.get("x.nmr.grpdly")) if grpdly is None else grpdly

    done = bool(meta.get("x.nmr.digital_filter_removed", False))
    removed = meta.get("x.nmr.grpdly_removed")
    if done and grpdly is not None and grpdly != removed:
        what = "a digital-filter delay that is not recorded" if removed is None else f"a digital-filter delay of {removed} points"
        raise ValueError(
            f"{what} has been removed from this FID already; to remove {grpdly}, start from the FID as it was read"
        )
    if done or not applies:
        if grpdly == 0.0 and not done:
            table = with_metadata(table, {"x.nmr.digital_filter_absent": True})
        return log_step(table, "digital_filter.remove_digital_filter", grpdly=recorded, n_discarded=0, no_op=True)
    if delay is None:
        raise ValueError(
            f"A digital filter is recorded (DIGMOD = {meta.get('x.nmr.digmod')}, DECIM = {meta.get('x.nmr.decim')}, "
            f"DSPFVS = {meta.get('x.nmr.dspfvs')}), or cannot be ruled out, but its group delay is not (GRPDLY = "
            f"{meta.get('x.nmr.grpdly')}): firmware before DSPFVS 20 takes it from a table "
            "this module does not implement. Pass the delay in points as grpdly= (0 if no filter was applied)."
        )

    # The last ceil(delay) samples would come from past the FID's end.
    n_discarded = math.ceil(delay)
    fid = fid_to_complex(table)
    n = fid.shape[-1]
    if n_discarded >= n:
        raise ValueError(
            f"Refusing to discard {n_discarded} samples from an FID of length {n}; "
            f"a group delay of {delay!r} points is implausibly large."
        )
    whole = math.floor(delay)
    if delay != whole:
        cycles = torch.fft.fftfreq(2 * n, dtype=torch.float64, device=fid.device)  # per sample
        ramp = torch.polar(torch.ones_like(cycles), 2.0 * torch.pi * cycles * (delay - whole))
        fid = torch.fft.ifft(torch.fft.fft(fid, n=2 * n, dim=-1) * ramp, dim=-1)[..., :n]
    pad = torch.zeros((*fid.shape[:-1], n_discarded), dtype=fid.dtype, device=fid.device)
    new_fid = torch.cat([fid[..., whole : whole + n - n_discarded], pad], dim=-1)

    out = replace_fid_data(table, new_fid)
    state = {"x.nmr.digital_filter_removed": True, "x.nmr.grpdly_removed": delay}
    if "x.nmr.digital_filter_absent" in meta:  # said of this FID before, and now taken back
        state["x.nmr.digital_filter_absent"] = False
    out = with_metadata(out, state)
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
