"""Robust noise levels of traces, for signal-to-noise and outlier tests.

Each returns a standard deviation in the trace's units, estimated so that
peaks barely move it: scaled median absolute deviations (``1.4826`` makes a
MAD a Gaussian's sigma). A sparse trace whose MAD is 0 (most samples
equal) gets ``floor``.

- :func:`diff_mad`: from the first differences (``/√2``): blind to a
  slowly varying baseline, so it needs none (Donoho and Johnstone's
  finest-scale estimate in its simplest form).
- :func:`segment_sd`: from the standard deviations of a row's segments
  (after Golotvin and Williams 2000), those that agree: for noise correlated
  from sample to sample (an apodized or zero-filled NMR spectrum, a smoothed
  trace), whose first differences are far smaller than its sigma.
- :func:`residual_mad`: from the residual to a baseline.
- :func:`rolling_mad`: a local noise level, the residual's MAD over a
  window, for a trace whose noise changes along it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["diff_mad", "segment_sd", "residual_mad", "rolling_mad", "MAD_TO_SIGMA"]

#: A MAD of Gaussian samples times this is their standard deviation.
MAD_TO_SIGMA = 1.4826


def _ok(y: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    return torch.isfinite(y) if valid is None else (valid.bool() & torch.isfinite(y))


def _nanmad(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    med = torch.nanmedian(x, dim=dim, keepdim=True).values
    return torch.nanmedian((x - med).abs(), dim=dim).values


def diff_mad(y: torch.Tensor, *, valid: torch.Tensor | None = None, floor: float = 0.0) -> torch.Tensor:
    """``[...]``: each row's sigma from the MAD of its first differences
    between consecutive valid samples, ``/√2``; NaN for a row of under two."""
    from constellation.core.signal._rows import compact

    ok = _ok(y, valid)
    c = compact(ok)
    v = c.gather(y.to(torch.float64), fill=float("nan"))
    d = v[..., 1:] - v[..., :-1]
    sigma = MAD_TO_SIGMA * _nanmad(d) / math.sqrt(2.0) if d.shape[-1] else torch.full(y.shape[:-1], float("nan"), device=y.device)
    return torch.where(torch.isnan(sigma), sigma, sigma.clamp(min=floor))


#: Consecutive samples on one straight line, from this many on, are not
#: measured noise.
_DRAWN_RUN = 8
#: Segments agree when their standard deviations are within this factor.
_AGREE = 1.6
#: Quieter segments are passed over for a level that holds this many times
#: their number, and whose neighbouring samples differ, for its standard
#: deviation, by at least this share of what the quietest segments' do.
_GROUP_RATIO, _SAME_ROUGHNESS = 2.5, 0.75
#: A bend under this share of the row's largest value is round-off: 8 times
#: float32's precision, whatever the dtype, for values often come through a
#: float32 array before the one that holds them. In a row whose largest value
#: is so far over its noise that this takes the noise itself for round-off
#: (most of the row), a tenth of it, and so on down to 8 times float64's.
_ROUND_OFF, _ROUND_OFF_FINE = 1e-6, 2e-15


def _drawn_runs(v: torch.Tensor, round_off: float = _ROUND_OFF) -> torch.Tensor:
    """``[R, N]`` bool: samples in a run of ``_DRAWN_RUN`` or more on one
    straight line (equal values among them), to round-off, for ``v`` with
    each row's values first and NaN after them."""
    out = torch.zeros_like(v, dtype=torch.bool)
    if v.shape[-1] < _DRAWN_RUN:
        return out
    top = torch.nan_to_num(v).abs().amax(-1, keepdim=True)
    straight = torch.zeros_like(out)  # by a sample's own two neighbours; NaN is not
    straight[:, 1:-1] = (v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]).abs() <= round_off * top
    run = torch.cumsum(~straight, dim=-1) - 1
    length = torch.zeros_like(run).scatter_add_(1, run, straight.to(run.dtype))
    inner = straight & (torch.gather(length, 1, run) >= _DRAWN_RUN - 2)
    out |= inner
    out[:, :-1] |= inner[:, 1:]
    out[:, 1:] |= inner[:, :-1]
    return out


def segment_sd(
    y: torch.Tensor, *, valid: torch.Tensor | None = None, segments: int = 48, min_samples: int = 66
) -> torch.Tensor:
    """``[...]``: each row's sigma from the standard deviations of its
    segments, each about its own straight line (so a baseline's slope does
    not count as noise).

    A row's valid samples are cut into up to ``segments`` equal segments of
    at least ``min_samples``. A segment with a peak in it reads high, so
    sigma comes from the quietest segments that agree: the median of those
    within a factor of 1.6 of the quietest one. Where the quietest are a few
    odd ones (a stretch the digital filter rolls off, a quiet end) a level
    further up is taken instead, if 2.5 times as many segments agree on it
    and it is noise too. Crowded lines are not, however many segments they
    fill: noise has one correlation from sample to sample all along a row,
    and lines are smoother than it, so the size of a segment's first
    differences over its standard deviation (0.85 to 1.1 of the quietest
    segments' for the same noise at another level, under 0.65 for lines at
    up to a matched broadening) tells them apart. Runs of 8 or more
    samples that are equal (dead time, a blanked solvent) or on one straight
    line (a solvent interpolated over) hold no noise and are left out, unless
    they are most of the row: a trace without noise has a sigma of 0. (The
    smallest of all segments, this function's first form, took any such
    stretch for the noise of the whole row.)

    Unlike :func:`diff_mad` it does not assume independent samples: with
    1 Hz of line broadening and a zero-fill to twice the length, ``diff_mad``
    reads a spectrum's noise at 0.1 to 0.3 of its sigma, and this at 0.9 to
    1.0 (about 0.9 for noise correlated over 20 samples).

    It is one number a row. Noise that changes along the row (counting
    noise over a sloping background) gets the level of its quieter part:
    use :func:`rolling_mad`. A row without a segment free of lines gets the
    level of its emptiest ones, and lines broadened to several times their
    own width are nearly as rough as the noise. A quiet stretch whose noise
    is much rougher than the row's (white, beside noise that a zero-fill
    correlates) passes for its only clean one. A row too short for
    four segments has too few to compare and gets ``diff_mad``; one without
    two samples gets NaN."""
    from constellation.core.signal._rows import compact
    from constellation.core.validate import integral

    segments = integral("segments", segments, lo=4)
    min_samples = integral("min_samples", min_samples, lo=4)
    shape = tuple(y.shape)
    if y.numel() == 0:
        return torch.full(shape[:-1], float("nan"), dtype=torch.float64, device=y.device)
    ok = _ok(y, valid).reshape(-1, shape[-1])
    values = y.reshape(-1, shape[-1]).to(torch.float64)
    v = compact(ok).gather(values, fill=float("nan"))
    present = ~torch.isnan(v)
    drawn, share = present & _drawn_runs(v), _ROUND_OFF
    while bool((most := (2 * drawn.sum(-1) > present.sum(-1)).unsqueeze(-1)).any()):
        if share <= _ROUND_OFF_FINE:  # no noise at all: nothing is left out
            drawn &= ~most
            break
        share = max(share / 10.0, _ROUND_OFF_FINE)
        drawn = torch.where(most, present & _drawn_runs(v, share), drawn)
    if bool(drawn.any()):
        present = present & ~drawn
        v = compact(present).gather(v, fill=float("nan"))
    sigma = diff_mad(v)
    count = present.sum(-1)
    for n in torch.unique(count).tolist():
        k = min(segments, n // min_samples)
        if k < 4:
            continue
        m = n // k
        rows = torch.nonzero(count == n).squeeze(-1)
        seg = v[rows, : k * m].reshape(-1, k, m)
        t = torch.linspace(-1.0, 1.0, m, dtype=torch.float64, device=y.device)
        seg = seg - seg.mean(-1, keepdim=True)
        seg = seg - (seg * t).sum(-1, keepdim=True) / (t * t).sum() * t
        sd, order = torch.sort(((seg * seg).sum(-1) / (m - 2)).sqrt(), dim=-1)  # [r, k]
        step = ((seg[..., 1:] - seg[..., :-1]) ** 2).mean(-1).sqrt().gather(-1, order)
        rough = torch.where(sd > 0, step / torch.where(sd > 0, sd, torch.ones_like(sd)), torch.zeros_like(sd))
        quieter = torch.arange(k, device=y.device).expand(sd.shape)
        agree = torch.searchsorted(sd, _AGREE * sd, right=True) - quieter
        total = F.pad(torch.cumsum(rough, -1), (1, 0))
        rough = (torch.gather(total, -1, quieter + agree) - total[:, :-1]) / agree  # a level's mean
        group = (agree >= _GROUP_RATIO * quieter) & (rough >= _SAME_ROUGHNESS * rough[:, :1])
        group[:, 0] = True  # the quietest, when no other level will do
        # The largest group; the quieter of two as large.
        size = torch.where(group, agree * (k + 1) - quieter, torch.full_like(agree, -k - 1))
        first = size.argmax(-1, keepdim=True)
        middle = first + (torch.gather(agree, -1, first) - 1) // 2
        sigma[rows] = torch.gather(sd, -1, middle).squeeze(-1)
    return sigma.reshape(shape[:-1])


def residual_mad(
    y: torch.Tensor, baseline: torch.Tensor, *, valid: torch.Tensor | None = None, floor: float = 0.0
) -> torch.Tensor:
    """``[...]``: each row's sigma from the MAD of ``y - baseline`` over its
    valid samples."""
    ok = _ok(y, valid) & torch.isfinite(baseline)
    r = torch.where(ok, (y - baseline).to(torch.float64), torch.full(y.shape, float("nan"), dtype=torch.float64, device=y.device))
    sigma = MAD_TO_SIGMA * _nanmad(r)
    return torch.where(torch.isnan(sigma), sigma, sigma.clamp(min=floor))


def rolling_mad(
    y: torch.Tensor,
    window: int,
    *,
    baseline: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    floor: float = 0.0,
) -> torch.Tensor:
    """``[..., N]``: a sigma at each sample, from the MAD of the residual to
    ``baseline`` (the rolling median when not given) over its window of
    ``window`` (odd) samples."""
    from constellation.core.signal.baseline import rolling_quantile

    ok = _ok(y, valid)
    if baseline is None:
        baseline = rolling_quantile(y, window, 0.5, valid=ok)
    r = torch.where(ok, (y - baseline).to(torch.float64), torch.full(y.shape, float("nan"), dtype=torch.float64, device=y.device))
    shape = tuple(y.shape)
    h = window // 2
    padded = F.pad(r.reshape(-1, shape[-1]), (h, h), value=float("nan"))
    windows = padded.unfold(-1, window, 1)
    sigma = (MAD_TO_SIGMA * _nanmad(windows)).reshape(shape)
    sigma = torch.where(torch.isnan(sigma), sigma, sigma.clamp(min=floor))
    return torch.where(ok, sigma, torch.full_like(sigma, float("nan")))
