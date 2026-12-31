"""Detectors: where a batch of traces has its peaks.

A detector takes a compacted :class:`~._types.Trace` and gives
:class:`~._types.Candidates`. Three are implemented; the survey
(``docs/plans/peak-detection.md``) describes the others and how they fit:

- :class:`LocalMaxima`: the samples higher than their neighbours (a flat
  top's middle), kept by height, threshold, distance, prominence and width:
  ``scipy.signal.find_peaks`` in every criterion and order, batched. Its
  score is the prominence (a peak's 0-dimensional persistence, but for a
  peak that reaches the row's edge or a ``wlen`` window).
- :class:`MatchedFilter`: correlation with a peak template (a Gaussian or
  its negative second derivative, the Mexican hat, at one or more widths),
  scaled to the response's noise; peaks are its local maxima above a
  threshold. The detector of CRAWDAD / Skyline and XCMS matchedFilter.
- :class:`RobustZ`: localized outlier runs. Each sample's height above the
  baseline over the noise is a z-score; a peak is a run of samples above
  ``k_low`` that reaches ``k`` (hysteresis), its apex the run's highest.
  It needs a baseline and a noise level, its own or the picker's.

Not implemented, and how they would plug in: CWT ridge lines (Du, Kibbe and
Lin 2006: a ``conv1d`` bank of Mexican hats over scales, local maxima
linked across scales by a loop over the scales; the scale and the ridge
length go in ``extras``, and the best scale gives ``left`` / ``right``);
change-point segmenters, which give their own ``left`` / ``right``;
model-based deconvolution, as a refiner (``refine.ShapeFit``).

The kernels here (:func:`local_maxima`, :func:`prominences`,
:func:`widths`, :func:`select_by_distance`) are public for any detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import torch
import torch.nn.functional as F

from constellation.core.signal._rows import RangeTable
from constellation.core.signal.baseline import rolling_quantile
from constellation.core.signal.noise import MAD_TO_SIGMA
from constellation.core.signal.peaks._types import Candidates, Trace
from constellation.core.signal.peaks.stages import Stage, register

__all__ = [
    "LocalMaxima",
    "MatchedFilter",
    "RobustZ",
    "local_maxima",
    "prominences",
    "widths",
    "select_by_distance",
    "padded",
]


def padded(mask: torch.Tensor, *values: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The positions where ``mask [B, N]`` is true as ``[B, M]`` (M the most
    a row has; ``-1`` padding), with ``values [B, N]`` gathered there, and
    the validity ``[B, M]`` last."""
    count = mask.sum(dim=-1)
    m = int(count.max()) if count.numel() else 0
    order = torch.argsort((~mask).to(torch.int8), dim=-1, stable=True)[..., :m]
    valid = torch.arange(m, device=mask.device) < count.unsqueeze(-1)
    pos = torch.where(valid, order, torch.full_like(order, -1))
    out = [torch.gather(v, -1, order) for v in values]
    return (pos, *out, valid)


def local_maxima(y: torch.Tensor, count: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``scipy.signal._peak_finding_utils._local_maxima_1d``, batched: a
    sample (not a row's first or last) whose left neighbour is lower and
    whose right neighbour is lower, a flat top counting as one peak at its
    middle (rounded down). Returns ``[B, N]`` masks of the peaks, and each
    peak's plateau's first and last index ``[B, N]`` (valid at peaks)."""
    b, n = y.shape
    idx = torch.arange(n, device=y.device).expand(b, n)
    inside = idx < count.unsqueeze(-1)
    if n < 3:
        z = torch.zeros((b, n), dtype=torch.bool, device=y.device)
        return z, idx.clone(), idx.clone()
    d = y[:, 1:] - y[:, :-1]  # d[k]: y[k+1] - y[k]
    step_ok = inside[:, 1:]
    sign = torch.where(step_ok, torch.sign(d), torch.zeros_like(d))
    sign = torch.nan_to_num(sign, nan=0.0)
    # The last non-flat step at or before each sample's left, and the first
    # at or after its right.
    k = torch.arange(n - 1, device=y.device).expand(b, n - 1)
    moving = sign != 0
    last_k = torch.cummax(torch.where(moving, k, torch.full_like(k, -1)), dim=-1).values  # [B, N-1]
    big = n
    first_k = torch.flip(torch.cummin(torch.flip(torch.where(moving, k, torch.full_like(k, big)), [-1]), dim=-1).values, [-1])
    # For sample i: the step into it from the left is k = i-1 (look at the
    # last moving step <= i-1); the step out of it to the right is k = i.
    left_k = torch.cat([torch.full((b, 1), -1, device=y.device, dtype=torch.long), last_k], dim=-1)  # [B, N]
    right_k = torch.cat([first_k, torch.full((b, 1), big, device=y.device, dtype=torch.long)], dim=-1)
    rises = torch.gather(torch.cat([sign, torch.zeros((b, 1), dtype=sign.dtype, device=y.device)], -1), -1, left_k.clamp(min=0)) > 0
    falls = torch.gather(torch.cat([sign, torch.zeros((b, 1), dtype=sign.dtype, device=y.device)], -1), -1, right_k.clamp(max=n - 2)) < 0
    ok = (left_k >= 0) & (right_k < n - 1) & rises & falls & inside
    ok &= right_k < count.unsqueeze(-1) - 1
    start = left_k + 1
    end = right_k
    middle = (start + end) // 2
    peak = ok & (idx == middle)
    return peak, start, end


def prominences(table: RangeTable, y: torch.Tensor, peak: torch.Tensor, wlen: int | None = None):
    """``scipy.signal.peak_prominences`` for peaks ``[B, M]`` (``-1``
    padding): each peak's prominence and its left and right bases."""
    h = torch.gather(y, -1, peak.clamp(min=0))
    last = (table.count - 1).unsqueeze(-1).expand_as(peak)
    if wlen is not None and wlen > 1:
        lo = (peak - wlen // 2).clamp(min=0)
        hi = torch.minimum(peak + wlen // 2, last)
    else:
        lo, hi = torch.zeros_like(peak), last
    p = peak.clamp(min=0)
    higher_left = table.nearest_left(p, h, above=True, limit=lo)
    a = torch.where(higher_left >= 0, higher_left + 1, lo)
    left_min, left_base = table.argmin(a, p, prefer="right")
    higher_right = table.nearest_right(p, h, above=True, limit=hi)
    b = torch.where(higher_right >= 0, higher_right - 1, hi)
    right_min, right_base = table.argmin(p, b, prefer="left")
    prominence = h - torch.maximum(left_min, right_min)
    return prominence, left_base, right_base


def widths(table: RangeTable, y: torch.Tensor, peak: torch.Tensor, prominence: torch.Tensor,
           left_base: torch.Tensor, right_base: torch.Tensor, rel_height: float = 0.5):  # fmt: skip
    """``scipy.signal.peak_widths``: each peak's width in samples at
    ``rel_height`` of its prominence below it, and the interpolated left and
    right crossing positions (fractional indices).

    As scipy's, the walk out starts at the peak itself, so a peak no higher
    than the level (``rel_height`` 0) has width 0. Until 2026-11-11 it
    started beside the peak, which gave a flat top ``[0, 1, 1, 1, 0]`` a
    width of 2 at ``rel_height`` 0."""
    p = peak.clamp(min=0)
    h = torch.gather(y, -1, p)
    level = h - prominence * rel_height
    # The first sample at or below the level, walking out, not past a base.
    at_most = torch.nextafter(level, torch.full_like(level, float("inf")))
    walks = level < h
    li = table.nearest_left(p, at_most, above=False, limit=left_base)
    li = torch.where(walks, torch.where(li >= 0, li, left_base), p)
    ri = table.nearest_right(p, at_most, above=False, limit=right_base)
    ri = torch.where(walks, torch.where(ri >= 0, ri, right_base), p)
    yl, yl1 = torch.gather(y, -1, li), torch.gather(y, -1, (li + 1).clamp(max=y.shape[-1] - 1))
    yr, yr1 = torch.gather(y, -1, ri), torch.gather(y, -1, (ri - 1).clamp(min=0))
    left_ip = li.to(torch.float64) + torch.where(yl < level, (level - yl) / (yl1 - yl), torch.zeros_like(yl))
    right_ip = ri.to(torch.float64) - torch.where(yr < level, (level - yr) / (yr1 - yr), torch.zeros_like(yr))
    return right_ip - left_ip, left_ip, right_ip


def _neighbours(t: torch.Tensor, k: int, fill) -> torch.Tensor:
    """``[B, M, 2k]``: each entry's k neighbours on each side along the last
    axis (``fill`` past the row's ends), itself left out."""
    pad = torch.full((*t.shape[:-1], k), fill, dtype=t.dtype, device=t.device)
    w = torch.cat([pad, t, pad], dim=-1).unfold(-1, 2 * k + 1, 1)
    return torch.cat([w[..., :k], w[..., k + 1 :]], dim=-1)


def select_by_distance(position: torch.Tensor, priority: torch.Tensor, valid: torch.Tensor,
                       distance: float) -> torch.Tensor:  # fmt: skip
    """Which candidates ``[B, M]`` survive a minimum ``distance``, the
    higher ``priority`` first, as scipy's greedy rule: a candidate closer
    than ``distance`` to a kept, higher one is dropped. Ties go to the
    later candidate (along M), as in scipy.

    ``position`` is each candidate's sample index, integers distinct within
    a row, and ``distance`` is in samples; both callers (``LocalMaxima``,
    ``MatchedFilter``) give positions in the compacted row, so a distance
    counts valid samples. Within a distance d a candidate then has at most
    ⌈d⌉ − 1 others on each side, so each is compared with that many
    neighbours in position order: memory ``O(B·M·d)``. The choice is made
    in rounds that keep every candidate no better undecided one is near and
    drop their neighbours, the same choice as the greedy walk. Until
    2026-11-11 every pair was compared, ``[M, M]`` per row whatever the
    ``max_elements`` budget (now gone) said: one row of 25,000 candidates
    took 9.5 GB, where it now takes under 10 MB."""
    if position.is_floating_point():
        raise TypeError("select_by_distance takes integer sample positions")
    b, m = position.shape
    k = max(int(math.ceil(distance)) - 1, 0)
    if m == 0 or k == 0:
        return valid.clone()
    big = torch.iinfo(torch.int64).max
    order = torch.argsort(torch.where(valid, position.to(torch.int64), big), dim=-1, stable=True)
    pos = torch.gather(position.to(torch.int64), -1, order)
    pr = torch.gather(priority, -1, order)
    v = torch.gather(valid, -1, order)
    # Neighbours in position order: j near i, and j better than i (a tie to
    # the later candidate, as scipy's walk over a stable ascending sort of
    # the priorities, from its end, takes it first).
    near = (_neighbours(v, k, False) & v.unsqueeze(-1)
            & ((_neighbours(pos, k, 0) - pos.unsqueeze(-1)).abs() < distance))  # fmt: skip
    pr_j, at_j = _neighbours(pr, k, float("-inf")), _neighbours(order, k, -1)
    better = (pr_j > pr.unsqueeze(-1)) | ((pr_j == pr.unsqueeze(-1)) & (at_j > order.unsqueeze(-1)))
    rivals = near & better
    undecided = v.clone()
    kept = torch.zeros_like(v)
    while undecided.any():
        blocked = (rivals & _neighbours(undecided, k, False)).any(dim=-1)
        win = undecided & ~blocked
        kept |= win
        removed = win | (near & _neighbours(win, k, False)).any(dim=-1)
        undecided &= ~removed
    return torch.zeros_like(valid).scatter(-1, order, kept)


def _pass(value: torch.Tensor, bound) -> torch.Tensor:
    """scipy's ``_select_by_property``: ``bound`` a minimum or a (min, max)."""
    if bound is None:
        return torch.ones_like(value, dtype=torch.bool)
    if isinstance(bound, (tuple, list)):
        lo, hi = bound
        ok = torch.ones_like(value, dtype=torch.bool)
        if lo is not None:
            ok &= value >= lo
        if hi is not None:
            ok &= value <= hi
        return ok
    return value >= bound


@register
@dataclass(frozen=True)
class LocalMaxima(Stage):
    """``scipy.signal.find_peaks``, batched (module docstring). Each
    criterion is a minimum or a ``(min, max)`` pair, applied in scipy's
    order: plateau size, height, threshold, distance (samples; the taller
    first), prominence (within ``wlen`` samples), width (samples, at
    ``rel_height``). ``min_snr`` also keeps a peak only if its height above
    the trace's baseline is that many noise sigmas (at least the row's
    round-off: ``Trace.over_round_off``; version 3, 2026-12-31). Without a
    baseline stage that is the height above 0, which every ripple on an
    offset passes. The score is the prominence."""

    height: float | tuple | None = None
    threshold: float | tuple | None = None
    distance: float | None = None
    prominence: float | tuple | None = None
    width: float | tuple | None = None
    wlen: int | None = None
    rel_height: float = 0.5
    plateau_size: int | tuple | None = None
    min_snr: float | None = None
    bounds: ClassVar = {"distance": {"lo": 1}, "wlen": {"lo": 2}, "rel_height": {"lo": 0}, "plateau_size": {"lo": 0}}
    kind: ClassVar[str] = "detect"
    name: ClassVar[str] = "local_maxima"
    version: ClassVar[int] = 3  # 2: widths at rel_height 0 as scipy's

    def __call__(self, trace: Trace) -> Candidates:
        y, count = trace.y, trace.count
        peak_mask, start, end = local_maxima(y, count)
        pos, start, end, valid = padded(peak_mask, start, end)
        p = pos.clamp(min=0)
        h = torch.gather(y, -1, p)
        if self.plateau_size is not None:
            valid &= _pass((end - start + 1).to(torch.float64), self.plateau_size)
        if self.height is not None:
            valid &= _pass(h, self.height)
        if self.threshold is not None:
            # scipy compares the apex sample with its own neighbours (a flat
            # top's middle with its equal neighbours: a threshold of 0).
            left_n = torch.gather(y, -1, (p - 1).clamp(min=0))
            right_n = torch.gather(y, -1, (p + 1).clamp(max=y.shape[-1] - 1))
            valid &= _pass(h - left_n, self.threshold) & _pass(h - right_n, self.threshold)
        if self.min_snr is not None:
            # NaN where the baseline is undefined, which passes no minimum.
            base = torch.gather(trace.baseline_or_zero(), -1, p)
            valid &= (h - base) >= self.min_snr * trace.noise_at(p)
        if self.distance is not None:
            valid &= select_by_distance(pos, h, valid, math.ceil(self.distance))
        table = RangeTable.build(y, count)
        prom, lb, rb = prominences(table, y, pos, self.wlen)
        if self.prominence is not None:
            valid &= _pass(prom, self.prominence)
        w, left_ip, right_ip = widths(table, y, pos, prom, lb, rb, self.rel_height)
        if self.width is not None:
            valid &= _pass(w, self.width)
        pos = torch.where(valid, pos, torch.full_like(pos, -1))
        return Candidates(apex=pos, score=torch.where(valid, prom, torch.full_like(prom, float("-inf"))),
                          valid=valid, left=torch.where(valid, lb, -1), right=torch.where(valid, rb, -1),
                          extras={"prominence": prom, "width_samples": w, "left_ip": left_ip,
                                  "right_ip": right_ip})  # fmt: skip


def _no_candidates(b: int, device: torch.device) -> Candidates:
    e = torch.empty((b, 0), dtype=torch.int64, device=device)
    return Candidates(apex=e, score=e.to(torch.float64), valid=e.to(torch.bool), left=e, right=e)


def _template(kind: str, sigma: float, truncate: float = 4.0, *, device: torch.device | None = None) -> torch.Tensor:
    h = max(int(math.ceil(truncate * sigma)), 1)
    u = torch.arange(-h, h + 1, dtype=torch.float64, device=device) / sigma
    # Zero mean whole and unit norm; MatchedFilter makes it zero-mean again
    # over the samples each window holds.
    if kind == "gaussian":
        k = torch.exp(-0.5 * u * u)
        k = k - k.mean()
    elif kind == "ricker":
        k = (1.0 - u * u) * torch.exp(-0.5 * u * u)
        k = k - k.mean()
    else:
        raise ValueError(f"template must be 'gaussian' or 'ricker', not {kind!r}")
    return k / k.norm()


@register
@dataclass(frozen=True)
class MatchedFilter(Stage):
    """Correlation with a peak template at each width in ``widths``
    (template sigmas, in samples), each response over its row's noise (the
    MAD of the response); a peak is a local maximum of the best response at
    or above ``threshold``, kept apart by ``distance`` samples (default the
    best template's sigma, the taller first). The score is that response;
    ``extras['template_sigma']`` the template that gave it, and the
    detector's own extent is the apex ± 2 of its sigma.

    At each sample the template is made zero-mean over the samples its
    window actually holds (a row's edge or a missing sample truncates it),
    ``Σ k·w·y − (Σ k·w)(Σ w·y)/Σ w``, and scaled by its energy over them, so
    a constant gives no response anywhere. The noise is at least the row's
    round-off (``Trace.over_round_off``).

    Without a baseline stage, a cut window's template is made orthogonal to a
    line too, as a whole one is already, so that a slope or a curved
    background gives no peak at a row's ends. Half a peak there is much like a
    slope, so this has a price: a peak within a sigma or two of an end scores
    about a third of what it did, and in a row under twice the template's
    window (17 samples for a sigma of 2) peaks are lost. With a baseline stage
    none of that is done or lost, and the slope is the stage's to take off.
    Up to a row's ends, SNIP and the polynomial do; arPLS and Whittaker do for
    a straight one, not a curve; a rolling quantile and an opening do not, and
    what they leave there is a peak. A slope also answers across missing
    samples (a gap closed up is a step), at the ends of a row a moving average
    or a Gaussian smoothed (its cut windows bend a line), and, with no noise,
    in the rounding of values held in float32.

    Version 3 (2026-12-31): cut windows and the noise's floor. Before it, a
    slope of 10 sigma a sample gave a peak at the row's end scored 100, and a
    row whose response had a MAD of 0 scored nothing. Until 2026-11-11 the
    template was zero-mean only whole, so a truncated one answered a
    constant, and a MAD of 0 was divided by 1e-300: an all-ones row gave two
    peaks scored 1e300."""

    widths: tuple[float, ...] = (2.0,)
    template: str = "gaussian"
    threshold: float = 3.0
    distance: float | None = None
    bounds: ClassVar = {"widths": {"above": 0}, "template": {"choices": ("gaussian", "ricker")}, "distance": {"above": 0}}
    kind: ClassVar[str] = "detect"
    name: ClassVar[str] = "matched_filter"
    version: ClassVar[int] = 3

    def __call__(self, trace: Trace) -> Candidates:
        base = trace.baseline_or_zero()
        # A sample whose baseline is undefined has no height to answer with.
        y, valid = trace.y, trace.valid & ~torch.isnan(base)
        b, n = y.shape
        if not n:
            return _no_candidates(b, y.device)
        w = valid.to(torch.float64).reshape(b, 1, n)
        v = torch.where(valid, y - base, torch.full_like(y, float("nan"))).to(torch.float64)
        # The response is unchanged by an offset; taking the row's median
        # out first makes a constant row exactly zero, with no rounding.
        v = v - torch.nanmedian(v, dim=-1, keepdim=True).values
        v = torch.where(valid, v, torch.zeros_like(v)).reshape(b, 1, n)
        best = torch.full((b, n), float("-inf"), dtype=torch.float64, device=y.device)
        sigma_at = torch.zeros((b, n), dtype=torch.float64, device=y.device)
        for sigma in self.widths:
            k = _template(self.template, float(sigma), device=y.device)
            h = k.numel() // 2

            def corr(signal, kernel):
                return F.conv1d(signal, kernel.view(1, 1, -1), padding=h).reshape(b, n)

            count, k_sum = corr(w, torch.ones_like(k)), corr(w, k)
            n_safe = count.clamp(min=1.0)
            r = corr(v, k) - k_sum * corr(v, torch.ones_like(k)) / n_safe
            energy = corr(w, k * k) - k_sum * k_sum / n_safe
            # With no baseline, a cut window's template less its line over
            # the samples held.
            u = torch.arange(-h, h + 1, dtype=torch.float64, device=y.device)
            cut = (count < k.numel()) & (trace.baseline is None)
            mean_u = corr(w, u) / n_safe
            spread = corr(w, u * u) - n_safe * mean_u**2
            sloped = cut & (spread > 0.5)  # 0.5 for two samples side by side
            spread = torch.where(sloped, spread, torch.ones_like(spread))
            tilt = torch.where(sloped, corr(w, k * u) - k_sum * mean_u, torch.zeros_like(spread))
            r = torch.where(sloped, r - tilt * (corr(v, u) - corr(v, torch.ones_like(k)) * mean_u) / spread, r)
            energy = torch.where(sloped, energy - tilt**2 / spread, energy)
            # A window whose samples leave the template (near) constant, or a
            # line, has nothing to correlate: no response there.
            usable = valid & (count > 1) & (energy > 1e-2 * corr(w, k * k))
            r = torch.where(usable, r / torch.where(usable, energy, torch.ones_like(energy)).sqrt(),
                            torch.full_like(r, float("nan")))  # fmt: skip
            med = torch.nanmedian(r, dim=-1, keepdim=True).values
            mad = torch.nanmedian((r - med).abs(), dim=-1, keepdim=True).values * MAD_TO_SIGMA
            sigma_r = trace.over_round_off(mad)
            noisy = sigma_r > 0
            z = (r - med) / torch.where(noisy, sigma_r, torch.ones_like(sigma_r))
            z = torch.where(usable & noisy, z, torch.full_like(z, float("-inf")))
            better = z > best
            best = torch.where(better, z, best)
            sigma_at = torch.where(better, torch.full_like(sigma_at, float(sigma)), sigma_at)
        filled = torch.where(valid, best, torch.full_like(best, float("-inf")))
        left = F.pad(filled, (1, 0), value=float("-inf"))[:, :-1]
        right = F.pad(filled, (0, 1), value=float("-inf"))[:, 1:]
        is_max = valid & (filled > left) & (filled >= right) & (filled >= self.threshold)
        pos, score, sig, ok = padded(is_max, best, sigma_at)
        d = self.distance
        if ok.any():
            spacing = d if d is not None else float(max(self.widths))
            ok &= select_by_distance(pos, score, ok, max(spacing, 1.0))
        reach = torch.round(2.0 * sig).to(torch.int64)
        last = (trace.count - 1).unsqueeze(-1)
        left_b = torch.where(ok, (pos - reach).clamp(min=0), -1)
        right_b = torch.where(ok, torch.minimum(pos + reach, last), -1)
        pos = torch.where(ok, pos, torch.full_like(pos, -1))
        return Candidates(apex=pos, score=torch.where(ok, score, torch.full_like(score, float("-inf"))),
                          valid=ok, left=left_b, right=right_b, extras={"template_sigma": sig})  # fmt: skip


@register
@dataclass(frozen=True)
class RobustZ(Stage):
    """Localized outlier runs (module docstring): ``z = (y - baseline) /
    noise``, with the picker's baseline and noise, or a rolling median over
    ``window`` samples and the residual's MAD; a peak is a run with z above
    ``k_low`` that reaches ``k`` and lasts ``min_length`` samples. Its apex is
    the run's highest sample, its extent the run, its score the apex's z.
    A baseline or noise it estimated itself is handed back on the
    candidates, so that the picker measures the peaks above the baseline
    they were detected on (until 2026-11-11 the measures took a baseline of
    0, and an offset of 100 took a peak's width from 7 to 147).

    The noise is at least the row's round-off (``Trace.over_round_off``), so
    a row that is mostly one value keeps its peaks, scored 1e10 or so, and
    round-off is none. Version 2 (2026-12-31); before it the least noise was
    1e-300. A rolling median is one-sided at a row's ends: a steep slope rises
    above it there and is a peak, unless a baseline stage takes it off (which
    ones do: ``MatchedFilter``)."""

    k: float = 3.0
    k_low: float = 1.0
    min_length: int = 2
    window: int = 51
    bounds: ClassVar = {"min_length": {"lo": 1}, "window": {"lo": 1}}
    kind: ClassVar[str] = "detect"
    name: ClassVar[str] = "robust_z"
    version: ClassVar[int] = 2

    def __call__(self, trace: Trace) -> Candidates:
        y, valid = trace.y, trace.valid
        b, n = y.shape
        if not n:
            return _no_candidates(b, y.device)
        base = trace.baseline
        own_base = own_noise = None
        if base is None:
            base = own_base = rolling_quantile(y, self.window if self.window % 2 else self.window + 1, 0.5,
                                               valid=valid).to(torch.float64)  # fmt: skip
        resid = torch.where(valid, y - base, torch.full_like(y, float("nan")))
        if trace.noise is not None:
            sigma = trace.noise if trace.noise.dim() == 2 else trace.noise.unsqueeze(-1)
        else:
            med = torch.nanmedian(resid, dim=-1, keepdim=True).values
            sigma = torch.nanmedian((resid - med).abs(), dim=-1, keepdim=True).values * MAD_TO_SIGMA
            own_noise = sigma.squeeze(-1)
        z = resid / trace.over_round_off(sigma).clamp(min=1e-300)
        z = torch.where(valid, z, torch.full_like(resid, float("-inf")))
        above = valid & (z > self.k_low)
        prev = F.pad(above, (1, 0), value=False)[:, :-1]
        start = above & ~prev
        run = torch.cumsum(start.to(torch.int64), dim=-1) * above  # 1.. per row, 0 outside
        n_runs = int(run.max()) if run.numel() else 0
        if n_runs == 0:
            return replace(_no_candidates(b, y.device), baseline=own_base, noise=own_noise)
        key = (torch.arange(b, device=y.device).unsqueeze(-1) * (n_runs + 1) + run).reshape(-1)
        size = b * (n_runs + 1)
        zf = torch.where(above, z, torch.full_like(z, float("-inf"))).reshape(-1)
        idx = torch.arange(n, device=y.device).expand(b, n).reshape(-1)
        top = torch.full((size,), float("-inf"), dtype=torch.float64, device=y.device).scatter_reduce(0, key, zf, "amax")
        at_top = (zf == top[key]) & above.reshape(-1)
        apex = torch.full((size,), n, dtype=torch.int64, device=y.device).scatter_reduce(
            0, key, torch.where(at_top, idx, torch.full_like(idx, n)), "amin")  # fmt: skip
        first = torch.full((size,), n, dtype=torch.int64, device=y.device).scatter_reduce(
            0, key, torch.where(above.reshape(-1), idx, torch.full_like(idx, n)), "amin")  # fmt: skip
        last = torch.full((size,), -1, dtype=torch.int64, device=y.device).scatter_reduce(
            0, key, torch.where(above.reshape(-1), idx, torch.full_like(idx, -1)), "amax")  # fmt: skip
        shape = (b, n_runs + 1)
        top, apex, first, last = (t.reshape(shape)[:, 1:] for t in (top, apex, first, last))
        ok = (top >= self.k) & ((last - first + 1) >= self.min_length) & (apex < n)
        return Candidates(apex=torch.where(ok, apex, -1), score=torch.where(ok, top, torch.full_like(top, float("-inf"))),
                          valid=ok, left=torch.where(ok, first, -1), right=torch.where(ok, last, -1),
                          extras={"z": top}, baseline=own_base, noise=own_noise)  # fmt: skip
