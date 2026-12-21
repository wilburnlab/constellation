"""Tests for the fitted baselines of `constellation.core.signal.baseline`:
`polynomial`, `whittaker`, `arpls` and `baseline_anchors` (batched,
masked, returning the baseline), and their peak-picker stages.

The filters (`rolling_quantile`, `opening`, `snip`) are covered in
`test_core_signal_peaks.py`.
"""

from __future__ import annotations

import pytest
import torch

from constellation.core.signal.baseline import (
    _dtd_bands,
    arpls,
    baseline_anchors,
    polynomial,
    whittaker,
)
from constellation.core.signal.peaks import BASELINES, make_stage

F64 = torch.float64


def _peaks(n: int, centers: tuple[int, ...], height: float = 5.0, sigma: float = 10.0) -> torch.Tensor:
    idx = torch.arange(n, dtype=F64)
    return sum(height * torch.exp(-((idx - c) ** 2) / (2.0 * sigma**2)) for c in centers)


def _curved(n: int = 512, noise: float = 0.02, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two peaks on a parabolic baseline (0 at the edges, 1 at the centre)."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.arange(n, dtype=F64) - n / 2.0) / (n / 2.0)
    base = 1.0 - x**2
    return base + _peaks(n, (n // 3, 2 * n // 3)) + noise * torch.randn(n, dtype=F64, generator=g), base


def _dense_arpls(y: torch.Tensor, lam: float, tol: float = 1e-3, max_iter: int = 50) -> torch.Tensor:
    """Baek et al. (2015), Algorithm 1, with a dense solve: the reference
    (stopping no earlier than the first reweighted fit)."""
    n = y.numel()
    d2 = torch.diff(torch.eye(n, dtype=F64), 2, dim=0)
    h = lam * d2.T @ d2
    w = torch.ones(n, dtype=F64)
    z = y
    for it in range(max_iter):
        z = torch.linalg.solve(torch.diag(w) + h, w * y)
        d = y - z
        neg = d[d < 0]
        m, s = neg.mean(), neg.std()
        w_new = 1.0 / (1.0 + torch.exp(torch.clamp(2.0 * (d - (2.0 * s - m)) / s, -500, 500)))
        change = torch.linalg.norm(w_new - w) / torch.linalg.norm(w)
        w = w_new
        if it >= 1 and change < tol:
            break
    return z


# ── the penalty ───────────────────────────────────────────────────────


@pytest.mark.parametrize("n", [3, 4, 5, 6, 11])
def test_dtd_bands_equal_the_dense_product(n: int) -> None:
    # Until the review, n = 3 gave a main diagonal of [1, 5, 1] for [1, 4, 1].
    d2 = torch.diff(torch.eye(n, dtype=F64), 2, dim=0)
    dense = d2.T @ d2
    bands = _dtd_bands(n)
    for k in range(3):
        assert torch.allclose(bands[k, : n - k], torch.diagonal(dense, -k))


# ── whittaker ─────────────────────────────────────────────────────────


def test_whittaker_averages_noise_across_a_gap_instead_of_following_it() -> None:
    # The interpolating spline this replaced put a knot at every noisy
    # anchor sample: on pure noise (σ = 1) it swung to |632| in the gap.
    g = torch.Generator().manual_seed(0)
    y = torch.randn(4000, dtype=F64, generator=g)
    w = torch.zeros(4000, dtype=F64)
    w[:1000] = 1.0
    w[3000:] = 1.0
    base = whittaker(y, 1e7, weights=w)
    assert float(base[1000:3000].abs().max()) < 1.0
    assert float((y - base)[:1000].std()) > 0.9  # the noise is left in the corrected trace


def test_whittaker_through_anchors_recovers_a_curved_baseline_in_the_gaps() -> None:
    y, true = _curved(noise=0.0)
    anchors = _peaks(512, (512 // 3, 2 * 512 // 3)) < 1e-3
    base = whittaker(y, 1e4, weights=anchors.to(F64))
    gap = ~anchors
    assert float((base - true)[gap].abs().max()) < 0.05


@pytest.mark.parametrize("at, lam", [(4, 1e5), (100, 1e10), (0, 1.0), (5, 1.0)])
def test_whittaker_needs_two_weighted_samples_and_three_in_all(at: int, lam: float) -> None:
    # One weighted sample leaves the system singular; whether LAPACK noticed
    # depended on round-off, so it is counted instead.
    w = torch.zeros(200, dtype=F64)
    w[at] = 1.0
    assert torch.isnan(whittaker(torch.ones(200, dtype=F64), lam, weights=w)).all()
    assert torch.isnan(whittaker(torch.ones(2, dtype=F64))).all()


# ── polynomial ────────────────────────────────────────────────────────


def test_polynomial_through_anchors_recovers_a_curved_baseline_in_the_gaps() -> None:
    y, true = _curved(noise=0.02)
    anchors = _peaks(512, (512 // 3, 2 * 512 // 3)) < 1e-3
    base = polynomial(y, 2, weights=anchors.to(F64))
    assert float((base - true)[~anchors].abs().max()) < 0.03  # measured where it had no data


def test_polynomial_with_too_few_weighted_samples_is_nan() -> None:
    w = torch.zeros(50, dtype=F64)
    w[:3] = 1.0
    assert torch.isnan(polynomial(torch.ones(50, dtype=F64), 4, weights=w)).all()


# ── arpls ─────────────────────────────────────────────────────────────


def test_arpls_matches_a_dense_solve_of_baeks_algorithm() -> None:
    y, _ = _curved(n=300)
    assert torch.allclose(arpls(y, 1e4), _dense_arpls(y, 1e4), atol=1e-8)


def test_arpls_does_not_absorb_the_lines_of_a_sparse_spectrum() -> None:
    """With a few narrow lines on 32k points the first reweighting changes
    few weights; the old default (tol 0.05) stopped there and returned a
    smooth of the whole spectrum, taking 3321 of a line's 3674 area."""
    n = 32768
    x = torch.arange(n, dtype=F64)
    lines = sum(h * w**2 / ((x - c) ** 2 + w**2) for c, w, h in ((8000, 4, 300), (16000, 3, 500), (25000, 5, 200)))
    roll = 5.0 + 3.0 * torch.linspace(-1.0, 1.0, n, dtype=F64) ** 2
    g = torch.Generator().manual_seed(0)
    base = arpls(lines + roll + 0.05 * torch.randn(n, dtype=F64, generator=g), 1e7)
    near = (x > 7900) & (x < 8100)
    assert float((base - roll)[near].sum()) < 0.05 * float(lines[near].sum())


def test_arpls_recovers_a_curved_baseline_without_regions() -> None:
    y, true = _curved(n=2048)
    base = arpls(y, 1e6)
    assert float((base - true).abs().max()) < 0.1


def test_arpls_rows_are_independent_and_follow_an_offset() -> None:
    y, _ = _curved(n=1024)
    rows = torch.stack([y, y + 5.0, y.flip(0)])
    base = arpls(rows, 1e5)
    assert torch.allclose(base[0], arpls(y, 1e5), atol=1e-9)
    assert torch.allclose(base[1], base[0] + 5.0, atol=1e-6)
    assert torch.allclose(base[2], arpls(y.flip(0), 1e5), atol=1e-9)


def test_arpls_ignores_invalid_samples_and_marks_them_nan() -> None:
    y, _ = _curved(n=600)
    valid = torch.ones(600, dtype=torch.bool)
    valid[100:110] = False
    spoiled = y.clone()
    spoiled[100:110] = 1e6
    base = arpls(spoiled, 1e5, valid=valid)
    assert torch.isnan(base[100:110]).all()
    assert torch.isfinite(base[valid]).all()
    clean = arpls(y, 1e5, valid=valid)
    assert torch.allclose(base[valid], clean[valid])


def test_arpls_of_too_short_a_row_is_nan_not_an_error() -> None:
    assert torch.isnan(arpls(torch.tensor([1.0, 2.0], dtype=F64))).all()
    out = arpls(torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=F64))
    assert torch.isfinite(out).all()


# ── baseline_anchors ──────────────────────────────────────────────────


def test_anchors_find_a_baseline_far_from_zero() -> None:
    # Thresholding |y| (the function this replaced) found nothing here and
    # the region-based fits raised.
    g = torch.Generator().manual_seed(1)
    y = 5.0 + torch.randn(4000, dtype=F64, generator=g) + _peaks(4000, (2000,), height=50.0, sigma=5.0)
    anchors = baseline_anchors(y)
    assert float(anchors.float().mean()) > 0.9
    assert not bool(anchors[1985:2016].any())


def test_anchors_drop_runs_shorter_than_min_width() -> None:
    g = torch.Generator().manual_seed(2)
    y = torch.randn(600, dtype=F64, generator=g) + _peaks(600, (200, 230), height=40.0, sigma=3.0)
    wide = baseline_anchors(y, window=9, min_width=1)
    narrow = baseline_anchors(y, window=9, min_width=40)
    assert bool(wide[208:223].any())  # the short run between the peaks
    assert not bool(narrow[208:223].any())
    assert bool(narrow[:150].all()) and bool((narrow <= wide).all())


def test_anchors_are_false_where_invalid() -> None:
    y = torch.zeros(200, dtype=F64) + 0.01 * torch.randn(200, dtype=F64)
    valid = torch.ones(200, dtype=torch.bool)
    valid[50:60] = False
    assert not bool(baseline_anchors(y, valid=valid)[50:60].any())


# ── stages ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["arpls", "whittaker", "polynomial"])
def test_fitted_baselines_are_registered_stages(name: str) -> None:
    assert name in BASELINES
    stage = make_stage("baseline", name)
    g = torch.Generator().manual_seed(3)
    y, _ = _curved(n=1024, noise=0.0)
    y = y + 0.02 * torch.randn(1024, dtype=F64, generator=g)
    rows = torch.stack([y, y + 3.0])
    ok = torch.ones_like(rows, dtype=torch.bool)
    base = stage(rows, ok)
    if name == "arpls":
        direct = arpls(rows, stage.lam, tol=stage.tol, max_iter=stage.max_iter)
    else:
        anchors = baseline_anchors(rows, window=stage.window, k=stage.k, min_width=stage.min_width)
        direct = (whittaker(rows, stage.lam, weights=anchors) if name == "whittaker"
                  else polynomial(rows, stage.degree, weights=anchors))  # fmt: skip
    assert torch.equal(base, direct)
    assert torch.allclose(base[1], base[0] + 3.0, atol=1e-6)
    assert make_stage("baseline", name, **stage.identity()["parameters"]) == stage
