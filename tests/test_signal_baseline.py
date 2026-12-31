"""Tests for the fitted baselines of `constellation.core.signal.baseline`:
`polynomial`, `whittaker`, `arpls` and `baseline_anchors` (batched,
masked, returning the baseline), and their peak-picker stages.

The filters (`rolling_quantile`, `opening`, `snip`) are covered in
`test_core_signal_peaks.py`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import torch

from constellation.core.signal.baseline import (
    arpls,
    baseline_anchors,
    polynomial,
    snip,
    stiffness_for_period,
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


# ── the penalized solve ───────────────────────────────────────────────


@pytest.mark.parametrize("n", [3, 4, 5, 6, 11, 40])
@pytest.mark.parametrize("lam", [0.5, 1e4])
def test_whittaker_equals_the_dense_normal_equations(n: int, lam: float) -> None:
    g = torch.Generator().manual_seed(n)
    y, w = torch.randn(n, dtype=F64, generator=g), torch.rand(n, dtype=F64, generator=g)
    w[n // 2] = 0.0
    d2 = torch.diff(torch.eye(n, dtype=F64), 2, dim=0)
    dense = torch.linalg.solve(torch.diag(w) + lam * d2.T @ d2, w * y)
    assert torch.allclose(whittaker(y, lam, weights=w), dense, atol=1e-9)


@pytest.mark.parametrize("lam", [1e5, 1e9, 1e13])
@pytest.mark.parametrize("held", [(0, 100), (30000, 30100)])
def test_whittaker_returns_a_straight_baseline_across_any_gap(lam: float, held: tuple[int, int]) -> None:
    """A straight line costs no penalty, so it is the exact answer. The
    normal equations this replaced were off by hundreds, or raised."""
    n = 65536
    y = 5.0 + 0.01 * torch.arange(n, dtype=F64)
    w = torch.zeros(n, dtype=F64)
    w[held[0] : held[1]] = 1.0
    w[-50:] = 1.0
    assert float((whittaker(y, lam, weights=w) - y).abs().max()) < 1e-4
    w[-50:] = 0.0  # held at one place only: the line goes on
    assert float((whittaker(y, lam, weights=w) - y).abs().max()) < 1e-4


def test_one_undefined_row_leaves_the_others_of_its_batch() -> None:
    rows = torch.stack([_curved(n=4096)[0], torch.full((4096,), 7.0, dtype=F64), torch.arange(4096, dtype=F64)])
    w = torch.ones_like(rows)
    w[1] = 0.0
    w[2, 40:] = 0.0
    base = whittaker(rows, 1e12, weights=w)
    assert torch.isnan(base[1]).all()
    assert torch.allclose(base[0], whittaker(rows[0], 1e12))
    assert torch.allclose(base[2], rows[2], atol=1e-6)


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


def test_the_whittaker_stage_keeps_near_the_noise_in_a_wide_gap() -> None:
    """At a fixed lam of 1e5 the curve swung 24 to 116 sigma across gaps of
    this width; the stage's default follows the gap."""
    g = torch.Generator().manual_seed(4)
    x = torch.arange(65536, dtype=F64)
    y = torch.randn(4, 65536, dtype=F64, generator=g)
    y[:, 16384:49152] += (2000.0 * (1 + 0.2 * torch.sin(x / 4.0)))[16384:49152]
    base = make_stage("baseline", "whittaker")(y, torch.ones_like(y, dtype=torch.bool))
    assert float(base[:, 20000:45000].abs().max()) < 5.0


# ── polynomial ────────────────────────────────────────────────────────


def test_polynomial_through_anchors_recovers_a_curved_baseline_in_the_gaps() -> None:
    y, true = _curved(noise=0.02)
    anchors = _peaks(512, (512 // 3, 2 * 512 // 3)) < 1e-3
    base = polynomial(y, 2, weights=anchors.to(F64))
    assert float((base - true)[~anchors].abs().max()) < 0.03  # measured where it had no data


def test_polynomial_is_undefined_where_its_samples_do_not_hold_it() -> None:
    """Carried past its last anchors it left hundreds of line heights behind."""
    n = 2000
    y = 0.1 * torch.randn(n, dtype=F64, generator=torch.Generator().manual_seed(0))
    weights = torch.zeros(n, dtype=F64)
    weights[100:700] = 1.0
    base = polynomial(torch.stack([y, y]), 4, weights=torch.stack([weights, torch.ones(n, dtype=F64)]))
    held = ~torch.isnan(base[0])
    u = torch.linspace(-1.0, 1.0, n, dtype=F64).unsqueeze(-1) ** torch.arange(5)
    spread = (torch.linalg.pinv(weights.unsqueeze(-1) * u).T @ u.T).square().sum(0)
    assert torch.equal(held, spread <= 1.0)  # its variance, over a sample's
    assert bool(held[100:700].all()) and not bool(held[1200:].any())
    assert float(base[0][held].abs().max()) < 0.4  # a sigma of 0.1, held to one sample's
    assert not bool(torch.isnan(base[1]).any())
    assert torch.equal(torch.isnan(polynomial(y, 4, weights=1e-6 * weights)), ~held)  # whatever the weights' scale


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


def test_a_polynomial_of_fewer_samples_than_coefficients_is_nan_not_an_error() -> None:
    assert bool(torch.isnan(polynomial(torch.arange(3.0), degree=4)).all())


def test_arpls_of_too_short_a_row_is_nan_not_an_error() -> None:
    assert torch.isnan(arpls(torch.tensor([1.0, 2.0], dtype=F64))).all()
    out = arpls(torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=F64))
    assert torch.isfinite(out).all()


def test_arpls_makes_at_least_one_reweighted_fit() -> None:
    y, _ = _curved(n=300)
    for bad in (0, 1):
        with pytest.raises(ValueError, match="max_iter"):
            arpls(y, 1e4, max_iter=bad)


# ── parameters ────────────────────────────────────────────────────────


@pytest.mark.parametrize("fit", [
    lambda y: polynomial(y, 2.5),
    lambda y: polynomial(y, -1),
    lambda y: whittaker(y, float("nan")),
    lambda y: whittaker(y, float("inf")),
    lambda y: whittaker(y, 0.0),
    lambda y: arpls(y, -1.0),
    lambda y: arpls(y, tol=float("nan")),
    lambda y: arpls(y, max_iter=2.5),
    lambda y: whittaker(y, weights=torch.full_like(y, float("nan"))),
    lambda y: polynomial(y, weights=torch.full_like(y, float("inf"))),
    lambda y: baseline_anchors(y, k=float("nan")),
    lambda y: baseline_anchors(y, window=33.5),
    lambda y: baseline_anchors(y, min_width=0),
    lambda y: whittaker(torch.complex(y, y)),
    lambda y: arpls(torch.complex(y, y)),
    lambda y: polynomial(torch.complex(y, y)),
    lambda y: baseline_anchors(torch.complex(y, y)),
])  # fmt: skip
def test_a_fit_refuses_parameters_it_cannot_use(fit) -> None:
    with pytest.raises((TypeError, ValueError)):
        fit(_curved(n=300)[0])


@pytest.mark.parametrize("name, bad", [
    ("arpls", {"lam": float("nan")}), ("arpls", {"max_iter": 1}), ("arpls", {"tol": -1.0}),
    ("whittaker", {"lam": 0.0}), ("whittaker", {"window": 32}), ("whittaker", {"k": 0.0}),
    ("polynomial", {"degree": 2.5}), ("polynomial", {"min_width": 0}),
])  # fmt: skip
def test_a_stage_refuses_its_parameters_when_it_is_made(name: str, bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        make_stage("baseline", name, **bad)


def test_numpy_parameters_give_the_same_stage() -> None:
    a = make_stage("baseline", "arpls", lam=np.float64(1e6), max_iter=np.int64(20))
    b = make_stage("baseline", "arpls", lam=1000000, max_iter=20)
    assert a.identity() == b.identity()
    json.dumps(a.identity())


@pytest.mark.parametrize("fit", [polynomial, whittaker, arpls])
def test_a_row_is_fitted_alone_as_in_a_batch(fit) -> None:
    y = torch.stack([_curved(n=700, seed=s)[0] * 10.0**s for s in range(5)])
    assert torch.equal(fit(y), torch.stack([fit(row) for row in y]))


@pytest.mark.parametrize("fit", [arpls, whittaker, lambda y, lam: whittaker(y, 1.0, weights=torch.full_like(y, 1.0 / lam))])
def test_a_stiffness_lost_to_round_off_is_refused(fit) -> None:
    """At 1e-20 the curve across a gap was half wrong."""
    with pytest.raises(ValueError, match="lam"):
        fit(_curved(n=300)[0], 1e-20)


# ── baseline_anchors ──────────────────────────────────────────────────


def test_anchors_find_a_baseline_far_from_zero() -> None:
    # Thresholding |y| (the function this replaced) found nothing here and
    # the region-based fits raised.
    g = torch.Generator().manual_seed(1)
    y = 5.0 + torch.randn(4000, dtype=F64, generator=g) + _peaks(4000, (2000,), height=50.0, sigma=5.0)
    anchors = baseline_anchors(y)
    assert float(anchors.float().mean()) > 0.9
    assert not bool(anchors[1985:2016].any())


@pytest.mark.parametrize("smooth", [1, 4, 16])
def test_anchors_find_noise_whose_neighbours_are_correlated(smooth: int) -> None:
    """Line broadening and zero-filling correlate neighbouring samples. A
    sigma from their differences is then far too small, and about a tenth of
    a spectrum of noise was called baseline."""
    g = torch.Generator().manual_seed(5)
    kernel = torch.exp(-0.5 * (torch.arange(-64, 65, dtype=F64) / smooth) ** 2).reshape(1, 1, -1)
    noise = torch.nn.functional.conv1d(torch.randn(1, 1, 16512, dtype=F64, generator=g), kernel).squeeze()
    noise = noise / noise.std()
    assert float(baseline_anchors(noise, window=129).double().mean()) > 0.9
    y = noise + _peaks(noise.numel(), (8000,), height=100.0, sigma=20.0)
    anchors = baseline_anchors(y, window=129)
    assert float(anchors.double().mean()) > 0.85 and not bool(anchors[7950:8051].any())


def test_anchors_of_a_trace_without_noise() -> None:
    y = 3.0 + _peaks(2000, (1000,), sigma=5.0)
    anchors = baseline_anchors(y)
    assert bool(anchors[:900].all()) and not bool(anchors[985:1016].any())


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
    from constellation.core.signal.baseline import stiffness_for_gaps

    assert name in BASELINES
    stage = make_stage("baseline", name)
    g = torch.Generator().manual_seed(3)
    y, _ = _curved(n=1024, noise=0.0)
    y = y + 0.02 * torch.randn(1024, dtype=F64, generator=g)
    rows = torch.stack([y, y + 3.0])
    ok = torch.ones_like(rows, dtype=torch.bool)
    base = stage(rows, ok)
    args = {"window": stage.window, "k": stage.k, "min_width": stage.min_width}
    anchors = baseline_anchors(rows, **args)
    if name == "arpls":
        anchors |= baseline_anchors(rows - whittaker(rows, stage.lam), **args)
        direct = arpls(rows, stage.lam, tol=stage.tol, max_iter=stage.max_iter, start=anchors)
    else:
        direct = (whittaker(rows, stiffness_for_gaps(anchors), weights=anchors) if name == "whittaker"
                  else polynomial(rows, stage.degree, weights=anchors))  # fmt: skip
    assert torch.equal(base, direct)
    assert torch.allclose(base[1], base[0] + 3.0, atol=1e-6)
    assert make_stage("baseline", name, **stage.identity()["parameters"]) == stage


# ── snip ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("level", [-50.0, -1.0, 0.0, 200.0])
def test_snip_finds_a_baseline_at_any_level(level: float) -> None:
    """Negative values were clamped to 0 by the transform: on a baseline of
    -50 the result was 0, or the trace itself."""
    y = level + _peaks(400, (200,), height=30.0, sigma=5.0)
    assert float((snip(y, 30) - level).abs().max()) < 0.5


# ── devices ───────────────────────────────────────────────────────────


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name", ["arpls", "whittaker", "polynomial"])
def test_fitted_baselines_run_on_the_device_of_their_trace(name: str) -> None:
    y, _ = _curved(n=1024)
    ok = torch.ones(1, 1024, dtype=torch.bool)
    stage = make_stage("baseline", name)
    try:
        out = stage(y[None].cuda(), ok.cuda())
    except RuntimeError as e:
        pytest.fail(f"tensors on two devices: {e}")
    assert out.device.type == "cuda"
    assert torch.allclose(out.cpu(), stage(y[None], ok), atol=1e-8)
    assert torch.equal(baseline_anchors(y.cuda()).cpu(), baseline_anchors(y))


# ── the solve ─────────────────────────────────────────────────────────


def test_a_small_weight_still_counts_and_a_negligible_one_does_not() -> None:
    y, _ = _curved(n=40)
    w = torch.ones(40, dtype=F64)
    w[:6] = w[-9:] = 1e-5  # at the ends, where a dropped weight leaves the curve straight
    d2 = torch.diff(torch.eye(40, dtype=F64), n=2, dim=0)
    dense = torch.linalg.solve(torch.diag(w) + 1e-3 * d2.T @ d2, w * y)
    assert torch.allclose(whittaker(y, 1e-3, weights=w), dense, atol=1e-9)
    lone = torch.full((40,), 1e-20, dtype=F64)
    lone[7] = 1.0
    assert torch.isnan(whittaker(y, 1.0, weights=lone)).all()


def test_a_row_that_cannot_be_solved_does_not_stop_its_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.linalg

    y = torch.stack([_curved(n=50, seed=s)[0] for s in range(3)])
    want, solve, calls = whittaker(y, 10.0), scipy.linalg.solve_banded, []

    def second_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise scipy.linalg.LinAlgError("singular matrix")
        return solve(*args, **kwargs)

    monkeypatch.setattr(scipy.linalg, "solve_banded", second_fails)
    got = whittaker(y, 10.0)
    assert torch.isnan(got[1]).all() and torch.equal(got[[0, 2]], want[[0, 2]])


def test_anchors_of_a_flat_trace_whose_mean_rounds() -> None:
    y = 0.1 + _peaks(2000, (1000,), sigma=5.0)
    assert bool(baseline_anchors(y)[:900].all())
    for value in (0.1, 1.0 / 3.0, 1e6 / 3.0):  # the sigma is 0, or round-off as the windows' spread is
        for window in (7, 31, 33):
            flat = torch.full((4096,), value, dtype=F64)
            assert bool(baseline_anchors(flat, window=window).all())


def test_stage_versions() -> None:
    """Raised with what the stages compute: a result names the version that made it."""
    assert [make_stage("baseline", n).version for n in ("snip", "arpls", "whittaker", "polynomial")] == [2, 2, 2, 2]


def test_arpls_says_when_it_stopped_before_it_settled() -> None:
    """A crowded trace takes 200 fits from weights of 1, and 50 left 60 % of its area in the baseline."""
    y = _peaks(4000, tuple(range(1000, 3000, 12)), sigma=5.0) * 30.0
    y = y + torch.randn(4000, dtype=F64, generator=torch.Generator().manual_seed(0))
    with pytest.warns(UserWarning, match="still moving"):
        arpls(y, 1e9, max_iter=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        arpls(y, 1e9, max_iter=500)


def test_arpls_from_anchors_settles_under_a_crowd() -> None:
    n = 4096
    g = torch.Generator().manual_seed(1)
    x = torch.arange(n, dtype=F64)
    at, tall = 400.0 + 3000.0 * torch.rand(1000, 1, dtype=F64, generator=g), 30.0 * torch.rand(1000, 1, dtype=F64, generator=g)
    lines = (tall / (1.0 + ((x - at) / 4.0) ** 2)).sum(0)
    y = lines + torch.randn(n, dtype=F64, generator=g)
    kept = [float((y - make_stage("baseline", "arpls", lam=4e7, max_iter=500, start=start)(y[None], torch.ones(1, n, dtype=torch.bool))[0]).sum()
                  / lines.sum()) for start in ("anchors", "ones")]  # fmt: skip
    assert kept[0] > 0.85 > 0.6 > kept[1]


@pytest.mark.parametrize("bad", [float("nan"), -1.0])
def test_arpls_refuses_impossible_starting_weights(bad: float) -> None:
    with pytest.raises(ValueError, match="weights"):
        arpls(torch.randn(100, dtype=F64), start=torch.full((100,), bad, dtype=F64))


@pytest.mark.parametrize("small", [0.0, 1e-20])
def test_arpls_does_not_start_from_under_three_samples(small: float) -> None:
    y = _peaks(500, (200,)) + 0.1 * torch.randn(500, dtype=F64, generator=torch.Generator().manual_seed(0))
    start = torch.zeros(500, dtype=F64)
    start[10], start[11], start[12] = 1.0, small, small
    assert torch.equal(arpls(y, start=start), arpls(y))
    start[400] = 1.0  # two
    assert torch.equal(arpls(y, start=start), arpls(y))


def test_a_steep_baseline_does_not_hide_its_samples() -> None:
    """Over 1,000 sigmas of climb no window of 33 samples looked flat but at the crests."""
    n = 8192
    roll = 1000.0 * torch.cos(2 * torch.pi * torch.arange(n, dtype=F64) / n)
    y = (roll + torch.randn(n, dtype=F64, generator=torch.Generator().manual_seed(0)))[None]
    base = make_stage("baseline", "whittaker", lam=stiffness_for_period(n / 8))(y, torch.ones_like(y, dtype=torch.bool))
    assert float((base - roll).pow(2).mean().sqrt()) < 3.0


def test_a_period_too_long_to_have_a_stiffness_is_refused() -> None:
    with pytest.raises(ValueError, match="period"):
        stiffness_for_period(1e90)
