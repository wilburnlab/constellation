"""Many independent least-squares fits at once (core.optim.batched_lsq)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import least_squares

from constellation.core.optim.batched_lsq import NOT_FINITE, batched_least_squares


def _gaussians(b: int = 512, n: int = 25, seed: int = 0):
    g = np.random.default_rng(seed)
    x = np.linspace(-10, 10, n)[None].repeat(b, 0)
    true = np.stack([g.uniform(5, 50, b), g.uniform(-3, 3, b), g.uniform(1, 3, b)], 1)
    y = true[:, :1] * np.exp(-0.5 * ((x - true[:, 1:2]) / true[:, 2:3]) ** 2) + g.normal(scale=0.5, size=(b, n))
    p0 = np.stack([y.max(1), x[np.arange(b), y.argmax(1)], np.full(b, 2.0)], 1)
    return x, y, p0


def test_each_row_is_scipys_least_squares_fit_with_its_covariance() -> None:
    x, y, p0 = _gaussians()
    xt, yt = torch.tensor(x), torch.tensor(y)

    def residual(q, rows):
        return q[:, :1] * torch.exp(-0.5 * ((xt[rows] - q[:, 1:2]) / q[:, 2:3]) ** 2) - yt[rows]

    lower, upper = np.array([0.0, -10.0, 0.1]), np.array([1e3, 10.0, 10.0])
    out = batched_least_squares(residual, torch.tensor(p0), lower=torch.tensor(lower), upper=torch.tensor(upper))
    assert out.converged.all()
    for i in range(0, 512, 16):
        def f(q, i=i):
            return q[0] * np.exp(-0.5 * ((x[i] - q[1]) / q[2]) ** 2) - y[i]

        s = least_squares(f, p0[i], bounds=(lower, upper), xtol=1e-12, ftol=1e-12, gtol=1e-12)
        np.testing.assert_allclose(out.params[i].numpy(), s.x, atol=1e-5)
        assert out.cost[i].item() == pytest.approx(s.cost, rel=1e-8)
        cov = np.linalg.inv(s.jac.T @ s.jac) * (2 * s.cost / (x.shape[1] - 3))
        np.testing.assert_allclose(out.covariance[i].numpy(), cov, rtol=1e-4, atol=1e-8)


def test_bounds_hold_and_fixed_parameters_stay() -> None:
    x, y, p0 = _gaussians(64)
    xt, yt = torch.tensor(x), torch.tensor(y)

    def residual(q, rows):
        return q[:, :1] * torch.exp(-0.5 * ((xt[rows] - q[:, 1:2]) / q[:, 2:3]) ** 2) - yt[rows]

    upper = torch.tensor([1e3, 10.0, 1.2], dtype=torch.float64)  # a sigma bound the data would pass
    out = batched_least_squares(residual, torch.tensor(p0).clamp(max=upper), upper=upper)
    assert (out.params[:, 2] <= 1.2 + 1e-12).all()
    free = torch.ones(64, 3, dtype=torch.bool)
    free[:, 2] = False
    fixed = batched_least_squares(residual, torch.tensor(p0), free=free)
    assert torch.equal(fixed.params[:, 2], torch.tensor(p0)[:, 2])
    assert (fixed.covariance[:, 2] == 0).all()


def test_masked_residuals_do_not_count_and_rows_do_not_couple() -> None:
    x, y, p0 = _gaussians(32)
    y = y.copy()
    y[:, :5] = 1e6  # outliers, masked away
    mask = torch.ones(32, 25, dtype=torch.bool)
    mask[:, :5] = False
    xt, yt = torch.tensor(x), torch.tensor(y)

    def residual(q, rows):
        return q[:, :1] * torch.exp(-0.5 * ((xt[rows] - q[:, 1:2]) / q[:, 2:3]) ** 2) - yt[rows]

    masked = batched_least_squares(residual, torch.tensor(p0), mask=mask)
    clean = batched_least_squares(lambda q, rows: residual(q, rows)[:, 5:], torch.tensor(p0))
    assert torch.allclose(masked.params, clean.params, atol=1e-8)
    alone = batched_least_squares(lambda q, rows: residual(q, rows + 7)[:, 5:], torch.tensor(p0)[7:8])
    assert torch.allclose(alone.params[0], clean.params[7], atol=1e-8)


def test_a_fit_does_not_depend_on_the_units_of_its_intensities() -> None:
    """An exact EMG at heights 1e-6, 1 and 1e6 gives the same shape. Until
    2026-11-11 the damping carried the Jacobian's scale twice and the step
    test was dominated by the amplitude, so at 1e6 the fit stopped,
    "converged", at sigma 2.44 and tau 1.83."""
    from constellation.core.stats.peaks import PEAK_FORMS

    form = PEAK_FORMS["emg"]
    t = torch.linspace(0, 60, 121, dtype=torch.float64).expand(3, 121)
    truth = torch.tensor([[1e-6, 25.0, 2.1, 3.0], [1.0, 25.0, 2.1, 3.0], [1e6, 25.0, 2.1, 3.0]], dtype=torch.float64)
    y = form.evaluate(t, truth)
    ok = torch.ones_like(y, dtype=torch.bool)
    lower, upper = form.bounds(t, y, ok)
    start = torch.minimum(torch.maximum(form.initial(t, y, ok), lower), upper)
    out = batched_least_squares(lambda q, rows: form.evaluate(t[rows], q) - y[rows], start, lower=lower, upper=upper)
    assert out.converged.all()
    torch.testing.assert_close(out.params[:, 1:], truth[:, 1:], rtol=1e-8, atol=0.0)
    torch.testing.assert_close(out.params[:, 0] / truth[:, 0], torch.ones(3, dtype=torch.float64), rtol=1e-8, atol=0.0)


def test_an_undefined_residual_is_never_a_perfect_fit() -> None:
    """``log(p)`` is undefined at p = -1: that row fails (status -2, its
    parameters as started, cost and covariance NaN) and the row beside it
    fits. A trial step into p < 0 is refused, not taken as zero residuals.
    Until 2026-11-11 NaN residuals were zeros, so both were "perfect fits"
    (the second at p = -59)."""
    target = torch.log(torch.tensor([[2.0], [2.0], [0.01]], dtype=torch.float64))

    def residual(q, rows):
        return torch.log(q) - target[rows]

    out = batched_least_squares(residual, torch.tensor([[-1.0], [1.0], [10.0]], dtype=torch.float64))
    assert out.status.tolist()[0] == -2 and not out.converged[0]
    assert out.params[0].item() == -1.0 and torch.isnan(out.cost[0]) and torch.isnan(out.covariance[0]).all()
    assert out.converged[1:].all()
    torch.testing.assert_close(out.params[1:, 0], torch.tensor([2.0, 0.01], dtype=torch.float64), rtol=1e-10, atol=0.0)
    assert (out.cost[1:] < 1e-20).all()


def _line_fit(scale: list[float]):
    """``2 + 3x`` fitted from 0, its residuals times each row's ``scale``."""
    x, s = torch.linspace(-1, 1, 20, dtype=torch.float64), torch.tensor(scale, dtype=torch.float64)
    return batched_least_squares(lambda p, rows: s[rows, None] * (p[:, :1] + p[:, 1:] * x - (2 + 3 * x)),
                                 torch.zeros((len(scale), 2), dtype=torch.float64))  # fmt: skip


@pytest.mark.parametrize("huge", [1e155, 1e160, 1e200, 1e300])
def test_a_row_that_overflows_is_refused_alone(huge: float) -> None:
    """Its normal matrix went to ``lstsq``, which raised for the batch."""
    fit = _line_fit([1.0, huge, 1e-3])
    alone = _line_fit([1.0, 1e-3])
    assert fit.status[1] == NOT_FINITE and not fit.converged[1] and fit.covariance[1].isnan().all()
    assert torch.equal(fit.params[[0, 2]], alone.params) and fit.converged[[0, 2]].all()
    torch.testing.assert_close(alone.params, torch.tensor([[2.0, 3.0]] * 2, dtype=torch.float64))


def _constant_fit(residual, **options):
    """Row 0 fits a mean of 3; row 1 is ``residual(p)``."""
    ones = torch.ones(20, dtype=torch.float64)

    def both(p, rows):
        return torch.where(rows.unsqueeze(-1) == 0, p - 3 * ones, residual(p) * ones)

    fit = batched_least_squares(both, torch.zeros((2, 1), dtype=torch.float64), **options)
    assert fit.converged[0] and float(fit.params[0]) == pytest.approx(3.0)
    return fit


def test_an_overflow_anywhere_is_never_a_converged_fit() -> None:
    signs = torch.tensor([1.0, -1.0], dtype=torch.float64).repeat(10)
    steep = _constant_fit(lambda p: 1e155 * (p - 1e-10))  # the normal matrix and the gradient test's norms
    assert steep.status[1] == NOT_FINITE and steep.cost[1].isfinite()
    unmoved = _constant_fit(lambda p: p + 1e160 * signs)  # only the cost, at every parameter
    assert unmoved.status[1] == NOT_FINITE and unmoved.cost[1].isinf()
    damped = _constant_fit(lambda p: 1e150 * (p - 1), damping=1e10)  # only the damped matrix
    assert damped.status[1] == NOT_FINITE and damped.cost[1].isfinite()


@pytest.mark.parametrize("last", [lambda a: a[..., 0], lambda a: 3 * a[..., 0], lambda a: a[..., 0] + a[..., 1]],
                         ids=["duplicate", "scaled", "sum"])  # fmt: skip
@pytest.mark.parametrize("n", [8, 200])
def test_a_covariance_the_data_do_not_determine_is_nan(last, n: int) -> None:
    """Singular but for round-off, the normal matrix has an inverse: variances
    of 1e14 or below 0. A nearly collinear column (cosine 1 - 5e-11) is
    still determined."""
    g = torch.Generator().manual_seed(0)
    a = torch.randn((100, n, 4), dtype=torch.float64, generator=g)
    b = torch.randn((100, n), dtype=torch.float64, generator=g)
    near = a.clone()
    a[..., 3], near[..., 3] = last(a), last(a) + 1e-5 * a[..., 3]
    units = torch.tensor([1e-6, 1.0, 1e6, 1e3], dtype=torch.float64)  # each parameter in its own

    def fit(m: torch.Tensor):
        return batched_least_squares(lambda p, rows: (m[rows] @ p.unsqueeze(-1)).squeeze(-1) - b[rows],
                                     torch.zeros((100, 4), dtype=torch.float64))  # fmt: skip

    assert fit(a).covariance.isnan().all() and fit(a * units).covariance.isnan().all()
    for m in (near, near * units):
        assert (torch.diagonal(fit(m).covariance, dim1=-2, dim2=-1) > 0).all()


def test_a_fit_without_parameters_is_its_own_cost() -> None:
    fit = batched_least_squares(lambda p, rows: torch.ones((len(rows), 4), dtype=torch.float64), torch.zeros((3, 0)))
    assert fit.params.shape == (3, 0) and torch.equal(fit.cost, torch.full((3,), 2.0, dtype=torch.float64))


@pytest.mark.parametrize("far", [1e153, 1e154, 1e155])
def test_a_first_cost_out_of_range_is_not_a_converged_one(far: float) -> None:
    """``inf <= ftol * inf``: one step was taken for the whole fit."""
    fit = _constant_fit(lambda p: p - far)
    assert not fit.converged[1] or float(fit.params[1]) == pytest.approx(far, rel=1e-9)
    assert fit.converged[1] or far >= 1e154


def test_residuals_that_underflow_are_no_fit() -> None:
    fit = _line_fit([1.0, 1e-165, 1e-140])
    assert fit.status[1] == NOT_FINITE and fit.converged[[0, 2]].all()
    torch.testing.assert_close(fit.params[2], fit.params[0])


def test_a_row_whose_every_step_is_refused_keeps_its_answer() -> None:
    """The start is the best of what is defined, and with no step tolerance
    the damping grows out of range: that is no overflow of the residuals."""
    fit = batched_least_squares(
        lambda p, rows: torch.where(p <= 0, p - 1.0, float("nan")) * torch.ones(6, dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64), xtol=0.0)  # fmt: skip
    assert fit.converged.all() and fit.params.tolist() == [[0.0]]
    assert float(fit.covariance) == pytest.approx(0.2)


@pytest.mark.parametrize("far", [15, 25, 27, 27.5, 30, 38, 45])
def test_a_parameter_of_no_effect_does_not_refuse_its_row(far: float) -> None:
    """A second component so far out that the squares of its derivatives
    underflow: the first is fitted all the same."""
    x = torch.arange(40, dtype=torch.float64)
    bump = lambda p: p[:, :1] * torch.exp(-0.5 * ((x - p[:, 1:2]) / p[:, 2:3]) ** 2)  # noqa: E731
    y = bump(torch.tensor([[100.0, 20.0, 3.0]]))
    start = torch.tensor([[80.0, 19.0, 2.5, 50.0, 39 + 2.0 * far, 2.0]], dtype=torch.float64)
    fit = batched_least_squares(lambda p, rows: bump(p[:, :3]) + bump(p[:, 3:]) - y, start)
    assert fit.converged.all() and fit.params[0, :3].tolist() == pytest.approx([100, 20, 3], rel=1e-3)


def test_residuals_lost_at_the_start_are_no_fit_and_after_it_an_exact_one() -> None:
    y = torch.tensor([[1e-165, 2e-165, 4e-165], [0.0, 0.0, 0.0]], dtype=torch.float64)
    start = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    fit = batched_least_squares(lambda p, rows: p - y[rows], start, xtol=0.0, ftol=0.0)
    assert fit.status[0] == NOT_FINITE and fit.converged[1] and abs(float(fit.params[1])) < 1e-150


def test_derivatives_that_all_underflow_are_no_fit() -> None:
    """A parameter in units of 1e170, alone and beside one of ordinary size."""
    y = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    lost = batched_least_squares(lambda p, rows: 1e-170 * p - y, torch.zeros((1, 1), dtype=torch.float64))
    assert lost.status[0] == NOT_FINITE
    beside = batched_least_squares(lambda p, rows: 1e-170 * p[:, :1] + p[:, 1:] - y, torch.zeros((1, 2), dtype=torch.float64))
    assert beside.converged.all() and float(beside.params[0, 1]) == pytest.approx(7 / 3)


@pytest.mark.parametrize("height, sigma", [(100.0, 1.0), (100.0, 0.03), (1e-150, 1.0)])
def test_an_exact_start_is_a_fit_though_its_residuals_underflow(height: float, sigma: float) -> None:
    """The data are 0 where the model's tails are 1e-169, or a digit off."""
    x = torch.arange(40, dtype=torch.float64)
    bump = lambda p: p[:, :1] * torch.exp(-0.5 * ((x - p[:, 1:2]) / p[:, 2:3]) ** 2)  # noqa: E731
    start = torch.tensor([[height, 10.0, sigma]], dtype=torch.float64)
    y = bump(start) * (1 + 2**-52)
    y = torch.where(y < 1e-160, 0.0, y) if height > 1 else y
    y = torch.where(y > 1, bump(start), y)
    fit = batched_least_squares(lambda p, rows: bump(p) - y, start)
    assert fit.converged.all() and fit.params[0].tolist() == pytest.approx([height, 10.0, sigma], rel=1e-9)
