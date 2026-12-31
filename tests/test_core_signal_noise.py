"""``segment_sd``: one sigma for a row, whatever part of it is odd."""

from __future__ import annotations

import pytest
import torch

from constellation.core.signal import baseline_anchors, rolling_quantile, segment_sd, whittaker
from constellation.core.signal.baseline import stiffness_for_gaps
from constellation.core.signal.noise import _drawn_runs
from constellation.core.signal.peaks import make_stage

F64 = torch.float64
N = 16384


def _noise(rows: int = 8, *, correlation: float = 0.0, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(rows, 1, N + 256, dtype=F64, generator=g)
    if correlation:
        u = torch.arange(-128, 129, dtype=F64) / correlation
        y = torch.nn.functional.conv1d(y, torch.exp(-0.5 * u * u).reshape(1, 1, -1))
    y = y.squeeze(1)[:, :N]
    return y / y.std()


def _with_lines(y: torch.Tensor, lines: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.arange(N, dtype=F64)
    y = y.clone()
    for row in y:
        for center, width, height in torch.rand(lines, 3, dtype=F64, generator=g).tolist():
            w = 2.0 + 6.0 * width
            row += 10.0 ** (1.0 + 2.0 * height) / (1.0 + ((x - center * N) / w) ** 2)
    return y


def _zero(y, part):
    y[:, part] = 0.0


def _quieter(y, part, by):
    y[:, part] *= by


@pytest.mark.parametrize("correlation", [0.0, 3.0])
@pytest.mark.parametrize("change", [
    None,
    lambda y: _zero(y, slice(0, 1024)),  # dead time
    lambda y: _zero(y, slice(6000, 7000)),  # a blanked solvent
    lambda y: _zero(y, slice(0, 7000)),  # too much for the quietest segments to be few
    lambda y: _quieter(y, slice(-1024, None), 0.3),
    lambda y: _quieter(y, slice(0, 800), 0.1),
    lambda y: (_quieter(y, slice(0, 800), 0.1), _quieter(y, slice(-800, None), 0.1)),
])  # fmt: skip
def test_an_odd_stretch_does_not_set_the_rows_sigma(change, correlation: float) -> None:
    """The smallest segment did: 1,000 blanked points made it 0."""
    y = _noise(correlation=correlation)
    if change is not None:
        change(y)
    sigma = segment_sd(y)
    assert float(sigma.min()) > 0.85 and float(sigma.max()) < 1.15


@pytest.mark.parametrize("lines", [30, 60, 120])
def test_lines_in_most_segments_leave_the_noise(lines: int) -> None:
    sigma = segment_sd(_with_lines(_noise(), lines))
    assert float(sigma.min()) > 0.85 and float(sigma.max()) < 1.2


def test_lines_and_quiet_edges_together() -> None:
    y = _with_lines(_noise(), 30)
    for part in (slice(0, 500), slice(-500, None)):
        noise = _noise()[:, part]
        y[:, part] -= 0.9 * noise
    assert float(segment_sd(y).min()) > 0.85


def _crowd(rows: int, share: float, *, correlation: float = 0.0, both_signs: bool = False, height: float = 30.0):
    """Noise with overlapping Lorentzian lines, a new one every 3 samples,
    over the middle ``share`` of the row."""
    noise = _noise(rows, correlation=correlation, seed=2)
    g = torch.Generator().manual_seed(5)
    comb = torch.zeros(rows, 1, N, dtype=F64)
    lo, hi = round(N * (1 - share) / 2), round(N * (1 + share) / 2)
    at = torch.randint(lo, hi, (rows, (hi - lo) // 3), generator=g)
    tall = -torch.log(torch.rand(at.shape, dtype=F64, generator=g)) * height
    if both_signs:
        tall *= torch.sign(torch.randn(at.shape, dtype=F64, generator=g))
    comb.squeeze(1).scatter_add_(1, at, tall)
    x = torch.arange(-100, 101, dtype=F64)
    return noise + torch.nn.functional.conv1d(comb, (1.0 / (1.0 + (x / 8.0) ** 2)).reshape(1, 1, -1), padding=100).squeeze(1)


@pytest.mark.parametrize("correlation", [0.0, 3.0])
@pytest.mark.parametrize("both_signs", [False, True])
@pytest.mark.parametrize("share", [0.6, 0.7, 0.75, 0.8, 0.85, 0.9])
def test_crowded_lines_are_not_the_noise(share: float, both_signs: bool, correlation: float) -> None:
    """Lines that filled 70 % of a row were the level most segments agreed
    on: a sigma 30 times too large, and a baseline drawn through them."""
    sigma = segment_sd(_crowd(8, share, both_signs=both_signs, correlation=correlation))
    assert float(sigma.min()) > 0.75 and float(sigma.max()) < 1.4


def test_crowded_lines_and_quiet_ends_together() -> None:
    y = _crowd(8, 0.6)
    for part in (slice(0, 500), slice(-500, None)):
        y[:, part] *= 0.2
    sigma = segment_sd(y)
    assert float(sigma.min()) > 0.8 and float(sigma.max()) < 1.3


@pytest.mark.parametrize("correlation", [0.0, 3.0, 8.0])
@pytest.mark.parametrize("share", [0.02, 0.05, 0.1, 0.15])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_stretch_drawn_as_a_straight_line_is_no_noise(correlation: float, share: float, dtype: torch.dtype) -> None:
    """A solvent interpolated over left round-off for the quietest level, and
    a zero-filled row's own noise was too smooth beside it to be noise."""
    y = _noise(correlation=correlation) + 5.0
    a, b = N // 2, N // 2 + round(share * N)
    y[:, a:b] = y[:, a : a + 1] + (y[:, b : b + 1] - y[:, a : a + 1]) * torch.linspace(0.0, 1.0, b - a, dtype=F64)
    sigma = segment_sd(y.to(dtype).to(F64))  # float64 may hold what float32 made
    assert float(sigma.min()) > 0.7 and float(sigma.max()) < 1.2


def _drawn_over(y: torch.Tensor, share: float = 0.1) -> torch.Tensor:
    a, b = N // 2, N // 2 + round(share * N)
    y = y.clone()
    y[:, a:b] = y[:, a : a + 1] + (y[:, b : b + 1] - y[:, a : a + 1]) * torch.linspace(0.0, 1.0, b - a, dtype=F64)
    return y


@pytest.mark.parametrize("bend", [0.0, 1e-4])
@pytest.mark.parametrize("tall", [1e6, 1e8])
def test_a_drawn_stretch_is_left_out_beside_a_value_that_dwarfs_the_noise(tall: float, bend: float) -> None:
    """Float32's share of so tall a value took all the noise for round-off,
    which switched the rule off; and a line that a baseline was subtracted
    from is bent by more than float64's."""
    y = _noise(correlation=8.0)
    y[:, 700:710] += tall
    y = _drawn_over(y)
    y[:, N // 2 : N // 2 + N // 10 : 2] += bend  # of a noise of 1
    sigma = segment_sd(y)
    assert float(sigma.min()) > 0.7 and float(sigma.max()) < 1.2


@pytest.mark.parametrize("bend, left_out", [(2e-7, True), (3e-6, False)])
def test_the_round_off_share_lies_between_float32_and_a_real_bend(bend: float, left_out: bool) -> None:
    y = torch.zeros(1, 200, dtype=F64)
    y[:, 0] = 1.0
    y[:, 50:150:2] = bend
    got = _drawn_runs(y)[0, 60:140]
    assert bool(got.all()) if left_out else not bool(got.any())


def test_each_row_is_judged_by_its_own_share() -> None:
    """A row drawn over in float32 beside one whose tall value needs a finer share."""
    first = _drawn_over(_noise(rows=1, correlation=8.0) + 5.0).to(torch.float32).to(F64)
    second = _noise(rows=1, correlation=8.0, seed=1)
    second[:, 700:710] += 1e8
    second = _drawn_over(second)
    together = segment_sd(torch.cat([first, second, torch.zeros_like(first)]))  # and one without noise
    assert torch.equal(together[:2], torch.cat([segment_sd(first), segment_sd(second)]))
    assert float(together[:2].min()) > 0.7 and float(together[2]) == 0.0


@pytest.mark.parametrize("length, drawn", [(7, 0), (8, 8), (40, 40)])
@pytest.mark.parametrize("slope", [0.0, 0.37])
def test_a_run_of_eight_on_one_line_is_drawn_with_both_its_ends(length: int, drawn: int, slope: float) -> None:
    y = _noise()[:1, :200].clone()
    y[:, 90 : 90 + length] = 1.3 + slope * torch.arange(length, dtype=torch.float32).to(F64) / 3.0
    got = _drawn_runs(y)[0]
    assert int(got.sum()) == drawn and int(got[90 : 90 + length].sum()) == drawn


@pytest.mark.parametrize("dtype, tall", [(torch.float32, 1e2), (torch.float32, 1e3), (torch.float32, 1e6), (torch.float64, 1e12)])
@pytest.mark.parametrize("correlation", [0.0, 8.0])
def test_smooth_noise_far_under_a_tall_line_is_not_round_off(correlation: float, dtype: torch.dtype, tall: float) -> None:
    y = _noise(correlation=correlation)
    y[:, 700:710] += tall
    plain = segment_sd(_noise(correlation=correlation))
    assert bool(((segment_sd(y.to(dtype)) / plain - 1.0).abs() < 0.2).all())


def test_quiet_ends_of_a_sixth_are_passed_over_and_a_quiet_third_is_not() -> None:
    """Few quiet segments are odd ones; many are the noise's lower level."""
    y = _noise()
    y[:, :1400] *= 0.3
    y[:, -1400:] *= 0.3
    assert 0.85 < float(segment_sd(y).min()) and float(segment_sd(y).max()) < 1.15
    y = _noise()
    y[:, : N // 3] *= 0.3
    assert float(segment_sd(y).max()) < 0.4


def test_a_trace_without_noise_has_none_and_an_empty_one_is_unknown() -> None:
    x = torch.arange(N, dtype=F64)
    assert float(segment_sd(5.0 + 40.0 * torch.exp(-0.5 * ((x - 900.0) / 8.0) ** 2))) == 0.0
    for shape in ((0,), (2, 0), (0, 5)):
        try:
            got = segment_sd(torch.zeros(shape, dtype=F64))
        except RuntimeError as e:
            pytest.fail(f"{shape}: {e}")
        assert got.shape == shape[:-1] and torch.isnan(got).all()


def test_a_row_reads_the_same_alone_and_in_a_batch() -> None:
    y = _noise(4)
    y[1, :3000] = 0.0
    y[2, 5000:5200] = float("nan")
    assert torch.equal(segment_sd(y), torch.stack([segment_sd(row) for row in y]))


# ── what it is for ────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["whittaker", "polynomial"])
@pytest.mark.parametrize("quiet", [slice(0, 1024), slice(-1024, None)])
def test_a_quiet_stretch_does_not_take_the_baseline(name: str, quiet: slice) -> None:
    """Every other sample stopped being an anchor, and the baseline was
    carried over the whole row from the quiet stretch: 40 to 26,000 sigma off."""
    x = torch.linspace(-1.0, 1.0, N, dtype=F64)
    curve = 30.0 + 10.0 * x - 6.0 * x * x
    noise = _noise(3)
    noise[:, quiet] *= 0.3
    base = make_stage("baseline", name)(curve + noise, torch.ones_like(noise, dtype=torch.bool))
    assert float((base - curve).abs().max()) < 1.5


def test_a_run_without_weights_at_an_end_is_a_gap_too() -> None:
    """Outside the last anchors the curve goes straight on, and at the
    default stiffness swung by 100 sigma over a quarter of the row."""
    y = _noise(6)
    for part in (slice(0, 4096), slice(-4096, None)):
        w = torch.ones_like(y)
        w[:, part] = 0.0
        z = whittaker(y, stiffness_for_gaps(w), weights=w)
        assert float(z.abs().max()) < 4.0
    inner = torch.ones(N, dtype=F64)
    inner[4000:8000] = 0.0
    assert float(stiffness_for_gaps(inner)) == pytest.approx((0.35 * 4000) ** (8 / 3))
    # Held on one side only, an end takes a stiffer curve than a gap as wide.
    end = torch.ones(N, dtype=F64)
    end[-4000:] = 0.0
    assert float(stiffness_for_gaps(end)) == pytest.approx((0.92 * 4000) ** (8 / 3))
    assert float(stiffness_for_gaps(end.flip(0))) == pytest.approx((0.92 * 4000) ** (8 / 3))


@pytest.mark.parametrize("bad", [float("nan"), -1.0, float("inf")])
def test_gaps_are_not_read_from_impossible_weights(bad: float) -> None:
    with pytest.raises(ValueError, match="weights"):
        stiffness_for_gaps(torch.full((2, 50), bad, dtype=F64))


def test_anchors_cover_a_spectrum_with_a_blanked_stretch() -> None:
    y = _noise(2)
    y[:, 3000:4100] = 0.0
    assert float(baseline_anchors(y).double().mean()) > 0.9


def test_a_slope_is_not_noise() -> None:
    y = _noise(4)
    steep = y + 0.2 * torch.arange(N, dtype=F64)  # 70 sigma across a segment
    assert torch.allclose(segment_sd(steep), segment_sd(y), rtol=1e-6)


def test_anchors_leave_out_noise_much_above_the_rows() -> None:
    y = _noise(4)
    y[:, 8000:9000] *= 2.7
    assert float(baseline_anchors(y)[:, 8020:8980].double().mean()) < 0.05


def test_the_anchors_of_a_long_row_are_the_same_in_pieces() -> None:
    y = _noise(2)
    whole = baseline_anchors(y, window=129)
    assert torch.equal(baseline_anchors(y, window=129, max_elements=1 << 14), whole)
    assert torch.equal(rolling_quantile(y[:, :3000], 51, max_elements=1000), rolling_quantile(y[:, :3000], 51))


def test_a_window_is_unfolded_in_pieces_of_a_bounded_size() -> None:
    """One long row was unfolded whole, whatever ``max_elements`` said."""
    from constellation.core.signal.baseline import _windows

    v = torch.arange(5000.0, dtype=F64).reshape(1, -1)
    pieces = list(_windows(v, 101, 10_100))
    assert max(w.shape[0] * w.shape[1] * w.shape[2] for _, w in pieces) <= 10_100
    assert torch.equal(torch.cat([w[..., 50] for _, w in pieces], dim=-1), v)
