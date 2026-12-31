"""Tests for `constellation.core.signal.calibration`."""

from __future__ import annotations

import pytest
import torch

from constellation.core.signal.calibration import find_peak_in_window


# ──────────────────────────────────────────────────────────────────────
# find_peak_in_window
# ──────────────────────────────────────────────────────────────────────


def test_find_peak_in_window_locates_clear_peak() -> None:
    n = 512
    axis = torch.linspace(-1000.0, 1000.0, n, dtype=torch.float64)
    trace = torch.zeros(n, dtype=torch.float64)
    # Gaussian peak centred at axis = 250 Hz.
    peak_axis = 250.0
    sigma_axis = 5.0
    trace = trace + torch.exp(-((axis - peak_axis) ** 2) / (2.0 * sigma_axis**2))
    found = find_peak_in_window(trace, axis, expected_position=240.0, search_half_width=30.0)
    assert abs(found - peak_axis) < 0.25  # refined between samples (spacing 3.9)
    coarse = find_peak_in_window(trace, axis, expected_position=240.0, search_half_width=30.0, refine=False)
    assert float(axis[torch.argmin((axis - coarse).abs())]) == coarse  # a sample's own position


def test_find_peak_in_window_on_a_descending_axis() -> None:
    axis = torch.linspace(12.0, -2.0, 1001, dtype=torch.float64)  # ppm, high to low
    trace = torch.exp(-((axis - 3.3333) ** 2) / (2.0 * 0.01**2))
    found = find_peak_in_window(trace, axis, expected_position=3.3, search_half_width=0.2)
    assert found == pytest.approx(3.3333, abs=1e-3)


def test_find_peak_in_window_picks_largest_in_window_not_global_max() -> None:
    n = 512
    axis = torch.linspace(0.0, 1000.0, n, dtype=torch.float64)
    trace = torch.zeros(n, dtype=torch.float64)
    # Bigger peak outside the search window; smaller peak inside.
    trace[100] = 10.0  # outside search window for expected_position=800
    trace[400] = 3.0   # inside  search window
    found = find_peak_in_window(
        trace, axis, expected_position=float(axis[400]), search_half_width=20.0
    )
    assert abs(found - float(axis[400])) < 5.0


def test_find_peak_in_window_raises_on_empty_window() -> None:
    axis = torch.linspace(0.0, 100.0, 128, dtype=torch.float64)
    trace = torch.zeros(128, dtype=torch.float64)
    with pytest.raises(ValueError, match="contains no finite trace points"):
        find_peak_in_window(
            trace, axis, expected_position=500.0, search_half_width=10.0
        )


def test_find_peak_in_window_refuses_the_flank_of_a_line_outside_it() -> None:
    """The window's edge came back as the peak."""
    axis = torch.linspace(0.0, 1000.0, 1001, dtype=torch.float64)
    trace = torch.exp(-((axis - 500.0) ** 2) / (2.0 * 20.0**2))
    with pytest.raises(ValueError, match="local maximum"):
        find_peak_in_window(trace, axis, expected_position=440.0, search_half_width=30.0)
    # An apex on the window's last sample is a peak, and is refined past it.
    found = find_peak_in_window(trace, axis, expected_position=470.0, search_half_width=30.0)
    assert found == pytest.approx(500.0, abs=1e-6)


@pytest.mark.parametrize("trace", [torch.zeros(101), torch.arange(101.0), torch.arange(101.0).flip(0)])
def test_find_peak_in_window_refuses_a_trace_without_a_peak(trace: torch.Tensor) -> None:
    axis = torch.arange(101, dtype=torch.float64)
    with pytest.raises(ValueError, match="local maximum"):
        find_peak_in_window(trace.double(), axis, expected_position=50.0, search_half_width=60.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_find_peak_in_window_on_a_cuda_trace() -> None:
    axis = torch.linspace(0.0, 100.0, 1001, dtype=torch.float64)
    trace = torch.exp(-((axis - 40.03) ** 2) / 2.0)
    args = {"expected_position": 40.0, "search_half_width": 5.0}
    try:
        found = find_peak_in_window(trace.cuda(), axis.cuda(), **args)
    except RuntimeError as e:
        pytest.fail(f"tensors on two devices: {e}")
    assert found == pytest.approx(find_peak_in_window(trace, axis, **args))


@pytest.mark.parametrize("trace, window, top", [
    ([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], (6, 5), None),  # a step up to a level
    ([0, 0, 1, 1, 1, 1, 5, 9, 5, 0], (3, 2), None),  # a shelf on the way up to a line
    ([0, 0, 1, 3, 3, 3, 1, 0, 0, 0], (4, 3), 4.0),  # a clipped line
    ([0, 0, 1, 3, 3, 1, 0, 0, 0, 0], (4, 3), 3.5),
    ([0, 0, 1, 3, 3, 3, 3, 3, 1, 0], (3, 1), None),  # a flat top that leaves the window
])  # fmt: skip
def test_a_flat_top_is_a_peak_only_where_it_falls_away_on_both_sides(trace, window, top) -> None:
    """Only one sample each side was looked at, so the first of a level's
    samples was a peak from the left and none from the right."""
    y = torch.tensor(trace, dtype=torch.float64)
    x = torch.arange(y.numel(), dtype=torch.float64)
    at, reach = window
    for values, axis in ((y, x), (y.flip(0), -x.flip(0)), (y.flip(0), x.flip(0))):
        center = at if float(axis.max()) > 0 else -at
        if top is None:
            with pytest.raises(ValueError, match="no peak"):
                find_peak_in_window(values, axis, center, reach)
        else:
            assert abs(find_peak_in_window(values, axis, center, reach)) == pytest.approx(top)
            # Unrefined, the sample at the middle (either of the two, for an even top).
            raw = abs(find_peak_in_window(values, axis, center, reach, refine=False))
            assert abs(raw - top) <= 0.5


def test_find_peak_in_window_refuses_a_complex_trace() -> None:
    y = torch.zeros(9, dtype=torch.complex128)
    y[4] = 1.0
    with pytest.raises(TypeError, match="real"):
        find_peak_in_window(y, torch.arange(9.0), 4.0, 3.0)
