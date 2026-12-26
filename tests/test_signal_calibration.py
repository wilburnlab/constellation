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
