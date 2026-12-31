"""Every `core.signal` function makes its tensors on its input's device
(coding rule R20), checked without a GPU: the inputs are on the CPU while
PyTorch's default device is ``meta``, so a tensor made without a device is on
``meta`` and cannot meet them. Most operations then raise; ``conv1d`` returns
garbage instead, so the values are compared too. A CUDA trace fails at the
same places."""

from __future__ import annotations

import pytest
import torch

from constellation.core.signal import baseline, noise, phase_correction, smooth, windows
from constellation.core.signal.calibration import find_peak_in_window
from constellation.core.signal.peaks import BASELINES, LocalMaxima, PeakPicker, make_stage

F64 = torch.float64
_X = torch.arange(400, dtype=F64)
_Y = 0.1 * torch.randn(2, 400, dtype=F64, generator=torch.Generator().manual_seed(0)) + 20 * torch.exp(-(((_X - 200) / 5) ** 2))
_OK = torch.ones_like(_Y, dtype=torch.bool)
_ONES = torch.ones(400, dtype=F64)

_KNOWN = pytest.mark.xfail(strict=True, raises=(RuntimeError, AssertionError), reason="fails on CUDA too; predates the rule")

CALLS = {
    "rolling_quantile": lambda: baseline.rolling_quantile(_Y, 31),
    "opening": lambda: baseline.opening(_Y, 31),
    "snip": lambda: baseline.snip(_Y, 20),
    "polynomial": lambda: baseline.polynomial(_Y, 3),
    "whittaker": lambda: baseline.whittaker(_Y, 1e4),
    "arpls": lambda: baseline.arpls(_Y, 1e4),
    "baseline_anchors": lambda: baseline.baseline_anchors(_Y),
    "stiffness_for_gaps": lambda: baseline.stiffness_for_gaps(_ONES),
    "diff_mad": lambda: noise.diff_mad(_Y),
    "segment_sd": lambda: noise.segment_sd(_Y),
    "residual_mad": lambda: noise.residual_mad(_Y, 0 * _Y),
    "rolling_mad": lambda: noise.rolling_mad(_Y, 31),
    "apodize": lambda: windows.apodize(_Y, _ONES),
    "phase": lambda: phase_correction.apply_polynomial_phase(torch.complex(_Y, _Y), [0.1, 0.2]),
    "find_peak_in_window": lambda: find_peak_in_window(_Y[0], _X, 200.0, 20.0),
    "moving_average": lambda: smooth.moving_average(_Y, 5),
    "gaussian": lambda: smooth.gaussian(_Y, 3.0),
    "savitzky_golay": lambda: smooth.savitzky_golay(_Y, 11, 2),
    "PeakPicker": lambda: PeakPicker(detect=LocalMaxima())(_Y).height,
}
_FAILING = {"moving_average", "gaussian", "savitzky_golay", "PeakPicker"}
_PARAMETERS = {"rolling_quantile": {"window": 31}, "opening": {"window": 31}, "snip": {"iterations": 20}}


@pytest.mark.parametrize("name", [pytest.param(n, marks=_KNOWN) if n in _FAILING else n for n in CALLS])
def test_a_function_makes_its_tensors_on_its_inputs_device(name: str) -> None:
    want = CALLS[name]()
    with torch.device("meta"):
        got = CALLS[name]()
    if isinstance(want, torch.Tensor):
        assert got.device.type == "cpu"
        assert torch.equal(torch.nan_to_num(got), torch.nan_to_num(want))


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_a_baseline_stage_makes_its_tensors_on_its_inputs_device(name: str) -> None:
    stage = make_stage("baseline", name, **_PARAMETERS.get(name, {}))
    with torch.device("meta"):
        assert stage(_Y, _OK).device.type == "cpu"


def test_the_check_catches_a_tensor_made_without_a_device() -> None:
    """The control: without it a check that catches nothing would pass."""
    with torch.device("meta"), pytest.raises(RuntimeError):
        _Y + torch.zeros(400, dtype=F64)
