"""Every `core.signal` function makes its tensors on its input's device
(coding rule R20), checked without a GPU: the inputs are on the CPU while
PyTorch's default device is ``meta``, so a tensor made without a device is on
``meta`` and cannot meet them. Most operations then raise; ``conv1d`` returns
garbage instead, so the values are compared too. A CUDA trace fails at the
same places."""

from __future__ import annotations

import dataclasses
import itertools

import pytest
import torch

from constellation.core.optim.batched_lsq import LeastSquaresResult, batched_least_squares
from constellation.core.signal import baseline, noise, phase_correction, smooth, windows
from constellation.core.signal.calibration import find_peak_in_window
from constellation.core.signal.consensus import collapse
from constellation.core.signal.decimate import decimate_trace
from constellation.core.signal.peak_fit import PeakFit, fit_peaks
from constellation.core.signal.peaks import (
    BASELINES,
    BOUNDARIES,
    DETECTORS,
    NOISE,
    REFINERS,
    SMOOTHERS,
    LocalMaxima,
    PeakPicker,
    Peaks,
    RobustZ,
    ShapeFit,
    make_stage,
)

F64 = torch.float64
_X = torch.arange(400, dtype=F64)
_Y = 0.1 * torch.randn(2, 400, dtype=F64, generator=torch.Generator().manual_seed(0)) + 20 * torch.exp(-(((_X - 200) / 5) ** 2))
_OK = torch.ones_like(_Y, dtype=torch.bool)
_ONES = torch.ones(400, dtype=F64)
_KERNEL = torch.ones(5, dtype=F64)  # stays on the CPU: a caller's kernel is moved to the trace


def _collinear_fit() -> LeastSquaresResult:
    """A line through ``_ONES`` with its intercept twice, barely damped: the
    Cholesky factorization fails and the solver falls back to ``lstsq``."""
    start = torch.zeros((2, 2), dtype=F64, device=_ONES.device)
    return batched_least_squares(lambda p, rows: p.sum(-1, keepdim=True) - _ONES, start, damping=1e-20)


def _fit_peaks(found: bool) -> PeakFit:
    left, right = torch.full((2, 1), 185, device=_Y.device), torch.full((2, 1), 215, device=_Y.device)
    x = torch.arange(400, dtype=F64, device=_Y.device).expand_as(_Y)
    return fit_peaks(x, _Y, torch.isfinite(_Y), left, right, torch.full_like(left, found, dtype=torch.bool))


def _tensors(result: object) -> dict[str, torch.Tensor]:
    """Every tensor of a function's result: itself, its items or its fields'."""
    if isinstance(result, torch.Tensor):
        return {"": result}
    if isinstance(result, tuple):
        return {str(i): v for i, v in enumerate(result)}
    out = {f.name: getattr(result, f.name) for f in dataclasses.fields(result)} if dataclasses.is_dataclass(result) else {}
    out |= {f"extras.{k}": v for k, v in out.get("extras", {}).items()}
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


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
    "normalized_convolution": lambda: smooth.normalized_convolution(_Y, _KERNEL),
    "batched_least_squares": _collinear_fit,
    "fit_peaks": lambda: _fit_peaks(True),
    "fit_peaks_none": lambda: _fit_peaks(False),
    "PeakPicker": lambda: PeakPicker(detect=LocalMaxima())(_Y),
    # Some samples have no valid trace, so each method's NaN or 0 is reached.
    **{f"collapse_{m}": lambda m=m: collapse(_Y, valid=_Y > 0, method=m, k=2, scale=2 * _ONES[:2], weights=_ONES[:2])
       for m in ("sum", "mean", "median", "quantile", "kth_largest")},
    "decimate_trace": lambda: decimate_trace(_X, _Y[0], n_bins=20, x_range=(50.0, 350.0)),
    "decimate_trace_keeps_all": lambda: decimate_trace(_X, _Y[0], n_bins=200, x_range=(50.0, 350.0)),
    "decimate_trace_empty": lambda: decimate_trace(_X[:0], _Y[0, :0], n_bins=20),
}
_PARAMETERS = {"rolling_quantile": {"window": 31}, "opening": {"window": 31}, "snip": {"iterations": 20}}


@pytest.mark.parametrize("name", CALLS)
def test_a_function_makes_its_tensors_on_its_inputs_device(name: str) -> None:
    want = CALLS[name]()
    with torch.device("meta"):
        got = CALLS[name]()
    for field, value in _tensors(want).items():
        assert _tensors(got)[field].device.type == "cpu", field
        assert torch.equal(torch.nan_to_num(_tensors(got)[field]), torch.nan_to_num(value)), field


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_a_baseline_stage_makes_its_tensors_on_its_inputs_device(name: str) -> None:
    stage = make_stage("baseline", name, **_PARAMETERS.get(name, {}))
    with torch.device("meta"):
        assert stage(_Y, _OK).device.type == "cpu"


def _check_picker(picker: PeakPicker, y: torch.Tensor = _Y, **traces: torch.Tensor) -> Peaks:
    """The picker's result, the same with the default device on ``meta``."""
    want = picker(y, **traces)
    with torch.device("meta"):
        got = _tensors(picker(y, **traces))
    assert got.keys() == _tensors(want).keys()
    for name, value in _tensors(want).items():
        assert got[name].device.type == "cpu", name
        assert torch.equal(torch.nan_to_num(got[name]), torch.nan_to_num(value)), name
    return want


@pytest.mark.parametrize(("detect", "boundaries", "refine"), list(itertools.product(sorted(DETECTORS), sorted(BOUNDARIES), sorted(REFINERS))))
def test_a_picker_makes_its_tensors_on_its_inputs_device(detect: str, boundaries: str, refine: str) -> None:
    """Every registered detector, boundary rule and refiner, on one trace and
    with a boundary trace that has holes."""
    picker = PeakPicker(detect=make_stage("detect", detect), boundaries=make_stage("boundaries", boundaries),
                        refine=make_stage("refine", refine), max_peaks=2)  # fmt: skip
    holes = _OK.clone()
    holes[:, ::7] = False
    assert _check_picker(picker).valid.any(-1).all()
    assert _check_picker(picker, boundary_trace=2 * _Y, boundary_valid=holes).valid.any(-1).all()


@pytest.mark.parametrize(("kind", "name"), [(k, n) for k, r in (("smooth", SMOOTHERS), ("noise", NOISE)) for n in sorted(r)])
def test_a_smoother_or_noise_stage_makes_its_tensors_on_its_inputs_device(kind: str, name: str) -> None:
    stages = {"noise": make_stage("noise", "diff_mad"), kind: make_stage(kind, name)}
    assert _check_picker(PeakPicker(detect=LocalMaxima(min_snr=3.0), **stages)).valid.any()


def test_a_picker_that_finds_nothing_answers_on_its_inputs_device() -> None:
    """The early returns: no samples, no rows, no run, no peak to fit."""
    none = PeakPicker(detect=RobustZ(k=1e9, k_low=1e9), refine=ShapeFit())
    for y in (_Y, _Y[:, :0], _Y[:0]):
        assert not _check_picker(none, y).valid.any()


def test_an_emg_fit_makes_its_tensors_on_its_inputs_device() -> None:
    assert _check_picker(PeakPicker(detect=RobustZ(), refine=ShapeFit(form="emg", max_iter=5), max_peaks=1)).components.isfinite().any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("name", CALLS)
def test_a_function_gives_the_same_on_cuda(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    want = CALLS[name]()
    for trace in ("_X", "_Y", "_ONES"):
        monkeypatch.setitem(globals(), trace, globals()[trace].cuda())
    got = CALLS[name]()
    for field, value in _tensors(want).items():
        assert _tensors(got)[field].device.type == "cuda", field
        torch.testing.assert_close(_tensors(got)[field].cpu(), value, rtol=1e-6, atol=1e-7, equal_nan=True, msg=field)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize(("detect", "refine"), list(itertools.product(sorted(DETECTORS), sorted(REFINERS))))
def test_a_picker_gives_the_same_on_cuda(detect: str, refine: str) -> None:
    for boundaries in sorted(BOUNDARIES):
        picker = PeakPicker(detect=make_stage("detect", detect), boundaries=make_stage("boundaries", boundaries),
                            refine=make_stage("refine", refine), max_peaks=2)  # fmt: skip
        want, got = _tensors(picker(_Y)), _tensors(picker(_Y.cuda()))
        for name, value in want.items():
            assert got[name].device.type == "cuda", name
            torch.testing.assert_close(got[name].cpu(), value, rtol=1e-6, atol=1e-7, equal_nan=True, msg=name)


def test_the_check_catches_a_tensor_made_without_a_device() -> None:
    """The control: without it a check that catches nothing would pass."""
    with torch.device("meta"), pytest.raises(RuntimeError):
        _Y + torch.zeros(400, dtype=F64)
