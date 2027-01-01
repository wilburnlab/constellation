"""Every `core.signal` function makes its tensors on its input's device
(coding rule R20), checked without a GPU: the inputs are on the CPU while
PyTorch's default device is ``meta``, so a tensor made without a device is on
``meta`` and cannot meet them. Most operations then raise; ``conv1d`` returns
garbage instead, so the values are compared too. A CUDA trace fails at the
same places. The public functions are listed from the package, so one left out
of ``CALLS`` fails unless ``EXEMPT`` says why."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import itertools
import pkgutil

import pytest
import torch

from constellation.core import signal
from constellation.core.optim.batched_lsq import LeastSquaresResult, batched_least_squares
from constellation.core.signal import baseline, noise, phase_correction, smooth, windows
from constellation.core.signal.alignment import fit_monotone_alignment, quantile_band, theil_sen
from constellation.core.signal.calibration import find_peak_in_window
from constellation.core.signal.consensus import collapse
from constellation.core.signal.decimate import decimate_trace
from constellation.core.signal.interpolate import bracket, interp_rows
from constellation.core.signal.matching import bounds_within_tolerance, nearest_within_tolerance, tolerance_window
from constellation.core.signal.modal_path import greedy_walk, monotone_path
from constellation.core.signal.peak_fit import PeakFit, fit_peaks
from constellation.core.signal.peaks import (
    BASELINES,
    BOUNDARIES,
    DETECTORS,
    NOISE,
    REFINERS,
    SMOOTHERS,
    LocalMaxima,
    MatchedFilter,
    PeakPicker,
    Peaks,
    RobustZ,
    ShapeFit,
    make_stage,
)
from constellation.core.signal.phase import PhaseFold, wrapped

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


def _no_parameters() -> LeastSquaresResult:
    return batched_least_squares(lambda p, rows: _Y[rows], torch.zeros((2, 0), dtype=F64, device=_Y.device))


def _phase_fold() -> torch.Tensor:
    fold = PhaseFold(7.0, 0.0, 400.0)
    fold.add(_X, _ONES, 0)
    fold.add(_X, 2 * _ONES, 1)
    out = fold.window(10.0, 300.0, reference=1j, blocks=_ONES[:32] > 0)
    return _X.new_tensor([out.phase, out.se, out.coherence, out.weight, *fold.occupied()])


def _alignment(**options) -> torch.Tensor:
    """A fitted map's every answer, at points on the inputs' device."""
    x, noise = _X.cpu(), _Y[1].cpu()
    y = (2 * x + 5 + 10 * torch.sin(x / 60) + noise * (noise < 1)).to(_X.device)  # the same bits on both
    a = fit_monotone_alignment(_X, y, _ONES, **options)
    points = 1.2 * _X - 40
    return torch.stack([f(points).to(F64) for f in (a.forward, a.inverse, a.derivative, a.is_extrapolated, a.is_clamped)]
                       + [a.residuals(_X, y), a.within_band(_X, y).to(F64)])  # fmt: skip


def _fit_peaks(found: bool) -> PeakFit:
    left, right = torch.full((2, 1), 185, device=_Y.device), torch.full((2, 1), 215, device=_Y.device)
    x = torch.arange(400, dtype=F64, device=_Y.device).expand_as(_Y)
    return fit_peaks(x, _Y, torch.isfinite(_Y), left, right, torch.full_like(left, found, dtype=torch.bool))


def _tensors(result: object) -> dict[str, torch.Tensor]:
    """Every tensor of a function's result: itself, its items or its fields'."""
    if isinstance(result, torch.Tensor):
        return {"": result}
    if isinstance(result, tuple):
        return {k: v for i, t in enumerate(result) for k, v in {f"{i}{n}": v for n, v in _tensors(t).items()}.items()}
    out = {f.name: getattr(result, f.name) for f in dataclasses.fields(result)} if dataclasses.is_dataclass(result) else {}
    out |= {f"extras.{k}": v for k, v in out.get("extras", {}).items()}
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Every value the same, NaN where the other is."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)


def _numbers(result: object) -> list[str]:
    """The numbers among a result's fields, as text (NaN is its own)."""
    fields = vars(result).items() if dataclasses.is_dataclass(result) else ()
    return [f"{k}={v!r}" for k, v in fields if isinstance(v, (int, float, complex))]


#: ``function`` or ``function:case``.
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
    "apply_polynomial_phase": lambda: phase_correction.apply_polynomial_phase(torch.complex(_Y, _Y), [0.1, 0.2]),
    "find_peak_in_window": lambda: find_peak_in_window(_Y[0], _X, 200.0, 20.0),
    "moving_average": lambda: smooth.moving_average(_Y, 5),
    "gaussian": lambda: smooth.gaussian(_Y, 3.0),
    "savitzky_golay": lambda: smooth.savitzky_golay(_Y, 11, 2),
    "normalized_convolution": lambda: smooth.normalized_convolution(_Y, _KERNEL),
    "batched_least_squares": _collinear_fit,
    "fit_peaks": lambda: _fit_peaks(True),
    "fit_peaks:none": lambda: _fit_peaks(False),
    "PeakPicker": lambda: PeakPicker(detect=LocalMaxima())(_Y),
    # Some samples have no valid trace, so each method's NaN or 0 is reached.
    **{f"collapse:{m}": lambda m=m: collapse(_Y, valid=_Y > 0, method=m, k=2, scale=2 * _ONES[:2], weights=_ONES[:2])
       for m in ("sum", "mean", "median", "quantile", "kth_largest")},
    "decimate_trace": lambda: decimate_trace(_X, _Y[0], n_bins=20, x_range=(50.0, 350.0)),
    "decimate_trace:keeps all": lambda: decimate_trace(_X, _Y[0], n_bins=200, x_range=(50.0, 350.0)),
    "decimate_trace:empty": lambda: decimate_trace(_X[:0], _Y[0, :0], n_bins=20),
    "batched_least_squares:no parameters": _no_parameters,
    "PhaseFold": _phase_fold,
    "wrapped": lambda: wrapped(_X),
    "monotone_path": lambda: monotone_path(_Y[:, :300].reshape(20, 30), -_X[:5]),
    "monotone_path:best only": lambda: monotone_path(_Y[:, :300].reshape(20, 30), -_X[:5], posterior=False),
    "greedy_walk": lambda: greedy_walk(_Y[:, :300].reshape(20, 30), x_values=_X[:20], y_values=_X[:30]),
    "fit_monotone_alignment": _alignment,
    "fit_monotone_alignment:density": lambda: _alignment(refine="density"),
    "fit_monotone_alignment:greedy": lambda: _alignment(method="greedy"),
    "theil_sen": lambda: _X.new_tensor(theil_sen(_X, _Y[0])),
    "theil_sen:drawn": lambda: _X.new_tensor(theil_sen(_X, _Y[0], max_pairs=1000)),
    "quantile_band": lambda: _X.new_tensor(quantile_band(_Y[0])),
    "tolerance_window": lambda: tolerance_window(_X, 20.0),
    "nearest_within_tolerance": lambda: nearest_within_tolerance(_X, _X[:50] + 0.01, 0.1, "Da"),
    "bounds_within_tolerance": lambda: bounds_within_tolerance(_X, _X[:50] + 0.01, 0.1, "Da"),
    "bracket": lambda: bracket(_X.expand(2, -1).clone(), _X[:9].expand(2, -1) + 0.1),
    "interp_rows": lambda: interp_rows(_X.expand(2, -1).clone(), _Y, _X[:9].expand(2, -1) + 0.1),
}
#: Public functions the test does not call, and why.
EXEMPT = {"sine_bell": "takes no tensor", "tukey": "takes no tensor", "stiffness_for_period": "takes no tensor"}
#: Public functions of ``peaks`` that every ``PeakPicker`` runs, or that take no tensor.
OF_THE_PICKER = {"padded", "local_maxima", "prominences", "widths", "select_by_distance", "measure", "x_at",
                 "PeakPicker", "Stage", "register", "make_stage", "stage_from_identity"}  # fmt: skip


def test_every_public_function_is_checked() -> None:
    """Its stages are dataclasses, and the ``PeakPicker`` tests take every
    registered one."""
    public = set()
    for info in pkgutil.walk_packages(signal.__path__, signal.__name__ + "."):
        if info.ispkg or info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        for name, value in vars(importlib.import_module(info.name)).items():
            own = getattr(value, "__module__", None) == info.name and not name.startswith("_")
            if own and callable(value) and (not dataclasses.is_dataclass(value) or name == "PeakPicker"):
                public.add(name)
    assert public >= {"savitzky_golay", "PhaseFold", "decimate_trace"}  # the listing works
    assert public - {name.split(":")[0] for name in CALLS} - OF_THE_PICKER == set(EXEMPT)
    for name in EXEMPT:
        assert "Tensor" not in str(inspect.signature(getattr(signal, name)).parameters), name
_PARAMETERS = {"rolling_quantile": {"window": 31}, "opening": {"window": 31}, "snip": {"iterations": 20}}


@pytest.mark.parametrize("name", CALLS)
def test_a_function_makes_its_tensors_on_its_inputs_device(name: str) -> None:
    want = CALLS[name]()
    with torch.device("meta"):
        got = CALLS[name]()
    for field, value in _tensors(want).items():
        assert _tensors(got)[field].device.type == "cpu", field
        assert _same(_tensors(got)[field], value), field
    assert _numbers(got) == _numbers(want)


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
        assert _same(got[name], value), name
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


def test_a_kernel_is_moved_to_the_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a GPU: a ``meta`` trace, whose ``conv1d`` takes any kernel, so
    the devices are compared where they meet."""
    conv1d, met = smooth.F.conv1d, []
    monkeypatch.setattr(smooth.F, "conv1d", lambda a, k, **o: (met.append((a.device, k.device)), conv1d(a, k, **o))[1])
    smooth.normalized_convolution(_Y.to("meta"), _KERNEL)
    assert met and all(a == b for a, b in met)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_tied_counts_differ_on_cuda_no_more_than_at_the_last_bit() -> None:
    """Equal counts tie once smoothed, and round-off bounds the peak. The
    extents may then depend on the device, but on few rows, and on fewer than
    a last-bit change of the input moves on the CPU."""
    g = torch.Generator().manual_seed(5)
    y = torch.poisson((300 * _ONES).expand(1000, -1)[:, :300] * torch.exp(-0.5 * ((_X[:300] - 150) / 5) ** 2) + 5, generator=g)
    picker = PeakPicker(detect=LocalMaxima(), smooth=make_stage("smooth", "savitzky_golay"), max_peaks=1)
    want, got = picker(y), picker(y.cuda())
    last_bit = picker(y * (1 + 2.3e-16 * torch.sign(torch.randn(y.shape, dtype=F64, generator=g))))
    assert torch.equal(got.apex.cpu(), want.apex)

    def moved(other: Peaks) -> int:
        return int(((want.left != other.left.cpu()) | (want.right != other.right.cpu())).sum())

    assert 0 < moved(last_bit) < 100
    assert moved(got) <= moved(last_bit)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("detect", [MatchedFilter(), RobustZ()], ids=lambda d: d.name)
def test_a_row_without_noise_scores_nothing_on_cuda(detect) -> None:
    rows = torch.stack([0 * _X + 3.7, 0 * _X + 1e4])
    assert not PeakPicker(detect=detect)(rows.cuda()).valid.any()


def test_the_check_catches_a_tensor_made_without_a_device() -> None:
    """The control: without it a check that catches nothing would pass."""
    with torch.device("meta"), pytest.raises(RuntimeError):
        _Y + torch.zeros(400, dtype=F64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_an_array_follows_the_tensor_beside_it_in_an_alignment() -> None:
    x, y = _X.numpy(), (2 * _X + 5).numpy()
    assert theil_sen(_X.cuda(), y) == pytest.approx(theil_sen(x, y))
    fitted = fit_monotone_alignment(x, y)
    assert fitted.within_band(_X.cuda(), y).device.type == "cuda"


def test_a_phase_window_takes_a_mask_of_either_kind() -> None:
    fold = PhaseFold(7.0, 0.0, 400.0)
    fold.add(_X, _ONES, 1)
    mask = torch.arange(32) == 1
    assert fold.window(0.0, 400.0, blocks=mask.numpy()) == fold.window(0.0, 400.0, blocks=mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_list_and_an_array_meet_under_a_cuda_default() -> None:
    with torch.device("cuda"):
        assert theil_sen([0.0, 1.0, 2.0], (2 * _X[:3] + 5).numpy()) == pytest.approx((2.0, 5.0))
