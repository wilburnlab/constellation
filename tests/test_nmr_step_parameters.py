"""What every NMR processing step does with a parameter: a number that is
not finite is refused, and a numpy or torch scalar is a number."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.nmr.io.schemas import fid_to_complex
from constellation.nmr.processing import apodization, baseline, digital_filter, fourier, phase, reference, zerofill
from _nmr_fixtures import read_synthetic


def _fid(tmp_path: Path):
    n = 512
    line = np.exp(2j * np.pi * -2400.0 * np.arange(n) / 10000.0 - np.arange(n) / 100.0)
    return read_synthetic(tmp_path, n_complex=n, real=line.real, imag=line.imag, DTYPA=2).primary


#: step -> (whether it takes a spectrum, the call given one number, a good number)
STEPS = {
    "em": (False, lambda t, v: apodization.em(t, v), 1.0),
    "gaussian.lb": (False, lambda t, v: apodization.gaussian(t, v, 2.0), 1.0),
    "gaussian.gb": (False, lambda t, v: apodization.gaussian(t, 0.0, v), 2.0),
    "digital_filter": (False, lambda t, v: digital_filter.remove_digital_filter(t, grpdly=v), 3.5),
    "phase.ph0": (True, lambda t, v: phase.phase_correct(t, ph0=v, ph1=0.0), 30.0),
    "phase.ph1": (True, lambda t, v: phase.phase_correct(t, ph0=0.0, ph1=v), 30.0),
    "reference.expected_hz": (True, lambda t, v: reference.set_ppm_scale(t, "TMS", v), -2400.0),
    "reference.ref_ppm": (True, lambda t, v: reference.set_ppm_scale(t, "TMS", -2400.0, ref_ppm=v), 0.1),
    "baseline.lam": (True, lambda t, v: baseline.subtract_baseline(t, "arpls", lam=v), 1e6),
}


def _apply(tmp_path: Path, step: str, value):
    spectrum, call, _ = STEPS[step]
    fid = _fid(tmp_path)
    return call(fourier.fft(fid) if spectrum else fid, value)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("step", STEPS)
def test_a_number_that_is_not_finite_is_refused(tmp_path: Path, step: str, value: float) -> None:
    """They gave a table of NaN, logged as a step like any other."""
    with pytest.raises(ValueError):
        _apply(tmp_path, step, value)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("kind", [np.float64, np.float32, lambda v: torch.tensor(v, dtype=torch.float64)])
@pytest.mark.parametrize("step", STEPS)
def test_a_numpy_or_torch_scalar_is_a_number(tmp_path: Path, step: str, kind) -> None:
    """The step ran, and then failed to write its log (not JSON)."""
    good = STEPS[step][2]
    plain = _apply(tmp_path, step, good)
    try:
        got = _apply(tmp_path, step, kind(good))
    except TypeError as e:
        pytest.fail(f"{step} refused a scalar it can use: {e}")
    assert torch.allclose(fid_to_complex(got), fid_to_complex(plain), rtol=1e-6)
    history = [unpack_metadata(t.schema.metadata)["x.nmr.processing_history"][-1] for t in (plain, got)]
    assert history[0]["step"] == history[1]["step"]


def test_a_numpy_size_is_a_size(tmp_path: Path) -> None:
    out = zerofill.to_size(_fid(tmp_path), np.int64(1024))
    assert fid_to_complex(out).shape == (1024,)
    with pytest.raises((TypeError, ValueError)):
        zerofill.to_size(_fid(tmp_path), 1024.5)
