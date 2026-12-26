"""Tests for `constellation.nmr.processing.baseline.subtract_baseline`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.core.signal.peaks import ArPLS
from constellation.nmr.io.schemas import fid_to_complex, replace_fid_data
from constellation.nmr.processing import baseline, fourier
from _nmr_fixtures import read_synthetic


def _spectrum_on_a_rolling_baseline(tmp_path: Path, n: int = 4096) -> tuple:
    sw = 10000.0
    t = np.arange(n) / sw
    line = np.exp(2j * np.pi * 1200.0 * t - t / 0.2)
    spectrum = fourier.fft(read_synthetic(tmp_path, n_complex=n, real=line.real, imag=line.imag, DTYPA=2,
                                          SW_h=sw).primary)  # fmt: skip
    x = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
    roll = 20.0 + 15.0 * x - 10.0 * x**2
    data = fid_to_complex(spectrum)
    rolled = replace_fid_data(spectrum, torch.complex(data.real + roll, data.imag))
    return rolled, data, roll


def test_subtract_baseline_removes_a_rolling_baseline(tmp_path: Path) -> None:
    rolled, clean, _ = _spectrum_on_a_rolling_baseline(tmp_path)
    # A stiff curve (smoothing length ~ lam^¼ ≈ 180 samples): a softer one
    # follows the tall line's Lorentzian tails near it.
    out = fid_to_complex(baseline.subtract_baseline(rolled, "arpls", lam=1e9))
    assert float((out.real - clean.real).abs().max()) < 0.5  # the roll was 20 ± 15
    assert torch.equal(out.imag, clean.imag)


def test_subtract_baseline_logs_the_stage_identity(tmp_path: Path) -> None:
    rolled, _, _ = _spectrum_on_a_rolling_baseline(tmp_path, n=512)
    stage = ArPLS(lam=1e6)
    out = baseline.subtract_baseline(rolled, stage)
    step = unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]
    assert step["step"] == "baseline.subtract_baseline"
    assert step["params"]["stage"] == stage.identity()


def test_subtract_baseline_refuses_an_fid_and_a_non_baseline_stage(tmp_path: Path) -> None:
    fid = read_synthetic(tmp_path, n_complex=128, DTYPA=2).primary
    with pytest.raises(ValueError, match="freq domain"):
        baseline.subtract_baseline(fid)
    spectrum = fourier.fft(fid)
    with pytest.raises(KeyError):
        baseline.subtract_baseline(spectrum, "no_such_baseline")
    with pytest.raises(ValueError, match="by name"):
        baseline.subtract_baseline(spectrum, ArPLS(), lam=1.0)
