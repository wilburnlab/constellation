"""Tests for `constellation.nmr.processing.apodization` — em / gaussian / sine_bell."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.nmr.io.schemas import fid_to_complex
from constellation.nmr.processing import apodization
from _nmr_fixtures import read_synthetic


# ──────────────────────────────────────────────────────────────────────
# em — exponential multiplication
# ──────────────────────────────────────────────────────────────────────


def test_em_applies_exponential_decay_window(tmp_path: Path) -> None:
    n = 256
    # Constant FID = 1 + 1j so the windowed result is exactly the window.
    real = np.ones(n, dtype=np.float64)
    imag = np.ones(n, dtype=np.float64)
    result = read_synthetic(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2, BYTORDA=0
    )
    sw_hz = 10000.0  # default in the fixture
    lb = 2.0

    out = apodization.em(result.primary, lb=lb)
    fid_out = fid_to_complex(out)

    t = torch.arange(n, dtype=torch.float64) / sw_hz
    expected_window = torch.exp(-torch.pi * lb * t)
    assert torch.allclose(fid_out.real, expected_window, atol=1e-12)
    assert torch.allclose(fid_out.imag, expected_window, atol=1e-12)


def test_em_lb_zero_is_identity(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    fid_in = fid_to_complex(result.primary)
    fid_out = fid_to_complex(apodization.em(result.primary, lb=0.0))
    assert torch.allclose(fid_out, fid_in, atol=1e-12)


def test_em_preserves_metadata_and_shape(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = apodization.em(result.primary, lb=1.0)
    meta_in = unpack_metadata(result.primary.schema.metadata)
    meta_out = unpack_metadata(out.schema.metadata)

    assert meta_out["x.nmr.shape"] == meta_in["x.nmr.shape"]
    assert meta_out["x.nmr.sw_hz"] == meta_in["x.nmr.sw_hz"]
    assert meta_out["x.nmr.axis_domain"] == ["time"]
    assert out.num_rows == 2  # still real + imag


def test_em_logs_processing_step(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    out = apodization.em(result.primary, lb=0.5)
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) == 1
    assert history[0]["step"] == "apodization.em"
    assert history[0]["params"] == {"lb": 0.5}


# ──────────────────────────────────────────────────────────────────────
# gaussian — combined exponential + Gaussian
# ──────────────────────────────────────────────────────────────────────


def test_gaussian_matches_explicit_formula(tmp_path: Path) -> None:
    n = 128
    real = np.ones(n, dtype=np.float64)
    imag = np.ones(n, dtype=np.float64)
    result = read_synthetic(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2
    )
    sw_hz = 10000.0
    lb = -1.0
    gb = 1.5

    out = apodization.gaussian(result.primary, lb=lb, gb=gb)
    fid_out = fid_to_complex(out)

    t = torch.arange(n, dtype=torch.float64) / sw_hz
    sigma_t = math.sqrt(2.0 * math.log(2.0)) / (math.pi * gb)
    expected = (
        torch.exp(-torch.pi * lb * t)
        * torch.exp(-0.5 * (t / sigma_t) ** 2)
    )
    assert torch.allclose(fid_out.real, expected, atol=1e-12)


def test_gaussian_zero_lb_pure_gaussian(tmp_path: Path) -> None:
    n = 64
    real = np.ones(n, dtype=np.float64)
    imag = np.zeros(n, dtype=np.float64)
    result = read_synthetic(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2
    )
    gb = 1.0
    out = apodization.gaussian(result.primary, lb=0.0, gb=gb)
    fid_out = fid_to_complex(out)

    sw_hz = 10000.0
    t = torch.arange(n, dtype=torch.float64) / sw_hz
    sigma_t = math.sqrt(2.0 * math.log(2.0)) / (math.pi * gb)
    expected = torch.exp(-0.5 * (t / sigma_t) ** 2)
    assert torch.allclose(fid_out.real, expected, atol=1e-12)


def test_gaussian_negative_gb_raises(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    with pytest.raises(ValueError, match="positive"):
        apodization.gaussian(result.primary, lb=0.0, gb=-1.0)


def test_gaussian_logs_step(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    out = apodization.gaussian(result.primary, lb=-0.5, gb=1.0)
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) == 1
    assert history[0]["step"] == "apodization.gaussian"
    assert history[0]["params"] == {"lb": -0.5, "gb": 1.0}


# ──────────────────────────────────────────────────────────────────────
# sine_bell
# ──────────────────────────────────────────────────────────────────────


def test_sine_bell_default_zero_at_endpoints(tmp_path: Path) -> None:
    n = 64
    real = np.ones(n, dtype=np.float64)
    imag = np.ones(n, dtype=np.float64)
    result = read_synthetic(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2
    )
    out = apodization.sine_bell(result.primary)
    fid_out = fid_to_complex(out)
    assert abs(float(fid_out.real[0])) < 1e-12
    assert abs(float(fid_out.real[-1])) < 1e-12


def test_sine_bell_shifted_starts_at_peak(tmp_path: Path) -> None:
    n = 64
    real = np.ones(n, dtype=np.float64)
    imag = np.zeros(n, dtype=np.float64)
    result = read_synthetic(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2
    )
    out = apodization.sine_bell(result.primary, off=0.5, end=1.0, power=1)
    fid_out = fid_to_complex(out)
    # off=0.5 → starts at sin(π/2) = 1.
    assert abs(float(fid_out.real[0]) - 1.0) < 1e-12
    assert abs(float(fid_out.real[-1])) < 1e-12


def test_sine_bell_logs_step(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    out = apodization.sine_bell(result.primary, off=0.5, end=1.0, power=2)
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) == 1
    assert history[0]["step"] == "apodization.sine_bell"
    assert history[0]["params"] == {"off": 0.5, "end": 1.0, "power": 2}


# ──────────────────────────────────────────────────────────────────────
# Chained calls — history grows
# ──────────────────────────────────────────────────────────────────────


def test_chained_apodization_appends_history(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    step1 = apodization.em(result.primary, lb=1.0)
    step2 = apodization.sine_bell(step1, off=0.5)
    history = unpack_metadata(step2.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) == 2
    assert history[0]["step"] == "apodization.em"
    assert history[1]["step"] == "apodization.sine_bell"


@pytest.mark.parametrize("lb", [1.0, 2.5])
def test_em_lb_is_the_added_full_width_at_half_maximum(tmp_path: Path, lb: float) -> None:
    """``lb`` Hz of exponential multiplication widens a line by ``lb`` Hz
    (FWHM; the docstring once said HWHM lb/π)."""
    from constellation.nmr.processing import fourier

    n, sw, f0 = 32768, 2000.0, 100.0
    t = np.arange(n) / sw
    line = np.exp(2j * np.pi * f0 * t)  # undamped: all of the width is lb's
    fid = read_synthetic(tmp_path, n_complex=n, real=line.real, imag=line.imag, DTYPA=2, SW_h=sw).primary
    spectrum = fid_to_complex(fourier.fft(apodization.em(fid, lb))).real.numpy()
    above = np.nonzero(spectrum >= spectrum.max() / 2)[0]
    fwhm = (above[-1] - above[0] + 1) * sw / n
    assert fwhm == pytest.approx(lb, abs=2 * sw / n)


@pytest.mark.parametrize("step", ["em", "gaussian", "sine_bell"])
def test_apodization_refuses_a_spectrum(tmp_path: Path, step: str) -> None:
    from constellation.nmr.processing import fourier

    spectrum = fourier.fft(read_synthetic(tmp_path, n_complex=64, DTYPA=2).primary)
    args = {"em": (1.0,), "gaussian": (-1.0, 2.0), "sine_bell": ()}[step]
    with pytest.raises(ValueError, match="time domain"):
        getattr(apodization, step)(spectrum, *args)


@pytest.mark.parametrize("step", ["em", "gaussian", "sine_bell"])
def test_apodization_refuses_a_fid_with_its_filter_in_place(tmp_path: Path, step: str) -> None:
    fid = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=67.98).primary
    args = {"em": (1.0,), "gaussian": (-1.0, 2.0), "sine_bell": ()}[step]
    with pytest.raises(ValueError, match="remove_digital_filter"):
        getattr(apodization, step)(fid, *args)


@pytest.mark.parametrize("gb", [2.0, 5.0])
def test_gaussian_gb_is_the_full_width_at_half_maximum_in_frequency(
    tmp_path: Path, gb: float
) -> None:
    """With ``lb = 0`` an undamped line becomes a Gaussian of FWHM ``gb`` Hz
    (measured on the spectrum, not restated from the formula)."""
    from constellation.nmr.processing import fourier

    n, sw, f0 = 32768, 2000.0, 100.0
    t = np.arange(n) / sw
    line = np.exp(2j * np.pi * f0 * t)
    fid = read_synthetic(
        tmp_path, n_complex=n, real=line.real, imag=line.imag, DTYPA=2, SW_h=sw
    ).primary
    spectrum = fid_to_complex(
        fourier.fft(apodization.gaussian(fid, lb=0.0, gb=gb))
    ).real.numpy()
    above = np.nonzero(spectrum >= spectrum.max() / 2)[0]
    fwhm = (above[-1] - above[0] + 1) * sw / n
    assert fwhm == pytest.approx(gb, abs=2 * sw / n)
