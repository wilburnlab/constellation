"""Tests for `constellation.nmr.processing.phase` — NMR-conventional wrapper."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.core.signal.phase_correction import apply_polynomial_phase
from constellation.nmr.io.schemas import fid_to_complex
from constellation.nmr.processing import fourier, phase
from _nmr_fixtures import read_synthetic


def test_zero_phase_is_identity(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    out = phase.phase_correct(spectrum, ph0=0.0, ph1=0.0, unit="deg")
    assert torch.allclose(
        fid_to_complex(out), fid_to_complex(spectrum), atol=1e-12
    )


def test_ph0_180_deg_negates_spectrum(tmp_path: Path) -> None:
    """A pure 180° zero-order phase = multiply by exp(iπ) = -1."""
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    out = phase.phase_correct(spectrum, ph0=180.0, ph1=0.0, unit="deg")
    assert torch.allclose(
        fid_to_complex(out), -fid_to_complex(spectrum), atol=1e-10
    )


def test_matches_apply_polynomial_phase_directly(tmp_path: Path) -> None:
    """Wrapper should be equivalent to calling apply_polynomial_phase with [ph0_rad, ph1_rad]."""
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    spec_tensor = fid_to_complex(spectrum)

    ph0_deg, ph1_deg = 30.0, 60.0
    out_wrapper = fid_to_complex(
        phase.phase_correct(spectrum, ph0=ph0_deg, ph1=ph1_deg, unit="deg")
    )
    out_direct = apply_polynomial_phase(
        spec_tensor,
        coefficients=[math.radians(ph0_deg), math.radians(ph1_deg)],
        pivot=None,
    )
    assert torch.allclose(out_wrapper, out_direct, atol=1e-12)


def test_unit_rad_and_deg_equivalence(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    ph0_deg, ph1_deg = 45.0, 90.0
    out_deg = fid_to_complex(
        phase.phase_correct(spectrum, ph0=ph0_deg, ph1=ph1_deg, unit="deg")
    )
    out_rad = fid_to_complex(
        phase.phase_correct(
            spectrum,
            ph0=math.radians(ph0_deg),
            ph1=math.radians(ph1_deg),
            unit="rad",
        )
    )
    assert torch.allclose(out_deg, out_rad, atol=1e-12)


def test_unrecognised_unit_raises(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=32, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    with pytest.raises(ValueError, match="unit"):
        phase.phase_correct(spectrum, ph0=0.0, ph1=0.0, unit="turns")


def test_pivot_only_constant_at_pivot(tmp_path: Path) -> None:
    """At the pivot index, only ph0 contributes."""
    n = 65  # odd so N // 2 is an exact integer index
    result = read_synthetic(tmp_path, n_complex=n, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    spec_tensor = fid_to_complex(spectrum)

    pivot = n // 2
    ph0_deg = 90.0
    ph1_deg = 270.0
    out = fid_to_complex(
        phase.phase_correct(
            spectrum, ph0=ph0_deg, ph1=ph1_deg, pivot=pivot, unit="deg"
        )
    )
    expected_at_pivot = spec_tensor[pivot] * torch.exp(
        torch.tensor(1j * math.radians(ph0_deg), dtype=torch.complex128)
    )
    assert abs(complex(out[pivot]) - complex(expected_at_pivot)) < 1e-10


def test_phase_correct_logs_step(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=32, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    out = phase.phase_correct(spectrum, ph0=45.0, ph1=10.0, unit="deg")
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    # fft then phase_correct → two entries.
    assert len(history) == 2
    assert history[-1]["step"] == "phase.phase_correct"
    assert history[-1]["params"]["ph0"] == 45.0
    assert history[-1]["params"]["ph1"] == 10.0
    assert history[-1]["params"]["unit"] == "deg"
