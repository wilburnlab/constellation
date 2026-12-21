"""Tests for `constellation.nmr.processing.digital_filter`.

The tests that remove a delay pass ``GRPDLY = 67.98``, the value real
Bruker AVANCE-NEO instruments stamp at the standard ``DECIM=4096``,
``DSPFVS=20`` configuration (the shared fixture's default is 0, no
filter, so that the other NMR tests can transform their FIDs). The
fractional component is a physical property of the digital decimation
filter's sub-sample group delay.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.nmr.io.schemas import fid_to_complex
from constellation.nmr.processing import digital_filter, fourier
from _nmr_fixtures import read_synthetic


# ──────────────────────────────────────────────────────────────────────
# Truncation behavior
# ──────────────────────────────────────────────────────────────────────


def test_truncates_ceil_grpdly_samples(tmp_path: Path) -> None:
    """The first ceil(GRPDLY) samples become zeros at the tail."""
    n = 256
    grpdly = 67.98
    n_discarded = math.ceil(grpdly)  # 68
    # Distinct non-zero values so the shift is visible at each index.
    real = np.arange(1, n + 1, dtype=np.float64)
    imag = np.arange(1, n + 1, dtype=np.float64) * 0.5
    result = read_synthetic(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2, GRPDLY=grpdly
    )
    fid_in = fid_to_complex(result.primary)

    out = digital_filter.remove_digital_filter(result.primary)
    fid_out = fid_to_complex(out)

    # First N - n_discarded samples are the original samples shifted left by n_discarded.
    assert torch.allclose(fid_out[: n - n_discarded], fid_in[n_discarded:], atol=0.0)
    # Last n_discarded samples are zero-padding.
    assert torch.all(fid_out[n - n_discarded:] == 0.0)


def test_stamps_digital_filter_removed_flag(tmp_path: Path) -> None:
    """After successful truncation the metadata records that the filter was removed."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=67.98)
    out = digital_filter.remove_digital_filter(result.primary)
    meta = unpack_metadata(out.schema.metadata)
    assert meta["x.nmr.digital_filter_removed"] is True


def test_preserves_fid_length(tmp_path: Path) -> None:
    """FID length (and therefore x.nmr.shape) is preserved by the zero-pad."""
    n = 256
    result = read_synthetic(tmp_path, n_complex=n, DTYPA=2, GRPDLY=67.98)
    meta_in = unpack_metadata(result.primary.schema.metadata)

    out = digital_filter.remove_digital_filter(result.primary)
    meta_out = unpack_metadata(out.schema.metadata)
    assert meta_out["x.nmr.shape"] == meta_in["x.nmr.shape"]
    assert fid_to_complex(out).shape == (n,)


def test_grpdly_zero_is_no_op(tmp_path: Path) -> None:
    """No GRPDLY → no truncation; data passes through unchanged."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=0.0)
    fid_in = fid_to_complex(result.primary)

    out = digital_filter.remove_digital_filter(result.primary)
    fid_out = fid_to_complex(out)
    assert torch.allclose(fid_out, fid_in, atol=0.0)


def test_grpdly_zero_does_not_stamp_filter_removed_flag(tmp_path: Path) -> None:
    """A no-op must not falsely claim the filter was removed."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=0.0)
    out = digital_filter.remove_digital_filter(result.primary)
    meta = unpack_metadata(out.schema.metadata)
    assert meta.get("x.nmr.digital_filter_removed", False) is False


def test_already_removed_is_no_op(tmp_path: Path) -> None:
    """Running twice on the same table doesn't truncate twice."""
    result = read_synthetic(tmp_path, n_complex=256, DTYPA=2, GRPDLY=67.98)
    once = digital_filter.remove_digital_filter(result.primary)
    twice = digital_filter.remove_digital_filter(once)
    assert torch.allclose(fid_to_complex(once), fid_to_complex(twice), atol=0.0)


def test_logs_step(tmp_path: Path) -> None:
    """The processing-history entry records the actual truncation count and flag."""
    result = read_synthetic(tmp_path, n_complex=256, DTYPA=2, GRPDLY=67.98)
    out = digital_filter.remove_digital_filter(result.primary)
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) == 1
    assert history[0]["step"] == "digital_filter.remove_digital_filter"
    assert history[0]["params"]["n_discarded"] == 68
    assert history[0]["params"]["no_op"] is False


def test_log_records_no_op_when_grpdly_zero(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=0.0)
    out = digital_filter.remove_digital_filter(result.primary)
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert history[0]["params"]["no_op"] is True
    assert history[0]["params"]["n_discarded"] == 0


def test_refuses_frequency_domain_input(tmp_path: Path) -> None:
    """The truncation is only meaningful on a time-domain FID."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    spectrum = fourier.fft(result.primary)
    with pytest.raises(ValueError, match="time domain"):
        digital_filter.remove_digital_filter(spectrum)


def test_implausibly_large_grpdly_raises(tmp_path: Path) -> None:
    """GRPDLY ≥ FID length is pathological — fail loud rather than silently empty."""
    n = 32
    result = read_synthetic(tmp_path, n_complex=n, DTYPA=2, GRPDLY=64.0)
    with pytest.raises(ValueError, match="implausibly large"):
        digital_filter.remove_digital_filter(result.primary)


# ──────────────────────────────────────────────────────────────────────
# Pipeline composition
# ──────────────────────────────────────────────────────────────────────


def test_full_pipeline_round_trip_without_first_point(tmp_path: Path) -> None:
    """remove_digital_filter → fft → ifft (no first-point) reproduces the truncated FID."""
    n = 256
    result = read_synthetic(tmp_path, n_complex=n, DTYPA=2, GRPDLY=67.98)
    cleaned = digital_filter.remove_digital_filter(result.primary)
    cleaned_fid = fid_to_complex(cleaned)

    spectrum = fourier.fft(cleaned, apply_first_point=False)
    fid_back = fid_to_complex(fourier.ifft(spectrum, apply_first_point=False))
    assert torch.allclose(fid_back, cleaned_fid, atol=1e-12)


def test_integer_grpdly_keeps_t0_sample(tmp_path: Path) -> None:
    """GRPDLY = 76 (common on real AVANCE data): index 76 is t=0 and must survive."""
    result = read_synthetic(tmp_path, n_complex=256, DTYPA=2, GRPDLY=76)
    fid_in = fid_to_complex(result.primary)
    fid_out = fid_to_complex(digital_filter.remove_digital_filter(result.primary))
    assert torch.equal(fid_out[:180], fid_in[76:])
    assert torch.all(fid_out[180:] == 0.0)


def test_negative_grpdly_without_a_recorded_filter_is_noop(tmp_path: Path) -> None:
    """GRPDLY = -1 with no DECIM / DIGMOD: nothing says a filter was applied."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=-1)
    out = digital_filter.remove_digital_filter(result.primary)
    assert torch.equal(fid_to_complex(out), fid_to_complex(result.primary))


def test_analogue_data_is_noop(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=-1, DIGMOD=0, DECIM=16)
    out = digital_filter.remove_digital_filter(result.primary)
    assert unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]["params"]["no_op"]


def test_filtered_data_without_a_recorded_delay_is_refused(tmp_path: Path) -> None:
    """DSPFVS < 20 firmware writes GRPDLY = -1 though a filter was applied;
    passing such an FID on with the filter in place was the defect."""
    result = read_synthetic(tmp_path, n_complex=256, DTYPA=2, GRPDLY=-1, DIGMOD=1, DECIM=32, DSPFVS=12)
    with pytest.raises(ValueError, match="grpdly="):
        digital_filter.remove_digital_filter(result.primary)
    out = digital_filter.remove_digital_filter(result.primary, grpdly=71.625)
    assert torch.equal(fid_to_complex(out)[:-72], fid_to_complex(result.primary)[72:])
    assert unpack_metadata(out.schema.metadata)["x.nmr.digital_filter_removed"] is True


def test_analogue_mode_wins_over_a_recorded_delay(tmp_path: Path) -> None:
    """DIGMOD = 0 says no digital filter ran, whatever GRPDLY holds."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=67.98, DIGMOD=0)
    out = digital_filter.remove_digital_filter(result.primary)
    assert torch.equal(fid_to_complex(out), fid_to_complex(result.primary))
    assert not digital_filter.digital_filter_pending(out)


def test_decimation_without_digmod_or_delay_is_refused(tmp_path: Path) -> None:
    """No DIGMOD, GRPDLY = -1, DECIM > 1: a filter ran and its delay is unknown."""
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2, GRPDLY=-1, DECIM=16)
    assert digital_filter.digital_filter_pending(result.primary)
    with pytest.raises(ValueError, match="grpdly="):
        digital_filter.remove_digital_filter(result.primary)


def test_filtered_fid_keeps_the_trapezoid_baseline_through_fft(tmp_path: Path) -> None:
    """After a linear-phase decimation filter, the first sample kept is
    about half the t = 0 value, so ``fft`` must not halve it again: a
    second halving left a baseline offset of about -0.25·x(0) per point
    (mean -0.37 against the trapezoid rule's +0.13 here)."""
    ss = pytest.importorskip("scipy.signal")
    sw, decim, g, n = 10000.0, 16, 20, 4096
    taps = ss.firwin(2 * g * decim + 1, 0.45 * sw, fs=sw * decim)  # delay g·decim oversampled points
    peaks = [(1200.0, 0.5, 1.0), (-2500.0, 0.3, 0.7)]

    def fid(t):
        return sum(a * np.exp(2j * np.pi * f * t - t / t2) for f, t2, a in peaks)

    oversampled = fid(np.arange((n + 2 * g) * decim) / (sw * decim))
    recorded = np.convolve(oversampled, taps)[: oversampled.size][::decim][:n]
    assert abs(recorded[g] / fid(np.zeros(1))[0] - 0.5) < 0.05

    result = read_synthetic(tmp_path, n_complex=n, real=recorded.real, imag=recorded.imag, DTYPA=2,
                            SW_h=sw, GRPDLY=float(g), DIGMOD=1, DECIM=decim, DSPFVS=20)  # fmt: skip
    spectrum = fourier.fft(digital_filter.remove_digital_filter(result.primary))
    assert unpack_metadata(spectrum.schema.metadata)["x.nmr.first_point_scale"] == 1.0

    ideal = fid(np.arange(n) / sw)
    ideal[0] *= 0.5
    ideal_spectrum = np.fft.fftshift(np.fft.fft(ideal))
    f = (np.arange(n) - n // 2) * sw / n
    base = (np.abs(f) < 4000) & (np.abs(f - 1200) > 300) & (np.abs(f + 2500) > 300)
    got = fid_to_complex(spectrum).real.numpy()[base].mean()
    assert abs(got - ideal_spectrum.real[base].mean()) < 0.1
