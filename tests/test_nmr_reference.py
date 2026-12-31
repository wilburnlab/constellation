"""Tests for `constellation.nmr.processing.reference` — set_ppm_scale, hz_axis, ppm_axis.

Uses a *damped* complex-exponential FID (envelope ``exp(-t/T2*)``) so
the post-FFT spectrum has a realistic Lorentzian peak shape rather
than the sinc-ringing of an undamped sinusoid — closer to what a real
NMR spectrum looks like at this pipeline stage. ``T2* = 50 ms`` is a
typical small-molecule ¹H value (FWHM ≈ 6.4 Hz on a 10 kHz sweep).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from constellation.core.io.schemas import pack_metadata, unpack_metadata
from constellation.nmr.io.bruker import BrukerReader
from constellation.nmr.io.schemas import fid_to_complex, replace_fid_data
from constellation.nmr.processing import fourier, reference, zerofill
from _nmr_fixtures import read_synthetic, write_synthetic_bruker_1d


# Match SFO1 in the default fixture so the calibration math lines up.
_DEFAULT_SFO1_MHZ: float = 600.0024


def _spectrum_with_lorentzian_peak(
    tmp_path: Path,
    *,
    peak_hz: float,
    n_complex: int = 2048,
    sw_hz: float = 10000.0,
    sfo1_mhz: float = _DEFAULT_SFO1_MHZ,
    t2_star_s: float = 0.05,
) -> Any:
    """Build a synthetic 1D experiment whose FFT produces a Lorentzian peak at ``peak_hz``.

    A damped complex exponential ``exp(-t/T2*) · exp(2πi · f · t)`` in the
    time domain Fourier-transforms to a Lorentzian peak at frequency f
    (FWHM ``≈ 1 / (π · T2*)``). The default ``T2* = 50 ms`` gives a
    small-molecule-typical peak (FWHM ≈ 6.4 Hz on a 10 kHz spectral
    window).
    """
    n = n_complex
    dwell_s = 1.0 / sw_hz
    t = np.arange(n, dtype=np.float64) * dwell_s
    envelope = np.exp(-t / t2_star_s)
    phase = 2.0 * np.pi * peak_hz * t
    real = envelope * np.cos(phase)
    imag = envelope * np.sin(phase)
    write_synthetic_bruker_1d(
        tmp_path,
        n_complex=n,
        real=real,
        imag=imag,
        DTYPA=2,
        BYTORDA=0,
        GRPDLY=0.0,  # off so the peak Hz isn't shifted by the digital filter
        SW_h=sw_hz,
        SFO1=sfo1_mhz,
    )
    fid_table = BrukerReader().read(tmp_path).primary
    return fourier.fft(fid_table)


def _spectrum_with_two_lorentzian_peaks(
    tmp_path: Path,
    *,
    peak1_hz: float,
    peak2_hz: float,
    amp1: float = 1.0,
    amp2: float = 0.5,
    n_complex: int = 2048,
    sw_hz: float = 10000.0,
    sfo1_mhz: float = _DEFAULT_SFO1_MHZ,
    t2_star_s: float = 0.05,
) -> Any:
    """Synthetic spectrum with two Lorentzian peaks (sum of two damped sinusoids).

    FFT is linear, so two superposed damped sinusoids produce two
    independent Lorentzians at their respective Hz positions. Used to
    verify that calibrating against one peak correctly positions the
    other on the ppm axis.
    """
    n = n_complex
    dwell_s = 1.0 / sw_hz
    t = np.arange(n, dtype=np.float64) * dwell_s
    envelope = np.exp(-t / t2_star_s)

    sin1 = envelope * np.exp(2j * np.pi * peak1_hz * t)
    sin2 = envelope * np.exp(2j * np.pi * peak2_hz * t)
    composite = amp1 * sin1 + amp2 * sin2

    write_synthetic_bruker_1d(
        tmp_path,
        n_complex=n,
        real=composite.real,
        imag=composite.imag,
        DTYPA=2,
        BYTORDA=0,
        GRPDLY=0.0,
        SW_h=sw_hz,
        SFO1=sfo1_mhz,
    )
    fid_table = BrukerReader().read(tmp_path).primary
    return fourier.fft(fid_table)


# ──────────────────────────────────────────────────────────────────────
# SOLVENT_PPM database
# ──────────────────────────────────────────────────────────────────────


def test_solvent_ppm_contains_expected_compounds() -> None:
    assert reference.SOLVENT_PPM["TMS"] == 0.00
    assert reference.SOLVENT_PPM["DSS"] == 0.00
    assert reference.SOLVENT_PPM["CDCl3"] == 7.26
    assert reference.SOLVENT_PPM["DMSO"] == 2.50
    assert reference.SOLVENT_PPM["D2O"] == 4.79
    assert reference.SOLVENT_PPM["MeOD"] == 3.31


# ──────────────────────────────────────────────────────────────────────
# hz_axis
# ──────────────────────────────────────────────────────────────────────


def test_hz_axis_endpoints_and_center(tmp_path: Path) -> None:
    """Hz axis: (k − N//2) · sw_hz / N — fftshifted-centred at carrier."""
    n = 1024
    sw_hz = 10000.0
    write_synthetic_bruker_1d(
        tmp_path, n_complex=n, DTYPA=2, BYTORDA=0, SW_h=sw_hz
    )
    spectrum = fourier.fft(BrukerReader().read(tmp_path).primary)

    axis = reference.hz_axis(spectrum)
    assert axis.shape == (n,)
    # Centre bin (k = N//2) → exactly 0 Hz (the carrier sits here after fftshift).
    assert float(axis[n // 2]) == 0.0
    # Leftmost bin: k = 0 → (0 − N//2) · sw_hz / N = -sw_hz / 2.
    assert float(axis[0]) == pytest.approx(-sw_hz / 2)
    # Uniform spacing of sw_hz / N between bins.
    spacing = float(axis[1] - axis[0])
    assert spacing == pytest.approx(sw_hz / n)


# ──────────────────────────────────────────────────────────────────────
# set_ppm_scale
# ──────────────────────────────────────────────────────────────────────


def test_set_ppm_scale_finds_peak_and_stamps_metadata(tmp_path: Path) -> None:
    """Single Lorentzian peak at known Hz → set_ppm_scale finds it to under a Hz."""
    peak_hz = -2400.0  # synthetic TMS position (carrier 2400 Hz above TMS)
    spectrum = _spectrum_with_lorentzian_peak(
        tmp_path, peak_hz=peak_hz, n_complex=2048
    )

    out = reference.set_ppm_scale(
        spectrum,
        compound="TMS",
        expected_hz=-2400.0,
        search_half_width_hz=100.0,
    )

    meta = unpack_metadata(out.schema.metadata)
    # The parabolic refinement lands well inside one bin (sw / N ≈ 4.88 Hz).
    assert "x.nmr.ref_hz" in meta
    assert abs(float(meta["x.nmr.ref_hz"]) - peak_hz) < 1.0
    assert meta["x.nmr.ref_ppm"] == 0.00
    assert meta["x.nmr.reference_compound"] == "TMS"


def test_set_ppm_scale_unknown_compound_raises(tmp_path: Path) -> None:
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=0.0)
    with pytest.raises(ValueError, match="Unknown reference compound"):
        reference.set_ppm_scale(
            spectrum, compound="UnobtainiumD", expected_hz=0.0
        )


def test_set_ppm_scale_ref_ppm_override(tmp_path: Path) -> None:
    """The ref_ppm override lets callers calibrate to non-database compounds."""
    peak_hz = -1500.0
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=peak_hz)
    out = reference.set_ppm_scale(
        spectrum,
        compound="UnobtainiumD",
        expected_hz=peak_hz,
        search_half_width_hz=50.0,
        ref_ppm=4.65,  # e.g. D₂O at 37 °C
    )
    meta = unpack_metadata(out.schema.metadata)
    assert meta["x.nmr.ref_ppm"] == 4.65
    assert meta["x.nmr.reference_compound"] == "UnobtainiumD"


def test_set_ppm_scale_logs_step(tmp_path: Path) -> None:
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2400.0)
    out = reference.set_ppm_scale(
        spectrum, compound="TMS", expected_hz=-2400.0, search_half_width_hz=50.0
    )
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) >= 1
    last = history[-1]
    assert last["step"] == "reference.set_ppm_scale"
    assert last["params"]["compound"] == "TMS"
    assert last["params"]["expected_hz"] == -2400.0


def test_set_ppm_scale_only_finds_intended_peak(tmp_path: Path) -> None:
    """Two well-separated peaks — the search window picks the intended one.

    If the search window correctly bounds the argmax, calibrating to
    peak1 should not be confused by the taller peak2 sitting at a
    distant Hz — `ref_hz` should land near peak1, not peak2.
    """
    peak1_hz = -2400.0   # intended reference, lower amplitude
    peak2_hz = +1800.0   # interferer, taller, far away
    spectrum = _spectrum_with_two_lorentzian_peaks(
        tmp_path,
        peak1_hz=peak1_hz,
        peak2_hz=peak2_hz,
        amp1=0.4,   # smaller — peak2 would dominate without the window
        amp2=1.0,
    )

    out = reference.set_ppm_scale(
        spectrum,
        compound="TMS",
        expected_hz=peak1_hz,
        search_half_width_hz=100.0,
    )
    ref_hz = float(unpack_metadata(out.schema.metadata)["x.nmr.ref_hz"])
    # Must lock onto peak1, not peak2 — search window enforces locality.
    assert abs(ref_hz - peak1_hz) < 10.0
    assert abs(ref_hz - peak2_hz) > 1000.0


# ──────────────────────────────────────────────────────────────────────
# ppm_axis
# ──────────────────────────────────────────────────────────────────────


def test_ppm_axis_without_calibration_raises(tmp_path: Path) -> None:
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=0.0)
    with pytest.raises(ValueError, match="ppm calibration metadata"):
        reference.ppm_axis(spectrum)


def test_ppm_axis_reference_compound_lands_at_zero(tmp_path: Path) -> None:
    """After referencing TMS to 0 ppm, the ppm axis at the reference index ≈ 0."""
    peak_hz = -2400.0
    spectrum = _spectrum_with_lorentzian_peak(
        tmp_path, peak_hz=peak_hz, n_complex=2048,
        sw_hz=10000.0, sfo1_mhz=_DEFAULT_SFO1_MHZ,
    )
    referenced = reference.set_ppm_scale(
        spectrum,
        compound="TMS",
        expected_hz=peak_hz,
        search_half_width_hz=100.0,
    )

    # The reference lands at 0 ppm exactly, and its position is refined
    # between samples (this grid's spacing is 4.88 Hz).
    meta = unpack_metadata(referenced.schema.metadata)
    ref_hz = float(meta["x.nmr.ref_hz"])
    assert float(reference.ppm_map(referenced)(torch.tensor([ref_hz], dtype=torch.float64))[0]) == pytest.approx(0.0, abs=1e-12)
    assert abs(ref_hz - peak_hz) < 1.0
    assert torch.allclose(reference.ppm_map(referenced).inverse(reference.ppm_axis(referenced)),
                          reference.hz_axis(referenced))  # fmt: skip


def test_ppm_axis_slope_is_one_over_the_reference_frequency(tmp_path: Path) -> None:
    """Per-bin ppm spacing should equal Hz spacing divided by sfo1_mhz."""
    n = 1024
    sw_hz = 10000.0
    sfo1_mhz = _DEFAULT_SFO1_MHZ
    spectrum = _spectrum_with_lorentzian_peak(
        tmp_path, peak_hz=-2400.0, n_complex=n, sw_hz=sw_hz, sfo1_mhz=sfo1_mhz,
    )
    referenced = reference.set_ppm_scale(
        spectrum, compound="TMS", expected_hz=-2400.0, search_half_width_hz=100.0
    )

    diffs_hz = torch.diff(reference.hz_axis(referenced))
    diffs_ppm = torch.diff(reference.ppm_axis(referenced))
    # TMS is at 0 ppm, 2400 Hz under the carrier: the scale's MHz is its frequency.
    expected = diffs_hz / (sfo1_mhz - 2400.0e-6)
    assert torch.allclose(diffs_ppm, expected, atol=1e-9)


def test_multi_peak_ppm_offset_matches_expected(tmp_path: Path) -> None:
    """After calibrating via peak1, peak2 should land at the expected ppm offset.

    The *grounded* version of the slope test: instead of verifying
    that Δppm = ΔHz / sfo1_mhz holds locally, this verifies that the
    absolute ppm of a second peak (located by argmax on the
    referenced spectrum) matches what its Hz position implies.

    Calibrate peak1 as TMS (= 0 ppm). Peak2 sits at ``peak2_hz`` in
    the same spectrum; its expected ppm under the calibration is
    ``(peak2_hz − ref_hz) / sfo1_mhz``. Find peak2 by argmax in a
    window around its expected Hz, look up the ppm value at that
    index, and compare.
    """
    n = 2048
    sw_hz = 10000.0
    sfo1_mhz = _DEFAULT_SFO1_MHZ
    peak1_hz = -2400.0   # TMS reference
    peak2_hz = -1200.0   # second peak; offset = 1200 Hz from TMS → ≈ 2.0 ppm at 600 MHz
    spectrum = _spectrum_with_two_lorentzian_peaks(
        tmp_path,
        peak1_hz=peak1_hz,
        peak2_hz=peak2_hz,
        amp1=1.0,
        amp2=0.5,
        n_complex=n,
        sw_hz=sw_hz,
        sfo1_mhz=sfo1_mhz,
    )

    # Calibrate using peak1 as TMS.
    referenced = reference.set_ppm_scale(
        spectrum,
        compound="TMS",
        expected_hz=peak1_hz,
        search_half_width_hz=50.0,
    )

    # Find peak2 by argmax in a window around its known Hz position.
    axis_hz = reference.hz_axis(referenced)
    axis_ppm = reference.ppm_axis(referenced)
    spectrum_real = fid_to_complex(referenced).real
    mask = (axis_hz >= peak2_hz - 50.0) & (axis_hz <= peak2_hz + 50.0)
    local_idx = int(torch.argmax(spectrum_real[mask]))
    peak2_idx = int(torch.where(mask)[0][local_idx])

    actual_peak2_ppm = float(axis_ppm[peak2_idx])

    # Expected ppm using the actual calibrated ref_hz (not the nominal peak1_hz,
    # which can disagree by up to one Hz bin from the argmax-located ref).
    meta = unpack_metadata(referenced.schema.metadata)
    ref_hz = float(meta["x.nmr.ref_hz"])
    expected_peak2_ppm = (float(axis_hz[peak2_idx]) - ref_hz) / sfo1_mhz

    # Tight tolerance: one ppm bin = sw_hz / N / sfo1_mhz ≈ 0.008 ppm at n=2048.
    assert abs(actual_peak2_ppm - expected_peak2_ppm) < 0.01

    # Sanity check on the absolute value: peak1 at -2400, peak2 at -1200,
    # sfo1 ≈ 600 MHz → expected ppm offset ≈ 2.0. Allow ~3 bins of slack
    # for the argmax-located ref_hz.
    nominal_expected = (peak2_hz - peak1_hz) / sfo1_mhz
    bin_ppm = sw_hz / n / sfo1_mhz
    assert abs(actual_peak2_ppm - nominal_expected) < 3 * bin_ppm


def test_set_ppm_scale_refuses_a_time_domain_fid(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=128, DTYPA=2)
    fid = BrukerReader().read(tmp_path).primary
    with pytest.raises(ValueError, match="freq domain"):
        reference.set_ppm_scale(fid, compound="TMS", expected_hz=-2400.0)


def test_set_ppm_scale_refuses_proton_shifts_for_another_nucleus(tmp_path: Path) -> None:
    """SOLVENT_PPM holds ¹H shifts: CDCl3 is 7.26 ppm in ¹H, 77.16 in ¹³C."""
    peak_hz = -2400.0
    write_synthetic_bruker_1d(tmp_path, n_complex=2048, DTYPA=2, NUC1="13C",
                              real=np.cos(2 * np.pi * peak_hz * np.arange(2048) / 10000.0) * np.exp(-np.arange(2048) / 400.0),
                              imag=np.sin(2 * np.pi * peak_hz * np.arange(2048) / 10000.0) * np.exp(-np.arange(2048) / 400.0))  # fmt: skip
    spectrum = fourier.fft(BrukerReader().read(tmp_path).primary)
    with pytest.raises(ValueError, match="nucleus"):
        reference.set_ppm_scale(spectrum, compound="CDCl3", expected_hz=peak_hz)
    out = reference.set_ppm_scale(spectrum, compound="CDCl3", expected_hz=peak_hz, ref_ppm=77.16)
    assert unpack_metadata(out.schema.metadata)["x.nmr.ref_ppm"] == 77.16


def test_a_shift_far_from_the_carrier_is_exact(tmp_path: Path) -> None:
    """13C at 150.9 MHz, carrier at 100 ppm: dividing by the carrier's
    frequency instead of the reference's put 200 ppm at 199.980."""
    zero_mhz, sw = 150.9, 40000.0
    sfo1 = zero_mhz * (1 + 100e-6)
    line = zero_mhz * (1 + 200e-6)
    ref_hz, line_hz = (zero_mhz - sfo1) * 1e6, (line - sfo1) * 1e6
    spectrum = _spectrum_with_two_lorentzian_peaks(tmp_path, peak1_hz=ref_hz, peak2_hz=line_hz, amp2=1.0,
                                                   n_complex=16384, sw_hz=sw, sfo1_mhz=sfo1)  # fmt: skip
    out = reference.set_ppm_scale(spectrum, "TMS", expected_hz=ref_hz, ref_ppm=0.0)
    y = fid_to_complex(out).real
    ppm = reference.ppm_axis(out)
    near = torch.where((ppm - 200.0).abs() < 1.0, y, torch.zeros_like(y))
    assert float(ppm[int(torch.argmax(near))]) == pytest.approx(200.0, abs=0.012)  # a sample is 0.016 ppm


def test_a_scale_of_a_line_away_from_zero_ppm_is_the_same(tmp_path: Path) -> None:
    """The same spectrum referenced by its 0 ppm line or by one at 7.26 ppm."""
    zero_mhz = 600.0
    hz = [(zero_mhz * (1 + d * 1e-6) - _DEFAULT_SFO1_MHZ) * 1e6 for d in (0.0, 7.26)]
    spectrum = _spectrum_with_two_lorentzian_peaks(tmp_path, peak1_hz=hz[0], peak2_hz=hz[1], amp2=1.0, n_complex=8192)
    axes = [reference.ppm_axis(reference.set_ppm_scale(spectrum, name, expected_hz=h))
            for name, h in zip(("TMS", "CDCl3"), hz, strict=True)]  # fmt: skip
    assert float((axes[0] - axes[1]).abs().max()) < 5e-4


def test_an_absent_reference_is_refused(tmp_path: Path) -> None:
    """With no line in the window, its edge or a noise spike was stamped as the reference."""
    flank = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2300.0)
    with pytest.raises(ValueError, match="local maximum"):
        reference.set_ppm_scale(flank, "TMS", expected_hz=-2400.0)
    rng = np.random.default_rng(0)
    write_synthetic_bruker_1d(tmp_path, n_complex=8192, real=rng.standard_normal(8192),
                              imag=rng.standard_normal(8192), DTYPA=2)  # fmt: skip
    noise = fourier.fft(BrukerReader().read(tmp_path).primary)
    for hz in range(-4000, 4001, 500):
        with pytest.raises(ValueError, match="noise|local maximum"):
            reference.set_ppm_scale(noise, "TMS", expected_hz=float(hz))


def _noise_spectrum(tmp_path: Path, n: int = 8192, seed: int = 0):
    rng = np.random.default_rng(seed)
    write_synthetic_bruker_1d(tmp_path, n_complex=n, real=rng.standard_normal(n), imag=rng.standard_normal(n), DTYPA=2)
    return fourier.fft(BrukerReader().read(tmp_path).primary)


@pytest.mark.parametrize("change", ["blanked", "one NaN", "quiet edges", "mostly blank"])
def test_an_absent_reference_is_refused_whatever_else_is_odd(tmp_path: Path, change: str) -> None:
    """A noise of 0 or NaN skipped the check: with 400 points blanked, 87 of
    91 windows of noise were stamped as TMS."""
    noise = _noise_spectrum(tmp_path)
    data = fid_to_complex(noise)
    if change == "blanked":
        data[6000:6400] = 0.0
    elif change == "one NaN":
        data[2100] = complex("nan")
    elif change == "quiet edges":
        data[:400] *= 0.1
        data[-400:] *= 0.1
    else:
        data[3000:] = 0.0
    table = replace_fid_data(noise, data)
    for hz in range(-4200, -1500, 300):
        with pytest.raises(ValueError, match="noise|local maximum"):
            reference.set_ppm_scale(table, "TMS", expected_hz=float(hz))


def test_a_spectrum_whose_noise_cannot_be_measured_is_accepted_only_when_told(tmp_path: Path) -> None:
    noise = _noise_spectrum(tmp_path)
    data = torch.zeros_like(fid_to_complex(noise))
    data[2047:2050] = torch.tensor([1.0, 3.0, 1.0], dtype=data.dtype)
    table = replace_fid_data(noise, data)
    hz = float(reference.hz_axis(table)[2048])
    with pytest.raises(ValueError, match="cannot be measured"):
        reference.set_ppm_scale(table, "TMS", expected_hz=hz)
    meta = unpack_metadata(reference.set_ppm_scale(table, "TMS", expected_hz=hz, min_snr=0).schema.metadata)
    assert meta["x.nmr.ref_hz"] == pytest.approx(hz) and meta["x.nmr.ref_snr"] is None


def test_a_missing_sample_beside_the_reference_leaves_it_found(tmp_path: Path) -> None:
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2400.0)
    data = fid_to_complex(spectrum)
    data[int(torch.argmax(data.real)) + 60] = complex("nan")
    out = reference.set_ppm_scale(replace_fid_data(spectrum, data), "TMS", expected_hz=-2400.0)
    assert unpack_metadata(out.schema.metadata)["x.nmr.ref_hz"] == pytest.approx(-2400.0, abs=1.0)


def test_an_unrecorded_nucleus_needs_its_shift_given(tmp_path: Path) -> None:
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2400.0)
    meta = {k: v for k, v in unpack_metadata(spectrum.schema.metadata).items() if k != "x.nmr.nucleus"}
    spectrum = spectrum.replace_schema_metadata(pack_metadata(meta))
    with pytest.raises(ValueError, match="nucleus"):
        reference.set_ppm_scale(spectrum, "CDCl3", expected_hz=-2400.0)
    reference.set_ppm_scale(spectrum, "CDCl3", expected_hz=-2400.0, ref_ppm=77.16)


@pytest.mark.parametrize("ref_ppm", [-1e6, -2e6])
def test_a_shift_that_no_frequency_has_is_refused(tmp_path: Path, ref_ppm: float) -> None:
    spectrum = _spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2400.0)
    with pytest.raises(ValueError, match="ref_ppm"):
        reference.set_ppm_scale(spectrum, "TMS", expected_hz=-2400.0, ref_ppm=ref_ppm)


def test_the_scale_is_exact_for_a_reference_far_from_zero_ppm(tmp_path: Path) -> None:
    """The frequency of 0 ppm is the reference's over 1 + its shift: left out,
    a 13C scale set by CDCl3 is 0.015 ppm off at 200 ppm from it."""
    out = reference.set_ppm_scale(_spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2400.0), "CDCl3",
                                  expected_hz=-2400.0, ref_ppm=77.16)  # fmt: skip
    ref_hz = unpack_metadata(out.schema.metadata)["x.nmr.ref_hz"]
    zero = (_DEFAULT_SFO1_MHZ * 1e6 + ref_hz) / (1 + 77.16e-6)
    hz = reference.hz_axis(out)
    want = (_DEFAULT_SFO1_MHZ * 1e6 + hz - zero) / zero * 1e6
    assert float((reference.ppm_axis(out) - want).abs().max()) < 1e-6


def test_a_recorded_shift_that_no_frequency_has_is_refused(tmp_path: Path) -> None:
    out = reference.set_ppm_scale(_spectrum_with_lorentzian_peak(tmp_path, peak_hz=-2400.0), "TMS", expected_hz=-2400.0)
    meta = unpack_metadata(out.schema.metadata) | {"x.nmr.ref_ppm": -1e6}
    with pytest.raises(ValueError, match="ref_ppm"):
        reference.ppm_map(out.replace_schema_metadata(pack_metadata(meta)))


@pytest.mark.parametrize("n", [128, 256])
def test_a_short_fids_noise_is_not_read_low_after_a_long_zero_fill(tmp_path: Path, n: int) -> None:
    """Judged 66 samples together, four measured points, it was down to half
    of itself, and a reference stood out twice as far as it does."""
    rng = np.random.default_rng(0)
    t = np.arange(n) / 10000.0
    line = 2.0 * np.exp(2j * np.pi * 700.0 * t - np.pi * 100.0 * t)

    def spectrum(fid):
        table = read_synthetic(tmp_path, n_complex=n, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=10000.0).primary
        return fourier.fft(zerofill.to_size(table, 16 * n))

    clean = fid_to_complex(spectrum(line)).real
    ratios = []
    for _ in range(20):
        noise = 0.2 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        sigma = float(fid_to_complex(spectrum(noise)).real.std())
        out = reference.set_ppm_scale(spectrum(line + noise), "TMS", expected_hz=700.0, min_snr=0)
        snr = unpack_metadata(out.schema.metadata)["x.nmr.ref_snr"]
        ratios.append(snr / (float(clean.max() - clean.median()) / sigma))
    assert max(ratios) < 1.35 and sum(ratios) / 20 < 1.15, (max(ratios), sum(ratios) / 20)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_noise_is_no_reference_beside_a_solvent_drawn_over(tmp_path: Path, dtype: torch.dtype) -> None:
    """The line's round-off was the quietest level, so any noise stood far above it."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        t = np.arange(4096) / 9600.0
        fid = 0.02 * (rng.standard_normal(4096) + 1j * rng.standard_normal(4096))
        for hz in (1500.0, -1500.0, 3000.0):
            fid += np.exp(2j * np.pi * hz * t - np.pi * 8.0 * t)
        table = read_synthetic(tmp_path, n_complex=4096, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=9600.0).primary
        spectrum = fourier.fft(zerofill.to_size(table, 4 * 4096))
        data = fid_to_complex(spectrum).clone()
        a, b = 6200, 10100
        line = torch.linspace(float(data.real[a - 200 : a].mean()), float(data.real[b : b + 200].mean()), b - a, dtype=torch.float64)
        data[a:b] = torch.complex(line, torch.zeros_like(line))
        with pytest.raises(ValueError, match="times the noise|not the top"):
            reference.set_ppm_scale(replace_fid_data(spectrum, data.to(dtype)), "TMS", expected_hz=-3500.0, search_half_width_hz=60.0)


def test_a_reference_beside_crowded_lines_is_accepted(tmp_path: Path) -> None:
    """The crowd's level is not the noise that a line in the clear is held to."""
    rng = np.random.default_rng(1)
    n, sw = 8192, 7200.0
    t = np.arange(n) / sw
    fid = 0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) + 0.3 * np.exp(2j * np.pi * -3300.0 * t - np.pi * 2.0 * t)
    for hz, height in zip(rng.uniform(-2600.0, 3400.0, 1500), rng.exponential(1.0, 1500), strict=True):
        fid += height * np.exp(2j * np.pi * hz * t - np.pi * 15.0 * t)
    table = read_synthetic(tmp_path, n_complex=n, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=sw).primary
    out = reference.set_ppm_scale(fourier.fft(table), "DSS", expected_hz=-3300.0, search_half_width_hz=40.0)
    assert unpack_metadata(out.schema.metadata)["x.nmr.ref_hz"] == pytest.approx(-3300.0, abs=0.5)
