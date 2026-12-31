"""Tests for `constellation.nmr.processing.baseline.subtract_baseline`."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from constellation.core.io.schemas import unpack_metadata
from constellation.core.signal.baseline import baseline_anchors
from constellation.core.signal.peaks import ArPLS
from constellation.nmr.io.schemas import fid_to_complex, noise_segment, replace_fid_data
from constellation.nmr.processing import baseline, fourier, zerofill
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


@pytest.mark.filterwarnings("ignore::UserWarning")  # a truncated FID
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
        baseline.subtract_baseline(fid, "arpls")
    spectrum = fourier.fft(fid)
    with pytest.raises(KeyError):
        baseline.subtract_baseline(spectrum, "no_such_baseline")
    with pytest.raises(ValueError, match="by name"):
        baseline.subtract_baseline(spectrum, ArPLS(), lam=1.0)


def _spectrum(tmp_path: Path, lines: list[tuple[float, float, float]], *, n: int = 16384, zero_fill: int = 1,
              noise: float = 0.002, seed: int = 0, corrupt: tuple = ()):  # fmt: skip
    """A spectrum over 10 kHz of ``(Hz, FWHM, amplitude)`` lines."""
    t, rng = np.arange(n) / 10000.0, np.random.default_rng(seed)
    fid = noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    for hz, width, amplitude in lines:
        fid += amplitude * np.exp(2j * np.pi * hz * t - np.pi * width * t)
    fid[: len(corrupt)] += np.asarray(corrupt)
    table = read_synthetic(tmp_path, n_complex=n, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=10000.0).primary
    return fourier.fft(zerofill.to_size(table, n * zero_fill) if zero_fill > 1 else table)


def _area(table, hz: float, width: float) -> float:
    y = fid_to_complex(table).real
    f = (torch.arange(y.numel()) - y.numel() // 2) * 10000.0 / y.numel()
    return float(y[(f - hz).abs() < 20 * width].sum()) / y.numel()


@pytest.mark.parametrize("zero_fill", [1, 2, 4])
@pytest.mark.parametrize("width, least", [(3.0, 0.99), (10.0, 0.98), (20.0, 0.96)])
def test_arpls_keeps_a_lines_area(tmp_path: Path, width: float, least: float, zero_fill: int) -> None:
    """At a fixed lam per sample a 20 Hz line kept under 0.8 of its area, and less after a zero-fill."""
    spectrum = _spectrum(tmp_path, [(700.0, width, 1.0)], zero_fill=zero_fill)
    kept = _area(baseline.subtract_baseline(spectrum, "arpls"), 700.0, width) / _area(spectrum, 700.0, width)
    assert least < kept < 1.01


def test_arpls_removes_the_roll_of_corrupted_first_samples(tmp_path: Path) -> None:
    lines = [(700.0, 3.0, 1.0), (-1500.0, 2.0, 0.5)]
    clean = fid_to_complex(_spectrum(tmp_path, lines)).real
    rolled = _spectrum(tmp_path, lines, corrupt=(4.0, -3.0, 2.0j, 1.0))
    assert float((fid_to_complex(rolled).real - clean).abs().median()) > 1.0
    out = fid_to_complex(baseline.subtract_baseline(rolled, "arpls")).real
    far = slice(500, -500)
    assert float((out - clean)[far].abs().median()) < 0.15


BOTH_SIGNS = [(-2000.0, 3.0, 1.0), (-500.0, 3.0, -1.0), (900.0, 3.0, 1.0), (2500.0, 3.0, -1.0)]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_arpls_does_not_delete_negative_lines(tmp_path: Path) -> None:
    """A negative line of -1588 came out at -5. Some of its area is still
    lost (the step warns, and the next test has the stage that keeps it)."""
    spectrum = _spectrum(tmp_path, BOTH_SIGNS)
    out = baseline.subtract_baseline(spectrum, "arpls")
    for hz, width, _ in BOTH_SIGNS:
        assert _area(out, hz, width) / _area(spectrum, hz, width) > 0.75


def test_lines_of_both_signs_warn_under_arpls_and_keep_their_area_under_whittaker(tmp_path: Path) -> None:
    spectrum = _spectrum(tmp_path, BOTH_SIGNS)
    with pytest.warns(UserWarning, match="both signs"):
        out = baseline.subtract_baseline(spectrum, "arpls")
    assert unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]["params"]["samples_below"] > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = baseline.subtract_baseline(spectrum, "whittaker")
        for hz, width, _ in BOTH_SIGNS:
            assert _area(out, hz, width) / _area(spectrum, hz, width) == pytest.approx(1.0, abs=0.02)
        baseline.subtract_baseline(_spectrum(tmp_path, [(700.0, 3.0, 1.0)], noise=0.02), "arpls")


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cycles_sets_lam_from_the_sweep_and_only_where_there_is_one(tmp_path: Path) -> None:
    spectrum = _spectrum(tmp_path, [(700.0, 3.0, 1.0)], n=2048)
    out = baseline.subtract_baseline(spectrum, "arpls", cycles=4)
    lam = unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]["params"]["stage"]["parameters"]["lam"]
    assert lam == pytest.approx((2048 / 4 / (2 * np.pi)) ** 4)
    for stage, bad in (("polynomial", {"cycles": 4}), ("arpls", {"cycles": 4, "lam": 1e6}), ("arpls", {"cycles": 0}),
                       (ArPLS(), {"cycles": 4})):  # fmt: skip
        with pytest.raises(ValueError):
            baseline.subtract_baseline(spectrum, stage, **bad)


@pytest.mark.parametrize("stage", ["whittaker", "polynomial"])
@pytest.mark.parametrize("width", [20.0, 50.0])
def test_a_fit_through_anchors_keeps_the_same_area_after_a_zero_fill(tmp_path: Path, stage: str, width: float) -> None:
    """The anchors' window was 33 samples at any zero-fill, so a line's flanks
    turned into anchors as it was drawn with more points: whittaker kept 0.81
    of a 50 Hz line, and 0.56 after a zero-fill to eight times the length."""
    kept = []
    for zero_fill in (1, 4, 8):
        spectrum = _spectrum(tmp_path, [(700.0, width, 1.0)], zero_fill=zero_fill)
        kept.append(_area(baseline.subtract_baseline(spectrum, stage), 700.0, width) / _area(spectrum, 700.0, width))
    assert max(kept) - min(kept) < 0.01 and min(kept) > (0.9 if width == 20.0 else 0.78)


@pytest.mark.parametrize("stage, by_sample", [("snip", {"iterations": 200}), ("opening", {"window": 401}),
                                              ("rolling_quantile", {"window": 401})])  # fmt: skip
def test_a_stage_that_counts_samples_is_not_run_on_a_default(tmp_path: Path, stage: str, by_sample: dict) -> None:
    """Their defaults took 14 to 98 % of a 10 Hz line as the zero-fill grew, without a word."""
    spectrum = _spectrum(tmp_path, [(700.0, 3.0, 1.0)], n=2048)
    with pytest.raises(ValueError, match="counts samples"):
        baseline.subtract_baseline(spectrum, stage)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # it follows the noise's lower edge, which is no miss
        baseline.subtract_baseline(spectrum, stage, **by_sample)


@pytest.mark.parametrize("stage", ["whittaker", "polynomial"])
def test_a_blanked_region_does_not_take_the_baseline(tmp_path: Path, stage: str) -> None:
    """The offset under every line was left in: areas 1.7 times too large."""
    clean = _spectrum(tmp_path, [(700.0, 3.0, 1.0)], noise=0.02)
    data = fid_to_complex(clean) + 30.0
    data[:1600] = 0.0  # 1000 Hz
    out = baseline.subtract_baseline(replace_fid_data(clean, data), stage)
    assert _area(out, 700.0, 3.0) / _area(clean, 700.0, 3.0) == pytest.approx(1.0, abs=0.2 if stage == "polynomial" else 0.03)


@pytest.mark.parametrize("cycles", [1e-80, 1025, 1e9])
def test_cycles_outside_the_spectrum_are_refused(tmp_path: Path, cycles: float) -> None:
    spectrum = _spectrum(tmp_path, [(700.0, 3.0, 1.0)], n=2048)
    try:
        baseline.subtract_baseline(spectrum, "arpls", cycles=cycles)
    except ValueError:
        return
    except OverflowError as e:
        pytest.fail(f"not a refusal: {e}")
    pytest.fail("accepted")


def test_the_arpls_warning_sees_a_modest_negative_line_and_no_false_one(tmp_path: Path) -> None:
    """25 sigma under the baseline warns; a clean spectrum, with or without noise, does not."""
    with pytest.warns(UserWarning, match="both signs"):
        baseline.subtract_baseline(_spectrum(tmp_path, [(700.0, 3.0, 1.0), (-900.0, 3.0, -0.3)], noise=0.02), "arpls")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for noise in (0.0, 0.02):
            baseline.subtract_baseline(_spectrum(tmp_path, [(700.0, 3.0, 1.0), (-900.0, 5.0, 0.3)], noise=noise), "arpls")


@pytest.mark.parametrize("n, zero_fill, window", [(2048, 1, 33), (2048, 4, 129), (65536, 1, 395)])
def test_the_anchor_window_covers_32_measured_points_and_60_hz(tmp_path: Path, n: int, zero_fill: int, window: int) -> None:
    out = baseline.subtract_baseline(_spectrum(tmp_path, [(700.0, 3.0, 1.0)], n=n, zero_fill=zero_fill), "polynomial")
    step = unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]
    used = step["params"]["stage"]["parameters"]
    assert used["window"] == window and used["min_width"] == -(-(window // 2) * 5 // 8)


def test_the_anchor_window_is_a_small_share_of_a_narrow_sweep(tmp_path: Path) -> None:
    """60 Hz of a 1 kHz sweep: a roll spread the window, and whittaker kept -50 to 214 % of the area."""
    n, sw = 4096, 1000.0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        t = np.arange(n) / sw
        fid = 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        clean = np.zeros(n, dtype=complex)
        for hz in rng.uniform(-400.0, 400.0, 4):
            for shift, height in ((-7.0, 0.5), (0.0, 1.0), (7.0, 0.5)):
                clean += height * np.exp(2j * np.pi * (hz + shift) * t - np.pi * 1.5 * t)
        fid = fid + clean
        spectrum = fourier.fft(read_synthetic(tmp_path, n_complex=n, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=sw).primary)
        rolled = _roll(spectrum, 100.0 * 0.02 * math.sqrt(n), 1.0)
        kept = float(fid_to_complex(baseline.subtract_baseline(rolled, "whittaker")).real.sum()) / float(fid_to_complex(spectrum).real.sum())
        assert 0.93 < kept < 1.04, (seed, kept)


def test_round_off_under_a_spectrum_without_noise_is_not_a_line() -> None:
    residual = torch.zeros(1, 4096, dtype=torch.float64)
    residual[0, 2000:2010], residual[0, 500] = 100.0, -0.05
    assert baseline._samples_below(residual) == 0
    residual[0, 500] = -0.5
    assert baseline._samples_below(residual) == 1


def _crowded(tmp_path: Path, seed: int, *, lines: int = 1500, width: float = 15.0, snr: float = 30.0, sw: float = 8400.0, n: int = 4096):
    """Lines of ``width`` Hz over 6 kHz of a sweep ``sw`` wide, their mean height ``snr`` times the noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sw
    fid = np.zeros(n, dtype=complex)
    for hz, height in zip(rng.uniform(-2600.0, 3400.0, lines), rng.exponential(1.0, lines), strict=True):
        fid += height * np.exp(2j * np.pi * hz * t)
    fid *= np.exp(-np.pi * width * t)
    noise = sw / (np.pi * width) / snr / np.sqrt(n)
    fid += noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return fourier.fft(read_synthetic(tmp_path, n_complex=n, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=sw).primary)


@pytest.mark.parametrize("stage", ["arpls", "whittaker"])
@pytest.mark.parametrize("sw, lines, width, snr, n", [
    (9600.0, 1500, 15.0, 30.0, 4096), (9600.0, 2000, 20.0, 10.0, 4096), (8400.0, 1000, 15.0, 10.0, 4096),
    (8400.0, 1500, 15.0, 30.0, 4096), (7200.0, 1500, 15.0, 30.0, 4096), (8400.0, 1500, 15.0, 10.0, 8192),
    (8400.0, 1500, 15.0, 10.0, 16384), (8400.0, 1000, 20.0, 30.0, 16384), (8400.0, 1500, 15.0, 10.0, 32768),
])  # fmt: skip
def test_a_crowded_spectrum_keeps_its_area(
    tmp_path: Path, stage: str, sw: float, lines: int, width: float, snr: float, n: int
) -> None:
    """arPLS from equal weights settled halfway up the lines, or stopped on
    the way down: 9 to 45 % of the area was kept, some of it silently. And
    from 2 s of acquisition the anchors' window was no wider than a line."""
    for seed in range(3):
        spectrum = _crowded(tmp_path, seed, lines=lines, width=width, snr=snr, sw=sw, n=n)
        before = float(fid_to_complex(spectrum).real.sum())
        kept = float(fid_to_complex(baseline.subtract_baseline(spectrum, stage)).real.sum()) / before
        assert (0.65 if stage == "arpls" else 0.8) < kept < 1.05, seed


def test_weak_crowded_lines_are_kept_out_of_the_anchors(tmp_path: Path) -> None:
    """At a spread of twice the noise, lines three times the noise were fitted as baseline."""
    kept = []
    for seed in range(4):
        spectrum = _crowded(tmp_path, seed, snr=3.0)
        out = baseline.subtract_baseline(spectrum, "whittaker")
        kept.append(float(fid_to_complex(out).real.sum()) / float(fid_to_complex(spectrum).real.sum()))
    assert sum(kept) / 4 > 0.8, kept


@pytest.mark.parametrize("n", [128, 256])
@pytest.mark.parametrize("stage", ["whittaker", "polynomial"])
def test_a_short_fid_zero_filled_far_keeps_its_area(tmp_path: Path, stage: str, n: int) -> None:
    """The window grew with the fill until the row had too few of them to read a noise from."""
    for seed in range(4):
        spectrum = _spectrum(tmp_path, [(700.0, 10.0, 1.0)], n=n, zero_fill=16, noise=0.01, seed=seed)
        try:
            out = baseline.subtract_baseline(spectrum, stage)
        except ValueError as e:
            pytest.fail(f"refused: {e}")
        assert _area(out, 700.0, 10.0) / _area(spectrum, 700.0, 10.0) == pytest.approx(1.0, abs=0.06)


def _roll(spectrum, height: float, cycles: float):
    data = fid_to_complex(spectrum)
    x = torch.arange(data.numel(), dtype=torch.float64) / data.numel()
    return replace_fid_data(spectrum, data + height * torch.cos(2 * torch.pi * cycles * x + 0.4))


def test_a_baseline_that_misses_the_noise_is_warned_of(tmp_path: Path) -> None:
    """A roll too quick for the curve makes arPLS run away: 200 sigmas off, and nothing said."""
    spectrum = _spectrum(tmp_path, [(700.0, 3.0, 1.0)], n=8192, noise=0.02)
    rolled = _roll(spectrum, 180.0, 3.0)
    with pytest.warns(UserWarning, match="misses"):
        out = baseline.subtract_baseline(rolled, "arpls")
    assert unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]["params"]["misses_baseline"] is True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for table, cycles in ((rolled, 30), (_roll(spectrum, 180.0, 1.0), None), (spectrum, None)):
            out = baseline.subtract_baseline(table, "arpls", cycles=cycles)
            assert unpack_metadata(out.schema.metadata)["x.nmr.processing_history"][-1]["params"]["misses_baseline"] is False


@pytest.mark.parametrize("off, misses", [(0.0, False), (1.5, True), (-1.5, True)])
def test_a_miss_is_judged_against_the_noise(tmp_path: Path, off: float, misses: bool) -> None:
    spectrum = _spectrum(tmp_path, [], n=8192, noise=0.02)
    noise = fid_to_complex(spectrum).real
    assert baseline._misses_baseline(spectrum, ((noise - noise.mean()) / noise.std() + off)[None]) is misses


def test_a_miss_is_seen_in_one_row_of_two_and_under_a_tall_point(tmp_path: Path) -> None:
    spectrum = _spectrum(tmp_path, [], n=8192, noise=0.02)
    y = torch.randn(2, 8192, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    y[:, 4000:4010] = 1e6
    assert baseline._misses_baseline(spectrum, y) is False
    y[1] += 3.0
    assert baseline._misses_baseline(spectrum, y) is True


@pytest.mark.parametrize("sweep, hz", [(500.0, 20.0), (1000.0, 20.0), (1500.0, 30.0), (2500.0, 50.0), (3000.0, 60.0), (10000.0, 60.0)])
def test_the_anchor_window_follows_a_narrow_sweep(tmp_path: Path, sweep: float, hz: float) -> None:
    t = np.arange(16384) / sweep
    table = fourier.fft(read_synthetic(tmp_path, n_complex=16384, real=np.exp(-t), imag=0.0 * t, DTYPA=2, SW_h=sweep).primary)
    assert (2 * baseline._anchor_half_window(table) + 1) * sweep / 16384 == pytest.approx(hz, abs=2 * sweep / 16384)


def test_a_crowd_on_a_narrow_sweep_keeps_its_area(tmp_path: Path) -> None:
    """At a hundredth of the sweep the window was one line wide: -13 to 80 % kept, unwarned."""
    n, sw = 4096, 3000.0
    t = np.arange(n) / sw
    for seed in range(6):
        rng = np.random.default_rng(seed)
        fid = np.zeros(n, dtype=complex)
        for hz, height in zip(rng.uniform(-900.0, 1200.0, 357), rng.exponential(1.0, 357), strict=True):
            fid += height * np.exp(2j * np.pi * hz * t - np.pi * 20.0 * t)
        fid += sw / (np.pi * 20.0) / 10.0 / np.sqrt(n) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        spectrum = fourier.fft(read_synthetic(tmp_path, n_complex=n, real=fid.real, imag=fid.imag, DTYPA=2, SW_h=sw).primary)
        kept = float(fid_to_complex(baseline.subtract_baseline(spectrum, "whittaker")).real.sum() / fid_to_complex(spectrum).real.sum())
        assert 0.8 < kept < 1.05, (seed, kept)


@pytest.mark.parametrize("stage, least", [("arpls", 0.7), ("whittaker", 0.82)])
def test_a_window_three_lines_wide_keeps_a_crowd_of_broad_ones(tmp_path: Path, stage: str, least: float) -> None:
    window = 2 * round(3 * 60.0 * 4096 / 8400.0 / 2) + 1
    for seed in range(6):
        spectrum = _crowded(tmp_path, seed, lines=500, width=60.0, snr=10.0)
        before = float(fid_to_complex(spectrum).real.sum())
        kept = float(fid_to_complex(baseline.subtract_baseline(spectrum, stage, window=window)).real.sum()) / before
        assert least < kept < 1.05, (seed, kept)


@pytest.mark.parametrize("stage", ["arpls", "whittaker", "polynomial"])
def test_a_tall_line_does_not_hide_a_miss(tmp_path: Path, stage: str) -> None:
    """The check allowed 1e-3 of the tallest point: 100 sigma beside a solvent line of 1e5."""
    spectrum = _spectrum(tmp_path, [(700.0, 3.0, 1.0), (0.0, 2.0, 500.0)], n=8192, noise=0.02)
    with pytest.warns(UserWarning, match="misses"):
        baseline.subtract_baseline(_roll(spectrum, 1800.0, 3.0), stage)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        baseline.subtract_baseline(spectrum, stage)


def test_a_residual_with_nothing_plain_in_it_is_a_miss(tmp_path: Path) -> None:
    """A median of no samples is NaN, which compared as no miss."""
    rolled = _roll(_spectrum(tmp_path, [(700.0, 3.0, 1.0)], n=8192, noise=0.02), 5400.0, 5.0)
    with pytest.warns(UserWarning, match="misses"):
        out = baseline.subtract_baseline(rolled, "whittaker")
    half = baseline._anchor_half_window(rolled)
    plain = baseline_anchors(fid_to_complex(out).real[None], window=2 * half + 1, k=1.5, min_width=math.ceil(half * 0.625))
    assert not bool(plain.any())  # or this tests nothing


@pytest.mark.parametrize("judge", [
    lambda table, y: baseline._misses_baseline(table, (y + 1.25)[None]),
    lambda table, y: baseline._samples_below((9.0 * (y < y.min() + 1e-9) * -1.0 + y)[None], noise_segment(table)) >= 1,
])  # fmt: skip
def test_the_warnings_read_the_noise_of_a_short_zero_filled_fid(tmp_path: Path, judge) -> None:
    for seed in range(8):
        table = _spectrum(tmp_path, [], n=256, zero_fill=16, noise=0.02, seed=seed)
        y = fid_to_complex(table).real
        assert judge(table, (y - y.mean()) / y.std()), seed


def test_both_warnings_judge_the_noise_over_measured_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """66 samples of an FID zero-filled 16 times are 4 measured points, and read its noise low."""
    from constellation.core.signal import noise

    table, seen, real = _spectrum(tmp_path, [], n=1024, zero_fill=16, noise=0.02), [], noise.segment_sd

    def judged(y, *, min_samples, **given):
        seen.append(min_samples)
        return real(y, min_samples=min_samples, **given)

    monkeypatch.setattr(noise, "segment_sd", judged)
    baseline.subtract_baseline(table, "arpls")
    assert seen.count(66 * 16) == 2 and min(seen) >= 64 * 16  # the two warnings, and the anchors' own


def test_a_polynomial_its_anchors_do_not_hold_is_refused(tmp_path: Path) -> None:
    """Carried to the sweep's ends it took 600 times the spectrum's area."""
    with pytest.raises(ValueError, match="undefined"):
        baseline.subtract_baseline(_crowded(tmp_path, 0, lines=3000, width=20.0, sw=6700.0), "polynomial")
