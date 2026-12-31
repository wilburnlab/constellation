"""One real proton spectrum, against TopSpin's own processing of it.

``tests/data/nmr/proton_fid.txt`` holds the FID as acquired, one ``real
imaginary`` pair of integers to a line, and ``proton_spectrum.txt`` the real
part of the spectrum TopSpin made of it, one value to a line. The few numbers
needed to process it are the constants below. The spectrum is of a protein in
water: a crowded amide region (6.2 to 10.2 ppm), a crowded aliphatic one, and
what is left of the water line at the carrier.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from constellation.nmr.io.schemas import fid_to_complex
from constellation.nmr.processing import apodization, baseline, digital_filter, fourier, phase, reference, zerofill
from _nmr_fixtures import read_synthetic

DATA = Path(__file__).parent / "data" / "nmr"
SWEEP_HZ, DELAY_POINTS, SIZE = 8000.0, 76.0, 4096
#: TopSpin's zero-order phase, and its Gaussian window (LB in Hz, GB as a share of the acquisition).
PHC0, LB, GB = 74.6, -1.0, 0.1
#: Offsets from the carrier, in Hz: the amide region, and an empty stretch each side of it.
AMIDE, EMPTY = (750.0, 2750.0), ((350.0, 600.0), (3100.0, 3450.0))


def _spectrum(tmp_path: Path, ph0: float = -PHC0):
    fid = np.loadtxt(DATA / "proton_fid.txt")
    table = read_synthetic(tmp_path, n_complex=len(fid), real=fid[:, 0], imag=fid[:, 1], SW_h=SWEEP_HZ, GRPDLY=DELAY_POINTS).primary
    table = digital_filter.remove_digital_filter(table)
    # TopSpin's exp(-pi LB t + pi LB t^2 / (2 GB AQ)), as this package's Gaussian states it.
    sharpen = math.sqrt(2 * math.log(2) * abs(LB) / (math.pi * GB * len(fid) / SWEEP_HZ))
    table = zerofill.to_size(apodization.gaussian(table, LB, sharpen), SIZE)
    return phase.phase_correct(fourier.fft(table), ph0, 0.0)


def _likeness(ours: np.ndarray, hz: np.ndarray) -> float:
    """Correlation with TopSpin's spectrum in this package's order, 500 Hz each side of the water line left out."""
    topspin = np.loadtxt(DATA / "proton_spectrum.txt")[(SIZE - np.arange(SIZE)) % SIZE]
    away = np.abs(hz) > 500.0
    return float(np.corrcoef(ours[away], topspin[away])[0, 1])


def test_a_real_spectrum_is_topspins(tmp_path: Path) -> None:
    """The order of the points, the sign of the quadrature and of the phase, the filter delay and the window."""
    table = _spectrum(tmp_path)
    ours, hz = fid_to_complex(table).real.numpy(), np.asarray(reference.hz_axis(table))
    assert _likeness(ours, hz) > 0.999
    # What the figure can tell apart: a point's shift, the axis reversed, the phase with TopSpin's sign.
    assert _likeness(np.roll(ours, 1), hz) < 0.99 and _likeness(np.roll(ours, -1), hz) < 0.99
    assert _likeness(ours[::-1], hz) < 0.9
    assert _likeness(fid_to_complex(_spectrum(tmp_path, PHC0)).real.numpy(), hz) < 0.9


@pytest.mark.parametrize("stage", ["polynomial"] + [
    pytest.param(name, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"keeps {kept} of the area: #145"))
    for name, kept in (("arpls", "0 %"), ("whittaker", "71 %"))
])  # fmt: skip
def test_a_baseline_keeps_the_area_of_a_real_amide_region(tmp_path: Path, stage: str) -> None:
    """Against a straight line between the empty stretches. ``polynomial``
    keeps 95 % of this spectrum, which shows that the measure is sound, not
    that the stage is: over the 37 this one is from it kept a median of 37 %."""
    table = _spectrum(tmp_path)
    y, hz = fid_to_complex(table).real.numpy(), np.asarray(reference.hz_axis(table))
    (x0, y0), (x1, y1) = ((hz[at].mean(), np.median(y[at])) for at in ((hz > lo) & (hz < hi) for lo, hi in EMPTY))
    amide = (hz > AMIDE[0]) & (hz < AMIDE[1])
    area = float((y - y0 - (hz - x0) * (y1 - y0) / (x1 - x0))[amide].sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kept = float(fid_to_complex(baseline.subtract_baseline(table, stage)).real.numpy()[amide].sum()) / area
    assert 0.9 < kept < 1.1, kept


def test_no_baseline_is_a_default(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="stage"):
        baseline.subtract_baseline(_spectrum(tmp_path))
