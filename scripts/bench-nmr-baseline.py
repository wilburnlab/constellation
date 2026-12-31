"""Area of synthetic NMR spectra that ``subtract_baseline`` keeps.

The numbers quoted in ``constellation/nmr/processing/baseline.py`` come from
here, with the default options (some minutes a core for each ``--snr`` and
``--ppm``; give one of each to run them side by side). Each spectrum has lines at random over 10 ppm of a sweep (600 MHz),
exponential heights whose mean is ``snr`` times the noise, and no baseline;
the area kept is the real part's sum after over before, and 1 is right.
One row per spectrum kind and stage: the least, the median and the most over
the seeds and acquisition lengths, with the share warned of or refused.

With ``--single``, one line on a 10 kHz sweep instead, its height ``snr``
times the noise, and the area kept within ten widths of it.

    python scripts/bench-nmr-baseline.py [--seeds 3] [--snr 10 30] [--hz 20 40]
    python scripts/bench-nmr-baseline.py --single --snr 20 100 1000
"""

from __future__ import annotations

import argparse
import itertools
import math
import statistics
import warnings

import torch

from constellation.nmr.io.schemas import fid_table, fid_to_complex
from constellation.nmr.processing import baseline, fourier, zerofill


def crowded(lines: int, width: float, snr: float, ppm: float, seconds: float, seed: int):
    """A spectrum of ``lines`` lines, ``width`` Hz wide at half height."""
    g = torch.Generator().manual_seed(seed)
    sw = 600.0 * ppm
    n = 2 ** round(math.log2(seconds * sw))
    t = torch.arange(n, dtype=torch.float64) / sw
    hz = -2600.0 + 6000.0 * torch.rand(lines, dtype=torch.float64, generator=g)
    height = -torch.log(torch.rand(lines, dtype=torch.float64, generator=g))
    fid = torch.zeros(n, dtype=torch.complex128)
    for i in range(0, lines, 100):
        fid += (height[i : i + 100, None] * torch.exp(2j * math.pi * hz[i : i + 100, None] * t)).sum(0)
    noise = sw / (math.pi * width) / snr / math.sqrt(n)
    fid = fid * torch.exp(-math.pi * width * t)
    fid += noise * torch.complex(torch.randn(n, dtype=torch.float64, generator=g), torch.randn(n, dtype=torch.float64, generator=g))
    meta = {"x.nmr.sw_hz": sw, "x.nmr.sfo1_mhz": 600.0, "x.nmr.axis_domain": ["time"], "x.nmr.nucleus": "1H"}
    return fourier.fft(fid_table(fid, meta))


def single(width: float, snr: float, seconds: float, fill: int, seed: int) -> dict[str, float]:
    """The area each stage keeps of one line, within ten widths of it."""
    sw = 10000.0
    n = 2 ** round(math.log2(seconds * sw))
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float64) / sw
    noise = sw / (math.pi * width) / snr / math.sqrt(n)
    fid = torch.exp(2j * math.pi * 1000.0 * t - math.pi * width * t)
    fid = fid + noise * torch.complex(torch.randn(n, dtype=torch.float64, generator=g), torch.randn(n, dtype=torch.float64, generator=g))
    meta = {"x.nmr.sw_hz": sw, "x.nmr.sfo1_mhz": 600.0, "x.nmr.axis_domain": ["time"], "x.nmr.nucleus": "1H"}
    spectrum = fourier.fft(zerofill.to_size(fid_table(fid, meta), n * fill))
    before = fid_to_complex(spectrum).real
    top, reach = int(before.argmax()), round(10 * width * n * fill / sw)
    area = math.atan(20.0) / (math.pi / 2) * 0.5 * n * fill  # the line's own, within ten widths
    kept = {}
    for stage in ("arpls", "whittaker"):
        taken = before - fid_to_complex(baseline.subtract_baseline(spectrum, stage)).real
        kept[stage] = 1.0 - float(taken[top - reach : top + reach + 1].sum()) / area
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--snr", type=float, nargs="+", default=[3.0, 10.0, 30.0])
    parser.add_argument("--ppm", type=float, nargs="+", default=[12.5, 14.0, 16.0])
    parser.add_argument("--seconds", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0])
    parser.add_argument("--lines", type=str, nargs="+", default=["300x10", "600x20", "1000x15", "1500x15", "3000x20"], help="COUNTxWIDTH")
    parser.add_argument("--stages", nargs="+", default=["arpls", "whittaker", "polynomial"])
    parser.add_argument("--hz", type=float, nargs="+", default=[baseline._ANCHOR_HZ], help="anchor windows to compare")
    parser.add_argument("--single", action="store_true", help="one line, not a crowd")
    args = parser.parse_args()
    if args.single:
        for snr, width in itertools.product(args.snr, (10.0, 20.0, 40.0)):
            got = [single(width, snr, *case) for case in itertools.product((0.82, 3.28), (1, 4), range(args.seeds))]
            for stage in got[0]:
                areas = [kept[stage] for kept in got]
                print(f"snr {snr:g} one line of {width:g} Hz {stage:10s} kept {min(areas):.3f} to {max(areas):.3f} of {len(areas)}", flush=True)
        return
    for snr, ppm, kind in itertools.product(args.snr, args.ppm, args.lines):
        count, width = kind.split("x")
        kept: dict = {(hz, stage): [] for hz in args.hz for stage in args.stages}
        for seconds, seed in itertools.product(args.seconds, range(args.seeds)):
            spectrum = crowded(int(count), float(width), snr, ppm, seconds, seed)
            before = float(fid_to_complex(spectrum).real.sum())
            for hz, stage in kept:
                baseline._ANCHOR_HZ = hz
                with warnings.catch_warnings(record=True) as said:
                    warnings.simplefilter("always")
                    try:
                        after = float(fid_to_complex(baseline.subtract_baseline(spectrum, stage)).real.sum())
                    except ValueError:
                        kept[hz, stage].append((None, True))
                        continue
                kept[hz, stage].append((after / before, bool(said)))
        for (hz, stage), got in kept.items():
            areas = [a for a, _ in got if a is not None] or [math.nan]
            silent = [a for a, w in got if not w] or [math.nan]
            print(
                f"snr {snr:g} {ppm:g} ppm {kind:8s} window {hz:g} Hz {stage:10s} kept {min(areas):.2f} {statistics.median(areas):.2f} "
                f"{max(areas):.2f}  least unwarned {min(silent):.2f}  refused {sum(a is None for a, _ in got)} "
                f"warned {sum(w for a, w in got if a is not None)} of {len(got)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
