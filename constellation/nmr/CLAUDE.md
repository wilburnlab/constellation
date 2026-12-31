# CLAUDE.md — `constellation.nmr`

This file extends the project-wide rules in [../../CLAUDE.md](../../CLAUDE.md) and the core rules in [../core/CLAUDE.md](../core/CLAUDE.md). Read those first. Port history and open items: [docs/plans/nmrwelder-port.md](../../docs/plans/nmrwelder-port.md).

## Status

1D Bruker processing (partial; 2D not started).

| Module | Role |
|---|---|
| `nmr.io.schemas` | `NMR_FID_TABLE` (two rows, `real` / `imag`, each the whole FID flat in row-major order; the shape in `x.nmr.shape`, direct dimension last; `source_sha256` on each row names the files it came from, and `fid_to_complex` refuses rows of two acquisitions, rows that disagree with the table's metadata, and missing samples). `fid_to_complex` / `fid_table` / `replace_fid_data` cross to torch and back through one numpy buffer; `fid_shape`, `require_domain`, `log_step` |
| `nmr.io.bruker` | `BrukerReader` for a TopSpin experiment directory (`acqus` + `fid`); refuses odd TD, 2D+ (`ser`, which it does not read), data not sampled in complex pairs (`AQ_mod` 0 and 2), a missing or impossible parameter (nothing it decodes with has a default), and a `fid` longer than TD but for zero padding under 1024 bytes. The path is resolved, so `run_id` does not depend on how it was typed; `x.nmr.run_id` and `x.nmr.source_sha256` are stamped. Not in the suffix registry: an experiment is a directory, not an extension |
| `nmr.processing.digital_filter` | `remove_digital_filter`: moves t = 0 to index 0 by the exact delay, its fraction as a linear phase, and pads the end with `ceil(GRPDLY)` zeros; `grpdly=0` states that there was no filter, and the later steps know; "no filter" takes positive evidence, so data with any of the four keys recorded and none ruling a filter out (`GRPDLY = -1`, which DSPFVS < 20 writes for filtered data; a value that is not a number) are refused unless given `grpdly=`; DIGMOD = 0 (analogue) is never filtered, whatever GRPDLY says. `require_filter_removed` is the guard the FID steps (`apodization`, `zerofill`, `fourier.fft`) call; `fft(check_filter=False)` transforms an FID as it is |
| `nmr.processing.apodization` | `em` (lb = added FWHM in Hz), `gaussian` (NMRPipe's GM with centre 0, not TopSpin's GM), `sine_bell` |
| `nmr.processing.zerofill` | `to_size`, `double`, `to_next_power_of_two`; stamps `x.nmr.points_acquired`, the length before the first fill |
| `nmr.processing.fourier` | `fft` / `ifft` with the first-point factor (0.5 for unfiltered data, 1.0 after `remove_digital_filter`), recorded as `x.nmr.first_point_scale` |
| `nmr.processing.phase` | `phase_correct(ph0, ph1, pivot=N//2)` in degrees, over `core.signal.apply_polynomial_phase` |
| `nmr.processing.baseline` | `subtract_baseline(table, stage)`: any `core.signal.peaks.BASELINES` stage on the real part (`arpls` by default), its `identity()` logged. A named stage's `lam` comes from `cycles` (periods across the sweep, 8 by default) and the window all three fits look for baseline samples in from the sweep and the points measured (60 Hz, a fiftieth of a sweep under 3 kHz but at least 20 Hz, or 32 measured points if that is wider, and at most an eighth of the spectrum; a weak crowd of lines needs a `window=` at least three lines wide, and on a sweep under 2 kHz `whittaker` with one of 60 Hz), so neither changes with zero-filling; `snip`, `opening` and `rolling_quantile` count samples and need theirs given. `arpls` starts from the samples that look like baseline (from every sample alike it kept 9 to 45 % of a crowded spectrum's area) and warns when lines lie below its curve; every fitted baseline warns when it misses the parts that look like plain noise; `polynomial` is refused where its samples do not hold it. Use `whittaker` for lines of both signs and for crowded spectra |
| `nmr.processing.reference` | `set_ppm_scale` (a ¹H reference from `SOLVENT_PPM`, or `ref_ppm=` for any nucleus; refuses a window whose tallest point is not a line known to be at least `min_snr` above the noise), `hz_axis`, `ppm_map` (a `core.stats.monotone.LinearMap`; ppm of the 0 ppm frequency, which the reference line gives, not of SFO1), `ppm_axis` |

The 1D order: `BrukerReader().read` → `remove_digital_filter` → apodization → zerofill → `fft` → `phase_correct` → `subtract_baseline` → `set_ppm_scale`.

## Conventions

- **Every step is a table in, a table out**, through `replace_fid_data`, and appends `{"step", "params"}` to `x.nmr.processing_history` with `log_step`. A step refuses data in the wrong domain (`require_domain`: `x.nmr.axis_domain[-1]` is `"time"` or `"freq"`); `phase_correct` alone takes either.
- **The math lives in `core.signal`;** a step here holds NMR's units and conventions (Hz, degrees, ppm, Bruker's parameters) and nothing else. A new generic operation goes to `core.signal` with a batched, masked form (`[..., N]`, `valid=`) and, where it is a peak-picker stage kind, a registered stage.
- **Parameters** go through `core.validate.finite` / `integral` at the step's entry: a NaN is refused and a numpy or torch scalar becomes a plain number.
- **A default counted in samples changes with zero-filling.** Give a step's default in Hz, in cycles of the sweep, or from the data, for every parameter that counts samples (fixing `lam` and leaving the anchors' window was half a fix), or require it, and try the default on a short FID zero-filled 16 times.
- **Try every baseline and noise estimate on a spectrum that is mostly lines** (60 to 95 % of the sweep, several seeds) and measure the area kept: a few sparse lines hid that the default baseline took most of a crowded one.
- **Spectrum orientation:** after `fft`, index `k` is the offset `(k − N//2)·sw/N` Hz from the carrier, ascending. TopSpin and nmrglue index from the high-ppm end; a `ph1` copied from them needs translating. Bruker's quadrature sense (whether a positive offset is higher ppm on real data) is not yet checked against TopSpin.
- **Metadata keys** are `x.nmr.*` (no HUPO-PSI vocabulary covers them): the acquisition (`sw_hz`, `sfo1_mhz`, `bf1_mhz`, `o1_hz`, `grpdly`, `digmod`, `decim`, `dspfvs`, `aq_mod`, `nucleus`, `run_id`, `source_sha256`, ...) as the reader writes it, and the processing state (`axis_domain`, `digital_filter_removed`, `grpdly_removed`, `digital_filter_absent`, `points_acquired`, `first_point_scale`, `ref_snr`, `ref_hz`, `ref_ppm`, `reference_compound`).

## Not yet

Weak crowds of broad lines under the default baseline ([#144](https://github.com/wilburnlab/constellation/issues/144)); instrument text that looks like JSON read back as another type ([#143](https://github.com/wilburnlab/constellation/issues/143), `core.io`).

A real Bruker fixture checked against TopSpin or nmrglue (orientation, phase sign, intensities); the DSPFVS < 20 group-delay table; DTYPA=0 scaling by `2^NC` for intensities compared across experiments; acqus array parameters (returned as their raw `(0..N)` header); real data (`AQ_mod` 0, 2); 2D (`ser`, the indirect dimensions' quadrature schemes, the hypercomplex transpose).
