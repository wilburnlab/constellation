# CLAUDE.md — `constellation.nmr`

This file extends the project-wide rules in [../../CLAUDE.md](../../CLAUDE.md) and the core rules in [../core/CLAUDE.md](../core/CLAUDE.md). Read those first. Port history and open items: [docs/plans/nmrwelder-port.md](../../docs/plans/nmrwelder-port.md).

## Status

1D Bruker processing (partial; 2D not started).

| Module | Role |
|---|---|
| `nmr.io.schemas` | `NMR_FID_TABLE` (two rows, `real` / `imag`, each the whole FID flat in row-major order; the shape in `x.nmr.shape`, direct dimension last). `fid_to_complex` / `fid_table` / `replace_fid_data` cross to torch and back through one numpy buffer; `fid_shape`, `require_domain`, `log_step` |
| `nmr.io.bruker` | `BrukerReader` for a TopSpin experiment directory (`acqus` + `fid`); refuses odd TD and 2D+ (`ser`, which it does not read). Not in the suffix registry: an experiment is a directory, not an extension |
| `nmr.processing.digital_filter` | `remove_digital_filter`: discards `ceil(GRPDLY)` samples and pads the end; refuses filtered data whose delay is not recorded (DSPFVS < 20, `GRPDLY = -1`) unless given `grpdly=`; DIGMOD = 0 (analogue) is never filtered, whatever GRPDLY says. `require_filter_removed` is the guard the FID steps (`apodization`, `zerofill`, `fourier.fft`) call; `fft(check_filter=False)` transforms an FID as it is |
| `nmr.processing.apodization` | `em` (lb = added FWHM in Hz), `gaussian` (NMRPipe's GM with centre 0, not TopSpin's GM), `sine_bell` |
| `nmr.processing.zerofill` | `to_size`, `double`, `to_next_power_of_two` |
| `nmr.processing.fourier` | `fft` / `ifft` with the first-point factor (0.5 for unfiltered data, 1.0 after `remove_digital_filter`), recorded as `x.nmr.first_point_scale` |
| `nmr.processing.phase` | `phase_correct(ph0, ph1, pivot=N//2)` in degrees, over `core.signal.apply_polynomial_phase` |
| `nmr.processing.baseline` | `subtract_baseline(table, stage)`: any `core.signal.peaks.BASELINES` stage on the real part (`arpls` by default), its `identity()` logged |
| `nmr.processing.reference` | `set_ppm_scale` (a ¹H reference from `SOLVENT_PPM`, or `ref_ppm=` for any nucleus), `hz_axis`, `ppm_map` (a `core.stats.monotone.LinearMap`), `ppm_axis` |

The 1D order: `BrukerReader().read` → `remove_digital_filter` → apodization → zerofill → `fft` → `phase_correct` → `subtract_baseline` → `set_ppm_scale`.

## Conventions

- **Every step is a table in, a table out**, through `replace_fid_data`, and appends `{"step", "params"}` to `x.nmr.processing_history` with `log_step`. A step refuses data in the wrong domain (`require_domain`: `x.nmr.axis_domain[-1]` is `"time"` or `"freq"`); `phase_correct` alone takes either.
- **The math lives in `core.signal`;** a step here holds NMR's units and conventions (Hz, degrees, ppm, Bruker's parameters) and nothing else. A new generic operation goes to `core.signal` with a batched, masked form (`[..., N]`, `valid=`) and, where it is a peak-picker stage kind, a registered stage.
- **Spectrum orientation:** after `fft`, index `k` is the offset `(k − N//2)·sw/N` Hz from the carrier, ascending. TopSpin and nmrglue index from the high-ppm end; a `ph1` copied from them needs translating. Bruker's quadrature sense (whether a positive offset is higher ppm on real data) is not yet checked against TopSpin.
- **Metadata keys** are `x.nmr.*` (no HUPO-PSI vocabulary covers them): the acquisition (`sw_hz`, `sfo1_mhz`, `bf1_mhz`, `o1_hz`, `grpdly`, `digmod`, `decim`, `dspfvs`, `nucleus`, ...) as the reader writes it, and the processing state (`axis_domain`, `digital_filter_removed`, `first_point_scale`, `ref_hz`, `ref_ppm`, `reference_compound`).

## Not yet

A real Bruker fixture checked against TopSpin or nmrglue (orientation, phase sign, intensities); the DSPFVS < 20 group-delay table; DTYPA=0 scaling by `2^NC` for intensities compared across experiments; acqus array parameters (returned as their raw `(0..N)` header); 2D (`ser`, the indirect dimensions' quadrature schemes, the hypercomplex transpose).
