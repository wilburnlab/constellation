"""ppm-scale referencing and axis-construction helpers.

After Fourier transform, an NMR spectrum lives on a Hz axis: each
spectral bin maps to a frequency offset from the carrier (the
transmitter centre, at index ``N // 2`` after fftshift). To compare
spectra across instruments at different field strengths, the
convention is to express positions in **parts per million** of the
frequency ν₀ at which the scale is 0 (IUPAC's δ = (ν − ν₀) / ν₀):
``ppm = (Hz_signal − Hz_ref) / ν₀[MHz] + ppm_ref``. ν₀ follows from the
reference line, not from the carrier: dividing by ``SFO1`` instead (as
until 2026-12-31) put a ¹³C line at 200 ppm at 199.980. The reference
compound — TMS, DSS, a residual solvent peak — has a known ppm value
(0.00 for TMS / DSS by IUPAC convention; 7.26 for CDCl₃; etc.).

This module composes generic primitives with NMR domain knowledge:

    find_peak_in_window   (core.signal.calibration) — the apex of the
                          absorption-mode spectrum in a Hz search window,
                          refined between samples.
    LinearMap             (core.stats.monotone) — the affine Hz → ppm map
                          pinned by the reference, with its inverse.
    SOLVENT_PPM           (this module) — ¹H reference positions.

The public entry point is :func:`set_ppm_scale`, which finds the
reference peak in Hz, looks up its known ppm position, and stamps the
calibration metadata. The map is rebuilt from the stamped values by
:func:`ppm_map`, and the axis by :func:`ppm_axis`. Data is stored once; axes are
reconstructed from metadata — the standard "schema-stamped Arrow"
idiom in constellation.
"""

from __future__ import annotations

import pyarrow as pa
import torch

from constellation.core.io.schemas import unpack_metadata, with_metadata
from constellation.core.signal.calibration import find_peak_in_window
from constellation.core.signal.noise import segment_sd
from constellation.core.stats.monotone import LinearMap
from constellation.core.validate import finite
from constellation.nmr.io.schemas import acquisition_value, fid_shape, fid_to_complex, log_step, noise_segment, require_domain


# ──────────────────────────────────────────────────────────────────────
# NMR reference-compound standards database: ¹H chemical shifts only.
# ``set_ppm_scale`` refuses another nucleus unless ``ref_ppm`` is given
# (CDCl₃ is 7.26 ppm in ¹H and 77.16 in ¹³C).
#
# Values for the residual solvent peaks (CDCl₃, DMSO-d₆, D₂O, CD₃OD)
# are from Gottlieb, Kotlyar & Nudelman (1997) Table 1, the canonical
# reference cited >10,000 times:
#
#     Gottlieb, H. E., Kotlyar, V., & Nudelman, A. (1997).
#     NMR chemical shifts of common laboratory solvents as trace
#     impurities. *J. Org. Chem.* 62(21), 7512-7515.
#     DOI: 10.1021/jo971176v
#
# Fulmer et al. (2010) [DOI: 10.1021/om100106e] extends the Gottlieb
# table to a much larger set of solvents; ship from that source if the
# six entries below ever feel limiting.
#
# TMS = 0.00 and DSS = 0.00 are by IUPAC convention; see
#
#     Harris, R. K., Becker, E. D., Cabral de Menezes, S. M.,
#     Goodfellow, R., & Granger, P. (2001). NMR nomenclature: Nuclear
#     spin properties and conventions for chemical shifts (IUPAC
#     recommendations 2001). *Pure Appl. Chem.* 73(11), 1795-1818.
#     DOI: 10.1351/pac200173111795
#
# DSS specifically as the aqueous primary reference for biomolecular
# NMR is documented in Wishart et al. (1995) *J. Biomol. NMR* 6,
# 135-140 (DOI: 10.1007/BF00211777).
#
# Temperature dependence: the D₂O HDO peak shifts by ~0.01 ppm/°C
# (Gottlieb gives 4.79 at ambient ~22-25 °C). For 37 °C protein NMR
# the actual HDO position is closer to 4.65. Quantitative work at
# non-ambient temperatures should override ``ref_ppm`` in
# :func:`set_ppm_scale` with a temperature-corrected value rather
# than relying on the static dict.
# ──────────────────────────────────────────────────────────────────────


SOLVENT_PPM: dict[str, float] = {
    # Primary references (defined as 0.00 ppm by IUPAC convention)
    "TMS":   0.00,   # tetramethylsilane — primary reference for ¹H in non-aqueous
    "DSS":   0.00,   # 4,4-dimethyl-4-silapentane-1-sulfonate — aqueous biomolecular NMR
    # Residual solvent peaks (Gottlieb 1997 Table 1)
    "CDCl3": 7.26,   # CHCl in CDCl₃
    "DMSO":  2.50,   # DMSO-d₆ residual CHD
    "D2O":   4.79,   # HDO at ambient (~22-25 °C); see temperature-dependence note above
    "MeOD":  3.31,   # CD₃OD residual CHD₂
}


# ──────────────────────────────────────────────────────────────────────
# Axis-construction helpers (read-only; do not modify the table).
# ──────────────────────────────────────────────────────────────────────


def hz_axis(table: pa.Table) -> torch.Tensor:
    """Return the direct-dimension Hz axis (offset from carrier).

    For an fftshifted spectrum, the carrier sits at index ``N // 2``
    where ``Hz = 0``. The axis follows
    ``Hz[k] = (k − N // 2) · sw_hz / N`` for ``k = 0..N-1``, where
    ``N`` is the direct-dimension size and ``sw_hz`` is the direct
    sweep width (read from ``x.nmr.sw_hz``).

    Does not check that the table is in the frequency domain — the
    formula is well-defined regardless, and domain-state validation
    belongs at the calling layer.
    """
    n = fid_shape(table)[-1]
    sw_hz = acquisition_value(table, "x.nmr.sw_hz")
    k = torch.arange(n, dtype=torch.float64)
    return (k - n // 2) * sw_hz / n


def ppm_map(table: pa.Table) -> LinearMap:
    """The Hz → ppm map stamped by :func:`set_ppm_scale`:
    ``ppm = (Hz − x.nmr.ref_hz) / ν₀ + x.nmr.ref_ppm``, a ``LinearMap``
    whose ``inverse`` takes ppm back to Hz. ``ν₀`` is the frequency of
    0 ppm in MHz: the reference line's, ``x.nmr.sfo1_mhz + ref_hz / 10⁶``,
    over ``1 + ref_ppm / 10⁶``.

    Raises
    ------
    ValueError
        If the table has no ppm calibration metadata
        (``x.nmr.ref_hz`` and ``x.nmr.ref_ppm`` not stamped). Call
        :func:`set_ppm_scale` first, or stamp the keys manually.
    """
    meta = unpack_metadata(table.schema.metadata)
    if "x.nmr.ref_hz" not in meta or "x.nmr.ref_ppm" not in meta:
        raise ValueError(
            "Table has no ppm calibration metadata "
            "('x.nmr.ref_hz' and 'x.nmr.ref_ppm' not stamped). "
            "Call `set_ppm_scale` first, or stamp the keys manually."
        )
    ref_hz = finite("x.nmr.ref_hz", meta["x.nmr.ref_hz"])
    ref_ppm = finite("x.nmr.ref_ppm", meta["x.nmr.ref_ppm"], above=-1e6)
    zero_mhz = (acquisition_value(table, "x.nmr.sfo1_mhz") + ref_hz * 1e-6) / (1.0 + ref_ppm * 1e-6)
    hz = hz_axis(table)
    return LinearMap(1.0 / zero_mhz, ref_ppm - ref_hz / zero_mhz, domain=(float(hz[0]), float(hz[-1])))


def ppm_axis(table: pa.Table) -> torch.Tensor:
    """The direct-dimension ppm axis, :func:`hz_axis` through :func:`ppm_map`
    (ascending, as the Hz axis is)."""
    return ppm_map(table)(hz_axis(table))


# ──────────────────────────────────────────────────────────────────────
# set_ppm_scale — locate the reference peak and stamp calibration metadata.
# ──────────────────────────────────────────────────────────────────────


def _snr_at(spectrum: torch.Tensor, axis: torch.Tensor, position: float, reach: float, min_samples: int) -> float | None:
    """The height at ``position`` above the median of its surroundings
    (``reach`` Hz each side, at least 256 samples), over the spectrum's
    noise; None where that noise cannot be measured (a sigma of 0, or none)."""
    at = int(torch.argmin((axis - position).abs()))
    around = max(256, int(reach / float(axis[1] - axis[0])))
    level = float(spectrum[max(0, at - around) : at + around + 1].nanmedian())
    sigma = float(segment_sd(spectrum, min_samples=min_samples))
    return (float(spectrum[at]) - level) / sigma if sigma > 0 else None


def set_ppm_scale(
    table: pa.Table,
    compound: str,
    expected_hz: float,
    *,
    search_half_width_hz: float = 50.0,
    ref_ppm: float | None = None,
    min_snr: float = 5.0,
) -> pa.Table:
    """Locate a reference compound peak and stamp ppm calibration metadata.

    Procedure:

        1. Look up the compound's known ppm position from
           :data:`SOLVENT_PPM` (or use the explicit ``ref_ppm`` override
           — required for compounds not in the database, useful for
           temperature-corrected water referencing).
        2. Pull the absorption-mode (real-part) spectrum and the
           direct-dimension Hz axis.
        3. Find the actual Hz position of the reference peak via
           :func:`core.signal.calibration.find_peak_in_window` — the
           tallest point within the window centred on ``expected_hz``,
           refined between samples. The spectrum should be phased: an
           unphased line's tallest real point can sit off its centre.
           It must be the top of a line, and stand ``min_snr`` above the
           noise: with the reference absent, the flank of a neighbour or
           a noise spike is tallest, and calibrating to it moves every
           shift.
        4. Stamp ``x.nmr.ref_hz``, ``x.nmr.ref_ppm``, and
           ``x.nmr.reference_compound`` into the table metadata. The
           ppm axis is then reconstructed on demand by
           :func:`ppm_axis`.

    The table itself is not transformed — only the metadata changes.
    Data storage stays in the original form; the ppm convention is a
    metadata-derived view, the standard "schema-stamped Arrow" idiom
    in constellation.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE``-shaped table containing a frequency-domain
        spectrum (typically the output of :func:`fourier.fft`).
    compound : str
        Name of the reference compound (e.g. ``"TMS"``, ``"DSS"``,
        ``"CDCl3"``). Must be a key in :data:`SOLVENT_PPM` unless
        ``ref_ppm`` is supplied.
    expected_hz : float
        Approximate Hz position of the reference peak on the current
        spectrum, used as the centre of the search window. For TMS on
        a 600 MHz spectrometer with the carrier centred around 4 ppm,
        TMS sits near ``-(4 ppm × 600 MHz) ≈ -2400 Hz``.
    search_half_width_hz : float
        Half-width of the windowed argmax search, in Hz. Default
        50.0. Reduce if other peaks are close to the reference;
        increase if the expected position is poorly known.
    ref_ppm : float, optional
        Override the looked-up ppm position. Required for compounds
        not in :data:`SOLVENT_PPM`; useful for temperature-corrected
        water referencing (D₂O at 37 °C ≈ 4.65 ppm vs 4.79 ambient)
        or otherwise non-default references.
    min_snr : float
        The least height of the reference line above its surroundings, in
        units of the spectrum's noise (``core.signal.segment_sd``). The
        tallest of a few hundred noise samples passes 5 in
        1 of 5,000 to 40,000 windows (more, the more the noise is
        correlated: 5 Hz of broadening gives the first). A
        spectrum whose noise cannot be measured (most of it constant) is
        refused. In a zero-filled spectrum, a stretch overwritten with much
        weaker *white* noise is taken for the noise, and then noise passes
        for a line: overwrite with a constant or a straight line, or cut it
        out. 0 accepts any local maximum.

    Returns
    -------
    pa.Table
        Same data; updated metadata
        (``x.nmr.ref_hz``, ``x.nmr.ref_ppm``, ``x.nmr.ref_snr``,
        ``x.nmr.reference_compound``); processing history extended
        with one ``"reference.set_ppm_scale"`` entry.

    Raises
    ------
    ValueError
        If the table is not a spectrum; if ``compound`` is not in
        :data:`SOLVENT_PPM`, or the nucleus is not ¹H or not recorded, and
        no ``ref_ppm`` is supplied; if the search window is outside the Hz axis; or if
        there is no line in it (the tallest point is not a local maximum,
        or is not known to be at least ``min_snr``).
    """
    expected_hz = finite("expected_hz", expected_hz)
    search_half_width_hz = finite("search_half_width_hz", search_half_width_hz, above=0)
    ref_ppm = None if ref_ppm is None else finite("ref_ppm", ref_ppm, above=-1e6)  # -1e6 ppm is a frequency of 0
    min_snr = finite("min_snr", min_snr, lo=0)
    require_domain(table, "freq", "reference.set_ppm_scale")
    nucleus = unpack_metadata(table.schema.metadata).get("x.nmr.nucleus")
    if ref_ppm is None and nucleus != "1H":
        raise ValueError(
            f"SOLVENT_PPM holds ¹H shifts; this spectrum's nucleus is {nucleus or 'not recorded'}. "
            "Pass the reference's shift for that nucleus as `ref_ppm=`."
        )
    if ref_ppm is None:
        if compound not in SOLVENT_PPM:
            raise ValueError(
                f"Unknown reference compound {compound!r}. "
                f"Known compounds: {sorted(SOLVENT_PPM)}. "
                f"Pass `ref_ppm=` to override for non-database references."
            )
        ref_ppm = SOLVENT_PPM[compound]

    spectrum = fid_to_complex(table).real  # absorption mode
    axis = hz_axis(table)
    acquisition_value(table, "x.nmr.sfo1_mhz")  # the scale needs it: refuse before stamping one
    ref_hz = find_peak_in_window(
        spectrum,
        axis,
        expected_position=expected_hz,
        search_half_width=search_half_width_hz,
    )
    snr = _snr_at(spectrum, axis, ref_hz, search_half_width_hz, noise_segment(table))
    if min_snr > 0 and snr is None:
        raise ValueError(
            f"this spectrum's noise cannot be measured (most of it is constant), so whether the tallest point, at "
            f"{ref_hz:.6g} Hz, is a {compound} line is not known; min_snr=0 accepts it as it is"
        )
    if min_snr > 0 and not snr >= min_snr:
        raise ValueError(
            f"no {compound} line within {search_half_width_hz:g} Hz of {expected_hz:g} Hz: the tallest point, at "
            f"{ref_hz:.6g} Hz, stands {snr:.1f} times the noise above its surroundings (min_snr = {min_snr:g})"
        )

    out = with_metadata(table, {
        "x.nmr.ref_hz": ref_hz,
        "x.nmr.ref_ppm": float(ref_ppm),
        "x.nmr.ref_snr": snr,
        "x.nmr.reference_compound": compound,
    })
    return log_step(
        out,
        "reference.set_ppm_scale",
        compound=compound,
        expected_hz=expected_hz,
        search_half_width_hz=search_half_width_hz,
        ref_ppm=float(ref_ppm),
        ref_hz=ref_hz,
        min_snr=min_snr,
        ref_snr=snr,
    )


__all__ = ["SOLVENT_PPM", "hz_axis", "ppm_axis", "ppm_map", "set_ppm_scale"]
