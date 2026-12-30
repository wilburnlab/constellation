"""Empirical / sample-specific quantification schemas.

Five Arrow schemas paired with the theoretical structure in
``massspec.library``: per-tier abundance observations and calibrated
transmission efficiencies for the two conversion edges in the DAG.

    PROTEIN_QUANT                  per-acquisition protein abundances
    PEPTIDE_QUANT                  per-acquisition peptide abundances
    PRECURSOR_QUANT                per-acquisition precursor intensity
                                   + observed RT/CCS
    TRANSMISSION_PROTEIN_PEPTIDE   calibrated efficiency for the
                                   protein → peptide conversion;
                                   acquisition_id nullable to support
                                   run-agnostic calibration
    TRANSMISSION_PEPTIDE_PRECURSOR calibrated efficiency for the
                                   peptide → precursor conversion;
                                   same nullable convention
    PRECURSOR_CHROMATOGRAM         a precursor's chromatogram in one
                                   acquisition, one row per point
    FRAGMENT_QUANT                 the fragment ions a precursor's
                                   intensity was summed from, per
                                   acquisition, one row per ion

``efficiency`` is bounded ``(0, 1]`` on populated rows; ``-1.0`` is the
"uncalibrated" sentinel and is excluded from validation.

Sentinel ``-1.0`` for unset float fields (abundance, intensity,
rt_observed, ccs_observed, efficiency).
"""

from __future__ import annotations

import pyarrow as pa

from constellation.core.io.schemas import register_schema

# ──────────────────────────────────────────────────────────────────────
# Per-entity quantification
# ──────────────────────────────────────────────────────────────────────


PROTEIN_QUANT: pa.Schema = pa.schema(
    [
        pa.field("protein_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("abundance", pa.float64(), nullable=False),
        pa.field("score", pa.float64(), nullable=True),
    ],
    metadata={b"schema_name": b"ProteinQuant"},
)


PEPTIDE_QUANT: pa.Schema = pa.schema(
    [
        pa.field("peptide_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("abundance", pa.float64(), nullable=False),
        pa.field("score", pa.float64(), nullable=True),
    ],
    metadata={b"schema_name": b"PeptideQuant"},
)


PRECURSOR_QUANT: pa.Schema = pa.schema(
    [
        pa.field("precursor_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
        pa.field("rt_observed", pa.float64(), nullable=False),
        pa.field("ccs_observed", pa.float64(), nullable=False),
        pa.field("score", pa.float64(), nullable=True),
        # The retention-time window the intensity was integrated over
        # (seconds) and the number of ions it was summed from. Null when
        # the source does not say. ``n_quant_ions`` of 0 with intensity 0
        # is "identified, not quantified", which is different from "not
        # reported" and worth keeping apart.
        pa.field("rt_start", pa.float64(), nullable=True),
        pa.field("rt_end", pa.float64(), nullable=True),
        pa.field("n_quant_ions", pa.int32(), nullable=True),
    ],
    metadata={b"schema_name": b"PrecursorQuant"},
)


# The chromatogram a search engine summarised a precursor's elution with,
# in one acquisition: one row per point, in order of retention time
# (seconds). EncyclopeDIA's is the median of the precursor's fragment
# chromatograms over its integration window (``peptidequants.
# MedianChromatogramArray`` with its ``...RTArray``): about 30 points in a
# peptide-centric result, 1,000 in a ScribeTwo DDA result (PI, 2026-10-18:
# long form, like XIC_TRACE_TABLE).
PRECURSOR_CHROMATOGRAM: pa.Schema = pa.schema(
    [
        pa.field("precursor_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
    ],
    metadata={b"schema_name": b"PrecursorChromatogram"},
)


# The fragment ions a precursor's quantity was summed from, in one
# acquisition: their m/z, the intensity each contributed and how well its
# chromatogram correlated with the precursor's (null where the source does
# not say). The intensities of one precursor in one acquisition sum to
# its PRECURSOR_QUANT.intensity (EncyclopeDIA: ``peptidequants.
# QuantIon{Mass,Intensity,Correlation}Array``, summing to
# ``TotalIntensity``).
FRAGMENT_QUANT: pa.Schema = pa.schema(
    [
        pa.field("precursor_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("mz", pa.float64(), nullable=False),
        pa.field("intensity", pa.float64(), nullable=False),
        pa.field("correlation", pa.float64(), nullable=True),
    ],
    metadata={b"schema_name": b"FragmentQuant"},
)


# ──────────────────────────────────────────────────────────────────────
# Transmission efficiencies (per-edge calibrated parameters)
# ──────────────────────────────────────────────────────────────────────


TRANSMISSION_PROTEIN_PEPTIDE: pa.Schema = pa.schema(
    [
        pa.field("protein_id", pa.int64(), nullable=False),
        pa.field("peptide_id", pa.int64(), nullable=False),
        # Nullable: a missing acquisition_id means the calibration is
        # run-agnostic (single set of efficiencies for the whole study).
        pa.field("acquisition_id", pa.int64(), nullable=True),
        pa.field("efficiency", pa.float64(), nullable=False),
    ],
    metadata={b"schema_name": b"TransmissionProteinPeptide"},
)


TRANSMISSION_PEPTIDE_PRECURSOR: pa.Schema = pa.schema(
    [
        pa.field("peptide_id", pa.int64(), nullable=False),
        pa.field("precursor_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=True),
        pa.field("efficiency", pa.float64(), nullable=False),
    ],
    metadata={b"schema_name": b"TransmissionPeptidePrecursor"},
)


# ──────────────────────────────────────────────────────────────────────
# Chromatogram (XIC) extraction — target input + trace output
# ──────────────────────────────────────────────────────────────────────


#: 2 (2026-11-05): ``is_decoy``.
#: 3 (2026-11-07): ``rt_library`` and ``rt_scale``.
#: 4 (2026-11-09): ``decoy_set``.
XIC_TARGET_SCHEMA_VERSION: int = 4


# The normalized extraction-target contract: the single thing the
# chromatogram extractor consumes. Every real source (theoretical
# library `PRECURSOR_TABLE`, search `PSM_TABLE`, `PRECURSOR_QUANT`, or a
# bare hand-authored list) is adapted into this shape (see
# `massspec.quant.targets`), so "general m/z+RT target" and
# "search-results" are *sources*, not separate operations.
#
# `precursor_mz` is nullable because it is derivable from
# `modified_sequence` + `precursor_charge`; a valid row carries either an
# explicit `precursor_mz` (the no-peptide m/z case — MS1 only) OR the
# modseq+charge pair (required for MS2 fragment ladders). The extractor
# enforces that, not the schema. RT gating: explicit `[rt_start, rt_end]`
# overrides `rt_center ± rt_window`; all-null → all-RT (untargeted).
# `rt_center` is a time in the run's own seconds; a library's time on a
# model's scale (`rt_scale`: `chronologer_hi_seconds`, `irt`, ...) is
# carried as `rt_library` and gates nothing until it has been mapped onto
# the run (`massspec.rt`).
XIC_TARGET_TABLE: pa.Schema = pa.schema(
    [
        # Caller's id for output join-back (precursor_id / psm_id / row index).
        pa.field("target_id", pa.int64(), nullable=False),
        # ProForma 2.0; required for MS2, optional for MS1.
        pa.field("modified_sequence", pa.string(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        # The anchor; derivable from modseq+charge when null.
        pa.field("precursor_mz", pa.float64(), nullable=True),
        # RT gating. Explicit [start, end] overrides center ± window.
        pa.field("rt_center", pa.float64(), nullable=True),
        pa.field("rt_start", pa.float64(), nullable=True),
        pa.field("rt_end", pa.float64(), nullable=True),
        # Assigned-scan restriction (populated only from PSM sources).
        pa.field("scan", pa.int32(), nullable=True),
        # FK passthrough into library tiers.
        pa.field("precursor_id", pa.int64(), nullable=True),
        pa.field("peptide_id", pa.int64(), nullable=True),
        # A decoy target (from a search space's decoys); null where the
        # source does not say. Carried into the sweep's queries and summary.
        pa.field("is_decoy", pa.bool_(), nullable=True),
        # Which set of decoys a decoy belongs to (`PEPTIDE_TABLE.decoy_set`:
        # 0 the search's own decoys, 1, 2, ... extra or entrapment sets);
        # null for a target and where the source does not say. Which sets
        # compete in an FDR estimate is the estimate's decision, not this
        # table's, so every set is carried as it is.
        pa.field("decoy_set", pa.int16(), nullable=True),
        # The source library's own retention time and the clock it is on
        # (`x.massspec.prediction.rt_scale`): `observed` (a run's seconds,
        # which is then also `rt_center`) or a model's scale, for the
        # calibration that maps it onto this run.
        pa.field("rt_library", pa.float64(), nullable=True),
        pa.field("rt_scale", pa.string(), nullable=True),
    ],
    metadata={
        b"schema_name": b"XICTarget",
        b"schema_version": str(XIC_TARGET_SCHEMA_VERSION).encode("utf-8"),
    },
)


#: 2 (2026-11-10): with zero-filling (``drop_unmatched=False``), a channel outside
#: its scan's acquired m/z range gets no zero row: it was never measured.
#: 3 (2026-11-11): with zero-filling, a scan read and holding no points gives
#: its zero rows (it gave none, a gap in the trace).
#: 4 (2026-12-26, the second Claude review of §1.3, L-5): a gated trace
#: (``XicTraceReducer(gated=True)``) follows the evidence gate, which the
#: ladder's fragment-isotope reach changed (decisions 14 and 21): a channel
#: past what its ion's atoms can reach is no longer evidence, so M+20 of a
#: lone peptide's fragments gives no rows where it gave them.
XIC_TRACE_SCHEMA_VERSION: int = 4


# Long-form XIC extraction output — one row per matched (target, scan,
# ion-coordinate). A single `level`-discriminated table with nullable
# MS1-only / MS2-only coordinate columns (the `MS_PEAK_TABLE` /
# `SCAN_METADATA_TABLE` one-table-nullable-subset precedent).
#
# Schema dtype is float64 for every m/z-valued / m/z-derived column,
# aligned with `MS_PEAK_TABLE.mz`. NOTE this is the column dtype, not a
# precision guarantee: extracted against an f32-m/z peak index, the
# *realized* precision of `mz_observed` / `mz_error_*` is f32 unless the
# extractor's `exact_error` path re-derives them from the canonical
# table. `mz_error_*` are SIGNED, conventional (observed - theoretical),
# computed from the matched point and the channel's m/z (the matching
# kernel's own `signed_delta` is query − axis, the other way round, and the
# sweep does not use it), so downstream
# probabilistic scoring stays re-extraction-free. This is the terminal artifact;
# trace → PRECURSOR_QUANT reduction is a separate downstream step.
XIC_TRACE_TABLE: pa.Schema = pa.schema(
    [
        # FK → ACQUISITION_TABLE (supplied by caller; not in MS_PEAK_TABLE).
        pa.field("acquisition_id", pa.int64(), nullable=False),
        # FK → XIC_TARGET_TABLE.target_id (the join-back key).
        pa.field("target_id", pa.int64(), nullable=False),
        # ProForma, carried from the target for readability.
        pa.field("modified_sequence", pa.string(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=False),
        pa.field("level", pa.int8(), nullable=False),
        # Join keys back to MS_PEAK_TABLE / SCAN_METADATA_TABLE.
        pa.field("scan", pa.int32(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        # MS2 isolation-window provenance (NaN for MS1: written as numbers
        # from the scans' arrays, not as nulls).
        pa.field("isolation_lower", pa.float64(), nullable=True),
        pa.field("isolation_upper", pa.float64(), nullable=True),
        # MS1 coordinate (null on MS2 rows, but where the plan made fragment
        # isotope channels: then the fragment's isotope, ladder-evidence §1.3).
        pa.field("isotope", pa.int8(), nullable=True),
        # MS2 coordinates (reuse FRAGMENT_ION_TABLE conventions; null on MS1).
        pa.field("ion_type", pa.int8(), nullable=True),  # IonType enum value
        pa.field("position", pa.int32(), nullable=True),
        pa.field("fragment_charge", pa.int32(), nullable=True),
        pa.field("loss_id", pa.string(), nullable=True),
        pa.field("mz_theoretical", pa.float64(), nullable=False),
        pa.field("mz_observed", pa.float64(), nullable=True),
        # 0.0 for kept-unmatched rows (drop_unmatched=False).
        pa.field("intensity", pa.float64(), nullable=False),
        # Signed (observed - theoretical); NaN, like `mz_observed`, on kept
        # unmatched rows.
        pa.field("mz_error_da", pa.float64(), nullable=True),
        pa.field("mz_error_ppm", pa.float64(), nullable=True),
    ],
    metadata={
        b"schema_name": b"XICTrace",
        b"schema_version": str(XIC_TRACE_SCHEMA_VERSION).encode("utf-8"),
    },
)


# ──────────────────────────────────────────────────────────────────────
# Registration
# ──────────────────────────────────────────────────────────────────────


register_schema("ProteinQuant", PROTEIN_QUANT)
register_schema("PeptideQuant", PEPTIDE_QUANT)
register_schema("PrecursorQuant", PRECURSOR_QUANT)
register_schema("TransmissionProteinPeptide", TRANSMISSION_PROTEIN_PEPTIDE)
register_schema("TransmissionPeptidePrecursor", TRANSMISSION_PEPTIDE_PRECURSOR)
register_schema("XICTarget", XIC_TARGET_TABLE)
register_schema("XICTrace", XIC_TRACE_TABLE)
register_schema("PrecursorChromatogram", PRECURSOR_CHROMATOGRAM)
register_schema("FragmentQuant", FRAGMENT_QUANT)


__all__ = [
    "PROTEIN_QUANT",
    "PEPTIDE_QUANT",
    "PRECURSOR_QUANT",
    "TRANSMISSION_PROTEIN_PEPTIDE",
    "TRANSMISSION_PEPTIDE_PRECURSOR",
    "XIC_TARGET_TABLE",
    "XIC_TRACE_TABLE",
    "PRECURSOR_CHROMATOGRAM",
    "FRAGMENT_QUANT",
]
