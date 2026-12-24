"""Whether an MS2 scan's header names a query's precursor (ladder-evidence
plan §1.2): a reported flag, never a gate.

A data-dependent scan's header records the precursor the instrument
picked: its monoisotopic m/z and charge where it assigned them, otherwise
the m/z it isolated (``Ledger.precursor_mz`` is the one or the other). The
flag asks whether that m/z is within a tolerance of the query's M0, M+1 or
M+2 m/z, at the query's charge or none recorded. This is the prototype's
rule (protostar ``pool_dda_features.ms2_targeted``): isotopes spaced by
``ISOTOPE_MASS_DIFF / z``, the error in ppm of the query's M0 m/z, 10 ppm.

It is known only where the header can name a precursor: an MS2 scan that
was data-dependent (``Ledger.dependent`` 1) and records an m/z, for a query
with a precursor m/z and a charge. A scan the method fixed (a DIA window,
whose header m/z is its centre and charge the method's default; a targeted
scan, whose are the inclusion list's) and a scan of unknown dependency (an
imported ``.dia``) give unknown, never false. So a data-dependent scan with
no assignment (charge 0, as for 31,313 of 57,263 MS2 scans of a surveyed
DDA run) is compared by the m/z it isolated, as the prototype compares it,
and ``assigned`` says which the header m/z was.

What is kept per pair is the nearest isotope, the signed error and whether
the charges agree, so that any tolerance can be applied afterwards
(:meth:`HeaderMatch.matches`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from constellation.core.chem.elements import ISOTOPE_MASS_DIFF

#: M0, M+1 and M+2: the isotopes a header may name.
HEADER_ISOTOPES: int = 3
#: The prototype's tolerance on the header m/z, in ppm of the query's M0 m/z.
HEADER_TOLERANCE_PPM: float = 10.0


@dataclass(frozen=True)
class HeaderMatch:
    """Per (query, ledger row) pair: whether the scan's header can name a
    precursor for the query (``known``), the isotope of the query's
    precursor nearest the header m/z (0, 1 or 2; -1 where not known), the
    header m/z less that isotope's in ppm of the query's M0 m/z (NaN where
    not known), whether the header's charge is the query's or none
    (``charge_agrees``, False where not known), and whether the header m/z
    is the instrument's monoisotopic assignment rather than the m/z it
    isolated (``assigned``)."""

    query: np.ndarray
    row: np.ndarray
    known: np.ndarray
    isotope: np.ndarray
    error_ppm: np.ndarray
    charge_agrees: np.ndarray
    assigned: np.ndarray

    def matches(self, tolerance_ppm: float = HEADER_TOLERANCE_PPM) -> np.ndarray:
        """int8 per pair: 1 the header names the query's precursor (an
        isotope within ``tolerance_ppm``, the charge agreeing), 0 it names
        another, -1 unknown."""
        hit = self.charge_agrees & (np.abs(self.error_ppm) <= tolerance_ppm)
        return np.where(self.known, hit.astype(np.int8), -1).astype(np.int8)


def header_match(
    ledger,
    precursor_mz: np.ndarray,
    precursor_charge: np.ndarray,
    query: np.ndarray,
    row: np.ndarray,
) -> HeaderMatch:
    """The header of each pair's scan (``ledger`` rows ``row``) against the
    pair's query (``precursor_mz`` / ``precursor_charge`` indexed by
    ``query``; a charge below 1 is none). Every row must be an MS2 scan."""
    query = np.asarray(query, np.int64)
    row = np.asarray(row, np.int64)
    if row.size and (ledger.level[row] != 2).any():
        raise ValueError("a header names a query's precursor only in an MS2 scan")
    mz0 = np.asarray(precursor_mz, np.float64)[query]
    z = np.asarray(precursor_charge, np.int64)[query]
    header_mz = ledger.precursor_mz[row]
    header_z = ledger.precursor_charge[row].astype(np.int64)
    known = (ledger.dependent[row] == 1) & np.isfinite(header_mz) & np.isfinite(mz0) & (z >= 1)

    zz = np.where(known, z, 1)
    k = np.arange(HEADER_ISOTOPES)
    theory = np.where(known, mz0, 0.0)[:, None] + k[None, :] * ISOTOPE_MASS_DIFF / zz[:, None]
    error = (np.where(known, header_mz, 0.0)[:, None] - theory) / np.where(known, mz0, 1.0)[:, None] * 1e6
    nearest = np.argmin(np.abs(error), axis=1) if row.size else np.zeros(0, np.int64)  # ties: the lighter
    error_ppm = np.take_along_axis(error, nearest[:, None], axis=1)[:, 0] if row.size else np.zeros(0)
    return HeaderMatch(
        query=query,
        row=row,
        known=known,
        isotope=np.where(known, nearest, -1).astype(np.int8),
        error_ppm=np.where(known, error_ppm, np.nan),
        charge_agrees=known & ((header_z <= 0) | (header_z == z)),
        assigned=known & (ledger.assignment()[row] == 1),
    )


__all__ = ["HEADER_ISOTOPES", "HEADER_TOLERANCE_PPM", "HeaderMatch", "header_match"]
