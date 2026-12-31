"""Synthetic Bruker 1D experiments for the NMR tests.

``write_synthetic_bruker_1d`` writes an ``acqus`` (JCAMP-DX) and a ``fid``
(interleaved real / imaginary samples) that ``BrukerReader`` reads. The
default header has no digital filter (``GRPDLY = 0``), since the FIDs the
tests build are pure signal; a test of the filter step sets ``GRPDLY`` (and
``DECIM`` / ``DSPFVS`` / ``DIGMOD``) itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from constellation.nmr.io.bruker import BrukerReader

DEFAULT_ACQUS: dict[str, Any] = {
    "TD": 2048,  # = 2 × n_complex (default n_complex = 1024)
    "SW_h": 10000.0,
    # SFO1 = BF1 + O1/1e6. The carrier sits 2400 Hz above BF1, putting TMS
    # (at BF1 by convention) at -2400 Hz in the carrier-relative spectrum.
    "SFO1": 600.0024,
    "BF1": 600.0,
    "O1": 2400.0,
    "GRPDLY": 0.0,
    "DTYPA": 0,
    "BYTORDA": 0,
    "AQ_mod": 3,
    "NS": 16,
    "RG": 256.0,
    "PULPROG": "zg30",
    "NUC1": "1H",
    "TE": 298.0,
    "SOLVENT": "D2O",
    "INSTRUM": "AVANCE600",
}


def write_acqus(path: Path, params: dict[str, Any]) -> None:
    """Write a JCAMP-DX acqus file from a flat ``{KEY: value}`` dict."""
    lines = [
        "##TITLE= Parameter file, synthetic test fixture",
        "##JCAMP-DX= 5.00 Bruker JCAMP library",
        "##DATA TYPE= Parameter Values",
        "##ORIGIN= constellation tests",
        "##OWNER= constellation",
    ]
    for key, value in params.items():
        if isinstance(value, str):
            lines.append(f"##${key}= <{value}>")
        elif isinstance(value, int):
            lines.append(f"##${key}= {value}")
        else:
            lines.append(f"##${key}= {value:.6f}")
    lines.append("##END=")
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def write_fid_binary(path: Path, *, real: np.ndarray, imag: np.ndarray, dtypa: int, bytorda: int) -> None:
    """Write a Bruker FID binary (interleaved real/imag) at the given dtype/order."""
    base = "i4" if dtypa == 0 else "f8"
    order = "<" if bytorda == 0 else ">"
    interleaved = np.empty(real.size * 2, dtype=np.float64)
    interleaved[0::2] = real
    interleaved[1::2] = imag
    path.write_bytes(interleaved.astype(np.dtype(f"{order}{base}")).tobytes())


def write_synthetic_bruker_1d(
    directory: Path,
    *,
    n_complex: int = 1024,
    real: np.ndarray | None = None,
    imag: np.ndarray | None = None,
    **acqus_overrides: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Write a minimal Bruker 1D experiment into ``directory`` (which must
    exist) and return the ``(real, imag)`` arrays written. The default
    arrays are integers, so they survive the int32 default (``DTYPA=0``);
    tests of floating-point storage set ``DTYPA=2``."""
    params = {**DEFAULT_ACQUS, **acqus_overrides}
    params["TD"] = 2 * n_complex
    if real is None:
        real = np.arange(n_complex, dtype=np.float64) - n_complex // 2
    if imag is None:
        imag = (np.arange(n_complex, dtype=np.float64) - n_complex // 4) * 2
    write_acqus(directory / "acqus", params)
    write_fid_binary(directory / "fid", real=real, imag=imag, dtypa=int(params["DTYPA"]),
                     bytorda=int(params["BYTORDA"]))  # fmt: skip
    return real, imag


def read_synthetic(tmp_path: Path, **kwargs):
    """``write_synthetic_bruker_1d`` into ``tmp_path``, then read it."""
    write_synthetic_bruker_1d(tmp_path, **kwargs)
    return BrukerReader().read(tmp_path)
