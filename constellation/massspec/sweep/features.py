"""What a sweep can carry of each matched point beyond its m/z and
intensity (ladder-evidence plan §1.4).

A point is (m/z, intensity, features), named by its point id (its scan and
its position in the scan's stored order, ``Matches.point_index``). The
kernels match on m/z alone; a sweep carries the features its settings name
(``SweepSettings.point_features``, per MS level) to its matches, cells and
dense views, null where a cell matched nothing or a rule aggregated several
points. A feature nobody asks for is never read or computed.

Two kinds:

- **instrument**, read as stored: ``peak_noise``, ``peak_baseline`` and
  ``peak_resolution``, which the Thermo reader writes for each centroid of
  an Orbitrap centroid stream and leaves null elsewhere (ion-trap and
  profile scans, a ``.dia`` import);
- **derived**, from the scan the point is in, computed as its points are
  read and never stored:

  - ``percentile``: ``(rank + 1) / n`` over every point of the scan, rank
    ascending by intensity, equal intensities ranked as the evidence gate
    ranks them (``sweep.evidence``: of two equal points the lower m/z is
    the more intense), so the most intense point is 1;
  - ``tic_share``: intensity / the scan's TIC;
  - ``intensity_x_iit``: intensity × the scan's injection time in seconds
    (the ledger's, imputed where ``Ledger.iit_imputed`` says);
  - ``snr``: (intensity − ``peak_baseline``) / ``peak_noise``, null where
    either is.

A TIC, injection time or noise that is not finite and above 0 gives no
value (null), never an infinity.

Each level's features are computed over that level's scans only.

``percentile`` needs every point of its scan, so it is refused where a
sweep does not read whole scans: MS1 read precursor-major, by m/z.

Not the Counter's ion count: ``snr`` is a feature for reducers that ask
for it; the Counter's counts come from its gain model (PI, 2026-12-24).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from constellation.massspec.schemas import PEAK_INSTRUMENT_COLUMNS



@dataclass(frozen=True)
class PointFeature:
    """A named feature of a point: the bundle columns it reads (an
    instrument feature reads its own), whether it is computed from the
    point's scan, and whether it needs every point of the scan."""

    name: str
    kind: str  # "instrument" or "derived"
    columns: tuple[str, ...] = ()
    whole_scan: bool = False
    description: str = ""


POINT_FEATURES: dict[str, PointFeature] = {
    f.name: f
    for f in (
        PointFeature("peak_noise", "instrument", ("peak_noise",), description="the centroid's noise, as stored"),
        PointFeature("peak_baseline", "instrument", ("peak_baseline",),
                     description="the centroid's baseline, as stored"),  # fmt: skip
        PointFeature("peak_resolution", "instrument", ("peak_resolution",),
                     description="the centroid's resolution, as stored"),  # fmt: skip
        PointFeature("percentile", "derived", whole_scan=True,
                     description="(rank by intensity + 1) / points of the scan, ties as the evidence gate's"),  # fmt: skip
        PointFeature("tic_share", "derived", description="intensity / the scan's TIC"),
        PointFeature("intensity_x_iit", "derived", description="intensity × the scan's injection time (s)"),
        PointFeature("snr", "derived", ("peak_noise", "peak_baseline"),
                     description="(intensity − peak_baseline) / peak_noise"),  # fmt: skip
    )
}

#: The bundle point columns an instrument feature reads.
INSTRUMENT_COLUMNS: tuple[str, ...] = PEAK_INSTRUMENT_COLUMNS


def normalize(point_features: Mapping[int, Sequence[str]] | None) -> dict[int, tuple[str, ...]]:
    """``SweepSettings.point_features`` as {level: names}, each name known,
    in the registry's order, once; levels without any dropped."""
    out: dict[int, tuple[str, ...]] = {}
    for level, names in (point_features or {}).items():
        if isinstance(names, str):
            raise TypeError(f"point features for MS{level}: a sequence of names, not the string {names!r}")
        unknown = sorted(set(names) - set(POINT_FEATURES))
        if unknown:
            raise ValueError(f"unknown point features {unknown}: known are {sorted(POINT_FEATURES)}")
        ordered = tuple(n for n in POINT_FEATURES if n in set(names))
        if ordered:
            out[int(level)] = ordered
    return out


def columns_for(names: Sequence[str]) -> tuple[str, ...]:
    """The bundle point columns ``names`` read, in a fixed order."""
    wanted = {c for n in names for c in POINT_FEATURES[n].columns}
    return tuple(c for c in INSTRUMENT_COLUMNS if c in wanted)


def compute(
    names: Sequence[str],
    offsets: np.ndarray,
    intensity: np.ndarray,
    columns: Mapping[str, np.ndarray],
    tic: np.ndarray,
    iit_ms: np.ndarray,
) -> dict[str, np.ndarray]:
    """``names`` for every point of a block of whole scans, in the block's
    order (each scan's points sorted by m/z, ``offsets`` per scan): float64,
    NaN where a feature has no value. ``columns`` holds the instrument
    columns ``names`` read (NaN for null), ``tic`` and ``iit_ms`` each
    scan's TIC and injection time (ms)."""
    out: dict[str, np.ndarray] = {}
    counts = np.diff(offsets)
    intensity = np.asarray(intensity, np.float64)
    per_point = lambda v: np.repeat(np.asarray(v, np.float64), counts)  # noqa: E731
    for name in names:
        if name in INSTRUMENT_COLUMNS:
            out[name] = np.asarray(columns[name], np.float64)
        elif name == "percentile":
            out[name] = _percentile(offsets, intensity)
        elif name == "tic_share":
            out[name] = _over(intensity, per_point(tic))
        elif name == "intensity_x_iit":
            iit = per_point(iit_ms)
            values = intensity * iit / 1e3
            values[~_positive(iit)] = np.nan
            out[name] = values
        elif name == "snr":
            noise = np.asarray(columns["peak_noise"], np.float64)
            baseline = np.asarray(columns["peak_baseline"], np.float64)
            out[name] = _over(intensity - baseline, noise)
        else:  # pragma: no cover - normalize() refuses it first
            raise ValueError(f"unknown point feature {name!r}")
    return out


def _positive(v: np.ndarray) -> np.ndarray:
    """Finite and above 0: a TIC or injection time that is a measurement."""
    return np.isfinite(v) & (v > 0)


def _over(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """``numerator / denominator`` where the denominator is finite and above
    0, NaN elsewhere: a TIC of 0 gave an infinite share, which the match
    table kept (Codex's review B2)."""
    out = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=out, where=_positive(denominator))
    return out


def _percentile(offsets: np.ndarray, intensity: np.ndarray) -> np.ndarray:
    """``(rank + 1) / n`` per scan, ascending by intensity, ties as the
    evidence gate ranks them: the gate ranks each scan's points most
    intense first, ties to the lower m/z (``evidence._evidence_peaks``), and
    the ascending rank is that order reversed."""
    counts = np.diff(offsets)
    n = int(intensity.size)
    if n == 0:
        return np.empty(0)
    scan_of = np.repeat(np.arange(counts.size), counts)
    by = np.lexsort((np.arange(n), -intensity, scan_of))  # the gate's order
    first = np.repeat(offsets[:-1], counts)
    descending = np.empty(n, np.int64)
    descending[by] = np.arange(n) - first[by]
    size = np.repeat(counts, counts)
    return (size - descending) / size


def describe(point_features: Mapping[int, Sequence[str]]) -> dict[str, list[str]]:
    """For a stage key or a manifest: {"ms<L>": [names]}."""
    return {f"ms{lv}": list(names) for lv, names in sorted(normalize(point_features).items())}


__all__ = ["INSTRUMENT_COLUMNS", "POINT_FEATURES", "PointFeature", "columns_for", "compute", "describe", "normalize"]
