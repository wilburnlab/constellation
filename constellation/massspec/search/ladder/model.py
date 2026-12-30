"""The ladder-evidence model (ladder-evidence plan §3.1, §3.3): ion classes,
bins, parameters and the per-ion log-likelihood ratio (LLR).

The LLR is the model's, under its stated approximations: a selected chance
point's error uniform on ±W, and the chance rate's plug-in estimate. E is
therefore a ranking statistic, not calibrated log10 evidence, until the
fit shows on held-out controls that the null is calibrated (plan §3.7, D39
and D45: under the model's own Poisson null the per-ion LLR's expectation
rises with local occupancy). Nothing may read E as a likelihood ratio or a
posterior.

For ion i of class c with residual error e (ppm), intensity I and
within-scan percentile r:

- **present**: matched with probability π_{c,g} = sigmoid(a_c + β_g), the
  error ~ N(μ, σ(I)) and the percentile ~ f_R(r); otherwise a chance point
  may sit in the window with probability q;
- **absent**: a chance point with probability q, its error uniform on ±W,
  its percentile ~ f_N(r).

q = 1 − exp(−κ_c λ), where λ = −ln(1 − p)·W/20 comes from the share p of
the ion's shadow positions holding a point (``sweep.shadows``): the pilot's
p = (h + 0.5)/41 under parity, h out of its 40 positions; under production
p = (h_a + 0.5)/(n_a + 1), the h_a positions hit among the n_a its scan
acquired (Codex's re-review of PR A, #4; plan §3.7, D26), which is the
pilot's where every position was acquired. A cell with no position acquired
(n_a = 0) has p = 1/2, the estimator's prior: no local evidence either way.
A matched ion scores log[π N f_R + (1 − π) q f_N / 2W] − log[q f_N / 2W]; an
unmatched ion scores log(1 − π); an ion outside its scan's acquired range
scores 0. E = Σ LLR / ln 10.

The constants, the class layout and the arithmetic are the prototype's
(protostar ``pool_dda_frag_score.py``, ``pool_confident_replicate.py``),
re-derived and held to them by tests.

Where the arithmetic runs (Codex's review of PR A, L4): the LLR itself
(π, q, the densities and their logarithms) runs in torch float64
(invariant 4). The bins, the chance rate λ and the sum of LLRs into E run
in NumPy, because the prototype's bins are taken in the precision of its
float32 rows (``intensity_bins``, ``percentile_bins``) and a float32
comparison has to stay one; they are lookups and one ``log1p``, not
numerics an optimizer differentiates.

The supply shift β has :data:`N_G` values for the scan's g (log10 TIC·iit,
the prototype's) and :data:`N_G_PURITY` (12) for production's purity g
(``purity_supply_bins``). The parity objective is the prototype's and has
no purity g (Codex's review of PR A, M7); production with the scan's g is
a supported ablation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch

from constellation.massspec.peptide.ions import IonType

__all__ = [
    "check_number",
    "freeze_json",
    "thaw_json",
    "frozen_array",
    "N_CLASSES",
    "INT_EDGES",
    "PCT_EDGES",
    "G_EDGES",
    "N_SHIFTS",
    "TIGHT_PPM",
    "Configuration",
    "LadderParameters",
    "ion_classes",
    "terminal_residue",
    "intensity_bins",
    "percentile_bins",
    "supply_bins",
    "purity_supply_bins",
    "chance_rate",
    "q_prob",
    "pi_prob",
    "ion_llr",
    "ladder_s",
]

#: Terminal basic residue (3) × b/y (2) × fragment charge 1–2 (2) ×
#: precursor charge 1–5+ (5) × position (6).
N_CLASSES = 360
#: The coarse classes the π hierarchy starts from: (b/y × fragment charge) ×
#: position, and the middle: each class pooled over its terminal residue.
N_COARSE = 24
N_MIDDLE = 120


def _frozen_edges(values) -> np.ndarray:
    """A bin-edge constant as an array that cannot be written (its memory an
    immutable ``bytes``; Codex's third review of PR A, H3): the edges are
    part of every parameter set's key, so they are checked by value and
    layout before scoring (:func:`check_edges`)."""
    a = np.ascontiguousarray(np.asarray(values, np.float64))
    return np.frombuffer(a.tobytes(), np.float64).reshape(a.shape)


#: Quarter edges of n/L for the position classes past ion 2; searched on the
#: left, so the quarters are right-closed (ion 3 of 12 is in the first).
POS_EDGES = _frozen_edges([0.25, 0.5, 0.75])
#: log10 intensity bin edges for σ(I): 11 bins.
INT_EDGES = _frozen_edges(np.arange(2.5, 7.01, 0.5))
N_INT = INT_EDGES.size + 1
#: Percentile bin edges for f_R and f_N: 10 bins on [0, 1].
PCT_EDGES = _frozen_edges(np.linspace(0.0, 1.0, 11))
N_PCT = PCT_EDGES.size - 1
#: log10 supply edges for β_g: 6 bins; a missing g is bin 2.
G_EDGES = _frozen_edges([4.3, 4.7, 5.0, 5.3, 5.6])
#: The edges' values, as this code defines them (a tuple cannot change).
_EDGE_VALUES = {"POS_EDGES": tuple(POS_EDGES.tolist()), "INT_EDGES": tuple(INT_EDGES.tolist()),
                "PCT_EDGES": tuple(PCT_EDGES.tolist()), "G_EDGES": tuple(G_EDGES.tolist())}  # fmt: skip
N_G = G_EDGES.size + 1
G_MISSING_BIN = 2
#: Production's purity g: bins 0..5 of log10(purity·TIC·iit) where the
#: purity is certain, and 6..11 of the scan's own log10(TIC·iit) where it is
#: not (missing, partial or incomplete): a fallback with coefficients of its
#: own, never pooled with the purity's bins (Codex's design review, M3).
N_G_PURITY = 2 * N_G
#: The pilot's shadow positions, which λ's formula assumes.
N_SHIFTS = 40
#: The chance count's own window (ppm) that λ is scaled from.
SHADOW_PPM = 20.0
#: The pilot's shadow positions (steps of :data:`SHADOW_SPACING` / z, its
#: ``SHIFTS``) and step: the chance rate's calibration assumes exactly these
#: (Codex's review of PR A, M6). Frozen here, not read from the sweep.
SHADOW_SHIFTS = tuple(range(-23, -3)) + tuple(range(4, 24))
SHADOW_SPACING = 1.000495
#: The ladder score's tight window (ppm, raw error).
TIGHT_PPM = 10.0
Q_CLIP = (1e-4, 0.98)
PI_CLIP = (1e-3, 0.98)

Configuration = Literal["parity", "production"]


def check_frozen(name: str, value, shape: tuple[int, ...]) -> None:
    """Refuse an array that is not a frozen parameter array of ``shape``
    (plan §3.7, D40, D64): an ndarray of float64, exactly that shape, packed
    (C-contiguous, strides of one float64), read-only, its memory an
    immutable ``bytes``. Its interpretation is checked as well as its bytes:
    NumPy lets a read-only array's strides, shape or dtype be reassigned in
    place, so a stride of 0 made every class read the first logit, E moved,
    and the key stayed (Codex's third review of PR A, H3)."""
    if not isinstance(value, np.ndarray) or value.flags.writeable:
        raise ValueError(f"{name} is not a frozen parameter array")
    if value.dtype != np.float64 or value.shape != tuple(shape):
        raise ValueError(f"{name} must be {shape} float64 values; got {value.dtype} of shape {value.shape}")
    if not value.flags.c_contiguous or value.strides != tuple(
            int(np.prod(shape[i + 1:], dtype=np.int64)) * 8 for i in range(len(shape))):  # fmt: skip
        raise ValueError(f"{name}'s layout was changed (strides {value.strides}): it no longer reads its own values")
    base = value
    while isinstance(base, np.ndarray):
        base = base.base
    if not isinstance(base, bytes):
        raise ValueError(f"{name} is not the parameters' own frozen array (its memory is not immutable)")


def check_edges() -> None:
    """The bin edges are this code's, by value and layout (D64): they are
    read by every bin and named by every parameter set's key."""
    for name, values in _EDGE_VALUES.items():
        arr = globals()[name]
        check_frozen(name, arr, (len(values),))
        if tuple(arr.tolist()) != values:
            raise ValueError(f"the bin edges {name} were changed: {arr.tolist()} is not {list(values)}")


def check_number(name: str, value, *, positive: bool = False) -> float:
    """A real number, exactly (plan §3.7, D43): an int or a float (NumPy's
    too), never a bool or a string ("5" and True were read as 5.0 and 1.0),
    finite, and with ``positive`` above 0; returned as a float without the
    sign of a zero. The one check of every scalar of the ladder's settings
    and parameters."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite{' positive' if positive else ''} number, not {value!r}")
    v = float(value)
    if not math.isfinite(v) or (positive and not v > 0):
        raise ValueError(f"{name} must be a finite{' positive' if positive else ''} number, not {value!r}")
    return v + 0.0


def frozen_array(values, dtype=np.float64) -> np.ndarray:
    """A read-only copy of ``values`` that cannot be made writable again
    (its memory is an immutable ``bytes``; plan §3.7, D40), zeros without a
    sign. Pickled, it is rebuilt through its owner's constructor."""
    a = np.array(values, dtype, copy=True)
    if a.dtype.kind == "f":
        a = a + 0.0
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), a.dtype).reshape(a.shape)


def freeze_json(value, what: str = "the value"):
    """``value`` as canonical, immutable JSON data (plan §3.7, D41): a
    mapping with string keys becomes a read-only mapping, a list, tuple or
    array a tuple (whole, never a truncated print), a NumPy scalar its
    Python value, a zero its unsigned 0. Anything JSON cannot hold exactly
    (a non-string key, a path, an object) is refused, not printed."""
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{what}: a key must be a string, not {k!r}")
            out[k] = freeze_json(v, what)
        return MappingProxyType(out)
    if isinstance(value, np.ndarray):
        return tuple(freeze_json(v, what) for v in value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(v, what) for v in value)
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return value + 0.0
    raise ValueError(f"{what}: {type(value).__name__} {value!r} is not JSON data")


def thaw_json(value):
    """A :func:`freeze_json` value as plain, mutable JSON data."""
    if isinstance(value, Mapping):
        return {k: thaw_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(v) for v in value]
    return value


def terminal_residue(sequence: str) -> int:
    """0 for a C-terminal K/R, 1 for an N-terminal K/R, 2 for neither (the
    unmodified sequence)."""
    if not sequence:
        return 2
    if sequence[-1] in "KR":
        return 0
    if sequence[0] in "KR":
        return 1
    return 2


def ion_classes(
    term: np.ndarray,
    ion_type: np.ndarray,
    fragment_charge: np.ndarray,
    precursor_charge: np.ndarray,
    position: np.ndarray,
    length: np.ndarray,
) -> np.ndarray:
    """Each ion's class (0..359), elementwise: ``term`` per ion
    (:func:`terminal_residue`), ``ion_type`` (b or y), ``fragment_charge``
    (1 or 2), the precursor's charge (clipped to 1..5), ``position`` the bond
    index as the ladder has it (b holds residues 0..position) and ``length``
    the peptide's. The ion number n is position + 1 for b and L − 1 −
    position for y; the position class is 0 for ion 1, 1 for ion 2, else
    2 + the right-closed quarter of n/L."""
    ion_type = np.asarray(ion_type)
    is_y = ion_type == int(IonType.Y)
    is_b = ion_type == int(IonType.B)
    if not np.all(is_b | is_y):
        raise ValueError("the ladder model has classes for b and y ions only")
    fz = np.asarray(fragment_charge, np.int64)
    if np.any((fz < 1) | (fz > 2)):
        raise ValueError("the ladder model has classes for fragment charges 1 and 2 only")
    position = np.asarray(position, np.int64)
    length = np.asarray(length, np.int64)
    n = np.where(is_y, length - 1 - position, position + 1)
    rel = n / np.maximum(length, 1)
    pos = np.where(n == 1, 0, np.where(n == 2, 1, 2 + np.searchsorted(POS_EDGES, rel)))
    qz = np.clip(np.asarray(precursor_charge, np.int64), 1, 5)
    t = is_y.astype(np.int64)
    return (np.asarray(term, np.int64) * 120 + ((t * 2 + (fz - 1)) * 5 + (qz - 1)) * 6 + pos).astype(np.int16)


def coarse_class(c: np.ndarray) -> np.ndarray:
    """A class's coarse class (0..23): (b/y × fragment charge) × position."""
    c = np.asarray(c, np.int64)
    return ((c % 120) // 30) * 6 + (c % 6)


def middle_class(c: np.ndarray) -> np.ndarray:
    """A class pooled over its terminal residue (0..119)."""
    return np.asarray(c, np.int64) % 120


def intensity_bins(intensity: np.ndarray) -> np.ndarray:
    """σ's bin of each intensity (0..10). The logarithm is taken in the
    intensity's own precision: float32 intensities (the prototype's ion
    rows) take a float32 log10, as the prototype does. That float32 log10
    is the float64 one rounded to float32 (correctly rounded), not numpy's
    float32 kernel, whose last bit depends on the CPU's SIMD path: on a CI
    runner ``log10(float32(10000.001))`` came out one ulp above 4.0, so the
    bin moved from 3 to 4 (D65)."""
    intensity = np.asarray(intensity)
    if intensity.dtype == np.float32:
        x = np.log10(np.maximum(intensity, np.float32(1.0)).astype(np.float64)).astype(np.float32)
    else:
        x = np.log10(np.maximum(intensity.astype(np.float64), 1.0))
    return np.clip(np.searchsorted(INT_EDGES, x), 0, INT_EDGES.size).astype(np.int16)


def percentile_bins(percentile: np.ndarray) -> np.ndarray:
    """f_R's and f_N's bin of each percentile (0..9), compared in the
    percentile's own precision against the float64 edges."""
    percentile = np.asarray(percentile)
    if percentile.dtype != np.float32:
        percentile = percentile.astype(np.float64)
    return np.clip(np.searchsorted(PCT_EDGES, percentile, side="right") - 1, 0, N_PCT - 1).astype(np.int16)


def supply_bins(g: np.ndarray) -> np.ndarray:
    """β's bin of each supply covariate (0..5). A missing g (NaN) or an
    infinite TIC (+inf) is bin 2, as the prototype's ``strength_bin``; a
    measured zero supply (g = −inf, which the prototype's floor at 1 never
    made) is the lowest bin, 0 (Codex's review of PR A, M7)."""
    g = np.asarray(g, np.float64)
    finite = np.isfinite(g)
    binned = np.searchsorted(G_EDGES, np.where(finite, g, 0.0))
    return np.where(finite, binned, np.where(g == -np.inf, 0, G_MISSING_BIN)).astype(np.int16)


def purity_supply_bins(g_purity: np.ndarray, certain: np.ndarray, g_scan: np.ndarray) -> np.ndarray:
    """Production's purity g bins (:data:`N_G_PURITY`): the purity's bin
    where it is ``certain``, else ``N_G`` + the scan supply's bin."""
    return np.where(np.asarray(certain, bool), supply_bins(g_purity), N_G + supply_bins(g_scan)).astype(np.int16)


def chance_rate(h: np.ndarray, window_ppm: float, exposed: np.ndarray | None = None) -> np.ndarray:
    """λ for each chance count: the rate a Poisson would give the shadow
    positions' hit share, scaled from their ±20 ppm to ±W. Without
    ``exposed``, the pilot's share (h + 0.5)/41 of its 40 positions; with
    it, (h + 0.5)/(exposed + 1) of the positions the scan acquired, ``h``
    then the hits among those (D26). Neither may exceed its positions.

    Both are counts of positions, so finite whole numbers, of one shape;
    the window finite and positive (Codex's second re-review of PR A, L:
    NaN counts gave NaN rates and h = 0.5 a rate of its own)."""
    h = np.asarray(h, np.float64)
    window_ppm = float(window_ppm)
    if not (math.isfinite(window_ppm) and window_ppm > 0):
        raise ValueError(f"the window must be finite and positive, not {window_ppm}")
    if not np.all(np.isfinite(h)) or np.any(h != np.round(h)):
        raise ValueError("a chance count is a whole number of positions")
    if exposed is None:
        n = np.full(h.shape, float(N_SHIFTS))
    else:
        n = np.asarray(exposed, np.float64)
        if n.shape != h.shape:
            raise ValueError(f"the chance counts ({h.shape}) and the exposures ({n.shape}) must have one shape")
        if not np.all(np.isfinite(n)) or np.any(n != np.round(n)):
            raise ValueError("an exposure is a whole number of positions")
        if np.any(n < 0) or np.any(n > N_SHIFTS):
            raise ValueError(f"a cell's exposure is 0..{N_SHIFTS} positions")
    if np.any(h < 0) or np.any(h > n):
        raise ValueError("a chance count exceeds the positions it is counted over")
    p = (h + 0.5) / (n + 1)
    return -np.log1p(-p) * float(window_ppm) / SHADOW_PPM


def q_prob(rate: np.ndarray | torch.Tensor, kappa: np.ndarray | torch.Tensor) -> torch.Tensor:
    rate, kappa = torch.as_tensor(rate, dtype=torch.float64), torch.as_tensor(kappa, dtype=torch.float64)
    return torch.clamp(1.0 - torch.exp(-kappa * rate), *Q_CLIP)


def pi_prob(a: np.ndarray | torch.Tensor, beta: np.ndarray | torch.Tensor) -> torch.Tensor:
    a, beta = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(beta, dtype=torch.float64)
    return torch.clamp(1.0 / (1.0 + torch.exp(-(a + beta))), *PI_CLIP)


@dataclass(frozen=True)
class LadderParameters:
    """One fragmentation mode's parameters (§3.1, §3.2): the class logits
    ``a`` (360) and supply shifts ``beta`` of π (6 for the scan g, 12 for the
    purity g), the chance factors
    ``kappa`` (360), the percentile densities ``f_real`` and ``f_null`` (10,
    densities on [0, 1]), the error's mean ``mu`` and widths ``sigma`` (11,
    ppm, by intensity bin), the matching window ``window_ppm`` (W), the
    supply covariate's definition (``g``: ``scan`` for log10(TIC·iit), the
    prototype's; ``purity`` for log10(purity·TIC·iit)) and the objective it
    was fitted under. ``lam`` (the EM's per-class mixing weights) is kept
    for the record and for μ_run's E-step; scoring does not read it."""

    a: np.ndarray
    beta: np.ndarray
    kappa: np.ndarray
    f_real: np.ndarray
    f_null: np.ndarray
    mu: float
    sigma: np.ndarray
    window_ppm: float = 20.0
    g: Literal["scan", "purity"] = "scan"
    objective: Configuration = "parity"
    lam: np.ndarray | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)

    def __reduce__(self):
        # Rebuilt through the constructor, so a copy in a worker is frozen
        # and checked as the original was (Codex's second re-review of PR
        # A, B: protocol 4 made the arrays writable; plan §3.7, D40).
        return (_rebuild_parameters, (self._fields(),))

    def _fields(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("a", "beta", "kappa", "f_real", "f_null", "mu", "sigma", "window_ppm",
                                              "g", "objective", "lam", "note")} | {"extra": thaw_json(self.extra)}  # fmt: skip

    @property
    def density(self) -> str:
        """The matched ion's error densities: ``pilot`` (the prototype's: an
        unnormalized Gaussian about μ against a uniform 1/2W) for parity;
        ``selected`` (a zero-centred Gaussian normalized on ±W against the
        same uniform, the selected-channel model of Codex's design review,
        H6) for production."""
        return "pilot" if self.objective == "parity" else "selected"

    def __post_init__(self) -> None:
        # The arrays are the parameters' own copies, which cannot be made
        # writable (D40): a caller's array changed after construction, or
        # this one changed in place, would change E under the key already
        # taken (Codex's re-review of PR A, #6). Zeros carry no sign (D41).
        for name in ("a", "beta", "kappa", "f_real", "f_null", "sigma"):
            object.__setattr__(self, name, frozen_array(getattr(self, name)))
        if self.lam is not None:
            object.__setattr__(self, "lam", frozen_array(self.lam))
        object.__setattr__(self, "extra", freeze_json(self.extra, "LadderParameters.extra"))
        if not isinstance(self.note, str):
            raise ValueError(f"LadderParameters.note must be a string, not {self.note!r}")
        # Canonical scalars: an int 0 and a float 0.0 are one parameter set
        # (and one key; Codex's review of PR A, M3); never a bool or a
        # string (D43).
        object.__setattr__(self, "window_ppm", check_number("window_ppm", self.window_ppm, positive=True))
        object.__setattr__(self, "mu", check_number("mu", self.mu))  # -0.0 is 0 (K)
        self.check()

    def check(self) -> None:
        """The parameters' invariants (shapes, domains, the objective's
        rules), checked when they are made and again by a scorer before it
        scores a batch (D40)."""
        n_g = N_G_PURITY if self.g == "purity" else N_G
        for name, size in (("a", N_CLASSES), ("beta", n_g), ("kappa", N_CLASSES), ("f_real", N_PCT),
                           ("f_null", N_PCT), ("sigma", N_INT)):  # fmt: skip
            check_frozen(f"LadderParameters.{name}", getattr(self, name), (size,))
        if self.lam is not None:
            check_frozen("LadderParameters.lam", self.lam, (N_CLASSES,))
        check_edges()
        if self.g not in ("scan", "purity"):
            raise ValueError(f"g must be 'scan' or 'purity', got {self.g!r}")
        if self.objective not in ("parity", "production"):
            raise ValueError(f"objective must be 'parity' or 'production', got {self.objective!r}")
        if self.objective == "parity" and self.g == "purity":
            raise ValueError("the parity objective is the prototype's, whose g is the scan's supply: a purity g is "
                             "production's")  # fmt: skip
        if not (math.isfinite(self.window_ppm) and self.window_ppm > 0):
            raise ValueError("window_ppm must be finite and positive")
        if not math.isfinite(self.mu):
            raise ValueError("mu must be finite")
        if self.objective == "production" and self.mu != 0.0:
            raise ValueError("production fixes the residual error's mean at 0 (the run's offset carries it)")
        for name in ("a", "beta", "kappa", "f_real", "f_null", "sigma"):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"LadderParameters.{name} has non-finite values")
        # Probabilities that are probabilities (Codex's review of PR A, H8).
        if not np.all(self.sigma > 0):
            raise ValueError("LadderParameters.sigma must be positive (a width)")
        if not np.all(self.kappa > 0):
            raise ValueError("LadderParameters.kappa must be positive (a chance factor)")
        for name in ("f_real", "f_null"):
            f = getattr(self, name)
            if np.any(f < 0) or abs(float(f.mean()) - 1.0) > 1e-6:
                raise ValueError(f"LadderParameters.{name} must be a density on [0, 1]: non-negative, its "
                                 f"{N_PCT} bins of width {1 / N_PCT} integrating to 1")  # fmt: skip
        if not np.all(self.f_null > 0):
            raise ValueError("LadderParameters.f_null must be positive in every bin: a chance point can sit anywhere")
        if self.lam is not None:
            if self.lam.shape != (N_CLASSES,) or not np.all(np.isfinite(self.lam)) or np.any(self.lam < 0) or \
                    np.any(self.lam > 1):  # fmt: skip
                raise ValueError(f"LadderParameters.lam must be {N_CLASSES} mixing weights in [0, 1]")

    def as_dict(self) -> dict[str, Any]:
        out = {k: (getattr(self, k).tolist() if isinstance(getattr(self, k), np.ndarray) else getattr(self, k))
               for k in ("a", "beta", "kappa", "f_real", "f_null", "mu", "sigma", "window_ppm", "g", "objective",
                         "lam", "note")}  # fmt: skip
        out["extra"] = thaw_json(self.extra)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LadderParameters:
        return cls(**{k: d[k] for k in ("a", "beta", "kappa", "f_real", "f_null", "mu", "sigma")},
                   window_ppm=d.get("window_ppm", 20.0), g=d.get("g", "scan"),
                   objective=d.get("objective", "parity"), lam=d.get("lam"), note=d.get("note", ""),
                   extra=d.get("extra", {}))  # fmt: skip


def _rebuild_parameters(fields: dict[str, Any]) -> LadderParameters:
    return LadderParameters(**fields)


def ion_llr(
    params: LadderParameters,
    *,
    cls: np.ndarray,
    g_bin: np.ndarray,
    matched: np.ndarray,
    error: np.ndarray,
    intensity: np.ndarray,
    percentile: np.ndarray,
    chance_count: np.ndarray,
    mu: float | np.ndarray | None = None,
    exposed: np.ndarray | None = None,
) -> np.ndarray:
    """Each in-range ion's log-likelihood ratio under the model (nats; a
    ranking statistic's terms, not calibrated evidence: module docstring),
    elementwise: matched
    (``matched``, its residual ``error`` in ppm, the selected point's
    ``intensity`` and ``percentile``, the cell's chance count) or not.
    ``mu`` is the error's mean (the parameters' by default). Under the
    ``pilot`` density, the prototype's ``llr``, its chance count h out of 40
    positions; under ``selected``, the Gaussian is normalized on ±W, and
    ``chance_count`` is the hits among the ``exposed`` positions the scan
    acquired (D26), which production needs for every matched ion.
    Intensity and percentile are binned in their own precision
    (:func:`intensity_bins`)."""
    W = float(params.window_ppm)
    # Refused before anything is scored, matched or not (Codex's re-review
    # of PR A, #18: an all-miss call returned before the check).
    if params.density == "selected" and mu is not None and np.any(np.asarray(mu, np.float64) != 0.0):
        # Production's density is normalized about 0 on ±W: a mean elsewhere
        # would score a density that does not integrate to 1 (Codex's
        # review of PR A, H8). The run's offset is taken out of the error.
        raise ValueError("production's error density is centred at 0: correct the error by the run's offset "
                         "instead of passing mu")  # fmt: skip
    if params.density == "pilot" and exposed is not None:
        raise ValueError("the pilot's chance count is out of its 40 positions: parity takes no exposure")
    matched, cls, g_bin = _check_ions(params, cls=cls, g_bin=g_bin, matched=matched, error=error,
                                      intensity=intensity, percentile=percentile, chance_count=chance_count,
                                      exposed=exposed)  # fmt: skip
    pi = pi_prob(params.a[cls], params.beta[g_bin])
    out = torch.log1p(-pi)
    if not matched.any():
        out = out.numpy()
        if not np.all(np.isfinite(out)):
            raise ValueError("an ion's LLR is not finite: the parameters are out of their domain")
        return out
    at = np.flatnonzero(matched)
    c = cls[at]
    h = np.asarray(chance_count)[at]
    if np.any(h < 0):
        raise ValueError("a matched ion has no chance count: the sweep must give matched cells shadows")
    if params.density == "selected":
        if exposed is None:
            raise ValueError("production's chance rate is over the positions the scan acquired: give exposed")
        n_exposed = np.asarray(exposed)[at]
        if np.any(n_exposed < 0):
            raise ValueError("a matched ion has no shadow exposure: the sweep must give matched cells shadows")
        rate = chance_rate(h, W, n_exposed)
    else:
        rate = chance_rate(h, W)
    q = q_prob(rate, params.kappa[c])
    ib = intensity_bins(np.asarray(intensity)[at])
    pb = percentile_bins(np.asarray(percentile)[at])
    sig = torch.as_tensor(params.sigma[ib], dtype=torch.float64)
    f_r = torch.as_tensor(params.f_real[pb], dtype=torch.float64)
    f_n = torch.as_tensor(params.f_null[pb], dtype=torch.float64)
    m = params.mu if mu is None else mu
    m = torch.as_tensor(np.broadcast_to(np.asarray(m, np.float64), matched.shape)[at], dtype=torch.float64)
    e = torch.as_tensor(np.asarray(error, np.float64)[at], dtype=torch.float64)
    norm = torch.exp(-0.5 * ((e - m) / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)
    if params.density == "selected":
        # Normalized on ±W: the selected real point's error is the
        # Gaussian's conditioned on |e| ≤ W.
        norm = _selected_density(e - m, sig, W, norm)
    null = q / (2 * W) * f_n
    alt = pi[at] * norm * f_r + (1 - pi[at]) * null
    out[at] = torch.log(alt) - torch.log(null)
    out = out.numpy()
    if not np.all(np.isfinite(out)):
        raise ValueError("an ion's LLR is not finite: the parameters or the ion's values are out of their domain")
    return out


#: Below this x = W/(√2σ), production's truncated Gaussian is taken in its
#: stable form (:func:`_selected_density`); above it, as before, bit for bit.
_SMALL_X = 1e-4


def _selected_density(e: torch.Tensor, sig: torch.Tensor, W: float, plain: torch.Tensor) -> torch.Tensor:
    """N(e; 0, σ) conditioned on |e| ≤ W, given ``plain`` = N(e; 0, σ).

    The direct form, N / erf(x) with x = W/(√2σ), is kept wherever x is not
    small, so every ordinary width scores as before, bit for bit. Where σ is
    so broad that x is small, √(2π)σ overflows (σ = 1e308) or N underflows
    before the division, and a match scored as a miss (Codex's third review
    of PR A, L3); there the density is exp(−z²/2)/(√π·W·r(x)), r(x) = erf(x)/x
    by its series 2/√π·(1 − x²/3 + x⁴/10), which tends to 1/(2W), the
    uniform it becomes."""
    x = W / (math.sqrt(2.0) * sig)
    direct = plain / torch.erf(x)
    small = x < _SMALL_X
    if not bool(small.any()):
        return direct
    r = (2.0 / math.sqrt(math.pi)) * (1.0 - x * x / 3.0 + x**4 / 10.0)
    z = e / sig
    stable = torch.exp(-0.5 * z * z) / (math.sqrt(math.pi) * W * r)
    return torch.where(small, stable, direct)


def _check_ions(params: LadderParameters, *, cls, g_bin, matched, error, intensity, percentile, chance_count,
                exposed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """The per-ion inputs of :func:`ion_llr`, refused unless well formed
    (Codex's third review of PR A, L1: a NaN intensity or percentile took the
    last bin, a class of −1 the last class, and a mask longer than its ions
    scored one): every input one-dimensional and of one length; ``matched``
    booleans; ``cls`` whole numbers in 0..359 and ``g_bin`` in the
    parameters' supply bins; and a matched ion's error, intensity and
    percentile finite, its percentile in [0, 1]. An unmatched ion's error,
    intensity and percentile are not read and may be missing. Returns
    (matched, cls, g_bin) as bool, int64 and int64."""
    arrays = {"cls": cls, "g_bin": g_bin, "matched": matched, "error": error, "intensity": intensity,
              "percentile": percentile, "chance_count": chance_count}  # fmt: skip
    if exposed is not None:
        arrays["exposed"] = exposed
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    n = arrays["cls"].size
    for k, v in arrays.items():
        if v.ndim != 1 or v.size != n:
            raise ValueError(f"ion_llr's inputs are one value per ion, one-dimensional and of one length: {k} has "
                             f"shape {v.shape}, cls {arrays['cls'].shape}")  # fmt: skip
    m = arrays["matched"]
    if m.dtype != np.bool_:
        raise ValueError(f"matched must be booleans, not {m.dtype}")
    out = []
    for k, top in (("cls", N_CLASSES), ("g_bin", params.beta.size)):
        v = arrays[k]
        if v.dtype.kind not in "iu":
            raise ValueError(f"{k} must be whole numbers, not {v.dtype}")
        if v.size and (int(v.min()) < 0 or int(v.max()) >= top):
            raise ValueError(f"{k} must be in 0..{top - 1}; got {int(v.min())}..{int(v.max())}")
        out.append(v.astype(np.int64))
    if m.any():
        for k in ("error", "intensity", "percentile"):
            v = arrays[k]
            if v.dtype.kind not in "iuf":
                raise ValueError(f"{k} must be numbers, not {v.dtype}")
            if not np.all(np.isfinite(v[m])):
                raise ValueError(f"a matched ion's {k} is not finite")
        pct = arrays["percentile"][m]
        if np.any((pct < 0) | (pct > 1)):
            raise ValueError("a matched ion's percentile is outside [0, 1]")
    return m, out[0], out[1]


def ladder_s(n_tight: np.ndarray, n_channels: np.ndarray, p0: float) -> np.ndarray:
    """The ladder score s = −log10 P(X ≥ n_tight | n_channels, p0), clipped
    at 1e-300 (the prototype's ``ms2_targeted``)."""
    from scipy.stats import binom

    n_tight = np.asarray(n_tight, np.int64)
    n_channels = np.asarray(n_channels, np.int64)
    return -np.log10(np.clip(binom.sf(n_tight - 1, n_channels, float(p0)), 1e-300, 1.0))
