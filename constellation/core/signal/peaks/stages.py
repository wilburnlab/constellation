"""The stages a peak picker is built from, and the registries that name them.

A peak picker is a pipeline of interchangeable stages (Pipeline in
``docs/plans/peak-detection.md``):

    smooth → baseline → noise → detect → boundaries → refine

and every stage of a kind takes and gives the same things, so any detector
can follow any smoother. A stage is a frozen dataclass: its fields are its
parameters, and ``kind`` / ``name`` / ``version`` (class attributes) say
what it is. ``identity()`` is plain data that names the stage and its
parameters exactly, for a provenance key (``PeakPicker.key``) and to
rebuild it (``make_stage``). A stage's version is raised whenever what it
computes changes.

Every stage's parameters are checked when it is made, from its fields'
annotations and the ranges its ``bounds`` names, and held as plain Python
values: a numpy scalar can be logged, ``True`` is not a window of 1, and
equal parameters make equal keys. A stage class needs no check of its own
for that.

Each kind has a registry, ``name → class``; :func:`register` adds one, so a
new method (a CWT ridge detector, a change-point segmenter, a learned
picker) is a class with the kind's call signature and nothing else.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from constellation.core.signal import baseline as _baseline
from constellation.core.signal import noise as _noise
from constellation.core.signal import smooth as _smooth
from constellation.core.validate import finite, integral

__all__ = [
    "Stage",
    "REGISTRIES",
    "SMOOTHERS",
    "BASELINES",
    "NOISE",
    "DETECTORS",
    "BOUNDARIES",
    "REFINERS",
    "register",
    "make_stage",
    "stage_from_identity",
    "MovingAverage",
    "GaussianSmooth",
    "SavitzkyGolay",
    "RollingQuantile",
    "Opening",
    "Snip",
    "ArPLS",
    "WhittakerBaseline",
    "PolynomialBaseline",
    "DiffMad",
    "ResidualMad",
    "RollingMad",
]


class Stage:
    """What every stage has (module docstring)."""

    kind: ClassVar[str] = ""
    name: ClassVar[str] = ""
    version: ClassVar[int] = 1
    #: Per field, the range ``_checked`` holds it to: ``lo`` / ``hi`` /
    #: ``above``, ``odd`` for a window, ``choices`` for a name.
    bounds: ClassVar[dict[str, dict[str, Any]]] = {}

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            value = _checked(f.name, f.type, getattr(self, f.name), self.bounds.get(f.name, {}))
            object.__setattr__(self, f.name, value)

    def parameters(self) -> dict[str, Any]:
        out = {}
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, f.name)
            out[f.name] = list(value) if isinstance(value, tuple) else value
        return out

    def identity(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "version": self.version, "parameters": self.parameters()}


def _checked(name: str, annotation: Any, value: Any, bounds: dict[str, Any]) -> Any:
    """``value`` as the plain Python value its field's ``annotation`` names
    (``int``, ``float``, ``bool``, ``str``, a ``tuple`` of floats, a
    ``(min, max)`` pair beside a number, ``None`` where allowed), within
    ``bounds``. A field annotated otherwise is left to its stage."""
    text = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", str(annotation))
    kinds = {part.split("[")[0].strip() for part in text.split("|")}
    if not kinds <= {"int", "float", "bool", "str", "tuple", "None"}:
        return value
    if value is None:
        if "None" not in kinds:
            raise TypeError(f"{name} is not optional")
        return None
    limits = {k: v for k, v in bounds.items() if k in ("lo", "hi", "above")}
    if kinds <= {"tuple", "None"} and not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} is a tuple of numbers, not {value!r}")
    if "tuple" in kinds and isinstance(value, (tuple, list)):
        number = integral if "int" in kinds else finite
        if "None" in kinds:  # a (min, max) pair, either end open
            if len(value) != 2:
                raise ValueError(f"{name} is a minimum or a (min, max) pair, not {value!r}")
            return tuple(None if v is None else number(name, v, **limits) for v in value)
        if not value:
            raise ValueError(f"{name} is empty")
        return tuple(finite(name, v, **limits) for v in value)
    if "bool" in kinds:
        if type(value).__name__ not in ("bool", "bool_"):
            raise TypeError(f"{name} is True or False, not {value!r}")
        return bool(value)
    if "str" in kinds:
        choices = bounds.get("choices")
        if not isinstance(value, str) or (choices and value not in choices):
            raise ValueError(f"{name} must be one of {choices}, not {value!r}" if choices else f"{name} is a name, not {value!r}")
        return str(value)
    if "int" in kinds:
        out = integral(name, value, **limits)
        if bounds.get("odd") and out % 2 == 0:
            raise ValueError(f"{name} must be odd, not {out}")
        return out
    return finite(name, value, **limits)


_WINDOW = {"lo": 1, "odd": True}
_ANCHORS = {"window": {"lo": 3, "odd": True}, "k": {"above": 0}, "min_width": {"lo": 1}}

SMOOTHERS: dict[str, type] = {}
BASELINES: dict[str, type] = {}
NOISE: dict[str, type] = {}
DETECTORS: dict[str, type] = {}
BOUNDARIES: dict[str, type] = {}
REFINERS: dict[str, type] = {}
REGISTRIES: dict[str, dict[str, type]] = {
    "smooth": SMOOTHERS,
    "baseline": BASELINES,
    "noise": NOISE,
    "detect": DETECTORS,
    "boundaries": BOUNDARIES,
    "refine": REFINERS,
}


def register(cls: type) -> type:
    """Add a stage class to its kind's registry (a class decorator)."""
    registry = REGISTRIES.get(cls.kind)
    if registry is None:
        raise ValueError(f"{cls.__name__} has kind {cls.kind!r}; kinds are {sorted(REGISTRIES)}")
    if cls.name in registry and registry[cls.name] is not cls:
        raise ValueError(f"a {cls.kind} stage named {cls.name!r} is already registered")
    registry[cls.name] = cls
    return cls


def make_stage(kind: str, name: str, **parameters: Any) -> Stage:
    """The stage of ``kind`` named ``name``, with ``parameters``."""
    registry = REGISTRIES.get(kind)
    if registry is None:
        raise KeyError(f"unknown stage kind {kind!r}; kinds are {sorted(REGISTRIES)}")
    cls = registry.get(name)
    if cls is None:
        raise KeyError(f"unknown {kind} stage {name!r}; available: {sorted(registry)}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    args = {k: tuple(v) if isinstance(v, list) and k in fields else v for k, v in parameters.items()}
    return cls(**args)


def stage_from_identity(identity: dict[str, Any]) -> Stage:
    """The stage an ``identity()`` names, refusing another version, or none."""
    stage = make_stage(identity["kind"], identity["name"], **identity.get("parameters", {}))
    if stage.version != identity.get("version"):
        raise ValueError(
            f"{identity['kind']} stage {identity['name']!r} is version {stage.version}, "
            f"not the {identity.get('version')} named"
        )
    return stage


# ── preprocessing: smoothing ──────────────────────────────────────────
#
# A smoother: (y [B, N], valid [B, N]) -> y [B, N].


@register
@dataclass(frozen=True)
class MovingAverage(Stage):
    """The mean of each sample's window of valid samples."""

    window: int = 5
    bounds: ClassVar = {"window": _WINDOW}
    kind: ClassVar[str] = "smooth"
    name: ClassVar[str] = "moving_average"

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _smooth.moving_average(y, self.window, valid=valid)


@register
@dataclass(frozen=True)
class GaussianSmooth(Stage):
    """A Gaussian-weighted average, ``sigma`` in samples."""

    sigma: float = 1.0
    truncate: float = 4.0
    bounds: ClassVar = {"sigma": {"above": 0}, "truncate": {"above": 0}}
    kind: ClassVar[str] = "smooth"
    name: ClassVar[str] = "gaussian"

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _smooth.gaussian(y, self.sigma, valid=valid, truncate=self.truncate)


@register
@dataclass(frozen=True)
class SavitzkyGolay(Stage):
    """The local least-squares polynomial through each window's valid samples."""

    window: int = 5
    degree: int = 2
    bounds: ClassVar = {"window": _WINDOW, "degree": {"lo": 0}}
    kind: ClassVar[str] = "smooth"
    name: ClassVar[str] = "savitzky_golay"
    version: ClassVar[int] = 2  # 2026-12-31: cut windows too near singular are solved again

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _smooth.savitzky_golay(y, self.window, self.degree, valid=valid)


# ── preprocessing: baselines ──────────────────────────────────────────
#
# A baseline: (y [B, N], valid [B, N]) -> baseline [B, N].


@register
@dataclass(frozen=True)
class RollingQuantile(Stage):
    """The q-quantile of each sample's window (the moving median at 0.5)."""

    window: int = 51
    q: float = 0.5
    bounds: ClassVar = {"window": _WINDOW, "q": {"lo": 0, "hi": 1}}
    kind: ClassVar[str] = "baseline"
    name: ClassVar[str] = "rolling_quantile"

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _baseline.rolling_quantile(y, self.window, self.q, valid=valid)


@register
@dataclass(frozen=True)
class Opening(Stage):
    """Morphological opening with a flat element of ``window`` samples."""

    window: int = 51
    bounds: ClassVar = {"window": _WINDOW}
    kind: ClassVar[str] = "baseline"
    name: ClassVar[str] = "opening"

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _baseline.opening(y, self.window, valid=valid)


@register
@dataclass(frozen=True)
class Snip(Stage):
    """SNIP clipping, ``iterations`` half-widths. Version 2 (2026-12-31)
    raises a row with negative values above 0 before the transform."""

    iterations: int = 20
    transform: bool = True
    bounds: ClassVar = {"iterations": {"lo": 1}}
    kind: ClassVar[str] = "baseline"
    name: ClassVar[str] = "snip"
    version: ClassVar[int] = 2

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _baseline.snip(y, self.iterations, valid=valid, transform=self.transform)


def _anchors(stage: Any, y: torch.Tensor, valid: torch.Tensor, lam: float | None) -> torch.Tensor:
    """The samples ``baseline_anchors`` finds in ``y`` and, with a ``lam``,
    those it finds once the smooth curve of that stiffness through every
    sample is off, which a steep baseline hides from it."""
    args = {"valid": valid, "window": stage.window, "k": stage.k, "min_width": stage.min_width}
    anchors = _baseline.baseline_anchors(y, **args)
    if lam is None:
        return anchors
    return anchors | _baseline.baseline_anchors(y - _baseline.whittaker(y, lam, valid=valid), **args)


@register
@dataclass(frozen=True)
class ArPLS(Stage):
    """Asymmetrically reweighted penalized least squares (Baek et al. 2015),
    stiffness ``lam`` by sample (``baseline.stiffness_for_period`` for one
    set from the axis); for positive peaks only. It starts from the samples
    ``baseline_anchors`` finds (``window``, ``k``, ``min_width``), or with
    ``start="ones"`` from every sample alike, as published, which fails on a
    crowded trace. Version 2 (2026-12-31): the start."""

    lam: float = 1e5
    tol: float = 1e-3
    max_iter: int = 50
    start: str = "anchors"
    window: int = 33
    k: float = 2.0
    min_width: int = 10
    bounds: ClassVar = {"lam": {"lo": 1e-12}, "tol": {"lo": 0}, "max_iter": {"lo": 2},
                        "start": {"choices": ("anchors", "ones")}, **_ANCHORS}  # fmt: skip
    kind: ClassVar[str] = "baseline"
    name: ClassVar[str] = "arpls"
    version: ClassVar[int] = 2

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        start = _anchors(self, y, valid, self.lam) if self.start == "anchors" else None
        return _baseline.arpls(y, self.lam, valid=valid, tol=self.tol, max_iter=self.max_iter, start=start)


@register
@dataclass(frozen=True)
class WhittakerBaseline(Stage):
    """The Whittaker smoother through the samples ``baseline_anchors`` finds
    (``window``, ``k``, ``min_width``), stiffness ``lam``; by default stiff
    enough for each row's widest gap between them
    (``baseline.stiffness_for_gaps``). Version 2 (2026-12-31): the anchors'
    noise and the gaps at a row's ends."""

    lam: float | None = None
    window: int = 33
    k: float = 2.0
    min_width: int = 10
    bounds: ClassVar = {"lam": {"lo": 1e-12}, **_ANCHORS}
    kind: ClassVar[str] = "baseline"
    name: ClassVar[str] = "whittaker"
    version: ClassVar[int] = 2

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        anchors = _anchors(self, y, valid, self.lam)
        lam = _baseline.stiffness_for_gaps(anchors) if self.lam is None else self.lam
        return _baseline.whittaker(y, lam, valid=valid, weights=anchors)


@register
@dataclass(frozen=True)
class PolynomialBaseline(Stage):
    """A least-squares polynomial of ``degree`` through the samples
    ``baseline_anchors`` finds (``window``, ``k``, ``min_width``). Version 2
    (2026-12-31): the anchors' noise."""

    degree: int = 4
    window: int = 33
    k: float = 2.0
    min_width: int = 10
    bounds: ClassVar = {"degree": {"lo": 0}, **_ANCHORS}
    kind: ClassVar[str] = "baseline"
    name: ClassVar[str] = "polynomial"
    version: ClassVar[int] = 2

    def __call__(self, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        anchors = _anchors(self, y, valid, None)
        return _baseline.polynomial(y, self.degree, valid=valid, weights=anchors)


# ── preprocessing: noise ──────────────────────────────────────────────
#
# A noise estimator: (y [B, N], valid [B, N], baseline [B, N] | None)
#   -> sigma [B] (per row) or [B, N] (per sample).


@register
@dataclass(frozen=True)
class DiffMad(Stage):
    """Each row's sigma from the MAD of its first differences."""

    floor: float = 0.0
    bounds: ClassVar = {"floor": {"lo": 0}}
    kind: ClassVar[str] = "noise"
    name: ClassVar[str] = "diff_mad"

    def __call__(self, y, valid, baseline=None):
        return _noise.diff_mad(y, valid=valid, floor=self.floor)


@register
@dataclass(frozen=True)
class ResidualMad(Stage):
    """Each row's sigma from the MAD of its residual to the baseline (to
    zero without one)."""

    floor: float = 0.0
    bounds: ClassVar = {"floor": {"lo": 0}}
    kind: ClassVar[str] = "noise"
    name: ClassVar[str] = "residual_mad"

    def __call__(self, y, valid, baseline=None):
        b = torch.zeros_like(y) if baseline is None else baseline
        return _noise.residual_mad(y, b, valid=valid, floor=self.floor)


@register
@dataclass(frozen=True)
class RollingMad(Stage):
    """A sigma at each sample, from the residual's MAD over a window."""

    window: int = 51
    floor: float = 0.0
    bounds: ClassVar = {"window": _WINDOW, "floor": {"lo": 0}}
    kind: ClassVar[str] = "noise"
    name: ClassVar[str] = "rolling_mad"

    def __call__(self, y, valid, baseline=None):
        return _noise.rolling_mad(y, self.window, baseline=baseline, valid=valid, floor=self.floor)
