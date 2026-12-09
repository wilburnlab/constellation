"""Annotators by name, imported lazily.

``annotator("homology", threads=8)`` builds one; ``available()`` lists
what is registered. Nothing here imports a tool, torch or a model until an
annotator is built, so ``import constellation.annotation`` stays light.

The engine's own sequence-keyed annotators are listed in ``ANNOTATORS``.
A module outside the engine (``sequencing.transcriptome.annotate``'s
cluster-keyed ones, a notebook's) adds its own with :func:`register`; the
engine never imports it, which keeps the import boundary one-way.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from constellation.annotation.base import Annotator

__all__ = ["ANNOTATORS", "annotator", "available", "register"]

#: name → (module, class): the engine's own, sequence-keyed annotators.
ANNOTATORS: dict[str, tuple[str, str]] = {
    "homology": ("constellation.annotation.homology", "Homology"),
    "disorder": ("constellation.annotation.disorder", "Disorder"),
}

_REGISTERED: dict[str, type] = {}


def register(name: str, cls: type) -> None:
    """Make ``cls`` (an :class:`~constellation.annotation.base.Annotator`)
    buildable as ``name``. A name is registered once."""
    if name in ANNOTATORS or name in _REGISTERED:
        raise ValueError(f"an annotator named {name!r} is already registered")
    _REGISTERED[name] = cls


def available() -> tuple[str, ...]:
    return tuple(sorted({*ANNOTATORS, *_REGISTERED}))


def annotator(name: str, **options: Any) -> Annotator:
    """The annotator ``name``, built with ``options`` (runtime settings such
    as ``threads``, and what its identity depends on, such as a database)."""
    if name in _REGISTERED:
        cls = _REGISTERED[name]
    elif name in ANNOTATORS:
        module, attr = ANNOTATORS[name]
        cls = getattr(import_module(module), attr)
    else:
        raise ValueError(
            f"unknown annotator {name!r} (known: {', '.join(available()) or 'none'})"
        )
    built = cls(**options)
    if not isinstance(built, Annotator):
        raise TypeError(f"{name}: {cls.__name__} does not meet the Annotator contract")
    if built.name != name:
        raise ValueError(
            f"{cls.__name__} calls itself {built.name!r}, registered as {name!r}"
        )
    return built
