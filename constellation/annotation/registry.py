"""Annotators by name, imported lazily.

``annotator("homology", threads=8)`` builds one; ``available()`` lists
what is registered. Nothing here imports a tool, torch or a model until an
annotator is built, so ``import constellation.annotation`` stays light.

The engine's own sequence-keyed annotators are listed in ``ANNOTATORS``.
A module outside the engine (``sequencing.transcriptome.annotate``'s
cluster-keyed ones, a notebook's) adds its own with :func:`register`; the
engine never imports it, which keeps the import boundary one-way.

A store is read by what its ``identity.json`` says, not by constructing
its annotator: :func:`declared_feature_sets` and :func:`declared_licences`
ask the class named there, for an adapter version it knows.
"""

from __future__ import annotations

from importlib import import_module
from collections.abc import Mapping
from typing import Any

from constellation.annotation.base import Annotator, FeatureSet

__all__ = [
    "ANNOTATORS",
    "UnknownIdentity",
    "annotator",
    "annotator_class",
    "available",
    "declared_feature_sets",
    "declared_licences",
    "provided_feature_sets",
    "register",
    "summary_reader",
]

#: name → (module, class): the engine's own, sequence-keyed annotators.
ANNOTATORS: dict[str, tuple[str, str]] = {
    #: ``homology`` reads stores made before the split by target (and is
    #: ``transcriptome annotate``'s shorthand for the targets); each target
    #: is an annotator of its own.
    "homology": ("constellation.annotation.homology", "Homology"),
    "homology.swissprot": ("constellation.annotation.homology", "Homology"),
    "homology.proteome": ("constellation.annotation.homology", "Homology"),
    "disorder": ("constellation.annotation.disorder", "Disorder"),
    "pfam": ("constellation.annotation.pfam", "Pfam"),
    "eggnog": ("constellation.annotation.eggnog", "Eggnog"),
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


class UnknownIdentity(ValueError):
    """A store's identity this code cannot read: an annotator it does not
    know, or an adapter version its class does not."""


def annotator_class(name: str) -> type:
    """The class registered as ``name`` (its module imported, nothing built)."""
    if name in _REGISTERED:
        return _REGISTERED[name]
    if name in ANNOTATORS:
        module, attr = ANNOTATORS[name]
        return getattr(import_module(module), attr)
    raise ValueError(
        f"unknown annotator {name!r} (known: {', '.join(available()) or 'none'})"
    )


def _reader(identity: Mapping[str, Any]) -> type:
    name = identity.get("name")
    try:
        cls = annotator_class(str(name))
    except ValueError as exc:
        raise UnknownIdentity(str(exc)) from None
    if not hasattr(cls, "declared_feature_sets"):
        raise UnknownIdentity(f"{name}: its class declares no feature sets")
    versions = getattr(
        cls, "ADAPTER_VERSIONS", (getattr(cls, "ADAPTER_VERSION", None),)
    )
    if identity.get("adapter_version") not in versions:
        raise UnknownIdentity(
            f"{name}: adapter version {identity.get('adapter_version')!r} is not "
            f"one this code reads ({', '.join(map(str, versions))})"
        )
    return cls


def declared_feature_sets(identity: Mapping[str, Any]) -> tuple[FeatureSet, ...]:
    """The feature sets a store of ``identity`` holds, as its annotator's
    class declares them; :class:`UnknownIdentity` if this code cannot say."""
    try:
        return tuple(_reader(identity).declared_feature_sets(identity))
    except UnknownIdentity:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise UnknownIdentity(
            f"{identity.get('name')}: an identity its class cannot read ({exc!r})"
        ) from None


def declared_licences(identity: Mapping[str, Any]) -> dict[str, str]:
    """Each feature set's licence, as the class declares it (``see source``
    where it does not)."""
    cls = _reader(identity)
    sets = declared_feature_sets(identity)
    given = cls.declared_licences(identity) if hasattr(cls, "declared_licences") else {}
    return {fs.name: str(given.get(fs.name, "see source")) for fs in sets}


def summary_reader(identity: Mapping[str, Any]) -> type | None:
    """The class that summarizes a store of ``identity`` for the feature
    table (``annotation.summary``), or None where the shapes' defaults do.

    An annotator no one registered (a library caller's own, handed to
    ``build_feature_table`` with its store) has no summary hook: the defaults.
    :class:`UnknownIdentity` if a registered class cannot read the identity:
    falling back to the defaults would publish other columns under the same
    identity and hide an adapter-version mismatch (review of PR3a,
    2026-12-12)."""
    from constellation.annotation.summary import has_summary

    if str(identity.get("name")) not in available():
        return None
    cls = _reader(identity)
    return cls if has_summary(cls) else None


def provided_feature_sets(name: str) -> tuple[str, ...]:
    """The feature sets a run of the annotator registered as ``name``
    provides, known before it is built (``provided_feature_sets(name)`` on
    its class; else the sets its class declares for an identity named so)."""
    cls = annotator_class(name)
    if hasattr(cls, "provided_feature_sets"):
        return tuple(cls.provided_feature_sets(name))
    raise ValueError(f"{name}: its class does not say which feature sets it provides")


def annotator(name: str, **options: Any) -> Annotator:
    """The annotator ``name``, built with ``options`` (runtime settings such
    as ``threads``, and what its identity depends on, such as a database)."""
    cls = annotator_class(name)
    built = cls(**options)
    if not isinstance(built, Annotator):
        raise TypeError(f"{name}: {cls.__name__} does not meet the Annotator contract")
    if built.name != name:
        raise ValueError(
            f"{cls.__name__} calls itself {built.name!r}, registered as {name!r}"
        )
    return built
