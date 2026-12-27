"""Warning categories shared by the package.

:class:`ExperimentalWarning` marks a feature that runs but that no test data
has evaluated: its results may be wrong in ways nobody has measured. The PI
asked (2026-12-26) that anything SILAC- or label-related carry one, since the
lab has no labelled test data yet."""

from __future__ import annotations

__all__ = ["ExperimentalWarning"]


class ExperimentalWarning(UserWarning):
    """A feature that runs but has not been evaluated on test data."""
