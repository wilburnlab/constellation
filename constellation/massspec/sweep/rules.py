"""How a cell's tolerance window becomes a match.

A cell is one of a query's channels in one scan; its window is the
channel's m/z ± the level's tolerance, and the rule says which of the
scan's points in that window the cell is matched to:

- :class:`Nearest`: the scan's nearest point, if within tolerance (the
  scan-major extractor's rule, with its tie to the lower m/z).
- :class:`AllWithin`: every point within tolerance, one match each.
- :class:`SumWithin`: every point within tolerance as one match, its
  intensity their sum and its m/z their intensity-weighted mean
  (EncyclopeDIA's extraction rule).
- :class:`AnyWithin`: whether the window holds any point, as one match:
  its point, m/z and intensity those of the most intense point (the
  lower m/z on a tie), its ``n_points`` how many the window holds. The
  rule of a shadow channel (ladder-evidence §1.5), where what is asked is
  whether a position is occupied, not by what.

A rule is a reduction over the points a window holds, peaks in a peak
list or profile points in a profile bundle, so a rule made for profile
points can be added later without changing how scans are swept.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MatchRule", "Nearest", "AllWithin", "SumWithin", "AnyWithin", "WINDOW_RULES", "rule_named"]


@dataclass(frozen=True)
class Nearest:
    name: str = "nearest"


@dataclass(frozen=True)
class AllWithin:
    name: str = "all"


@dataclass(frozen=True)
class SumWithin:
    name: str = "sum"


@dataclass(frozen=True)
class AnyWithin:
    name: str = "any"


MatchRule = Nearest | AllWithin | SumWithin | AnyWithin

_RULES = {r.name: r for r in (Nearest(), AllWithin(), SumWithin(), AnyWithin())}

#: The rules that make one match of a whole window: its claims are every
#: point in the window, and a point shared by two of its channels is shared
#: once per cell.
WINDOW_RULES = frozenset({"sum", "any"})


def rule_named(name: str) -> MatchRule:
    """The rule called ``name`` (``nearest``, ``all``, ``sum`` or ``any``)."""
    try:
        return _RULES[name]
    except KeyError:
        raise ValueError(f"unknown match rule {name!r}; use one of {', '.join(_RULES)}") from None
