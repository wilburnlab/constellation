"""Thermo scan-filter-string parser.

The Thermo filter string is a space-separated token stream whose
content varies with acquisition mode; this module decodes the common
tokens into a plain dict. Each regex is applied opportunistically —
missing tokens are simply left absent from the result. Stateless,
pure Python, no .NET / DLL dependency.

Recognised tokens:

- ``analyzer``   ITMS / TQMS / SQMS / TOFMS / FTMS / SECTOR
- ``polarity``   ``+`` / ``-``
- ``point_type`` ``C`` (centroid) or ``P`` (profile)
- ``ionization`` EI / CI / FAB / APCI / ESI / NSI / TSP / FD / MALDI / GD
- ``ms_level``   int (``ms`` → 1, ``ms2`` → 2, ...)
- ``faims_cv``   float (compensation voltage)
- ``activations`` list of ``(isolation_mz, activation_type, energy | None)``
                   tuples — one entry per ``@`` cluster, so EThcD / sa /
                   supplemental-activation acquisitions produce ≥2 entries
                   all carrying the leading cluster's isolation target
- ``reactions``  list of ``(isolation_mz, [(activation_type, energy | None), ...])``,
                 one per isolation (``mz@act...``), its activations in order: an
                 MSn scan's own reaction is the last, whatever supplemental
                 activation the ones before it carried
- ``scan_window`` ``(lo, hi)`` tuple in m/z: the scan's range, or the
                 envelope of its ranges when it has several
- ``scan_windows`` list of ``(lo, hi)`` when the scan has several ranges
- ``dependent``  ``True`` for a data-dependent scan (the ``d`` token),
                 ``False`` for ``!d``; Thermo writes neither for a scan
                 that is not data-dependent (see :func:`dependent_from_filter`)

Patterns lifted from ms_deisotope's ``_thermo_helper.py``; ported here as
a clean rewrite so Constellation never depends on the upstream
implementation.
"""

from __future__ import annotations

import re
from typing import Any


_ANALYZER_RE = re.compile(r"(?P<analyzer>ITMS|TQMS|SQMS|TOFMS|FTMS|SECTOR)")
_POLARITY_RE = re.compile(r"[^\w](?P<polarity>[\+\-])[^\w]")
_POINT_TYPE_RE = re.compile(r"[^\w](?P<point_type>[CPcp])[^\w]")
_IONIZATION_RE = re.compile(r"(?P<ionization>EI|CI|FAB|APCI|ESI|NSI|TSP|FD|MALDI|GD)")
_MS_LEVEL_RE = re.compile(r"\bms(?P<level>\d*)\b")
_FAIMS_CV_RE = re.compile(r"\bcv=(?P<cv>-?\d+(?:\.\d+)?)\b", re.IGNORECASE)
# Leading "mz@activation_energy" cluster (first activation; carries isolation_mz).
_ACTIVATION_LEAD_RE = re.compile(
    r"(?P<isolation_mz>\d+\.\d*)@(?P<activation>[a-zA-Z]+)(?P<energy>\d*\.?\d*)"
)
# Follow-on "@activation_energy" clusters (EThcD / sa / supplemental activation).
_ACTIVATION_FOLLOW_RE = re.compile(r"@(?P<activation>[a-zA-Z]+)(?P<energy>\d*\.?\d*)")
# Scan window: "[400.0-1600.0]", or several: "[200.0-700.0, 800.0-1500.0]"
_SCAN_WINDOW_RE = re.compile(r"\[(?P<ranges>[0-9.]+-[0-9.]+(?:\s*,\s*[0-9.]+-[0-9.]+)*)\]")
_RANGE_RE = re.compile(r"(?P<lo>[0-9.]+)-(?P<hi>[0-9.]+)")
# One isolation and its activations: "600.0000@etd20.00@hcd15.00"
_REACTION_RE = re.compile(r"(?P<isolation_mz>\d+\.\d*)(?P<activations>(?:@[a-zA-Z]+\d*\.?\d*)+)")


def parse_filter_string(filter_str: str) -> dict[str, Any]:
    """Decode a Thermo scan filter string into a metadata dict.

    Returns a dict with keys present only when the corresponding token
    was found. Never raises — malformed filters just produce sparser
    dicts, including ``{}`` on an empty input.
    """
    if not filter_str:
        return {}
    out: dict[str, Any] = {}

    m = _ANALYZER_RE.search(filter_str)
    if m:
        out["analyzer"] = m.group("analyzer")

    m = _POLARITY_RE.search(filter_str)
    if m:
        out["polarity"] = m.group("polarity")

    m = _POINT_TYPE_RE.search(filter_str)
    if m:
        out["point_type"] = m.group("point_type").upper()

    m = _IONIZATION_RE.search(filter_str)
    if m:
        out["ionization"] = m.group("ionization")

    m = _MS_LEVEL_RE.search(filter_str)
    if m:
        lvl_raw = m.group("level")
        out["ms_level"] = int(lvl_raw) if lvl_raw else 1

    m = _FAIMS_CV_RE.search(filter_str)
    if m:
        out["faims_cv"] = float(m.group("cv"))

    activations: list[tuple[float, str, float | None]] = []
    lead = _ACTIVATION_LEAD_RE.search(filter_str)
    if lead:
        leading_mz = float(lead.group("isolation_mz"))
        activations.append(
            (
                leading_mz,
                lead.group("activation").lower(),
                _energy(lead.group("energy")),
            )
        )
        for fm in _ACTIVATION_FOLLOW_RE.finditer(filter_str, lead.end()):
            activations.append(
                (
                    leading_mz,  # all follow-ons share the leading isolation target
                    fm.group("activation").lower(),
                    _energy(fm.group("energy")),
                )
            )
    if activations:
        out["activations"] = activations
        reactions = []
        for rm in _REACTION_RE.finditer(filter_str):
            acts = [
                (am.group("activation").lower(), _energy(am.group("energy")))
                for am in _ACTIVATION_FOLLOW_RE.finditer(rm.group("activations"))
            ]
            reactions.append((float(rm.group("isolation_mz")), acts))
        if reactions:
            out["reactions"] = reactions

    dependent = _dependent_token(filter_str)
    if dependent is not None:
        out["dependent"] = dependent

    m = _SCAN_WINDOW_RE.search(filter_str)
    if m:
        ranges = [(float(r.group("lo")), float(r.group("hi"))) for r in _RANGE_RE.finditer(m.group("ranges"))]
        # A scan of several ranges: their envelope here, each in scan_windows
        # (until 2026-11-11 such a filter parsed to no range at all; review A7).
        out["scan_window"] = (min(lo for lo, _ in ranges), max(hi for _, hi in ranges))
        if len(ranges) > 1:
            out["scan_windows"] = sorted(ranges)

    return out


def dependent_from_filter(filter_str: str | None) -> bool | None:
    """Whether a Thermo filter string's scan was data-dependent: the ``d``
    token says it was, ``!d`` that it was not, and a Thermo filter with
    neither was not, since Thermo writes the flag only when it is on (a DDA
    run's MS2 filters carry ``d``, a DIA run's none; both runs' scan events
    agree, 2026-12-24). None for no filter string or one that is not
    recognisably Thermo's (see :func:`_dependent_token`).

    Reads the tokens alone and never the rest of the filter (its
    activations, ranges), so a filter malformed elsewhere still answers;
    a bundle's ledger takes the flag from here when its scan metadata does
    not record it (Codex's review of #133, findings 2 and 3)."""
    if not filter_str:
        return None
    tokens = filter_str.split()
    if not _is_thermo_filter(tokens):
        return None
    return bool(_dependent_token(filter_str))


_ANALYZERS = frozenset({"ITMS", "TQMS", "SQMS", "TOFMS", "FTMS", "SECTOR"})
_MS_TOKEN_RE = re.compile(r"^ms\d*$")


def _is_thermo_filter(tokens: list[str]) -> bool:
    """A filter string Thermo would write: its first token an analyzer and
    one of its tokens the scan's level (``ms``, ``ms2``, ...). ``d`` alone,
    or prose with a ``d`` in it, is not one."""
    return bool(tokens) and tokens[0] in _ANALYZERS and any(_MS_TOKEN_RE.match(x) for x in tokens)


def _dependent_token(filter_str: str) -> bool | None:
    """The ``d`` / ``!d`` token of a Thermo filter, looked for only among
    the scan's flags, before its level (``... NSI d Full ms2 ...``): True,
    False, or None when neither is there or the string is not a filter."""
    tokens = filter_str.split()
    if not _is_thermo_filter(tokens):
        return None
    flags = tokens[: next(i for i, x in enumerate(tokens) if _MS_TOKEN_RE.match(x))]
    if "d" in flags:
        return True
    if "!d" in flags:
        return False
    return None


def _energy(text: str) -> float | None:
    """An activation energy as written (``35.00``), None when absent or not
    a number (a filter cut short at ``@hcd.``; the parser never raises)."""
    try:
        return float(text) if text else None
    except ValueError:
        return None


__all__ = ["dependent_from_filter", "parse_filter_string"]
