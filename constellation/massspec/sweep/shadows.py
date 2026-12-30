"""Shadow channels: how often a channel's m/z would hold a point by chance.

A ladder score asks whether a fragment ion's point is the ion or a point
that happens to lie there (ladder-evidence §1.5). The chance rate is local:
a scan's points crowd onto the peptide mass lattice, where fragment masses
cluster on the mass-defect band, so the average point density understates
it. A cell's **shadows** answer that from the scan itself: the channel's
m/z moved by whole steps of the lattice, ``m + k·Δ/z`` for the channel's
charge ``z`` and ``|k| = 4..23`` (40 positions; ``|k| <= 3`` is left out,
where the ion's own isotopes lie), each matched within ±20 ppm by
:class:`~constellation.massspec.sweep.rules.AnyWithin`. The **chance
count** h is the number of positions that hold a point (0–40), as the
pilot defines it, and the cell is also given the mean intensity of those
positions' most intense points.

The bench defined it otherwise, as the points within ±20 ppm of the ion
itself, capped at 40. That definition is kept as ``count="points"`` for
parity with the bench only.

Shadows are reduced where they are matched, in the map: never cells or
match rows. A sweep that asks for them at a level carries one row per cell
with a hit (:class:`Shadows`, :data:`~constellation.massspec.sweep.schemas.SWEEP_SHADOW_TABLE`),
which travels with the evidence counts to the reducers and onto
:class:`~constellation.massspec.sweep.reduce.Cells` and
:class:`~constellation.massspec.sweep.dense.Dense`. Which cells are given
shadows is a setting: those with a match (``cells="matched"``, scoring),
or every eligible cell, matched or not (``cells="eligible"``, fitting a
chance model). Each row records which positions hit (``hits``, bit j for
the j-th shift), so the shadow matches themselves are not needed for
diagnostics, and how many of the cell's positions its scan acquired
(``exposed``: inside the scan's acquired range and not in a gap between its
ranges, judged at each position's m/z by ``Ledger.acquired``, the rule the
cell view uses). A cell near the end of a scan's range has fewer than 40
positions to hit: the pilot's h is kept as it was, out of the 40 (for
parity), and ``exposed`` is what a chance model is to divide by (Codex's
second review of §1.5: a channel at 100 Th in a scan from 100 Th, every
position it has occupied, read h = 20 where one at 200 Th read 40), over
``exposed_hits``, the positions hit among those acquired, by the one rule
of ``exposed``. h can count a position its scan did not acquire, where a
point inside the range lies within the tolerance of a position outside it
(Codex's third review of §1.5: 40 hits over 39 exposed, 1 over 0 across a
gap), so h over ``exposed`` is no rate; and a cell with nothing exposed
has no chance rate at all (0 over 0), which a model is to treat as
unknown. Only a cell whose channel its scan acquired is given shadows at
all. Acquisition is judged on the axis the channels are on: where a sweep
corrects m/z, the ledger's ranges are corrected with the points
(``Ledger.on_axis``).

The positions are searched for here, not by either matching kernel: a
binary search per position in its own scan, with ``AnyWithin``'s test
(inclusive at both ends of ``q ± half``, the most intense point by
``fmax``, non-finite m/z never a hit), which the tests hold to a brute
force over ties, NaNs, gaps and points exactly on a window's edge.

Each cell's positions are matched in that cell's own scan alone (a binary
search in the scan's sorted points per position, :func:`shadow_cells`),
never against the other scans of its chunk: until Codex's second review of
§1.5 the chunk's channels were matched against all its scans and what no
cell asked for dropped after, so N queries sharing a fragment m/z, each in
a scan of its own, cost N² matches (155 MB at N = 1,000).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

__all__ = [
    "MASS_CLUSTER_SPACING",
    "SHADOW_SHIFTS",
    "ShadowSettings",
    "Shadows",
    "shadow_cells",
    "positions",
    "exposure",
    "measured_points",
    "isotope_bounds",
    "own_positions",
    "own_loss_positions",
    "OwnIons",
    "OwnLosses",
    "OWN_ISOTOPE_FLOOR",
    "OWN_LOSSES",
    "MAX_CAP",
]

#: Da between neighbouring peptide mass clusters: the period of the peptide
#: mass lattice, on which peptide and fragment masses cluster for the
#: elemental composition of peptides (the lattice ``massspec.mz_axis`` folds
#: points on). The value is protostar's pilot's, ``SPACING`` in
#: ``pipelines/experiments/pilots/pool_dda_frag_ions.py`` (and
#: ``PEPTIDE_DALTON`` in ``step1_standards_dense.py``), which the
#: ladder-evidence plan ports.
MASS_CLUSTER_SPACING: float = 1.000495

#: The pilot's shadow positions, in steps of the lattice: ``|k| = 4..23``.
SHADOW_SHIFTS: tuple[int, ...] = tuple(range(-23, -3)) + tuple(range(4, 24))

#: The largest count the shadow table holds (``count`` is int16).
MAX_CAP = 32767

#: An ion's own isotope whose predicted share is below this fraction of its
#: envelope's apex is not taken as its own among its shadows: a position on
#: it is chance (PI, 2026-12-26, on top of the reach bound; a 2.9 kDa
#: precursor at 3+ or 4+ had 10 of its 20 excluded positions on isotopes
#: below 10⁻⁶ of its apex). ``ShadowSettings.own_floor``.
OWN_ISOTOPE_FLOOR: float = 1e-6

#: The neutral losses whose forms of a fragment ion can be taken as its own
#: among its shadows (``ShadowSettings.own_losses``, none by default:
#: ``ladder-evidence.md`` §1.3, decision 89): a present fragment's [M−H₂O]
#: lies on its shift −18 (within ±20 ppm from about 101/z Th, the
#: fragment's m/z at charge z), and that form's isotopes and [M−NH₃]'s on
#: −17..−14 and up. Single losses only: a double loss's M0 (−36.02,
#: −35.04, −34.05 Da) lies near shift −36..−34, past the pilot's
#: |k| ≤ 23 (its deep isotopes can reach −23 from about 3.5 kDa).
#: Formulas, so their masses come from ``core.chem``.
OWN_LOSSES: tuple[str, ...] = ("H2O", "NH3")


#: The least enrichment a label is given: below it the labelled form is no
#: longer the form, and its lighter forms' ratios against it, up to
#: ((1 − q)/q)^s, leave floating point (the fifth Claude review of §1.3,
#: L-5: an enrichment of 5e-324 overflowed and dropped the forms that
#: dominate).
MIN_ENRICHMENT = 0.01


@dataclass(frozen=True)
class ShadowSettings:
    """How one level's cells are given shadows."""

    #: ``positions`` (the pilot's: shadow positions holding a point) or
    #: ``points`` (the bench's: points near the channel itself, capped).
    count: Literal["positions", "points"] = "positions"
    #: ``matched`` (cells with a match, for scoring) or ``eligible`` (every
    #: eligible cell, matched or not, for fitting).
    cells: Literal["matched", "eligible"] = "matched"
    #: Half-width of a position's window, in ppm.
    tolerance_ppm: float = 20.0
    #: The positions, in steps of ``spacing`` / the channel's charge.
    shifts: tuple[int, ...] = SHADOW_SHIFTS
    spacing: float = MASS_CLUSTER_SPACING
    #: The most a ``points`` count can be; at most 32,767, what the shadow
    #: table stores a count as (a larger count was stored negative on disk
    #: and whole in memory, until Codex's second review of §1.5).
    cap: int = 40
    #: Only a point of measured intensity (finite and above 0) is a hit:
    #: what the ladder scorer takes as a candidate, so its chance rate is of
    #: the event it scores (Codex's re-review of the ladder scorer, #5: 20
    #: zero-intensity points at empty positions counted as 20 hits).
    measured: bool = False
    #: An own isotope below this share of its ion's apex is not its own
    #: (:data:`OWN_ISOTOPE_FLOOR`, the PI's); 0 keeps every isotope to the
    #: reach.
    own_floor: float = OWN_ISOTOPE_FLOOR
    #: Each labelled atom's enrichment (atom fraction of its heavy isotope;
    #: the rest its element's lightest), which a labelled ion's lighter
    #: forms' shares follow from and ``own_floor`` holds them to
    #: (:data:`LABEL_ENRICHMENT`, the PI's 99 atom %, 2026-12-26;
    #: experimental, no labelled test data). ``label_enrichment`` sets it
    #: per labelled isotope (``{"18O": 0.97}``); 1.0 is a pure label, with no
    #: lighter forms.
    enrichment: float = 0.99
    label_enrichment: Any = ()
    #: Whether a position on the ion's own isotopes is left out of its count
    #: (:func:`own_positions`; the default). False counts every position, as
    #: the pilot the ladder's parity configuration reproduces did (the
    #: Claude review of PR A after the §1.3 merge, science F2: parity's
    #: chance rate is (h + ½)/41 over all 40 positions, so h is out of 40).
    exclude_own: bool = True
    #: The neutral losses (of :data:`OWN_LOSSES`) whose forms of a fragment
    #: ion, and their isotopes, are taken as the ion's own among its
    #: shadows (:func:`own_loss_positions`; MS2 fragment channels only).
    #: None by default (PI, 2026-12-27): on real data, excluding them raised
    #: a decoy's E as much as a target's (``ladder-evidence.md`` §1.3,
    #: decision 89), so the option is kept but off. Recorded in
    #: ``describe`` only when set.
    own_losses: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        def fraction(name: str, value) -> float:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, float, np.floating)) \
                    or not np.isfinite(value) or not MIN_ENRICHMENT <= float(value) <= 1.0:  # fmt: skip
                raise ValueError(f"a label's {name} is an atom fraction in [{MIN_ENRICHMENT}, 1], not {value!r}")
            return float(value)

        object.__setattr__(self, "enrichment", fraction("enrichment", self.enrichment))
        given = self.label_enrichment
        if isinstance(given, dict):
            given = tuple(given.items())
        if not isinstance(given, (tuple, list)) or not all(isinstance(x, (tuple, list)) and len(x) == 2 for x in given):
            raise ValueError("label_enrichment maps a labelled isotope ('13C', '15N', '18O', ...) to its enrichment")
        from constellation.core.chem.elements import ELEMENTS
        from constellation.core.sequence.proforma import parse_isotope_label

        # Each a heavy isotope of an element, by its symbol's own case, named
        # once whatever its spelling (the fifth Claude review of §1.3, L-5:
        # {"13c": 0.6} was described in outputs and applied to nothing, 12C
        # and 99C were taken, and 2H beside D kept whichever came last).
        named = {}
        for label, value in given:
            if not isinstance(label, str):
                raise ValueError(f"label_enrichment names an isotope as '13C', not {label!r}")
            try:
                mass_number, symbol = parse_isotope_label(label)
                element = ELEMENTS[symbol]
            except (ValueError, KeyError):
                raise ValueError(f"label_enrichment names a heavy isotope as '13C', '15N', '2H' or 'D', not "
                                 f"{label!r}") from None  # fmt: skip
            # Heavier than its element's monoisotopic isotope, the one
            # definition a modification's heavy atoms are held to
            # (``Element.is_heavy_isotope``; the sixth Claude review of §1.3,
            # L-3: this refused only the lightest, so ⁸⁰Se was taken).
            if not element.is_heavy_isotope(mass_number):
                numbers = [int(i.mass_number) for i in element.isotopes]
                raise ValueError(f"label_enrichment's {label!r} is not a heavy isotope of {symbol}: one heavier "
                                 f"than its monoisotopic isotope (its isotopes are {numbers})")  # fmt: skip
            key = f"{int(mass_number)}{symbol}"
            if key in named:
                raise ValueError(f"label_enrichment names {key} twice ({label!r} is another spelling of it)")
            named[key] = fraction(f"enrichment ({label})", value)
        object.__setattr__(self, "label_enrichment", tuple(sorted(named.items())))
        # Names of OWN_LOSSES, each once, held in its order (one value for
        # one choice, in what is computed, cached and described).
        losses = self.own_losses
        if isinstance(losses, str) or not isinstance(losses, (tuple, list)) \
                or not all(isinstance(x, str) for x in losses):  # fmt: skip
            raise ValueError(f"own_losses names losses of {list(OWN_LOSSES)}, as a tuple, not {losses!r}")
        unknown = sorted(set(losses) - set(OWN_LOSSES))
        if unknown or len(set(losses)) != len(losses):
            raise ValueError(f"own_losses names each of {list(OWN_LOSSES)} at most once, not {list(losses)!r}")
        object.__setattr__(self, "own_losses", tuple(x for x in OWN_LOSSES if x in losses))
        if self.count not in ("positions", "points"):
            raise ValueError(f"shadow count must be 'positions' or 'points', got {self.count!r}")
        if self.cells not in ("matched", "eligible"):
            raise ValueError(f"shadow cells must be 'matched' or 'eligible', got {self.cells!r}")
        # Whole steps (a fractional one was truncated: (4.9,) became (4,), a
        # position 0.9 periods from the one asked; Codex's fourth review of
        # §1.5).
        for k in self.shifts:
            if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer, float, np.floating)) \
                    or not np.isfinite(k) or float(k) != int(k):  # fmt: skip
                raise ValueError(f"shadow shifts are whole lattice steps, not {k!r}")
        shifts = tuple(int(k) for k in self.shifts)
        if not shifts or 0 in shifts or len(set(shifts)) != len(shifts) or len(shifts) > 63:
            raise ValueError("shadow shifts must be 1 to 63 distinct steps, none of them 0")
        object.__setattr__(self, "shifts", shifts)
        # Finite numbers (a NaN passed every comparison below, and a cap of
        # NaN counted INT64_MIN in memory and 0 on disk: Codex's third review
        # of §1.5); the cap a whole number in [1, MAX_CAP].
        for name in ("tolerance_ppm", "spacing"):
            value = float(getattr(self, name))
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"a shadow's {name} must be a positive finite number, not {getattr(self, name)!r}")
        cap = self.cap
        if isinstance(cap, (bool, np.bool_)) or not isinstance(cap, (int, np.integer, float, np.floating)) \
                or not np.isfinite(cap) or float(cap) != int(cap):  # fmt: skip
            raise ValueError(f"a shadow count's cap must be a whole number, not {cap!r}")
        if not 1 <= int(cap) <= MAX_CAP:
            raise ValueError(f"a shadow count's cap is at most {MAX_CAP}, what the shadow table stores a count as "
                             f"(int16), and at least 1, not {cap}")  # fmt: skip
        object.__setattr__(self, "cap", int(cap))
        if not isinstance(self.measured, (bool, np.bool_)):
            raise ValueError(f"a shadow's measured must be True or False, not {self.measured!r}")
        object.__setattr__(self, "measured", bool(self.measured))
        if not isinstance(self.exclude_own, (bool, np.bool_)):
            raise ValueError(f"a shadow's exclude_own must be True or False, not {self.exclude_own!r}")
        object.__setattr__(self, "exclude_own", bool(self.exclude_own))
        # A loss form is taken as the ion's own only where its own positions
        # are left out at all (the merge of §1.3's own_losses into PR A).
        if self.own_losses and not self.exclude_own:
            raise ValueError("own_losses leaves loss forms out of a count as the ion's own; with exclude_own=False "
                             "nothing is left out, so it cannot be set")  # fmt: skip
        floor = self.own_floor
        if isinstance(floor, (bool, np.bool_)) or not isinstance(floor, (int, np.integer, float, np.floating)) \
                or not np.isfinite(floor) or not 0.0 <= float(floor) < 1.0:  # fmt: skip
            raise ValueError(f"a shadow's own_floor is a share of the apex in [0, 1), not {floor!r}")
        # One value for one floor, in what is computed and in ``describe``
        # (the third Claude review of §1.3, L-9): -0.0 is 0.0, and a narrower
        # float is read as the decimal it prints as (float32 1e-6 was
        # 9.99999997e-07, recorded and cached apart from 1e-6).
        if isinstance(floor, np.floating) and np.dtype(type(floor)).itemsize < 8:
            floor = float(str(floor))
        object.__setattr__(self, "own_floor", float(floor) + 0.0)

    def describe(self) -> dict:
        """The settings as plain data, for an output's metadata."""
        return {"count": self.count, "cells": self.cells, "tolerance_ppm": self.tolerance_ppm,
                "shifts": list(self.shifts), "spacing": self.spacing, "cap": self.cap,
                "measured": self.measured,
                "own_floor": self.own_floor, "enrichment": self.enrichment,
                "label_enrichment": dict(self.label_enrichment),
                # Only when off, so the description (and every key made of
                # it) of settings that exclude, as all did before, is as it was.
                **({} if self.exclude_own else {"exclude_own": False}),
                # Only when set, so the default's metadata is what it was
                # before the option (decision 89).
                **({"own_losses": list(self.own_losses)} if self.own_losses else {})}  # fmt: skip

    def enrichment_of(self, isotopes: np.ndarray) -> np.ndarray:
        """Per fixed heavy isotope (``(T, 2)``: element index in
        ``ELEMENT_SYMBOLS``, mass number), its enrichment."""
        from constellation.core.chem.elements import ELEMENT_SYMBOLS

        named = dict(self.label_enrichment)
        isotopes = np.asarray(isotopes, np.int64).reshape(-1, 2)
        return np.array([named.get(f"{int(a)}{ELEMENT_SYMBOLS[int(e)]}", self.enrichment) for e, a in isotopes.tolist()],
                        np.float64)  # fmt: skip


def normalize(shadows) -> dict[int, ShadowSettings]:
    """``{level: ShadowSettings}`` from settings, ``True`` (the defaults) or a dict of fields."""
    out = {}
    for level, value in dict(shadows or {}).items():
        if value is True:
            value = ShadowSettings()
        elif isinstance(value, dict):
            value = ShadowSettings(**value)
        elif not isinstance(value, ShadowSettings):
            raise TypeError(f"shadows at MS{level}: give ShadowSettings, a dict of them, or True")
        out[int(level)] = value
    return out


@dataclass(frozen=True)
class Shadows:
    """One row per cell with a shadow hit."""

    query: np.ndarray  # int64
    level: np.ndarray  # int8
    scan: np.ndarray  # int64
    channel: np.ndarray  # int64, ordinal among the query's channels of the level's kind
    count: np.ndarray  # int64
    intensity: np.ndarray  # float64; NaN counted as points
    hits: np.ndarray  # int64 bit mask over the shifts
    exposed: np.ndarray  # int64, the cell's positions its scan acquired
    #: int64: the positions hit among those acquired (under ``points``, 1
    #: where the one position, the acquired channel's own, holds any point,
    #: whatever ``count`` is: Codex's fourth review of §1.5): what a chance
    #: rate puts over ``exposed``, so it is at most 1.
    exposed_hits: np.ndarray

    @property
    def n(self) -> int:
        return int(self.query.size)

    @classmethod
    def empty(cls) -> Shadows:
        i = np.empty(0, np.int64)
        return cls(i, np.empty(0, np.int8), i, i, i, np.empty(0, np.float64), i, i, i)

    @classmethod
    def concat(cls, parts: list[Shadows]) -> Shadows:
        parts = [p for p in parts if p.n]
        if not parts:
            return cls.empty()
        return cls(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))

    def take(self, idx: np.ndarray) -> Shadows:
        return Shadows(*(getattr(self, f)[idx] for f in _FIELDS))

    def table(self):
        import pyarrow as pa

        from constellation.massspec.sweep.schemas import SWEEP_SHADOW_TABLE

        return pa.table(
            {
                "query": pa.array(self.query.astype(np.int32)),
                "level": pa.array(self.level.astype(np.int8)),
                "scan": pa.array(self.scan.astype(np.int32)),
                "channel": pa.array(self.channel.astype(np.int32)),
                "count": pa.array(self.count.astype(np.int16)),
                "intensity": pa.array(self.intensity.astype(np.float64)),
                "hits": pa.array(self.hits.astype(np.int64)),
                "exposed": pa.array(self.exposed.astype(np.int16)),
                "exposed_hits": pa.array(self.exposed_hits.astype(np.int16)),
            },
            schema=SWEEP_SHADOW_TABLE,
        )

    @classmethod
    def from_table(cls, t) -> Shadows:
        def col(name, dtype):
            return t.column(name).to_numpy().astype(dtype)

        return cls(col("query", np.int64), col("level", np.int8), col("scan", np.int64), col("channel", np.int64),
                   col("count", np.int64), col("intensity", np.float64), col("hits", np.int64),
                   col("exposed", np.int64), col("exposed_hits", np.int64))  # fmt: skip


_FIELDS = ("query", "level", "scan", "channel", "count", "intensity", "hits", "exposed", "exposed_hits")


def positions(channel_mz: np.ndarray, channel_charge: np.ndarray, settings: ShadowSettings) -> np.ndarray:
    """``[cells, positions]``: each cell's shadow positions, ``m + k·Δ/z``
    for its channel's m/z and charge (``|z|``, at least 1) over the shifts,
    or under ``count="points"`` its channel's own m/z alone."""
    mz = np.asarray(channel_mz, np.float64)
    if settings.count == "points":
        return mz[:, None]
    shifts = np.asarray(settings.shifts, np.float64)
    charge = np.maximum(np.abs(np.asarray(channel_charge, np.float64)), 1.0)
    return mz[:, None] + shifts[None, :] * (settings.spacing / charge[:, None])


def isotope_bounds(channels, at: np.ndarray, fragment_isotopes: int) -> tuple[np.ndarray, np.ndarray]:
    """For the channels ``at`` (indices into ``channels``), the lowest and
    highest isotope their plan places for each one's ion: for fragments 0
    and ``fragment_isotopes`` − 1 (each ion's isotopes 0..n−1 in a block, as
    a plan is checked to hold them), and for MS1 channels the lowest and
    highest of the query's channels at that channel's charge (one charge
    of a query is one ion). Computed from the asked channels' queries
    alone, so a call costs those queries' channels, never the plan's."""
    from constellation.massspec.peptide.channels import FRAGMENTS
    from constellation.massspec.sweep.schedule import ragged_arange

    at = np.asarray(at, np.int64)
    if channels.kind == FRAGMENTS:
        return np.zeros(at.size, np.int64), np.full(at.size, int(fragment_isotopes) - 1, np.int64)
    if at.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    offsets = np.asarray(channels.offsets, np.int64)
    query = np.searchsorted(offsets, at, side="right") - 1
    queries = np.unique(query)
    sizes = offsets[queries + 1] - offsets[queries]
    every = ragged_arange(offsets[queries], sizes)

    # Gathered, then widened: widening the whole plan's arrays first made
    # each call cost the plan, not the channels asked (1.6 MB at 50,000
    # queries for one channel; Codex's review of §1.3).
    def key(c: np.ndarray, q: np.ndarray) -> np.ndarray:
        return (q << 8) | (np.asarray(channels.precursor_charge)[c].astype(np.int64) & 0xFF)

    groups, inverse = np.unique(key(every, np.repeat(queries, sizes)), return_inverse=True)
    iso = np.asarray(channels.isotope)[every].astype(np.int64)
    lo = np.full(groups.size, np.iinfo(np.int64).max, np.int64)
    hi = np.full(groups.size, np.iinfo(np.int64).min, np.int64)
    np.minimum.at(lo, inverse.reshape(-1), iso)
    np.maximum.at(hi, inverse.reshape(-1), iso)
    g = np.searchsorted(groups, key(at, query))
    return lo[g], hi[g]


@dataclass(frozen=True)
class OwnIons:
    """What :func:`own_positions` knows of the ions whose channels it
    judges, one row an ion: which of its isotopes it has and where they lie.
    An isotope j is counted from the ion's monoisotopic isotopologue (its M0,
    j = 0).

    - ``reference`` (int64): how many bins of ``offset`` and ``share`` lie
      below M0, so column b is isotope b − ``reference``: 0 for an organic
      ion, 6 a selenium atom (⁷⁴Se against ⁸⁰Se), whose lighter natural
      isotopologues are its own (the third Claude review of §1.3);
    - ``offset`` (``(I, W)`` float64, Da): where isotope j lies against M0,
      times the charge (the mean mass of its bin less M0's: own m/z = M0 +
      offset / z); NaN or past W: on the ¹³C spacing;
    - ``share`` (``(I, W)`` float64): its share of the ion's apex, which
      ``ShadowSettings.own_floor`` holds it to; NaN or past W: no floor;
    - ``forms`` (int64, -1 for none) and ``form_steps`` / ``form_mass``:
      its fixed heavy atoms' lighter forms (incomplete labelling), each
      form f's every way of lacking s neutrons, ``form_steps`` the keys
      ``f · FORM_KEY + s`` (sorted), ``form_mass`` the mass each way lacks
      (Da) and ``form_ratio`` its share against the fully labelled form's,
      from each labelled atom's enrichment (``ShadowSettings.enrichment``:
      Π C(n, m)·((1 − p)/p)^m; PI, 2026-12-26, 99 atom %; experimental);
    - ``natural_offset`` / ``natural_share`` (``(I, V)`` float64, NaN past
      the ion's natural reach and for an ion with no forms): its natural
      atoms' bins from its lightest (column b is natural isotope b −
      ``reference``), where each lies against M0 times the charge and its
      share of the natural apex. A lighter form lacking s neutrons is
      convolved with them (the fourth Claude review of §1.3, F1: ¹⁸O(2)'s
      M−3 is ¹⁶O₂ plus a ¹³C): its component at natural bin t is isotope
      j = t − s, at M0 + (natural offset − mass) / z, its share the way's
      ratio times the bin's share, which the floor holds it to (an upper
      bound of a fragment's joint share, which a window can only lower)."""

    reference: np.ndarray
    offset: np.ndarray
    share: np.ndarray
    forms: np.ndarray
    form_steps: np.ndarray
    form_mass: np.ndarray
    form_ratio: np.ndarray | None = None
    natural_offset: np.ndarray | None = None
    natural_share: np.ndarray | None = None

    def __post_init__(self) -> None:
        # One shape for each table, so a row or column read is the ion's
        # (the fourth Claude review of §1.3, L-F: a share table of the
        # wrong shape passed silently at floor 0).
        n = np.asarray(self.reference).reshape(-1).size
        if self.form_ratio is None:
            object.__setattr__(self, "form_ratio", np.ones(np.asarray(self.form_steps).size))
        # Given without natural tables (the six fields of e29988d), an ion
        # with lighter forms is convolved with its M0 alone, at M0 with all
        # of its natural share: each form judged at M0 − mass/z, as there
        # (the fifth Claude review of §1.3, L-8: such an ion silently had
        # no lighter forms). A share table without offsets says nothing.
        if self.natural_offset is None:
            if self.natural_share is not None:
                raise ValueError("OwnIons.natural_share needs natural_offset, the bins it is the share of")
            forms = np.asarray(self.forms).reshape(-1)
            if forms.size == n and (forms >= 0).any():
                ref = np.asarray(self.reference, np.int64).reshape(-1)
                width = int(ref.max()) + 1
                offset = np.full((n, width), np.nan)
                share = np.full((n, width), np.nan)
                rows = np.flatnonzero(forms >= 0)
                offset[rows, ref[rows]] = 0.0
                share[rows, ref[rows]] = 1.0
                object.__setattr__(self, "natural_offset", offset)
                object.__setattr__(self, "natural_share", share)
        for name in ("natural_offset", "natural_share"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, np.zeros((n, 0)))
        offset, share = np.asarray(self.offset), np.asarray(self.share)
        if offset.ndim != 2 or offset.shape[0] != n:
            raise ValueError(f"OwnIons.offset is (ions, isotopes), one row an ion ({n}), not {offset.shape}")
        if share.shape != offset.shape and share.size:
            raise ValueError(f"OwnIons.share is offset's shape {offset.shape} (or empty), not {share.shape}")
        if np.asarray(self.forms).shape != (n,):
            raise ValueError(f"OwnIons.forms is one form an ion ({n}), not {np.asarray(self.forms).shape}")
        steps = np.asarray(self.form_steps)
        if np.asarray(self.form_mass).shape != steps.shape or np.asarray(self.form_ratio).shape != steps.shape:
            raise ValueError("OwnIons.form_mass and form_ratio are one value a way (form_steps)")
        if steps.size > 1 and (np.diff(steps) < 0).any():
            raise ValueError("OwnIons.form_steps are sorted")
        nat_o, nat_s = np.asarray(self.natural_offset), np.asarray(self.natural_share)
        if nat_o.ndim != 2 or nat_o.shape[0] != n or (nat_s.size and nat_s.shape != nat_o.shape):
            raise ValueError("OwnIons.natural_offset is (ions, bins) and natural_share its shape (or empty)")

    @classmethod
    def none(cls) -> OwnIons:
        z = np.zeros(0, np.int64)
        return cls(z, np.zeros((0, 0)), np.zeros((0, 0)), z, z, np.zeros(0))


#: ``OwnIons.form_steps`` keys: a form's number times this, plus the neutrons.
FORM_KEY = 1 << 20

#: The most (channel, isotope) pairs :func:`own_positions` judges at once.
OWN_PAIRS = 1 << 18


def own_positions(isotope: np.ndarray, bottom: np.ndarray, top: np.ndarray, channel_mz: np.ndarray,
                  channel_charge: np.ndarray, settings: ShadowSettings, *, lowest: np.ndarray | None = None,
                  highest: np.ndarray | None = None, m0: np.ndarray | None = None, ion: np.ndarray | None = None,
                  ions: OwnIons | None = None, budget: int = OWN_PAIRS) -> np.ndarray:  # fmt: skip
    """Per cell, a bit mask over the shifts: bit j where the j-th position
    lies on one of the cell's ion's own isotopes. Such a position is the ion
    itself, not chance, and is neither a hit nor exposed. Position k of a
    channel of isotope i is the ion's isotope i + k, which is its own where
    the ion has it physically and

    - its plan places it, ``bottom <= i + k <= top`` (``bottom`` and
      ``top`` from :func:`isotope_bounds`; M7, Codex's review of §1.3: y8⁺
      of PEPTIDEMK in five isotopes, its M0 and M+4 each counted the other
      as background; and M2, the Claude review of §1.3: with
      ``isotope_offsets`` −4..0 an M0 counted its own M−4);
    - or it lies within the position's tolerance: the isotope at its own
      m/z (``ions``: its bin's mean, or a lighter form's every way of
      lacking those neutrons) against the position ``m + k·Δ/z``, or on the
      ¹³C spacing δ from ``m0`` (the ion's M0 m/z; the channel's, less i
      steps, where not given or not finite) where neither is known. The
      lattice step Δ and δ part by |k|·|Δ − δ|/z Th, inside ±20 ppm up to
      k ≈ 7 at 1000 Th 1+ and k ≈ 14 at 2+ (S2, the Claude review of §1.5);
      an isotope's own defect moves it from there (an S-rich fragment's
      M+4, 1–2 % of its apex, 12 ppm from its position where the spacing
      put it at 22, the second Claude review of §1.3), and so does a
      lighter form's (dimethyl-d₄'s D-loss forms, 23–34 ppm from where
      the spacing put them, its third).

    Physically: from ``lowest`` to ``highest`` (per cell; by default 0 and
    no bound), which the caller takes from the ion's atoms and what its
    precursor's isolation lets it carry (``QueryPlan.own_positions_at``:
    an unlabelled ion has none below M0, a labelled one its lighter forms
    under incomplete labelling; past its reach an ion's envelope is
    exactly 0, PI, 2026-12-26), and for an ion with a row in ``ions``
    (``ion``, per cell; -1: its composition is not known) not an isotope
    whose share of its apex is below ``settings.own_floor``
    (:data:`OWN_ISOTOPE_FLOOR`, 10⁻⁶; PI, 2026-12-26): a floor needs its
    shares, so where it is above 0 an ion's row must give them.

    So a lone ion's shadows hold nothing of its own (the pilot's chance
    count included it: a PI decision, ``ladder-evidence.md`` §1.3). Under
    ``count="points"`` (one position, the channel's own) none.

    Only an ion's physical isotopes in reach of a shift are judged, and of
    an ion whose isotopes' m/z are not known only those the spacing can put
    within tolerance or its plan places, a bounded number of pairs at a
    time (``budget``): until the third Claude review of §1.3 every cell's
    40 positions were held at once in a dozen float64 tables, 2.5 KB a
    channel, +9.5 GB for a window group of 20,000 queries."""
    from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
    from constellation.massspec.sweep.kernel import _half
    from constellation.massspec.sweep.schedule import ragged_arange

    if not isinstance(settings, ShadowSettings):
        raise TypeError("own_positions takes ShadowSettings")
    isotope = np.asarray(isotope, np.int64)
    n = isotope.size
    if settings.count == "points" or not settings.exclude_own or n == 0:
        return np.zeros(n, np.int64)
    bottom = np.asarray(bottom, np.int64)
    top = np.asarray(top, np.int64)
    mz = np.asarray(channel_mz, np.float64)
    z = np.maximum(np.abs(np.asarray(channel_charge, np.float64)), 1.0)
    lo = np.zeros(n, np.int64) if lowest is None else np.asarray(lowest, np.int64)
    hi = np.full(n, np.iinfo(np.int32).max, np.int64) if highest is None else np.asarray(highest, np.int64)
    base = mz - isotope * ISOTOPE_MASS_DIFF / z
    if m0 is not None:
        given = np.asarray(m0, np.float64)
        base = np.where(np.isfinite(given), given, base)
    if ion is None:
        ion = np.full(n, -1, np.int64)
    ion = np.asarray(ion, np.int64)
    if ions is None:
        if (ion >= 0).any():
            raise ValueError("cells name ion rows, and no ions are given")
        ions = OwnIons.none()
    if ion.shape != (n,) or (ion >= ions.reference.size).any():
        raise ValueError(f"each cell names its ion's row of the {ions.reference.size} in ions (-1: none)")
    if settings.own_floor > 0 and (ion >= 0).any() and ions.share.shape != ions.offset.shape:
        raise ValueError("a floor above 0 needs each ion's shares (OwnIons.share): give them, or own_floor=0")
    shifts = np.asarray(settings.shifts, np.int64)
    k_lo, k_hi = int(shifts.min()), int(shifts.max())
    which = np.full(k_hi - k_lo + 1, -1, np.int64)
    which[shifts - k_lo] = np.arange(shifts.size)
    step = settings.spacing / z
    # Pairs: every isotope a cell's ion can have within its shifts. An ion
    # whose isotopes' m/z are not known is judged on the spacing, which is
    # within tolerance only up to a few steps (at its widest, the tolerance
    # at the farthest position over |Δ − δ| / z); past them, only where its
    # plan places the isotope.
    lo = np.maximum(lo, isotope + k_lo)
    hi = np.minimum(hi, isotope + k_hi)
    unknown = ion < 0
    if unknown.any():
        # Never past the shifts asked, which bound ``hi`` and ``lo`` already;
        # at a spacing equal to the isotopes' (|Δ − δ| = 0) every shift is
        # within tolerance: the division gave inf, cast to an invalid
        # integer, and no position was owned (Codex's review of §1.3, L1).
        span = max(abs(k_lo), abs(k_hi))
        diff = abs(ISOTOPE_MASS_DIFF - settings.spacing)
        if diff == 0:
            near = np.full(n, span + 1, np.int64)
        else:
            reach = _half(mz + span * step, settings.tolerance_ppm, "ppm")
            near = np.minimum(np.floor(reach * z / diff), span).astype(np.int64) + 1
        hi = np.where(unknown, np.minimum(hi, np.maximum(top, isotope + near)), hi)
        lo = np.where(unknown, np.maximum(lo, np.minimum(bottom, isotope - near)), lo)
    # The shifts below 0 and those above as two ranges a cell (the
    # isotopes between, |k| <= 3 by default, are no shift).
    below, above = shifts[shifts < 0], shifts[shifts > 0]
    ranges = []
    if below.size:
        ranges.append((lo, np.minimum(hi, isotope + int(below.max()))))
    if above.size:
        ranges.append((np.maximum(lo, isotope + int(above.min())), hi))
    starts = np.stack([r[0] for r in ranges], axis=1)
    count = np.maximum(np.stack([r[1] for r in ranges], axis=1) - starts + 1, 0)
    per_cell = count.sum(axis=1)
    out = np.zeros(n, np.int64)
    ends = np.cumsum(per_cell)
    width = ions.offset.shape[1]
    a = 0
    while a < n:
        done = int(ends[a - 1]) if a else 0
        b = max(int(np.searchsorted(ends, done + budget, side="right")), a + 1)
        cell = np.repeat(np.repeat(np.arange(a, b, dtype=np.int64), len(ranges)), count[a:b].reshape(-1))
        j = ragged_arange(starts[a:b].reshape(-1), count[a:b].reshape(-1))
        k = j - isotope[cell]
        shift = which[k - k_lo]
        keep = shift >= 0
        cell, j, k, shift = cell[keep], j[keep], k[keep], shift[keep]
        row = ion[cell]
        known = row >= 0
        r = np.where(known, ions.reference[np.maximum(row, 0)] if ions.reference.size else 0, 0)
        col = j + r
        inside = known & (col >= 0) & (col < width)
        at_row, at_col = np.maximum(row, 0), np.clip(col, 0, max(width - 1, 0))
        has_form = known & (j < 0) & (ions.forms[at_row] >= 0 if ions.forms.size else False)
        # An isotope of its natural bins below the floor is not the ion's; a
        # pair that is neither that nor a lighter form's is dropped here.
        natural_ok = np.ones(cell.size, bool)
        if settings.own_floor > 0 and width:
            got = np.where(inside, ions.share[at_row, at_col], np.nan)
            natural_ok = ~(got < settings.own_floor)
            live = natural_ok | has_form
            if not live.all():
                cell, j, k, shift, row, known, col, inside, at_row, at_col, has_form, natural_ok = (
                    x[live] for x in (cell, j, k, shift, row, known, col, inside, at_row, at_col, has_form,
                                      natural_ok))  # fmt: skip
        pos = mz[cell] + k.astype(np.float64) * step[cell]
        half = _half(pos, settings.tolerance_ppm, "ppm")
        placed = (j >= bottom[cell]) & (j <= top[cell])
        exact = np.where(inside, ions.offset[at_row, at_col], np.nan) if width else np.full(cell.size, np.nan)
        exact = base[cell] + exact / z[cell]
        own = np.where(np.isfinite(exact), exact, base[cell] + j * ISOTOPE_MASS_DIFF / z[cell])
        # Below M0 a known ion has no natural isotope but where its table
        # places one (selenium's lighter isotopologues); its lighter forms
        # are judged beside those, not instead (the fourth Claude review of
        # §1.3, S-D: a tabled selenium bin never tried a label's forms).
        natural = ~(known & (j < 0) & ~(inside & np.isfinite(exact)))
        within = np.abs(pos - own) <= half
        near = natural & natural_ok & within
        placed_any = placed
        placed = placed & natural_ok
        if has_form.any():
            # Below M0 a labelled ion's isotope j is its lighter forms'
            # components there (each way of lacking s neutrons with natural
            # bin j + s) beside any natural bin it has (selenium's), floored
            # on their sum as a natural isotope is on its bin's, not one
            # fine-structure way at a time (the fifth Claude review of §1.3,
            # F-2: R10's and TMT6plex×2's M−4, both 2.2·10⁻⁶ of the apex,
            # were chance and own as their atoms split between ¹³C and
            # ¹⁵N); placed or not (F-1: an M−4 its plan placed was its own
            # at 7·10⁻⁷, which a natural isotope placed below the floor is
            # not). Near: the components within the position's tolerance.
            hf = np.flatnonzero(has_form)
            near_share, total_share = _lighter_shares(ions, row[hf], j[hf], base[cell[hf]], z[cell[hf]], pos[hf],
                                                      half[hf], budget)  # fmt: skip
            bin_here = natural[hf] & inside[hf]
            if settings.own_floor > 0:
                g = np.where(bin_here, ions.share[at_row[hf], at_col[hf]], 0.0) if width else np.zeros(hf.size)
                g = np.nan_to_num(g, nan=0.0)
                near[hf] = (np.where(within[hf], g, 0.0) + near_share) >= settings.own_floor
                placed[hf] = placed_any[hf] & ((g + total_share) >= settings.own_floor)
            else:
                near[hf] = (natural[hf] & within[hf]) | (near_share > 0)
        mine = placed | near
        if mine.any():
            bits = np.left_shift(np.int64(1), shift[mine])
            np.bitwise_or.at(out, cell[mine], bits)
        a = b
    return out


@dataclass(frozen=True)
class OwnLosses:
    """What :func:`own_loss_positions` knows of the ions whose fragment
    channels it judges, one row an ion (``OwnIons``' rows), for each of
    :data:`OWN_LOSSES` (axis 0): where the ion's loss form's natural
    isotopes lie and whether each is its own.

    - ``mass`` (``(L,)`` float64, Da): each loss's monoisotopic mass;
    - ``offset`` (``(L, I, W)`` float64, Da): isotope j of the loss form
      (column j + ``reference``, from its lightest) against the loss
      form's M0, so it lies at M0 − mass/z + offset/z; NaN where the ion
      has no such isotope, or cannot lose the molecule from its natural
      atoms (a ``<18O>`` ion's water: experimental, as every label path;
      a selenium ion's columns start at its lightest isotopologue);
    - ``own`` (``(L, I, W)`` bool): that isotope is the loss form's own:
      within its atoms' reach, no more above its M0 than the ion's
      isolation lets the ion carry (as the ion's own isotopes: its M0 and
      lighter forms alone under the monoisotopic isolation), and not below
      ``ShadowSettings.own_floor`` of the loss form's apex (its natural
      shares: its intensity is not modelled, so it is taken as possibly as
      intense as the ion)."""

    mass: np.ndarray
    offset: np.ndarray
    own: np.ndarray

    def __post_init__(self) -> None:
        mass, offset, own = np.asarray(self.mass), np.asarray(self.offset), np.asarray(self.own)
        if offset.ndim != 3 or offset.shape[0] != mass.size or own.shape != offset.shape:
            raise ValueError("OwnLosses.offset and own are (losses, ions, isotopes), one loss a mass")

    @classmethod
    def none(cls, n_losses: int = 0) -> OwnLosses:
        return cls(np.zeros(n_losses), np.zeros((n_losses, 0, 0)), np.zeros((n_losses, 0, 0), bool))


def own_loss_positions(channel_mz: np.ndarray, channel_charge: np.ndarray, m0: np.ndarray, ion: np.ndarray,
                       settings: ShadowSettings, losses: OwnLosses, *, budget: int = OWN_PAIRS) -> np.ndarray:  # fmt: skip
    """Per fragment cell, a bit mask over the shifts: bit j where the j-th
    position (``m + k·Δ/z``) lies, within its tolerance, on one of the
    cell's ion's own neutral-loss forms (:data:`OWN_LOSSES`) or their
    isotopes. Such a position is the ion's own signal when the ion is
    present, not chance, and is neither a hit nor exposed, as the ion's own
    isotopes are (:func:`own_positions`), for the losses
    ``ShadowSettings.own_losses`` names (none by default: decision 89).

    Whatever the loss rules license. A position excluded is judged by
    geometry alone, but not for free: on real data the positions excluded
    were hit about 7 % less often than those kept, so an absent ion's
    chance rate rises about 4 % (decision 89, why the option is off).

    An ion with a row in ``losses`` (``ion``, per cell) has each loss
    form's natural isotopes where ``losses.own`` holds (within what its
    isolation sends: under the monoisotopic one its loss forms' M0 only,
    as for its own isotopes), each at M0 − mass/z + offset/z (``m0``, the
    ion's M0 m/z).
    An ion whose composition is not known (-1) has each loss form's M0
    only. Under ``count="points"``, none. A bounded number of (cell,
    isotope) pairs at a time (``budget``)."""
    from constellation.massspec.sweep.kernel import _half
    from constellation.massspec.sweep.schedule import ragged_arange

    if not isinstance(settings, ShadowSettings):
        raise TypeError("own_loss_positions takes ShadowSettings")
    mz = np.asarray(channel_mz, np.float64)
    n = mz.size
    if settings.count == "points" or n == 0:
        return np.zeros(n, np.int64)
    z = np.maximum(np.abs(np.asarray(channel_charge, np.float64)), 1.0)
    m0 = np.asarray(m0, np.float64)
    ion = np.asarray(ion, np.int64)
    n_ions = losses.offset.shape[1]
    if ion.shape != (n,) or (ion >= n_ions).any():
        raise ValueError(f"each cell names its ion's row of the {n_ions} in losses (-1: none)")
    shifts = np.asarray(settings.shifts, np.int64)
    k_lo, k_hi = int(shifts.min()), int(shifts.max())
    which = np.full(k_hi - k_lo + 1, -1, np.int64)
    which[shifts - k_lo] = np.arange(shifts.size)
    mass = np.asarray(losses.mass, np.float64)
    n_loss = mass.size
    # Each ion's own loss isotopes, as a ragged list a row: (loss, j, offset).
    own = np.asarray(losses.own, bool)
    l_of, r_of, b_of = np.nonzero(own) if own.size else (np.zeros(0, np.int64),) * 3
    order = np.lexsort((b_of, l_of, r_of))
    l_of, r_of, b_of = l_of[order], r_of[order], b_of[order]
    p_off = np.asarray(losses.offset, np.float64)[l_of, r_of, b_of] if l_of.size else np.zeros(0)
    start = np.searchsorted(r_of, np.arange(n_ions), side="left")
    many = np.searchsorted(r_of, np.arange(n_ions), side="right") - start
    known = ion >= 0
    safe = np.maximum(ion, 0)
    per_cell = np.where(known, many[safe] if n_ions else 0, n_loss)
    out = np.zeros(n, np.int64)
    ends = np.cumsum(per_cell)
    a = 0
    while a < n:
        done = int(ends[a - 1]) if a else 0
        b = max(int(np.searchsorted(ends, done + budget, side="right")), a + 1)
        cells = np.arange(a, b, dtype=np.int64)
        kn = known[a:b]
        # Known ions: their own pairs.
        kc = cells[kn]
        cnt = many[safe[kc]] if kc.size else np.zeros(0, np.int64)
        p = ragged_arange(start[safe[kc]], cnt) if kc.size else np.zeros(0, np.int64)
        cell_k = np.repeat(kc, cnt)
        x_k = m0[cell_k] + (p_off[p] - mass[l_of[p]]) / z[cell_k]
        # Unknown ions: each loss form's M0.
        uc = cells[~kn]
        cell_u = np.repeat(uc, n_loss)
        x_u = m0[cell_u] - np.tile(mass, uc.size) / z[cell_u]
        cell = np.concatenate([cell_k, cell_u])
        x = np.concatenate([x_k, x_u])
        ok = np.isfinite(x)
        cell, x = cell[ok], x[ok]
        # The one shift that can hold it: the nearest lattice step (the
        # tolerance, ±20 ppm, is far less than a step of 1/z Th).
        k = np.rint((x - mz[cell]) * z[cell] / settings.spacing).astype(np.int64)
        inside = (k >= k_lo) & (k <= k_hi)
        cell, x, k = cell[inside], x[inside], k[inside]
        shift = which[k - k_lo]
        pos = mz[cell] + k.astype(np.float64) * settings.spacing / z[cell]
        mine = (shift >= 0) & (np.abs(pos - x) <= _half(pos, settings.tolerance_ppm, "ppm"))
        if mine.any():
            np.bitwise_or.at(out, cell[mine], np.left_shift(np.int64(1), shift[mine]))
        a = b
    return out


def _lighter_shares(ions: OwnIons, row: np.ndarray, j: np.ndarray, m0: np.ndarray, z: np.ndarray,
                    pos: np.ndarray, half: np.ndarray, budget: int = OWN_PAIRS) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Per pair, its ion's lighter forms' share at its isotope ``j`` (below
    M0): every way of lacking s neutrons (``OwnIons.form_steps``) convolved
    with the ion's natural bin t = j + s (``OwnIons.natural_offset``; t from
    −``reference``) is a component at M0 + (natural offset − mass) / z, its
    share the way's ratio times the bin's share (the ratio alone where the
    ion has no shares, at floor 0). Returns the components' summed share
    within ``half`` of ``pos`` and over all of them. Ways are taken a
    bounded number at a time (``budget``)."""
    from constellation.massspec.sweep.schedule import ragged_arange

    form = ions.forms[row] if ions.forms.size else np.full(row.size, -1, np.int64)
    near = np.zeros(row.size)
    total = np.zeros(row.size)
    has = form >= 0
    nat_o = np.asarray(ions.natural_offset)
    if not has.any() or ions.form_steps.size == 0 or nat_o.shape[1] == 0:
        return near, total
    nat_s = np.asarray(ions.natural_share)
    # Ways lacking s with natural bin t = j + s at or above the ion's
    # lightest (−``reference``: selenium's lighter isotopologues too).
    first = np.searchsorted(ions.form_steps, form * FORM_KEY + np.maximum(-j - ions.reference[row], 1), side="left")
    last = np.searchsorted(ions.form_steps, (form + 1) * FORM_KEY, side="left")
    many = np.where(has, last - first, 0)
    ends = np.cumsum(many)
    width = nat_o.shape[1]
    a = 0
    while a < row.size:
        done = int(ends[a - 1]) if a else 0
        b = max(int(np.searchsorted(ends, done + budget, side="right")), a + 1)
        pair = a + np.repeat(np.arange(b - a, dtype=np.int64), many[a:b])
        way = ragged_arange(first[a:b], many[a:b])
        lacking = ions.form_steps[way] - form[pair] * FORM_KEY
        r = row[pair]
        col = j[pair] + lacking + ions.reference[r]
        ok = (col >= 0) & (col < width)
        c = np.clip(col, 0, width - 1)
        offset = np.where(ok, nat_o[r, c], np.nan)
        ok &= np.isfinite(offset)
        share = ions.form_ratio[way] * (np.where(ok, nat_s[r, c], 0.0) if nat_s.size else 1.0)
        ok &= np.isfinite(share) & (share > 0)
        share = np.where(ok, share, 0.0)
        own = m0[pair] + (offset - ions.form_mass[way]) / z[pair]
        hit = ok & (np.abs(pos[pair] - own) <= half[pair])
        np.add.at(total, pair, share)
        np.add.at(near, pair[hit], share[hit])
        a = b
    return near, total


def _bits(mask: np.ndarray, k: int) -> np.ndarray:
    """``[cells, k]`` bool from an int64 bit mask per cell."""
    return ((np.asarray(mask, np.int64)[:, None] >> np.arange(k, dtype=np.int64)[None, :]) & 1).astype(bool)


#: The most (position, gap) comparisons :func:`exposure` makes at once.
EXPOSURE_ELEMENTS = 1 << 18


def exposure(ledger, rows: np.ndarray, channel_mz: np.ndarray, channel_charge: np.ndarray,
             settings: ShadowSettings, *, mask: bool = False, budget: int = EXPOSURE_ELEMENTS,
             own: np.ndarray | None = None):  # fmt: skip
    """How many of each cell's positions (:func:`positions`) its scan
    (ledger ``rows``) acquired, by ``Ledger.acquired`` at each position's
    m/z; every one where there is no ledger (a scan with no recorded range
    acquired everything). A position on the cell's ion's own isotopes
    (``own``, :func:`own_positions`) is never exposed. With ``mask``, also which (bit j for the j-th
    position). Cells are taken a chunk at a time, sized so that a chunk's
    positions times the most gaps any of its scans has stays within
    ``budget`` (a fixed chunk of 65,536 cells held 258 MB with one gap,
    Codex's third review of §1.5)."""
    rows = np.asarray(rows, np.int64)
    n = rows.size
    k = 1 if settings.count == "points" else len(settings.shifts)
    full = np.int64((1 << k) - 1)
    own = np.zeros(n, np.int64) if own is None else np.asarray(own, np.int64)
    if ledger is None:
        bits = full & ~own
        count = k - _bits(own, k).sum(axis=1).astype(np.int64)
        return (count, bits) if mask else count
    # The asked rows' gap counts alone (a diff over the whole ledger was 8 MB
    # for one cell of a million-scan run; Codex's fourth review of §1.5).
    gaps = (ledger.gap_offsets[rows + 1] - ledger.gap_offsets[rows] if ledger.gap_offsets is not None and n
            else np.zeros(n, np.int64))  # fmt: skip
    per_cell = k * (1 + gaps)
    ends = np.cumsum(per_cell)
    out = np.empty(n, np.int64)
    bits = np.empty(n, np.int64) if mask else None
    weights = np.left_shift(np.int64(1), np.arange(k, dtype=np.int64))
    a = 0
    while a < n:
        done = int(ends[a - 1]) if a else 0
        b = max(int(np.searchsorted(ends, done + budget, side="right")), a + 1)
        pos = positions(channel_mz[a:b], channel_charge[a:b], settings)
        seen = ledger.acquired(rows[a:b, None], pos) & ~_bits(own[a:b], k)
        out[a:b] = seen.sum(axis=1)
        if mask:
            bits[a:b] = (seen.astype(np.int64) * weights[None, :]).sum(axis=1)
        a = b
    return (out, bits) if mask else out


def shadow_cells(
    points_mz: np.ndarray,
    points_intensity: np.ndarray,
    offsets: np.ndarray,
    rows: np.ndarray,
    channel_mz: np.ndarray,
    channel_charge: np.ndarray,
    cell_row: np.ndarray,
    cell_channel: np.ndarray,
    settings: ShadowSettings,
    *,
    finite: bool = False,
    measured: bool = False,
    own: np.ndarray | None = None,
    **kernel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The shadows of cells ``(rows[cell_row], cell_channel)`` of one window
    group (scans ``rows``, channels ``channel_mz`` at ``channel_charge``).
    Returns, for each such cell with a hit, its position in the cells given,
    its count, mean intensity and hit mask.

    Each cell's positions are looked for in its own scan only: a binary
    search per position in the scan's points (sorted by m/z), for the points
    within ``settings.tolerance_ppm`` by the rule of ``AnyWithin`` (``q −
    half <= a <= q + half``, ``half`` from ``core.signal.tolerance_window``,
    as both kernels have it), the most intense of them taken by ``fmax`` (a
    NaN intensity never wins). So the work is the cells' positions, never
    the chunk's scans times its channels. A position on the cell's ion's own
    isotopes (``own``, per cell, :func:`own_positions`) is never a hit. A
    point of non-finite m/z is never
    a hit; ``finite`` says the caller has dropped them (a sweep's blocks
    have none), so the group's points are not looked over again for each
    call. Under ``settings.measured`` a point whose intensity is not finite
    and above 0 is no hit either; ``measured`` says the caller has dropped
    those too (:func:`measured_points`). Of ``kernel``, ``max_elements``
    bounds the points gathered at once for the most intense of each position
    (:func:`_interval_max`; the Claude review of §1.5: the caller's budget
    did not reach it), the rest not needed: the rows are the kernels'."""
    from constellation.massspec.sweep.kernel import _finite_points, _half

    none = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64), np.empty(0, np.int64))
    if cell_row.size == 0:
        return none
    if settings.measured and not measured:
        compact = measured_points(points_mz, points_intensity, offsets, rows)
    elif not (finite or measured):
        compact = _finite_points(points_mz, points_intensity, offsets, rows)
    else:
        compact = None
    if compact is not None:
        points_mz, points_intensity, offsets, rows = compact[:4]
    pos = positions(channel_mz[cell_channel], channel_charge[cell_channel], settings)
    n_cells, k = pos.shape
    q = pos.ravel()
    scan = np.repeat(rows[cell_row], k)
    half = _half(q, settings.tolerance_ppm, "ppm")
    start, end = offsets[scan], offsets[scan + 1]
    a = _segment_search(points_mz, start, end, q - half, right=False)
    b = _segment_search(points_mz, start, end, q + half, right=True)
    n = b - a
    hit = n > 0
    if own is not None and settings.count != "points":
        hit &= ~_bits(own, k).ravel()
    if not hit.any():
        return none
    if settings.count == "points":
        cell = np.flatnonzero(hit)
        return (cell, np.minimum(n[cell], settings.cap).astype(np.int64), np.full(cell.size, np.nan),
                np.zeros(cell.size, np.int64))  # fmt: skip
    top = np.zeros(q.size)
    at = np.flatnonzero(hit)
    top[at] = _interval_max(points_intensity, a[at], b[at],
                            budget=int(kernel.get("max_elements") or INTERVAL_POINTS))  # fmt: skip
    hit2, top2 = hit.reshape(n_cells, k), top.reshape(n_cells, k)
    count = hit2.sum(axis=1).astype(np.int64)
    cell = np.flatnonzero(count > 0)
    count = count[cell]
    intensity = np.where(hit2[cell], top2[cell], 0.0).sum(axis=1) / count
    hits = (hit2[cell].astype(np.int64) << np.arange(k, dtype=np.int64)[None, :]).sum(axis=1)
    return cell, count, intensity, hits


def measured_points(points_mz: np.ndarray, points_intensity: np.ndarray, offsets: np.ndarray, rows: np.ndarray):
    """The scans ``rows`` without their points of non-finite m/z or of an
    intensity that is not finite and above 0: (m/z, intensity, offsets,
    rows), the rows renumbered 0.. in the order given, or None when every
    point is kept. Kept points stay in their scan's order."""
    from constellation.massspec.sweep.kernel import _scan_points

    flat, row_of, _ = _scan_points(offsets, rows)
    inten = points_intensity[flat]
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(points_mz[flat]) & np.isfinite(inten) & (inten > 0)
    if keep.all():
        return None
    flat, row_of = flat[keep], row_of[keep]
    new_offsets = np.zeros(rows.size + 1, np.int64)
    np.cumsum(np.bincount(row_of, minlength=rows.size), out=new_offsets[1:])
    return points_mz[flat], points_intensity[flat], new_offsets, np.arange(rows.size, dtype=np.int64)


#: The most points :func:`_interval_max` gathers at once.
INTERVAL_POINTS = 1 << 20


def _interval_max(intensity: np.ndarray, start: np.ndarray, stop: np.ndarray, *,
                  budget: int = INTERVAL_POINTS) -> np.ndarray:  # fmt: skip
    """``fmax`` of ``intensity[start:stop]`` for each (nonempty) interval:
    each distinct interval once, and their points gathered a bounded batch
    at a time. Until Codex's fourth review of §1.5 every position's points
    were gathered together, and N channels sharing one m/z in a scan of N
    points within the tolerance of their one hit position gathered N²
    (69 MB at N = 2,000, for N rows of output)."""
    from constellation.massspec.sweep.schedule import order_by, ragged_arange

    start, stop = np.asarray(start, np.int64), np.asarray(stop, np.int64)
    if start.size == 0:
        return np.empty(0, np.float64)
    by = order_by(start, stop)
    s, e = start[by], stop[by]
    new = np.r_[True, (s[1:] != s[:-1]) | (e[1:] != e[:-1])]
    first = np.flatnonzero(new)
    which = np.empty(start.size, np.int64)
    which[by] = np.cumsum(new) - 1
    us, un = s[first], e[first] - s[first]
    values = np.asarray(intensity, np.float64)
    tops = np.empty(us.size, np.float64)
    ends = np.cumsum(un)
    i = 0
    while i < us.size:
        done = int(ends[i - 1]) if i else 0
        j = max(int(np.searchsorted(ends, done + budget, side="right")), i + 1)
        gathered = values[ragged_arange(us[i:j], un[i:j])]
        tops[i:j] = np.fmax.reduceat(gathered, np.r_[0, np.cumsum(un[i:j])[:-1]])
        i = j
    return tops[which]


def _segment_search(values: np.ndarray, start: np.ndarray, end: np.ndarray, target: np.ndarray, *,
                    right: bool) -> np.ndarray:  # fmt: skip
    """For each target, the first index in ``values[start:end]`` (sorted)
    whose value is ``>= target`` (``right``: ``> target``), as
    ``searchsorted`` would give it within that segment: a vectorised binary
    search, one step for every target at once."""
    lo, hi = start.astype(np.int64).copy(), end.astype(np.int64).copy()
    last = max(values.size - 1, 0)
    while True:
        active = lo < hi
        if not active.any():
            return lo
        mid = (lo + hi) >> 1
        v = values[np.minimum(mid, last)] if values.size else np.zeros(mid.size)
        go = (v <= target) if right else (v < target)
        go &= active
        lo = np.where(go, mid + 1, lo)
        hi = np.where(active & ~go, mid, hi)
