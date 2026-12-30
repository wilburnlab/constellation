"""Channels: the m/z values a query expects signal at, at every MS level.

One generator for every consumer that needs a peptide's theoretical ions
as signal to look for: the sweep's queries (``massspec.sweep``), the mass
index's extraction (``quant.chromatogram``, Mode B) and spectrum
annotation (``spectra.annotate``). Until 2026-11-07 each built its own,
with its own defaults.

A *channel* is one m/z with what it is: an isotope of the precursor at a
charge (matched in MS1 scans), or a fragment ion (ion type, bond position,
fragment charge, neutral loss; matched in MS2 and higher). Channels are
held per query in compressed-row form (:class:`Channels`), so nothing
exists per channel as a Python object. The same contract serves every
level; a per-level choice of what is matched (reporter ions in MS3, say)
is where it would extend.

**Abundance**, one convention at every level: a channel's share of its
group's whole modelled distribution, computed before any selection, so
choosing the top N never changes a value. The group is the precursor at
one charge for isotopes (its share of the full isotope envelope, from its
elemental composition, labels included), and the query for fragments.
``0`` means modelled and predicted absent; ``NaN`` means not modelled.
Where fragment abundance comes from is the caller's choice
(:class:`FragmentAbundance`): :data:`UNMODELLED` (NaN), :class:`Uniform`
(equal intensity for every ion of the series asked, the assumption of the
classic pre-Prosit DDA scores), or a library's predicted or observed
intensities (``massspec.library.fragment_abundance``).

**Fragment isotopes** (``ChannelSettings.fragment_isotopes``, 1 by
default): with n > 1 each fragment channel the selection keeps is followed
by its isotopes 1..n−1 (:func:`with_fragment_isotopes`), one ion and one
evidence key, abundance NaN: their model is the joint fragment envelope
(``peptide.fragment_envelope``), not a share of the ladder.

**Top N** keeps a group's N most abundant channels, in their own order:
the most abundant isotopes (which for a heavy peptide need not include
M+0), or a library's most intense fragments (EncyclopeDIA traces 10). It
needs abundances that rank: refused for unmodelled or uniform fragments.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Protocol

import numpy as np

from constellation.core.chem.modifications import UNIMOD, ModVocab
from constellation.core.sequence.proforma import Peptidoform, format_proforma
from constellation.core.sequence.protein import ImpossibleCompositionError
from constellation.core.stats.units import ISOTOPE_MASS_DIFF
from constellation.massspec.peptide.envelope import neutral_envelopes
from constellation.massspec.peptide.ions import IonType, LadderArrays, fragment_ladder_arrays_batch
from constellation.massspec.peptide.mz import PROTON_MASS

__all__ = [
    "ISOTOPES",
    "FRAGMENTS",
    "ChannelSettings",
    "Channels",
    "CandidateIons",
    "FragmentAbundance",
    "Unmodelled",
    "UNMODELLED",
    "Uniform",
    "isotope_channels",
    "fragment_channels",
    "with_fragment_isotopes",
    "check_fragment_isotopes",
    "select_top",
    "concat_channels",
]

#: Channel kinds: precursor isotopes are matched in MS1 scans, fragments in the rest.
ISOTOPES = 1
FRAGMENTS = 2

#: Envelope peaks computed when the most abundant isotopes are chosen: wide
#: enough that the envelope's maximum and its neighbours are among them for
#: peptides of up to some 10 kDa.
_TOP_ISOTOPE_WIDTH = 16
#: The largest MS1 isotope and precursor charge a channel stores (int8).
_INT8_MAX = 127


@dataclass(frozen=True)
class ChannelSettings:
    """Which channels a query is matched at: the isotopes and charges of its
    precursor in MS1, the fragment ions in MS2."""

    n_isotopes: int = 3
    #: Isotope offsets to use instead of ``range(n_isotopes)``. Negative
    #: offsets (M−1, M−2) are for labelled peptides, whose incomplete
    #: labelling puts intensity below the fully labelled mass.
    isotope_offsets: tuple[int, ...] | None = None
    #: Keep each precursor's N most abundant isotopes (from its envelope)
    #: instead of ``n_isotopes`` / ``isotope_offsets``.
    top_isotopes: int | None = None
    #: Charges to look for every target at in MS1, for the evidence of an
    #: analyte across its charge states (a peptide's precursors then share
    #: their MS1 channels). None (the default) is each target's own charge
    #: (PI, 2026-11-07; until then (1, 4) was the default for every target).
    charge_range: tuple[int, int] | None = None
    #: The charges a target with no charge of its own is looked for at in
    #: MS1, when ``charge_range`` is not given.
    fallback_charge_range: tuple[int, int] = (1, 4)
    ion_types: tuple[IonType, ...] = (IonType.B, IonType.Y)
    #: Fragment charges run to ``max(1, min(max_fragment_charge, z −
    #: fragment_charge_below_precursor))`` for a precursor of charge z
    #: (to ``max_fragment_charge`` where there is no precursor charge).
    max_fragment_charge: int = 2
    fragment_charge_below_precursor: int = 0
    neutral_losses: tuple[str, ...] | None = None
    #: Keep each query's N most abundant fragment ions (needs abundances
    #: that rank: a library's).
    top_fragments: int | None = None
    #: No fragment channel below this m/z (Th), and none within this many Th
    #: of the query's precursor m/z: applied before ``top_fragments``, so the
    #: top N are chosen among the rest (EncyclopeDIA leaves out the precursor
    #: ± 10 Th in its XCorr). None makes every channel (added 2026-11-11,
    #: review of 2026-11-10, D11).
    min_fragment_mz: float | None = None
    precursor_exclusion_th: float | None = None
    #: Isotopes of each fragment ion to look for: 1 (the default) is its
    #: monoisotopic channel alone. With n > 1, every fragment channel the
    #: selection keeps (``min_fragment_mz``, ``precursor_exclusion_th``,
    #: the acquired range and ``top_fragments``, all decided on the
    #: monoisotopic ion) is followed by channels for its isotopes 1..n−1
    #: (ladder-evidence §1.3), which the selection does not see.
    fragment_isotopes: int = 1

    def __repr__(self) -> str:
        # The dataclass's own, less ``fragment_isotopes`` at its default, so
        # that a key or record made from the repr of settings without
        # fragment isotopes is the same as before them.
        shown = [f for f in fields(self) if f.repr and not (f.name == "fragment_isotopes" and self.fragment_isotopes == 1)]
        return f"{type(self).__qualname__}({', '.join(f'{f.name}={getattr(self, f.name)!r}' for f in shown)})"

    @classmethod
    def for_scoring(cls) -> ChannelSettings:
        """The channels a scorer sees (review of 2026-11-10, D11): fragment
        charges below the precursor's (EncyclopeDIA's rule), no fragment
        below 200 Th or within ± 10 Th of the precursor, a library's 10 most
        abundant fragments, and the isotopes M−1 to M+2 at MS1 (M−1 for the
        isotope dot). The dataclass's own defaults are unchanged."""
        return cls(
            isotope_offsets=(-1, 0, 1, 2),
            fragment_charge_below_precursor=1,
            min_fragment_mz=200.0,
            precursor_exclusion_th=10.0,
            top_fragments=10,
        )

    @classmethod
    def for_ladder(cls, n_isotopes: int = 6) -> ChannelSettings:
        """The channels the ladder scorer sees (ladder-evidence plan §3.6):
        every b and y ion, no losses, fragment charges 1..min(2, max(1,
        z − 1)) (the prototype's), no m/z floor, no precursor exclusion, no
        top N; and at MS1, for the co-isolation share, the isotopes M+0 to
        M+``n_isotopes − 1``, enough to give a channel to every isotope a
        window transmits a share of (the share is incomplete otherwise)."""
        return cls(
            n_isotopes=n_isotopes,
            ion_types=(IonType.B, IonType.Y),
            max_fragment_charge=2,
            fragment_charge_below_precursor=1,
        )

    def __post_init__(self) -> None:
        if self.isotope_offsets is not None and self.top_isotopes is not None:
            raise ValueError("give isotope_offsets or top_isotopes, not both")
        if self.top_isotopes is None and self.offsets() == ():
            raise ValueError(
                "the isotope selection is empty (n_isotopes < 1 or no isotope_offsets): MS1 would have no "
                "channels; leave level 1 out of the levels instead"
            )
        for name in ("top_isotopes", "top_fragments"):
            value = getattr(self, name)
            if value is not None and int(value) < 1:
                raise ValueError(f"{name} must be >= 1; got {value}")
        for name in ("charge_range", "fallback_charge_range"):
            value = getattr(self, name)
            if value is not None and not (len(value) == 2 and 1 <= int(value[0]) <= int(value[1])):
                raise ValueError(f"{name} must be (low, high) with 1 <= low <= high; got {value!r}")
        if int(self.max_fragment_charge) < 1:
            raise ValueError(f"max_fragment_charge must be >= 1; got {self.max_fragment_charge}")
        if int(self.fragment_charge_below_precursor) < 0:
            raise ValueError("fragment_charge_below_precursor must be >= 0")
        for name in ("min_fragment_mz", "precursor_exclusion_th"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(float(value)) and float(value) >= 0):
                raise ValueError(f"{name} must be a finite m/z >= 0; got {value}")
        if not self.ion_types:
            raise ValueError("ion_types must name at least one ion series")
        # Each series once: (B, B, Y) made every b ion twice, which a plan
        # read back takes for an expanded plan rewritten by an older reader
        # (the Claude review of §1.3).
        if len({IonType(t) for t in self.ion_types}) != len(self.ion_types):
            raise ValueError(f"ion_types names a series more than once: {self.ion_types!r}")
        check_fragment_isotopes(self.fragment_isotopes)
        # Each loss once: ("H2O", "H2O") was compiled and verified, and a
        # duplicate stood in for a missing loss in the count that verifies
        # a plan's losses (Codex's review of §1.3, M1).
        if self.neutral_losses is not None and len(set(self.neutral_losses)) != len(self.neutral_losses):
            raise ValueError(f"neutral_losses names a loss more than once: {self.neutral_losses!r}")
        # What MS1 channels store in int8 (their isotope and precursor
        # charge): charge 128 was stored as −128 and offset 256 as 0, and the
        # plan verified, since its check regenerates the same narrowed values
        # (Codex's review of §1.3).
        for name in ("charge_range", "fallback_charge_range"):
            value = getattr(self, name)
            if value is not None and int(value[1]) > _INT8_MAX:
                raise ValueError(f"{name} must stay at or below charge {_INT8_MAX}, what a channel stores; got {value!r}")
        if self.isotope_offsets is not None and any(not -_INT8_MAX - 1 <= int(k) <= _INT8_MAX
                                                    for k in self.isotope_offsets):  # fmt: skip
            raise ValueError(f"isotope_offsets must lie in {-_INT8_MAX - 1}..{_INT8_MAX}, what a channel stores; got "
                             f"{self.isotope_offsets!r}")  # fmt: skip
        for name in ("n_isotopes", "top_isotopes"):
            value = getattr(self, name)
            if value is not None and int(value) > _INT8_MAX + 1:
                raise ValueError(f"{name} must be at most {_INT8_MAX + 1} (isotopes 0..{_INT8_MAX}, what a channel "
                                 f"stores); got {value}")  # fmt: skip

    def offsets(self) -> tuple[int, ...]:
        if self.isotope_offsets is not None:
            return tuple(sorted(set(int(k) for k in self.isotope_offsets)))
        return tuple(range(int(self.n_isotopes)))

    def fragment_charge_ceiling(self, precursor_charge: np.ndarray) -> np.ndarray:
        """The highest fragment charge for each precursor charge (< 1 for
        none)."""
        z = np.asarray(precursor_charge, dtype=np.int64)
        capped = np.maximum(1, np.minimum(int(self.max_fragment_charge), z - int(self.fragment_charge_below_precursor)))
        return np.where(z >= 1, capped, int(self.max_fragment_charge))

    def to_dict(self) -> dict:
        """The settings as plain data (JSON), for a plan written to disk.
        ``fragment_isotopes`` is there only when it is not 1, so a plan or a
        key over settings without fragment isotopes is the same bytes as
        before them."""
        out = {
            "n_isotopes": int(self.n_isotopes),
            "isotope_offsets": None if self.isotope_offsets is None else [int(k) for k in self.isotope_offsets],
            "top_isotopes": self.top_isotopes,
            "charge_range": None if self.charge_range is None else [int(z) for z in self.charge_range],
            "fallback_charge_range": [int(z) for z in self.fallback_charge_range],
            "ion_types": [IonType(t).name for t in self.ion_types],
            "max_fragment_charge": int(self.max_fragment_charge),
            "fragment_charge_below_precursor": int(self.fragment_charge_below_precursor),
            "neutral_losses": None if self.neutral_losses is None else list(self.neutral_losses),
            "top_fragments": self.top_fragments,
            "min_fragment_mz": None if self.min_fragment_mz is None else float(self.min_fragment_mz),
            "precursor_exclusion_th": None if self.precursor_exclusion_th is None else float(self.precursor_exclusion_th),
        }
        if int(self.fragment_isotopes) != 1:
            out["fragment_isotopes"] = int(self.fragment_isotopes)
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ChannelSettings:
        def pair(v):
            return None if v is None else (int(v[0]), int(v[1]))

        return cls(
            n_isotopes=int(d["n_isotopes"]),
            isotope_offsets=None if d["isotope_offsets"] is None else tuple(int(k) for k in d["isotope_offsets"]),
            top_isotopes=d.get("top_isotopes"),
            charge_range=pair(d["charge_range"]),
            fallback_charge_range=pair(d["fallback_charge_range"]),
            ion_types=tuple(IonType[name] for name in d["ion_types"]),
            max_fragment_charge=int(d["max_fragment_charge"]),
            fragment_charge_below_precursor=int(d.get("fragment_charge_below_precursor", 0)),
            neutral_losses=None if d["neutral_losses"] is None else tuple(d["neutral_losses"]),
            top_fragments=d.get("top_fragments"),
            # Absent from plans written before 2026-11-11: no such filter.
            min_fragment_mz=d.get("min_fragment_mz"),
            precursor_exclusion_th=d.get("precursor_exclusion_th"),
            # Absent: 1 (written only when it is not). Checked as written, not
            # coerced: int() made 2.5 into 2 and True into 1 (Codex's review).
            fragment_isotopes=check_fragment_isotopes(d.get("fragment_isotopes", 1)),
        )


class _Unbound:
    """What a set of channels or an envelope records as its ``source``
    until the first query plan it is part of stamps it: a value of its own,
    never None, so that ``replace(part, source=None)`` is refused rather
    than read as "not yet stamped" (the second Claude review of
    ladder-evidence §1.3, L-3: it let another plan's targets under a
    plan's channels and envelope again)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNBOUND_SOURCE"

    def __reduce__(self) -> str:
        return "UNBOUND_SOURCE"


#: A part's ``source`` before a query plan stamps it (:class:`_Unbound`).
UNBOUND_SOURCE = _Unbound()


def check_source(source) -> None:
    """Refuse a part's ``source`` that is neither :data:`UNBOUND_SOURCE`
    nor a digest array: None, which cleared a stamp."""
    if source is UNBOUND_SOURCE:
        return
    if source is None or not isinstance(source, np.ndarray):
        raise ValueError("a part's source is stamped by the query plan it is first part of and is never cleared or "
                         "given: compile the queries again rather than replacing their targets")  # fmt: skip


@dataclass(frozen=True)
class Channels:
    """One kind of channel for every query, in compressed-row form."""

    kind: int
    offsets: np.ndarray  # (n_queries + 1,) int64
    mz: np.ndarray  # float64
    precursor_charge: np.ndarray  # int8
    isotope: np.ndarray  # int8; isotopes only
    ion_type: np.ndarray  # int8 IonType value; fragments only
    position: np.ndarray  # int32; fragments only
    fragment_charge: np.ndarray  # int32; fragments only
    loss: np.ndarray  # int16: 0 for none, k for loss_ids[k - 1]; fragments only
    abundance: np.ndarray  # float32; share of the group's modelled whole, NaN where not modelled
    evidence_key: np.ndarray  # int32
    loss_ids: tuple[str, ...] = ()
    #: Each channel's own tolerance, in ``tolerance_unit``, where it is not
    #: the level's (a window channel's is its isolation window's half-width;
    #: ladder-evidence §1.5). None: the level's, for every channel.
    tolerance: np.ndarray | None = None
    tolerance_unit: str | None = None
    #: Per query, a digest of what its channels were computed from, set by
    #: the first query plan they are part of (``sweep.queries.QueryPlan``),
    #: which refuses them under other targets after; carried by
    #: :meth:`take`, :func:`concat_channels` and ``replace``.
    #: :data:`UNBOUND_SOURCE`: not yet part of one (None is refused).
    source: Any = field(default=UNBOUND_SOURCE, repr=False, compare=False)

    def __post_init__(self) -> None:
        check_source(self.source)
        if (self.tolerance is None) != (self.tolerance_unit is None):
            raise ValueError("a channel tolerance needs its unit, and a unit its tolerances")
        if self.tolerance is not None:
            if self.tolerance_unit not in ("ppm", "Da"):
                raise ValueError(f"a channel tolerance is in 'ppm' or 'Da', not {self.tolerance_unit!r}")
            tol = np.asarray(self.tolerance, np.float64)
            if tol.shape != self.mz.shape or not (np.isfinite(tol) & (tol >= 0)).all():
                raise ValueError("a channel tolerance is one finite, non-negative value per channel")
            object.__setattr__(self, "tolerance", tol)

    @property
    def n(self) -> int:
        return int(self.mz.size)

    def counts(self, queries: np.ndarray | None = None) -> np.ndarray:
        """Each query's count, or that of ``queries`` alone (their offsets
        subtracted, not the whole plan's diffed and indexed: Codex's
        re-review of §1.3 found that done for every window group)."""
        if queries is None:
            return np.diff(self.offsets)
        queries = _query_numbers(queries, self.offsets.size - 1)
        return self.offsets[queries + 1] - self.offsets[queries]

    def query_of(self) -> np.ndarray:
        """The query each channel belongs to."""
        return np.repeat(np.arange(self.offsets.size - 1, dtype=np.int64), self.counts())

    def ordinal(self) -> np.ndarray:
        """Each channel's position among its query's channels of this kind."""
        return np.arange(self.n, dtype=np.int64) - np.repeat(self.offsets[:-1], self.counts())

    def take(self, queries: np.ndarray) -> Channels:
        """The channels of ``queries`` (positions, in the order given), as
        queries 0, 1, ... of a new set."""
        queries = _query_numbers(queries, self.offsets.size - 1)
        counts = self.counts(queries)
        rows = _ragged(self.offsets[queries], counts)
        return replace(
            self,
            offsets=_offsets(counts),
            source=self.source if self.source is UNBOUND_SOURCE else self.source[queries],
            tolerance=None if self.tolerance is None else self.tolerance[rows],
            **{name: getattr(self, name)[rows] for name in _PER_CHANNEL},
        )


def _query_numbers(queries, n: int) -> np.ndarray:
    """``queries`` as query numbers of a set of ``n``: whole numbers in [0,
    n). ``counts([-1])`` gave −168, the offsets' last less their first (the
    Claude review of §1.3); before it, the last query's count."""
    from constellation.core.validate import integral_array

    return integral_array("query numbers", queries, lo=0, hi=n - 1)


#: The per-channel arrays of :class:`Channels`.
_PER_CHANNEL = ("mz", "precursor_charge", "isotope", "ion_type", "position", "fragment_charge", "loss", "abundance",
                "evidence_key")  # fmt: skip


def concat_channels(parts: Sequence[Channels]) -> Channels:
    """Several sets of channels of one kind as one, queries in the order
    given; loss ids are united in order of first appearance."""
    parts = list(parts)
    if not parts:
        raise ValueError("no channels to join")
    kinds = {c.kind for c in parts}
    if len(kinds) != 1:
        raise ValueError(f"channels of several kinds: {sorted(kinds)}")
    loss_ids = tuple(dict.fromkeys(name for c in parts for name in c.loss_ids))
    losses = []
    for c in parts:
        remap = np.array([0] + [loss_ids.index(name) + 1 for name in c.loss_ids], dtype=np.int16)
        losses.append(remap[c.loss.astype(np.int64)])
    counts = np.concatenate([c.counts() for c in parts])
    units = {c.tolerance_unit for c in parts}
    if len(units) != 1:
        raise ValueError(f"channels with tolerances of their own and without, or in several units: {units}")
    sources = [c.source for c in parts]
    bound = [x is not UNBOUND_SOURCE for x in sources]
    if any(bound) and not all(bound):
        raise ValueError("channels stamped by a query plan joined with channels not yet stamped: compile them "
                         "together")  # fmt: skip
    return replace(
        parts[0],
        source=np.concatenate(sources) if all(bound) else UNBOUND_SOURCE,
        tolerance=None if parts[0].tolerance is None else np.concatenate([c.tolerance for c in parts]),
        offsets=_offsets(counts),
        loss_ids=loss_ids,
        loss=np.concatenate(losses).astype(np.int16) if losses else parts[0].loss,
        **{name: np.concatenate([getattr(c, name) for c in parts]) for name in _PER_CHANNEL if name != "loss"},
    )


def _ragged(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    ends = np.cumsum(counts)
    return np.arange(total, dtype=np.int64) + np.repeat(np.asarray(starts, dtype=np.int64) - (ends - counts), counts)


def _offsets(counts: np.ndarray) -> np.ndarray:
    out = np.zeros(counts.size + 1, dtype=np.int64)
    np.cumsum(counts, out=out[1:])
    return out


def select_top(group: np.ndarray, abundance: np.ndarray, n: int) -> np.ndarray:
    """Which rows to keep: each group's ``n`` most abundant (NaN last,
    ties in row order), as a boolean mask in row order. ``group`` is
    non-decreasing (rows grouped)."""
    key = np.where(np.isnan(abundance), -np.inf, abundance)
    # lexsort is stable, so ties stay in row order without a third key.
    order = np.lexsort((-key, group))
    g = group[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if g.size else np.empty(0, np.int64)
    rank = np.arange(g.size) - np.repeat(starts, np.diff(np.r_[starts, g.size]))
    keep = np.zeros(group.size, dtype=bool)
    keep[order[rank < int(n)]] = True
    return keep


# ── isotopes ──────────────────────────────────────────────────────────


def isotope_channels(
    peptidoforms: Sequence[Peptidoform],
    peptide: np.ndarray,
    charge: np.ndarray,
    precursor_mz: np.ndarray,
    settings: ChannelSettings,
    *,
    target_ids: Sequence[Any] | None = None,
    vocab: ModVocab = UNIMOD,
) -> Channels:
    """Each query's precursor isotopes: for a query with a peptide
    (``peptide[q]`` an index into ``peptidoforms``, -1 for none), its
    envelope at its own charge (``charge[q]``, -1 for none), or at each
    charge of ``settings.charge_range``, or of ``fallback_charge_range``
    for a query without one; for a bare m/z (``precursor_mz[q]``), isotopes
    spaced off it (only M+0 without a charge). ``target_ids`` name queries
    in errors; modifications are read from ``vocab``.

    The m/z are the binned envelope's, value for value what
    :func:`~constellation.massspec.peptide.envelope.peptide_envelope`
    gives at each charge; abundance is each isotope's share of the full
    envelope (NaN for a bare m/z, and for an offset below M+0)."""
    peptide = np.asarray(peptide, dtype=np.int64)
    charge = np.asarray(charge, dtype=np.int64)
    precursor_mz = np.asarray(precursor_mz, dtype=np.float64)
    n = peptide.size
    ids = list(target_ids) if target_ids is not None else list(range(n))
    has_seq = peptide >= 0
    bare = ~has_seq
    missing = np.flatnonzero(bare & np.isnan(precursor_mz))
    if missing.size:
        raise ValueError(f"target {ids[int(missing[0])]}: needs modified_sequence or precursor_mz")

    top = settings.top_isotopes
    offsets_k = np.array(settings.offsets() if top is None else range(int(top)), dtype=np.int64)
    width = max(int(offsets_k.max()) + 1, 1) if top is None else max(_TOP_ISOTOPE_WIDTH, int(top))

    # Which charges each sequence query is looked for at.
    if settings.charge_range is not None:
        lo, hi = settings.charge_range
        per = np.full(n, hi - lo + 1, dtype=np.int64)
        first = np.full(n, lo, dtype=np.int64)
    else:
        own = charge >= 1
        lo, hi = settings.fallback_charge_range
        per = np.where(own, 1, hi - lo + 1).astype(np.int64)
        first = np.where(own, charge, lo).astype(np.int64)
    per = np.where(has_seq, per, 0)
    pair_query = np.repeat(np.arange(n, dtype=np.int64), per)
    pair_z = np.repeat(first, per) + _ragged(np.zeros(n, np.int64), per)
    pair_peptide = peptide[pair_query]

    # One envelope per distinct peptide, all at once, put at each of its charges.
    used = np.unique(pair_peptide)
    masses, shares = neutral_envelopes([peptidoforms[p] for p in used.tolist()], n_peaks=width, vocab=vocab)
    env = np.searchsorted(used, pair_peptide)
    z = pair_z.astype(np.float64)
    # (mass + z·proton) / z, the envelope_mz arithmetic, elementwise.
    mz_all = (masses[env] + (pair_z * PROTON_MASS)[:, None]) / z[:, None]

    if top is None:
        k = np.broadcast_to(offsets_k, (pair_z.size, offsets_k.size))
        inside = (k >= 0) & (k < width)
        kk = np.clip(k, 0, width - 1)
        rows = np.arange(pair_z.size)[:, None]
        mz = np.where(inside, mz_all[rows, kk], mz_all[:, :1] + (k * ISOTOPE_MASS_DIFF) / z[:, None])
        ab = np.where(inside, shares[env][rows, kk], np.nan)
        seq_k = k
    else:
        # The N most abundant envelope bins of each (precursor, charge),
        # in isotope order.
        order = np.argsort(-shares[env], axis=1, kind="stable")[:, : int(top)]
        seq_k = np.sort(order, axis=1)
        rows = np.arange(pair_z.size)[:, None]
        mz = mz_all[rows, seq_k]
        ab = shares[env][rows, seq_k]
    nk = seq_k.shape[1]
    seq_query = np.repeat(pair_query, nk)
    seq_mz = mz.reshape(-1)
    seq_z = np.repeat(pair_z, nk)
    seq_iso = np.asarray(seq_k).reshape(-1)
    seq_ab = ab.reshape(-1)

    # Bare m/z: isotopes spaced off it, M+0 only without a charge.
    bare_q = np.flatnonzero(bare)
    with_z = charge[bare_q] >= 1
    bare_ks = offsets_k if top is None else np.arange(int(top), dtype=np.int64)
    nb = np.where(with_z, bare_ks.size, 1).astype(np.int64)
    b_query = np.repeat(bare_q, nb)
    b_ordinal = _ragged(np.zeros(bare_q.size, np.int64), nb)
    b_k = np.where(np.repeat(with_z, nb), bare_ks[np.minimum(b_ordinal, bare_ks.size - 1)], 0)
    b_z = np.repeat(np.where(with_z, charge[bare_q], 1), nb)
    b_mz = precursor_mz[b_query] + (b_k * ISOTOPE_MASS_DIFF) / b_z

    query = np.concatenate([seq_query, b_query])
    order = np.argsort(query, kind="stable")
    isotope = np.concatenate([seq_iso, b_k])[order].astype(np.int8)
    total = order.size
    return Channels(
        kind=ISOTOPES,
        offsets=_offsets(np.bincount(query, minlength=n).astype(np.int64)),
        mz=np.concatenate([seq_mz, b_mz])[order].astype(np.float64),
        precursor_charge=np.concatenate([seq_z, b_z])[order].astype(np.int8),
        isotope=isotope,
        ion_type=np.full(total, -1, np.int8),
        position=np.full(total, -1, np.int32),
        fragment_charge=np.full(total, -1, np.int32),
        loss=np.zeros(total, np.int16),
        abundance=np.concatenate([seq_ab, np.full(b_mz.size, np.nan)])[order].astype(np.float32),
        evidence_key=isotope.astype(np.int32),
    )


# ── fragments ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CandidateIons:
    """Every fragment ion the settings allow for each query, before any
    selection: what a :class:`FragmentAbundance` scores. Per query:
    ``key`` (the id a source looks abundances up by, such as the
    precursor id; -1 for none), ``precursor_charge`` and the peptide's
    ``length``; per ion, compressed by query like :class:`Channels`."""

    offsets: np.ndarray
    key: np.ndarray
    precursor_charge: np.ndarray
    length: np.ndarray
    ion_type: np.ndarray
    position: np.ndarray
    fragment_charge: np.ndarray
    loss: np.ndarray
    mz: np.ndarray
    loss_ids: tuple[str, ...]
    #: The settings the candidates were made under: the ion series asked
    #: (IonType values) and, per query, its highest fragment charge.
    ion_types: tuple[int, ...] = ()
    charge_ceiling: np.ndarray | None = None

    def query_of(self) -> np.ndarray:
        return np.repeat(np.arange(self.offsets.size - 1, dtype=np.int64), np.diff(self.offsets))


class FragmentAbundance(Protocol):
    """Where fragment abundances come from. ``ranks`` says whether they
    say which ions are more intense (so top-N can select on them);
    ``model_losses`` the neutral losses whose ions the source itself names
    (which get channels whatever the loss rules say); ``abundance`` one
    value per candidate ion (float, NaN where not modelled);
    ``describe`` what it is, for a plan's metadata."""

    ranks: bool

    def model_losses(self) -> tuple[str, ...]: ...

    def abundance(self, ions: CandidateIons) -> np.ndarray: ...

    def describe(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Unmodelled:
    """No abundance: NaN for every ion (what every fragment channel had
    until 2026-11-07)."""

    ranks: bool = False

    def model_losses(self) -> tuple[str, ...]:
        return ()

    def abundance(self, ions: CandidateIons) -> np.ndarray:
        return np.full(ions.mz.size, np.nan)

    def describe(self) -> dict[str, Any]:
        return {"source": "unmodelled"}


UNMODELLED = Unmodelled()


@dataclass(frozen=True)
class Uniform:
    """Equal intensity for every ion of the series asked for, at every
    charge, with and without its losses: the assumption of the classic
    pre-Prosit DDA scores. Optional weights per ion type, per fragment
    charge and for a neutral loss (SEQUEST, for instance, weighs a-ions
    and losses below b and y). Each query's abundances are shares of its
    whole ladder (they sum to 1). They do not rank ions, so top-N cannot
    select on them."""

    ion_type_weights: Mapping[IonType, float] | None = None
    charge_weights: Mapping[int, float] | None = None
    loss_weight: float = 1.0
    ranks: bool = field(default=False, init=False)

    def model_losses(self) -> tuple[str, ...]:
        return ()

    def abundance(self, ions: CandidateIons) -> np.ndarray:
        w = np.ones(ions.mz.size)
        if self.ion_type_weights:
            table = np.ones(max(int(t) for t in IonType) + 1)
            for t, v in self.ion_type_weights.items():
                table[int(t)] = float(v)
            w = w * table[ions.ion_type.astype(np.int64)]
        if self.charge_weights:
            top = int(ions.fragment_charge.max()) + 1 if ions.fragment_charge.size else 1
            table = np.ones(max(top, max(self.charge_weights) + 1))
            for z, v in self.charge_weights.items():
                table[int(z)] = float(v)
            w = w * table[ions.fragment_charge.astype(np.int64)]
        w = np.where(ions.loss > 0, w * float(self.loss_weight), w)
        q = ions.query_of()
        total = np.bincount(q, weights=w, minlength=ions.offsets.size - 1)
        return w / np.where(total[q] > 0, total[q], 1.0)

    def describe(self) -> dict[str, Any]:
        return {
            "source": "uniform",
            "ion_type_weights": None if not self.ion_type_weights
            else {IonType(t).name: float(v) for t, v in self.ion_type_weights.items()},
            "charge_weights": None if not self.charge_weights
            else {str(z): float(v) for z, v in self.charge_weights.items()},
            "loss_weight": float(self.loss_weight),
        }


def fragment_channels(
    peptidoforms: Sequence[Peptidoform],
    peptide: np.ndarray,
    charge: np.ndarray,
    settings: ChannelSettings,
    abundance: FragmentAbundance = UNMODELLED,
    *,
    key: np.ndarray | None = None,
    target_ids: Sequence[Any] | None = None,
    vocab: ModVocab = UNIMOD,
    precursor_mz: np.ndarray | None = None,
    acquired: tuple[np.ndarray, np.ndarray] | None = None,
    decoy: np.ndarray | None = None,
) -> Channels:
    """Each query's fragment ions: for a query with a peptide
    (``peptide[q]`` into ``peptidoforms``, -1 for none), its ladder of the
    settings' ion types and losses, at fragment charges up to the ceiling
    for its precursor charge (``charge[q]``; -1 for no cap but
    ``max_fragment_charge``). One ladder per distinct peptide. Abundance
    from ``abundance`` (looked up by ``key[q]``, such as the precursor
    id), computed over every candidate ion; then no channel is made for
    an ion below ``settings.min_fragment_mz``, within
    ``settings.precursor_exclusion_th`` of the query's ``precursor_mz[q]``,
    or outside the m/z range its MS2 scans acquire (``acquired``: per query
    ``(lower, upper)``, ±inf where unknown); and with
    ``settings.top_fragments`` only each query's most abundant of the rest,
    in ladder order. Until 2026-11-11 the top N were chosen among every
    ion, 42 % of a GPF run's queries losing a channel of their top 10 to
    m/z never acquired (review of 2026-11-10, C6). Ladder order is
    position, then ion type as given, then charge, then no loss before
    each loss. Modifications are read from ``vocab``.

    An abundance source with a ``report`` gets the counts: ions not made,
    by reason (``not_made``), and the queries with no fragment of positive
    abundance (``no_positive_fragment``), split into targets and decoys by
    ``decoy`` beside how many of each had candidates
    (``fragment_queries_targets`` / ``_decoys``)."""
    peptide = np.asarray(peptide, dtype=np.int64)
    charge = np.asarray(charge, dtype=np.int64)
    n = peptide.size
    ids = list(target_ids) if target_ids is not None else list(range(n))
    top = settings.top_fragments
    if top is not None and not abundance.ranks:
        raise ValueError(
            f"top_fragments needs abundances that rank ions (a fragment library); {abundance.describe()['source']} "
            f"abundances do not"
        )
    used = np.unique(peptide[peptide >= 0])
    peptides = [peptidoforms[p] for p in used.tolist()]
    try:
        ladder = fragment_ladder_arrays_batch(
            peptides,
            ion_types=settings.ion_types,
            max_fragment_charge=settings.max_fragment_charge,
            neutral_losses=settings.neutral_losses,
            vocab=vocab,
            _what="fragment channels",
        )
    except ImpossibleCompositionError as exc:
        # The ladder names its own row, an index into the distinct peptides
        # used; the caller's is an index into peptidoforms (the third Claude
        # review of ladder-evidence §2, science F8). The row is the
        # exception's, and its name the one after the form: until the fourth
        # Claude review of §2 the first "(item i)" of the message was
        # rewritten, an INFO note's among them (boundaries F8).
        item = getattr(exc, "item", None)
        if item is None:
            raise
        head, tag = format_proforma(peptides[item]), f" (item {item})"
        message = str(exc)
        if message.startswith(head + tag):
            message = f"{head} (peptidoforms[{int(used[item])}]){message[len(head) + len(tag):]}"
        raise ImpossibleCompositionError(message) from exc
    model = tuple(dict.fromkeys(abundance.model_losses()))
    if model and peptides:
        ladder = _with_model_losses(peptides, ladder, settings, model, vocab=vocab)
    lengths_used = np.fromiter((len(peptidoforms[p].sequence) for p in used.tolist()), np.int64, used.size)
    has = peptide >= 0
    which = np.where(has, np.searchsorted(used, np.where(has, peptide, used[0] if used.size else 0)), 0)
    starts = np.where(has, ladder.offsets[which] if used.size else 0, 0)
    sizes = np.where(has, (ladder.offsets[which + 1] - ladder.offsets[which]) if used.size else 0, 0)
    take = _ragged(starts, sizes)
    row_query = np.repeat(np.arange(n, dtype=np.int64), sizes)
    ceiling = settings.fragment_charge_ceiling(charge)
    keep = ladder.charge[take] <= ceiling[row_query]
    take, row_query = take[keep], row_query[keep]
    counts = np.bincount(row_query, minlength=n).astype(np.int64)
    offsets = _offsets(counts)
    ions = CandidateIons(
        offsets=offsets,
        key=np.full(n, -1, np.int64) if key is None else np.asarray(key, dtype=np.int64),
        precursor_charge=charge,
        length=np.where(has, lengths_used[which] if used.size else 0, 0),
        ion_type=ladder.ion_type[take],
        position=ladder.position[take],
        fragment_charge=ladder.charge[take],
        loss=ladder.loss[take],
        mz=ladder.mz[take],
        loss_ids=ladder.loss_ids,
        ion_types=tuple(int(t) for t in settings.ion_types),
        charge_ceiling=ceiling,
    )
    values = np.asarray(abundance.abundance(ions), dtype=np.float64)
    report = getattr(abundance, "report", None)
    report = report if isinstance(report, dict) else None

    # Which candidates become channels: abundances are computed over every
    # candidate first, so leaving an ion out changes no other's share.
    mz = ladder.mz[take]
    made = np.ones(take.size, dtype=bool)
    not_made: dict[str, int] = {}
    reasons = []
    if settings.min_fragment_mz is not None:
        reasons.append(("below_min_fragment_mz", mz < float(settings.min_fragment_mz)))
    if settings.precursor_exclusion_th is not None and precursor_mz is not None:
        pmz = np.asarray(precursor_mz, dtype=np.float64)[row_query]
        reasons.append(("near_precursor", np.abs(mz - pmz) <= float(settings.precursor_exclusion_th)))
    if acquired is not None:
        lo, hi = (np.asarray(a, dtype=np.float64)[row_query] for a in acquired)
        reasons.append(("not_acquired", (mz < lo) | (mz > hi)))
    for reason, out in reasons:
        not_made[reason] = int((made & out).sum())
        made &= ~out

    # A precursor with no fragment of positive abundance (a source's NaN or
    # 0 for every ion) is counted, by target and decoy; under top-N it keeps
    # no fragment channel. Until 2026-11-09 one such precursor aborted the
    # compile, and the full human space holds about 20.
    has_candidates = counts > 0
    positive = np.bincount(row_query[values > 0], minlength=n) > 0
    empty = np.flatnonzero(has_candidates & ~positive)
    if top is not None:
        sub = np.flatnonzero(made)
        chosen = select_top(row_query[sub], values[sub], int(top)) & (values[sub] > 0)
        keep = np.zeros(made.size, dtype=bool)
        keep[sub[chosen]] = True
    else:
        keep = made
    if report is not None and abundance.ranks:
        is_decoy = np.zeros(n, bool) if decoy is None else np.asarray(decoy, dtype=bool)
        report["no_positive_fragment"] = int(empty.size)
        report["no_positive_fragment_examples"] = [ids[int(i)] for i in empty[:5]]
        report["no_positive_fragment_targets"] = int((~is_decoy[empty]).sum())
        report["no_positive_fragment_decoys"] = int(is_decoy[empty].sum())
        report["fragment_queries_targets"] = int((has_candidates & ~is_decoy).sum())
        report["fragment_queries_decoys"] = int((has_candidates & is_decoy).sum())
        # Queries with a fragment of positive abundance, none of them left.
        report["no_fragment_made"] = int((positive & (np.bincount(row_query[keep], minlength=n) == 0)).sum())
    if report is not None and not_made:
        report["not_made"] = not_made
    if not keep.all():
        take, row_query, values = take[keep], row_query[keep], values[keep]
        counts = np.bincount(row_query, minlength=n).astype(np.int64)
        offsets = _offsets(counts)
    ion_type = ladder.ion_type[take]
    position = ladder.position[take]
    # Rank of (ion type, position) within each query: one fragment ion seen
    # at two charges or with a loss is one piece of evidence.
    ion = (row_query << 24) | (ion_type.astype(np.int64) << 16) | position.astype(np.int64)
    distinct, rank = np.unique(ion, return_inverse=True)
    first = np.searchsorted(distinct, np.arange(n, dtype=np.int64) << 24)
    evidence = (rank - first[row_query]).astype(np.int32)
    channels = Channels(
        kind=FRAGMENTS,
        offsets=offsets,
        mz=ladder.mz[take],
        precursor_charge=np.repeat(charge.astype(np.int8), counts),
        isotope=np.zeros(take.size, np.int8),
        ion_type=ion_type,
        position=position,
        fragment_charge=ladder.charge[take],
        loss=ladder.loss[take],
        abundance=values.astype(np.float32),
        evidence_key=evidence,
        loss_ids=ladder.loss_ids,
    )
    defects = None
    if settings.fragment_isotopes > 1:
        from constellation.massspec.peptide.fragment_envelope import isotope_defects

        defects = isotope_defects(peptidoforms, peptide[row_query], ion_type, position, ladder.loss[take],
                                  settings.fragment_isotopes, vocab=vocab)  # fmt: skip
    return with_fragment_isotopes(channels, settings.fragment_isotopes, defects=defects)


def check_fragment_isotopes(n: Any) -> int:
    """``n`` as a number of fragment isotopes: an integer (not a bool, not a
    float, however whole) from 1 to 127, the int8 an isotope is stored as;
    one rule for the settings, their JSON and :func:`with_fragment_isotopes`."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= int(n) <= 127:
        raise ValueError(f"fragment_isotopes must be an integer from 1 to 127; got {n!r}")
    return int(n)


def with_fragment_isotopes(channels: Channels, n: int, *, defects: np.ndarray | None = None) -> Channels:
    """``channels`` (fragments, monoisotopic) with each followed by its
    isotopes 1..n−1 (ladder-evidence §1.3): at m/z + (i·``ISOTOPE_MASS_DIFF``
    + ``defects[c, i]``) / z_f, where ``defects`` (``(channels.n, n)``, Da)
    is where each isotope's bin sits off the ¹³C − ¹²C spacing
    (``peptide.fragment_envelope.isotope_defects``, which
    :func:`fragment_channels` gives; None: on the spacing, at which the MS1
    isotope channels are placed), ``isotope`` i, the same ion type, position,
    charge, loss and ``evidence_key`` (one ion is one piece of evidence,
    whichever of its isotopes is seen), and abundance NaN (the joint
    fragment envelope, ``peptide.fragment_envelope``, is their model, not
    the channel's abundance). ``n == 1`` gives ``channels`` itself; ``n``
    is checked as ``ChannelSettings.fragment_isotopes`` is (1 to 127: an
    isotope is an int8, and 129 wrapped to -128)."""
    n = check_fragment_isotopes(n)
    if n == 1:
        return channels
    if channels.kind != FRAGMENTS or (channels.isotope != 0).any():
        raise ValueError("fragment isotopes are added to monoisotopic fragment channels")
    src = np.repeat(np.arange(channels.n, dtype=np.int64), n)
    iso = np.tile(np.arange(n, dtype=np.int64), channels.n)
    z = channels.fragment_charge[src].astype(np.float64)
    shift = iso * ISOTOPE_MASS_DIFF
    if defects is not None:
        defects = np.asarray(defects, np.float64)
        if defects.shape != (channels.n, n) or not np.isfinite(defects).all():
            raise ValueError(f"defects must be finite, one row of {n} per channel; got {defects.shape}")
        shift = shift + defects[src, iso]
    mz = channels.mz[src] + shift / z
    # The monoisotopic m/z kept as it was, bit for bit.
    mz = np.where(iso == 0, channels.mz[src], mz)
    abundance = np.where(iso == 0, channels.abundance[src], np.float32(np.nan)).astype(np.float32)
    return replace(
        channels,
        offsets=channels.offsets * n,
        tolerance=None if channels.tolerance is None else channels.tolerance[src],
        isotope=iso.astype(np.int8),
        mz=mz,
        abundance=abundance,
        **{name: getattr(channels, name)[src] for name in _PER_CHANNEL
           if name not in ("isotope", "mz", "abundance")},
    )  # fmt: skip


def _with_model_losses(
    peptides, ladder: LadderArrays, settings: ChannelSettings, model: tuple[str, ...], *, vocab: ModVocab = UNIMOD
) -> LadderArrays:
    """``ladder`` with every ion carrying one of ``model``'s losses, at every
    bond, whatever the loss rules say: where an abundance source (a
    prediction) names its losses, the source, not the rules, says where
    they are (``prediction.assemble``). Rows stay in ladder order."""
    free = fragment_ladder_arrays_batch(peptides, ion_types=settings.ion_types,
                                        max_fragment_charge=settings.max_fragment_charge, neutral_losses=model,
                                        loss_rules=False, vocab=vocab)  # fmt: skip
    loss_ids = ladder.loss_ids + tuple(m for m in model if m not in ladder.loss_ids)
    remap = np.array([0] + [loss_ids.index(name) + 1 for name in free.loss_ids], dtype=np.int64)
    pep_r = np.repeat(np.arange(len(peptides), dtype=np.int64), np.diff(ladder.offsets))
    pep_f = np.repeat(np.arange(len(peptides), dtype=np.int64), np.diff(free.offsets))
    sel = free.loss > 0
    order_of = np.zeros(max(int(t) for t in IonType) + 1, dtype=np.int64)
    for i, t in enumerate(settings.ion_types):
        order_of[int(t)] = i
    pep = np.concatenate([pep_r, pep_f[sel]])
    position = np.concatenate([ladder.position, free.position[sel]]).astype(np.int64)
    ion_type = np.concatenate([ladder.ion_type, free.ion_type[sel]])
    charge = np.concatenate([ladder.charge, free.charge[sel]]).astype(np.int64)
    loss = np.concatenate([ladder.loss.astype(np.int64), remap[free.loss[sel].astype(np.int64)]])
    mz = np.concatenate([ladder.mz, free.mz[sel]])
    # Ladder order; a row in both keeps the ruled ladder's (the first). The
    # columns are sorted together, not packed into one integer, which
    # overflowed past 2**23 peptides in one call.
    by = np.lexsort((loss, charge, order_of[ion_type.astype(np.int64)], position, pep))
    sorted_cols = [c[by] for c in (pep, position, order_of[ion_type.astype(np.int64)], charge, loss)]
    new = np.ones(by.size, dtype=bool)
    if by.size:
        new[1:] = np.logical_or.reduce([c[1:] != c[:-1] for c in sorted_cols])
    first = by[new]
    return LadderArrays(
        offsets=np.searchsorted(pep[first], np.arange(len(peptides) + 1)).astype(np.int64),
        mz=mz[first],
        ion_type=ion_type[first].astype(np.int8),
        position=position[first].astype(np.int32),
        charge=charge[first].astype(np.int32),
        loss=loss[first].astype(np.int16),
        loss_ids=loss_ids,
    )


def settings_json(settings: ChannelSettings) -> str:
    return json.dumps(settings.to_dict())
