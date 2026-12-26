"""What a sweep looks for: extraction targets compiled into queries and their channels.

A query is one row of an :data:`~constellation.massspec.quant.schemas.XIC_TARGET_TABLE`
as the sweep resolves it: its retention-time interval, the precursor m/z
that decides which isolation windows it is matched in, and the scan its
fragments are restricted to, if any. Its channels are the m/z values it
expects signal at, each with what it is: precursor isotopes in MS1 scans,
fragment ions in MS2 and higher. Both are held as flat arrays in
compressed-row form (query ``q``'s channels are rows
``offsets[q]:offsets[q + 1]``), in the order output lists them, so nothing
exists per channel as a Python object.

The channels are the m/z values the scan-major extractor always queried, value for value:
isotopes from the binned :func:`~constellation.massspec.peptide.envelope.peptide_envelope`
at the target's own charge (or at each charge of ``charge_range`` when one
is asked for, and of ``fallback_charge_range`` for a target with no
charge), or spaced off a bare precursor m/z; fragments from the batched ladder, up to the
lower of ``max_fragment_charge`` and the precursor's charge. Two things
differ from that extractor, both on purpose: a target with a sequence and a
charge but no precursor m/z has one computed, so its fragments are gated by
isolation window rather than matched in every window; and the assigned-scan
restriction applies to fragments only, since an MS1 scan never has the
number of the MS2 scan a match was made in.
"""

from __future__ import annotations

import contextvars
import copy
import json
from typing import Any
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.io.schemas import cast_to_schema
from constellation.core.sequence.proforma import Peptidoform, parse_proforma
from constellation.core.sequence.protein import peptide_masses
from constellation.massspec.peptide.channels import (
    FRAGMENTS,
    ISOTOPES,
    UNBOUND_SOURCE,
    UNMODELLED,
    Channels,
    ChannelSettings,
    FragmentAbundance,
    concat_channels,
    fragment_channels,
    isotope_channels,
)
from constellation.massspec.peptide.ions import IonType, fragment_ladder_arrays_batch
from constellation.massspec.peptide.mz import PROTON_MASS
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep.isolation import Isolation, IsolationEnvelope, isolation_envelopes
from constellation.massspec.sweep.schedule import ragged_arange
from constellation.massspec.sweep.schemas import SWEEP_CHANNEL_TABLE, SWEEP_QUERY_TABLE

__all__ = [
    "ISOTOPES",
    "FRAGMENTS",
    "ChannelSettings",
    "Channels",
    "QueryPlan",
    "check_rt_window",
    "compile_queries",
]

#: Where a written plan keeps its ``ChannelSettings`` (channel table metadata).
_SETTINGS_KEY = b"x.massspec.sweep.channel_settings"
_ISOLATION_KEY = b"x.massspec.sweep.isolation"
#: Whether a written plan's envelope is beside it (``isolation.parquet``).
#: A plan without it (the two tables alone, or written before 2026-12-24)
#: has it computed again from its queries, which gives the same bits.
_ENVELOPE_KEY = b"x.massspec.sweep.isolation_envelope"
#: And what its fragment abundances came from.
_ABUNDANCE_KEY = b"x.massspec.sweep.fragment_abundance"
#: The chemistry a written plan's masses, channels and envelope were
#: computed under (:data:`CHEMISTRY_REVISION`).
_CHEMISTRY_KEY = b"x.massspec.sweep.chemistry"
#: A digest of everything a written plan holds (its query and channel
#: tables and the metadata that says what they are), and of its envelope
#: when one is stored beside it, which :meth:`QueryPlan.read` holds the
#: files to: files that were not written together are refused (Codex's
#: re-review of ladder-evidence §1.3).
_DIGEST_KEY = b"x.massspec.sweep.plan_digest"
_ENVELOPE_DIGEST_KEY = b"x.massspec.sweep.isolation_envelope_digest"
#: A digest of the plan's targets file, which the plan digest covers through
#: it: reducers read ``plan.targets``, and another plan's targets of the
#: same ids, sequences and charges were read as this one's (``is_decoy``
#: and ``precursor_id`` flipped; the Claude review of §1.3).
_TARGETS_DIGEST_KEY = b"x.massspec.sweep.targets_digest"
#: A digest of the chemistry data a plan was computed from
#: (:func:`chemistry_data_digest`).
_CHEMISTRY_DATA_KEY = b"x.massspec.sweep.chemistry_data"

def chemistry_data_digest() -> str:
    """A BLAKE2b digest of the data a plan's masses are computed from:
    ``elements.json`` (masses and abundances), ``unimod.json``
    (modifications) and ``neutral_losses.json``, and the modifications and
    neutral losses registered in this process beyond them
    (``UNIMOD.register_custom``, ``LOSS_REGISTRY.register_custom``).
    Recorded beside :data:`CHEMISTRY_REVISION`, so a plan written under
    other data is checked against what its queries give now rather than
    trusted (the Claude review of §1.3: the revision named the code's rules,
    and a data update without a bump would have mixed chemistries again;
    its second review: a plan of ``CUSTOM:1`` = C2H2O was read in a process
    where it is C3H4O, its precursor at 549.79 Th where that process puts it
    at 556.80)."""
    custom = _custom_chemistry()
    if not custom:
        return _chemistry_data_digest()
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    h.update(_chemistry_data_digest().encode() + b"\0" + custom)
    return h.hexdigest()


def _custom_chemistry() -> bytes:
    """The modifications and neutral losses registered beyond the packaged
    data, canonically (empty when there are none)."""
    from constellation.core.chem.modifications import UNIMOD
    from constellation.massspec.peptide.neutral_losses import LOSS_REGISTRY

    mods, losses = _packaged_ids()
    extra_mods = sorted((m for m in UNIMOD if m.id not in mods), key=lambda m: m.id)
    extra_losses = sorted((x for x in LOSS_REGISTRY if x.id not in losses), key=lambda x: x.id)
    if not extra_mods and not extra_losses:
        return b""
    doc = {
        "modifications": [[m.id, m.name, m.delta_composition.formula, list(m.aliases), m.mass_override,
                           sorted(dict(m.heavy_atoms).items()), repr(m.specificities)] for m in extra_mods],
        "losses": [[x.id, x.delta_composition.formula, sorted(x.triggering_residues), sorted(x.triggering_mods),
                    sorted(x.applies_to_ion_types)] for x in extra_losses],
    }  # fmt: skip
    return json.dumps(doc, sort_keys=True, default=str).encode()


_PACKAGED_IDS: tuple[frozenset, frozenset] | None = None


def _packaged_ids() -> tuple[frozenset, frozenset]:
    """The modification and loss ids of the packaged data."""
    global _PACKAGED_IDS
    if _PACKAGED_IDS is None:
        from importlib import resources

        from constellation.core.chem.modifications import ModVocab
        from constellation.massspec.peptide.neutral_losses import LossRegistry

        root = resources.files("constellation.data")
        with resources.as_file(root.joinpath("unimod.json")) as path:
            mods = frozenset(ModVocab.load(path).ids())
        with resources.as_file(root.joinpath("neutral_losses.json")) as path:
            losses = frozenset(LossRegistry.load(path).ids())
        _PACKAGED_IDS = (mods, losses)
    return _PACKAGED_IDS


def _chemistry_data_digest() -> str:
    global _DATA_DIGEST
    if _DATA_DIGEST is None:
        import hashlib
        from importlib import resources

        h = hashlib.blake2b(digest_size=16)
        for name in ("elements.json", "unimod.json", "neutral_losses.json"):
            data = resources.files("constellation.data").joinpath(name).read_bytes()
            h.update(name.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
        _DATA_DIGEST = h.hexdigest()
    return _DATA_DIGEST


_DATA_DIGEST: str | None = None

#: The chemistry a plan's masses, channels and envelope are computed under.
#: 2 since Codex's re-review of ladder-evidence §1.3 (2026-12-25): signed
#: formula counts (``Formula:H-2`` had added a hydrogen), selenium and iron
#: not binned onto the ¹³C ladder, fragment isotope channels at their bins'
#: mean masses computed independently of the batch, and a substitution
#: judged residue by residue in the chain. A plan written under another
#: revision is refused, to be compiled again. One written before revisions
#: were recorded (1, no marker), or under other chemistry data
#: (:func:`chemistry_data_digest`), is read only where what it holds is
#: what its queries give now (:func:`_verify_chemistry`: its derived
#: precursor m/z, its MS1 channels and their abundances, its fragments'
#: m/z and its envelope, recomputed), and refused where not; read so, it is
#: a plan of this chemistry, and is written as one. Until Codex's re-review
#: such a plan was read as it stood, its precursor m/z from the old
#: chemistry beside fragment compositions from the new
#: (``A[Formula:H-2]K``'s M0 conditional share came out 1.00035); until
#: the Claude review of §1.3 a pattern over formulas judged it, which
#: missed ``formula:`` in another case and every MS1-only plan.
CHEMISTRY_REVISION = 2


@dataclass(frozen=True)
class QueryPlan:
    """Compiled queries: per-query arrays (index = position in the input)
    and their channels by kind, for the levels the sweep matches."""

    targets: pa.Table  # the input, cast to XIC_TARGET_TABLE
    levels: tuple[int, ...]
    precursor_charge: np.ndarray  # int16, -1 for none
    precursor_mz: np.ndarray  # float64, NaN for no isolation gate
    precursor_mz_derived: np.ndarray  # bool
    rt_lo: np.ndarray  # float64
    rt_hi: np.ndarray  # float64
    assigned_scan: np.ndarray  # int64, -1 for none
    isotopes: Channels | None
    fragments: Channels | None
    settings: ChannelSettings = field(default_factory=ChannelSettings)
    #: What the fragment abundances came from (``FragmentAbundance.describe``).
    fragment_abundance: dict = field(default_factory=lambda: dict(UNMODELLED.describe()))
    #: For a plan taken from another (:meth:`take`), each query's number in
    #: that plan, which is what outputs name it by; None: its own numbers.
    query_ids: np.ndarray | None = None
    #: How the queries are isolated at MS2 (``sweep.isolation``), and each
    #: query's precursor envelope, which decides with it the scans a query
    #: can be matched in. None (a plan matched at MS1 only): M0 alone.
    isolation: Isolation = field(default_factory=Isolation)
    envelope: IsolationEnvelope | None = None
    #: Each query's MS1 interval where it is not ``rt_lo`` / ``rt_hi``: widened
    #: to the MS1 scans that bracket its MS2 scans, so a co-isolation share
    #: has both (``sweep.windows.with_ms1_brackets``; ladder-evidence §1.5).
    #: None: every level is matched in the one interval.
    ms1_rt_lo: np.ndarray | None = None
    ms1_rt_hi: np.ndarray | None = None
    #: Per query, a digest of what its channels and envelope were computed
    #: from (its target's ``target_id`` and ``modified_sequence``, and its
    #: charge), made here from the targets and never given: the channels and
    #: the envelope keep it themselves (their ``source``, stamped by the
    #: first plan they are made part of), so targets swapped under them are
    #: refused whichever way a plan is made (Codex's re-review of §1.3:
    #: GGGGGGGG's targets under PEPTIDEK's channels and envelope gave a
    #: conditional share of 1.33; the Claude review of §1.3: a digest the
    #: caller could give, ``replace(plan, targets=..., source_digest=None)``
    #: and the constructor, still let them through, a share of 1.267).
    source_digest: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # A NaN ordinary bound bounds nothing, as ``compile_queries`` reads a
        # target's (``_rt_bounds``): a plan built or read with one gave its
        # query no scan scan-major and made a precursor-major unit's span
        # NaN, which took every other query's MS1 with it (Codex's third
        # review of §1.5).
        for name, unbounded in (("rt_lo", -np.inf), ("rt_hi", np.inf)):
            values = np.asarray(getattr(self, name), np.float64)
            if np.isnan(values).any():
                object.__setattr__(self, name, np.where(np.isnan(values), unbounded, values))
        # One envelope for every path: a plan with a fragment level and no
        # envelope has it computed here, as a plan read from disk had it
        # computed (its precursor m/z alone, M0, in memory and from the
        # sequence on disk: a share of 0.1 in memory was 1 on disk, Codex's
        # third review of §1.5). M0 alone only where the isolation says so.
        if self.envelope is None and any(int(level) >= 2 for level in self.levels):
            object.__setattr__(self, "envelope", _plan_envelope(
                self.targets.column("modified_sequence"), np.asarray(self.precursor_charge),
                np.asarray(self.precursor_mz, np.float64), self.isolation))  # fmt: skip
        # Every channel at a finite m/z: one of NaN was acquired by every
        # scan and zero-filled as a measured zero, its shadows a chance rate
        # of 0 over 40 (the Claude review of §1.5; compiled plans have none,
        # a plan read back or built by hand could).
        for kind in (self.isotopes, self.fragments):
            if kind is not None and not np.isfinite(np.asarray(kind.mz, np.float64)).all():
                raise ValueError("a plan's channels each have a finite m/z")
        # Both MS1 bounds or neither, a time for every query: a NaN made a
        # precursor-major unit's span NaN, so it read no MS1 (Codex's second
        # review of §1.5).
        if (self.ms1_rt_lo is None) != (self.ms1_rt_hi is None):
            raise ValueError("a plan's MS1 bounds are given together (ms1_rt_lo and ms1_rt_hi) or not at all")
        if self.ms1_rt_lo is not None:
            lo, hi = np.asarray(self.ms1_rt_lo, np.float64), np.asarray(self.ms1_rt_hi, np.float64)
            if lo.shape != self.rt_lo.shape or hi.shape != self.rt_lo.shape:
                raise ValueError("a plan's MS1 bounds have one value per query")
            if np.isnan(lo).any() or np.isnan(hi).any():
                raise ValueError("a plan's MS1 bounds hold NaN: give every query a time (its own rt_lo / rt_hi "
                                 "where it has no MS1 interval of its own)")  # fmt: skip
        _check_fragment_isotope_channels(self.fragments, self.settings)
        _check_target_charges(self.targets, np.asarray(self.precursor_charge))
        # The per-query arrays are the plan's own: a caller's array given to
        # the constructor or ``replace`` is copied, not frozen under it (the
        # Claude review of §1.3: ``replace(plan, precursor_charge=arr)``
        # made the caller's ``arr`` read-only).
        for name in _PER_QUERY:
            value = getattr(self, name)
            if isinstance(value, np.ndarray) and value.flags.writeable:
                object.__setattr__(self, name, value.copy())
        digest = _source_digest(self.targets, np.asarray(self.precursor_charge))
        parts = [(name, getattr(self, name)) for name in ("isotopes", "fragments", "envelope")]
        parts = [(name, part) for name, part in parts if part is not None]
        # Every stamp is checked before any part is stamped: a construction
        # refused after stamping one part left it stamped with the refused
        # targets, and the right ones were then refused (the second Claude
        # review of §1.3, L-3).
        for _, part in parts:
            given = part.source
            if given is UNBOUND_SOURCE:
                continue
            given = np.asarray(given, np.uint64)
            if given.shape != digest.shape or not np.array_equal(given, digest):
                bad = int(np.flatnonzero(given != digest)[0]) if given.shape == digest.shape else 0
                raise ValueError(f"the plan's targets are not those its channels and envelope were computed from "
                                 f"(query {bad}): compile the queries again rather than replacing their targets")  # fmt: skip
        for _, part in parts:
            if part.source is UNBOUND_SOURCE:
                object.__setattr__(part, "source", digest.copy())
        # A part a caller gave is copied where its arrays are writable, so
        # the plan freezes its own, not the caller's (L-4, M4's neighbours:
        # ``replace(plan, isotopes=replace(iso, mz=mine))`` made ``mine``
        # read-only); the plan's own constructions hand it parts nobody else
        # holds, and freeze them in place.
        if not _TRUSTED.get():
            for name, part in parts:
                copies = {f: v.copy() for f, v in vars(part).items()
                          if f != "source" and isinstance(v, np.ndarray) and v.flags.writeable}  # fmt: skip
                if copies:
                    object.__setattr__(self, name, replace(part, **copies))
        object.__setattr__(self, "source_digest", digest)
        _freeze(self)

    def __getstate__(self) -> dict:
        # What is computed from the plan (its cached properties and caches)
        # is made again, not carried.
        return {name: self.__dict__[name] for name in _FIELD_NAMES if name in self.__dict__}

    def __setstate__(self, state: dict) -> None:
        # Unpickled or deep-copied arrays come back writable: the plan's are
        # frozen again (the Claude review of §1.3: a pickled plan's fragment
        # isotopes were set under ``fragment_isotopes=1`` and passed the KL
        # scorer's settings-only check).
        self.__dict__.update(state)
        _freeze(self)

    @property
    def n_queries(self) -> int:
        return int(self.rt_lo.size)

    def rt_bounds(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Each query's inclusive retention-time interval at ``level``."""
        if level == 1 and self.ms1_rt_lo is not None:
            return self.ms1_rt_lo, self.ms1_rt_hi
        return self.rt_lo, self.rt_hi

    def global_query(self, queries: np.ndarray) -> np.ndarray:
        """The number each of ``queries`` has in the plan this one was taken
        from (its own number for a whole plan)."""
        queries = np.asarray(queries, dtype=np.int64)
        return queries if self.query_ids is None else self.query_ids[queries]

    def take(self, queries: np.ndarray) -> QueryPlan:
        """The plan of ``queries`` alone (positions, in the order given), as
        queries 0, 1, ... that remember their numbers here: what a unit of
        work is sent, so no worker holds the whole plan."""
        queries = np.asarray(queries, dtype=np.int64)
        return _made(
            targets=self.targets.take(pa.array(queries)),
            levels=self.levels,
            precursor_charge=self.precursor_charge[queries],
            precursor_mz=self.precursor_mz[queries],
            precursor_mz_derived=self.precursor_mz_derived[queries],
            rt_lo=self.rt_lo[queries],
            rt_hi=self.rt_hi[queries],
            assigned_scan=self.assigned_scan[queries],
            isotopes=None if self.isotopes is None else self.isotopes.take(queries),
            fragments=None if self.fragments is None else self.fragments.take(queries),
            settings=self.settings,
            fragment_abundance=self.fragment_abundance,
            query_ids=self.global_query(queries),
            isolation=self.isolation,
            envelope=None if self.envelope is None else self.envelope.take(queries),
            ms1_rt_lo=None if self.ms1_rt_lo is None else self.ms1_rt_lo[queries],
            ms1_rt_hi=None if self.ms1_rt_hi is None else self.ms1_rt_hi[queries],
        )

    @cached_property
    def isolation_envelope(self) -> IsolationEnvelope:
        """Each query's precursor envelope (M0 alone for a plan without one,
        frozen as the plan's own is)."""
        if self.envelope is not None:
            return self.envelope
        return _locked_parts(IsolationEnvelope.monoisotopic(self.precursor_mz))

    @property
    def fragment_reach(self) -> tuple[np.ndarray, np.ndarray]:
        """Per fragment channel of the whole plan, the most extra neutrons its
        ion's fragment and complement can carry (:meth:`fragment_reach_at`
        of every channel; read-only)."""
        ch = self.fragments
        n = 0 if ch is None else ch.n
        if n == 0:
            return _locked_parts((np.zeros(0, np.int64), np.zeros(0, np.int64)))
        return _locked_parts(self.fragment_reach_at(np.arange(n, dtype=np.int64), ch.query_of()))

    def fragment_reach_at(self, channel_at: np.ndarray,
                          channel_query: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """Of fragment channels ``channel_at`` (of queries
        ``channel_query``, which each channel's own query is checked to be;
        None: taken from the channels), the most extra neutrons each ion's
        fragment and complement can carry
        (``peptide.fragment_envelope.isotope_reach``; -1 where its
        composition is not known: another series, a loss, an unknown
        composition, selenium, a global label on H or O): what the evidence
        gate holds a fragment isotope channel to
        (``evidence.possible_channels``).

        Computed for the queries asked, each once per plan and kept, at the
        cost of the queries asked (:class:`_PerQuery`): until the Claude
        review of §1.3 the first gated window group computed it for every
        ion of the plan, once in each scan-major worker (about 9.6 KiB a
        query: 3.9 GiB and 17 s at 400,000 queries, 83 % of a sweep of 11
        active queries among 80,000), and until its second review the cache
        was two int16 arrays over every channel of the plan, 41 MiB a worker
        at 400,000 queries whatever was asked. A channel is a whole number
        in the plan's channels (1.5 was read as 1, and -1 as the last), and
        a ``channel_query`` that is not the channels' own is refused (it
        gave -1, unknown, which the gate keeps as evidence)."""
        at, query = self._channels_asked(self.fragments, channel_at, channel_query)
        if at.size == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        values = self._per_query("reach", self.fragments, 2, np.int16, self._compute_reach).at(at, query)
        return values[:, 0].astype(np.int64), values[:, 1].astype(np.int64)

    def own_positions_at(self, level: int, channel_at: np.ndarray, settings) -> np.ndarray:
        """Of channels ``channel_at`` (indices into the level's channels),
        the shadow positions (``shadows.ShadowSettings``) that lie on each
        one's ion's own isotopes, as ``shadows.own_positions`` bit masks:
        the isotopes the plan places for the ion, and wherever else its ion
        physically has an isotope within the position's tolerance, judged
        at the isotope's own m/z (its binned mean, ``isotope_mass_defects``)
        from its lightest form (:attr:`FragmentCompositions.lightest`: 0
        unlabelled, less its fixed heavy atoms' spans when labelled) to its
        reach (the second Claude review of §1.3: ``for_scoring``'s M−1 made
        every shadow below an unlabelled ion's M0 its own, and its S-rich
        M+4 at 1–2 % of the apex counted as chance, judged on the ¹³C
        spacing). An ion whose composition is not known keeps the spacing
        and no upper bound, and no lighter form. Computed for the queries
        asked, once per plan and settings, and kept (:class:`_PerQuery`)."""
        from constellation.massspec.sweep.shadows import own_positions

        channels = self.channels_for_level(int(level))
        if channels is None:
            raise ValueError(f"the plan has no channels at MS{int(level)}")
        at, query = self._channels_asked(channels, channel_at, None)
        if at.size == 0 or settings.count == "points":
            return np.zeros(at.size, np.int64)
        key = ("own", int(level), settings.tolerance_ppm, tuple(settings.shifts), settings.spacing,
               settings.own_floor)

        def compute(queries: np.ndarray) -> np.ndarray:
            rows = ragged_arange(channels.offsets[queries], channels.counts(queries))
            iso, bottom, top, mz, charge, lightest, reach, own_mz, m0, share = self._own_physics(
                channels, queries, rows, settings)  # fmt: skip
            return own_positions(iso, bottom, top, mz, charge, settings, lightest=lightest, reach=reach,
                                 own_mz=own_mz, m0=m0, own_share=share)[:, None]  # fmt: skip

        return self._per_query(key, channels, 1, np.int64, compute).at(at, query)[:, 0]

    def _channels_asked(self, channels: Channels | None, channel_at,
                        channel_query) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
        """``channel_at`` as channel numbers of ``channels`` and each one's
        query; ``channel_query``, where given, held to be it."""
        from constellation.core.validate import integral_array

        n = 0 if channels is None else channels.n
        at = integral_array("channel numbers", channel_at, lo=0, hi=n - 1).reshape(-1)
        if at.size == 0 or channels is None:
            if at.size:
                raise ValueError("the plan has no such channels")
            return at, at
        query = np.searchsorted(channels.offsets, at, side="right") - 1
        if channel_query is not None:
            given = integral_array("channel queries", channel_query).reshape(-1)
            if given.shape != at.shape or not np.array_equal(given, query):
                raise ValueError("channel_query is not each channel's own query: give the channels' own, or none")
        return at, query

    def _per_query(self, key, channels: Channels, width: int, dtype, compute) -> _PerQuery:
        caches = self.__dict__.setdefault("_per_query_caches", {})
        cache = caches.get(key)
        if cache is None:
            cache = caches[key] = _PerQuery(channels, width, dtype, compute)
        return cache

    def _compute_reach(self, queries: np.ndarray) -> np.ndarray:
        """Each fragment channel of ``queries`` (in order) as ``(fragment,
        complement)`` reach, each distinct ion (its monoisotopic row's key)
        composed once."""
        ch = self.fragments
        n_ch = ch.counts(queries)
        at = ragged_arange(ch.offsets[queries], n_ch)
        out = np.full((at.size, 2), -1, np.int16)
        if at.size == 0:
            return out
        comp, ion_of, per_ion = self._fragment_ions(queries, at)
        from constellation.massspec.peptide.fragment_envelope import isotope_reach

        rf, rc = isotope_reach(comp)
        cap = np.iinfo(np.int16).max
        out[:, 0] = np.repeat(np.minimum(rf, cap)[ion_of], per_ion)
        out[:, 1] = np.repeat(np.minimum(rc, cap)[ion_of], per_ion)
        return out

    def _fragment_ions(self, queries: np.ndarray, at: np.ndarray):
        """The distinct ions of fragment channels ``at`` (of ``queries``,
        whole queries' channels in order): their compositions, each block's
        ion and the block size (one block of isotopes an ion,
        ``_check_fragment_isotope_channels``)."""
        from constellation.massspec.peptide.fragment_envelope import _distinct_rows, fragment_compositions

        ch = self.fragments
        n_ch = ch.counts(queries)
        per_ion = int(self.settings.fragment_isotopes)
        head = at[::per_ion]
        query = np.repeat(queries, n_ch // per_ion)
        _, distinct, peptide_of = _peptides(self.targets.column("modified_sequence").take(pa.array(queries)))
        parsed = [_peptidoform(m) for m in distinct]
        pep = np.repeat(peptide_of, n_ch // per_ion)
        known = (pep >= 0) & (self.precursor_charge[query] >= 1)
        pep = np.where(known, pep, -1)
        key = np.column_stack([pep, ch.ion_type[head].astype(np.int64), ch.position[head].astype(np.int64),
                               ch.loss[head].astype(np.int64)])  # fmt: skip
        ions, ion_of = _distinct_rows(key)
        comp = fragment_compositions(parsed, ions[:, 0], ions[:, 1], ions[:, 2], ions[:, 3])
        return comp, ion_of, per_ion

    def _own_physics(self, channels: Channels, queries: np.ndarray, at: np.ndarray, settings):
        """``shadows.own_positions``' arguments for channels ``at`` (whole
        queries' channels, in order): each one's isotope, the lowest and
        highest its plan places for its ion, its m/z and charge, and its
        ion's lightest isotope, reach and isotope m/z (NaN where the ion's
        composition is not known)."""
        from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
        from constellation.core.chem.isotopes import isotope_distributions, isotope_mass_defects
        from constellation.massspec.sweep.shadows import isotope_bounds

        isotope = channels.isotope[at].astype(np.int64)
        bottom, top = isotope_bounds(channels, at, self.settings.fragment_isotopes)
        mz = np.asarray(channels.mz, np.float64)[at]
        is_frag = channels.kind == FRAGMENTS
        charge = (channels.fragment_charge if is_frag else channels.precursor_charge)[at].astype(np.int64)
        z = np.maximum(np.abs(charge), 1).astype(np.float64)
        n = at.size
        width = int(isotope.max()) + max(max(settings.shifts), 0) + 1
        lightest = np.zeros(n, np.int64)
        reach = np.full(n, -1, np.int64)
        own_mz = np.full((n, width), np.nan)
        share = np.full((n, width), np.nan)
        if is_frag:
            comp, ion_of, per_ion = self._fragment_ions(queries, at)
            from constellation.massspec.peptide.fragment_envelope import isotope_reach

            rf, _ = isotope_reach(comp)
            ok = comp.modelled
            ion = np.repeat(ion_of, per_ion)
            m0 = np.repeat(mz[::per_ion], per_ion)
            lightest = np.where(ok[ion], comp.lightest[ion], 0)
            reach = np.where(ok[ion], rf[ion], -1)
            counts = comp.fragment
        else:
            from constellation.massspec.peptide.fragment_envelope import precursor_compositions

            _, distinct, peptide_of = _peptides(self.targets.column("modified_sequence").take(pa.array(queries)))
            parsed = [_peptidoform(m) for m in distinct]
            natural, light, ok = precursor_compositions(parsed)
            from constellation.massspec.peptide.fragment_envelope import _SPANS

            pep = np.repeat(peptide_of, channels.counts(queries))
            known = pep >= 0
            ion = np.where(known, pep, 0)
            good = known & (ok[ion] if ok.size else False)
            ion = np.where(good, ion, -1)
            m0 = mz - isotope * ISOTOPE_MASS_DIFF / z
            lightest = np.where(good, light[np.maximum(ion, 0)] if light.size else 0, 0)
            reach = np.where(good, (natural @ _SPANS)[np.maximum(ion, 0)] if natural.size else -1, -1)
            counts = natural
            ok = np.ones(counts.shape[0], bool) if ok.size == 0 else ok
        # Each modelled ion's isotopes at their binned means, each distinct
        # composition once.
        good = reach >= 0
        if good.any():
            from constellation.massspec.peptide.fragment_envelope import _distinct_rows

            rows = ion[good]
            used, inverse = np.unique(rows, return_inverse=True)
            held = counts[used]
            distinct, of = _distinct_rows(held)
            defects = isotope_mass_defects(distinct, width)[of][inverse.reshape(-1)]
            # An MS1 channel is on the ¹³C spacing from M0 (``neutral_envelopes``),
            # so M0 is i steps below it; an isotope's own m/z is its binned mean.
            j = np.arange(width, dtype=np.float64)
            own_mz[good] = m0[good][:, None] + (j[None, :] * ISOTOPE_MASS_DIFF + defects) / z[good][:, None]
            if settings.own_floor > 0:
                # Each isotope as a share of its ion's apex, for the floor:
                # the apex among its first ``width`` isotopes, or further
                # where the envelope still rises there.
                full = max(width, int(np.ceil(_apex_reach(distinct))))
                dist = isotope_distributions(distinct, full)
                apex = dist.max(axis=1, keepdims=True)
                rel = np.divide(dist[:, :width], apex, out=np.full((dist.shape[0], width), np.nan), where=apex > 0)
                share[good] = rel[of][inverse.reshape(-1)]
        return isotope, bottom, top, mz, charge, lightest, reach, own_mz, m0, share

    @cached_property
    def isolation_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The eligible isotopes of every query, by m/z, and the queries
        with none (``IsolationEnvelope.points``): computed once per plan,
        not per block."""
        return _locked_parts(self.isolation_envelope.points(self.isolation.epsilon))

    @cached_property
    def precursor_order(self) -> np.ndarray:
        """Every query by precursor m/z (a stable sort, those with none
        last): computed once per plan, not per block."""
        return _locked_parts(np.argsort(self.precursor_mz, kind="stable"))

    def channels_for_level(self, level: int) -> Channels | None:
        return self.isotopes if level == 1 else self.fragments

    def to_tables(self) -> tuple[pa.Table, pa.Table]:
        """The plan as :data:`SWEEP_QUERY_TABLE` and :data:`SWEEP_CHANNEL_TABLE`."""
        t = self.targets
        charge = self.precursor_charge
        queries = pa.table(
            {
                "query": pa.array(np.arange(self.n_queries, dtype=np.int32)),
                "source_query": pa.array(self.global_query(np.arange(self.n_queries)).astype(np.int32)),
                "target_id": t.column("target_id"),
                "modified_sequence": t.column("modified_sequence"),
                "precursor_charge": pa.array(charge.astype(np.int8), mask=charge < 0),
                "precursor_mz": pa.array(self.precursor_mz, mask=np.isnan(self.precursor_mz)),
                "precursor_mz_derived": pa.array(self.precursor_mz_derived),
                "rt_lo": pa.array(self.rt_lo),
                "rt_hi": pa.array(self.rt_hi),
                "ms1_rt_lo": pa.array(self.ms1_rt_lo, pa.float64()) if self.ms1_rt_lo is not None
                else pa.nulls(self.n_queries, pa.float64()),
                "ms1_rt_hi": pa.array(self.ms1_rt_hi, pa.float64()) if self.ms1_rt_hi is not None
                else pa.nulls(self.n_queries, pa.float64()),
                "assigned_scan": pa.array(
                    self.assigned_scan.astype(np.int32), mask=self.assigned_scan < 0
                ),
                "precursor_id": t.column("precursor_id"),
                "peptide_id": t.column("peptide_id"),
                "is_decoy": t.column("is_decoy"),
                "decoy_set": t.column("decoy_set"),
            },
            schema=SWEEP_QUERY_TABLE,
        )
        named = self.settings.fragment_isotopes > 1
        tables = [_channel_table(c, fragment_isotopes=named) for c in (self.isotopes, self.fragments) if c is not None]
        channels = (
            pa.concat_tables(tables) if tables else SWEEP_CHANNEL_TABLE.empty_table()
        )  # two small in-memory tables of one plan, not a stage hand-off
        meta = dict(channels.schema.metadata or {})
        meta[b"x.massspec.sweep.levels"] = ",".join(map(str, self.levels)).encode()
        meta[b"x.massspec.sweep.loss_ids"] = ",".join(
            self.fragments.loss_ids if self.fragments is not None else ()
        ).encode()
        meta[_SETTINGS_KEY] = json.dumps(self.settings.to_dict()).encode()
        meta[_ABUNDANCE_KEY] = json.dumps(self.fragment_abundance).encode()
        meta[_ISOLATION_KEY] = json.dumps(self.isolation.describe()).encode()
        meta[_ENVELOPE_KEY] = b"absent"
        meta[_CHEMISTRY_KEY] = str(CHEMISTRY_REVISION).encode()
        meta[_CHEMISTRY_DATA_KEY] = chemistry_data_digest().encode()
        return queries, channels.replace_schema_metadata(meta)

    def write(self, directory) -> None:
        """Write the plan as ``queries.parquet``, ``channels.parquet`` and
        ``targets.parquet`` (the whole target table, every column a
        reducer may read) in ``directory``: what a sweep on disk hands its
        worker processes, so they see the plan a sweep in memory does."""
        from pathlib import Path

        import pyarrow.parquet as pq

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        queries, channels = self.to_tables()
        stored = self.envelope is not None
        meta = dict(channels.schema.metadata)
        meta[_ENVELOPE_KEY] = b"stored" if stored else b"absent"
        envelope = self.envelope.table() if stored else None
        if stored:
            meta[_ENVELOPE_DIGEST_KEY] = _table_digest(envelope).encode()
        meta[_TARGETS_DIGEST_KEY] = _table_digest(self.targets).encode()
        meta[_DIGEST_KEY] = _plan_digest(queries, channels, meta).encode()
        channels = channels.replace_schema_metadata(meta)
        tables = [("queries", queries), ("channels", channels), ("targets", self.targets)]
        if stored:
            tables.append(("isolation", envelope))
        for name, table in tables:
            tmp = d / f".{name}.parquet.tmp"
            pq.write_table(table, tmp)
            tmp.replace(d / f"{name}.parquet")
        # A plan written over another keeps none of its envelope: the
        # channel table says whether one is stored, and an earlier plan's
        # is removed (until Codex's review, 2026-12-24, a plan without one
        # read the earlier plan's).
        if not stored:
            (d / "isolation.parquet").unlink(missing_ok=True)

    @classmethod
    def read(cls, directory) -> QueryPlan:
        """A plan written by :meth:`write`."""
        from pathlib import Path

        import pyarrow.parquet as pq

        d = Path(directory)
        channels = pq.read_table(d / "channels.parquet")
        stored = (channels.schema.metadata or {}).get(_ENVELOPE_KEY) == b"stored"
        return cls.from_tables(
            pq.read_table(d / "queries.parquet"),
            channels,
            pq.read_table(d / "targets.parquet"),
            envelope=pq.read_table(d / "isolation.parquet") if stored else None,
            _written=True,
        )

    @classmethod
    def from_tables(cls, queries: pa.Table, channels: pa.Table, targets: pa.Table | None = None, *,
                    envelope: pa.Table | None = None, _written: bool = False) -> QueryPlan:  # fmt: skip
        """Rebuild a plan written by :meth:`to_tables`, with its targets
        (``plan.targets``) and its envelope (``IsolationEnvelope.table``)
        when given. Without them the targets are what
        the query table holds, which leaves out their retention-time
        columns, scan and anything else a reducer may read (as a plan on
        disk did until 2026-11-07, so reducers there saw another plan).

        Without its envelope a plan with a fragment level has it computed
        again from the query table (sequence, charge, precursor m/z) under
        its isolation, the bits ``compile_queries`` gave; until Codex's
        review (2026-12-24) it fell back to M0 alone while its isolation
        still said isotopes, so an M+1-only window was lost. A given
        envelope is checked against the plan: one per query, M0 at its
        precursor m/z. A plan written before isolation was recorded was
        compiled under the M0 gate, and is read with it.

        What is read is checked (Codex's re-review of §1.3): the plan's
        chemistry (:data:`CHEMISTRY_REVISION`; a plan from before revisions
        were recorded, or of other chemistry data, is read only where what
        it holds is what its queries give now, :func:`_verify_chemistry`);
        each channel column's values in their schema's type (an isotope of
        256 was narrowed to 0) and against their query
        (:func:`_check_channel_values`); each query's channels in order
        (``channel`` 0, 1, ...); targets of the query table's
        ``target_id``, ``modified_sequence``, charge and the columns both
        hold (:func:`_check_targets`); and a given
        envelope is the one written with the plan (its digest, for a plan
        :meth:`read` from disk) or else the one its queries give now (an
        envelope of WWWWWWWW anchored at PEPTIDEK's m/z gave a conditional
        share of 1.69). A plan :meth:`read` from disk is also held to the
        digest :meth:`write` recorded over its query, channel and targets
        tables and their metadata, which a plan written with a chemistry
        revision must have, so files of different plans are not read as one;
        tables given here may have been edited, and are checked for what
        they hold, not for where they came from."""
        meta = channels.schema.metadata or {}
        revision = meta.get(_CHEMISTRY_KEY)
        if revision is not None and revision.decode() != str(CHEMISTRY_REVISION):
            raise ValueError(f"this plan was compiled under chemistry revision {revision.decode()} and this code "
                             f"computes revision {CHEMISTRY_REVISION}: compile its queries again")  # fmt: skip
        bound = False
        digest_bound = False
        if _written and revision is not None and _DIGEST_KEY not in meta:
            raise ValueError("a written plan of a chemistry revision records its digest, and this one does not: its "
                             "files were edited, or written otherwise; compile it again")  # fmt: skip
        if _written and _DIGEST_KEY in meta:
            if _plan_digest(queries, channels, meta) != meta[_DIGEST_KEY].decode():
                raise ValueError("the plan's query and channel tables are not the ones written together (their "
                                 "digest differs): read the plan's own files, or compile it again")  # fmt: skip
            # Its targets are bound too (the Claude review of §1.3, M3: another
            # plan's targets of the same ids, sequences and charges were read
            # with it), and a plan of a chemistry revision must say so: one
            # written before the targets were bound (2026-12-25, only on the
            # ladder branches) is compiled again, not read unbound.
            if revision is not None and _TARGETS_DIGEST_KEY not in meta:
                raise ValueError("this plan's targets are not bound to it (written before 2026-12-25): compile its "
                                 "queries again")  # fmt: skip
            recorded = meta.get(_ENVELOPE_DIGEST_KEY)
            bound = envelope is not None and recorded is not None and _table_digest(envelope) == recorded.decode()
            digest_bound = True
        # A targets digest binds wherever it is recorded, with or without the
        # plan's (the second Claude review of §1.3, L-2: a plan without its
        # plan digest took another plan's targets under its own targets
        # digest).
        recorded_targets = meta.get(_TARGETS_DIGEST_KEY) if _written else None
        if recorded_targets is not None and (targets is None or _table_digest(targets) != recorded_targets.decode()):
            raise ValueError("the plan's targets are not the ones written with it (their digest differs): read "
                             "the plan's own files, or compile it again")  # fmt: skip
        # A plan read from disk whose targets are not bound to it (written
        # before they were, by main) takes from its targets file only what
        # its query table vouches for: another plan's ``rt_library`` (55
        # for 10) was read with it, and the rewrite bound it (the second
        # Claude review of §1.3, L-2).
        if _written and targets is not None and _TARGETS_DIGEST_KEY not in meta:
            unvouched = [c for c in _UNVOUCHED_TARGET_COLUMNS
                         if c in targets.column_names and targets.column(c).null_count < targets.num_rows]  # fmt: skip
            if unvouched:
                raise ValueError(f"this plan's targets are not bound to it (written before 2026-12-25) and hold "
                                 f"{unvouched}, which its query table cannot vouch for: compile its queries "
                                 f"again")  # fmt: skip
        # A plan of another chemistry's data, or from before revisions, is
        # held to what its queries give now, its envelope included; and so is
        # every plan not read whole from its own files under its digest (the
        # second Claude review of §1.3, M-B: tables given here took another
        # plan's channels, MS1 at 273.6 Th under a precursor at 464.7).
        verify = (revision is None or not digest_bound
                  or meta.get(_CHEMISTRY_DATA_KEY, b"").decode() != chemistry_data_digest())  # fmt: skip
        if verify:
            bound = False
        channels = _cast_channels(channels)
        levels = tuple(int(x) for x in meta[b"x.massspec.sweep.levels"].decode().split(",") if x)
        loss_text = meta.get(b"x.massspec.sweep.loss_ids", b"").decode()
        loss_ids = tuple(x for x in loss_text.split(",") if x)
        settings = (
            ChannelSettings.from_dict(json.loads(meta[_SETTINGS_KEY].decode()))
            if _SETTINGS_KEY in meta
            else ChannelSettings()
        )
        n = queries.num_rows
        if targets is not None:
            if targets.num_rows != n:
                raise ValueError(f"{targets.num_rows} targets for a plan of {n} queries")
            targets = cast_to_schema(targets, XIC_TARGET_TABLE)
            _check_targets(targets, queries)
        else:
            targets = cast_to_schema(
                pa.table(
                    {
                        "target_id": queries.column("target_id"),
                        "modified_sequence": queries.column("modified_sequence"),
                        "precursor_charge": queries.column("precursor_charge"),
                        "precursor_mz": queries.column("precursor_mz"),
                        "precursor_id": queries.column("precursor_id"),
                        "peptide_id": queries.column("peptide_id"),
                        "is_decoy": queries.column("is_decoy"),
                        **(
                            {"decoy_set": queries.column("decoy_set")}
                            if "decoy_set" in queries.column_names else {}
                        ),
                    }
                ),
                XIC_TARGET_TABLE,
            )
        kinds = channels.column("kind").to_numpy()
        isolation = (Isolation.from_description(json.loads(meta[_ISOLATION_KEY].decode()))
                     if _ISOLATION_KEY in meta else Isolation(envelope="monoisotopic"))  # fmt: skip
        precursor_charge = queries.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int16)
        precursor_mz = queries.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
        envelope_of = None
        if envelope is not None:
            envelope_of = IsolationEnvelope.from_table(envelope, n)
            _check_envelope(envelope_of, precursor_mz)
            if not bound:
                now = _plan_envelope(queries.column("modified_sequence"), precursor_charge, precursor_mz, isolation)
                if not _same_envelope(now, envelope_of):
                    raise ValueError("the isolation envelope given is not the one this plan's queries give under "
                                     "this code's chemistry (another plan's, or one computed under an earlier "
                                     "chemistry): compile the queries again")  # fmt: skip
        elif any(level >= 2 for level in levels):
            envelope_of = _plan_envelope(queries.column("modified_sequence"), precursor_charge, precursor_mz,
                                         isolation)  # fmt: skip

        _check_channel_order(channels, kinds)
        source = (json.loads(meta[_ABUNDANCE_KEY].decode()) if _ABUNDANCE_KEY in meta else {}).get("source", "unmodelled")
        _check_channel_values(channels, kinds, queries, settings, fragment_shares=source in _SHARE_SOURCES)
        if revision is None:
            _check_legacy(settings, queries, channels, kinds)
        if settings.fragment_isotopes > 1:
            # Each fragment's isotope is written in a plan that makes them: a
            # null read as 0 made M+1 and M+2 into M0 (Codex's review of §1.3).
            iso = channels.column("isotope").filter(pa.array(kinds == FRAGMENTS))
            if iso.null_count:
                raise ValueError(f"{iso.null_count} fragment channels without an isotope in a plan with "
                                 f"fragment_isotopes={settings.fragment_isotopes}")  # fmt: skip

        def of(kind: int, ids: tuple[str, ...]) -> Channels:
            return _channels_from_table(kind, channels.filter(pa.array(kinds == kind)), n, ids)

        isotopes = of(ISOTOPES, ()) if 1 in levels else None
        fragments = of(FRAGMENTS, loss_ids) if any(level >= 2 for level in levels) else None
        # What the channels are, before whether this chemistry gives them.
        _check_fragment_isotope_channels(fragments, settings)
        if verify:
            _verify_chemistry(queries, channels, kinds, settings, levels, loss_ids)

        return _made(
            targets=targets,
            levels=levels,
            precursor_charge=precursor_charge,
            precursor_mz=precursor_mz,
            precursor_mz_derived=queries.column("precursor_mz_derived").to_numpy(zero_copy_only=False),
            rt_lo=queries.column("rt_lo").to_numpy(),
            rt_hi=queries.column("rt_hi").to_numpy(),
            **_ms1_bounds(queries),
            assigned_scan=queries.column("assigned_scan").fill_null(-1).to_numpy().astype(np.int64),
            isotopes=isotopes,
            fragments=fragments,
            settings=settings,
            fragment_abundance=(
                json.loads(meta[_ABUNDANCE_KEY].decode()) if _ABUNDANCE_KEY in meta else dict(UNMODELLED.describe())
            ),
            query_ids=_source_queries(queries),
            isolation=isolation,
            envelope=envelope_of,
        )


def _apex_reach(counts: np.ndarray) -> float:
    """How many isotopes past M0 hold every composition's apex, with room:
    its mean extra neutrons plus six standard deviations, from each atom's
    natural isotopes (the apex lies within a standard deviation or so of
    the mean)."""
    from constellation.core.chem.elements import ELEMENT_SYMBOLS, ELEMENTS

    mean = np.zeros(len(ELEMENT_SYMBOLS))
    var = np.zeros(len(ELEMENT_SYMBOLS))
    for e in np.flatnonzero(np.asarray(counts).any(axis=0)):
        natural = [i for i in ELEMENTS[ELEMENT_SYMBOLS[e]].isotopes if i.abundance > 0]
        if len(natural) < 2:
            continue
        a = np.array([i.abundance for i in natural]) / sum(i.abundance for i in natural)
        k = np.array([i.mass_number for i in natural], np.float64) - min(i.mass_number for i in natural)
        mean[e] = (a * k).sum()
        var[e] = (a * k * k).sum() - mean[e] ** 2
    c = np.asarray(counts, np.float64)
    return float(np.max(c @ mean + 6.0 * np.sqrt(c @ var) + 2.0)) if c.size else 1.0


class _PerQuery:
    """Per-channel values of one kind of a plan's channels (``width`` a
    channel), computed for the queries asked and kept: each query's first
    value in a store of the values asked so far (-1: not yet), grown as
    asked, so a plan's cache costs 8 bytes a query and the channels asked
    (the second Claude review of §1.3, F5: the reach was kept for every
    channel of the plan, 41 MiB a worker at 400,000 queries). ``compute``
    gives the values of whole queries' channels, in order."""

    def __init__(self, channels: Channels, width: int, dtype, compute) -> None:
        self.channels = channels
        self.compute = compute
        self.start = np.full(channels.offsets.size - 1, -1, np.int64)
        self.values = np.empty((0, width), dtype)
        self.used = 0

    def at(self, channel_at: np.ndarray, channel_query: np.ndarray) -> np.ndarray:
        ch = self.channels
        new = np.unique(channel_query[self.start[channel_query] < 0])
        if new.size:
            counts = ch.counts(new)
            got = np.asarray(self.compute(new), self.values.dtype).reshape(int(counts.sum()), self.values.shape[1])
            need = self.used + got.shape[0]
            if need > self.values.shape[0]:
                grown = np.empty((max(need, 2 * self.values.shape[0], 1024), self.values.shape[1]), self.values.dtype)
                grown[: self.used] = self.values[: self.used]
                self.values = grown
            self.values[self.used : need] = got
            self.start[new] = self.used + np.cumsum(counts) - counts
            self.used = need
        out = self.values[self.start[channel_query] + (channel_at - ch.offsets[channel_query])]
        out.setflags(write=False)
        return out


#: The plan's fields: what is pickled (``QueryPlan.__getstate__``).
_FIELD_NAMES = tuple(QueryPlan.__dataclass_fields__)


def _check_fragment_isotope_channels(fragments: Channels | None, settings: ChannelSettings) -> None:
    """Refuse fragment channels that are not what ``settings`` makes:
    with ``fragment_isotopes`` n, each ion's isotopes 0..n−1 in order (n = 1:
    every isotope 0). The settings say whether a fragment's isotope is
    written and whether a scorer of monoisotopic ions may read the plan, so
    channels made otherwise (``with_fragment_isotopes`` put into a plan by
    ``replace``) were written as M0 three times and read back as such
    (Codex's review of ladder-evidence §1.3)."""
    if fragments is None or fragments.n == 0:
        return
    n = int(settings.fragment_isotopes)
    iso = fragments.isotope
    if n == 1:
        bad = bool((iso != 0).any())
    else:
        bad = bool((fragments.counts() % n).any()) or not bool((iso.reshape(-1, n) == np.arange(n, dtype=iso.dtype)).all())
    if bad:
        raise ValueError(f"the plan's fragment channels are not those of fragment_isotopes={n} (each ion's "
                         f"isotopes 0..{n - 1} in order): its settings and channels disagree")  # fmt: skip
    if n == 1:
        return
    # Each block of n is one ion's isotopes (Codex's re-review of §1.3: the
    # M+1 rows of two ions swapped kept isotopes 0, 1, 2 and gave evidence
    # keys 0, 7, 0): the same ion in every row, its m/z rising.
    for name in ("ion_type", "position", "fragment_charge", "loss", "evidence_key", "precursor_charge"):
        block = getattr(fragments, name).reshape(-1, n)
        if not bool((block == block[:, :1]).all()):
            raise ValueError(f"the plan's fragment isotope channels are not one ion's per block of {n}: their "
                             f"{name} differs within a block")  # fmt: skip
    if not bool((np.diff(fragments.mz.reshape(-1, n), axis=1) > 0).all()):
        raise ValueError(f"the plan's fragment isotope channels do not rise in m/z within each ion's block of {n}")


#: The target columns a plan's query table does not hold, so cannot vouch
#: for in a targets file read beside it (:meth:`QueryPlan.from_tables`).
_UNVOUCHED_TARGET_COLUMNS = ("rt_center", "rt_start", "rt_end", "scan", "rt_library", "rt_scale")


def _check_envelope(envelope: IsolationEnvelope, precursor_mz: np.ndarray) -> None:
    """Refuse an envelope that is not the plan's: one per query, isotopes
    exactly for the queries with a precursor m/z, and M0 at it."""
    if envelope.n_queries != precursor_mz.size:
        raise ValueError(f"an isolation envelope of {envelope.n_queries} queries for a plan of {precursor_mz.size}")
    has = ~np.isnan(precursor_mz)
    counts = envelope.counts()
    if not np.array_equal(counts > 0, has) or not np.array_equal(
        envelope.mz[envelope.offsets[:-1][has]], precursor_mz[has]
    ):
        raise ValueError("the isolation envelope does not belong to this plan (its M0 is not the precursor m/z)")


def _check_targets(targets: pa.Table, queries: pa.Table) -> None:
    """Refuse targets that are not the query table's, row by row: the same
    ``target_id`` and ``modified_sequence``, and a charge where the target
    has one (below 1 is none) equal to the query's. A reducer reads the
    sequence from the targets and the envelope is computed from the query
    table, so a same-length table of other peptides gave a conditional
    share of 1.33 (Codex's review of ladder-evidence §1.3), and a charge-3
    target was taken for a charge-2 query (its re-review)."""
    _check_target_charges(targets, queries.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int16))
    # And every column both hold, which a reducer reads from the targets
    # (the Claude review of §1.3: another plan's targets of the same ids,
    # sequences and charges flipped ``is_decoy`` and ``precursor_id``).
    shared = ("target_id", "modified_sequence", "precursor_id", "peptide_id", "is_decoy", "decoy_set")
    for name in (c for c in shared if c in queries.column_names and c in targets.column_names):
        a, b = targets.column(name), queries.column(name)
        if a.type != b.type:
            b = b.cast(a.type)
        same = pc.fill_null(pc.equal(a, b), False)
        both_null = pc.and_(a.is_null(), b.is_null())
        bad = pc.invert(pc.or_(same, both_null))
        if pc.any(bad).as_py():
            row = int(np.flatnonzero(bad.to_numpy(zero_copy_only=False))[0])
            raise ValueError(f"the targets are not the plan's: row {row}'s {name} is {a[row].as_py()!r} in the "
                             f"targets and {b[row].as_py()!r} in the query table")  # fmt: skip
    # A target's own precursor m/z, where it has one, is its query's.
    own = targets.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
    plan = queries.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
    bad = np.flatnonzero(~np.isnan(own) & (own != plan))
    if bad.size:
        row = int(bad[0])
        raise ValueError(f"the targets are not the plan's: row {row}'s precursor m/z is {own[row]!r} in the targets "
                         f"and {plan[row]!r} in the query table")  # fmt: skip


def _check_target_charges(targets: pa.Table, precursor_charge: np.ndarray) -> None:
    """Refuse a target whose own charge (below 1 or null: none) is not its
    query's: a query takes its target's charge, so they differ only where
    one was swapped under the other."""
    if "precursor_charge" not in targets.column_names or targets.num_rows != precursor_charge.size:
        return
    own = targets.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
    own = np.where(own >= 1, own, -1)
    bad = np.flatnonzero(own != np.where(precursor_charge >= 1, precursor_charge, -1))
    if bad.size:
        i = int(bad[0])
        raise ValueError(f"the targets are not the plan's: row {i}'s charge is {int(own[i])} in the targets and "
                         f"{int(precursor_charge[i])} in the plan (-1: none)")  # fmt: skip


_MIX = np.uint64(0x9E3779B97F4A7C15)


def _splitmix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, elementwise on uint64 (wrapping)."""
    x = x.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _source_digest(targets: pa.Table, precursor_charge: np.ndarray) -> np.ndarray:
    """Per query, a uint64 digest of its target's ``target_id`` and
    ``modified_sequence`` and its charge: each distinct sequence hashed once
    (xxh64), the rest mixed in elementwise, so it costs the distinct
    sequences, not the queries."""
    from constellation.core.ids import content_id

    n = targets.num_rows
    _, distinct, peptide = _peptides(targets.column("modified_sequence"))
    seq = np.fromiter((content_id(m) for m in distinct), np.uint64, len(distinct))
    h = np.where(peptide >= 0, seq[np.maximum(peptide, 0)] if seq.size else np.uint64(0), np.uint64(1))
    ids = targets.column("target_id").fill_null(-1).to_numpy().astype(np.int64).view(np.uint64)
    charge = np.asarray(precursor_charge, np.int64).view(np.uint64)
    with np.errstate(over="ignore"):
        out = _splitmix(h ^ _splitmix(ids + _MIX) ^ _splitmix(charge * _MIX + np.uint64(7)))
    return out.reshape(n) if out.size == n else np.zeros(n, np.uint64)


#: Set while the plan's own code makes a plan of parts it computed and holds
#: alone (:func:`_made`), which are frozen in place rather than copied.
_TRUSTED: contextvars.ContextVar[bool] = contextvars.ContextVar("constellation_sweep_plan_trusted", default=False)


def _made(**fields) -> QueryPlan:
    """A :class:`QueryPlan` of parts this module computed and nobody else
    holds: frozen in place, not copied."""
    token = _TRUSTED.set(True)
    try:
        return QueryPlan(**fields)
    finally:
        _TRUSTED.reset(token)


#: A plan's per-query arrays that say what its channels were computed from,
#: copied where given and frozen (:func:`_freeze`).
_PER_QUERY = ("precursor_charge", "precursor_mz", "precursor_mz_derived")


def _lock(value) -> None:
    if isinstance(value, np.ndarray):
        value.setflags(write=False)


def _locked_parts(value):
    """``value`` with its arrays made read-only (an array; a tuple of them,
    or of tuples; a dataclass of them such as an envelope), the same object
    returned: what a plan hands out of its cached properties (the Claude
    review of §1.3: ``plan.fragment_reach[0][0] = 99`` reached the gate)."""
    if isinstance(value, np.ndarray):
        _lock(value)
    elif isinstance(value, tuple):
        for v in value:
            _locked_parts(v)
    elif hasattr(value, "__dataclass_fields__"):
        for v in vars(value).values():
            _locked_parts(v)
    return value


def _freeze(plan: QueryPlan) -> None:
    """The plan's arrays made read-only once checked: its channels are held
    to its settings where it is made (``_check_fragment_isotope_channels``)
    and a scorer trusts that, so they cannot be changed after (Codex's
    re-review of §1.3). Run again on unpickling (``__setstate__``): pickle
    and deepcopy give writable arrays."""
    # Where a query is looked for (RT bounds, an assigned scan) is not its
    # chemistry and may be set after; what its channels are computed from is.
    for name in _PER_QUERY + ("source_digest",):
        _lock(getattr(plan, name, None))
    for part in (plan.isotopes, plan.fragments, plan.envelope):
        if part is not None:
            _locked_parts(part)


def _column_digest(h, column: pa.ChunkedArray | pa.Array) -> None:
    """Feed a column's values, by value (not by its buffers' layout), to ``h``."""
    a = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    h.update(str(a.type).encode() + b"|" + str(len(a)).encode() + b"|")
    valid = a.is_valid().to_numpy(zero_copy_only=False)
    h.update(np.packbits(np.asarray(valid, bool)).tobytes())
    if pa.types.is_string(a.type) or pa.types.is_large_string(a.type) or pa.types.is_binary(a.type):
        a = pc.fill_null(a, "")
        offsets_type = np.int64 if pa.types.is_large_string(a.type) else np.int32
        bufs = a.buffers()
        offsets = np.frombuffer(bufs[1], offsets_type)[a.offset:a.offset + len(a) + 1].astype(np.int64)
        data = np.frombuffer(bufs[2], np.uint8) if bufs[2] is not None else np.zeros(0, np.uint8)
        h.update((offsets - (offsets[0] if offsets.size else 0)).tobytes())
        if offsets.size:
            h.update(data[offsets[0]:offsets[-1]].tobytes())
    elif pa.types.is_boolean(a.type):
        h.update(np.asarray(pc.fill_null(a, False).to_numpy(zero_copy_only=False), bool).tobytes())
    else:
        values = pc.fill_null(a, 0) if a.null_count else a
        h.update(np.ascontiguousarray(values.to_numpy(zero_copy_only=False)).tobytes())


def _table_digest(table: pa.Table) -> str:
    """A BLAKE2b digest of a table's columns, by name and value."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    for name in table.column_names:
        h.update(name.encode() + b"\0")
        _column_digest(h, table.column(name))
    return h.hexdigest()


#: The metadata a plan digest covers: everything that says what its tables are.
_DIGESTED_META = (b"x.massspec.sweep.levels", b"x.massspec.sweep.loss_ids", _SETTINGS_KEY, _ABUNDANCE_KEY,
                  _ISOLATION_KEY, _ENVELOPE_KEY, _CHEMISTRY_KEY, _ENVELOPE_DIGEST_KEY)  # fmt: skip
#: And these where a plan records them (since the Claude review of §1.3), so
#: a plan written before them keeps its digest.
_DIGESTED_WHERE_GIVEN = (_TARGETS_DIGEST_KEY, _CHEMISTRY_DATA_KEY)


def _plan_digest(queries: pa.Table, channels: pa.Table, meta: dict) -> str:
    """A written plan's digest: its query and channel tables' columns and
    the metadata that says what they are (:data:`_DIGESTED_META`, the
    envelope's own digest among them)."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    for key in _DIGESTED_META:
        h.update(key + b"=" + meta.get(key, b"<none>") + b"\0")
    for key in _DIGESTED_WHERE_GIVEN:
        if key in meta:
            h.update(key + b"=" + meta[key] + b"\0")
    h.update(_table_digest(queries).encode())
    h.update(_table_digest(channels.select([c for c in SWEEP_CHANNEL_TABLE.names
                                            if c in channels.column_names])).encode())  # fmt: skip
    return h.hexdigest()


def _cast_channels(channels: pa.Table) -> pa.Table:
    """The channel table's columns in their schema's types, cast safely: a
    value that does not fit (an isotope of 256 for an int8) is refused, not
    narrowed (Codex's re-review of §1.3: int64 isotopes raised by 256 read
    as the same channels)."""
    out = channels
    for i, name in enumerate(out.column_names):
        if name not in SWEEP_CHANNEL_TABLE.names:
            continue
        want = SWEEP_CHANNEL_TABLE.field(name).type
        column = out.column(name)
        if column.type != want:
            try:
                column = column.cast(want, safe=True)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
                raise ValueError(f"the plan's channel column {name!r} does not fit {want}: {e}") from None
            out = out.set_column(i, pa.field(name, want, out.schema.field(name).nullable), column)
    return out


def _check_channel_order(channels: pa.Table, kinds: np.ndarray) -> None:
    """Refuse channels out of order: of each kind, queries ascending and
    each query's channels numbered 0, 1, ... in row order. The channels are
    read by position, so two rows swapped (a fragment's M+1 with another
    ion's) gave the evidence keys of other ions (Codex's re-review of §1.3)."""
    for kind in np.unique(kinds).tolist():
        rows = channels.filter(pa.array(kinds == kind))
        q = rows.column("query").to_numpy().astype(np.int64)
        c = rows.column("channel").to_numpy().astype(np.int64)
        if q.size and (np.diff(q) < 0).any():
            raise ValueError("the plan's channels are not in query order")
        if q.size:
            first = np.r_[True, q[1:] != q[:-1]]
            start = np.maximum.accumulate(np.where(first, np.arange(q.size), 0))
            if not np.array_equal(c, np.arange(q.size) - start):
                raise ValueError("the plan's channels are not numbered 0, 1, ... in order within each query: rows "
                                 "were moved")  # fmt: skip


def _same_envelope(a: IsolationEnvelope, b: IsolationEnvelope) -> bool:
    """Whether two envelopes hold the same values (NaN equal to NaN)."""
    for f in ("offsets", "mz", "share", "truncated", "modelled"):
        x, y = np.asarray(getattr(a, f)), np.asarray(getattr(b, f))
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            return False
    return True


def _check_legacy(settings: ChannelSettings, queries: pa.Table, channels: pa.Table, kinds: np.ndarray) -> None:
    """What a plan written before chemistry revisions were recorded must
    also hold, beside its chemistry (:func:`_verify_chemistry`):

    - no fragment isotope channels (``fragment_isotopes`` above 1): they
      were placed otherwise (on the ¹³C spacing, then at a mean that moved
      with the batch);
    - each query's fragment channels distinct ions: a reader from before
      §1.3 rewrites an expanded plan's isotopes as null and drops
      ``fragment_isotopes`` from its settings, so its M+1 and M+2 channels
      come back as M0, three of each ion (their m/z are then not the
      ladder's, and the chemistry check refuses them too)."""
    if settings.fragment_isotopes > 1:
        raise ValueError("this plan was written before chemistry revisions were recorded and makes fragment isotope "
                         "channels, which were placed otherwise then: compile its queries again")  # fmt: skip
    frag = channels.filter(pa.array(kinds == FRAGMENTS))
    if frag.num_rows:
        key = np.column_stack([frag.column(c).fill_null(-1).to_numpy().astype(np.int64)
                               for c in ("query", "ion_type", "position", "fragment_charge")]
                              + [_loss_codes(frag.column("loss_id"))])  # fmt: skip
        order = np.lexsort(key.T[::-1])
        k = key[order]
        if (k[1:] == k[:-1]).all(axis=1).any():
            raise ValueError("this plan names one fragment ion several times in a query, as a reader from before "
                             "fragment isotope channels writes an expanded plan: compile its queries again")  # fmt: skip


#: How far a stored m/z may sit from the one computed now (relative): a
#: chemistry change moves it by far more (``A[formula:H-2]K``'s precursor by
#: 1.5 Th); float rounding of the same computation by far less.
_MZ_RTOL = 1e-9
#: And a stored MS1 abundance (float32) from the one computed now.
_ABUNDANCE_ATOL = 1e-6


def _verify_chemistry(queries: pa.Table, channels: pa.Table, kinds: np.ndarray, settings: ChannelSettings,
                      levels: tuple[int, ...], loss_ids: tuple[str, ...]) -> None:  # fmt: skip
    """Refuse a plan whose chemistry is not this code's: each derived
    precursor m/z, every MS1 channel (its charges, isotopes, m/z and
    abundances, NaN where not modelled) and every fragment channel's m/z
    are computed again from the query table and held to what the plan
    stores (the envelope is held where it is read). For a plan written
    before chemistry revisions were recorded, or under other chemistry data
    (:func:`chemistry_data_digest`): judged by what it holds, not by a
    pattern over its sequences (the Claude review of §1.3: a formula
    written ``formula:``, and selenium, iron, ¹⁸O and ²H plans of MS1 alone,
    were read with the old chemistry's values)."""
    from constellation.massspec.peptide.fragment_envelope import _distinct_rows

    modseq = queries.column("modified_sequence")
    present, distinct, peptide = _peptides(modseq)
    parsed = [_peptidoform(m) for m in distinct]
    n = queries.num_rows
    charge = queries.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
    charge = np.where(charge >= 1, charge, -1)
    pmz = queries.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
    derived = np.asarray(queries.column("precursor_mz_derived").fill_null(False).to_numpy(zero_copy_only=False), bool)

    # Each derived precursor m/z, as the compile derives it.
    want = np.flatnonzero(derived & present & (charge >= 1))
    if np.flatnonzero(derived & ~(present & (charge >= 1))).size:
        raise ValueError("the plan says a precursor m/z was derived for a query with no sequence or charge")
    if want.size:
        used = np.unique(peptide[want])
        masses = peptide_masses([parsed[p] for p in used.tolist()]).numpy()
        z = charge[want]
        now = (masses[np.searchsorted(used, peptide[want])] + z * PROTON_MASS) / z.astype(np.float64)
        _held(pmz[want], now, want, "precursor m/z")

    # MS1: every channel, as the compile makes it.
    if 1 in levels:
        rows = channels.filter(pa.array(kinds == ISOTOPES))
        target_ids = queries.column("target_id").to_pylist()
        fresh = isotope_channels(parsed, peptide, charge, pmz, settings, target_ids=target_ids)
        stored_q = rows.column("query").to_numpy().astype(np.int64)
        stored_counts = np.bincount(stored_q, minlength=n) if stored_q.size else np.zeros(n, np.int64)
        if not np.array_equal(stored_counts, fresh.counts()):
            q = int(np.flatnonzero(stored_counts != fresh.counts())[0])
            raise ValueError(f"query {q}'s MS1 channels are not the ones its sequence gives under this code's "
                             f"chemistry: compile its queries again")  # fmt: skip
        iso = rows.column("isotope").to_numpy(zero_copy_only=False)
        zc = rows.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
        if (not np.array_equal(np.asarray(iso, np.int64), fresh.isotope.astype(np.int64))
                or not np.array_equal(zc, fresh.precursor_charge.astype(np.int64))):  # fmt: skip
            raise ValueError("the plan's MS1 channels are not the isotopes and charges its queries give under this "
                             "code's chemistry: compile its queries again")  # fmt: skip
        _held(rows.column("mz_theoretical").to_numpy().astype(np.float64), fresh.mz, stored_q, "MS1 m/z")
        a = rows.column("abundance").fill_null(np.nan).to_numpy().astype(np.float64)
        b = fresh.abundance.astype(np.float64)
        bad = (np.isnan(a) != np.isnan(b)) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) > _ABUNDANCE_ATOL)
        if bad.any():
            q = int(stored_q[np.flatnonzero(bad)[0]])
            raise ValueError(f"query {q}'s MS1 abundances are not the ones its sequence gives under this code's "
                             f"chemistry (an isotope binned otherwise, or a composition no longer modelled): "
                             f"compile its queries again")  # fmt: skip

    # Fragments: each channel's m/z, from the whole ladder of every loss the
    # plan names (a predictor's losses are placed where it says, not by the
    # rules: every one at every bond is a superset of either).
    rows = channels.filter(pa.array(kinds == FRAGMENTS))
    if rows.num_rows:
        q = rows.column("query").to_numpy().astype(np.int64)
        pep = peptide[q]
        if (pep < 0).any():
            raise ValueError("the plan has fragment channels for a query with no sequence")
        used = np.unique(pep)
        fcharge = rows.column("fragment_charge").fill_null(-1).to_numpy().astype(np.int64)
        ion_type = rows.column("ion_type").fill_null(-1).to_numpy().astype(np.int64)
        types = tuple(IonType(t) for t in np.unique(ion_type).tolist() if t in {int(x) for x in IonType})
        if len(types) != np.unique(ion_type).size or (fcharge < 1).any():
            raise ValueError("the plan's fragment channels name an ion series or charge the ladder does not make")
        ladder = fragment_ladder_arrays_batch([parsed[p] for p in used.tolist()], ion_types=types,
                                              max_fragment_charge=int(fcharge.max()), neutral_losses=loss_ids,
                                              loss_rules=False)  # fmt: skip
        names = ("",) + ladder.loss_ids
        loss_name = pc.fill_null(rows.column("loss_id"), "").to_pylist()
        try:
            loss = np.fromiter((names.index(x) for x in loss_name), np.int64, len(loss_name))
        except ValueError:
            raise ValueError("the plan's fragment channels name a loss its metadata does not") from None
        lp = np.repeat(np.arange(used.size, dtype=np.int64), np.diff(ladder.offsets))
        lkey = np.column_stack([lp, ladder.ion_type.astype(np.int64), ladder.position.astype(np.int64),
                                ladder.charge.astype(np.int64), ladder.loss.astype(np.int64)])  # fmt: skip
        skey = np.column_stack([np.searchsorted(used, pep), ion_type,
                                rows.column("position").fill_null(-1).to_numpy().astype(np.int64), fcharge, loss])
        both, inverse = _distinct_rows(np.concatenate([lkey, skey]))
        at = np.full(both.shape[0], -1, np.int64)
        at[inverse[: lkey.shape[0]]] = np.arange(lkey.shape[0])
        found = at[inverse[lkey.shape[0]:]]
        if (found < 0).any():
            bad = int(q[np.flatnonzero(found < 0)[0]])
            raise ValueError(f"query {bad}'s fragment channels name an ion its sequence does not have: compile its "
                             f"queries again")  # fmt: skip
        iso = rows.column("isotope").fill_null(0).to_numpy().astype(np.int64)
        stored = rows.column("mz_theoretical").to_numpy().astype(np.float64)
        mono = iso == 0
        _held(stored[mono], ladder.mz[found[mono]], q[mono], "fragment m/z")
        # And every isotope row, where the compile places it (the second
        # Claude review of §1.3, M-A: only M0 was compared, the one row a
        # change of element data never moves, so a plan of other data was
        # read with its M+1 and M+2 stale, 0.66 ppm for ¹⁵N's mass +1 mDa and
        # 8.9 ppm for ³⁴S's, and written again as current).
        width = int(settings.fragment_isotopes)
        if width > 1 and (~mono).any():
            from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
            from constellation.massspec.peptide.fragment_envelope import isotope_defects

            if (iso < 0).any() or (iso >= width).any():
                raise ValueError(f"the plan's fragment channels name isotopes outside 0..{width - 1}")
            heads = np.flatnonzero(mono)
            head_of = np.maximum.accumulate(np.where(mono, np.arange(iso.size), 0))
            if not np.array_equal(iso, np.arange(iso.size) - head_of):
                raise ValueError("the plan's fragment isotope channels are not each ion's 0, 1, ... in order")
            defects = isotope_defects(parsed, peptide[q[heads]], ion_type[heads], rows.column("position")
                                      .fill_null(-1).to_numpy().astype(np.int64)[heads], loss[heads], width)  # fmt: skip
            ion = np.searchsorted(heads, head_of, side="left")
            z = fcharge.astype(np.float64)
            now = ladder.mz[found[heads]][ion] + (iso * ISOTOPE_MASS_DIFF + defects[ion, iso]) / z
            now = np.where(mono, ladder.mz[found[heads]][ion], now)
            _held(stored[~mono], now[~mono], q[~mono], "fragment isotope m/z")


def _held(stored: np.ndarray, now: np.ndarray, query: np.ndarray, what: str) -> None:
    """Refuse a stored m/z that is not the one computed now (within float
    rounding, :data:`_MZ_RTOL`)."""
    bad = ~np.isclose(stored, now, rtol=_MZ_RTOL, atol=0.0, equal_nan=True)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"query {int(query[i])}'s {what} is {stored[i]!r} in the plan and {now[i]!r} under this "
                         f"code's chemistry: compile its queries again")  # fmt: skip


#: Channel rows :func:`_check_channel_values` holds at once.
_CHECK_ROWS = 1 << 20


#: The fragment abundance sources whose values are shares of an ion group's
#: whole, so in [0, 1] (NaN where not modelled); another source's are any
#: non-negative scale (``FragmentAbundance``).
_SHARE_SOURCES = frozenset({"unmodelled", "uniform", "library"})


def _check_channel_values(channels: pa.Table, kinds: np.ndarray, queries: pa.Table, settings: ChannelSettings,
                          *, rows: int = _CHECK_ROWS, fragment_shares: bool = True) -> None:  # fmt: skip
    """Refuse channel rows that contradict their query or cannot be (the
    Claude review of §1.3: ``from_tables`` took them as they stood): an m/z
    that is not finite and positive; an MS1 abundance outside [0, 1] (NaN:
    not modelled), or an infinite one; an MS1 channel without an isotope
    (read as 0, a second M0); a fragment of another precursor charge than
    its query's, or an MS1 channel of another where it is looked for at its
    own (no ``charge_range``); and fragment evidence keys that are not the
    rank of each (ion type, position) in its query, as the compile numbers
    them. Checked ``rows`` rows at a time, cut where a query's channels of a
    kind end, so a plan's read holds a slice's temporaries, not the
    plan's (they were 0.3 GB at 200,000 queries)."""
    qcharge = queries.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
    n = channels.num_rows
    query = channels.column("query").to_numpy()
    if n and (int(query.min()) < 0 or int(query.max()) >= qcharge.size):
        raise ValueError("a plan's channels name a query it does not have")
    ends = np.flatnonzero((query[1:] != query[:-1]) | (kinds[1:] != kinds[:-1])) + 1
    start = 0
    while start < n:
        stop = start + rows
        if stop < n:
            at = int(np.searchsorted(ends, stop))
            stop = int(ends[at]) if at < ends.size else n
        stop = min(stop, n)
        _check_channel_slice(channels.slice(start, stop - start), kinds[start:stop], qcharge, settings, start,
                             fragment_shares)  # fmt: skip
        start = stop


def _check_channel_slice(channels: pa.Table, kinds: np.ndarray, qcharge: np.ndarray, settings: ChannelSettings,
                         offset: int, fragment_shares: bool = True) -> None:  # fmt: skip
    """:func:`_check_channel_values` of whole queries' rows (``offset``: the
    first row's number in the plan's table)."""
    mz = channels.column("mz_theoretical").fill_null(np.nan).to_numpy().astype(np.float64)
    if not (np.isfinite(mz) & (mz > 0)).all():
        raise ValueError("a plan's channel m/z are finite and positive")
    ab = channels.column("abundance").fill_null(np.nan).to_numpy().astype(np.float64)
    ms1 = kinds == ISOTOPES
    # An MS1 channel's abundance is its isotope's share; a fragment's is what
    # its abundance source gives (``FragmentAbundance``: shares from a
    # library or the classic series, any scale from another source).
    if (ms1 & ((ab < 0) | (ab > 1.0 + 1e-6))).any():
        raise ValueError("a plan's MS1 channel abundances are shares, in [0, 1] (NaN where not modelled)")
    if np.isinf(ab).any():
        raise ValueError("a plan's channel abundances are finite (NaN where not modelled)")
    # A fragment's too: never negative, and a share where its source gives
    # shares (the second Claude review of §1.3, L-6: 7 and -1 were read).
    frag = kinds == FRAGMENTS
    if (frag & (ab < 0)).any():
        raise ValueError("a plan's fragment channel abundances are not negative (NaN where not modelled)")
    if fragment_shares and (frag & (ab > 1.0 + 1e-6)).any():
        raise ValueError("a plan's fragment channel abundances are shares of their ion group, in [0, 1] (NaN where "
                         "not modelled), as its abundance source gives them")  # fmt: skip
    if frag.any():
        # A fragment's charge is one the compile makes for its query (1 up
        # to the ceiling its precursor charge allows), and its bond one of
        # its peptide's (L-6: charges 0, -1 and 5 of a 2+ precursor, and
        # negative bonds, were read).
        fz = channels.column("fragment_charge").fill_null(0).to_numpy().astype(np.int64)
        fq = channels.column("query").to_numpy().astype(np.int64)
        ceiling = settings.fragment_charge_ceiling(qcharge[fq])
        bad = frag & ((fz < 1) | (fz > ceiling))
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"query {int(fq[i])}'s channel {offset + i} is of fragment charge {int(fz[i])}, which "
                             f"its precursor charge does not make (1 to {int(ceiling[i])})")  # fmt: skip
        position = channels.column("position").fill_null(-1).to_numpy().astype(np.int64)
        if (frag & (position < 0)).any():
            raise ValueError("a plan's fragment channels each name a bond of their peptide (a position from 0)")
    if ms1.any() and channels.column("isotope").filter(pa.array(ms1)).null_count:
        raise ValueError("a plan's MS1 channels each name their isotope")
    q = channels.column("query").to_numpy().astype(np.int64)
    z = channels.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
    own = qcharge[q]
    wrong = frag & (z != np.where(own >= 1, own, -1))
    if settings.charge_range is None:
        wrong |= ms1 & (own >= 1) & (z != own)
    if wrong.any():
        i = int(np.flatnonzero(wrong)[0])
        raise ValueError(f"query {int(q[i])}'s channel {offset + i} is of precursor charge {int(z[i])} and its "
                         f"query of {int(own[i])}")  # fmt: skip
    if frag.any():
        # The compile's key: the rank of (ion type, position) in its query,
        # so one ion at two charges, with a loss or at its isotopes is one
        # piece of evidence (``fragment_channels``).
        rows = channels.filter(pa.array(frag))
        fq = rows.column("query").to_numpy().astype(np.int64)
        ion = (fq << 24) | (rows.column("ion_type").fill_null(0).to_numpy().astype(np.int64) << 16) \
            | rows.column("position").fill_null(0).to_numpy().astype(np.int64)
        distinct, rank = np.unique(ion, return_inverse=True)
        first = np.searchsorted(distinct, fq << 24)
        want = rank.reshape(-1) - first
        have = rows.column("evidence_key").fill_null(-1).to_numpy().astype(np.int64)
        if not np.array_equal(want, have):
            i = int(np.flatnonzero(want != have)[0])
            raise ValueError(f"query {int(fq[i])}'s fragment evidence keys are not one per ion (type and position) "
                             f"in its order: the plan's channels were edited")  # fmt: skip


def _loss_codes(names: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """Each row's loss as a code (0 for none)."""
    encoded = pc.dictionary_encode(pc.fill_null(names, ""))
    if isinstance(encoded, pa.ChunkedArray):
        encoded = encoded.combine_chunks()
    return encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64)


def _peptides(modseq: pa.ChunkedArray | pa.Array) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Which targets have a sequence, their distinct sequences (in order of
    first appearance) and each target's index into them (-1 for none): how
    a compile and a plan read again both see them."""
    n = len(modseq)
    present = np.asarray(pc.fill_null(pc.not_equal(modseq, ""), False).to_numpy(zero_copy_only=False), dtype=bool)
    distinct = pc.unique(modseq.filter(pa.array(present))).to_pylist() if present.any() else []
    peptide = np.full(n, -1, dtype=np.int64)
    if distinct:
        at = pc.index_in(modseq, value_set=pa.array(distinct, pa.string())).to_numpy(zero_copy_only=False)
        peptide = np.where(present, np.nan_to_num(np.asarray(at, dtype=np.float64), nan=-1), -1).astype(np.int64)
    return present, distinct, peptide


def _plan_envelope(modseq, precursor_charge: np.ndarray, precursor_mz: np.ndarray,
                   isolation: Isolation) -> IsolationEnvelope:  # fmt: skip
    """The precursor envelope a fragment level is isolated by (§1.2): from
    the sequence wherever it can be computed, the plan's precursor m/z as
    its M0. Each query's depends on its own sequence, charge and m/z alone
    (``isotope_distributions`` row by row), so a compile in chunks and a
    plan read again give the same bits."""
    _, distinct, peptide = _peptides(modseq)
    parsed = [_peptidoform(m) for m in distinct]
    charge = np.where(precursor_charge >= 1, precursor_charge, -1).astype(np.int64)
    return isolation_envelopes(parsed, peptide, charge, precursor_mz, isolation)


def _source_queries(queries: pa.Table) -> np.ndarray | None:
    """A plan taken from another's query numbers there (None when they are
    its own). Until 2026-11-09 a plan on disk forgot them, so a taken plan
    swept on disk named its queries 0, 1, ... and in memory by their
    numbers in the whole plan (review by Codex)."""
    if "source_query" not in queries.column_names:
        return None
    ids = queries.column("source_query").to_numpy().astype(np.int64)
    return None if np.array_equal(ids, np.arange(ids.size)) else ids


def _channel_table(c: Channels, *, fragment_isotopes: bool = False) -> pa.Table:
    """``c`` as :data:`SWEEP_CHANNEL_TABLE` rows. A fragment's isotope is
    written where the plan makes fragment isotope channels
    (``ChannelSettings.fragment_isotopes`` above 1), and is null otherwise,
    as before them; read back, a null is 0."""
    frag = c.kind == FRAGMENTS
    n = c.n
    none = np.ones(n, dtype=bool)
    loss_names = pa.array([None, *c.loss_ids], pa.string())
    return pa.table(
        {
            "kind": pa.array(np.full(n, c.kind, np.int8)),
            "query": pa.array(c.query_of().astype(np.int32)),
            "channel": pa.array(c.ordinal().astype(np.int32)),
            "mz_theoretical": pa.array(c.mz),
            "precursor_charge": pa.array(c.precursor_charge),
            "isotope": pa.array(c.isotope, mask=none if frag and not fragment_isotopes else None),
            "ion_type": pa.array(c.ion_type, mask=None if frag else none),
            "position": pa.array(c.position, mask=None if frag else none),
            "fragment_charge": pa.array(c.fragment_charge, mask=None if frag else none),
            "loss_id": loss_names.take(pa.array(c.loss.astype(np.int64))) if frag else pa.nulls(n, pa.string()),
            "abundance": pa.array(c.abundance, mask=np.isnan(c.abundance)),
            "evidence_key": pa.array(c.evidence_key),
            "tolerance": pa.nulls(n, pa.float64()) if c.tolerance is None else pa.array(c.tolerance),
            "tolerance_unit": pa.nulls(n, pa.string()) if c.tolerance is None else pa.array([c.tolerance_unit] * n),
        },
        schema=SWEEP_CHANNEL_TABLE,
    )


def _channels_from_table(kind: int, rows: pa.Table, n_queries: int, loss_ids: tuple[str, ...]) -> Channels:
    def col(name, dtype, fill):
        return rows.column(name).fill_null(fill).to_numpy().astype(dtype)

    query = rows.column("query").to_numpy()
    offsets = np.zeros(n_queries + 1, dtype=np.int64)
    np.cumsum(np.bincount(query, minlength=n_queries), out=offsets[1:])
    names = rows.column("loss_id")
    found = pc.index_in(names, value_set=pa.array(list(loss_ids), pa.string()))
    unknown = pc.and_(names.is_valid(), found.is_null())
    if pc.any(unknown).as_py():
        raise ValueError(f"channels name losses the plan does not list ({loss_ids}): "
                         f"{pc.unique(names.filter(unknown)).to_pylist()[:5]}")  # fmt: skip
    loss = found.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int16) + 1
    own = "tolerance" in rows.column_names and rows.num_rows > 0 and rows.column("tolerance").null_count == 0
    if "tolerance" in rows.column_names and rows.num_rows:
        tol, unit = rows.column("tolerance"), rows.column("tolerance_unit")
        # A tolerance and its unit, row by row; and a kind's channels all
        # with one or all without. A table with some was read as having
        # none, so an explicit 0.7 Da became the level's 20 ppm (Codex's
        # second review of §1.5).
        if pc.any(pc.xor(tol.is_null(), unit.is_null())).as_py():
            raise ValueError("a channel's tolerance and its unit are set together or not at all")
        if 0 < tol.null_count < rows.num_rows:
            raise ValueError(f"{rows.num_rows - tol.null_count} of {rows.num_rows} channels of one kind have "
                             "tolerances of their own and the rest none: give every channel of the kind one, "
                             "or none")  # fmt: skip
    units = pc.unique(rows.column("tolerance_unit")).to_pylist() if own else []
    if len(units) > 1:
        raise ValueError(f"channels of one kind with tolerances in several units: {units}")
    return Channels(
        kind=kind,
        offsets=offsets,
        mz=rows.column("mz_theoretical").to_numpy(),
        precursor_charge=col("precursor_charge", np.int8, 0),
        isotope=col("isotope", np.int8, 0),
        ion_type=col("ion_type", np.int8, -1),
        position=col("position", np.int32, -1),
        fragment_charge=col("fragment_charge", np.int32, -1),
        loss=loss,
        abundance=rows.column("abundance").to_numpy(zero_copy_only=False).astype(np.float32),
        evidence_key=col("evidence_key", np.int32, 0),
        loss_ids=loss_ids,
        tolerance=rows.column("tolerance").to_numpy().astype(np.float64) if own else None,
        tolerance_unit=units[0] if own else None,
    )


# ── compiling ─────────────────────────────────────────────────────────


def _peptidoform(modseq: str) -> Peptidoform:
    p = parse_proforma(modseq)
    if not isinstance(p, Peptidoform):
        raise ValueError(
            f"XIC extraction supports linear peptidoforms; {modseq!r} parsed to "
            f"{type(p).__name__}"
        )
    return p


def _rt_bounds(t: pa.Table, rt_window: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Explicit [start, end] wins; else center ± window; else unbounded. A
    NaN bound bounds nothing, as it did not in the extractor, whose
    bisection over retention times put a NaN before the first scan (as a
    lower bound) and after the last (as an upper one)."""

    def values(name: str) -> tuple[np.ndarray, np.ndarray]:
        col = t.column(name)
        return (
            np.asarray(col.is_valid(), dtype=bool),
            col.fill_null(0.0).to_numpy(zero_copy_only=False).astype(np.float64),
        )

    (has_s, start), (has_e, end), (has_c, center) = (
        values(n) for n in ("rt_start", "rt_end", "rt_center")
    )
    explicit = has_s & has_e
    lo = np.where(explicit, start, -np.inf)
    hi = np.where(explicit, end, np.inf)
    if rt_window is not None:
        windowed = ~explicit & has_c
        lo = np.where(windowed, center - rt_window, lo)
        hi = np.where(windowed, center + rt_window, hi)
    return np.where(np.isnan(lo), -np.inf, lo), np.where(np.isnan(hi), np.inf, hi)


def check_rt_window(targets: pa.Table) -> None:
    """Raise ``ValueError`` when an RT window cannot be drawn for these
    targets. A window is drawn around ``rt_center``, which is in the
    run's own seconds; a target whose only time is a library's on a
    model's scale (``rt_library`` on ``rt_scale``) has none, and
    windowing it would gate on the wrong clock. Refused rather than done,
    or silently widened to the whole run."""
    import pyarrow.compute as pc

    t = cast_to_schema(targets, XIC_TARGET_TABLE)
    scale = t.column("rt_scale")
    model = pc.and_(
        pc.and_(pc.is_valid(scale), pc.not_equal(pc.fill_null(scale, ""), "observed")),
        pc.and_(pc.is_valid(t.column("rt_library")), pc.is_null(t.column("rt_center"))),
    )
    explicit = pc.and_(pc.is_valid(t.column("rt_start")), pc.is_valid(t.column("rt_end")))
    model = pc.and_(model, pc.invert(explicit))
    n = pc.sum(model).as_py() or 0
    if n:
        scales = sorted(set(scale.filter(model).to_pylist()))
        raise ValueError(
            f"{n} targets carry retention times on {', '.join(scales)}, not this run's seconds: an "
            f"RT window cannot be drawn around them until they are mapped onto the run (calibration "
            f"comes with the search); drop the RT window, or give rt_start / rt_end"
        )


#: Targets compiled at once. What a compile holds per target (its parsed
#: peptide, its whole candidate ladder of some 80 ions before the top N are
#: kept) is bounded by this, not by the number of targets: at 964k targets
#: the ladder alone took over 10 GB before 2026-11-09.
COMPILE_CHUNK = 1 << 16


def compile_queries(
    targets: pa.Table,
    *,
    levels: Sequence[int],
    channels: ChannelSettings = ChannelSettings(),
    rt_window: float | None = None,
    assigned_scans_only: bool = False,
    derive_precursor_mz: bool = True,
    fragment_abundance: FragmentAbundance = UNMODELLED,
    chunk_targets: int | None = COMPILE_CHUNK,
    acquired_ranges: Any = None,
    isolation: Isolation | None = None,
) -> QueryPlan:
    """Compile extraction targets into a sweep's queries.

    ``levels`` are the MS levels to match at: 1 for precursor isotopes,
    2 (or higher) for fragments; ``channels`` says which isotopes and
    fragment ions they are (``massspec.peptide.channels``), and
    ``fragment_abundance`` where fragment abundances come from (looked up
    by each target's ``precursor_id``). A target that can define no
    channels of a level asked for is an error when it would then be
    matched at nothing, as the scan-major extractor's were (a bare m/z at
    MS2 alone, a sequence with no charge); otherwise it simply has none of
    that kind.

    ``acquired_ranges`` is the m/z range the MS2 scans acquire: a table of
    ranges by isolation window
    (:func:`~constellation.massspec.acquisition_structure.acquired_ranges`,
    ``isolation_lower`` / ``isolation_upper`` / ``scan_window_lower`` /
    ``scan_window_upper``), a mapping ``{(isolation_lower,
    isolation_upper): (lower, upper)}``, or one ``(lower, upper)`` for every
    MS2 scan. A fragment channel outside the range of every window its
    query is matched in is not made, and the top N are chosen among the
    rest (review of 2026-11-10, C6); a window that records no range
    restricts nothing. None (the default) makes every channel.

    ``isolation`` (``sweep.isolation.Isolation``, the rectangle filter and
    epsilon 1e-3 by default) is how a fragment level's queries are
    isolated: each query's precursor envelope is computed with the plan,
    and a query is matched in every MS2 scan whose window transmits one of
    its isotopes with a share of at least epsilon (ladder-evidence plan
    §1.2), the acquired ranges above included.

    Vectorized over targets: each distinct sequence is parsed once and
    its envelope and ladder built once; nothing else runs per target in
    Python (1.3 ms a target at proteome scale until 2026-11-07). Targets
    are compiled ``chunk_targets`` at a time, in order of precursor id (so
    a fragment library sorted by precursor is read a few row groups per
    chunk), and the plan is the same, bit for bit, whatever the chunk.
    The abundance source's ``report`` is the whole compile's, every
    chunk's counts summed; until 2026-11-11 it held the last chunk's
    (review of 2026-11-10, C11).

    A compile in which decoys have no fragment of positive abundance far
    more often than targets (at least 5 % of decoys, and 10 times the
    targets' rate) is refused: the decoys have lost their library link (a
    PSM decoy without its precursor id, a library without decoys), and
    target-decoy competition on such queries passes nearly every target
    (review of 2026-11-10, C5). Nothing is dropped; scattered precursors
    without a fragment compile as before.
    """
    levels = tuple(sorted(set(int(x) for x in levels)))
    if not levels or min(levels) < 1:
        raise ValueError(f"levels must be MS levels ≥ 1; got {levels!r}")
    isolation = Isolation() if isolation is None else isolation
    t = cast_to_schema(targets, XIC_TARGET_TABLE)
    n = t.num_rows
    if rt_window is not None:
        check_rt_window(t)
    want_frag = any(level >= 2 for level in levels)
    if want_frag and 1 not in levels:
        _check_fragment_targets(t)
    ranges = _ranges_table(acquired_ranges) if want_frag and acquired_ranges is not None else None
    key = t.column("precursor_id").fill_null(np.iinfo(np.int64).max).to_numpy().astype(np.int64)
    report = getattr(fragment_abundance, "report", None)
    if want_frag and isinstance(report, dict):
        report.clear()  # this compile's, from its first chunk
    prepare = getattr(fragment_abundance, "prepare", None) if want_frag else None
    if prepare is not None:
        prepare(key[key != np.iinfo(np.int64).max])
    try:
        kwargs = dict(levels=levels, channels=channels, rt_window=rt_window, assigned_scans_only=assigned_scans_only,
                      derive_precursor_mz=derive_precursor_mz, fragment_abundance=fragment_abundance,
                      acquired_ranges=ranges, isolation=isolation)  # fmt: skip
        if chunk_targets is None or n <= chunk_targets:
            plan = _compile(t, **kwargs)
        else:
            if chunk_targets < 1:
                raise ValueError(f"chunk_targets must be at least 1, got {chunk_targets}")
            order = np.argsort(key, kind="stable")
            plans = [_compile(t.take(pa.array(order[i:i + chunk_targets])), **kwargs)
                     for i in range(0, n, chunk_targets)]  # fmt: skip
            plan = _join_plans(t, order, plans)
            whole = plan.fragment_abundance.get("report")
            current = getattr(fragment_abundance, "report", None)
            if isinstance(whole, dict) and isinstance(current, dict):
                current.clear()
                current.update(copy.deepcopy(whole))
    finally:
        release = getattr(fragment_abundance, "release", None)
        if prepare is not None and release is not None:
            release()
    _refuse_lopsided_decoys(plan.fragment_abundance.get("report"))
    return plan


#: A compile is refused when at least this share of its decoys has no
#: fragment of positive abundance, and that is at least
#: :data:`LOPSIDED_DECOY_RATIO` times the targets' share (C5).
LOPSIDED_DECOY_SHARE = 0.05
LOPSIDED_DECOY_RATIO = 10.0


def _refuse_lopsided_decoys(report: dict | None) -> None:
    """Raise when the decoys of a compile have lost their library link
    (:func:`compile_queries`): a report's ``no_positive_fragment`` split by
    target and decoy is lopsided."""
    if not report:
        return
    decoys = int(report.get("fragment_queries_decoys") or 0)
    targets = int(report.get("fragment_queries_targets") or 0)
    if decoys == 0 or targets == 0:
        return
    decoy_rate = int(report.get("no_positive_fragment_decoys") or 0) / decoys
    target_rate = int(report.get("no_positive_fragment_targets") or 0) / targets
    if decoy_rate >= LOPSIDED_DECOY_SHARE and decoy_rate >= LOPSIDED_DECOY_RATIO * target_rate:
        raise ValueError(
            f"{decoy_rate:.1%} of decoys ({report.get('no_positive_fragment_decoys')} of {decoys}) have no fragment "
            f"the library gives a positive abundance, against {target_rate:.1%} of targets: the decoys have lost "
            f"their library link (decoy targets without their precursor ids, or a library that holds no decoys), "
            f"and competition between targets and such decoys passes nearly every target"
        )


#: The columns of a table of acquired ranges by isolation window.
_RANGE_COLUMNS = ("isolation_lower", "isolation_upper", "scan_window_lower", "scan_window_upper")


def _ranges_table(ranges: Any) -> pa.Table:
    """``compile_queries``'s ``acquired_ranges`` as one table of
    :data:`_RANGE_COLUMNS` (null isolation bounds: every query's window;
    a null range: unknown)."""
    if isinstance(ranges, pa.Table):
        missing = [c for c in _RANGE_COLUMNS if c not in ranges.column_names]
        if missing:
            raise ValueError(f"acquired_ranges needs the columns {', '.join(_RANGE_COLUMNS)}; missing {missing}")
        return ranges.select(list(_RANGE_COLUMNS)).cast(pa.schema([(c, pa.float64()) for c in _RANGE_COLUMNS]))
    if isinstance(ranges, dict):
        rows = [(float(w[0]), float(w[1]), r[0], r[1]) for w, r in ranges.items()]
    else:
        lo, hi = ranges
        rows = [(None, None, lo, hi)]
    cols = list(zip(*rows)) if rows else [[], [], [], []]
    return pa.table({c: pa.array([None if v is None else float(v) for v in col], pa.float64())
                     for c, col in zip(_RANGE_COLUMNS, cols, strict=True)})  # fmt: skip


def _query_ranges(ranges: pa.Table, envelope: IsolationEnvelope, isolation: Isolation) -> tuple[np.ndarray, np.ndarray]:
    """Each query's acquired m/z range at MS2: the envelope of the ranges of
    the windows it is matched in, as the sweep decides it
    (``isolation.window_pairs``: a window transmitting one of its eligible
    isotopes; every window for a query with no precursor m/z, and every
    window without bounds for any query). ``(-inf, inf)`` where one of
    them records no range, or none holds it."""
    from constellation.massspec.sweep.isolation import iter_window_pairs

    def col(name: str) -> np.ndarray:
        return ranges.column(name).fill_null(np.nan).to_numpy(zero_copy_only=False).astype(np.float64)

    ilo, ihi, slo, shi = (col(c) for c in _RANGE_COLUMNS)
    n = envelope.n_queries
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    unknown = np.zeros(n, dtype=bool)
    seen = np.zeros(n, dtype=bool)
    unknown_w = np.isnan(slo) | np.isnan(shi)
    # An unknown range is flagged, not compared: no NaN enters a minimum.
    slo, shi = np.where(unknown_w, np.inf, slo), np.where(unknown_w, -np.inf, shi)
    points = envelope.points(isolation.epsilon)
    for windows, queries in iter_window_pairs(ilo, ihi, points, np.arange(n, dtype=np.int64), isolation):
        np.minimum.at(lo, queries, slo[windows])
        np.maximum.at(hi, queries, shi[windows])
        np.logical_or.at(unknown, queries, unknown_w[windows])
        seen[queries] = True
    unrestricted = unknown | ~seen
    return np.where(unrestricted, -np.inf, lo), np.where(unrestricted, np.inf, hi)


def _check_fragment_targets(t: pa.Table) -> None:
    """At MS2 alone, a target that can define no fragments is an error, the
    first in target order named (as the extractor did before matching)."""
    modseq = t.column("modified_sequence")
    present = np.asarray(pc.fill_null(pc.not_equal(modseq, ""), False).to_numpy(zero_copy_only=False), dtype=bool)
    charge = t.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
    bad = np.flatnonzero(~present | (charge < 1))
    if bad.size:
        i = int(bad[0])
        target = t.column("target_id")[i].as_py()
        if not present[i]:
            raise ValueError(
                f"target {target}: MS2 fragment extraction requires "
                "modified_sequence (a bare-m/z target cannot define fragments)"
            )
        raise ValueError(f"target {target}: MS2 extraction requires precursor_charge")


def _join_plans(t: pa.Table, order: np.ndarray, plans: list[QueryPlan]) -> QueryPlan:
    """Plans compiled from ``t.take(order)`` chunk by chunk, as one plan of
    ``t`` in its own order."""
    inverse = np.empty(order.size, dtype=np.int64)
    inverse[order] = np.arange(order.size, dtype=np.int64)

    def per_query(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for p in plans])[inverse]

    def channels(name: str) -> Channels | None:
        parts = [getattr(p, name) for p in plans]
        return None if parts[0] is None else concat_channels(parts).take(inverse)

    envelopes = [p.envelope for p in plans]
    envelope = None if envelopes[0] is None else IsolationEnvelope.concat(envelopes).take(inverse)

    described = dict(plans[0].fragment_abundance)
    if "report" in described:
        report: dict[str, Any] = {}
        for p in plans:
            _merge_report(report, p.fragment_abundance.get("report") or {})
        described["report"] = report
    first = plans[0]
    return _made(
        targets=t,
        levels=first.levels,
        precursor_charge=per_query("precursor_charge"),
        precursor_mz=per_query("precursor_mz"),
        precursor_mz_derived=per_query("precursor_mz_derived"),
        rt_lo=per_query("rt_lo"),
        rt_hi=per_query("rt_hi"),
        assigned_scan=per_query("assigned_scan"),
        isotopes=channels("isotopes"),
        fragments=channels("fragments"),
        settings=first.settings,
        fragment_abundance=described,
        isolation=first.isolation,
        envelope=envelope,
    )


def _ms1_bounds(queries: pa.Table) -> dict[str, np.ndarray | None]:
    """A plan's own MS1 bounds as written, a null taking the row's ``rt_lo``
    / ``rt_hi`` (what the schema says a null is). The two are set together
    or not at all, row by row, and a NaN is refused: until Codex's second
    review of §1.5 a null became NaN, and a precursor-major unit's span of
    MS1 times (a min and max over its queries) was NaN with it, so it read
    no MS1 at all (a share of 1 scan-major read 0 precursor-major)."""
    have = {"ms1_rt_lo", "ms1_rt_hi"} & set(queries.column_names)
    if len(have) == 1:
        # One column alone is a bound half given, not none (Codex's third
        # review of §1.5: an ``ms1_rt_hi`` column alone read as unbounded).
        raise ValueError(f"a query table's MS1 bounds are two columns, ms1_rt_lo and ms1_rt_hi: it has "
                         f"{next(iter(have))} alone")  # fmt: skip
    if not have:
        return {}
    lo, hi = queries.column("ms1_rt_lo"), queries.column("ms1_rt_hi")
    if lo.null_count == queries.num_rows and hi.null_count == queries.num_rows:
        return {}
    unpaired = pc.xor(lo.is_null(), hi.is_null())
    if pc.any(unpaired).as_py():
        raise ValueError("a query's MS1 bounds (ms1_rt_lo, ms1_rt_hi) are set together or not at all: "
                         f"{pc.sum(unpaired).as_py()} rows set one")  # fmt: skip
    out = {}
    for name, column, fallback, unbounded in (("ms1_rt_lo", lo, "rt_lo", -np.inf), ("ms1_rt_hi", hi, "rt_hi", np.inf)):
        given = column.to_numpy(zero_copy_only=False)
        values = np.asarray(given, np.float64)
        if np.isnan(values[~np.asarray(column.is_null().to_numpy(zero_copy_only=False), bool)]).any():
            raise ValueError(f"{name} holds NaN: an MS1 bound is a time, or null for the query's own")
        # The row's own bound, a NaN of it unbounded as the plan reads it
        # (Codex's fourth review of §1.5: a null MS1 bound beside a NaN own
        # bound was refused as an MS1 NaN when another row had one given).
        own = queries.column(fallback).to_numpy(zero_copy_only=False).astype(np.float64)
        own = np.where(np.isnan(own), unbounded, own)
        out[name] = np.where(np.asarray(column.is_null().to_numpy(zero_copy_only=False), bool), own, values)
    return out


def _merge_report(into: dict[str, Any], part: dict[str, Any]) -> None:
    """Add one chunk's abundance report to the whole compile's: counts
    sum, a ``max_`` value is the largest, examples gather (up to 5), and
    anything else keeps its first value."""
    for name, value in part.items():
        have = into.get(name)
        if have is None:
            into[name] = dict(value) if isinstance(value, dict) else list(value) if isinstance(value, list) else value
        elif isinstance(value, dict):
            _merge_report(have, value)
        elif isinstance(value, list):
            have.extend(value[: max(0, 5 - len(have))])
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        elif name.startswith("max_"):
            into[name] = max(have, value)
        else:
            into[name] = have + value


def _compile(
    t: pa.Table,
    *,
    levels: tuple[int, ...],
    channels: ChannelSettings,
    rt_window: float | None,
    assigned_scans_only: bool,
    derive_precursor_mz: bool,
    fragment_abundance: FragmentAbundance,
    acquired_ranges: pa.Table | None,
    isolation: Isolation,
) -> QueryPlan:
    """:func:`compile_queries` on one chunk of cast targets."""
    n = t.num_rows
    want_ms1 = 1 in levels
    want_frag = any(level >= 2 for level in levels)
    target_ids = t.column("target_id").to_pylist()

    # Each distinct sequence once, in order of first appearance.
    present, distinct, peptide = _peptides(t.column("modified_sequence"))
    charge_col = t.column("precursor_charge")
    precursor_charge = charge_col.fill_null(-1).to_numpy().astype(np.int16)
    # A charge below 1 is no charge (-1 here, null on disk). Until 2026-11-09
    # charge 0 counted as one: its precursor m/z came out infinite and the
    # query was never matched at MS2, with no word.
    precursor_charge[precursor_charge < 1] = -1
    has_charge = precursor_charge >= 1

    # Fragments are checked first and in target order, as the extractor did
    # before matching anything; they are the only errors raised before MS1's.
    frag = np.zeros(n, dtype=bool)
    if want_frag:
        if not want_ms1:
            bad = np.flatnonzero(~present | ~has_charge)
            if bad.size:
                i = int(bad[0])
                if not present[i]:
                    raise ValueError(
                        f"target {target_ids[i]}: MS2 fragment extraction requires "
                        "modified_sequence (a bare-m/z target cannot define fragments)"
                    )
                raise ValueError(f"target {target_ids[i]}: MS2 extraction requires precursor_charge")
        frag = present & has_charge
    parsed = [_peptidoform(m) for m in distinct]

    pmz = t.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
    derived = np.zeros(n, dtype=bool)
    if derive_precursor_mz:
        want = np.flatnonzero(np.isnan(pmz) & present & has_charge)
        if want.size:
            used = np.unique(peptide[want])
            masses = peptide_masses([parsed[p] for p in used.tolist()]).numpy()
            z = precursor_charge[want].astype(np.int64)
            # precursor_mz's (mass + z·proton) / z, elementwise.
            pmz[want] = (masses[np.searchsorted(used, peptide[want])] + z * PROTON_MASS) / z.astype(np.float64)
            derived[want] = True

    rt_lo, rt_hi = _rt_bounds(t, rt_window)
    assigned = (
        t.column("scan").fill_null(-1).to_numpy().astype(np.int64)
        if assigned_scans_only
        else np.full(n, -1, dtype=np.int64)
    )

    isotopes = (
        isotope_channels(parsed, peptide, precursor_charge.astype(np.int64), pmz, channels,
                         target_ids=target_ids)  # fmt: skip
        if want_ms1
        else None
    )
    # The precursor envelope a fragment level is isolated by (§1.2).
    envelope = (isolation_envelopes(parsed, peptide, precursor_charge.astype(np.int64), pmz, isolation)
                if want_frag else None)  # fmt: skip
    fragments = None
    if want_frag:
        # A target with no sequence or no charge has no fragment candidates,
        # so it asks the library for nothing: until 2026-11-10 its precursor
        # id was still asked, its library rows matched no candidate, and the
        # whole compile was refused as "the library and the query describe
        # different molecules".
        key = np.where(frag, t.column("precursor_id").fill_null(-1).to_numpy().astype(np.int64), -1)
        decoy = np.asarray(t.column("is_decoy").fill_null(False).to_numpy(zero_copy_only=False), dtype=bool)
        fragments = fragment_channels(
            parsed, np.where(frag, peptide, -1), precursor_charge.astype(np.int64), channels, fragment_abundance,
            key=key, target_ids=target_ids, precursor_mz=pmz, decoy=decoy,
            acquired=None if acquired_ranges is None else _query_ranges(acquired_ranges, envelope, isolation),
        )  # fmt: skip
        report = getattr(fragment_abundance, "report", None)
        if isinstance(report, dict):  # the abundance source's report of this compile
            report["no_fragment_candidates"] = int((~frag).sum())
    return _made(
        targets=t,
        levels=levels,
        precursor_charge=precursor_charge,
        precursor_mz=pmz,
        precursor_mz_derived=derived,
        rt_lo=rt_lo,
        rt_hi=rt_hi,
        assigned_scan=assigned,
        isotopes=isotopes,
        fragments=fragments,
        settings=channels,
        fragment_abundance=dict(fragment_abundance.describe()),
        isolation=isolation,
        envelope=envelope,
    )
