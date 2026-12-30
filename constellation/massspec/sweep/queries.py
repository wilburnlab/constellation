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
import functools
import json
import re
from typing import Any
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.io.schemas import cast_to_schema
from constellation.core.sequence.proforma import (
    Peptidoform,
    ProFormaError,
    check_global_isotopes,
    parse_proforma,
)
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

def chemistry_data_digest(modified_sequences=None, loss_ids=None) -> str:
    """A BLAKE2b digest of the data a plan's masses are computed from:
    ``elements.json`` (masses and abundances), ``unimod.json``
    (modifications) and ``neutral_losses.json``, and the modifications and
    neutral losses registered in this process beyond them
    (``UNIMOD.register_custom``, ``LOSS_REGISTRY.register_custom``), each
    with what its names resolve to here. Recorded beside
    :data:`CHEMISTRY_REVISION`, so a plan written under other data is
    checked against what its queries give now rather than trusted (the
    Claude review of §1.3: the revision named the code's rules, and a data
    update without a bump would have mixed chemistries again; its second
    review: a plan of ``CUSTOM:1`` = C2H2O was read in a process where it is
    C3H4O, its precursor at 549.79 Th where that process puts it at 556.80).

    Given a plan's ``modified_sequences`` (its targets' column) and
    ``loss_ids``, only the registrations they can name count: a
    modification any of whose id, name or aliases a sequence holds (case
    ignored), and a loss the plan names. A registration the plan does not
    use no longer sends a worker that lacks it through a whole-plan check
    (the third Claude review of §1.3, L-1: 1.70 → 8.00 s a worker's read at
    20,000 queries), and two processes that resolve an alias to different
    modifications differ (L-2: the order of registration decided ``[Foo]``
    under one digest)."""
    custom = _custom_chemistry(modified_sequences, loss_ids)
    if not custom:
        return _chemistry_data_digest()
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    h.update(_chemistry_data_digest().encode() + b"\0" + custom)
    return h.hexdigest()


def _registry_state() -> tuple:
    """What :func:`chemistry_data_digest` depends on beyond a plan's own
    sequences, cheaply: the code's revision, the package data's digest, and
    which registries are in use and what has been registered in them (each
    registration counts, so an alias re-bound by a later one is seen; the
    registries' tables by identity and size, so a table swapped for another
    is too), and what each custom registration holds now
    (:func:`_custom_stamps`). The tables themselves are written by their
    registries' ``add`` alone (``RegistryTable``), so a packaged name or
    entry changes only through a registration."""
    from constellation.core.chem import modifications as mods

    vocab = mods.UNIMOD
    # Stamps, not what the registrations hold (the seventh Claude review of
    # §1.3, X-1: every ``verified`` and ``take`` serialised every custom
    # registration, 0.35 ms each: 9.2 s of a 27.7 s precursor-major sweep
    # with 50 registered, 78.8 ms a ``verified`` with 200).
    return (CHEMISTRY_REVISION, _chemistry_data_digest(), id(vocab._by_alias), len(vocab._by_alias),
            id(vocab._by_folded), len(vocab._by_folded), _custom_stamps())  # fmt: skip


_CUSTOM_IDS: tuple | None = None
#: Per custom entry, modification or neutral loss (by identity, the entry
#: kept so its id is not reused while stamped): a modification's names, as
#: written and folded, and the fields they were read from.
_CUSTOM_NAMES: dict[int, tuple] = {}


def _custom_ids() -> tuple:
    """The registries' identity and registration counts, and the ids of
    their custom entries in the order registered: walked again only when a
    registration or a table's size or identity changes."""
    global _CUSTOM_IDS
    from constellation.core.chem import modifications as mods
    from constellation.massspec.peptide import neutral_losses as losses

    vocab, registry = mods.UNIMOD, losses.LOSS_REGISTRY
    key = (mods.REGISTRATIONS, losses.REGISTRATIONS, id(vocab), id(vocab._by_id), len(vocab._by_id), id(registry),
           id(registry._by_id), len(registry._by_id))  # fmt: skip
    if _CUSTOM_IDS is None or _CUSTOM_IDS[0] != key:
        packaged_mods, packaged_losses = _packaged_ids()
        _CUSTOM_IDS = (key, tuple(m.id for m in vocab if m.id not in packaged_mods),
                       tuple(x.id for x in registry if x.id not in packaged_losses))  # fmt: skip
    return _CUSTOM_IDS


def _custom_stamps() -> tuple:
    """What each custom registration holds now, as stamps of its content:
    for a modification, its id, name and aliases, its composition's counts
    as bytes, its ``mass_override``, its heavy atoms and specificities, and
    what each of its names resolves to (so a name re-pointed is seen, by
    any route); for a neutral loss, its id, its composition's counts as
    bytes and its three triggers. Values compared by equality, a few
    lookups an entry, where serialising it cost 0.35 ms (the seventh Claude
    review of §1.3, X-1). Content, not identity and torch's version
    counter (the eighth Claude review of §1.3, G1 / R-1: an edit through
    ``counts.numpy()`` or ``counts.data`` bumps no version, an entry's
    fields set again by ``__setstate__`` keep its identity, and a loss
    replaced at a reused ``id()`` looked like itself: each left a plan
    verified, written and read back 6 Th off, which 8042aa1's serialisation
    saw). Each entry is kept alive while stamped, so its ``id()`` is not
    reused. Not seen: a frozen entry's field set through
    ``object.__setattr__`` to an object equal to the one it held."""
    from constellation.core.chem import modifications as mods
    from constellation.massspec.peptide import neutral_losses as losses

    key, mod_ids, loss_ids = _custom_ids()
    if not mod_ids and not loss_ids:
        return key
    vocab, registry = mods.UNIMOD, losses.LOSS_REGISTRY
    by_id, by_alias, by_folded = vocab._by_id, vocab._by_alias, vocab._by_folded
    if len(_CUSTOM_NAMES) > 4096:
        _CUSTOM_NAMES.clear()
    out = [key]
    for i in mod_ids:
        m = dict.get(by_id, i)
        if m is None:
            out.append(None)
            continue
        names = _CUSTOM_NAMES.get(id(m))
        if names is None or names[0] is not m or names[2] != (m.id, m.name, m.aliases):
            written = sorted(k for k in {m.id, m.name, *m.aliases} if k)
            names = (m, tuple((k, k.casefold()) for k in written), (m.id, m.name, m.aliases))
            _CUSTOM_NAMES[id(m)] = names
        comp = m.delta_composition
        out.append((id(m), names[2], comp.counts.numpy().tobytes(), m.mass_override,
                    tuple(m.heavy_atoms.items()), m.specificities,
                    tuple((dict.get(by_id, k) is not None, dict.get(by_alias, k), dict.get(by_folded, f, ""))
                          for k, f in names[1])))  # fmt: skip
    for i in loss_ids:
        x = dict.get(registry._by_id, i)
        if x is None:
            out.append(None)
            continue
        _CUSTOM_NAMES.setdefault(id(x), (x, (), None))
        out.append((id(x), x.id, x.delta_composition.counts.numpy().tobytes(), x.triggering_residues,
                    x.triggering_mods, x.applies_to_ion_types))  # fmt: skip
    return tuple(out)


def _custom_entries() -> tuple[list, list]:
    """The modifications and neutral losses registered in this process
    beyond the packaged data, in the order they were registered (which
    decides an alias two of them share)."""
    from constellation.core.chem.modifications import UNIMOD
    from constellation.massspec.peptide.neutral_losses import LOSS_REGISTRY

    _, mod_ids, loss_ids = _custom_ids()
    mods = [m for m in (dict.get(UNIMOD._by_id, i) for i in mod_ids) if m is not None]
    return (mods, [x for x in (dict.get(LOSS_REGISTRY._by_id, i) for i in loss_ids) if x is not None])


def custom_registrations() -> tuple[list, list]:
    """What :func:`register_custom_chemistry` makes again in another
    process: this one's registrations beyond the packaged data, in order.
    What a sweep hands the worker processes it spawns, which do not run the
    caller's registrations (the third Claude review of §1.3, L-1: a plan of
    ``CUSTOM:1`` failed in them with an unknown modification)."""
    return _custom_entries()


def register_custom_chemistry(registrations: tuple[list, list]) -> None:
    """Register :func:`custom_registrations` of another process here, in
    their order, skipping what is already registered under the same id."""
    from constellation.core.chem.modifications import UNIMOD
    from constellation.massspec.peptide.neutral_losses import LOSS_REGISTRY

    mods, losses = registrations
    for m in mods:
        if m.id not in UNIMOD.ids():
            UNIMOD.add(m)
    for x in losses:
        if x.id not in LOSS_REGISTRY.ids():
            LOSS_REGISTRY.add(x)


def _custom_chemistry(modified_sequences=None, loss_ids=None) -> bytes:
    """The modifications and neutral losses registered beyond the packaged
    data, canonically, with what each of their names resolves to (empty
    when there are none); only those ``modified_sequences`` and
    ``loss_ids`` can name, where given (:func:`chemistry_data_digest`)."""
    from constellation.core.chem.modifications import UNIMOD

    extra_mods, extra_losses = _custom_entries()
    if modified_sequences is not None and extra_mods:
        seqs = modified_sequences
        if isinstance(seqs, pa.ChunkedArray):
            seqs = seqs.combine_chunks() if seqs.num_chunks != 1 else seqs.chunk(0)
        seqs = pc.fill_null(pa.array(seqs, pa.string()) if not isinstance(seqs, pa.Array) else seqs, "")
        # Each distinct sequence folded as a name is resolved
        # (``str.casefold``, ``ModVocab._resolve``), not by RE2's simple
        # folding: ``[STRASSE]`` names "Straße" (the fourth Claude review of
        # §1.3, L-A: the plan's digest left it out). A name found across two
        # sequences' join is counted too, which only widens the digest.
        folded = "\n".join(s.casefold() for s in pc.unique(seqs).to_pylist())

        def named(m) -> bool:
            return any(key.casefold() in folded for key in {m.id, m.name, *m.aliases} if key)

        extra_mods = [m for m in extra_mods if named(m)]
    if loss_ids is not None:
        named_losses = set(loss_ids)
        extra_losses = [x for x in extra_losses if x.id in named_losses]
    if not extra_mods and not extra_losses:
        return b""
    extra_mods = sorted(extra_mods, key=lambda m: m.id)
    extra_losses = sorted(extra_losses, key=lambda x: x.id)

    def resolved(key: str) -> list:
        # As written, and with case ignored (``ModVocab._resolve``).
        return [UNIMOD._resolve(key), UNIMOD._by_folded.get(key.casefold(), "")]

    def mod_doc(m) -> list:
        return [m.id, m.name, m.delta_composition.formula, list(m.aliases), m.mass_override,
                sorted(dict(m.heavy_atoms).items()), repr(m.specificities),
                {key: resolved(key) for key in sorted({m.id, m.name, *m.aliases}) if key}]  # fmt: skip

    def loss_doc(x) -> list:
        return [x.id, x.delta_composition.formula, sorted(x.triggering_residues), sorted(x.triggering_mods),
                sorted(x.applies_to_ion_types)]  # fmt: skip

    # Each entry serialised once per state of the registrations
    # (:func:`_custom_stamps`), not once a plan (the seventh Claude review of
    # §1.3, X-1: a precursor-major sweep takes a plan per unit and batch).
    global _CUSTOM_DOCS
    stamps = _custom_stamps()
    if _CUSTOM_DOCS is None or _CUSTOM_DOCS[0] != stamps:
        _CUSTOM_DOCS = (stamps, {})
    docs = _CUSTOM_DOCS[1]
    for kind, entries, make in (("m", extra_mods, mod_doc), ("l", extra_losses, loss_doc)):
        for e in entries:
            if (kind, e.id) not in docs:
                docs[(kind, e.id)] = make(e)
    doc = {"modifications": [docs[("m", m.id)] for m in extra_mods],
           "losses": [docs[("l", x.id)] for x in extra_losses]}  # fmt: skip
    return json.dumps(doc, sort_keys=True, default=str).encode()


#: The custom registrations' serialised entries, under the stamps they were
#: made under (:func:`_custom_chemistry`).
_CUSTOM_DOCS: tuple | None = None


def _meta_loss_ids(meta: dict) -> tuple[str, ...]:
    """The loss ids a plan's channel metadata names."""
    return tuple(x for x in meta.get(b"x.massspec.sweep.loss_ids", b"").decode().split(",") if x)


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
#: judged residue by residue in the chain. 3 since the fifth Claude review
#: of §1.3 (2026-12-26): ``[INFO:x|Oxidation]`` is Oxidation (it was the
#: INFO tag alone, at the unmodified m/z), so a sequence spelled so names
#: other chemistry. 4 since the sixth Claude review of §1.3 (2026-12-27):
#: a group label on any entry of a bracket is the modification's
#: (``[INFO:x#g1|Phospho]`` had become a definite phospho, its ``#g1``
#: dropped), so such a sequence places its ions otherwise, and a label of an
#: isotope no heavier than its element's monoisotopic one is refused. 5
#: since the seventh Claude review of §1.3 (2026-12-27): a global label
#: lighter than its element's monoisotopic isotope (``<74Se>``) is refused,
#: as is a terminus of three or more modifications, which the fast parser
#: had read and the grammar refuses. 6 since the eighth Claude review of
#: §1.3 (2026-12-27): a depleted global label (``<12C>``, interim until the
#: follow-up PR that models a label as reweighted natural abundance) and two
#: global labels of one element (``<13C><13C>``, ``<D><2H>``) are refused,
#: in core. 7 since the merge of the candidate space (ladder-evidence §2)
#: with PR B (2026-12-27): §2's chemistry meets §1.3's in one tree for the
#: first time, and §2 changed masses and compositions a plan holds (a
#: residue loss takes its residue whole, UNIMOD:923 is chemistry again, a
#: terminus UNIMOD writes at "Anywhere" licenses its modification, a removal
#: from a labelled residue takes heavy atoms, a composition taking more
#: atoms than its site holds is refused), which revision 6 (§1.3 alone) did
#: not cover. 8 since that merge met Codex's review of §1.3 (2026-12-28),
#: which had taken §1.3 alone to 7: a labelled residue is judged on its
#: whole inventory (``<13C>G[Formula:C-3]K``, three carbons off a glycine,
#: is no longer modelled), and a compile giving a channel at a non-positive
#: m/z is refused. A plan written under another revision
#: is refused, to be compiled again. One written before revisions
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
CHEMISTRY_REVISION = 8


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
        object.__setattr__(self, "fragment_abundance", _frozen_description(self.fragment_abundance))
        # Channels only for the levels the plan matches (the fourth Claude
        # review of §1.3, L-E: ``replace(plan, levels=(2,))`` kept its MS1
        # channels, was verified and written, and read back without them).
        levels = tuple(int(x) for x in self.levels)
        if self.isotopes is not None and 1 not in levels:
            raise ValueError(f"a plan of levels {list(levels)} has no MS1 channels: give isotopes=None, or level 1")
        if self.fragments is not None and not any(x >= 2 for x in levels):
            raise ValueError(f"a plan of levels {list(levels)} has no fragment channels: give fragments=None, or a "
                             f"fragment level")  # fmt: skip
        # A NaN ordinary bound bounds nothing, as ``compile_queries`` reads a
        # target's (``_rt_bounds``): a plan built or read with one gave its
        # query no scan scan-major and made a precursor-major unit's span
        # NaN, which took every other query's MS1 with it (Codex's third
        # review of §1.5).
        _own_where(self)
        _check_where(self)
        # One envelope for every path: a plan with a fragment level and no
        # envelope has it computed here, as a plan read from disk had it
        # computed (its precursor m/z alone, M0, in memory and from the
        # sequence on disk: a share of 0.1 in memory was 1 on disk, Codex's
        # third review of §1.5). M0 alone only where the isolation says so.
        computed = self.envelope is None and any(int(level) >= 2 for level in self.levels)
        if computed:
            object.__setattr__(self, "envelope", _plan_envelope(
                self.targets.column("modified_sequence"), np.asarray(self.precursor_charge),
                np.asarray(self.precursor_mz, np.float64), self.isolation))  # fmt: skip
        # Every channel at a finite m/z: one of NaN was acquired by every
        # scan and zero-filled as a measured zero, its shadows a chance rate
        # of 0 over 40 (the Claude review of §1.5; compiled plans have none,
        # a plan read back or built by hand could).
        # Positive as well, the predicate a plan's read holds them to
        # (``_check_channel_values``): a negative fragment m/z of a signed
        # formula was compiled, verified and swept with one worker, and
        # refused by the workers of two (Codex's review of §1.3, H3).
        for kind in (self.isotopes, self.fragments):
            if kind is not None:
                mz = np.asarray(kind.mz, np.float64)
                if not (np.isfinite(mz) & (mz > 0)).all():
                    raise ValueError("a plan's channels each have a finite m/z, and a positive one")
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
        # The query numbers a taken plan names its queries by, what its query
        # table stores (int32) and so what a worker reads back: 2³² was
        # written as 0 (Codex's review of §1.3, M5).
        if self.query_ids is not None:
            ids = np.asarray(self.query_ids)
            if ids.shape != (len(self.precursor_charge),) or ids.dtype.kind not in "iu" or (
                    ids.size and (int(ids.min()) < 0 or int(ids.max()) > np.iinfo(np.int32).max)):  # fmt: skip
                raise ValueError(f"a plan's query_ids are one whole query number a query, from 0 to "
                                 f"{np.iinfo(np.int32).max}")  # fmt: skip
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
        # A caller's part that no plan has stamped (a fresh construction, or
        # one whose stamp ``replace`` reset) says nothing of what it was
        # computed from: the plan that takes it is held to its queries'
        # chemistry before it is made (the third Claude review of §1.3, L-4:
        # PEPTIDEK's channels under GGGGGGGK's targets were taken so).
        # (An envelope computed here, from the plan's own targets, is not given.)
        unbound_given = not _TRUSTED.get() and any(part.source is UNBOUND_SOURCE for name, part in parts
                                                   if not (computed and name == "envelope"))  # fmt: skip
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
        # A plan made otherwise than by this module's own constructions (the
        # constructor, ``replace``) has its channel values checked here, as
        # its read from disk checks them, and is not yet verified: its
        # chemistry is held to its queries where it is written or swept
        # (:meth:`_verify`; the third Claude review of §1.3, M-1: m/z moved
        # by ``replace`` were written, then read under their own digest).
        # ``_made`` marks what it makes, with the chemistry it was made
        # under (:attr:`verified`).
        object.__setattr__(self, "_verified_key", None)
        if not _TRUSTED.get():
            queries, channels = self.to_tables()
            _check_channel_values(channels, channels.column("kind").to_numpy(), queries, self.settings,
                                  fragment_shares=_gives_shares(self.fragment_abundance),
                                  losses=_made_losses(self.settings, self.fragment_abundance))  # fmt: skip
        _freeze(self)
        if unbound_given:
            self._verify()

    @property
    def verified(self) -> bool:
        """Whether the plan's chemistry is known to be what its queries give
        under this code: compiled, read whole from its own files under its
        digest, verified (:meth:`_verify`), or taken from such a plan; and
        still so. The mark is the chemistry it was given under
        (:data:`CHEMISTRY_REVISION` and :func:`chemistry_data_digest` of the
        plan's sequences and losses), so a plan is verified only while that
        is this process's chemistry: one unpickled where a modification it
        names is another formula, or whose alias a later registration
        re-bound, or under other package data, is not (the fourth Claude
        review of §1.3, M-1 and M-A: such a plan kept a bool, was taken by a
        sweep unchecked and written as current, its MS1 7.0 Th off). A plan
        made by the constructor or ``replace`` is not until it is written or
        swept, which verify it or refuse it."""
        key = self.__dict__.get("_verified_key")
        return key is not None and key == self._chemistry_key()

    def _chemistry_key(self) -> tuple[int, str]:
        """The chemistry the plan's values are computed under now: this
        code's revision and the data its sequences and losses name. Kept
        while the registries are as they were (:func:`_registry_state`):
        with a custom modification registered, every ``verified`` and
        ``take`` digested the whole plan's sequences again, 173 and 201 ms
        at 200,000 queries (the fifth Claude review of §1.3, L-7)."""
        state = _registry_state()
        cached = self.__dict__.get("_chemistry_cache")
        if cached is not None and cached[0] == state:
            return cached[1]
        loss_ids = self.fragments.loss_ids if self.fragments is not None else ()
        key = (CHEMISTRY_REVISION, chemistry_data_digest(self.targets.column("modified_sequence"), loss_ids))
        object.__setattr__(self, "_chemistry_cache", (state, key))
        return key

    def _verify(self) -> None:
        """Hold the plan to what its queries give under this code's
        chemistry, as a read of tables not bound to their digest holds them
        (:meth:`from_tables`: channel values, MS1 channels, every fragment
        m/z, the envelope), and mark it verified under that chemistry; or
        refuse it. What a sweep and :meth:`write` do with a plan that is not
        verified, so a plan edited through ``replace`` is refused alike in
        memory and on disk."""
        if self.verified:
            return
        queries, channels = self.to_tables()
        envelope = None if self.envelope is None else self.envelope.table()
        try:
            QueryPlan.from_tables(queries, channels, self.targets, envelope=envelope)
        except ValueError as e:
            raise ValueError(f"this plan is not what its queries give under this code (it was made or edited "
                             f"otherwise than by compile_queries): {e}") from None  # fmt: skip
        object.__setattr__(self, "_verified_key", self._chemistry_key())

    def with_bounds(self, **fields) -> QueryPlan:
        """The plan with where its queries are looked for replaced: any of
        ``rt_lo``, ``rt_hi``, ``ms1_rt_lo``, ``ms1_rt_hi`` (one time a query;
        ``ms1_rt_lo`` / ``ms1_rt_hi`` together, or both None) and
        ``assigned_scan`` (a scan number a query, or -1). Not its chemistry,
        so a verified plan stays verified, where ``replace`` clears the mark
        and a sweep or :meth:`write` then verifies the whole plan again
        (the fourth Claude review of §1.3, L-6: 19.2 s at 20,000 queries,
        three times their compile). Each is checked as the constructor
        checks it: one value a query, a time or ±inf (NaN: unbounded), no
        lower bound above its upper one, and a scan a whole number from -1
        to 2³¹ − 1 (L-7: ``_with_where`` took bounds of the wrong length, a
        scan of 1.5 and empty intervals, which ``replace`` refused)."""
        return self._with_where(**fields)

    def _with_where(self, **fields) -> QueryPlan:
        """:meth:`with_bounds` (``sweep.windows.with_ms1_brackets``)."""
        unknown = set(fields) - set(_WHERE)
        if unknown:
            raise ValueError(f"only {_WHERE} are replaced this way, not {sorted(unknown)}")
        values = {name: getattr(self, name) for name in _FIELD_NAMES if name != "source_digest"}
        values.update(fields)
        return _made(verified=self.verified, **values)

    def __getstate__(self) -> dict:
        # What is computed from the plan (its cached properties and caches)
        # is made again, not carried; the chemistry it was verified under is
        # carried, not a verdict, so a plan sent to a worker of the same
        # chemistry is not verified again there and one loaded under another
        # is (the fourth Claude review of §1.3, M-1, M-A).
        state = {name: self.__dict__[name] for name in _FIELD_NAMES if name in self.__dict__}
        state["_verified_key"] = self.__dict__.get("_verified_key")
        # Not whether it has warned: a run's warning is the run's, and a plan
        # loaded in a later process warns again there (the fifth Claude
        # review of §1.3, L-1); a sweep's workers do not warn.
        return state

    def __setstate__(self, state: dict) -> None:
        # Unpickled or deep-copied arrays come back writable: the plan's are
        # frozen again (the Claude review of §1.3: a pickled plan's fragment
        # isotopes were set under ``fragment_isotopes=1`` and passed the KL
        # scorer's settings-only check).
        state = dict(state)
        state.pop("_verified", None)  # a bool, from before the mark named its chemistry
        state.setdefault("_verified_key", None)
        if state["_verified_key"] is not None:
            state["_verified_key"] = tuple(state["_verified_key"])
        if isinstance(state.get("fragment_abundance"), dict):
            state["fragment_abundance"] = _frozen_description(state["fragment_abundance"])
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
            verified=self.verified,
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
        # One value an ion, not a channel: an ion's isotopes share it (the
        # third Claude review of §1.3, E2).
        values = self._reach_values(at, query)
        return values[:, 0].astype(np.int64), values[:, 1].astype(np.int64)

    def _reach_values(self, at: np.ndarray, query: np.ndarray) -> np.ndarray:
        """Each asked channel's ion's fragment reach, complement reach and
        whether either might skip an isotope (``isotope_gapped``), int16."""
        return self._per_query("reach", self.fragments, 3, np.int16, self._compute_reach,
                               stride=int(self.settings.fragment_isotopes)).at(at, query)  # fmt: skip

    def fragment_supports_at(self, channel_at: np.ndarray,
                             channel_query: np.ndarray | None = None) -> tuple[np.ndarray, list]:  # fmt: skip
        """Of fragment channels ``channel_at`` (as :meth:`fragment_reach_at`),
        those whose ion's fragment or complement might skip an extra
        neutron count below its reach (``peptide.fragment_envelope.
        isotope_gapped``; none for an ion with a few carbons), as their
        positions among the channels asked and, for each, ``(fragment,
        complement)``: the counts each can carry
        (``peptide.fragment_envelope.isotope_support``). What the evidence
        gate holds such an ion's isotopes to, so a lone bromine's M+1,
        impossible, is not evidence (Codex's review of §1.3, M3). The rest
        cost a read of the reach already kept, no Python loop."""
        at, query = self._channels_asked(self.fragments, channel_at, channel_query)
        if at.size == 0:
            return np.zeros(0, np.int64), []
        values = self._reach_values(at, query)
        redo = np.flatnonzero((values[:, 2] > 0) & (values[:, 0] >= 0))
        if not redo.size:
            return redo, []
        from constellation.massspec.peptide.fragment_envelope import fragment_compositions, isotope_support

        ch = self.fragments
        a = at[redo]
        _, distinct, peptide_of = _peptides(self.targets.column("modified_sequence").take(pa.array(query[redo])))
        comp = fragment_compositions([_peptidoform(m) for m in distinct], peptide_of,
                                     ch.ion_type[a].astype(np.int64), ch.position[a].astype(np.int64),
                                     ch.loss[a].astype(np.int64))  # fmt: skip
        return redo, [(isotope_support(comp.fragment_counts[j], comp.columns),
                       isotope_support(comp.complement_counts[j], comp.columns)) for j in range(redo.size)]  # fmt: skip

    def own_positions_at(self, level: int, channel_at: np.ndarray, settings) -> np.ndarray:
        """Of channels ``channel_at`` (indices into the level's channels),
        the shadow positions (``shadows.ShadowSettings``) that lie on each
        one's ion's own isotopes, as ``shadows.own_positions`` bit masks:
        the isotopes the plan places for the ion, and wherever else its ion
        physically has an isotope within the position's tolerance, judged
        at the isotope's own m/z (its binned mean, ``isotope_mass_defects``,
        or a lighter form's every way of lacking its neutrons).

        Physically (:meth:`_own_ions`): from its lightest form (0
        unlabelled; less each fixed heavy atom's neutrons over its
        element's lightest isotope when labelled; a selenium ion's natural
        lighter isotopologues) to the most it can carry, for a fragment no
        more than its precursor's isolation envelope sends (``isolation``:
        none above M0 under ``Isolation(envelope="monoisotopic")``), and not
        an isotope below ``settings.own_floor`` of its apex, a fragment's
        share its joint J over that envelope (a decision for the PI to
        confirm, ``ladder-evidence.md`` §1.3: the third Claude review of
        §1.3 found 7–22 % of a fragment M0's positions excluded on isotopes
        the precursor's M0 cannot give). An ion whose composition is not
        known keeps the spacing, and no bound but its envelope's. The
        second Claude review of §1.3: ``for_scoring``'s M−1 made every
        shadow below an unlabelled ion's M0 its own, and its S-rich M+4 at
        1–2 % of the apex counted as chance, judged on the ¹³C spacing.

        With ``settings.own_losses`` (none by default: decision 89), a
        fragment's own water and ammonia losses and their isotopes are its
        own too (``shadows.own_loss_positions``), from its natural atoms,
        whatever the loss rules license; MS1 has none.

        ``level`` is one of the plan's (whole, 1 or more) and ``settings`` a
        ``ShadowSettings`` (a level of 1.5 or ``"2"`` was cast, and 0 read
        as MS2: the third Claude review of §1.3). Computed for the queries
        asked, a bounded number of channels at a time, once per plan and
        settings, and kept (:class:`_PerQuery`, a bit a shift)."""
        from constellation.core.validate import integral
        from constellation.massspec.sweep.shadows import ShadowSettings, own_loss_positions, own_positions

        if isinstance(level, (bool, np.bool_)):
            raise TypeError("a level is a whole number, not a bool")
        level = integral("level", level, lo=1)
        if level not in self.levels:
            raise ValueError(f"the plan has no MS{level}: its levels are {list(self.levels)}")
        if not isinstance(settings, ShadowSettings):
            raise TypeError(f"own positions take ShadowSettings, not {type(settings).__name__}")
        channels = self.channels_for_level(level)
        if channels is None:
            raise ValueError(f"the plan has no channels at MS{level}")
        at, query = self._channels_asked(channels, channel_at, None, with_query=False)
        if at.size == 0 or settings.count == "points" or not settings.exclude_own:
            return np.zeros(at.size, np.int64)
        key = ("own", level, settings.tolerance_ppm, tuple(settings.shifts), settings.spacing, settings.own_floor,
               settings.enrichment, settings.label_enrichment) + ((settings.own_losses,) if settings.own_losses else ())  # fmt: skip
        n_bytes = (len(settings.shifts) + 7) // 8

        def compute(queries: np.ndarray) -> np.ndarray:
            rows = ragged_arange(channels.offsets[queries], channels.counts(queries))
            iso, bottom, top, mz, charge, lowest, highest, m0, ion, ions, losses = self._own_ions(
                channels, queries, rows, settings, with_losses=True)  # fmt: skip
            # A labelled ion, with lighter forms or without (a global
            # label's ion warned even where it has none: the seventh Claude
            # review of §1.3, N-1; a depleted ``<12C>`` is refused since the
            # eighth, S-1).
            if (ions.forms >= 0).any() or self._global_labelled:
                self._warn_experimental()
            bits = own_positions(iso, bottom, top, mz, charge, settings, lowest=lowest, highest=highest, m0=m0,
                                 ion=ion, ions=ions)  # fmt: skip
            if losses is not None:
                # A fragment's own water and ammonia losses, where asked
                # (``ShadowSettings.own_losses``; off by default, decision 89).
                bits |= own_loss_positions(mz, charge, m0, ion, settings, losses)
            return bits.astype("<i8").view(np.uint8).reshape(-1, 8)[:, :n_bytes]

        budget = OWN_CHANNELS.get(int(channels.kind), PER_QUERY_CHANNELS)
        # Gathered straight into the int64 result's bytes, a chunk at a time
        # (the fourth Claude review of §1.3, E1: a uint8 copy, then an
        # int64 copy of it, and the gather's index arrays, 39 B a channel).
        out = np.zeros(at.size, "<i8")
        self._per_query(key, channels, n_bytes, np.uint8, compute, budget=budget).at(
            at, query, out=out.view(np.uint8).reshape(-1, 8)[:, :n_bytes])  # fmt: skip
        return out.view(np.int64)

    def _channels_asked(self, channels: Channels | None, channel_at, channel_query, *,
                        with_query: bool = True) -> tuple[np.ndarray, np.ndarray | None]:  # fmt: skip
        """``channel_at`` as channel numbers of ``channels`` and each one's
        query (None without ``with_query``: :meth:`_PerQuery.at` finds them a
        chunk at a time); ``channel_query``, where given, held to be it."""
        from constellation.core.validate import integral_array

        n = 0 if channels is None else channels.n
        given = np.asarray(channel_at)
        if given.dtype == np.int64 and given.ndim == 1:
            # Taken as it is, not copied (the fourth Claude review of §1.3,
            # E1: 8 B a channel asked); never written.
            at = given
            if at.size and (int(at.min()) < 0 or int(at.max()) > n - 1):
                raise ValueError(f"channel numbers must be in [0, {n - 1}]")
        else:
            at = integral_array("channel numbers", channel_at, lo=0, hi=n - 1).reshape(-1)
        if at.size == 0 or channels is None:
            if at.size:
                raise ValueError("the plan has no such channels")
            return at, at
        if not with_query:
            return at, None
        query = np.searchsorted(channels.offsets, at, side="right") - 1
        if channel_query is not None:
            given = integral_array("channel queries", channel_query).reshape(-1)
            if given.shape != at.shape or not np.array_equal(given, query):
                raise ValueError("channel_query is not each channel's own query: give the channels' own, or none")
        return at, query

    def _per_query(self, key, channels: Channels, width: int, dtype, compute, *, stride: int = 1,
                   budget: int | None = None) -> _PerQuery:  # fmt: skip
        caches = self.__dict__.setdefault("_per_query_caches", {})
        cache = caches.get(key)
        if cache is None:
            cache = caches[key] = _PerQuery(channels, width, dtype, compute, stride=stride, budget=budget)
        return cache

    def _compute_reach(self, queries: np.ndarray) -> np.ndarray:
        """Each fragment ion of ``queries`` (in order, one a block of its
        isotopes) as ``(fragment, complement)`` reach, each distinct ion
        (its monoisotopic row's key) composed once."""
        ch = self.fragments
        n_ch = ch.counts(queries)
        at = ragged_arange(ch.offsets[queries], n_ch)
        per_ion = int(self.settings.fragment_isotopes)
        out = np.full((at.size // per_ion, 3), -1, np.int16)
        if at.size == 0:
            return out
        comp, ion_of, _ = self._fragment_ions(queries, at)
        from constellation.massspec.peptide.fragment_envelope import isotope_gapped, isotope_reach

        rf, rc = isotope_reach(comp)
        gf, gc = isotope_gapped(comp)
        cap = np.iinfo(np.int16).max
        out[:, 0] = np.minimum(rf, cap)[ion_of]
        out[:, 1] = np.minimum(rc, cap)[ion_of]
        out[:, 2] = (gf | gc)[ion_of]
        return out

    def _fragment_ions(self, queries: np.ndarray, at: np.ndarray, *, keep_reference: bool = False):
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
        comp = fragment_compositions(parsed, ions[:, 0], ions[:, 1], ions[:, 2], ions[:, 3],
                                     keep_reference=keep_reference)  # fmt: skip
        return comp, ion_of, per_ion

    def _own_width(self, channels: Channels, settings) -> int:
        """How many isotopes from M0 an ion's tables span: past the plan's
        highest isotope of the level by the largest shift (at least 1;
        0 shifts above and isotopes all below 0 gave a negative width, the
        third Claude review of §1.3, L-3). A plan's, never a call's: an
        isotope's share is computed at it, so its bits are the same
        whatever else is asked."""
        return max(self._isotope_range(channels)[1], 0) + max(max(settings.shifts), 0) + 1

    def _isotope_range(self, channels: Channels) -> tuple[int, int]:
        """The lowest and highest isotope of the plan's channels of a kind."""
        got = self.__dict__.setdefault("_isotope_ranges", {})
        key = int(channels.kind)
        if key not in got:
            iso = channels.isotope
            got[key] = (int(iso.min()), int(iso.max())) if channels.n else (0, 0)
        return got[key]

    def _own_ions(self, channels: Channels, queries: np.ndarray, at: np.ndarray, settings, *,
                  with_losses: bool = False):  # fmt: skip
        """``shadows.own_positions``' arguments for channels ``at`` (whole
        queries' channels, in order): each one's isotope, the lowest and
        highest its plan places for its ion, its m/z and charge, the
        lowest and highest isotope its ion can have, its M0 m/z, and its
        ion's row of the ``OwnIons`` table (-1 where its composition is not
        known); with ``with_losses``, also each row's ``shadows.OwnLosses``
        (fragments where ``settings.own_losses`` names any; None for MS1
        and without them)."""
        from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
        from constellation.massspec.peptide.fragment_envelope import ISOTOPE_REFERENCE, MODELLED, _distinct_rows
        from constellation.massspec.sweep.shadows import isotope_bounds

        isotope = channels.isotope[at].astype(np.int64)
        bottom, top = isotope_bounds(channels, at, self.settings.fragment_isotopes)
        mz = np.asarray(channels.mz, np.float64)[at]
        is_frag = channels.kind == FRAGMENTS
        charge = (channels.fragment_charge if is_frag else channels.precursor_charge)[at].astype(np.int64)
        z = np.maximum(np.abs(charge), 1).astype(np.float64)
        width = self._own_width(channels, settings)
        unbounded = np.iinfo(np.int32).max
        if is_frag:
            comp, ion_of, per_ion = self._fragment_ions(queries, at, keep_reference=True)
            m0 = np.repeat(mz[::per_ion], per_ion)
            # What each block's precursor isolation lets its fragment carry:
            # M0 under the monoisotopic isolation, whose J decides the floor;
            # where the envelope is modelled, its last isotope at a tail far
            # below the floor (``floor`` × 10⁻⁶, whatever ``Isolation.tail``:
            # the fourth Claude review of §1.3, L-5, decision (d)), the
            # fragment's own P_F deciding the floor (S-C, decision (e)); and
            # not bounded where nothing is known. A known ion's P_F floor
            # already holds it there (its isotope j above the precursor's
            # last, P_F(j) ≤ P(precursor ≥ j) ≤ floor × 10⁻⁶ < floor × its
            # apex), so the bound is computed only for queries with an ion of
            # unknown composition, whose bound it is (decision 47: it was
            # 0.27 of 1.5 s an ask).
            env = self.isolation_envelope
            sent = env.counts(queries)
            monoisotopic = self.isolation.envelope == "monoisotopic"
            limit = np.full(queries.size, -1, np.int64)
            per_query = channels.counts(queries) // per_ion
            if monoisotopic:
                limit[sent >= 1] = 0
            elif settings.own_floor > 0:
                ion_known = (comp.reason == MODELLED) | (comp.reason == ISOTOPE_REFERENCE)
                holds_unknown = np.zeros(queries.size, bool)
                holds_unknown[np.repeat(np.arange(queries.size), per_query)[~ion_known[ion_of]]] = True
                modelled = (sent >= 1) & env.modelled[queries] & holds_unknown
                if modelled.any():
                    limit[modelled] = self._precursor_tops(queries[modelled], settings.own_floor * 1e-6)
            block_limit = np.repeat(limit, per_query)
            pairs, row_of = _distinct_rows(np.column_stack([ion_of, block_limit]))
            ion_u, limit_u = pairs[:, 0], pairs[:, 1]
            known_u = ((comp.reason == MODELLED) | (comp.reason == ISOTOPE_REFERENCE))[ion_u]
            fixed = None if comp.fixed_counts is None else comp.fixed_counts[ion_u]
            ions, known_u, lowest_u, highest_u = _own_tables(
                comp.columns, comp.fragment_counts[ion_u], comp.complement_counts[ion_u], comp.fixed_isotopes, fixed,
                known_u, limit_u, width, settings, isotope_min=0, isotope_max=per_ion - 1,
                joint=(limit_u >= 0) & monoisotopic)  # fmt: skip
            row = np.repeat(row_of, per_ion)
            losses = None
            if with_losses and settings.own_losses:
                # What each ion's loss forms can carry: what its isolation
                # sends it (its own highest, past the table's width its
                # precursor's limit plus its complement's lighter depth),
                # and no bound where nothing bounds the isolation.
                from constellation.core.chem.isotopes import _reference_offsets

                depth = np.asarray(comp.complement_counts[ion_u], np.int64) @ _reference_offsets()[comp.columns]
                sent = np.where(highest_u >= width - 1, limit_u + depth, highest_u)
                loss_top = np.where(limit_u >= 0, sent, unbounded)
                losses = _own_loss_tables(comp.columns, comp.fragment_counts[ion_u], known_u, settings,
                                          isotope_max=per_ion - 1, highest=loss_top)  # fmt: skip
        else:
            losses = None
            from constellation.massspec.peptide.fragment_envelope import precursor_compositions

            _, distinct, peptide_of = _peptides(self.targets.column("modified_sequence").take(pa.array(queries)))
            parsed = [_peptidoform(m) for m in distinct]
            natural, types, fixed, ok = precursor_compositions(parsed)
            m0 = mz - isotope * ISOTOPE_MASS_DIFF / z
            low, high = self._isotope_range(channels)
            columns = np.flatnonzero(natural.any(axis=0)) if natural.size else np.zeros(0, np.int64)
            ions, known_u, lowest_u, highest_u = _own_tables(
                columns, natural[:, columns], None, types, fixed, ok, np.full(ok.size, -1, np.int64), width, settings,
                isotope_min=low, isotope_max=high)  # fmt: skip
            row = np.repeat(peptide_of, channels.counts(queries))
        has = row >= 0
        safe = np.maximum(row, 0)
        known = has & (known_u[safe] if known_u.size else False)
        ion = np.where(known, row, -1)
        lowest = np.where(known, lowest_u[safe] if lowest_u.size else 0, 0)
        highest = np.where(has, highest_u[safe] if highest_u.size else unbounded, unbounded)
        if with_losses:
            return isotope, bottom, top, mz, charge, lowest, highest, m0, ion, ions, losses
        return isotope, bottom, top, mz, charge, lowest, highest, m0, ion, ions

    def _precursor_tops(self, queries: np.ndarray, tail: float) -> np.ndarray:
        """Per query of ``queries``, its precursor's last isotope at
        ``tail`` (:func:`_precursor_tops`), from its natural atoms."""
        from constellation.massspec.peptide.fragment_envelope import precursor_compositions

        _, distinct, peptide_of = _peptides(self.targets.column("modified_sequence").take(pa.array(queries)))
        natural, _, _, _ = precursor_compositions([_peptidoform(m) for m in distinct])
        return _precursor_tops(natural, tail)[np.maximum(peptide_of, 0)]

    @cached_property
    def labelled(self) -> bool:
        """Whether any of the plan's sequences names a modification with
        fixed heavy atoms (``Modification.heavy_atoms``: SILAC, ¹⁸O, TMT,
        dimethyl-d₄) or a global isotope label (``<13C>``): what makes its
        own isotopes, envelopes and fragment shares take the label paths,
        which are experimental (PI, 2026-12-26: no labelled test data;
        :class:`~constellation.core.warnings.ExperimentalWarning`). Decided
        from what its sequences resolve to, however a label is spelled (the
        fifth Claude review of §1.3, M-2: ``[Label:13C(6)15N(2)|INFO:x]``
        took the label paths, its name unmatched, with no warning and no
        mark)."""
        return _resolves_labels(self.targets.column("modified_sequence"))

    @cached_property
    def _global_labelled(self) -> bool:
        """Whether a global isotope label makes the plan labelled (a
        sequence starting ``<``, then :attr:`labelled`)."""
        seqs = pc.fill_null(self.targets.column("modified_sequence"), "")
        return bool(pc.any(pc.starts_with(seqs, "<")).as_py()) and self.labelled

    def experimental_paths(self, levels=None, shadows: bool = False) -> list[str]:
        """The experimental paths a sweep of the plan takes (at ``levels``,
        all by default; ``shadows``: with shadow counts): for a labelled
        plan, its lighter forms and their purity floor among its own
        isotopes, and its fragments' labelled envelopes. Empty for one
        with no labels."""
        if not self.labelled:
            return []
        levels = self.levels if levels is None else tuple(levels)
        out = []
        if shadows:
            out.append("labelled lighter forms and their purity floor among shadow positions' own isotopes")
        if any(int(x) >= 2 for x in levels):
            out.append("labelled precursor and fragment envelopes (isolation, fragment isotope shares)")
        elif 1 in levels:
            out.append("labelled precursor envelopes (MS1 isotope shares)")
        return out

    def _warn_experimental(self) -> None:
        """Warn once, for a plan whose own isotopes take a label path, where
        no sweep has warned for it (:data:`_EXPERIMENTAL_WARNED`)."""
        if _EXPERIMENTAL_WARNED.get() or self.__dict__.get("_warned"):
            return
        object.__setattr__(self, "_warned", True)
        warn_experimental(self.experimental_paths(shadows=True))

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
        meta[_CHEMISTRY_DATA_KEY] = chemistry_data_digest(
            t.column("modified_sequence"), self.fragments.loss_ids if self.fragments is not None else ()).encode()
        return queries, channels.replace_schema_metadata(meta)

    def write(self, directory) -> None:
        """Write the plan as ``queries.parquet``, ``channels.parquet`` and
        ``targets.parquet`` (the whole target table, every column a
        reducer may read) in ``directory``: what a sweep on disk hands its
        worker processes, so they see the plan a sweep in memory does."""
        from pathlib import Path

        import pyarrow.parquet as pq

        # Only a verified plan is stamped with its digest: one made or edited
        # otherwise is verified first, or refused (M-1).
        self._verify()
        revision, data = self.__dict__["_verified_key"]
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        queries, channels = self.to_tables()
        stored = self.envelope is not None
        meta = dict(channels.schema.metadata)
        # The chemistry it was verified under, not one computed again (the
        # sixth Claude review of §1.3, M-1: ``write`` judged by the key and
        # stamped a digest of its own, one quantity computed two ways).
        meta[_CHEMISTRY_KEY] = str(revision).encode()
        meta[_CHEMISTRY_DATA_KEY] = data.encode()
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
        # Each file read as itself: a directory named ``k=v`` on the path is
        # not a hive partition of it (the fourth Claude review of §1.3, M-2:
        # under ``run=5/`` every table gained a ``run`` column, the digest
        # differed, and every sweep with a work_dir there failed).
        def table(name: str) -> pa.Table:
            return pq.read_table(d / name, partitioning=None)

        channels = table("channels.parquet")
        stored = (channels.schema.metadata or {}).get(_ENVELOPE_KEY) == b"stored"
        return cls.from_tables(
            table("queries.parquet"),
            channels,
            table("targets.parquet"),
            envelope=table("isolation.parquet") if stored else None,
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
        # digest), and in tables given here as in files read (its third
        # review, L-6: another plan's targets, ``rt_library`` 55 for 10,
        # were taken with given tables). Given tables without targets take
        # the query table's columns, which the digest does not cover.
        recorded_targets = meta.get(_TARGETS_DIGEST_KEY)
        if recorded_targets is not None and (targets is not None or _written) and (
                targets is None or _table_digest(targets) != recorded_targets.decode()):  # fmt: skip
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
                  or meta.get(_CHEMISTRY_DATA_KEY, b"").decode()
                  != chemistry_data_digest(queries.column("modified_sequence"), _meta_loss_ids(meta)))  # fmt: skip
        if verify:
            bound = False
        channels = _cast_channels(channels)
        queries = _cast_queries(queries)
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
            # Targets of a stale search space are refused here as where they
            # are compiled (decision 124), and they must be the plan's own,
            # row for row: until Codex's review of §2 at 21b0705 (M3) a plan
            # whose targets file was replaced by a stale space's was read,
            # and targets given in another order were paired with the wrong
            # queries.
            from constellation.massspec.library.search_space import check_table_provenance

            check_table_provenance(targets, "targets")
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
        described = json.loads(meta[_ABUNDANCE_KEY].decode()) if _ABUNDANCE_KEY in meta else dict(UNMODELLED.describe())
        _check_channel_values(channels, kinds, queries, settings, fragment_shares=_gives_shares(described),
                              losses=_made_losses(settings, described))  # fmt: skip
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
            _verify_chemistry(queries, channels, kinds, settings, levels, loss_ids, described=described)

        # Verified: held to this code's chemistry here, or read whole from
        # files a verified plan wrote under their digest.
        return _made(
            verified=True,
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
            fragment_abundance=described,
            query_ids=_source_queries(queries),
            isolation=isolation,
            envelope=envelope_of,
        )


def _apex_reach(counts: np.ndarray) -> np.ndarray:
    """Per composition, how many isotopes past its lightest hold its apex,
    with room: its mean extra neutrons plus six standard deviations, from
    each atom's natural isotopes (the apex lies within a standard deviation
    or so of the mean). Each row's own: until the third Claude review of
    §1.3 it was the call's largest, so a row's shares were computed at a
    width that moved with what was asked beside it."""
    from constellation.core.chem.elements import ELEMENT_SYMBOLS, ELEMENTS

    counts = np.asarray(counts)
    mean = np.zeros(len(ELEMENT_SYMBOLS))
    var = np.zeros(len(ELEMENT_SYMBOLS))
    for e in np.flatnonzero(counts.any(axis=0)) if counts.size else ():
        natural = [i for i in ELEMENTS[ELEMENT_SYMBOLS[e]].isotopes if i.abundance > 0]
        if len(natural) < 2:
            continue
        a = np.array([i.abundance for i in natural]) / sum(i.abundance for i in natural)
        k = np.array([i.mass_number for i in natural], np.float64) - min(i.mass_number for i in natural)
        mean[e] = (a * k).sum()
        var[e] = (a * k * k).sum() - mean[e] ** 2
    c = counts.astype(np.float64)
    return c @ mean + 6.0 * np.sqrt(c @ var) + 2.0


def _apex_reach_narrow(columns: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """:func:`_apex_reach` of counts held for the elements ``columns`` alone."""
    from constellation.core.chem.elements import ELEMENT_SYMBOLS

    full = np.zeros((counts.shape[0], len(ELEMENT_SYMBOLS)), np.int64)
    full[:, columns] = counts
    return _apex_reach(full)


@functools.lru_cache(maxsize=1)
def _mono_over_lightest() -> np.ndarray:
    """Per element, its monoisotopic mass less its lightest natural
    isotope's (Da): 0 for C, H, N, O, P and S; ⁸⁰Se − ⁷⁴Se for selenium."""
    from constellation.core.chem.elements import ELEMENT_SYMBOLS, ELEMENTS

    out = np.zeros(len(ELEMENT_SYMBOLS))
    for e, symbol in enumerate(ELEMENT_SYMBOLS):
        element = ELEMENTS[symbol]
        natural = [i for i in element.isotopes if i.abundance > 0]
        if natural:
            mono = min(natural, key=lambda i: abs(i.exact_mass - element.monoisotopic_mass))
            out[e] = mono.exact_mass - min(natural, key=lambda i: i.mass_number).exact_mass
    out.setflags(write=False)
    return out


def _own_tables(columns: np.ndarray, natural: np.ndarray, complement: np.ndarray | None,
                isotopes: np.ndarray | None, fixed: np.ndarray | None, known: np.ndarray, limit: np.ndarray,
                width: int, settings, *, isotope_min: int, isotope_max: int, joint: np.ndarray | None = None):  # fmt: skip
    """``shadows.OwnIons`` of ions (one row each) and the lowest and highest
    isotope each can have, from M0: ``natural`` (``(R, len(columns))``,
    the elements ``columns`` of ``ELEMENT_SYMBOLS``) its natural atoms,
    ``complement`` (fragments) its complement's, ``isotopes`` / ``fixed``
    its fixed heavy atoms by isotope (``heavy_isotopes``), ``known``
    whether they are, ``limit`` the most extra neutrons its precursor can
    carry as its isolation sends it (-1: no bound), and ``joint`` where
    that isolation is the monoisotopic one, whose J decides the floor.
    Returns the table, ``known``, and the bounds (an unknown ion's: 0 and
    its limit, or no bound).

    - Below M0: each fixed heavy atom's neutrons over its element's
      lightest isotope (¹⁸O two; the third Claude review of §1.3, which
      found ³⁴S given its element's span of four), its lighter forms at
      every way of lacking them, each with its share from the label's
      enrichment and convolved with the ion's natural bins
      (:class:`~constellation.massspec.sweep.shadows.OwnIons`; the fourth
      Claude review of §1.3, F1 and the PI's purity floor); and an element
      whose lightest isotope is not its monoisotopic one, its natural
      lighter isotopologues (selenium: ``reference_offsets``), the two
      together where an ion has both (S-D: the lowest is their sum).
    - Above: its natural atoms' reach above M0, and no more than ``limit``
      plus what its complement can lie below its own M0 (selenium's six:
      the fourth Claude review of §1.3, S-A, a b ion opposite SeMet carries
      M+4 under the monoisotopic isolation, J 10⁻³ of its apex).
    - Shares (``settings.own_floor`` above 0): under the monoisotopic
      isolation (``joint``), the joint share J_F(j) = P_F(j)·Σ_k P_C(k − j)
      over the precursor isotopes it sends (M0); elsewhere P_F, the
      fragment's own (the fourth Claude review of §1.3, S-C: J over a
      modelled envelope differed from P_F only by the envelope's own tail
      cut, and a position at 1–2·10⁻⁶ of the apex became chance; the
      author's decision (e), for the PI to confirm). Each as a share of
      its apex, and the highest cut where it falls below the floor.
    - Offsets: each isotope's bin mean less M0 (``isotope_mass_defects``,
      from the lightest isotopologue for a selenium ion), times its charge.

    Only the isotopes a shift can reach are tabled: ``width`` is the
    plan's (``QueryPlan._own_width``), past which no shift reaches, and an
    ion whose isotopes above M0 all lie below the nearest shift above
    (and that has none below) is not tabled at all. A row's shares are
    computed at a width of its own and its offsets are a prefix of the
    same series however many are computed, so neither moves with what
    else is asked."""
    from math import lgamma, log, log1p

    from constellation.core.chem.isotopes import _reference_offsets
    from constellation.massspec.peptide.fragment_envelope import _SPANS, _distinct_rows, lighter_steps
    from constellation.massspec.sweep.shadows import FORM_KEY, OwnIons

    n = natural.shape[0]
    unbounded = np.iinfo(np.int32).max
    known = np.asarray(known, bool).copy()
    limit = np.asarray(limit, np.int64)
    joint = np.zeros(n, bool) if joint is None else np.asarray(joint, bool)
    lowest = np.zeros(n, np.int64)
    highest = np.where(limit >= 0, limit, unbounded).astype(np.int64)
    reference = np.zeros(n, np.int64)
    forms = np.full(n, -1, np.int64)
    floor = settings.own_floor
    rows = np.flatnonzero(known)
    columns = np.asarray(columns, np.int64)
    nat = np.asarray(natural, np.int64)[rows]
    refs = _reference_offsets()[columns]
    ref = nat @ refs
    reach = nat @ _SPANS[columns] - ref
    lim = limit[rows]
    bounded = lim >= 0
    ref_c = np.asarray(complement, np.int64)[rows] @ refs if complement is not None else np.zeros(rows.size, np.int64)
    top = np.minimum(np.where(bounded, np.minimum(reach, lim + ref_c), reach), width - 1)
    excess, lost = lighter_steps(isotopes)
    held = np.zeros((rows.size, excess.size), np.int64) if fixed is None else np.asarray(fixed, np.int64)[rows]
    labelled = held @ excess if excess.size else np.zeros(rows.size, np.int64)
    low = -labelled - ref
    reference[rows] = ref
    lowest[rows] = low
    # The lowest isotope at or above M0 a shift reaches from a channel of
    # the plan's isotopes (``isotope_min``..``isotope_max``); an ion with
    # nothing physical from there up (and no natural isotope below M0)
    # needs no table.
    shifts = np.asarray(settings.shifts, np.int64)
    reachable = [max(isotope_min + k, 0) for k in shifts.tolist() if isotope_max + k >= 0]
    first_up = min(reachable) if reachable else unbounded
    tabled = (top >= first_up) | (ref > 0)
    span_of = np.where(tabled, top + ref + 1, 0)
    span = int(span_of.max()) if span_of.size else 0
    table_offset = np.full((n, span), np.nan)
    table_share = np.full((n, span), np.nan) if floor > 0 else np.zeros((0, 0))
    t = np.flatnonzero(tabled)
    if t.size:
        if floor > 0:
            shares = np.full((t.size, span), np.nan)
            by_joint = joint[rows[t]] & bounded[t]
            free = np.flatnonzero(~by_joint)
            if free.size:
                shares[free] = _natural_shares(columns, nat[t[free]], ref[t[free]], width, span)
            held_rows = np.flatnonzero(by_joint)
            if held_rows.size:
                shares[held_rows] = _joint_over_envelope(columns, nat[t[held_rows]],
                                                         np.asarray(complement, np.int64)[rows[t[held_rows]]],
                                                         lim[t[held_rows]], span)  # fmt: skip
            # Nothing past the last isotope above the floor.
            above = shares >= floor
            last = np.where(above.any(axis=1), span - 1 - np.argmax(above[:, ::-1], axis=1), -1)
            top[t] = np.minimum(top[t], last - ref[t])
            table_share[rows[t]] = shares
        # Where each isotope lies: its bin's mean, less M0, each distinct
        # composition once at the width it needs (a prefix of the same
        # series at any width: the same bits).
        w = int(np.maximum(top[t] + ref[t] + 1, 1).max())
        table_offset[rows[t], :w] = _natural_offsets(columns, nat[t], w)
    highest[rows] = top
    # Each distinct set of fixed heavy atoms' lighter forms: every way of
    # lacking s neutrons, s up to what a shift can reach below the lowest
    # isotope placed plus what a natural bin can add back, each way's share
    # against the fully labelled form's from its atoms' enrichment, those
    # below the floor dropped; and the natural bins they are convolved with.
    steps = np.zeros(0, np.int64)
    masses = np.zeros(0)
    ratios = np.zeros(0)
    nat_offset = np.zeros((n, 0))
    nat_share = np.zeros((n, 0))
    most = max(0, -(int(shifts.min()) + isotope_min))
    with_forms = np.flatnonzero(labelled > 0)
    if most and with_forms.size:
        deepest = most + int(np.maximum(reach[with_forms], 0).max())
        enrich = settings.enrichment_of(isotopes)
        log_odds = np.array([log1p(-q) - log(q) if q < 1.0 else -np.inf for q in enrich.tolist()])
        # Ways are kept down to a share of FORM_TAIL times the floor, and
        # judged by the floor where they are summed (``own_positions``: an
        # isotope's components together, as a natural bin is), so a way
        # below the floor still counts in its isotope's sum (the fifth
        # Claude review of §1.3, F-2). Cut only once a way is whole: a
        # later atom's factor C(n, m)·((1 − p)/p)^m can exceed 1, so a
        # partial way below the cut could end above it.
        # The logs summed, not the product logged: below about 5·10⁻³¹⁵ a
        # floor times FORM_TAIL is 0 (the sixth Claude review of §1.3, L-2).
        least = log(floor) + log(FORM_TAIL) if floor > 0 else -np.inf
        kinds, kind_of = _distinct_rows(held[with_forms])
        forms[rows[with_forms]] = kind_of
        keys, lacks, shares_of = [], [], []
        for f, counts in enumerate(kinds.tolist()):
            ways_s = np.zeros(1, np.int64)
            ways_m = np.zeros(1)
            ways_l = np.zeros(1)
            for t_, m in enumerate(counts):
                if not m or not excess[t_]:
                    continue
                take = np.arange(min(m, deepest // int(excess[t_])) + 1, dtype=np.int64)
                choose = np.array([lgamma(m + 1) - lgamma(x + 1) - lgamma(m - x + 1) for x in take.tolist()])
                odds = np.where(take > 0, take * log_odds[t_] if np.isfinite(log_odds[t_]) else -np.inf, 0.0)
                ways_s = (ways_s[:, None] + take[None, :] * excess[t_]).reshape(-1)
                ways_m = (ways_m[:, None] + take[None, :] * lost[t_]).reshape(-1)
                ways_l = (ways_l[:, None] + (choose + odds)[None, :]).reshape(-1)
                keep = (ways_s <= deepest) & np.isfinite(ways_l)
                ways_s, ways_m, ways_l = ways_s[keep], ways_m[keep], ways_l[keep]
            keep = ways_l >= least
            ways_s, ways_m, ways_l = ways_s[keep], ways_m[keep], ways_l[keep]
            some = ways_s > 0
            keys.append(f * FORM_KEY + ways_s[some])
            lacks.append(ways_m[some])
            shares_of.append(np.exp(ways_l[some]))
        steps = np.concatenate(keys)
        masses = np.concatenate(lacks)
        ratios = np.concatenate(shares_of)
        order = np.argsort(steps, kind="stable")
        steps, masses, ratios = steps[order], masses[order], ratios[order]
        # The natural bins a form is convolved with: from the lightest, up to
        # those a component below M0 can come from (t = j + s ≤ s − 1), and
        # a way lacks at most the ion's own ``labelled`` neutrons, so no more
        # than ``labelled − 1`` bins up. Until the sixth Claude review of §1.3
        # (E-1) the bound was ``deepest − 1``, the ion's whole natural reach
        # past the deepest shift (some 464 bins a tryptic ion, at a cost
        # quadratic in it): the same bits, 78 % of a labelled ask's time.
        if steps.size:
            rw = ref[with_forms]
            room = np.minimum(np.maximum(reach[with_forms], 0), np.maximum(labelled[with_forms] - 1, 0))
            v = int((rw + room + 1).max())
            nat_offset = np.full((n, v), np.nan)
            got = _natural_offsets(columns, nat[with_forms], v)
            past = np.arange(v)[None, :] > (rw + np.maximum(reach[with_forms], 0))[:, None]
            nat_offset[rows[with_forms]] = np.where(past, np.nan, got)
            if floor > 0:
                nat_share = np.full((n, v), np.nan)
                nat_share[rows[with_forms]] = _natural_shares(columns, nat[with_forms], rw, v, v)
    return (OwnIons(reference, table_offset, table_share, forms, steps, masses, ratios, nat_offset, nat_share),
            known, lowest, highest)  # fmt: skip


def _own_loss_tables(columns: np.ndarray, natural: np.ndarray, known: np.ndarray, settings, *,
                     isotope_max: int = 0, highest: np.ndarray | None = None):  # fmt: skip
    """``shadows.OwnLosses`` of fragment ions (one row each; ``natural``
    their natural atoms over the elements ``columns``, ``known`` whether
    they are): each loss form of ``settings.own_losses`` (of
    :data:`~constellation.massspec.sweep.shadows.OWN_LOSSES`)
    (the ion less the molecule, from its natural atoms: an ion with too
    few, a ``<18O>`` ion's water, has none) with its natural isotopes'
    offsets (bin means less M0, ``isotope_mass_defects``) and which are its
    own: within its atoms' reach, and not below ``settings.own_floor`` of
    its apex (its natural shares; ``own_floor`` 0 keeps every one in
    reach). As many isotopes as a shift can reach from any of an ion's
    channels (to ``isotope_max``): the largest shift plus the heaviest loss
    in steps plus that isotope. ``highest`` (per ion, the most isotopes
    above M0 its isolation lets it carry: 0 under the monoisotopic one, or
    what its complement's lighter forms add; None for no bound) holds each
    loss form's isotopes as it holds the ion's own."""
    from math import ceil

    from constellation.core.chem.composition import Composition
    from constellation.core.chem.isotopes import _reference_offsets
    from constellation.massspec.peptide.fragment_envelope import _SPANS
    from constellation.massspec.sweep.shadows import OwnLosses

    columns = np.asarray(columns, np.int64)
    nat = np.asarray(natural, np.int64)
    known = np.asarray(known, bool)
    n = nat.shape[0]
    shifts = np.asarray(settings.shifts, np.int64)
    if not settings.own_losses:
        return OwnLosses.none()
    comps = [Composition.from_formula(f) for f in settings.own_losses]
    mass = np.array([c.mass for c in comps], np.float64)
    whole = [np.asarray(c.counts.numpy(), np.int64) for c in comps]
    width = max(int(shifts.max()), 0) + ceil(float(mass.max()) / settings.spacing) + 2 + max(int(isotope_max), 0)
    refs = _reference_offsets()[columns]
    ref = nat @ refs if n else np.zeros(0, np.int64)
    span = width + (int(ref.max()) if ref.size else 0)
    offset = np.full((len(comps), n, span), np.nan)
    own = np.zeros((len(comps), n, span), bool)
    for l_, counts in enumerate(whole):
        lost = counts[columns]
        # An element of the molecule the ions do not hold: none can lose it.
        if lost.sum() != counts.sum() or n == 0:
            continue
        rest = nat - lost[None, :]
        can = known & (rest >= 0).all(axis=1)
        rows = np.flatnonzero(can)
        if rows.size == 0:
            continue
        left = rest[rows]
        r = left @ refs
        reach = left @ _SPANS[columns] - r
        j = np.arange(span, dtype=np.int64)[None, :] - r[:, None]
        mine = j <= reach[:, None]
        if highest is not None:
            mine &= j <= np.asarray(highest, np.int64)[rows][:, None]
        if settings.own_floor > 0:
            shares = _natural_shares(columns, left, r, width, span)
            mine &= np.nan_to_num(shares, nan=0.0) >= settings.own_floor
        # Where each own isotope lies, as far as the last of them (a prefix
        # of the same series at any width, as ``_own_tables``' offsets).
        last = np.where(mine.any(axis=1), span - 1 - np.argmax(mine[:, ::-1], axis=1), -1)
        w = int(last.max()) + 1
        if w <= 0:
            continue
        offset[l_, rows, :w] = _natural_offsets(columns, left, w)
        own[l_, rows] = mine
    return OwnLosses(mass, offset, own)


def _natural_offsets(columns: np.ndarray, natural: np.ndarray, w: int) -> np.ndarray:
    """Per composition (``natural``, the elements ``columns``), where each
    of its first ``w`` bins from its lightest isotopologue lies against its
    monoisotopic mass (Da): its bin mean less M0 (``isotope_mass_defects``,
    each distinct composition once)."""
    from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
    from constellation.core.chem.isotopes import _reference_offsets, isotope_mass_defects
    from constellation.massspec.peptide.fragment_envelope import _SPANS, _distinct_rows

    distinct, of = _distinct_rows(np.asarray(natural, np.int64))
    full = np.zeros((distinct.shape[0], len(_SPANS)), np.int64)
    full[:, columns] = distinct
    defects = isotope_mass_defects(full, w, from_lightest=True)
    r = distinct @ _reference_offsets()[columns]
    j = np.arange(w, dtype=np.int64)[None, :] - r[:, None]
    offset = j.astype(np.float64) * ISOTOPE_MASS_DIFF + defects
    shifted = r != 0
    if shifted.any():
        c = full[shifted] @ _mono_over_lightest() - r[shifted] * ISOTOPE_MASS_DIFF
        offset[shifted] = offset[shifted] - c[:, None]
    return offset[of]


def _precursor_tops(natural: np.ndarray, tail: float) -> np.ndarray:
    """Per composition (``(N, E)`` natural atoms, no element whose lightest
    isotope is not its monoisotopic one), the last isotope of its binned
    envelope before what is left is at most ``tail``: what a modelled
    isolation envelope sends at most, at a tail of the own rule's own
    (the fourth Claude review of §1.3, L-5: a fragment's own isotopes moved
    with ``Isolation.tail``, 338 of 624 masks at 1e-4; decision (d)). Its
    reach where the series is short of 1 − ``tail``."""
    from constellation.core.chem.isotopes import _bin_series
    from constellation.massspec.peptide.fragment_envelope import _SPANS, _distinct_rows

    natural = np.asarray(natural, np.int64)
    out = np.zeros(natural.shape[0], np.int64)
    if natural.shape[0] == 0:
        return out
    distinct, of = _distinct_rows(natural)
    reach = distinct @ _SPANS
    k = int(min(int(reach.max()) + 1, np.ceil(_apex_reach(distinct).max() * 2 + 10)))
    p, _ = _bin_series(distinct, max(k, 1), moments=False)
    done = np.cumsum(p, axis=1) >= 1.0 - tail
    tops = np.where(done.any(axis=1), np.argmax(done, axis=1), reach)
    return np.minimum(tops, reach).astype(np.int64)[of]


def _natural_shares(columns: np.ndarray, natural: np.ndarray, ref: np.ndarray, width: int, span: int) -> np.ndarray:
    """P(b) (bins from the lightest isotopologue) as a share of its apex,
    ``span`` bins, each row computed at the plan's ``width`` (with its
    reference offset) or further where its apex may lie past it
    (:func:`_apex_reach`): what decides the floor where nothing bounds an
    ion's isotopes."""
    from constellation.core.chem.isotopes import isotope_distributions
    from constellation.massspec.peptide.fragment_envelope import _SPANS, _distinct_rows

    full_w = np.maximum(width + ref, np.ceil(_apex_reach_narrow(columns, natural)).astype(np.int64))
    distinct, of = _distinct_rows(np.column_stack([full_w, natural]))
    out = np.full((distinct.shape[0], span), np.nan)
    counts = np.zeros((distinct.shape[0], len(_SPANS)), np.int64)
    counts[:, columns] = distinct[:, 1:]
    for w in np.unique(distinct[:, 0]).tolist():
        sel = np.flatnonzero(distinct[:, 0] == w)
        dist = isotope_distributions(counts[sel], w)
        apex = dist.max(axis=1, keepdims=True)
        kept = min(w, span)
        rel = np.full((sel.size, span), np.nan)
        np.divide(dist[:, :kept], apex, out=rel[:, :kept], where=apex > 0)
        out[sel] = rel
    return out[of]


def _joint_over_envelope(columns: np.ndarray, fragment: np.ndarray, complement: np.ndarray, limit: np.ndarray,
                         span: int) -> np.ndarray:  # fmt: skip
    """J_F(j) = P_F(j)·Σ_k P_C(k − j) over precursor isotopes k = 0..limit
    (each as sent), as a share of its apex, at isotopes from each
    fragment's lightest (``span`` of them): the most of the fragment a
    window of that envelope can give, per incident precursor. P_F and P_C
    are the exact series products of the atoms' natural isotopes
    (``core.chem.isotopes._bin_series``, as ``isotope_mass_defects``
    computes them: non-negative sums, exactly 0 past an ion's reach), each
    distinct composition once, to the bins the envelope sends, so a row's
    values are its own whatever else is asked; the sum over k is a
    difference of P_C's cumulative sums."""
    from constellation.core.chem.isotopes import _bin_series, _reference_offsets
    from constellation.massspec.peptide.fragment_envelope import _SPANS, _distinct_rows

    n = fragment.shape[0]
    refs = _reference_offsets()[columns]
    ref_p = fragment @ refs + complement @ refs
    sent = ref_p + limit + 1  # bins from the lightest: the precursor's M0 is bin ref_p
    k = int(sent.max())
    distinct, of = _distinct_rows(np.concatenate([fragment, complement]))
    counts = np.zeros((distinct.shape[0], len(_SPANS)), np.int64)
    counts[:, columns] = distinct
    p, _ = _bin_series(counts, k, moments=False)
    p_f, p_c = p[of[:n]], p[of[n:]]
    # Σ_{k = ref_p}^{sent − 1} P_C(k − b) = C(sent − 1 − b) − C(ref_p − 1 − b),
    # C the cumulative sum of P_C (0 below bin 0).
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(p_c, axis=1)], axis=1)
    b = np.arange(k)[None, :]
    rows = np.arange(n)[:, None]
    hi = np.clip(sent[:, None] - b, 0, k)
    lo = np.clip(ref_p[:, None] - b, 0, k)
    j = p_f * (cum[rows, hi] - cum[rows, lo])
    j[b >= sent[:, None]] = 0.0
    apex = j.max(axis=1, keepdims=True)
    out = np.full((n, span), np.nan)
    kept = min(k, span)
    np.divide(j[:, :kept], apex, out=out[:, :kept], where=apex > 0)
    return out


class _PerQuery:
    """Per-channel values of one kind of a plan's channels (``width`` a
    channel, or one a block of ``stride`` channels: an ion's isotopes),
    computed for the queries asked and kept: each query's first value in a
    store of the values asked so far (-1: not yet), grown by a quarter as
    asked, so a plan's cache costs 8 bytes a query and the values asked
    (the second Claude review of §1.3, F5: the reach was kept for every
    channel of the plan, 41 MiB a worker at 400,000 queries; its third:
    grown twofold, a store held 27 % more than it used, the reach was kept
    for each of an ion's isotopes, and the own positions as int64 for 40
    bits). ``compute`` gives the values of whole queries' channels (or
    blocks), in order, and is given at most ``budget`` channels a call (the
    third Claude review of §1.3: a window group's 20,000 queries were one
    call, +9.5 GB)."""

    def __init__(self, channels: Channels, width: int, dtype, compute, *, stride: int = 1,
                 budget: int | None = None) -> None:  # fmt: skip
        self.channels = channels
        self.compute = compute
        self.stride = int(stride)
        self.budget = PER_QUERY_CHANNELS if budget is None else int(budget)
        self.start = np.full(channels.offsets.size - 1, -1, np.int64)
        self.values = np.empty((0, width), dtype)
        self.used = 0

    def at(self, channel_at: np.ndarray, channel_query: np.ndarray | None,
           out: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
        ch = self.channels
        n = channel_at.size

        def queries_of(a: int, b: int) -> np.ndarray:
            # Each channel's query, given or found a chunk at a time (the
            # fourth Claude review of §1.3, E1: a call's queries were 8 B a
            # channel asked).
            if channel_query is not None:
                return channel_query[a:b]
            return np.searchsorted(ch.offsets, channel_at[a:b], side="right") - 1

        # The queries not yet computed, found a chunk at a time (a whole
        # call's ``start[channel_query]`` was 8 B a channel asked).
        new = np.unique(np.concatenate([np.zeros(0, np.int64)] + [
            q[self.start[q] < 0] for q in (queries_of(a, min(a + _GATHER, n)) for a in range(0, n, _GATHER))]))  # fmt: skip
        if new.size:
            counts = ch.counts(new) // self.stride
            ends = np.cumsum(ch.counts(new))
            parts = []
            a = 0
            while a < new.size:
                done = int(ends[a - 1]) if a else 0
                b = max(int(np.searchsorted(ends, done + self.budget, side="right")), a + 1)
                got = np.asarray(self.compute(new[a:b]), self.values.dtype)
                parts.append(got.reshape(int(counts[a:b].sum()), self.values.shape[1]))
                a = b
            need = self.used + int(counts.sum())
            if need > self.values.shape[0]:
                size = max(need, self.values.shape[0] + self.values.shape[0] // 4, 1024)
                grown = np.empty((size, self.values.shape[1]), self.values.dtype)
                grown[: self.used] = self.values[: self.used]
                self.values = grown
            at = self.used
            for got in parts:
                self.values[at : at + got.shape[0]] = got
                at += got.shape[0]
            self.start[new] = self.used + np.cumsum(counts) - counts
            self.used = need
        # Gathered a chunk at a time, so the index arrays are a chunk's, not
        # the call's (the fourth Claude review of §1.3, E1), into ``out``
        # where given.
        given = out is not None
        if not given:
            out = np.empty((n, self.values.shape[1]), self.values.dtype)
        for a in range(0, n, _GATHER):
            b = min(a + _GATHER, n)
            q = queries_of(a, b)
            out[a:b] = self.values[self.start[q] + (channel_at[a:b] - ch.offsets[q]) // self.stride]
        if not given:
            out.setflags(write=False)
        return out


#: The most channels :class:`_PerQuery` computes in one call.
PER_QUERY_CHANNELS = 1 << 17

#: The most channels :meth:`_PerQuery.at` gathers at once.
_GATHER = 1 << 16

#: The most channels of a kind own positions are computed for in one call
#: (:meth:`QueryPlan.own_positions_at`), so what a call holds is bounded
#: whatever the window group (the third Claude review of §1.3, E1: +9.5 GB
#: at 20,000 queries): an MS1 channel's ion costs more than a fragment's
#: (a peptide's tables span every isotope a shift reaches, where a
#: fragment's stop at what its precursor's envelope sends).
OWN_CHANNELS = {ISOTOPES: 1 << 14, FRAGMENTS: 1 << 16}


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
    # An ion's M+1 and higher carry no abundance of their own: the compile
    # gives them NaN, and the share is the M0 row's (the third Claude review
    # of §1.3, L-7: 0.5 on an M+1 row was written and read).
    if not bool(np.isnan(np.asarray(fragments.abundance).reshape(-1, n)[:, 1:]).all()):
        raise ValueError("the plan's fragment isotope channels above M0 carry an abundance (NaN: an ion's share is "
                         "its M0 row's)")  # fmt: skip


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


def _made(*, verified: bool, **fields) -> QueryPlan:
    """A :class:`QueryPlan` of parts this module computed and nobody else
    holds: frozen in place, not copied; ``verified`` where its chemistry is
    known to be this code's (:attr:`QueryPlan.verified`)."""
    token = _TRUSTED.set(True)
    try:
        plan = QueryPlan(**fields)
    finally:
        _TRUSTED.reset(token)
    # The chemistry it is made under: a plan is verified only while that is
    # this process's (:attr:`QueryPlan.verified`).
    object.__setattr__(plan, "_verified_key", plan._chemistry_key() if verified else None)
    return plan


#: Set while a sweep runs that has given its experimental warning, so its
#: plan's parts and the plans its workers read do not give it again.
_EXPERIMENTAL_WARNED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "constellation_sweep_experimental_warned", default=False)  # fmt: skip

#: Every sweep output's metadata key naming the experimental paths its sweep
#: took (JSON list), where it took any.
EXPERIMENTAL_KEY = b"x.massspec.sweep.experimental"


def experimental_paths_of(value, where: str) -> list[str]:
    """The experimental paths ``value`` names: a mark's value
    (:data:`EXPERIMENTAL_KEY`, JSON bytes or text), or the list a fit
    records. A list of distinct non-empty strings, or None for none;
    anything else is refused naming ``where`` (the Claude review of PR B
    after the PR A merge, F3, D57: ``"abc"`` was read as three paths and
    ``null`` raised a TypeError)."""
    if value is None:
        return []
    if isinstance(value, (bytes, str)):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{where}: its experimental mark is not JSON ({str(value)[:80]!r})") from None
        if value is None:
            raise ValueError(f"{where}: its experimental mark is null, not a list of paths")
    if (not isinstance(value, (list, tuple)) or not all(isinstance(p, str) and p for p in value)
            or len(set(value)) != len(value)):  # fmt: skip
        raise ValueError(f"{where}: an experimental mark is a list of distinct non-empty strings, not {value!r}")
    return list(value)


def canonical_experimental(*paths: Sequence[str]) -> list[str]:
    """The union of experimental path lists in one order, sorted, so that
    the same rows named in another order give one mark and one key (D56)."""
    return sorted({p for ps in paths for p in ps})


def warn_experimental(paths: Sequence[str], stacklevel: int = 3) -> None:
    """The experimental warning for a label path (PI, 2026-12-26)."""
    import warnings

    from constellation.core.warnings import ExperimentalWarning

    if paths:
        warnings.warn(f"EXPERIMENTAL; needs SILAC test data: labelled peptides take {'; '.join(paths)}, which no "
                      f"labelled test data has evaluated (the purity floor assumes each labelled atom at its "
                      f"enrichment, 99 atom % by default, ShadowSettings.enrichment)",
                      ExperimentalWarning, stacklevel=stacklevel)  # fmt: skip


def begin_experimental(plan: QueryPlan, shadows: bool) -> tuple[list[str] | None, contextvars.Token | None]:
    """A sweep's experimental warning, given once for the run: where no
    sweep around this one has given it, the paths the plan takes (warned
    here, to be named in every output's metadata, :data:`EXPERIMENTAL_KEY`)
    and the token that ends the run (``_EXPERIMENTAL_WARNED.reset``); inside
    one, ``(None, None)``: the outer sweep warns and marks. What ``sweep``
    and ``sweep_precursor_major`` both call (the fifth Claude review of
    §1.3, L-1: the latter, called directly, warned once a unit or not at all
    and marked nothing)."""
    if _EXPERIMENTAL_WARNED.get():
        return None, None
    paths = plan.experimental_paths(levels=plan.levels, shadows=shadows)
    warn_experimental(paths, stacklevel=4)
    return paths, _EXPERIMENTAL_WARNED.set(True)


def _resolves_labels(modified_sequences) -> bool:
    """Whether any sequence's precursor holds fixed heavy atoms once its
    chemistry is resolved (``precursor_compositions``: a modification's
    ``heavy_atoms``, a substitution, a global isotope label), each distinct
    sequence with a bracket or a label once. A sequence whose composition
    is not known holds none unless it names a labelled atom anyway
    (:func:`_names_heavy_atoms`); a bare mass names none. Decided from the
    resolved chemistry, not by matching names (the fifth Claude review of
    §1.3, M-2: ``[Label:13C(6)15N(2)|INFO:x]`` took the label path with no
    warning)."""
    from constellation.massspec.peptide.fragment_envelope import precursor_compositions

    seqs = modified_sequences
    if isinstance(seqs, pa.ChunkedArray):
        seqs = seqs.combine_chunks() if seqs.num_chunks != 1 else seqs.chunk(0)
    if len(seqs) == 0:
        return False
    seqs = pc.unique(pc.fill_null(seqs, ""))
    # A bracket, a label or a labile modification's braces (the sixth Claude
    # review of §1.3, M-2: ``{Label:13C(6)15N(2)}PEPTIDEK`` took the label
    # path with no warning and no mark).
    seqs = _label_candidates(seqs.filter(pc.match_substring_regex(seqs, r"[\[<{]")).to_pylist())
    # Resolved a few first, then more: a labelled plan is found in its first
    # few (the grammar parses a label's name at about 25 ms a sequence; all
    # 100,000 of a SILAC plan took 116 s), and an unlabelled one has none.
    start, size = 0, 16
    while start < len(seqs):
        parsed = []
        for m in seqs[start:start + size]:
            try:
                parsed.append(_peptidoform(m))
            except (ValueError, LookupError, ProFormaError):  # not one this module compiles; its compile says so
                continue
        start, size = start + size, min(size * 4, 4096)
        if parsed:
            _, _, fixed, known = precursor_compositions(parsed)
            if fixed.size and (fixed > 0).any():
                return True
            if any(_names_heavy_atoms(parsed[i]) for i in np.flatnonzero(~known).tolist()):
                return True
    return False


#: A bracket's or a labile modification's braces' contents (innermost), a
#: part of one that is a mass alone (CV-tagged or not), ProForma's CV name
#: prefixes (a name after one is looked up as itself,
#: ``core.sequence.protein._modref_lookup_key``), its accession CVs, and a
#: group label with its score.
_BRACKET = re.compile(r"\[([^\[\]]*)\]|\{([^{}]*)\}")
_MASS_PART = re.compile(r"(?i)^((obs|u|m|r|x|g):)?\s*[+-]?\d+(\.\d*)?$")
_CV_NAME_PART = re.compile(r"(?i)^(u|m|r|x|g):(.*)$")
_CV_ACCESSION_PART = re.compile(r"(?i)^(unimod|mod|resid|xlmod|gno):[A-Za-z0-9]+$")
_GROUP_PART = re.compile(r"#[^#]*$")


def _label_candidates(seqs: list[str]) -> list[str]:
    """The sequences that can hold fixed heavy atoms, each a candidate the
    resolution then decides: one with a global label or fixed-modification
    rule (``<``), or a bracket or labile modification's braces any
    ``|``-separated part of which names a modification with heavy atoms or
    names nothing the vocabulary knows (resolved to say). Not a candidate
    for what cannot name heavy atoms however it resolves: a known light
    modification, an INFO tag, a mass, a glycan, a formula without an
    isotope (one with an isotope stays a candidate), an accession the
    vocabulary does not hold (``MOD:00719``: the compile resolves
    accessions through it alone), and a name after a CV name prefix
    (``U:``, ``M:``, ...) as the name itself, as the compile looks it up.
    Until the sixth Claude review of §1.3 a formula, a glycan and every
    CV-prefixed spelling were candidates, parsed by the grammar at 8–9 ms a
    sequence (L-1, E-3: some 15 minutes for 100,000 unlabelled sequences
    spelled ``[Formula:HPO3]`` or ``[U:Oxidation]``, on every sweep of a
    plan read from disk), and braces were not looked in (M-2)."""
    from constellation.core.chem.modifications import UNIMOD

    verdict: dict[str, bool] = {}

    def heavy(key: str) -> bool | None:
        # Whether ``key`` names a modification with heavy atoms; None where
        # the vocabulary knows no such name.
        try:
            return any(int(c) > 0 for c in UNIMOD.get(key).heavy_atoms.values())
        except (KeyError, LookupError, ValueError):
            return None

    def part_can_be_heavy(part: str) -> bool:
        part = _GROUP_PART.sub("", part).strip()
        folded = part[:8].casefold()
        if not part or folded.startswith(("info:", "glycan:")) or _MASS_PART.match(part):
            return False
        if folded.startswith("formula:"):
            return False  # an isotope in it is an inner bracket, judged on its own
        if _CV_ACCESSION_PART.match(part):
            return bool(heavy(part))
        named = _CV_NAME_PART.match(part)
        if named:
            part = named.group(2).strip()
        found = heavy(part)
        return True if found is None else found

    def heavy_or_unknown(token: str) -> bool:
        if token not in verdict:
            verdict[token] = any(part_can_be_heavy(part) for part in token.split("|"))
        return verdict[token]

    return [m for m in seqs
            if "<" in m or any(heavy_or_unknown(a or b) for a, b in _BRACKET.findall(m))]  # fmt: skip


def _names_heavy_atoms(peptidoform) -> bool:
    """Whether a peptidoform whose composition is not known names a
    labelled atom anyway (a modification with ``heavy_atoms``, a global
    isotope label): its m/z holds the label though no path models it
    (``[Label:13C(6)15N(2)]-PEPTIDEK``: the label's atoms are not the
    first residue's), so it is warned of as labelled."""
    from constellation.core.chem.modifications import UNIMOD
    from constellation.core.sequence.protein import _modref_lookup_key, _walk_modrefs

    if peptidoform.global_isotopes:
        return True
    for modref in _walk_modrefs(peptidoform):
        if modref.cv == "INFO" or modref.formula is not None or (modref.accession is None and modref.name is None):
            continue
        try:
            heavy = UNIMOD.get(_modref_lookup_key(modref)).heavy_atoms
        except (KeyError, LookupError, ValueError):
            continue
        if any(int(c) > 0 for c in heavy.values()):
            return True
    return False


#: Where a plan's queries are looked for, which is not its chemistry
#: (:meth:`QueryPlan._with_where`).
_WHERE = ("rt_lo", "rt_hi", "ms1_rt_lo", "ms1_rt_hi", "assigned_scan")


#: A labelled ion's lighter-form ways are kept down to this fraction of the
#: own floor (``ShadowSettings.own_floor``) and dropped below it: those
#: dropped add at most this times the floor per way to any isotope's sum,
#: which the floor judges (``_own_tables``; a few hundred ways an ion).
FORM_TAIL = 1e-9


#: A plan's per-query arrays that say what its channels were computed from,
#: or what its outputs name its queries by, copied where given and frozen
#: (:func:`_freeze`).
_PER_QUERY = ("precursor_charge", "precursor_mz", "precursor_mz_derived", "query_ids")


def _lock(value) -> None:
    if isinstance(value, np.ndarray):
        value.setflags(write=False)


def _sealed(value):
    """``value`` read-only for good: an array as a read-only view of its
    data made read-only too, so ``setflags(write=True)`` is refused (the
    fourth Claude review of §1.3, L-B: an array that owns its data can be
    made writable again, and ``fragments.mz += 0.5`` was then written as a
    verified plan's); anything else as it is."""
    if not isinstance(value, np.ndarray):
        return value
    owner = value
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    if owner.flags.writeable:
        owner.setflags(write=False)
    if value.flags.writeable:
        value.setflags(write=False)
    if value.base is None:
        value = value.view()
        value.setflags(write=False)
    return value


def _seal_part(part) -> None:
    """A plan's part (channels, an envelope) with its arrays :func:`_sealed`."""
    for name, value in list(vars(part).items()):
        if isinstance(value, np.ndarray):
            object.__setattr__(part, name, _sealed(value))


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
    """The plan's arrays made read-only for good once checked
    (:func:`_sealed`): its channels are held to its settings where it is
    made (``_check_fragment_isotope_channels``) and a scorer trusts that, so
    they cannot be changed after (Codex's re-review of §1.3). Run again on
    unpickling (``__setstate__``): pickle and deepcopy give writable
    arrays."""
    # Where a query is looked for (RT bounds, an assigned scan) is not its
    # chemistry and is replaced by ``with_bounds``, never in place: sealed
    # too (the fifth Claude review of §1.3, M-1).
    for name in _PER_QUERY + ("source_digest",) + _WHERE:
        value = getattr(plan, name, None)
        if isinstance(value, np.ndarray):
            object.__setattr__(plan, name, _sealed(value))
    for part in (plan.isotopes, plan.fragments, plan.envelope):
        if part is not None:
            _seal_part(part)


class _FrozenDescription(dict):
    """A fragment abundance description that cannot be changed in place
    (the fourth Claude review of §1.3, L-8, L-B: ``plan.fragment_abundance
    ["source"] = "mine"`` stuck on a verified plan, and was written): a
    ``dict`` to read, JSON and compare, its nested dicts and lists frozen
    alike (:class:`_FrozenList`)."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("a plan's fragment abundance description cannot be changed: make the plan again")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _refuse

    def __reduce__(self):
        return (_FrozenDescription, (dict(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class _FrozenList(list):
    """A list in a frozen description (:class:`_FrozenDescription`): a
    ``list`` to read, JSON and compare (``[] == _FrozenList()``), that
    cannot be changed in place."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("a plan's fragment abundance description cannot be changed: make the plan again")

    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = extend = insert = pop = remove = clear = sort = \
        reverse = _refuse  # fmt: skip

    def __reduce__(self):
        return (_FrozenList, (list(self),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _frozen_value(value):
    if isinstance(value, dict):
        return _FrozenDescription({k: _frozen_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return _FrozenList(_frozen_value(v) for v in value)
    return value


def _thawed(value):
    """A frozen description (:func:`_frozen_value`) as plain dicts and lists."""
    if isinstance(value, dict):
        return {k: _thawed(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thawed(v) for v in value]
    return value


def _frozen_description(described) -> _FrozenDescription:
    """A fragment abundance source's ``describe()`` as a plan holds it: a
    dict that is plain data (it is written as JSON, so it is read back as
    JSON: a round trip) whose ``source``, where it names one, is a string
    (the fourth Claude review of §1.3, M-B and L-2: a list ``source`` gave
    a TypeError on read and in workers, after a compile that took it),
    frozen (:class:`_FrozenDescription`)."""
    if isinstance(described, _FrozenDescription):
        return described
    if isinstance(described, Mapping) and not isinstance(described, dict):
        described = dict(described)
    if not isinstance(described, dict):
        raise TypeError(f"a fragment abundance description is a dict (FragmentAbundance.describe()), not "
                        f"{type(described).__name__}")  # fmt: skip
    try:
        plain = json.loads(json.dumps(described, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ValueError(f"a fragment abundance description is plain JSON data, as a plan is written: {e}") from None
    if "source" in plain and not isinstance(plain["source"], str):
        raise ValueError(f"a fragment abundance description's source is a name, not {plain['source']!r}")
    return _frozen_value(plain)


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


def _cast_queries(queries: pa.Table) -> pa.Table:
    """The query table's columns in their schema's types, cast safely, as
    :func:`_cast_channels` casts the channels': a value that does not fit is
    refused, not narrowed; ``query`` numbered 0, 1, ... in row order (the
    channels name their query by it, and the rows are read by position);
    ``source_query`` present for every query. Until Codex's review of §1.3
    (M5) the query table was converted as it came: an ``assigned_scan`` of
    1.8 was scan 1, a ``source_query`` of 2³² was verified and written as 0
    (collapsing two queries' names across a worker boundary), and a
    ``query`` of 37 in a one-query table was taken as query 0."""
    out = queries
    for i, name in enumerate(out.column_names):
        if name not in SWEEP_QUERY_TABLE.names:
            continue
        want = SWEEP_QUERY_TABLE.field(name).type
        column = out.column(name)
        if column.type != want:
            try:
                column = column.cast(want, safe=True)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
                raise ValueError(f"the plan's query column {name!r} does not fit {want}: {e}") from None
            out = out.set_column(i, pa.field(name, want, out.schema.field(name).nullable), column)
    for name in ("query", "source_query"):
        if name in out.column_names and out.column(name).null_count:
            raise ValueError(f"the plan's query column {name!r} holds nulls: every query has one")
    if "query" in out.column_names:
        q = out.column("query").to_numpy().astype(np.int64)
        if not np.array_equal(q, np.arange(q.size)):
            raise ValueError("the plan's queries are not numbered 0, 1, ... in row order (its channels name their "
                             "query by that number)")  # fmt: skip
    if "source_query" in out.column_names and out.num_rows:
        if int(pc.min(out.column("source_query")).as_py()) < 0:
            raise ValueError("the plan's source_query holds a negative query number")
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
                      levels: tuple[int, ...], loss_ids: tuple[str, ...], *,
                      described: dict | None = None) -> None:  # fmt: skip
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
        # The losses a compile placed by their rules are laid out by those
        # rules now, the rest at every bond (decision 88): a plan compiled
        # under a custom loss's other triggers was read, written and swept as
        # verified with the channels those triggers licensed. Where the
        # source does not describe its model losses, every loss at every bond.
        rule = _rule_placed_losses(settings, described) if loss_ids else ()
        peps = [parsed[p] for p in used.tolist()]
        if rule:
            types = tuple(dict.fromkeys(types + tuple(settings.ion_types)))
            top_z = max(int(fcharge.max()), int(settings.max_fragment_charge))
            ladder = fragment_ladder_arrays_batch(peps, ion_types=types, max_fragment_charge=top_z,
                                                  neutral_losses=rule)  # fmt: skip
            elsewhere = tuple(x for x in loss_ids if x not in rule)
            if elsewhere:
                from constellation.massspec.peptide.channels import _with_model_losses

                ladder = _with_model_losses(peps, ladder, replace(settings, ion_types=types, max_fragment_charge=top_z),
                                            elsewhere)  # fmt: skip
        else:
            ladder = fragment_ladder_arrays_batch(peps, ion_types=types, max_fragment_charge=int(fcharge.max()),
                                                  neutral_losses=loss_ids, loss_rules=False)  # fmt: skip
        names = ("",) + ladder.loss_ids
        # By value set, not a Python loop over every row (0.7 s at 20,000
        # queries with two losses).
        at_name = pc.index_in(pc.fill_null(rows.column("loss_id"), ""), value_set=pa.array(names, pa.string()))
        if at_name.null_count:
            raise ValueError("the plan's fragment channels name a loss its metadata does not")
        loss = at_name.to_numpy(zero_copy_only=False).astype(np.int64)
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
            first = int(np.flatnonzero(found < 0)[0])
            if rule and names[int(loss[first])] in rule:
                raise ValueError(f"query {int(q[first])} has a {names[int(loss[first])]} channel its rules do not license "
                                 f"under this code's registry (the loss's triggers or ion types changed since it "
                                 f"was compiled): compile its queries again")  # fmt: skip
            bad = int(q[np.flatnonzero(found < 0)[0]])
            raise ValueError(f"query {bad}'s fragment channels name an ion its sequence does not have: compile its "
                             f"queries again")  # fmt: skip
        iso = rows.column("isotope").fill_null(0).to_numpy().astype(np.int64)
        # Each ion once in its query, in a plan of any revision (the legacy
        # check held old plans alone to it): two copies of a licensed loss
        # stood in for one missing, the loss count below matched, and the
        # plan verified (Codex's review of §1.3, M1).
        ikey = np.column_stack([q, ion_type, rows.column("position").fill_null(-1).to_numpy().astype(np.int64),
                                fcharge, loss, iso])  # fmt: skip
        ikey = ikey[np.lexsort(ikey.T[::-1])]
        if (ikey[1:] == ikey[:-1]).all(axis=1).any():
            dup = int(ikey[1:][(ikey[1:] == ikey[:-1]).all(axis=1)][0, 0])
            raise ValueError(f"query {dup}'s fragment channels name one ion (series, position, charge, loss, "
                             f"isotope) more than once: compile its queries again")  # fmt: skip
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
        # And the losses placed by their rules where those rules place them now
        # (decision 88): the ladder above takes every loss at every bond, so a
        # plan compiled under a custom loss's other triggers (registered so in
        # another process, or set again in this one) was read, written and
        # swept as verified with the channels the old triggers licensed, 26
        # where a compile now gives 21, or 21 where it gives 27.
        if rule and settings.top_fragments is None:
            _verify_loss_completeness(ladder, used, rule, q, peptide, mono, loss, stored, queries, settings)


def _rule_placed_losses(settings: ChannelSettings, described: dict | None) -> tuple[str, ...] | None:
    """The losses a compile under ``settings`` places by their rules (a
    loss's triggers and ion types) for a plan of fragment abundance
    ``described``: those the settings name, less a library's model losses,
    which it places at every bond. None where the source is not one of
    :data:`_SHARE_SOURCES`: another source's model losses are not listed in
    its description, so which losses its plan placed by rule is unknown."""
    if not settings.neutral_losses:
        return ()
    made = _made_losses(settings, described if isinstance(described, dict) else {})
    if made is None:
        return None
    model = set()
    if isinstance(described, dict) and described.get("source") == "library":
        model = {str(x) for x in ((described.get("coverage") or {}).get("losses") or ())}
    return tuple(x for x in settings.neutral_losses if x not in model)


def _verify_loss_completeness(ladder, used: np.ndarray, rule: tuple[str, ...], q: np.ndarray,
                              peptide: np.ndarray, mono: np.ndarray, loss: np.ndarray, stored_mz: np.ndarray,
                              queries: pa.Table, settings: ChannelSettings) -> None:  # fmt: skip
    """Refuse a plan without an ion a loss's rule licenses now that the
    compile would have kept (decision 88), where every licensed ion is kept
    (no ``top_fragments``). ``ladder`` is the plan's peptides' (``used``)
    ladder with ``rule``'s losses placed by their rules. Kept means: within
    the query's fragment charge ceiling, not near the precursor
    (``precursor_exclusion_th``), and inside the m/z the query's fragment
    channels span (the acquired range is one interval a query, holds every
    channel made, and is not recorded; every channel is at or above
    ``min_fragment_mz``, so the span covers that too). Every channel of a
    rule loss was found licensed in ``ladder`` and passes those tests, so a
    query lacks one exactly when it has fewer such channels (M0 rows) than
    licensed ions that pass them: a count a query, not a join."""
    n = queries.num_rows
    ruled = np.flatnonzero(np.isin(np.asarray(ladder.loss_ids, dtype=object), np.asarray(rule, dtype=object))) + 1
    sizes = np.diff(ladder.offsets)
    with_pep = np.flatnonzero(np.isin(peptide, used))
    which = np.searchsorted(used, peptide[with_pep])
    take = ragged_arange(ladder.offsets[which], sizes[which])
    fq = np.repeat(with_pep, sizes[which])
    keep = np.isin(ladder.loss[take], ruled)
    take, fq = take[keep], fq[keep]
    charge = queries.column("precursor_charge").fill_null(-1).to_numpy().astype(np.int64)
    mz = ladder.mz[take]
    ok = ladder.charge[take] <= settings.fragment_charge_ceiling(charge)[fq]
    if settings.precursor_exclusion_th is not None:
        pmz = queries.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
        ok &= ~(np.abs(mz - pmz[fq]) <= float(settings.precursor_exclusion_th))
    # The span widened past float rounding, so a kept ion at its edge is in.
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    np.minimum.at(lo, q[mono], stored_mz[mono])
    np.maximum.at(hi, q[mono], stored_mz[mono])
    ok &= (mz >= lo[fq] * (1 - 1e-9)) & (mz <= hi[fq] * (1 + 1e-9))
    have = mono & np.isin(loss, ruled)
    short = np.flatnonzero(np.bincount(fq[ok], minlength=n) > np.bincount(q[have], minlength=n))
    if short.size:
        bad = int(short[0])
        lacks = rule[0] if len(rule) == 1 else ", ".join(rule)
        raise ValueError(f"query {bad} lacks a channel of {lacks} that its rules license under this code's "
                         f"registry (the loss's triggers or ion types changed since it was compiled): compile its "
                         f"queries again")  # fmt: skip


def _held(stored: np.ndarray, now: np.ndarray, query: np.ndarray, what: str) -> None:
    """Refuse a stored m/z that is not the one computed now (within float
    rounding, :data:`_MZ_RTOL`)."""
    bad = ~np.isclose(stored, now, rtol=_MZ_RTOL, atol=0.0, equal_nan=True)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        # Plain numbers (the third Claude review of §1.3, L-12: numpy 2 wrote
        # ``np.float64(98.56)``).
        raise ValueError(f"query {int(query[i])}'s {what} is {float(stored[i])!r} in the plan and "
                         f"{float(now[i])!r} under this code's chemistry: compile its queries again")  # fmt: skip


#: Channel rows :func:`_check_channel_values` holds at once.
_CHECK_ROWS = 1 << 20


#: The fragment abundance sources whose values are shares of an ion group's
#: whole, so in [0, 1] (NaN where not modelled); another source's are any
#: non-negative scale (``FragmentAbundance``).
_SHARE_SOURCES = frozenset({"unmodelled", "uniform", "library"})


def _gives_shares(described: dict) -> bool:
    """Whether a fragment abundance source (its ``describe()``) gives
    shares: only where it names one of :data:`_SHARE_SOURCES`. The protocol
    asks a source to describe itself, not to name a ``source``, so one that
    does not gives any non-negative scale (the third Claude review of §1.3,
    M-2: such a source was read as unmodelled and its own plan refused on
    read, and by every worker)."""
    source = described.get("source") if isinstance(described, dict) else None
    return isinstance(source, str) and source in _SHARE_SOURCES


def _own_where(plan: QueryPlan) -> None:
    """Where the plan's queries are looked for, as arrays of its own: each
    of :data:`_WHERE` copied from what it was given (a list or an array),
    of real numbers (no bool, complex, text or object), one value a query
    of its targets; a NaN ordinary bound bounds nothing, as
    ``compile_queries`` reads a target's (``_rt_bounds``: a plan built or
    read with one gave its query no scan scan-major and made a
    precursor-major unit's span NaN, which took every other query's MS1
    with it, Codex's third review of §1.5). Sealed by :func:`_freeze`, so
    a caller's array changed after the plan is made changes nothing (the
    fifth Claude review of §1.3, M-1: three plans made in a loop over one
    buffer by ``with_bounds`` all held its last window, verified, and a scan
    of 2⁴⁰ set after the check was written and read back as 0; L-2: one
    value for a plan of two queries was taken, and a list stayed a list)."""
    n = plan.targets.num_rows
    for name in _WHERE:
        value = getattr(plan, name)
        if value is None and name in ("ms1_rt_lo", "ms1_rt_hi"):
            continue
        given = np.asarray(value)
        if given.dtype.kind not in "iuf":
            raise ValueError(f"a plan's {name} holds real numbers, one a query, not {given.dtype} values")
        if given.shape != (n,):
            raise ValueError(f"a plan's {name} holds one value a query of its {n} targets, not {given.shape}")
        if name == "assigned_scan":
            # Whole numbers are checked by ``_check_where`` before the cast.
            object.__setattr__(plan, name, np.array(given, copy=True))
            continue
        values = np.array(given, np.float64, copy=True)
        if name in ("rt_lo", "rt_hi"):
            values[np.isnan(values)] = -np.inf if name == "rt_lo" else np.inf
        object.__setattr__(plan, name, values)


def _check_where(plan: QueryPlan) -> None:
    """Refuse where a plan's queries are looked for, where it cannot be (the
    fourth Claude review of §1.3, L-7 and L-E: ``_with_where`` took bounds
    of the wrong length, a scan of 1.5 and an interval from +inf to -inf,
    and a scan of 2⁴⁰ was written as int32 and read back as 0): one value a
    query, no lower bound above its upper one, and a scan a whole number
    from -1 (none) to 2³¹ − 1."""
    n = np.asarray(plan.rt_lo).shape
    if len(n) != 1:
        raise ValueError("a plan's rt_lo holds one time a query")
    for name in ("rt_hi", "assigned_scan"):
        if np.asarray(getattr(plan, name)).shape != n:
            raise ValueError(f"a plan's {name} holds one value a query ({n[0]}), not {np.asarray(getattr(plan, name)).shape}")
    if (plan.rt_lo > plan.rt_hi).any():
        q = int(np.flatnonzero(plan.rt_lo > plan.rt_hi)[0])
        raise ValueError(f"query {q}'s rt_lo ({plan.rt_lo[q]}) is above its rt_hi ({plan.rt_hi[q]})")
    if plan.ms1_rt_lo is not None and plan.ms1_rt_hi is not None:
        lo, hi = np.asarray(plan.ms1_rt_lo, np.float64), np.asarray(plan.ms1_rt_hi, np.float64)
        if lo.shape == n and hi.shape == n and (lo > hi).any():
            q = int(np.flatnonzero(lo > hi)[0])
            raise ValueError(f"query {q}'s ms1_rt_lo ({lo[q]}) is above its ms1_rt_hi ({hi[q]})")
    scan = np.asarray(plan.assigned_scan)
    if scan.dtype.kind not in "iu":
        as_float = scan.astype(np.float64)
        if scan.dtype.kind not in "f" or not (np.isfinite(as_float) & (as_float == np.round(as_float))).all():
            raise ValueError("a plan's assigned_scan holds whole scan numbers (-1: none)")
    if scan.size and (int(scan.min()) < -1 or int(scan.max()) > np.iinfo(np.int32).max):
        raise ValueError(f"a plan's assigned_scan holds scan numbers from -1 (none) to {np.iinfo(np.int32).max}, "
                         f"as a plan is written")  # fmt: skip
    if scan.dtype != np.int64:
        object.__setattr__(plan, "assigned_scan", scan.astype(np.int64))


def _made_losses(settings: ChannelSettings, described: dict) -> frozenset[str] | None:
    """The neutral losses a compile under ``settings`` gives a plan's
    fragments with its abundance source (``described``): those the settings
    name, and a library's model losses (its ``coverage``, which a library
    source adds at every bond, ``peptide.channels._with_model_losses``).
    None where the source is not one of :data:`_SHARE_SOURCES`: another
    source may name model losses its description does not list."""
    source = described.get("source") if isinstance(described, dict) else None
    if not isinstance(source, str) or source not in _SHARE_SOURCES:
        return None
    made = set(settings.neutral_losses or ())
    if source == "library":
        made |= {str(x) for x in ((described.get("coverage") or {}).get("losses") or ())}
    return frozenset(made)


def _check_channel_values(channels: pa.Table, kinds: np.ndarray, queries: pa.Table, settings: ChannelSettings,
                          *, rows: int = _CHECK_ROWS, fragment_shares: bool = True,
                          losses: frozenset[str] | None = None) -> None:  # fmt: skip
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
    qmz = queries.column("precursor_mz").fill_null(np.nan).to_numpy().astype(np.float64)
    if losses is not None and channels.num_rows:
        # A fragment channel's loss is one its settings (or its library's
        # model) make (the fifth Claude review of §1.3, L-4: a plan with H2O
        # and NH3 channels under settings naming no loss was verified,
        # written and read, 78 of its 126 channels losses the settings do
        # not make; ion series were held to them, losses were not).
        named = pc.unique(pc.drop_null(channels.column("loss_id"))).to_pylist()
        extra = sorted(set(named) - set(losses))
        if extra:
            raise ValueError(f"a plan's fragment channels carry the neutral loss {extra[0]!r}, which its settings "
                             f"(neutral_losses={sorted(losses) or None}) do not make")  # fmt: skip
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
                             fragment_shares, qmz)  # fmt: skip
        start = stop


def _check_channel_slice(channels: pa.Table, kinds: np.ndarray, qcharge: np.ndarray, settings: ChannelSettings,
                         offset: int, fragment_shares: bool = True, qmz: np.ndarray | None = None) -> None:  # fmt: skip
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
        _check_selection(channels, frag, fq, qmz, settings)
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


def _check_selection(channels: pa.Table, frag: np.ndarray, fq: np.ndarray, qmz: np.ndarray | None,
                     settings: ChannelSettings) -> None:  # fmt: skip
    """Refuse fragment channels the plan's settings would not make (the
    fourth Claude review of §1.3, L-4: settings edited without their
    channels were read and verified): an ion series the settings do not
    name; a monoisotopic channel below ``min_fragment_mz`` or within
    ``precursor_exclusion_th`` of its precursor; more monoisotopic channels
    a query than ``top_fragments``. Which channels a compile adds (a loss
    or series the settings now name that the plan lacks), and which ions
    an abundance source ranks first, only a compile with that source can
    say: what ``verified`` covers is each channel's values and these
    bounds, not that the selection is whole (``ladder-evidence.md``,
    decision 33)."""
    rows = np.flatnonzero(frag)
    if rows.size == 0:
        return
    ion_type = channels.column("ion_type").fill_null(-1).to_numpy().astype(np.int64)[rows]
    allowed = np.array([int(t) for t in settings.ion_types], np.int64)
    if not np.isin(ion_type, allowed).all():
        bad = int(ion_type[~np.isin(ion_type, allowed)][0])
        raise ValueError(f"a plan's fragment channels are of ion series {bad}, which its settings "
                         f"({[int(t) for t in settings.ion_types]}) do not make")  # fmt: skip
    iso = channels.column("isotope").fill_null(0).to_numpy().astype(np.int64)[rows]
    mono = iso == 0
    mz = channels.column("mz_theoretical").fill_null(np.nan).to_numpy().astype(np.float64)[rows]
    if settings.min_fragment_mz is not None and (mono & (mz < float(settings.min_fragment_mz))).any():
        raise ValueError(f"a plan's fragment channels lie below its settings' min_fragment_mz "
                         f"({settings.min_fragment_mz})")  # fmt: skip
    q = fq[rows]
    if settings.precursor_exclusion_th is not None and qmz is not None:
        near = mono & (np.abs(mz - qmz[q]) <= float(settings.precursor_exclusion_th))
        if near.any():
            raise ValueError(f"a plan's fragment channels lie within its settings' precursor_exclusion_th "
                             f"({settings.precursor_exclusion_th} Th) of their precursor")  # fmt: skip
    if settings.top_fragments is not None and mono.any():
        counts = np.bincount(q[mono])
        if int(counts.max()) > int(settings.top_fragments):
            raise ValueError(f"query {int(np.argmax(counts))} has {int(counts.max())} fragment ions, and its "
                             f"settings keep at most top_fragments={settings.top_fragments}")  # fmt: skip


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
    if p.global_isotopes:
        _check_global_labels(modseq, p.global_isotopes)
    return p


def _check_global_labels(modseq: str, labels) -> None:
    """Refuse the global isotope labels no label path models, by the core's
    one rule (``core.sequence.proforma.check_global_isotopes``): a label not
    heavier than its element's monoisotopic isotope (``<74Se>``, and since
    the eighth Claude review of §1.3, S-1, a depleted ``<12C>`` too, interim
    until the per-site multinomial models it) and two labels of one element
    (S-2 / G4), with the sequence named."""
    try:
        check_global_isotopes(labels)
    except ValueError as e:
        raise ValueError(f"{modseq!r}: {e}") from None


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



def _check_compiled_mz(isotopes, fragments, target_ids) -> None:
    """Refuse a compiled channel whose m/z is not finite and positive,
    naming its target and ion, before the plan is marked verified: a
    signed formula (``G[Formula:C-5]K``) put a b1 fragment at m/z −1.97,
    which compiled, verified and swept with one worker and was refused by
    the workers of two, so one bad target broke a parallel job (Codex's
    review of §1.3, H3). The predicate is the one a plan's read holds."""
    for kind in (isotopes, fragments):
        if kind is None or not kind.n:
            continue
        mz = np.asarray(kind.mz, np.float64)
        bad = np.flatnonzero(~(np.isfinite(mz) & (mz > 0)))
        if not bad.size:
            continue
        c = int(bad[0])
        q = int(np.searchsorted(kind.offsets, c, side="right") - 1)
        iso = int(kind.isotope[c]) if np.asarray(kind.isotope).size == kind.n else 0
        if kind is fragments:
            from constellation.massspec.peptide.ions import IonType

            loss = int(kind.loss[c])
            ion = (f"fragment ({IonType(int(kind.ion_type[c])).name} ion, position {int(kind.position[c])}, charge "
                   f"{int(kind.fragment_charge[c])}, {'no loss' if loss == 0 else 'loss ' + kind.loss_ids[loss - 1]}, "
                   f"isotope {iso})")  # fmt: skip
        else:
            ion = f"precursor isotope {iso} at charge {int(kind.precursor_charge[c])}"
        raise ValueError(f"target {target_ids[q]}: its {ion} is at m/z {float(mz[c])!r}, and a channel's m/z is "
                         f"finite and positive; {int(bad.size)} channel(s) of this compile are not (a modification "
                         f"removing more atoms than its fragment holds?)")  # fmt: skip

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
    # Targets made from a stale search space are refused (decision 124).
    from constellation.massspec.library.search_space import check_table_provenance

    check_table_provenance(targets, "targets")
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
                current.update(_thawed(whole))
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

    described = _thawed(plans[0].fragment_abundance)
    if "report" in described:
        report: dict[str, Any] = {}
        for p in plans:
            _merge_report(report, _thawed(p.fragment_abundance.get("report") or {}))
        described["report"] = report
    first = plans[0]
    return _made(
        verified=all(p.verified for p in plans),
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
    described = _frozen_description(fragment_abundance.describe())
    _check_compiled_mz(isotopes, fragments, target_ids)
    if fragments is not None:
        # Any source's values are finite and not negative (NaN where not
        # modelled), as a plan's read holds them: refused here, not run in
        # memory and refused by its workers (the fifth Claude review of
        # §1.3, L-3: a source giving inf, or 1e308, which a channel stores
        # as inf, swept with one worker and failed with two).
        ab = np.asarray(fragments.abundance, np.float64)
        if np.isinf(ab).any() or (ab < 0).any():
            bad = float(ab[np.isinf(ab) | (ab < 0)][0])
            raise ValueError(f"the fragment abundance source ({described.get('source', 'unnamed')!r}) gives {bad}: "
                             f"abundances are finite and not negative (NaN where not modelled), and stored in "
                             f"float32")  # fmt: skip
    if fragments is not None and _gives_shares(described):
        # A source that names a share source gives shares, as a plan's read
        # holds them, so a compiled plan is refused here rather than run in
        # memory and refused by its workers (the fourth Claude review of
        # §1.3, M-B and L-1: ``{"source": "library"}`` giving intensities
        # gave 20 rows with one worker and failed with two).
        ab = np.asarray(fragments.abundance, np.float64)
        if (ab > 1.0 + 1e-6).any():
            raise ValueError(f"the fragment abundance source says it gives shares ({described['source']!r}) and "
                             f"gives {float(np.nanmax(ab))}: shares of an ion group are in [0, 1] (NaN where not "
                             f"modelled); describe the source by another name if it gives another scale")  # fmt: skip
    return _made(
        verified=True,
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
        fragment_abundance=described,
        isolation=isolation,
        envelope=envelope,
    )
