"""UNIMOD modifications and the per-tool subset abstraction.

`Modification` is a named composition delta — a chemical entity. `ModVocab`
is a registry of them, with first-class subsetting so downstream tools
(spectral predictors, search engines, pipelines) can declare which mods
they accept *for their context*. The chemistry layer ships the
universe (`UNIMOD`); each tool ships its own enabled subset.

This is a deliberate departure from cartographer/Chronologer, where
`user_modifications.txt` served as both vocabulary loader AND implicit
enablement list. The two concerns are separated here:

    define a chemical entity   →  Modification + register_custom()
    declare what's enabled     →  ModVocab.subset()

The legacy tab-separated text format from cartographer is NOT carried
forward. If batch-loading custom mods from disk ever becomes a real
need, design a structured JSON/YAML schema then.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from importlib import resources
from pathlib import Path

from constellation.core.chem.composition import Composition

# ──────────────────────────────────────────────────────────────────────
# Modification dataclass
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Specificity:
    """A (position, site) pair from UNIMOD's <umod:specificity> block.

    `position` is one of: "Anywhere", "Any N-term", "Any C-term",
    "Protein N-term", "Protein C-term".

    `site` is a single residue letter ("K", "S", ...) or one of the
    keywords "N-term" / "C-term" — the latter pair when the modification
    targets the terminus itself rather than a residue side chain.

    Together these distinguish chemically identical mass deltas at
    different molecular positions. The K[Acetyl]VERPD vs [Acetyl]-KVERPD
    case is exactly this distinction — both are 42.010565 Da, but one
    is a side-chain modification at K (specificity site="K",
    position="Anywhere") and the other is an N-terminal α-amine
    modification (site="N-term", position="Any N-term"). The reader
    boundary disambiguates by looking up which specificities the
    modification carries.
    """

    position: str
    site: str
    #: UNIMOD's ``hidden="1"``: a Mascot display flag, not a judgement on
    #: the chemistry (SILAC K/R and GlyGly-K are hidden).
    hidden: bool = False
    #: UNIMOD's classification of this placement ("Post-translational",
    #: "Artefact", "Chemical derivative", "Isotopic label", ...).
    classification: str = ""
    #: The neutral losses UNIMOD lists for this placement.
    neutral_losses: tuple["NeutralLoss", ...] = ()

    @property
    def is_protein_terminal(self) -> bool:
        """True for "Protein N-term" / "Protein C-term": the placement needs
        the protein's own terminus, not any peptide's."""
        return self.position in _PROTEIN_TERM_POSITIONS


@dataclass(frozen=True, slots=True)
class NeutralLoss:
    """One <umod:NeutralLoss> of a specificity. ``mono_mass == 0`` is
    UNIMOD's "no loss" entry, kept as UNIMOD lists it. ``flag`` is UNIMOD's
    attribute of that name (a loss to be expected alongside the intact
    fragment)."""

    mono_mass: float
    avge_mass: float = 0.0
    flag: bool = False
    composition: Composition | None = None


_N_TERM_POSITIONS = frozenset({"Any N-term", "Protein N-term"})
_C_TERM_POSITIONS = frozenset({"Any C-term", "Protein C-term"})


def _is_n_term(spec: Specificity) -> bool:
    """An N-terminal placement: at an N-terminal position, or the N-terminus
    as its site at "Anywhere" (as :meth:`Modification.licenses` reads it)."""
    return spec.position in _N_TERM_POSITIONS or (spec.position == "Anywhere" and spec.site == "N-term")


def _is_c_term(spec: Specificity) -> bool:
    """A C-terminal placement (see :func:`_is_n_term`)."""
    return spec.position in _C_TERM_POSITIONS or (spec.position == "Anywhere" and spec.site == "C-term")
_PROTEIN_TERM_POSITIONS = frozenset({"Protein N-term", "Protein C-term"})

#: The site sentinels a placement can name besides a residue letter.
TERMINI = ("N-term", "C-term")


def _isotope_label(label: str) -> tuple[int, str]:
    """An isotope as ``(mass number, symbol)`` from ``"13C"``, or ``D`` /
    ``T`` for ²H / ³H (as ``core.sequence.proforma.parse_isotope_label``
    reads them, which ``chem`` may not import)."""
    if label in ("D", "T"):
        return (2 if label == "D" else 3, "H")
    digits = len(label) - len(label.lstrip("0123456789"))
    symbol = label[digits:]
    if not digits or not symbol.isalpha():
        raise ValueError(f"unrecognized isotope label: {label!r}")
    return int(label[:digits]), symbol


#: The most atoms of one heavy isotope a modification may name, either way:
#: what a count is stored in (int32).
MAX_HEAVY_ATOM_COUNT = 2**31 - 1


def _checked_heavy_atoms(mod: "Modification") -> dict[str, int]:
    """``mod.heavy_atoms`` as ``{"13C": 6, ...}``, or refused: each key a
    heavy isotope that exists (another than its element's monoisotopic one,
    whose count says nothing), each count a whole number other than 0 (a
    negative count is a heavy atom the modification removes, as UNIMOD:1419
    removes a ¹⁵N, and its composition removes at least as many atoms of
    its element), and the excess they carry over their elements'
    monoisotopic masses carried by the modification's mass: its
    ``mass_override`` (or its composition's mass) the composition's plus
    that excess, within :data:`HEAVY_ATOM_MASS_TOLERANCE` Da, as every
    packaged UNIMOD label's is (within 2·10⁻⁶ Da). A ³⁴S label with no mass
    had its peptide at ³²S's m/z while its isotopes were modelled as ³⁴S's
    (the fourth Claude review of §1.3, S-E)."""
    from constellation.core.chem.elements import ELEMENTS, whole_number

    if not isinstance(mod.heavy_atoms, Mapping):
        raise ValueError(f"{mod.id}: heavy_atoms maps an isotope ('13C') to a count, not {mod.heavy_atoms!r}")
    out: dict[str, int] = {}
    removed: dict[str, int] = {}
    excess = 0.0
    for label, count in mod.heavy_atoms.items():
        try:
            mass_number, symbol = _isotope_label(str(label))
            element = ELEMENTS[symbol]
            isotope_mass = element.isotope_mass(mass_number)
        except (ValueError, KeyError):
            raise ValueError(f"{mod.id}: heavy_atoms names {label!r}, which is not an isotope") from None
        if not element.is_heavy_isotope(mass_number):
            # Heavier than its element's monoisotopic isotope
            # (``Element.is_heavy_isotope``, the one definition; the sixth
            # Claude review of §1.3, L-3: ⁷⁴Se and ⁵⁴Fe were taken, lighter
            # than their monoisotopic ⁸⁰Se and ⁵⁶Fe).
            raise ValueError(f"{mod.id}: heavy_atoms names {label!r}, which is not heavier than {symbol}'s "
                             f"monoisotopic isotope, so not a heavy atom")  # fmt: skip
        if whole_number(count) is None:
            # ``core.chem.elements.whole_number``: a torch scalar's dtype has
            # no ``kind``, which took ``torch.tensor(5.9)`` as 5 (the eighth
            # Claude review of §1.3, G6).
            raise ValueError(f"{mod.id}: heavy_atoms counts {label!r} as {count!r}, not a whole number")
        if int(count) == 0:
            raise ValueError(f"{mod.id}: heavy_atoms counts {label!r} as 0; leave it out")
        if abs(int(count)) > MAX_HEAVY_ATOM_COUNT:
            # Stored as int32 (``core.sequence.protein.heavy_atom_compositions``),
            # where 2³² + 6 ¹³C was counted as 6 and 2³¹ as −2³¹ (the seventh
            # Claude review of §1.3, F5).
            raise ValueError(f"{mod.id}: heavy_atoms counts {label!r} as {int(count)}, more than "
                             f"{MAX_HEAVY_ATOM_COUNT} atoms")  # fmt: skip
        if int(count) < 0:
            removed[symbol] = removed.get(symbol, 0) - int(count)
            if mod.delta_composition.atoms.get(symbol, 0) > -removed[symbol]:
                # A heavy atom is removed only with an atom of its element:
                # the composition must lose at least as many, counted over
                # every isotope of the element together (the fifth Claude
                # review of §1.3, L-6: −6 ¹³C on an empty composition put a
                # peptide 8 Da light with no label path to say so; Codex's
                # review of §1.3, L2: −1 ¹⁷O and −1 ¹⁸O were each checked
                # against one O removed, and taken).
                raise ValueError(f"{mod.id}: heavy_atoms remove {removed[symbol]} heavy {symbol} (up to {label!r}), "
                                 f"but its composition removes {max(0, -mod.delta_composition.atoms.get(symbol, 0))} "
                                 f"{symbol}")  # fmt: skip
        key = f"{int(mass_number)}{symbol}"
        if key in out:
            raise ValueError(f"{mod.id}: heavy_atoms names {key} twice ({label!r} is another spelling of it)")
        out[key] = int(count)
        excess += int(count) * (isotope_mass - element.monoisotopic_mass)
    implied = mod.delta_composition.mass + excess
    given = mod.delta_composition.mass if mod.mass_override is None else float(mod.mass_override)
    if abs(given - implied) > HEAVY_ATOM_MASS_TOLERANCE:
        raise ValueError(
            f"{mod.id}: heavy_atoms {out} put its mass at {implied:.6f} Da (its composition's "
            f"{mod.delta_composition.mass:.6f} plus their excess {excess:.6f}), and it is given as {given:.6f}: "
            f"give mass_override={implied:.6f}, or heavy atoms its mass carries"
        )
    return out


class HeavyAtoms(Mapping):
    """A modification's heavy atoms (:attr:`Modification.heavy_atoms`):
    a mapping of isotope to count that cannot be changed in place; make
    another ``Modification`` instead. Pickled and copied as itself.

    Not a ``dict``: a dict subclass is still written by ``dict.__init__``,
    ``dict.__setitem__`` and the like, which no override reaches (the
    seventh Claude review of §1.3, F2 / N-2: ``k8.heavy_atoms.__init__(
    {"13C": 2, "15N": 2})`` changed the packaged SILAC lysine, its plans
    still verified). Its items are a read-only view, set once."""

    __slots__ = ("_items", "_sealed")

    def __new__(cls, items=()):
        self = object.__new__(cls)
        object.__setattr__(self, "_items", MappingProxyType(dict(items)))
        object.__setattr__(self, "_sealed", False)
        return self

    def __init__(self, items=()):
        if self._sealed:
            raise TypeError("a modification's heavy_atoms are read-only: make another Modification")
        object.__setattr__(self, "_sealed", True)

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return repr(dict(self._items))

    def _read_only(self, *args, **kwargs):
        raise TypeError("a modification's heavy_atoms are read-only: make another Modification")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _read_only
    __setattr__ = __delattr__ = _read_only

    def __reduce__(self):
        return (HeavyAtoms, (dict(self._items),))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


#: How many modifications this process has registered, in any vocabulary:
#: what a cache of what names resolve to compares to know it is current
#: (``massspec.sweep.queries``; the fifth Claude review of §1.3, L-7).
REGISTRATIONS = 0


@dataclass(frozen=True, slots=True)
class Modification:
    """A named composition delta — e.g. UNIMOD:35 (Oxidation).

    `delta_composition` is the *light-atom skeleton*. For heavy-isotope
    mods (UNIMOD:737 TMT6plex/10plex, UNIMOD:259 SILAC ¹³C₆¹⁵N₂ lysine,
    UNIMOD:188 SILAC ¹³C₆), the skeleton's mass
    differs from the canonical mono mass by the heavy-isotope offset;
    `mass_override` then holds the canonical mass and
    `is_canonical_decomposition` returns False.

    `specificities` is the set of (position, site) pairs UNIMOD declares
    valid for this mod. Used by terminal-mod-aware readers (EncyclopeDIA,
    mzSpecLib) to decide whether `[+42]X` should serialize as `[Mod]-X`
    (N-terminal) or `X[Mod]` (residue side-chain). Empty tuple for
    custom mods that don't declare specificities.
    """

    id: str  # canonical "UNIMOD:35"
    name: str  # UNIMOD's full name (e.g. "Oxidation or Hydroxylation")
    delta_composition: Composition
    aliases: tuple[str, ...] = ()
    mass_override: float | None = None
    specificities: tuple[Specificity, ...] = ()
    description: str = ""
    #: The placements UNIMOD lists as hidden. Kept apart from
    #: ``specificities`` so that what the readers disambiguate with is
    #: unchanged; :attr:`all_specificities` has both.
    hidden_specificities: tuple[Specificity, ...] = ()
    #: The heavy isotopes the modification's formula names, by isotope
    #: (``{"13C": 6, "15N": 2}`` for SILAC ¹³C₆¹⁵N₂ lysine; TMT's ``13C(4)
    #: 15N``), each also counted under its light element in
    #: ``delta_composition``. They are fixed isotopes, not natural ones, so
    #: an isotope envelope leaves them out of the atoms it distributes
    #: (``massspec.peptide.envelope``). A negative count is a heavy atom the
    #: modification removes (UNIMOD:1419). Empty for a modification with
    #: none (added 2026-11-11; review of 2026-11-10, C8).
    heavy_atoms: Mapping[str, int] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        # One check of a modification's heavy atoms for every way one is
        # made (``ModVocab.add``, ``register_custom``, a vocabulary read
        # from JSON): the fifth Claude review of §1.3, L-6, where ``add``
        # took a ³⁴S label at ³²S's mass and ``register_custom`` took a NaN
        # mass, a count of 6.7 (used as 6), "6", and ¹²C.
        if self.mass_override is not None:
            if isinstance(self.mass_override, (bool, str, bytes)) or not math.isfinite(float(self.mass_override)):
                raise ValueError(f"{self.id}: its mass_override is a finite mass in Da, not {self.mass_override!r}")
            # Kept as a Python float, never the caller's object: a NumPy
            # 0-d array kept as given changed the registration, and the
            # stamp a plan was verified under, when the caller changed it
            # (Codex's review of §1.3, H2).
            object.__setattr__(self, "mass_override", float(self.mass_override))
        # Read-only, as the rest of the modification is (the sixth Claude
        # review of §1.3, M-1: ``mod.heavy_atoms["13C"] = 2`` changed a
        # registered label in place, unseen by the chemistry a plan was
        # verified under, and past the mass check above).
        object.__setattr__(self, "heavy_atoms",
                           HeavyAtoms(_checked_heavy_atoms(self) if self.heavy_atoms else ()))  # fmt: skip

    def __setstate__(self, state) -> None:
        # Unpickled through the checks the constructor makes, not around
        # them (the seventh Claude review of §1.3, F3: the dataclass's own
        # ``__setstate__`` set the fields alone, so a pickle holding a plain
        # dict came back mutable and unchecked).
        for f, value in zip(dataclasses.fields(self), state):
            object.__setattr__(self, f.name, value)
        self.__post_init__()

    @property
    def all_specificities(self) -> tuple[Specificity, ...]:
        """Every placement UNIMOD lists, shown and hidden."""
        return self.specificities + self.hidden_specificities

    def licenses(
        self,
        site: str,
        *,
        terminal_residue: str | None = None,
        protein_terminus: bool = False,
        include_hidden: bool = True,
    ) -> bool:
        """Whether UNIMOD lists a placement of this modification at ``site``.

        ``site`` is a residue letter (a side chain) or ``"N-term"`` /
        ``"C-term"`` (the terminus itself). For a terminus,
        ``terminal_residue`` is the residue there, which a terminal
        specificity may name ("Any N-term" on Q for pyro-Glu), and
        ``protein_terminus`` says whether it is the protein's own terminus:
        a "Protein N-term" / "Protein C-term" placement is licensed only
        there, an "Any" one anywhere. A side-chain site is licensed by an
        "Anywhere" placement on that residue; a terminal placement that
        names a residue is a terminal modification, asked about with
        ``site="N-term"`` / ``"C-term"`` and ``terminal_residue``.
        """
        specs = self.all_specificities if include_hidden else self.specificities
        if site in TERMINI:
            positions = _N_TERM_POSITIONS if site == "N-term" else _C_TERM_POSITIONS
            for spec in specs:
                # A terminus UNIMOD writes as its site at "Anywhere" (five
                # entries: UNIMOD:298, 811, 1251, 1252, 2140) is any such
                # terminus: until the third Claude review of
                # ladder-evidence §2 it licensed nothing (boundaries F2).
                if spec.position not in positions and not (spec.position == "Anywhere" and spec.site == site):
                    continue
                if spec.is_protein_terminal and not protein_terminus:
                    continue
                if spec.site == site or (terminal_residue is not None and spec.site == terminal_residue):
                    return True
            return False
        for spec in specs:
            if spec.site != site:
                continue
            if spec.position == "Anywhere":
                return True
        return False

    @property
    def delta_mass(self) -> float:
        """Canonical monoisotopic delta mass.

        Returns `mass_override` if set, else `delta_composition.mass`.
        """
        if self.mass_override is not None:
            return self.mass_override
        return self.delta_composition.mass

    @property
    def is_canonical_decomposition(self) -> bool:
        """True iff the delta's mass equals the light-skeleton's mass —
        i.e. the modification carries no heavy isotopes."""
        return self.mass_override is None

    @property
    def is_isotopic_substitution(self) -> bool:
        """True iff the modification adds and removes no atoms and only
        makes some of the residue's own atoms heavier (SILAC lysine and
        arginine, UNIMOD's ``Label:`` entries): a ``mass_override`` over an
        empty skeleton. Such a label leaves the residue's reactive groups
        free, so it can sit on a residue beside a chemical modification
        (heavy lysine, acetylated)."""
        return self.mass_override is not None and not self.delta_composition.atoms

    @property
    def has_n_term_specificity(self) -> bool:
        """True iff this mod has at least one N-terminal specificity
        (Any N-term or Protein N-term, or the N-terminus as its site at
        "Anywhere", as :meth:`licenses` reads it: UNIMOD:1251, 1252, 2140;
        until the fourth Claude review of ladder-evidence §2 those were not
        terminal here, science F10)."""
        return any(_is_n_term(s) for s in self.specificities)

    @property
    def has_c_term_specificity(self) -> bool:
        """True iff this mod has at least one C-terminal specificity (the
        C-terminus at "Anywhere" too: UNIMOD:298, 811)."""
        return any(_is_c_term(s) for s in self.specificities)

    @property
    def has_only_terminal_specificity(self) -> bool:
        """True iff every declared specificity is terminal (N-term or
        C-term) — i.e. the mod cannot legitimately attach to a side chain.
        Returns False when `specificities` is empty (no claim either way)."""
        if not self.specificities:
            return False
        return all(_is_n_term(s) or _is_c_term(s) for s in self.specificities)

    def has_residue_specificity(self, residue: str) -> bool:
        """True iff this mod can attach to side-chain `residue` ("Anywhere"
        position with matching site)."""
        return any(
            s.position == "Anywhere" and s.site == residue
            for s in self.specificities
        )

    def has_terminal_specificity_for(self, terminus: str, residue: str) -> bool:
        """True iff this mod may sit on `terminus` when the terminal
        residue is `residue`.

        The site of a terminal specificity is load-bearing, so this is
        strictly narrower than :attr:`has_n_term_specificity`. UNIMOD:28
        (Gln->pyro-Glu) is "Any N-term" with site "Q" — licensed only
        when the peptide actually starts with Q. Asking merely whether
        the mod has *any* N-terminal specificity would license pyro-Glu
        on P.

        Site "N-term" / "C-term" means the mod targets the terminus
        itself (an alpha-amine acetyl, say), so it is residue-agnostic.

        `terminus` is "N-term" or "C-term".
        """
        if terminus == "N-term":
            positions, own_site = _N_TERM_POSITIONS, "N-term"
        elif terminus == "C-term":
            positions, own_site = _C_TERM_POSITIONS, "C-term"
        else:
            raise ValueError(
                f"terminus must be 'N-term' or 'C-term'; got {terminus!r}"
            )
        for spec in self.specificities:
            if spec.position not in positions:
                continue
            if spec.site == own_site or spec.site == residue:
                return True
        return False


# ──────────────────────────────────────────────────────────────────────
# ModVocab — registry with first-class subsetting
# ──────────────────────────────────────────────────────────────────────


#: How far a custom modification's mass may lie from what its heavy atoms
#: imply (Da; ``ModVocab.register_custom``).
HEAVY_ATOM_MASS_TOLERANCE = 5e-4


class RegistryTable(dict):
    """A registry's table (``ModVocab``'s names and entries,
    ``LossRegistry``'s entries): read like a dict and written only by its
    registry's ``add``, so a name a plan resolves cannot be re-pointed nor
    an entry replaced behind the registry's back, unseen by the chemistry a
    plan was verified under (the seventh Claude review of §1.3, F1:
    ``UNIMOD._by_alias["Oxidation"] = "UNIMOD:21"`` left a plan verified,
    written and read back 32 Th off). ``dict``'s own methods called on it
    still write it; that is going around the registry, not using it."""

    __slots__ = ()

    def _read_only(self, *args, **kwargs):
        raise TypeError("a registry's tables are written by its add / register_custom alone")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _read_only

    def __reduce__(self):
        return (RegistryTable, (dict(self),))


@dataclass(slots=True)
class ModVocab:
    """Registry of `Modification` objects, indexable by id or alias.

    ModVocab is mutable (you can `add` / `register_custom`), but the
    `subset` operation returns a fresh ModVocab — subsetting never
    mutates the source.

    A key is looked up as written first, then with case ignored, which
    ProForma 2.1 asks of readers ("Readers SHOULD allow case insensitive
    lookups in cases where the capitalisation does not clash between
    entries"): ``phospho`` is Phospho. A spelling that two modifications
    share once case is ignored is refused rather than guessed; UNIMOD has
    none.
    """

    _by_id: dict[str, Modification] = field(default_factory=dict)
    _by_alias: dict[str, str] = field(default_factory=dict)  # alias → id
    # casefolded id or alias → id, or None where two modifications share it
    _by_folded: dict[str, str | None] = field(default_factory=dict)

    def __setattr__(self, name: str, value) -> None:
        # Every table is a ``RegistryTable``, however it is set (the
        # constructor, a test's ``monkeypatch.setattr`` of a copy).
        if name in ("_by_id", "_by_alias", "_by_folded") and not isinstance(value, RegistryTable):
            value = RegistryTable(value)
        object.__setattr__(self, name, value)

    # ── core registry ────────────────────────────────────────────
    def add(self, mod: Modification) -> None:
        global REGISTRATIONS
        if mod.id in self._by_id:
            raise KeyError(f"modification id already registered: {mod.id}")
        REGISTRATIONS += 1
        dict.__setitem__(self._by_id, mod.id, mod)
        for a in mod.aliases:
            # Aliases may collide across mods (e.g. multiple TMT plexes
            # share a short label). Last-write-wins is the simplest
            # contract; tools that care should disambiguate by id.
            dict.__setitem__(self._by_alias, a, mod.id)
        for key in (mod.id, *mod.aliases):
            folded = key.casefold()
            if dict.setdefault(self._by_folded, folded, mod.id) != mod.id:
                dict.__setitem__(self._by_folded, folded, None)

    def _resolve(self, key: str) -> str | None:
        if key in self._by_id:
            return key
        if key in self._by_alias:
            return self._by_alias[key]
        return self._by_folded.get(key.casefold())

    def get(self, key: str) -> Modification:
        found = self._resolve(key)
        if found is not None:
            return self._by_id[found]
        if key.casefold() in self._by_folded:
            raise KeyError(
                f"{key!r} names more than one modification once case is ignored; "
                "spell it as the vocabulary does"
            )
        raise KeyError(f"unknown modification: {key!r}")

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._resolve(key) is not None

    def __getitem__(self, key: str) -> Modification:
        return self.get(key)

    def __iter__(self) -> Iterator[Modification]:
        return iter(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)

    def ids(self) -> tuple[str, ...]:
        return tuple(self._by_id.keys())

    # ── subsetting (first-class) ─────────────────────────────────
    def subset(self, ids: Iterable[str]) -> "ModVocab":
        """New ModVocab containing only the listed mods (and their aliases).

        Accepts either canonical ids ("UNIMOD:35") or aliases ("Ox") —
        aliases are resolved through this vocab.
        """
        out = ModVocab()
        seen: set[str] = set()
        for key in ids:
            mod = self.get(key)
            if mod.id in seen:
                continue
            seen.add(mod.id)
            out.add(mod)
        return out

    def supports(self, key: str) -> bool:
        """Predicate for tool-side input validation."""
        return key in self

    def union(self, other: "ModVocab") -> "ModVocab":
        """New ModVocab with everything from both. On id collision,
        `self` wins (the receiver of the call)."""
        out = ModVocab()
        for mod in self:
            out.add(mod)
        for mod in other:
            if mod.id not in out._by_id:
                out.add(mod)
        return out

    # ── lookup helpers (used by IO translation layers) ───────────
    def find_by_mass(
        self, mass: float, tolerance_da: float = 1e-3
    ) -> tuple[Modification, ...]:
        """All modifications whose `delta_mass` matches `mass` within
        `tolerance_da`. Used by EncyclopeDIA / PeptideModSeq translation
        layers (`[+15.994]` → UNIMOD:35) — those layers live in
        `constellation.thirdparty.*`, not here."""
        return tuple(m for m in self if abs(m.delta_mass - mass) <= tolerance_da)

    # ── escape hatch for genuinely novel (non-UNIMOD) mods ───────
    def register_custom(
        self,
        id: str,
        name: str,
        delta_composition: Composition,
        mass_override: float | None = None,
        aliases: tuple[str, ...] = (),
        description: str = "",
        heavy_atoms: Mapping[str, int] | None = None,
    ) -> Modification:
        """Add a non-UNIMOD modification. Convention: `id` should start
        with `"CUSTOM:"` to make non-UNIMOD provenance obvious in logs.
        Typical use is in notebooks or per-project init scripts —
        constellation never auto-loads custom mods at import time.
        ``heavy_atoms`` names its heavy isotopes (:attr:`Modification.heavy_atoms`),
        whose excess over their elements' monoisotopic masses its mass must
        carry: ``mass_override`` (or the composition's mass) equal to the
        composition's mass plus that excess, within
        :data:`HEAVY_ATOM_MASS_TOLERANCE` Da, as every packaged UNIMOD label's
        does (within 2·10⁻⁶ Da). A ³⁴S label registered with no mass had its
        peptide at ³²S's m/z while its isotopes were modelled as ³⁴S's (the
        fourth Claude review of §1.3, S-E); checked where any modification is
        made (``Modification``), so ``add`` holds it too."""
        mod = Modification(
            id=id,
            name=name,
            delta_composition=delta_composition,
            aliases=aliases,
            mass_override=mass_override,
            description=description,
            heavy_atoms=dict(heavy_atoms or {}),
        )
        self.add(mod)
        return mod

    # ── serialization ────────────────────────────────────────────
    @classmethod
    def load(cls, path: str | Path) -> "ModVocab":
        """Load a ModVocab from a JSON file produced by `save()` or by
        `scripts/build-unimod-json.py`."""
        path = Path(path)
        with path.open() as f:
            doc = json.load(f)
        return cls._from_doc(doc)

    @classmethod
    def _from_doc(cls, doc: Mapping) -> "ModVocab":
        out = cls()
        for rec in doc["modifications"]:
            comp = Composition.from_dict(rec["delta_composition"])
            specs = [_specificity_from(s) for s in rec.get("specificities", ())]
            mod = Modification(
                id=rec["id"],
                name=rec.get("name", rec["id"]),
                delta_composition=comp,
                aliases=tuple(rec.get("aliases", ())),
                mass_override=rec.get("mass_override"),
                specificities=tuple(s for s in specs if not s.hidden),
                description=rec.get("description", ""),
                hidden_specificities=tuple(s for s in specs if s.hidden),
                # Absent before schema 3 (2026-11-11).
                # As written: ``Modification`` judges the counts (the sixth
                # Claude review of §1.3, L-4: ``int`` made 6.7 and "6" into 6,
                # which the constructor refuses).
                heavy_atoms={str(k): v for k, v in (rec.get("heavy_atoms") or {}).items()},
            )
            out.add(mod)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        doc = {
            "schema_version": "3",
            "source": {"generator": "ModVocab.save"},
            "modifications": [
                {
                    "id": m.id,
                    "name": m.name,
                    "delta_composition": m.delta_composition.atoms,
                    "mass_override": m.mass_override,
                    "heavy_atoms": dict(m.heavy_atoms),
                    "aliases": list(m.aliases),
                    "specificities": [_specificity_doc(s) for s in m.all_specificities],
                    "description": m.description,
                }
                for m in self
            ],
        }
        path.write_text(json.dumps(doc, indent=1) + "\n")


def _specificity_from(rec: Mapping) -> Specificity:
    """A specificity record of a vocab JSON (schema 1 had only position and
    site, and listed shown placements only)."""
    return Specificity(
        position=rec["position"],
        site=rec["site"],
        hidden=bool(rec.get("hidden", False)),
        classification=rec.get("classification", ""),
        neutral_losses=tuple(
            NeutralLoss(
                mono_mass=float(loss["mono_mass"]),
                avge_mass=float(loss.get("avge_mass", 0.0)),
                flag=bool(loss.get("flag", False)),
                composition=Composition.from_dict(loss["composition"])
                if loss.get("composition")
                else None,
            )
            for loss in rec.get("neutral_losses", ())
        ),
    )


def _specificity_doc(s: Specificity) -> dict:
    return {
        "position": s.position,
        "site": s.site,
        "hidden": s.hidden,
        "classification": s.classification,
        "neutral_losses": [
            {
                "mono_mass": loss.mono_mass,
                "avge_mass": loss.avge_mass,
                "flag": loss.flag,
                "composition": loss.composition.atoms if loss.composition is not None else {},
            }
            for loss in s.neutral_losses
        ],
    }


# ──────────────────────────────────────────────────────────────────────
# Built-in UNIMOD vocabulary (loaded at import from packaged JSON)
# ──────────────────────────────────────────────────────────────────────


def _load_unimod() -> ModVocab:
    with resources.files("constellation.data").joinpath("unimod.json").open() as f:
        doc = json.load(f)
    return ModVocab._from_doc(doc)


UNIMOD: ModVocab = _load_unimod()


__all__ = ["TERMINI", "HeavyAtoms", "Modification", "ModVocab", "NeutralLoss", "RegistryTable", "Specificity", "UNIMOD"]
