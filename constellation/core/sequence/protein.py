"""Protein-specific sequence operations.

    Protease, ProteaseRegistry, PROTEASES   protease registry (regex rules)
    Peptide                                 (sequence, start, end, n_missed)
    cleave / cleave_sites                   regex-based proteolysis, N→C ordered
    peptide_composition                     residue sum + H2O (+ optional mods)
    peptide_mass                            convenience over composition.mass
    protein_composition                     alias of peptide_composition w/o mods

The cleavage rule registry is loaded from `constellation/data/proteases.json`
at import time. Patterns are zero-width regex assertions identical in
shape to pyteomics' `expasy_rules`, but pyteomics is not imported.

`peptide_composition` and `peptide_mass` accept a `Peptidoform`
(``core.sequence.proforma``); bare-sequence callers wrap one explicitly
(``Peptidoform(sequence="PEPTIDE")``). Both return a `core.chem.Composition`
or a float, so the caller gets monoisotopic mass, average mass, isotope
envelopes, and Hill-formula formatting for free.
"""

from __future__ import annotations

import bisect
import functools
import itertools
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from operator import itemgetter
from pathlib import Path
from typing import Literal

import numpy as np
import regex
import torch

from constellation.core.chem.composition import Composition
from constellation.core.chem.elements import ELEMENTS
from constellation.core.chem.modifications import UNIMOD, ModVocab
from constellation.core.sequence.alphabets import AA, requires_canonical
from constellation.core.sequence.ops import validate
from constellation.core.sequence.proforma import (
    ModRef,
    MultiPeptidoform,
    Peptidoform,
    TaggedMod,
    check_global_isotopes,
    format_proforma,
    parse_isotope_label,
)

# ──────────────────────────────────────────────────────────────────────
# Protease dataclass + registry
# ──────────────────────────────────────────────────────────────────────


SpecificityKind = Literal["high", "low"]


@dataclass(frozen=True, slots=True)
class Protease:
    """A cleavage specification: name + zero-width regex pattern.

    `regex_pattern` is meant for `regex.finditer` against an upper-case
    protein sequence. Zero-width assertions identify the cleavage *site*;
    `cleave()` walks these to enumerate peptides.
    """

    id: str
    name: str
    regex_pattern: str
    specificity: SpecificityKind = "high"
    description: str = ""


@dataclass(slots=True)
class ProteaseRegistry:
    """Indexable registry of `Protease` objects.

    Mirrors `core.chem.modifications.ModVocab` in shape: load/save JSON,
    register custom proteases, look up by id, raise on collisions.
    """

    _by_id: dict[str, Protease] = field(default_factory=dict)
    _patterns: dict[str, regex.Pattern] = field(default_factory=dict)

    def add(self, p: Protease) -> None:
        if p.id in self._by_id:
            raise KeyError(f"protease id already registered: {p.id}")
        self._by_id[p.id] = p
        # Pre-compile the pattern; `regex.compile` raises on syntax errors.
        self._patterns[p.id] = regex.compile(p.regex_pattern)

    def get(self, key: str) -> Protease:
        try:
            return self._by_id[key]
        except KeyError:
            raise KeyError(f"unknown protease: {key!r}") from None

    def __getitem__(self, key: str) -> Protease:
        return self.get(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._by_id

    def __iter__(self) -> Iterator[Protease]:
        return iter(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)

    def ids(self) -> tuple[str, ...]:
        return tuple(self._by_id.keys())

    def pattern(self, key: str) -> regex.Pattern:
        """Return the pre-compiled regex for `key`."""
        if key not in self._by_id:
            raise KeyError(f"unknown protease: {key!r}")
        return self._patterns[key]

    def register_custom(
        self,
        id: str,
        regex_pattern: str,
        *,
        name: str | None = None,
        specificity: SpecificityKind = "high",
        description: str = "",
    ) -> Protease:
        p = Protease(
            id=id,
            name=name or id,
            regex_pattern=regex_pattern,
            specificity=specificity,
            description=description,
        )
        self.add(p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ProteaseRegistry":
        with Path(path).open() as f:
            doc = json.load(f)
        return cls._from_doc(doc)

    @classmethod
    def _from_doc(cls, doc: Mapping) -> "ProteaseRegistry":
        out = cls()
        for rec in doc["proteases"]:
            out.add(
                Protease(
                    id=rec["id"],
                    name=rec.get("name", rec["id"]),
                    regex_pattern=rec["regex_pattern"],
                    specificity=rec.get("specificity", "high"),
                    description=rec.get("description", ""),
                )
            )
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "schema_version": "1",
                    "source": {"generator": "ProteaseRegistry.save"},
                    "proteases": [
                        {
                            "id": p.id,
                            "name": p.name,
                            "regex_pattern": p.regex_pattern,
                            "specificity": p.specificity,
                            "description": p.description,
                        }
                        for p in self
                    ],
                },
                indent=2,
            )
            + "\n"
        )


def _load_proteases() -> ProteaseRegistry:
    with resources.files("constellation.data").joinpath("proteases.json").open() as f:
        doc = json.load(f)
    return ProteaseRegistry._from_doc(doc)


PROTEASES: ProteaseRegistry = _load_proteases()


# ──────────────────────────────────────────────────────────────────────
# Peptide record
# ──────────────────────────────────────────────────────────────────────


#: How a span's end was made: by the protease's rule, at one of the
#: protein's own termini (its first or last residue, after an initiator Met,
#: or a declared mature-chain end), or by neither (semi- / unspecific).
TerminusKind = Literal["enzyme", "protein", "nonspecific"]
TERMINUS_KINDS: tuple[str, ...] = ("enzyme", "protein", "nonspecific")

#: Digestion specificity: both ends by the rule, at least one, or neither.
CleavageSpecificity = Literal["specific", "semi", "unspecific"]


@dataclass(frozen=True, slots=True)
class Peptide:
    """A peptide span within a parent protein.

    ``n_missed`` counts the protease's cut sites strictly inside the span.
    ``n_term`` / ``c_term`` say how each end was made (:data:`TerminusKind`);
    ``preceding`` / ``following`` are the residues either side of the span,
    ``"-"`` at a protein end (the flanking notation search engines use).
    """

    sequence: str
    start: int  # 0-indexed inclusive
    end: int  # 0-indexed exclusive
    n_missed: int
    n_term: TerminusKind = "enzyme"
    c_term: TerminusKind = "enzyme"
    preceding: str = ""
    following: str = ""

    @property
    def is_protein_n_terminal(self) -> bool:
        return self.n_term == "protein"

    @property
    def is_protein_c_terminal(self) -> bool:
        return self.c_term == "protein"


# ──────────────────────────────────────────────────────────────────────
# Cleavage
# ──────────────────────────────────────────────────────────────────────


def _resolve_protease(key: str | Protease) -> Protease:
    if isinstance(key, Protease):
        return key
    return PROTEASES[key]


@requires_canonical
def cleave_sites(
    seq: str,
    protease: str | Protease = "Trypsin",
    *,
    validate_alphabet: bool = True,
) -> list[int]:
    """Cut-site indices (ascending). Each index `i` means a cut between
    `seq[i-1]` and `seq[i]` — i.e. the peptide starting at `i` is the
    one immediately after a cut.

    Always includes 0 (sequence start) and `len(seq)` (sequence end);
    these aren't actual cuts but anchor the peptide enumeration.

    ``validate_alphabet=False`` skips the canonical-AA check so sequences
    with non-canonical residues digest normally — the protease regex only
    matches K/R, so cut sites are unaffected by the odd residue.
    """
    if validate_alphabet:
        validate(seq, AA)
    p = _resolve_protease(protease)
    pat = (
        PROTEASES.pattern(p.id)
        if p.id in PROTEASES
        else regex.compile(p.regex_pattern)
    )
    cuts = [m.start() for m in pat.finditer(seq, overlapped=False)]
    # Drop 0 and len(seq) if they show up as match positions — we add
    # them as sentinels separately.
    interior = [c for c in cuts if 0 < c < len(seq)]
    return [0, *interior, len(seq)]


@requires_canonical
def cleave(
    seq: str,
    protease: str | Protease = "Trypsin",
    *,
    missed_cleavages: int = 0,
    min_length: int = 6,
    max_length: int | None = 50,
    semi_specific: bool = False,
    specificity: CleavageSpecificity | None = None,
    excise_initiator_met: bool = False,
    extra_n_termini: Sequence[int] = (),
    extra_c_termini: Sequence[int] = (),
    validate_alphabet: bool = True,
    return_spans: bool = False,
) -> list[str] | list[Peptide]:
    """Enzymatically cleave `seq` into peptides.

    A span's two ends are each one of: a cut site of the protease, one of
    the protein's termini, or (semi- / unspecific digestion) neither.
    ``missed_cleavages`` bounds the cut sites strictly inside a span.

    ``specificity`` (default ``"specific"``):

    - ``"specific"``: both ends are cut sites or protein termini — the
      spans across 0..``missed_cleavages`` consecutive cuts;
    - ``"semi"``: at least one end is, the other anywhere within the
      length bounds (both the N-terminus and the C-terminus may float);
    - ``"unspecific"``: every span within the length bounds, whatever the
      protease (which then only names how ends were made and counts the
      cut sites inside; ``missed_cleavages`` does not apply).
      ``max_length`` is required.

    ``semi_specific=True`` is the old spelling of ``specificity="semi"``.
    Until 2026-11-05 it floated only the N-terminus (suffixes of each
    specific span); it now floats either end.

    Protein termini: position 0 and ``len(seq)``, plus ``extra_n_termini``
    / ``extra_c_termini`` (0-based start / exclusive end positions; a
    mature chain after a signal peptide, say). With
    ``excise_initiator_met=True`` and a sequence starting with M, position
    1 is a protein N-terminus too: every N-terminal span also has its
    Met-clipped form, each under the length filter on its own. The
    clipping is **unconditional** (not gated on the second residue): the
    behaviour verified against EncyclopeDIA 6.5.15's predicted library,
    where ~87% of protein N-termini carry both forms. A span starting at a
    protein N-terminus has ``n_term="protein"`` (which is what licenses a
    Protein N-term modification on it), and likewise at the C-terminus.

    Output ordering: sorted by ``(start, end)``. With ``return_spans=True``
    the records are :class:`Peptide` spans with protein coordinates, one
    per ``(start, end)``; otherwise the sequences, de-duplicated keeping
    the first occurrence (a sequence occurring twice is returned once).

    With `validate_alphabet=False`, the canonical-AA check is skipped so
    sequences carrying non-canonical residues (selenocysteine ``U``,
    pyrrolysine ``O``, ambiguity codes ``B``/``Z``/``X``/``J``) digest
    normally instead of raising. The cut sites only depend on the
    protease's residues, so peptides not containing the odd residue come
    out exactly as they would for a clean sequence — important when
    digesting whole proteomes, where one selenoprotein must not cost you
    all of its (otherwise canonical) tryptic peptides.
    """
    if validate_alphabet:
        validate(seq, AA)
    if missed_cleavages < 0:
        raise ValueError(f"missed_cleavages must be ≥ 0; got {missed_cleavages}")
    if specificity is None:
        specificity = "semi" if semi_specific else "specific"
    elif semi_specific and specificity != "semi":
        raise ValueError(f"semi_specific=True contradicts specificity={specificity!r}")
    if specificity not in ("specific", "semi", "unspecific"):
        raise ValueError(f"unknown specificity {specificity!r}")
    if specificity == "unspecific" and max_length is None:
        raise ValueError("unspecific digestion needs a max_length")
    n = len(seq)
    for pos in (*extra_n_termini, *extra_c_termini):
        if not 0 <= pos <= n:
            raise ValueError(f"protein terminus {pos} outside a length-{n} sequence")

    sites = cleave_sites(seq, protease, validate_alphabet=validate_alphabet)
    cuts = sites[1:-1]  # the protease's own interior cuts
    cut_set = set(cuts)
    n_termini = {0, *extra_n_termini}
    if excise_initiator_met and seq.startswith("M") and n > 1:
        n_termini.add(1)
    c_termini = {n, *extra_c_termini}
    starts = sorted(n_termini | cut_set)  # where a specific span may start
    ends = sorted(c_termini | cut_set)  # and end
    cut_arr = cuts  # ascending

    def inside(start: int, end: int) -> int:
        """Cut sites strictly inside [start, end)."""
        return bisect.bisect_left(cut_arr, end) - bisect.bisect_right(cut_arr, start)

    def kind(pos: int, termini: set[int]) -> str:
        if pos in termini:
            return "protein"
        if pos in cut_set:
            return "enzyme"
        return "nonspecific"

    max_len = n if max_length is None else max_length
    keep: set[tuple[int, int]] = set()
    if specificity == "unspecific":
        for start in range(n):
            for end in range(start + max(min_length, 1), min(n, start + max_len) + 1):
                keep.add((start, end))
    else:
        for start in starts:
            # ends after `start` with at most `missed_cleavages` cuts inside
            for end in ends[bisect.bisect_right(ends, start):]:
                if inside(start, end) > missed_cleavages:
                    break
                if _length_ok_span(end - start, min_length, max_length):
                    keep.add((start, end))
        if specificity == "semi":
            for start in starts:  # specific start, floating end
                for end in range(start + max(min_length, 1), min(n, start + max_len) + 1):
                    if inside(start, end) > missed_cleavages:
                        break
                    keep.add((start, end))
            for end in ends:  # floating start, specific end
                for start in range(end - max(min_length, 1), max(0, end - max_len) - 1, -1):
                    if inside(start, end) > missed_cleavages:
                        break
                    keep.add((start, end))

    spans = [
        Peptide(
            seq[start:end],
            start,
            end,
            n_missed=inside(start, end),
            n_term=kind(start, n_termini),  # type: ignore[arg-type]
            c_term=kind(end, c_termini),  # type: ignore[arg-type]
            preceding=seq[start - 1] if start > 0 else "-",
            following=seq[end] if end < n else "-",
        )
        for start, end in sorted(keep)
    ]
    if return_spans:
        return spans

    # Deduplicate sequences, keep first occurrence under (start, end) order.
    seen: set[str] = set()
    out: list[str] = []
    for sp in spans:
        if sp.sequence in seen:
            continue
        seen.add(sp.sequence)
        out.append(sp.sequence)
    return out


def _length_ok(peptide: str, min_length: int, max_length: int | None) -> bool:
    return _length_ok_span(len(peptide), min_length, max_length)


def _length_ok_span(n: int, min_length: int, max_length: int | None) -> bool:
    if n < min_length:
        return False
    if max_length is not None and n > max_length:
        return False
    return True


# ──────────────────────────────────────────────────────────────────────
# Modification enumeration
# ──────────────────────────────────────────────────────────────────────

N_TERM = "N-term"
C_TERM = "C-term"
#: Site sentinels for a modification UNIMOD places on the protein's own
#: terminus: offered only on a span at that terminus (``SiteContext``).
PROTEIN_N_TERM = "Protein N-term"
PROTEIN_C_TERM = "Protein C-term"
_TERMINAL_SITES = {N_TERM: N_TERM, C_TERM: C_TERM, PROTEIN_N_TERM: N_TERM, PROTEIN_C_TERM: C_TERM}

#: Where a modification of an enumerated form came from.
ModOrigin = Literal["fixed", "variable"]


@dataclass(frozen=True, slots=True)
class SiteContext:
    """Where in its protein the peptide being modified sits: whether its
    N-terminus is the protein's own (position 0, after an initiator Met, or
    a declared mature start) and likewise its C-terminus. This is what lets
    a Protein N-term modification be placed only where it can occur."""

    protein_n_term: bool = False
    protein_c_term: bool = False


@dataclass(frozen=True, slots=True)
class PlacedMod:
    """One modification of an enumerated form, and why it is there.

    ``slot`` is a 0-based residue index, or ``"N-term"`` / ``"C-term"``;
    ``site`` is the key of the ``fixed`` / ``variable`` mapping that placed
    it (a residue letter, ``N-term``, ``Protein N-term``, ...), the first
    in the mapping's order; ``sites`` is every key through which it reaches
    its slot, sorted (``N-term`` and ``Protein N-term`` both reach a
    protein's N-terminus), so that provenance can name each rule behind a
    placement whatever order the rules came in (since 2026-11-11; review
    of 2026-11-10, B11)."""

    slot: int | str
    key: str
    origin: ModOrigin
    site: str
    sites: tuple[str, ...] = ()


def _normalize_mod_spec(
    spec: Mapping[str, str | Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    """Site → tuple-of-mod-keys, accepting a bare string per site."""
    out: dict[str, tuple[str, ...]] = {}
    for site, keys in (spec or {}).items():
        out[site] = (keys,) if isinstance(keys, str) else tuple(keys)
    return out


def _slots_for_site(site: str, seq: str, context: SiteContext | None = None) -> list[int | str]:
    """Positions in `seq` a site specifier applies to.

    Residue sites yield 0-indexed offsets; ``N-term`` / ``C-term`` yield
    themselves as sentinel slots, and ``Protein N-term`` / ``Protein
    C-term`` the same sentinels when ``context`` puts the peptide at that
    terminus of its protein (none otherwise).
    """
    if site in (N_TERM, C_TERM):
        return [site]
    if site == PROTEIN_N_TERM:
        return [N_TERM] if context is not None and context.protein_n_term else []
    if site == PROTEIN_C_TERM:
        return [C_TERM] if context is not None and context.protein_c_term else []
    return [i for i, aa in enumerate(seq) if aa == site]


def _licensed(
    key: str, site: str, slot: int | str, vocab: ModVocab, peptide: str, context: SiteContext | None
) -> bool:
    """Whether UNIMOD (shown or hidden placements) lists ``key`` at ``slot``.
    Without a context the protein terminus is unknown and not held against
    a placement (what ``enumerate_modforms`` always did)."""
    mod = vocab[key]
    if slot == N_TERM:
        protein = context is None or context.protein_n_term
        return bool(peptide) and mod.licenses(N_TERM, terminal_residue=peptide[0], protein_terminus=protein)
    if slot == C_TERM:
        protein = context is None or context.protein_c_term
        return bool(peptide) and mod.licenses(C_TERM, terminal_residue=peptide[-1], protein_terminus=protein)
    return mod.licenses(site)


def _check_specificity(
    key: str, site: str, vocab: ModVocab, peptide: str, context: SiteContext | None = None
) -> None:
    mod = vocab[key]
    slot = _TERMINAL_SITES.get(site, site)
    if slot in (N_TERM, C_TERM):
        if site in (PROTEIN_N_TERM, PROTEIN_C_TERM) and not _slots_for_site(site, peptide, context):
            return  # not at the protein's terminus: nothing to place, nothing to check
        ok = _licensed(key, site, slot, vocab, peptide, context)
        end = peptide[:1] if slot == N_TERM else peptide[-1:]
        word = "starting" if slot == N_TERM else "ending"
        detail = f" for a peptide {word} with {end!r}" if peptide else ""
    else:
        ok = mod.licenses(site)
        detail = ""
    if not ok:
        raise ValueError(
            f"{key} ({mod.name}) has no UNIMOD specificity for site {site!r}"
            f"{detail}; pass validate_specificity=False to apply it anyway"
        )


@functools.cache
def _tagged(key: str) -> TaggedMod:
    """The TaggedMod of a canonical key; frozen, so one per key is shared."""
    cv, _, acc = key.partition(":")
    return TaggedMod(mod=ModRef(cv=cv, accession=acc))


#: N-terminal cyclizations UNIMOD defines from the *unmodified* residue,
#: which take that residue's side chain into the ring: S-carbamoylmethyl-
#: cysteine cyclization from C (UNIMOD:26 is the carbamidomethyl and the
#: loss of ammonia together), pyro-Glu from E and from Q. A chemical
#: modification already on that residue is replaced by the cyclization, not
#: added to it: a fixed carbamidomethyl on C with UNIMOD:26 at the
#: N-terminus is ``[UNIMOD:26]-C...``, not ``[UNIMOD:26]-C[UNIMOD:4]...``,
#: which would count the carbamidomethyl twice; a deamidated Q cannot also
#: be Gln->pyro-Glu. An isotopic substitution on the residue stays.
SIDE_CHAIN_CYCLIZATIONS = frozenset({"UNIMOD:26", "UNIMOD:27", "UNIMOD:28"})

#: Modifications that remove their terminal residue: Lys-loss (UNIMOD:313),
#: Met-loss (765) and Met-loss+Acetyl (766), Gly-loss+Amide (822) and
#: Arg-loss (1287), UNIMOD's every ``<Xxx>-loss`` of a residue. A removed
#: residue takes its modifications with it (PI, 2026-12-26): the forms
#: :func:`enumerate_modforms` makes with one at a terminus carry nothing on
#: the residue it removes, chemical or isotopic, fixed or variable
#: (``[UNIMOD:765]-MPEPTIDEK`` under a fixed Oxidation@M, not
#: ``[UNIMOD:765]-M[UNIMOD:35]PEPTIDEK``, whose mass was PEPTIDEK's and an
#: oxygen), and :func:`refuse_impossible_composition` refuses a form that
#: writes one there (the fourth Claude review of ladder-evidence §2,
#: boundaries F5).
RESIDUE_LOSSES = frozenset({"UNIMOD:313", "UNIMOD:765", "UNIMOD:766", "UNIMOD:822", "UNIMOD:1287"})

#: The residue each of :data:`RESIDUE_LOSSES` removes: the chain atoms it
#: takes off are that residue's, the rest of its composition being
#: chemistry it adds (766's acetyl, 822's amide), as any modification's is.
RESIDUE_LOSS_RESIDUE: Mapping[str, str] = {
    "UNIMOD:313": "K", "UNIMOD:765": "M", "UNIMOD:766": "M", "UNIMOD:822": "G", "UNIMOD:1287": "R",
}  # fmt: skip

# A slot is (layer, position): position a 0-based residue index or the
# ``N-term`` / ``C-term`` sentinel; layer 0 the chemical modification there,
# layer 1 an isotopic substitution of the residue's own atoms (SILAC), which
# leaves its reactive groups free and so stacks with a chemical one.
_CHEM, _LABEL = 0, 1
_Slot = tuple[int, int | str]
_N_SLOT: _Slot = (_CHEM, N_TERM)
_C_SLOT: _Slot = (_CHEM, C_TERM)


@dataclass(frozen=True, slots=True)
class _Conflict:
    """A terminal modification that takes a residue's slots: where the
    modification at ``term`` (the one a form chooses there, or else the
    fixed one) is one of ``keys``, the ``guarded`` slots hold nothing, a
    fixed modification there dropped and a variable one never chosen. An
    N-terminal side-chain cyclization takes residue 0's chemical slot
    (:data:`SIDE_CHAIN_CYCLIZATIONS`); a residue loss takes both of its
    residue's slots (:data:`RESIDUE_LOSSES`). ``fixed_in``: the fixed
    modification at ``term`` is one of ``keys``. ``only``: when set, the
    guarded slots refuse only these modifications and keep any other (on a
    two-residue peptide a residue loss at the N-terminus excludes one at
    the C-terminus, which would leave no residue, and nothing else there;
    the fifth Claude review of ladder-evidence §2, science F3)."""

    term: _Slot
    guarded: tuple[_Slot, ...]
    keys: frozenset[str]
    fixed_in: bool
    only: frozenset[str] | None = None

    def takes(self, key: str) -> bool:
        """Whether a modification ``key`` in a guarded slot is refused."""
        return self.only is None or key in self.only


def _slot_order(slot: _Slot) -> tuple:
    """Residues in order, then ``C-term``, ``N-term`` (the order the slots
    were always enumerated in), the chemical layer before the label layer."""
    layer, pos = slot
    return (layer, isinstance(pos, str), pos if isinstance(pos, int) else str(pos))


def _place_order(pos: int | str, length: int) -> int:
    return -1 if pos == N_TERM else length if pos == C_TERM else int(pos)


def _where(pos: int | str) -> str:
    return f"the {pos}" if isinstance(pos, str) else f"residue {pos + 1}"


@dataclass(frozen=True, slots=True)
class _ModPlan:
    """One peptide's modification spec laid out as slots: the fixed
    assignment, each variable slot's candidates (mod key, site) in their
    order, the slot order, how many may be occupied, the limits (one per group of
    placements) and the groups each candidate counts toward, and the
    terminal modifications that take a residue's slots (``conflicts``: a
    cyclization at the N-terminus excludes a modification of residue 0, a
    residue loss every modification of its residue; with a fixed one there,
    the residue is free only in forms where a variable modification
    replaces it). ``reached`` gives, for each (slot, mod key) placed, every site of the
    spec through which it reaches the slot, sorted."""

    fixed: dict[_Slot, tuple[str, str]]
    candidates: dict[_Slot, list[tuple[str, str]]]
    ordered: list[_Slot]
    k_max: int
    limits: tuple[int, ...]
    groups: dict[_Slot, list[tuple[int, ...]]]
    conflicts: tuple[_Conflict, ...] = ()
    reached: dict[tuple[_Slot, str], tuple[str, ...]] = field(default_factory=dict)
    #: Groups of slots of which each form fills at least one with a
    #: variable candidate: where a fixed residue loss cannot stand (it would
    #: leave fewer than ``min_remaining`` residues) every form replaces it
    #: or there is none (the tenth Claude review of §2, boundaries F1).
    required: tuple[frozenset[_Slot], ...] = ()


def _plan_modforms(
    peptide: str,
    *,
    fixed: Mapping[str, str | Sequence[str]] | None,
    variable: Mapping[str, str | Sequence[str]] | None,
    max_variable: int,
    vocab: ModVocab,
    validate_specificity: bool,
    validate_alphabet: bool,
    context: SiteContext | None,
    max_per_mod: Mapping[str, int] | None,
    skip_unlicensed: bool,
    limit_groups: Sequence[tuple[str, Sequence[str], int]] | None = None,
    skip_placements: frozenset[tuple[str, str, str]] | None = None,
    min_remaining: int = 1,
) -> tuple[_ModPlan, ...]:
    """Validate a modification spec against one peptide and lay out its
    slots: one plan, or two where residue losses at both termini cannot
    both stand (below). Shared by :func:`enumerate_modforms` and
    :func:`count_modforms`."""
    if validate_alphabet:
        validate(peptide, AA)
    if max_variable < 0:
        raise ValueError(f"max_variable must be >= 0, got {max_variable}")
    # an integer, not a bool, a float or NaN, which switched the floor off
    # (the tenth Claude review of §2, boundaries F7)
    if isinstance(min_remaining, bool) or not isinstance(min_remaining, (int, np.integer)):
        raise ValueError(f"min_remaining must be an integer >= 1, got {min_remaining!r}")
    if min_remaining < 1:
        raise ValueError(f"min_remaining must be >= 1, got {min_remaining}")

    fixed_spec = _normalize_mod_spec(fixed)
    var_spec = _normalize_mod_spec(variable)
    # A limit is on a group of placements: one key at every site
    # (``max_per_mod``) or at the sites of one rule (``limit_groups``).
    limit_specs: list[tuple[str, frozenset[str] | None, int]] = [
        (key, None, int(limit)) for key, limit in (max_per_mod or {}).items()
    ] + [(key, frozenset(sites), int(limit)) for key, sites, limit in (limit_groups or ())]
    for key, _sites, limit in limit_specs:
        if limit < 0:
            raise ValueError(f"the limit on {key!r} must be >= 0, got {limit}")

    for site, keys in (*fixed_spec.items(), *var_spec.items()):
        if site in (PROTEIN_N_TERM, PROTEIN_C_TERM) and context is None:
            raise ValueError(f"site {site!r} needs a context saying where the peptide sits in its protein")
        for key in keys:
            if key not in vocab:
                raise ValueError(f"unknown modification key {key!r} for site {site!r}")
            if validate_specificity and not skip_unlicensed:
                _check_specificity(key, site, vocab, peptide, context)

    layer_cache: dict[str, int] = {}

    def layer_of(key: str) -> int:
        layer = layer_cache.get(key)
        if layer is None:
            layer = layer_cache[key] = _LABEL if vocab[key].is_isotopic_substitution else _CHEM
        return layer

    for site, keys in fixed_spec.items():
        layers = [layer_of(k) for k in keys]
        if not keys or layers.count(_CHEM) > 1 or layers.count(_LABEL) > 1:
            raise ValueError(
                f"fixed site {site!r} takes one modification (and at most one "
                f"isotopic substitution beside it), got {list(keys)}"
            )

    def too_short(key: str, pos: int | str) -> bool:
        # A residue loss needs ``min_remaining`` residues to be left: never
        # on a one-residue peptide (the fifth Claude review of
        # ladder-evidence §2, science F3), nor where the molecule left is
        # shorter than a search space's shortest peptide (the sixth,
        # boundaries I2: [UNIMOD:765]-MK at min_length 2 is a lone K).
        return len(peptide) - 1 < min_remaining and pos in (N_TERM, C_TERM) and key in RESIDUE_LOSSES

    def licensed(key: str, site: str, pos: int | str, *, length: bool = True) -> bool:
        if length and too_short(key, pos):
            return False
        if skip_placements and pos in (N_TERM, C_TERM) and peptide:
            if (key, pos, peptide[0] if pos == N_TERM else peptide[-1]) in skip_placements:
                return False
        return not (validate_specificity and skip_unlicensed) or _licensed(
            key, site, pos, vocab, peptide, context
        )

    # Fixed application — every matching slot, always. Two different fixed
    # modifications landing on one slot (N-term and Protein N-term rules at
    # a protein's N-terminus) is a contradiction, not a precedence.
    fixed_slots: dict[_Slot, tuple[str, str]] = {}
    # A fixed residue loss that would leave too short a molecule: every form
    # carries it, so a form there is one whose variable modification replaces
    # it, and with none there is no form; until the tenth Claude review of
    # §2 (boundaries F1) it was passed over and the molecule built without
    # it (MK under a fixed Met-loss at min_length 2).
    required: list[frozenset[_Slot]] = []
    # Every site through which each placement reaches its slot, fixed and
    # variable: provenance names each rule behind it (since 2026-11-11; the
    # first site in the spec's order alone made the provenance depend on the
    # order of the rules, review of 2026-11-10, B11).
    reached: dict[tuple[_Slot, str], list[str]] = {}
    for site, keys in fixed_spec.items():
        for key in keys:
            for pos in _slots_for_site(site, peptide, context):
                if not licensed(key, site, pos, length=False):
                    continue
                slot = (layer_of(key), pos)
                if too_short(key, pos):
                    if frozenset({slot}) not in required:
                        required.append(frozenset({slot}))
                    continue
                have = fixed_slots.get(slot)
                if have is not None and have[0] != key:
                    raise ValueError(
                        f"{peptide}: two fixed modifications on {_where(pos)}: "
                        f"{have[0]} (site {have[1]!r}) and {key} (site {site!r})"
                    )
                if have is None:
                    fixed_slots[slot] = (key, site)
                sites_here = reached.setdefault((slot, key), [])
                if site not in sites_here:
                    sites_here.append(site)

    # Variable candidates — slot → the (mod key, site) pairs that may occupy
    # it. On a slot a fixed modification holds, a variable one is an
    # alternative to it, replacing it in the forms that carry it: TMT on
    # every lysine with acetyl variable gives lysines TMT-labelled or
    # acetylated, never both (an acetylated amine cannot take the TMT); until
    # 2026-11-10 the fixed one shadowed the variable one, which was never
    # applied. The fixed modification itself is not offered again.
    candidates: dict[_Slot, list[tuple[str, str]]] = {}
    # Every site through which each candidate reaches its slot: N-term and
    # Protein N-term name one slot at a protein's N-terminus, and a placement
    # counts toward the limit of each rule that reaches it (until 2026-11-10,
    # only the first rule's, so the forms depended on the rules' order).
    for site, keys in var_spec.items():
        for pos in _slots_for_site(site, peptide, context):
            for key in keys:
                slot = (layer_of(key), pos)
                if fixed_slots.get(slot, ("",))[0] == key:
                    continue
                if not licensed(key, site, pos):
                    continue
                have = candidates.setdefault(slot, [])
                if all(key != k for k, _ in have):
                    have.append((key, site))
                sites_here = reached.setdefault((slot, key), [])
                if site not in sites_here:
                    sites_here.append(site)
    reached_sorted = {k: tuple(sorted(v)) for k, v in reached.items()}
    if not peptide:
        return (_finish_plan(peptide, fixed_slots, candidates, required, max_variable, limit_specs, reached,
                             reached_sorted),)  # fmt: skip
    # Losses at both termini that would leave fewer than ``min_remaining``
    # residues (none, on a dipeptide; the fifth Claude review of
    # ladder-evidence §2, science F3) cannot both stand: the forms are those
    # with no loss at the N-terminus, and those with one there, in which the
    # C-terminus holds no loss. A fixed C-terminal loss is then replaced by a
    # variable modification there, or the form is not made; on a dipeptide
    # alone the N-terminal loss displaces it, and the residue keeps what is
    # on it (decision 93: [UNIMOD:765]-MK[UNIMOD:259] under a fixed
    # Lys-loss). Until the tenth Claude review of §2 one plan held this by
    # conflicts, which displaced a fixed C-terminal loss on every span of
    # ``min_remaining`` + 1 residues (boundaries F1) and lost the forms where
    # a variable modification stood at the C-terminus ([UNIMOD:765]-MK
    # [Acetyl][UNIMOD:259] beside a variable Amidated; science (b)).
    def is_loss(entry: tuple[str, str] | None) -> bool:
        return entry is not None and entry[0] in RESIDUE_LOSSES

    n_fixed, c_fixed = fixed_slots.get(_N_SLOT), fixed_slots.get(_C_SLOT)
    n_offered = candidates.get(_N_SLOT, [])
    c_offered = candidates.get(_C_SLOT, [])
    n_loss = is_loss(n_fixed) or any(k in RESIDUE_LOSSES for k, _ in n_offered)
    c_loss = is_loss(c_fixed) or any(k in RESIDUE_LOSSES for k, _ in c_offered)
    if not (len(peptide) >= 2 and len(peptide) - 2 < min_remaining and n_loss and c_loss):
        return (_finish_plan(peptide, fixed_slots, candidates, required, max_variable, limit_specs, reached,
                             reached_sorted),)  # fmt: skip
    plans = []
    # No loss at the N-terminus.
    f0, c0, r0 = dict(fixed_slots), dict(candidates), list(required)
    c0[_N_SLOT] = [(k, si) for k, si in n_offered if k not in RESIDUE_LOSSES]
    if is_loss(n_fixed):
        del f0[_N_SLOT]
        r0.append(frozenset({_N_SLOT}))
    plans.append(_finish_plan(peptide, f0, c0, r0, max_variable, limit_specs, reached, reached_sorted))
    # A loss at the N-terminus, none at the C-terminus.
    f1, c1, r1 = dict(fixed_slots), dict(candidates), list(required)
    c1[_N_SLOT] = [(k, si) for k, si in n_offered if k in RESIDUE_LOSSES]
    if not is_loss(n_fixed):
        f1.pop(_N_SLOT, None)
        r1.append(frozenset({_N_SLOT}))
    c1[_C_SLOT] = [(k, si) for k, si in c_offered if k not in RESIDUE_LOSSES]
    if is_loss(c_fixed):
        del f1[_C_SLOT]
        if len(peptide) > 2:
            r1.append(frozenset({_C_SLOT}))
    plans.append(_finish_plan(peptide, f1, c1, r1, max_variable, limit_specs, reached, reached_sorted))
    return tuple(plans)


def _finish_plan(
    peptide: str,
    fixed_slots: dict[_Slot, tuple[str, str]],
    candidates: dict[_Slot, list[tuple[str, str]]],
    required: Sequence[frozenset[_Slot]],
    max_variable: int,
    limit_specs: Sequence[tuple[str, frozenset[str] | None, int]],
    reached: Mapping[tuple[_Slot, str], Sequence[str]],
    reached_sorted: dict[tuple[_Slot, str], tuple[str, ...]],
) -> _ModPlan:
    """A plan from its fixed slots and candidates: the conflicts its
    terminal modifications make, its slot order and its limit groups."""
    candidates = {slot: list(c) for slot, c in candidates.items()}
    # A fixed cyclization takes residue 0's side chain and what was on it,
    # in the forms that keep it, and a fixed residue loss its residue; the
    # residue's fixed modification stays in the plan, so a form whose
    # terminus a variable modification takes instead has it (until
    # 2026-11-10 it was dropped from every form: [UNIMOD:1]-C without the
    # cysteine's carbamidomethyl, Codex). Residue losses joined the
    # cyclizations in the fourth Claude review of ladder-evidence §2
    # (boundaries F5): until then a SILAC lysine and the Lys-loss that
    # removes it were one form, whose mass held the lysine's heavy atoms.
    conflicts: list[_Conflict] = []
    if peptide:
        last = len(peptide) - 1
        rules: list[tuple[_Slot, tuple[_Slot, ...], frozenset[str], frozenset[str] | None]] = [
            (_N_SLOT, ((_CHEM, 0),), SIDE_CHAIN_CYCLIZATIONS | RESIDUE_LOSSES, None),
            (_N_SLOT, ((_LABEL, 0),), RESIDUE_LOSSES, None),
            (_C_SLOT, ((_CHEM, last), (_LABEL, last)), RESIDUE_LOSSES, None),
        ]
        for term, guarded, keys, only in rules:
            fixed_in = fixed_slots.get(term, ("",))[0] in keys
            offered = [k for k, _ in candidates.get(term, ())]
            if not (fixed_in or any(k in keys for k in offered)):
                continue
            if fixed_in and all(k in keys for k in offered):
                # Every form keeps such a modification, which takes the slots.
                for slot in guarded:
                    candidates.pop(slot, None)
            conflicts.append(_Conflict(term, guarded, keys, fixed_in, only))
    candidates = {slot: c for slot, c in candidates.items() if c}
    groups = {
        slot: [tuple(g for g, (k, sites, _limit) in enumerate(limit_specs)
                     if k == key and (sites is None or any(s in sites for s in reached[(slot, key)])))
               for key, _site in c]
        for slot, c in candidates.items()
    }  # fmt: skip

    ordered = sorted(candidates, key=_slot_order)
    return _ModPlan(
        fixed=dict(fixed_slots),
        candidates=candidates,
        ordered=ordered,
        k_max=min(max_variable, len(ordered)),
        limits=tuple(limit for _k, _s, limit in limit_specs),
        groups=groups,
        conflicts=tuple(conflicts),
        reached=reached_sorted,
        required=tuple(dict.fromkeys(required)),
    )


def _guarding(plan: _ModPlan) -> tuple[list[_Conflict], dict[_Slot, list[int]], dict[_Slot, list[int]]]:
    """A plan's conflicts that guard a slot it may fill (those whose
    guarded slots are all empty constrain nothing), and per slot the
    indices of those it is the terminus or a guarded slot of."""
    live = [c for c in plan.conflicts if any(g in plan.candidates for g in c.guarded)]
    term_of: dict[_Slot, list[int]] = {}
    guard_of: dict[_Slot, list[int]] = {}
    for i, c in enumerate(live):
        term_of.setdefault(c.term, []).append(i)
        for g in c.guarded:
            guard_of.setdefault(g, []).append(i)
    return live, term_of, guard_of


def _count_plans(plans: Sequence[_ModPlan]) -> int:
    """How many forms the plans give: each one's assignments, those leaving
    every slot of a required group empty taken away by inclusion and
    exclusion over the groups."""
    total = 0
    for plan in plans:
        req = plan.required
        for r in range(len(req) + 1):
            for subset in itertools.combinations(req, r):
                total += (-1) ** r * _count_planned(plan, frozenset().union(*subset))
    return total


def _count_planned(plan: _ModPlan, empty: frozenset[_Slot] = frozenset()) -> int:
    """How many variable assignments a plan has: up to ``k_max`` slots
    occupied, each by one of its candidates, no group of placements over
    its limit, no slot filled that the modification at its terminus takes
    (``plan.conflicts``). A DP over the slots, polynomial in their number:
    states are (occupied, counts of the limited groups, two bits a
    conflict: a guarded slot filled before its terminus, and the terminus
    holding a modification that takes the slots). The slots in ``empty``
    are left empty in every assignment counted."""
    limits = plan.limits
    live, term_of, guard_of = _guarding(plan)
    states: dict[tuple[int, tuple[int, ...], int], int] = {(0, (0,) * len(limits), 0): 1}
    for slot in plan.ordered:
        terms = term_of.get(slot, ())
        guards = guard_of.get(slot, ())
        nxt: dict[tuple[int, tuple[int, ...], int], int] = {}
        # The slot left empty: a terminus keeps its fixed modification.
        for (k, counts, flags), ways in states.items():
            for c in terms:
                if live[c].fixed_in:
                    if flags >> (2 * c) & 1:
                        break
                    flags |= 1 << (2 * c + 1)
            else:
                state = (k, counts, flags)
                nxt[state] = nxt.get(state, 0) + ways
        for (k, counts, flags), ways in states.items():
            if k == plan.k_max or slot in empty:
                continue
            for (key, _site), in_groups in zip(plan.candidates[slot], plan.groups[slot], strict=True):
                hit = [c for c in guards if live[c].takes(key)]
                if any(flags >> (2 * c + 1) & 1 for c in hit):
                    continue
                f = flags
                for c in hit:
                    f |= 1 << (2 * c)
                ok = True
                for c in terms:
                    if key in live[c].keys:
                        if f >> (2 * c) & 1:
                            ok = False
                            break
                        f |= 1 << (2 * c + 1)
                if not ok:
                    continue
                if any(counts[g] == limits[g] for g in in_groups):
                    continue
                c_ = counts
                if in_groups:
                    c_ = tuple(n + (g in in_groups) for g, n in enumerate(counts))
                state = (k + 1, c_, f)
                nxt[state] = nxt.get(state, 0) + ways
        states = nxt
    return sum(states.values())


def _assignments(plan: _ModPlan) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Every valid variable assignment as (indices of the occupied slots in
    ``plan.ordered``, index of each one's candidate), ordered by number of
    modifications, then slots, then candidates: what
    ``itertools.combinations`` over the slots and ``product`` over their
    candidates give, which is how they are made when nothing can rule a
    combination out. With limits or a conflict (``plan.conflicts``), a
    depth-first walk refuses a choice the moment it breaks one, so the work
    is proportional to what is returned (leaving the remaining slots empty
    is valid, so every node of the walk is an assignment, except one with a
    guarded slot taken and its terminus still to be taken from a fixed
    cyclization or residue loss), and its result is sorted into the same
    order."""
    ordered, cands, limits, k_max = plan.ordered, plan.candidates, plan.limits, plan.k_max
    groups = plan.groups
    n = len(ordered)
    live, _term_of, _guard_of = _guarding(plan)
    if not limits and not live:
        sizes = [range(len(cands[slot])) for slot in ordered]
        for k in range(k_max + 1):
            for combo in itertools.combinations(range(n), k):
                for picks in itertools.product(*(sizes[i] for i in combo)):
                    yield combo, picks
        return
    index = {slot: i for i, slot in enumerate(ordered)}
    # Per conflict: its terminus's index (-1 where it offers no choice, so
    # that its fixed modification stays) and its guarded slots' indices.
    spans = [(index.get(c.term, -1), [index[g] for g in c.guarded if g in index], c) for c in live]
    used = [0] * len(limits)
    slots: list[int] = []
    picks_now: list[int] = []
    chosen: dict[int, str] = {}
    out: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []

    def holds(t: int, c: _Conflict) -> bool:
        """Whether the terminus holds a modification that takes the slots,
        left as it is now: its choice, or else its fixed one."""
        return chosen[t] in c.keys if t in chosen else c.fixed_in

    def walk(start: int) -> None:
        # Leaving the remaining slots empty: a terminus not chosen keeps its
        # fixed modification.
        if not any(holds(t, c) and any(g in chosen and c.takes(chosen[g]) for g in gs) for t, gs, c in spans):
            out.append((len(slots), tuple(slots), tuple(picks_now)))
        if len(slots) == k_max:
            return
        for i in range(start, n):
            for j, (key, _site) in enumerate(cands[ordered[i]]):
                # Refused the moment it cannot be undone: a terminus taking
                # filled slots, or a slot its terminus (chosen, or passed
                # over and so fixed) takes.
                if any(
                    (key in c.keys and any(g in chosen and c.takes(chosen[g]) for g in gs)) if i == t
                    else i in gs and c.takes(key) and (t in chosen or t < i) and holds(t, c)
                    for t, gs, c in spans
                ):
                    continue
                in_groups = groups[ordered[i]][j]
                if any(used[g] == limits[g] for g in in_groups):
                    continue
                for g in in_groups:
                    used[g] += 1
                slots.append(i)
                picks_now.append(j)
                chosen[i] = key
                walk(i + 1)
                del chosen[i]
                slots.pop()
                picks_now.pop()
                for g in in_groups:
                    used[g] -= 1

    walk(0)
    out.sort()
    for _k, combo, picks in out:
        yield combo, picks


@requires_canonical
def count_modforms(
    peptide: str,
    *,
    fixed: Mapping[str, str | Sequence[str]] | None = None,
    variable: Mapping[str, str | Sequence[str]] | None = None,
    max_variable: int = 3,
    vocab: ModVocab = UNIMOD,
    validate_specificity: bool = True,
    validate_alphabet: bool = True,
    context: SiteContext | None = None,
    max_per_mod: Mapping[str, int] | None = None,
    skip_unlicensed: bool = False,
    limit_groups: Sequence[tuple[str, Sequence[str], int]] | None = None,
    skip_placements: frozenset[tuple[str, str, str]] | None = None,
    min_remaining: int = 1,
) -> int:
    """How many forms :func:`enumerate_modforms` would return with these
    arguments, without building them (so a budget can be checked first).
    Polynomial in the number of sites: thirty methionines with oxidation
    variable count to 2**30 at once."""
    return _count_plans(
        _plan_modforms(
            peptide,
            fixed=fixed,
            variable=variable,
            max_variable=max_variable,
            vocab=vocab,
            validate_specificity=validate_specificity,
            validate_alphabet=validate_alphabet,
            context=context,
            max_per_mod=max_per_mod,
            skip_unlicensed=skip_unlicensed,
            limit_groups=limit_groups,
            skip_placements=skip_placements,
            min_remaining=min_remaining,
        )
    )


@requires_canonical
def enumerate_modforms(
    peptide: str,
    *,
    fixed: Mapping[str, str | Sequence[str]] | None = None,
    variable: Mapping[str, str | Sequence[str]] | None = None,
    max_variable: int = 3,
    max_forms: int | None = None,
    vocab: ModVocab = UNIMOD,
    validate_specificity: bool = True,
    validate_alphabet: bool = True,
    context: SiteContext | None = None,
    max_per_mod: Mapping[str, int] | None = None,
    skip_unlicensed: bool = False,
    return_origin: bool = False,
    limit_groups: Sequence[tuple[str, Sequence[str], int]] | None = None,
    skip_placements: frozenset[tuple[str, str, str]] | None = None,
    min_remaining: int = 1,
) -> list[Peptidoform] | list[tuple[Peptidoform, tuple[PlacedMod, ...]]]:
    """Enumerate the modified forms of one peptide.

    ``fixed`` mods are applied to **every** matching site and are not
    enumerated. ``variable`` mods are enumerated over all combinations of
    0..``max_variable`` simultaneously-modified sites. Both map a *site*
    — a residue letter, the ``N-term`` / ``C-term`` sentinels (the
    peptide's ends), or ``Protein N-term`` / ``Protein C-term`` (its ends
    only where they are its protein's, per ``context``) — to one mod key
    (``"UNIMOD:35"``) or several (``["UNIMOD:21", "UNIMOD:35"]``), the
    latter meaning "any one of these may occupy this site". A fixed site
    takes one modification, and beside it at most one isotopic
    substitution.

    A residue carries at most one chemical modification and at most one
    isotopic substitution (``Modification.is_isotopic_substitution``:
    SILAC lysine and arginine, which make the residue's own atoms heavier
    and leave its reactive groups free): ``fixed={"K": "UNIMOD:259"}`` with
    ``variable={"K": "UNIMOD:1"}`` gives heavy lysine and heavy acetylated
    lysine. On a slot carrying a fixed mod of its kind a variable mod is an
    alternative to it, replacing it in the forms that carry it, never
    stacked: ``fixed={"K": TMT}`` with ``variable={"K": acetyl}`` gives each
    lysine TMT-labelled or acetylated (until 2026-11-10 the variable mod was
    never applied there); two different fixed mods on one slot (an
    ``N-term`` and a ``Protein N-term`` rule at a protein's N-terminus)
    raise. An N-terminal
    cyclization of the first residue's side chain
    (:data:`SIDE_CHAIN_CYCLIZATIONS`) replaces that residue's chemical
    modification rather than adding to it. ``max_per_mod`` limits how many
    sites one variable key occupies in a form (``{"UNIMOD:21": 2}``),
    within the overall ``max_variable``; ``limit_groups`` limits a key at
    some of its sites only (``[("UNIMOD:35", ["W"], 1)]``: one oxidized
    tryptophan, any number of methionines), as one rule of a search space
    does. A placement counts toward every limit that covers it.
    ``skip_placements`` leaves out terminal placements, each a (mod key,
    ``N-term`` / ``C-term``, the residue there): a search space's that are no
    molecule (UNIMOD:1971 at a C-terminus beside aspartate). A residue loss
    (:data:`RESIDUE_LOSSES`) at a terminus takes its residue's
    modifications, chemical and isotopic, as a cyclization takes residue
    0's chemical one; it is placed only where ``min_remaining`` residues
    are left (both losses of a form included: where they would leave fewer,
    the N-terminal one excludes the C-terminal one, and a fixed C-terminal
    one stands only in the forms that keep the N-terminal residue).

    Returns forms ordered by increasing variable-mod count, the
    fixed-only form first. Mod keys are validated against ``vocab``, and
    against each mod's UNIMOD placements (shown and hidden) unless
    ``validate_specificity=False`` — the escape hatch for deliberately
    non-canonical placements. With ``skip_unlicensed=True`` a placement
    UNIMOD does not list is left out instead of raising, which is what
    applying one rule set across many peptides wants (pyro-Glu at the
    N-terminus where it starts with Q, and nowhere else). ``context``
    says where the peptide sits in its protein; without one, protein
    termini are neither offered (``Protein N-term`` sites raise) nor
    held against a placement.

    With ``return_origin=True`` each form comes with the
    :class:`PlacedMod` of every modification it carries, fixed and
    variable, in slot order, each with every site that reaches it.

    The work is proportional to the forms returned: a limit prunes a
    choice before it is extended. Raises ``ValueError`` if the
    enumeration would exceed ``max_forms`` (when set, counted first)
    rather than silently truncating, since a truncated set reads
    downstream as a complete one.
    """
    plans = _plan_modforms(
        peptide,
        fixed=fixed,
        variable=variable,
        max_variable=max_variable,
        vocab=vocab,
        validate_specificity=validate_specificity,
        validate_alphabet=validate_alphabet,
        context=context,
        max_per_mod=max_per_mod,
        skip_unlicensed=skip_unlicensed,
        limit_groups=limit_groups,
        skip_placements=skip_placements,
        min_remaining=min_remaining,
    )
    if max_forms is not None:
        total = _count_plans(plans)
        if total > max_forms:
            raise ValueError(
                f"{peptide} would yield {total} modforms, exceeding max_forms="
                f"{max_forms}; lower max_variable or narrow the variable mods"
            )

    length = len(peptide)
    forms: list = []
    for plan in plans:
        index = {slot: i for i, slot in enumerate(plan.ordered)}
        # each required group as the indices of its slots that may be filled
        required = [frozenset(index[g] for g in group if g in index) for group in plan.required]
        if any(not group for group in required):
            continue

        def entry(slot: _Slot, key: str, site: str, origin: ModOrigin) -> tuple:
            # (position, layer, tag, its PlacedMod, where it is listed, key)
            layer, pos = slot
            placed = PlacedMod(pos, key, origin, site, plan.reached.get((slot, key), (site,))) if return_origin else None
            return (pos, layer, _tagged(key), placed, (_place_order(pos, length), layer), key)

        entries = [[entry(slot, key, site, "variable") for key, site in plan.candidates[slot]] for slot in plan.ordered]
        fixed_entries = [entry(slot, key, site, "fixed") for slot, (key, site) in plan.fixed.items()]
        # One modification per position and nothing replaced: the common case,
        # built without sorting or merging.
        simple = all(layer == _CHEM for layer, _ in (*plan.fixed, *plan.candidates)) and not plan.conflicts
        fixed_res = {e[0]: (e[2],) for e in fixed_entries if isinstance(e[0], int)}
        fixed_n = tuple(e[2] for e in fixed_entries if e[0] == N_TERM)
        fixed_c = tuple(e[2] for e in fixed_entries if e[0] == C_TERM)
        by_listing = itemgetter(4)
        # A variable modification may stand in for a fixed one on its slot.
        replaces = any(slot in plan.fixed for slot in plan.candidates)
        fixed_all = fixed_entries

        for slot_index, picks in _assignments(plan):
            if required and not all(group & set(slot_index) for group in required):
                continue
            chosen = [entries[i][j] for i, j in zip(slot_index, picks, strict=True)]
            if replaces:
                taken = {(e[1], e[0]) for e in chosen}
                fixed_entries = [e for e in fixed_all if (e[1], e[0]) not in taken]
            if simple:
                residue_mods = dict(fixed_res)
                n_term, c_term = fixed_n, fixed_c
                for pos, _layer, t, _pm, _at, _key in chosen:
                    if pos == N_TERM:
                        n_term = (t,)
                    elif pos == C_TERM:
                        c_term = (t,)
                    else:
                        residue_mods[pos] = (t,)
                listed = sorted([*fixed_entries, *chosen], key=by_listing) if return_origin else ()
            else:
                here = [*fixed_entries, *chosen]
                for c in plan.conflicts:
                    if any((e[1], e[0]) == c.term and e[5] in c.keys for e in here):
                        # a cyclization takes residue 0's side chain and what was
                        # on it; a residue loss its residue and what was on it
                        here = [e for e in here if (e[1], e[0]) not in c.guarded or not c.takes(e[5])]
                listed = sorted(here, key=by_listing)
                at: dict[int | str, tuple[TaggedMod, ...]] = {}
                for e in listed:
                    at[e[0]] = (*at.get(e[0], ()), e[2])
                residue_mods = {pos: t for pos, t in at.items() if isinstance(pos, int)}
                n_term, c_term = at.get(N_TERM, ()), at.get(C_TERM, ())
            form = Peptidoform(
                sequence=peptide, residue_mods=residue_mods, n_term_mods=n_term, c_term_mods=c_term
            )
            if return_origin:
                forms.append((form, tuple(e[3] for e in listed)))
            else:
                forms.append(form)
    return forms


# ──────────────────────────────────────────────────────────────────────
# Peptide composition + mass
# ──────────────────────────────────────────────────────────────────────


_H2O: Composition = Composition.from_dict({"H": 2, "O": 1})

# CV-shorthand aliases per ProForma §4.2 — `U:35` is shorthand for
# `UNIMOD:35`. Used to resolve a ModRef into a vocab-lookup key.
_CV_ALIASES = {"U": "UNIMOD", "M": "MOD", "R": "RESID", "X": "XLMOD", "G": "GNO"}


def _modref_lookup_key(modref: ModRef) -> str:
    """Build a vocab-lookup key from a CV/name ModRef."""
    if modref.accession is not None:
        cv = modref.cv or "UNIMOD"  # bare accession assumed UNIMOD per spec
        cv = _CV_ALIASES.get(cv, cv)
        return f"{cv}:{modref.accession}"
    if modref.name is not None:
        return modref.name
    raise ValueError(f"ModRef has neither accession nor name: {modref!r}")


def _is_bare_mass_delta(modref: ModRef) -> bool:
    """True for ModRefs that carry only a mass delta (no CV / name /
    formula / glycan / INFO payload) — these can't be resolved to a
    composition and only contribute mass."""
    return (
        modref.mass_delta is not None
        and modref.accession is None
        and modref.name is None
        and modref.formula is None
        and modref.glycan is None
        and modref.cv != "INFO"
    )


def _modref_contribution(
    modref: ModRef,
    vocab: ModVocab,
    *,
    monoisotopic: bool,
) -> tuple[Composition, float]:
    """Resolve a ModRef into (composition_delta, extra_mass_from_override).

    - CV/name refs → vocab lookup; composition is the light-atom skeleton
      and any ``mass_override`` correction lands in ``extra_mass``.
    - Formula refs parse into Composition directly.
    - Bare mass-delta refs contribute mass only (zero composition delta).
    - INFO refs contribute nothing.
    - Glycan refs raise NotImplementedError.
    """
    if modref.cv == "INFO":
        return Composition.zeros(), 0.0
    if modref.formula is not None:
        return Composition.from_formula(modref.formula), 0.0
    if modref.accession is not None or modref.name is not None:
        mod = vocab.get(_modref_lookup_key(modref))
        extra = 0.0
        if mod.mass_override is not None and monoisotopic:
            extra = mod.mass_override - mod.delta_composition.mass
        return mod.delta_composition, extra
    if modref.glycan is not None:
        raise NotImplementedError(
            f"glycan-payload mods ({modref.glycan!r}) are not yet resolved "
            "to compositions; glycan dictionary support lands when a "
            "concrete consumer arrives"
        )
    if modref.mass_delta is not None:
        return Composition.zeros(), modref.mass_delta
    raise ValueError(f"empty ModRef: {modref!r}")


def _walk_modrefs(p: Peptidoform) -> Iterator[ModRef]:
    """Yield each ModRef contributing to composition/mass exactly once.

    Deduplicates by ``group_id`` — XL / ambiguity / branch groups share
    one chemical entity across all anchor positions, so the contribution
    counts once. Bare label references (``mod=None``) are skipped.

    An ambiguity group (any label but ``XL…`` and ``BRANCH``) whose
    modification is declared on more than one of its members raises
    ``ValueError``: whether it is one modification over several positions
    or several is not said, and since group labels are read in any case
    (2026-11-10) ``#G1`` and ``#g1`` are one group. Until 2026-11-11 the
    second declaration was dropped from the mass
    (``PEPT[Phospho#g1]S[#g1]IDEK[Phospho#G1]``: 1094.45, one phospho;
    review of 2026-11-10, B12). A cross-link or branch may carry its
    modification on both ends and counts it once, as before.

    Excludes ``fixed_mods`` because their location-rule expansion depends
    on per-residue overrides (handled separately at the call site).
    """
    seen: set[str] = set()

    def _maybe_yield(tm: TaggedMod) -> Iterator[ModRef]:
        if tm.mod is None:
            return
        if tm.group_id is not None:
            if tm.group_id in seen:
                label = tm.group_id.upper()
                if not (label.startswith("XL") or label == "BRANCH"):
                    raise ValueError(
                        f"ambiguity group #{tm.group_id} declares its modification on more than one "
                        "member, so whether it holds one modification or several is not said; write "
                        "the modification on one member and the bare label on the others"
                    )
                return
            seen.add(tm.group_id)
        yield tm.mod

    for tms in p.residue_mods.values():
        for tm in tms:
            yield from _maybe_yield(tm)
    for tm in p.n_term_mods:
        yield from _maybe_yield(tm)
    for tm in p.c_term_mods:
        yield from _maybe_yield(tm)
    for mref in p.labile_mods:
        yield mref
    for mref, count in p.unknown_pos_mods:
        for _ in range(count):
            yield mref
    for rng in p.ranges:
        yield from rng.mods


class ImpossibleCompositionError(ValueError):
    """A peptidoform whose modifications take more atoms off its chain (its
    residues and termini) than it holds: no molecule."""


def occupies_site(mods: Sequence[TaggedMod]) -> bool:
    """Whether a site's explicit modifications override a global fixed one
    there (ProForma §4.6.2): any modification but an ``INFO:`` note, which
    is no chemistry. Until 2026-12-25 a note did too, so
    ``<[Carbamidomethyl]@C>AC[INFO:note]DEK`` lost its carbamidomethyl
    (57.02 Da; Codex's third review of ladder-evidence §2, M17).

    A bare group label (``C[#g1]``) does not: it names another place the
    group's one modification may be, and holds none. The group's
    modification is counted where it is written, so the composition is that
    of the written placement, a molecule. Until the second Claude review of
    §2's fourth round the label occupied its site too, and
    ``<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1]PEK`` had no
    carbamidomethyl at all, a mass no placement gives (57.02 Da light)."""
    return any(tm.mod is not None and not (tm.mod.cv == "INFO" or tm.mod.info_text is not None) for tm in mods)


def fixed_mod_residue_indices(sequence: str, location: str, p: Peptidoform) -> list[int]:
    """The residue indices a global fixed modification's location rule
    (``<[Mod]@LOCATION>``) puts it on: every residue (``"*"``) or every
    residue of one letter (case-insensitive), less those whose explicit
    modifications override it (:func:`occupies_site`; ProForma §4.6.2).
    Empty for a terminal rule (``"N-term"`` / ``"C-term"``, see
    :func:`fixed_mod_on_terminal`); any other rule (``"N-term:K"``) is
    refused.

    The one rule for where a fixed modification lands: the masses and
    compositions here, the fragment ladders
    (``massspec.peptide.ions``) and the family keys
    (``massspec.library.families``) all call it. Until 2026-12-25 the
    ladders kept a copy in which an ``INFO:`` note still held its site, so
    ``<[Carbamidomethyl]@C>AC[INFO:note]DEK`` had a carbamidomethylated
    precursor and unmodified fragments (the Claude reviews of
    ladder-evidence §2's third fix round, F1)."""
    if location in ("N-term", "C-term"):
        return []
    occupied = {i for i, mods in p.residue_mods.items() if occupies_site(mods)}
    if location == "*":
        return [i for i in range(len(sequence)) if i not in occupied]
    if len(location) == 1 and location.isalpha():
        site = location.upper()
        return [i for i, r in enumerate(sequence) if r.upper() == site and i not in occupied]
    raise ValueError(f"unsupported fixed-mod location: {location!r}")


def fixed_mod_on_terminal(location: str, p: Peptidoform) -> bool:
    """Whether a global fixed modification of a terminal rule
    (``"N-term"`` / ``"C-term"``) lands on its terminus: unless the
    terminus's explicit modifications override it (:func:`occupies_site`)."""
    if location == "N-term":
        return not occupies_site(p.n_term_mods)
    if location == "C-term":
        return not occupies_site(p.c_term_mods)
    raise ValueError(f"not a terminal fixed-mod location: {location!r}")


def _count_fixed_mod_locations(seq: str, loc: str, p: Peptidoform) -> int:
    """Number of sites a fixed-mod location rule puts its modification on
    (:func:`fixed_mod_residue_indices`, :func:`fixed_mod_on_terminal`)."""
    if loc in ("N-term", "C-term"):
        return int(fixed_mod_on_terminal(loc, p))
    return len(fixed_mod_residue_indices(seq, loc, p))


def refuse_impossible_composition(
    peptidoform: Peptidoform,
    *,
    vocab: ModVocab = UNIMOD,
    taken_of: Callable[[ModRef], np.ndarray | None] | None = None,
    where: str = "",
    memo: dict | None = None,
) -> None:
    """Raises :class:`ImpossibleCompositionError` where a peptidoform's
    modifications take more atoms off its chain than it holds: no molecule.

    Atoms taken are each modification's :func:`taken_atoms` (what its
    composition removes, the light atoms an isotopic substitution makes
    heavy, and the heavy atoms it removes; atoms another modification adds
    are never there to take), compared with what holds them, its *site*:

    - an interior residue, against the modifications written on it and the
      fixed ones that land there (:func:`fixed_mod_residue_indices`): two
      Cys->Dha on one cysteine of ``ACCDEK`` take two sulfurs off a residue
      holding one, though the chain holds two;
    - the N-terminal group (the first residue and the N-terminus's ``H``)
      and the C-terminal group (the last residue and the ``OH``), each
      against the modifications on the residue and on its terminus,
      wherever they are written: ``PEPTIDEGG[UNIMOD:822]`` and
      ``PEPTIDEGG-[UNIMOD:822]`` are one molecule (Gly-loss+Amide takes a
      C-terminal glycine's two oxygens, one of them the terminus's). Until
      the third Claude review of ladder-evidence §2 a terminal residue's own
      modifications were judged against the residue alone, and the first
      spelling was refused (science F1);
    - an ambiguity group's modification, against each member's site with
      what is placed there: refused only where no member can hold it
      (``T[Cys->Dha#g1]K[#g1]MDEK``: neither member holds a sulfur); a
      cross-link's or branch's, against its members' sites pooled;
    - a range's, against its residues' sites pooled (``(AA)[Formula:S-1]CDEK``
      is refused);
    - an unknown position's or a labile one's, as a group over every site
      of the chain: refused where no site can hold it
      (``[Formula:O-4]?GGGGK``, as ``G[Formula:O-4#g1]G[#g1]G[#g1]G[#g1]K[#g1]``
      is; until the fourth Claude review of §2 only the chain judged it, and
      the first was accepted, science F4);
    - the whole chain (its residues and termini) against every
      modification, where one that takes atoms has no single site: a
      group's, a range's, an unknown position's or a labile one. Where every
      one has a site, the checks above imply it: the sites are disjoint and
      make up the chain. Until the third Claude review of §2 a group or
      range was judged against the chain only (boundaries F3, science F6).

    A cross-link's or branch's modification written on both its ends counts
    once, as in the masses (:func:`_walk_modrefs`); until the fourth Claude
    review of §2 it was taken twice (boundaries F3).

    A residue a residue loss removes (:data:`RESIDUE_LOSSES`, at its
    terminus or written on the residue) takes its modifications with it
    (PI, 2026-12-26), so a form that writes one there, or whose fixed
    declaration lands there, is refused: ``[UNIMOD:765]-M[UNIMOD:35]PEPTIDEK``
    is no molecule but PEPTIDEK's, under another name. Until the fourth
    Claude review of §2 only a modification taking atoms was refused there,
    and SILAC lysine with Lys-loss kept the lysine's heavy atoms in its mass
    (boundaries F5).

    Heavy atoms are held where a global isotope label (``<15N>``) makes the
    chain's atoms of that element heavy, and where a modification on the
    site adds them; an unlabelled chain holds none, so ``UNIMOD:1419``
    (Loss of ammonia (15N)) is refused on it, and so are six 13C on a
    glycine and two 13C6 labels on one lysine (science F5).

    The one check for every mass, composition and label computation
    (``_batched``), the fragment ladders (``massspec.peptide.ions``) and the
    family keys (``massspec.library.families``). ``taken_of`` gives a
    modification's :func:`taken_atoms` (by default read from ``vocab``);
    ``where`` is added to the message (a batch names the row); ``memo``, one
    dict for a batch of one vocabulary, keeps each site's verdict.

    Refuses, as the masses do, a peptidoform of several chains
    (``NotImplementedError``), a modification index out of range
    (``IndexError``) and a glycan (``NotImplementedError``)."""
    _check_peptidoform(peptidoform, "composition", vocab, labels=False)
    _residue_index_check(peptidoform)
    if taken_of is None:
        found: dict[ModRef, np.ndarray | None] = {}

        def taken_of(modref: ModRef) -> np.ndarray | None:
            if modref not in found:
                found[modref] = taken_atoms(modref, vocab)
            return found[modref]

    if memo is None:
        memo = {}
    sequence = peptidoform.sequence
    if not sequence or not set(sequence) <= _AA_LETTERS:
        return  # no residues, or not canonical: refused where the alphabet is checked
    last = len(sequence) - 1

    def site_of(i: int | str) -> int | str:
        """A residue index or terminus → its site: "t" for a one-residue
        chain, "n" / "c" for a terminal group, the index for an interior
        residue."""
        if last == 0:
            return "t"
        if i in ("N-term", 0):
            return "n"
        if i in ("C-term", last):
            return "c"
        return i

    placed: dict[int | str, list[ModRef]] = {}  # site → modifications on it
    on_residue: dict[int, list[ModRef]] = {}  # residue → modifications written or fixed there
    groups: dict[str, list] = {}  # group id → [members' sites, its modifications]
    pools: list[tuple[tuple[int | str, ...], list[ModRef]]] = []  # ranges
    loose: list[ModRef] = []  # labile and unknown-position
    takes = False

    def note(m: ModRef) -> np.ndarray | None:
        nonlocal takes
        vec = taken_of(m)
        if vec is not None and not takes and (vec < 0).any():
            takes = True
        return vec

    def tagged(where_: int | str, tms: Sequence[TaggedMod]) -> None:
        for tm in tms:
            if tm.group_id is not None:
                gid = tm.group_id.lower()
                entry = groups.setdefault(gid, [[], []])
                site = site_of(where_)
                if site not in entry[0]:
                    entry[0].append(site)
                if tm.mod is not None and note(tm.mod) is not None:
                    # a cross-link's or branch's, written on both ends, is one
                    if not ((gid.startswith("xl") or gid == "branch") and entry[1]):
                        entry[1].append(tm.mod)
            elif tm.mod is not None:
                if isinstance(where_, int) and tm.mod.cv != "INFO":
                    on_residue.setdefault(where_, []).append(tm.mod)
                if note(tm.mod) is not None:
                    placed.setdefault(site_of(where_), []).append(tm.mod)

    for i, tms in peptidoform.residue_mods.items():
        tagged(i, tms)
    tagged("N-term", peptidoform.n_term_mods)
    tagged("C-term", peptidoform.c_term_mods)
    for rng in peptidoform.ranges:
        mods = [m for m in rng.mods if note(m) is not None]
        if mods:
            pools.append((tuple(dict.fromkeys(site_of(i) for i in range(rng.start, rng.end + 1))), mods))
    for m in peptidoform.labile_mods:
        if note(m) is not None:
            loose.append(m)
    for m, count in peptidoform.unknown_pos_mods:
        if note(m) is not None:
            loose.extend([m] * count)
    for modref, locations in peptidoform.fixed_mods:
        if note(modref) is None:
            continue
        for loc in locations:
            if loc in ("N-term", "C-term"):
                if fixed_mod_on_terminal(loc, peptidoform):
                    placed.setdefault(site_of(loc), []).append(modref)
            else:
                for i in fixed_mod_residue_indices(sequence, loc, peptidoform):
                    placed.setdefault(site_of(i), []).append(modref)
    if not takes:
        return  # nothing is taken off (a residue loss takes atoms)
    _refuse_on_removed_residue(peptidoform, on_residue, vocab, where)

    labels = tuple(sorted(peptidoform.global_isotopes))
    labelled = _labelled_mask(labels)
    residue_comp, h2o = _residue_matrix()
    n_hold, c_hold = _terminal_holds()

    def letters(site: int | str) -> str:
        return sequence if site == "t" else sequence[0] if site == "n" else sequence[last] if site == "c" else sequence[site]

    def hold(site: int | str) -> np.ndarray:
        if site == "t":
            counts = residue_comp[_RESIDUE_INDEX[ord(sequence[0])]] + h2o
        elif site == "n":
            counts = residue_comp[_RESIDUE_INDEX[ord(sequence[0])]] + n_hold
        elif site == "c":
            counts = residue_comp[_RESIDUE_INDEX[ord(sequence[last])]] + c_hold
        else:
            counts = residue_comp[_RESIDUE_INDEX[ord(sequence[site])]]
        return _hold_vector(counts, labelled)

    def verdict(key: tuple, holds: Callable[[], np.ndarray], mods: Sequence[ModRef]) -> list[str] | None:
        key = (*key, labels)
        if key not in memo:
            total = holds() + sum(taken_of(m) for m in mods)  # type: ignore[misc]
            memo[key] = _short_elements(total)
        return memo[key]

    def refuse(bad: list[str] | None, what: str) -> None:
        if bad:
            raise ImpossibleCompositionError(
                f"{format_proforma(peptidoform)}{where} takes more {bad} off {what} than it holds"
            )

    def name(site: int | str) -> str:
        if site == "t":
            return f"residue {sequence[0]}1 and its termini"
        if site == "n":
            return f"residue {sequence[0]}1 and its N-terminus"
        if site == "c":
            return f"residue {sequence[last]}{last + 1} and its C-terminus"
        return f"residue {sequence[site]}{site + 1}"

    def site_key(site: int | str, mods: Sequence[ModRef]) -> tuple:
        kind = site if isinstance(site, str) else "r"
        return ("site", kind, letters(site), tuple(mods))

    for site in sorted(placed, key=str):
        mods = placed[site]
        if any((taken_of(m) < 0).any() for m in mods):  # type: ignore[operator]
            refuse(verdict(site_key(site, mods), lambda s=site: hold(s), mods), name(site))

    unplaced = bool(pools or loose)
    every_site: list[int | str] = ["t"] if last == 0 else ["n", *range(1, last), "c"]
    for m in dict.fromkeys(loose):
        if not (taken_of(m) < 0).any():  # type: ignore[operator]
            continue
        bad = None
        for s in every_site:
            on = [*placed.get(s, ()), m]
            bad = verdict(site_key(s, on), lambda s=s: hold(s), on)
            if not bad:
                break
        refuse(bad, "every site of its chain")
    for gid, (sites, mods) in sorted(groups.items()):
        if not any((taken_of(m) < 0).any() for m in mods):  # type: ignore[operator]
            continue
        unplaced = True
        if gid.startswith("xl") or gid == "branch":
            pooled = tuple(sorted(sites, key=str))
            on = [m for s in pooled for m in placed.get(s, ())] + mods
            key = ("pool", tuple(site_key(s, placed.get(s, ())) for s in pooled), tuple(mods))
            refuse(verdict(key, lambda p=pooled: sum(hold(s) for s in p), on), f"its group #{gid}'s sites")
            continue
        bad: list[str] | None = None
        for s in sites:
            on = [*placed.get(s, ()), *mods]
            bad = verdict(site_key(s, on), lambda s=s: hold(s), on)
            if not bad:
                break
        refuse(bad, f"every site of its group #{gid}")
    for sites, mods in pools:
        on = [m for s in sites for m in placed.get(s, ())] + mods
        key = ("pool", tuple(site_key(s, placed.get(s, ())) for s in sites), tuple(mods))
        refuse(verdict(key, lambda p=sites: sum(hold(s) for s in p), on), "its range's residues")

    if unplaced:
        every = [m for mods in placed.values() for m in mods]
        every += [m for _sites, mods in groups.values() for m in mods]
        every += [m for _sites, mods in pools for m in mods] + loose

        def chain() -> np.ndarray:
            residues = _RESIDUE_INDEX[np.frombuffer(sequence.encode("latin-1"), dtype=np.uint8)]
            return _hold_vector(residue_comp[residues].sum(axis=0) + h2o, labelled)

        refuse(verdict(("chain", sequence, tuple(every)), chain, every), "its chain")


def _is_residue_loss(m: ModRef, vocab: ModVocab) -> bool:
    if m.cv == "INFO" or m.formula is not None or (m.accession is None and m.name is None):
        return False
    try:
        return vocab.get(_modref_lookup_key(m)).id in RESIDUE_LOSSES
    except KeyError:
        return False


def removed_residues(peptidoform: Peptidoform, vocab: ModVocab = UNIMOD) -> dict[int, ModRef]:
    """The residues a residue loss (:data:`RESIDUE_LOSSES`) removes, each
    with the loss that removes it: the loss at the residue's terminus
    (written there, or a fixed declaration that lands there,
    :func:`fixed_mod_on_terminal`) or on the residue itself (written there,
    or a fixed declaration of a residue that lands there,
    :func:`fixed_mod_residue_indices`). A group's loss is not counted. Until the fifth Claude review of §2 a
    fixed declaration was not, and ``<[UNIMOD:765]@N-term>M[Oxidation]…``
    had a mass 15.995 Da above the molecule with the methionine gone
    (boundaries F2)."""
    sequence = peptidoform.sequence
    last = len(sequence) - 1
    removed: dict[int, ModRef] = {}
    for tm in peptidoform.n_term_mods:
        if tm.mod is not None and tm.group_id is None and _is_residue_loss(tm.mod, vocab):
            removed.setdefault(0, tm.mod)
    for tm in peptidoform.c_term_mods:
        if tm.mod is not None and tm.group_id is None and _is_residue_loss(tm.mod, vocab):
            removed.setdefault(last, tm.mod)
    for modref, locations in peptidoform.fixed_mods:
        if not _is_residue_loss(modref, vocab):
            continue
        for loc in locations:
            if loc in ("N-term", "C-term"):
                if fixed_mod_on_terminal(loc, peptidoform):
                    removed.setdefault(0 if loc == "N-term" else last, modref)
            else:
                # A fixed declaration on a residue (``<[UNIMOD:765]@M>``)
                # removes each residue it lands on, as one written there
                # does (the sixth Claude review of §2, boundaries F2: until
                # then ``<[UNIMOD:765]@M>M`` was water, accepted).
                for i in fixed_mod_residue_indices(sequence, loc, peptidoform):
                    removed.setdefault(i, modref)
    for i, tms in peptidoform.residue_mods.items():
        for tm in tms:
            if tm.mod is not None and tm.group_id is None and _is_residue_loss(tm.mod, vocab):
                removed.setdefault(i, tm.mod)
    return removed


def dead_bonds(length: int, removed: Iterable[int]) -> tuple[int, ...]:
    """The bonds of a chain of ``length`` residues that give no fragment when
    the residues ``removed`` (:func:`removed_residues`) are gone: bond ``j``
    (between residues ``j`` and ``j + 1``, the 0-based index the ladders
    use) gives one only if residue ``j`` remains, so that its N-terminal
    fragment holds a residue its neighbour's does not, and a residue after
    it remains, so that its C-terminal fragment holds one. Until the sixth
    Claude review of §2 only the terminal bonds beside a terminal loss were
    dead, and ``PEPM[UNIMOD:765]TIDEK`` gave b3 and b4 at one m/z (science
    F5)."""
    gone = set(removed)
    if not gone:
        return ()
    out = []
    last_kept = max((i for i in range(length) if i not in gone), default=-1)
    for j in range(length - 1):
        if j in gone or last_kept <= j:
            out.append(j)
    return tuple(out)


def _refuse_on_removed_residue(
    peptidoform: Peptidoform, on_residue: Mapping[int, Sequence[ModRef]], vocab: ModVocab, where: str
) -> None:
    """Refuses a form with a modification on a residue a residue loss
    removes (:func:`removed_residues`): the modifications written there,
    and a fixed declaration's that lands there
    (:func:`fixed_mod_residue_indices`). A second loss there is the atom
    check's (two lysines off one). And a form whose every residue is
    removed: no peptide (``[UNIMOD:765]-M`` is water; the fifth Claude
    review of §2, science F3 and F7)."""
    sequence = peptidoform.sequence
    removed = removed_residues(peptidoform, vocab)
    if not removed:
        return
    for i, by in sorted(removed.items()):
        others = [m for m in on_residue.get(i, ()) if not _is_residue_loss(m, vocab)]
        for modref, locations in peptidoform.fixed_mods:
            if _is_residue_loss(modref, vocab):
                continue  # a second loss there is the atom check's
            if any(loc not in ("N-term", "C-term") and i in fixed_mod_residue_indices(sequence, loc, peptidoform)
                   for loc in locations):  # fmt: skip
                others.append(modref)
        if others:
            names = ", ".join(format_proforma(Peptidoform("A", residue_mods={0: (TaggedMod(mod=m),)}))[2:-1]
                              for m in others)  # fmt: skip
            raise ImpossibleCompositionError(
                f"{format_proforma(peptidoform)}{where} puts [{names}] on residue {sequence[i]}{i + 1}, which "
                f"{_modref_lookup_key(by)} ({vocab.get(_modref_lookup_key(by)).name}) removes: a removed residue "
                "takes its modifications with it, so write the form without them"
            )
    if len(removed) >= len(sequence):
        raise ImpossibleCompositionError(
            f"{format_proforma(peptidoform)}{where}: residue losses remove every residue "
            f"({', '.join(sorted({_modref_lookup_key(m) for m in removed.values()}))}), so no peptide is left"
        )


def taken_atoms(modref: ModRef, vocab: ModVocab = UNIMOD) -> np.ndarray | None:
    """What a modification takes off its site, and the heavy atoms it puts
    there, as one (3E,) int64 vector over the elements: the negative counts
    of its composition (atoms it removes, any isotope); the light atoms it
    makes heavy, negated (an isotopic substitution, SILAC's 13C6, takes six
    light carbons); and the heavy atoms it adds (positive) or removes
    (negative: UNIMOD:1419 removes a 15N). None where it does none of these
    (:func:`refuse_impossible_composition`). A modification's composition
    counts heavy atoms under their element (the light-atom skeleton,
    :func:`_modref_contribution`), so without the second and third parts a
    13C6 label took nothing and two of them fitted one lysine (the third
    Claude review of ladder-evidence §2, science F5).

    A label combined with chemistry (UNIMOD's ``Label:13C(9)+Phospho``,
    ``Label:13C(6)+Acetyl``: a ``Label:`` alias over a skeleton that is not
    empty) makes heavy the light atoms its formula takes, those of its heavy
    atoms its skeleton does not add (UNIMOD's light count, where negative):
    nine light carbons for ``Label:13C(9)+Phospho``. Until the fourth Claude
    review of §2 such a label took none, and nine 13C on a glycine were
    accepted (science F3). Since the fifth, the light atoms it makes heavy
    are its label part's (:func:`_label_part`): six carbons for
    ``Label:13C(6)+Acetyl``, the lysine's, its acetyl's two being light
    (science F2); where it has none, those of its heavy atoms its skeleton
    does not add."""
    d_comp, _ = _modref_contribution(modref, vocab, monoisotopic=True)
    n = len(ELEMENTS)
    counts = d_comp.counts.numpy()
    out = np.zeros(3 * n, dtype=np.int64)
    out[:n] = np.minimum(counts, 0)
    if not (modref.cv == "INFO" or modref.formula is not None or (modref.accession is None and modref.name is None)):
        mod = vocab.get(_modref_lookup_key(modref))
        labels = _is_label_mod(mod)
        part = _label_part(mod) if labels and not mod.is_isotopic_substitution else None
        for label, count in mod.heavy_atoms.items():
            e = ELEMENTS.index(parse_isotope_label(label)[1])
            count = int(count)
            if count > 0 and labels:
                if part is not None:
                    # the residue's light atoms its label part makes heavy
                    out[n + e] -= min(part.get(ELEMENTS.symbols[e], 0), count)
                else:
                    # light atoms of the residue made heavy: those its skeleton does not add
                    out[n + e] -= max(0, count - max(int(counts[e]), 0))
            out[2 * n + e] += count
    return out if out.any() else None


#: ``Label:`` combinations whose heavy atoms are the chemistry's own, not
#: the residue's: UNIMOD:923, ``Label:13C(4)15N(2)+GG``, whose label part is
#: exactly the diglycine's four carbons and two nitrogens (no lysine
#: isotopologue in use is 13C(4)15N(2)), so heavy ubiquitin's remnant on a
#: light lysine: chemistry carrying isotopes of its own, as TMT does, and
#: never a label (:func:`_is_label_mod`). UNIMOD's classification says what
#: a modification is for, not where its atoms are. Decision 91 (the ninth
#: Claude review of §2) read it as a label by its classification, which
#: put its heavy atoms on the lysine and refused PEPK[UNIMOD:259]
#: [UNIMOD:923]R; the tenth reverted it (science F6): 753.419376 again.
_HEAVY_CHEMISTRY = frozenset({"UNIMOD:923"})


def _is_label_mod(mod) -> bool:
    """Whether a modification is an isotope label of its residue: an
    isotopic substitution, or a ``Label:`` combination whose label part is
    the residue's (not :data:`_HEAVY_CHEMISTRY`)."""
    return mod.is_isotopic_substitution or (
        mod.id not in _HEAVY_CHEMISTRY and any(a.startswith("Label:") for a in mod.aliases)
    )


_LABEL_PART = regex.compile(r"(\d+)([A-Z][a-z]?)\((\d+)\)")


@functools.cache
def _label_part_of(mod_id: str, alias: str) -> tuple[tuple[str, int], ...] | None:
    head = alias[len("Label:") :].split("+", 1)[0]
    found = _LABEL_PART.findall(head)
    if not found or "".join(f"{m}{e}({c})" for m, e, c in found) != head:
        return None
    out: dict[str, int] = {}
    for _mass, symbol, count in found:
        out[symbol] = out.get(symbol, 0) + int(count)
    return tuple(sorted(out.items()))


def _label_part(mod) -> dict[str, int] | None:
    """The atoms of its residue a ``Label:`` combination makes heavy, by
    element symbol, read from the label part of its title (``Label:13C(6)``
    of ``Label:13C(6)+Acetyl``: SILAC lysine K6, then acetylated): the
    chemistry's atoms are light, or carry isotopes of their own
    (``+Methyl:2H(3)13C(1)``, ``+TMT6plex``). None where it has no such
    title, or its heavy atoms are the chemistry's (:data:`_HEAVY_CHEMISTRY`;
    since the tenth Claude review of §2 the search space reads it so too).
    Until the fifth Claude review of §2 the heavy atoms its skeleton did
    not add were taken as the residue's (four carbons for
    ``Label:13C(6)+Acetyl``, whose acetyl adds two), so its two spellings
    (``K[UNIMOD:835]``, ``K[Label:13C(6)][Acetyl]``) differed in mass beside
    a removal, and two of it fitted one lysine (science F2)."""
    if mod.id in _HEAVY_CHEMISTRY:
        return None
    for alias in mod.aliases:
        if alias.startswith("Label:") and "+" in alias:
            found = _label_part_of(mod.id, alias)
            if found is not None:
                return dict(found)
    return None


def _hold_vector(counts: np.ndarray, labelled: np.ndarray) -> np.ndarray:
    """A site's atoms (E,) as :func:`taken_atoms` reads them: every atom,
    its light atoms and its heavy ones (those of the elements a global
    isotope label makes heavy)."""
    return np.concatenate([counts, counts * (1 - labelled), counts * labelled])


@functools.cache
def _labelled_mask(labels: tuple[str, ...]) -> np.ndarray:
    """(E,) int64: 1 for the elements ``labels`` (``("13C",)``) make heavy."""
    mask = np.zeros(len(ELEMENTS), dtype=np.int64)
    for label in labels:
        mask[ELEMENTS.index(parse_isotope_label(label)[1])] = 1
    return mask


def _short_elements(total: np.ndarray) -> list[str] | None:
    """The elements a (3E,) balance is short of (heavy and light ones named
    so), or None for none."""
    n = len(ELEMENTS)
    short = np.flatnonzero(total < 0)
    if not len(short):
        return None
    out: list[str] = []
    for k in short:
        symbol = ELEMENTS.symbols[int(k) % n]
        part = int(k) // n
        name = symbol if part == 0 else f"light {symbol}" if part == 1 else f"heavy {symbol}"
        if name not in out:
            out.append(name)
    return out


_GLYCINE_HOLD: np.ndarray | None = None


def fits_every_site(taken: np.ndarray) -> bool:
    """Whether atoms taken (an (E,) int64 of a peptidoform's modifications'
    negative counts, all of them) fit what a glycine holds, which every
    site holds at least (every residue holds a glycine's atoms or more, and
    a terminal group, a pool and the chain more again): then no site can be
    short of them, wherever they are, and
    :func:`refuse_impossible_composition` need not run. Its only caller is a
    batch's fast path, for the rows (one deamidation, one pyro-Glu) that are
    most of a search space (the third Claude review of §2, science F3)."""
    global _GLYCINE_HOLD
    if _GLYCINE_HOLD is None:
        residue_comp, _ = _residue_matrix()
        _GLYCINE_HOLD = residue_comp[_RESIDUE_INDEX[ord("G")]]
    return bool((taken[: len(_GLYCINE_HOLD)] + _GLYCINE_HOLD >= 0).all())


def _taken_counts(counts: np.ndarray) -> np.ndarray | None:
    """A modification's negative counts, (E,) int64, or None where it takes
    nothing: what it takes off the chain, as the labelled compositions
    count it."""
    taken = np.minimum(counts, 0).astype(np.int64)
    return taken if taken.any() else None


_TERMINAL_HOLDS: tuple[np.ndarray, np.ndarray] | None = None


def _terminal_holds() -> tuple[np.ndarray, np.ndarray]:
    """The atoms of the N-terminus (``H``) and the C-terminus (``OH``)."""
    global _TERMINAL_HOLDS
    if _TERMINAL_HOLDS is None:
        _, h2o = _residue_matrix()
        n_hold, c_hold = np.zeros_like(h2o), np.zeros_like(h2o)
        n_hold[ELEMENTS.index("H")] = 1
        c_hold[ELEMENTS.index("H")] = 1
        c_hold[ELEMENTS.index("O")] = 1
        _TERMINAL_HOLDS = n_hold, c_hold
    return _TERMINAL_HOLDS


def _residue_index_check(p: Peptidoform) -> None:
    n = len(p.sequence)
    for pos in p.residue_mods:
        if not 0 <= pos < n:
            raise IndexError(
                f"modification index {pos} out of range for length-{n} peptide"
            )


# ── batched composition and mass ──────────────────────────────────────
#
# One implementation, batched: the single-peptidoform functions below are
# its one-item case. A residue's composition is counted, not added one
# residue at a time (the old loop did one torch add per residue, ~100 us a
# peptide), and each distinct ModRef is resolved once per call. The mass is
# ``batched_mass`` of the composition plus the Python-float corrections in
# the order the scalar code made them, so the result is the same bits.

_AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
_AA_LETTERS = frozenset(_AA_ORDER)
_RESIDUE_INDEX = np.full(256, -1, dtype=np.int64)
for _i, _aa in enumerate(_AA_ORDER):
    _RESIDUE_INDEX[ord(_aa)] = _i
del _i, _aa
_RESIDUE_COMPOSITIONS: np.ndarray | None = None
_H2O_COUNTS: np.ndarray | None = None


def _residue_matrix() -> tuple[np.ndarray, np.ndarray]:
    """(20, E) int64 compositions of the canonical residues and H2O's (E,)
    counts, built once."""
    global _RESIDUE_COMPOSITIONS, _H2O_COUNTS
    if _RESIDUE_COMPOSITIONS is None:
        assert AA.compositions is not None  # canonical alphabet always carries them
        _RESIDUE_COMPOSITIONS = np.stack(
            [AA.compositions[aa].counts.numpy().astype(np.int64) for aa in _AA_ORDER]
        )
        _H2O_COUNTS = _H2O.counts.numpy().astype(np.int64)
    assert _H2O_COUNTS is not None
    return _RESIDUE_COMPOSITIONS, _H2O_COUNTS


def _int32_counts(counts: np.ndarray, what: str) -> np.ndarray:
    """``counts`` (int64, summed over a peptidoform's residues and
    modifications) as the int32 the tensors hold, refused where a sum does
    not fit: a bound on each modification's count bounds no peptide's sum,
    and two modifications of 1.2·10⁹ ¹³C each were counted as
    −1,894,967,296 (the eighth Claude review of ladder-evidence §1.3,
    G5)."""
    if counts.size and (int(counts.max()) > _INT32_MAX or int(counts.min()) < -_INT32_MAX - 1):
        raise ValueError(f"a peptidoform's {what} does not fit an int32 ({int(np.abs(counts).max())} atoms of one element)")
    return counts.astype(np.int32)


_INT32_MAX = 2**31 - 1


def _check_peptidoform(peptidoform: Peptidoform, what: str, vocab: ModVocab = UNIMOD, *, labels: bool = True) -> None:
    if isinstance(peptidoform, MultiPeptidoform):
        plural = "compositions" if what == "composition" else "masses"
        raise NotImplementedError(
            f"joint multi-chain {what} is not yet supported; iterate "
            f"peptidoform.chains for per-chain {plural}"
        )
    if labels and getattr(peptidoform, "global_isotopes", ()):
        check_global_isotopes(peptidoform.global_isotopes)
        _refuse_label_with_heavy_modification(peptidoform, vocab)


def _refuse_label_with_heavy_modification(peptidoform: Peptidoform, vocab: ModVocab, *, memo: dict | None = None) -> None:
    """A global isotope label with a modification that makes the residue's
    own atoms heavy is refused: an isotopic substitution (SILAC,
    ``Modification.is_isotopic_substitution``) or a combination of one with
    another modification (UNIMOD's ``Label:...+GG``, ``Label:...+Acetyl``,
    ...). Which atoms the label covers and which the modification makes
    heavy is not settled there: ``<13C>`` with 13C6 lysine shifted the
    lysine's carbons twice in the mass, and a combined modification's
    formula does not say which of its heavy atoms are the residue's (review
    of 2026-11-11). Isotope labelling with SILAC is not in use yet; the
    search space refuses the combination too. A modification whose heavy
    atoms are its own added atoms (TMT) is fine: a label never covers them.

    The one rule for the masses, the fragment ladders
    (``massspec.peptide.ions``) and the families' labelled pass; ``memo``
    (one dict for a batch of one vocabulary) keeps each modification's
    answer. Until the fourth Claude review of ladder-evidence §2 only the
    masses called it (science F7, boundaries F7)."""
    fixed = (modref for modref, _ in getattr(peptidoform, "fixed_mods", ()))
    for modref in (*_walk_modrefs(peptidoform), *fixed):
        if memo is not None and memo.get(modref) is False:
            continue
        if modref.cv == "INFO" or modref.formula is not None or (modref.accession is None and modref.name is None):
            continue
        try:
            mod = vocab.get(_modref_lookup_key(modref))
        except KeyError:
            continue  # the walk refuses an unknown key itself
        labels = bool(mod.heavy_atoms) and _is_label_mod(mod)
        if memo is not None:
            memo[modref] = labels
        if labels:
            raise ValueError(
                f"a global isotope label ({', '.join(peptidoform.global_isotopes)}) with {mod.id} "
                f"({mod.aliases[0] if mod.aliases else mod.name}), which makes the residue's own atoms heavy, "
                "is not supported: both would claim the same atoms"
            )


def _batched(
    peptidoforms: Sequence[Peptidoform],
    vocab: ModVocab,
    *,
    monoisotopic: bool,
    for_mass: bool,
    labelled: bool = False,
    heavy: np.ndarray | None = None,
    substituted: np.ndarray | None = None,
    lost: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float], np.ndarray | None]:
    """(N, E) int64 compositions; per peptidoform, the mass the composition
    does not carry (``mass_override`` corrections and bare mass deltas),
    accumulated in the scalar code's order; and with ``labelled``, the
    (N, E) atoms a global isotope label covers (:func:`labelled_compositions`).
    ``heavy``, an (N, E) int64 array of zeros, is filled in the same walk
    with the heavy atoms modifications name (:func:`heavy_atom_compositions`),
    and ``substituted`` (with ``heavy``) with those of them that are the
    residue's own atoms: the heavy atoms of isotopic substitutions
    (``Modification.is_isotopic_substitution``: SILAC), part of the chain.
    ``lost``, an (N, E) int64 array of zeros, is filled with the heavy atoms
    modifications remove (UNIMOD:1419's 15N), which their mass prices.

    Where a site's modifications remove more atoms of an element than it
    holds light, an isotope label of the residue having made the rest heavy,
    the excess is removed heavy (:func:`_heavy_excess`): ornithine from
    heavy arginine (``R[Label:13C(6)15N(4)][UNIMOD:372]``) keeps five 13C
    and two 15N, and its mass is 2.997 Da below what it was until the fourth
    Claude review of ladder-evidence §2 (science F2); its heavy atoms
    (``heavy``, ``substituted``) are those left."""
    what = "mass" if for_mass else "composition"
    n = len(peptidoforms)
    seqs: list[str] = []
    for pf in peptidoforms:
        _check_peptidoform(pf, what, vocab)
        seqs.append(pf.sequence)
    residue_comp, h2o = _residue_matrix()
    joined = "".join(seqs)
    residues = _RESIDUE_INDEX[np.frombuffer(joined.encode("latin-1", "replace"), dtype=np.uint8)]
    if (residues < 0).any():
        lengths = np.fromiter((len(q) for q in seqs), dtype=np.int64, count=n)
        first = int(np.flatnonzero(residues < 0)[0])
        validate(seqs[int(np.searchsorted(np.cumsum(lengths), first, side="right"))], AA)  # raises
    if n == 1:
        counts = np.bincount(residues, minlength=20).reshape(1, 20)
    else:
        lengths = np.fromiter((len(q) for q in seqs), dtype=np.int64, count=n)
        form = np.repeat(np.arange(n, dtype=np.int64), lengths)
        counts = np.bincount(form * 20 + residues, minlength=n * 20).reshape(n, 20)
    comp = counts @ residue_comp
    comp += h2o
    # The chain (residues and termini) before any modification: what a
    # global isotope label covers, less what modifications take off it.
    chain = comp.copy() if labelled else None

    _Resolved = tuple[np.ndarray, float, np.ndarray | None, bool, np.ndarray | None, bool, bool, bool,
                      np.ndarray | None, np.ndarray | None]  # fmt: skip
    resolved: dict[ModRef, _Resolved] = {}
    extra = [0.0] * n
    ne = len(ELEMENTS)

    def resolve(modref: ModRef) -> _Resolved:
        hit = resolved.get(modref)
        if hit is None:
            d_comp, d_mass = _modref_contribution(modref, vocab, monoisotopic=monoisotopic)
            atoms, own = _modref_heavy_atoms(modref, vocab) if heavy is not None else (None, False)
            counts = d_comp.counts.numpy()  # int32 view
            # Whether it takes light or heavy atoms of an isotope (an
            # isotopic substitution, a heavy atom's loss): the fast path
            # below sees elements only. Whether it makes light atoms heavy
            # (a label), and the heavy atoms it removes.
            isotopic = labels = False
            gone = None
            if _names_heavy_atoms(modref, vocab):
                vec = taken_of(modref)
                isotopic = vec is not None and bool((vec[ne:] < 0).any())
                labels = vec is not None and bool((vec[ne : 2 * ne] < 0).any())
                if vec is not None and (vec[2 * ne :] < 0).any():
                    gone = -np.minimum(vec[2 * ne :], 0)
            removed = _taken_counts(counts)
            # whether what it takes, alone, fits any site (the fast path)
            fits = removed is None or fits_every_site(removed)
            hit = resolved[modref] = (counts, d_mass, atoms, own, removed, isotopic, fits, labels, gone,
                                      _chain_taken(modref, counts, removed, vocab) if chain is not None else removed)  # fmt: skip
        return hit

    found: dict[ModRef, np.ndarray | None] = {}

    def taken_of(modref: ModRef) -> np.ndarray | None:
        if modref not in found:
            found[modref] = taken_atoms(modref, vocab)
        return found[modref]

    verdicts: dict = {}  # refuse_impossible_composition's, for this batch
    experimental = False  # a label's path taken (PI, 2026-12-26)

    for i, pf in enumerate(peptidoforms):
        if pf.global_isotopes:
            experimental = True
        _residue_index_check(pf)
        if not (pf.residue_mods or pf.n_term_mods or pf.c_term_mods or pf.labile_mods
                or pf.unknown_pos_mods or pf.ranges or pf.fixed_mods):
            continue
        row = comp[i]
        taken = None  # what modifications take off the chain
        off = None  # of them, the chain's atoms (a residue loss's whole residue)
        taking = 0  # how many modifications take atoms
        fits = True  # whether each of them, alone, fits any site
        isotopic = False  # a modification takes light or heavy atoms of an isotope
        labelling = False  # a modification makes light atoms heavy
        acc = 0.0
        for modref in _walk_modrefs(pf):
            if not for_mass and _is_bare_mass_delta(modref):
                raise ValueError(
                    f"cannot derive composition from bare mass-delta ModRef "
                    f"({modref.mass_delta:+f}) — peptide_mass accepts mass-only "
                    "mods, but peptide_composition needs a UNIMOD/name/formula "
                    "payload to determine element counts"
                )
            d_comp, d_mass, h, own, removed, iso, alone, lab, gone, chain_off = resolve(modref)
            row += d_comp
            acc += d_mass
            isotopic |= iso
            labelling |= lab
            if gone is not None and lost is not None:
                lost[i] += gone
            if removed is not None:
                taken = removed.copy() if taken is None else taken + removed
                taking += 1
                fits &= alone
            if chain_off is not None:
                off = chain_off.copy() if off is None else off + chain_off
            if h is not None:
                heavy[i] += h  # type: ignore[index]
                if own and substituted is not None:
                    substituted[i] += h
        for modref, locations in pf.fixed_mods:
            d_comp, d_mass, h, own, removed, iso, alone, lab, gone, chain_off = resolve(modref)
            for loc in locations:
                count = _count_fixed_mod_locations(pf.sequence, loc, pf)
                if count and not for_mass and _is_bare_mass_delta(modref):
                    # Refused as an explicit one is: until Codex's review of
                    # ladder-evidence §1.3 a fixed mass alone that applied
                    # (<[+57]@C>PEPCIDEK) added its mass and no atoms, so
                    # the composition was the unmodified peptide's.
                    raise ValueError(
                        f"cannot derive composition from bare mass-delta fixed modification "
                        f"({modref.mass_delta:+f}) applied to {pf.sequence!r}: a composition needs a "
                        "UNIMOD/name/formula payload to determine element counts"
                    )
                if count:
                    isotopic |= iso
                    labelling |= lab
                    if gone is not None and lost is not None:
                        lost[i] += gone * count
                    row += d_comp * count
                    acc += d_mass * count
                    if removed is not None:
                        taken = removed * count if taken is None else taken + removed * count
                        taking += count
                        fits &= alone
                    if chain_off is not None:
                        off = chain_off * count if off is None else off + chain_off * count
                    if h is not None:
                        heavy[i] += h * count
                        if own and substituted is not None:
                            substituted[i] += h * count
        if isotopic or (taking == 1 and not fits) or (taking > 1 and not fits_every_site(taken)):
            # Atoms taken off: refused where they are more than the chain,
            # a residue or a terminus holds (refuse_impossible_composition),
            # for every mass and composition, so that they, the ladders and
            # the family keys agree; until 2026-12-25 only the families
            # refused it, and a mass of a chain with -1 sulfur was given
            # (the Claude review of ladder-evidence §2's third fix round,
            # science F4). A row whose atoms taken, all of them, fit any
            # site (fits_every_site: one deamidation, one pyro-Glu) is not
            # judged site by site: none can be short (the third Claude
            # review of §2, science F3).
            refuse_impossible_composition(pf, vocab=vocab, taken_of=taken_of, where=f" (item {i})", memo=verdicts)
        if labelling:
            experimental = True
            if taken is not None:
                # A removal from a residue a label made heavy takes heavy atoms.
                for excess, delta in _heavy_excess(pf, vocab, taken_of).values():
                    acc += delta
                    if heavy is not None:
                        heavy[i] -= excess
                        if substituted is not None:
                            substituted[i] -= excess
        if chain is not None and off is not None:
            chain[i] += off
        extra[i] = acc
    if experimental:
        warn_experimental("peptide masses and compositions", "a global isotope label or an isotope-label modification")
    return comp, extra, chain


def _chain_taken(modref: ModRef, counts: np.ndarray, removed: np.ndarray | None, vocab: ModVocab) -> np.ndarray | None:
    """What a modification takes off the chain, (E,) int64 (≤ 0), or None:
    its negative counts, or for a residue loss (:data:`RESIDUE_LOSS_RESIDUE`)
    its residue whole and the negative counts of what it adds beside
    (766's acetyl adds two carbons, which a global label does not cover).
    Until the fifth Claude review of §2 a loss that adds chemistry took its
    net counts, so ``<13C>[UNIMOD:766]-MPEPTIDEK`` kept two of the
    methionine's labelled carbons, 2.007 Da above ``<13C>[Acetyl]-PEPTIDEK``,
    the same molecule (boundaries F4)."""
    if removed is None or modref.cv == "INFO" or modref.formula is not None or (
        modref.accession is None and modref.name is None
    ):
        return removed
    try:
        mod_id = vocab.get(_modref_lookup_key(modref)).id
    except KeyError:
        return removed
    residue = RESIDUE_LOSS_RESIDUE.get(mod_id)
    if residue is None:
        return removed
    residue_comp, _ = _residue_matrix()
    whole = residue_comp[_RESIDUE_INDEX[ord(residue)]].astype(np.int64) - _loss_keeps(mod_id)
    off = -whole + np.minimum(counts.astype(np.int64) + whole, 0)
    return off if off.any() else None


#: Atoms of its residue a residue loss leaves on the chain: UNIMOD:822's
#: glycine leaves its nitrogen, the amide's (``-NH-CH2-CO-OH`` becomes
#: ``-NH2``). Until the sixth Claude review of §2 the glycine was taken
#: whole and a light nitrogen added back, so ``<15N>PEPTIDEG-[822]`` was
#: 0.997 Da light (805.355 against 806.352; science F1).
_LOSS_KEEPS: Mapping[str, Mapping[str, int]] = {"UNIMOD:822": {"N": 1}}


@functools.cache
def _loss_keeps(mod_id: str) -> np.ndarray:
    out = np.zeros(len(ELEMENTS), dtype=np.int64)
    for symbol, count in _LOSS_KEEPS.get(mod_id, {}).items():
        out[ELEMENTS.index(symbol)] = count
    return out


#: The label paths warned about in this process (:func:`warn_experimental`).
_EXPERIMENTAL_WARNED: set[str] = set()


def warn_experimental(what: str, path: str) -> None:
    """Warns, once a process for each ``what``, that ``what`` took a label's
    path (``path``): SILAC and other label-specific behaviour is
    experimental, with no labelled test data to evaluate it (PI,
    2026-12-26). :class:`~constellation.core.warnings.ExperimentalWarning`."""
    if what in _EXPERIMENTAL_WARNED:
        return
    _EXPERIMENTAL_WARNED.add(what)
    import warnings

    from constellation.core.warnings import ExperimentalWarning

    warnings.warn(f"EXPERIMENTAL; needs SILAC test data: {what} took {path}, which no labelled test data has "
                  "evaluated", ExperimentalWarning, stacklevel=3)  # fmt: skip


def _heavy_excess(
    peptidoform: Peptidoform, vocab: ModVocab, taken_of: Callable[[ModRef], np.ndarray | None]
) -> dict[int, tuple[np.ndarray, float]]:
    """Per residue (a terminal residue with its terminus, as one site), the
    atoms its modifications remove heavy, and the mass that takes off at
    light prices: what they remove of an element past the residue's light
    atoms of it, an isotope label of the residue (SILAC's; a ``Label:``
    combination's) having made the rest heavy. Where they remove fewer, the
    light ones (:func:`taken_atoms`' second part). The heavy atoms a
    modification names in its removal (UNIMOD:1419's 15N) come off those a
    label made heavy, at no further mass (their mass prices them): the
    atoms returned count them, the mass does not. Only a modification
    with a site of its own (written on a residue or a terminus, or a fixed
    declaration's) is counted; a group's, a range's, an unknown position's
    and a labile one's are not."""
    sequence = peptidoform.sequence
    last = len(sequence) - 1
    on: dict[int, list[ModRef]] = {}
    for i, tms in peptidoform.residue_mods.items():
        on.setdefault(i, []).extend(tm.mod for tm in tms if tm.mod is not None and tm.group_id is None)
    on.setdefault(0, []).extend(tm.mod for tm in peptidoform.n_term_mods if tm.mod is not None and tm.group_id is None)
    on.setdefault(last, []).extend(tm.mod for tm in peptidoform.c_term_mods if tm.mod is not None and tm.group_id is None)
    for modref, locations in peptidoform.fixed_mods:
        for loc in locations:
            if loc in ("N-term", "C-term"):
                if fixed_mod_on_terminal(loc, peptidoform):
                    on[0 if loc == "N-term" else last].append(modref)
            else:
                for i in fixed_mod_residue_indices(sequence, loc, peptidoform):
                    on.setdefault(i, []).append(modref)
    n = len(ELEMENTS)
    residue_comp, _ = _residue_matrix()
    n_hold, c_hold = _terminal_holds()
    out: dict[int, tuple[np.ndarray, float]] = {}
    for i, mods in sorted(on.items()):
        vecs = [(m, v) for m in mods if (v := taken_of(m)) is not None]
        if not vecs:
            continue
        total = sum(v for _, v in vecs)
        made = -total[n : 2 * n]
        # A heavy atom a modification names in its removal (UNIMOD:1419's
        # 15N) is taken from those a label made heavy, and its mass prices
        # it heavy already: it is no element removal past the light atoms,
        # which until the fifth Claude review of §2 priced it heavy a second
        # time, 0.997 Da light (science F1).
        explicit = sum(-np.minimum(v[2 * n :], 0) for _, v in vecs)
        removed = -total[:n] - explicit
        if not (made.any() and (removed.any() or explicit.any())):
            continue
        named = np.minimum(explicit, made)
        hold = residue_comp[_RESIDUE_INDEX[ord(sequence[i])]].copy()
        if i == 0:
            hold += n_hold
        if i == last:
            hold += c_hold
        excess = np.clip(removed - np.maximum(hold - made, 0), 0, made - named)
        if not (excess.any() or named.any()):
            continue
        isotope: dict[int, str] = {}
        for m, _ in vecs:
            if m.cv == "INFO" or m.formula is not None or (m.accession is None and m.name is None):
                continue
            for label, count in vocab.get(_modref_lookup_key(m)).heavy_atoms.items():
                if int(count) > 0:
                    isotope.setdefault(ELEMENTS.index(parse_isotope_label(label)[1]), label)
        delta = 0.0
        for e in np.flatnonzero(excess):
            mass_n, sym = parse_isotope_label(isotope[int(e)])
            elem = ELEMENTS[sym]
            delta -= int(excess[e]) * (elem.isotope_mass(mass_n) - elem.monoisotopic_mass)
        out[i] = ((excess + named).astype(np.int64), delta)
    return out


def _names_heavy_atoms(modref: ModRef, vocab: ModVocab) -> bool:
    """Whether a modification names heavy atoms (``Modification.heavy_atoms``)."""
    if modref.cv == "INFO" or modref.formula is not None or (modref.accession is None and modref.name is None):
        return False
    return bool(vocab.get(_modref_lookup_key(modref)).heavy_atoms)


def _modref_heavy_atoms(modref: ModRef, vocab: ModVocab) -> tuple[np.ndarray | None, bool]:
    """The heavy atoms a modification names (``Modification.heavy_atoms``),
    counted under each light element, those it adds only; None for none (a
    formula, a mass, a modification without heavy atoms). And whether they
    are the residue's own atoms made heavy (an isotopic substitution: SILAC)
    rather than atoms the modification adds (TMT's)."""
    if modref.cv == "INFO" or modref.formula is not None or (modref.accession is None and modref.name is None):
        return None, False
    mod = vocab.get(_modref_lookup_key(modref))
    atoms = mod.heavy_atoms
    if not atoms:
        return None, False
    out = np.zeros(len(ELEMENTS), dtype=np.int64)
    for label, count in atoms.items():
        if int(count) > 0:
            out[ELEMENTS.index(parse_isotope_label(label)[1])] += int(count)
    return (out, mod.is_isotopic_substitution) if out.any() else (None, False)


@requires_canonical
def peptide_compositions(
    peptidoforms: Sequence[Peptidoform],
    *,
    vocab: ModVocab = UNIMOD,
) -> torch.Tensor:
    """The compositions of many peptidoforms at once: an ``(N, E)`` int32
    tensor, row ``i`` being ``peptide_composition(peptidoforms[i]).counts``
    (same rules, same errors)."""
    comp, _, _ = _batched(peptidoforms, vocab, monoisotopic=True, for_mass=False)
    return torch.from_numpy(_int32_counts(comp, "composition"))


@requires_canonical
def labelled_compositions(
    peptidoforms: Sequence[Peptidoform],
    *,
    vocab: ModVocab = UNIMOD,
) -> torch.Tensor:
    """The atoms each peptidoform's global isotope labels cover: an
    ``(N, E)`` int32 tensor holding, for every element a label of that
    peptidoform names (``<13C>`` → C), how many of its atoms are the
    label's isotope; zero elsewhere, and zero for a peptidoform with no
    global label.

    A global label (ProForma 2.0 §4.6.1, "13C on all residues") covers the
    peptide chain, its residues and termini. A modification's own atoms
    are natural (an atom with no isotope stated takes the natural
    distribution, Formula Rule 3): carbamidomethyl from light
    iodoacetamide on a ¹³C/¹⁵N-labelled protein adds two ¹²C and one
    ¹⁴N. Atoms a modification removes come off the labelled chain
    (deamidation and pyro-Glu lose a ¹⁵N). A PTM made in vivo from
    labelled metabolites is therefore computed light; write its heavy
    atoms explicitly (a formula with isotopes) to say otherwise.
    """
    comp, _, chain = _batched(peptidoforms, vocab, monoisotopic=True, for_mass=True, labelled=True)
    assert chain is not None
    out = np.zeros_like(comp)
    for i, pf in enumerate(peptidoforms):
        for label in pf.global_isotopes:
            _, sym = parse_isotope_label(label)
            e = ELEMENTS.index(sym)
            out[i, e] = chain[i, e]
    return torch.from_numpy(_int32_counts(out, "atom count"))


@requires_canonical
def heavy_atom_compositions(
    peptidoforms: Sequence[Peptidoform],
    *,
    vocab: ModVocab = UNIMOD,
) -> torch.Tensor:
    """The atoms each peptidoform's modifications make fixed heavy isotopes:
    an ``(N, E)`` int32 tensor counting, under each light element, the heavy
    atoms its modifications' formulas name (``Modification.heavy_atoms``:
    SILAC's ¹³C₆¹⁵N₂ is 6 C and 2 N, TMT's ¹³C₄¹⁵N 4 C and 1 N), each
    modification as often as it is placed. Those atoms are counted in
    :func:`peptide_composition` under their light element and carry their
    mass through ``mass_override``; they are one isotope each, so an isotope
    envelope distributes only the rest. A modification that removes heavy
    atoms (a negative count) adds none here: it can only take them off a
    labelled chain, which :func:`labelled_compositions` already accounts for.

    Until 2026-11-11 nothing said which atoms these were, and the MS1
    envelope gave them natural variance: M+0's share 7-9 % low, M+2's
    11-16 % high on SILAC and TMT peptides (review of 2026-11-10, C8)."""
    out = np.zeros((len(peptidoforms), len(ELEMENTS)), dtype=np.int64)
    _batched(peptidoforms, vocab, monoisotopic=True, for_mass=True, heavy=out)
    return torch.from_numpy(_int32_counts(out, "atom count"))


@requires_canonical
def natural_abundance_compositions(
    peptidoforms: Sequence[Peptidoform],
    *,
    vocab: ModVocab = UNIMOD,
    clamp: bool = True,
) -> torch.Tensor:
    """The atoms of each peptidoform whose isotopes follow natural
    abundance: an ``(N, E)`` int32 tensor, its composition
    (:func:`peptide_compositions`, same rules and errors) less the atoms
    that are one isotope each, each atom once: those a global label covers
    (:func:`labelled_compositions`, the chain's atoms of its element) and
    the heavy atoms its modifications name (:func:`heavy_atom_compositions`)
    that the label does not cover. What an isotope envelope distributes;
    the others carry only mass. One walk of the modifications for all.

    An isotopic substitution's heavy atoms (SILAC's) are its residue's own,
    so of an element a global label names they are among the chain's atoms
    the label covers already; the heavy atoms a modification adds (TMT's)
    are not. Until 2026-11-11 a substitution's atoms of a labelled element
    were taken off twice, and the clamp at zero took the deficit from atoms
    that are natural: ``<13C>`` with SILAC lysine lost carbamidomethyl's two
    carbons (Codex review of the scorer). The clamp stays for a substitution
    placed on a residue that lacks the atoms it names; with ``clamp=False``
    the counts are returned as they are, negative there, so that a caller
    can tell such a peptidoform (the fragment envelope's units,
    ``massspec.peptide.envelope.unbinnable``)."""
    labelled = any(getattr(pf, "global_isotopes", ()) for pf in peptidoforms)
    heavy = np.zeros((len(peptidoforms), len(ELEMENTS)), dtype=np.int64)
    substituted = np.zeros_like(heavy) if labelled else None
    comp, _, chain = _batched(peptidoforms, vocab, monoisotopic=True, for_mass=False, labelled=labelled, heavy=heavy,
                              substituted=substituted)  # fmt: skip
    fixed = heavy
    if labelled:
        assert chain is not None and substituted is not None
        for i, pf in enumerate(peptidoforms):
            for e in {ELEMENTS.index(parse_isotope_label(label)[1]) for label in pf.global_isotopes}:
                # The chain's atoms of e, of which a substitution's are in ``heavy`` already.
                fixed[i, e] += chain[i, e] - substituted[i, e]
    natural = comp - fixed
    return torch.from_numpy(_int32_counts(np.maximum(natural, 0) if clamp else natural, "atom count"))


def _masses(peptidoforms: Sequence[Peptidoform], vocab: ModVocab, monoisotopic: bool) -> np.ndarray:
    labelled = any(getattr(pf, "global_isotopes", ()) for pf in peptidoforms)
    lost = np.zeros((len(peptidoforms), len(ELEMENTS)), dtype=np.int64) if labelled else None
    comp, extra, chain = _batched(
        peptidoforms, vocab, monoisotopic=monoisotopic, for_mass=True, labelled=labelled, lost=lost
    )
    if monoisotopic:
        # The reduction Composition.mass and batched_mass make (counts as
        # float64 times the element masses, summed by torch), so the same bits.
        base = (torch.from_numpy(comp.astype(np.float64)) * ELEMENTS.mass_tensor).sum(dim=-1).numpy()
    else:
        # Composition.average_mass sums element by element in Python; kept
        # as it is so an average mass is the same bits too (a rare path).
        rows = torch.from_numpy(comp.astype(np.int32))
        base = np.array([Composition(row).average_mass for row in rows], dtype=np.float64)
    for i, pf in enumerate(peptidoforms):
        if not pf.global_isotopes:
            continue
        if not monoisotopic:
            raise ValueError(
                "global isotope labels are only meaningful in monoisotopic "
                "mode — pass monoisotopic=True or strip global_isotopes"
            )
        acc = extra[i]
        assert chain is not None
        assert lost is not None
        for label in pf.global_isotopes:
            mass_n, sym = parse_isotope_label(label)
            # the chain's atoms of the element (labelled_compositions), and
            # the heavy ones a modification removes, whose mass prices them
            # heavy already (UNIMOD:1419's 15N): until the fourth Claude
            # review of ladder-evidence §2 those were taken off twice, and
            # <15N>[UNIMOD:1419]-GG was 0.997 Da light (boundaries F2,
            # science F1)
            e = ELEMENTS.index(sym)
            atom_count = int(chain[i, e]) + int(lost[i, e])
            if atom_count == 0:
                continue
            elem = ELEMENTS[sym]
            acc += (elem.isotope_mass(mass_n) - elem.monoisotopic_mass) * atom_count
        extra[i] = acc
    return base + np.asarray(extra, dtype=np.float64)


@requires_canonical
def peptide_masses(
    peptidoforms: Sequence[Peptidoform],
    *,
    monoisotopic: bool = True,
    vocab: ModVocab = UNIMOD,
) -> torch.Tensor:
    """The masses of many peptidoforms at once: an ``(N,)`` float64 tensor,
    element ``i`` being ``peptide_mass(peptidoforms[i])`` to the bit (same
    rules, same errors)."""
    return torch.from_numpy(_masses(peptidoforms, vocab, monoisotopic))


@requires_canonical
def peptide_composition(
    peptidoform: Peptidoform,
    *,
    vocab: ModVocab = UNIMOD,
) -> Composition:
    """Sum residue compositions + terminal H₂O + every modification's
    composition delta into a single ``Composition``.

    Modification handling:

    - Residue mods, terminal mods, labile mods, unknown-position mods
      (multiplied by their count), range mods, and fixed mods all
      contribute their ``delta_composition``.
    - Cross-link / ambiguity / branch groups (TaggedMod ``group_id``)
      contribute exactly once across all anchor positions — the chemistry
      is shared between participants. An ambiguity group declaring its
      modification on more than one member raises ``ValueError``.
    - Heavy-isotope modifications (``mass_override``) contribute the
      *light-atom skeleton*; ``peptide_mass`` resolves the canonical mass.
    - Global isotope labels (``<13C>``, ``<15N>``, ...) contribute zero
      composition; they shift mass only and are handled in ``peptide_mass``.

    Raises:

    - ``KeyError`` for residues outside canonical AA or unknown vocab keys.
    - ``ValueError`` for ModRefs that carry only a bare mass delta (no
      composition info available — call ``peptide_mass`` instead).
    - ``IndexError`` for residue-mod positions outside the sequence.
    - ``NotImplementedError`` for ``MultiPeptidoform`` inputs (iterate
      ``.chains`` for per-chain compositions) and for glycan-payload mods.

    The one-item case of :func:`peptide_compositions`.
    """
    comp, _, _ = _batched([peptidoform], vocab, monoisotopic=True, for_mass=False)
    return Composition(torch.from_numpy(_int32_counts(comp[0], "composition")))


@requires_canonical
def peptide_mass(
    peptidoform: Peptidoform,
    *,
    monoisotopic: bool = True,
    vocab: ModVocab = UNIMOD,
) -> float:
    """Monoisotopic (default) or standard-weight mass of a peptidoform.

    Aggregates: residue + terminal-water masses + every modification's
    canonical mass contribution + global-isotope label corrections. A
    global label covers the chain's atoms, not those a modification adds
    (:func:`labelled_compositions`): ``<13C><15N>AC[UNIMOD:4]DEK`` is a
    labelled peptide alkylated with light iodoacetamide.

    Heavy-isotope modifications (``mass_override``) and global isotope
    labels (``<13C>``) only adjust the result in ``monoisotopic=True``
    mode — average-mass calculations operate on standard atomic weights,
    where these distinctions are not meaningful.

    The one-item case of :func:`peptide_masses`; for many peptidoforms call
    that, about ten times faster per peptidoform.
    """
    return float(_masses([peptidoform], vocab, monoisotopic)[0])


@requires_canonical
def protein_composition(seq: str) -> Composition:
    """Unmodified peptide composition — equivalent to
    ``peptide_composition(Peptidoform(sequence=seq))`` but documents
    intent for whole-protein callers."""
    return peptide_composition(Peptidoform(sequence=seq))


__all__ = [
    "Protease",
    "ProteaseRegistry",
    "PROTEASES",
    "Peptide",
    "cleave",
    "cleave_sites",
    "enumerate_modforms",
    "count_modforms",
    "ImpossibleCompositionError",
    "refuse_impossible_composition",
    "fits_every_site",
    "taken_atoms",
    "fixed_mod_on_terminal",
    "fixed_mod_residue_indices",
    "occupies_site",
    "N_TERM",
    "C_TERM",
    "PROTEIN_N_TERM",
    "PROTEIN_C_TERM",
    "PlacedMod",
    "SiteContext",
    "TERMINUS_KINDS",
    "peptide_composition",
    "peptide_compositions",
    "SIDE_CHAIN_CYCLIZATIONS",
    "heavy_atom_compositions",
    "labelled_compositions",
    "natural_abundance_compositions",
    "peptide_mass",
    "peptide_masses",
    "protein_composition",
]
