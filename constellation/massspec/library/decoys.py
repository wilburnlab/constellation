"""Decoys for a search space: an engine several methods pass through.

A decoy is a sequence that should not be in the sample, made to look
like the targets so that whatever a scorer finds for decoys says what it
finds by chance. The methods (``DECOY_METHODS``):

``reverse-interior`` (the default)
    EncyclopeDIA's rule: the first and last residue stay, the residues
    between are reversed (``PeptideUtils`` in EncyclopeDIA 6.9.23; see
    ``docs/plans/search-space.md``, "Decoys", which also records where this
    package departs from it: I and L are two residues). Keeping both
    termini keeps a tryptic peptide tryptic and its N-terminal chemistry.
``shuffle-interior``
    The same termini kept, the interior shuffled, seeded by the target, so
    that a set is the same every time and several sets differ: the way to
    grow a decoy database past one decoy per target, for entrapment.
``reverse-c-fixed``
    The classic pseudo-reverse: everything but the C-terminal residue
    reversed. For comparison. A sequence with an N-terminal modification
    tied to its first residue (a side-chain ring, or any modification UNIMOD
    places at an N-terminus only on a residue) keeps that residue first too.
``reverse-protein``
    Whole protein sequences reversed before digestion, as FragPipe-style
    analyses do; the decoy proteins are then digested and modified like
    the targets. For comparison: their peptides do not share the targets'
    masses or lengths.

The three peptide-level methods permute a target peptidoform's residues
with :func:`~constellation.core.sequence.proforma.permute_peptidoform`,
so each residue keeps its modifications, terminal modifications and
isotope labels stay, and the decoy has the target's composition: the same
precursor m/z, the same isolation windows, the same MS1 channels. What
differs is the fragments.

A decoy must not be a target. A candidate whose sequence is a target's
(or a decoy already made in the same build) gives way to the next one.
I and L are two residues here (PI, 2026-12-28): they give different
fragment ions and retention times, and decoys are judged by a predictor's
spectra and retention times, so an I/L twin of a target is a decoy like any
other. EncyclopeDIA makes I and L equal in this test; this departs from it
(ladder-evidence §2, decision 117). Two exceptions, both decoy making's
alone (PI, 2026-12-28, decision 123), use a sequence's I/L class (its
sequence with every I written L), which nothing else in the package does:

- **A decoy is never its own target's I/L twin.** Reversing VALYIAR's
  interior gives VAIYLAR, whose precursor and every b/y ion are the
  target's: such a candidate is a collision and gives way, as a target's
  sequence does.
- **I/L-twin targets get I/L-twin decoys.** The targets of one class are
  settled together, with one residue order for them all, the first that
  every member can take; so twins' decoys are twins, as their targets are
  each other's identity competitors. Where no order suits every member
  (one member's candidate is taken), each takes the first of the class's
  orders it can, and the class is counted (``n_il_split``).

After a collision come, after a method's own candidate, terminal-preserving
shuffles seeded by the class's first sequence (in sorted order; a target
with no twin, by its own); if none qualifies, the target goes without a
decoy in that set and is counted. Seeding by sequence, not by row, and
settling the classes in sorted order (so that, when two propose the same
decoy, which keeps it is decided the same way every time) make a set
independent of the order targets come in, and give all modified forms of
one peptide the same decoy sequence.

A set is a method, a seed and an index: index 0 is the set that competes
with the targets, 1 and up are extra sets (entrapment). Every decoy
records its set (``PEPTIDE_TABLE.decoy_set``) and its target
(``decoy_of``).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from constellation.core.chem.modifications import TERMINI, UNIMOD
from constellation.core.sequence.proforma import Peptidoform, TaggedMod, permute_peptidoform
from constellation.core.sequence.protein import SIDE_CHAIN_CYCLIZATIONS


def _ring_key(tagged: TaggedMod) -> str | None:
    """A terminal modification's UNIMOD key, as SIDE_CHAIN_CYCLIZATIONS holds them."""
    mod = tagged.mod
    if mod is None or mod.accession is None:
        return None
    return f"{mod.cv or 'UNIMOD'}:{mod.accession}"


_N_TERM_POSITIONS = ("Any N-term", "Protein N-term")


@functools.cache
def _residue_specific_n_term(key: str) -> bool:
    """Whether UNIMOD places the modification ``key`` at an N-terminus only
    on a residue: it has an N-terminal placement (``Any N-term`` /
    ``Protein N-term``), and every one names a residue site, none the
    ``N-term`` site itself. Such a modification is the first residue's
    chemistry (UNIMOD:385, ammonia loss: Any N-term on C, Protein N-term on
    S and T), so it cannot move to another residue. False for a key UNIMOD
    does not hold."""
    if not key.startswith("UNIMOD:") or key not in UNIMOD:
        return False
    placements = [s for s in UNIMOD[key].all_specificities if s.position in _N_TERM_POSITIONS]
    return bool(placements) and all(s.site not in TERMINI for s in placements)


def _anchors_first_residue(tagged: TaggedMod) -> bool:
    """Whether an N-terminal modification holds the first residue in place:
    a side-chain cyclization (:data:`SIDE_CHAIN_CYCLIZATIONS`) or any other
    residue-specific N-terminal modification. One with no accession, or not
    UNIMOD's, does not."""
    key = _ring_key(tagged)
    return key is not None and (key in SIDE_CHAIN_CYCLIZATIONS or _residue_specific_n_term(key))


__all__ = [
    "DECOY_METHODS",
    "DEFAULT_DECOY_METHOD",
    "DecoyMethod",
    "DecoySet",
    "PeptideDecoys",
    "il_class",
    "peptide_decoys",
    "reverse_protein",
]

DecoyLevel = Literal["peptide", "protein"]

#: Shuffles tried, after a method's own candidate, before a target goes
#: without a decoy.
MAX_ATTEMPTS = 10


def _rng(sequence: str, set_index: int, seed: int, attempt: int) -> np.random.Generator:
    from constellation.massspec.library.ids import content_id

    return np.random.default_rng(content_id(f"{sequence}|{set_index}|{seed}|{attempt}"))


def _interior_shuffle(n: int, rng: np.random.Generator) -> list[int]:
    if n < 3:
        return list(range(n))
    return [0, *(1 + rng.permutation(n - 2)).tolist(), n - 1]


def _reverse_interior(n: int) -> list[int]:
    if n < 3:
        return list(range(n))
    return [0, *range(n - 2, 0, -1), n - 1]


def _reverse_c_fixed(n: int) -> list[int]:
    if n < 2:
        return list(range(n))
    return [*range(n - 2, -1, -1), n - 1]


def _with_fallback(first: Callable[[int], list[int]] | None):
    def orders(sequence: str, set_index: int, seed: int, keep_first: bool = False) -> Iterator[list[int]]:
        n = len(sequence)
        if first is not None:
            order = first(n)
            if keep_first and order and order[0] != 0:
                # An N-terminal modification is tied to the first residue (a
                # side-chain ring, pyro-Glu from Q or E; ammonia loss from
                # C): it cannot move, or the decoy would carry the
                # modification on a residue that cannot make it.
                order = _reverse_interior(n)
            yield order
        for attempt in range(MAX_ATTEMPTS):
            yield _interior_shuffle(n, _rng(sequence, set_index, seed, attempt))

    return orders


@dataclass(frozen=True, slots=True)
class DecoyMethod:
    """A way of making decoys. Peptide-level methods give, per target
    sequence, the residue orders to try in turn (``orders``)."""

    name: str
    level: DecoyLevel
    description: str
    orders: Callable[[str, int, int], Iterator[list[int]]] | None = None
    #: Its decoys depend on the set's index and seed: only such a method can
    #: make a second set that is not a copy of the first.
    seeded: bool = False


DECOY_METHODS: dict[str, DecoyMethod] = {
    m.name: m
    for m in (
        DecoyMethod(
            "reverse-interior",
            "peptide",
            "first and last residue kept, the interior reversed (EncyclopeDIA)",
            _with_fallback(_reverse_interior),
        ),
        DecoyMethod(
            "shuffle-interior",
            "peptide",
            "first and last residue kept, the interior shuffled (seeded; for entrapment sets)",
            _with_fallback(None),
            seeded=True,
        ),
        DecoyMethod(
            "reverse-c-fixed",
            "peptide",
            "all but the C-terminal residue reversed (pseudo-reverse)",
            _with_fallback(_reverse_c_fixed),
        ),
        DecoyMethod(
            "reverse-protein",
            "protein",
            "protein sequences reversed before digestion (FragPipe-style)",
        ),
    )
}

DEFAULT_DECOY_METHOD = "reverse-interior"


@dataclass(frozen=True, slots=True)
class DecoySet:
    """One set of decoys: how, seeded with what, and its index (0 competes
    with the targets; 1 and up are extra sets)."""

    method: str = DEFAULT_DECOY_METHOD
    index: int = 0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.method not in DECOY_METHODS:
            raise ValueError(f"unknown decoy method {self.method!r}; known: {sorted(DECOY_METHODS)}")
        # Integers, as Python ints: index 0.5 passed the distinct-index check
        # beside a set 0 and its decoys were written as set 0 (Codex's second
        # review of §2, M13).
        for name in ("index", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"a decoy set's {name} must be an integer, got {value!r}")
            object.__setattr__(self, name, int(value))
        if self.index < 0:
            raise ValueError(f"a decoy set's index is >= 0, got {self.index}")
        if self.index > 32766:
            # ``decoy_set`` is int16, and the builder's "no set" sentinel is
            # its largest value: set 32768 was written as 32767, and the set
            # asked for reported none made (Codex's review of §2, L4).
            raise ValueError(f"a decoy set's index is at most 32766 (PEPTIDE_TABLE.decoy_set is int16), got {self.index}")

    @property
    def level(self) -> DecoyLevel:
        return DECOY_METHODS[self.method].level


@dataclass(frozen=True, slots=True)
class PeptideDecoys:
    """A set's decoys: per target that got one, its index in the input,
    the decoy, and the order its residues came from (``order[j]`` is the
    target position of decoy position ``j``)."""

    target: list[int]
    decoy: list[Peptidoform]
    order: list[list[int]]
    n_fallback: int
    n_dropped: int
    #: I/L classes of several target sequences that no one order suited, so
    #: that their decoys are not all twins (decision 123).
    n_il_split: int = 0


def peptide_decoys(
    targets: Sequence[Peptidoform],
    decoy_set: DecoySet,
    *,
    taken: set[str],
    key: Callable[[Peptidoform], str],
) -> PeptideDecoys:
    """Decoys of ``targets`` for one peptide-level set.

    ``taken`` holds every target sequence (and the decoys made already by
    other sets), I and L apart; this set's decoy sequences are added to
    it. ``key`` gives a peptidoform's identity (its canonical key), so
    that two targets cannot be given one decoy molecule. All forms of one
    target sequence get the same decoy sequence: the first form decides it.
    """
    method = DECOY_METHODS[decoy_set.method]
    if method.level != "peptide" or method.orders is None:
        raise ValueError(f"{decoy_set.method} is not a peptide-level method")
    # The order is decided once per I/L class of target sequences, in sorted
    # order: two classes can propose the same decoy, and which keeps it must
    # not depend on the order the FASTA listed them in. I/L-twin targets are
    # two molecules (decision 117), settled together so that their decoys
    # are twins too (PI, 2026-12-28, decision 123; from 2026-11-09 until
    # decision 117 they shared one order as one class, and under 117 each
    # had its own, so 4,696 of 4,747 twin groups on 300 human proteins got
    # decoys that were not twins).
    classes: dict[str, list[str]] = {}
    for seq in sorted({pf.sequence for pf in targets}):
        classes.setdefault(il_class(seq), []).append(seq)
    # Sequences some form of which has an N-terminal modification tied to its
    # first residue: that residue stays where it is. Under reverse-c-fixed it
    # moved and the modification stayed at the N-terminus, on a residue that
    # cannot carry it, so the predictor refused those decoys and no target
    # (437 of them on one test, until 2026-11-10, when the side-chain
    # cyclizations were kept in place; until 2026-11-11 every other
    # residue-specific one still moved, UNIMOD:385 on C among them, the
    # EncyclopeDIA reader's pyro-carbamidomethyl, in 524 of 32,683 decoys:
    # review of 2026-11-10, B10).
    anchored = {pf.sequence for pf in targets if any(_anchors_first_residue(t) for t in pf.n_term_mods)}
    chosen: dict[str, list[int] | None] = {}  # target sequence → order (None: dropped)
    n_fallback = n_dropped = n_il_split = 0

    def fits(member: str, cls: str, order: list[int]) -> str | None:
        """The member's candidate under ``order``, or None where it is taken
        or is its own target's I/L twin (decision 123)."""
        candidate = "".join(member[k] for k in order)
        if candidate in taken or il_class(candidate) == cls:
            return None
        return candidate

    for cls in sorted(classes):
        members = classes[cls]
        keep_first = any(m in anchored for m in members)
        # Seeded by the class's first sequence in sorted order, as from
        # 2026-11-09 until decision 117: a target with no twin keeps the
        # decoy it had, and twins take the order their first member would.
        # Drawn lazily (each shuffle a generator's draw), kept for a split.
        orders = _Lazy(method.orders(members[0], decoy_set.index, decoy_set.seed, keep_first))
        settled = False
        for attempt, order in enumerate(orders):
            candidates = [fits(m, cls, order) for m in members]
            if all(c is not None for c in candidates):
                taken.update(candidates)
                for m in members:
                    chosen[m] = order
                n_fallback += len(members) * (attempt > 0)
                settled = True
                break
        if settled:
            continue
        # No one order suits every member: each takes the first of the
        # class's orders it can, in sorted order.
        n_il_split += len(members) > 1
        for m in members:
            chosen[m] = None
            for attempt, order in enumerate(orders):
                candidate = fits(m, cls, order)
                if candidate is not None:
                    taken.add(candidate)
                    chosen[m] = order
                    n_fallback += attempt > 0
                    break
    made: set[str] = set()
    target: list[int] = []
    decoy: list[Peptidoform] = []
    orders: list[list[int]] = []
    for i, pf in enumerate(targets):
        order = chosen[pf.sequence]
        if order is None:
            n_dropped += 1
            continue
        form = permute_peptidoform(pf, order)
        k = key(form)
        if k in made:
            n_dropped += 1
            continue
        made.add(k)
        target.append(i)
        decoy.append(form)
        orders.append(order)
    return PeptideDecoys(target, decoy, orders, n_fallback, n_dropped, n_il_split)


class _Lazy:
    """An iterator's items, drawn once each as first asked for and kept, so
    that it can be walked again: a class's orders, the first of which almost
    always settles it."""

    __slots__ = ("_it", "_seen")

    def __init__(self, it: Iterator[list[int]]) -> None:
        self._it, self._seen = it, []

    def __iter__(self) -> Iterator[list[int]]:
        i = 0
        while True:
            if i == len(self._seen):
                try:
                    self._seen.append(next(self._it))
                except StopIteration:
                    return
            yield self._seen[i]
            i += 1


def il_class(sequence: str) -> str:
    """A sequence's I/L class: every I written L. Decoy making's alone
    (decision 123): two targets of one class get twin decoys, and a decoy of
    its own target's class is a collision. Nothing else in the package takes
    I and L as one (decision 117)."""
    return sequence.replace("I", "L")


def reverse_protein(sequence: str) -> str:
    """``reverse-protein``: the whole sequence reversed."""
    return sequence[::-1]
