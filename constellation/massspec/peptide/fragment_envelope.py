"""The isotope envelope of a fragment given what its precursor's isolation
window transmitted (ladder-evidence plan §1.3).

Natural isotopes are distributed independently over atoms, so a fragment F
and its complement C (F + C = the precursor, as neutral compositions,
protons excluded as the precursor envelope excludes them) carry their extra
neutrons independently, and the precursor's envelope p is the convolution
P_F * P_C. Given the transmission T_k of each precursor isotope k = 0..K−1
(``sweep.isolation.transmission``), the **joint** share of fragment isotope
i per incident precursor is

    J_F(i) = P_F(i) · Σ_k T_k · P_C(k − i)

and Σ_i J_F(i) = Σ_k T_k p_k = S, the transmitted share. J / S is the
distribution among transmitted precursors; a consumer uses one or the other,
never J and S together. J_F(i) = 0 for i ≥ K, so K columns are exact.
Distributions are binned by neutron count (``isotope_distributions``):
isotopic fine structure (¹³C against ¹⁵N) is ignored.

Three things are kept apart, never folded into J:

- **zero transmission** (S = 0): J is 0 everywhere and J / S undefined;
- **the fragment envelope's own tail**: P_F cut at its cumulative
  1 − ``tail`` gives the fragment's ``extent``, and the mass beyond is
  reported as ``truncated``; J past the extent is computed as it is;
- **observation**: an isotope outside a scan's acquired m/z range is
  unobserved, not absent. Which cells were acquired is the cell view's
  (``QueryBatch.cells``, ``Dense.acquired``), so this mask is the
  consumer's.

Modelled are the b and y ions without a neutral loss (losses are out of
scope, as for E), of a peptide whose atoms are known and whose binned
distribution starts at its monoisotopic mass: not one with selenium or iron
(``core.chem.isotopes.reference_offsets``), whose bin 0 is the lightest
isotopologue, six bins under the ladder's M0 for each selenium atom.
Pure: nothing here imports the sweep, which reaches it through
``QueryBatch.fragment_envelope``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from constellation.core.chem.elements import ELEMENT_SYMBOLS, ELEMENTS
from constellation.core.chem.isotopes import isotope_distributions, isotope_mass_defects, reference_offsets
from constellation.core.chem.modifications import UNIMOD, ModVocab
from constellation.core.sequence.proforma import Peptidoform, TaggedMod, parse_isotope_label
from constellation.core.sequence.protein import natural_abundance_compositions, peptide_compositions
from constellation.massspec.peptide.ions import IonType, _validate_linear_peptidoform

__all__ = [
    "REASONS",
    "MODELLED",
    "COMPOSITION_UNKNOWN",
    "ISOTOPE_REFERENCE",
    "LABEL_REFUSED",
    "NO_ENVELOPE",
    "FragmentCompositions",
    "FragmentEnvelopes",
    "fragment_compositions",
    "fragment_envelopes",
    "joint_shares",
    "isotope_defects",
    "heavy_isotopes",
    "isotope_reach",
    "isotope_gapped",
    "isotope_support",
    "lighter_steps",
    "precursor_compositions",
    "substitution_deficits",
]

#: Why an ion has no model, as a code into this tuple (0: it has one).
#: ``isotope_reference``: the peptide holds an element whose lightest
#: natural isotope is not its monoisotopic one (selenium, iron), so the
#: binned distribution does not start at the ladder's M0 (Codex's review).
#: ``label_refused``: the peptide has a global label on H or O (below);
#: until the Claude review of §1.3 such a peptide raised, so one ``<18O>``
#: target in a sweep took every other query's J with it (appended, so the
#: codes before it keep their numbers).
REASONS = ("modelled", "no_peptide", "ion_type", "neutral_loss", "composition_unknown", "no_envelope",
           "isotope_reference", "label_refused")  # fmt: skip
(MODELLED, NO_PEPTIDE, ION_TYPE, NEUTRAL_LOSS, COMPOSITION_UNKNOWN, NO_ENVELOPE, ISOTOPE_REFERENCE,
 LABEL_REFUSED) = range(len(REASONS))  # fmt: skip

#: The width every row's distribution is computed at (doubled for a row
#: that needs more): fixed, never the batch's widest, because
#: ``isotope_distributions``' transform length grows with the width asked,
#: and a row's values would otherwise move with what it is computed beside.
_COMPUTE_WIDTH = 40

#: Global labels refused: the elements of the water a b ion loses.
_REFUSED_LABEL_ELEMENTS = frozenset({"H", "O"})


@dataclass(frozen=True)
class FragmentCompositions:
    """Per ion, the neutral natural-abundance element counts of its
    fragment and its complement and why it is not modelled (``reason``, a
    code into :data:`REASONS`; 0 where it is). The counts are held for the
    elements any ion holds alone (``columns``, indices into
    ``ELEMENT_SYMBOLS``; ``fragment_counts`` and ``complement_counts``,
    ``(n, len(columns))`` int64, zero where not modelled): until Codex's
    re-review of §1.3 they were ``(n, E)``, 118 columns an ion, 1.1 GB
    each for 1.2 million ions. :attr:`fragment` and :attr:`complement` give
    the ``(n, E)`` arrays."""

    columns: np.ndarray
    fragment_counts: np.ndarray
    complement_counts: np.ndarray
    reason: np.ndarray
    #: The fixed heavy isotopes any fragment holds (``(T, 2)`` int64: an
    #: element's index in ``ELEMENT_SYMBOLS`` and the mass number) and,
    #: per ion, how many atoms of each its fragment holds (``(n, T)``
    #: int64; zero where not modelled): a label's atoms and a
    #: modification's heavy ones, which are one isotope each and so outside
    #: the natural counts. Under incomplete labelling such an atom can be
    #: its element's lightest isotope instead, so they say which lighter
    #: forms the fragment has and where (:attr:`lightest`;
    #: :func:`lighter_steps`). None: none.
    fixed_isotopes: np.ndarray | None = None
    fixed_counts: np.ndarray | None = None

    @property
    def modelled(self) -> np.ndarray:
        return self.reason == MODELLED

    @property
    def lightest(self) -> np.ndarray:
        """Per ion, the lightest isotope its fragment has, relative to its
        M0 (int64, at most 0): less, for each fixed heavy atom, the neutrons
        it has over its element's lightest isotope (¹³C, ¹⁵N and ²H one,
        ¹⁸O and ³⁴S two), its lighter forms under incomplete labelling; 0
        for a fragment with none (the second Claude review of §1.3: a
        shadow below M0 is the ion's own only where such a form can exist;
        its third: a span, ³⁴S's 4 for its true 2, put the bound too low)."""
        if self.fixed_counts is None or self.fixed_counts.shape[1] == 0:
            return np.zeros(self.reason.size, np.int64)
        excess, _ = lighter_steps(self.fixed_isotopes)
        return -(self.fixed_counts @ excess)

    def _full(self, part: np.ndarray) -> np.ndarray:
        out = np.zeros((part.shape[0], len(ELEMENTS)), np.int64)
        out[:, self.columns] = part
        return out

    @property
    def fragment(self) -> np.ndarray:
        """``(n, E)`` int64, ``ELEMENT_SYMBOLS`` order."""
        return self._full(self.fragment_counts)

    @property
    def complement(self) -> np.ndarray:
        """``(n, E)`` int64, ``ELEMENT_SYMBOLS`` order."""
        return self._full(self.complement_counts)

    @property
    def precursor(self) -> np.ndarray:
        """F + C: the precursor's natural composition, for every modelled ion."""
        return self._full(self.fragment_counts + self.complement_counts)

    def take(self, rows) -> FragmentCompositions:
        """These ions' rows (an index or a slice)."""
        return FragmentCompositions(self.columns, self.fragment_counts[rows], self.complement_counts[rows],
                                    self.reason[rows], self.fixed_isotopes,
                                    None if self.fixed_counts is None else self.fixed_counts[rows])  # fmt: skip


@dataclass(frozen=True)
class FragmentEnvelopes:
    """Per ion, ``(n, K)`` float64: ``fragment`` P_F and ``complement``
    P_C, each isotope's share of the whole distribution, zero past the
    ion's ``width`` and NaN in a row not modelled; K is the widest
    ``width`` (of every row, modelled or not: an ion's columns are its
    width's whatever else is asked). ``extent`` is how many of the
    fragment's isotopes reach a cumulative 1 − tail (at most ``width``),
    ``truncated`` the share of P_F beyond them; ``reason`` as
    :class:`FragmentCompositions`', or ``no_envelope`` where the width is
    below 1."""

    fragment: np.ndarray
    complement: np.ndarray
    width: np.ndarray
    extent: np.ndarray
    truncated: np.ndarray
    reason: np.ndarray

    @property
    def modelled(self) -> np.ndarray:
        return self.reason == MODELLED


def _placed(pf: Peptidoform) -> Peptidoform:
    """``pf`` with its fixed modifications placed where they apply, as
    ``peptide_composition`` counts them (an explicit modification at a
    residue or terminus wins, ProForma §4.6.2), so that a prefix of it
    carries exactly its own."""
    if not pf.fixed_mods:
        return pf
    residue = {i: tuple(v) for i, v in pf.residue_mods.items()}
    n_term, c_term = list(pf.n_term_mods), list(pf.c_term_mods)
    for modref, locations in pf.fixed_mods:
        for loc in locations:
            if loc == "N-term":
                if not pf.n_term_mods:
                    n_term.append(TaggedMod(mod=modref))
            elif loc == "C-term":
                if not pf.c_term_mods:
                    c_term.append(TaggedMod(mod=modref))
            elif loc == "*" or len(loc) == 1:
                for i, r in enumerate(pf.sequence):
                    if i not in pf.residue_mods and (loc == "*" or r == loc):
                        residue[i] = residue.get(i, ()) + (TaggedMod(mod=modref),)
            else:
                raise ValueError(f"unsupported fixed-mod location: {loc!r}")
    return replace(pf, residue_mods=residue, n_term_mods=tuple(n_term), c_term_mods=tuple(c_term), fixed_mods=())


def _bare_mass(pf: Peptidoform) -> bool:
    """Whether a modification of ``pf`` (placed: its fixed ones where they
    apply) is a mass alone, whose atoms are not known
    (``peptide_composition`` refuses it). Until Codex's review a fixed mass
    was judged before it was placed, so ``<[+57]@C>PEPTIDEK``, with no C
    for it to apply to, was not modelled."""
    if pf.fixed_mods:
        raise ValueError("_bare_mass reads a placed peptidoform")
    refs = [t.mod for t in (*pf.n_term_mods, *pf.c_term_mods, *(t for v in pf.residue_mods.values() for t in v))]
    return any(
        m is not None and m.mass_delta is not None and m.accession is None and m.name is None
        and m.formula is None and m.glycan is None and m.cv != "INFO"
        for m in refs
    )  # fmt: skip


def _ion_coordinates(peptide, ion_type, position, loss):
    """Ions' coordinates as int64 arrays, each a whole number (never a bool
    or a fraction: ``core.validate.integral_array``), one value per ion;
    ``loss`` None or at least 0. The one check of
    :func:`fragment_compositions` and :func:`isotope_defects`, whose key was
    made before it, so a bond position of 1.5 or True was taken as 1
    (Codex's review of §1.3, L3)."""
    from constellation.core.validate import integral_array

    peptide = integral_array("peptide", peptide)
    ion_type = integral_array("ion_type", ion_type)
    position = integral_array("position", position)
    if loss is not None:
        loss = integral_array("loss", loss, lo=0)
    if not (peptide.shape == ion_type.shape == position.shape) or (loss is not None and loss.shape != peptide.shape):
        raise ValueError("peptide, ion_type, position and loss are one value per ion")
    return peptide, ion_type, position, loss


def fragment_compositions(
    peptidoforms: Sequence[Peptidoform],
    peptide: np.ndarray,
    ion_type: np.ndarray,
    position: np.ndarray,
    loss: np.ndarray | None = None,
    *,
    vocab: ModVocab = UNIMOD,
    keep_reference: bool = False,
) -> FragmentCompositions:
    """The fragment and complement compositions of ions: ion ``j`` is
    ``ion_type[j]`` (an ``IonType`` value) at bond ``position[j]`` of
    ``peptidoforms[peptide[j]]`` (-1 for none), with neutral loss
    ``loss[j]`` (0 for none). Bonds are the ladder's: a b ion holds
    residues 0..position, a y ion the rest.

    b's fragment is its prefix peptide (residues 0..position, their
    modifications, the N-terminal ones, the same global labels) less H₂O; y's
    is the whole less b's; the complement is the whole less the fragment,
    so the two sum to the precursor's natural composition exactly. A
    peptide is cut into **units**, each residue with its modifications
    (the first with the N-terminal ones, the last with the C-terminal ones)
    as a one-residue peptide under the peptide's labels; every distinct
    unit is one ``natural_abundance_compositions`` call, unclamped, and a
    prefix is the sum of its units less a water for each bond, the same
    integers the prefix peptide's own composition gives. Until Codex's
    review each prefix was a peptide of its own, L of them a peptide, and
    the composition clamped what a substitution took below zero.

    Not modelled (``reason``): no peptide, an ion type other than b and y,
    a neutral loss; ``composition_unknown`` for a peptide with a bare mass
    delta where it applies (a fixed one placed first: ``<[+57]@C>PEPTIDEK``
    is modelled, having no C), or with a residue whose isotopic
    substitution or loss names atoms the residue does not have in the
    chain (:func:`substitution_deficits`: ``G[Label:13C(6)15N(2)]``, and
    an internal ``G[Label:18O(2)]``, glycine holding one oxygen in a chain
    though two as a peptide of its own); ``isotope_reference`` for a
    peptide holding an element whose lightest isotope is not its
    monoisotopic one; ``label_refused`` for a peptide with a global label on
    H or O (:data:`REASONS`), which every caller then treats alike (it
    raised here, while ``isotope_defects`` and the gate's reach masked it).
    With ``keep_reference``, an ``isotope_reference`` ion keeps its counts
    (its reason stays): which of its atoms are natural is known, and a
    caller that places its isotopes from its reference offset can use
    them (a shadow's own isotopes: a selenium peptide's M−4 and M−6, and
    its fragments without selenium, the third Claude review of §1.3).
    Refused (``ValueError``): a peptidoform the linear fragment ladder
    refuses, and ions given by numbers that are not whole."""
    peptide, ion_type, position, loss = _ion_coordinates(peptide, ion_type, position, loss)
    n = peptide.size
    n_el = len(ELEMENTS)
    reason = np.zeros(n, np.int8)
    reason[~np.isin(ion_type, [int(IonType.B), int(IonType.Y)])] = ION_TYPE
    if loss is not None:
        reason[(np.asarray(loss) > 0) & (reason == MODELLED)] = NEUTRAL_LOSS
    reason[peptide < 0] = NO_PEPTIDE

    used = np.unique(peptide[reason == MODELLED])
    placed: list[Peptidoform] = []
    why = np.zeros(used.size, np.int8)
    for u, p in enumerate(used.tolist()):
        pf = peptidoforms[p]
        _validate_linear_peptidoform(pf)
        # A global label on H or O is not modelled: a b ion's composition is
        # its prefix less the water it loses, taken as natural atoms, which
        # under such a label would come off the labelled chain; and
        # deuterium on exchangeable hydrogens is not fixed by the label.
        refused = any(parse_isotope_label(label)[1] in _REFUSED_LABEL_ELEMENTS for label in pf.global_isotopes)
        pf = _placed(pf)
        placed.append(pf)
        if refused:
            why[u] = LABEL_REFUSED
        elif _bare_mass(pf):
            why[u] = COMPOSITION_UNKNOWN
    which = np.searchsorted(used, peptide)
    ok = reason == MODELLED
    lengths = np.fromiter((len(pf.sequence) for pf in placed), np.int64, len(placed))
    at = np.flatnonzero(ok)
    pos = position[at]
    out = (pos < 0) | (pos > lengths[which[at]] - 2) if at.size else np.zeros(0, bool)
    if out.any():
        j = int(at[np.flatnonzero(out)[0]])
        raise ValueError(f"ion {j}: bond position {int(position[j])} out of range for a peptide of length "
                         f"{int(lengths[which[j]])} (bonds 0..length − 2)")  # fmt: skip

    # Each known peptide's units, every distinct one composed once.
    known = np.flatnonzero(why == MODELLED)
    table = _UnitTable.of([placed[u] for u in known.tolist()], vocab)
    cols, cum, starts, w = table.columns, table.cum, table.starts, table.water
    whole_k = cum[starts[1:]] - cum[starts[:-1]] - (lengths[known] - 1)[:, None] * w
    whole_full = np.zeros((known.size, n_el), np.int64)
    whole_full[:, cols] = whole_k
    bad_unit = table.deficit(vocab)
    why[known[bad_unit]] = COMPOSITION_UNKNOWN
    shifted = known[~bad_unit]
    why[shifted[reference_offsets(np.maximum(whole_full[~bad_unit], 0)) != 0]] = ISOTOPE_REFERENCE

    if used.size and at.size:
        reason[at] = why[which[at]]
    fill = reason == MODELLED
    if keep_reference:
        fill |= reason == ISOTOPE_REFERENCE
    at = np.flatnonzero(fill)
    fragment = np.zeros((n, cols.size), np.int64)
    complement = np.zeros((n, cols.size), np.int64)
    types, fixed_cum = table.fixed_isotopes(vocab)
    fixed = np.zeros((n, types.shape[0]), np.int64)
    if at.size == 0:
        return FragmentCompositions(cols, fragment, complement, reason, types, fixed)
    row = np.searchsorted(known, which[at])  # each ion's peptide among the known
    pos = position[at]
    whole = whole_k[row]
    prefix = cum[starts[row] + pos + 1] - cum[starts[row]] - pos[:, None] * w
    b_part = prefix - w
    is_b = ion_type[at] == int(IonType.B)
    f = np.where(is_b[:, None], b_part, whole - b_part)
    c = whole - f
    negative = (f < 0).any(axis=1) | (c < 0).any(axis=1)
    keep = at[~negative]
    fragment[keep] = f[~negative]
    complement[keep] = c[~negative]
    reason[at[negative]] = COMPOSITION_UNKNOWN
    # Each fragment's fixed heavy atoms by isotope (its lighter forms), a
    # prefix of its units' as its natural atoms are.
    b_fixed = fixed_cum[starts[row] + pos + 1] - fixed_cum[starts[row]]
    whole_fixed = fixed_cum[starts[row + 1]] - fixed_cum[starts[row]]
    frag_fixed = np.where(is_b[:, None], b_fixed, whole_fixed - b_fixed)
    fixed[keep] = frag_fixed[~negative]
    return FragmentCompositions(cols, fragment, complement, reason, types, fixed)


@dataclass(frozen=True)
class _UnitTable:
    """Peptides cut into units (:func:`_units`), each distinct unit
    composed once, unclamped: ``natural`` (distinct units, E), each residue's
    unit (``unit_of``, concatenated in peptide order) and each peptide's
    first residue (``starts``, with the end); ``columns`` the elements any
    unit or water holds, ``cum`` the residues' cumulative compositions over
    them (a row of zeros first) and ``water`` H₂O over them."""

    natural: np.ndarray
    unit_of: np.ndarray
    starts: np.ndarray
    columns: np.ndarray
    cum: np.ndarray
    water: np.ndarray
    units: tuple = ()

    def fixed_isotopes(self, vocab: ModVocab) -> tuple[np.ndarray, np.ndarray]:
        """The fixed heavy isotopes the units hold (``(T, 2)``, as
        :func:`heavy_isotopes`) and each residue's cumulative count of each
        (``(residues + 1, T)``, a row of 0 first, as :attr:`cum`): per unit,
        its fixed heavy atoms (its whole composition less its natural one: a
        global label's atoms and a modification's heavy ones) by isotope. A
        unit's water holds none (its H and O are natural, or the peptide's
        global H or O label is refused). Until the third Claude review of
        §1.3 this was a depth, each atom's element's span, which gave ³⁴S
        four lighter steps for its two."""
        if self.unit_of.size == 0:
            return np.zeros((0, 2), np.int64), np.zeros((1, 0), np.int64)
        full = peptide_compositions(list(self.units), vocab=vocab).numpy().astype(np.int64)
        types, counts = heavy_isotopes(list(self.units), np.maximum(full - self.natural, 0), vocab=vocab)
        out = np.zeros((self.unit_of.size + 1, types.shape[0]), np.int64)
        np.cumsum(counts[self.unit_of], axis=0, out=out[1:])
        return types, out

    @classmethod
    def of(cls, placed: Sequence[Peptidoform], vocab: ModVocab) -> _UnitTable:
        n_el = len(ELEMENTS)
        unit_of, units = _units(placed)
        natural = (natural_abundance_compositions(units, vocab=vocab, clamp=False).numpy().astype(np.int64)
                   if units else np.zeros((0, n_el), np.int64))  # fmt: skip
        water = np.zeros(n_el, np.int64)
        water[ELEMENTS.index("H")] = 2
        water[ELEMENTS.index("O")] = 1
        cols = np.union1d(np.flatnonzero((natural != 0).any(axis=0)), np.flatnonzero(water))
        lengths = np.fromiter((len(pf.sequence) for pf in placed), np.int64, len(placed))
        starts = np.zeros(len(placed) + 1, np.int64)
        np.cumsum(lengths, out=starts[1:])
        cum = np.zeros((int(starts[-1]) + 1, cols.size), np.int64)
        if unit_of.size:
            np.cumsum(natural[unit_of][:, cols], axis=0, out=cum[1:])
        return cls(natural, unit_of, starts, cols, cum, water[cols], tuple(units))

    def deficit(self, vocab: ModVocab = UNIMOD) -> np.ndarray:
        """Per peptide, whether one of its residues holds fewer of an
        element in the chain than its modifications take: a unit is a
        one-residue peptide, a residue and a water, and in the chain an
        internal residue holds the residue alone, the first one an H more
        (the N terminus) and the last an OH more (the C terminus). Until
        Codex's re-review of §1.3 the unit was judged with its water, so
        ``AAAG[Label:18O(2)]K`` (an internal glycine holds one oxygen) and
        ``[Label:2H(4)]`` on it (three hydrogens) were modelled.

        Judged on the unit's whole inventory as well as its natural atoms
        where a global label covers some: the label's atoms are taken out of
        the natural counts with what a modification removes, so
        ``<13C>G[Formula:C-3]K`` (a glycine holds two carbons) was modelled
        where ``G[Formula:C-3]K`` was not (Codex's review of §1.3, M4). One
        rule for the precursor (``substitution_deficits``) and the fragments
        (``fragment_compositions``), both of which read it."""
        n_pep = self.starts.size - 1
        if self.unit_of.size == 0:
            return np.zeros(n_pep, bool)
        h, o = ELEMENTS.index("H"), ELEMENTS.index("O")
        first, last = self.starts[:-1], self.starts[1:] - 1
        inventories = [self.natural]
        if any(getattr(u, "global_isotopes", ()) for u in self.units):
            # Unclamped: a negative count is the deficit this looks for. Over
            # every element it holds: a label's element has no natural atoms,
            # so it is not among ``columns``.
            inventories.append(peptide_compositions(list(self.units), vocab=vocab).numpy().astype(np.int64))
        neg = np.zeros(self.unit_of.size, bool)
        for counts in inventories:
            chain = counts[self.unit_of].copy()
            chain[:, h] -= 2
            chain[:, o] -= 1
            chain[first, h] += 1
            chain[last, h] += 1
            chain[last, o] += 1
            neg |= (chain < 0).any(axis=1)
        return np.add.reduceat(neg.astype(np.int64), first) > 0


def substitution_deficits(peptidoforms: Sequence[Peptidoform], *, vocab: ModVocab = UNIMOD) -> np.ndarray:
    """Per peptidoform (fixed modifications placed where they apply), whether
    a residue's modifications take atoms it does not hold in the chain
    (``_UnitTable.deficit``): its composition is then not known, for the
    precursor as for its fragments (``peptide.envelope.neutral_envelopes``
    reads it, so ``G[Label:13C(6)15N(2)]K``'s precursor is not modelled
    either; until Codex's re-review of §1.3 only a negative whole was).
    A peptidoform without modifications has none, and is not cut."""
    out = np.zeros(len(peptidoforms), bool)
    modified = [i for i, pf in enumerate(peptidoforms)
                if pf.residue_mods or pf.n_term_mods or pf.c_term_mods or pf.fixed_mods]  # fmt: skip
    if modified:
        table = _UnitTable.of([_placed(peptidoforms[i]) for i in modified], vocab)
        out[np.asarray(modified)] = table.deficit(vocab)
    return out


def _units(peptidoforms: Sequence[Peptidoform]) -> tuple[np.ndarray, list[Peptidoform]]:
    """Each residue of each (placed, linear) peptidoform as a unit: a
    one-residue peptide of it with its modifications, the first residue's
    with the N-terminal ones and the last's with the C-terminal ones, under
    the peptide's global labels. The distinct units, and each residue's
    (concatenated in peptide order). An unmodified residue's unit is its
    letter's under the labels, found without a Python step per residue."""
    keys: dict[tuple, int] = {}
    units: list[Peptidoform] = []
    plain: dict[tuple, np.ndarray] = {}  # labels -> unit of each byte value

    def unit(residue: str, mods: tuple, n_term: tuple, c_term: tuple, labels: tuple) -> int:
        key = (residue, tuple(t.mod for t in mods), tuple(t.mod for t in n_term), tuple(t.mod for t in c_term),
               labels)  # fmt: skip
        got = keys.get(key)
        if got is None:
            got = keys[key] = len(units)
            units.append(Peptidoform(sequence=residue, residue_mods={0: tuple(mods)} if mods else {},
                                     n_term_mods=tuple(n_term), c_term_mods=tuple(c_term),
                                     global_isotopes=labels))  # fmt: skip
        return got

    # Every residue by its letter, a label set at a time: one lookup over all
    # of that set's residues (until the Claude review of §1.3, F5, an
    # ``np.unique`` per peptide: 122,812 calls, 3.6 s of a 26.9 s compile at
    # 200,000 queries).
    lengths = np.fromiter((len(pf.sequence) for pf in peptidoforms), np.int64, len(peptidoforms))
    starts = np.zeros(len(peptidoforms) + 1, np.int64)
    np.cumsum(lengths, out=starts[1:])
    out = np.empty(int(starts[-1]), np.int64)
    by_labels: dict[tuple, list[int]] = {}
    for i, pf in enumerate(peptidoforms):
        by_labels.setdefault(tuple(pf.global_isotopes), []).append(i)
    for labels, members in by_labels.items():
        table = plain[labels] = np.full(256, -1, np.int64)
        letters = np.frombuffer("".join(peptidoforms[i].sequence for i in members).encode("latin-1"), np.uint8)
        for b in np.unique(letters).tolist():
            table[b] = unit(chr(b), (), (), (), labels)
        m = np.asarray(members, np.int64)
        n = lengths[m]
        within = np.arange(int(n.sum()), dtype=np.int64) - np.repeat(np.cumsum(n) - n, n)
        out[np.repeat(starts[m], n) + within] = table[letters]
    # Then each modified residue's own unit.
    for i, pf in enumerate(peptidoforms):
        if not (pf.residue_mods or pf.n_term_mods or pf.c_term_mods):
            continue
        labels = tuple(pf.global_isotopes)
        last = len(pf.sequence) - 1
        special = set(pf.residue_mods)
        if pf.n_term_mods:
            special.add(0)
        if pf.c_term_mods:
            special.add(last)
        for j in sorted(special):
            out[starts[i] + j] = unit(pf.sequence[j], tuple(pf.residue_mods.get(j, ())),
                                      pf.n_term_mods if j == 0 else (), pf.c_term_mods if j == last else (),
                                      labels)  # fmt: skip
    return out, units


def _distinct_rows(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct rows of an int64 matrix (in some order) and each row's."""
    a = np.ascontiguousarray(a, np.int64)
    if a.shape[0] == 0:
        return a, np.zeros(0, np.int64)
    view = a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).reshape(-1)
    _, first, inverse = np.unique(view, return_index=True, return_inverse=True)
    return a[first], inverse.reshape(-1).astype(np.int64)


def isotope_defects(
    peptidoforms: Sequence[Peptidoform],
    peptide: np.ndarray,
    ion_type: np.ndarray,
    position: np.ndarray,
    loss: np.ndarray | None,
    n: int,
    *,
    vocab: ModVocab = UNIMOD,
) -> np.ndarray:
    """Where each ion's isotopes 0..n−1 sit (``(m, n)`` float64, Da, of the
    neutral fragment): each nominal bin's abundance-weighted mean mass less
    ``monoisotopic + i · ISOTOPE_MASS_DIFF`` (``core.chem.isotopes.
    isotope_mass_defects``), from the fragment's natural composition
    (:func:`fragment_compositions`, its labelled and heavy atoms fixed); 0,
    the ¹³C-spacing ladder, for an ion not modelled there (another series,
    a loss, a composition not known, selenium) and for any ion of a
    peptide with a global label on H or O. A fragment isotope channel is
    placed at m/z + (i·Δ + defect_i) / z. Until Codex's review it was placed
    on the ladder, which put PEPTIDEMK's y2 M+2 31 ppm from where its
    isotopologues are (mostly ³⁴S): no point within 20 ppm."""
    from constellation.core.validate import integral

    peptide, ion_type, position, loss = _ion_coordinates(peptide, ion_type, position, loss)
    n = integral("n", n, lo=0)
    m = peptide.size
    out = np.zeros((m, n))
    if m == 0 or n <= 1:
        return out
    # A peptide labelled on H or O is not modelled (``label_refused``,
    # :func:`fragment_compositions`'s reason, as every caller reads it).
    key = np.column_stack([peptide, ion_type, position, np.zeros(m, np.int64) if loss is None else loss])
    ions, ion_of = _distinct_rows(key)
    comp = fragment_compositions(peptidoforms, ions[:, 0], ions[:, 1], ions[:, 2], ions[:, 3], vocab=vocab)
    ok = comp.modelled
    defects = np.zeros((ions.shape[0], n))
    if ok.any():
        frags, frag_of = _distinct_rows(comp.fragment_counts[ok])
        full = np.zeros((frags.shape[0], len(ELEMENTS)), np.int64)
        full[:, comp.columns] = frags
        defects[ok] = isotope_mass_defects(full, n)[frag_of]
    return np.nan_to_num(defects, nan=0.0)[ion_of]


def precursor_compositions(peptidoforms: Sequence[Peptidoform], *, vocab: ModVocab = UNIMOD
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Per peptidoform, its precursor's natural composition (``(N, E)``
    int64, ``natural_abundance_compositions``), its fixed heavy atoms by
    isotope (the isotopes ``(T, 2)`` and the counts ``(N, T)``, as
    :func:`heavy_isotopes`: its lighter forms, as
    :attr:`FragmentCompositions.lightest` for a fragment) and whether they
    are known: not for a bare mass delta (``<[+57]@C>`` with no C is) or a
    substitution naming atoms its residue lacks in the chain. An element
    whose lightest isotope is not its monoisotopic one is known, its atoms
    natural: where its M0 lies in the binned distribution is its
    reference offset (``core.chem.isotopes.reference_offsets``), the
    caller's to read (until the third Claude review of §1.3 such a
    peptide was not known, and a selenium peptide's M−4, at 0.18 of its
    apex, counted as chance)."""
    n = len(peptidoforms)
    natural = np.zeros((n, len(ELEMENTS)), np.int64)
    ok = np.zeros(n, bool)
    placed = [_placed(pf) for pf in peptidoforms]
    known = [i for i, pf in enumerate(placed) if not _bare_mass(pf)]
    if not known:
        return natural, np.zeros((0, 2), np.int64), np.zeros((n, 0), np.int64), ok
    pfs = [placed[i] for i in known]
    nat = natural_abundance_compositions(pfs, vocab=vocab, clamp=False).numpy().astype(np.int64)
    full = peptide_compositions(pfs, vocab=vocab).numpy().astype(np.int64)
    good = ~((nat < 0).any(axis=1) | substitution_deficits(pfs, vocab=vocab))
    at = np.asarray(known, np.int64)
    natural[at] = np.where(good[:, None], np.maximum(nat, 0), 0)
    types, counts = heavy_isotopes(pfs, np.where(good[:, None], np.maximum(full - nat, 0), 0), vocab=vocab)
    fixed = np.zeros((n, types.shape[0]), np.int64)
    fixed[at] = counts
    ok[at] = good
    return natural, types, fixed, ok


def heavy_isotopes(peptidoforms: Sequence[Peptidoform], fixed: np.ndarray, *,
                   vocab: ModVocab = UNIMOD) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Per peptidoform (its fixed modifications placed), its fixed heavy
    atoms by isotope: ``fixed`` (``(N, E)``) counts, per element, its atoms
    that are one isotope each (its composition less its natural one), told
    apart here by which isotope each is: the heavy atoms its modifications
    name (``Modification.heavy_atoms``: SILAC's ¹³C₆¹⁵N₂, ``Label:18O(2)``,
    dimethyl's ²H₄), and the rest of an element the isotope its global
    label of that element names (``<13C>``), or else the element's heaviest
    natural isotope (an atom no rule names, which only a modification
    outside these rules could leave; the most it can lack). Returns the
    isotopes held (``(T, 2)`` int64: element index in ``ELEMENT_SYMBOLS``,
    mass number; sorted) and the counts (``(N, T)`` int64)."""
    from constellation.core.sequence.protein import _modref_lookup_key, _walk_modrefs

    fixed = np.asarray(fixed, np.int64)
    rows = np.flatnonzero((fixed > 0).any(axis=1))
    found: list[tuple[int, dict[tuple[int, int], int]]] = []
    for i in rows.tolist():
        pf = peptidoforms[i]
        named: dict[tuple[int, int], int] = {}
        for modref in _walk_modrefs(pf):
            if modref.cv == "INFO" or modref.formula is not None or (modref.accession is None and modref.name is None):
                continue
            for label, count in vocab.get(_modref_lookup_key(modref)).heavy_atoms.items():
                if int(count) > 0:
                    mass_number, symbol = parse_isotope_label(label)
                    key = (ELEMENT_SYMBOLS.index(symbol), int(mass_number))
                    named[key] = named.get(key, 0) + int(count)
        labels = {ELEMENT_SYMBOLS.index(sym): int(a) for a, sym in map(parse_isotope_label, pf.global_isotopes)}
        held: dict[tuple[int, int], int] = {}
        for e in np.flatnonzero(fixed[i] > 0).tolist():
            left = int(fixed[i, e])
            for key in sorted(k for k in named if k[0] == e):
                take = min(named[key], left)
                if take:
                    held[key] = held.get(key, 0) + take
                    left -= take
            if left:
                natural = [x.mass_number for x in ELEMENTS[ELEMENT_SYMBOLS[e]].isotopes if x.abundance > 0]
                key = (e, labels[e] if e in labels else max(natural, default=0))
                held[key] = held.get(key, 0) + left
        found.append((i, held))
    types = sorted({key for _, held in found for key in held})
    out = np.zeros((fixed.shape[0], len(types)), np.int64)
    column = {key: t for t, key in enumerate(types)}
    for i, held in found:
        for key, count in held.items():
            out[i, column[key]] = count
    return np.asarray(types, np.int64).reshape(-1, 2), out


def lighter_steps(isotopes: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """For fixed heavy isotopes (``(T, 2)``, as :func:`heavy_isotopes`), how
    many neutrons and how much mass (Da) each loses as its element's
    lightest natural isotope instead: ¹³C one and 1.00335, ¹⁸O two and
    2.00424. An isotope no heavier than that loses none."""
    isotopes = np.zeros((0, 2), np.int64) if isotopes is None else np.asarray(isotopes, np.int64).reshape(-1, 2)
    excess = np.zeros(isotopes.shape[0], np.int64)
    mass = np.zeros(isotopes.shape[0], np.float64)
    for t, (e, a) in enumerate(isotopes.tolist()):
        element = ELEMENTS[ELEMENT_SYMBOLS[e]]
        natural = [x for x in element.isotopes if x.abundance > 0]
        if not natural:
            continue
        light = min(natural, key=lambda x: x.mass_number)
        if a > light.mass_number:
            excess[t] = a - light.mass_number
            mass[t] = element.isotope_mass(a) - light.exact_mass
    return excess, mass


#: Per element (``ELEMENTS`` order), how many bins its heaviest natural
#: isotope lies above its lightest: the most extra neutrons an atom of it
#: can carry, 0 for an element of one natural isotope.
def _spans() -> np.ndarray:
    out = np.zeros(len(ELEMENTS), np.int64)
    for e, symbol in enumerate(ELEMENT_SYMBOLS):
        natural = [i.mass_number for i in ELEMENTS[symbol].isotopes if i.abundance > 0]
        if natural:
            out[e] = max(natural) - min(natural)
    return out


_SPANS = _spans()


def isotope_reach(compositions: FragmentCompositions) -> tuple[np.ndarray, np.ndarray]:
    """Per ion, the most extra neutrons its fragment and its complement can
    carry (int64; -1 where not modelled): its natural atoms' spans summed.
    P_F(i) is 0 past the fragment's reach, and J_F(i) =
    P_F(i) · Σ_k T_k · P_C(k − i) is 0 unless some transmitted precursor
    isotope k lies in [i, i + the complement's reach]: what the evidence
    gate holds a fragment isotope channel to (``sweep.evidence.
    possible_channels``; Codex's re-review of §1.3 found b1 M+9 of
    G + 24 W + K, whose glycine can carry eight, counted as evidence). The
    reach is structural, never a computed share compared with 0: the
    transform leaves noise of 10⁻¹⁸ where the share is exactly 0."""
    spans = _SPANS[compositions.columns]
    ok = compositions.modelled
    f = np.where(ok, compositions.fragment_counts @ spans, -1).astype(np.int64)
    c = np.where(ok, compositions.complement_counts @ spans, -1).astype(np.int64)
    return f, c


def _natural_offsets() -> list[np.ndarray]:
    """Per element (``ELEMENTS`` order), the extra neutrons its natural
    isotopes carry over its lightest (``[0]`` for none or one)."""
    out = []
    for symbol in ELEMENT_SYMBOLS:
        natural = sorted(i.mass_number for i in ELEMENTS[symbol].isotopes if i.abundance > 0)
        out.append(np.asarray([m - natural[0] for m in natural] if natural else [0], np.int64))
    return out


_OFFSETS = _natural_offsets()
#: Per element, the widest step between two of its natural isotopes (1 for
#: C, H, N, O, 2 for S, Cl, Br, Fe; 0 for an element of one).
_GAPS = np.asarray([int(np.diff(o).max()) if o.size > 1 else 0 for o in _OFFSETS], np.int64)


def _gapped(counts: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Per row of element ``counts`` (over ``columns``), whether the
    extra neutrons its atoms can carry might skip a number (True), or
    certainly run 0, 1, ..., its reach with none missing (False). The
    elements of steps of one build a run [0, R]; an atom of a gappier
    element, its steps at most R + 1 wide, extends it to R + its span with
    none missing; one wider might not (a lone ⁷⁹Br/⁸¹Br: 0 and 2, never 1).
    Exact for False, conservative for True (:func:`isotope_support`
    decides those)."""
    counts = np.asarray(counts, np.int64)
    gaps = _GAPS[columns]
    spans = _SPANS[columns]
    run = counts[:, gaps <= 1] @ spans[gaps <= 1]
    out = np.zeros(counts.shape[0], bool)
    for j in np.flatnonzero(gaps > 1)[np.argsort(gaps[gaps > 1], kind="stable")]:
        has = counts[:, j] > 0
        out |= has & (run + 1 < gaps[j])
        run = run + counts[:, j] * spans[j]
    return out


def isotope_gapped(compositions: FragmentCompositions) -> tuple[np.ndarray, np.ndarray]:
    """Per ion, whether its fragment's and its complement's possible extra
    neutrons might have a hole below their reach (:func:`isotope_reach`):
    False for every ion with a few carbons; True for a fragment of a lone
    bromine, whose M+1 is impossible (Codex's review of §1.3, M3). Not
    modelled: False (its reach is -1, unknown)."""
    ok = compositions.modelled
    f = _gapped(compositions.fragment_counts, compositions.columns) & ok
    c = _gapped(compositions.complement_counts, compositions.columns) & ok
    return f, c


def isotope_support(counts: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """The extra neutron counts one composition (element ``counts`` over
    ``columns``) can carry: a bool array over 0..its reach, True where some
    choice of its atoms' natural isotopes gives that many. Structural, never
    a computed probability compared with 0 (``isotope_reach``); for the few
    compositions :func:`isotope_gapped` flags, whose reach is small."""
    counts = np.asarray(counts, np.int64)
    columns = np.asarray(columns, np.int64)
    support = np.ones(1, bool)
    for e, n in zip(columns.tolist(), counts.tolist()):
        if n <= 0 or _SPANS[e] == 0:
            continue
        atom = np.zeros(int(_SPANS[e]) + 1, bool)
        atom[_OFFSETS[e]] = True
        power, n = atom, int(n)
        while n:  # by squaring: n atoms in log n convolutions
            if n & 1:
                support = np.convolve(support, power) > 0
            n >>= 1
            if n:
                power = np.convolve(power, power) > 0
    return support


def _compute_width(width: np.ndarray) -> np.ndarray:
    """The width each row is computed at: 40, doubled until it holds the row's own."""
    w = np.full(width.size, _COMPUTE_WIDTH, np.int64)
    while (w < width).any():
        w = np.where(w < width, w * 2, w)
    return w


def fragment_envelopes(
    compositions: FragmentCompositions,
    width: np.ndarray,
    *,
    tail: float = 1e-6,
) -> FragmentEnvelopes:
    """P_F and P_C of every ion of ``compositions``, ``width[j]`` isotopes
    each (its precursor's isolation-envelope length: J_F(i) = 0 for
    i ≥ width, so no more are needed), from ``isotope_distributions``.
    Fragments and complements are pooled and each distinct composition is
    computed once at its computing width (a b ion's fragment is the y ion's
    complement at the same bond, and one ion recurs at every charge and
    isotope); each row's values are its own composition's, whatever else
    is in the call. K, the columns, is the widest width asked of any row,
    modelled or not, so that a caller's ``(n, K)`` transmission fits
    whatever the rows are (Codex's review: it was the modelled rows'
    widest). ``tail`` cuts the fragment's own envelope for ``extent`` and
    ``truncated`` (``Isolation.tail``, 10⁻⁶, by default).

    P_F is exactly 0 past the fragment's reach and P_C past the
    complement's (:func:`isotope_reach`, the atoms' structure): the
    transform leaves noise of up to 10⁻¹⁶ there (1,764 of 2,981 such
    entries at width 40, the Claude review of §1.3), so J was positive at
    channels the gate holds impossible. A width is a whole number."""
    from constellation.core.validate import integral_array

    if not 0.0 < tail < 1.0:
        raise ValueError(f"tail must be in (0, 1); got {tail}")
    width = integral_array("width", width)
    n = width.size
    if n != compositions.reason.size:
        raise ValueError(f"{n} widths for {compositions.reason.size} ions")
    reason = compositions.reason.copy()
    reason[(reason == MODELLED) & (width < 1)] = NO_ENVELOPE
    ok = reason == MODELLED
    k_max = int(np.maximum(width, 0).max()) if n else 0
    p_f = np.full((n, k_max), np.nan)
    p_c = np.full((n, k_max), np.nan)
    extent = np.zeros(n, np.int64)
    truncated = np.full(n, np.nan)
    rows = np.flatnonzero(ok)
    if rows.size == 0:
        return FragmentEnvelopes(p_f, p_c, width, extent, truncated, reason)
    k = width[rows]
    computed = _compute_width(k)
    reach_f, reach_c = isotope_reach(compositions)
    # Every fragment and complement row with its computing width, each
    # distinct one computed once.
    pooled = np.concatenate([compositions.fragment_counts[rows], compositions.complement_counts[rows]])
    held = np.flatnonzero((pooled != 0).any(axis=0))
    keyed = np.column_stack([np.concatenate([computed, computed]), pooled[:, held]])
    distinct, inverse = _distinct_rows(keyed)
    dist_w = distinct[:, 0]
    counts = np.zeros((distinct.shape[0], len(ELEMENTS)), np.int64)
    counts[:, compositions.columns[held]] = distinct[:, 1:]
    tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for wv in np.unique(dist_w).tolist():
        sel = np.flatnonzero(dist_w == wv)
        tables[wv] = (sel, isotope_distributions(counts[sel], wv))
    m = rows.size
    f_of, c_of = inverse[:m], inverse[m:]
    for wv, (sel, dist) in tables.items():
        here = np.flatnonzero(computed == wv)
        if here.size == 0:
            continue
        # Each distinct row's place in this width's table.
        place = np.full(distinct.shape[0], -1, np.int64)
        place[sel] = np.arange(sel.size)
        f = dist[place[f_of[here]]]
        c = dist[place[c_of[here]]]
        r = rows[here]
        kk = width[r]
        # Nothing past an ion's reach: its atoms cannot carry more neutrons.
        f = np.where(np.arange(wv)[None, :] <= reach_f[r][:, None], f, 0.0)
        c = np.where(np.arange(wv)[None, :] <= reach_c[r][:, None], c, 0.0)
        mm = min(wv, k_max)  # a row's width is at most its computing width
        inside = np.arange(mm)[None, :] < kk[:, None]
        p_f[r] = 0.0
        p_c[r] = 0.0
        p_f[r, :mm] = np.where(inside, f[:, :mm], 0.0)
        p_c[r, :mm] = np.where(inside, c[:, :mm], 0.0)
        reached = np.cumsum(f, axis=1) >= 1.0 - tail
        first = np.where(reached.any(axis=1), np.argmax(reached, axis=1) + 1, wv)
        ext = np.minimum(first, kk)
        extent[r] = ext
        kept = np.where(np.arange(wv)[None, :] < ext[:, None], f, 0.0).sum(axis=1)
        truncated[r] = np.maximum(0.0, 1.0 - kept)
    return FragmentEnvelopes(p_f, p_c, width, extent, truncated, reason)


def joint_shares(
    p_fragment: np.ndarray,
    p_complement: np.ndarray,
    transmission: np.ndarray,
    isotope: np.ndarray | None = None,
) -> np.ndarray:
    """J_F(i) = P_F(i) · Σ_k T_k · P_C(k − i) for each row: ``(n, K)``
    arrays of the fragment's and the complement's isotope shares and the
    precursor isotopes' transmissions (zero past a row's own width). With
    ``isotope`` (``(n,)``), J at that isotope of each row (0 at K or
    beyond), else the whole ``(n, K)``. A row whose P_F is NaN (not
    modelled) gives NaN, and so does every row when K is 0: a modelled row
    has a width of at least 1, so arrays of no columns hold none (until
    Codex's review they gave 0, and an unmodelled query's value moved with
    whether a modelled one shared its batch). The sum runs over the shift
    d = k − i in increasing order, one vectorized step a shift, so a row's
    value is the same bits in either form and whatever its padding."""
    from constellation.core.validate import integral_array, probability_array

    # Shares and transmissions are probabilities (a row of P wholly NaN: not
    # modelled), and isotopes whole numbers: T = 5 gave J = 4.14 and an
    # isotope of 2.7 was read as 2 (the Claude review of §1.3).
    p_f = probability_array("P_F", p_fragment, nan_rows=True, slack=1e-9, distribution=True)
    p_c = probability_array("P_C", p_complement, nan_rows=True, slack=1e-9, distribution=True)
    t = probability_array("the transmissions", transmission, slack=1e-9)
    if p_f.shape != p_c.shape or p_f.shape != t.shape or p_f.ndim != 2:
        raise ValueError(f"P_F, P_C and T must be (n, K) arrays of one shape; got {p_f.shape}, {p_c.shape}, "
                         f"{t.shape}")  # fmt: skip
    n, k = p_f.shape
    if isotope is not None:
        iso = integral_array("a fragment isotope", isotope, lo=0)
        if iso.shape != (n,):
            raise ValueError(f"isotope must be one value per row; got {iso.shape} for {n} rows")
    if k == 0:
        return np.full(n if isotope is not None else (n, 0), np.nan)
    unmodelled = np.isnan(p_f).any(axis=1)
    if isotope is None:
        acc = np.zeros((n, k))
        for d in range(k):
            acc[:, : k - d] += t[:, d:] * p_c[:, d : d + 1]
        out = p_f * acc
        out[unmodelled] = np.nan
        return out
    rows = np.arange(n)
    acc = np.zeros(n)
    for d in range(k):
        at = iso + d
        inside = at < k
        acc += np.where(inside, t[rows, np.minimum(at, k - 1)] * p_c[:, d], 0.0)
    head = np.where(iso < k, p_f[rows, np.minimum(iso, k - 1)], 0.0)
    out = head * acc
    out[unmodelled] = np.nan
    return out
