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
scope, as for E). Pure: nothing here imports the sweep, which reaches it
through ``QueryBatch.fragment_envelope``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from constellation.core.chem.elements import ELEMENTS
from constellation.core.chem.isotopes import isotope_distributions
from constellation.core.chem.modifications import UNIMOD, ModVocab
from constellation.core.sequence.proforma import Peptidoform, TaggedMod, parse_isotope_label
from constellation.core.sequence.protein import natural_abundance_compositions
from constellation.massspec.peptide.ions import IonType, _validate_linear_peptidoform

__all__ = [
    "REASONS",
    "MODELLED",
    "FragmentCompositions",
    "FragmentEnvelopes",
    "fragment_compositions",
    "fragment_envelopes",
    "joint_shares",
]

#: Why an ion has no model, as a code into this tuple (0: it has one).
REASONS = ("modelled", "no_peptide", "ion_type", "neutral_loss", "composition_unknown", "no_envelope")
MODELLED, NO_PEPTIDE, ION_TYPE, NEUTRAL_LOSS, COMPOSITION_UNKNOWN, NO_ENVELOPE = range(len(REASONS))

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
    fragment and its complement (``(n, E)`` int64, ``ELEMENT_SYMBOLS``
    order; zero where not modelled) and why it is not modelled
    (``reason``, a code into :data:`REASONS`; 0 where it is)."""

    fragment: np.ndarray
    complement: np.ndarray
    reason: np.ndarray

    @property
    def modelled(self) -> np.ndarray:
        return self.reason == MODELLED

    @property
    def precursor(self) -> np.ndarray:
        """F + C: the precursor's natural composition, for every modelled ion."""
        return self.fragment + self.complement


@dataclass(frozen=True)
class FragmentEnvelopes:
    """Per ion, ``(n, K)`` float64: ``fragment`` P_F and ``complement``
    P_C, each isotope's share of the whole distribution, zero past the
    ion's ``width`` and NaN in a row not modelled; K is the widest
    ``width``. ``extent`` is how many of the fragment's isotopes reach a
    cumulative 1 − tail (at most ``width``), ``truncated`` the share of
    P_F beyond them; ``reason`` as :class:`FragmentCompositions`', or
    ``no_envelope`` where the width is below 1."""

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


def _prefix(pf: Peptidoform, position: int) -> Peptidoform:
    """Residues 0..position of ``pf`` (placed) as a peptide: their
    modifications, the N-terminal ones and the same global labels."""
    return Peptidoform(
        sequence=pf.sequence[: position + 1],
        residue_mods={i: m for i, m in pf.residue_mods.items() if i <= position},
        n_term_mods=pf.n_term_mods,
        global_isotopes=pf.global_isotopes,
    )


def _bare_mass(pf: Peptidoform) -> bool:
    """Whether a modification of ``pf`` is a mass alone, whose atoms are
    not known (``peptide_composition`` refuses it)."""
    refs = [t.mod for t in (*pf.n_term_mods, *pf.c_term_mods, *(t for v in pf.residue_mods.values() for t in v))]
    refs += [m for m, _ in pf.fixed_mods]
    return any(
        m is not None and m.mass_delta is not None and m.accession is None and m.name is None
        and m.formula is None and m.glycan is None and m.cv != "INFO"
        for m in refs
    )  # fmt: skip


def fragment_compositions(
    peptidoforms: Sequence[Peptidoform],
    peptide: np.ndarray,
    ion_type: np.ndarray,
    position: np.ndarray,
    loss: np.ndarray | None = None,
    *,
    vocab: ModVocab = UNIMOD,
) -> FragmentCompositions:
    """The fragment and complement compositions of ions: ion ``j`` is
    ``ion_type[j]`` (an ``IonType`` value) at bond ``position[j]`` of
    ``peptidoforms[peptide[j]]`` (-1 for none), with neutral loss
    ``loss[j]`` (0 for none). Bonds are the ladder's: a b ion holds
    residues 0..position, a y ion the rest.

    b's fragment is its prefix peptide (residues 0..position, their
    modifications, the N-terminal ones, the same global labels) less H₂O; y's
    is the whole less b's; the complement is the whole less the fragment,
    so the two sum to the precursor's natural composition exactly. Every
    prefix of every peptide is one ``natural_abundance_compositions`` call.

    Not modelled (``reason``): no peptide, an ion type other than b and y,
    a neutral loss, a peptide whose composition is not known (a bare mass
    delta), or a prefix whose natural atoms would go below zero (a heavy
    modification placed on a residue lacking the atoms it names, which
    the composition clamps). Refused (``ValueError``): a global label on H
    or O, and a peptidoform the linear fragment ladder refuses."""
    peptide = np.asarray(peptide, np.int64)
    ion_type = np.asarray(ion_type, np.int64)
    position = np.asarray(position, np.int64)
    n = peptide.size
    n_el = len(ELEMENTS)
    reason = np.zeros(n, np.int8)
    reason[~np.isin(ion_type, [int(IonType.B), int(IonType.Y)])] = ION_TYPE
    if loss is not None:
        reason[(np.asarray(loss) > 0) & (reason == MODELLED)] = NEUTRAL_LOSS
    reason[peptide < 0] = NO_PEPTIDE
    fragment = np.zeros((n, n_el), np.int64)
    complement = np.zeros((n, n_el), np.int64)

    used = np.unique(peptide[reason == MODELLED])
    placed: list[Peptidoform] = []
    unknown = np.zeros(used.size, bool)
    for u, p in enumerate(used.tolist()):
        pf = peptidoforms[p]
        for label in pf.global_isotopes:
            if parse_isotope_label(label)[1] in _REFUSED_LABEL_ELEMENTS:
                raise ValueError(
                    f"{label!r}: a global label on H or O is not modelled by the fragment isotope envelope. "
                    "A b ion's composition is its prefix less the water it loses, taken as natural atoms, "
                    "which under such a label would come off the labelled chain; and deuterium on "
                    "exchangeable hydrogens is not fixed by the label"
                )
        _validate_linear_peptidoform(pf)
        unknown[u] = _bare_mass(pf)
        placed.append(_placed(pf))
    which = np.searchsorted(used, peptide)
    ok = reason == MODELLED
    if used.size:
        bad = ok.copy()
        bad[ok] = unknown[which[ok]]
        reason[bad] = COMPOSITION_UNKNOWN
        ok &= ~bad
    if not ok.any():
        return FragmentCompositions(fragment, complement, reason)

    lengths = np.fromiter((len(pf.sequence) for pf in placed), np.int64, len(placed))
    at = np.flatnonzero(ok)
    pos = position[at]
    length = lengths[which[at]]
    out = (pos < 0) | (pos > length - 2)
    if out.any():
        j = int(at[np.flatnonzero(out)[0]])
        raise ValueError(f"ion {j}: bond position {int(position[j])} out of range for a peptide of length "
                         f"{int(lengths[which[j]])} (bonds 0..length − 2)")  # fmt: skip
    # One composition call: every used peptide whole, then each distinct
    # (peptide, bond) prefix.
    keep = np.flatnonzero(~unknown)
    key = which[at] * (int(lengths.max()) + 1) + pos
    prefixes, prefix_of = np.unique(key, return_inverse=True)
    stride = int(lengths.max()) + 1
    batch = [placed[u] for u in keep.tolist()]
    batch += [_prefix(placed[int(k // stride)], int(k % stride)) for k in prefixes.tolist()]
    counts = natural_abundance_compositions(batch, vocab=vocab).numpy().astype(np.int64)
    whole_row = np.full(used.size, -1, np.int64)
    whole_row[keep] = np.arange(keep.size)
    whole = counts[whole_row[which[at]]]
    water = np.zeros(n_el, np.int64)
    water[ELEMENTS.index("H")] = 2
    water[ELEMENTS.index("O")] = 1
    b_part = counts[keep.size + prefix_of.reshape(-1)] - water
    is_b = ion_type[at] == int(IonType.B)
    f = np.where(is_b[:, None], b_part, whole - b_part)
    c = whole - f
    negative = (f < 0).any(axis=1) | (c < 0).any(axis=1)
    fragment[at[~negative]] = f[~negative]
    complement[at[~negative]] = c[~negative]
    reason[at[negative]] = COMPOSITION_UNKNOWN
    return FragmentCompositions(fragment, complement, reason)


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
    i ≥ width, so no more are needed), from ``isotope_distributions``, one
    call per computing width for the fragments and one for the
    complements. Each row's values are its own composition's, whatever
    else is in the call. ``tail`` cuts the fragment's own envelope for
    ``extent`` and ``truncated`` (``Isolation.tail``, 10⁻⁶, by default)."""
    if not 0.0 < tail < 1.0:
        raise ValueError(f"tail must be in (0, 1); got {tail}")
    width = np.asarray(width, np.int64)
    n = width.size
    if n != compositions.reason.size:
        raise ValueError(f"{n} widths for {compositions.reason.size} ions")
    reason = compositions.reason.copy()
    reason[(reason == MODELLED) & (width < 1)] = NO_ENVELOPE
    ok = reason == MODELLED
    k_max = int(width[ok].max()) if ok.any() else 0
    p_f = np.full((n, k_max), np.nan)
    p_c = np.full((n, k_max), np.nan)
    extent = np.zeros(n, np.int64)
    truncated = np.full(n, np.nan)
    rows = np.flatnonzero(ok)
    if rows.size:
        k = width[rows]
        computed = _compute_width(k)
        for w in np.unique(computed).tolist():
            sel = rows[computed == w]
            kk = width[sel]
            f = isotope_distributions(compositions.fragment[sel], w)
            c = isotope_distributions(compositions.complement[sel], w)
            m = min(w, k_max)  # a row's width is at most its computing width
            inside = np.arange(m)[None, :] < kk[:, None]
            p_f[sel] = 0.0
            p_c[sel] = 0.0
            p_f[sel, :m] = np.where(inside, f[:, :m], 0.0)
            p_c[sel, :m] = np.where(inside, c[:, :m], 0.0)
            reached = np.cumsum(f, axis=1) >= 1.0 - tail
            first = np.where(reached.any(axis=1), np.argmax(reached, axis=1) + 1, w)
            ext = np.minimum(first, kk)
            extent[sel] = ext
            kept = np.where(np.arange(w)[None, :] < ext[:, None], f, 0.0).sum(axis=1)
            truncated[sel] = np.maximum(0.0, 1.0 - kept)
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
    modelled) gives NaN. The sum runs over the shift d = k − i in
    increasing order, one vectorized step a shift, so a row's value is the
    same bits in either form and whatever its padding."""
    p_f = np.asarray(p_fragment, np.float64)
    p_c = np.asarray(p_complement, np.float64)
    t = np.asarray(transmission, np.float64)
    if p_f.shape != p_c.shape or p_f.shape != t.shape or p_f.ndim != 2:
        raise ValueError(f"P_F, P_C and T must be (n, K) arrays of one shape; got {p_f.shape}, {p_c.shape}, "
                         f"{t.shape}")  # fmt: skip
    n, k = p_f.shape
    unmodelled = np.isnan(p_f).any(axis=1) if k else np.zeros(n, bool)
    if isotope is None:
        acc = np.zeros((n, k))
        for d in range(k):
            acc[:, : k - d] += t[:, d:] * p_c[:, d : d + 1]
        out = p_f * acc
        out[unmodelled] = np.nan
        return out
    iso = np.asarray(isotope, np.int64)
    if iso.shape != (n,):
        raise ValueError(f"isotope must be one value per row; got {iso.shape} for {n} rows")
    if (iso < 0).any():
        raise ValueError("a fragment isotope is >= 0")
    rows = np.arange(n)
    acc = np.zeros(n)
    for d in range(k):
        at = iso + d
        inside = at < k
        acc += np.where(inside, t[rows, np.minimum(at, k - 1)] * p_c[:, d], 0.0)
    head = np.where(iso < k, p_f[rows, np.minimum(iso, max(k - 1, 0))], 0.0) if k else np.zeros(n)
    out = head * acc
    out[unmodelled] = np.nan
    return out
