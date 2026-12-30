"""Independent oracle for isotope envelopes (no production imports), from the
second Claude review of ladder-evidence §1.3 (its science probe ``oracle.py``,
kept as written but for this header, two unused names, and the counting
functions at the end). The third Claude review of §1.3 corrected its lighter
forms (a fixed heavy atom lacks its isotope's neutrons over its element's
lightest, ¹⁸O two, not one each), added dimethyl-d4, selenium and a custom
³⁴S label, placed lighter forms at their own masses, and bounded a
fragment's own isotopes by what its precursor's envelope sends.

Independent oracle for fragment isotope envelopes (no production imports).

Isotope masses: AME2020; abundances: IUPAC 2013 representative values (as NIST lists them).
Everything here is computed atom by atom with non-negative sums only.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction

# (mass number, exact mass, abundance)
ISO = {
    "H": [(1, 1.00782503223, 0.999885), (2, 2.01410177812, 0.000115)],
    "C": [(12, 12.0, 0.9893), (13, 13.00335483507, 0.0107)],
    "N": [(14, 14.00307400443, 0.99636), (15, 15.00010889888, 0.00364)],
    "O": [(16, 15.99491461957, 0.99757), (17, 16.99913175650, 0.00038), (18, 17.99915961286, 0.00205)],
    "S": [(32, 31.9720711744, 0.9499), (33, 32.9714589098, 0.0075), (34, 33.967867004, 0.0425),
          (36, 35.96708071, 0.0001)],
    "P": [(31, 30.97376199842, 1.0)],
    "Br": [(79, 78.9183376, 0.5069), (81, 80.9162897, 0.4931)],
    "Se": [(74, 73.922475934, 0.0089), (76, 75.919213704, 0.0937), (77, 76.919914154, 0.0763),
           (78, 77.91730928, 0.2377), (80, 79.9165218, 0.4961), (82, 81.9166995, 0.0873)],
}
HEAVY = {"13C": 13.00335483507, "15N": 15.00010889888, "18O": 17.99915961286, "2H": 2.01410177812,
         "34S": 33.967867004}
#: Each heavy isotope's element and its neutrons over the element's lightest
#: natural isotope: what one such atom lacks as that lightest isotope.
HEAVY_ELEMENT = {"13C": "C", "15N": "N", "18O": "O", "2H": "H", "34S": "S"}
EXCESS = {"13C": 1, "15N": 1, "18O": 2, "2H": 1, "34S": 2}
PROTON = 1.007276466812
DELTA = 1.00335483507  # 13C - 12C


def mono(el):  # most abundant isotope
    return max(ISO[el], key=lambda t: t[2])


def lightest(el):
    return min(ISO[el], key=lambda t: t[0])


RESIDUES = {
    "G": "C2H3NO", "A": "C3H5NO", "S": "C3H5NO2", "P": "C5H7NO", "V": "C5H9NO", "T": "C4H7NO2",
    "C": "C3H5NOS", "L": "C6H11NO", "I": "C6H11NO", "N": "C4H6N2O2", "D": "C4H5NO3", "Q": "C5H8N2O2",
    "K": "C6H12N2O", "E": "C5H7NO3", "M": "C5H9NOS", "H": "C6H7N3O", "F": "C9H9NO", "R": "C6H12N4O",
    "Y": "C9H9NO2", "W": "C11H10N2O",
}
# natural additions; labels as (natural element removed, heavy isotope added, count)
MODS = {
    "Oxidation": ("O", []),
    "Phospho": ("HPO3", []),
    "Carbamidomethyl": ("C2H3NO", []),
    "Acetyl": ("C2H2O", []),
    "Label:13C(6)15N(2)": ("", [("C", "13C", 6), ("N", "15N", 2)]),
    "Label:13C(6)15N(4)": ("", [("C", "13C", 6), ("N", "15N", 4)]),
    "Label:2H(4)": ("", [("H", "2H", 4)]),
    "Label:18O(2)": ("", [("O", "18O", 2)]),
    "Label:18O(1)": ("", [("O", "18O", 1)]),
    "Formula:Br": ("Br", []),
    "Formula:H-2": ("H-2", []),
    # Natural C2 and four deuterium added (none replaced): CH2 twice, as CHD2.
    "Dimethyl:2H(4)": ("C2", [(None, "2H", 4)]),
    "Delta:S(-1)Se(1)": ("S-1Se", []),
    # Isobaric tags (UNIMOD's compositions): natural atoms and heavy ones
    # added, none replaced (the fourth Claude review of §1.3, F2).
    "TMT6plex": ("C8H20NO2", [(None, "13C", 4), (None, "15N", 1)]),
    "TMTpro": ("C8H25NO3", [(None, "13C", 7), (None, "15N", 2)]),
    # A custom label of one ³⁴S for a natural S (registered by the test).
    "CUSTOM:34S": ("", [("S", "34S", 1)]),
}


def formula(s):
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(-?\d*)", s):
        out[el] = out.get(el, 0) + (int(n) if n not in ("", "-") else 1)
    return out


class Part:
    """natural atom counts + list of heavy atom masses (fixed isotopes)."""

    def __init__(self):
        self.nat = {}
        self.heavy = []

    def add(self, f, sign=1):
        for el, n in f.items():
            self.nat[el] = self.nat.get(el, 0) + sign * n

    def copy(self):
        p = Part()
        p.nat = dict(self.nat)
        p.heavy = list(self.heavy)
        return p

    def __add__(self, o):
        p = self.copy()
        p.add(o.nat)
        p.heavy += o.heavy
        return p

    def ok(self):
        return all(v >= 0 for v in self.nat.values())

    def mono_mass(self):
        return sum(n * mono(el)[1] for el, n in self.nat.items() if n) + sum(HEAVY[h] for h in self.heavy)


def residue_part(res, mods=(), labels=(), terminal_mods=()):
    """A residue in the chain: residue atoms (global labels convert chain atoms) plus mods (natural)."""
    p = Part()
    chain = formula(RESIDUES[res])
    for el, n in chain.items():
        lab = {"C": "13C", "N": "15N"}.get(el)
        if lab in labels:
            p.heavy += [lab] * n
        else:
            p.nat[el] = p.nat.get(el, 0) + n
    for m in list(mods) + list(terminal_mods):
        add, lab = MODS[m]
        p.add(formula(add))
        for el, iso, n in lab:
            if el is not None:
                p.nat[el] = p.nat.get(el, 0) - n
            p.heavy += [iso] * n
    return p


def peptide_parts(seq, mods=None, nterm=(), cterm=(), labels=()):
    """per residue Part; b holds prefix residues; N-term mods on residue 0, C-term on last (+ water on y)."""
    mods = mods or {}
    parts = []
    for i, r in enumerate(seq):
        tm = []
        if i == 0:
            tm += list(nterm)
        p = residue_part(r, mods.get(i, ()), labels, tm)
        parts.append(p)
    water = Part()
    water.add({"H": 2, "O": 1})
    cpart = Part()
    for m in cterm:
        add, lab = MODS[m]
        cpart.add(formula(add))
        for el, iso, n in lab:
            if el is not None:
                cpart.nat[el] = cpart.nat.get(el, 0) - n
            cpart.heavy += [iso] * n
    return parts, water + cpart  # the C-terminal OH + N-terminal H (= water) carry C-term mods


def fragment_parts(seq, ion, pos, **kw):
    parts, tail = peptide_parts(seq, **kw)
    whole = Part()
    for p in parts:
        whole = whole + p
    whole = whole + tail
    b = Part()
    for p in parts[: pos + 1]:
        b = b + p
    if ion == "b":
        f = b
    else:
        f = Part()
        for p in parts[pos + 1:]:
            f = f + p
        f = f + tail
    c = Part()
    c.nat = {el: whole.nat.get(el, 0) - f.nat.get(el, 0) for el in set(whole.nat) | set(f.nat)}
    # heavy: whole minus f's (multiset)
    hv = list(whole.heavy)
    for h in f.heavy:
        hv.remove(h)
    c.heavy = hv
    return f, c, whole


def envelope(nat, nbins):
    """Binned by extra neutrons above all-lightest; returns (P[k], Mmean_k) with Mmean the
    abundance-weighted mean summed natural mass in bin k. Atom-by-atom convolution, non-negative."""
    P = [0.0] * nbins
    M = [0.0] * nbins  # first moment: sum prob*mass
    P[0] = 1.0
    M[0] = 0.0
    for el, n in sorted(nat.items()):
        iso = ISO[el]
        tot = sum(a for _, _, a in iso)
        base = lightest(el)[0]
        atoms = [(m - base, mass, a / tot) for m, mass, a in iso]
        for _ in range(n):
            P2 = [0.0] * nbins
            M2 = [0.0] * nbins
            for k in range(nbins):
                if P[k] == 0.0:
                    continue
                for j, mass, a in atoms:
                    if k + j < nbins:
                        P2[k + j] += P[k] * a
                        M2[k + j] += M[k] * a + P[k] * a * mass
            P, M = P2, M2
    mean = [M[k] / P[k] if P[k] > 0 else float("nan") for k in range(nbins)]
    return P, mean


def reach(nat):
    return sum(n * (max(i[0] for i in ISO[el]) - min(i[0] for i in ISO[el])) for el, n in nat.items())


def offset(nat):
    return sum(n * (mono(el)[0] - lightest(el)[0]) for el, n in nat.items())


def joint(PF, PC, T):
    K = len(T)
    return [PF[i] * sum(T[k] * PC[k - i] for k in range(i, K) if k - i < len(PC)) if i < len(PF) else 0.0
            for i in range(K)]


def exact_joint_bruteforce(fnat, cnat, T):
    """Exact rational enumeration of isotopologues of F and C jointly (small compositions only)."""
    def dist(nat):
        d = {0: Fraction(1)}
        for el, n in nat.items():
            iso = ISO[el]
            base = lightest(el)[0]
            tot = sum(Fraction(a).limit_denominator(10**9) for _, _, a in iso)
            for _ in range(n):
                nd = {}
                for k, p in d.items():
                    for m, _, a in iso:
                        j = k + m - base
                        nd[j] = nd.get(j, 0) + p * Fraction(a).limit_denominator(10**9) / tot
                d = nd
        return d
    df, dc = dist(fnat), dist(cnat)
    out = [Fraction(0)] * len(T)
    for i, pf in df.items():
        for j, pc in dc.items():
            k = i + j
            if k < len(T) and i < len(T):
                out[i] += pf * pc * Fraction(T[k])
    return out, df, dc


# ── Own isotopes at a shadow position (added for the shadow tests) ─────


#: The PI's floor (2026-12-26): an isotope below this share of its ion's apex
#: is not its own. Restated here, not imported.
FLOOR = 1e-6


def lighter_masses(heavy, s):  # kept for reference; own_shifts uses lighter_ways
    """The masses (Da) a labelled ion lacks in each of its forms lacking
    ``s`` neutrons: each of its fixed heavy atoms (``heavy``, labels) its
    element's lightest isotope or not, the neutrons they lack summing to
    ``s`` (¹⁸O lacks two at once, so an 18O(2) ion has no form lacking 1)."""
    kinds = {}
    for h in heavy:
        kinds[h] = kinds.get(h, 0) + 1
    out = [0.0]
    need = [0]
    for h, n in sorted(kinds.items()):
        lost = HEAVY[h] - lightest(HEAVY_ELEMENT[h])[1]
        out, need = ([m + c * lost for m, r in zip(out, need) for c in range(n + 1) if r + c * EXCESS[h] <= s],
                     [r + c * EXCESS[h] for m, r in zip(out, need) for c in range(n + 1) if r + c * EXCESS[h] <= s])
    return [m for m, r in zip(out, need) if r == s]


def lighter_ways(heavy, enrichment=0.99):
    """Every way a labelled ion's fixed heavy atoms (``heavy``) can lack
    neutrons, each atom its element's lightest isotope with probability
    1 − p (``enrichment``: one atom fraction, or a dict by label): (neutrons
    lacked, mass lacked in Da, its probability over the fully labelled
    form's). Written for the fourth Claude review of §1.3 (the PI's purity
    floor) from the binomial, independently of production."""
    kinds = {}
    for h in heavy:
        kinds[h] = kinds.get(h, 0) + 1
    ways = [(0, 0.0, 1.0)]
    for h, n in sorted(kinds.items()):
        p = enrichment.get(h, 0.99) if isinstance(enrichment, dict) else enrichment
        lost = HEAVY[h] - lightest(HEAVY_ELEMENT[h])[1]
        step = [(c * EXCESS[h], c * lost, math.comb(n, c) * ((1 - p) / p) ** c if c else 1.0) for c in range(n + 1)]
        ways = [(s + a, m + b, r * q) for s, m, r in ways for a, b, q in step]
    return [w for w in ways if w[0] > 0 and w[2] > 0]


def envelope_top(nat, tail=FLOOR * 1e-6, nbins=200):
    """The last isotope (from M0) of a precursor's isolation envelope: where
    its cumulative share from M0 first reaches 1 − ``tail``. By default at
    the own rule's tail, the floor × 10⁻⁶ (decision (d) of the fourth
    Claude review of §1.3); the plan's own envelope stops at
    ``Isolation.tail``, 1e-6 by default."""
    P, _ = envelope(nat, nbins)
    total = 0.0
    for j, p in enumerate(P[offset(nat):]):
        total += p
        if total >= 1 - tail:
            return j
    raise ValueError("the envelope does not reach 1 - tail in nbins bins")


def joint_shares(nat, complement, top, nbins):
    """J(b) = P_F(b)·Σ_K P_C(K − b) over precursor isotopes K from M0 to M0 +
    ``top`` (bins from each composition's lightest isotopologue): what a
    fragment of the precursors its envelope sends carries."""
    pf, _ = envelope(nat, nbins)
    pc, _ = envelope(complement, nbins)
    base = offset(nat) + offset(complement)
    return [pf[b] * sum(pc[k - b] for k in range(base, base + top + 1) if 0 <= k - b < nbins) for b in range(nbins)]


def own_shifts(nat, heavy, mz, charge, isotope, bottom, top, shifts, spacing, *, on_spacing, ppm=20.0, nbins=None,
               floor=FLOOR, envelope_top=None, complement=None, enrichment=0.99):
    """The shifts k at which a channel's shadow position (``mz + k·spacing /
    charge``) lies on its ion's own isotope j = ``isotope + k`` (from its
    monoisotopic isotopologue, M0): one the ion can have that its plan
    places (``bottom..top``) or whose m/z is within ``ppm`` of the position.

    The ion is ``nat`` (its natural atoms by element) and ``heavy`` (its
    fixed heavy atoms, labels; 0 or None for none). It can have isotopes
    from its lightest form (each heavy atom its element's lightest isotope,
    and an element whose monoisotopic isotope is not its lightest, such as
    selenium, at its lightest: their depths summed) to its reach above M0.
    A fragment (``envelope_top`` not None) carries no more than its
    precursor's envelope sends plus what its ``complement`` can lie below
    its own M0 (selenium's six): ``envelope_top`` 0 is the monoisotopic
    isolation, where the floor is on its joint share J over M0 with its
    complement; above 0 a modelled envelope, whose top the oracle takes at
    the own rule's tail (the floor × 10⁻⁶) from the precursor's atoms (the
    fragment's and its complement's), and the floor on the fragment's own
    P_F. An isotope its natural atoms give whose share is below ``floor``
    of the apex is not its own. A lighter form lacking s neutrons
    (:func:`lighter_ways`, from each label's ``enrichment``) is convolved
    with the ion's natural bins: its component at natural bin t is isotope
    t − s, at M0 + (bin mean − M0 − mass lacked) / z, its share the way's
    probability over the full form's times P(t) over the natural apex; an
    isotope below M0 is near where its components within tolerance (and a
    natural bin there) sum to at least ``floor``, and placed where all of
    them do (any component above 0 at a floor of 0). Its channel of isotope ``isotope`` is at ``mz``, on the
    ¹³C spacing from M0 (``on_spacing``, an MS1 channel) or at that
    isotope's mean (a fragment's)."""
    heavy = list(heavy or [])
    shifts = list(shifts)
    ref = offset(nat)
    mu = sum(n * sum((m - lightest(el)[0]) * a for m, _, a in ISO[el]) / sum(a for *_, a in ISO[el])
             for el, n in nat.items() if n)
    nb = nbins or max(isotope + max(shifts) + 2, 40, int(mu + 6 * math.sqrt(max(mu, 1.0)) + 3)) + ref
    P, mean = envelope(nat, nb)
    apex_p = max(P)
    if envelope_top is None:
        share = P
        upper = reach(nat) - ref
    elif envelope_top == 0:
        share = joint_shares(nat, complement, 0, nb)
        upper = min(reach(nat) - ref, offset(complement))
    else:
        precursor = dict(nat)
        for el, n in complement.items():
            precursor[el] = precursor.get(el, 0) + n
        share = P
        upper = min(reach(nat) - ref, globals()["envelope_top"](precursor, tail=floor * 1e-6) + offset(complement)
                    if floor > 0 else reach(nat) - ref)
    apex = max(share)
    ways = lighter_ways(heavy, enrichment)
    low = -sum(EXCESS[h] for h in heavy) - ref
    mono_nat = sum(n * mono(el)[1] for el, n in nat.items() if n)
    at_m0 = mean[0] if ref == 0 else mono_nat
    if on_spacing:
        m0 = mz - isotope * DELTA / charge
    else:
        m0 = mz - (mean[isotope + ref] - at_m0) / charge
    out = []
    for k in shifts:
        j = isotope + k
        pos = mz + k * spacing / charge
        if not (low <= j <= upper):
            continue
        tol = ppm * 1e-6 * pos
        b = j + ref
        natural = 0 <= b < nb and P[b] > 0 and (j >= 0 or ref > 0)
        faint = 0 <= b < nb and share[b] < floor * apex
        near = False
        if natural and not faint:
            near = abs(m0 + (mean[b] - at_m0) / charge - pos) <= tol
        elif b >= 0 and not faint and j >= 0:
            near = abs(m0 + j * DELTA / charge - pos) <= tol
        placed = bottom <= j <= top and not faint
        if j < 0 and ways:
            # Below M0 a labelled ion's isotope j is its natural bin there
            # (selenium's) beside every lighter form's component there,
            # floored on their sum, near on the part within tolerance and
            # placed on the whole (the fifth Claude review of §1.3, F-1/F-2).
            g = share[b] / apex if natural else 0.0
            g_near = g if natural and abs(m0 + (mean[b] - at_m0) / charge - pos) <= tol else 0.0
            near_sum = total = 0.0
            any_near = False
            for s, lost, r in ways:
                t = j + s + ref
                if not 0 <= t < nb or P[t] <= 0:
                    continue
                c = r * P[t] / apex_p
                total += c
                if abs(m0 + (mean[t] - at_m0 - lost) / charge - pos) <= tol:
                    near_sum += c
                    any_near = any_near or c > 0
            if floor > 0:
                near = g_near + near_sum >= floor
                placed = bottom <= j <= top and g + total >= floor
            else:
                near = near or any_near
        if placed or near:
            out.append(k)
    return out


def precursor_atoms(seq, mods=None, labels=(), cterm=(), nterm=()):
    """A peptide's natural atoms and its fixed heavy atoms (labels)."""
    parts, tail = peptide_parts(seq, mods=mods, labels=labels, cterm=cterm, nterm=nterm)
    whole = tail
    for p in parts:
        whole = whole + p
    return {el: n for el, n in whole.nat.items() if n}, list(whole.heavy)


def fragment_atoms(seq, ion, pos, mods=None, labels=(), cterm=(), nterm=(), complement=False):
    """A b or y fragment's natural atoms (0-based ``pos`` as the plan's
    ``position``) and its fixed heavy atoms (labels); with ``complement``,
    also its complement's natural atoms."""
    f, c, _ = fragment_parts(seq, ion, pos, mods=mods, labels=labels, cterm=cterm, nterm=nterm)
    got = ({el: n for el, n in f.nat.items() if n}, list(f.heavy))
    return (*got, {el: n for el, n in c.nat.items() if n}) if complement else got


# ── A fragment's own water and ammonia losses (PI, 2026-12-27) ──────────

#: The single losses whose forms are an ion's own: H₂O and NH₃.
LOSSES = ({"H": 2, "O": 1}, {"N": 1, "H": 3})
_ENVELOPES = {}


def _envelope_cached(nat, nbins):
    key = (tuple(sorted(nat.items())), nbins)
    if key not in _ENVELOPES:
        _ENVELOPES[key] = envelope(nat, nbins)
    return _ENVELOPES[key]


def own_loss_shifts(nat, mz, charge, isotope, shifts, spacing, *, ppm=20.0, floor=FLOOR, highest=None, nbins=72,
                    m0=None):
    """The shifts k at which a fragment channel's shadow position (``mz +
    k·spacing / charge``, the channel its ion's isotope ``isotope``) lies
    within ``ppm`` of one of its ion's single water or ammonia loss forms'
    natural isotopes j (from the loss form's M0: within its atoms' reach,
    from its lightest form, at most ``highest``, None for no bound, and,
    with ``floor`` above 0, not below ``floor`` of the loss form's apex).
    ``nat`` is the ion's natural atoms; a loss they cannot give (a
    ``<18O>`` ion's water) is none of its, and its fixed heavy atoms are
    kept by every loss form. The ion's M0 is ``m0`` (its isotope-0
    channel's m/z, where the plan places its isotopes on a spacing: a
    selenium ion's), or the channel's m/z less its isotope's natural
    offset."""
    z = max(abs(charge), 1)
    _, mean_ion = _envelope_cached(nat, nbins)
    off_ion = offset(nat)
    # M0 is the monoisotopic isotopologue, not its bin's mean (a selenium
    # ion's bin holds lighter Se with heavier others too), as own_shifts.
    m0_mass = sum(n * mono(el)[1] for el, n in nat.items() if n)
    if m0 is None:
        m0 = mz - (mean_ion[off_ion + isotope] - m0_mass) / z
    tol = ppm * 1e-6
    out = set()
    for lost in LOSSES:
        left = {el: nat.get(el, 0) - lost.get(el, 0) for el in set(nat) | set(lost)}
        if any(v < 0 for v in left.values()):
            continue
        left = {el: v for el, v in left.items() if v}
        P, mean = _envelope_cached(left, nbins)
        off, apex = offset(left), max(P)
        top = reach(left) - off
        for b in range(nbins):
            j = b - off
            if j > top or (highest is not None and j > highest) or P[b] <= 0:
                continue
            if floor > 0 and P[b] < floor * apex:
                continue
            x = m0 - (m0_mass - mean[b]) / z
            for k in shifts:
                pos = mz + k * spacing / z
                if abs(pos - x) <= tol * pos:
                    out.add(k)
    return sorted(out)


def ion_highest(nat, *, floor=FLOOR, envelope_top=None, complement=None, nbins=80):
    """The most isotopes above M0 a fragment ion carries as its own, as
    :func:`own_shifts` bounds them (its reach; under the monoisotopic
    isolation, ``envelope_top`` 0, what its complement's lighter forms
    give, on its joint share; under a modelled one, its precursor's top
    at the own rule's tail; and, with ``floor`` above 0, its last isotope
    not below ``floor`` of its apex): what its loss forms' isotopes are
    held to."""
    ref = offset(nat)
    nb = nbins + ref
    P, _ = _envelope_cached(nat, nb)
    if envelope_top is None:
        share, upper = P, reach(nat) - ref
    elif envelope_top == 0:
        share = joint_shares(nat, complement, 0, nb)
        upper = min(reach(nat) - ref, offset(complement))
    else:
        precursor = dict(nat)
        for el, n in complement.items():
            precursor[el] = precursor.get(el, 0) + n
        share = P
        upper = (min(reach(nat) - ref, globals()["envelope_top"](precursor, tail=floor * 1e-6) + offset(complement))
                 if floor > 0 else reach(nat) - ref)
    if floor > 0:
        apex = max(share)
        upper = min(upper, max(b for b in range(nb) if share[b] >= floor * apex) - ref)
    return upper


def own_shifts_and_losses(nat, heavy, mz, charge, isotope, bottom, top, shifts, spacing, *, on_spacing,
                          floor=FLOOR, envelope_top=None, complement=None, **kw):
    """:func:`own_shifts` of a fragment channel with its ion's own water
    and ammonia losses (:func:`own_loss_shifts`, held to what the ion can
    carry, :func:`ion_highest`): the PI's decision of 2026-12-27."""
    own = own_shifts(nat, heavy, mz, charge, isotope, bottom, top, shifts, spacing, on_spacing=on_spacing,
                     floor=floor, envelope_top=envelope_top, complement=complement, **kw)
    m0 = mz - isotope * DELTA / max(abs(charge), 1) if on_spacing else None
    highest = ion_highest(nat, floor=floor, envelope_top=envelope_top, complement=complement)
    loss = own_loss_shifts(nat, mz, charge, isotope, shifts, spacing, ppm=kw.get("ppm", 20.0), floor=floor,
                           highest=highest, m0=m0)
    return sorted(set(own) | set(loss))
