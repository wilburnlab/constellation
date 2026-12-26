"""Independent oracle for isotope envelopes (no production imports), from the
second Claude review of ladder-evidence §1.3 (its science probe ``oracle.py``,
kept as written but for this header, two unused names, and the counting
functions at the end).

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
        return sum(n * mono(el)[1] for el, n in self.nat.items() if n) + sum(self.heavy)


def residue_part(res, mods=(), labels=(), terminal_mods=()):
    """A residue in the chain: residue atoms (global labels convert chain atoms) plus mods (natural)."""
    p = Part()
    chain = formula(RESIDUES[res])
    for el, n in chain.items():
        lab = {"C": "13C", "N": "15N"}.get(el)
        if lab in labels:
            p.heavy += [HEAVY[lab]] * n
        else:
            p.nat[el] = p.nat.get(el, 0) + n
    for m in list(mods) + list(terminal_mods):
        add, lab = MODS[m]
        p.add(formula(add))
        for el, iso, n in lab:
            p.nat[el] = p.nat.get(el, 0) - n
            p.heavy += [HEAVY[iso]] * n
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
            cpart.nat[el] = cpart.nat.get(el, 0) - n
            cpart.heavy += [HEAVY[iso]] * n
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


def own_shifts(nat, heavy, mz, charge, isotope, bottom, top, shifts, spacing, *, on_spacing, ppm=20.0, nbins=None,
               floor=FLOOR):
    """The shifts k at which a channel's shadow position (``mz + k·spacing /
    charge``) lies on its ion's own isotope ``isotope + k``: one the ion can
    have (from ``-heavy``, its labelled atoms each one lighter, to its reach)
    that its plan places (``bottom..top``) or whose abundance-weighted mean
    m/z is within ``ppm`` of the position. The ion is ``nat`` (its natural
    atoms by element) and ``heavy`` labelled atoms; its channel of isotope
    ``isotope`` is at ``mz``, on the ¹³C spacing from M0 (``on_spacing``, an
    MS1 channel) or at that isotope's mean (a fragment's). An isotope whose
    share is below ``floor`` of the envelope's apex is not the ion's own."""
    shifts = list(shifts)
    nb = nbins or max(isotope + max(shifts) + 2, 40)
    P, mean = envelope(nat, nb)
    apex = max(P)
    top_reach = reach(nat)
    if on_spacing or isotope < 0:
        m0 = mz - isotope * DELTA / charge
    else:
        m0 = mz - (mean[isotope] - mean[0]) / charge
    out = []
    for k in shifts:
        j = isotope + k
        pos = mz + k * spacing / charge
        if not (-heavy <= j <= top_reach):
            continue
        if 0 <= j < len(P) and P[j] < floor * apex:
            continue
        if j >= 0 and j < len(P) and P[j] > 0:
            own = m0 + (mean[j] - mean[0]) / charge
        else:
            own = m0 + j * DELTA / charge
        if bottom <= j <= top or abs(own - pos) <= ppm * 1e-6 * pos:
            out.append(k)
    return out


def precursor_atoms(seq, mods=None, labels=()):
    """A peptide's natural atoms and how many are labelled."""
    parts, tail = peptide_parts(seq, mods=mods, labels=labels)
    whole = tail
    for p in parts:
        whole = whole + p
    return dict(whole.nat), len(whole.heavy)


def fragment_atoms(seq, ion, pos, mods=None, labels=()):
    """A b or y fragment's natural atoms (0-based ``pos`` as the plan's
    ``position``) and how many are labelled."""
    f, _, _ = fragment_parts(seq, ion, pos, mods=mods, labels=labels)
    return dict(f.nat), len(f.heavy)
