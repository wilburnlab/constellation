"""An independent own-isotope oracle, written by the science reviewer of
the fifth Claude review of §1.3 (f13e) and vendored here: it imports no
production code (numpy and math only) and enumerates every way of
incomplete labelling by brute force. Its ``summed`` rule (added for the
fix of F-1 and F-2) floors an isotope's components as a natural isotope
is floored: near on those within tolerance, placed on all of them (at a
floor of 0 its ``intended`` rule). ``tests/_own_isotope_oracle.py`` is the
other, older oracle; the two agree with production on every case run.

Physics:
- natural atoms: exact binned convolution (neutrons above each element's lightest isotope),
  tracking each bin's probability and its first mass moment;
- labelled atoms (fixed heavy isotopes) at enrichment p: a way lacking m of n atoms of a label
  isotope has share C(n,m) ((1-p)/p)^m of the fully labelled form's; ways multiply across isotopes;
  each way convolved with the natural bins: component at isotope j = t - s (t natural bin from M0,
  s neutrons lacked), mass M0 + offset(t) - lost;
- monoisotopic = every natural atom its most abundant isotope (Se: 80Se), reference = neutrons of the
  monoisotopic form above the lightest form.
Typed constants: AME2020 masses, IUPAC 2013 representative abundances.
"""
from __future__ import annotations

import itertools
import math
import re

import numpy as np

ISO = {  # element: [(neutrons above lightest, mass, abundance)]
    "H": [(0, 1.00782503223, 0.999885), (1, 2.01410177812, 0.000115)],
    "C": [(0, 12.0, 0.9893), (1, 13.00335483507, 0.0107)],
    "N": [(0, 14.00307400443, 0.99636), (1, 15.00010889888, 0.00364)],
    "O": [(0, 15.99491461957, 0.99757), (1, 16.99913175650, 0.00038), (2, 17.99915961286, 0.00205)],
    "S": [(0, 31.9720711744, 0.9499), (1, 32.9714589098, 0.0075), (2, 33.967867004, 0.0425),
          (4, 35.96708071, 0.0001)],
    "P": [(0, 30.97376199842, 1.0)],
    "Se": [(0, 73.922475934, 0.0089), (2, 75.919213704, 0.0937), (3, 76.919914154, 0.0763),
           (4, 77.91730928, 0.2377), (6, 79.9165218, 0.4961), (8, 81.9166995, 0.0873)],
}
HEAVY = {"13C": ("C", 1, 13.00335483507 - 12.0), "15N": ("N", 1, 15.00010889888 - 14.00307400443),
         "18O": ("O", 2, 17.99915961286 - 15.99491461957), "2H": ("H", 1, 2.01410177812 - 1.00782503223)}
PROTON = 1.007276466812
DC13 = 13.00335483507 - 12.0
SPACING = 1.000495
SHIFTS = list(range(-23, -3)) + list(range(4, 24))
TOL_PPM = 20.0
W = 80

RES = {"G": "C2H3NO", "A": "C3H5NO", "S": "C3H5NO2", "P": "C5H7NO", "V": "C5H9NO", "T": "C4H7NO2",
       "C": "C3H5NOS", "L": "C6H11NO", "I": "C6H11NO", "N": "C4H6N2O2", "D": "C4H5NO3", "Q": "C5H8N2O2",
       "K": "C6H12N2O", "E": "C5H7NO3", "M": "C5H9NOS", "H": "C6H7N3O", "F": "C9H9NO", "R": "C6H12N4O",
       "Y": "C9H9NO2", "W": "C11H10N2O"}
# name: (natural delta formula (may be negative), {heavy: count} -- the heavy atoms replace natural ones of
#        their element already counted in the delta/residue)
MODS = {
    "Label:13C(6)15N(2)": ("", {"13C": 6, "15N": 2}),
    "Label:13C(6)15N(4)": ("", {"13C": 6, "15N": 4}),
    "Label:18O(2)": ("", {"18O": 2}),
    "Label:18O(1)": ("", {"18O": 1}),
    "Dimethyl:2H(4)": ("C2H4", {"2H": 4}),
    "TMT6plex": ("C12H20N2O2", {"13C": 4, "15N": 1}),
    "TMTpro": ("C15H25N3O3", {"13C": 7, "15N": 2}),
    "Delta:S(-1)Se(1)": ("S-1Se", {}),
    "Oxidation": ("O", {}),
    "Carbamidomethyl": ("C2H3NO", {}),
}


def formula(s):
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(-?\d*)", s):
        out[el] = out.get(el, 0) + (int(n) if n not in ("", "-") else (-1 if n == "-" else 1))
    return out


class Ion:
    def __init__(self, nat=None, heavy=None):
        self.nat = dict(nat or {})
        self.heavy = dict(heavy or {})

    def add_formula(self, f, sign=1):
        for el, n in f.items():
            self.nat[el] = self.nat.get(el, 0) + sign * n

    def add_mod(self, name):
        delta, heavy = MODS[name]
        self.add_formula(formula(delta))
        for h, c in heavy.items():
            el = HEAVY[h][0]
            self.nat[el] -= c  # the heavy atom replaces a natural one
            self.heavy[h] = self.heavy.get(h, 0) + c

    def merged(self, other):
        r = Ion(self.nat, self.heavy)
        for k, v in other.nat.items():
            r.nat[k] = r.nat.get(k, 0) + v
        for k, v in other.heavy.items():
            r.heavy[k] = r.heavy.get(k, 0) + v
        return r


def parse(seq):
    """'[TMTpro]-PEPTK[TMTpro]IDEK-[Label:18O(2)]' -> list of residues with mods, nterm mods, cterm mods."""
    nterm, cterm = [], []
    m = re.match(r"^((?:\[[^\]]+\])+)-", seq)
    if m:
        nterm = re.findall(r"\[([^\]]+)\]", m.group(1))
        seq = seq[m.end():]
    m = re.search(r"-((?:\[[^\]]+\])+)$", seq)
    if m:
        cterm = re.findall(r"\[([^\]]+)\]", m.group(1))
        seq = seq[:m.start()]
    res = []
    for aa, mods in re.findall(r"([A-Z])((?:\[[^\]]+\])*)", seq):
        res.append((aa, re.findall(r"\[([^\]]+)\]", mods)))
    return res, nterm, cterm


def residue_ion(aa, mods):
    ion = Ion(formula(RES[aa]))
    for m in mods:
        ion.add_mod(m)
    return ion


def precursor(seq):
    res, nt, ct = parse(seq)
    ion = Ion(formula("H2O"))
    for aa, mods in res:
        ion = ion.merged(residue_ion(aa, mods))
    for m in nt + ct:
        ion.add_mod(m)
    return ion


def fragment(seq, kind, n):
    """b_n (N-terminal n residues, + N-term mods) or y_n (C-terminal n residues + H2O + C-term mods), neutral."""
    res, nt, ct = parse(seq)
    if kind == "b":
        ion = Ion()
        for aa, mods in res[:n]:
            ion = ion.merged(residue_ion(aa, mods))
        for m in nt:
            ion.add_mod(m)
    else:
        ion = Ion(formula("H2O"))
        for aa, mods in res[len(res) - n:]:
            ion = ion.merged(residue_ion(aa, mods))
        for m in ct:
            ion.add_mod(m)
    return ion


def complement(seq, kind, n):
    res, _, _ = parse(seq)
    return fragment(seq, "y" if kind == "b" else "b", len(res) - n)


def mono_mass(ion):
    m = 0.0
    for el, n in ion.nat.items():
        best = max(ISO[el], key=lambda x: x[2])
        m += n * best[1]
    for h, c in ion.heavy.items():
        el, _, d = HEAVY[h]
        m += c * (ISO[el][0][1] + d)
    return m


def reference(ion):
    return sum(n * max(ISO[el], key=lambda x: x[2])[0] for el, n in ion.nat.items())


def _conv(a, b):
    (pa, ma), (pb, mb) = a, b
    p = np.convolve(pa, pb)[:W]
    m = (np.convolve(ma, pb) + np.convolve(pa, mb))[:W]
    return p, m


def natural_bins(ion):
    """P[b], mean mass of bin b (b neutrons above the lightest form)."""
    p = np.zeros(W)
    p[0] = 1.0
    acc = (p, np.zeros(W))
    for el, n in ion.nat.items():
        if n == 0:
            continue
        assert n > 0, (el, n)
        one_p = np.zeros(W)
        one_m = np.zeros(W)
        for nb, mass, ab in ISO[el]:
            one_p[nb] += ab
            one_m[nb] += ab * mass
        base = (one_p, one_m)
        res = None
        k = n
        while k:
            if k & 1:
                res = base if res is None else _conv(res, base)
            k >>= 1
            if k:
                base = _conv(base, base)
        acc = _conv(acc, res)
    P, PM = acc
    mean = np.where(P > 0, PM / np.where(P > 0, P, 1), np.nan)
    return P, mean


def components(ion, enrichment=0.99, label_enrichment=None):
    """All (j, offset Da from M0, share of the natural apex, kind) of the ion.  kind 'nat' or 'form'."""
    P, mean = natural_bins(ion)
    ref = reference(ion)
    heavy_mass = sum(c * (ISO[HEAVY[h][0]][0][1] + HEAVY[h][2]) for h, c in ion.heavy.items())
    # natural mono mass excluding heavy: the lightest-form mass of bin ref is the natural M0
    m0 = mono_mass(ion)
    apex = P.max()
    out = []
    for b in range(W):
        if P[b] <= 0:
            continue
        off = mean[b] + heavy_mass - m0
        out.append((b - ref, off, P[b] / apex, "nat", 1.0, 0))
    hv = [(h, c) for h, c in ion.heavy.items() if c > 0]
    if hv:
        ranges = [range(c + 1) for _, c in hv]
        for combo in itertools.product(*ranges):
            if sum(combo) == 0:
                continue
            ratio, s, lost = 1.0, 0, 0.0
            for (h, c), m in zip(hv, combo):
                p = (label_enrichment or {}).get(h, enrichment)
                ratio *= math.comb(c, m) * ((1 - p) / p) ** m
                s += m * HEAVY[h][1]
                lost += m * HEAVY[h][2]
            for b in range(W):
                if P[b] <= 0:
                    continue
                t = b - ref
                share = ratio * P[b] / apex
                off = mean[b] + heavy_mass - m0 - lost
                out.append((t - s, off, share, "form", ratio, s))
    return out


def own_shifts(comps, m0mz, z, channel_mz, i, bottom, top, floor=1e-6, highest=None, rule="intended",
               forms_above=False):
    """Shifts k at which channel (isotope i, m/z channel_mz) lands on an own isotope.

    rule 'intended': an isotope j is own if (a) placed (bottom <= j <= top) and its total share
    (natural bin + every form component at j) is >= floor, or (b) a component at j with share >= floor
    lies within tolerance (per component).  'any-sum': (b) on the sum of components within tolerance.
    'summed': (b) on that sum at a floor above 0, as 'intended' at 0 (the fix of F-1 and F-2).
    Forms only judged below M0 unless forms_above."""
    out = []
    by_j = {}
    for c in comps:
        by_j.setdefault(c[0], []).append(c)
    for k in SHIFTS:
        j = i + k
        if highest is not None and j > highest:
            continue
        cs = [c for c in by_j.get(j, []) if c[3] == "nat" or forms_above or j < 0]
        if not cs:
            continue
        pos = channel_mz + k * SPACING / z
        half = pos * TOL_PPM * 1e-6
        tot = sum(c[2] for c in cs)
        nat_share = sum(c[2] for c in cs if c[3] == "nat")
        has_nat = any(c[3] == "nat" for c in cs)
        if rule == "prod-placed":  # production's: a form-only isotope below M0 placed is own whatever its share
            placed = bottom <= j <= top and (not has_nat or nat_share >= floor or floor == 0)
        else:
            placed = bottom <= j <= top and tot >= floor if floor > 0 else bottom <= j <= top
        near = any((c[2] >= floor if floor > 0 else c[2] > 0) and abs(pos - (m0mz + c[1] / z)) <= half
                   for c in cs)
        if rule == "any-sum":
            near = sum(c[2] for c in cs if abs(pos - (m0mz + c[1] / z)) <= half) >= floor
        if rule == "summed" and floor > 0:  # every component at j, as a natural isotope's bin sums them
            near = sum(c[2] for c in cs if abs(pos - (m0mz + c[1] / z)) <= half) >= floor
        if placed or near:
            out.append(k)
    return out
