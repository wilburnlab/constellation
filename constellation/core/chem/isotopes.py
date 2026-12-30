"""Isotope distributions — binned and isotopologue-resolved.

Two complementary APIs because real isotope chemistry has two natural
representations:

    binned (M+0, M+1, M+2, ...)
        One number per integer mass offset, peaks placed at
        `monoisotopic + k * ISOTOPE_MASS_DIFF` (¹³C-spacing approximation).
        Fast, the cartographer-equivalent path, what every low/medium-res
        MS scoring loop wants. Implemented by FFT polynomial multiplication
        of per-element abundance vectors keyed by mass-number offset.

    isotopologue-resolved
        Every distinct combination of isotopes as a separate
        `(exact_mass, abundance)` peak. ¹⁵N and ¹³C produce DISTINCT peaks
        at the same nominal mass. Used at high-res MS, in heavy-isotope
        labeled samples, and by NMR-adjacent code that needs exact masses.

Approximation contract
----------------------
`isotope_distribution` and `isotope_envelope` use the binned ¹³C-spacing
approximation: peak abundances are exact (FFT of per-element abundance
polynomials), but peak *masses* are placed at `mono + k · 1.0033548378 Da`.
This is correct to within a few ppm for natural-abundance organic
molecules at low/medium-res MS, and matches cartographer bit-for-bit.
For high-res MS (≥30K resolving power), heavy-isotope-labeled samples
(¹⁵N SILAC, ²H labeling), or NMR-adjacent applications needing exact
isotopologue masses, use `isotopologue_distribution` or
`isotope_envelope_exact`.

Both APIs accept `Composition` objects or raw count tensors.
"""

from __future__ import annotations

from typing import Literal

import functools

import numpy as np
import torch

from constellation.core.chem.elements import ELEMENT_SYMBOLS, ELEMENTS, ISOTOPE_MASS_DIFF
from constellation.core.chem.composition import Composition

# ──────────────────────────────────────────────────────────────────────
# Binned (M+k) API — FFT polynomial multiplication
# ──────────────────────────────────────────────────────────────────────


def _poly_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Polynomial multiplication via FFT (convolution of coefficient vectors)."""
    n = len(a) + len(b) - 1
    fa = torch.fft.rfft(a.double(), n)
    fb = torch.fft.rfft(b.double(), n)
    return torch.fft.irfft(fa * fb, n).float()


def _poly_pow(base: torch.Tensor, exponent: int) -> torch.Tensor:
    """Raise a polynomial to an integer power via repeated squaring."""
    result = torch.ones(1)
    while exponent > 0:
        if exponent % 2 == 1:
            result = _poly_mul(result, base)
        base = _poly_mul(base, base)
        exponent //= 2
    return result


@functools.lru_cache(maxsize=None)
def _binned_abundances(symbol: str) -> torch.Tensor:
    """Per-element abundance polynomial keyed by mass-number offset from
    the lightest isotope. Empty for symbols with no isotopes.

    Example: O has ¹⁶O (0.99757), ¹⁷O (0.00038), ¹⁸O (0.00205) →
    polynomial [0.99757, 0.00038, 0.00205] of length 3.
    """
    isotopes = ELEMENTS[symbol].isotopes
    if not isotopes:
        return torch.tensor([1.0], dtype=torch.float32)
    # Filter to non-zero-abundance isotopes (radioactive-only entries are
    # not part of the natural-abundance distribution).
    natural = [i for i in isotopes if i.abundance > 0]
    if not natural:
        return torch.tensor([1.0], dtype=torch.float32)
    base_mn = min(i.mass_number for i in natural)
    max_mn = max(i.mass_number for i in natural)
    poly = torch.zeros(max_mn - base_mn + 1, dtype=torch.float32)
    for i in natural:
        poly[i.mass_number - base_mn] = i.abundance
    return poly


@functools.lru_cache(maxsize=1 << 13)
def _element_distribution(symbol: str, n: int) -> torch.Tensor:
    """``symbol``'s abundance polynomial to the ``n``th power: the binned
    distribution of ``n`` atoms of it. Peptides share element counts, so
    each power is computed once (the values are those `_poly_pow` gives;
    callers only read the tensor)."""
    return _poly_pow(_binned_abundances(symbol), n)


def _coerce_counts_dict(
    composition: Composition | torch.Tensor,
) -> dict[str, int]:
    """Common ingress: accept either a Composition or a raw count tensor."""
    if isinstance(composition, Composition):
        return composition.atoms
    counts = composition
    if counts.dim() != 1 or counts.shape[0] != len(ELEMENT_SYMBOLS):
        raise ValueError(
            f"raw counts tensor must be 1-D length {len(ELEMENT_SYMBOLS)}; "
            f"got {tuple(counts.shape)}"
        )
    return {
        ELEMENT_SYMBOLS[i]: int(counts[i])
        for i in range(len(ELEMENT_SYMBOLS))
        if int(counts[i]) > 0
    }


def isotope_distribution(
    composition: Composition | torch.Tensor,
    n_peaks: int = 5,
    *,
    normalize: Literal["kept", "full"] = "kept",
) -> torch.Tensor:
    """Binned (M+0, M+1, ..., M+n_peaks-1) abundance distribution.

    Peak abundances are exact (FFT-convolution of per-element abundance
    polynomials); peak *masses* are not returned here — see
    `isotope_envelope` for the matching mass tensor.

    Returns float32 of shape `(n_peaks,)`. ``normalize="kept"`` makes the
    kept peaks sum to 1.0, so a peak's value depends on how many are kept;
    ``"full"`` gives each peak's share of the whole envelope, the same
    whatever ``n_peaks`` is.
    """
    counts = _coerce_counts_dict(composition)
    result = torch.ones(1)
    for sym, n in counts.items():
        if n <= 0:
            continue
        if len(_binned_abundances(sym)) == 1:
            # mono-isotopic element (P, F, I, Na, ...) — no convolution needed
            continue
        result = _poly_mul(result, _element_distribution(sym, n))
    full = result.clamp(min=0.0)  # numerical noise can produce tiny negatives
    result = full[:n_peaks]
    s = full.sum() if normalize == "full" else result.sum()
    if s.item() <= 0:
        return result
    return result / s


def isotope_envelope(
    composition: Composition | torch.Tensor,
    n_peaks: int = 5,
    *,
    normalize: Literal["kept", "full"] = "kept",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Binned envelope as `(masses, intensities)`, both shape `(n_peaks,)`.

    Masses are placed at `monoisotopic_mass + k * ISOTOPE_MASS_DIFF` for
    `k = 0..n_peaks-1` (¹³C-spacing approximation). Intensities are
    normalized abundances from `isotope_distribution`.
    """
    counts = _coerce_counts_dict(composition)
    mono = sum(n * ELEMENTS[s].monoisotopic_mass for s, n in counts.items())
    masses = torch.tensor(
        [mono + k * ISOTOPE_MASS_DIFF for k in range(n_peaks)],
        dtype=torch.float64,
    )
    intensities = isotope_distribution(composition, n_peaks, normalize=normalize)
    return masses, intensities


# ──────────────────────────────────────────────────────────────────────
# Isotopologue-resolved API — sieved convolution
# ──────────────────────────────────────────────────────────────────────


def _isotopologue_convolve(
    masses_a: torch.Tensor,
    abun_a: torch.Tensor,
    masses_b: torch.Tensor,
    abun_b: torch.Tensor,
    prune_below: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine two isotopologue distributions: every (mass_a, mass_b) pair
    yields a peak at `mass_a + mass_b` with abundance `abun_a * abun_b`.
    Peaks below `prune_below` are dropped; identical masses are merged.

    Result is sorted by mass.
    """
    # Cartesian-product sums → (Ka * Kb,)
    cross_mass = (masses_a[:, None] + masses_b[None, :]).reshape(-1)
    cross_abun = (abun_a[:, None] * abun_b[None, :]).reshape(-1)
    # Prune
    keep = cross_abun >= prune_below
    cross_mass = cross_mass[keep]
    cross_abun = cross_abun[keep]
    # Merge identical masses (rare in floating point, but possible when
    # multiple atoms of the same element are convolved). Sort then group.
    if cross_mass.numel() == 0:
        return cross_mass, cross_abun
    order = torch.argsort(cross_mass)
    cross_mass = cross_mass[order]
    cross_abun = cross_abun[order]
    # Group exactly-equal floats. We use a tight tolerance because each
    # element's isotope masses are exact NIST values; any "equal" peaks
    # come from genuinely equivalent isotopologue combinations.
    same = torch.zeros_like(cross_mass, dtype=torch.bool)
    same[1:] = cross_mass[1:] == cross_mass[:-1]
    if not bool(same.any()):
        return cross_mass, cross_abun
    grouped_mass: list[float] = []
    grouped_abun: list[float] = []
    for i in range(cross_mass.numel()):
        if same[i]:
            grouped_abun[-1] += cross_abun[i].item()
        else:
            grouped_mass.append(cross_mass[i].item())
            grouped_abun.append(cross_abun[i].item())
    return (
        torch.tensor(grouped_mass, dtype=cross_mass.dtype),
        torch.tensor(grouped_abun, dtype=cross_abun.dtype),
    )


def _element_isotopologues(
    symbol: str, count: int, prune_below: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """All isotopologues of `count` atoms of `symbol`, after pruning.

    Self-convolves the per-element single-atom distribution `count` times
    (via repeated squaring) so that the per-step pruning keeps the
    distribution bounded.
    """
    natural = [i for i in ELEMENTS[symbol].isotopes if i.abundance > 0]
    if not natural:
        return torch.tensor([0.0], dtype=torch.float64), torch.tensor(
            [1.0], dtype=torch.float64
        )
    base_mass = torch.tensor([i.exact_mass for i in natural], dtype=torch.float64)
    base_abun = torch.tensor([i.abundance for i in natural], dtype=torch.float64)

    # Repeated squaring: build the n-atom distribution
    #   single-atom: (base_mass, base_abun)
    #   double-atom: convolve(single, single)
    #   etc.
    result_mass = torch.tensor([0.0], dtype=torch.float64)
    result_abun = torch.tensor([1.0], dtype=torch.float64)
    cur_mass = base_mass.clone()
    cur_abun = base_abun.clone()
    n = count
    while n > 0:
        if n & 1:
            result_mass, result_abun = _isotopologue_convolve(
                result_mass, result_abun, cur_mass, cur_abun, prune_below
            )
        n >>= 1
        if n > 0:
            cur_mass, cur_abun = _isotopologue_convolve(
                cur_mass, cur_abun, cur_mass, cur_abun, prune_below
            )
    return result_mass, result_abun


def isotopologue_distribution(
    composition: Composition,
    prune_below: float = 1e-6,
    max_peaks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full isotopologue-resolved distribution.

    Returns `(exact_masses, abundances)`, each shape `(K,)`, sorted by
    mass. K is bounded by `prune_below` (peaks with abundance below this
    threshold are discarded). For a typical tryptic peptide with
    `prune_below=1e-6`, K is in the low hundreds — tractable.

    The abundances DO NOT necessarily sum to 1.0: pruning can remove
    long-tail mass. Renormalize at the call site if needed.
    """
    if not isinstance(composition, Composition):
        raise TypeError("isotopologue_distribution requires a Composition")
    counts = composition.atoms
    result_mass = torch.tensor([0.0], dtype=torch.float64)
    result_abun = torch.tensor([1.0], dtype=torch.float64)
    for sym, n in counts.items():
        if n <= 0:
            continue
        elem_mass, elem_abun = _element_isotopologues(sym, n, prune_below)
        result_mass, result_abun = _isotopologue_convolve(
            result_mass, result_abun, elem_mass, elem_abun, prune_below
        )
    # Already sorted by mass from the convolve helper.
    if max_peaks is not None and result_mass.numel() > max_peaks:
        # Keep the top-`max_peaks` by abundance, then re-sort by mass.
        top = torch.topk(result_abun, max_peaks).indices
        order = torch.argsort(result_mass[top])
        return result_mass[top][order], result_abun[top][order]
    return result_mass, result_abun


def isotope_envelope_exact(
    composition: Composition,
    bin_width_da: float = 0.001,
    n_peaks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """High-resolution envelope: bin `isotopologue_distribution` at the
    requested mass resolution.

    Set `bin_width_da ~= 1/(2·resolving_power · m/z)` for an Orbitrap-style
    profile (e.g. 0.001 Da at m/z 500 with R=500K). Larger values
    approach the nominal-mass binned envelope.

    If `n_peaks` is provided, returns the lowest `n_peaks` bins by mass.
    """
    masses, abuns = isotopologue_distribution(composition)
    if masses.numel() == 0:
        return masses, abuns
    base = masses.min().item()
    bin_idx = ((masses - base) / bin_width_da).round().to(torch.int64)
    n_bins = int(bin_idx.max().item()) + 1
    binned_abun = torch.zeros(n_bins, dtype=abuns.dtype)
    binned_mass = torch.zeros(n_bins, dtype=masses.dtype)
    weight = torch.zeros(n_bins, dtype=abuns.dtype)
    binned_abun.index_add_(0, bin_idx, abuns)
    # Abundance-weighted mean mass within each bin.
    binned_mass.index_add_(0, bin_idx, masses * abuns)
    weight.index_add_(0, bin_idx, abuns)
    nonempty = weight > 0
    binned_mass[nonempty] = binned_mass[nonempty] / weight[nonempty]
    out_mass = binned_mass[nonempty]
    out_abun = binned_abun[nonempty]
    if n_peaks is not None and out_mass.numel() > n_peaks:
        out_mass = out_mass[:n_peaks]
        out_abun = out_abun[:n_peaks]
    return out_mass, out_abun


# ──────────────────────────────────────────────────────────────────────
# Convenience wrappers (also live as Composition properties)
# ──────────────────────────────────────────────────────────────────────


def monoisotopic_mass(composition: Composition) -> float:
    """Convenience: same as `Composition.mass`."""
    return composition.mass


def average_mass(composition: Composition) -> float:
    """Convenience: same as `Composition.average_mass`."""
    return composition.average_mass


def isotope_distributions(counts: np.ndarray, n_peaks: int) -> np.ndarray:
    """Binned isotope distributions of many compositions at once: an
    ``(N, n_peaks)`` float64 array, row ``i`` the share of the *whole*
    envelope of ``counts[i]`` (an ``(N, E)`` array of element counts in
    ``ELEMENT_SYMBOLS`` order) at M+0, M+1, ... — what
    ``isotope_distribution(..., normalize="full")`` gives one at a time, to
    float32 rounding.

    Every element's abundance polynomial is raised to its count in the
    Fourier domain (``F^n = exp(n·log F)``, exact for integer ``n``),
    the elements multiplied, and transformed back once, so no work is done
    per composition in Python. The transform is long enough that the
    distribution's tail (40 standard deviations past its mean) cannot wrap
    round onto the peaks kept.

    Each row depends on its own composition alone, bit for bit, whatever
    else is in the batch: the transform's length is each row's own, rows
    are computed in groups of one length and one set of elements, and the
    elements' logarithms are added in a fixed order rather than by a
    matrix product. Until 2026-12-24 the length was the batch's longest,
    so a peptide's shares moved in the 15th digit with what it was
    compiled beside, and an isotope at a threshold could be eligible in
    one chunking and not another (review by Codex)."""
    from constellation.core.validate import integral, integral_array

    counts = integral_array("a composition's atom counts", counts, lo=0)
    # One column an element, as :func:`isotope_mass_defects` holds them (the
    # second Claude review of §1.3: a (1, 5) array was read as five
    # elements here and refused there).
    if counts.ndim != 2 or counts.shape[1] != len(ELEMENT_SYMBOLS):
        raise ValueError(f"counts must be (N, {len(ELEMENT_SYMBOLS)}); got {counts.shape}")
    n_peaks = integral("n_peaks", n_peaks, lo=0)
    n = counts.shape[0]
    out = np.zeros((n, n_peaks), dtype=np.float64)
    if n == 0:
        return out
    columns = [
        e for e in np.flatnonzero((counts > 0).any(axis=0)).tolist()
        if len(_binned_abundances(ELEMENT_SYMBOLS[e])) > 1
    ]
    if not columns:
        out[:, 0] = 1.0
        return out
    polys = [_binned_abundances(ELEMENT_SYMBOLS[e]).numpy().astype(np.float64) for e in columns]
    polys = [a / a.sum() for a in polys]
    mean = sum(counts[:, e] * float((np.arange(a.size) * a).sum()) for e, a in zip(columns, polys))
    var = sum(
        counts[:, e] * float((np.arange(a.size) ** 2 * a).sum() - (np.arange(a.size) * a).sum() ** 2)
        for e, a in zip(columns, polys)
    )
    reach = mean + 40.0 * np.sqrt(var) + 8.0
    floor = max(2 * n_peaks, 16)
    length = (1 << np.ceil(np.log2(np.maximum(reach, floor))).astype(np.int64)).astype(np.int64)
    present = counts[:, columns] > 0
    mask = (present.astype(np.int64) << np.arange(len(columns), dtype=np.int64)).sum(axis=1)
    keys, group = np.unique(np.stack([length, mask], axis=1), axis=0, return_inverse=True)
    group = group.reshape(-1)
    for g, (size, bits) in enumerate(keys.tolist()):
        rows = np.flatnonzero(group == g)
        mine = [i for i in range(len(columns)) if bits >> i & 1]
        if not mine:
            out[rows, 0] = 1.0
            continue
        logs = [np.log(np.fft.rfft(polys[i], n=size)) for i in mine]
        for lo in range(0, rows.size, 1 << 15):
            at = rows[lo:lo + (1 << 15)]
            c = counts[at][:, [columns[i] for i in mine]].astype(np.float64)
            exponent = c[:, :1] * logs[0][None, :]
            for j in range(1, len(mine)):
                exponent = exponent + c[:, j:j + 1] * logs[j][None, :]
            dist = np.clip(np.fft.irfft(np.exp(exponent), n=size, axis=1), 0.0, None)
            total = dist.sum(axis=1, keepdims=True)
            out[at] = dist[:, :n_peaks] / np.where(total > 0, total, 1.0)
    return out


@functools.lru_cache(maxsize=None)
def _reference_offsets() -> np.ndarray:
    """Per element (``ELEMENT_SYMBOLS`` order), the mass-number offset of
    its monoisotopic isotope (``Element.monoisotopic_mass``, the most
    abundant) above its lightest natural one, which is bin 0 of its
    abundance polynomial (``_binned_abundances``)."""
    out = np.zeros(len(ELEMENT_SYMBOLS), dtype=np.int64)
    for e, symbol in enumerate(ELEMENT_SYMBOLS):
        element = ELEMENTS[symbol]
        natural = [i for i in element.isotopes if i.abundance > 0]
        if not natural:
            continue
        mono = min(natural, key=lambda i: abs(i.exact_mass - element.monoisotopic_mass))
        out[e] = mono.mass_number - min(i.mass_number for i in natural)
    out.setflags(write=False)
    return out


def reference_offsets(counts: np.ndarray) -> np.ndarray:
    """Per composition (``(N, E)`` counts in ``ELEMENT_SYMBOLS`` order),
    how many bins M+0 of the binned distribution (every atom its element's
    lightest natural isotope) lies below the monoisotopic mass (every atom
    its element's most abundant isotope, ``Element.monoisotopic_mass``):
    0 for an organic molecule of C, H, N, O, P and S, 6 per selenium atom
    (⁷⁴Se against ⁸⁰Se), 2 per iron atom (⁵⁴Fe against ⁵⁶Fe). Where it is
    not 0, bin k of :func:`isotope_distributions` is not the isotope at
    ``monoisotopic + k · ISOTOPE_MASS_DIFF`` (the ¹³C-spacing ladder), and
    a consumer pairing the two puts probabilities at the wrong masses
    (Codex's review of ladder-evidence §1.3: a selenomethionine peptide's
    M0 given 0.0077 where it holds 0.43). Atom counts are whole numbers,
    0 or more (``core.validate``), as its siblings hold them: 10.5 atoms
    were read as 10, and a bool, a negative or a NaN count cast (the third
    Claude review of §1.3)."""
    from constellation.core.validate import integral_array

    counts = integral_array("a composition's atom counts", counts, lo=0)
    if counts.ndim != 2 or counts.shape[1] != len(ELEMENT_SYMBOLS):
        raise ValueError(f"counts must be (N, {len(ELEMENT_SYMBOLS)}); got {counts.shape}")
    return counts @ _reference_offsets()


def _single_atom(e: int, n_terms: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Element ``e`` (``ELEMENT_SYMBOLS`` order) as one atom: its normalized
    abundance polynomial P_e (bin 0 its lightest natural isotope) and
    Q_e(x) = Σ_j p_j·d_j·x^j, each isotope weighed by its defect d_j (its
    exact mass less the lightest's and less j·``ISOTOPE_MASS_DIFF``), both
    float64 from the exact abundances and cut at ``n_terms``; None for an
    element of one natural isotope (nothing to place)."""
    natural = [i for i in ELEMENTS[ELEMENT_SYMBOLS[e]].isotopes if i.abundance > 0]
    if len(natural) < 2:
        return None
    base = min(natural, key=lambda i: i.mass_number)
    p = np.zeros(n_terms)
    q = np.zeros(n_terms)
    total = sum(i.abundance for i in natural)
    for i in natural:
        j = i.mass_number - base.mass_number
        if j < n_terms:
            p[j] = i.abundance / total
            q[j] = i.abundance / total * (i.exact_mass - base.exact_mass - j * ISOTOPE_MASS_DIFF)
    return p, q


def _truncated_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The first ``K`` coefficients of a·b for ``(..., K)`` series, each
    coefficient summed over j in increasing order, one elementwise step a
    term: a row's value depends on its own coefficients alone, whatever
    else is in the array (no matrix product, whose blocking changes the
    rounding with the batch: Codex's re-review of ladder-evidence §1.3).
    The terms are laid out coefficient-major, so each step reads and writes
    contiguous memory: the same operations in the same order, bit for bit,
    5 to 7 times faster than over the rows' strided columns (the second
    Claude review of §1.3, which places a shadow's own isotopes with these
    defects)."""
    k = a.shape[-1]
    shape = np.broadcast_shapes(a.shape, b.shape)
    at = np.ascontiguousarray(np.moveaxis(np.broadcast_to(a, shape), -1, 0))
    bt = np.ascontiguousarray(np.moveaxis(np.broadcast_to(b, shape), -1, 0))
    out = np.zeros((k, *shape[:-1]))
    # Each term into one buffer, then added: the same operations, without
    # a temporary a term.
    term = np.empty(shape[:-1])
    for i in range(k):
        acc = out[i]
        for j in range(i + 1):
            np.multiply(at[j], bt[i - j], out=term)
            acc += term
    return np.moveaxis(out, 0, -1)


@functools.lru_cache(maxsize=1 << 14)
def _atoms_series(e: int, count: int, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
    """``count`` atoms of element ``e``: P_e^count and its first mass
    moment M = count·Q_e·P_e^(count−1) (the coefficient of x^k the summed
    defect of the bin's isotopologues, weighed by their probability), both
    cut at ``n_terms``, by squaring with the product rule (M(P·R) = M_P·R +
    P·M_R). Every term of P is a product of non-negative numbers, so a far
    bin is computed to its own relative precision and a bin no
    isotopologue reaches is exactly 0. Read-only."""
    def times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.convolve(a, b)[:n_terms]

    one = _single_atom(e, n_terms)
    p_out = np.zeros(n_terms)
    p_out[0] = 1.0
    m_out = np.zeros(n_terms)
    if one is not None and count:
        p, m = one
        n = int(count)
        while n:
            if n & 1:
                p_out, m_out = times(p_out, p), times(m_out, p) + times(p_out, m)
            n >>= 1
            if n:
                p, m = times(p, p), 2.0 * times(m, p)
    p_out.setflags(write=False)
    m_out.setflags(write=False)
    return p_out, m_out


def _atoms_prefix(e: int, count: int, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_atoms_series` cut at ``n_terms``, from the series cut at the
    next power of two (at least 16), so calls at nearby widths share one
    cached series: the first terms of the longer series are the shorter
    one's, bit for bit (each product's coefficient sums the same terms in
    the same order; held by a test over C, H, N, O, S, Se, Br, Fe, Cl and K
    to 1,500 atoms)."""
    size = max(16, 1 << max(int(n_terms) - 1, 0).bit_length())
    p, m = _atoms_series(e, count, size)
    return p[:n_terms], m[:n_terms]


@functools.lru_cache(maxsize=None)
def _defect_per_neutron() -> float:
    """The largest |d_j| / j over every natural isotope of every element:
    no isotopologue's summed defect at shift k exceeds k times it, so no
    bin's mean does (the physical bound :func:`isotope_mass_defects`
    holds its values to)."""
    out = 0.0
    for e in range(len(ELEMENT_SYMBOLS)):
        one = _single_atom(e, 64)
        if one is None:
            continue
        p, q = one
        j = np.flatnonzero(p[1:] > 0) + 1
        if j.size:
            out = max(out, float(np.max(np.abs(q[j] / p[j]) / j)))
    return out


def _bin_series(counts: np.ndarray, k: int, *, moments: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Per composition (``(N, E)`` whole counts, checked by the caller), the
    probability P_k of each of its first ``k`` bins (from its lightest
    isotopologue; the share of the whole distribution) and, with
    ``moments``, their first mass moments M_k (see
    :func:`isotope_mass_defects`): the elements' series multiplied in
    ``ELEMENT_SYMBOLS`` order, row by row, by :func:`_truncated_product`,
    so each row's values are its own, bit for bit, and a bin no
    isotopologue reaches is exactly 0."""
    n = counts.shape[0]
    p = np.zeros((n, k))
    p[:, 0] = 1.0
    m = np.zeros((n, k)) if moments else None
    for e in np.flatnonzero((counts > 0).any(axis=0)).tolist():
        if _single_atom(e, 1) is None:
            continue
        column = counts[:, e]
        values, which = np.unique(column, return_inverse=True)
        series = [_atoms_prefix(e, int(v), k) for v in values.tolist()]
        pe = np.stack([s[0] for s in series])[which.reshape(-1)]
        if moments:
            me = np.stack([s[1] for s in series])[which.reshape(-1)]
            p, m = _truncated_product(p, pe), _truncated_product(m, pe) + _truncated_product(p, me)
        else:
            p = _truncated_product(p, pe)
    return p, m


def isotope_mass_defects(counts: np.ndarray, n_peaks: int, *, from_lightest: bool = False,
                         probabilities: bool = False):  # fmt: skip
    """Per composition, each binned isotope's abundance-weighted mean mass
    less ``monoisotopic + k · ISOTOPE_MASS_DIFF``: an ``(N, n_peaks)``
    float64 array in Da, 0 at M+0, where the bin's isotopologues actually
    sit against the ¹³C-spacing ladder (a peak unresolved within the bin is
    seen at this mean). For PEPTIDEMK's y2 ion (C₁₁H₂₃N₃O₃S) M+2 is
    −0.0086 Da off the ladder, mostly ³⁴S: 31 ppm at 280 Th.

    A bin's probability P_k and first mass moment M_k (the sum over its
    isotopologues of probability times summed defect) are the coefficients
    of x^k in Π_e P_e^{n_e} and in its product-rule moment, each element's
    pair taken once per (element, count) by squaring (``_atoms_series``),
    and the elements multiplied in ``ELEMENT_SYMBOLS`` order, row by row,
    as series cut at ``n_peaks`` terms in float64 from the exact
    abundances; the mean is M_k / P_k. Every P term is a sum of products of
    non-negative numbers, so a far bin keeps its own relative precision,
    and a bin no isotopologue reaches is exactly 0 (its defect 0: the
    nominal spacing). Each row's value is its own composition's, bit for
    bit, whatever else is in the call.

    Until Codex's re-review of ladder-evidence §1.3 the moments were a
    power series exp(Σ n_e log P_e) through two matrix products: a far
    bin was a difference of much larger terms, so PEPTIDEMK's b2 M+26 and
    M+27 ran backwards, ``A[Formula:Br]K``'s b1 M+33 came out at
    −2.9 × 10²⁶ Th, and the products' blocking changed with the batch, so
    one target's M+6 moved with what it was compiled beside and a point
    matched in one chunking and not in another.

    NaN where :func:`reference_offsets` is not 0 (bin 0 is not the
    monoisotopic isotopologue). With ``from_lightest``, every row as its
    bins are: bin k's mean less ``lightest + k · ISOTOPE_MASS_DIFF``, the
    lightest isotopologue (every atom its element's lightest natural
    isotope) bin 0, the monoisotopic one :func:`reference_offsets` bins
    above it; the same values where that offset is 0. With
    ``probabilities``, also each bin's probability (``(N, n_peaks)``, from
    the lightest isotopologue, the share of the whole distribution), from
    the same series: ``(defects, probabilities)``.

    The series are multiplied term by term, so the cost grows with the
    square of ``n_peaks``: 3.6 s for 100,000 compositions at 12 peaks,
    73 s at 48 and 290 s at 96 (the Claude review of §1.3); a plan's
    ``fragment_isotopes`` asks for that many. Atom counts and ``n_peaks``
    are whole numbers (``core.validate``): 10.7 atoms were read as 10 and
    ``n_peaks=True`` as 1, where :func:`isotope_distributions` raised."""
    from constellation.core.validate import integral, integral_array

    counts = integral_array("a composition's atom counts", counts, lo=0)
    if counts.ndim != 2 or counts.shape[1] != len(ELEMENT_SYMBOLS):
        raise ValueError(f"counts must be (N, {len(ELEMENT_SYMBOLS)}); got {counts.shape}")
    n = counts.shape[0]
    k = integral("n_peaks", n_peaks, lo=0)
    out = np.zeros((n, k))
    if n == 0 or k == 0:
        return (out, np.zeros((n, k))) if probabilities else out
    shifted = reference_offsets(counts) != 0
    p, m = _bin_series(counts, k)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(p > 0, m / np.where(p > 0, p, 1.0), 0.0)
    out[:, 0] = 0.0
    bound = np.arange(k) * _defect_per_neutron() * (1 + 1e-9) + 1e-12
    if not (np.abs(out) <= bound[None, :]).all():
        raise RuntimeError("an isotope bin's mean mass fell outside what its isotopes allow: a numerical fault")
    if not from_lightest:
        out[shifted] = np.nan
    return (out, p) if probabilities else out


__all__ = [
    "isotope_mass_defects",
    "reference_offsets",
    "isotope_distributions",
    "isotope_distribution",
    "isotope_envelope",
    "isotopologue_distribution",
    "isotope_envelope_exact",
    "monoisotopic_mass",
    "average_mass",
]
