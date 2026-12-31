"""Boundary checks shared by every public entry point: whole numbers, finite
numbers and probabilities, refused rather than cast. A cast truncates (``int(2.7)`` is 2)
and treats ``True`` as 1, so an impossible input became a plausible one
(the Claude review of ladder-evidence §1.3: ``isotope_mass_defects`` read
10.7 atoms as 10 and ``n_peaks=True`` as one peak, where its sibling
``isotope_distributions`` raised). Leaf module: numpy only."""

from __future__ import annotations

import numbers

import numpy as np

__all__ = ["finite", "integral", "integral_array", "probability_array"]


def _scalar(value):
    """A 0-d numpy array or torch tensor as the Python scalar it holds."""
    return value.item() if getattr(value, "ndim", None) == 0 and hasattr(value, "item") else value


def finite(name: str, value, *, lo: float | None = None, above: float | None = None, hi: float | None = None) -> float:
    """``value`` as a Python float: a finite real number (numpy's and
    torch's scalars included), never a bool or a string, at least ``lo``,
    greater than ``above`` and at most ``hi`` where given. A plain float is
    returned so that a parameter can always be logged as JSON, and -0.0 as
    0.0, so that equal numbers make equal keys."""
    value = _scalar(value)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} is a number, not {value!r}")
    try:
        out = float(value) + 0.0
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite; got {out}")
    if lo is not None and out < lo:
        raise ValueError(f"{name} must be at least {lo}; got {out}")
    if above is not None and not out > above:
        raise ValueError(f"{name} must be {'positive' if above == 0 else f'greater than {above}'}; got {out}")
    if hi is not None and out > hi:
        raise ValueError(f"{name} must be at most {hi}; got {out}")
    return out


def integral(name: str, value, *, lo: int | None = None, hi: int | None = None) -> int:
    """``value`` as an int: a whole number (an int, or a float equal to
    one), never a bool, within [``lo``, ``hi``] where given."""
    value = _scalar(value)
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} is a whole number, not a bool ({value!r})")
    if isinstance(value, numbers.Integral):
        out = int(value)
    elif isinstance(value, numbers.Real) and np.isfinite(float(value)) and float(value) == int(float(value)):
        out = int(float(value))
    else:
        raise TypeError(f"{name} is a whole number, not {value!r}")
    if (lo is not None and out < lo) or (hi is not None and out > hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}]; got {out}")
    return out


def integral_array(name: str, values, *, lo: int | None = None, hi: int | None = None) -> np.ndarray:
    """``values`` as an int64 array: integers, or floats each equal to a
    whole number, never bools, each within [``lo``, ``hi``] where given."""
    a = np.asarray(values)
    if a.dtype == np.bool_:
        raise TypeError(f"{name} are whole numbers, not bools")
    if a.dtype.kind == "u":
        if a.size and a.max() > np.iinfo(np.int64).max:
            raise ValueError(f"{name} exceed int64")
        out = a.astype(np.int64)
    elif a.dtype.kind == "i":
        out = a.astype(np.int64)
    elif a.dtype.kind == "f":
        if not np.isfinite(a).all() or (a != np.trunc(a)).any():
            raise ValueError(f"{name} are whole numbers; got a value that is not")
        if a.size and (np.abs(a).max() >= 2.0**63):
            raise ValueError(f"{name} exceed int64")
        out = a.astype(np.int64)
    elif a.size == 0:
        out = a.astype(np.int64)
    else:
        raise TypeError(f"{name} are whole numbers, not {a.dtype}")
    if out.size and ((lo is not None and out.min() < lo) or (hi is not None and out.max() > hi)):
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return out


def probability_array(name: str, values, *, nan_rows: bool = False, slack: float = 0.0,
                      distribution: bool = False) -> np.ndarray:  # fmt: skip
    """``values`` as float64, each finite and in [0, 1] (above 1 by at most
    ``slack``: a computed share's rounding). With ``nan_rows``, a row (the
    last axis) wholly NaN is allowed too: a quantity not modelled there.
    With ``distribution``, each row (the last axis) is a distribution's
    shares, summing to at most 1 (by ``slack`` again): the second Claude
    review of ladder-evidence §1.3 found ``P_F = P_C = [1, 1]`` read as
    shares, each in [0, 1], and J came out 2. Transmissions are not a
    distribution (two isotopes can each be wholly transmitted), and are
    checked without it."""
    a = np.asarray(values, np.float64)
    bad = ~(np.isfinite(a) & (a >= 0.0) & (a <= 1.0 + slack))
    unmodelled = None
    if nan_rows and a.ndim >= 1 and a.size:
        unmodelled = np.isnan(a).all(axis=-1, keepdims=True)
        bad &= ~np.broadcast_to(unmodelled, a.shape)
    if bad.any():
        raise ValueError(f"{name} are probabilities: finite, in [0, 1]")
    if distribution and a.ndim >= 1 and a.size:
        total = np.where(np.isnan(a), 0.0, a).sum(axis=-1)
        over = total > 1.0 + slack
        if over.any():
            raise ValueError(f"{name} are each row a distribution's shares, summing to at most 1; a row sums to "
                             f"{float(total[over].reshape(-1)[0])!r}")  # fmt: skip
    return a
