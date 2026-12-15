"""homopolymer_equivalent: do two strings covering one region differ only in
homopolymer run length? (2026-11-28, docs/plans/em-split-evidence.md, P3.)"""

from __future__ import annotations

import numpy as np
import pytest

from constellation.sequencing.transcriptome.cluster.denovo.variants import (
    homopolymer_equivalent,
)


@pytest.mark.parametrize(
    "a, b, want",
    [
        ("GGGG", "GGGGG", 1),
        ("ACT", "ACCT", 1),  # a run of 1 grows to 2: min_run 2 counts it
        ("ACT", "ACT", 0),
        ("AT", "AGT", None),  # a base of a new letter
        ("CTC", "CC", None),  # a deletion of T, not a run change
        ("GGGAA", "GGAAA", None),  # a boundary shift: one substitution
        ("GGGTA", "GGTAA", 2),  # two length changes, separated
        ("ACCCCG", "ACCCGG", None),  # a boundary shift at the last run
        ("AAACCCTTT", "AACCCCTT", None),  # shifts at both boundaries
        ("AAAGGGG", "AAAAGGGGG", 2),  # same-sign neighbours
        ("", "", 0),
        ("A", "", None),
    ],
)
def test_the_rule_on_its_table(a, b, want):
    assert homopolymer_equivalent(a, b) == want
    assert homopolymer_equivalent(b, a) == want


def test_min_run_bounds_which_runs_may_change():
    assert homopolymer_equivalent("ACT", "ACCT", min_run=2) == 1
    assert homopolymer_equivalent("ACT", "ACCT", min_run=3) is None
    assert homopolymer_equivalent("ACCT", "ACCCT", min_run=3) == 1


def _random_runs(rng, n_runs):
    letters = [int(rng.integers(4))]
    while len(letters) < n_runs:
        c = int(rng.integers(4))
        if c != letters[-1]:
            letters.append(c)
    lengths = rng.integers(1, 7, n_runs)
    return letters, lengths


def _join(letters, lengths):
    return "".join("ACGT"[c] * int(n) for c, n in zip(letters, lengths))


@pytest.mark.parametrize("seed", range(20))
def test_random_length_changes_are_counted_and_a_substitution_is_not(seed):
    rng = np.random.default_rng(seed)
    letters, lengths = _random_runs(rng, 40)
    a = _join(letters, lengths)
    # Length changes at runs at least two apart, so no two neighbours change
    # in opposite directions; every changed run is >= 2 long in one string.
    changed = np.arange(0, 40, 3)[: int(rng.integers(1, 10))]
    new = lengths.copy()
    for i in changed:
        new[i] = max(1, new[i] + int(rng.choice([-2, -1, 1, 2])))
    keep = np.maximum(lengths, new) >= 2
    new = np.where(keep, new, lengths)
    b = _join(letters, new)
    want = int(np.abs(new - lengths).sum())
    assert homopolymer_equivalent(a, b) == want
    assert homopolymer_equivalent(b, a) == want
    # One substitution in the middle of a long run makes it not a length change.
    long = int(np.argmax(new))
    if new[long] >= 3:
        pos = sum(int(x) for x in new[:long]) + 1
        swap = "ACGT"[(letters[long] + 1) % 4]
        c = b[:pos] + swap + b[pos + 1 :]
        assert homopolymer_equivalent(a, c) is None
