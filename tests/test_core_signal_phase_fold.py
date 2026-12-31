"""Folding points by phase (core.signal.phase)."""

from __future__ import annotations

import math

import pytest
import torch

from constellation.core.signal.phase import PhaseFold


def test_a_fold_takes_float32_and_adds_all_or_nothing() -> None:
    fold = PhaseFold(1.0, 0.0, 1.5)
    x = torch.tensor([0.1, 1.55, 1.5, -0.1], dtype=torch.float64)
    with pytest.raises(ValueError, match="same shape"):
        fold.add(x, torch.ones(3))
    assert fold.occupied() is None
    fold.add(x, torch.ones(4, dtype=torch.float32))
    assert fold.window(0.0, 1.5).weight == 1.0  # 1.5 and 1.55 are past its end
    assert fold.window(0.0, 1.5).coherence == pytest.approx(1.0)


def test_a_fold_refuses_what_has_no_phase() -> None:
    for wrong in ({"period": math.nan}, {"period": math.inf}, {"hi": math.nan}, {"bin_width": 0.0}, {"n_blocks": 2.5},
                  {"n_blocks": 0}):  # fmt: skip
        with pytest.raises(ValueError, match="needs a finite|whole number"):
            PhaseFold(**{"period": 1.0, "lo": 0.0, "hi": 5.0, **wrong})
    fold = PhaseFold(1.0, 0.0, 5.0)
    with pytest.raises(ValueError, match="not finite"):
        fold.add(torch.tensor([1.0, 2.0]), torch.tensor([1.0, math.nan]))
    assert fold.occupied() is None
