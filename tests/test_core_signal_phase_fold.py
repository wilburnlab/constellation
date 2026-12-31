"""Folding points by phase (core.signal.phase)."""

from __future__ import annotations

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
