"""``core.validate.finite``: what is a number, and what it comes back as."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from constellation.core.validate import finite


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), torch.tensor(True), "1", None, 1j, math.nan, -math.inf, 10**400])
def test_what_is_not_a_finite_number_is_refused(bad) -> None:
    try:
        finite("x", bad)
    except (TypeError, ValueError) as e:
        assert "x" in str(e)
    except OverflowError as e:
        pytest.fail(f"not a refusal: {e}")
    else:
        pytest.fail("accepted")


def test_the_bounds() -> None:
    assert finite("x", 2, lo=2, hi=2) == 2.0
    for value, bound in ((1.9, {"lo": 2}), (2.1, {"hi": 2}), (2.0, {"above": 2})):
        with pytest.raises(ValueError, match="x"):
            finite("x", value, **bound)


def test_equal_numbers_are_one_value() -> None:
    assert math.copysign(1.0, finite("x", -0.0)) == 1.0
    assert type(finite("x", np.float32(2.0))) is float and type(finite("x", torch.tensor(2))) is float
