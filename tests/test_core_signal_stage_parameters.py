"""Every registered stage's parameters, by field: what it takes, refuses and
records. Over the registries, so that a new stage is held to it too."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest
import torch

from constellation.core.signal.peaks import PeakPicker, make_stage
from constellation.core.signal.peaks.stages import REGISTRIES
from constellation.core.stages import stage_key

FIELDS = [(kind, name, f.name, f.type) for kind, registry in REGISTRIES.items() for name, cls in registry.items()
          for f in dataclasses.fields(cls)]  # fmt: skip
NUMBERS = [(k, n, f, t) for k, n, f, t in FIELDS if t.split(" |")[0] in ("int", "float")]


def _default(kind: str, name: str, field: str):
    value = getattr(make_stage(kind, name), field)
    return 7 if value is None else value


@pytest.mark.parametrize("kind, name, field, annotation", NUMBERS)
def test_a_number_is_a_finite_number(kind: str, name: str, field: str, annotation: str) -> None:
    for bad in (math.nan, math.inf, True, np.bool_(True), "7", torch.tensor([1.0, 2.0]), *([2.5] if annotation.startswith("int") else [])):
        with pytest.raises((TypeError, ValueError)):
            make_stage(kind, name, **{field: bad})
    if "None" not in annotation:
        with pytest.raises((TypeError, ValueError)):
            make_stage(kind, name, **{field: None})


@pytest.mark.parametrize("kind, name, field, annotation", NUMBERS)
def test_equal_numbers_make_one_key_and_can_be_logged(kind: str, name: str, field: str, annotation: str) -> None:
    value = _default(kind, name, field)
    same = [value, np.float64(value), torch.tensor(value, dtype=torch.float64), *([np.int64(value), int(value)] if value == int(value) else []),
            *([-0.0] if value == 0 else [])]  # fmt: skip
    stages = [make_stage(kind, name, **{field: v}) for v in same]
    try:
        keys = {stage_key(**s.identity()) for s in stages}
        json.dumps([s.identity() for s in stages])
    except TypeError as e:
        pytest.fail(f"cannot be logged: {e}")
    assert len(keys) == 1


@pytest.mark.parametrize("kind, name, field", [f[:3] for f in FIELDS if f[3] == "bool"])
def test_a_switch_is_a_bool(kind: str, name: str, field: str) -> None:
    assert getattr(make_stage(kind, name, **{field: np.bool_(True)}), field) is True
    for bad in (1, 0.0, "no", None):
        with pytest.raises((TypeError, ValueError)):
            make_stage(kind, name, **{field: bad})


@pytest.mark.parametrize("kind, name, bad", [
    ("smooth", "moving_average", {"window": 4}), ("smooth", "gaussian", {"sigma": 0.0}),
    ("smooth", "savitzky_golay", {"window": 0}), ("baseline", "rolling_quantile", {"window": 50}),
    ("baseline", "rolling_quantile", {"q": 2.0}), ("baseline", "opening", {"window": -1}),
    ("baseline", "snip", {"iterations": 0}), ("baseline", "whittaker", {"lam": 1e-20}),
    ("noise", "diff_mad", {"floor": -1.0}), ("noise", "rolling_mad", {"window": 50}),
    ("detect", "local_maxima", {"distance": 0.5}), ("detect", "local_maxima", {"height": (1.0, 2.0, 3.0)}),
    ("detect", "local_maxima", {"height": (None, math.nan)}), ("detect", "matched_filter", {"widths": ()}),
    ("detect", "matched_filter", {"widths": (0.0,)}), ("detect", "matched_filter", {"template": "square"}),
    ("detect", "matched_filter", {"widths": 2.0}), ("detect", "matched_filter", {"distance": 0.0}),
    ("detect", "local_maxima", {"wlen": 1}), ("detect", "local_maxima", {"rel_height": -0.1}),
    ("smooth", "gaussian", {"truncate": 0.0}), ("boundaries", "walk_out", {"max_extent": 0}),
    ("baseline", "arpls", {"start": "anywhere"}), ("baseline", "arpls", {"window": 32}),
    ("detect", "robust_z", {"window": 0}), ("boundaries", "fraction", {"fraction": 1.5}),
    ("boundaries", "walk_out", {"rise": -1}), ("refine", "shape_fit", {"max_iter": 0}),
])  # fmt: skip
def test_a_value_out_of_range_is_refused_when_the_stage_is_made(kind: str, name: str, bad: dict) -> None:
    with pytest.raises((TypeError, ValueError), match=next(iter(bad))):
        make_stage(kind, name, **bad)


def test_pairs_and_widths_are_plain_numbers() -> None:
    a = make_stage("detect", "local_maxima", height=(np.float32(2.0), None), plateau_size=[1, np.int64(4)])
    assert a.parameters()["height"] == [2.0, None] and a.parameters()["plateau_size"] == [1, 4]
    b = make_stage("detect", "matched_filter", widths=[1, np.float64(2)])
    assert b.widths == (1.0, 2.0)
    json.dumps([a.identity(), b.identity()])


@pytest.mark.parametrize("bad", [{"max_peaks": 0}, {"max_peaks": True}, {"max_peaks": 2.5}, {"recenter": -1}])
def test_a_picker_checks_its_own(bad: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        PeakPicker(detect=make_stage("detect", "local_maxima"), **bad)
