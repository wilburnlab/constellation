"""A ladder reducer's experimental mark is the sweep's whole plan's, in
every layout and at every worker count (ladder-evidence D63; the Claude
review of PR C after the merges, science F1 and boundaries F3): used
directly, with ``experimental=None``, a reducer marked each row from its
batch's plan, which under precursor-major is a unit's, so a labelled target
in no unit's reach left the rows unmarked in one layout and marked in the
other; and an ``experimental`` given was never checked against the plan."""

from __future__ import annotations

import dataclasses
import json
import warnings

import numpy as np
import pyarrow as pa
import pytest
from test_massspec_search_ladder import _bundle, _params_set, _run, _targets

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.search.ladder import LadderContext
from constellation.massspec.search.ladder.scorer import (
    LadderIonReducer,
    LadderScorer,
    ladder_plan,
    ladder_sweep_settings,
)
from constellation.massspec.sweep.engine import sweep

_LABELLED = "LVNELTEFAK[Label:13C(6)15N(2)]"


@pytest.fixture(scope="module")
def labelled(tmp_path_factory):
    """The ladder fixture's run and targets, and one labelled target no
    isolation window transmits (eligible nowhere, so it scores no row)."""
    from constellation.massspec.precursor_major import build_precursor_major

    scans, pmz = _run(np.random.default_rng(11))
    bundle = _bundle(tmp_path_factory.mktemp("marks"), scans)
    build_precursor_major(bundle)
    base = _targets(pmz)
    row = base.slice(0, 1).to_pylist()[0]
    row.update(target_id=4, precursor_id=14, peptide_id=24, modified_sequence=_LABELLED, precursor_mz=None,
               is_decoy=False, decoy_set=None)  # fmt: skip
    targets = pa.concat_tables([base, pa.Table.from_pylist([row], schema=base.schema)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        lp = ladder_plan(bundle, targets, supply=_G())
    settings = ladder_sweep_settings(raw_ppm=30.0, acquisition_id=0)
    whole = lp.plan.experimental_paths(levels=lp.plan.levels, shadows=settings.shadows_for(2).exclude_own)
    assert whole
    return bundle, lp, settings, whole


def _settings(settings, kind):
    """The fixture's settings, the ion reducer's with eligible cells (a fit's)."""
    return settings if kind == "scorer" else ladder_sweep_settings(raw_ppm=30.0, acquisition_id=0,
                                                                   shadow_cells="eligible")  # fmt: skip


def _G() -> str:
    return LadderContext(parameters=_params_set(np.random.default_rng(3)), mu_run=0.0).g


def _reducer(kind, lp, **kw):
    if kind == "scorer":
        return LadderScorer(context=LadderContext(parameters=_params_set(np.random.default_rng(3)), mu_run=0.0),
                            totals=lp.totals, acquisition_id=0, **kw)  # fmt: skip
    return LadderIonReducer(context=LadderContext(window=20.0, supply=_G()), totals=lp.totals, acquisition_id=0,
                            **kw)  # fmt: skip


def _rows(result, kind) -> pa.Table:
    name = "ladder_evidence" if kind == "scorer" else "ladder_ions"
    t = result.table(name)
    keys = [c for c in ("scan", "query", "channel") if c in t.column_names]
    return t.sort_by([(c, "ascending") for c in keys])


_LAYOUTS = [("scan_major", 1, {}), ("scan_major", 2, {}), ("precursor_major", 1, {}),
            ("precursor_major", 2, {"unit_cells": 1, "reduce_rows": 1}),
            ("precursor_major", 1, {"unit_cells": 1, "reduce_rows": 1})]  # fmt: skip


@pytest.mark.parametrize("kind", ["scorer"])
def test_a_direct_reducer_marks_its_rows_alike_in_every_layout(labelled, tmp_path, kind):
    bundle, lp, settings, whole = labelled
    got = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for i, (layout, workers, kw) in enumerate(_LAYOUTS):
            s = dataclasses.replace(_settings(settings, kind), **kw)
            r = sweep(bundle, lp.plan, s, reducers=[_reducer(kind, lp)], layout=layout, workers=workers,
                      work_dir=tmp_path / f"w{i}")  # fmt: skip
            got.append(_rows(r, kind))
    assert got[0].num_rows
    assert set(got[0].column("experimental").to_pylist()) == {json.dumps(list(whole))}
    for t in got[1:]:
        assert t.equals(got[0])


@pytest.mark.parametrize("kind", ["scorer", "ions"])
@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_given_mark_short_of_the_plan_s_is_refused(labelled, kind, layout):
    """An ``experimental`` that leaves out a path the sweep's plan takes
    would write unmarked rows of an experimental sweep: refused, in either
    layout (the whole plan's paths reach every batch)."""
    bundle, lp, settings, whole = labelled
    for given in ((), (whole[0],) if len(whole) > 1 else ()):
        red = _reducer(kind, lp, experimental=given)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            with pytest.raises(ValueError, match="experimental"):
                sweep(bundle, lp.plan, _settings(settings, kind), reducers=[red], layout=layout)
    # The whole plan's, in any order, is taken.
    red = _reducer(kind, lp, experimental=tuple(reversed(whole)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        sweep(bundle, lp.plan, _settings(settings, kind), reducers=[red], layout=layout)


@pytest.mark.parametrize("kind", ["scorer", "ions"])
@pytest.mark.parametrize("given", [{"x": 1}, {"x"}, "x", (p for p in ["x"]), [""], ["x", "x"],
                                   [1]])  # fmt: skip
def test_an_experimental_that_is_not_a_list_of_paths_is_refused(labelled, kind, given):
    _, lp, _, _ = labelled
    with pytest.raises(ValueError, match="experimental"):
        _reducer(kind, lp, experimental=given)


def test_the_sweep_s_paths_stay_out_of_its_settings_record(labelled):
    """The whole plan's paths ride on the settings as the run's identity
    does (``_run``): not a setting, never compared or recorded."""
    _, _, settings, whole = labelled
    marked = dataclasses.replace(settings, _experimental=tuple(whole))
    assert marked == settings
    assert "_experimental" not in repr(marked)
