"""A fitted parameter set's experimental paths reach every published output
of a reducer used directly (ladder-evidence D60, D63; Codex's review of PR B
after the PR A merge, M6): the reducer's schema named the fitted paths and its
rows both, but the sweep's stamp replaced the schema's mark, so ``table()``
and the ion files a fit reads named the plan's paths alone, and ion rows have
no column to recover the fitted path from. Fixed by the union the sweep now
takes (Codex's third review of PR A, M4); held here with fitted parameters
that carry a path of their own."""

from __future__ import annotations

import dataclasses
import json
import warnings

import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder_marks_layout import _reducer, labelled  # noqa: F401  (fixture)

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.search.ladder.scorer import _write_parts
from constellation.massspec.sweep.engine import sweep
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY


def _paths(metadata) -> set[str]:
    raw = (metadata or {}).get(EXPERIMENTAL_KEY)
    return set(json.loads(raw)) if raw is not None else set()


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_fitted_paths_reach_the_table_and_the_written_files(labelled, tmp_path, layout):  # noqa: F811
    bundle, lp, settings, whole = labelled
    red = _reducer("scorer", lp, per_ion=True)
    fitted = dataclasses.replace(red.context.parameters, meta={**red.context.parameters.meta,
                                                                "experimental": ["fit-only"]})  # fmt: skip
    red = dataclasses.replace(red, context=dataclasses.replace(red.context, parameters=fitted))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        result = sweep(bundle, lp.plan, settings, reducers=[red], layout=layout, work_dir=tmp_path / "w")
    want = set(whole) | {"fit-only"}
    for name in ("ladder_evidence", "ladder_ions"):
        assert _paths(result.table(name).schema.metadata) == want, name
        out = _write_parts(result, name, tmp_path / f"out-{name}")
        files = sorted(out.glob("*.parquet"))
        assert files
        for f in files:
            assert _paths(pq.read_schema(f).metadata) == want, (name, f.name)
