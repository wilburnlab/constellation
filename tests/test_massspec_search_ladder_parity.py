"""Parity with the prototype (ladder-evidence plan §6.1): the ported model on
the pilot's own frozen rows (``tests/data/ladder_pilot``, written by
``scripts/freeze-ladder-pilot-fixture.py`` from protostar's pilot data)
gives the E the pilot's own code gave them, to 1e-6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from constellation.massspec.search.ladder import ParameterSet, ParityOffset
from constellation.massspec.search.ladder.replay import pilot_terminal, replay_pilot

DATA = Path(__file__).parent / "data" / "ladder_pilot"


@pytest.fixture(scope="module")
def pilot():
    return (pq.read_table(DATA / "pairs.parquet"), pq.read_table(DATA / "ions.parquet"),
            ParameterSet.load(DATA / "parameters.parquet"), json.loads((DATA / "grids.json").read_text()))  # fmt: skip


def test_the_replay_gives_the_pilots_e(pilot):
    pairs, ions, ps, _ = pilot
    want = pairs.column("expected_e").to_numpy()
    got = replay_pilot(pairs, ions, ps)
    assert pairs.num_rows > 250 and np.unique(pairs.column("fold").to_numpy()).tolist() == [0, 1]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    assert np.max(np.abs(got - want)) < 1e-9


def test_the_replay_gives_the_pilots_exported_winners(pilot):
    pairs, ions, ps, _ = pilot
    gold = pairs.column("gold_s").to_numpy(zero_copy_only=False).astype(np.float64)
    has = ~np.isnan(gold)
    assert has.sum() >= 20
    np.testing.assert_allclose(replay_pilot(pairs, ions, ps)[has], gold[has], rtol=0, atol=1e-6)


def test_the_hla2_99_pair_at_percentile_0_9_is_reproduced(pilot):
    # Two matched channels at percentile float32(0.9), which bins below the
    # float64 edge: a float64 percentile moved this pair's E by 0.72 (Codex).
    pairs, ions, ps, _ = pilot
    at = [i for i, (r, p) in enumerate(zip(pairs.column("run").to_pylist(), pairs.column("pair").to_pylist(),
                                           strict=True)) if r.startswith("03036a_BA3") and p == 3780]  # fmt: skip
    assert len(at) == 1
    got = replay_pilot(pairs, ions, ps)[at[0]]
    assert got == pytest.approx(0.577879777, abs=1e-6)
    assert got == pytest.approx(pairs.column("expected_e").to_numpy()[at[0]], abs=1e-9)


def test_the_fixture_holds_percentiles_whose_float32_bin_is_not_their_float64_one(pilot):
    # The pilot's percentiles are float32: float32(0.9) bins below the
    # float64 edge 0.9. The fixture holds such values among its matched ions,
    # so a port binning in float64 would fail the tests above.
    from constellation.massspec.search.ladder.model import percentile_bins

    pairs, ions, ps, _ = pilot
    pct = ions.column("pct").to_numpy()
    err = ions.column("err").to_numpy()
    exact = np.round(pct.astype(np.float64), 6)
    moved = (percentile_bins(pct) != percentile_bins(exact)) & np.isfinite(err)
    assert moved.sum() >= 1


def test_each_runs_offset_grid_gives_its_float32_offsets(pilot):
    pairs, ions, ps, grids = pilot
    rt_of = {(r, p): t for r, p, t in zip(pairs.column("run").to_pylist(), pairs.column("pair").to_pylist(),
                                          pairs.column("rt").to_pylist(), strict=True)}  # fmt: skip
    runs = ions.column("run").to_pylist()
    rt = np.array([rt_of[(r, p)] for r, p in zip(runs, ions.column("pair").to_pylist(), strict=True)])
    off = ions.column("offset").to_numpy()
    for run, grid in grids.items():
        at = np.array([r == run for r in runs])
        f = ParityOffset(tuple(grid["rt"]), tuple(grid["offset"]))
        np.testing.assert_array_equal(f(rt[at]).astype(np.float32), off[at])


def test_the_pilots_terminal_rule_reads_its_own_stripping():
    assert pilot_terminal("PEPTIDEK") == 0
    assert pilot_terminal("KPEPTIDE") == 1
    assert pilot_terminal("PEPTM[Oxidation]IDE") == 2
    assert pilot_terminal("PEPTIDEK[Label:13C(6)15N(2)]") == 0
