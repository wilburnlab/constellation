"""The prototype's fit, ported (ladder-evidence plan §3.8, parity): held to
the parameters the pilot's own ``fit`` gave on a frozen subset of its rows
(``tests/data/ladder_pilot_fit``, from
``scripts/freeze-ladder-pilot-fit-fixture.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.core.stats.fit_trace import FIT_TRACE_TABLE, trace_key
from constellation.massspec.search.ladder.fit_pilot import fit_pilot, fit_pilot_mode
from constellation.massspec.search.ladder.replay import pilot_rows, replay_pilot

DATA = Path(__file__).parent / "data" / "ladder_pilot_fit"


@pytest.fixture(scope="module")
def frozen():
    pairs = pq.read_table(DATA / "pairs.parquet")
    ions = pq.read_table(DATA / "ions.parquet")
    expected = json.loads((DATA / "expected.json").read_text())
    label = np.asarray(pairs.column("label").to_pylist())
    s = pairs.column("s").to_numpy()
    return pairs, ions, expected, (label == "in_pool") & (s >= 4), label == "control"


def _close(got, want):
    np.testing.assert_allclose(np.asarray(got, np.float64), np.asarray(want, np.float64), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("k", [0, 1])
def test_one_modes_fit_is_the_pilots(frozen, k):
    pairs, ions, expected, train, ctl = frozen
    rows = pilot_rows(pairs, ions)
    fitset = rows.fold != k
    prm = fit_pilot_mode(rows, fitset[rows.g], train & fitset, ctl & fitset)
    want = expected[str(k)]
    _close(prm.kappa, want["kappa"])
    _close(prm.f_null, want["fN"])
    _close(prm.f_real, want["fR"])
    _close(prm.sigma, want["sig"])
    _close(prm.a, want["a_c"])
    _close(prm.beta, want["beta_g"])
    assert prm.mu == pytest.approx(want["mu"], rel=1e-9, abs=1e-12)
    assert prm.extra["n_ctl_ions"] == want["n_ctl_ions"]
    assert prm.extra["n_train_pairs"] == want["n_train_pairs"]
    _close(prm.extra["sig_n"], want["sig_n"])
    assert prm.extra["n_ch"] == tuple(want["n_ch"])  # frozen provenance (D41)


@pytest.mark.parametrize("k", [0, 1])
def test_per_class_kappa_is_the_pilots(frozen, k):
    # With min_n = 50 the subset exercises the per-class solve.
    pairs, ions, expected, train, ctl = frozen
    rows = pilot_rows(pairs, ions)
    fitset = rows.fold != k
    prm = fit_pilot_mode(rows, fitset[rows.g], train & fitset, ctl & fitset, min_kappa_ions=50)
    want = np.asarray(expected[str(k)]["kappa_min50"])
    assert np.unique(want).size > 1
    _close(prm.kappa, want)


def test_the_driver_trains_each_fold_on_the_other_and_traces_it(frozen):
    pairs, ions, expected, train, ctl = frozen
    fit = fit_pilot(pairs, ions, train=train, control=ctl, min_train_pairs=100)
    assert sorted(fit.parameters.params) == [("DDA/28", 0), ("DDA/28", 1)]
    for k in (0, 1):
        _close(fit.parameters.params[("DDA/28", k)].a, expected[str(k)]["a_c"])
    t = fit.trace
    assert t.schema.equals(FIT_TRACE_TABLE, check_metadata=False)
    em = t.filter(pa.compute.equal(t.column("stage"), "em"))
    # The 60 updates, each row at the state its objective was evaluated at,
    # and the returned state's own objective at iteration 60 (Codex's review
    # of PR B after the PR A merge, L3).
    assert set(em.column("iteration").to_pylist()) == set(range(61))
    solves = t.filter(pa.compute.equal(t.column("stage"), "pi"))
    assert solves.num_rows > 0 and solves.column("residual").null_count == 0
    assert fit.parameters.meta["trace"] == trace_key(t)
    again = fit_pilot(pairs, ions, train=train, control=ctl, min_train_pairs=100)
    assert trace_key(again.trace) == trace_key(t) and again.parameters.key() == fit.parameters.key()
    # The fitted parameters score the frozen rows (no error, finite E).
    pairs_scored = pairs.append_column("expected_e", pa.array(np.zeros(pairs.num_rows)))
    assert np.all(np.isfinite(replay_pilot(pairs_scored, ions, fit.parameters)))


def test_a_mode_with_too_few_pairs_takes_the_references_of_its_fold(frozen):
    pairs, ions, expected, train, ctl = frozen
    # Call a fifth of the pairs another mode: too few to fit on its own.
    rng = np.random.default_rng(1)
    other = rng.random(pairs.num_rows) < 0.2
    mode = np.where(other, "3xHCD/25", "DDA/28")
    p2 = pairs.set_column(pairs.schema.get_field_index("mode"), "mode", pa.array(mode.tolist()))
    fit = fit_pilot(p2, ions, train=train, control=ctl, min_train_pairs=100)
    for k in (0, 1):
        ref = fit.parameters.params[("DDA/28", k)]
        got = fit.parameters.params[("3xHCD/25", k)]
        np.testing.assert_array_equal(got.a, ref.a)
        assert "DDA/28 parameters" in got.note
    # Without the reference mode, it is skipped and recorded.
    fit = fit_pilot(p2, ions, train=train, control=ctl, min_train_pairs=100, reference_mode="ITMS/x")
    assert ("3xHCD/25", 0) not in fit.parameters.params
    assert any(m == "3xHCD/25" for m, _, _ in fit.skipped)


def test_too_few_control_ions_borrow_the_references_chance_model(frozen):
    pairs, ions, expected, train, ctl = frozen
    rng = np.random.default_rng(2)
    mode = np.where(rng.random(pairs.num_rows) < 0.5, "3xHCD/25", "DDA/28")
    p2 = pairs.set_column(pairs.schema.get_field_index("mode"), "mode", pa.array(mode.tolist()))
    fit = fit_pilot(p2, ions, train=train, control=ctl, min_train_pairs=20)
    for k in (0, 1):
        got = fit.parameters.params[("3xHCD/25", k)]
        ref = fit.parameters.params[("DDA/28", k)]
        assert got.note == "borrowed"
        np.testing.assert_array_equal(got.kappa, ref.kappa)
        np.testing.assert_array_equal(got.f_null, ref.f_null)
        assert not np.array_equal(got.a, ref.a)


def test_a_skipped_mode_replays_as_zero(frozen):
    """Codex's review of PR B, M8: a mode and fold the fit skipped is
    unscored, E = 0 as in the prototype (the replay had raised)."""
    pairs, ions, expected, train, ctl = frozen
    other = np.random.default_rng(1).random(pairs.num_rows) < 0.2
    mode = np.where(other, "3xHCD/25", "DDA/28")
    p2 = pairs.set_column(pairs.schema.get_field_index("mode"), "mode", pa.array(mode.tolist()))
    fit = fit_pilot(p2, ions, train=train, control=ctl, min_train_pairs=100, reference_mode="ITMS/x")
    assert fit.skipped
    e = replay_pilot(p2, ions, fit.parameters)
    fold = p2.column("fold").to_numpy()
    skipped = np.array([(m, int(f)) in {(s[0], s[1]) for s in fit.skipped} for m, f in zip(mode, fold, strict=True)])
    assert skipped.any() and (~skipped).any()
    assert np.all(e[skipped] == 0) and np.all(np.isfinite(e))
