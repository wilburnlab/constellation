"""The annotation cache (``annotation.store``) and the runner
(``annotation.run``): commits, reading, compaction, and failure injection
between a result's write and its commit."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.annotation import store as store_mod
from constellation.annotation.base import (
    STANDARD_RESIDUES,
    AnnotatorContractError,
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    check_batch_result,
    refuse_by_sequence,
    statuses,
)
from constellation.annotation.keys import protein_keys
from constellation.annotation.run import annotate, distinct_proteins
from constellation.annotation.schemas import FAILED, HIT, NO_HIT, REFUSED
from constellation.annotation.store import CacheError, Store

T0 = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)


class Lysine:
    """Two feature sets: the fraction of K (a hit when there is one), and
    its count as text. ``fail_on`` makes ``run`` raise on a batch holding
    that residue; ``seen`` records every protein ``run`` was given."""

    name = "lysine"
    ADAPTER_VERSION = 1

    def __init__(
        self,
        *,
        fail_on: str | None = None,
        version: int = 1,
        break_contract: bool = False,
    ) -> None:
        self.fail_on = fail_on
        self.version = version
        self.break_contract = break_contract
        self.seen: list[str] = []
        self.capabilities = Capabilities(
            feature_sets=(
                FeatureSet("lysine.fraction", "scalars", ("fraction_k",)),
                FeatureSet(
                    "lysine.count", "scalars", ("count_k",), text_features=("count_k",)
                ),
            ),
            alphabet=STANDARD_RESIDUES,
            min_length=3,
            batch_size=2,
        )

    def identity(self):
        return {
            "name": self.name,
            "adapter_version": self.ADAPTER_VERSION,
            "version": self.version,
        }

    def check(self, batch):
        return refuse_by_sequence(batch, self.capabilities)

    def run(self, batch, work_dir):
        assert Path(work_dir).is_dir()
        seqs = batch.sequences
        self.seen += seqs
        if self.fail_on and any(self.fail_on in s for s in seqs):
            raise RuntimeError(f"tool crashed on {self.fail_on}")
        n = [s.count("K") for s in seqs]
        states = [HIT if k else NO_HIT for k in n]
        if self.break_contract:
            states = [HIT] * len(seqs)
        hit = [i for i, k in enumerate(n) if k]
        rows = batch.take(hit).proteins
        scal = pa.table(
            {
                "content_id": pa.concat_arrays(
                    [rows.column("content_id").combine_chunks()] * 2
                ),
                "seq_digest": pa.concat_arrays(
                    [rows.column("seq_digest").combine_chunks()] * 2
                ),
                "feature_set": ["lysine.fraction"] * len(hit)
                + ["lysine.count"] * len(hit),
                "feature": ["fraction_k"] * len(hit) + ["count_k"] * len(hit),
                "value": [n[i] / len(seqs[i]) for i in hit] + [None] * len(hit),
                "text": [None] * len(hit) + [str(n[i]) for i in hit],
            }
        )
        status = pa.concat_tables(
            [
                statuses(batch, "lysine.fraction", states),
                statuses(batch, "lysine.count", states),
            ]
        )
        return BatchResult(status, {"scalars": scal})


def _result(annot, seqs):
    b = Batch("x", protein_keys(seqs))
    return check_batch_result(annot, b, annot.run(b, Path(".")))


def _states(store):
    s = store.status()
    keys = dict(zip(protein_keys(PROTS).column("content_id").to_pylist(), PROTS))
    return {
        (keys.get(c, c), f): st
        for c, f, st in zip(
            *(s.column(n).to_pylist() for n in ("content_id", "feature_set", "state"))
        )
    }


PROTS = ["MKKV", "MAAV", "MKAV", "MWWW", "MXAV", "MK", "MKWK"]


# -- the store --------------------------------------------------------------


def test_commit_and_read_back(tmp_path):
    a = Lysine()
    st = Store(tmp_path, a.identity())
    c = st.commit("b1", _result(a, ["MKKV", "MAAV"]), now=T0)
    assert (c.states, c.dropped_terminal) == (4, 0)
    assert _states(st) == {
        (p, f): s
        for p, s in (("MKKV", HIT), ("MAAV", NO_HIT))
        for f in ("lysine.fraction", "lysine.count")
    }
    res = st.results("scalars")
    assert sorted(res.column("feature").to_pylist()) == ["count_k", "fraction_k"]
    assert st.status().column("completed_at").to_pylist()[0] == T0
    assert not list((st.dir / ".staging").iterdir())


def test_identity_is_recorded_once_and_checked(tmp_path):
    st = Store(tmp_path, Lysine().identity())
    (st.dir / "identity.json").write_text('{"name": "other", "adapter_version": 9}\n')
    with pytest.raises(CacheError, match="another identity"):
        Store(tmp_path, Lysine().identity())
    assert Store(tmp_path, Lysine(version=2).identity()).key != st.key


def test_a_second_commit_drops_what_is_terminal(tmp_path):
    a = Lysine()
    st = Store(tmp_path, a.identity())
    st.commit("b1", _result(a, ["MKKV", "MAAV"]), now=T0)
    # A second run (or a concurrent one) answers MKKV again, and MKAV anew.
    c = Store(tmp_path, a.identity()).commit(
        "b2", _result(a, ["MKKV", "MKAV"]), now=T0 + timedelta(seconds=5)
    )
    assert (c.states, c.dropped_terminal) == (2, 2)
    assert st.status(chosen=False).num_rows == 6  # never one answer twice
    assert st.results("scalars").num_rows == 4


def test_terminal_wins_over_failed_and_latest_failed_over_older(tmp_path):
    a = Lysine()
    st = Store(tmp_path, a.identity())
    b = Batch("x", protein_keys(["MKKV"]))
    failed = BatchResult(
        pa.concat_tables(
            [
                statuses(b, fs, [FAILED], ["first"])
                for fs in ("lysine.fraction", "lysine.count")
            ]
        )
    )
    st.commit("b1", failed, now=T0)
    failed2 = BatchResult(
        pa.concat_tables(
            [
                statuses(b, fs, [FAILED], ["second"])
                for fs in ("lysine.fraction", "lysine.count")
            ]
        )
    )
    st.commit("b2", failed2, now=T0 + timedelta(seconds=1))
    assert set(st.status().column("reason").to_pylist()) == {"second"}
    st.commit("b3", _result(a, ["MKKV"]), now=T0 + timedelta(seconds=2))
    assert set(st.status().column("state").to_pylist()) == {HIT}
    # A failure after a hit is dropped at commit.
    c = st.commit("b4", failed, now=T0 + timedelta(seconds=3))
    assert c.dropped_terminal == 2 and set(st.status().column("state").to_pylist()) == {
        HIT
    }


def test_a_batch_id_is_committed_once(tmp_path):
    a = Lysine()
    st = Store(tmp_path, a.identity())
    st.commit("b1", _result(a, ["MKKV"]))
    with pytest.raises(CacheError, match="already committed"):
        st.commit("b1", _result(a, ["MAAV"]))


def test_a_crash_between_write_and_commit_leaves_nothing(tmp_path, monkeypatch):
    a = Lysine()
    st = Store(tmp_path, a.identity())

    def crash(stage):
        assert (stage / "status.parquet").exists()
        raise KeyboardInterrupt("killed between write and commit")

    monkeypatch.setattr(store_mod, "_before_publish", crash)
    with pytest.raises(KeyboardInterrupt):
        st.commit("b1", _result(a, ["MKKV"]))
    assert st.batch_ids() == [] and st.status().num_rows == 0
    assert len(list((st.dir / ".staging").iterdir())) == 1  # left for the next commit
    monkeypatch.setattr(store_mod, "_before_publish", lambda stage: None)
    st.commit("b2", _result(a, ["MAAV"]))
    assert not list((st.dir / ".staging").iterdir())
    assert st.batch_ids() == ["b2"]


def test_compaction_is_invisible_to_a_reader(tmp_path):
    a = Lysine()
    st = Store(tmp_path, a.identity())
    for i, seqs in enumerate((["MKKV", "MAAV"], ["MKAV"], ["MWWW", "MKWK"])):
        st.commit(f"b{i}", _result(a, seqs), now=T0 + timedelta(seconds=i))
    before = (
        _states(st),
        sorted(st.results("scalars").column("value").to_pylist(), key=str),
    )
    merged = st.compact()
    assert st.batch_ids() == [merged]
    after = (
        _states(st),
        sorted(st.results("scalars").column("value").to_pylist(), key=str),
    )
    assert before == after
    assert st.compact() is None  # one batch: nothing to do


def test_a_status_read_before_a_compaction_is_refused_not_emptied(tmp_path):
    # Codex, 2026-12-09: results(status=<read before a compaction>) skipped
    # the removed batches and returned no rows for hit states.
    from constellation.annotation.store import StaleStatus

    a = Lysine()
    st = Store(tmp_path, a.identity())
    for i, seqs in enumerate((["MKKV", "MAAV"], ["MKAV"])):
        st.commit(f"b{i}", _result(a, seqs), now=T0 + timedelta(seconds=i))
    status = st.status()
    st.compact()
    with pytest.raises(StaleStatus):
        st.results("scalars", status=status)


def test_a_snapshot_is_whole_while_a_compaction_waits(tmp_path, monkeypatch):
    # The exporter's read: states and rows in one snapshot. A compaction
    # begun between its two reads waits for it, and every hit has its rows.
    import threading
    import time

    a = Lysine()
    st = Store(tmp_path, a.identity())
    for i, seqs in enumerate((["MKKV", "MAAV"], ["MKAV"], ["MWWW", "MKWK"])):
        st.commit(f"b{i}", _result(a, seqs), now=T0 + timedelta(seconds=i))
    real = Store._status
    threads = []

    def status_then_compact(self, **kw):
        out = real(self, **kw)
        if not threads:
            other = Store(tmp_path, a.identity())
            threads.append(threading.Thread(target=other.compact))
            threads[0].start()
            time.sleep(0.3)  # the compaction is now waiting on the lock
        return out

    monkeypatch.setattr(Store, "_status", status_then_compact)
    snap = st.snapshot(["scalars"])
    monkeypatch.setattr(Store, "_status", real)
    threads[0].join(10)
    hits = snap.status.filter(pc.equal(snap.status.column("state"), HIT))
    rows = snap.results["scalars"]
    want = {(r["content_id"], r["feature_set"]) for r in hits.to_pylist()}
    have = {(r["content_id"], r["feature_set"]) for r in rows.to_pylist()}
    assert want and want == have
    assert len(st.batch_ids()) == 1  # the compaction ran, after the snapshot


def test_compaction_interrupted_before_removal_counts_nothing_twice(
    tmp_path, monkeypatch
):
    a = Lysine()
    st = Store(tmp_path, a.identity())
    st.commit("b0", _result(a, ["MKKV", "MAAV"]), now=T0)
    st.commit("b1", _result(a, ["MKAV"]), now=T0 + timedelta(seconds=1))
    n_status, n_res = st.status().num_rows, st.results("scalars").num_rows

    def die(path):
        raise KeyboardInterrupt("killed during removal")

    monkeypatch.setattr(store_mod.shutil, "rmtree", die)
    with pytest.raises(KeyboardInterrupt):
        st.compact()
    assert (
        len([p for p in st.batches_dir.iterdir()]) == 3
    )  # the old two are still there
    assert st.status().num_rows == n_status and st.results("scalars").num_rows == n_res
    monkeypatch.setattr(store_mod.shutil, "rmtree", shutil.rmtree)


# -- the runner -------------------------------------------------------------


def test_annotate_records_every_state(tmp_path):
    a = Lysine()
    rep = annotate(PROTS, [a], cache_root=tmp_path)
    r = rep["lysine"]
    assert rep.proteins == len(PROTS) and r.attempted == len(PROTS)
    assert r.states["lysine.fraction"] == {
        HIT: 3,
        NO_HIT: 2,
        REFUSED: 2,
        FAILED: 0,
        "missing": 0,
    }
    st = Store(tmp_path, a.identity())
    reasons = dict(
        zip(
            st.status().column("state").to_pylist(),
            st.status().column("reason").to_pylist(),
        )
    )
    assert reasons[REFUSED].startswith(("residue_not_accepted", "too_short"))
    assert "MXAV" not in a.seen and "MK" not in a.seen  # refused, never run


def test_a_rerun_computes_nothing_new(tmp_path):
    annotate(PROTS, [Lysine()], cache_root=tmp_path)
    again = Lysine()
    r = annotate(PROTS + ["MKKV"], [again], cache_root=tmp_path)["lysine"]
    assert (r.already_done, r.attempted, r.batches) == (len(PROTS), 0, 0)
    assert again.seen == []


def test_a_failed_batch_is_retried_exactly(tmp_path):
    # Batches of 2 in order: [MKKV MAAV] [MKAV MWWW] [MXAV MK] [MKWK]; W fails.
    first = Lysine(fail_on="W")
    r = annotate(PROTS, [first], cache_root=tmp_path)["lysine"]
    assert len(r.failed_batches) == 2 and "tool crashed on W" in r.failed_batches[0][1]
    assert r.states["lysine.count"][FAILED] == 3  # MKAV, MWWW, MKWK
    second = Lysine()
    r2 = annotate(PROTS, [second], cache_root=tmp_path)["lysine"]
    assert sorted(second.seen) == sorted(["MKAV", "MWWW", "MKWK"])
    assert (
        r2.states["lysine.count"][FAILED] == 0
        and r2.states["lysine.count"]["missing"] == 0
    )


def test_a_kill_between_write_and_commit_is_retried_exactly(tmp_path, monkeypatch):
    calls = {"n": 0}

    def crash_second(stage):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("killed")

    monkeypatch.setattr(store_mod, "_before_publish", crash_second)
    with pytest.raises(KeyboardInterrupt):
        annotate(PROTS, [Lysine()], cache_root=tmp_path)
    monkeypatch.setattr(store_mod, "_before_publish", lambda stage: None)
    again = Lysine()
    r = annotate(PROTS, [again], cache_root=tmp_path)["lysine"]
    # Batch 1 was committed; batch 2 (MKAV, MWWW) was killed before its
    # commit; batches 3 and 4 never ran.
    assert sorted(again.seen) == sorted(["MKAV", "MWWW", "MKWK"])
    assert r.states["lysine.fraction"]["missing"] == 0


def test_a_broken_contract_stops_the_run(tmp_path):
    with pytest.raises(AnnotatorContractError):
        annotate(["MAAV", "MKKV"], [Lysine(break_contract=True)], cache_root=tmp_path)


def test_distinct_proteins_canonicalises_and_keeps_order():
    t = distinct_proteins(["mkkv", "MAAV*", "MKKV", "MAAV"])
    assert t.column("protein").to_pylist() == ["MKKV", "MAAV"]


def test_an_annotator_is_given_once(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        annotate(["MKKV"], [Lysine(), Lysine(version=2)], cache_root=tmp_path)


def test_concurrent_runs_of_overlapping_proteins_hold_each_answer_once(tmp_path):
    import threading

    sets = [PROTS[i:] + PROTS[:i] for i in range(4)]
    errors = []

    def go(seqs):
        try:
            annotate(seqs, [Lysine()], cache_root=tmp_path, batch_size=1)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=go, args=(s,)) for s in sets]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    st = Store(tmp_path, Lysine().identity())
    rows = st.status(chosen=False)
    pairs = rows.select(["content_id", "seq_digest", "feature_set"])
    assert pairs.group_by(pairs.column_names).aggregate([]).num_rows == rows.num_rows
    assert rows.num_rows == len(PROTS) * 2
    assert st.results("scalars").num_rows == 3 * 2
