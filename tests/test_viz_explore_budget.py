"""The Explore memory budget (docs/plans/explore-v2.md §3.3.2)."""

from __future__ import annotations

import threading
import time

import pytest

from constellation.viz.explore.budget import (
    BudgetExceeded,
    Cancel,
    Cancelled,
    MemoryBudget,
    parse_size,
)


def _get(b, key, size, lease, **kw):
    return b.get(key, lambda: f"v{key}", lambda v: size, lease, **kw)


def test_least_recent_unheld_entries_are_evicted():
    b = MemoryBudget(100)
    for k in "abc":
        with b.lease() as lease:
            _get(b, k, 40, lease)
    # a, b, c of 40 each in 100: a went when c came
    assert "a" not in b and "b" in b and "c" in b
    with b.lease() as lease:
        _get(b, "b", 40, lease)  # b is now the most recent
    with b.lease() as lease:
        _get(b, "d", 40, lease)
    assert "c" not in b and "b" in b and "d" in b
    assert b.used == 80


def test_pinned_and_leased_entries_stay():
    b = MemoryBudget(100)
    b.pin("index", "I", 50)
    with b.lease() as held:
        _get(b, "x", 40, held)
        with b.lease() as other:
            with pytest.raises(BudgetExceeded) as e:
                _get(b, "y", 20, other, what="column y")
        assert e.value.needed == 20 and e.value.held == 90
        assert "column y needs 20 B" in str(e.value)
        assert "x" in b
    with b.lease() as other:
        _get(b, "y", 20, other)
    assert "x" not in b and "index" in b  # x was released, then evicted
    b.drop(lambda k: k == "index")
    assert "index" not in b


def test_check_refuses_beforehand():
    b = MemoryBudget(100)
    b.pin("i", 0, 70)
    b.check("a grouping", 30)
    with pytest.raises(BudgetExceeded, match="a grouping needs 31 B"):
        b.check("a grouping", 31)


def test_one_computation_for_concurrent_requests():
    b = MemoryBudget(10**6)
    calls = []
    gate = threading.Event()

    def make():
        calls.append(1)
        gate.wait(5)
        return "value"

    got = []

    def ask():
        with b.lease() as lease:
            got.append(b.get("k", make, lambda v: 10, lease))

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join(5)
    assert got == ["value"] * 6 and len(calls) == 1 and b.computed["k"] == 1


def test_at_most_two_heavy_computations_at_once():
    b = MemoryBudget(10**6, heavy=2)
    running, peak = [0], [0]
    lock = threading.Lock()

    def make():
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.1)
        with lock:
            running[0] -= 1
        return 1

    def ask(i):
        with b.lease() as lease:
            b.get(i, make, lambda v: 1, lease, heavy=True)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert peak[0] == 2


def test_a_cancelled_request_stops_waiting_and_another_takes_over():
    b = MemoryBudget(10**6, heavy=1)
    gate = threading.Event()
    with b.lease() as busy_lease:
        # one heavy slot, held
        t = threading.Thread(
            target=lambda: b.get("slow", lambda: gate.wait(5), lambda v: 1, busy_lease, heavy=True)
        )
        t.start()
        time.sleep(0.1)
        cancel = Cancel()
        cancel.set()
        with b.lease() as lease, pytest.raises(Cancelled):
            b.get("other", lambda: 1, lambda v: 1, lease, heavy=True, cancel=cancel)
        gate.set()
        t.join(5)
    # the maker of a flight is cancelled while waiting for a slot; a waiter
    # on the same key makes it itself
    b2 = MemoryBudget(10**6, heavy=1)
    hold = threading.Event()
    blocker = threading.Thread(
        target=lambda: b2.get("block", lambda: hold.wait(5), lambda v: 1, b2.lease().__enter__(), heavy=True)
    )
    blocker.start()
    time.sleep(0.05)
    c1 = Cancel()
    errors, values = [], []

    def first():
        with b2.lease() as lease:
            try:
                b2.get("k", lambda: "made", lambda v: 1, lease, heavy=True, cancel=c1)
            except Cancelled as e:
                errors.append(e)

    def second():
        with b2.lease() as lease:
            values.append(b2.get("k", lambda: "made", lambda v: 1, lease, heavy=True))

    t1 = threading.Thread(target=first)
    t1.start()
    time.sleep(0.05)
    t2 = threading.Thread(target=second)
    t2.start()
    time.sleep(0.05)
    c1.set()
    t1.join(5)
    hold.set()
    t2.join(5)
    blocker.join(5)
    assert len(errors) == 1 and values == ["made"]


def test_parse_size():
    assert parse_size("4G") == 4 * 1024**3
    assert parse_size("1500M") == 1500 * 1024**2
    assert parse_size("512") == 512
    for bad in ("", "x", "4Q", "0", "-1G"):
        with pytest.raises(ValueError):
            parse_size(bad)


def test_a_heavy_computation_needing_another_holds_one_slot():
    # two groupings at once, each loading a cold column: with two slots
    # they must not each wait for the other's
    b = MemoryBudget(10**6, heavy=2)
    both = threading.Barrier(2)
    done = []

    def grouping(i):
        with b.lease() as lease:

            def make():
                both.wait(5)
                b.get(("col", i), lambda: i, lambda v: 1, lease, heavy=True)
                return i

            done.append(b.get(("groups", i), make, lambda v: 1, lease, heavy=True))

    threads = [threading.Thread(target=grouping, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert sorted(done) == [0, 1]


def test_memory_is_given_back_once_enough_is_evicted(monkeypatch):
    import constellation.viz.explore.budget as B

    calls = []
    monkeypatch.setattr(B, "give_back", lambda: calls.append(1))
    monkeypatch.setattr(B, "TRIM_AFTER", 100)
    b = MemoryBudget(100)
    for k in "abc":  # a evicted (60) when b came, b when c came: 120
        with b.lease() as lease:
            _get(b, k, 60, lease)
        if k == "b":
            assert calls == [] and b.given_back == 0  # 60 evicted: not yet
    assert calls == [1] and b.given_back == 1
    b.drop(lambda k: True)  # c, 60: under the threshold again
    with b.lease():
        pass
    assert calls == [1]


def test_give_back_runs_here():
    from constellation.viz.explore.budget import give_back

    give_back()  # Arrow's pool, and glibc's heap where libc is glibc
    give_back()
