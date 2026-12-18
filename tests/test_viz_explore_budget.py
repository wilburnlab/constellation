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


class _WatchedSlots:
    """The budget's slots, saying when a thread is waiting for one."""

    def __init__(self, n):
        self._sem = threading.BoundedSemaphore(n)
        self.waiting = threading.Event()

    def acquire(self, timeout=None):
        got = self._sem.acquire(timeout=timeout)
        if not got:
            self.waiting.set()
        return got

    def release(self):
        self._sem.release()


def _run_all(targets, deadline=10.0):
    """Start ``targets`` (functions of a Cancel) in threads; whether all
    finished within ``deadline``. Those that did not are cancelled, so a
    deadlock fails the test rather than hanging it."""
    cancels = [Cancel() for _ in targets]
    errors = []

    def wrap(fn, c):
        try:
            fn(c)
        except Cancelled:
            pass
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=wrap, args=(fn, c), daemon=True) for fn, c in zip(targets, cancels)]
    return threads, cancels, errors


def test_two_heavy_computations_needing_one_another_request_is_making_do_not_deadlock():
    # Codex, 2026-12-17: two groupings hold both slots; a third request asks
    # for the layer both need. It must not claim the layer and then wait for
    # a slot while the two wait for the layer.
    b = MemoryBudget(10_000, heavy=2)
    slots = b._heavy = _WatchedSlots(2)
    both_inside = threading.Barrier(3)
    go_on = threading.Event()

    def grouping(name):
        def run(cancel):
            def make():
                both_inside.wait(5)
                go_on.wait(5)
                with b.lease() as inner:
                    b.get("layer", lambda: "L", lambda v: 1, inner, heavy=True, cancel=cancel)
                return name
            with b.lease() as lease:
                b.get(name, make, lambda v: 1, lease, heavy=True, cancel=cancel)
        return run

    def layer(cancel):
        with b.lease() as lease:
            b.get("layer", lambda: "L", lambda v: 1, lease, heavy=True, cancel=cancel)

    threads, cancels, errors = _run_all([grouping("g1"), grouping("g2"), layer])
    threads[0].start()
    threads[1].start()
    both_inside.wait(5)  # both groupings hold their slots
    threads[2].start()
    assert slots.waiting.wait(5)  # the layer's request is waiting for a slot
    go_on.set()  # now both groupings ask for the layer
    for t in threads:
        t.join(10)
    stuck = [t for t in threads if t.is_alive()]
    for c in cancels:
        c.set()
    for t in threads:
        t.join(5)
    assert not stuck, "deadlocked"
    assert not errors
    assert b.computed == {"g1": 1, "g2": 1, "layer": 1}
    assert b.max_running_heavy <= 2


def test_a_light_computation_needing_a_heavy_one_while_both_slots_wait_on_it():
    # a request making something light (a layer's adjacency) that needs
    # something heavy (the layer) while two heavy ones wait on the light one:
    # they give their slots back while they wait, so the layer gets one
    b = MemoryBudget(10_000, heavy=2)
    b._heavy = _WatchedSlots(2)
    inside = threading.Barrier(3)
    light_started = threading.Event()
    go_on = threading.Event()

    def heavy_needing_light(name):
        def run(cancel):
            def make():
                inside.wait(5)
                go_on.wait(5)
                with b.lease() as inner:
                    b.get("adjacency", light, lambda v: 1, inner, cancel=cancel)
                return name
            with b.lease() as lease:
                b.get(name, make, lambda v: 1, lease, heavy=True, cancel=cancel)
        return run

    def light():
        light_started.set()
        with b.lease() as inner:
            b.get("layer", lambda: "L", lambda v: 1, inner, heavy=True)
        return "A"

    def asks_light(cancel):
        with b.lease() as lease:
            b.get("adjacency", light, lambda v: 1, lease, cancel=cancel)

    threads, cancels, errors = _run_all(
        [heavy_needing_light("g1"), heavy_needing_light("g2"), asks_light]
    )
    threads[0].start()
    threads[1].start()
    inside.wait(5)
    threads[2].start()
    assert light_started.wait(5)
    go_on.set()
    for t in threads:
        t.join(10)
    stuck = [t for t in threads if t.is_alive()]
    for c in cancels:
        c.set()
    for t in threads:
        t.join(5)
    assert not stuck, "deadlocked"
    assert not errors
    assert b.computed == {"g1": 1, "g2": 1, "adjacency": 1, "layer": 1}
    assert b.max_running_heavy <= 2


def test_a_request_waiting_for_a_slot_claims_nothing():
    # while both slots are held, a third heavy request takes no flight: a
    # request that already holds a slot makes the entry itself
    b = MemoryBudget(10_000, heavy=2)
    slots = b._heavy = _WatchedSlots(2)
    hold = threading.Event()
    inside = threading.Barrier(3)

    def holder(name):
        def run(cancel):
            def make():
                inside.wait(5)
                hold.wait(5)
                return name
            with b.lease() as lease:
                b.get(name, make, lambda v: 1, lease, heavy=True, cancel=cancel)
        return run

    def third(cancel):
        with b.lease() as lease:
            b.get("x", lambda: "X", lambda v: 1, lease, heavy=True, cancel=cancel)

    threads, cancels, errors = _run_all([holder("a"), holder("b"), third])
    threads[0].start()
    threads[1].start()
    inside.wait(5)
    threads[2].start()
    assert slots.waiting.wait(5)
    assert "x" not in b._flights
    hold.set()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads)
    assert not errors and "x" in b


class _Concurrency:
    """How many callers are inside at once, and the most there were."""

    def __init__(self):
        self._lock = threading.Lock()
        self.now = 0
        self.most = 0

    def __enter__(self):
        with self._lock:
            self.now += 1
            self.most = max(self.most, self.now)

    def __exit__(self, *exc):
        with self._lock:
            self.now -= 1


def test_light_computations_needing_heavy_ones_stay_within_the_slots():
    # Codex, 2026-12-17: a thread making anything ran heavy work without a
    # slot, so three cold layers each under a light adjacency loaded at once
    # with two slots. Each must finish, and never more than two at once.
    b = MemoryBudget(10**6, heavy=2)
    inside = _Concurrency()

    def load(name):
        with inside:
            time.sleep(0.3)  # long enough for all three to be inside at once
        return name

    def adjacency(name):
        def run(cancel):
            def make():
                with b.lease() as inner:
                    return b.get(("layer", name), lambda: load(name), lambda v: 1, inner,
                                 heavy=True, cancel=cancel)
            with b.lease() as lease:
                b.get(("adjacency", name), make, lambda v: 1, lease, cancel=cancel)
        return run

    threads, cancels, errors = _run_all([adjacency(n) for n in "abc"])
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    stuck = [t for t in threads if t.is_alive()]
    for c in cancels:
        c.set()
    assert not stuck and not errors
    assert inside.most == 2
    assert b.max_running_heavy == 2
    assert sorted(k for k in b.computed if k[0] == "layer") == [("layer", n) for n in "abc"]


def test_run_adjacency_over_cold_layers_stays_within_the_slots():
    # the same through the engine: Run.adjacency (light) loading a cold
    # layer (heavy), three layers asked for at once
    import pyarrow as pa

    from constellation.viz.explore import catalogue as K
    from constellation.viz.explore.engine import Run

    b = MemoryBudget(10**8, heavy=2)
    inside = _Concurrency()

    class Source:
        key = "src"
        catalogue = K.Catalogue([])
        n_rows = 0
        id_column = "index.cluster_id"
        reads_column = None

        def load(self, column):
            raise KeyError(column.id)

        def layers(self):
            return {n: {"family": "relation"} for n in "abc"}

        def load_layer(self, name):
            with inside:
                time.sleep(0.3)
            return pa.table({"src_cluster_id": pa.array([1], pa.int64()),
                             "dst_cluster_id": pa.array([2], pa.int64())})

    src = Source()

    def ask(name):
        def run(cancel):
            with b.lease() as lease:
                Run(src, lease, cancel, budget=b).adjacency(name)
        return run

    threads, cancels, errors = _run_all([ask(n) for n in "abc"])
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    stuck = [t for t in threads if t.is_alive()]
    for c in cancels:
        c.set()
    assert not stuck and not errors
    assert inside.most == 2
    assert b.max_running_heavy == 2


def test_a_heavy_computation_waiting_on_one_that_needs_a_slot_lends_its_own():
    # one slot: A (heavy) needs X (light), which another request is making
    # and which needs Y (heavy). A gives its slot back while it waits.
    b = MemoryBudget(10**6, heavy=1)
    x_started = threading.Event()
    a_waiting = threading.Event()

    def x_make():
        x_started.set()
        a_waiting.wait(5)
        with b.lease() as inner:
            b.get("Y", lambda: "y", lambda v: 1, inner, heavy=True)
        return "x"

    def asks_x(cancel):
        with b.lease() as lease:
            b.get("X", x_make, lambda v: 1, lease, cancel=cancel)

    def asks_a(cancel):
        def a_make():
            a_waiting.set()
            with b.lease() as inner:
                b.get("X", x_make, lambda v: 1, inner, cancel=cancel)
            return "a"
        with b.lease() as lease:
            b.get("A", a_make, lambda v: 1, lease, heavy=True, cancel=cancel)

    threads, cancels, errors = _run_all([asks_x, asks_a])
    threads[0].start()
    assert x_started.wait(5)
    threads[1].start()
    for t in threads:
        t.join(10)
    stuck = [t for t in threads if t.is_alive()]
    for c in cancels:
        c.set()
    assert not stuck, "deadlocked"
    assert not errors
    assert b.computed == {"X": 1, "Y": 1, "A": 1}
    assert b.max_running_heavy == 1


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
