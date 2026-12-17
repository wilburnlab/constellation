"""One process-wide memory budget for Explore (docs/plans/explore-v2.md §3.3.2).

Every derived object (a loaded column, a quantity matrix, a permutation, a
grouping, a page) is an entry of one byte-bounded LRU, with its size.

- An entry may be **pinned** (an open handle's index): counted, never evicted.
- An entry in use by a running request is **leased**: a request holds what
  it reads until it is done, and eviction never removes a leased entry.
- Concurrent requests for one missing entry share one computation
  (single flight); the computation runs in the first requester's thread.
- An entry that cannot be admitted, even with everything unleased evicted,
  is refused: :class:`BudgetExceeded` says what it would need. So is a
  computation estimated beforehand to need more than the budget.
- At most ``heavy`` computations (a cold column, a grouping, a page, the
  quantity matrix) run at once; others wait for a slot. A slot belongs to
  a thread: what a thread holding one needs next runs in that slot, and a
  thread with none (a light computation needing a heavy one included)
  waits for one like any request. A thread that waits for a computation
  another thread is making gives its slot back while it waits and takes
  one again after, so the slots are never all held by threads waiting on
  a computation that needs one (two groupings and the layer both needed
  deadlocked so), and a light computation that needs heavy work never
  runs it past the slots (Codex, 2026-12-17: three cold layers loaded at
  once with two slots).
- A computation takes a :class:`Cancel` token and stops at its next stage
  boundary once its request is gone (:class:`Cancelled`).
- Once evictions have let go of :data:`TRIM_AFTER` bytes, the memory is
  given back to the system when the next request ends (:func:`give_back`).
  Otherwise the allocators keep it: on em_261116, 0.7 GB above what the
  budget held (P9).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

#: The default budget (this workstation; ``viz transcriptome --memory-budget``).
DEFAULT_BYTES = 4 * 1024**3
#: Heavy computations at once.
DEFAULT_HEAVY = 2
#: Bytes evicted after which the memory is given back (:func:`give_back`).
TRIM_AFTER = 256 * 1024**2

_libc = None


def give_back() -> None:
    """Return freed memory to the system: Arrow's pool, then glibc's heap
    (numpy's arrays), where the C library is glibc. Neither frees anything
    still referenced."""
    global _libc
    import pyarrow as pa

    pa.default_memory_pool().release_unused()
    if _libc is None:
        try:
            lib = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
            _libc = lib if hasattr(lib, "malloc_trim") else False
        except OSError:
            _libc = False
    if _libc:
        _libc.malloc_trim(0)


_UNITS = {"": 1, "B": 1, "K": 1024, "KB": 1024, "M": 1024**2, "MB": 1024**2,
          "G": 1024**3, "GB": 1024**3, "T": 1024**4, "TB": 1024**4}


def parse_size(text: str) -> int:
    """Bytes from ``4G``, ``1500M``, ``2.5GB`` or a plain number (binary units)."""
    import re

    m = re.fullmatch(r"\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)\s*", str(text))
    unit = m.group(2).upper() if m else None
    if m is None or unit not in _UNITS:
        raise ValueError(f"{text!r} is not a size (e.g. 4G, 1500M)")
    n = int(float(m.group(1)) * _UNITS[unit])
    if n <= 0:
        raise ValueError(f"{text!r} is no budget")
    return n


class BudgetExceeded(MemoryError):
    """A request needing more memory than the budget allows."""

    def __init__(self, what: str, needed: int, budget: int, held: int) -> None:
        super().__init__(
            f"{what} needs {_size(needed)}; the budget is {_size(budget)} "
            f"with {_size(held)} held by running requests and pinned handles "
            f"(viz transcriptome --memory-budget)"
        )
        self.what = what
        self.needed = needed
        self.budget = budget
        self.held = held


class Cancelled(Exception):
    """The request a computation was for has gone."""


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


class Cancel:
    """A request's cancellation token: set when its client has gone."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    @property
    def is_set(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        """Raise :class:`Cancelled` at a stage boundary once set."""
        if self._event.is_set():
            raise Cancelled("the request was cancelled")


NEVER = Cancel()  # a token nothing sets


@dataclass
class _Entry:
    value: Any
    size: int
    pinned: bool = False
    leases: int = 0


@dataclass
class _Flight:
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


class Lease:
    """What one request holds: released together when it is done."""

    def __init__(self, budget: MemoryBudget) -> None:
        self._budget = budget
        self._keys: list[Hashable] = []

    def _add(self, key: Hashable) -> None:
        self._keys.append(key)

    def release(self) -> None:
        keys, self._keys = self._keys, []
        self._budget._release(keys)

    def __enter__(self) -> Lease:
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class MemoryBudget:
    def __init__(self, limit: int = DEFAULT_BYTES, heavy: int = DEFAULT_HEAVY) -> None:
        self.limit = int(limit)
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._flights: dict[Hashable, _Flight] = {}
        self._lock = threading.Lock()
        self._heavy = threading.BoundedSemaphore(heavy)
        self.heavy_slots = heavy
        #: per thread: whether it holds a heavy slot (``slot``)
        self._inside = threading.local()
        #: heavy computations running now, and the most at once (the tests)
        self.running_heavy = 0
        self.max_running_heavy = 0
        #: computations run, by key, for the tests
        self.computed: dict[Hashable, int] = {}
        #: bytes evicted since memory was last given back
        self._evicted = 0
        #: times memory was given back, for the tests
        self.given_back = 0

    # ── what is held ─────────────────────────────────────────────────

    @property
    def used(self) -> int:
        with self._lock:
            return sum(e.size for e in self._entries.values())

    def held(self) -> int:
        """Bytes that cannot be evicted now (pinned or leased)."""
        with self._lock:
            return self._held()

    def _held(self) -> int:
        return sum(e.size for e in self._entries.values() if e.pinned or e.leases)

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._entries

    def stats(self) -> dict:
        with self._lock:
            return {
                "limit": self.limit,
                "used": sum(e.size for e in self._entries.values()),
                "held": self._held(),
                "entries": len(self._entries),
                "pinned": sum(1 for e in self._entries.values() if e.pinned),
            }

    def set_limit(self, limit: int) -> None:
        with self._lock:
            self.limit = int(limit)
            self._evict(0)

    def clear(self) -> None:
        """Drop every entry nothing holds (the tests; a closed session)."""
        with self._lock:
            for k in [k for k, e in self._entries.items() if not e.leases]:
                del self._entries[k]

    def drop(self, predicate: Callable[[Hashable], bool]) -> None:
        """Drop the entries whose key ``predicate`` accepts (a handle
        superseded), pinned ones included, unless leased."""
        with self._lock:
            for k in [k for k, e in self._entries.items() if predicate(k) and not e.leases]:
                self._evicted += self._entries.pop(k).size

    # ── admitting ────────────────────────────────────────────────────

    def _evict(self, need: int) -> bool:
        """Evict unheld entries, least recent first, until ``need`` more
        bytes fit; False if they cannot."""
        total = sum(e.size for e in self._entries.values())
        if total + need <= self.limit:
            return True
        for k in list(self._entries):
            e = self._entries[k]
            if e.pinned or e.leases:
                continue
            del self._entries[k]
            total -= e.size
            self._evicted += e.size
            if total + need <= self.limit:
                return True
        return total + need <= self.limit

    def pin(self, key: Hashable, value: Any, size: int) -> Any:
        """Count ``value`` and never evict it (until dropped). A pin is
        admitted even past the budget: what is already open stays open."""
        with self._lock:
            if key not in self._entries:
                self._evict(size)
                self._entries[key] = _Entry(value, int(size), pinned=True)
            return self._entries[key].value

    def put(self, key: Hashable, value: Any, size: int, *, what: str = "") -> Any:
        """Admit ``value`` (an upload: evictable like anything made here,
        never pinned); the value held under ``key`` if one already is."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                return entry.value
            if not self._evict(int(size)):
                raise BudgetExceeded(what or str(key), int(size), self.limit, self._held())
            self._entries[key] = _Entry(value, int(size))
            return value

    def acquire(self, key: Hashable, lease: Lease) -> Any | None:
        """The value held under ``key``, held by ``lease`` from now on; None
        if nothing is (never made, or evicted)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            entry.leases += 1
            self._entries.move_to_end(key)
            lease._add(key)
            return entry.value

    def check(self, what: str, needed: int) -> None:
        """Refuse beforehand a computation estimated at ``needed`` bytes
        that cannot fit beside what is held."""
        with self._lock:
            held = self._held()
            if needed + held > self.limit:
                raise BudgetExceeded(what, needed, self.limit, held)

    def get(
        self,
        key: Hashable,
        make: Callable[[], Any],
        size_of: Callable[[Any], int],
        lease: Lease,
        *,
        what: str = "",
        heavy: bool = False,
        cancel: Cancel = NEVER,
    ) -> Any:
        """The entry for ``key``, made by ``make`` if missing (once, however
        many ask together), held by ``lease`` until it is released."""
        slot = False  # a heavy slot taken in this call (not an outer one's)
        try:
            while True:
                with self._lock:
                    entry = self._entries.get(key)
                    if entry is not None:
                        entry.leases += 1
                        self._entries.move_to_end(key)
                        lease._add(key)
                        return entry.value
                    flight = self._flights.get(key)
                    mine = flight is None
                    if mine and heavy and not self._has_slot():
                        mine = None  # take a slot first, then look again
                    elif mine:
                        flight = self._flights[key] = _Flight()
                if mine is None:
                    self._take_slot(cancel)
                    slot = True
                    continue
                if not mine:
                    if slot:  # someone else is making it: no slot needed to wait
                        self._give_slot()
                        slot = False
                    self._wait(flight, cancel)
                    if flight.error is not None and not isinstance(flight.error, Cancelled):
                        raise flight.error
                    continue  # made (or its maker gave up): look again
                try:
                    cancel.check()
                    value = self._run(make, heavy)
                    size = int(size_of(value))
                    with self._lock:
                        if not self._evict(size):
                            raise BudgetExceeded(what or str(key), size, self.limit, self._held())
                        self._entries[key] = _Entry(value, size, leases=1)
                        lease._add(key)
                        self.computed[key] = self.computed.get(key, 0) + 1
                    return value
                except BaseException as exc:
                    flight.error = exc
                    raise
                finally:
                    with self._lock:
                        self._flights.pop(key, None)
                    flight.done.set()
        finally:
            if slot:
                self._give_slot()

    def heavy(self, make: Callable[[], Any], cancel: Cancel = NEVER) -> Any:
        """Run ``make`` in a heavy slot (not cached: a batch whose parts the
        caller admits one by one)."""
        cancel.check()
        if self._has_slot():
            return self._run(make, True)
        self._take_slot(cancel)
        try:
            cancel.check()
            return self._run(make, True)
        finally:
            self._give_slot()

    def _run(self, make: Callable[[], Any], heavy: bool) -> Any:
        """``make()``, counted as heavy work running when ``heavy`` and not
        already inside heavy work of this thread."""
        tl = self._inside
        count = heavy and not getattr(tl, "running", False)
        if count:
            with self._lock:
                self.running_heavy += 1
                self.max_running_heavy = max(self.max_running_heavy, self.running_heavy)
            tl.running = True
        try:
            return make()
        finally:
            if count:
                tl.running = False
                with self._lock:
                    self.running_heavy -= 1

    def _has_slot(self) -> bool:
        return bool(getattr(self._inside, "slot", False))

    def _wait(self, flight: _Flight, cancel: Cancel) -> None:
        """Wait for another thread's computation, this thread's slot (if it
        holds one) given back meanwhile and taken again after."""
        tl = self._inside
        held = self._has_slot()
        paused = held and getattr(tl, "running", False)
        if held:
            if paused:  # its heavy work is suspended, not running
                with self._lock:
                    self.running_heavy -= 1
            self._give_slot()
        try:
            while not flight.done.wait(0.05):
                cancel.check()
        finally:
            if held:
                # taken again whatever happened: the caller that holds it
                # gives it back (if cancelled while waiting for it, the
                # caller's own exception is on its way and the slot is
                # free again a moment later)
                self._take_slot(NEVER)
                if paused:
                    with self._lock:
                        self.running_heavy += 1
                        self.max_running_heavy = max(self.max_running_heavy, self.running_heavy)

    def _take_slot(self, cancel: Cancel) -> None:
        while not self._heavy.acquire(timeout=0.05):
            cancel.check()
        self._inside.slot = True

    def _give_slot(self) -> None:
        self._inside.slot = False
        self._heavy.release()

    def _release(self, keys: list[Hashable]) -> None:
        with self._lock:
            for k in keys:
                e = self._entries.get(k)
                if e is not None and e.leases > 0:
                    e.leases -= 1
            self._evict(0)
            trim = self._evicted >= TRIM_AFTER
            if trim:
                self._evicted = 0
                self.given_back += 1
        if trim:  # outside the lock: the request's own objects are gone by now
            give_back()

    @contextmanager
    def lease(self) -> Iterator[Lease]:
        lease = Lease(self)
        try:
            yield lease
        finally:
            lease.release()


#: The process's budget.
BUDGET = MemoryBudget()


__all__ = [
    "BUDGET",
    "BudgetExceeded",
    "Cancel",
    "Cancelled",
    "DEFAULT_BYTES",
    "DEFAULT_HEAVY",
    "Lease",
    "MemoryBudget",
    "NEVER",
    "parse_size",
]
