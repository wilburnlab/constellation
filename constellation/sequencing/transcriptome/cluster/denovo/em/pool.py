"""An ordered map over a fork pool, for the EM's per-item work.

The final rebuild relates and re-consensuses survivors one at a time, and the
atlas builder aligns member reads block by block; both hand a module-level
function a list of calls and want the results back in order, without
holding every call's result (or future) at once. No torch below the fork:
the parent may already have started torch's thread pool, and a torch op in
a forked child deadlocks on it (sequencing CLAUDE.md, "No torch below the
fork").
"""

from __future__ import annotations

import multiprocessing as mp
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import Any

#: Calls in flight per worker: enough to keep each busy, few enough that the
#: pending results stay small.
IN_FLIGHT = 4


def imap_fork(
    fn: Callable[..., Any],
    calls: Iterable[tuple[tuple, dict]],
    threads: int,
    *,
    in_flight: int = IN_FLIGHT,
) -> Iterator[Any]:
    """``fn(*args, **kw)`` for each ``(args, kw)`` of ``calls``, in order: in
    this process for one worker, else in a fork pool holding at most
    ``workers * in_flight`` calls in flight. ``fn`` must be module-level, so
    it pickles by name."""
    calls = list(calls)
    workers = max(1, min(int(threads), len(calls)))
    if workers == 1:
        for args, kw in calls:
            yield fn(*args, **kw)
        return
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        flying: deque = deque()
        try:
            for args, kw in calls:
                flying.append(pool.submit(fn, *args, **kw))
                if len(flying) >= workers * in_flight:
                    yield flying.popleft().result()
            while flying:
                yield flying.popleft().result()
        finally:
            for future in flying:
                future.cancel()


__all__ = ["IN_FLIGHT", "imap_fork"]
