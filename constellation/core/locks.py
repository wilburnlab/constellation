"""A lock on a file, across threads and processes: exclusive, or shared
by readers.

For read-modify-write of a small shared record (an experiment's manifest
and acquisitions table, say) by several searches running at once,
whether as threads of one command or as separate commands. ``flock``
locks belong to an open file description, so two threads that each open
the lock file block each other just as two processes do.

POSIX only in substance (Linux, WSL, macOS). Where ``fcntl`` is missing
the lock is a per-process reader-writer lock with ``flock``'s semantics
(shared holders do not exclude each other, an exclusive holder excludes
everyone): threads are still kept apart, separate processes are not.
:data:`CROSS_PROCESS` says which of the two a caller has.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

#: Whether :func:`file_lock` excludes other processes (``fcntl`` present) or
#: only other threads of this one.
CROSS_PROCESS = _fcntl is not None


class _ReaderWriter:
    """The fallback: any number of shared holders or one exclusive holder,
    no preference for waiting writers (as ``flock``), so a thread holding it
    shared may take it shared again."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writer = False

    def acquire(self, *, shared: bool, wait: bool) -> bool:
        with self._cond:
            def free() -> bool:
                return not self._writer and (shared or self._readers == 0)

            if not free():
                if not wait:
                    return False
                self._cond.wait_for(free)
            if shared:
                self._readers += 1
            else:
                self._writer = True
            return True

    def release(self, *, shared: bool) -> None:
        with self._cond:
            if shared:
                self._readers -= 1
            else:
                self._writer = False
            self._cond.notify_all()


_FALLBACK: dict[str, _ReaderWriter] = {}
_FALLBACK_GUARD = threading.Lock()


class LockHeld(BlockingIOError):
    """:func:`file_lock` with ``wait=False`` found the lock taken."""


@contextmanager
def file_lock(
    path: Path | str, *, wait: bool = True, shared: bool = False
) -> Iterator[None]:
    """Hold an exclusive lock on ``path`` (created if missing) for the
    block. The file itself is left in place afterwards; its contents are
    never used.

    ``wait=False``: raise :class:`LockHeld` at once, before the block
    runs, if someone else holds it (for "one at a time, and tell the
    second one so" rather than "take turns").

    ``shared=True``: a reader's lock, held by any number of readers at once
    and by none while a writer holds it exclusively (for reading several
    files of a record a writer replaces together). A shared holder may take
    it shared again; nobody holding it may take it exclusively (each call
    opens the file anew, and two open files lock each other out), which
    deadlocks. Without ``fcntl`` the same rules hold between threads of this
    process and nothing is excluded between processes (:data:`CROSS_PROCESS`).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _fcntl is None:  # pragma: no cover - Windows
        with _FALLBACK_GUARD:
            lock = _FALLBACK.setdefault(str(path.resolve()), _ReaderWriter())
        if not lock.acquire(shared=shared, wait=wait):
            raise LockHeld(f"{path} is held")
        try:
            yield
        finally:
            lock.release(shared=shared)
        return
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            mode = _fcntl.LOCK_SH if shared else _fcntl.LOCK_EX
            _fcntl.flock(fd, mode if wait else mode | _fcntl.LOCK_NB)
        except BlockingIOError:
            raise LockHeld(f"{path} is held") from None
        try:
            yield
        finally:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
    finally:
        os.close(fd)


__all__ = ["CROSS_PROCESS", "LockHeld", "file_lock"]
