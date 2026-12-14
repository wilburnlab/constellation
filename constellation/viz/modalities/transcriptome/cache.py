"""Per-process caches for the transcriptome browser.

Two things are slow enough to keep:

- a run's cluster index (``em.results.cluster_index``: ~23 s and ~128 MB
  for 1.67M clusters, the time it takes to stream every consensus once to
  measure it), keyed by ``clusters.parquet``'s path and modification time;
- replays and the support tables made from them. A replay re-runs one
  template's M-step (a second for a typical cluster, a minute for 20,000
  reads), and the support view asks for six things about it at once (a
  summary and five tables), so the work is **single-flight**: the first
  request starts it, the others wait on the same future, and the result is
  kept in a small LRU. It runs on a dedicated one-worker executor, so a
  slow replay never holds a thread of the server's own pool, and one
  replay at a time keeps peak memory to one template's.

Every key carries the run's revision (:func:`run_revision`): the identity,
modification time and size of the files a pipeline rewrites whenever it
changes what a replay reads — each round's records and the final stage's
outputs — so a run finalized again, or replaced, is never served (or
certified ``verified``) from what was computed on the one before.

A request that is cancelled stops waiting; it does not cancel the work,
which another request may be waiting on too. Work nobody waits on any more
is cancelled if it has not started, and its key is free again either way.

An atlas (docs/plans/transcriptome-atlas.md, PR1) needs none of that: its
handles are keyed by the revision ``CURRENT`` names when a request arrives
(so a newly published revision gets a new handle, and a handle never sees
its revision change under it), a list's sort order is computed once per
revision and kept, and a support view from the store runs on an executor of
its own — never queued behind a replay. Opening an atlas's current revision
drops the handles of the revisions it superseded (each holds its index, a
few hundred MB at scale); a view pinned to one opens it again. Whether a
revision still describes its run (``atlas_mismatch``) is decided once per
revision and run revision.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa


class SingleFlight:
    """An LRU of computed values where concurrent requests for one key
    share one computation."""

    def __init__(self, max_entries: int, executor: ThreadPoolExecutor) -> None:
        self._max = max_entries
        self._executor = executor
        self._entries: OrderedDict[Any, Any] = OrderedDict()
        self._running: dict[Any, Future] = {}
        #: Requests waiting on each running future.
        self._waiters: dict[Future, int] = {}
        self._lock = threading.Lock()
        #: How many computations ran, for the tests.
        self.computed = 0

    def _future(self, key: Any, compute: Callable[[], Any]) -> Future:
        """The future for ``key``, with one more waiter counted on it."""
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                done: Future = Future()
                done.set_result(self._entries[key])
                return done
            running = self._running.get(key)
            if running is None:
                running = self._executor.submit(self._run, key, compute)
                self._running[key] = running
                self._waiters[running] = 0
                # A future cancelled before it started never runs `_run`,
                # so its key is released here rather than there.
                running.add_done_callback(lambda f, k=key: self._forget(k, f))
            self._waiters[running] = self._waiters.get(running, 0) + 1
            return running

    def _forget(self, key: Any, future: Future) -> None:
        with self._lock:
            if self._running.get(key) is future:
                del self._running[key]
            self._waiters.pop(future, None)

    def _release(self, future: Future) -> None:
        """One waiter stopped waiting; cancel the work if it was the last
        and the work has not started."""
        with self._lock:
            left = self._waiters.get(future, 0) - 1
            if left > 0:
                self._waiters[future] = left
                return
            self._waiters.pop(future, None)
        future.cancel()  # a no-op once running or done

    def _run(self, key: Any, compute: Callable[[], Any]) -> Any:
        # The key's running future is released by its done callback
        # (`_forget`), which also covers a future that never ran.
        value = compute()
        with self._lock:
            self.computed += 1
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)
        return value

    def get(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Blocking: from a thread that is not this cache's executor's."""
        future = self._future(key, compute)
        try:
            return future.result()
        finally:
            self._done_waiting(future)

    def _done_waiting(self, future: Future) -> None:
        with self._lock:
            if future in self._waiters:
                self._waiters[future] -= 1

    def get_here(self, key: Any, compute: Callable[[], Any]) -> Any:
        """The cached value, or computed in the calling thread. For a
        computation already running on the shared one-worker executor (a
        support table needing its replay), where submitting would wait on
        the worker it occupies."""
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
        return self._run(key, compute)

    async def aget(self, key: Any, compute: Callable[[], Any]) -> Any:
        """From an ``async`` endpoint, waiting without holding a thread.

        Shielded: cancelling this request does not cancel the shared work,
        which only stops if no request is left waiting for it."""
        future = self._future(key, compute)
        try:
            value = await asyncio.shield(asyncio.wrap_future(future))
        except asyncio.CancelledError:
            if future.cancelled():
                raise
            self._release(future)
            raise
        self._done_waiting(future)
        return value

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


#: One replay at a time: a 20,000-read template takes ~4 GB.
_REPLAY_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tx-replay")
_INDEX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tx-index")

REPLAYS = SingleFlight(max_entries=3, executor=_REPLAY_EXECUTOR)
SUPPORT = SingleFlight(max_entries=16, executor=_REPLAY_EXECUTOR)
INDEXES = SingleFlight(max_entries=4, executor=_INDEX_EXECUTOR)

#: Support views from an atlas's store: memory-mapped slices, a fraction of
#: a second each, so several at once and never behind a replay.
_STORE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="tx-store")
STORE_SUPPORT = SingleFlight(max_entries=32, executor=_STORE_EXECUTOR)

#: Open atlas revisions, by revision directory: (the atlas source they were
#: opened for, the handle); list orders, by (revision directory, sort,
#: descending); and whether a revision describes its run, by (revision
#: directory, the run's revision).
_ATLASES: "OrderedDict[str, tuple[str, Any]]" = OrderedDict()
_SORTS: "OrderedDict[tuple, Any]" = OrderedDict()
_VERDICTS: "OrderedDict[tuple, str | None]" = OrderedDict()
_ATLAS_LOCK = threading.Lock()
_MAX_ATLASES = 4
_MAX_SORTS = 16
_MAX_VERDICTS = 64


#: Files a pipeline rewrites whenever it changes what a replay or the
#: cluster index reads: the final stage's outputs, and each round's records.
_RUN_FILES = (
    "manifest.json",
    "clusters.parquet",
    "cluster_nodes.parquet",
    "cluster_membership.parquet",
)
_ROUND_FILES = (
    "_SUCCESS",
    "round.json",
    "params.json",
    "refine.json",
    "final.json",
    "final_params.json",
    "merged_final.parquet",
    "templates/_SUCCESS",
)


def _stat(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


def run_revision(run_dir: Path) -> tuple:
    """What a run's evidence is, as of now: the identity, modification time
    and size of each file in ``_RUN_FILES`` and of each round's
    ``_ROUND_FILES``. A pipeline never changes a round's shards or the
    final outputs without rewriting these, and a run replaced at the same
    path has new files, so a changed revision is a changed run. Some 60
    ``stat`` calls for a twelve-round run."""
    run_dir = Path(run_dir)
    parts: list[Any] = [str(run_dir)]
    parts.extend(_stat(run_dir / name) for name in _RUN_FILES)
    rounds = run_dir / "rounds"
    try:
        names = sorted(p.name for p in rounds.iterdir() if p.is_dir())
    except OSError:
        names = []
    for name in names:
        parts.append(name)
        parts.extend(_stat(rounds / name / f) for f in _ROUND_FILES)
    return tuple(parts)


async def cluster_index_for(run_dir: Path) -> pa.Table:
    def load() -> pa.Table:
        from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
            cluster_index,
        )

        return cluster_index(run_dir)

    revision = await asyncio.to_thread(run_revision, run_dir)
    return await INDEXES.aget(revision, load)


def atlas_revision(atlas_dir: Path) -> Path | None:
    """The revision directory an atlas source serves now: a pinned revision
    itself, else whatever ``CURRENT`` names (None when nothing is
    published)."""
    from constellation.core.revisions import resolve_current

    atlas_dir = Path(atlas_dir)
    if (atlas_dir / "stages").is_dir() and (atlas_dir / "manifest.json").exists():
        return atlas_dir
    return resolve_current(atlas_dir)


def atlas_handle(atlas_dir: Path, revision: str | None = None):
    """The open handle of the revision ``atlas_dir`` serves now — or of
    ``revision``, which pins every request of one view to the revision its
    summary came from (a revision published between two of them must not mix
    into the view). Opened once per revision and kept; its index and store
    load on first use."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError, open_atlas

    if revision is None:
        rev = atlas_revision(atlas_dir)
        if rev is None:
            raise AtlasError(f"{atlas_dir}: no published revision")
    else:
        rev = revision_dir_named(atlas_dir, revision)
    key = str(rev.resolve())
    source = str(Path(atlas_dir).resolve())
    with _ATLAS_LOCK:
        got = _ATLASES.get(key)
        if got is not None:
            _ATLASES.move_to_end(key)
            if revision is None:
                _evict_superseded(source, key)
            return got[1]
    handle = open_atlas(rev)
    with _ATLAS_LOCK:
        _ATLASES[key] = (source, handle)
        _ATLASES.move_to_end(key)
        if revision is None:
            _evict_superseded(source, key)
        while len(_ATLASES) > _MAX_ATLASES:
            gone, _ = _ATLASES.popitem(last=False)
            _drop_explore({gone})
    return handle


def _evict_superseded(source: str, current: str) -> None:
    """Under the lock: drop the handles (and list orders, and what Explore
    holds of them) of ``source``'s revisions other than ``current``, the one
    it serves now (V6)."""
    stale = [k for k, (src, _h) in _ATLASES.items() if src == source and k != current]
    for k in stale:
        del _ATLASES[k]
    if stale:
        gone = set(stale)
        for k in [k for k in _SORTS if k[0] in gone]:
            del _SORTS[k]
        _drop_explore(gone)


def _drop_explore(revision_dirs: set[str]) -> None:
    """Release what the Explore budget holds of these revisions (keyed by
    ``("atlas", <revision dir>)``); entries a running request leases stay
    until it is done."""
    from constellation.viz.explore.budget import BUDGET

    keys = {("atlas", d) for d in revision_dirs}
    BUDGET.drop(lambda k: isinstance(k, tuple) and bool(k) and k[0] in keys)


def atlas_mismatch(handle, run_dir: Path) -> str | None:
    """Why ``handle``'s revision does not describe ``run_dir`` as it is now,
    or None (``atlas.read.atlas_run_mismatch``; review of 2026-12-07, V1).
    Decided once per revision and run revision, so a request costs the
    ``stat`` calls of :func:`run_revision`."""
    from constellation.sequencing.transcriptome.atlas.read import atlas_run_mismatch

    key = (str(Path(handle.path).resolve()), run_revision(run_dir))
    with _ATLAS_LOCK:
        if key in _VERDICTS:
            _VERDICTS.move_to_end(key)
            return _VERDICTS[key]
    reason = atlas_run_mismatch(handle, run_dir)
    with _ATLAS_LOCK:
        _VERDICTS[key] = reason
        while len(_VERDICTS) > _MAX_VERDICTS:
            _VERDICTS.popitem(last=False)
    return reason


def revision_dir_named(atlas_dir: Path, revision: str) -> Path:
    """The directory of revision ``revision`` of an atlas source (an atlas
    directory, or one pinned revision), or ``AtlasError`` when it is not
    there (pruned since, or never one of this atlas's)."""
    import re

    from constellation.sequencing.transcriptome.atlas.read import AtlasError

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", revision or ""):
        raise AtlasError(f"not a revision name: {revision!r}")
    atlas_dir = Path(atlas_dir)
    pinned = atlas_revision(atlas_dir) if (atlas_dir / "stages").is_dir() else None
    if pinned is not None:
        # Named by its manifest, as the client was told it (V3): a revision
        # copied out under another directory name is still that revision.
        candidate = pinned if _manifest_revision(pinned) == revision else None
    else:
        candidate = atlas_dir / "revisions" / revision
    if candidate is None or not (candidate / "manifest.json").exists():
        raise AtlasError(
            f"revision {revision} is not in {atlas_dir} (pruned since the view was "
            f"opened?): reopen the cluster"
        )
    return candidate


def _manifest_revision(revision_dir: Path) -> str:
    """The revision a revision directory's manifest names (its directory's
    name where the manifest names none, as the reader has it)."""
    import json

    try:
        got = json.loads((Path(revision_dir) / "manifest.json").read_text())
    except (OSError, ValueError):
        got = None
    name = got.get("revision") if isinstance(got, dict) else None
    return str(name) if name else Path(revision_dir).name


def sort_order(handle, table: pa.Table, sort: str, descending: bool):
    """The row order of ``table`` (the handle's list) by ``sort`` then
    ``cluster_id``, computed once per revision and kept."""
    import pyarrow.compute as pc

    key = (str(handle.path), sort, bool(descending))
    with _ATLAS_LOCK:
        got = _SORTS.get(key)
        if got is not None:
            _SORTS.move_to_end(key)
            return got
    order = pc.sort_indices(
        table,
        sort_keys=[(sort, "descending" if descending else "ascending"), ("cluster_id", "ascending")],
    ).to_numpy()
    with _ATLAS_LOCK:
        _SORTS[key] = order
        while len(_SORTS) > _MAX_SORTS:
            _SORTS.popitem(last=False)
    return order


def clear_all() -> None:
    for cache in (REPLAYS, SUPPORT, INDEXES, STORE_SUPPORT):
        cache.clear()
    with _ATLAS_LOCK:
        _drop_explore({k for k in _ATLASES})
        _ATLASES.clear()
        _SORTS.clear()
        _VERDICTS.clear()


__all__ = [
    "INDEXES",
    "REPLAYS",
    "STORE_SUPPORT",
    "SUPPORT",
    "SingleFlight",
    "atlas_handle",
    "atlas_mismatch",
    "atlas_revision",
    "clear_all",
    "revision_dir_named",
    "cluster_index_for",
    "run_revision",
    "sort_order",
]
