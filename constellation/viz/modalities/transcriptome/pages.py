"""Constellation pages (docs/plans/explore-v2.md §3.7): a group of an
atlas's clusters aligned, one by one, to one of them.

A page *instance* is fixed when it is opened: the revision and its
population, the frame cluster and the member list. Its id is a digest of
those, so the same source and frame open the same instance, and nothing
re-chooses it later. The instance's tables are made once, by the domain's
``align_group``, as an entry of Explore's budget (a heavy computation:
single flight, within the slots, counted by size); this module keeps which
pages were opened where, in a small LRU. A page let go by either is a 404
``page_unknown`` and the client opens it again. What a page's description
says of its source (its size, how many were left out) is the request's,
never the cached instance's: two sources may keep the same members.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The most members an instance holds, the frame among them (§3.7).
MAX_PAGE_MEMBERS = 1000
#: Instances kept per process (each at most 1,000 members' tables).
PAGE_CACHE_SIZE = 16


class PageError(ValueError):
    """A request for a page that cannot be opened as asked (HTTP 422)."""

    def __init__(self, message: str, field: str = "") -> None:
        super().__init__(message)
        self.field = field

    def to_json(self) -> dict:
        return {"error": str(self), "field": self.field}


@dataclass(frozen=True)
class Instance:
    """What a page shows, chosen from its source."""

    revision: str
    population: str
    frame: int
    members: tuple[int, ...]  # sorted, the frame among them
    n_source: int

    @property
    def left_out(self) -> int:
        return self.n_source - len(self.members)

    @property
    def page_id(self) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update(f"de_novo|{self.revision}|{self.population}|{self.frame}|".encode())
        h.update(np.asarray(self.members, dtype="<i8").tobytes())
        return h.hexdigest()


def choose_instance(
    ids: np.ndarray,
    depth: np.ndarray,
    *,
    revision: str,
    population: str,
    frame: int | None = None,
    limit: int | None = None,
) -> Instance:
    """The instance of a source (cluster ids ``ids``, each with its read
    count ``depth``): the frame is the deepest cluster (ties to the lower
    id) unless one of the source's members is asked for; a source of more
    than ``limit`` clusters keeps its deepest, the frame always among them.
    """
    if limit is None:
        limit = MAX_PAGE_MEMBERS
    ids = np.asarray(ids, dtype=np.int64)
    depth = np.asarray(depth, dtype=np.int64)
    if ids.size == 0:
        raise PageError("a page's source holds no cluster", "selection")
    # deepest first, ties to the lower id
    order = np.lexsort((ids, -depth))
    if frame is None:
        frame = int(ids[order[0]])
    elif not np.any(ids == int(frame)):
        raise PageError(f"the frame (cluster {frame}) is not a member of the page's source", "frame")
    frame = int(frame)
    if ids.size <= limit:
        kept = ids
    else:
        ranked = ids[order]
        others = ranked[ranked != frame][: limit - 1]
        kept = np.concatenate([others, [frame]])
    return Instance(
        revision=revision,
        population=population,
        frame=frame,
        members=tuple(int(i) for i in np.sort(kept)),
        n_source=int(ids.size),
    )


@dataclass
class Page:
    """An opened instance and its tables (an ``atlas.group.GroupTables``),
    or, as :data:`PAGES` keeps it, the budget key they are held under."""

    instance: Instance
    tables: Any = None
    key: tuple | None = None


def page_bytes(tables) -> int:
    """What a page's tables hold (the budget's size of the entry)."""
    return int(
        tables.rows.nbytes + tables.departures.nbytes + tables.insertions.nbytes
        + len(tables.frame_sequence)
    )


class PageCache:
    """The opened pages, least recently used dropped first."""

    def __init__(self, size: int = PAGE_CACHE_SIZE) -> None:
        self.size = size
        self._pages: OrderedDict[tuple, Page] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Page | None:
        with self._lock:
            page = self._pages.get(key)
            if page is not None:
                self._pages.move_to_end(key)
            return page

    def put(self, key: tuple, page: Page) -> Page:
        with self._lock:
            self._pages[key] = page
            self._pages.move_to_end(key)
            while len(self._pages) > self.size:
                self._pages.popitem(last=False)
            return page

    def clear(self) -> None:
        with self._lock:
            self._pages.clear()


PAGES = PageCache()


def page_meta(page: Page, index_row: dict) -> dict:
    """What the client is told of an opened page (JSON)."""
    t = page.tables
    rows = t.rows
    aligned = rows.column("aligned").to_pylist()
    inst = page.instance
    return {
        "page": inst.page_id,
        "frame_kind": "de_novo",
        "revision": inst.revision,
        "population": inst.population,
        "frame": inst.frame,
        "frame_sequence": t.frame_sequence,
        "frame_length": len(t.frame_sequence),
        "orf_start": index_row.get("orf_start"),
        "orf_end": index_row.get("orf_end"),
        "n_source": inst.n_source,
        "n_members": len(inst.members),
        "left_out": inst.left_out,
        "n_aligned": int(sum(bool(a) for a in aligned)),
        "n_unaligned": int(sum(not a for a in aligned)),
        "sequence_source": t.sequence_source,
        "warnings": list(t.warnings),
    }


__all__ = [
    "MAX_PAGE_MEMBERS",
    "PAGES",
    "PAGE_CACHE_SIZE",
    "Instance",
    "Page",
    "PageCache",
    "PageError",
    "choose_instance",
    "page_bytes",
    "page_meta",
]
