"""The annotation cache: what every run has computed, keyed by protein.

One directory per annotator identity (``base.identity_key``) under a root
shared by every run (``default_cache_root()``)::

    <root>/<identity_key>/
        identity.json            the identity, written once
        aux/<name>               files the identity declares (``auxiliary``),
                                 copied in before identity.json is written
        provenance.json          where the inputs came from (not the key)
        .lock                    core.locks: commits and compaction
        .staging/                batches being written (under the lock)
        .work/                   annotators' scratch (``work_dir``)
        batches/<batch>/
            status.parquet       ANNOTATION_STATUS_TABLE
            scalars.parquet …    each result shape the batch has rows of
            replaces.json        compaction only: the batches it replaces

**Commit (contract C7, review P6).** Under the lock: the batch's rows are
filtered against what the cache already holds (a (protein, feature set)
already in a terminal state is dropped, so two runs of overlapping proteins
never hold one answer twice), written into ``.staging/`` and fsynced, then
renamed into ``batches/`` in one step. A batch is in the cache exactly when
its directory is there; an interrupted commit leaves only staging, which the
next commit clears, and its proteins are retried.

**Reading.** The union of the batches (as one ``pa.dataset``), less those a
compaction replaced; per (protein, feature set) a terminal state wins over
``failed``, then the latest. Result rows are those of the chosen ``hit``'s
own batch. A reader holds the lock shared, so no commit or compaction
changes the batches while it reads; states and results read together come
from one :meth:`Store.snapshot` (a compaction between two separate reads
removes the batches the first read's states name, and :meth:`Store.results`
then refuses that status rather than return its hits without their rows).

**Compaction** writes what a reader sees as one batch that names the
batches it replaces, renamed in under the lock, and then removes them: a
crash before the removal leaves them ignored, never counted twice.

**Auxiliary files.** An identity may declare files a reader needs beside
the rows (``"auxiliary": {name: {"sha256": ..., "bytes": ...}}``: Pfam's
clan table, say). The store copies each in, checking its hash, before it
writes ``identity.json``, so a store that has an identity has them; a copy
of the store carries them, and a summary reads them from the store, never
from a database (atlas plan §8, PR3a §2.2). A declared file missing or of
the wrong size is a :class:`CacheError` when the store is opened.

**Provenance** (``provenance.json``) is what a person needs to read the
results and the key leaves out: the label the inputs were known by, where
they lived, their licence and attribution. It is written once, when the
store is made; a later run under another label adds it to
``labels_seen``. It never changes what the store holds.

**Opening a store by its key** (:meth:`Store.open`) reads its
``identity.json`` and checks that the identity has that key: nothing about
the annotator is constructed, so a store is read, listed
(:func:`list_stores`) and published after its tool is gone.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from constellation.annotation.base import (
    AnnotatorContractError,
    BatchResult,
    check_identity,
    identity_key,
)
from constellation.annotation.schemas import (
    ANNOTATION_STATUS_TABLE,
    RESULT_SCHEMAS,
    TERMINAL_STATES,
)
from constellation.core.locks import file_lock

__all__ = [
    "CacheError",
    "Snapshot",
    "StaleStatus",
    "Store",
    "StoreSummary",
    "default_cache_root",
    "list_stores",
    "new_batch_id",
]

_KEY = ["content_id", "seq_digest"]
_PAIR = [*_KEY, "feature_set"]
STATUS_FILE = "status.parquet"
REPLACES_FILE = "replaces.json"
AUX_DIR = "aux"
PROVENANCE_FILE = "provenance.json"
#: The fields of a provenance record (``labels_seen`` is kept by the store).
PROVENANCE_FIELDS = ("label", "source", "licence", "attribution")
_AUX_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class CacheError(RuntimeError):
    """The cache directory is not what this code writes."""


class StaleStatus(CacheError):
    """A status read earlier names batches a compaction has since replaced:
    read states and results together (:meth:`Store.snapshot`)."""


def default_cache_root() -> Path:
    """``$CONSTELLATION_ANNOTATION_CACHE``, else ``~/.constellation/annotation``."""
    env = os.environ.get("CONSTELLATION_ANNOTATION_CACHE")
    return Path(env) if env else Path.home() / ".constellation" / "annotation"


def new_batch_id(now: datetime | None = None) -> str:
    """``b<UTC time>-<random>``: unique, and in commit order by name."""
    now = now or datetime.now(UTC)
    return f"b{now:%Y%m%dT%H%M%S%f}-{uuid.uuid4().hex[:8]}"


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(table: pa.Table, path: Path) -> None:
    pq.write_table(table, path)
    with open(path, "rb") as fh:
        os.fsync(fh.fileno())


def declared_auxiliary(identity: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The auxiliary files ``identity`` declares, by name: ``{"sha256", "bytes"}``."""
    aux = identity.get("auxiliary") or {}
    if not isinstance(aux, Mapping):
        raise CacheError(f"an identity's auxiliary files are a mapping, not {aux!r}")
    out = {}
    for name, spec in aux.items():
        if not isinstance(name, str) or not _AUX_NAME.match(name):
            raise CacheError(f"auxiliary file name {name!r} is not one plain file name")
        if (
            not isinstance(spec, Mapping)
            or not isinstance(spec.get("sha256"), str)
            or not isinstance(spec.get("bytes"), int)
        ):
            raise CacheError(f"auxiliary file {name}: needs its sha256 and bytes")
        out[name] = {"sha256": spec["sha256"], "bytes": spec["bytes"]}
    return out


def auxiliary_spec(path: Path | str) -> dict[str, Any]:
    """``{"sha256", "bytes"}`` of a file, as an identity declares it."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return {"sha256": h.hexdigest(), "bytes": n}


def _choose(status: pa.Table) -> pa.Table:
    """One row per (protein, feature set): terminal over failed, then the
    latest commit (``completed_at``, then batch id)."""
    if not status.num_rows:
        return status
    terminal = pc.is_in(status.column("state"), pa.array(sorted(TERMINAL_STATES)))
    rank = pc.if_else(terminal, pa.scalar(0, pa.int8()), pa.scalar(1, pa.int8()))
    t = status.append_column("_rank", rank).append_column(
        "_row", pa.array(range(status.num_rows), pa.int64())
    )
    t = t.sort_by(
        [
            ("_rank", "ascending"),
            ("completed_at", "descending"),
            ("batch", "descending"),
        ]
    )
    # The first row of each pair in that order (an ordered group_by).
    first = t.group_by(_PAIR, use_threads=False).aggregate([("_row", "first")])
    rows = first.column("_row_first")
    return status.take(pc.take(rows, pc.sort_indices(rows)))


def _terminal(status: pa.Table) -> pa.Table:
    terminal = pc.is_in(status.column("state"), pa.array(sorted(TERMINAL_STATES)))
    return status.filter(terminal).select(_PAIR)


@dataclass(frozen=True)
class Snapshot:
    """States and result rows read under one lock."""

    status: pa.Table
    results: dict[str, pa.Table]


@dataclass(frozen=True)
class Commit:
    """What one commit kept and dropped."""

    batch: str
    states: int
    dropped_terminal: int


class Store:
    """The cache of one annotator identity."""

    def __init__(
        self,
        root: Path | str,
        identity: Mapping[str, Any],
        *,
        create: bool = True,
        auxiliary: Mapping[str, Path | str] | None = None,
    ) -> None:
        """The store of ``identity`` under ``root``, made if absent; with
        ``create=False`` an existing store, nothing made or written.
        ``auxiliary`` gives the source of each file the identity declares,
        copied in when the store is made (or when a declared one is missing)."""
        self.identity = check_identity(identity)
        self.auxiliary_files = declared_auxiliary(self.identity)
        self.key = identity_key(self.identity)
        self.root = Path(root)
        self.dir = self.root / self.key
        self.batches_dir = self.dir / "batches"
        self.staging_dir = self.dir / ".staging"
        self.work_root = self.dir / ".work"
        self.lock_path = self.dir / ".lock"
        self.aux_dir = self.dir / AUX_DIR
        self._aux_verified: set[str] = set()
        if create:
            self._init(dict(auxiliary or {}))
        else:
            self._check_existing()

    def _check_existing(self) -> None:
        path = self.dir / "identity.json"
        if not path.is_file() or json.loads(path.read_text()) != self.identity:
            raise CacheError(f"{self.dir} is not the store of this identity")
        self._check_auxiliary()

    def _aux_missing(self) -> list[str]:
        out = []
        for name, spec in self.auxiliary_files.items():
            f = self.aux_dir / name
            if not f.is_file() or f.stat().st_size != spec["bytes"]:
                out.append(name)
        return out

    def _check_auxiliary(self) -> None:
        missing = self._aux_missing()
        if missing:
            raise CacheError(
                f"{self.dir}: auxiliary file(s) {missing} missing or of the wrong size"
            )

    def auxiliary_path(self, name: str) -> Path:
        """The store's copy of the auxiliary file ``name``, its content
        checked against the identity's SHA-256 before it is first used
        (opening checks only its size; review of PR3a, 2026-12-12: a
        same-size change would have published other values under the same
        identity). CacheError if it differs."""
        if name not in self.auxiliary_files:
            raise KeyError(f"{name!r} is not an auxiliary file of {self.key}")
        path = self.aux_dir / name
        if name not in self._aux_verified:
            fault = self._aux_fault(name)
            if fault:
                raise CacheError(f"{self.dir}: {fault}")
            self._aux_verified.add(name)
        return path

    def _aux_fault(self, name: str) -> str | None:
        spec = self.auxiliary_files[name]
        path = self.aux_dir / name
        if not path.is_file():
            return f"auxiliary file {name} is missing"
        got = auxiliary_spec(path)
        if got != spec:
            return (
                f"auxiliary file {name} is {got}, not the {spec} its identity "
                "declares (changed since it was copied in)"
            )
        return None

    def verify_auxiliary(self) -> list[str]:
        """Every auxiliary file checked by content: the faults, or none."""
        return [f for f in (self._aux_fault(n) for n in sorted(self.auxiliary_files)) if f]

    def _copy_auxiliary(self, sources: Mapping[str, Path | str]) -> None:
        """Under the lock: every declared file not yet here, copied from its
        source and checked against the identity before it is renamed in."""
        missing = self._aux_missing()
        if not missing:
            return
        lacking = sorted(set(missing) - set(sources))
        if lacking:
            raise CacheError(
                f"{self.dir}: auxiliary file(s) {lacking} are missing and no source was given"
            )
        self.aux_dir.mkdir(parents=True, exist_ok=True)
        for name in missing:
            spec = self.auxiliary_files[name]
            tmp = self.aux_dir / f".{name}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                shutil.copyfile(sources[name], tmp)
                got = auxiliary_spec(tmp)
                if got != spec:
                    raise CacheError(
                        f"auxiliary file {name} from {sources[name]}: {got} is not the "
                        f"{spec} the identity declares"
                    )
                with open(tmp, "rb") as fh:
                    os.fsync(fh.fileno())
                os.replace(tmp, self.aux_dir / name)
            finally:
                if tmp.exists():
                    tmp.unlink()  # our own staging copy, never a store's file
        _fsync_dir(self.aux_dir)

    # -- provenance -------------------------------------------------------

    @property
    def provenance(self) -> dict[str, Any]:
        """The provenance record (empty if none was written)."""
        path = self.dir / PROVENANCE_FILE
        if not path.is_file():
            return {}
        try:
            out = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise CacheError(f"{path}: not readable ({exc})") from None
        if not isinstance(out, dict):
            raise CacheError(f"{path}: records a {type(out).__name__}, not a mapping")
        return out

    def record_provenance(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Write the provenance record if there is none; else add its label
        to ``labels_seen``. Returns the record as it now stands."""
        unknown = set(record) - set(PROVENANCE_FIELDS)
        if unknown:
            raise CacheError(f"provenance fields {sorted(unknown)} are not known")
        path = self.dir / PROVENANCE_FILE
        with file_lock(self.lock_path):
            have = self.provenance
            label = record.get("label")
            if not have:
                new = {k: record.get(k) for k in PROVENANCE_FIELDS}
                new["labels_seen"] = [label] if label is not None else []
            else:
                seen = list(have.get("labels_seen") or [])
                if label is None or label in seen:
                    return have
                new = {**have, "labels_seen": [*seen, label]}
            tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
            tmp.write_text(json.dumps(new, sort_keys=True, indent=1) + "\n")
            os.replace(tmp, path)
            return new

    @classmethod
    def open(cls, root: Path | str, key: str) -> Store:
        """The store ``key`` under ``root``, as its ``identity.json`` records
        it; :class:`CacheError` if there is none, or it names another key.
        Opening makes and writes nothing (a commit to it still can)."""
        path = Path(root) / key / "identity.json"
        if not path.is_file():
            raise CacheError(f"no annotation store {key} under {root}")
        try:
            identity = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise CacheError(f"{path}: not readable ({exc})") from None
        if not isinstance(identity, dict):
            # Valid JSON of the wrong kind (review of PR3.0, 2026-12-10:
            # ``null`` raised TypeError out of ``annotation list``).
            raise CacheError(
                f"{path}: records a {type(identity).__name__}, not an identity"
            )
        if identity_key(identity) != key:
            raise CacheError(f"{path} records an identity whose key is not {key}")
        return cls(root, identity, create=False)

    def _init(self, auxiliary: Mapping[str, Path | str]) -> None:
        self.batches_dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / "identity.json"
        if path.exists():
            have = json.loads(path.read_text())
            if have != self.identity:
                raise CacheError(
                    f"{path} records another identity than its key {self.key} names"
                )
            if self._aux_missing():
                with file_lock(self.lock_path):
                    self._copy_auxiliary(auxiliary)
            return
        with file_lock(self.lock_path):
            # The auxiliary files first: a store with an identity has them.
            self._copy_auxiliary(auxiliary)
            if not path.exists():
                tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
                tmp.write_text(
                    json.dumps(self.identity, sort_keys=True, indent=1) + "\n"
                )
                os.replace(tmp, path)

    # -- reading ----------------------------------------------------------

    def _shared(self):
        return file_lock(self.lock_path, shared=True)

    def batch_ids(self) -> list[str]:
        """Committed batches a reader sees: all, less those a compaction replaced."""
        with self._shared():
            return self._batch_ids()

    def _batch_ids(self) -> list[str]:
        if not self.batches_dir.is_dir():
            return []
        names = sorted(
            p.name
            for p in self.batches_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        replaced: set[str] = set()
        for name in names:
            rep = self.batches_dir / name / REPLACES_FILE
            if rep.exists():
                replaced.update(json.loads(rep.read_text()))
        return [n for n in names if n not in replaced]

    def _dataset(self, ids: list[str], filename: str, schema: pa.Schema) -> pa.Table:
        files = [self.batches_dir / b / filename for b in ids]
        files = [str(f) for f in files if f.exists()]
        if not files:
            return schema.empty_table()
        return ds.dataset(files, schema=schema, format="parquet").to_table()

    def status(self, *, chosen: bool = True) -> pa.Table:
        """Every (protein, feature set)'s state (``chosen``), or every row of
        every visible batch."""
        with self._shared():
            return self._status(chosen=chosen)

    def _status(self, *, chosen: bool = True) -> pa.Table:
        rows = self._dataset(self._batch_ids(), STATUS_FILE, ANNOTATION_STATUS_TABLE)
        return _choose(rows) if chosen else rows

    def results(self, shape: str, *, status: pa.Table | None = None) -> pa.Table:
        """The result rows of the chosen ``hit`` states, each from its own
        batch. With ``status`` read earlier, :class:`StaleStatus` if a batch
        it names is gone; :meth:`snapshot` reads both at once."""
        with self._shared():
            return self._results(shape, self._status() if status is None else status)

    def snapshot(self, shapes: Sequence[str] = tuple(RESULT_SCHEMAS)) -> Snapshot:
        """The chosen states and the result rows of ``shapes``, read under
        one shared lock."""
        with self._shared():
            status = self._status()
            return Snapshot(
                status, {shape: self._results(shape, status) for shape in shapes}
            )

    def _results(self, shape: str, status: pa.Table) -> pa.Table:
        schema = RESULT_SCHEMAS[shape]
        hits = status.filter(pc.equal(status.column("state"), "hit"))
        ids = sorted(set(hits.column("batch").to_pylist()))
        parts = []
        for b in ids:
            if not (self.batches_dir / b).is_dir():
                raise StaleStatus(
                    f"{self.dir}: batch {b} of the status given is gone (compacted "
                    "since it was read); read states and results in one snapshot()"
                )
            f = self.batches_dir / b / f"{shape}.parquet"
            if not f.exists():
                continue
            rows = pq.read_table(f, schema=schema)
            mine = hits.filter(pc.equal(hits.column("batch"), b)).select(_PAIR)
            mine = mine.append_column(
                "_keep", pa.array([True] * mine.num_rows, pa.bool_())
            )
            rows = rows.join(mine, _PAIR, join_type="inner").drop_columns(["_keep"])
            parts.append(rows.select(schema.names).cast(schema))
        return pa.concat_tables(parts) if parts else schema.empty_table()

    def terminal_keys(self, status: pa.Table | None = None) -> pa.Table:
        """(content_id, seq_digest, feature_set) of every terminal state."""
        status = self.status() if status is None else status
        return _terminal(status)

    # -- writing ----------------------------------------------------------

    def _clear_staging(self) -> None:
        # Called under the lock: nothing else is writing staging, so anything
        # there is an interrupted commit's.
        if self.staging_dir.exists():
            for p in self.staging_dir.iterdir():
                shutil.rmtree(p) if p.is_dir() else p.unlink()

    def commit(
        self, batch_id: str, result: BatchResult, *, now: datetime | None = None
    ) -> Commit:
        """Commit a checked result (``base.check_batch_result``) as batch
        ``batch_id``, less what is already terminal in the cache."""
        now = (now or datetime.now(UTC)).replace(microsecond=0)
        with file_lock(self.lock_path):
            self._clear_staging()
            if (self.batches_dir / batch_id).exists():
                raise CacheError(f"batch {batch_id} is already committed")
            status = result.status
            n = status.num_rows
            status = status.append_column(
                "batch", pa.array([batch_id] * n, pa.string())
            )
            status = status.append_column(
                "completed_at", pa.array([now] * n, pa.timestamp("s", tz="UTC"))
            )
            status = status.select(ANNOTATION_STATUS_TABLE.names).cast(
                ANNOTATION_STATUS_TABLE
            )
            done = _terminal(self._status())
            if done.num_rows and n:
                done = done.append_column(
                    "_done", pa.array([True] * done.num_rows, pa.bool_())
                )
                status = (
                    status.join(done, _PAIR, join_type="left outer")
                    .filter(pc.is_null(pc.field("_done")))
                    .drop_columns(["_done"])
                    .select(ANNOTATION_STATUS_TABLE.names)
                )
            dropped = n - status.num_rows
            stage = self.staging_dir / f"{batch_id}.{uuid.uuid4().hex[:8]}"
            stage.mkdir(parents=True)
            _write(status, stage / STATUS_FILE)
            kept = status.filter(pc.equal(status.column("state"), "hit")).select(_PAIR)
            kept = kept.append_column(
                "_keep", pa.array([True] * kept.num_rows, pa.bool_())
            )
            for shape, table in result.results.items():
                schema = RESULT_SCHEMAS[shape]
                rows = table.join(kept, _PAIR, join_type="inner").drop_columns(
                    ["_keep"]
                )
                rows = rows.select(schema.names).cast(schema)
                if rows.num_rows:
                    _write(rows, stage / f"{shape}.parquet")
            _fsync_dir(stage)
            _before_publish(stage)
            os.rename(stage, self.batches_dir / batch_id)
            _fsync_dir(self.batches_dir)
        return Commit(batch_id, status.num_rows, dropped)

    def compact(self, *, now: datetime | None = None) -> str | None:
        """Merge the visible batches into one; returns its id (None if there
        was at most one)."""
        with file_lock(self.lock_path):
            self._clear_staging()
            ids = self._batch_ids()
            if len(ids) <= 1:
                return None
            status = self._status()
            batch_id = new_batch_id(now)
            stage = self.staging_dir / f"{batch_id}.{uuid.uuid4().hex[:8]}"
            stage.mkdir(parents=True)
            for shape in RESULT_SCHEMAS:
                rows = self._results(shape, status)
                if rows.num_rows:
                    _write(rows, stage / f"{shape}.parquet")
            # The merged batch's status keeps each row's commit time; its
            # batch is now the merged one, which is where its results are.
            merged = status.set_column(
                status.schema.get_field_index("batch"),
                "batch",
                pa.array([batch_id] * status.num_rows, pa.string()),
            )
            _write(merged, stage / STATUS_FILE)
            (stage / REPLACES_FILE).write_text(json.dumps(ids) + "\n")
            _fsync_dir(stage)
            os.rename(stage, self.batches_dir / batch_id)
            _fsync_dir(self.batches_dir)
            for b in ids:
                shutil.rmtree(self.batches_dir / b)
        return batch_id


@dataclass(frozen=True)
class StoreSummary:
    """One store of a cache root, as :func:`list_stores` finds it."""

    key: str
    directory: Path
    #: Its ``identity.json`` (None if absent or unreadable: see ``problem``).
    identity: dict[str, Any] | None
    batches: int = 0
    #: Per feature set, the count of each state.
    states: dict[str, dict[str, int]] | None = None
    problem: str | None = None

    @property
    def name(self) -> str | None:
        return None if self.identity is None else self.identity.get("name")


def list_stores(root: Path | str | None = None) -> list[StoreSummary]:
    """Every store under ``root`` (``default_cache_root()``), by key, with
    its identity and the count of each state per feature set. A directory
    that is not a store this code wrote is listed with its ``problem``."""
    root = Path(root) if root is not None else default_cache_root()
    if not root.is_dir():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name.startswith((".", "_")):  # hidden, or a cache of its own (_layers)
            continue
        try:
            store = Store.open(root, d.name)
        except (CacheError, AnnotatorContractError) as exc:
            out.append(StoreSummary(d.name, d, None, problem=str(exc)))
            continue
        try:
            with store._shared():
                ids = store._batch_ids()
                status = store._status()
        except (OSError, pa.ArrowException) as exc:
            out.append(
                StoreSummary(d.name, d, store.identity, problem=f"not readable ({exc})")
            )
            continue
        states: dict[str, dict[str, int]] = {}
        if status.num_rows:
            counts = status.group_by(["feature_set", "state"]).aggregate(
                [("state", "count")]
            )
            for fs, state, n in zip(
                counts.column("feature_set").to_pylist(),
                counts.column("state").to_pylist(),
                counts.column("state_count").to_pylist(),
            ):
                states.setdefault(fs, {})[state] = int(n)
        out.append(
            StoreSummary(
                d.name,
                d,
                store.identity,
                batches=len(ids),
                states={k: dict(sorted(v.items())) for k, v in sorted(states.items())},
            )
        )
    return out


def _before_publish(stage: Path) -> None:
    """A seam for tests: called after a batch is written to staging and
    before it is renamed into the cache."""
