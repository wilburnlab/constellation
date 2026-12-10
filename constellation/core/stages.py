"""Has this unit of work already been done, with these inputs and settings?

A long workflow is a set of *stages*, each writing into a directory of
its own. ``--resume`` wants to skip the ones that finished. A bare
"finished" marker is not enough to decide that: rerun with different
reads or a different parameter and the old output is silently reused
while the new settings are recorded beside it. So a finished stage
records a **key**, a digest of everything its output depends on, and is
only considered done when the key it recorded is the key being asked
for.

The pattern, in the order that keeps it safe::

    key = stage_key(inputs=input_identity(paths), threads=..., upstream=previous_key)
    if not is_done(stage_dir, key):
        invalidate(stage_dir)       # the marker never outlives the outputs it describes
        ...do the work...
        mark_done(stage_dir, key)   # only on success

Chaining keys (passing the upstream stage's key as a part) makes a
change early in a workflow invalidate everything after it.

This is the design ``sequencing.assembly.pipeline`` arrived at after
shipping the marker-only version first (its docstrings record the bugs);
it is restated here so other modules can share it. That module keeps its
own copy for now.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

SUCCESS_MARKER = "_SUCCESS"


def stage_key(**parts: object) -> str:
    """Digest of everything a stage's output depends on.

    ``parts`` are named and order-independent. Values go through JSON
    (anything JSON cannot express is taken by ``str()``, so a ``Path``
    is its text), so use plain data: strings, numbers, lists, dicts.
    Pass an upstream stage's key as one of the parts to chain.
    """
    payload = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def input_identity(paths: Iterable[Path | str]) -> list[str]:
    """``path:size:mtime`` for each input, sorted: a cheap stand-in for
    hashing large files, enough to notice one that was swapped or
    regenerated. A missing input is ``path:missing``, so a stage keyed on
    it cannot match one that ran when the file existed."""
    out: list[str] = []
    for path in sorted(Path(p) for p in paths):
        try:
            st = path.stat()
        except OSError:
            out.append(f"{path}:missing")
        else:
            out.append(f"{path}:{st.st_size}:{st.st_mtime_ns}")
    return out


def file_sha256(path: Path | str) -> str:
    """The SHA-256 of a file's bytes, read in 1 MiB blocks: what identifies
    an input (a FASTA, a library) across machines, where ``input_identity``
    only notices a change on this one."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path | str, obj: Any, **dumps: Any) -> Path:
    """Write ``obj`` as JSON at ``path`` in one rename: a temporary file
    beside it, flushed to disk, then ``os.replace``. A reader sees the old
    record or the new one, never part of either, which is what a stamp or a
    completion record needs (one cut short by a kill had blocked every later
    ``--resume`` of the transcriptome atlas). ``dumps`` go to ``json.dump``
    (``default=str``, ``indent``, ``sort_keys``)."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, **dumps)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_json(path: Path | str) -> Any | None:
    """The JSON record at ``path``, or None when there is none or it cannot
    be read (cut short, or not JSON): a record that cannot be read is no
    record, and what it would have vouched for is made again."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def recorded_key(stage_dir: Path | str) -> str | None:
    """The key a finished stage recorded: ``None`` when the stage has no
    marker, ``""`` when it has one that carries no key."""
    try:
        return (Path(stage_dir) / SUCCESS_MARKER).read_text().strip()
    except OSError:
        return None


def is_done(stage_dir: Path | str, key: str | None = None) -> bool:
    """True iff the stage finished and, when ``key`` is given, finished
    with that key. A marker with a different key, or with none, is a
    miss: re-running is better than trusting output of unknown origin.
    ``key=None`` asks only whether a marker exists."""
    recorded = recorded_key(stage_dir)
    if recorded is None:
        return False
    return key is None or recorded == key


def invalidate(stage_dir: Path | str) -> None:
    """Remove a stage's marker. Call before rewriting its outputs, so an
    interrupted rerun cannot leave the old marker beside new, partial
    files."""
    (Path(stage_dir) / SUCCESS_MARKER).unlink(missing_ok=True)


def mark_done(stage_dir: Path | str, key: str | None = None) -> None:
    """Record that the stage finished (with ``key``). The last thing a
    stage does, and only on success."""
    directory = Path(stage_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / SUCCESS_MARKER).write_text("" if key is None else key)


class StageConflict(RuntimeError):
    """``stamped_build`` found a finished directory made with another key."""


def stamped_build(
    final_dir: Path | str,
    key: str,
    build: Callable[[Path], None],
) -> Path:
    """``final_dir`` built by ``build(tmp)`` exactly once for ``key``.

    The build runs into a fresh sibling ``.<name>.building-<random>/``;
    when it returns, the directory is stamped (``mark_done(tmp, key)``),
    fsynced and renamed to ``final_dir`` in one step, so ``final_dir``
    either does not exist or is whole. All of it happens under a lock
    beside it (``.<name>.lock``), so two builders of one directory take
    turns and the second finds the first's.

    A ``final_dir`` already done with ``key`` is returned untouched. One
    done with another key, or without a marker, raises
    :class:`StageConflict`: nothing here removes a directory it did not
    just make. A build that raises leaves its temporary directory behind,
    named for what it was, and the error propagates; it never becomes
    ``final_dir``.
    """
    from constellation.core.locks import file_lock

    final_dir = Path(final_dir)
    parent = final_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    with file_lock(parent / f".{final_dir.name}.lock"):
        if final_dir.exists():
            if is_done(final_dir, key):
                return final_dir
            have = recorded_key(final_dir)
            raise StageConflict(
                f"{final_dir} exists and was not made with key {key} "
                f"(it records {'no marker' if have is None else repr(have)})"
            )
        tmp = parent / f".{final_dir.name}.building-{os.urandom(4).hex()}"
        tmp.mkdir()
        build(tmp)
        mark_done(tmp, key)
        for path in (tmp / SUCCESS_MARKER, tmp):
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        os.rename(tmp, final_dir)
        fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return final_dir


__all__ = [
    "SUCCESS_MARKER",
    "StageConflict",
    "file_sha256",
    "input_identity",
    "invalidate",
    "is_done",
    "mark_done",
    "read_json",
    "recorded_key",
    "stage_key",
    "stamped_build",
    "write_json",
]
