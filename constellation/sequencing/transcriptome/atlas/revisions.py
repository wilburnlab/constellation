"""An atlas's revisions and its ``CURRENT`` pointer (C4).

An atlas directory holds immutable revisions and a pointer to one::

    atlas/
      CURRENT -> revisions/<rev>      (or CURRENT.txt holding <rev>)
      revisions/<rev>/                 manifest.json, stages/, tables/, support/, ...
      .building-<rev>/                 a revision being built
      .work/                           a build's intermediate files

A revision is built in ``.building-<rev>/``, renamed into ``revisions/``,
and published by repointing ``CURRENT`` in one rename, so a reader sees the
old revision or the new one and never part of either. A reader resolves
``CURRENT`` once and holds the revision it found. Adding to an atlas makes a
new revision; files it shares with the last are hard-linked
(:func:`link_tree`), so a revision is never changed in place.

Nothing here removes what an atlas did not make (review of 2026-12-07,
D1 and D4): a build refuses a directory that holds anything an atlas does
not (:func:`check_atlas_dir`), and a ``CURRENT`` that is not a link
(:func:`check_pointers`, as a copy that did not keep links leaves it) before
anything is renamed; :func:`prune` keeps everything unless the current
revision is named soundly; and :func:`link_tree` never opens a file that
exists.
"""

from __future__ import annotations

import errno
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REVISIONS = "revisions"
CURRENT = "CURRENT"
CURRENT_TXT = "CURRENT.txt"
BUILDING_PREFIX = ".building-"
WORK = ".work"
LOCK = ".lock"

#: What a revision may be called: no separators, no leading dot (so
#: neither ``.`` nor ``..``, nor a build in progress).
REVISION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: Everything an atlas directory holds besides ``.building-*``.
ATLAS_ENTRIES = frozenset(
    {
        REVISIONS,
        CURRENT,
        CURRENT_TXT,
        WORK,
        LOCK,
        f"{CURRENT}.tmp",
        f"{CURRENT_TXT}.tmp",
    }
)

#: ``os.link`` failures a copy may stand in for: links across filesystems,
#: or a filesystem that refuses them. Anything else (``EEXIST`` above all)
#: is raised.
_COPY_INSTEAD = frozenset(
    {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP}
)


class RevisionError(RuntimeError):
    """An atlas directory, or its ``CURRENT``, is not in a state that can be
    changed safely. Nothing was changed; the message says what was found."""


def is_revision_name(name: str | None) -> bool:
    return bool(name) and REVISION_NAME.fullmatch(name) is not None


def new_revision(key: str, now: datetime | None = None) -> str:
    """A revision id: when it was made (so ids sort in time) and the head of
    the key of what it holds."""
    when = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{when}-{key[:8]}"


def revision_dir(atlas_dir: Path, rev: str) -> Path:
    if not is_revision_name(rev):
        raise ValueError(f"{rev!r} is not a revision name")
    return Path(atlas_dir) / REVISIONS / rev


def building_dir(atlas_dir: Path, rev: str) -> Path:
    if not is_revision_name(rev):
        raise ValueError(f"{rev!r} is not a revision name")
    return Path(atlas_dir) / f"{BUILDING_PREFIX}{rev}"


# ── the pointers ──────────────────────────────────────────────────────


def _link_name(atlas_dir: Path) -> str | None:
    """The revision the ``CURRENT`` link names (``revisions/<rev>``, relative
    or absolute), or None: no link, or a link to anything else."""
    link = Path(atlas_dir) / CURRENT
    if not link.is_symlink():
        return None
    target = Path(os.readlink(link))
    if target.parent.name != REVISIONS or not is_revision_name(target.name):
        return None
    return target.name


def _text_name(atlas_dir: Path) -> str | None:
    """The revision ``CURRENT.txt`` names, or None."""
    text = Path(atlas_dir) / CURRENT_TXT
    if text.is_symlink() or not text.is_file():
        return None
    name = text.read_text(encoding="utf-8").strip()
    return name if is_revision_name(name) else None


def current_revision(atlas_dir: Path) -> str | None:
    """The revision ``CURRENT`` names, or None (no atlas yet, or a pointer
    to a revision that is not there).

    The link is read first, then ``CURRENT.txt`` (which a filesystem
    without links is given), so a link left dangling does not hide a text
    pointer that names a revision that is there. What a reader may use;
    what a prune keeps is :func:`published_revision`, held strictly."""
    atlas_dir = Path(atlas_dir)
    for name in (_link_name(atlas_dir), _text_name(atlas_dir)):
        if name is not None and revision_dir(atlas_dir, name).is_dir():
            return name
    return None


def resolve_current(atlas_dir: Path) -> Path | None:
    """The directory of the current revision, or None."""
    rev = current_revision(atlas_dir)
    return None if rev is None else revision_dir(atlas_dir, rev)


def check_pointers(atlas_dir: Path) -> None:
    """Raise :class:`RevisionError` unless ``CURRENT`` is absent or a link to
    ``revisions/<rev>``, and ``CURRENT.txt`` absent or a file naming a
    revision: the pointers a build may replace. A ``CURRENT`` that is a
    directory or a plain file is what copying an atlas without its links
    leaves (``cp -r``, ``rsync`` without ``-l``, Windows Explorer); it is
    reported, never replaced."""
    atlas_dir = Path(atlas_dir)
    link = atlas_dir / CURRENT
    if link.is_symlink():
        if _link_name(atlas_dir) is None:
            raise RevisionError(
                f"{link} points at {os.readlink(link)!r}, not at {REVISIONS}/<revision>"
            )
    elif link.exists():
        what = "a directory" if link.is_dir() else "a file"
        raise RevisionError(
            f"{link} is {what}, not a link to a revision: an atlas copied without "
            f"keeping its links? Nothing was changed. Move it aside and point "
            f"{CURRENT} at the revision it held (ln -s {REVISIONS}/<revision> "
            f"{link}), then run again."
        )
    text = atlas_dir / CURRENT_TXT
    if text.is_symlink() or (text.exists() and not text.is_file()):
        raise RevisionError(f"{text} is not a file")
    if text.is_file() and _text_name(atlas_dir) is None:
        raise RevisionError(f"{text} does not hold a revision name")


def published_revision(atlas_dir: Path) -> str:
    """The current revision, named soundly: the pointers pass
    :func:`check_pointers`, at least one of them names a revision, every
    one that names a revision names one that is there, and where both
    exist they name the same. :class:`RevisionError` otherwise."""
    atlas_dir = Path(atlas_dir)
    check_pointers(atlas_dir)
    named = []
    for pointer, name in (
        (CURRENT, _link_name(atlas_dir)),
        (CURRENT_TXT, _text_name(atlas_dir)),
    ):
        if name is None:
            continue
        if not revision_dir(atlas_dir, name).is_dir():
            raise RevisionError(
                f"{atlas_dir / pointer} names revision {name}, which is not in "
                f"{atlas_dir / REVISIONS}"
            )
        named.append((pointer, name))
    if not named:
        raise RevisionError(f"{atlas_dir} has no {CURRENT}: no revision is published")
    if len({name for _p, name in named}) > 1:
        raise RevisionError(
            f"{atlas_dir}: " + " and ".join(f"{p} names {n}" for p, n in named)
        )
    return named[0][1]


def list_revisions(atlas_dir: Path) -> list[str]:
    root = Path(atlas_dir) / REVISIONS
    if not root.is_dir():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and not p.is_symlink() and is_revision_name(p.name)
    )


def unfinished_builds(atlas_dir: Path) -> list[Path]:
    """``.building-*`` directories left by builds that did not finish."""
    atlas_dir = Path(atlas_dir)
    if not atlas_dir.is_dir():
        return []
    return sorted(
        p
        for p in atlas_dir.iterdir()
        if p.name.startswith(BUILDING_PREFIX) and p.is_dir() and not p.is_symlink()
    )


def check_atlas_dir(atlas_dir: Path) -> None:
    """Raise :class:`RevisionError` unless ``atlas_dir`` is absent, empty, or
    holds only what an atlas holds. A build clears its own work and
    unfinished builds there, so it must own every name it might remove."""
    atlas_dir = Path(atlas_dir)
    if not atlas_dir.exists() and not atlas_dir.is_symlink():
        return
    if not atlas_dir.is_dir():
        raise RevisionError(f"{atlas_dir} is not a directory")
    foreign = sorted(
        p.name
        for p in atlas_dir.iterdir()
        if p.name not in ATLAS_ENTRIES and not p.name.startswith(BUILDING_PREFIX)
    )
    if foreign:
        shown = ", ".join(foreign[:5]) + (
            f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
        )
        raise RevisionError(
            f"{atlas_dir} holds {shown}, which an atlas does not: give a new or "
            f"empty directory, or an atlas's own"
        )


# ── publication ───────────────────────────────────────────────────────


def point_current(atlas_dir: Path, rev: str) -> str:
    """Repoint ``CURRENT`` at ``rev`` in one rename; returns ``"symlink"`` or
    ``"textfile"`` (where the filesystem refuses symlinks)."""
    atlas_dir = Path(atlas_dir)
    revision_dir(atlas_dir, rev)  # the name is a revision's
    check_pointers(atlas_dir)
    link = atlas_dir / CURRENT
    tmp = atlas_dir / f"{CURRENT}.tmp"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    try:
        os.symlink(f"{REVISIONS}/{rev}", tmp)
        os.replace(tmp, link)
        (atlas_dir / CURRENT_TXT).unlink(missing_ok=True)
        return "symlink"
    except (OSError, NotImplementedError) as exc:
        if isinstance(exc, OSError) and exc.errno not in {
            errno.EPERM,
            errno.EACCES,
            errno.EOPNOTSUPP,
            errno.ENOSYS,
        }:
            raise
        text_tmp = atlas_dir / f"{CURRENT_TXT}.tmp"
        text_tmp.write_text(rev + "\n", encoding="utf-8")
        os.replace(text_tmp, atlas_dir / CURRENT_TXT)
        if link.is_symlink():
            # Readers take the link first: one left behind would name the
            # revision this replaced.
            try:
                link.unlink()
            except OSError as unlink_exc:
                raise RevisionError(
                    f"{CURRENT_TXT} names {rev}, but the old {link} could not be "
                    f"removed ({unlink_exc}); readers would still follow it"
                ) from unlink_exc
        return "textfile"


def publish(atlas_dir: Path, building: Path, rev: str) -> Path:
    """Move a finished ``building`` directory into ``revisions/<rev>`` and
    point ``CURRENT`` at it. Returns the revision's directory. The pointers
    are checked first, so a ``CURRENT`` that cannot be repointed refuses
    before anything is moved."""
    check_pointers(atlas_dir)
    target = revision_dir(atlas_dir, rev)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"revision {rev} already exists at {target}")
    os.replace(building, target)
    point_current(atlas_dir, rev)
    return target


# ── pruning ───────────────────────────────────────────────────────────


@dataclass
class Pruned:
    """What :func:`prune` did."""

    kept: str
    removed: list[str] = field(default_factory=list)
    #: Revisions left in place because they are not the current one's
    #: kind (another run's atlas, or no readable manifest), with why.
    spared: dict[str, str] = field(default_factory=dict)


def _manifest_kind(directory: Path) -> str | None:
    import json

    try:
        return json.loads((directory / "manifest.json").read_text()).get("kind")
    except (OSError, ValueError, AttributeError):
        return None


def prune(
    atlas_dir: Path,
    *,
    removable: Callable[[Path, Path], str | None] | None = None,
    holding_lock: bool = False,
) -> Pruned:
    """Remove the revisions that the current one supersedes.

    The current revision must be named soundly (:func:`published_revision`;
    otherwise :class:`RevisionError` and nothing is removed). Another
    revision is removed only when its manifest is of the current one's kind
    and ``removable(current_dir, other_dir)`` returns None; a reason it
    returns instead spares it (the atlas's builder passes one that spares
    another run's revisions). Runs under the atlas's lock (``.lock``),
    taken here unless the caller holds it."""
    from constellation.core.locks import file_lock

    atlas_dir = Path(atlas_dir)
    if not holding_lock:
        with file_lock(atlas_dir / LOCK, wait=False):
            return prune(atlas_dir, removable=removable, holding_lock=True)
    keep = published_revision(atlas_dir)
    keep_dir = revision_dir(atlas_dir, keep)
    kind = _manifest_kind(keep_dir)
    out = Pruned(kept=keep)
    for rev in list_revisions(atlas_dir):
        if rev == keep:
            continue
        other = revision_dir(atlas_dir, rev)
        other_kind = _manifest_kind(other)
        if kind is None or other_kind != kind:
            out.spared[rev] = f"manifest kind {other_kind!r}, not {kind!r}"
            continue
        reason = removable(keep_dir, other) if removable is not None else None
        if reason is not None:
            out.spared[rev] = reason
            continue
        shutil.rmtree(other)
        out.removed.append(rev)
    return out


# ── linking ───────────────────────────────────────────────────────────


def _copy_new(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst``, which must not exist (``x``: never opens a
    file that does, so a link into a published revision is never written
    through)."""
    with open(src, "rb") as fin, open(dst, "xb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    shutil.copystat(src, dst)


def link_tree(src: Path, dst: Path) -> int:
    """Hard-link every file under ``src`` into ``dst``; returns the files
    placed. A file is copied instead only where a link cannot be made
    (across filesystems, or a filesystem that refuses links); a destination
    that exists is an error, never overwritten. A revision is never written
    after publication, so sharing its inodes with the next is safe. A
    missing ``src`` is an error: a stage reused from it would be empty."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir() or src.is_symlink():
        raise FileNotFoundError(f"{src}: no stage directory to link from")
    n = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        out = dst / rel
        if path.is_symlink():
            raise RevisionError(f"{path} is a link; a revision holds none")
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"{out} exists: a stage is never linked over a file")
        try:
            os.link(path, out)
        except OSError as exc:
            if exc.errno not in _COPY_INSTEAD:
                raise
            _copy_new(path, out)
        n += 1
    return n


__all__ = [
    "ATLAS_ENTRIES",
    "BUILDING_PREFIX",
    "CURRENT",
    "CURRENT_TXT",
    "LOCK",
    "REVISIONS",
    "REVISION_NAME",
    "WORK",
    "Pruned",
    "RevisionError",
    "building_dir",
    "check_atlas_dir",
    "check_pointers",
    "current_revision",
    "is_revision_name",
    "link_tree",
    "list_revisions",
    "new_revision",
    "point_current",
    "prune",
    "publish",
    "published_revision",
    "resolve_current",
    "revision_dir",
    "unfinished_builds",
]
