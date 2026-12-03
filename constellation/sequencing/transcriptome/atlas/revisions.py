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
"""

from __future__ import annotations

import errno
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

REVISIONS = "revisions"
CURRENT = "CURRENT"
CURRENT_TXT = "CURRENT.txt"
BUILDING_PREFIX = ".building-"
WORK = ".work"
LOCK = ".lock"


def new_revision(key: str, now: datetime | None = None) -> str:
    """A revision id: when it was made (so ids sort in time) and the head of
    the key of what it holds."""
    when = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{when}-{key[:8]}"


def revision_dir(atlas_dir: Path, rev: str) -> Path:
    return Path(atlas_dir) / REVISIONS / rev


def building_dir(atlas_dir: Path, rev: str) -> Path:
    return Path(atlas_dir) / f"{BUILDING_PREFIX}{rev}"


def current_revision(atlas_dir: Path) -> str | None:
    """The revision ``CURRENT`` names, or None (no atlas yet, or a pointer
    to a revision that is not there)."""
    atlas_dir = Path(atlas_dir)
    link = atlas_dir / CURRENT
    rev = None
    if link.is_symlink():
        rev = Path(os.readlink(link)).name
    else:
        text = atlas_dir / CURRENT_TXT
        if text.is_file():
            rev = text.read_text(encoding="utf-8").strip() or None
    if rev and revision_dir(atlas_dir, rev).is_dir():
        return rev
    return None


def resolve_current(atlas_dir: Path) -> Path | None:
    """The directory of the current revision, or None."""
    rev = current_revision(atlas_dir)
    return None if rev is None else revision_dir(atlas_dir, rev)


def list_revisions(atlas_dir: Path) -> list[str]:
    root = Path(atlas_dir) / REVISIONS
    if not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )


def unfinished_builds(atlas_dir: Path) -> list[Path]:
    atlas_dir = Path(atlas_dir)
    if not atlas_dir.is_dir():
        return []
    return sorted(p for p in atlas_dir.iterdir() if p.name.startswith(BUILDING_PREFIX))


def point_current(atlas_dir: Path, rev: str) -> str:
    """Repoint ``CURRENT`` at ``rev`` in one rename; returns ``"symlink"`` or
    ``"textfile"`` (where the filesystem refuses symlinks)."""
    atlas_dir = Path(atlas_dir)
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
        if link.is_symlink() or link.exists():
            try:
                link.unlink()
            except OSError:
                pass
        return "textfile"


def publish(atlas_dir: Path, building: Path, rev: str) -> Path:
    """Move a finished ``building`` directory into ``revisions/<rev>`` and
    point ``CURRENT`` at it. Returns the revision's directory."""
    target = revision_dir(atlas_dir, rev)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"revision {rev} already exists at {target}")
    os.replace(building, target)
    point_current(atlas_dir, rev)
    return target


def prune(atlas_dir: Path) -> list[str]:
    """Remove every revision but the current one; returns those removed."""
    keep = current_revision(atlas_dir)
    removed = []
    for rev in list_revisions(atlas_dir):
        if rev != keep:
            shutil.rmtree(revision_dir(atlas_dir, rev))
            removed.append(rev)
    return removed


def link_tree(src: Path, dst: Path) -> int:
    """Hard-link every file under ``src`` into ``dst`` (copying where a
    link fails, e.g. across filesystems); returns the files placed. A
    revision is never written after publication, so sharing its inodes
    with the next is safe."""
    src, dst = Path(src), Path(dst)
    n = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        out = dst / rel
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, out)
        except OSError:
            shutil.copy2(path, out)
        n += 1
    return n


__all__ = [
    "BUILDING_PREFIX",
    "CURRENT",
    "CURRENT_TXT",
    "LOCK",
    "REVISIONS",
    "WORK",
    "building_dir",
    "current_revision",
    "link_tree",
    "list_revisions",
    "new_revision",
    "point_current",
    "prune",
    "publish",
    "resolve_current",
    "revision_dir",
    "unfinished_builds",
]
