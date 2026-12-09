"""A directory of immutable revisions and its ``CURRENT`` pointer.

A revisioned directory (the root) holds revisions and a pointer to one::

    root/
      CURRENT -> revisions/<rev>      (or CURRENT.txt holding <rev>)
      revisions/<rev>/                 manifest.json, stages/, the stages' files
      .building-<rev>/                 a revision being built
      .work/                           a build's intermediate files
      .lock                            held by whoever changes the root

A revision is built in ``.building-<rev>/``, renamed into ``revisions/``,
and published by repointing ``CURRENT`` in one rename, so a reader sees the
old revision or the new one and never part of either. A reader resolves
``CURRENT`` once and holds the revision it found. Adding to a root makes a
new revision; files it shares with the last are hard-linked
(:func:`link_tree`), so a revision is never changed in place.

A revision is made of **stages**. Each has a record, ``stages/<name>.json``,
naming its key (what it was made from, ``core.stages.stage_key``), its
paths in the revision, and the stages it depends on, each under the key it
was made against (:func:`write_stage_record`). :func:`derive` makes a new
revision from the current one plus new stages: a stage it does not replace
is carried (linked) when every stage it depends on is in the new revision
under the key it names, and dropped by name otherwise (:func:`carry`). So
a stage one program wrote survives another program's rebuild of what it
does not depend on, and goes when what it does depend on changes.

Nothing here removes what a revisioned directory did not make: a build
refuses a root that holds anything a root does not (:func:`check_root`);
a build directory or a work directory is this module's only when it holds
its owner's mark (:data:`OWNER`, written by :func:`start_build` and
:func:`claim_work`), and nothing unmarked is removed or built into, whatever
it is called (:func:`unfinished_builds`, :func:`remove_work`,
:func:`unclaimed`);
and a ``CURRENT`` that is not a link (:func:`check_pointers`, as a copy
that did not keep links leaves it) before anything is renamed;
:func:`prune` keeps everything unless the current revision is named
soundly; and :func:`link_tree` never opens a file that exists.

Standard library and ``core.{stages, locks}`` only. The transcriptome atlas
(``sequencing.transcriptome.atlas``) is the first user.
"""

from __future__ import annotations

import errno
import os
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from constellation.core.stages import read_json, stage_key, write_json

REVISIONS = "revisions"
CURRENT = "CURRENT"
CURRENT_TXT = "CURRENT.txt"
BUILDING_PREFIX = ".building-"
WORK = ".work"
LOCK = ".lock"
#: A revision's stage records.
STAGES = "stages"
MANIFEST = "manifest.json"
#: The mark a build directory and a work directory hold while they are this
#: module's: the directory's own name, so a mark copied elsewhere names
#: another. Removed from a build when it is published.
OWNER = ".revisions-owner.json"

#: What a revision may be called: no separators, no leading dot (so
#: neither ``.`` nor ``..``, nor a build in progress).
REVISION_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
#: What a stage may be called: a file name in ``stages/``.
STAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

#: Everything a root holds besides ``.building-*``.
ENTRIES = frozenset(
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
    """A revisioned directory, or its ``CURRENT``, is not in a state that
    can be changed safely. Nothing was changed; the message says what was
    found."""


def is_revision_name(name: str | None) -> bool:
    return bool(name) and REVISION_NAME.fullmatch(name) is not None


def new_revision(key: str, now: datetime | None = None) -> str:
    """A revision id: when it was made (so ids sort in time) and the head of
    the key of what it holds."""
    when = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"{when}-{key[:8]}"


def revision_dir(root: Path, rev: str) -> Path:
    if not is_revision_name(rev):
        raise ValueError(f"{rev!r} is not a revision name")
    return Path(root) / REVISIONS / rev


def building_dir(root: Path, rev: str) -> Path:
    if not is_revision_name(rev):
        raise ValueError(f"{rev!r} is not a revision name")
    return Path(root) / f"{BUILDING_PREFIX}{rev}"


def fresh_revision(root: Path, key: str) -> str:
    """:func:`new_revision`, made unique among the root's revisions and
    builds (a build can start within the second another did)."""
    base = rev = new_revision(key)
    n = 1
    while building_dir(root, rev).exists() or revision_dir(root, rev).exists():
        n += 1
        rev = f"{base}-{n}"
    return rev


# ── the pointers ──────────────────────────────────────────────────────


def _link_name(root: Path) -> str | None:
    """The revision the ``CURRENT`` link names (``revisions/<rev>``, relative
    or absolute), or None: no link, or a link to anything else."""
    link = Path(root) / CURRENT
    if not link.is_symlink():
        return None
    target = Path(os.readlink(link))
    if target.parent.name != REVISIONS or not is_revision_name(target.name):
        return None
    return target.name


def _text_name(root: Path) -> str | None:
    """The revision ``CURRENT.txt`` names, or None."""
    text = Path(root) / CURRENT_TXT
    if text.is_symlink() or not text.is_file():
        return None
    name = text.read_text(encoding="utf-8").strip()
    return name if is_revision_name(name) else None


def current_revision(root: Path) -> str | None:
    """The revision ``CURRENT`` names, or None (no revision yet, or a
    pointer to a revision that is not there).

    The link is read first, then ``CURRENT.txt`` (which a filesystem
    without links is given), so a link left dangling does not hide a text
    pointer that names a revision that is there. What a reader may use;
    what a prune keeps is :func:`published_revision`, held strictly."""
    root = Path(root)
    for name in (_link_name(root), _text_name(root)):
        if name is not None and revision_dir(root, name).is_dir():
            return name
    return None


def resolve_current(root: Path) -> Path | None:
    """The directory of the current revision, or None."""
    rev = current_revision(root)
    return None if rev is None else revision_dir(root, rev)


def check_pointers(root: Path) -> None:
    """Raise :class:`RevisionError` unless ``CURRENT`` is absent or a link to
    ``revisions/<rev>``, and ``CURRENT.txt`` absent or a file naming a
    revision: the pointers a build may replace. A ``CURRENT`` that is a
    directory or a plain file is what copying a root without its links
    leaves (``cp -r``, ``rsync`` without ``-l``, Windows Explorer); it is
    reported, never replaced."""
    root = Path(root)
    link = root / CURRENT
    if link.is_symlink():
        if _link_name(root) is None:
            raise RevisionError(
                f"{link} points at {os.readlink(link)!r}, not at {REVISIONS}/<revision>"
            )
    elif link.exists():
        what = "a directory" if link.is_dir() else "a file"
        raise RevisionError(
            f"{link} is {what}, not a link to a revision: copied without "
            f"keeping its links? Nothing was changed. Move it aside and point "
            f"{CURRENT} at the revision it held (ln -s {REVISIONS}/<revision> "
            f"{link}), then run again."
        )
    text = root / CURRENT_TXT
    if text.is_symlink() or (text.exists() and not text.is_file()):
        raise RevisionError(f"{text} is not a file")
    if text.is_file() and _text_name(root) is None:
        raise RevisionError(f"{text} does not hold a revision name")


def published_revision(root: Path) -> str:
    """The current revision, named soundly: the pointers pass
    :func:`check_pointers`, at least one of them names a revision, every
    one that names a revision names one that is there, and where both
    exist they name the same. :class:`RevisionError` otherwise."""
    root = Path(root)
    check_pointers(root)
    named = []
    for pointer, name in (
        (CURRENT, _link_name(root)),
        (CURRENT_TXT, _text_name(root)),
    ):
        if name is None:
            continue
        if not revision_dir(root, name).is_dir():
            raise RevisionError(
                f"{root / pointer} names revision {name}, which is not in "
                f"{root / REVISIONS}"
            )
        named.append((pointer, name))
    if not named:
        raise RevisionError(f"{root} has no {CURRENT}: no revision is published")
    if len({name for _p, name in named}) > 1:
        raise RevisionError(
            f"{root}: " + " and ".join(f"{p} names {n}" for p, n in named)
        )
    return named[0][1]


def _owned(directory: Path) -> bool:
    """``directory`` is a real directory holding the owner's mark for its own
    name."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        return False
    mark = directory / OWNER
    if mark.is_symlink() or not mark.is_file():
        return False
    record = read_json(mark)
    return isinstance(record, dict) and record.get("name") == directory.name


def _mark(directory: Path) -> None:
    write_json(Path(directory) / OWNER, {"name": Path(directory).name})


def start_build(root: Path, rev: str) -> Path:
    """Make ``.building-<rev>/`` (which must not exist) and mark it this
    module's: the only kind of build :func:`unfinished_builds` returns."""
    building = building_dir(root, rev)
    building.mkdir(parents=True)
    _mark(building)
    return building


def claim_work(root: Path) -> Path:
    """The root's ``.work/``, made and marked if absent. One that exists
    without the mark was not made here and is refused (:class:`RevisionError`),
    never built into or removed."""
    work = Path(root) / WORK
    if work.is_symlink() or (work.exists() and not work.is_dir()):
        raise RevisionError(f"{work} is not a directory a build made")
    if work.is_dir():
        if not _owned(work):
            raise RevisionError(
                f"{work} was not made by a build here (it has no {OWNER}): look at "
                f"what it holds, and move it away if it is not needed"
            )
        return work
    work.mkdir(parents=True)
    _mark(work)
    return work


def remove_work(root: Path, *, only_if_empty: bool = False) -> bool:
    """Remove the root's ``.work/`` if it is marked this module's (with
    ``only_if_empty``: only when it holds nothing but the mark). Returns
    whether it held anything besides the mark; an unmarked one is left."""
    work = Path(root) / WORK
    if not _owned(work):
        return False
    held = any(p.name != OWNER for p in work.iterdir())
    if only_if_empty and held:
        return held
    shutil.rmtree(work)
    return held


def unclaimed(root: Path) -> list[str]:
    """Names in the root that look like a build's or its work but hold no
    owner's mark: left in place, for the user to look at."""
    root = Path(root)
    if not root.is_dir():
        return []
    out = [
        p.name
        for p in root.iterdir()
        if p.name.startswith(BUILDING_PREFIX) and not _owned(p)
    ]
    work = root / WORK
    if (work.exists() or work.is_symlink()) and not _owned(work):
        out.append(WORK)
    return sorted(out)


def list_revisions(root: Path) -> list[str]:
    base = Path(root) / REVISIONS
    if not base.is_dir():
        return []
    return sorted(
        p.name
        for p in base.iterdir()
        if p.is_dir() and not p.is_symlink() and is_revision_name(p.name)
    )


def unfinished_builds(root: Path) -> list[Path]:
    """Builds that did not finish: ``.building-<rev>`` directories with a
    revision's name that hold the owner's mark (:func:`start_build`). A
    directory merely named like one is not returned (:func:`unclaimed`)."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        p
        for p in root.iterdir()
        if p.name.startswith(BUILDING_PREFIX)
        and is_revision_name(p.name[len(BUILDING_PREFIX) :])
        and _owned(p)
    )


def check_root(root: Path, *, what: str = "a revisioned directory") -> None:
    """Raise :class:`RevisionError` unless ``root`` is absent, empty, or
    holds only what a revisioned directory holds. A build clears its own
    work and unfinished builds there, so it must own every name it might
    remove. ``what`` names the directory to the user (``"an atlas"``)."""
    root = Path(root)
    if not root.exists() and not root.is_symlink():
        return
    if not root.is_dir():
        raise RevisionError(f"{root} is not a directory")
    foreign = sorted(
        p.name
        for p in root.iterdir()
        if p.name not in ENTRIES and not p.name.startswith(BUILDING_PREFIX)
    )
    if foreign:
        shown = ", ".join(foreign[:5]) + (
            f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
        )
        raise RevisionError(
            f"{root} holds {shown}, which {what} does not: give a new or empty "
            f"directory, or one that is {what}"
        )


# ── publication ───────────────────────────────────────────────────────


def point_current(root: Path, rev: str) -> str:
    """Repoint ``CURRENT`` at ``rev`` in one rename; returns ``"symlink"`` or
    ``"textfile"`` (where the filesystem refuses symlinks)."""
    root = Path(root)
    revision_dir(root, rev)  # the name is a revision's
    check_pointers(root)
    link = root / CURRENT
    tmp = root / f"{CURRENT}.tmp"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    try:
        os.symlink(f"{REVISIONS}/{rev}", tmp)
        os.replace(tmp, link)
        (root / CURRENT_TXT).unlink(missing_ok=True)
        return "symlink"
    except (OSError, NotImplementedError) as exc:
        if isinstance(exc, OSError) and exc.errno not in {
            errno.EPERM,
            errno.EACCES,
            errno.EOPNOTSUPP,
            errno.ENOSYS,
        }:
            raise
        text_tmp = root / f"{CURRENT_TXT}.tmp"
        text_tmp.write_text(rev + "\n", encoding="utf-8")
        os.replace(text_tmp, root / CURRENT_TXT)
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


def publish(root: Path, building: Path, rev: str) -> Path:
    """Move a finished ``building`` directory into ``revisions/<rev>`` and
    point ``CURRENT`` at it. Returns the revision's directory. The pointers
    are checked first, so a ``CURRENT`` that cannot be repointed refuses
    before anything is moved."""
    check_pointers(root)
    target = revision_dir(root, rev)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"revision {rev} already exists at {target}")
    # A revision holds no mark; a kill after this leaves an unmarked build,
    # which is kept (the safe direction).
    (Path(building) / OWNER).unlink(missing_ok=True)
    os.replace(building, target)
    point_current(root, rev)
    return target


# ── stages ────────────────────────────────────────────────────────────


def is_stage_name(name: str | None) -> bool:
    return bool(name) and STAGE_NAME.fullmatch(name) is not None


def check_stage_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """``paths`` as a stage's paths, or :class:`RevisionError`: each relative,
    in POSIX form, inside the revision, not a revision's own record
    (``stages``, ``manifest.json``) and not hidden; none inside another."""
    if isinstance(paths, (str, bytes)):
        raise RevisionError(f"a stage's paths are a list, not {paths!r}")
    out = []
    for p in paths:
        if not isinstance(p, str) or not p:
            raise RevisionError(f"{p!r} is not a stage path")
        parts = PurePosixPath(p).parts
        if (
            PurePosixPath(p).is_absolute()
            or "\\" in p
            or any(part in ("", ".", "..") or part.startswith(".") for part in parts)
            or parts[0] in (STAGES, MANIFEST)
            or str(PurePosixPath(*parts)) != p
        ):
            raise RevisionError(f"{p!r} is not a path a stage may hold")
        out.append(p)
    if not out:
        raise RevisionError("a stage holds at least one path")
    for i, a in enumerate(out):
        for b in out[i + 1 :]:
            if paths_overlap([a], [b]):
                raise RevisionError(f"a stage's paths {a!r} and {b!r} overlap")
    return tuple(out)


def paths_overlap(a: Iterable[str], b: Iterable[str]) -> bool:
    """Whether a path of ``a`` is, holds or sits in a path of ``b``."""
    pa_ = [PurePosixPath(p).parts for p in a]
    pb_ = [PurePosixPath(p).parts for p in b]
    return any(x[: len(y)] == y or y[: len(x)] == x for x in pa_ for y in pb_)


def stage_record(directory: Path, name: str) -> dict | None:
    """A stage's record, or None: none, or one that cannot be read (a kill
    while it was written), which is no record."""
    if not is_stage_name(name):
        return None
    record = read_json(Path(directory) / STAGES / f"{name}.json")
    return record if isinstance(record, dict) else None


def stage_names(directory: Path) -> set[str]:
    """The stages a revision (or a build) has records for."""
    stages = Path(directory) / STAGES
    if not stages.is_dir():
        return set()
    return {p.stem for p in stages.glob("*.json") if is_stage_name(p.stem)}


def record_paths(
    record: Mapping, default: Iterable[str] | None = None
) -> tuple[str, ...] | None:
    """The paths a stage's record names, else ``default``; None when it
    names none (or none that a stage may hold) and there is no default."""
    paths = record.get("paths")
    if paths is None:
        return None if default is None else tuple(default)
    try:
        return check_stage_paths(paths)
    except RevisionError:
        return None


def whole_stage(
    directory: Path | None,
    name: str,
    key: str,
    *,
    default_paths: Iterable[str] | None = None,
) -> dict | None:
    """The record of stage ``name`` in ``directory`` when it is of ``key``
    and every path it names is there (a stage removed by hand is not whole).
    ``default_paths`` stand in for a record that names none (one written
    before records named their paths)."""
    if directory is None:
        return None
    record = stage_record(directory, name)
    if record is None or record.get("key") != key:
        return None
    paths = record_paths(record, default_paths)
    if paths is None:
        return None
    if not all((Path(directory) / p).exists() for p in paths):
        return None
    return record


def write_stage_record(
    directory: Path,
    name: str,
    *,
    key: str,
    paths: Iterable[str],
    depends: Mapping[str, str],
    **fields,
) -> dict:
    """Write ``stages/<name>.json`` atomically: the stage's key, its paths in
    the revision, the stages it depends on (each under the key it was made
    against; ``{}`` for none), and any other ``fields`` (inputs, result,
    timings). Written once the stage's files are whole, so a record is a
    stage's completion mark."""
    if not is_stage_name(name):
        raise RevisionError(f"{name!r} is not a stage name")
    record = {
        "stage": name,
        "key": key,
        "paths": list(check_stage_paths(paths)),
        "depends": {str(k): str(v) for k, v in dict(depends).items()},
        **fields,
    }
    (Path(directory) / STAGES).mkdir(parents=True, exist_ok=True)
    write_json(Path(directory) / STAGES / f"{name}.json", record, indent=1, default=str)
    return record


def _unmet(depends, keys: Mapping[str, str]) -> str | None:
    if not isinstance(depends, Mapping):
        return "its record names no dependencies to check"
    for dep, key in sorted(depends.items()):
        if dep not in keys:
            return f"it depends on {dep}, which the new revision does not hold"
        if keys[dep] != key:
            return f"it depends on {dep}, which changed"
    return None


def carry(
    records: Mapping[str, Mapping],
    held: Mapping[str, str],
    held_paths: Iterable[str] = (),
) -> tuple[dict[str, dict], dict[str, str]]:
    """Which stages of a revision (``records``, by name) a new revision that
    holds ``held`` (stage → key, with files at ``held_paths``) carries.

    A stage ``held`` replaces is not carried. Any other is carried when
    every stage it depends on is held or carried under the key it names,
    and its paths are its own (none overlaps a held stage's or an earlier
    carried one's, by name); a record that names no dependencies or no
    paths cannot be checked and is dropped. Dropping one stage can drop
    what depends on it, so this runs to a fixed point. Returns the carried
    records and, for each dropped stage, why.
    """
    dropped: dict[str, str] = {}
    taken = list(held_paths)
    candidates: dict[str, dict] = {}
    for name in sorted(records):
        if name in held:
            continue
        record = dict(records[name])
        paths = record_paths(record)
        if paths is None:
            dropped[name] = "its record names no paths a stage may hold"
        elif paths_overlap(paths, taken):
            dropped[name] = "its paths overlap another stage's"
        else:
            candidates[name] = record
            taken += paths
    changed = True
    while changed:
        changed = False
        keys = {**{n: r.get("key") for n, r in candidates.items()}, **held}
        for name, record in list(candidates.items()):
            why = _unmet(record.get("depends"), keys)
            if why is not None:
                dropped[name] = why
                del candidates[name]
                changed = True
    return candidates, dropped


# ── deriving a revision ───────────────────────────────────────────────


@dataclass(frozen=True)
class NewStage:
    """A stage :func:`derive` adds: its files, under ``source`` at
    ``paths`` (linked, never moved: ``source`` is the caller's to remove),
    its key, and the stages it depends on, each under the key it was made
    against."""

    key: str
    source: Path
    paths: tuple[str, ...]
    depends: Mapping[str, str] = field(default_factory=dict)
    #: Kept in the stage's record.
    inputs: Mapping = field(default_factory=dict)
    result: Mapping = field(default_factory=dict)


@dataclass
class Derived:
    """What :func:`derive` made."""

    revision: str
    directory: Path
    #: The revision it was made from.
    base: str
    added: list[str] = field(default_factory=list)
    carried: list[str] = field(default_factory=list)
    #: Stages of the base it did not carry, with why.
    dropped: dict[str, str] = field(default_factory=dict)
    #: Every stage the new revision holds, with its key.
    keys: dict[str, str] = field(default_factory=dict)


def derive(
    root: Path,
    stages: Mapping[str, NewStage],
    *,
    manifest: Callable[[Path, Path, Derived], None],
    holding_lock: bool = False,
) -> Derived:
    """Make a new revision from the current one plus ``stages``, and publish
    it.

    Under the root's lock (taken here, without waiting, unless the caller
    holds it): the current revision must be named soundly
    (:func:`published_revision`) and every one of its stage records must
    name its paths and dependencies (a revision made before records did is
    refused: build it again first). A stage of ``stages`` replaces the
    current revision's stage of that name; every other stage is carried
    (hard-linked) or dropped by :func:`carry`'s rule. A new stage whose
    dependencies the new revision would not hold is refused before anything
    is made. ``manifest(base_dir, building_dir, derived)`` writes the new
    revision's ``manifest.json``. A failure removes the build this call
    made, and nothing else.
    """
    from constellation.core.locks import file_lock

    root = Path(root)
    if not holding_lock:
        with file_lock(root / LOCK, wait=False):
            return derive(root, stages, manifest=manifest, holding_lock=True)
    base = published_revision(root)
    base_dir = revision_dir(root, base)
    records: dict[str, dict] = {}
    for name in sorted(stage_names(base_dir)):
        record = stage_record(base_dir, name)
        if record is None or "depends" not in record or "paths" not in record:
            raise RevisionError(
                f"revision {base}'s stage {name} was recorded without its paths "
                f"and dependencies: build the revision again before adding to it"
            )
        if whole_stage(base_dir, name, record.get("key")) is None:
            raise RevisionError(f"revision {base}'s stage {name} is not whole")
        records[name] = record
    new_paths: list[str] = []
    for name, st in stages.items():
        if not is_stage_name(name):
            raise RevisionError(f"{name!r} is not a stage name")
        paths = check_stage_paths(st.paths)
        if paths_overlap(paths, new_paths):
            raise RevisionError(f"stage {name}'s paths overlap another new stage's")
        new_paths += paths
        for p in paths:
            if not (Path(st.source) / p).exists():
                raise RevisionError(f"stage {name}: {Path(st.source) / p} is missing")
    held = {name: st.key for name, st in stages.items()}
    carried, dropped = carry(records, held, new_paths)
    keys = {**{n: r["key"] for n, r in carried.items()}, **held}
    for name, st in stages.items():
        why = _unmet(dict(st.depends), keys)
        if why is not None:
            raise RevisionError(f"stage {name} cannot be added: {why}")

    rev = fresh_revision(root, stage_key(**dict(sorted(keys.items()))))
    building = start_build(root, rev)
    derived = Derived(
        revision=rev,
        directory=revision_dir(root, rev),
        base=base,
        added=sorted(stages),
        carried=sorted(carried),
        dropped=dropped,
        keys=dict(sorted(keys.items())),
    )
    try:
        for name, record in sorted(carried.items()):
            for p in record["paths"]:
                link_path(base_dir / p, building / p)
            write_stage_record(
                building,
                name,
                **{
                    **{k: v for k, v in record.items() if k != "stage"},
                    "reused_from": base,
                },
            )
        for name, st in sorted(stages.items()):
            # Copied, not linked: the caller keeps a writable path to what
            # it staged, and a published revision must not change with it.
            for p in check_stage_paths(st.paths):
                copy_path(Path(st.source) / p, building / p)
            write_stage_record(
                building,
                name,
                key=st.key,
                paths=st.paths,
                depends=dict(st.depends),
                inputs=dict(st.inputs),
                result=dict(st.result),
                reused_from=None,
            )
        for name in [*carried, *stages]:
            record = stage_record(building, name) or {}
            missing = [
                p for p in record.get("paths") or () if not (building / p).exists()
            ]
            if missing:
                raise RevisionError(f"stage {name}: {', '.join(missing)} not made")
        manifest(base_dir, building, derived)
        if not (building / MANIFEST).is_file():
            raise RevisionError("the manifest writer wrote no manifest.json")
        publish(root, building, rev)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return derived


# ── pruning ───────────────────────────────────────────────────────────


@dataclass
class Pruned:
    """What :func:`prune` did."""

    kept: str
    removed: list[str] = field(default_factory=list)
    #: Revisions left in place because they are not the current one's
    #: kind (another program's, or no readable manifest), or because
    #: ``removable`` spared them, with why.
    spared: dict[str, str] = field(default_factory=dict)


def _manifest_kind(directory: Path) -> str | None:
    record = read_json(Path(directory) / MANIFEST)
    return record.get("kind") if isinstance(record, dict) else None


def prune(
    root: Path,
    *,
    removable: Callable[[Path, Path], str | None] | None = None,
    holding_lock: bool = False,
) -> Pruned:
    """Remove the revisions that the current one supersedes.

    The current revision must be named soundly (:func:`published_revision`;
    otherwise :class:`RevisionError` and nothing is removed). Another
    revision is removed only when its manifest is of the current one's kind
    and ``removable(current_dir, other_dir)`` returns None; a reason it
    returns instead spares it (the transcriptome atlas passes one that
    spares another run's revisions). Runs under the root's lock (``.lock``),
    taken here unless the caller holds it."""
    from constellation.core.locks import file_lock

    root = Path(root)
    if not holding_lock:
        with file_lock(root / LOCK, wait=False):
            return prune(root, removable=removable, holding_lock=True)
    keep = published_revision(root)
    keep_dir = revision_dir(root, keep)
    kind = _manifest_kind(keep_dir)
    out = Pruned(kept=keep)
    for rev in list_revisions(root):
        if rev == keep:
            continue
        other = revision_dir(root, rev)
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


def _link_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"{dst} exists: a stage is never linked over a file")
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno not in _COPY_INSTEAD:
            raise
        _copy_new(src, dst)


def link_path(src: Path, dst: Path) -> None:
    """A stage's path, a directory or a file, linked into a build."""
    if src.is_symlink():
        raise RevisionError(f"{src} is a link; a revision holds none")
    if src.is_dir():
        link_tree(src, dst)
    elif src.is_file():
        _link_file(src, dst)
    else:
        raise FileNotFoundError(f"{src}: no stage file or directory to link from")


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
    # Made even for an empty tree: a stage that is an empty directory is
    # still its path.
    if dst.exists() and not dst.is_dir():
        raise FileExistsError(f"{dst} exists: a stage is never linked over a file")
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        out = dst / rel
        if path.is_symlink():
            raise RevisionError(f"{path} is a link; a revision holds none")
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        _link_file(path, out)
        n += 1
    return n


def copy_path(src: Path, dst: Path) -> int:
    """A stage's path, a directory or a file, copied into a build with inodes
    of its own (never over a file that exists); returns the files copied.
    For files a caller staged and can still write: a link would let them
    change a published revision."""
    src, dst = Path(src), Path(dst)
    if src.is_symlink():
        raise RevisionError(f"{src} is a link; a revision holds none")
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(f"{dst} exists: a stage is never copied over a file")
        _copy_new(src, dst)
        return 1
    if not src.is_dir():
        raise FileNotFoundError(f"{src}: no stage file or directory to copy from")
    if dst.exists() and not dst.is_dir():
        raise FileExistsError(f"{dst} exists: a stage is never copied over a file")
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for path in sorted(src.rglob("*")):
        out = dst / path.relative_to(src)
        if path.is_symlink():
            raise RevisionError(f"{path} is a link; a revision holds none")
        if path.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"{out} exists: a stage is never copied over a file")
        _copy_new(path, out)
        n += 1
    return n


__all__ = [
    "BUILDING_PREFIX",
    "CURRENT",
    "CURRENT_TXT",
    "ENTRIES",
    "LOCK",
    "MANIFEST",
    "OWNER",
    "REVISIONS",
    "REVISION_NAME",
    "STAGES",
    "STAGE_NAME",
    "WORK",
    "Derived",
    "NewStage",
    "Pruned",
    "RevisionError",
    "building_dir",
    "carry",
    "check_pointers",
    "check_root",
    "check_stage_paths",
    "claim_work",
    "copy_path",
    "current_revision",
    "derive",
    "fresh_revision",
    "is_revision_name",
    "is_stage_name",
    "link_path",
    "link_tree",
    "list_revisions",
    "new_revision",
    "paths_overlap",
    "point_current",
    "prune",
    "publish",
    "published_revision",
    "record_paths",
    "remove_work",
    "resolve_current",
    "revision_dir",
    "stage_names",
    "stage_record",
    "start_build",
    "unclaimed",
    "unfinished_builds",
    "whole_stage",
    "write_stage_record",
]
