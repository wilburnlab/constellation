"""Reference cache layout + handle resolution.

Per-user reference cache shared across analysis directories. Replaces
the "every project re-downloads the same FASTA + GFF3" pattern with a
versioned, sha256-checked, atomically-written cache under
``~/.constellation/references/<organism>/<release>/``.

Cache root resolution (first hit wins):

    1. ``$CONSTELLATION_REFERENCES_HOME``
    2. ``$XDG_DATA_HOME/constellation/references/`` (when ``$XDG_DATA_HOME`` is set)
    3. ``~/.constellation/references/``

Not ``~/.cache/`` — reference downloads are slow and remote-availability-
dependent; ``XDG_CACHE_HOME`` semantics ("OS may delete this") are wrong.
The viz-frontend cache at ``~/.cache/constellation/viz-frontend/`` is
genuinely re-fetchable from a GitHub release on demand; reference genomes
aren't.

Handle format::

    <organism_slug>@<source>-<release>   # fully pinned, reproducible
    <organism_slug>                       # resolved via defaults.toml or current/

``organism_slug`` is lowercase underscore-joined (``homo_sapiens``,
``saccharomyces_cerevisiae``). Sources are ``ensembl`` |
``ensembl_genomes`` | ``refseq`` | ``genbank`` | ``local_import``. The
release portion pins both assembly AND annotation — for NCBI this is a
composite ``<accession>-ar<annotation_release>`` because the assembly
accession alone does not pin the GFF (the RefSeq annotation pipeline
versions independently).
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None


# ──────────────────────────────────────────────────────────────────────
# Cache root resolution
# ──────────────────────────────────────────────────────────────────────


_CACHE_ENV_VAR = "CONSTELLATION_REFERENCES_HOME"
_XDG_ENV_VAR = "XDG_DATA_HOME"
_HOME_FALLBACK = ".constellation/references"

VALID_SOURCES: frozenset[str] = frozenset(
    {"ensembl", "ensembl_genomes", "refseq", "genbank", "local_import", "uniprot"}
)


def cache_root() -> Path:
    """Resolve the active reference-cache root."""
    env = os.environ.get(_CACHE_ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    xdg = os.environ.get(_XDG_ENV_VAR)
    if xdg:
        return (Path(xdg).expanduser() / "constellation" / "references").resolve()
    return (Path.home() / _HOME_FALLBACK).resolve()


# ──────────────────────────────────────────────────────────────────────
# Handle parsing
# ──────────────────────────────────────────────────────────────────────


_ORGANISM_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_RELEASE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class Handle:
    """A parsed reference handle.

    Fully-qualified handles carry both ``source`` and ``release``. Bare
    organism handles (``homo_sapiens`` alone) leave both as ``None`` —
    the resolver fills them in from ``defaults.toml`` or the ``current``
    symlink.
    """

    organism: str
    source: str | None = None
    release: str | None = None

    def is_qualified(self) -> bool:
        return self.source is not None and self.release is not None

    def release_slug(self) -> str:
        """The ``<source>-<release>`` directory name under ``<organism>/``."""
        if not self.is_qualified():
            raise ValueError(
                f"release_slug() called on unqualified handle {self!r}; "
                "resolve() the handle first"
            )
        return f"{self.source}-{self.release}"

    def __str__(self) -> str:
        if self.is_qualified():
            return f"{self.organism}@{self.release_slug()}"
        return self.organism


def parse_handle(s: str) -> Handle:
    """Parse a handle string into a ``Handle`` dataclass.

    Accepts ``<organism>``, ``<organism>@<source>-<release>``, and the
    release-only form ``<source>-<release>`` for the
    ``reference default <organism> <release-or-handle>`` CLI shape (the
    organism is supplied separately in that caller).
    """
    s = s.strip()
    if not s:
        raise ValueError("empty handle")
    if "@" not in s:
        if not _ORGANISM_RE.match(s):
            raise ValueError(
                f"invalid organism slug {s!r}; expected lowercase "
                "alphanumeric+underscore, leading letter"
            )
        return Handle(organism=s)
    organism, rest = s.split("@", 1)
    if not _ORGANISM_RE.match(organism):
        raise ValueError(f"invalid organism slug in handle {s!r}")
    source, release = _split_release_slug(rest, full_handle=s)
    return Handle(organism=organism, source=source, release=release)


def parse_release_slug(s: str, *, organism: str) -> Handle:
    """Parse ``<source>-<release>`` (no ``<organism>@``) into a Handle.

    Used by ``reference default <organism> <release-or-handle>`` where
    the organism slug is provided positionally and the user typed only
    the release portion (e.g. ``ensembl-111``).
    """
    if "@" in s:
        h = parse_handle(s)
        if h.organism != organism:
            raise ValueError(
                f"handle organism {h.organism!r} does not match positional "
                f"argument {organism!r}"
            )
        return h
    source, release = _split_release_slug(s, full_handle=f"{organism}@{s}")
    return Handle(organism=organism, source=source, release=release)


def _split_release_slug(rest: str, *, full_handle: str) -> tuple[str, str]:
    """Split ``<source>-<release>`` into its parts."""
    # First '-' splits source from release. Sources are atomic identifiers
    # (no '-' inside), but release identifiers can contain '-' (e.g.
    # NCBI's GCF_000001635.27-ar110), so we split on the first '-' only.
    if "-" not in rest:
        raise ValueError(
            f"invalid handle release portion {rest!r} in {full_handle!r}; "
            f"expected <source>-<release> (e.g. 'ensembl-111')"
        )
    source, release = rest.split("-", 1)
    source = source.strip()
    release = release.strip()
    if source not in VALID_SOURCES:
        raise ValueError(
            f"unknown source {source!r} in handle {full_handle!r}; "
            f"supported: {sorted(VALID_SOURCES)}"
        )
    if not _RELEASE_RE.match(release):
        raise ValueError(
            f"invalid release identifier {release!r} in {full_handle!r}"
        )
    return source, release


# ──────────────────────────────────────────────────────────────────────
# meta.toml + defaults.toml schemas
# ──────────────────────────────────────────────────────────────────────


META_FILENAME = "meta.toml"
DEFAULTS_FILENAME = "defaults.toml"
CURRENT_SYMLINK = "current"
CURRENT_TEXTFILE = "current.txt"  # WSL/Windows fallback when symlinks unavailable
META_SCHEMA_VERSION = 2  # v2 adds [contents] booleans + cdna/protein URL provenance
DEFAULTS_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class InstalledReference:
    """One installed (organism, release) entry in the cache."""

    handle: str
    organism: str
    release_slug: str  # authoritative — matches the on-disk directory name
    source: str
    release: str
    path: Path
    assembly_accession: str | None = None
    assembly_name: str | None = None
    annotation_release: str | None = None
    fetched_at: str | None = None
    size_bytes: int | None = None
    strain: str | None = None
    scientific_name: str | None = None
    taxid: int | None = None
    # Presence booleans (meta.toml v2 [contents]); None if unknown for legacy v1
    # caches that didn't record them — callers fall back to on-disk existence.
    has_genome: bool | None = None
    has_annotation: bool | None = None
    has_proteome: bool | None = None
    has_cdna: bool | None = None
    # Bytes under ``derived/`` (what is built from the install, §2.1), kept
    # apart from ``size_bytes``, which counts the install's own files.
    derived_bytes: int = 0

    def is_default(self, defaults: dict[str, str]) -> bool:
        target = defaults.get(self.organism)
        if not target:
            return False
        return target == self.release_slug or target == self.handle


def write_meta_toml(
    release_dir: Path,
    *,
    handle: Handle,
    assembly_accession: str | None,
    assembly_name: str | None,
    annotation_release: str | None,
    constellation_version: str,
    urls: dict[str, dict[str, Any]],
    sha256: dict[str, str],
    source_checksum_verified: bool,
    fetched_at: str | None = None,
    taxid: int | None = None,
    scientific_name: str | None = None,
    strain: str | None = None,
    has_genome: bool = True,
    has_annotation: bool = True,
    has_proteome: bool = False,
    has_cdna: bool = False,
) -> None:
    """Write a ``meta.toml`` at the cache-release-dir layer.

    The TOML lines below are intentionally hand-rendered: stdlib doesn't
    ship a TOML writer (only a reader in ``tomllib``), and the schema is
    static enough that a serialization library would be overkill. Stays
    valid against ``tomllib``'s parser.

    v2 adds a ``[contents]`` section recording which artifacts are
    installed under this release dir — ``has_genome`` / ``has_annotation``
    / ``has_proteome`` / ``has_cdna``. Proteome-only installs (UniProt)
    write ``has_genome=false`` + ``has_annotation=false`` + ``has_proteome=true``.
    """
    if not handle.is_qualified():
        raise ValueError(f"meta.toml requires a qualified handle; got {handle!r}")
    if fetched_at is None:
        fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    lines: list[str] = [
        f"schema_version = {META_SCHEMA_VERSION}",
        f'handle = "{handle}"',
        f'organism = "{handle.organism}"',
        f'source = "{handle.source}"',
        f'release = "{handle.release}"',
    ]
    if assembly_accession is not None:
        lines.append(f'assembly_accession = "{assembly_accession}"')
    if assembly_name is not None:
        lines.append(f'assembly_name = "{assembly_name}"')
    if annotation_release is not None:
        lines.append(f'annotation_release = "{annotation_release}"')
    if taxid is not None:
        lines.append(f"taxid = {int(taxid)}")
    if scientific_name is not None:
        lines.append(f'scientific_name = "{_toml_escape(scientific_name)}"')
    if strain is not None:
        lines.append(f'strain = "{_toml_escape(strain)}"')
    lines.append(f'constellation_version = "{constellation_version}"')
    lines.append(f'fetched_at = "{fetched_at}"')

    lines.append("")
    lines.append("[contents]")
    lines.append(f"has_genome = {'true' if has_genome else 'false'}")
    lines.append(f"has_annotation = {'true' if has_annotation else 'false'}")
    lines.append(f"has_proteome = {'true' if has_proteome else 'false'}")
    lines.append(f"has_cdna = {'true' if has_cdna else 'false'}")

    for url_kind, url_info in urls.items():
        lines.append("")
        lines.append(f"[urls.{url_kind}]")
        for key in ("url", "etag", "last_modified"):
            value = url_info.get(key)
            if value is None:
                continue
            lines.append(f'{key} = "{_toml_escape(str(value))}"')

    if sha256:
        lines.append("")
        lines.append("[sha256]")
        for key, value in sorted(sha256.items()):
            lines.append(f'{key} = "{value}"')

    lines.append("")
    lines.append("[verification]")
    lines.append(
        f"source_checksum_verified = {'true' if source_checksum_verified else 'false'}"
    )

    (release_dir / META_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _toml_escape(s: str) -> str:
    """Escape a string for inclusion in a TOML basic string literal."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def read_meta_toml(release_dir: Path) -> dict[str, Any] | None:
    """Read ``<release_dir>/meta.toml``; return ``None`` if missing.

    Accepts both v1 (no ``[contents]`` block) and v2 (with ``[contents]``).
    For v1 caches the returned dict is augmented with a synthesised
    ``contents`` mapping derived from on-disk file existence so callers
    can treat both versions uniformly.
    """
    path = release_dir / META_FILENAME
    if not path.exists():
        return None
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    schema_version = int(raw.get("schema_version", 1))
    if schema_version < 1 or schema_version > META_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported meta.toml schema_version={schema_version} at {path}; "
            f"this constellation supports v1..v{META_SCHEMA_VERSION}"
        )
    contents = raw.get("contents")
    if not isinstance(contents, dict):
        # v1 cache (or v2 with the section dropped) — synthesise from disk.
        contents = {
            "has_genome": (release_dir / "genome").is_dir(),
            "has_annotation": (release_dir / "annotation").is_dir(),
            "has_proteome": (release_dir / "protein.faa").is_file(),
            "has_cdna": (release_dir / "cdna.fna").is_file(),
        }
        raw["contents"] = contents
    return raw


@dataclass
class _DefaultsFile:
    """In-memory view of ``defaults.toml`` — used by the CLI verbs."""

    schema_version: int = DEFAULTS_SCHEMA_VERSION
    defaults: dict[str, str] = field(default_factory=dict)


def read_defaults(root: Path | None = None) -> dict[str, str]:
    """Read ``defaults.toml`` and return ``{organism: release_slug}``.

    Returns an empty dict if the file is absent. Unknown ``schema_version``
    raises ``ValueError``.
    """
    if root is None:
        root = cache_root()
    path = root / DEFAULTS_FILENAME
    if not path.exists():
        return {}
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    schema_version = int(raw.get("schema_version", 1))
    if schema_version != DEFAULTS_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported defaults.toml schema_version={schema_version} at {path}; "
            f"this constellation supports v{DEFAULTS_SCHEMA_VERSION}"
        )
    block = raw.get("defaults", {}) or {}
    out: dict[str, str] = {}
    for organism, release_slug in block.items():
        if not isinstance(organism, str) or not isinstance(release_slug, str):
            continue
        out[organism] = release_slug
    return out


def write_defaults(defaults: dict[str, str], *, root: Path | None = None) -> None:
    """Write ``defaults.toml`` (overwriting any existing file)."""
    if root is None:
        root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    lines = [f"schema_version = {DEFAULTS_SCHEMA_VERSION}", "", "[defaults]"]
    for organism in sorted(defaults):
        lines.append(f'{organism} = "{defaults[organism]}"')
    (root / DEFAULTS_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def set_default(organism: str, release_slug: str, *, root: Path | None = None) -> None:
    """Pin ``<organism> -> <release_slug>`` in ``defaults.toml``."""
    current = read_defaults(root)
    current[organism] = release_slug
    write_defaults(current, root=root)


def unset_default(organism: str, *, root: Path | None = None) -> bool:
    """Remove a default entry; return True iff one was actually removed."""
    current = read_defaults(root)
    if organism not in current:
        return False
    del current[organism]
    write_defaults(current, root=root)
    return True


# ──────────────────────────────────────────────────────────────────────
# Resolution
# ──────────────────────────────────────────────────────────────────────


class ReferenceNotInstalledError(KeyError):
    """Raised when a handle cannot be resolved to an on-disk cache entry.

    A ``KeyError`` (callers catch it as one), but printed as its message:
    ``KeyError.__str__`` is the repr of its argument, so a multi-line
    "did you mean" message came out quoted, with literal ``\\n``s.
    """

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


def release_has_genome(release_dir: Path) -> bool:
    """Whether an installed release holds a genome (``[contents]`` of its
    ``meta.toml``, or ``genome/`` on disk for an install from before it)."""
    meta = read_meta_toml(Path(release_dir))
    if meta is None:
        return (Path(release_dir) / "genome").is_dir()
    return bool(meta.get("contents", {}).get("has_genome"))


def resolve(handle: Handle | str, *, root: Path | None = None) -> Path:
    """Resolve a handle to the absolute path of its release directory.

    Precedence chain for bare ``<organism>`` handles:

        1. ``defaults.toml`` entry for that organism.
        2. ``<organism>/current`` symlink (or ``current.txt`` on WSL).
        3. Single installed release for that organism.
        4. Raise ``ReferenceNotInstalledError`` with a "did you mean" list.

    Fully-qualified handles (``<organism>@<source>-<release>``) always
    bypass defaults.toml — defaults never override an explicit pin.
    """
    if isinstance(handle, str):
        handle = parse_handle(handle)
    if root is None:
        root = cache_root()

    organism_dir = root / handle.organism
    if not organism_dir.is_dir():
        raise ReferenceNotInstalledError(
            f"no cached reference for organism {handle.organism!r} under {root}; "
            f"run: constellation reference fetch <spec> [--source SOURCE]"
        )

    if handle.is_qualified():
        target = organism_dir / handle.release_slug()
        if not target.is_dir():
            installed = _installed_release_slugs(organism_dir)
            raise ReferenceNotInstalledError(
                f"no cache entry {target}; installed for {handle.organism!r}: "
                f"{sorted(installed) or '<none>'}"
            )
        return target.resolve()

    # Bare organism — walk the precedence chain.
    defaults = read_defaults(root)
    pinned = defaults.get(handle.organism)
    if pinned:
        target = organism_dir / pinned
        if target.is_dir():
            return target.resolve()
        # Defaults references a release that was deleted out from under us.
        # Fall through to current/single-install rules, but mention it.
        # (The 'did you mean' error below carries enough info.)

    current_target = _read_current(organism_dir)
    if current_target is not None:
        return current_target.resolve()

    installed = _installed_release_slugs(organism_dir)
    if len(installed) == 1:
        only = next(iter(installed))
        return (organism_dir / only).resolve()

    msg = (
        f"ambiguous handle {handle.organism!r}: "
        f"{len(installed)} releases installed and no default/current set. "
        f"Installed: {sorted(installed)}. "
        f"Pin one with: constellation reference default {handle.organism} <release-slug>"
    )
    if not installed:
        msg = (
            f"no cache entry for {handle.organism!r}; run: "
            f"constellation reference fetch <spec> [--source SOURCE]"
        )
    raise ReferenceNotInstalledError(msg)


def _read_current(organism_dir: Path) -> Path | None:
    """Return the release dir pointed at by ``current`` symlink or
    ``current.txt`` fallback; ``None`` if neither resolves."""
    symlink = organism_dir / CURRENT_SYMLINK
    if symlink.is_symlink() or symlink.exists():
        target = symlink.resolve() if symlink.is_symlink() else symlink
        if target.is_dir():
            return target
    textfile = organism_dir / CURRENT_TEXTFILE
    if textfile.exists():
        slug = textfile.read_text(encoding="utf-8").strip()
        if slug:
            target = organism_dir / slug
            if target.is_dir():
                return target
    return None


def _installed_release_slugs(organism_dir: Path) -> set[str]:
    """Return the set of release-slug subdirs under ``<organism>/`` —
    excluding the ``current`` symlink, ``current.txt`` fallback, any
    ``.partial`` / ``.lock`` scratch artifacts, and hidden entries (an
    import's ``.import-*`` scratch; no release slug starts with a dot)."""
    out: set[str] = set()
    for entry in organism_dir.iterdir():
        name = entry.name
        if name in (CURRENT_SYMLINK, CURRENT_TEXTFILE):
            continue
        if name.endswith(".partial") or name.endswith(".lock") or name.startswith("."):
            continue
        if not entry.is_dir() or entry.is_symlink():
            continue
        out.add(name)
    return out


# ──────────────────────────────────────────────────────────────────────
# current/ symlink (with WSL fallback)
# ──────────────────────────────────────────────────────────────────────


def update_current_pointer(organism_dir: Path, release_slug: str) -> str:
    """Update the ``current`` pointer atomically; return its on-disk
    form (``"symlink"`` or ``"textfile"``).

    Tries ``os.symlink`` first; falls back to a ``current.txt`` file
    when the platform refuses (Windows native paths without dev mode,
    permission errors on some WSL mounts)."""
    organism_dir.mkdir(parents=True, exist_ok=True)
    symlink_path = organism_dir / CURRENT_SYMLINK
    tmp_path = organism_dir / f"{CURRENT_SYMLINK}.tmp"

    # Clean up any leftover tmp pointer from a prior crash.
    if tmp_path.exists() or tmp_path.is_symlink():
        tmp_path.unlink()

    try:
        os.symlink(release_slug, tmp_path)
        os.replace(tmp_path, symlink_path)
        # If we successfully wrote a symlink, remove the textfile
        # fallback so the two pointer forms never disagree.
        textfile_path = organism_dir / CURRENT_TEXTFILE
        if textfile_path.exists():
            textfile_path.unlink()
        return "symlink"
    except (OSError, NotImplementedError) as exc:
        # Treat any symlink-related OS error as a signal to fall back —
        # don't try to enumerate every (Windows | WSL | network-mount)
        # error code, just respond to the failure.
        if isinstance(exc, OSError) and exc.errno not in {
            errno.EPERM,
            errno.EACCES,
            errno.EOPNOTSUPP,
            errno.ENOSYS,
        }:
            raise
        textfile_path = organism_dir / CURRENT_TEXTFILE
        textfile_path.write_text(release_slug + "\n", encoding="utf-8")
        # Best-effort cleanup of a stale symlink the fallback now supersedes.
        if symlink_path.is_symlink() or symlink_path.exists():
            try:
                symlink_path.unlink()
            except OSError:
                pass
        return "textfile"


# ──────────────────────────────────────────────────────────────────────
# Fetch lock + .partial atomic rename
# ──────────────────────────────────────────────────────────────────────


#: Where the cache's coordination locks live: ``<root>/.locks/``, never
#: removed, so a lock outlives every release and organism directory it
#: guards, and a process waiting on one holds the inode the next holder
#: opens (genome-frame.md §2.1).
LOCKS_DIRNAME = ".locks"


def _locks_dir(root: Path) -> Path:
    return Path(root) / LOCKS_DIRNAME


def organism_lock_path(root: Path, organism: str) -> Path:
    """``<root>/.locks/<organism>.organism.lock``."""
    return _locks_dir(root) / f"{organism}.organism.lock"


def fetch_lock_path(root: Path, handle: Handle) -> Path:
    """``<root>/.locks/<organism>/<release>.fetch.lock``."""
    return _locks_dir(root) / handle.organism / f"{handle.release_slug()}.fetch.lock"


def release_lock_path(release_dir: Path) -> Path:
    """``<root>/.locks/<organism>/<release>.release.lock`` for the release at
    ``<root>/<organism>/<release>``: outside the release and its organism's
    directory, so removing either leaves the lock to whoever waits on it."""
    release_dir = Path(release_dir)
    return _locks_dir(release_dir.parent.parent) / release_dir.parent.name / f"{release_dir.name}.release.lock"


@contextmanager
def organism_lock(
    root: Path, organism: str, *, shared: bool = True, wait: bool = True
) -> Iterator[Path]:
    """The organism's lock: **shared** by everything that installs, replaces
    or removes one of its releases (every fetch-lock holder), **exclusive** by
    removing the organism whole, which lists its releases only once it holds
    it, so no release is installed outside what it removes."""
    from constellation.core.locks import file_lock

    path = organism_lock_path(root, organism)
    with file_lock(path, shared=shared, wait=wait):
        yield path


@contextmanager
def _fetch_lock_only(handle: Handle, *, root: Path, wait: bool) -> Iterator[Path]:
    from constellation.core.locks import file_lock

    path = fetch_lock_path(root, handle)
    with file_lock(path, wait=wait):
        yield path


@contextmanager
def acquire_fetch_lock(
    handle: Handle, *, root: Path | None = None, wait: bool = True
) -> Iterator[Path]:
    """Hold the release's fetch lock: one installer (fetch, import,
    replacement or removal) of a release at a time.

    Taken after the organism's lock (shared) and before the release's own
    lock; that order is the only one anything here takes them in. Both are
    :func:`core.locks.file_lock` locks in ``<root>/.locks/``: across processes
    where ``fcntl`` exists (Linux, WSL, macOS), between threads of one process
    otherwise (:data:`core.locks.CROSS_PROCESS`). ``wait=False`` raises
    :class:`core.locks.LockHeld` at once when either is held against us.
    """
    if not handle.is_qualified():
        raise ValueError(f"fetch lock requires a qualified handle; got {handle!r}")
    if root is None:
        root = cache_root()
    (Path(root) / handle.organism).mkdir(parents=True, exist_ok=True)
    with organism_lock(root, handle.organism, shared=True, wait=wait):
        with _fetch_lock_only(handle, root=Path(root), wait=wait) as path:
            yield path


@contextmanager
def release_lock(
    release_dir: Path, *, shared: bool = True, wait: bool = True
) -> Iterator[Path]:
    """Hold the release's lock (genome-frame.md §2.1).

    **Shared** by every operation that reads the release's files (a derived
    build, a mapping, a page's FASTA read), for the whole operation;
    **exclusive** for removing or replacing it, so a release is never removed
    or replaced under a reader. Taken once, at the operation's boundary: the
    functions under it have forms that assume it held (``derived``'s
    ``*_locked``). A shared holder may take it shared again (both lock
    implementations allow it), never exclusively. Taken after the fetch lock,
    never before it. ``wait=False`` raises :class:`core.locks.LockHeld` at once
    when it is held against us. A shared holder that finds the release gone
    once it holds the lock (removed while it waited) gets
    :class:`ReferenceNotInstalledError`.

    The guarantee across processes is ``fcntl``'s (Linux, WSL, macOS); without
    it the lock keeps threads of one process apart and nothing else
    (:data:`core.locks.CROSS_PROCESS`).

    A cache root that cannot hold the lock file (read-only) raises the
    ``OSError``; callers that only read may treat that as unlocked and say so."""
    from constellation.core.locks import file_lock

    path = release_lock_path(release_dir)
    with file_lock(path, shared=shared, wait=wait):
        if shared and not Path(release_dir).is_dir():
            raise ReferenceNotInstalledError(
                f"no cached release at {release_dir} (removed while waiting for its lock?)"
            )
        yield path


def partial_dir(release_dir: Path) -> Path:
    """The sibling scratch directory ``<release_dir>.partial`` used for
    atomic-write staging."""
    return release_dir.with_name(release_dir.name + ".partial")


def clean_partial(release_dir: Path) -> None:
    """Remove a leftover ``.partial`` scratch dir from a prior crashed fetch."""
    p = partial_dir(release_dir)
    if p.exists():
        shutil.rmtree(p)


def promote_partial(release_dir: Path) -> None:
    """Atomically rename ``<release>.partial/`` → ``<release>/``."""
    src = partial_dir(release_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"no .partial dir to promote: {src}")
    if release_dir.exists():
        # Caller is responsible for handling --force / idempotency; we
        # never silently overwrite an existing release directory.
        raise FileExistsError(
            f"release dir already exists: {release_dir}; "
            f"caller must handle conflict (e.g. --force)"
        )
    os.rename(src, release_dir)


# ──────────────────────────────────────────────────────────────────────
# Cache enumeration
# ──────────────────────────────────────────────────────────────────────


def list_installed(*, root: Path | None = None) -> list[InstalledReference]:
    """Walk the cache and return every installed (organism, release)."""
    if root is None:
        root = cache_root()
    if not root.is_dir():
        return []
    out: list[InstalledReference] = []
    for organism_dir in sorted(root.iterdir()):
        if not organism_dir.is_dir():
            continue
        organism = organism_dir.name
        if not _ORGANISM_RE.match(organism):
            continue
        for release_slug in sorted(_installed_release_slugs(organism_dir)):
            release_dir = organism_dir / release_slug
            meta = read_meta_toml(release_dir)
            if meta is not None and meta.get("source") and meta.get("release"):
                source = str(meta["source"])
                release = str(meta["release"])
            else:
                # Stub entry — directory exists but meta.toml missing or
                # incomplete. Best-effort split of the dir name.
                if "-" in release_slug:
                    source, release = release_slug.split("-", 1)
                else:
                    source, release = release_slug, ""
            taxid_raw = meta.get("taxid") if meta else None
            try:
                taxid_int = int(taxid_raw) if taxid_raw is not None else None
            except (TypeError, ValueError):
                taxid_int = None
            contents = meta.get("contents") if meta else None
            entry = InstalledReference(
                handle=f"{organism}@{release_slug}",
                organism=organism,
                release_slug=release_slug,
                source=source,
                release=release,
                path=release_dir.resolve(),
                assembly_accession=_str_or_none(meta, "assembly_accession"),
                assembly_name=_str_or_none(meta, "assembly_name"),
                annotation_release=_str_or_none(meta, "annotation_release"),
                fetched_at=_str_or_none(meta, "fetched_at"),
                size_bytes=_dir_size(release_dir, skip=(DERIVED_DIRNAME,)),
                derived_bytes=(
                    _dir_size(release_dir / DERIVED_DIRNAME)
                    if (release_dir / DERIVED_DIRNAME).is_dir()
                    else 0
                ),
                strain=_str_or_none(meta, "strain"),
                scientific_name=_str_or_none(meta, "scientific_name"),
                taxid=taxid_int,
                has_genome=_bool_or_none(contents, "has_genome"),
                has_annotation=_bool_or_none(contents, "has_annotation"),
                has_proteome=_bool_or_none(contents, "has_proteome"),
                has_cdna=_bool_or_none(contents, "has_cdna"),
            )
            out.append(entry)
    return out


def _bool_or_none(d: dict[str, Any] | None, key: str) -> bool | None:
    if not d:
        return None
    value = d.get(key)
    return bool(value) if value is not None else None


def _str_or_none(meta: dict[str, Any] | None, key: str) -> str | None:
    if not meta:
        return None
    value = meta.get(key)
    return str(value) if value is not None else None


#: The directory under a release that holds what is built from it.
DERIVED_DIRNAME = "derived"


def _dir_size(path: Path, *, skip: tuple[str, ...] = ()) -> int:
    """Sum of file sizes under ``path``, leaving out the top-level entries
    named in ``skip``; silent on transient errors."""
    total = 0
    for entry in path.rglob("*"):
        if skip and entry.relative_to(path).parts[0] in skip:
            continue
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


def format_size(n_bytes: int) -> str:
    """Render a byte count as ``"3.2 GB"`` / ``"812 MB"`` / ``"42 KB"``."""
    if n_bytes < 1024:
        return f"{n_bytes} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n_bytes /= 1024
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
    return f"{n_bytes:.1f} PB"


# ──────────────────────────────────────────────────────────────────────
# Removal
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RemovedRelease:
    """Result of a successful ``remove_release`` call.

    The four pointer fields read as a 2×2 grid:

        _changed=False, _retargeted_to=None  → pointer untouched
        _changed=True,  _retargeted_to="…"   → retargeted to the survivor
        _changed=True,  _retargeted_to=None  → cleared (last-release removal)
    """

    handle: str
    path: Path
    size_bytes: int
    organism_dir_removed: bool
    default_changed: bool
    default_retargeted_to: str | None
    current_changed: bool
    current_retargeted_to: str | None


def most_recent_release(
    organism: str,
    *,
    exclude: set[str] | None = None,
    root: Path | None = None,
) -> Handle | None:
    """Return the Handle of the most-recently-fetched installed release
    for ``organism``, or ``None`` when no releases are installed.

    "Most recent" is determined by the ``meta.toml`` ``fetched_at`` field
    (ISO 8601 string written at :func:`write_meta_toml`); when it's
    missing or unparseable (legacy installs, ``local_import`` entries
    without a timestamp) the release directory's ``st_mtime`` is used
    instead. Final tiebreak is lexical sort of the release slug for
    deterministic output.

    ``exclude`` is a set of release slugs to skip — useful for previewing
    the post-removal winner without mutating disk (consumed by the
    ``reference remove --dry-run`` CLI path).
    """
    if root is None:
        root = cache_root()
    organism_dir = root / organism
    if not organism_dir.is_dir():
        return None
    slugs = _installed_release_slugs(organism_dir)
    if exclude:
        slugs = slugs - exclude
    if not slugs:
        return None

    def _sort_key(slug: str) -> tuple[float, str]:
        release_dir = organism_dir / slug
        ts: float | None = None
        meta = read_meta_toml(release_dir)
        if meta:
            fetched_at = meta.get("fetched_at")
            if isinstance(fetched_at, str) and fetched_at:
                try:
                    ts = datetime.strptime(
                        fetched_at, "%Y-%m-%dT%H:%M:%SZ"
                    ).replace(tzinfo=timezone.utc).timestamp()
                except ValueError:
                    pass
        if ts is None:
            try:
                ts = release_dir.stat().st_mtime
            except OSError:
                ts = 0.0
        # Sort key: most-recent first (negative ts), then lexically smaller slug.
        return (-ts, slug)

    winner = min(slugs, key=_sort_key)
    return parse_release_slug(winner, organism=organism)


def _remove_current_pointer(organism_dir: Path) -> None:
    """Unlink both the ``current`` symlink and the ``current.txt`` fallback."""
    for name in (CURRENT_SYMLINK, CURRENT_TEXTFILE):
        path = organism_dir / name
        if path.is_symlink() or path.exists():
            try:
                path.unlink()
            except OSError:
                pass


def remove_release(
    handle: Handle, *, root: Path | None = None, wait: bool = True
) -> RemovedRelease:
    """Delete one cached (organism, release) entry; clean up pointers.

    See the module docstring + the auto-retarget rule documented at
    `RemovedRelease` for behaviour. Raises ``ValueError`` if the handle
    isn't fully qualified, and ``ReferenceNotInstalledError`` if the
    release directory doesn't exist.

    The organism's lock (shared), the release's fetch lock and then its
    release lock exclusive are taken, so the release is not removed under a
    fetch or under anything reading it (a derived build, a mapping); with
    ``wait=False`` a held lock raises :class:`core.locks.LockHeld` instead of
    waiting. What is deleted is the release directory, whole, ``derived/``
    included. The locks themselves are kept (``<root>/.locks/``).
    """
    if not handle.is_qualified():
        raise ValueError(
            f"remove_release requires a qualified handle; got {handle!r}"
        )
    if root is None:
        root = cache_root()
    organism_dir = root / handle.organism
    release_slug = handle.release_slug()
    release_dir = organism_dir / release_slug
    if not release_dir.is_dir():
        raise ReferenceNotInstalledError(
            f"no cached release at {release_dir}; nothing to remove"
        )

    with _held_for_removal(handle, root=root, release_dirs=[release_dir], wait=wait):
        if not release_dir.is_dir():
            raise ReferenceNotInstalledError(
                f"no cached release at {release_dir}; it was removed while we waited"
            )
        size_bytes = _dir_size(release_dir)
        defaults = read_defaults(root)
        default_targeted = defaults.get(handle.organism) == release_slug
        current_path = _read_current(organism_dir)
        current_targeted = (
            current_path is not None and current_path.name == release_slug
        )
        shutil.rmtree(release_dir)
        # Sibling scratch artefacts from a previous crashed fetch (or a still-
        # running one that we lost the race against). Best-effort cleanup.
        clean_partial(release_dir)
        _remove_legacy_locks(organism_dir, release_slug)
        remaining = _installed_release_slugs(organism_dir)
        result = _after_removal(
            handle, root=root, organism_dir=organism_dir, remaining=remaining,
            default_targeted=default_targeted, current_targeted=current_targeted,
        )
    return RemovedRelease(
        handle=str(handle),
        path=release_dir,
        size_bytes=size_bytes,
        **result,
    )


def _remove_legacy_locks(organism_dir: Path, release_slug: str) -> None:
    """Lock files earlier versions kept inside the organism's directory
    (``<release>.lock``, ``.<release>.release.lock``); nothing locks them now."""
    for name in (f"{release_slug}.lock", f".{release_slug}.release.lock"):
        path = organism_dir / name
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass


def _after_removal(
    handle: Handle,
    *,
    root: Path,
    organism_dir: Path,
    remaining: set[str],
    default_targeted: bool,
    current_targeted: bool,
) -> dict:
    """Move the organism's pointers off a removed release (under its locks)."""

    default_changed = False
    default_retargeted_to: str | None = None
    current_changed = False
    current_retargeted_to: str | None = None

    if not remaining:
        # Last release for this organism — clear pointers, rmdir the org dir.
        if default_targeted:
            unset_default(handle.organism, root=root)
            default_changed = True
        if current_targeted:
            _remove_current_pointer(organism_dir)
            current_changed = True
        # _installed_release_slugs ignores the current pointer files; clean
        # them up explicitly so the rmdir below succeeds even when current
        # was untouched (e.g. it pointed at a slug that vanished earlier).
        if organism_dir.is_dir():
            _remove_current_pointer(organism_dir)
            try:
                organism_dir.rmdir()
                organism_dir_removed = True
            except OSError:
                organism_dir_removed = False
        else:
            organism_dir_removed = True
    else:
        organism_dir_removed = False
        new_handle = (
            most_recent_release(handle.organism, root=root)
            if (default_targeted or current_targeted)
            else None
        )
        new_target = new_handle.release_slug() if new_handle is not None else None
        if default_targeted:
            if new_target is not None:
                set_default(handle.organism, new_target, root=root)
                default_changed = True
                default_retargeted_to = new_target
            else:
                unset_default(handle.organism, root=root)
                default_changed = True
        if current_targeted:
            if new_target is not None:
                update_current_pointer(organism_dir, new_target)
                current_changed = True
                current_retargeted_to = new_target
            else:
                _remove_current_pointer(organism_dir)
                current_changed = True

    return {
        "organism_dir_removed": organism_dir_removed,
        "default_changed": default_changed,
        "default_retargeted_to": default_retargeted_to,
        "current_changed": current_changed,
        "current_retargeted_to": current_retargeted_to,
    }


@contextmanager
def _held_for_removal(
    handle: "Handle | None",
    *,
    root: Path,
    release_dirs: list[Path],
    wait: bool,
    organism: str | None = None,
) -> Iterator[None]:
    """The locks a removal holds: the organism's (shared for one release,
    exclusive when ``organism`` is given, for removing it whole), then the
    fetch lock and the release lock exclusive of every release about to be
    removed, in name order (one order for every remover, so two cannot
    deadlock)."""
    from contextlib import ExitStack

    with ExitStack() as stack:
        org = organism if organism is not None else handle.organism  # type: ignore[union-attr]
        stack.enter_context(organism_lock(root, org, shared=organism is None, wait=wait))
        for release_dir in sorted(release_dirs):
            h = handle if handle is not None else parse_release_slug(release_dir.name, organism=org)
            stack.enter_context(_fetch_lock_only(h, root=Path(root), wait=wait))
            stack.enter_context(release_lock(release_dir, shared=False, wait=wait))
        yield


def remove_organism_all_releases(
    organism: str, *, root: Path | None = None
) -> list[RemovedRelease]:
    """Delete every cached release for ``organism`` in a single sweep.

    Faster + cleaner than iterating ``remove_release`` because (a) no
    intermediate auto-retarget churn writes pointers we're about to
    delete, and (b) one ``shutil.rmtree`` over the whole organism dir
    beats N individual rmtree calls. The returned per-release entries
    are snapshots — the final entry carries the ``organism_dir_removed``
    + ``{default,current}_changed`` cleanup flags, the earlier ones do
    not. Raises ``ReferenceNotInstalledError`` if the organism dir is
    missing or empty.

    The organism's lock is taken exclusive before its releases are listed,
    so no release can be installed (every installer holds it shared) between
    the listing and the removal; then each release's fetch and release locks.
    """
    if root is None:
        root = cache_root()
    organism_dir = root / organism
    if not organism_dir.is_dir():
        raise ReferenceNotInstalledError(
            f"no cached organism dir at {organism_dir}; nothing to remove"
        )
    from contextlib import ExitStack

    with ExitStack() as stack:
        stack.enter_context(organism_lock(root, organism, shared=False))
        if not organism_dir.is_dir():
            raise ReferenceNotInstalledError(
                f"no cached organism dir at {organism_dir}; it was removed while we waited"
            )
        slugs = sorted(_installed_release_slugs(organism_dir))
        if not slugs:
            raise ReferenceNotInstalledError(
                f"no cached releases for organism {organism!r} at {organism_dir}"
            )
        for slug in slugs:
            h = parse_release_slug(slug, organism=organism)
            stack.enter_context(_fetch_lock_only(h, root=Path(root), wait=True))
            stack.enter_context(release_lock(organism_dir / slug, shared=False))

        defaults = read_defaults(root)
        had_default = organism in defaults
        had_current = _read_current(organism_dir) is not None
        snapshots = [
            (slug, _dir_size(organism_dir / slug), organism_dir / slug)
            for slug in slugs
        ]
        shutil.rmtree(organism_dir)
        if had_default:
            unset_default(organism, root=root)

    last_idx = len(snapshots) - 1
    return [
        RemovedRelease(
            handle=f"{organism}@{slug}",
            path=release_dir,
            size_bytes=size_bytes,
            organism_dir_removed=(i == last_idx),
            default_changed=(i == last_idx and had_default),
            default_retargeted_to=None,
            current_changed=(i == last_idx and had_current),
            current_retargeted_to=None,
        )
        for i, (slug, size_bytes, release_dir) in enumerate(snapshots)
    ]


__all__ = [
    "Handle",
    "InstalledReference",
    "ReferenceNotInstalledError",
    "RemovedRelease",
    "VALID_SOURCES",
    "DERIVED_DIRNAME",
    "LOCKS_DIRNAME",
    "acquire_fetch_lock",
    "fetch_lock_path",
    "organism_lock",
    "organism_lock_path",
    "cache_root",
    "clean_partial",
    "format_size",
    "list_installed",
    "most_recent_release",
    "parse_handle",
    "parse_release_slug",
    "partial_dir",
    "promote_partial",
    "release_lock",
    "release_lock_path",
    "read_defaults",
    "read_meta_toml",
    "release_has_genome",
    "remove_organism_all_releases",
    "remove_release",
    "resolve",
    "set_default",
    "unset_default",
    "update_current_pointer",
    "write_defaults",
    "write_meta_toml",
]
