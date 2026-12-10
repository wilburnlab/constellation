"""The databases annotators search, cached per release.

::

    <root>/<db>/<release>/
        meta.toml        name, release, source, fetched_at, sha256, bytes,
                         sequences, licence, attribution
        _SUCCESS         the fetch's stage key (core.stages)
        data/<file>      the data as served (SwissProt: uniprot_sprot.fasta.gz)
        derived/<tool>-<version>-<params>/   an index built from it

``<root>`` is ``$CONSTELLATION_DATABASES_HOME``, else
``~/.constellation/databases``. A release is fetched into a temporary
directory, stamped and renamed in one step (``core.stages.stamped_build``),
so a directory under ``<db>/`` is either whole or absent; a derived index
is built the same way. Nothing here replaces or removes a release except
:func:`remove`, which a person asks for.

**Identity (review P6).** A database's part of an annotator's identity is
its name, release and the SHA-256 recorded when it was fetched, read from
``meta.toml``, never recomputed per run.

**SwissProt** (UniProtKB/Swiss-Prot, CC BY 4.0) is PR2's one database.
UniProt serves only the current release, so a release is fetched only
while it is current, and the release is read again after the download
(a release published meanwhile is refused, not mislabelled).

**A legacy install** (``constellation reference fetch uniprot:swissprot``,
``<references>/swissprot/uniprot-<release>/protein.faa``) is still read,
never written: its stored file's SHA-256 is computed once and kept beside
the databases (``legacy-sha256.json``, keyed by path, size and mtime).

The organism's proteome is not a database (review P9): it is a reference
install's ``protein.faa``, given to an annotator by path.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from constellation.core.locks import file_lock
from constellation.core.stages import file_sha256, is_done, stage_key, stamped_build

__all__ = [
    "DATABASES",
    "Database",
    "DatabaseError",
    "DatabaseSpec",
    "cached_sha256",
    "databases_root",
    "fetch",
    "installed",
    "open_database",
    "check_release",
    "removal_target",
    "remove",
]

META = "meta.toml"
LEGACY_SHA = "legacy-sha256.json"


class DatabaseError(RuntimeError):
    """A database is missing, not whole, or cannot be fetched as asked."""


def databases_root() -> Path:
    """``$CONSTELLATION_DATABASES_HOME``, else ``~/.constellation/databases``."""
    env = os.environ.get("CONSTELLATION_DATABASES_HOME")
    return (
        Path(env).expanduser() if env else Path.home() / ".constellation" / "databases"
    )


def _references_root() -> Path:
    # The reference cache's own rule (sequencing.reference.handle.cache_root),
    # restated: the engine reads a legacy install's files, never its code.
    env = os.environ.get("CONSTELLATION_REFERENCES_HOME")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg).expanduser() / "constellation" / "references"
    return Path.home() / ".constellation" / "references"


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    return json.dumps(str(v))  # a TOML basic string


def _write_meta(path: Path, meta: Mapping[str, Any]) -> None:
    lines = [f"{k} = {_toml_value(v)}" for k, v in meta.items()]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class Database:
    """One installed release of a database."""

    name: str
    release: str
    dir: Path
    data_path: Path
    sha256: str
    sequences: int | None = None
    legacy: bool = False
    meta: Mapping[str, Any] = field(default_factory=dict)

    def identity(self) -> dict[str, Any]:
        """The database's part of an annotator's identity."""
        return {"database": self.name, "release": self.release, "sha256": self.sha256}

    def derived_dir(self, tool: str, version: str, params: Mapping[str, Any]) -> Path:
        """Where an index of it built by ``tool`` ``version`` with ``params``
        lives (beside the databases for a legacy install, which is read only)."""
        digest = stage_key(**dict(params))[:12]
        base = (
            databases_root() / self.name / f"legacy-{self.release}"
            if self.legacy
            else self.dir
        )
        return base / "derived" / f"{tool}-{version}-{digest}"

    def build_derived(
        self,
        tool: str,
        version: str,
        params: Mapping[str, Any],
        build: Callable[[Path], None],
    ) -> Path:
        """The index ``build(tmp)`` makes, built once (``stamped_build``)."""
        key = stage_key(
            database=self.identity(), tool=tool, version=version, params=dict(params)
        )
        return stamped_build(self.derived_dir(tool, version, params), key, build)


@dataclass(frozen=True)
class DatabaseSpec:
    """How a database is fetched."""

    name: str
    description: str
    licence: str
    attribution: str
    data_file: str
    #: The release now served.
    current_release: Callable[[int], str]
    #: The URL of the data.
    url: Callable[[], str]


def _swissprot_release(timeout: int) -> str:
    from constellation.catalog.uniprot import probe_swissprot_release

    return probe_swissprot_release(timeout=timeout)


def _swissprot_url() -> str:
    from constellation.catalog.uniprot import swissprot_fasta_url

    return swissprot_fasta_url()


DATABASES: dict[str, DatabaseSpec] = {
    "swissprot": DatabaseSpec(
        name="swissprot",
        description="UniProtKB/Swiss-Prot, reviewed protein sequences",
        licence="CC BY 4.0",
        attribution="The UniProt Consortium, https://www.uniprot.org",
        data_file="uniprot_sprot.fasta.gz",
        current_release=_swissprot_release,
        url=_swissprot_url,
    ),
}


def _spec(name: str) -> DatabaseSpec:
    if name not in DATABASES:
        raise DatabaseError(
            f"unknown database {name!r} (known: {', '.join(sorted(DATABASES))})"
        )
    return DATABASES[name]


def _count_fasta(path: Path) -> int:
    """Records in a (gzipped) FASTA, reading it whole: a truncated or corrupt
    download fails here."""
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                n += 1
    return n


def fetch(
    name: str,
    *,
    release: str | None = None,
    root: Path | str | None = None,
    timeout: int = 600,
    say: Callable[[str], None] | None = None,
) -> Database:
    """Fetch ``name`` (its current release; ``release`` must be it) unless it
    is installed already, and return it."""
    from constellation.catalog._http import http_download

    say = say or (lambda _m: None)
    spec = _spec(name)
    root = Path(root) if root is not None else databases_root()
    current = spec.current_release(timeout)
    if release is not None and release != current:
        installed_dir = root / name / check_release(release)
        if is_done(installed_dir):
            return open_database(name, release, root=root)
        raise DatabaseError(
            f"{name} {release} is not the release served now ({current}); only the current one can be fetched"
        )
    url = spec.url()
    final = root / name / current
    key = stage_key(database=name, release=current, url=url)

    def build(tmp: Path) -> None:
        data = tmp / "data"
        data.mkdir()
        dest = data / spec.data_file
        say(f"downloading {url}")
        nbytes, sha = http_download(url, dest, timeout=timeout)
        say(f"{nbytes} bytes; checking")
        n = _count_fasta(dest)
        after = spec.current_release(timeout)
        if after != current:
            raise DatabaseError(
                f"{name}'s release changed from {current} to {after} during the download"
            )
        _write_meta(
            tmp / META,
            {
                "name": name,
                "release": current,
                "source_url": url,
                "fetched_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "data_file": f"data/{spec.data_file}",
                "sha256": sha,
                "bytes": nbytes,
                "sequences": n,
                "licence": spec.licence,
                "attribution": spec.attribution,
            },
        )

    if is_done(final, key):
        say(f"{name} {current} is installed: {final}")
    stamped_build(final, key, build)
    return open_database(name, current, root=root)


def _open_installed(directory: Path) -> Database:
    meta_path = directory / META
    if not is_done(directory) or not meta_path.exists():
        raise DatabaseError(f"{directory} is not a whole database install")
    meta = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    data = directory / meta["data_file"]
    if not data.exists():
        raise DatabaseError(
            f"{directory}: its data file {meta['data_file']} is missing"
        )
    return Database(
        name=meta["name"],
        release=meta["release"],
        dir=directory,
        data_path=data,
        sha256=meta["sha256"],
        sequences=meta.get("sequences"),
        meta=meta,
    )


def cached_sha256(path: Path | str, root: Path | str | None = None) -> str:
    """A file's SHA-256, computed once and kept beside the databases
    (``legacy-sha256.json``), keyed by path, size and mtime: for files the
    engine reads but did not fetch (a legacy install, a reference proteome)."""
    path = Path(path).resolve()
    root = Path(root) if root is not None else databases_root()
    root.mkdir(parents=True, exist_ok=True)
    st = path.stat()
    record_path = root / LEGACY_SHA
    with file_lock(root / ".legacy-sha256.lock"):
        records = json.loads(record_path.read_text()) if record_path.exists() else {}
        rec = records.get(str(path))
        if rec and rec["size"] == st.st_size and rec["mtime_ns"] == st.st_mtime_ns:
            return rec["sha256"]
        sha = file_sha256(path)
        records[str(path)] = {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "sha256": sha,
        }
        tmp = record_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, record_path)
        return sha


def _legacy(name: str, root: Path) -> list[Database]:
    if name != "swissprot":
        return []
    base = _references_root() / "swissprot"
    out = []
    for d in sorted(base.glob("uniprot-*")) if base.is_dir() else []:
        faa = d / "protein.faa"
        if faa.is_file():
            release = d.name.removeprefix("uniprot-")
            root.mkdir(parents=True, exist_ok=True)
            out.append(
                Database(
                    name="swissprot",
                    release=release,
                    dir=d,
                    data_path=faa,
                    sha256=cached_sha256(faa, root),
                    legacy=True,
                )
            )
    return out


def installed(
    name: str | None = None, *, root: Path | str | None = None, legacy: bool = True
) -> list[Database]:
    """Every whole install (of ``name``), oldest release first per database;
    legacy installs after those of the same release."""
    root = Path(root) if root is not None else databases_root()
    names = [name] if name is not None else sorted(DATABASES)
    out: list[Database] = []
    for n in names:
        _spec(n)
        here = root / n
        for d in sorted(here.iterdir()) if here.is_dir() else []:
            if d.is_dir() and not d.name.startswith((".", "legacy-")) and is_done(d):
                out.append(_open_installed(d))
        if legacy:
            have = {db.release for db in out if db.name == n}
            out += [db for db in _legacy(n, root) if db.release not in have]
    return out


def open_database(
    name: str, release: str | None = None, *, root: Path | str | None = None
) -> Database:
    """An installed release of ``name`` (the latest when ``release`` is None)."""
    found = [
        db
        for db in installed(name, root=root)
        if release is None or db.release == release
    ]
    if not found:
        what = f"{name} {release}" if release else name
        raise DatabaseError(
            f"{what} is not installed; run: constellation databases fetch {name}"
        )
    return sorted(found, key=lambda db: (db.release, not db.legacy))[-1]


#: A release as a database names it (``2026_04``): one plain path component.
_RELEASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_release(release: str) -> str:
    """``release`` if it can name a release directory: one plain path
    component, not hidden, not a legacy install's name; else DatabaseError."""
    if (
        not isinstance(release, str)
        or not _RELEASE.fullmatch(release)
        or ".." in release
        or release.startswith("legacy-")
    ):
        raise DatabaseError(f"{release!r} is not a release name")
    return release


def removal_target(name: str, release: str, *, root: Path | str | None = None) -> Path:
    """The directory :func:`remove` would remove: an install this cache
    made (a finished stamp, and a ``meta.toml`` naming ``name`` and
    ``release``), a real directory directly under ``<root>/<name>/``."""
    root = Path(root) if root is not None else databases_root()
    _spec(name)
    check_release(release)
    parent = root / name
    directory = parent / release
    if directory.is_symlink() or not directory.is_dir():
        raise DatabaseError(f"{directory} is not a database install here")
    # Under the cache's own <name>/ directory, not through a link standing
    # in for it (review of PR3.0, 2026-12-10: a link at <root>/<name> sent
    # removal of a stamped install outside the cache). The root itself may
    # be a link (a databases home on another drive).
    if directory.resolve() != root.resolve() / name / release:
        raise DatabaseError(f"{directory} is not inside {root / name}")
    if not is_done(directory) or not (directory / META).is_file():
        raise DatabaseError(f"{directory} is not a whole database install")
    try:
        meta = tomllib.loads((directory / META).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DatabaseError(f"{directory}: its {META} cannot be read ({exc})") from None
    if meta.get("name") != name or meta.get("release") != release:
        raise DatabaseError(
            f"{directory}: its {META} names {meta.get('name')!r} {meta.get('release')!r}, "
            f"not {name!r} {release!r}"
        )
    return directory


def remove(name: str, release: str, *, root: Path | str | None = None) -> Path:
    """Remove an installed release (and its derived indexes): only an
    install this cache made (:func:`removal_target`), checked again under
    the release's lock. Never a legacy install, which belongs to the
    reference cache."""
    root = Path(root) if root is not None else databases_root()
    directory = removal_target(name, release, root=root)
    with file_lock(root / name / f".{release}.lock"):
        directory = removal_target(name, release, root=root)
        shutil.rmtree(directory)
    return directory
