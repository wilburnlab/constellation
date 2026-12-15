"""The databases annotators search, cached per release.

::

    <root>/<db>/<release>/
        meta.toml        name, release, source, fetched_at, sha256, bytes,
                         sequences, licence, attribution; a database of
                         several files records data_files and a [files]
                         table (name -> sha256, bytes) instead
        _SUCCESS         the fetch's stage key (core.stages)
        data/<file>...   the data as served (SwissProt: uniprot_sprot.fasta.gz)
        derived/<tool>-<version>-<params>/   an index built from it

``<root>`` is ``$CONSTELLATION_DATABASES_HOME``, else
``~/.constellation/databases``. A release is fetched into a temporary
directory, stamped and renamed in one step (``core.stages.stamped_build``),
so a directory under ``<db>/`` is either whole or absent; a derived index
is built the same way. Nothing here replaces or removes a release except
:func:`remove`, which a person asks for.

**Identity (review P6).** A database's part of an annotator's identity is
its name, release and the SHA-256 recorded when it was fetched, read from
``meta.toml``, never recomputed per run. A database of several files
(Pfam: its models, their data and its clans) is identified by every file's
SHA-256, sorted by name (PR3a); a database of one file keeps
``{"database", "release", "sha256"}`` byte for byte, so the keys built on
it do not move. Opening an install checks each recorded file is present
at its recorded size; :func:`verify` re-hashes them.

**SwissProt** (UniProtKB/Swiss-Prot, CC BY 4.0) is PR2's first database;
**Pfam** (Pfam-A, CC0) is PR3a's, a release of several files, any release
fetchable from its own directory (``annotation.pfam``).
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
from contextlib import closing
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
    "verify",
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
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    return json.dumps(str(v))  # a TOML basic string


def _write_meta(path: Path, meta: Mapping[str, Any]) -> None:
    """``meta`` as TOML: scalars and lists as keys, a mapping of mappings
    (``files``) as one table per entry, after them."""
    tables = {k: v for k, v in meta.items() if isinstance(v, Mapping)}
    lines = [f"{k} = {_toml_value(v)}" for k, v in meta.items() if k not in tables]
    for k, entries in tables.items():
        for name, entry in entries.items():
            lines.append(f"\n[{k}.{json.dumps(str(name))}]")
            lines += [f"{kk} = {_toml_value(vv)}" for kk, vv in entry.items()]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class DataFile:
    """One file of an installed release, as recorded when it was fetched."""

    name: str
    path: Path
    sha256: str
    bytes: int | None = None


def _files_digest(files: Mapping[str, DataFile]) -> str:
    """One SHA-256 for a release of several files, for display: of each
    file's name and SHA-256, sorted by name."""
    import hashlib

    text = "\n".join(f"{n}\t{files[n].sha256}" for n in sorted(files))
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Database:
    """One installed release of a database.

    ``data_path`` is its data file, or for a database of several files its
    first (the spec's primary); ``files`` holds every file by name and is
    empty for a database of one file and for a legacy install. ``sha256``
    is the data file's, or for several files a digest of theirs
    (:func:`_files_digest`), shown but never the identity."""

    name: str
    release: str
    dir: Path
    data_path: Path
    sha256: str
    sequences: int | None = None
    legacy: bool = False
    meta: Mapping[str, Any] = field(default_factory=dict)
    files: Mapping[str, DataFile] = field(default_factory=dict)

    def identity(self) -> dict[str, Any]:
        """The database's part of an annotator's identity."""
        if self.files:
            return {
                "database": self.name,
                "release": self.release,
                "files": [
                    {"name": n, "sha256": self.files[n].sha256}
                    for n in sorted(self.files)
                ],
            }
        return {"database": self.name, "release": self.release, "sha256": self.sha256}

    def file_path(self, name: str) -> Path:
        """The path of the data file ``name``."""
        if self.files:
            if name not in self.files:
                raise DatabaseError(
                    f"{self.name} {self.release} has no file {name!r} "
                    f"(it has {', '.join(sorted(self.files))})"
                )
            return self.files[name].path
        if name != self.data_path.name:
            raise DatabaseError(f"{self.name} {self.release} has no file {name!r}")
        return self.data_path

    @property
    def total_bytes(self) -> int | None:
        if self.files:
            sizes = [f.bytes for f in self.files.values()]
            return None if None in sizes else sum(sizes)
        return self.meta.get("bytes")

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


@dataclass(frozen=True, kw_only=True)
class DatabaseSpec:
    """How a database is fetched.

    A database of one file names ``data_file`` and ``url`` (the current
    release's data). A database of several names ``data_files`` (the
    primary first) and ``file_url(release, name)``; ``validate(data_dir,
    release)`` checks a fetch (checksums the release publishes, counts)
    and returns what it adds to ``meta.toml``, raising DatabaseError on a
    fault. ``pinned`` says a release other than the current one can be
    fetched (its files have URLs of their own).

    ``unpack(data_dir, name, say)``, for a database served as archives,
    turns the downloaded archive ``name`` into the files it holds (removing
    the archive, inside the build) and returns each file's ``sha256`` and
    ``bytes`` by name; the installed files are those, and the archives'
    checksums are recorded beside them (``[archives]``). ``space_bytes`` is
    the space a fetch needs at its peak; a fetch refuses to start without
    it plus 10 %."""

    name: str
    description: str
    licence: str
    attribution: str
    #: The release now served.
    current_release: Callable[[int], str]
    data_file: str | None = None
    #: The URL of the data (one file).
    url: Callable[[], str] | None = None
    data_files: tuple[str, ...] = ()
    file_url: Callable[[str, str], str] | None = None
    validate: Callable[[Path, str], Mapping[str, Any]] | None = None
    pinned: bool = False
    unpack: Callable[..., Mapping[str, Mapping[str, Any]]] | None = None
    space_bytes: int | None = None
    #: The tools ``constellation databases index`` builds an index of it
    #: with, the default first; none for a database used as installed.
    indexers: tuple[str, ...] = ()
    #: Release -> archive -> SHA-256 Constellation pins, for a release that
    #: publishes no checksums of its own: a download that differs is refused
    #: before it is unpacked. ``archive_pins_note`` says where they came from.
    archive_sha256: Mapping[str, Mapping[str, str]] | None = None
    archive_pins_note: str = ""

    def __post_init__(self) -> None:
        single = self.data_file is not None and self.url is not None
        several = bool(self.data_files) and self.file_url is not None
        if single == several:
            raise ValueError(
                f"database {self.name!r}: give data_file and url, or data_files and file_url"
            )
        if several and len(set(self.data_files)) != len(self.data_files):
            raise ValueError(f"database {self.name!r}: a data file is named twice")
        if self.unpack is not None and not several:
            raise ValueError(f"database {self.name!r}: only archives of several files unpack")


def _sha_copy(src, dst: Path, bufsize: int = 1 << 22) -> tuple[str, int]:
    """Copy the stream ``src`` into ``dst``; its SHA-256 and size."""
    import hashlib

    h = hashlib.sha256()
    n = 0
    with open(dst, "wb") as out:
        while chunk := src.read(bufsize):
            h.update(chunk)
            out.write(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def unpack_archive(
    data: Path, name: str, say: Callable[[str], None] | None = None
) -> dict[str, dict[str, Any]]:
    """``name`` (a ``.tar.gz`` or ``.gz`` in ``data``) unpacked beside it,
    then removed; each file's SHA-256 and size by name, computed as it is
    written. A tar member that is not a plain file with a plain name (no
    directory, no ``..``, no link) is refused, and so is one that would
    replace a file already there."""
    import tarfile

    say = say or (lambda _m: None)
    data = Path(data)
    src = data / name
    out: dict[str, dict[str, Any]] = {}

    def target(member: str) -> Path:
        base = member[2:] if member.startswith("./") else member
        if not base or "/" in base or base in (".", "..") or base == name:
            raise DatabaseError(f"{name}: member {member!r} is not a plain file name")
        dst = data / base
        if dst.exists() or base in out:
            raise DatabaseError(f"{name}: member {member!r} would replace {dst}")
        return dst

    say(f"unpacking {name}")
    if name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(src, "r:gz") as tar:
            for m in tar:
                if m.isdir() and m.name in (".", "./"):
                    continue
                if not m.isfile():
                    raise DatabaseError(f"{name}: member {m.name!r} is not a plain file")
                dst = target(m.name)
                fh = tar.extractfile(m)
                sha, n = _sha_copy(fh, dst)
                out[dst.name] = {"sha256": sha, "bytes": n}
    elif name.endswith(".gz"):
        dst = target(name[: -len(".gz")])
        with gzip.open(src, "rb") as fh:
            sha, n = _sha_copy(fh, dst)
        out[dst.name] = {"sha256": sha, "bytes": n}
    else:
        raise DatabaseError(f"{name}: not an archive this unpacks (.tar.gz or .gz)")
    if not out:
        raise DatabaseError(f"{name}: the archive holds no file")
    src.unlink()  # the download, inside this build's own directory
    return out


def _check_space(root: Path, need: int | None) -> None:
    """Refuse a fetch that needs more than the free space (plus 10 %)."""
    import shutil

    if need is None:
        return
    probe = root
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    want = int(need * 1.1)
    if free < want:
        raise DatabaseError(
            f"not enough space under {root}: the fetch needs {want / 1e9:.1f} GB "
            f"(its peak plus 10 %) and {free / 1e9:.1f} GB is free"
        )


def _swissprot_release(timeout: int) -> str:
    from constellation.catalog.uniprot import probe_swissprot_release

    return probe_swissprot_release(timeout=timeout)


def _swissprot_url() -> str:
    from constellation.catalog.uniprot import swissprot_fasta_url

    return swissprot_fasta_url()


def _pfam_release(timeout: int) -> str:
    from constellation.annotation.pfam import current_release

    return current_release(timeout)


def _pfam_url(release: str, name: str) -> str:
    from constellation.annotation.pfam import file_url

    return file_url(release, name)


def _pfam_validate(data: Path, release: str) -> Mapping[str, Any]:
    from constellation.annotation.pfam import validate_release

    return validate_release(data, release)


def _eggnog_release(timeout: int) -> str:
    """The release eggNOG-mapper 2.1.15 is built for (``__DB_VERSION__``);
    it serves no other."""
    from constellation.thirdparty.eggnog_mapper import EXPECTED_DB_VERSION

    return EXPECTED_DB_VERSION


#: eggNOG publishes no checksums beside its data. These are the archives'
#: SHA-256s at the first fetch (2026-12-12), whose sizes equalled the
#: server's HEAD sizes the day before and whose unpacked eggnog.db names its
#: own release (5.0.2); trust on first use, so any later fetch is checked.
_EGGNOG_ARCHIVES = {
    "5.0.2": {
        "eggnog.db.gz": "20fd3e57d96ab19f2094131e859cb0f2e634e10f594c01ef34335076317a8e0a",
        "eggnog_proteins.dmnd.gz": "c74fe142c6d0f1c749a086f754f1658874c0a52d0927626b9d263098c136b320",
        "eggnog.taxa.tar.gz": "ead5f9f1cb42a51a990c3980fcb272a2f6c07b41c75654739e799d96a190a7f3",
    }
}

#: The files eggNOG-mapper reads from its data directory.
_EGGNOG_FILES = ("eggnog.db", "eggnog_proteins.dmnd", "eggnog.taxa.db", "eggnog.taxa.db.traverse.pkl")

#: DIAMOND's database magic number (its first 8 bytes, little-endian).
_DIAMOND_MAGIC = 0x24AF8A415EE186D


def _eggnog_validate(data: Path, release: str) -> dict[str, Any]:
    """The unpacked data before it is installed: the files emapper reads, an
    eggnog.db naming ``release`` in its own version table (what emapper
    reports), a taxa database, and a DIAMOND database."""
    import sqlite3

    missing = [f for f in _EGGNOG_FILES if not (data / f).is_file()]
    if missing:
        raise DatabaseError(f"eggnog {release}: the archives held no {', '.join(missing)}")

    def ro(path: Path):
        return sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)

    try:
        with closing(ro(data / "eggnog.db")) as c:
            row = c.execute("select * from version limit 1").fetchone()
        with closing(ro(data / "eggnog.taxa.db")) as c:
            tables = {r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    except sqlite3.Error as exc:
        raise DatabaseError(f"eggnog {release}: not readable as SQLite ({exc})") from None
    version = str(row[0]) if row else None
    if version != release:
        raise DatabaseError(f"eggnog {release}: eggnog.db names release {version!r}")
    if "species" not in tables:
        raise DatabaseError(f"eggnog {release}: eggnog.taxa.db holds no species table")
    with open(data / "eggnog_proteins.dmnd", "rb") as fh:
        magic = int.from_bytes(fh.read(8), "little")
    if magic != _DIAMOND_MAGIC:
        raise DatabaseError(f"eggnog {release}: eggnog_proteins.dmnd is not a DIAMOND database")
    return {"eggnog_db_version": version}


def _eggnog_url(release: str, name: str) -> str:
    return f"http://eggnog5.embl.de/download/emapperdb-{release}/{name}"


DATABASES: dict[str, DatabaseSpec] = {
    "swissprot": DatabaseSpec(
        name="swissprot",
        description="UniProtKB/Swiss-Prot, reviewed protein sequences",
        licence="CC BY 4.0",
        attribution="The UniProt Consortium, https://www.uniprot.org",
        data_file="uniprot_sprot.fasta.gz",
        current_release=_swissprot_release,
        url=_swissprot_url,
        indexers=("mmseqs2",),
    ),
    "pfam": DatabaseSpec(
        name="pfam",
        description="Pfam-A protein families: profile HMMs, their data and clans",
        licence="CC0",
        attribution="Pfam, EMBL-EBI, https://www.ebi.ac.uk/interpro/",
        current_release=_pfam_release,
        data_files=(
            "Pfam-A.hmm.gz",
            "Pfam-A.hmm.dat.gz",
            "Pfam-A.clans.tsv.gz",
            "relnotes.txt",
            "md5_checksums",
        ),
        file_url=_pfam_url,
        validate=_pfam_validate,
        pinned=True,
        indexers=("pyhmmer",),
    ),
    "eggnog": DatabaseSpec(
        name="eggnog",
        description=(
            "eggNOG 5.0.2's data for eggNOG-mapper 2.1: annotations (eggnog.db), "
            "NCBI taxa, and its proteins as a DIAMOND database"
        ),
        licence="not stated beside the data files (see http://eggnog5.embl.de)",
        attribution=(
            "eggNOG 5.0, Huerta-Cepas et al., Nucleic Acids Res. 47:D309 (2019); "
            "EMBL, http://eggnog5.embl.de"
        ),
        current_release=_eggnog_release,
        # eggnog.db first: the primary file.
        data_files=("eggnog.db.gz", "eggnog_proteins.dmnd.gz", "eggnog.taxa.tar.gz"),
        file_url=_eggnog_url,
        unpack=unpack_archive,
        validate=_eggnog_validate,
        archive_sha256=_EGGNOG_ARCHIVES,
        archive_pins_note="observed at the first fetch, 2026-12-12; eggNOG publishes none",
        # The archives are 6.78 + 5.21 + 0.07 GB (HEAD, 2026-12-11); unpacked
        # one after another, the peak is eggnog.db (about 48 GB) with the
        # DIAMOND archive and its unpacked file beside it. An estimate until
        # the first fetch measures it.
        space_bytes=64_000_000_000,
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
    if spec.data_files:
        return _fetch_files(spec, release, root, timeout, say)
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


def _fetch_files(
    spec: DatabaseSpec,
    release: str | None,
    root: Path,
    timeout: int,
    say: Callable[[str], None],
) -> Database:
    """:func:`fetch` for a database of several files: each from its
    release's own URL, so a release published meanwhile cannot mix in."""
    from constellation.catalog._http import http_download

    current = spec.current_release(timeout)
    want = check_release(release) if release is not None else current
    final = root / spec.name / want
    if want != current and not spec.pinned:
        if is_done(final):
            return open_database(spec.name, want, root=root)
        raise DatabaseError(
            f"{spec.name} {want} is not the release served now ({current}); "
            "only the current one can be fetched"
        )
    urls = {f: spec.file_url(want, f) for f in spec.data_files}
    key = stage_key(database=spec.name, release=want, urls=urls)

    def build(tmp: Path) -> None:
        data = tmp / "data"
        data.mkdir()
        files: dict[str, dict[str, Any]] = {}
        archives: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for f in spec.data_files:
            say(f"downloading {urls[f]}")
            nbytes, sha = http_download(urls[f], data / f, timeout=timeout)
            if spec.unpack is None:
                files[f] = {"sha256": sha, "bytes": nbytes}
                order.append(f)
                continue
            archives[f] = {"sha256": sha, "bytes": nbytes, "url": urls[f]}
            pins = (spec.archive_sha256 or {}).get(want)
            if pins is not None:
                if f not in pins:
                    raise DatabaseError(f"{spec.name} {want}: no pinned checksum for {f}")
                if sha != pins[f]:
                    raise DatabaseError(
                        f"{spec.name} {want}: {f} has SHA-256 {sha}, not the {pins[f]} "
                        "Constellation pins for it; nothing was installed"
                    )
            for name, rec in spec.unpack(data, f, say).items():
                if name in files:
                    raise DatabaseError(f"{spec.name}: {name} is in two archives")
                files[name] = dict(rec)
                order.append(name)
        say("checking")
        extra = dict(spec.validate(data, want)) if spec.validate else {}
        if archives:
            # Where the archives were checked against, apart from the local
            # checksums recorded below (review of PR3a, 2026-12-12).
            pinned = (spec.archive_sha256 or {}).get(want) is not None
            extra["archive_check"] = (
                f"pinned: every archive matched the SHA-256 Constellation pins "
                f"({spec.archive_pins_note})"
                if pinned
                else "none: no checksum is published or pinned for this release"
            )
        _write_meta(
            tmp / META,
            {
                "name": spec.name,
                "release": want,
                "source_url": urls[spec.data_files[0]],
                "fetched_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "data_files": [f"data/{f}" for f in order],
                "bytes": sum(v["bytes"] for v in files.values()),
                **extra,
                "licence": spec.licence,
                "attribution": spec.attribution,
                "files": {f: files[f] for f in sorted(files)},
                **({"archives": {a: archives[a] for a in sorted(archives)}} if archives else {}),
            },
        )

    if is_done(final, key):
        say(f"{spec.name} {want} is installed: {final}")
    else:
        _check_space(root, spec.space_bytes)
    stamped_build(final, key, build)
    return open_database(spec.name, want, root=root)


def _check_size(directory: Path, rel: str, recorded: int | None) -> Path:
    path = directory / rel
    if not path.is_file():
        raise DatabaseError(f"{directory}: its data file {rel} is missing")
    if recorded is not None and path.stat().st_size != recorded:
        raise DatabaseError(
            f"{directory}: its data file {rel} is {path.stat().st_size} bytes, "
            f"not the {recorded} recorded when it was fetched"
        )
    return path


def _open_installed(directory: Path) -> Database:
    """The install at ``directory``; anything wrong with it, its metadata
    unreadable, malformed or missing a key included, is a DatabaseError
    naming it, so that a listing can pass over it (review of PR3a,
    2026-12-13: a damaged ``meta.toml`` raised its own error and hid every
    healthy release)."""
    try:
        db = _read_installed(directory)
    except DatabaseError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise DatabaseError(
            f"{directory}: {META} is not a database install's "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if (db.name, db.release) != (directory.parent.name, directory.name):
        raise DatabaseError(
            f"{directory}: {META} names {db.name} {db.release}, not the "
            "database and release of its directory"
        )
    return db


def _read_installed(directory: Path) -> Database:
    meta_path = directory / META
    if not is_done(directory) or not meta_path.exists():
        raise DatabaseError(f"{directory} is not a whole database install")
    meta = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    for key, typ in (("name", str), ("release", str)):
        if not isinstance(meta.get(key), typ):
            raise DatabaseError(f"{directory}: {META} has no {key}")
    if "data_files" in meta:
        recorded = meta.get("files", {})
        files: dict[str, DataFile] = {}
        for rel in meta["data_files"]:
            fname = Path(rel).name
            if fname not in recorded:
                raise DatabaseError(f"{directory}: {META} records no checksum for {rel}")
            entry = recorded[fname]
            path = _check_size(directory, rel, entry.get("bytes"))
            files[fname] = DataFile(fname, path, entry["sha256"], entry.get("bytes"))
        if set(recorded) != set(files):
            raise DatabaseError(
                f"{directory}: {META}'s [files] and data_files name different files"
            )
        return Database(
            name=meta["name"],
            release=meta["release"],
            dir=directory,
            data_path=files[Path(meta["data_files"][0]).name].path,
            sha256=_files_digest(files),
            sequences=meta.get("sequences"),
            meta=meta,
            files=files,
        )
    data = _check_size(directory, meta["data_file"], meta.get("bytes"))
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


def _release_dirs(name: str, root: Path) -> list[Path]:
    """Finished install directories of ``name`` (not legacy), by name."""
    here = root / name
    return [
        d
        for d in (sorted(here.iterdir()) if here.is_dir() else [])
        if d.is_dir() and not d.name.startswith((".", "legacy-")) and is_done(d)
    ]


def installed(
    name: str | None = None,
    *,
    root: Path | str | None = None,
    legacy: bool = True,
    faults: list[str] | None = None,
) -> list[Database]:
    """Every whole install (of ``name``), oldest release first per database;
    legacy installs after those of the same release.

    A damaged install raises DatabaseError; given ``faults``, it is listed
    there instead and the others are still returned (review of PR3a,
    2026-12-12: one damaged release hid the healthy ones)."""
    root = Path(root) if root is not None else databases_root()
    names = [name] if name is not None else sorted(DATABASES)
    out: list[Database] = []
    for n in names:
        _spec(n)
        for d in _release_dirs(n, root):
            try:
                out.append(_open_installed(d))
            except DatabaseError as exc:
                if faults is None:
                    raise
                faults.append(str(exc))
        if legacy:
            have = {db.release for db in out if db.name == n}
            out += [db for db in _legacy(n, root) if db.release not in have]
    return out


def open_database(
    name: str, release: str | None = None, *, root: Path | str | None = None
) -> Database:
    """An installed release of ``name`` (the latest when ``release`` is None).

    Only that release is opened: a damage elsewhere does not keep a healthy
    release from opening, and the latest damaged is an error, never a
    silent fall back to an older one."""
    _spec(name)
    root = Path(root) if root is not None else databases_root()
    dirs = {d.name: d for d in _release_dirs(name, root)}
    if release is not None:
        check_release(release)
    else:
        legacy_releases = {db.release for db in _legacy(name, root)}
        candidates = sorted(set(dirs) | legacy_releases)
        release = candidates[-1] if candidates else None
    if release is not None and release in dirs:
        return _open_installed(dirs[release])
    old = [db for db in _legacy(name, root) if release is not None and db.release == release]
    if old:
        return old[-1]
    what = f"{name} {release}" if release else name
    raise DatabaseError(f"{what} is not installed; run: constellation databases fetch {name}")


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


def verify(db: Database) -> list[str]:
    """Each fault found by re-hashing ``db``'s files against what was
    recorded when they were fetched (none: an empty list). A legacy
    install's file is checked against its cached hash's size and time."""
    faults = []
    if db.files:
        entries = [(f.name, f.path, f.sha256) for f in db.files.values()]
    else:
        entries = [(db.data_path.name, db.data_path, db.sha256)]
    for fname, path, sha in sorted(entries):
        if not path.is_file():
            faults.append(f"{fname}: missing")
            continue
        got = file_sha256(path)
        if got != sha:
            faults.append(f"{fname}: sha256 {got}, recorded {sha}")
    return faults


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
