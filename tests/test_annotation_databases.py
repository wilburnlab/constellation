"""The databases cache (``annotation.databases``), offline: a fake SwissProt
served from a local file."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from constellation.annotation import databases as dbm
from constellation.annotation.databases import DatabaseError, DatabaseSpec
from constellation.core.stages import StageConflict

FASTA = b">sp|P1|A_MOUSE a\nMKV\n>sp|P2|B_MOUSE b\nMAAW\n>sp|P3|C_MOUSE c\nMQ\n"


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A fake SwissProt: its release in a mutable box, its data a local file."""
    src = tmp_path / "upstream" / "uniprot_sprot.fasta.gz"
    src.parent.mkdir()
    src.write_bytes(gzip.compress(FASTA))
    state = {"release": "2026_05", "calls": 0}

    def current(_timeout):
        state["calls"] += 1
        return state["release"]

    spec = DatabaseSpec(
        name="swissprot",
        description="test",
        licence="CC BY 4.0",
        attribution="UniProt",
        data_file="uniprot_sprot.fasta.gz",
        current_release=current,
        url=lambda: src.as_uri(),
        indexers=("mmseqs2",),
    )
    monkeypatch.setitem(dbm.DATABASES, "swissprot", spec)
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(tmp_path / "refs"))
    state.update(src=src, root=tmp_path / "db")
    return state


def test_fetch_installs_whole_and_records_its_checksum(served):
    db = dbm.fetch("swissprot")
    assert (db.name, db.release, db.sequences, db.legacy) == (
        "swissprot",
        "2026_05",
        3,
        False,
    )
    assert db.dir == served["root"] / "swissprot" / "2026_05"
    assert db.sha256 == hashlib.sha256(served["src"].read_bytes()).hexdigest()
    assert (
        db.meta["licence"] == "CC BY 4.0"
        and db.meta["bytes"] == served["src"].stat().st_size
    )
    assert db.identity() == {
        "database": "swissprot",
        "release": "2026_05",
        "sha256": db.sha256,
    }
    assert not [p for p in db.dir.parent.iterdir() if ".building-" in p.name]


def test_a_second_fetch_downloads_nothing(served, monkeypatch):
    dbm.fetch("swissprot")
    import constellation.catalog._http as http

    def no(*a, **k):
        raise AssertionError("downloaded again")

    monkeypatch.setattr(http, "http_download", no)
    assert dbm.fetch("swissprot").release == "2026_05"


def test_a_release_published_during_the_download_is_refused(served, monkeypatch):
    import constellation.catalog._http as http

    real = http.http_download

    def bump(url, dest, **kw):
        out = real(url, dest, **kw)
        served["release"] = "2026_06"
        return out

    monkeypatch.setattr(http, "http_download", bump)
    with pytest.raises(DatabaseError, match="changed from 2026_05 to 2026_06"):
        dbm.fetch("swissprot")
    assert not (served["root"] / "swissprot" / "2026_05").exists()
    assert dbm.installed("swissprot") == []


def test_a_corrupt_download_never_becomes_an_install(served):
    served["src"].write_bytes(gzip.compress(FASTA)[:-12])
    with pytest.raises((EOFError, OSError, gzip.BadGzipFile)):
        dbm.fetch("swissprot")
    assert dbm.installed("swissprot") == []


def test_only_the_current_release_can_be_fetched(served):
    with pytest.raises(DatabaseError, match="not the release served now"):
        dbm.fetch("swissprot", release="2025_01")
    dbm.fetch("swissprot")
    served["release"] = "2026_06"
    assert (
        dbm.fetch("swissprot", release="2026_05").release == "2026_05"
    )  # installed: fine


def test_open_takes_the_latest_and_refuses_what_is_missing(served):
    with pytest.raises(DatabaseError, match="databases fetch swissprot"):
        dbm.open_database("swissprot")
    dbm.fetch("swissprot")
    served["release"] = "2026_06"
    dbm.fetch("swissprot")
    assert dbm.open_database("swissprot").release == "2026_06"
    assert dbm.open_database("swissprot", "2026_05").release == "2026_05"
    with pytest.raises(DatabaseError, match="unknown database"):
        dbm.open_database("nonesuch")


def test_a_derived_index_is_built_once_per_parameters(served):
    db = dbm.fetch("swissprot")
    calls = []

    def build(d: Path) -> None:
        calls.append(d)
        (d / "index").write_text("x")

    a = db.build_derived("mmseqs2", "20.ae60e", {"sensitivity": 7.5}, build)
    assert db.build_derived("mmseqs2", "20.ae60e", {"sensitivity": 7.5}, build) == a
    b = db.build_derived("mmseqs2", "20.ae60e", {"sensitivity": 4.0}, build)
    assert a != b and len(calls) == 2 and a.parent == db.dir / "derived"


def test_a_legacy_install_is_read_and_hashed_once(served, tmp_path, monkeypatch):
    legacy = tmp_path / "refs" / "swissprot" / "uniprot-2025_04"
    legacy.mkdir(parents=True)
    (legacy / "protein.faa").write_bytes(FASTA)
    calls = []
    real = dbm.file_sha256
    monkeypatch.setattr(dbm, "file_sha256", lambda p: calls.append(p) or real(p))
    db = dbm.open_database("swissprot")
    assert (db.release, db.legacy, db.data_path) == (
        "2025_04",
        True,
        legacy / "protein.faa",
    )
    assert db.sha256 == hashlib.sha256(FASTA).hexdigest()
    dbm.open_database("swissprot")
    assert len(calls) == 1  # kept, keyed by path, size and mtime
    # Its derived indexes live beside the databases, never in the reference cache.
    assert db.derived_dir("mmseqs2", "20", {}).is_relative_to(served["root"])
    with pytest.raises(DatabaseError, match="not a database install"):
        dbm.remove("swissprot", "2025_04")
    assert (legacy / "protein.faa").exists()


def test_remove_takes_one_release(served):
    db = dbm.fetch("swissprot")
    assert dbm.remove("swissprot", "2026_05") == db.dir
    assert not db.dir.exists() and dbm.installed("swissprot") == []


@pytest.mark.parametrize(
    "release",
    ["..", "../..", "a/b", "/abs", ".hidden", "legacy-2025_04", "", "x/../y", "2026_05/"],
)
def test_remove_refuses_a_release_that_is_not_one_path_component(served, release):
    # Codex, 2026-12-09: the release was joined into the path unchecked, and
    # meta.toml (which reference installs also have) taken as ownership.
    with pytest.raises(DatabaseError):
        dbm.remove("swissprot", release)


def test_remove_never_leaves_the_cache(served, tmp_path):
    # A reference install outside the cache, with a meta.toml of its own,
    # reached through the database's directory by '..'.
    outside = served["root"] / "victim"
    outside.mkdir(parents=True)
    (outside / "meta.toml").write_text('handle = "mus_musculus@x"\n')
    (outside / "protein.faa").write_bytes(FASTA)
    (served["root"] / "swissprot").mkdir(parents=True)
    with pytest.raises(DatabaseError):
        dbm.remove("swissprot", "../victim")
    assert (outside / "protein.faa").exists()
    # A link inside the cache pointing out of it is not an install either.
    (served["root"] / "swissprot" / "2026_06").symlink_to(outside)
    with pytest.raises(DatabaseError):
        dbm.remove("swissprot", "2026_06")
    assert (outside / "protein.faa").exists()


def test_remove_never_follows_a_link_standing_for_the_database(served, tmp_path):
    # Review of PR3.0, 2026-12-10: the containment check trusted the resolved
    # <root>/<name>, so a link there sent removal of a stamped install of the
    # same name and release outside the cache.
    db = dbm.fetch("swissprot")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    db.dir.parent.rename(elsewhere / "swissprot")
    (served["root"] / "swissprot").symlink_to(elsewhere / "swissprot")
    with pytest.raises(DatabaseError, match="not inside"):
        dbm.remove("swissprot", "2026_05")
    assert (elsewhere / "swissprot" / "2026_05" / "meta.toml").is_file()
    # A root that is itself a link is still the cache.
    (served["root"] / "swissprot").unlink()
    (elsewhere / "swissprot").rename(served["root"] / "swissprot")
    linked_root = tmp_path / "linked_root"
    linked_root.symlink_to(served["root"])
    assert dbm.removal_target("swissprot", "2026_05", root=linked_root) == (
        linked_root / "swissprot" / "2026_05"
    )


def test_remove_takes_only_an_install_its_meta_names(served):
    db = dbm.fetch("swissprot")
    # The same directory under another release's name: not that release.
    other = db.dir.parent / "2026_07"
    db.dir.rename(other)
    with pytest.raises(DatabaseError, match="names"):
        dbm.remove("swissprot", "2026_07")
    assert other.exists()
    # Unstamped (an interrupted build left in place): refused.
    other.rename(db.dir)
    (db.dir / "_SUCCESS").unlink()
    with pytest.raises(DatabaseError, match="whole"):
        dbm.remove("swissprot", "2026_05")
    assert db.dir.exists()


def test_the_remove_verb_refuses_before_it_asks(served, capsys, monkeypatch):
    from constellation.cli.__main__ import main

    asked = []
    monkeypatch.setattr("builtins.input", lambda *_: asked.append(1) or "y")
    rc = main(["databases", "remove", "swissprot", "--release", "../x"])
    assert rc == 2 and not asked
    assert "not a release name" in capsys.readouterr().err


def test_a_failed_download_is_a_message_not_a_traceback(capsys, monkeypatch):
    import urllib.error

    from constellation.cli.__main__ import main

    def refuse(*_a, **_k):
        raise urllib.error.URLError("[Errno 111] Connection refused")

    monkeypatch.setattr(dbm, "fetch", refuse)
    rc = main(["databases", "fetch", "pfam"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "the download failed" in err and "nothing was installed" in err


def test_an_unmarked_directory_blocks_a_fetch(served):
    (served["root"] / "swissprot" / "2026_05").mkdir(parents=True)
    with pytest.raises(StageConflict):
        dbm.fetch("swissprot")


def test_the_index_verb_builds_the_index_homology_reads(served, capsys):
    import shutil as _shutil

    if _shutil.which("mmseqs") is None:
        pytest.skip("mmseqs not installed")
    import argparse

    from constellation.annotation.homology import Homology, database_target
    from constellation.cli.databases import build_parser

    db = dbm.fetch("swissprot")
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    args = parser.parse_args(["databases", "index", "swissprot", "--threads", "1"])
    assert args.func(args) == 0
    built = Path(capsys.readouterr().out.strip())
    assert built.parent == db.derived_dir("x", "x", {}).parent
    # The annotator finds it and builds nothing: the same directory.
    target = database_target(dbm.open_database("swissprot"))
    assert Homology(target=target, threads=1).index(target).parent == built
    # A missing database is a message, not a traceback.
    args = parser.parse_args(["databases", "index", "swissprot", "--release", "1999_01"])
    assert args.func(args) == 2


@pytest.mark.parametrize(
    ("name", "tool"),
    [(n, t) for n in sorted(dbm.DATABASES) for t in (None, "mmseqs2", "pyhmmer")],
)
def test_index_refuses_a_tool_its_database_does_not_declare(monkeypatch, capsys, name, tool):
    """Every registered database against every indexing tool: what its spec
    does not declare is refused before anything is opened (review of PR3a,
    2026-12-12: eggnog was handed to mmseqs as a protein FASTA)."""
    import argparse

    from constellation.cli.databases import build_parser

    spec = dbm.DATABASES[name]
    chosen = tool or (spec.indexers[0] if spec.indexers else None)
    allowed = chosen is not None and chosen in spec.indexers
    opened = []

    def no_open(n, *a, **k):
        opened.append(n)
        raise dbm.DatabaseError(f"{n} is not installed; run: constellation databases fetch {n}")

    monkeypatch.setattr(dbm, "open_database", no_open)
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    argv = ["databases", "index", name] + (["--tool", tool] if tool else [])
    args = parser.parse_args(argv)
    assert args.func(args) == 2
    err = capsys.readouterr().err
    if allowed:
        assert opened == [name] and "not installed" in err
    else:
        assert opened == [] and ("not indexed by" in err or "no index to build" in err)


# --------------------------------------------------------------------------
# A database of several files (PR3a, plan §2.5)
# --------------------------------------------------------------------------


@pytest.fixture
def two_files(tmp_path, monkeypatch):
    """A fake database of two files, every release served from its own
    directory; ``VERSION`` in each says which release it is."""
    up = tmp_path / "upstream2"
    state = {"release": "39.0", "order": ("models.txt", "VERSION"), "root": tmp_path / "db"}

    def publish(release, models=b"model-a\nmodel-b\n", version=None):
        d = up / release
        d.mkdir(parents=True, exist_ok=True)
        (d / "models.txt").write_bytes(models)
        (d / "VERSION").write_text(version or release)

    def validate(data, release):
        got = (data / "VERSION").read_text().strip()
        if got != release:
            raise DatabaseError(f"the files fetched are release {got}, not {release}")
        return {"models": len((data / "models.txt").read_text().split())}

    def install_spec():
        monkeypatch.setitem(
            dbm.DATABASES,
            "swissprot",  # registered under a known name; the spec is what matters
            DatabaseSpec(
                name="swissprot",
                description="test",
                licence="CC0",
                attribution="test",
                current_release=lambda _t: state["release"],
                data_files=state["order"],
                file_url=lambda release, f: (up / release / f).as_uri(),
                validate=validate,
                pinned=True,
            ),
        )

    publish("38.0")
    publish("39.0")
    install_spec()
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(state["root"]))
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(tmp_path / "refs"))
    state.update(publish=publish, install_spec=install_spec, up=up)
    return state


def test_several_files_are_recorded_and_identified_by_name(two_files):
    db = dbm.fetch("swissprot")
    up = two_files["up"] / "39.0"
    sha = {f: hashlib.sha256((up / f).read_bytes()).hexdigest() for f in ("VERSION", "models.txt")}
    assert db.identity() == {
        "database": "swissprot",
        "release": "39.0",
        "files": [
            {"name": "VERSION", "sha256": sha["VERSION"]},
            {"name": "models.txt", "sha256": sha["models.txt"]},
        ],
    }
    assert db.data_path == db.dir / "data" / "models.txt"  # the primary
    assert db.file_path("VERSION") == db.dir / "data" / "VERSION"
    assert db.meta["models"] == 2 and db.total_bytes == sum(
        (up / f).stat().st_size for f in sha
    )
    with pytest.raises(DatabaseError, match="no file"):
        db.file_path("clans.tsv")
    assert dbm.verify(db) == []


def test_the_identity_does_not_depend_on_fetch_order(two_files, tmp_path, monkeypatch):
    a = dbm.fetch("swissprot").identity()
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db2"))
    two_files["order"] = ("VERSION", "models.txt")
    two_files["install_spec"]()
    assert dbm.fetch("swissprot").identity() == a


def test_a_missing_or_resized_file_is_refused_when_opened(two_files):
    db = dbm.fetch("swissprot")
    models = db.file_path("models.txt")
    models.write_bytes(models.read_bytes() + b"more\n")
    with pytest.raises(DatabaseError, match="not the .* recorded"):
        dbm.open_database("swissprot")
    models.unlink()
    with pytest.raises(DatabaseError, match="missing"):
        dbm.open_database("swissprot")


def test_a_damaged_file_of_the_same_size_is_found_by_verify(two_files, capsys):
    from constellation.cli.databases import _cmd_list

    db = dbm.fetch("swissprot")
    models = db.file_path("models.txt")
    data = bytearray(models.read_bytes())
    data[0] ^= 0x01
    models.write_bytes(bytes(data))
    db = dbm.open_database("swissprot")  # the size still matches: opens
    faults = dbm.verify(db)
    assert len(faults) == 1 and faults[0].startswith("models.txt: sha256")
    import argparse

    assert _cmd_list(argparse.Namespace(name="swissprot", verify=True)) == 1
    out = capsys.readouterr().out
    assert "2 files" in out and "FAULT models.txt" in out


def test_a_derived_build_is_keyed_by_every_file(two_files):
    import dataclasses

    db = dbm.fetch("swissprot")
    built = db.build_derived("hmmpress", "3.4", {}, lambda d: (d / "x").write_text("1"))
    changed = dict(db.files)
    changed["VERSION"] = dataclasses.replace(changed["VERSION"], sha256="0" * 64)
    other = dataclasses.replace(db, files=changed)
    assert other.identity() != db.identity()
    # The same directory, another key: refused, never reused.
    with pytest.raises(StageConflict):
        other.build_derived("hmmpress", "3.4", {}, lambda d: (d / "x").write_text("2"))
    assert (built / "x").read_text() == "1"


def test_a_pinned_release_is_fetched_and_a_mislabelled_one_refused(two_files):
    old = dbm.fetch("swissprot", release="38.0")
    assert old.release == "38.0" and old.dir.name == "38.0"
    assert dbm.open_database("swissprot").release == "38.0"
    two_files["publish"]("37.0", version="36.0")
    with pytest.raises(DatabaseError, match="release 36.0, not 37.0"):
        dbm.fetch("swissprot", release="37.0")
    assert {db.release for db in dbm.installed("swissprot")} == {"38.0"}
    with pytest.raises(DatabaseError, match="not a release name"):
        dbm.fetch("swissprot", release="../x")


def test_remove_takes_a_release_of_several_files(two_files):
    db = dbm.fetch("swissprot")
    db.build_derived("hmmpress", "3.4", {}, lambda d: (d / "x").write_text("1"))
    assert dbm.remove("swissprot", "39.0") == db.dir
    assert not db.dir.exists() and dbm.installed("swissprot") == []


def test_a_spec_gives_one_file_or_several_never_both():
    with pytest.raises(ValueError, match="give data_file and url, or"):
        DatabaseSpec(
            name="x",
            description="",
            licence="",
            attribution="",
            current_release=lambda _t: "1",
            data_file="a",
            url=lambda: "file:///a",
            data_files=("a",),
            file_url=lambda r, f: f,
        )
    with pytest.raises(ValueError, match="named twice"):
        DatabaseSpec(
            name="x",
            description="",
            licence="",
            attribution="",
            current_release=lambda _t: "1",
            data_files=("a", "a"),
            file_url=lambda r, f: f,
        )


def test_a_single_file_install_written_before_pr3a_opens_unchanged(served):
    """``meta.toml`` exactly as ``main`` wrote it at baf8ef6: its identity,
    and the database part of homology's identity on it, do not move."""
    from constellation.annotation.homology import Homology, database_target
    from constellation.core.stages import mark_done

    d = served["root"] / "swissprot" / "2026_04"
    (d / "data").mkdir(parents=True)
    body = gzip.compress(FASTA)
    (d / "data" / "uniprot_sprot.fasta.gz").write_bytes(body)
    sha = hashlib.sha256(body).hexdigest()
    (d / "meta.toml").write_text(
        'name = "swissprot"\nrelease = "2026_04"\nsource_url = "https://x"\n'
        'fetched_at = "2026-12-01T00:00:00Z"\n'
        'data_file = "data/uniprot_sprot.fasta.gz"\n'
        f'sha256 = "{sha}"\nbytes = {len(body)}\nsequences = 3\n'
        'licence = "CC BY 4.0"\nattribution = "UniProt"\n'
    )
    mark_done(d, "k")
    db = dbm.open_database("swissprot", "2026_04")
    assert db.identity() == {"database": "swissprot", "release": "2026_04", "sha256": sha}
    assert db.files == {} and dbm.verify(db) == []
    target = Homology(target=database_target(db)).identity()["target"]
    assert {k: v for k, v in target.items() if k != "name"} == db.identity()


@pytest.mark.parametrize(
    "damage",
    ["not_toml", "no_name", "no_release", "no_files", "files_not_a_table", "other_release"],
)
def test_malformed_metadata_does_not_hide_a_healthy_release(two_files, damage):
    """Review of PR3a, 2026-12-13: a ``meta.toml`` that was not TOML, or
    lacked a key, raised its own error out of the listing."""
    import tomllib

    old = dbm.fetch("swissprot", release="38.0")
    dbm.fetch("swissprot", release="39.0")
    meta_path = old.dir / dbm.META
    meta = tomllib.loads(meta_path.read_text())
    if damage == "not_toml":
        text = "name = [unterminated\n"
    else:
        lines = meta_path.read_text().splitlines()
        if damage == "no_name":
            lines = [x for x in lines if not x.startswith("name ")]
        elif damage == "no_release":
            lines = [x for x in lines if not x.startswith("release ")]
        elif damage == "no_files":
            assert "data_files" in meta
            lines = [x for x in lines if not x.startswith("data_files")]
            lines = [x for x in lines if not x.startswith("data_file ")]
        elif damage == "files_not_a_table":
            lines = [x.replace("data_files = [", "data_files = 7 #[") for x in lines]
        else:
            lines = [x.replace('"38.0"', '"39.0"') if x.startswith("release ") else x for x in lines]
        text = "\n".join(lines) + "\n"
    meta_path.write_text(text)
    faults: list[str] = []
    assert [db.release for db in dbm.installed("swissprot", faults=faults)] == ["39.0"]
    assert len(faults) == 1 and "38.0" in faults[0]
    with pytest.raises(DatabaseError):
        dbm.open_database("swissprot", "38.0")
    with pytest.raises(DatabaseError):
        dbm.installed("swissprot")
    assert dbm.open_database("swissprot").release == "39.0"


def test_a_damaged_release_does_not_keep_a_healthy_one_from_opening(two_files, capsys):
    """Review of PR3a, 2026-12-12: opening one release opened every one,
    so a damaged older release kept the newer from opening."""
    import argparse

    from constellation.cli.databases import build_parser

    old = dbm.fetch("swissprot", release="38.0")
    new = dbm.fetch("swissprot", release="39.0")
    (old.dir / "data" / "VERSION").unlink()  # the older install damaged
    assert dbm.open_database("swissprot", "39.0").release == "39.0"
    assert dbm.open_database("swissprot").release == "39.0"
    with pytest.raises(DatabaseError, match="missing"):
        dbm.open_database("swissprot", "38.0")
    with pytest.raises(DatabaseError, match="missing"):
        dbm.installed("swissprot")
    faults: list[str] = []
    assert [db.release for db in dbm.installed("swissprot", faults=faults)] == ["39.0"]
    assert len(faults) == 1 and "38.0" in faults[0]
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    args = parser.parse_args(["databases", "list", "swissprot"])
    assert args.func(args) == 1
    out = capsys.readouterr().out
    assert "DAMAGED" in out and "swissprot 39.0" in out
    # The latest damaged is an error, never a fall back to an older release.
    (new.dir / "data" / "VERSION").unlink()
    (old.dir / "data" / "VERSION").write_text("38.0")
    with pytest.raises(DatabaseError, match="missing"):
        dbm.open_database("swissprot")
