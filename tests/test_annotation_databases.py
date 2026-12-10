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
        dbm.open_database("eggnog")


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
    assert Homology(targets=[target], threads=1).index(target).parent == built
    # A missing database is a message, not a traceback.
    args = parser.parse_args(["databases", "index", "swissprot", "--release", "1999_01"])
    assert args.func(args) == 2
