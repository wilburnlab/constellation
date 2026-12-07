"""PR1.1: the fixes of the 2026-12-07 review of the atlas
(docs/reviews/transcriptome-atlas-2026-12-07.md), one or more tests per
finding, named by its number. Each fails on the code before its fix.

P1 (D1-D4): nothing removed that the atlas did not make.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _atlas_fixtures import atlas_run  # noqa: E402

from constellation.sequencing.transcriptome.atlas import revisions as R  # noqa: E402


def _publish(
    atlas: Path, rev: str, *, kind: str = "transcriptome_atlas", **fields
) -> Path:
    b = R.building_dir(atlas, rev)
    b.mkdir(parents=True)
    (b / "x").write_text(rev)
    (b / "manifest.json").write_text(json.dumps({"kind": kind, **fields}))
    return R.publish(atlas, b, rev)


@pytest.fixture()
def three(tmp_path):
    """An atlas of three revisions, r3 current."""
    atlas = tmp_path / "atlas"
    for rev in ("r1", "r2", "r3"):
        _publish(atlas, rev)
    return atlas


# ── D1: prune ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "damage",
    [
        "no_current",
        "dangling_link",
        "current_a_directory",
        "current_a_file",
        "pointers_disagree",
    ],
)
def test_d1_prune_removes_nothing_unless_current_is_named_soundly(three, damage):
    atlas = three
    link, text = atlas / R.CURRENT, atlas / R.CURRENT_TXT
    if damage == "no_current":  # a first publish killed before the repoint
        link.unlink()
    elif damage == "dangling_link":
        link.unlink()
        os.symlink(f"{R.REVISIONS}/r9", link)
        text.write_text("r2\n")  # a text pointer naming a good revision
    elif damage == "current_a_directory":  # copied without keeping links
        link.unlink()
        shutil.copytree(atlas / R.REVISIONS / "r3", link)
    elif damage == "current_a_file":
        link.unlink()
        link.write_text("r3\n")
    elif damage == "pointers_disagree":
        text.write_text("r1\n")
    with pytest.raises(R.RevisionError):
        R.prune(atlas)
    assert R.list_revisions(atlas) == ["r1", "r2", "r3"]


def test_d1_a_copied_atlas_keeps_every_revision_and_refuses_to_publish(three, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(three, copy)  # the default: links become directories
    assert (copy / R.CURRENT).is_dir() and not (copy / R.CURRENT).is_symlink()
    with pytest.raises(R.RevisionError, match="not a link"):
        R.prune(copy)
    b = R.building_dir(copy, "r4")
    b.mkdir()
    with pytest.raises(R.RevisionError):
        R.publish(copy, b, "r4")
    # Refused before anything was moved: the build is where it was.
    assert b.is_dir() and R.list_revisions(copy) == ["r1", "r2", "r3"]


def test_d1_a_dangling_link_does_not_hide_the_text_pointer(three):
    link = three / R.CURRENT
    link.unlink()
    os.symlink(f"{R.REVISIONS}/r9", link)
    (three / R.CURRENT_TXT).write_text("r2\n")
    assert R.current_revision(three) == "r2"


def test_d1_revision_names_are_checked(three):
    assert R.current_revision(three) == "r3"
    (three / R.CURRENT).unlink()
    (three / R.CURRENT_TXT).write_text("..\n")
    assert R.current_revision(three) is None
    (three / R.CURRENT_TXT).unlink()
    os.symlink(f"{R.REVISIONS}/..", three / R.CURRENT)
    assert R.current_revision(three) is None
    with pytest.raises(R.RevisionError):
        R.check_pointers(three)
    for bad in ("..", ".", "a/b", ".building-x", ""):
        with pytest.raises(ValueError):
            R.revision_dir(three, bad)
    (three / R.REVISIONS / ".hidden").mkdir()
    assert R.list_revisions(three) == ["r1", "r2", "r3"]


def test_d1_a_stale_link_that_cannot_be_removed_is_an_error(three, monkeypatch):
    def no_symlinks(*_a, **_k):
        raise OSError(errno.EPERM, "no symlinks here")

    real_unlink = Path.unlink

    def stuck(self, *a, **k):
        if self.name == R.CURRENT:
            raise OSError(errno.EBUSY, "busy")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(os, "symlink", no_symlinks)
    monkeypatch.setattr(Path, "unlink", stuck)
    # Readers take the link first, so a CURRENT.txt beside a link that could
    # not be removed would publish nothing; it was passed over.
    with pytest.raises(R.RevisionError, match="readers would still follow it"):
        R.point_current(three, "r1")


def test_d1_prune_spares_another_kind_and_what_the_caller_names(tmp_path):
    atlas = tmp_path / "atlas"
    _publish(atlas, "r1", kind="something_else")
    _publish(atlas, "r2", run="other")
    _publish(atlas, "r3", run="this")
    _publish(atlas, "r4", run="this")

    def other_run(keep: Path, other: Path) -> str | None:
        mine = json.loads((keep / "manifest.json").read_text())["run"]
        theirs = json.loads((other / "manifest.json").read_text())["run"]
        return None if mine == theirs else "another run's"

    out = R.prune(atlas, removable=other_run)
    assert out.kept == "r4" and out.removed == ["r3"]
    assert set(out.spared) == {"r1", "r2"}
    assert R.list_revisions(atlas) == ["r1", "r2", "r4"]


def test_d1_prune_runs_under_the_atlas_lock(three):
    from constellation.core.locks import LockHeld, file_lock

    with file_lock(three / R.LOCK, wait=False):
        with pytest.raises(LockHeld):
            R.prune(three)
    assert R.list_revisions(three) == ["r1", "r2", "r3"]


def test_d1_a_build_refuses_a_directory_that_is_not_an_atlas(tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )

    home = tmp_path / "home"
    home.mkdir()
    (home / "thesis.docx").write_text("years of work")
    (home / R.WORK).mkdir()
    (home / R.WORK / "mine").write_text("not the atlas's")
    with pytest.raises(AtlasBuildError, match="which an atlas does not"):
        build_atlas(tmp_path / "no_run_needed", home)
    assert sorted(p.name for p in home.iterdir()) == [R.WORK, "thesis.docx"]
    assert (home / R.WORK / "mine").read_text() == "not the atlas's"


# ── D4: links ────────────────────────────────────────────────────────


def test_d4_link_tree_never_writes_through_an_existing_file(three, tmp_path):
    published = three / R.REVISIONS / "r1" / "x"
    dst = tmp_path / "building"
    dst.mkdir()
    os.link(published, dst / "x")  # a destination already linked to r1
    src = tmp_path / "src"
    src.mkdir()
    (src / "x").write_text("new")
    with pytest.raises(FileExistsError):
        R.link_tree(src, dst)
    assert published.read_text() == "r1"


@pytest.mark.parametrize("code", [errno.EXDEV, errno.EMLINK, errno.EPERM])
def test_d4_link_tree_copies_only_where_a_link_cannot_be_made(
    tmp_path, monkeypatch, code
):
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "a").write_text("a")

    def refuse(*_a, **_k):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "link", refuse)
    assert R.link_tree(src, tmp_path / "dst") == 1
    out = tmp_path / "dst" / "sub" / "a"
    assert (
        out.read_text() == "a"
        and out.stat().st_ino != (src / "sub" / "a").stat().st_ino
    )


def test_d4_link_tree_raises_what_a_copy_cannot_stand_in_for(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a").write_text("a")

    def denied(*_a, **_k):
        raise OSError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "link", denied)
    with pytest.raises(PermissionError):
        R.link_tree(src, tmp_path / "dst")
    monkeypatch.undo()
    with pytest.raises(FileNotFoundError):
        R.link_tree(tmp_path / "missing", tmp_path / "dst2")


def test_d4_the_store_writer_never_truncates_a_file_it_shares(tmp_path):
    from constellation.sequencing.transcriptome.atlas.store import (
        STORE_FILES,
        SupportStoreWriter,
    )

    published = tmp_path / "published"
    published.mkdir()
    store = tmp_path / "store"
    store.mkdir()
    for name in STORE_FILES:
        (published / name).write_bytes(b"published " + name.encode())
        os.link(published / name, store / name)
    w = SupportStoreWriter(store)
    w.close()
    for name in STORE_FILES:
        assert (published / name).read_bytes() == b"published " + name.encode()


# ── D2 and D3: on the fixture run ────────────────────────────────────


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    pytest.importorskip("edlib")
    return atlas_run(tmp_path_factory.mktemp("review_run"))


def test_d2_build_support_refuses_directories_it_did_not_make(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
        build_support,
    )

    _demux, run_dir = run
    work = tmp_path / "work"
    work.mkdir()
    (work / "keep.txt").write_text("mine")
    with pytest.raises(AtlasBuildError, match="which a support build does not write"):
        build_support(run_dir, tmp_path / "out", work_dir=work)
    assert (work / "keep.txt").read_text() == "mine"

    out = tmp_path / "out2"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    with pytest.raises(AtlasBuildError, match="which a support store does not"):
        build_support(run_dir, out, work_dir=tmp_path / "w2")
    assert (out / "keep.txt").read_text() == "mine"
    assert not (tmp_path / "w2").exists()


def test_d2_build_support_into_an_atlas_directory_removes_nothing(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
        build_support,
    )

    _demux, run_dir = run
    b = build_atlas(
        run_dir, tmp_path / "atlas", block_rows=16, evidence=False, fasta=False
    )
    with pytest.raises(AtlasBuildError):
        build_support(run_dir, tmp_path / "atlas")
    assert R.resolve_current(tmp_path / "atlas") == b.revision_dir
    assert (b.revision_dir / "support" / "stamp.json").is_file()


def test_d2_build_support_removes_its_own_work_and_reuses_an_older_one(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    _demux, run_dir = run
    work = tmp_path / "work"
    build_support(
        run_dir, tmp_path / "out", work_dir=work, block_rows=16, keep_work=True
    )
    assert (work / ".atlas-support-work").is_file()
    # A work directory from before the mark is recognised by what it holds.
    (work / ".atlas-support-work").unlink()
    build_support(run_dir, tmp_path / "out", work_dir=work, block_rows=16)
    assert not work.exists()


def _copy_run(run_dir: Path, dest: Path, *, another: bool) -> Path:
    shutil.copytree(
        run_dir, dest, symlinks=True, ignore=shutil.ignore_patterns("atlas")
    )
    if another:  # the same reads, begun under another seeder stamp
        p = dest / "seed" / "params.json"
        p.write_text(p.read_text() + "\n")
    return dest


def test_d3_the_run_identity_is_its_corpus_and_its_beginning(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        different_run,
        run_identity,
    )

    _demux, run_dir = run
    ident = run_identity(run_dir)
    assert ident["corpus"] and ident["seed"] and ident["round1"]
    moved = _copy_run(run_dir, tmp_path / "moved", another=False)
    assert run_identity(moved) == ident
    assert different_run(ident, run_dir, run_identity(moved), moved) is None
    other = _copy_run(run_dir, tmp_path / "other", another=True)
    assert "seed" in different_run(ident, run_dir, run_identity(other), other)
    # A revision from before identities were recorded is told by its path.
    assert different_run({}, run_dir, ident, run_dir) is None
    assert different_run({}, run_dir, ident, moved) is not None


def test_d3_an_atlas_of_another_run_is_refused_unless_forced_and_never_pruned(
    run, tmp_path
):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = build_atlas(run_dir, atlas, block_rows=16, evidence=False, fasta=False)
    assert first.manifest.run_identity["seed"]
    other = _copy_run(run_dir, tmp_path / "other", another=True)
    with pytest.raises(AtlasBuildError, match="the atlas of another run"):
        build_atlas(
            other, atlas, block_rows=16, evidence=False, fasta=False, prune=True
        )
    assert R.list_revisions(atlas) == [first.revision]
    forced = build_atlas(
        other, atlas, block_rows=16, evidence=False, fasta=False, force=True, prune=True
    )
    assert forced.built and R.current_revision(atlas) == forced.revision
    pruned = forced.report["pruned"]
    assert (
        pruned["removed"] == [] and "another run's" in pruned["spared"][first.revision]
    )
    assert R.list_revisions(atlas) == sorted([first.revision, forced.revision])


def test_d1_prune_in_a_build_removes_this_runs_superseded_revisions(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = build_atlas(run_dir, atlas, block_rows=16, evidence=False, fasta=False)
    samples = tmp_path / "demux" / "samples"
    samples.mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": [0], "sample_name": ["s0"]}), samples / "samples.parquet"
    )
    second = build_atlas(
        run_dir,
        atlas,
        demux_dir=samples.parent,
        block_rows=16,
        evidence=False,
        fasta=False,
        prune=True,
    )
    assert second.revision != first.revision
    assert second.report["pruned"] == {
        "kept": second.revision,
        "removed": [first.revision],
        "spared": {},
    }
    assert R.list_revisions(atlas) == [second.revision]


def test_d3_the_verb_refuses_another_runs_atlas_and_names_what_it_prunes(
    run, tmp_path, capsys
):
    from constellation.cli.__main__ import main

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    base = ["transcriptome", "atlas", "--no-evidence", "--no-fasta", "--verify", "0"]
    assert main([*base, "--run", str(run_dir), "--output-dir", str(atlas)]) == 0
    first = R.current_revision(atlas)
    other = _copy_run(run_dir, tmp_path / "other", another=True)
    capsys.readouterr()
    assert (
        main([*base, "--run", str(other), "--output-dir", str(atlas), "--prune"]) == 1
    )
    assert "the atlas of another run" in capsys.readouterr().err
    assert (
        main(
            [
                *base,
                "--run",
                str(other),
                "--output-dir",
                str(atlas),
                "--force",
                "--prune",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "pruned 0 older revision(s)" in out and f"kept {first}: another run's" in out
