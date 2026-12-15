"""PR1.1: the fixes of the 2026-12-07 review of the atlas
(docs/reviews/transcriptome-atlas-2026-12-07.md), one or more tests per
finding, named by its number. Each fails on the code before its fix.

P1 (D1-D4): nothing removed that the atlas did not make.
P2 (W2-W4, R1-R6): what a build reads, keeps and reuses. The failure-
injection tests (a kill in the alignment, the reduction or the evidence
gather) also pass on the code before: they hold what resuming must keep.
P3 (W1, W5, C6): evidence on the right columns.
P4 (§3's P1-P3, the tests named ``plan_p*``): what PR2 needs of the atlas —
stage records with paths and dependencies, stages another program added
carried or dropped by name, every last-round node, the E-step's record.
``core.revisions`` itself is tested in ``test_core_revisions.py``.
P5 (S1-S6, the tests named ``s*``): the reader, on a revision made from
the hand-built store of ``test_transcriptome_atlas``. The static import
check also passes on the code before: §2 found the boundary held only by a
runtime probe. §2's tests that could not fail are rewritten in
``test_transcriptome_atlas.py``.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _atlas_fixtures import atlas_run  # noqa: E402

from constellation.core import revisions as R  # noqa: E402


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
    # The reader's (atlas.identity): the browser checks an atlas against its
    # run without importing the EM.
    from constellation.sequencing.transcriptome.atlas.identity import (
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
        "leftovers": [],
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


# ── P2: what a build reads, keeps and reuses ─────────────────────────


def _build(run_dir, atlas, **kw):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    return build_atlas(run_dir, atlas, block_rows=16, **kw)


def _samples(tmp_path: Path, name: str = "demux", n: int = 1) -> Path:
    d = tmp_path / name
    (d / "samples").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {"sample_id": list(range(n)), "sample_name": [f"s{i}" for i in range(n)]}
        ),
        d / "samples" / "samples.parquet",
    )
    return d


def _touch_parquet(path: Path) -> None:
    """Rewrite a parquet file with other bytes and the same rows."""
    t = pq.read_table(path)
    meta = {**(t.schema.metadata or {}), b"x.test": b"changed"}
    pq.write_table(t.replace_schema_metadata(meta), path)


def _changed_tables(run_dir: Path, dest: Path) -> Path:
    """A copy of the run whose quantities changed (new tables, nothing else)."""
    run2 = _copy_run(run_dir, dest, another=False)
    _touch_parquet(run2 / "feature_quant.parquet")
    return run2


def _cut(path: Path) -> None:
    """What a kill leaves of a record written in place: its first half."""
    text = path.read_text()
    path.write_text(text[: max(1, len(text) // 2)])


def _same_tables(a: Path, b: Path, names) -> None:
    for name in names:
        x = pa.ipc.open_file(pa.memory_map(str(a / name))).read_all()
        y = pa.ipc.open_file(pa.memory_map(str(b / name))).read_all()
        assert x.equals(y), name


# W2: samples


def test_w2_samples_not_found_are_carried_not_dropped(run, tmp_path):
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, demux_dir=_samples(tmp_path))
    assert "samples" in first.manifest.contents
    # The demultiplexing has moved: the run's manifest names nothing there.
    again = _build(run_dir, atlas, prune=True, verify="all")
    assert not again.built and again.revision == first.revision
    assert "samples" in again.report["notes"]
    assert R.list_revisions(atlas) == [first.revision]
    # A rebuild for another reason carries them into the new revision.
    run2 = _changed_tables(run_dir, tmp_path / "run2")
    third = _build(run2, atlas)
    assert third.built and "samples" in third.manifest.contents
    assert third.manifest.reused["samples"] == first.revision
    assert third.manifest.demux_dir == first.manifest.demux_dir
    assert "samples" in third.manifest.notes
    assert (third.revision_dir / "samples" / "samples.parquet").is_file()


def test_w2_an_explicit_demux_dir_without_samples_is_an_error(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        find_samples,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )

    _demux, run_dir = run
    empty = tmp_path / "not_demux"
    empty.mkdir()
    with pytest.raises(AtlasBuildError, match="holds no samples"):
        find_samples(run_dir, empty)


def test_w2_a_relative_demux_dir_is_the_runs(run, tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        find_samples,
    )

    _demux, run_dir = run
    run2 = _copy_run(run_dir, tmp_path / "run2", another=False)
    mine = _samples(run2, "demux")
    record = json.loads((run2 / "manifest.json").read_text())
    record["demux_dir"] = "demux"
    (run2 / "manifest.json").write_text(json.dumps(record))
    elsewhere = tmp_path / "elsewhere"
    _samples(elsewhere, "demux", n=3)
    monkeypatch.chdir(elsewhere)
    assert find_samples(run2, None) == mine / "samples"


def test_w2_the_em_run_records_an_absolute_demux_dir(tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.cluster.denovo.em.outputs import (
        write_em_manifest,
    )

    (tmp_path / "demux").mkdir()
    (tmp_path / "run").mkdir()
    monkeypatch.chdir(tmp_path)
    write_em_manifest(
        tmp_path / "run", Path("demux"), parameters={}, stages={}, outputs={}
    )
    recorded = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert recorded["demux_dir"] == str(tmp_path / "demux")


# W3, W4: what the keys and the evidence read


def test_w3_evidence_templates_ignore_an_earlier_attempts_shards(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        last_round,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
        evidence_templates,
    )

    _demux, run_dir = run
    run2 = _copy_run(run_dir, tmp_path / "run2", another=False)
    rd = run2 / "rounds" / f"r{last_round(run2):02d}"
    before = evidence_templates(rd)
    shards = sorted((rd / "mstep" / "columns").glob("part-*.parquet"))
    stale = next(t for t in map(pq.read_table, shards) if t.num_rows)
    stale = stale.set_column(
        stale.schema.get_field_index("template_id"),
        "template_id",
        pa.array(
            [987_654_321] * stale.num_rows, stale.schema.field("template_id").type
        ),
    )
    n = len(shards)
    pq.write_table(stale, rd / "mstep" / "columns" / f"part-{n + 3:05d}.parquet")
    assert np.array_equal(evidence_templates(rd), before)


def test_w4_the_support_key_names_the_corpus_file(run, tmp_path):
    from constellation.core.stages import stage_key
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        last_round,
        run_rules,
        support_inputs,
    )

    _demux, run_dir = run
    run2 = _copy_run(run_dir, tmp_path / "run2", another=False)
    r = last_round(run2)
    rules = run_rules(run2, r)
    before = stage_key(**support_inputs(run2, r, rules))
    # Same ids, sequences and windows (the digest); another sample.
    path = run2 / "corpus" / "reads.arrow"
    t = pa.ipc.open_file(pa.memory_map(str(path))).read_all()
    i = t.schema.get_field_index("sample_id")
    s = t.column(i).to_pylist()
    s[0] = (s[0] or 0) + 1
    t = t.set_column(i, t.schema.field(i), pa.array(s, t.schema.field(i).type))
    tmp = path.with_suffix(".new")
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, t.schema) as w:
        w.write_table(t)
    tmp.replace(path)
    assert stage_key(**support_inputs(run2, r, rules)) != before


# Which stages an input moves


@pytest.mark.parametrize(
    "change, moved",
    [
        ("feature_quant.parquet", {"tables"}),
        ("cluster_edges.parquet", {"tables"}),
        ("clusters.parquet", {"support", "evidence", "tables", "fasta"}),
        ("samples", {"samples"}),
        ("nothing", set()),
    ],
)
def test_keys_move_with_their_inputs_and_only_theirs(run, tmp_path, change, moved):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        plan_stages,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        last_round,
        run_rules,
    )

    _demux, run_dir = run
    run2 = _copy_run(run_dir, tmp_path / "run2", another=False)
    samples = _samples(tmp_path) / "samples"
    r = last_round(run2)
    rules = run_rules(run2, r)

    def keys():
        return plan_stages(
            run2, r, rules, samples=samples, evidence=True, fasta=True
        ).keys

    before = keys()
    assert set(before) == {"support", "evidence", "tables", "fasta", "samples"}
    if change == "samples":
        _touch_parquet(samples / "samples.parquet")
    elif change != "nothing":
        if not (run2 / change).exists():
            pytest.skip(f"the fixture run has no {change}")
        _touch_parquet(run2 / change)
    after = keys()
    assert {k for k in before if before[k] != after[k]} == moved


# Flags carry, never drop


def test_flags_carry_the_current_stage_and_never_drop_it(run, tmp_path):
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas)
    assert {"evidence", "fasta"} <= set(first.manifest.contents)
    same = _build(run_dir, atlas, evidence=False, fasta=False, prune=True)
    assert not same.built and same.revision == first.revision
    assert set(same.report["notes"]) == {"evidence", "fasta"}
    assert R.list_revisions(atlas) == [first.revision]
    # New tables: the stages not built are carried from the current one.
    run2 = _changed_tables(run_dir, tmp_path / "run2")
    second = _build(run2, atlas, evidence=False, fasta=False)
    assert second.built
    assert {"evidence", "fasta"} <= set(second.manifest.contents)
    assert second.manifest.reused["evidence"] == first.revision
    assert second.manifest.reused["fasta"] == first.revision
    assert "carried" in second.manifest.notes["fasta"]


def test_fasta_is_keyed_on_the_sequences_not_the_tables(run, tmp_path):
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, evidence=False)
    run2 = _changed_tables(run_dir, tmp_path / "run2")
    second = _build(run2, atlas, evidence=False)
    assert second.built and second.manifest.reused.get("fasta") == first.revision
    a = first.revision_dir / "fasta" / "cluster.fa.gz"
    b = second.revision_dir / "fasta" / "cluster.fa.gz"
    assert a.stat().st_ino == b.stat().st_ino


# R1: a record cut short is no record


def test_r1_a_stage_record_cut_short_is_rebuilt_not_a_traceback(run, tmp_path):
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, evidence=False, fasta=False)
    _cut(first.revision_dir / "stages" / "tables.json")
    before = first.revision
    for resume in (True, False):
        again = _build(run_dir, atlas, evidence=False, fasta=False, resume=resume)
        assert again.built and again.revision != before
        assert "tables" not in again.manifest.reused
        assert again.manifest.reused["support"] == before
        _cut(again.revision_dir / "stages" / "tables.json")
        before = again.revision


def test_r1_a_prep_record_cut_short_prepares_again(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    _demux, run_dir = run
    work = tmp_path / "work"
    first = build_support(
        run_dir, tmp_path / "out", work_dir=work, block_rows=16, keep_work=True
    )
    _cut(work / "prep.json")
    again = build_support(
        run_dir, tmp_path / "out2", work_dir=work, block_rows=16, keep_work=True
    )
    assert again.key == first.key
    assert again.stamp["n_reads"] == first.stamp["n_reads"]


def test_r1_the_sorted_assignments_are_reused_only_under_a_whole_stamp(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        last_round,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
        _targets,
        sort_assignments,
    )

    _demux, run_dir = run
    r = last_round(run_dir)
    rd = run_dir / "rounds" / f"r{r:02d}"
    _targets_, rec, _units = _targets(run_dir, r)
    rows = rec.column("template_row").to_numpy().astype(np.int64)
    n = rec.column("n_assigned").to_numpy()
    work = tmp_path / "sort"
    out, got_rows, lo, hi = sort_assignments(rd, rows, n, work, "k")
    want = pa.ipc.open_file(pa.memory_map(str(out))).read_all()
    for damage in ("cut", "none"):  # a stamp cut short; a kill before it
        if damage == "cut":
            _cut(work / "stamp.json")
        else:
            (work / "stamp.json").unlink()
        out2, rows2, lo2, hi2 = sort_assignments(rd, rows, n, work, "k")
        assert np.array_equal(lo2, lo) and np.array_equal(hi2, hi)
        assert pa.ipc.open_file(pa.memory_map(str(out2))).read_all().equals(want)
        assert json.loads((work / "stamp.json").read_text())["key"] == "k"


def test_r1_an_evidence_unit_is_reused_only_whole(run, tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_evidence as E,
    )

    _demux, run_dir = run
    want = _build(run_dir, tmp_path / "clean", fasta=False)
    atlas = tmp_path / "atlas"

    def killed(*_a, **_k):
        raise KeyboardInterrupt

    # Killed in the gather, after every unit was stamped.
    monkeypatch.setattr(E, "_write", killed)
    with pytest.raises(KeyboardInterrupt):
        _build(run_dir, atlas, fasta=False)
    monkeypatch.undo()
    units = sorted((atlas / R.WORK / "evidence" / "units").glob("u*"))
    assert units and all((u / "stamp.json").is_file() for u in units)
    (units[0] / "columns.arrow").unlink()  # a stamp without its unit's files
    _cut(units[-1] / "stamp.json")  # a stamp cut short
    got = _build(run_dir, atlas, fasta=False, resume=True)
    _same_tables(
        want.revision_dir / "evidence",
        got.revision_dir / "evidence",
        ["columns.arrow", "arcs.arrow", "clusters.arrow"],
    )


@pytest.mark.parametrize("at", ["align", "reduce"])
def test_r1_a_build_killed_in_the_support_resumes_to_the_same_store(
    run, tmp_path, monkeypatch, at
):
    from constellation.sequencing.transcriptome.atlas.schemas import (
        DEPARTURES_FILE,
        READS_FILE,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_build as B,
    )

    _demux, run_dir = run
    want = _build(run_dir, tmp_path / "clean", evidence=False, fasta=False)
    atlas = tmp_path / "atlas"
    calls = {"n": 0}
    if at == "align":
        real = B.align_block

        def flaky(*a, **k):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt
            return real(*a, **k)

        monkeypatch.setattr(B, "align_block", flaky)
    else:  # the rows written, the store's stamp not

        def flaky(self, *a, **k):
            raise KeyboardInterrupt

        monkeypatch.setattr(B.SupportStoreWriter, "close", flaky)
    with pytest.raises(KeyboardInterrupt):
        _build(run_dir, atlas, evidence=False, fasta=False)
    monkeypatch.undo()
    got = _build(run_dir, atlas, evidence=False, fasta=False, resume=True)
    if at == "align":
        assert got.report["support"]["blocks_reused"] == 2
    _same_tables(
        want.revision_dir / "support",
        got.revision_dir / "support",
        [READS_FILE, DEPARTURES_FILE],
    )
    assert not (atlas / R.WORK).exists() and not R.unfinished_builds(atlas)


# R2: a revision published but never pointed at


@pytest.mark.parametrize("orphan_sorts", ["after", "before"])
def test_r2_a_revision_published_but_not_pointed_at_is_adopted(
    run, tmp_path, monkeypatch, orphan_sorts
):
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, evidence=False, fasta=False)
    run2 = _changed_tables(run_dir, tmp_path / "run2")

    def killed(*_a, **_k):
        raise KeyboardInterrupt

    # Made in the same second as the current revision, a name sorts by its
    # digest: either way round.
    stamp = first.revision.split("-")[0]
    head = "00000000" if orphan_sorts == "before" else "ffffffff"
    monkeypatch.setattr(R, "new_revision", lambda *_a, **_k: f"{stamp}-{head}")
    monkeypatch.setattr(R, "point_current", killed)
    with pytest.raises(KeyboardInterrupt):
        _build(run2, atlas, evidence=False, fasta=False)
    monkeypatch.undo()
    orphan = [r for r in R.list_revisions(atlas) if r != first.revision]
    assert len(orphan) == 1 and R.current_revision(atlas) == first.revision
    got = _build(run2, atlas, evidence=False, fasta=False)
    assert not got.built and got.report["adopted"] == orphan[0]
    assert R.current_revision(atlas) == orphan[0]
    assert R.list_revisions(atlas) == sorted([first.revision, orphan[0]])


def test_r2_a_revision_is_verified_before_it_is_pointed_at(run, tmp_path, monkeypatch):
    """A revision a kill left unpointed is made current only once the
    verification asked for has passed (Codex's review of PR1.1, 3)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em import atlas as A

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, evidence=False, fasta=False)
    run2 = _changed_tables(run_dir, tmp_path / "run2")

    def killed(*_a, **_k):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(R, "point_current", killed)
        with pytest.raises(KeyboardInterrupt):
            _build(run2, atlas, evidence=False, fasta=False)
    orphan = [r for r in R.list_revisions(atlas) if r != first.revision]
    assert len(orphan) == 1

    def failed(*_a, **_k):
        raise A.AtlasBuildError("verification failed")

    with monkeypatch.context() as m:
        m.setattr(A, "verify_revision", failed)
        with pytest.raises(A.AtlasBuildError, match="verification failed"):
            _build(run2, atlas, evidence=False, fasta=False, verify="all")
    assert R.current_revision(atlas) == first.revision
    got = _build(run2, atlas, evidence=False, fasta=False, verify="all")
    assert got.report["adopted"] == orphan[0] == R.current_revision(atlas)
    assert got.report["verify"]


def test_r2_a_run_finalized_again_gets_a_revision_of_its_own(run, tmp_path):
    """Finalized again with the same outputs: the stages are reused by link,
    and a revision recording the run as it now is is published, so the
    reader's rule and the builder's agree (Codex's review of PR1.1, 2)."""
    from constellation.sequencing.transcriptome.atlas.read import (
        atlas_run_mismatch,
        open_atlas,
    )

    _demux, run_dir = run
    run2 = _copy_run(run_dir, tmp_path / "run2", another=False)
    atlas = run2 / "atlas"
    first = _build(run2, atlas, evidence=False, fasta=False)
    record = json.loads((run2 / "manifest.json").read_text())
    record["created_at"] = "2099-01-01T00:00:00+00:00"
    (run2 / "manifest.json").write_text(json.dumps(record))
    assert "finalized again" in atlas_run_mismatch(open_atlas(atlas), run2)
    again = _build(run2, atlas, evidence=False, fasta=False)
    assert again.built and again.revision != first.revision
    assert set(again.manifest.reused) >= {"support", "tables"}
    assert again.manifest.run_created_at == "2099-01-01T00:00:00+00:00"
    assert atlas_run_mismatch(open_atlas(atlas), run2) is None
    assert not _build(run2, atlas, evidence=False, fasta=False).built


# R3: a stage removed by hand


def test_r3_a_stage_removed_by_hand_is_built_again(run, tmp_path):
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, evidence=False)
    shutil.rmtree(first.revision_dir / "fasta")
    again = _build(run_dir, atlas, evidence=False)
    assert again.built and again.revision != first.revision
    assert "fasta" not in again.manifest.reused
    assert (again.revision_dir / "fasta" / "cluster.fa.gz").is_file()


# R4: errors are messages


@pytest.mark.parametrize(
    "error",
    ["ReplayError", "StaleShardsError", "StoreError", "ManifestError", "OSError"],
)
def test_r4_the_verb_reports_errors_as_messages(
    run, tmp_path, monkeypatch, capsys, error
):
    from constellation.cli.__main__ import main
    from constellation.core.manifests import ManifestError
    from constellation.sequencing.transcriptome.atlas.store import StoreError
    from constellation.sequencing.transcriptome.cluster.denovo.em import atlas as A
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        ReplayError,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        StaleShardsError,
    )

    exc = {
        "ReplayError": ReplayError,
        "StaleShardsError": StaleShardsError,
        "StoreError": StoreError,
        "ManifestError": ManifestError,
        "OSError": PermissionError,
    }[error]("what went wrong")

    def fails(*_a, **_k):
        raise exc

    _demux, run_dir = run
    monkeypatch.setattr(A, "build_atlas", fails)
    code = main(
        [
            "transcriptome",
            "atlas",
            "--run",
            str(run_dir),
            "--output-dir",
            str(tmp_path / "a"),
        ]
    )
    assert code == 1
    assert "error: what went wrong" in capsys.readouterr().err


def test_r4_a_read_only_output_dir_is_a_message(run, tmp_path, capsys):
    from constellation.cli.__main__ import main

    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    _demux, run_dir = run
    parent = tmp_path / "ro"
    parent.mkdir()
    parent.chmod(0o555)
    try:
        code = main(
            [
                "transcriptome",
                "atlas",
                "--run",
                str(run_dir),
                "--output-dir",
                str(parent / "atlas"),
            ]
        )
    finally:
        parent.chmod(0o755)
    assert code == 1 and "error:" in capsys.readouterr().err


def test_r4_a_prune_that_fails_keeps_the_build_and_says_so(
    run, tmp_path, monkeypatch, capsys
):
    from constellation.cli.__main__ import main

    _demux, run_dir = run
    atlas = tmp_path / "atlas"

    def fails(*_a, **_k):
        raise R.RevisionError("cannot prune")

    monkeypatch.setattr(R, "prune", fails)
    b = _build(run_dir, atlas, evidence=False, fasta=False, prune=True)
    assert b.built and b.report["prune_error"] == "cannot prune"
    assert R.current_revision(atlas) == b.revision
    capsys.readouterr()
    base = ["transcriptome", "atlas", "--no-evidence", "--no-fasta", "--verify", "0"]
    code = main([*base, "--run", str(run_dir), "--output-dir", str(atlas), "--prune"])
    captured = capsys.readouterr()
    assert code == 1 and "atlas up to date" in captured.out
    assert "pruning failed: cannot prune" in captured.err


def test_r4_a_bgzip_that_dies_is_a_build_error_with_what_it_said(tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.cluster.denovo.em import atlas as A
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )
    from constellation.thirdparty import compress

    fake = tmp_path / "bgzip"
    fake.write_text("#!/bin/sh\necho 'No space left on device' >&2\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setattr(compress, "resolve_bgzip", lambda *a, **k: fake)
    sink = A._BgzipSink(tmp_path / "x.fa.gz", 1)
    with pytest.raises(AtlasBuildError, match="No space left on device"):
        for _ in range(64):
            sink.write(b">x\n" + b"A" * (1 << 16) + b"\n")
        sink.close()


# R5: work is cleaned up


def test_r5_an_up_to_date_build_clears_what_a_failed_one_left(run, tmp_path):
    """Only what a build marked its own is cleared: an interrupted build and
    its work go; a directory merely named like a build stays, and is named
    (Codex's review of PR1.1, 1)."""
    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas, evidence=False, fasta=False)
    stale = R.start_build(atlas, R.new_revision("x"))
    (stale / "half").write_text("x")
    R.claim_work(atlas)
    (atlas / R.WORK / "support").mkdir(parents=True)
    (atlas / R.WORK / "support" / "facts.arrow").write_text("x")
    foreign = atlas / ".building-not-an-atlas"
    foreign.mkdir()
    (foreign / "keep").write_text("mine")
    named = R.building_dir(atlas, R.new_revision("y"))  # a revision's name, no mark
    named.mkdir()
    (named / "keep").write_text("mine")
    kept = _build(run_dir, atlas, evidence=False, fasta=False, resume=True)
    assert "cleared" not in kept.report and stale.exists()
    said: list[str] = []
    again = _build(run_dir, atlas, evidence=False, fasta=False, progress=said.append)
    assert not again.built and again.revision == first.revision
    assert sorted(again.report["cleared"]) == sorted([stale.name, R.WORK])
    assert not stale.exists() and not (atlas / R.WORK).exists()
    assert (foreign / "keep").read_text() == "mine"
    assert (named / "keep").read_text() == "mine"
    assert any(foreign.name in line and "left in place" in line for line in said)


def test_r5_a_work_directory_no_build_made_is_never_used_or_removed(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        AtlasBuildError,
    )

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    _build(run_dir, atlas, evidence=False, fasta=False)
    (atlas / R.WORK).mkdir()
    (atlas / R.WORK / "keep").write_text("mine")
    again = _build(run_dir, atlas, evidence=False, fasta=False)  # up to date
    assert "cleared" not in again.report
    with pytest.raises(AtlasBuildError, match="was not made by a build here"):
        _build(run_dir, atlas, evidence=False, fasta=True)
    assert (atlas / R.WORK / "keep").read_text() == "mine"
    assert R.list_revisions(atlas) == [again.revision]


def test_r5_a_one_worker_build_keeps_no_removed_file_mapped(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_build as B,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_evidence as E,
    )

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    _build(run_dir, atlas, fasta=False)
    assert B._HANDLES == {} and E._SORTED == {}
    maps = Path("/proc/self/maps")
    if maps.exists():
        held = [
            line
            for line in maps.read_text().splitlines()
            if str(tmp_path) in line and "(deleted)" in line
        ]
        assert held == []


# R6


def test_r6_a_block_stamp_is_checked_for_its_range_and_rows(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_build as B,
    )

    _demux, run_dir = run
    work = tmp_path / "work"
    B.build_support(
        run_dir, tmp_path / "out", work_dir=work, block_rows=16, keep_work=True
    )
    d = B._block_dir(work, 0)
    stamp = json.loads((d / "stamp.json").read_text())
    key, lo, hi = stamp["key"], stamp["lo"], stamp["hi"]
    assert B._block_valid(d, key, lo, hi) is not None
    assert B._block_valid(d, key, lo, hi + 1) is None
    p, (n_r, n_d, n_i) = next(iter(stamp["buckets"].items()))
    bad = {**stamp, "buckets": {**stamp["buckets"], p: [n_r, n_d + 1, n_i]}}
    (d / "stamp.json").write_text(json.dumps(bad))
    assert B._block_valid(d, key, lo, hi) is None


def test_r6_verify_draws_its_clusters_by_the_seed_asked_for(run, tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_build as B,
    )

    _demux, run_dir = run
    first = _build(run_dir, tmp_path / "atlas", evidence=False, fasta=False)
    seen = []
    real = B.verify_clusters

    def spy(store_dir, consensus, corpus, cluster_ids):
        seen.append(tuple(cluster_ids))
        return real(store_dir, consensus, corpus, cluster_ids)

    monkeypatch.setattr(B, "verify_clusters", spy)
    drawn = set()
    for seed in range(6):
        seen.clear()
        b = _build(
            run_dir,
            tmp_path / "atlas",
            evidence=False,
            fasta=False,
            verify=2,
            verify_seed=seed,
        )
        assert b.revision == first.revision
        drawn.add(tuple(sorted(c for g in seen for c in g)))
    assert len(drawn) > 1


def test_r6_the_round_is_the_one_the_final_clusters_came_from(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        last_round,
    )

    _demux, run_dir = run
    run2 = _copy_run(run_dir, tmp_path / "run2", another=False)
    r = last_round(run2)
    later = run2 / "rounds" / f"r{r + 1:02d}"
    later.mkdir()
    (later / "_SUCCESS").touch()  # a later round, finished without a final stage
    assert last_round(run2) == r


# ── P3: evidence on the right columns ────────────────────────────────


def _seq(rng, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), n))


def _substitute(rng, s: str, n: int, lo: int, hi: int) -> str:
    out = list(s)
    for i in rng.choice(np.arange(lo, hi), n, replace=False):
        out[i] = {"A": "C", "C": "G", "G": "T", "T": "A"}[out[i]]
    return "".join(out)


def _evidence_tables(template_cols, arc_pairs):
    n = len(template_cols)
    cols = pa.table(
        {
            "frame_col": pa.array(list(range(n)), pa.int32()),
            "template_col": pa.array(template_cols, pa.int32()),
            "kept": pa.array([True] * n),
        }
    )
    arcs = pa.table(
        {
            "u_frame_col": pa.array([u for u, _ in arc_pairs], pa.int32()),
            "v_frame_col": pa.array([v for _, v in arc_pairs], pa.int32()),
            "self_edge": [False] * len(arc_pairs),
            "n11": [3] * len(arc_pairs),
            "n": [9] * len(arc_pairs),
            "phi": [0.9] * len(arc_pairs),
            "log_odds": [2.0] * len(arc_pairs),
            "p_value": [0.01] * len(arc_pairs),
        }
    )
    return cols, arcs


@pytest.mark.parametrize("seed", range(4))
def test_w1_a_consensus_inside_its_template_lands_on_its_own_span(seed):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
        col_map,
        map_evidence,
    )

    rng = np.random.default_rng(seed)
    a, b, c = _seq(rng, 800), _seq(rng, 1200), _seq(rng, 900)
    template = a + b + c
    consensus = _substitute(rng, b, 6, 50, 1150)  # the node: the middle, re-called
    want = np.full(len(template), -1)
    want[800:2000] = np.arange(1200)
    assert np.array_equal(col_map(consensus, template), want)
    # Through the evidence: the template aligned to the cluster's consensus.
    cols, arcs = _evidence_tables(
        [590, 799, 800, 1000, 1999, 2000, 2500], [(0, 3), (2, 4)]
    )
    got, got_arcs, how = map_evidence(
        cols, arcs, cluster_consensus=consensus, child=None, template_sequence=template
    )
    assert how == "aligned"
    assert got.column("col").to_pylist() == [None, None, 0, 200, 1199, None, None]
    assert got.column("status").to_pylist() == [
        "outside",
        "outside",
        "mapped",
        "mapped",
        "mapped",
        "outside",
        "outside",
    ]
    assert got_arcs.column("u_col").to_pylist() == [None, 0]
    assert got_arcs.column("v_col").to_pylist() == [200, 1199]


@pytest.mark.parametrize("seed", range(4))
def test_w1_a_consensus_extended_at_5p_composes_onto_its_own_columns(seed):
    from types import SimpleNamespace

    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
        map_evidence,
    )

    rng = np.random.default_rng(100 + seed)
    node = _seq(rng, 1200)
    # Rebuilt: 40 bases further 5', 40 shorter 3', two substitutions inside.
    rebuilt = _substitute(rng, _seq(rng, 40) + node[:1160], 2, 100, 1100)
    cres = SimpleNamespace(cons_of_frame=np.arange(1200), consensus=node)
    frames = [0, 1, 5, 600, 1150, 1159, 1160, 1199]
    cols, arcs = _evidence_tables(frames, [(0, 3), (1, 6)])
    cols = cols.set_column(0, "frame_col", pa.array(frames, pa.int32()))
    arcs = arcs.set_column(0, "u_frame_col", pa.array([0, 1], pa.int32()))
    arcs = arcs.set_column(1, "v_frame_col", pa.array([600, 1160], pa.int32()))
    got, got_arcs, how = map_evidence(
        cols,
        arcs,
        cluster_consensus=rebuilt,
        child=(cres, 0, 1200),
        template_sequence=None,
    )
    assert how == "replay+aligned"
    want = [40 + f if f < 1160 else None for f in frames]
    assert got.column("col").to_pylist() == want
    assert got_arcs.column("u_col").to_pylist() == [40, 41]
    assert got_arcs.column("v_col").to_pylist() == [640, None]


def _perturbed_replays(monkeypatch, factor: float) -> None:
    """Replays whose recomputed p-values differ from the round's by
    ``factor`` (another machine's libm), and nothing else."""
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        mstep_pool as MP,
    )

    real = MP.refine_one_template

    def drifting(*a, **k):
        result = real(*a, **k)
        ev = result.evidence or {}
        if "columns" in ev and ev["columns"].num_rows:
            t = ev["columns"]
            i = t.schema.get_field_index("p_value")
            p = pc.multiply(t.column(i), pa.scalar(factor))
            ev["columns"] = t.set_column(i, t.schema.field(i), p)
        return result

    monkeypatch.setattr(MP, "refine_one_template", drifting)


def _stored_p_values(run_dir: Path, round_index: int) -> dict:
    rd = run_dir / "rounds" / f"r{round_index:02d}" / "mstep" / "columns"
    t = pa.concat_tables(pq.read_table(f) for f in sorted(rd.glob("part-*.parquet")))
    return {
        (int(a), int(b)): float(c)
        for a, b, c in zip(
            t.column("template_id").to_pylist(),
            t.column("frame_col").to_pylist(),
            t.column("p_value").to_pylist(),
        )
    }


@pytest.mark.parametrize(
    "factor, verdict", [(1 + 1e-12, "drift"), (1 + 1e-6, "float_drift")]
)
def test_w5_the_round_s_values_are_kept_and_a_float_drift_keeps_its_mapping(
    run, tmp_path, monkeypatch, factor, verdict
):
    _demux, run_dir = run
    _perturbed_replays(monkeypatch, factor)
    b = _build(run_dir, tmp_path / "atlas", fasta=False)
    ev = b.revision_dir / "evidence"
    cl = pa.ipc.open_file(pa.memory_map(str(ev / "clusters.arrow"))).read_all()
    cols = pa.ipc.open_file(pa.memory_map(str(ev / "columns.arrow"))).read_all()
    assert cl.num_rows and cols.num_rows
    stored = _stored_p_values(run_dir, b.manifest.round)
    template_of = dict(
        zip(
            cl.column("cluster_id").to_pylist(),
            cl.column("source_template_id").to_pylist(),
        )
    )
    for cid, frame, p in zip(
        cols.column("cluster_id").to_pylist(),
        cols.column("frame_col").to_pylist(),
        cols.column("p_value").to_pylist(),
    ):
        assert p == stored[(template_of[cid], frame)]  # bit for bit: the round's
    rows = cl.to_pylist()
    assert all(r["replay_verified"] for r in rows)
    assert all(r["mapping"] in ("replay", "replay+aligned") for r in rows)
    if verdict == "drift":
        assert all("agree to" in (r["detail"] or "") for r in rows)
    else:
        assert all((r["detail"] or "").startswith("float_drift: ") for r in rows)
        assert b.report["evidence"]["replays"]["float_drift"] > 0


def test_w5_replay_verified_means_the_mapping_is_the_nodes_own(
    run, tmp_path, monkeypatch
):
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        mstep_pool as MP,
    )

    _demux, run_dir = run
    real = MP.refine_one_template

    def no_internals(*a, **k):
        result = real(*a, **k)
        result.internals = None
        return result

    monkeypatch.setattr(MP, "refine_one_template", no_internals)
    b = _build(run_dir, tmp_path / "atlas", fasta=False)
    cl = pa.ipc.open_file(
        pa.memory_map(str(b.revision_dir / "evidence" / "clusters.arrow"))
    ).read_all()
    rows = cl.to_pylist()
    assert rows
    assert all(not r["replay_verified"] and r["mapping"] == "aligned" for r in rows)
    assert all("kept no node mapping" in r["detail"] for r in rows)


def test_p3_the_evidence_carries_its_provenance(run, tmp_path):
    _demux, run_dir = run
    b = _build(run_dir, tmp_path / "atlas", fasta=False)
    ev = b.revision_dir / "evidence"
    cols = pa.ipc.open_file(pa.memory_map(str(ev / "columns.arrow"))).read_all()
    arcs = pa.ipc.open_file(pa.memory_map(str(ev / "arcs.arrow"))).read_all()
    for name in ("boundary_mass", "boundary_expected", "budget_kept"):
        assert cols.column(name).null_count == 0, name
    if arcs.num_rows:
        assert arcs.column("u_template_col").null_count < arcs.num_rows


# ── P4: what PR2 needs of the atlas (§3, P1-P3) ──────────────────────


def _foreign(tmp_path: Path, name: str, key: str, depends: dict):
    from constellation.core.revisions import NewStage

    source = tmp_path / f"staging-{name}-{key}"
    (source / name).mkdir(parents=True)
    (source / name / "rows.json").write_text(json.dumps({"stage": name}))
    return NewStage(key=key, source=source, paths=(name,), depends=depends)


def test_plan_p2_stage_records_name_their_paths_and_dependencies(run, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        STAGE_PATHS,
    )

    _demux, run_dir = run
    b = _build(run_dir, tmp_path / "atlas", demux_dir=_samples(tmp_path))
    keys = b.manifest.stages
    assert set(keys) == {"support", "evidence", "tables", "fasta", "samples"}
    want = {
        "support": {},
        "evidence": {"support": keys["support"]},
        "tables": {"support": keys["support"], "evidence": keys["evidence"]},
        "fasta": {},
        "samples": {},
    }
    for name, depends in want.items():
        record = R.stage_record(b.revision_dir, name)
        assert record["paths"] == list(STAGE_PATHS[name]), name
        assert record["depends"] == depends, name
        assert record["key"] == keys[name]


def test_plan_p2_a_foreign_stage_is_carried_through_an_evidence_rebuild_and_dropped_by_name_when_tables_change(
    run, tmp_path, monkeypatch
):
    from constellation.sequencing.transcriptome.atlas.derive import derive_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em import (
        atlas_evidence,
    )

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas)
    keys = first.manifest.stages
    d = derive_atlas(
        atlas,
        {
            # Sequence-keyed results: they read the store's clusters only.
            "annotation": _foreign(
                tmp_path, "annotation", "a1", {"support": keys["support"]}
            ),
            # Layers read the tables (nodes, edges).
            "layers": _foreign(tmp_path, "layers", "l1", {"tables": keys["tables"]}),
        },
    )
    assert R.current_revision(atlas) == d.revision
    derived = R.revision_dir(atlas, d.revision)
    from constellation.core.manifests import read_manifest
    from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest

    m = read_manifest(derived, AtlasManifest)
    assert m.revision == d.revision
    assert m.contents[-2:] == ["annotation", "layers"]
    assert m.stages == {**keys, "annotation": "a1", "layers": "l1"}
    assert m.reused["support"] == first.revision and m.n_reads == first.manifest.n_reads

    # Nothing changed: the derived revision is up to date, foreign stages and all.
    same = _build(run_dir, atlas)
    assert not same.built and same.revision == d.revision

    # A new evidence version: evidence and tables are rebuilt, the support kept.
    monkeypatch.setattr(atlas_evidence, "EVIDENCE_VERSION", 99)
    second = _build(run_dir, atlas)
    assert second.built and second.manifest.reused["support"] == d.revision
    assert "annotation" in second.manifest.contents
    assert "layers" not in second.manifest.contents
    assert "annotation" not in second.manifest.notes
    note = second.manifest.notes["layers"]
    assert note.startswith("dropped:") and "tables, which changed" in note
    assert second.report["notes"]["layers"] == note
    rev = second.revision_dir
    assert not (rev / "layers").exists()
    a, b = derived / "annotation" / "rows.json", rev / "annotation" / "rows.json"
    assert a.stat().st_ino == b.stat().st_ino
    record = R.stage_record(rev, "annotation")
    assert record["reused_from"] == d.revision
    assert record["depends"] == {"support": keys["support"]}
    assert second.manifest.stages["annotation"] == "a1"
    assert second.manifest.reused["annotation"] == d.revision
    # The revision it was carried from is untouched.
    assert (derived / "layers" / "rows.json").is_file()


def test_plan_p2_a_revision_without_a_carried_stage_is_not_adopted(run, tmp_path):
    from constellation.sequencing.transcriptome.atlas.derive import derive_atlas

    _demux, run_dir = run
    atlas = tmp_path / "atlas"
    first = _build(run_dir, atlas)
    d = derive_atlas(
        atlas,
        {
            "annotation": _foreign(
                tmp_path,
                "annotation",
                "a1",
                {"support": first.manifest.stages["support"]},
            )
        },
    )
    run2 = _changed_tables(run_dir, tmp_path / "run2")
    second = _build(run2, atlas)
    assert second.built and "annotation" in second.manifest.contents
    # Back to the first tables. The derived revision, which held them with
    # the annotation, is gone; the first holds them without it.
    shutil.rmtree(R.revision_dir(atlas, d.revision))
    third = _build(run_dir, atlas)
    assert third.revision != first.revision
    assert third.built and "annotation" in third.manifest.contents
    assert third.manifest.reused["annotation"] == second.revision
    assert third.manifest.reused["tables"] == first.revision


def test_plan_p3_nodes_hold_every_last_round_node_and_where_it_ended(run, tmp_path):
    from constellation.sequencing.transcriptome.atlas.schemas import ATLAS_NODE_TABLE
    from constellation.sequencing.transcriptome.atlas.store import SupportStore
    from constellation.sequencing.transcriptome.atlas.wire import (
        ROLE_ABSORBED,
        ROLE_OWN,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.refine import (
        template_id_for,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        cluster_node_map,
        index_round,
    )

    _demux, run_dir = run
    b = _build(run_dir, tmp_path / "atlas", evidence=False, fasta=False)
    assert b.report["tables"]["n_nodes"] > 0
    nodes = pq.read_table(b.revision_dir / "tables" / "nodes.parquet")
    assert nodes.schema.equals(ATLAS_NODE_TABLE, check_metadata=False)
    r = b.manifest.round
    index = index_round(run_dir / "rounds" / f"r{r:02d}")
    n = index.node_parent.size
    tid = nodes.column("node_template_id").to_numpy()
    assert np.array_equal(tid, template_id_for(r + 1, np.arange(n)))
    assert np.array_equal(
        nodes.column("parent_template_id").to_numpy(), index.node_parent
    )
    assert np.array_equal(nodes.column("haplotype_id").to_numpy(), index.node_hap)
    assert int(pc.sum(nodes.column("n_reads")).as_py()) == b.manifest.n_reads

    # Every node a final cluster names is in it, under that cluster and role.
    cn = cluster_node_map(run_dir)
    row = {int(t): i for i, t in enumerate(tid.tolist())}
    cluster = nodes.column("cluster_id").to_pylist()
    role = nodes.column("role").to_pylist()
    absorbed = []
    for c, own, ab in zip(
        cn.column("cluster_id").to_pylist(),
        cn.column("node_template_id").to_pylist(),
        cn.column("absorbed_node_template_ids").to_pylist(),
    ):
        assert (cluster[row[own]], role[row[own]]) == (c, ROLE_OWN)
        for a in ab or []:
            assert (cluster[row[a]], role[row[a]]) == (c, ROLE_ABSORBED)
            absorbed.append((a, c))
    # The fixture's final merge absorbed a node: its parent template — a
    # runner-up a read may name — projects onto the cluster that absorbed it.
    assert absorbed
    parent = nodes.column("parent_template_id").to_pylist()
    for a, c in absorbed:
        p = parent[row[a]]
        assert p == int(index.node_parent[row[a]])
        ended = {cluster[i] for i in range(n) if parent[i] == p}
        assert c in ended

    # And every read of the store sits in a node that says the same.
    reads = SupportStore.open(b.revision_dir / "support").reads
    for src, c, ro in zip(
        reads.column("source_node").to_pylist(),
        reads.column("cluster_id").to_pylist(),
        reads.column("role").to_pylist(),
    ):
        assert (cluster[row[src]], role[row[src]]) == (c, ro)


def test_plan_p3_the_manifest_records_how_the_e_step_chose(run, tmp_path):
    from constellation.core.manifests import read_manifest
    from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        round_runner_up_measured,
    )

    _demux, run_dir = run
    b = _build(run_dir, tmp_path / "atlas", evidence=False, fasta=False)
    r = b.manifest.round
    stamp = json.loads((run_dir / "rounds" / "estep.json").read_text())
    want = {
        "round": r,
        "aligner": "native",
        "round1_rule": stamp["round1_rule"],
        "runner_up_measured": round_runner_up_measured(
            run_dir / "rounds" / f"r{r:02d}"
        ),
    }
    assert b.manifest.estep == want
    assert read_manifest(b.revision_dir, AtlasManifest).estep == want
    # The fixture's one round is ORF-seeded under the two-pass lazy walk,
    # which never measures who came second: unknown, not uncontested.
    assert r == 1 and want["runner_up_measured"] is False
    # A revision from before the record reads as empty (unknown).
    path = b.revision_dir / "manifest.json"
    raw = json.loads(path.read_text())
    del raw["estep"]
    path.write_text(json.dumps(raw))
    assert read_manifest(b.revision_dir, AtlasManifest).estep == {}


# ── P5: the reader (S1-S6) ───────────────────────────────────────────


def _hand_atlas(root: Path, *, consensus=None, members=None, index_only=()):
    """A revision published under ``root`` from the hand-built store of
    ``test_transcriptome_atlas``: its manifest, an index of ids and consensus
    digests, the sequences and the support store. ``index_only`` clusters
    are in the index and the sequences but not in the store."""
    import xxhash
    from test_transcriptome_atlas import _hand_built_members, _write_store

    from constellation.core.manifests import write_manifest
    from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest

    if members is None:
        consensus, members = _hand_built_members()
    seqs = dict(consensus)
    for cid in index_only:
        seqs[cid] = "ACGT" * 10
    ids = sorted(seqs)
    rev = R.fresh_revision(root, "hand")
    b = R.building_dir(root, rev)
    b.mkdir(parents=True)
    _write_store(b / "support", members, len(members) // 2)
    (b / "tables").mkdir()
    key = pa.array(ids, pa.int64())
    pq.write_table(
        pa.table(
            {
                "cluster_id": key,
                "consensus_digest": pa.array(
                    [xxhash.xxh3_128_digest(seqs[c].encode()) for c in ids],
                    pa.binary(16),
                ),
            }
        ),
        b / "tables" / "index.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "cluster_id": key,
                "consensus": [seqs[c] for c in ids],
                "protein": pa.nulls(len(ids), pa.string()),
            }
        ),
        b / "tables" / "sequences.parquet",
    )
    write_manifest(
        b,
        AtlasManifest(
            revision=rev,
            n_clusters=len(ids),
            n_reads=len(members),
            contents=["support", "tables"],
        ),
    )
    R.publish(root, b, rev)
    return consensus, members, R.revision_dir(root, rev)


def test_s1_a_handle_opened_through_current_keeps_its_revision(tmp_path):
    from constellation.sequencing.transcriptome.atlas.read import Atlas, open_atlas

    root = tmp_path / "atlas"
    _c, _m, first = _hand_atlas(root)
    handles = [
        open_atlas(root / R.CURRENT),
        Atlas(root / R.CURRENT, root),
        open_atlas(root),
    ]
    # Another revision is published before any part of the first is read.
    _hand_atlas(root, index_only=(99,))
    assert R.resolve_current(root) != first
    for a in handles:
        assert a.path == first.resolve()
        assert a.index.column("cluster_id").to_pylist() == [3, 7, 12]
        assert a.store.directory.resolve() == (first / "support").resolve()
    assert open_atlas(root / R.CURRENT).index.num_rows == 4


def test_s2_the_index_ids_are_set_before_the_index(tmp_path):
    from constellation.sequencing.transcriptome.atlas import read

    _c, _m, rev = _hand_atlas(tmp_path / "atlas")
    order = []

    class Recording(read.Atlas):
        def __setattr__(self, name, value):
            if name in ("_ids", "_index") and value is not None:
                order.append(name)
            super().__setattr__(name, value)

    a = Recording(rev, None)
    a.index
    a.row(7)
    # A thread that finds the index set finds its ids set too.
    assert order == ["_ids", "_index"]


class _NoTake:
    """A table whose ``take`` fails: on the memory-mapped, many-chunk
    ``reads.arrow`` it concatenates every chunk of every column first."""

    def __init__(self, table: pa.Table) -> None:
        self._table = table

    def take(self, *_a, **_k):
        raise AssertionError("take on the memory-mapped reads table")

    def __getattr__(self, name):
        return getattr(self._table, name)


def test_s3_reads_by_id_takes_a_bare_id_and_slices_rather_than_takes(tmp_path):
    import types

    from constellation.sequencing.transcriptome.atlas.read import (
        open_atlas,
        reads_by_id,
    )

    _c, members, rev = _hand_atlas(tmp_path / "atlas")
    store = open_atlas(rev).store
    assert store.reads.column("read_id").num_chunks > 1
    stub = types.SimpleNamespace(
        store=types.SimpleNamespace(
            reads=_NoTake(store.reads), rows_of_read=store.rows_of_read
        )
    )
    twins = [m for m in members if m["rid"] == "two_windows"]
    one = reads_by_id(stub, "two_windows")  # a bare id, not its letters
    assert one.column("read_row").to_pylist() == [m["row"] for m in twins]
    assert one.column("cluster_id").to_pylist() == [7, 12]
    asked = [members[5], None, members[0]]
    got = reads_by_id(
        stub, [asked[0]["rid"], "two_windows", "no_such_read", asked[2]["rid"]]
    )
    assert got.column("read_row").to_pylist() == [
        asked[0]["row"],
        *(m["row"] for m in twins),
        asked[2]["row"],
    ]
    assert got.schema == store.reads.schema
    assert reads_by_id(stub, ["no_such_read"]).num_rows == 0


@pytest.mark.parametrize(
    "damage",
    [
        "departures_replaced",
        "offsets_cut",
        "clusters_cut",
        "reads_reencoded",
        "reads_grown",
        "index_gone",
    ],
)
def test_s4_a_store_is_checked_against_its_stamp_at_open(tmp_path, damage):
    from test_transcriptome_atlas import _hand_built_members, _write_store

    from constellation.sequencing.transcriptome.atlas.schemas import (
        CLUSTERS_FILE,
        DEPARTURES_FILE,
        READ_INDEX_FILE,
        READ_OFFSETS_FILE,
        READS_FILE,
    )
    from constellation.sequencing.transcriptome.atlas.store import (
        StoreError,
        SupportStore,
    )

    _consensus, members = _hand_built_members()
    _write_store(tmp_path / "good", members, 20)
    copy = tmp_path / "copy"
    shutil.copytree(tmp_path / "good", copy)
    SupportStore.open(copy)  # an untouched copy opens

    def rewrite(name, change):
        path = copy / name
        with pa.OSFile(str(path), "rb") as f:
            t = change(pa.ipc.open_file(f).read_all())
        path.unlink()
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, t.schema) as w:
            w.write_table(t)

    if damage == "departures_replaced":  # a valid file of another store
        rewrite(DEPARTURES_FILE, lambda t: t.slice(0, 3))
    elif damage == "offsets_cut":
        rewrite(READ_OFFSETS_FILE, lambda t: t.slice(0, t.num_rows - 2))
    elif damage == "clusters_cut":
        rewrite(CLUSTERS_FILE, lambda t: t.slice(0, t.num_rows - 1))
    elif damage == "reads_reencoded":  # the same rows in one batch: only its size
        rewrite(READS_FILE, lambda t: t.combine_chunks())
    elif damage == "reads_grown":  # no longer an Arrow file (its footer moved)
        with open(copy / READS_FILE, "ab") as fh:
            fh.write(b"\0")
    else:  # a file the stamp names, gone (the browser's 500, V6)
        (copy / READ_INDEX_FILE).unlink()
    with pytest.raises(StoreError, match="not the store its stamp describes"):
        SupportStore.open(copy)


def test_s5_cluster_of_row_is_bounded(tmp_path):
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    _c, members, rev = _hand_atlas(tmp_path / "atlas")
    store = open_atlas(rev).store
    for row in (-1, store.n_reads, store.n_reads + 5):
        with pytest.raises(KeyError):
            store.cluster_of_row(row)
    assert store.cluster_of_row(0) == 3
    assert store.cluster_of_row(store.n_reads - 1) == 12


def test_s6_export_bam_keeps_no_case_and_writes_what_a_bam_can_say(tmp_path):
    import pysam
    from test_transcriptome_atlas import _hand_built_members

    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.atlas.read import export_bam, open_atlas

    consensus, members = _hand_built_members()
    # A placed read whose alignment is one insertion: it consumes no
    # consensus, which no mapped record can say.
    members.append(
        dict(
            cid=12,
            row=members[-1]["row"] + 1,
            rid="insertion_only",
            window=b"ACGTA",
            lo=5,
            hi=5,
            placement=wire.PLACED,
            deps=[],
            ins=[(5, wire.INSERT_INTERIOR, b"ACGTA")],
            alleles={},
        )
    )
    # The fixture holds a lower-case read base where its consensus has it.
    assert any(
        chr(b).islower() and chr(b).upper() == consensus[m["cid"]][c]
        for m in members
        for c, b in m["deps"]
    )
    _c, _m, rev = _hand_atlas(tmp_path / "atlas", consensus=consensus, members=members)
    path = export_bam(open_atlas(rev), [3, 7, 12], tmp_path / "hand.bam")
    windows: dict = {}
    for m in members:
        windows.setdefault(m["rid"], []).append(m["window"].upper().decode())
    n = 0
    with pysam.AlignmentFile(str(path), "rb") as bam:
        for rec in bam:
            n += 1
            # No window start in this store: a read is named by its id.
            assert rec.query_sequence in windows[rec.query_name]
            if rec.query_name == "insertion_only":
                assert rec.is_unmapped
            if rec.is_unmapped:
                continue
            assert rec.mapping_quality == 255  # not available
            ref = consensus[int(rec.reference_name.split("_")[1])].upper()
            q, t = rec.query_alignment_start, rec.reference_start
            for op, length in rec.cigartuples:
                if op in (7, 8):
                    for k in range(length):
                        same = rec.query_sequence[q + k] == ref[t + k]
                        assert same == (op == 7)
                    q += length
                    t += length
                elif op == 1:
                    q += length
                elif op == 2:
                    t += length
            assert q == rec.query_alignment_end and t == rec.reference_end
    assert n == len(members)


def test_s6_a_consensus_the_index_does_not_name_is_refused(tmp_path):
    from constellation.sequencing.transcriptome.atlas.read import (
        AtlasError,
        atlas_columns,
        atlas_support,
        export_bam,
        open_atlas,
    )

    _c, _m, rev = _hand_atlas(tmp_path / "atlas")
    copy = tmp_path / "copy"
    shutil.copytree(rev, copy)
    path = copy / "tables" / "sequences.parquet"
    t = pq.read_table(path)
    seqs = t.column("consensus").to_pylist()
    seqs[0] = seqs[0][:-1] + ("A" if seqs[0][-1] != "A" else "C")  # cluster 3
    t = t.set_column(t.schema.get_field_index("consensus"), "consensus", pa.array(seqs))
    path.unlink()
    pq.write_table(t, path)
    a = open_atlas(copy)
    with pytest.raises(AtlasError, match="digest"):
        export_bam(a, [3, 7], tmp_path / "x.bam")
    with pytest.raises(AtlasError, match="digest"):
        atlas_columns(a, 3)
    atlas_columns(a, 7)
    export_bam(a, [7], tmp_path / "seven.bam")
    # The support view shows the cluster, marked unverified.
    _tables, meta = atlas_support(a, 3)
    assert meta["verified"] is False and meta["mismatch"]


def test_s6_a_cluster_the_store_does_not_hold_is_an_atlas_error(tmp_path):
    from constellation.sequencing.transcriptome.atlas.read import (
        AtlasError,
        atlas_columns,
        atlas_reads,
        atlas_support,
        export_bam,
        open_atlas,
    )

    _c, _m, rev = _hand_atlas(tmp_path / "atlas", index_only=(99,))
    a = open_atlas(rev)
    with pytest.raises(AtlasError, match="holds no cluster 99"):
        export_bam(a, [3, 99], tmp_path / "x.bam")
    for read in (atlas_reads, atlas_columns, atlas_support):
        with pytest.raises(AtlasError, match="holds no cluster 99"):
            read(a, 99)
    with pytest.raises(AtlasError, match="has no cluster 4"):
        atlas_reads(a, 4)


def test_s6_the_support_view_counts_the_evidence_it_does_not_draw(
    tmp_path, monkeypatch
):
    from constellation.sequencing.transcriptome.atlas import read

    _c, _m, rev = _hand_atlas(tmp_path / "atlas")
    a = read.open_atlas(rev)
    i32 = pa.int32()
    cols = pa.table(
        {
            "status": ["mapped", "mapped", "insertion", "outside", "outside"],
            "col": pa.array([2, 9, None, None, None], i32),
            "frame_col": pa.array([2, 9, 10, 0, 90], i32),
            "template_col": pa.array([2, 9, -1, 0, 90], i32),
            "route": pa.array([0, 1, 0, 0, 0], pa.int8()),
            "signature": pa.array([1, 1, -1, -1, -1], i32),
        }
    )
    arcs = pa.table(
        {
            "u_col": pa.array([2, 2, 2, None], i32),
            "v_col": pa.array([9, 9, None, 9], i32),
            "self_edge": [False] * 4,
            "n11": pa.array([5, 5, 5, 5], i32),
            "n": pa.array([20, 20, 20, 20], i32),
            "phi": [0.9, 0.1, 0.9, 0.9],
            "log_odds": [2.0] * 4,
            "p_value": [1e-6] * 4,
            "below_linkage": [False, True, False, None],
        }
    )
    provenance = {"cluster_id": 3, "template_id": 1}
    monkeypatch.setattr(read, "_evidence_of", lambda *_a: (cols, arcs, provenance))
    tables, meta = read.atlas_support(a, 3)
    assert meta["evidence_drawn"] == {
        "columns": 5,
        "columns_drawn": 2,
        "columns_insertion": 1,
        "columns_outside": 2,
        "arcs": 4,
        "arcs_drawn": 1,
        "arcs_unmapped": 2,
        "arcs_below_linkage": 1,
    }
    assert tables.arcs.num_rows == 1
    assert tables.columns.column("candidate").to_pylist().count(True) == 2
    monkeypatch.setattr(read, "_evidence_of", lambda *_a: (None, None, None))
    assert read.atlas_support(a, 3)[1]["evidence_drawn"] is None


def test_s6_nothing_in_the_atlas_reader_imports_the_em_even_in_a_function():
    """A static check beside the runtime probe, which sees only what the
    calls it makes import (§2)."""
    import ast

    import constellation.sequencing.transcriptome.atlas as pkg

    package = pkg.__name__
    banned = "constellation.sequencing.transcriptome.cluster.denovo.em"
    found = []
    for path in sorted(Path(pkg.__file__).parent.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = package.rsplit(".", node.level - 1)[0]
                    mod = f"{base}.{node.module}" if node.module else base
                else:
                    mod = node.module or ""
                names = [mod, *(f"{mod}.{a.name}" for a in node.names)]
            elif (
                isinstance(node, ast.Call)
                and getattr(node.func, "attr", getattr(node.func, "id", ""))
                == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                names = [str(node.args[0].value)]
            found += [
                (path.name, n)
                for n in names
                if n == banned or n.startswith(banned + ".")
            ]
    assert found == []
