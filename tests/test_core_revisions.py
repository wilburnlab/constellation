"""``core.revisions``: stage records, carrying and ``derive`` (review of the
transcriptome atlas, 2026-12-07, P1 and P2; PR1.1 P4). The publication and
pruning rules the module had as the atlas's are tested in
``test_transcriptome_atlas_review.py`` (D1, D4)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from constellation.core import revisions as R
from constellation.core.locks import LockHeld, file_lock


def _stage_files(source: Path, paths) -> None:
    for p in paths:
        target = source / p
        if "." in Path(p).name:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"{p}\n")
        else:
            target.mkdir(parents=True, exist_ok=True)
            (target / "data.txt").write_text(f"{p}\n")


def _root(tmp_path: Path, stages: dict) -> Path:
    """A root with one published revision ``base`` holding ``stages``:
    ``name -> (key, paths, depends)``."""
    root = tmp_path / "root"
    building = R.building_dir(root, "base")
    building.mkdir(parents=True)
    for name, (key, paths, depends) in stages.items():
        _stage_files(building, paths)
        R.write_stage_record(building, name, key=key, paths=paths, depends=depends)
    (building / R.MANIFEST).write_text(json.dumps({"kind": "test"}))
    R.publish(root, building, "base")
    return root


def _manifest(base_dir: Path, building: Path, derived: R.Derived) -> None:
    (building / R.MANIFEST).write_text(
        json.dumps({"kind": "test", "stages": derived.keys, "base": derived.base})
    )


def _new(tmp_path: Path, key: str, paths=("new",), depends=None) -> R.NewStage:
    source = tmp_path / f"staging-{key}"
    _stage_files(source, paths)
    return R.NewStage(key=key, source=source, paths=tuple(paths), depends=depends or {})


def test_the_module_moved_to_core_without_a_shim():
    assert importlib.util.find_spec("constellation.core.revisions") is not None
    old = "constellation.sequencing.transcriptome.atlas.revisions"
    assert importlib.util.find_spec(old) is None


def test_a_stage_record_names_its_key_paths_and_dependencies(tmp_path):
    R.write_stage_record(
        tmp_path,
        "tables",
        key="k",
        paths=("tables",),
        depends={"support": "s"},
        result={"n": 1},
    )
    record = R.stage_record(tmp_path, "tables")
    assert record == {
        "stage": "tables",
        "key": "k",
        "paths": ["tables"],
        "depends": {"support": "s"},
        "result": {"n": 1},
    }
    assert R.stage_names(tmp_path) == {"tables"}
    # Not whole until its paths are there; then whole under its key only.
    assert R.whole_stage(tmp_path, "tables", "k") is None
    (tmp_path / "tables").mkdir()
    assert R.whole_stage(tmp_path, "tables", "k") == record
    assert R.whole_stage(tmp_path, "tables", "other") is None


@pytest.mark.parametrize(
    "paths",
    [
        "tables",
        [],
        ["../x"],
        ["/abs"],
        ["stages"],
        ["stages/x.json"],
        [R.MANIFEST],
        [".hidden"],
        ["a/../b"],
        ["a//b"],
        ["a/"],
        ["a\\b"],
        ["a", "a/b"],
        [""],
    ],
)
def test_a_stage_holds_only_paths_inside_the_revision_that_are_its_own(paths):
    with pytest.raises(R.RevisionError):
        R.check_stage_paths(paths)


def test_good_stage_paths_are_kept_as_given():
    assert R.check_stage_paths(["annotation", "layers/edges.parquet"]) == (
        "annotation",
        "layers/edges.parquet",
    )


def test_carry_keeps_what_holds_and_drops_the_rest_to_a_fixed_point():
    records = {
        "a": {"key": "a1", "paths": ["a"], "depends": {}},
        "b": {"key": "b1", "paths": ["b"], "depends": {"a": "a1"}},
        "c": {"key": "c1", "paths": ["c"], "depends": {"b": "b1"}},
        "d": {"key": "d1", "paths": ["d"], "depends": {"t": "t1"}},
        "e": {"key": "e1", "paths": ["e"]},  # names no dependencies
        "f": {"key": "f1", "paths": ["t/f"], "depends": {}},  # inside t's
    }
    carried, dropped = R.carry(records, {"a": "a2", "t": "t1"}, ["t"])
    assert set(carried) == {"d"}
    assert "a" not in dropped  # replaced, not dropped
    assert "changed" in dropped["b"]
    assert "does not hold" in dropped["c"]
    assert "no dependencies" in dropped["e"]
    assert "overlap" in dropped["f"]


def test_derive_links_what_it_carries_and_adds_the_new(tmp_path):
    root = _root(
        tmp_path,
        {
            "support": ("s1", ("support",), {}),
            "tables": ("t1", ("tables",), {"support": "s1"}),
        },
    )
    base = R.revision_dir(root, "base")
    new = _new(
        tmp_path,
        "n1",
        paths=("annotation", "layers/edges.json"),
        depends={"tables": "t1"},
    )
    d = R.derive(root, {"annotation": new}, manifest=_manifest)
    assert R.current_revision(root) == d.revision != "base"
    assert d.added == ["annotation"] and d.carried == ["support", "tables"]
    assert d.dropped == {}
    assert d.keys == {"annotation": "n1", "support": "s1", "tables": "t1"}
    rev = R.revision_dir(root, d.revision)
    for rel in ("support/data.txt", "tables/data.txt"):
        assert (rev / rel).stat().st_ino == (base / rel).stat().st_ino
    assert (rev / "annotation" / "data.txt").is_file()
    assert (rev / "layers" / "edges.json").is_file()
    record = R.stage_record(rev, "tables")
    assert record["reused_from"] == "base" and record["depends"] == {"support": "s1"}
    added = R.stage_record(rev, "annotation")
    assert added["paths"] == ["annotation", "layers/edges.json"]
    assert added["depends"] == {"tables": "t1"}
    # The base is untouched; the source is the caller's, still there.
    assert R.stage_names(base) == {"support", "tables"}
    assert (new.source / "annotation" / "data.txt").is_file()
    assert json.loads((rev / R.MANIFEST).read_text())["base"] == "base"


def test_derive_drops_by_name_what_depended_on_a_stage_it_replaced(tmp_path):
    root = _root(
        tmp_path,
        {
            "tables": ("t1", ("tables",), {}),
            "ann": ("a1", ("ann",), {"tables": "t1"}),
            "layers": ("l1", ("layers",), {"ann": "a1"}),
            "fasta": ("f1", ("fasta",), {}),
        },
    )
    d = R.derive(
        root, {"tables": _new(tmp_path, "t2", ("tables",))}, manifest=_manifest
    )
    assert d.carried == ["fasta"]
    assert set(d.dropped) == {"ann", "layers"}
    assert "tables, which changed" in d.dropped["ann"]
    rev = R.revision_dir(root, d.revision)
    assert R.stage_names(rev) == {"tables", "fasta"}
    assert not (rev / "ann").exists() and not (rev / "layers").exists()


def test_derive_refuses_a_stage_whose_dependencies_would_not_hold(tmp_path):
    root = _root(tmp_path, {"tables": ("t1", ("tables",), {})})
    for depends in ({"tables": "t0"}, {"support": "s1"}):
        with pytest.raises(R.RevisionError, match="cannot be added"):
            R.derive(
                root,
                {"ann": _new(tmp_path, "a1", depends=depends)},
                manifest=_manifest,
            )
    assert R.list_revisions(root) == ["base"] and R.unfinished_builds(root) == []


def test_derive_refuses_a_revision_recorded_before_dependencies(tmp_path):
    root = _root(tmp_path, {"tables": ("t1", ("tables",), {})})
    path = R.revision_dir(root, "base") / R.STAGES / "tables.json"
    record = json.loads(path.read_text())
    del record["depends"]
    path.write_text(json.dumps(record))
    with pytest.raises(R.RevisionError, match="build the revision again"):
        R.derive(root, {"ann": _new(tmp_path, "a1")}, manifest=_manifest)
    assert R.list_revisions(root) == ["base"]


def test_derive_refuses_new_paths_that_collide(tmp_path):
    root = _root(tmp_path, {"tables": ("t1", ("tables",), {})})
    with pytest.raises(R.RevisionError, match="overlap"):
        R.derive(
            root,
            {
                "a": _new(tmp_path, "a1", ("shared",)),
                "b": _new(tmp_path, "b1", ("shared/b.json",)),
            },
            manifest=_manifest,
        )
    with pytest.raises(R.RevisionError, match="missing"):
        R.derive(
            root,
            {"a": R.NewStage(key="a1", source=tmp_path / "none", paths=("a",))},
            manifest=_manifest,
        )


def test_a_carried_stage_whose_paths_a_new_one_takes_is_dropped(tmp_path):
    root = _root(tmp_path, {"old": ("o1", ("shared/old",), {})})
    d = R.derive(root, {"new": _new(tmp_path, "n1", ("shared",))}, manifest=_manifest)
    assert d.carried == [] and "overlap" in d.dropped["old"]


def test_a_failed_derive_removes_its_own_build_and_nothing_else(tmp_path):
    root = _root(tmp_path, {"tables": ("t1", ("tables",), {})})
    other = R.building_dir(root, "someone-else")
    other.mkdir()

    def broken(base_dir, building, derived):
        raise RuntimeError("the manifest writer failed")

    new = _new(tmp_path, "a1")
    with pytest.raises(RuntimeError, match="manifest writer"):
        R.derive(root, {"ann": new}, manifest=broken)
    assert R.unfinished_builds(root) == [other]
    assert R.list_revisions(root) == ["base"] and R.current_revision(root) == "base"
    assert (new.source / "new" / "data.txt").is_file()
    with pytest.raises(R.RevisionError, match="no manifest"):
        R.derive(root, {"ann": new}, manifest=lambda *a: None)
    assert R.unfinished_builds(root) == [other]


def test_derive_runs_under_the_lock_and_needs_a_published_revision(tmp_path):
    root = _root(tmp_path, {"tables": ("t1", ("tables",), {})})
    with file_lock(root / R.LOCK):
        with pytest.raises(LockHeld):
            R.derive(root, {"ann": _new(tmp_path, "a1")}, manifest=_manifest)
    (root / R.CURRENT).unlink()
    with pytest.raises(R.RevisionError, match="no revision is published"):
        R.derive(root, {"ann": _new(tmp_path, "a2")}, manifest=_manifest)


def test_check_root_names_the_directory_to_the_user(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    with pytest.raises(R.RevisionError, match="which an atlas does not"):
        R.check_root(tmp_path, what="an atlas")
