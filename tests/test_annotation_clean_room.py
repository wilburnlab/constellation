"""A store publishes on its own (PR3a, plan §2.2): the clean room.

A fixture run's stores (homology of SwissProt and of a proteome, and
disorder) are copied into a fresh cache root, and then published with
``--use`` where nothing else is: an empty databases root, no mmseqs on
``PATH``, every ``CONSTELLATION_*_HOME`` unset, and neither ``pyhmmer``
nor ``metapredict`` importable. The feature table published there equals
the one published from the same stores with everything present; so do a
Pfam store and an eggNOG store, without pyhmmer, eggNOG-mapper, DIAMOND
or their data. The tool-dependent layer, ``protein_homology``, is refused there before any
work, and built once its cache entry is copied in.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pyarrow.compute as pc
import pytest
from test_annotation_provenance import PROTEOME, FakeHomology
from test_annotation_publication import OldDisorder

from constellation.annotation.databases import Database
from constellation.annotation.homology import Target, proteome_target
from constellation.annotation.run import annotate


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    base = tmp_path_factory.mktemp("clean_room_atlas")
    _demux, run = atlas_run(base)
    build_atlas(run, block_rows=16)
    return open_atlas(run / "atlas")


def _swissprot_target(tmp_path) -> Target:
    faa = tmp_path / "sp.faa"
    faa.write_text(PROTEOME)
    return Target(
        name="swissprot",
        database="swissprot@2026_04",
        fasta=faa,
        identity={"database": "swissprot", "release": "2026_04", "sha256": "ab" * 32},
        derived_root=tmp_path / "derived",
        licence="CC BY 4.0",
        attribution="UniProt",
        db=Database.__new__(Database),
    )


def _clean_room(monkeypatch, tmp_path):
    """Nothing installed: no databases, no tools, no tool homes."""
    empty = tmp_path / "empty_bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "no_databases"))
    for var in list(os.environ):
        if var.startswith("CONSTELLATION_") and var.endswith("_HOME") and var != (
            "CONSTELLATION_DATABASES_HOME"
        ):
            monkeypatch.delenv(var)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no ~/.constellation tools
    for mod in ("pyhmmer", "metapredict"):
        monkeypatch.setitem(sys.modules, mod, None)  # import fails
    # The registry also looks beside the interpreter (a conda env's bin/),
    # which PATH does not hide.
    from constellation.thirdparty import registry

    monkeypatch.setattr(registry, "interpreter_bin", lambda: None)
    # ... nor the repository's third_party/, where install scripts put tools.
    monkeypatch.setattr(registry, "_THIRD_PARTY_ROOT", tmp_path / "no_third_party")
    for tool in ("mmseqs2", "eggnog-mapper"):
        with pytest.raises(registry.ToolNotFoundError):
            registry.find(tool)


def _publish(atlas_dir, root, use):
    from constellation.sequencing.transcriptome.annotate.workflow import annotate_atlas

    return annotate_atlas(
        atlas_dir, annotators=["orf_features"], min_reads=1, cache_root=root, use=use
    )


def test_stores_publish_where_nothing_is_installed(atlas, tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.annotate.export import (
        read_features,
        read_record,
    )
    from constellation.sequencing.transcriptome.annotate.workflow import (
        proteins_in_scope,
        scope_of,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    a = open_atlas(Path(atlas.atlas_dir))
    proteins = proteins_in_scope(a, scope_of(a, 1))
    faa = tmp_path / "ref" / "protein.faa"
    faa.parent.mkdir()
    faa.write_text(PROTEOME)
    root = tmp_path / "cache"
    stand_ins = [
        FakeHomology(_swissprot_target(tmp_path)),
        FakeHomology(proteome_target(faa, "mouse@one", licence="CC0", attribution="lab")),
        OldDisorder(),
    ]
    rep = annotate(proteins, stand_ins, cache_root=root)
    use = {a.name: a.identity_key for a in rep.annotators}
    assert set(use) == {"homology.swissprot", "homology.proteome", "disorder"}

    present = tmp_path / "present"
    shutil.copytree(Path(atlas.atlas_dir), present, symlinks=True)
    _publish(present, root, use)
    want = read_features(open_atlas(present))

    clean_root = tmp_path / "clean_cache"
    for key in use.values():
        shutil.copytree(root / key, clean_root / key)
    clean = tmp_path / "clean"
    shutil.copytree(Path(atlas.atlas_dir), clean, symlinks=True)
    _clean_room(monkeypatch, tmp_path)
    with pytest.raises(ImportError):
        import pyhmmer  # noqa: F401
    assert shutil.which("mmseqs") is None

    _publish(clean, clean_root, use)
    got = read_features(open_atlas(clean))
    assert got.column_names == want.column_names
    assert got.equals(want)
    for col in ("homology.swissprot__state", "homology.proteome__state", "disorder.summary__state"):
        assert pc.any(pc.equal(got.column(col), "hit")).as_py()
    record = read_record(open_atlas(clean))
    assert set(record["used_stores"]) == set(use)
    assert record["labels"]["homology.proteome"] == (
        "mouse@one (as recorded when the store was made)"
    )


def test_a_pfam_store_and_its_summary_publish_where_nothing_is_installed(
    atlas, tmp_path, monkeypatch
):
    """Pfam's summary reads the dat file the store copied in (auxiliary),
    never the database, and never imports pyhmmer."""
    pytest.importorskip("pyhmmer")
    from test_annotation_pfam import DATA_FILES, _fixture, _write_release

    from constellation.annotation import databases as dbm
    from constellation.annotation.databases import DatabaseSpec
    from constellation.annotation.pfam import Pfam, validate_release
    from constellation.sequencing.transcriptome.annotate.export import read_features
    from constellation.sequencing.transcriptome.annotate.workflow import (
        proteins_in_scope,
        scope_of,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    up = tmp_path / "upstream"
    _write_release(up / "Pfam39.0")
    monkeypatch.setitem(
        dbm.DATABASES,
        "pfam",
        DatabaseSpec(
            name="pfam", description="test", licence="CC0", attribution="EMBL-EBI",
            current_release=lambda _t: "39.0", data_files=DATA_FILES,
            file_url=lambda r, f: (up / f"Pfam{r}" / f).as_uri(),
            validate=validate_release, pinned=True,
        ),
    )  # fmt: skip
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    db = dbm.fetch("pfam")
    a = open_atlas(Path(atlas.atlas_dir))
    proteins = proteins_in_scope(a, scope_of(a, 1))
    calmodulin = _fixture()[3]
    root = tmp_path / "cache"
    key = annotate([*proteins, calmodulin], [Pfam(database=db, cpus=1)], cache_root=root)[
        "pfam"
    ].identity_key

    present = tmp_path / "present"
    shutil.copytree(Path(atlas.atlas_dir), present, symlinks=True)
    _publish(present, root, {"pfam": key})
    want = read_features(open_atlas(present))
    assert "pfam.domains__pfam_n" in want.column_names

    clean_root = tmp_path / "clean_cache"
    shutil.copytree(root / key, clean_root / key)
    clean = tmp_path / "clean"
    shutil.copytree(Path(atlas.atlas_dir), clean, symlinks=True)
    _clean_room(monkeypatch, tmp_path)
    _publish(clean, clean_root, {"pfam": key})
    assert read_features(open_atlas(clean)).equals(want)


def test_protein_homology_is_refused_then_served_from_its_copied_entry(
    atlas, tmp_path, monkeypatch
):
    """The tool-dependent layer (plan §2.2): refused before any work where
    neither its cache entry nor mmseqs is available, and built from the entry
    once it is copied in, equal to the layer built with mmseqs present."""
    from constellation.sequencing.transcriptome.annotate import protein_homology as ph
    from constellation.sequencing.transcriptome.annotate.export import read_layer
    from constellation.sequencing.transcriptome.annotate.workflow import (
        AnnotateError,
        annotate_atlas,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    if ph.mmseqs_for_layer() is None:
        pytest.skip("mmseqs not available")

    def publish(atlas_dir, root):
        return annotate_atlas(
            atlas_dir,
            annotators=["orf_features"],
            min_reads=1,
            cache_root=root,
            optional_layers=["protein_homology"],
            threads=2,
        )

    root = tmp_path / "cache"
    present = tmp_path / "present"
    shutil.copytree(Path(atlas.atlas_dir), present, symlinks=True)
    res = publish(present, root)
    assert res.record["layers"]["protein_homology"].startswith("built (searched")
    assert res.record["layers"]["same_protein"] == "built"
    want = read_layer(open_atlas(present), "protein_homology")
    entries = [p for p in ph.cache_dir(root).iterdir() if not p.name.startswith(".")]
    assert len(entries) == 1

    clean = tmp_path / "clean"
    shutil.copytree(Path(atlas.atlas_dir), clean, symlinks=True)
    clean_root = tmp_path / "clean_cache"
    clean_root.mkdir()
    _clean_room(monkeypatch, tmp_path)
    assert ph.mmseqs_for_layer() is None
    before = open_atlas(clean).revision
    with pytest.raises(AnnotateError, match="no cache entry"):
        publish(clean, clean_root)
    assert open_atlas(clean).revision == before  # nothing was published
    assert not list(clean_root.iterdir())  # nothing was written

    shutil.copytree(entries[0], ph.cache_dir(clean_root) / entries[0].name)
    res = publish(clean, clean_root)
    assert res.record["layers"]["protein_homology"].startswith("built (from cache entry")
    assert read_layer(open_atlas(clean), "protein_homology").equals(want)



def _fake_emapper_from_upstream(tmp_path, monkeypatch) -> None:
    """A fake eggNOG-mapper giving every other query ychF's upstream seed
    and annotations, as whole outputs."""
    from test_annotation_eggnog import _FAKE_DIAMOND, OUT, _exe

    helper = tmp_path / "fake_emapper.py"
    helper.write_text(
        "import sys\nfrom pathlib import Path\n"
        "a = sys.argv[1:]\n"
        "names = [l[1:].split()[0] for l in Path(a[a.index('-i') + 1]).read_text().splitlines() if l.startswith('>')]\n"
        "out, o = Path(a[a.index('--output_dir') + 1]), a[a.index('-o') + 1]\n"
        f"up = Path({str(OUT)!r})\n"
        "for ext in ('seed_orthologs', 'annotations'):\n"
        "    lines = (up / f'upstream.emapper.{ext}').read_text().splitlines()\n"
        "    head = [l for l in lines if l.startswith('#') and 'queries scanned' not in l]\n"
        "    row = next(l for l in lines if l.startswith('1000565.METUNv1_03812'))\n"
        "    body = [n + row[row.index(chr(9)):] for n in names[::2]]\n"
        "    tail = [f'## {len(body)} queries scanned']\n"
        "    (out / f'{o}.emapper.{ext}').write_text(chr(10).join(head + body + tail) + chr(10))\n"
    )  # fmt: skip
    home = tmp_path / "emapper"
    (home / "bin").mkdir(parents=True)
    _exe(
        home / "bin" / "python",
        '#!/usr/bin/env bash\nif [ "$1" = "-c" ]; then echo 2.1.15; exit 0; fi\n'
        f'shift; exec {sys.executable} {helper} "$@"\n',
    )
    _exe(home / "bin" / "diamond", _FAKE_DIAMOND)
    (home / "bin" / "emapper.py").write_text("# fake\n")
    monkeypatch.setenv("CONSTELLATION_EGGNOG_MAPPER_HOME", str(home))



def test_an_eggnog_store_publishes_where_nothing_is_installed(atlas, tmp_path, monkeypatch):
    """Every other query is given ychF's upstream seed and annotations by
    a fake eggNOG-mapper; the store then publishes with no eggNOG-mapper,
    no DIAMOND and no eggNOG data."""
    from test_annotation_eggnog import _Db

    from constellation.annotation.eggnog import Eggnog
    from constellation.sequencing.transcriptome.annotate.export import read_features
    from constellation.sequencing.transcriptome.annotate.workflow import (
        proteins_in_scope,
        scope_of,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    _fake_emapper_from_upstream(tmp_path, monkeypatch)

    a = open_atlas(Path(atlas.atlas_dir))
    proteins = proteins_in_scope(a, scope_of(a, 1))
    root = tmp_path / "cache"
    key = annotate(proteins, [Eggnog(database=_Db(tmp_path / "db"), cpus=1)], cache_root=root)[
        "eggnog"
    ].identity_key

    present = tmp_path / "present"
    shutil.copytree(Path(atlas.atlas_dir), present, symlinks=True)
    _publish(present, root, {"eggnog": key})
    want = read_features(open_atlas(present))
    assert pc.any(pc.equal(want.column("eggnog.function__state"), "hit")).as_py()
    assert "ychF" in want.column("eggnog.name__preferred_name").to_pylist()

    clean_root = tmp_path / "clean_cache"
    shutil.copytree(root / key, clean_root / key)
    clean = tmp_path / "clean"
    shutil.copytree(Path(atlas.atlas_dir), clean, symlinks=True)
    _clean_room(monkeypatch, tmp_path)
    _publish(clean, clean_root, {"eggnog": key})
    assert read_features(open_atlas(clean)).equals(want)


def test_a_fresh_multi_set_annotator_is_read_and_summarized_once(atlas, tmp_path, monkeypatch):
    """Publishing a store the run has just made reads it in one snapshot and
    summarizes it once, however many feature sets it has, and publishes what
    --use publishes from the same store (review of PR3a, 2026-12-12)."""
    from test_annotation_eggnog import _Db

    from constellation.annotation import databases as dbm
    from constellation.annotation.store import Store
    from constellation.sequencing.transcriptome.annotate import features as ft
    from constellation.sequencing.transcriptome.annotate.export import read_features
    from constellation.sequencing.transcriptome.annotate.workflow import annotate_atlas
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    _fake_emapper_from_upstream(tmp_path, monkeypatch)
    db = _Db(tmp_path / "db")
    real_open = dbm.open_database
    monkeypatch.setattr(
        dbm, "open_database", lambda name, *a, **k: db if name == "eggnog" else real_open(name, *a, **k)
    )
    calls = {"snapshot": [], "summary": []}
    real_snapshot, real_summary = Store.snapshot, ft._summary

    def snapshot(self, *a, **k):
        calls["snapshot"].append(self.key)
        return real_snapshot(self, *a, **k)

    def summary(cls, store, *a, **k):
        calls["summary"].append(store.key)
        return real_summary(cls, store, *a, **k)

    monkeypatch.setattr(Store, "snapshot", snapshot)
    monkeypatch.setattr(ft, "_summary", summary)
    root = tmp_path / "cache"
    fresh = tmp_path / "fresh"
    shutil.copytree(Path(atlas.atlas_dir), fresh, symlinks=True)
    annotate_atlas(fresh, annotators=["orf_features", "eggnog"], min_reads=1, cache_root=root)
    assert len(calls["snapshot"]) == 1 and len(calls["summary"]) == 1, calls
    key = calls["snapshot"][0]

    calls = {"snapshot": [], "summary": []}
    used = tmp_path / "used"
    shutil.copytree(Path(atlas.atlas_dir), used, symlinks=True)
    _publish(used, root, {"eggnog": key})
    assert calls["snapshot"] == [key] and calls["summary"] == [key]
    assert read_features(open_atlas(fresh)).equals(read_features(open_atlas(used)))
