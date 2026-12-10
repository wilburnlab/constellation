"""Stage ownership (PR3.0 P2, docs/plans/transcriptome-atlas.md §8): each
kind of annotation result in a stage of its own, so a protein export never
touches genome results, a remap or a new reference annotation drops what
was computed from the old one, the order of publication does not matter,
and the read API reads across stages as one table."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _annotation_stage_fixtures import (  # noqa: E402
    annotation_content,
    genome_content,
    genome_features_content,
    grouping_content,
)

from constellation.core import revisions as R  # noqa: E402
from constellation.sequencing.transcriptome.annotate import export as E  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    base = tmp_path_factory.mktemp("stages")
    _demux, run = atlas_run(base)
    build_atlas(run, block_rows=16)
    return run / "atlas"


@pytest.fixture
def atlas_dir(built, tmp_path):
    copy = tmp_path / "atlas"
    shutil.copytree(built, copy, symlinks=True)
    return copy


def opened(path):
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    return open_atlas(path)


def publish(path, *contents):
    return E.publish_stages(opened(path), list(contents))


def stage_files(path) -> dict[str, dict[str, str]]:
    """Each annotation stage's files and their bytes' digest, by stage."""
    import hashlib

    a = opened(path)
    out = {}
    for s in E.annotation_stages(a):
        d = Path(a.path) / s
        out[s] = {
            str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*"))
            if p.is_file()
        }
    return out


def test_a_protein_export_never_touches_genome_results(atlas_dir, tmp_path):
    a = opened(atlas_dir)
    publish(atlas_dir, genome_content(a, tmp_path / "g"))
    publish(atlas_dir, genome_features_content(opened(atlas_dir)))
    before = opened(atlas_dir).manifest.stages
    publish(atlas_dir, annotation_content(opened(atlas_dir), tag="b"))
    after = opened(atlas_dir).manifest.stages
    assert after["genome"] == before["genome"]
    assert after["genome_features"] == before["genome_features"]
    assert after["annotation"] != before.get("annotation")
    ft = E.read_features(opened(atlas_dir))
    assert {"prot__value", "genome__category"} <= set(ft.column_names)


def test_a_remap_drops_what_the_old_mapping_made(atlas_dir, tmp_path):
    a = opened(atlas_dir)
    publish(
        atlas_dir,
        annotation_content(a),
        genome_content(a, tmp_path / "g"),
        genome_features_content(a),
        grouping_content(a, "loci", ("genome_features",)),
    )
    assert {"genome", "genome_features", "grouping-loci"} <= set(
        opened(atlas_dir).manifest.stages
    )
    # Another genome: genome_features and the grouping over its layer go.
    d = publish(
        atlas_dir,
        genome_content(opened(atlas_dir), tmp_path / "g2", genome_sha256="h" * 64),
    )
    assert set(d.dropped) == {"genome_features", "grouping-loci"}
    after = opened(atlas_dir)
    assert "genome_features" not in after.manifest.stages
    assert "genome__category" not in E.read_features(after).column_names
    assert "dropped" in after.manifest.notes["genome_features"]
    # The verb rebuilds genome_features in the same revision as the remap.
    d = publish(
        atlas_dir,
        genome_content(opened(atlas_dir), tmp_path / "g3", genome_sha256="i" * 64),
        genome_features_content(opened(atlas_dir)),
    )
    assert (
        R.stage_record(Path(opened(atlas_dir).path), "genome_features")["depends"][
            "genome"
        ]
        == d.keys["genome"]
    )


def test_a_new_reference_annotation_alone_rebuilds_the_categories(atlas_dir, tmp_path):
    a = opened(atlas_dir)
    publish(atlas_dir, genome_content(a, tmp_path / "g"), genome_features_content(a))
    first = opened(atlas_dir).manifest.stages
    publish(
        atlas_dir,
        genome_features_content(opened(atlas_dir), annotation_sha256="s" * 64),
    )
    second = opened(atlas_dir).manifest.stages
    assert second["genome"] == first["genome"]
    assert second["genome_features"] != first["genome_features"]
    publish(atlas_dir, genome_features_content(opened(atlas_dir), classifier=2))
    assert (
        opened(atlas_dir).manifest.stages["genome_features"]
        != second["genome_features"]
    )


def test_the_order_of_publication_does_not_matter(built, tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    shutil.copytree(built, one, symlinks=True)
    shutil.copytree(built, two, symlinks=True)

    publish(one, annotation_content(opened(one)))
    publish(
        one,
        genome_content(opened(one), tmp_path / "g1"),
        genome_features_content(opened(one)),
    )

    publish(
        two,
        genome_content(opened(two), tmp_path / "g2"),
        genome_features_content(opened(two)),
    )
    publish(two, annotation_content(opened(two)))

    # Byte for byte: the revision each was published from is in the
    # manifest's inputs, never in a stage's files.
    assert stage_files(one) == stage_files(two)
    assert {
        s: k for s, k in opened(one).manifest.stages.items() if E.is_annotation_stage(s)
    } == {
        s: k for s, k in opened(two).manifest.stages.items() if E.is_annotation_stage(s)
    }


def test_the_read_api_reads_across_stages(atlas_dir, tmp_path):
    a = opened(atlas_dir)
    publish(
        atlas_dir,
        annotation_content(a),
        genome_content(a, tmp_path / "g"),
        genome_features_content(a),
    )
    a = opened(atlas_dir)
    assert E.annotation_stages(a) == ["annotation", "genome", "genome_features"]
    ft = E.read_features(a)
    assert ft.column_names == ["cluster_id", "prot__value", "genome__category"]
    assert (
        ft.column("cluster_id").to_pylist() == a.index.column("cluster_id").to_pylist()
    )
    some = E.read_features(a, ["genome__category", "prot__value"])
    assert some.column_names == ["cluster_id", "genome__category", "prot__value"]
    with pytest.raises(KeyError, match="nope"):
        E.read_features(a, ["nope"])
    descs = E.read_feature_descriptors(a)
    assert {d["column"]: d["stage"] for d in descs["descriptors"]} == {
        "prot__value": "annotation",
        "genome__category": "genome_features",
    }
    assert set(descs["reports"]) == {"annotation", "genome_features"}
    layers = E.read_layer_descriptors(a)
    assert {n: d["stage"] for n, d in layers.items()} == {
        "test_protein_pairs": "annotation",
        "test_same_locus": "genome_features",
    }
    assert E.read_layer(a, "test_same_locus").num_rows > 0
    assert E.read_record(a, "genome")["genome_sha256"] == "g" * 64
    assert pq.read_table(Path(a.path) / "genome" / "alignments.parquet").num_rows


def test_a_revision_from_before_reads_as_before(atlas_dir):
    a = opened(atlas_dir)
    E.export_annotation(a, annotation_content(a).features, [], {"annotators": []})
    a = opened(atlas_dir)
    assert E.annotation_stages(a) == ["annotation"]
    assert E.read_features(a).column_names == ["cluster_id", "prot__value"]
    assert E.read_record(a)["annotators"] == []
    # The descriptor readers answer as they did before stages, and more.
    stored = json.loads((Path(a.path) / "annotation" / "features.json").read_text())
    descs = E.read_feature_descriptors(a)
    assert descs["report"] == stored["report"]
    assert [
        {k: v for k, v in d.items() if k != "stage"} for d in descs["descriptors"]
    ] == stored["descriptors"]


def test_a_column_or_layer_in_two_stages_is_refused(atlas_dir, tmp_path):
    from dataclasses import replace

    a = opened(atlas_dir)
    publish(atlas_dir, annotation_content(a))
    rev = opened(atlas_dir).revision
    clash = genome_features_content(a)
    ann = annotation_content(a)
    with pytest.raises(E.ExportError, match="column 'prot__value'"):
        publish(
            atlas_dir,
            genome_content(a, tmp_path / "g"),
            replace(clash, features=ann.features),
        )
    with pytest.raises(E.ExportError, match="layer 'test_protein_pairs'"):
        publish(
            atlas_dir,
            genome_content(a, tmp_path / "g"),
            replace(clash, layers=list(ann.layers)),
        )
    assert opened(atlas_dir).revision == rev  # nothing published
    assert not [
        p for p in Path(atlas_dir).iterdir() if p.name.startswith(".annotation-staging")
    ]


def test_stage_names_and_dependencies_are_checked():
    with pytest.raises(E.ExportError, match="not a stage"):
        E.StageContent("tables")
    with pytest.raises(E.ExportError, match="cannot name a grouping"):
        E.grouping_stage("a/b")
    with pytest.raises(E.ExportError, match="names the stages it reads"):
        E.StageContent("grouping-x")
    with pytest.raises(E.ExportError, match="depends on"):
        E.StageContent("genome", depends=("support",))
    with pytest.raises(E.ExportError, match="path the export writes"):
        E.StageContent("genome", files={"features.parquet": Path("x")})
    with pytest.raises(E.ExportError, match="not a path under"):
        E.StageContent("genome", files={"../x": Path("x")})
    assert E.grouping_stage("loci_v2") == "grouping-loci_v2"


def test_a_stage_whose_dependency_is_missing_is_refused(atlas_dir):
    with pytest.raises(E.ExportError, match=r"no \['genome'\] stage"):
        publish(atlas_dir, genome_features_content(opened(atlas_dir)))
