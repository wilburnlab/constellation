"""Sample metadata: the TSV, the bundle, and the atlas's preservation rule
(docs/plans/explore-v2.md §3.2, P1)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from constellation.sequencing.samples import (  # noqa: E402
    SampleMetadataError,
    Samples,
    load_samples,
    read_sample_metadata,
    samples_digest,
    save_samples,
)


def _samples(names=("WT_1", "WT 2 (rep)", "KO-1", "KI_α")) -> Samples:
    return Samples.from_records(
        [{"sample_id": i, "sample_name": n} for i, n in enumerate(names)],
        [{"sample_id": i, "acquisition_id": 0, "barcode_id": i + 1} for i in range(len(names))],
    )


def _tsv(tmp_path: Path, text: str, name: str = "meta.tsv") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


GOOD = (
    "sample_name\tgenotype:category\tage:int\tdose:float\tmale:bool\tnote\n"
    "WT_1\tWT\t10\t0.5\ttrue\tfirst\n"
    "WT 2 (rep)\tWT\t\t1e-3\tno\t\n"
    "KO-1\tKO\t12\t2\t1\tthird, \"quoted\"\n"
    "KI_α\t\t9\t-1.5\tF\tα\n"
)


def test_a_tsv_is_read_by_its_declared_types(tmp_path) -> None:
    s = _samples()
    md = read_sample_metadata(_tsv(tmp_path, GOOD), s)
    t = md.table
    assert t.column_names == ["sample_id", "genotype", "age", "dose", "male", "note"]
    assert t.schema.field("age").type == pa.int64()
    assert t.schema.field("dose").type == pa.float64()
    assert t.schema.field("male").type == pa.bool_()
    assert t.column("sample_id").to_pylist() == [0, 1, 2, 3]
    assert t.column("genotype").to_pylist() == ["WT", "WT", "KO", None]
    assert t.column("age").to_pylist() == [10, None, 12, 9]
    assert t.column("male").to_pylist() == [True, False, True, False]
    assert t.column("note").to_pylist() == ["first", None, 'third, "quoted"', "α"]
    assert md.types == {
        "genotype": "category", "age": "int", "dose": "float", "male": "bool", "note": "string"
    }
    assert md.levels == {"genotype": ["WT", "KO"]}
    assert md.base_digest == samples_digest(s)
    assert len(md.source["sha256"]) == 64


@pytest.mark.parametrize(
    "text, want",
    [
        ("name\tx\nWT_1\t1\n", "first column must be sample_name"),
        ("sample_name\tage:int\nWT_1\tten\n", "row 2, column 'age': 'ten' is not an int"),
        ("sample_name\tx:float\nWT_1\tnan\n", "not a finite float"),
        ("sample_name\tx:bool\nWT_1\tmaybe\n", "is not a bool"),
        ("sample_name\tx\nnobody\t1\n", "row 2: 'nobody' is not a sample"),
        ("sample_name\tx\nWT_1\t1\nWT_1\t2\n", "row 3: 'WT_1' is given twice"),
        ("sample_name\tsample_id\n", "'sample_id' is reserved"),
        ("sample_name\t2bad\n", "names are letters"),
        ("sample_name\tx:date\n", "type 'date' is not one of"),
        ("sample_name\tx\tx\n", "'x' is given twice"),
        ("sample_name\tx\nWT_1\t1\t2\n", "row 2: 3 cells"),
    ],
)
def test_a_bad_tsv_is_refused_naming_where(tmp_path, text, want) -> None:
    with pytest.raises(SampleMetadataError, match=want.replace("(", r"\(").replace(")", r"\)")):
        read_sample_metadata(_tsv(tmp_path, text), _samples())


def test_every_sample_must_have_a_row(tmp_path) -> None:
    with pytest.raises(SampleMetadataError, match="no row for 3 sample"):
        read_sample_metadata(_tsv(tmp_path, "sample_name\tx\nWT_1\t1\n"), _samples())


def test_more_than_64_columns_are_refused(tmp_path) -> None:
    header = "sample_name\t" + "\t".join(f"c{i}" for i in range(65)) + "\n"
    with pytest.raises(SampleMetadataError, match="65 columns; at most 64"):
        read_sample_metadata(_tsv(tmp_path, header), _samples())


def test_metadata_round_trips_through_the_bundle_and_is_held_to_its_samples(tmp_path) -> None:
    s = _samples()
    md = read_sample_metadata(_tsv(tmp_path, GOOD), s)
    save_samples(s.with_metadata(md), tmp_path / "b")
    back = load_samples(tmp_path / "b")
    assert back.metadata is not None
    assert back.metadata.table.equals(md.table)
    assert back.metadata.record() == md.record()
    assert "metadata" in json.loads((tmp_path / "b" / "manifest.json").read_text())["tables"]
    # The same metadata on other samples is refused, whether given or loaded.
    other = _samples(("WT_1", "WT 2 (rep)", "KO-1", "KO-2"))
    with pytest.raises(SampleMetadataError, match="checked against other samples"):
        other.with_metadata(md)
    save_samples(other, tmp_path / "c")
    shutil.copy(tmp_path / "b" / "metadata.parquet", tmp_path / "c")
    shutil.copy(tmp_path / "b" / "metadata.json", tmp_path / "c")
    with pytest.raises(SampleMetadataError):
        load_samples(tmp_path / "c")
    # Saved again without metadata, the files go.
    save_samples(back.with_metadata(None), tmp_path / "b")
    assert load_samples(tmp_path / "b").metadata is None
    assert not (tmp_path / "b" / "metadata.json").exists()


def test_the_digest_is_of_the_mapping_not_the_files(tmp_path) -> None:
    a = _samples()
    b = Samples.from_records(
        [{"sample_id": i, "sample_name": n} for i, n in reversed(list(enumerate(a.samples.column("sample_name").to_pylist())))],
        [{"sample_id": i, "acquisition_id": 0, "barcode_id": i + 1} for i in reversed(range(4))],
    )
    assert samples_digest(a) == samples_digest(b)
    c = Samples.from_records(
        [{"sample_id": i, "sample_name": n} for i, n in enumerate(a.samples.column("sample_name").to_pylist())],
        [{"sample_id": i, "acquisition_id": 0, "barcode_id": 4 - i} for i in range(4)],
    )
    assert samples_digest(a) != samples_digest(c)


# ── the build's rule (stage_samples) ─────────────────────────────────


def _revision_with(tmp_path: Path, samples: Samples, name: str) -> Path:
    rev = tmp_path / name
    save_samples(samples, rev / "samples")
    return rev


def test_stage_samples_follows_the_preservation_rule(tmp_path) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        samples_inputs,
        stage_samples,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )
    from constellation.core.stages import stage_key

    s = _samples()
    save_samples(s, tmp_path / "demux" / "samples")
    found = tmp_path / "demux" / "samples"
    tsv = _tsv(tmp_path, GOOD)

    def key(path):
        return stage_key(**samples_inputs(path))

    # Nothing asked and nothing held: the demultiplexing's bundle as it is.
    assert stage_samples(found, None, None, tmp_path / "s0") == found
    # A TSV: the bundle plus the metadata.
    attached = stage_samples(found, None, tsv, tmp_path / "s1")
    assert load_samples(attached).metadata.table.num_rows == 4
    # A rebuild of that revision, nothing asked: the metadata kept, and the
    # bundle byte for byte what it was (the same key: nothing is rebuilt).
    current = tmp_path / "rev1"
    shutil.copytree(attached, current / "samples")
    kept = stage_samples(found, current, None, tmp_path / "s2")
    assert key(kept) == key(attached)
    # --no-sample-metadata: the samples without it.
    bare = stage_samples(found, current, False, tmp_path / "s3")
    assert load_samples(bare).metadata is None and key(bare) == key(found)
    # The demultiplexing's samples changed: the build stops, naming it.
    other = _samples(("WT_1", "WT 2 (rep)", "KO-1", "KO-2"))
    save_samples(other, tmp_path / "demux2" / "samples")
    with pytest.raises(AtlasBuildError, match="not the ones the current revision's sample metadata"):
        stage_samples(tmp_path / "demux2" / "samples", current, None, tmp_path / "s4")
    # ... and a TSV for the new samples is what moves it on.
    with pytest.raises(AtlasBuildError, match="'KI_α' is not a sample"):
        stage_samples(tmp_path / "demux2" / "samples", current, tsv, tmp_path / "s5")
    # A demultiplexing bundle that carries metadata is used as it is.
    save_samples(s.with_metadata(read_sample_metadata(tsv, s)), tmp_path / "demux3" / "samples")
    assert stage_samples(tmp_path / "demux3" / "samples", current, None, tmp_path / "s6") == (
        tmp_path / "demux3" / "samples"
    )
    # Not found, nothing asked: the current revision's is carried (None).
    assert stage_samples(None, current, None, tmp_path / "s7") is None
    # Not found, a TSV: attached to the current revision's samples.
    on_current = stage_samples(None, current, tsv, tmp_path / "s8")
    assert load_samples(on_current).metadata is not None
    with pytest.raises(AtlasBuildError, match="no samples to attach it to"):
        stage_samples(None, None, tsv, tmp_path / "s9")


def test_the_same_tsv_over_two_mappings_gives_two_stage_keys(tmp_path) -> None:
    from constellation.core.stages import stage_key
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        samples_inputs,
        stage_samples,
    )

    tsv = _tsv(tmp_path, GOOD)
    a = _samples()
    b = Samples.from_records(
        a.samples.to_pylist(),
        [{"sample_id": i, "acquisition_id": 1, "barcode_id": i + 1} for i in range(4)],
    )
    save_samples(a, tmp_path / "a")
    save_samples(b, tmp_path / "b")
    ka = stage_key(**samples_inputs(stage_samples(tmp_path / "a", None, tsv, tmp_path / "sa")))
    kb = stage_key(**samples_inputs(stage_samples(tmp_path / "b", None, tsv, tmp_path / "sb")))
    assert ka != kb


# ── the atlas, end to end ────────────────────────────────────────────


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from _atlas_fixtures import atlas_run

    base = tmp_path_factory.mktemp("meta_run")
    demux, run_dir = atlas_run(base)
    save_samples(_samples(("A", "B", "C")), demux / "samples")
    return demux, run_dir


def test_metadata_is_attached_kept_and_never_misattached_by_the_atlas(run, tmp_path) -> None:
    from constellation.sequencing.transcriptome.atlas.read import (
        atlas_sample_bundle,
        atlas_samples,
        open_atlas,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )

    demux, run_dir = run
    copy = tmp_path / "em"
    shutil.copytree(run_dir, copy)
    tsv = _tsv(tmp_path, "sample_name\tgenotype:category\nA\tWT\nB\tKO\nC\t\n")
    first = build_atlas(copy, demux_dir=demux)
    assert atlas_sample_bundle(open_atlas(copy)).metadata is None
    second = build_atlas(copy, demux_dir=demux, sample_metadata=tsv)
    assert second.built and second.revision != first.revision
    # Every other stage is linked from the revision before.
    assert set(second.manifest.reused) >= {"support", "tables"}
    bundle = atlas_sample_bundle(open_atlas(copy))
    assert bundle.metadata.table.column("genotype").to_pylist() == ["WT", "KO", None]
    assert atlas_samples(open_atlas(copy)) == {0: "A", 1: "B", 2: "C"}
    # A rebuild asking nothing keeps it: up to date.
    third = build_atlas(copy, demux_dir=demux)
    assert not third.built and third.revision == second.revision
    # The samples change under it: the build stops and publishes nothing.
    save_samples(_samples(("A", "B", "D")), demux / "samples")
    try:
        with pytest.raises(AtlasBuildError, match="--no-sample-metadata"):
            build_atlas(copy, demux_dir=demux)
        assert open_atlas(copy).revision == second.revision
        fourth = build_atlas(copy, demux_dir=demux, sample_metadata=False)
        assert atlas_sample_bundle(open_atlas(copy)).metadata is None
        assert fourth.revision != second.revision
    finally:
        save_samples(_samples(("A", "B", "C")), demux / "samples")
