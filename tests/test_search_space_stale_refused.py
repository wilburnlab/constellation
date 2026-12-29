"""Every reader of a search space refuses one older code made (PI,
2026-12-28: "require fresh search spaces everywhere, its cleaner";
ladder-evidence §2 decision 124). Until then each warned (and some said
nothing): a space of an older layout or mode revision was predicted,
subset, made into targets and families, and searched."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet  # noqa: F401  (pa.parquet)
import pytest

from constellation.massspec.library import load_library, save_library
from constellation.massspec.library.search_space import (
    SEARCH_SPACE_LAYOUT,
    SEARCH_SPACE_METADATA_KEY,
    SearchSpaceSettings,
    build_search_space,
)


def _space(tmp_path: Path):
    fasta = tmp_path / "p.fa"
    fasta.write_text(">P1\nMPEPTIDEKAAGRLLKSTEKVALYIAR\n>P2\nGGLLSPEPTIDEKWWR\n")
    return build_search_space([fasta], SearchSpaceSettings())


def _record(lib, layout):
    record = dict(lib.metadata[SEARCH_SPACE_METADATA_KEY])
    record["layout"] = layout
    return record


def _stale(lib):
    """``lib`` as the code before the I/L decoy classes (layout 3) wrote it."""
    return lib.with_metadata({SEARCH_SPACE_METADATA_KEY: _record(lib, SEARCH_SPACE_LAYOUT - 1)})


def _stale_on_disk(lib, path: Path) -> Path:
    save_library(lib, path, format="parquet_dir")
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["metadata"][SEARCH_SPACE_METADATA_KEY]["layout"] = SEARCH_SPACE_LAYOUT - 1
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def _use(consumer: str, lib, tmp_path: Path, *, stale: bool):
    """Hand ``lib`` (current) or its stale twin to ``consumer``."""
    tmp_path.mkdir(exist_ok=True)
    space = _stale(lib) if stale else lib
    if consumer == "load_library":
        path = _stale_on_disk(lib, tmp_path / "s") if stale else tmp_path / "s"
        if not stale:
            save_library(lib, path, format="parquet_dir")
        return load_library(path)
    if consumer == "save_library":
        return save_library(space, tmp_path / "out", format="parquet_dir")
    if consumer == "subset_proteins":
        return space.subset_proteins(space.proteins.column("protein_id").to_pylist()[:1])
    if consumer == "subset_precursors":
        return space.subset_precursors(space.precursors.column("precursor_id").to_pylist()[:3])
    if consumer == "with_content_ids":
        from constellation.massspec.library.ids import with_content_ids

        return with_content_ids(space)
    if consumer == "peptide_families":
        from constellation.massspec.library.families import peptide_families

        return peptide_families(space)
    if consumer == "targets_from_library":
        from constellation.massspec.quant.targets import targets_from_library

        return targets_from_library(space)
    if consumer == "load_targets":  # `chromatogram extract --targets DIR`
        from constellation.massspec.quant.targets import load_targets

        path = _stale_on_disk(lib, tmp_path / "t") if stale else tmp_path / "t"
        if not stale:
            save_library(lib, path, format="parquet_dir")
        return load_targets(path)
    if consumer == "compile_queries":  # targets saved, read in a later process
        from constellation.massspec.library.search_space import SEARCH_SPACE_PROVENANCE_KEY
        from constellation.massspec.quant.targets import targets_from_library
        from constellation.massspec.sweep.queries import compile_queries

        targets = targets_from_library(lib)
        if stale:
            record = json.loads(targets.schema.metadata[SEARCH_SPACE_PROVENANCE_KEY.encode()])
            record["layout"] = SEARCH_SPACE_LAYOUT - 1
            meta = {**targets.schema.metadata, SEARCH_SPACE_PROVENANCE_KEY.encode(): json.dumps(record).encode()}
            targets = targets.replace_schema_metadata(meta)
        pa.parquet.write_table(targets, tmp_path / "targets.parquet")
        return compile_queries(pa.parquet.read_table(tmp_path / "targets.parquet"), levels=[1])
    if consumer == "fragment_library":  # `chromatogram extract --fragment-library DIR`
        from constellation.massspec.library.fragment_abundance import LibraryFragments

        path = _stale_on_disk(lib, tmp_path / "f") if stale else tmp_path / "f"
        if not stale:
            save_library(lib, path, format="parquet_dir")
        try:
            return LibraryFragments.from_directory(path)
        except ValueError as exc:
            if not stale and ("no fragment" in str(exc) or "is empty" in str(exc)):
                return None  # a search space holds no fragments: past the check
            raise
    if consumer == "predict_onto":
        from constellation.massspec.library.prediction.run import predict_onto
        from test_library_prediction import FakePredictor

        return predict_onto(space, {"retention_time": FakePredictor("retention_time")})
    raise AssertionError(consumer)


CONSUMERS = [
    "load_library",
    "save_library",
    "subset_proteins",
    "subset_precursors",
    "with_content_ids",
    "peptide_families",
    "targets_from_library",
    "load_targets",
    "compile_queries",
    "fragment_library",
    "predict_onto",
]


@pytest.mark.parametrize("consumer", CONSUMERS)
def test_every_reader_refuses_a_stale_search_space(tmp_path, consumer):
    from constellation.massspec.library import search_space

    # (a getattr, so that on the code before the test fails on what it does)
    StaleSearchSpaceError = getattr(search_space, "StaleSearchSpaceError", ValueError)  # noqa: N806
    lib = _space(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # a warning is not a refusal
        with pytest.raises(StaleSearchSpaceError, match=r"rebuild it"):
            _use(consumer, lib, tmp_path / "stale", stale=True)


@pytest.mark.parametrize("consumer", CONSUMERS)
def test_a_current_search_space_passes_every_reader(tmp_path, consumer):
    lib = _space(tmp_path)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _use(consumer, lib, tmp_path / "current", stale=False)
    assert not [w for w in seen if "search space" in str(w.message)]


def test_allow_stale_reads_a_stale_space_for_inspection_only(tmp_path):
    from constellation.massspec.library.search_space import StaleSearchSpaceError

    lib = _space(tmp_path)
    path = _stale_on_disk(lib, tmp_path / "s")
    with pytest.warns(UserWarning, match="has layout 3"):
        old = load_library(path, allow_stale=True)
    assert old.precursors.equals(lib.precursors)
    with pytest.raises(StaleSearchSpaceError):  # and every use of it refuses it again
        old.subset_proteins(old.proteins.column("protein_id").to_pylist()[:1])


def test_a_library_that_is_no_search_space_is_not_judged(tmp_path):
    from dataclasses import replace

    from constellation.massspec.library.search_space import check_search_space_layout

    lib = _space(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_search_space_layout(replace(lib, metadata_extras={}))
        check_search_space_layout({})
