"""Explore v2 over HTTP on the synthetic atlas (docs/plans/explore-v2.md)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pyarrow as pa
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

sys.path.insert(0, str(Path(__file__).parent))
from _explore_fixtures import SAMPLES, explore_atlas, write_samples_bundle  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from constellation.viz.modalities.transcriptome import cache  # noqa: E402
from constellation.viz.server.app import create_app  # noqa: E402
from constellation.viz.server.session import derive_source_id  # noqa: E402


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    return explore_atlas(tmp_path_factory.mktemp("explore"))


@pytest.fixture
def client() -> TestClient:
    cache.clear_all()
    return TestClient(create_app({}))


def _open(client: TestClient, path: Path, **extra) -> str:
    body = {
        "modality": "transcriptome",
        "sources": [{"path": str(path), "kind": "atlas", **extra}],
    }
    r = client.post("/api/sessions/open", json=body)
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def _base(sid: str, path: Path) -> str:
    key = derive_source_id(path.resolve(), "atlas")
    return f"/api/transcriptome/sessions/{sid}/runs/{key}"


def _arrow(response) -> pa.Table:
    assert response.status_code == 200, response.text
    return pa.ipc.open_stream(io.BytesIO(response.content)).read_all()


# ── samples (§3.2) ────────────────────────────────────────────────────


def test_the_atlas_names_its_samples_and_a_demux_dir_only_fills_gaps(client, atlas, tmp_path) -> None:
    sid = _open(client, atlas.atlas_dir)
    manifest = client.get(f"/api/sessions/{sid}/manifest").json()
    assert manifest["runs"][0]["samples"] == {str(k): v for k, v in SAMPLES.items()}
    # A demultiplexing that names sample 0 otherwise, and one sample more.
    names = {**SAMPLES, 0: "renamed", 9: "extra"}
    write_samples_bundle(tmp_path / "samples", names)
    sid = _open(client, atlas.atlas_dir, demux_dir=str(tmp_path))
    manifest = client.get(f"/api/sessions/{sid}/manifest").json()
    samples = manifest["runs"][0]["samples"]
    assert samples["0"] == "WT_1" and samples["9"] == "extra"
    assert any("otherwise than the atlas" in w and "'renamed'" in w for w in manifest["warnings"])


# ── identities and the catalogue (§3.1, §3.3.1) ───────────────────────


def test_the_catalogue_names_every_column_by_role_and_id(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    got = client.get(f"{_base(sid, atlas.atlas_dir)}/columns").json()
    assert got["revision"] == atlas.revision and got["semantics"] == 1
    assert len(got["population"]) == 32 and got["n_rows"] == 60
    caps = got["capabilities"]
    assert caps["features"] and caps["metadata"] and caps["quantities"] and caps["fasta"]
    assert set(caps["layers"]) >= {"same_gene", "contained"}
    cols = {c["id"]: c for c in got["columns"]}
    assert cols["index.n_reads"]["role"] == "index" and cols["index.n_reads"]["units"] == "reads"
    assert not cols["index.consensus_digest"]["sortable"]
    ident = cols["feature.annotation.homology.swissprot__identity"]
    assert ident["role"] == "feature_value" and ident["licence"] == "CC BY 4.0"
    assert ident["state_column"] == "feature.annotation.homology.swissprot__state"
    assert ident["aliases"] == ["homology.swissprot__identity"]
    state = cols["feature.annotation.homology.swissprot__state"]
    assert state["role"] == "feature_state"
    assert state["levels"] == ["hit", "no_hit", "refused", "failed", "not_in_scope"]
    assert cols["feature.annotation.orf__reason"]["role"] == "feature_reason"
    assert cols["feature.annotation.orf__completeness"]["levels"][0] == "complete"
    # Quantities: per sample, by name in the label only; per level.
    assert cols["quant.sample.1.count"]["label"] == "WT 2 (rep) · count"
    assert cols["quant.sample.5.cpm"]["type"] == "float"
    assert cols["quant.level.genotype.0.count"]["label"] == "genotype = WT · count"
    assert "quant.missing.genotype.fraction" in cols and "quant.unassigned.count" in cols
    # No column id holds a sample name or level.
    assert not any(" " in c or "(" in c or "α" in c for c in cols)


def test_the_population_follows_the_clusters_not_the_revision(client, tmp_path) -> None:
    from constellation.sequencing.transcriptome.annotate.export import (
        StageContent,
        publish_stages,
    )
    from constellation.sequencing.transcriptome.atlas.read import atlas_population, open_atlas

    a = explore_atlas(tmp_path / "a")
    before = atlas_population(open_atlas(a.atlas_dir))
    # A revision that adds a stage keeps the clusters, and the population.
    publish_stages(
        open_atlas(a.atlas_dir),
        [StageContent("genome", files={}, record={"t": 1}, inputs={"t": 1})],
    )
    later = open_atlas(a.atlas_dir)
    assert later.revision != a.revision
    assert atlas_population(later) == before
    # The run finalized again: the same ids, other clusters.
    explore_atlas(tmp_path / "a", twin_of=a)
    assert atlas_population(open_atlas(a.atlas_dir)) != before


def test_quantity_columns_read_through_the_catalogue(atlas) -> None:
    from _explore_fixtures import BIG_COUNT

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.viz.modalities.transcriptome.explore.atlas import AtlasExplore

    ex = AtlasExplore(open_atlas(atlas.atlas_dir))
    cat = ex.catalogue
    count0 = ex.read(cat["quant.sample.0.count"])
    assert count0[0].as_py() == BIG_COUNT and count0.type == pa.int64()
    assert ex.read(cat["quant.sample.5.cpm"]).null_count == 60  # no reads at all
    wt = ex.read(cat["quant.level.genotype.0.count"]).to_pylist()
    assert wt[0] == BIG_COUNT + ex.read(cat["quant.sample.1.count"])[0].as_py()
    state = ex.read(cat["feature.annotation.orf__state"])
    assert pa.types.is_dictionary(state.type)
    assert ex.read(cat.resolve("n_reads")).to_pylist()[0] == 500
