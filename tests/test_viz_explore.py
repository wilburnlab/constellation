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
