"""The transcriptome modality over HTTP, on real EM runs of the evidence
fixture (``_em_fixtures.three_gene_panel``: ORF seeding, native E-step, no
minimap2) — one round, whose final merge rebuilds a survivor and whose gene
C template splits."""

from __future__ import annotations

import asyncio
import io
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

sys.path.insert(0, str(Path(__file__).parent))
from _em_fixtures import three_gene_panel  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import (  # noqa: E402
    EmParams,
    run_em,
)
from constellation.viz.modalities.transcriptome import cache  # noqa: E402
from constellation.viz.server.app import create_app  # noqa: E402
from constellation.viz.server.session import derive_source_id  # noqa: E402


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("tx_viz")
    demux = three_gene_panel(base)
    out = base / "em"
    run_em(
        demux,
        out,
        params=EmParams(
            rounds=1,
            threads=1,
            mstep_workers=1,
            max_window_length=None,
            min_aa_length=30,
            estep_aligner="native",
        ),
        report=False,
    )
    return out


@pytest.fixture
def client() -> TestClient:
    cache.clear_all()
    return TestClient(create_app({}))


def _open(client: TestClient, *runs: Path, **extra) -> str:
    body = {"modality": "transcriptome", "sources": [{"path": str(r), **extra} for r in runs]}
    response = client.post("/api/sessions/open", json=body)
    assert response.status_code == 201, response.text
    return response.json()["session_id"]


def _arrow(response) -> pa.Table:
    assert response.status_code == 200, response.text
    return pa.ipc.RecordBatchStreamReader(io.BytesIO(response.content)).read_all()


def _base(sid: str, run: Path) -> str:
    return f"/api/transcriptome/sessions/{sid}/runs/{derive_source_id(run.resolve(), 'em_run')}"


def _cluster_nodes(run: Path) -> pa.Table:
    return pq.read_table(run / "cluster_nodes.parquet")


# ── the session ───────────────────────────────────────────────────────


def test_a_session_describes_its_runs(client, run_dir) -> None:
    sid = _open(client, run_dir)
    runs = client.get(f"/api/transcriptome/sessions/{sid}/runs").json()
    assert len(runs) == 1
    run = runs[0]
    assert run["finished"] and run["rounds"] == [1] and run["n_reads"] == 110
    assert run["has_compact_evidence"]
    summary = client.get("/api/sessions").json()
    assert any(s["session_id"] == sid and s["modality"] == "transcriptome" for s in summary)


def test_anything_but_an_em_run_is_refused(client, tmp_path) -> None:
    response = client.post(
        "/api/sessions/open",
        json={"modality": "transcriptome", "sources": [{"path": str(tmp_path)}]},
    )
    assert response.status_code == 400
    assert "neither an EM run" in response.text and "nor an atlas" in response.text


def test_sample_names_come_from_the_demux_directory_given(client, run_dir, tmp_path) -> None:
    # The fixture's demultiplexing output has no samples table: a warning.
    sid = _open(client, run_dir)
    manifest = client.get(f"/api/sessions/{sid}/manifest").json()
    assert any("no samples" in w for w in manifest["warnings"])
    assert manifest["runs"][0]["samples"] == {}
    # A run copied from elsewhere is given its demultiplexing directory.
    (tmp_path / "samples").mkdir()
    pq.write_table(
        pa.table({"sample_id": pa.array([0, 1, 2], pa.int64()), "sample_name": ["a", "b", "c"]}),
        tmp_path / "samples" / "samples.parquet",
    )
    sid = _open(client, run_dir, demux_dir=str(tmp_path))
    manifest = client.get(f"/api/sessions/{sid}/manifest").json()
    assert manifest["runs"][0]["samples"] == {"0": "a", "1": "b", "2": "c"}
    cid = pq.read_table(run_dir / "clusters.parquet").column("cluster_id")[0].as_py()
    detail = client.get(f"{_base(sid, run_dir)}/clusters/{cid}").json()
    assert {s["sample"] for s in detail["samples"]} <= {"a", "b", "c"}


# ── clusters ──────────────────────────────────────────────────────────


def test_clusters_page_sorted_and_counted(client, run_dir) -> None:
    sid = _open(client, run_dir)
    response = client.get(f"{_base(sid, run_dir)}/clusters", params={"limit": 3})
    page = _arrow(response)
    total = pq.read_metadata(run_dir / "clusters.parquet").num_rows
    assert int(response.headers["X-Total-Rows"]) == total
    assert page.num_rows == 3
    n = page.column("n_reads").to_pylist()
    assert n == sorted(n, reverse=True)
    assert "consensus_sequence" not in page.column_names
    assert {"length", "protein_length", "rebuilt", "node_template_id"} <= set(page.column_names)
    # Paging walks the same order.
    rest = _arrow(client.get(f"{_base(sid, run_dir)}/clusters", params={"offset": 3, "limit": 1000}))
    assert page.num_rows + rest.num_rows == total
    assert max(rest.column("n_reads").to_pylist()) <= min(n)


def test_clusters_filtered_searched_and_sorted_otherwise(client, run_dir) -> None:
    sid = _open(client, run_dir)
    big = _arrow(client.get(f"{_base(sid, run_dir)}/clusters", params={"min_reads": 10}))
    assert big.num_rows and min(big.column("n_reads").to_pylist()) >= 10
    cid = big.column("cluster_id")[0].as_py()
    hit = _arrow(client.get(f"{_base(sid, run_dir)}/clusters", params={"q": str(cid)}))
    assert hit.column("cluster_id").to_pylist() == [cid]
    by_len = _arrow(
        client.get(
            f"{_base(sid, run_dir)}/clusters", params={"sort": "length", "descending": "false"}
        )
    )
    lengths = by_len.column("length").to_pylist()
    assert lengths == sorted(lengths)
    assert client.get(f"{_base(sid, run_dir)}/clusters", params={"sort": "consensus"}).status_code == 422


def test_a_cluster_s_detail(client, run_dir) -> None:
    sid = _open(client, run_dir)
    clusters = pq.read_table(run_dir / "clusters.parquet")
    row = clusters.slice(0, 1).to_pylist()[0]
    detail = client.get(f"{_base(sid, run_dir)}/clusters/{row['cluster_id']}").json()
    assert detail["protein"] == row["predicted_protein"]
    assert sum(s["count"] for s in detail["samples"]) == row["n_reads"]
    # 63-bit content ids are strings: a JavaScript number cannot hold them.
    assert isinstance(detail["consensus_content_id"], str)
    assert client.get(f"{_base(sid, run_dir)}/clusters/999999").status_code == 404


# ── the support view ──────────────────────────────────────────────────

TABLES = ("reads", "departures", "insertions", "columns", "arcs", "differences")


def test_a_cluster_s_support_summary_and_tables_agree(client, run_dir) -> None:
    sid = _open(client, run_dir)
    nodes = _cluster_nodes(run_dir)
    plain = nodes.filter(pc.invert(nodes.column("rebuilt"))).column("cluster_id")[0].as_py()
    base = f"{_base(sid, run_dir)}/clusters/{plain}/support"
    meta = client.get(base).json()
    assert meta["kind"] == "node" and meta["verified"], meta["mismatch"]
    assert meta["reference"] == str(meta["haplotype_id"])
    assert len(meta["consensus"]) == meta["n_columns"]
    tables = {name: _arrow(client.get(f"{base}/{name}")) for name in TABLES}
    for name, table in tables.items():
        assert table.num_rows == meta["rows"][name], name
    n_reads = pq.read_table(run_dir / "clusters.parquet", filters=[("cluster_id", "==", plain)])
    assert tables["reads"].num_rows == n_reads.column("n_reads")[0].as_py()
    assert tables["columns"].num_rows == meta["n_columns"]
    assert client.get(f"{base}/nope").status_code == 404


def test_a_split_template_pooled_shows_its_nodes_and_where_they_differ(client, run_dir) -> None:
    sid = _open(client, run_dir)
    templates = pa.concat_tables(
        [pq.read_table(p) for p in sorted((run_dir / "rounds" / "r01" / "mstep" / "templates").glob("*.parquet"))]
    )
    split = templates.filter(pc.greater_equal(templates.column("n_nodes"), 2))
    tid = split.column("template_id")[0].as_py()
    base = f"{_base(sid, run_dir)}/rounds/1/templates/{tid}/support"
    meta = client.get(base, params={"space": "frame"}).json()
    assert meta["kind"] == "template" and meta["verified"]
    assert meta["reference"] == "pooled" and len(meta["nodes"]) >= 2
    reads = _arrow(client.get(f"{base}/reads", params={"space": "frame"}))
    assert set(reads.column("node").to_pylist()) == {n["haplotype_id"] for n in meta["nodes"]}
    diffs = _arrow(client.get(f"{base}/differences", params={"space": "frame"}))
    # Gene C's haplotypes differ at three 3' UTR sites.
    assert diffs.num_rows >= 3 * 2
    arcs = _arrow(client.get(f"{base}/arcs", params={"space": "frame"}))
    assert arcs.num_rows >= 3
    one = client.get(base, params={"node": meta["nodes"][1]["haplotype_id"]}).json()
    assert one["reference"] == str(meta["nodes"][1]["haplotype_id"])


def test_a_rebuilt_cluster_names_what_its_reads_came_from(client, run_dir) -> None:
    sid = _open(client, run_dir)
    nodes = _cluster_nodes(run_dir)
    rebuilt = nodes.filter(nodes.column("rebuilt")).column("cluster_id")[0].as_py()
    base = f"{_base(sid, run_dir)}/clusters/{rebuilt}/support"
    meta = client.get(base).json()
    assert meta["kind"] == "rebuilt" and meta["verified"] and meta["n_absorbed_reads"] > 0
    reads = _arrow(client.get(f"{base}/reads"))
    absorbed = reads.filter(pc.equal(reads.column("role"), 1))  # merged in
    assert absorbed.num_rows == meta["n_absorbed_reads"]


def test_six_requests_for_one_view_are_one_replay(run_dir) -> None:
    """The browser asks for a summary and five tables at once; the replay
    and the tables are made once (single flight), and kept. Sent together on
    one event loop, as a browser's are (a TestClient shared across threads
    is not safe to use so)."""
    import httpx

    cache.clear_all()
    app = create_app({})

    async def go() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            opened = await c.post(
                "/api/sessions/open",
                json={"modality": "transcriptome", "sources": [{"path": str(run_dir)}]},
            )
            sid = opened.json()["session_id"]
            cid = _cluster_nodes(run_dir).column("cluster_id")[0].as_py()
            base = f"{_base(sid, run_dir)}/clusters/{cid}/support"
            replays, supports = cache.REPLAYS.computed, cache.SUPPORT.computed
            urls = [base] + [f"{base}/{t}" for t in TABLES[:5]]
            got = await asyncio.gather(*[c.get(u) for u in urls])
            assert [r.status_code for r in got] == [200] * 6
            assert cache.REPLAYS.computed - replays == 1
            assert cache.SUPPORT.computed - supports == 1
            await c.get(f"{base}/arcs")
            assert cache.SUPPORT.computed - supports == 1
            # Another space of the same cluster reuses the replay.
            await c.get(base, params={"space": "frame"})
            assert cache.REPLAYS.computed - replays == 1
            assert cache.SUPPORT.computed - supports == 2

    asyncio.run(go())


def test_what_is_not_there_is_404(client, run_dir) -> None:
    sid = _open(client, run_dir)
    base = _base(sid, run_dir)
    assert client.get(f"{base}/clusters/999999/support").status_code == 404
    assert client.get(f"{base}/rounds/1/templates/123/support").status_code == 404
    assert client.get(f"/api/transcriptome/sessions/{sid}/runs/nope/clusters").status_code == 404
    assert client.get(f"{base}/clusters/0/support", params={"node": "x"}).status_code == 422


def test_an_unfinished_run_serves_templates_only(client, run_dir, tmp_path) -> None:
    out = tmp_path / "em"
    shutil.copytree(run_dir, out)
    (out / "clusters.parquet").unlink()
    (out / "manifest.json").unlink()
    sid = _open(client, out)
    manifest = client.get(f"/api/sessions/{sid}/manifest").json()
    assert any("templates only" in w for w in manifest["warnings"])
    assert client.get(f"{_base(sid, out)}/clusters").status_code == 404


def test_single_flight_shares_one_computation_and_keeps_no_failure() -> None:
    from concurrent.futures import ThreadPoolExecutor

    flight = cache.SingleFlight(max_entries=2, executor=ThreadPoolExecutor(1))
    calls = []

    def slow():
        import time

        time.sleep(0.05)
        calls.append(1)
        return 42

    async def both():
        return await asyncio.gather(flight.aget("k", slow), flight.aget("k", slow))

    assert asyncio.run(both()) == [42, 42]
    assert calls == [1]

    def boom():
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        flight.get("bad", boom)
    assert flight.get("bad", lambda: 7) == 7  # a failure is not kept


def test_the_cli_refuses_to_start_with_nothing_to_open(tmp_path, capsys) -> None:
    from constellation.viz.cli import cmd_viz_transcriptome

    class Args:
        run = None
        saved_session = None
        demux_dir = None
        label = None

    assert cmd_viz_transcriptome(Args()) == 2
    Args.run = [tmp_path]
    assert cmd_viz_transcriptome(Args()) == 1
    assert "neither an EM run" in capsys.readouterr().err


# ── review of the support branch (2026-11-20) ─────────────────────────


def test_a_run_finalized_again_is_replayed_again(client, run_dir, tmp_path) -> None:
    """Cached replays are keyed by the run's revision: when the files a
    replay reads change, the old verdict is not served, even after the
    session is reopened."""
    out = tmp_path / "em"
    shutil.copytree(run_dir, out)
    nodes = _cluster_nodes(out)
    row = next(r for r in nodes.to_pylist() if not r["rebuilt"])
    sid = _open(client, out)
    url = f"{_base(sid, out)}/clusters/{row['cluster_id']}/support"
    assert client.get(url).json()["verified"] is True
    ids = nodes.column("consensus_content_id").to_pylist()
    i = nodes.column("cluster_id").to_pylist().index(row["cluster_id"])
    ids[i] ^= 1
    changed = nodes.set_column(
        nodes.schema.get_field_index("consensus_content_id"),
        "consensus_content_id",
        pa.array(ids, pa.int64()),
    )
    pq.write_table(changed, out / "cluster_nodes.parquet")
    sid = _open(client, out)
    got = client.get(f"{_base(sid, out)}/clusters/{row['cluster_id']}/support").json()
    assert got["verified"] is False


def test_a_cancelled_request_neither_poisons_its_key_nor_cancels_others() -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    async def alone(pool) -> None:
        # The only request for a queued key is cancelled: the work is
        # cancelled with it, and the key can be asked for again.
        flight = cache.SingleFlight(2, pool)
        release, running = threading.Event(), threading.Event()

        def block():
            running.set()
            release.wait(5)

        first = asyncio.create_task(flight.aget("blocker", block))
        while not running.is_set():
            await asyncio.sleep(0.001)
        queued = asyncio.create_task(flight.aget("wanted", lambda: 42))
        await asyncio.sleep(0.01)
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
        release.set()
        await first
        assert await asyncio.wait_for(flight.aget("wanted", lambda: 43), 2) == 43

    async def shared(pool) -> None:
        # Two requests share queued work and one is cancelled: the other
        # still gets the value.
        release = threading.Event()
        blocker = pool.submit(lambda: release.wait(5))
        flight = cache.SingleFlight(2, pool)
        a = asyncio.create_task(flight.aget("same", lambda: 42))
        b = asyncio.create_task(flight.aget("same", lambda: 99))
        await asyncio.sleep(0.01)
        a.cancel()
        await asyncio.gather(a, return_exceptions=True)
        release.set()
        blocker.result()
        assert await asyncio.wait_for(b, 2) == 42

    for scenario in (alone, shared):
        with ThreadPoolExecutor(1) as pool:
            asyncio.run(scenario(pool))


def test_adding_or_removing_a_source_keeps_each_demux_dir(client, run_dir, tmp_path) -> None:
    demux = tmp_path / "demux"
    (demux / "samples").mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": pa.array([0, 1], pa.int64()), "sample_name": ["a", "b"]}),
        demux / "samples" / "samples.parquet",
    )
    other = tmp_path / "em2"
    shutil.copytree(run_dir, other)
    sid = _open(client, run_dir, demux_dir=str(demux))
    added = client.post(
        f"/api/sessions/{sid}/sources", json={"path": str(other), "demux_dir": str(demux)}
    )
    assert added.status_code == 201, added.text
    runs = {r["path"]: r for r in added.json()["runs"]}
    assert runs[str(run_dir.resolve())]["samples"] == {"0": "a", "1": "b"}
    assert runs[str(other.resolve())]["samples"] == {"0": "a", "1": "b"}
    source_id = derive_source_id(other.resolve(), "em_run")
    removed = client.delete(f"/api/sessions/{sid}/sources/{source_id}")
    assert removed.status_code == 200, removed.text
    assert removed.json()["runs"][0]["samples"] == {"0": "a", "1": "b"}


@pytest.mark.parametrize("value", [[], None, 3, {"kind": "cluster", "parameters": [1]}])
def test_a_manifest_of_another_shape_is_refused(client, tmp_path, value) -> None:
    import json

    (tmp_path / "rounds").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(value))
    response = client.post(
        "/api/sessions/open",
        json={"modality": "transcriptome", "sources": [{"path": str(tmp_path)}]},
    )
    assert response.status_code == 400
    assert "neither an EM run" in response.text


def test_out_of_range_queries_are_refused_or_match_nothing(client, run_dir) -> None:
    sid = _open(client, run_dir)
    url = f"{_base(sid, run_dir)}/clusters"
    for param in ("min_reads", "offset"):
        assert client.get(url, params={param: 2**80}).status_code == 422
    assert _arrow(client.get(url, params={"min_reads": 2**63 - 1})).num_rows == 0
    for q in (str(2**63), str(2**80), "9" * 5000, "²"):
        response = client.get(url, params={"q": q})
        assert _arrow(response).num_rows == 0, q
        assert response.headers["X-Total-Rows"] == "0"


# ── the atlas (docs/plans/transcriptome-atlas.md, PR1 P8) ─────────────


@pytest.fixture(scope="module")
def with_atlas(run_dir, tmp_path_factory) -> Path:
    """A copy of the run with its atlas inside (``<run>/atlas``)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    copy = tmp_path_factory.mktemp("tx_atlas") / "em"
    shutil.copytree(run_dir, copy)
    build_atlas(copy)
    return copy


def _atlas_base(sid: str, path: Path) -> str:
    return f"/api/transcriptome/sessions/{sid}/runs/{derive_source_id(path.resolve(), 'atlas')}"


def test_a_run_with_an_atlas_lists_and_shows_from_it_and_never_replays(
    client, with_atlas, monkeypatch
) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em import results

    def refuse(*_a, **_k):
        raise AssertionError("replayed or indexed the run")

    for name in ("cluster_index", "replay_cluster", "replay_template", "find_clusters"):
        monkeypatch.setattr(results, name, refuse)
    sid = _open(client, with_atlas)
    run = client.get(f"/api/transcriptome/sessions/{sid}/runs").json()[0]
    assert run["capabilities"] == {"store": True, "replay": True}
    assert run["atlas"]["revision"] and run["atlas"]["wire"] == 2
    base = _base(sid, with_atlas)
    page = client.get(f"{base}/clusters?limit=2&sort=n_reads")
    rows = _arrow(page)
    assert page.headers["X-Total-Rows"] == str(run["n_clusters"]) and rows.num_rows == 2
    assert "median_aln_identity" in rows.column_names and "consensus_digest" not in rows.column_names
    n = rows.column("n_reads").to_pylist()
    assert n == sorted(n, reverse=True)
    by_identity = _arrow(client.get(f"{base}/clusters?sort=median_aln_identity&descending=false"))
    ident = [x for x in by_identity.column("median_aln_identity").to_pylist() if x is not None]
    assert ident == sorted(ident)
    cid = rows.column("cluster_id")[0].as_py()
    detail = client.get(f"{base}/clusters/{cid}").json()
    assert detail["source"] == "store" and detail["protein"] is not None
    meta = client.get(f"{base}/clusters/{cid}/support").json()
    assert meta["source"] == "store" and meta["kind"] == "store"
    assert meta["verification"] == {"kind": "content_id", "passed": True, "detail": []}
    reads = _arrow(client.get(f"{base}/clusters/{cid}/support/reads"))
    assert reads.num_rows == meta["rows"]["reads"] == meta["n_reads"]
    # A read id finds its cluster from the store's read index.
    rid = reads.column("read_id")[0].as_py()
    found = _arrow(client.get(f"{base}/clusters?q={rid}"))
    assert cid in found.column("cluster_id").to_pylist()
    assert _arrow(client.get(f"{base}/clusters/{cid}/support/differences")).num_rows == 0


def test_a_source_the_run_cannot_serve_says_what_would(client, run_dir, with_atlas) -> None:
    sid = _open(client, with_atlas)
    base = _base(sid, with_atlas)
    cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
    replayed = client.get(f"{base}/clusters/{cid}/support?source=replay").json()
    assert replayed["source"] == "replay"
    pooled = client.get(f"{base}/clusters/{cid}/support?node=pooled")
    assert pooled.status_code == 200 and pooled.json()["source"] == "replay"  # auto: not the store's view
    refused = client.get(f"{base}/clusters/{cid}/support?source=store&space=frame")
    assert refused.status_code == 422 and "source=replay" in refused.text
    plain = _open(client, run_dir)
    no_atlas = client.get(f"{_base(plain, run_dir)}/clusters/{cid}/support?source=store")
    assert no_atlas.status_code == 404 and "transcriptome atlas --run" in no_atlas.text
    described = client.get(f"/api/transcriptome/sessions/{plain}/runs").json()[0]
    assert described["capabilities"] == {"store": False, "replay": True}


def test_an_atlas_without_its_run_serves_explore_alone(client, with_atlas, tmp_path) -> None:
    from constellation.core import revisions as R

    alone = tmp_path / "atlas"
    shutil.copytree(with_atlas / "atlas", alone, symlinks=True)
    # The manifest names the run; move it out of reach.
    hidden = tmp_path / "hidden"
    shutil.move(str(with_atlas), str(hidden))
    try:
        response = client.post(
            "/api/sessions/open",
            json={"modality": "transcriptome", "sources": [{"path": str(alone)}]},
        )
        assert response.status_code == 201, response.text
        sid = response.json()["session_id"]
        run = client.get(f"/api/transcriptome/sessions/{sid}/runs").json()[0]
        assert run["capabilities"] == {"store": True, "replay": False}
        base = _atlas_base(sid, alone)
        cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
        assert client.get(f"{base}/clusters/{cid}/support").json()["source"] == "store"
        refused = client.get(f"{base}/clusters/{cid}/support?source=replay")
        assert refused.status_code == 404 and "needs the run" in refused.text
        tmpl = client.get(f"{base}/rounds/1/templates/0/support")
        assert tmpl.status_code == 404
        assert R.current_revision(alone)
    finally:
        shutil.move(str(hidden), str(with_atlas))


def test_a_newly_published_revision_is_served_on_the_next_request(client, with_atlas, tmp_path) -> None:
    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    sid = _open(client, copy)
    base = _base(sid, copy)
    cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
    first = client.get(f"{base}/clusters/{cid}/support").json()["revision"]
    fq = pq.read_table(copy / "feature_quant.parquet")
    pq.write_table(fq, copy / "feature_quant.parquet", compression="gzip")  # new bytes
    again = build_atlas(copy)
    assert again.built and again.revision != first
    second = client.get(f"{base}/clusters/{cid}/support").json()["revision"]
    assert second == again.revision == R.current_revision(copy / "atlas")


def test_a_store_detail_names_samples_from_the_demux_directory_given(client, with_atlas, tmp_path) -> None:
    demux = tmp_path / "demux"
    (demux / "samples").mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": [0, 1, 2], "sample_name": ["a", "b", "c"]}),
        demux / "samples" / "samples.parquet",
    )
    sid = _open(client, with_atlas, demux_dir=str(demux))
    base = _base(sid, with_atlas)
    cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
    samples = client.get(f"{base}/clusters/{cid}").json()["samples"]
    assert samples and all(s["sample"] == "abc"[s["sample_id"]] for s in samples)


def test_a_views_tables_are_of_the_revision_its_summary_named(client, with_atlas, tmp_path) -> None:
    """A revision published between a view's requests must not mix into it:
    the tables are pinned to the summary's revision, and a revision pruned
    since is a 404, never another revision's tables."""
    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    sid = _open(client, copy)
    base = _base(sid, copy)
    cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
    first = client.get(f"{base}/clusters/{cid}/support").json()["revision"]
    fq = pq.read_table(copy / "feature_quant.parquet")
    pq.write_table(fq, copy / "feature_quant.parquet", compression="gzip")
    second = build_atlas(copy).revision
    assert second != first
    pinned = client.get(f"{base}/clusters/{cid}/support/reads?revision={first}")
    assert pinned.status_code == 200
    assert client.get(f"{base}/clusters/{cid}/support?revision={first}").json()["revision"] == first
    assert client.get(f"{base}/clusters/{cid}/support").json()["revision"] == second
    assert R.prune(copy / "atlas").removed == [first]
    gone = client.get(f"{base}/clusters/{cid}/support/arcs?revision={first}")
    assert gone.status_code == 404 and first in gone.text
    bad = client.get(f"{base}/clusters/{cid}/support/arcs?revision=../../etc")
    assert bad.status_code == 404 and "not a revision name" in bad.text


# ── review of the atlas (2026-12-07, V1-V6) ───────────────────────────


def _runs(client: TestClient, sid: str) -> list[dict]:
    return client.get(f"/api/transcriptome/sessions/{sid}/runs").json()


def _refinalized(run: Path) -> None:
    """What every finalization does to the run's record: a new manifest,
    with a new ``created_at``."""
    import json

    path = run / "manifest.json"
    record = json.loads(path.read_text())
    record["created_at"] = "2099-01-01T00:00:00+00:00"
    path.write_text(json.dumps(record))


def test_v1_an_atlas_its_run_has_outgrown_is_not_served(client, with_atlas, tmp_path) -> None:
    """A run finalized again after its atlas was made: the atlas's cluster N
    may be another transcript than the run's, which Inspect replays. So the
    list, detail and support come from the run, with a warning; asked for
    by name, the store is a 409 that says why."""
    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    _refinalized(copy)
    response = client.post(
        "/api/sessions/open",
        json={"modality": "transcriptome", "sources": [{"path": str(copy)}]},
    )
    assert response.status_code == 201, response.text
    assert any("the atlas is not served" in w for w in response.json()["warnings"])
    sid = response.json()["session_id"]
    run = _runs(client, sid)[0]
    assert run["capabilities"] == {"store": False, "replay": True}
    assert "finalized again" in run["atlas_problem"]
    base = _base(sid, copy)
    page = client.get(f"{base}/clusters?limit=1")
    assert page.status_code == 200 and "X-Atlas-Revision" not in page.headers
    assert "median_aln_identity" not in _arrow(page).column_names  # the run's index
    cid = _arrow(page).column("cluster_id")[0].as_py()
    assert client.get(f"{base}/clusters/{cid}").json().get("source") != "store"
    assert client.get(f"{base}/clusters/{cid}/support").json()["source"] == "replay"
    refused = client.get(f"{base}/clusters/{cid}/support?source=store")
    assert refused.status_code == 409 and "finalized again" in refused.text
    assert "transcriptome atlas --run" in refused.text


def test_v1_a_session_open_before_the_run_changed_sees_it_on_the_next_request(
    client, with_atlas, tmp_path
) -> None:
    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    sid = _open(client, copy)
    base = _base(sid, copy)
    assert "X-Atlas-Revision" in client.get(f"{base}/clusters?limit=1").headers
    _refinalized(copy)
    page = client.get(f"{base}/clusters?limit=1")
    assert page.status_code == 200 and "X-Atlas-Revision" not in page.headers
    assert _runs(client, sid)[0]["capabilities"]["store"] is False
    # The rebuild the refusal asks for makes the store servable again, in
    # the same session (Codex's review of PR1.1, 2).
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    rebuilt = build_atlas(copy)
    assert rebuilt.built
    page = client.get(f"{base}/clusters?limit=1")
    assert page.headers.get("X-Atlas-Revision") == rebuilt.revision
    assert _runs(client, sid)[0]["capabilities"]["store"] is True
    cid = _arrow(page).column("cluster_id")[0].as_py()
    assert client.get(f"{base}/clusters/{cid}/support?source=store").status_code == 200


def test_v1_a_revision_without_the_run_s_time_is_checked_by_its_inputs(with_atlas, tmp_path) -> None:
    """A revision from before ``run_created_at`` was recorded: the run's
    final clusters are compared with the ones its tables were made from."""
    import json

    from constellation.sequencing.transcriptome.atlas.read import (
        atlas_run_mismatch,
        open_atlas,
    )

    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    atlas = open_atlas(copy / "atlas")
    path = atlas.path / "manifest.json"
    record = json.loads(path.read_text())
    record.pop("run_created_at")
    path.write_text(json.dumps(record))
    atlas = open_atlas(copy / "atlas")
    assert atlas.manifest.run_created_at is None
    assert atlas_run_mismatch(atlas, copy) is None
    _refinalized(copy)  # not what an old revision can see
    assert atlas_run_mismatch(atlas, copy) is None
    nodes = _cluster_nodes(copy)
    pq.write_table(nodes, copy / "cluster_nodes.parquet", compression="gzip")
    assert "final clusters changed" in atlas_run_mismatch(atlas, copy)


def test_v1_an_atlas_of_another_run_is_not_served_beside_this_one(
    client, with_atlas, tmp_path
) -> None:
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    other = tmp_path / "em"
    shutil.copytree(with_atlas, other, symlinks=True)
    p = other / "seed" / "params.json"
    p.write_text(p.read_text() + "\n")  # another run's beginning
    sid = _open(client, other)
    run = _runs(client, sid)[0]
    assert run["capabilities"]["store"] is False and "another run" in run["atlas_problem"]
    assert open_atlas(other / "atlas").revision  # the atlas itself opens


def test_v3_a_revision_copied_under_another_name_serves_its_tables(
    client, with_atlas, tmp_path
) -> None:
    from constellation.core import revisions as R

    rev = R.current_revision(with_atlas / "atlas")
    mine = tmp_path / "my_atlas"
    shutil.copytree(with_atlas / "atlas" / "revisions" / rev, mine, symlinks=True)
    sid = _open(client, mine)
    base = _atlas_base(sid, mine)
    cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
    meta = client.get(f"{base}/clusters/{cid}/support").json()
    assert meta["revision"] == rev
    for table in ("reads", "departures", "insertions", "columns", "arcs"):
        got = client.get(f"{base}/clusters/{cid}/support/{table}?revision={rev}")
        assert got.status_code == 200, (table, got.text)
    named = client.get(f"{base}/clusters/{cid}/support/reads?revision=my_atlas")
    assert named.status_code == 404


def test_v5_list_pages_and_the_detail_carry_and_take_the_revision(
    client, with_atlas, tmp_path
) -> None:
    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    sid = _open(client, copy)
    base = _base(sid, copy)
    first_page = client.get(f"{base}/clusters?limit=2")
    first = first_page.headers["X-Atlas-Revision"]
    cid = _arrow(first_page).column("cluster_id")[0].as_py()
    assert client.get(f"{base}/clusters/{cid}").json()["revision"] == first
    fq = pq.read_table(copy / "feature_quant.parquet")
    pq.write_table(fq, copy / "feature_quant.parquet", compression="gzip")
    second = build_atlas(copy).revision
    assert second != first
    # The next page of the list asked for its revision; a new list the new one.
    pinned = client.get(f"{base}/clusters?limit=2&offset=2&revision={first}")
    assert pinned.status_code == 200 and pinned.headers["X-Atlas-Revision"] == first
    assert client.get(f"{base}/clusters?limit=2").headers["X-Atlas-Revision"] == second
    assert client.get(f"{base}/clusters/{cid}?revision={first}").json()["revision"] == first
    assert client.get(f"{base}/clusters/{cid}").json()["revision"] == second
    assert R.prune(copy / "atlas").removed == [first]
    gone = client.get(f"{base}/clusters?limit=2&offset=2&revision={first}")
    assert gone.status_code == 404 and first in gone.text
    assert client.get(f"{base}/clusters/{cid}?revision={first}").status_code == 404


def test_v6_store_errors_are_404_or_409_not_500(client, with_atlas, tmp_path) -> None:
    from constellation.core import revisions as R

    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    sid = _open(client, copy)
    base = _base(sid, copy)
    missing = client.get(f"{base}/clusters/987654321/support?source=store")
    assert missing.status_code == 404, missing.text
    assert client.get(f"{base}/clusters/987654321").status_code == 404
    cid = _arrow(client.get(f"{base}/clusters?limit=1")).column("cluster_id")[0].as_py()
    # A store that is not what its stamp says (a file grew under it).
    rev = R.resolve_current(copy / "atlas")
    arrow = sorted((rev / "support").glob("*.arrow"))[0]
    with open(arrow, "ab") as fh:
        fh.write(b"\0")
    cache.clear_all()
    broken = client.get(f"{base}/clusters/{cid}/support?source=store")
    assert broken.status_code == 409 and "stamp" in broken.text


def test_v6_store_errors_are_mapped_by_kind() -> None:
    from constellation.sequencing.transcriptome.atlas.read import AtlasError
    from constellation.sequencing.transcriptome.atlas.store import StoreError
    from constellation.viz.modalities.transcriptome.endpoints import _store_errors

    assert _store_errors(AtlasError("no cluster 3")).status_code == 404
    assert _store_errors(KeyError(3)).status_code == 404
    assert _store_errors(StoreError("not its stamp")).status_code == 409
    gone = _store_errors(FileNotFoundError(2, "gone", "/x/support/reads.arrow"))
    assert gone.status_code == 409 and "reads.arrow" in gone.detail
    assert _store_errors(ValueError("other")) is None


def test_v6_an_atlas_published_after_the_session_opened_is_served(
    client, run_dir, tmp_path
) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    copy = tmp_path / "em"
    shutil.copytree(run_dir, copy)
    sid = _open(client, copy)
    assert _runs(client, sid)[0]["capabilities"] == {"store": False, "replay": True}
    base = _base(sid, copy)
    assert "X-Atlas-Revision" not in client.get(f"{base}/clusters?limit=1").headers
    rev = build_atlas(copy).revision
    assert _runs(client, sid)[0]["capabilities"] == {"store": True, "replay": True}
    page = client.get(f"{base}/clusters?limit=1")
    assert page.headers["X-Atlas-Revision"] == rev
    cid = _arrow(page).column("cluster_id")[0].as_py()
    assert client.get(f"{base}/clusters/{cid}/support").json()["source"] == "store"


def test_v6_a_run_directory_opened_as_an_atlas_serves_its_atlas(client, with_atlas) -> None:
    response = client.post(
        "/api/sessions/open",
        json={
            "modality": "transcriptome",
            "sources": [{"path": str(with_atlas), "kind": "atlas", "label": "mine"}],
        },
    )
    assert response.status_code == 201, response.text
    sid = response.json()["session_id"]
    run = _runs(client, sid)[0]
    assert run["label"] == "mine"
    assert run["capabilities"] == {"store": True, "replay": True}
    base = _atlas_base(sid, with_atlas / "atlas")
    page = client.get(f"{base}/clusters?limit=1")
    assert page.status_code == 200 and page.headers["X-Atlas-Revision"]


def test_v6_superseded_handles_are_dropped_and_reopened_when_pinned(
    client, with_atlas, tmp_path
) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    copy = tmp_path / "em"
    shutil.copytree(with_atlas, copy, symlinks=True)
    sid = _open(client, copy)
    base = _base(sid, copy)
    first = client.get(f"{base}/clusters?limit=1&sort=length").headers["X-Atlas-Revision"]
    held = lambda rev: [k for k in cache._ATLASES if k.endswith(f"/{rev}")]  # noqa: E731
    assert held(first)
    assert any(k[0].endswith(f"/{first}") for k in cache._SORTS)
    fq = pq.read_table(copy / "feature_quant.parquet")
    pq.write_table(fq, copy / "feature_quant.parquet", compression="gzip")
    second = build_atlas(copy).revision
    assert client.get(f"{base}/clusters?limit=1").headers["X-Atlas-Revision"] == second
    assert held(second) and not held(first)
    assert not any(k[0].endswith(f"/{first}") for k in cache._SORTS)
    # A view still on the first revision opens it again.
    pinned = client.get(f"{base}/clusters?limit=1&revision={first}")
    assert pinned.status_code == 200 and pinned.headers["X-Atlas-Revision"] == first


def test_v6_a_replay_asked_for_by_name_is_a_replay_whatever_the_pin(client, with_atlas) -> None:
    sid = _open(client, with_atlas)
    base = _base(sid, with_atlas)
    page = client.get(f"{base}/clusters?limit=1")
    rev = page.headers["X-Atlas-Revision"]
    cid = _arrow(page).column("cluster_id")[0].as_py()
    got = client.get(f"{base}/clusters/{cid}/support?source=replay&revision={rev}")
    assert got.status_code == 200 and got.json()["source"] == "replay"
    reads = client.get(f"{base}/clusters/{cid}/support/reads?source=replay&revision={rev}")
    assert reads.status_code == 200
