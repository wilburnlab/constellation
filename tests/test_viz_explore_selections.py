"""Explore v2's selections, groupings and neighbourhoods over HTTP on the
synthetic atlas (docs/plans/explore-v2.md §3.5, §3.6, P5)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

sys.path.insert(0, str(Path(__file__).parent))
from _explore_fixtures import explore_atlas  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from constellation.viz.modalities.transcriptome import cache  # noqa: E402
from constellation.viz.server.app import create_app  # noqa: E402
from constellation.viz.server.session import derive_source_id  # noqa: E402


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    return explore_atlas(tmp_path_factory.mktemp("explore-sel"))


@pytest.fixture
def client() -> TestClient:
    from constellation.viz.explore.budget import BUDGET

    cache.clear_all()
    BUDGET.clear()
    return TestClient(create_app({}))


def _open(client, path: Path) -> str:
    r = client.post(
        "/api/sessions/open",
        json={"modality": "transcriptome", "sources": [{"path": str(path), "kind": "atlas"}]},
    )
    assert r.status_code == 201, r.text
    return r.json()["session_id"]


def _base(sid: str, path: Path) -> str:
    return f"/api/transcriptome/sessions/{sid}/runs/{derive_source_id(path.resolve(), 'atlas')}"


def _arrow(r) -> pa.Table:
    assert r.status_code == 200, r.text
    return pa.ipc.open_stream(io.BytesIO(r.content)).read_all()


def _meta(t: pa.Table, key: str) -> dict:
    return json.loads(t.schema.metadata[key.encode()])


def _query(client, base, body, status=200):
    r = client.post(f"{base}/query", json=body)
    if status != 200:
        assert r.status_code == status, r.text
        return r.json()["detail"]
    t = _arrow(r)
    return t, _meta(t, "constellation.query")


def _upload(client, base, ids, population, revision=None, status=200, provenance=None):
    meta = {"population": population}
    if provenance is not None:
        meta["provenance"] = provenance
    t = pa.table({"cluster_id": pa.array(ids, pa.int64())}).replace_schema_metadata(
        {"constellation.selection": json.dumps(meta)}
    )
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, t.schema) as w:
        w.write_table(t)
    url = f"{base}/selections" + (f"?revision={revision}" if revision else "")
    r = client.post(url, content=sink.getvalue(), headers={"content-type": "application/vnd.apache.arrow.stream"})
    assert r.status_code == status, r.text
    return r.json() if status == 200 else r.json()["detail"]


def _population(client, base) -> str:
    return client.get(f"{base}/columns").json()["population"]


# ── groupings ─────────────────────────────────────────────────────────


def test_the_catalogue_offers_the_grouping_layers(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    caps = client.get(f"{_base(sid, atlas.atlas_dir)}/columns").json()["capabilities"]
    assert caps["grouping_layers"] == [
        "contained", "equivalent", "protein_homology", "same_gene", "same_protein", "shared_reads",
    ]


def test_a_grouping_over_http(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    body = {
        "groupings": {"g": {"layers": ["equivalent", "contained"]}},
        "columns": ["query.grouping.g.id", "query.grouping.g.size"],
        "sort": [["cluster_id", "ascending"]],
        "window": {"limit": 100},
    }
    t, meta = _query(client, base, body)
    got = dict(zip(t.column("index.cluster_id").to_pylist(), t.column("query.grouping.g.size").to_pylist()))
    # equivalent pairs (0,1)..(8,9); the contained chain 20-21-22 and 30-31
    assert got[0] == got[1] == 2 and got[20] == got[21] == got[22] == 3 and got[30] == 2
    assert got[40] == 1
    rep = meta["groupings"]["g"]
    assert rep["groups"] == 60 - 5 - 2 - 1
    assert any("contained is directed" in n for n in rep["notes"])
    assert meta["query"]["groupings"]["g"]["digest"] == rep["digest"]
    # grouped by it: one row per component
    _t, gmeta = _query(client, base, {**body, "group_by": "query.grouping.g.id", "columns": []})
    assert gmeta["kind"] == "groups" and gmeta["total"] == rep["groups"]


def test_same_gene_restricted_to_a_scope(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    # gene g holds clusters 6g..6g+5; keep only the even ones in scope
    body = {
        "groupings": {"g": {"layers": ["same_gene"], "scope": "cluster_id in [0, 2, 4, 6, 8, 10]"}},
        "columns": ["query.grouping.g.id"],
        "filter": "query.grouping.g.id is not null",
        "sort": [["cluster_id", "ascending"]],
    }
    t, _meta_ = _query(client, base, body)
    ids = t.column("index.cluster_id").to_pylist()
    groups = t.column("query.grouping.g.id").to_pylist()
    assert ids == [0, 2, 4, 6, 8, 10]
    assert len(set(groups[:3])) == 1 and len(set(groups[3:])) == 1 and groups[0] != groups[3]


def test_grouping_refusals_over_http(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    got = _query(client, base, {"groupings": {"g": {"layers": ["nope"]}}}, 422)
    assert got["field"] == "groupings.g.layers[0]" and "same_gene" in got["error"]
    got = _query(client, base, {"groupings": {
        "g": {"layers": ["same_gene"]},
        "h": {"layers": ["same_gene"], "scope": "query.grouping.g.size > 1"},
    }}, 422)
    assert got["field"] == "groupings.h.scope" and got["position"] == 0
    got = _query(client, base, {"groupings": {"g": {"layers": [{"name": "contained", "filter": 'truncation = "mid"'}]}}}, 422)
    assert got["field"] == "groupings.g.layers[0].filter"


def test_a_revision_of_tables_alone_groups_by_its_cluster_edges(client, tmp_path) -> None:
    bare = explore_atlas(tmp_path, annotation=False)
    sid = _open(client, bare.atlas_dir)
    base = _base(sid, bare.atlas_dir)
    caps = client.get(f"{base}/columns").json()["capabilities"]
    assert caps["grouping_layers"] == ["contained", "equivalent"]
    t, _ = _query(client, base, {
        "groupings": {"g": {"layers": [{"name": "contained", "filter": 'truncation = "5p"'}]}},
        "columns": ["query.grouping.g.size"],
        "filter": "cluster_id in [20, 21, 22]",
        "sort": [["cluster_id", "ascending"]],
    })
    assert t.column("query.grouping.g.size").to_pylist() == [2, 2, 1]


# ── selections ────────────────────────────────────────────────────────


def test_upload_query_and_refusals(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    pop = _population(client, base)
    got = _upload(client, base, [3, 1, 2, 2], pop)
    assert got["count"] == 3 and got["population"] == pop and len(got["selection"]) == 32
    handle = got["selection"]
    t, meta = _query(client, base, {
        "selections": {"s": handle},
        "filter": "in set s",
        "sort": [["cluster_id", "ascending"]],
    })
    assert t.column("index.cluster_id").to_pylist() == [1, 2, 3]
    assert meta["query"]["selections"] == {"s": handle}
    # the ids back
    back = _arrow(client.get(f"{base}/selections/{handle}"))
    assert back.column(0).to_pylist() == [1, 2, 3] and _meta(back, "constellation.selection")["count"] == 3
    # an empty selection is valid
    empty = _upload(client, base, [], pop)
    assert empty["count"] == 0 and empty["selection"] != handle
    t, _ = _query(client, base, {"selections": {"e": empty["selection"]}, "filter": "in set e"})
    assert t.num_rows == 0
    # refusals: another population, ids of no cluster, no population, a handle not held
    assert _upload(client, base, [1], "0" * 32, status=409)["field"] == "population"
    assert "no cluster" in _upload(client, base, [1, 10**9], pop, status=422)["error"]
    assert _upload(client, base, [1], None, status=422)["field"] == "population"
    got = _query(client, base, {"selections": {"s": "f" * 32}, "filter": "in set s"}, 409)
    assert got["error"] == "selection_unknown" and got["handle"] == "f" * 32
    assert client.get(f"{base}/selections/{'f' * 32}").status_code == 404
    got = _query(client, base, {"selections": {"s": {"digest": handle, "count": 9}}, "filter": "in set s"}, 422)
    assert got["field"] == "selections.s"


def test_an_evicted_selection_is_uploaded_again(client, atlas) -> None:
    from constellation.viz.explore.budget import BUDGET

    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    pop = _population(client, base)
    handle = _upload(client, base, [5, 6], pop)["selection"]
    BUDGET.drop(lambda k: k == ("selection", handle))
    assert _query(client, base, {"selections": {"s": handle}, "filter": "in set s"}, 409)["handle"] == handle
    assert _upload(client, base, [6, 5], pop)["selection"] == handle
    t, _ = _query(client, base, {"selections": {"s": handle}, "filter": "in set s"})
    assert t.num_rows == 2


def test_from_query_combine_and_refresh(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    q = {"filter": "cluster_id < 5"}
    a = _arrow(client.post(f"{base}/selections/query", json=q))
    ainfo = _meta(a, "constellation.selection")
    assert a.column(0).to_pylist() == [0, 1, 2, 3, 4]
    assert ainfo["provenance"]["kind"] == "query" and ainfo["provenance"]["query"]["filter"] == "index.cluster_id < 5"
    b = _arrow(client.post(f"{base}/selections/query", json={"filter": "cluster_id >= 3 and cluster_id < 7"}))
    binfo = _meta(b, "constellation.selection")
    u = _arrow(client.post(f"{base}/selections/combine",
                           json={"op": "difference", "operands": [ainfo["selection"], binfo["selection"]]}))
    assert u.column(0).to_pylist() == [0, 1, 2]
    assert _meta(u, "constellation.selection")["provenance"]["operands"] == [ainfo["selection"], binfo["selection"]]
    # a group's members
    m = _arrow(client.post(f"{base}/selections/query", json={
        "groupings": {"g": {"layers": ["equivalent"]}},
        "group_by": "query.grouping.g.id", "group_key": None,
    }))
    assert m.num_rows == 0  # every cluster is in the (whole) scope
    # refresh on the same population: nothing changed, by id
    r = _arrow(client.post(f"{base}/selections/refresh",
                           json={"query": ainfo["provenance"]["query"], "selection": ainfo["selection"]}))
    rinfo = _meta(r, "constellation.selection")
    assert rinfo["selection"] == ainfo["selection"]
    assert rinfo["diff"]["by"] == "id" and rinfo["diff"]["n_added"] == rinfo["diff"]["n_removed"] == 0
    got = client.post(f"{base}/selections/combine", json={"op": "xor", "operands": [ainfo["selection"]]})
    assert got.status_code == 422


def test_a_snapshot_made_under_a_grouping_refreshes(client, atlas) -> None:
    # A provenance records each grouping with its digest, which a definition
    # does not take: refresh reads the definition and computes it again.
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    q = {
        "groupings": {"g": {"layers": [{"name": "equivalent", "filter": "n_edits <= 1"}], "scope": "n_reads >= 2"}},
        "filter": "query.grouping.g.size >= 2",
    }
    s = _arrow(client.post(f"{base}/selections/query", json=q))
    info = _meta(s, "constellation.selection")
    assert "digest" in info["provenance"]["query"]["groupings"]["g"]
    r = _arrow(client.post(f"{base}/selections/refresh",
                           json={"query": info["provenance"]["query"], "selection": info["selection"]}))
    rinfo = _meta(r, "constellation.selection")
    assert rinfo["selection"] == info["selection"] and rinfo["diff"]["n_added"] == 0


def _snapshot(client, base, body):
    t = _arrow(client.post(f"{base}/selections/query", json=body))
    return t, _meta(t, "constellation.selection")


def test_a_snapshot_ordered_by_an_aggregate_refreshes(client, atlas) -> None:
    # Codex, 2026-12-17: the snapshot kept its group order without the
    # column it sorted by, and its refresh was a 422.
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    q = {
        "filter": "n_reads >= 2",
        "group_by": "index.length",
        "columns": ["index.n_reads"],
        "group_sort": [["index.n_reads", "descending"]],
        "sort": [["index.n_reads", "descending"]],
        "window": {"offset": 5, "limit": 3},
    }
    t, info = _snapshot(client, base, q)
    recorded = info["provenance"]["query"]
    assert set(recorded) <= {"semantics", "filter", "groupings", "selections", "group_by", "group_key"}
    assert "group_by" not in recorded  # no group named: the grouping by decides nothing
    every, _ = _query(client, base, {"filter": "n_reads >= 2", "window": {"limit": 5000}})
    assert sorted(t.column(0).to_pylist()) == sorted(every.column("index.cluster_id").to_pylist())
    r = _arrow(client.post(f"{base}/selections/refresh",
                           json={"query": recorded, "selection": info["selection"]}))
    assert _meta(r, "constellation.selection")["diff"]["n_added"] == 0
    # a provenance recorded before (with its order and no column) refreshes too
    r = _arrow(client.post(f"{base}/selections/refresh", json={
        "query": {k: v for k, v in q.items() if k != "columns"}, "selection": info["selection"],
    }))
    rinfo = _meta(r, "constellation.selection")
    assert rinfo["selection"] == info["selection"] and rinfo["diff"]["n_removed"] == 0


def test_a_group_s_members_record_their_group(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    groups, _ = _query(client, base, {"group_by": "index.length", "window": {"limit": 1}})
    k = groups.column("key")[0].as_py()
    _t, info = _snapshot(client, base, {
        "group_by": "index.length", "group_key": k, "group_sort": [["size", "descending"]],
    })
    assert info["provenance"]["query"]["group_by"] == "index.length"
    assert info["provenance"]["query"]["group_key"] == str(k)
    assert "group_sort" not in info["provenance"]["query"]


@pytest.mark.parametrize("first", ["lt", "le"])
def test_equal_members_keep_each_snapshot_s_own_query(client, atlas, first) -> None:
    # Codex, 2026-12-17: the second snapshot of the same ids took the first
    # one's query, and would have refreshed it.
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    filters = {"lt": "cluster_id < 5", "le": "cluster_id <= 4"}
    order = [first, *(f for f in filters if f != first)]
    infos = {}
    for name in order:
        _t, infos[name] = _snapshot(client, base, {"filter": filters[name]})
    assert infos["lt"]["selection"] == infos["le"]["selection"]  # one membership
    assert infos["lt"]["provenance"]["query"]["filter"] == "index.cluster_id < 5"
    assert infos["le"]["provenance"]["query"]["filter"] == "index.cluster_id <= 4"
    # a hand selection of the same ids is a hand selection
    pop = _population(client, base)
    hand = _upload(client, base, [4, 3, 2, 1, 0], pop)
    assert hand["selection"] == infos["lt"]["selection"] and hand["provenance"] == {"kind": "hand"}
    # and a query after the hand selection is a query
    _t, again = _snapshot(client, base, {"filter": "cluster_id <= 4"})
    assert again["provenance"]["kind"] == "query"
    # an operation equal to its operand is the operation
    u = _arrow(client.post(f"{base}/selections/combine", json={
        "op": "union", "operands": [infos["lt"]["selection"], infos["le"]["selection"]],
    }))
    assert _meta(u, "constellation.selection")["provenance"]["kind"] == "operation"
    # each refresh runs its own query: they diverge where the predicates do
    for name, f in filters.items():
        r = _arrow(client.post(f"{base}/selections/refresh", json={
            "query": infos[name]["provenance"]["query"], "selection": infos[name]["selection"],
        }))
        assert _meta(r, "constellation.selection")["provenance"]["query"]["filter"] == (
            "index.cluster_id < 5" if name == "lt" else "index.cluster_id <= 4"
        )


def test_a_query_is_checked_without_being_answered(client, atlas) -> None:
    # what a client restoring a view asks: the refusal /query would give,
    # with its field, and nothing computed
    from constellation.viz.explore.budget import BUDGET

    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    BUDGET.clear()
    ok = client.post(f"{base}/query/check", json={"filter": "n_reads >= 2", "columns": ["n_reads"]})
    assert ok.status_code == 200, ok.text
    assert ok.json()["query"]["filter"] == "index.n_reads >= 2"
    assert BUDGET.stats()["entries"] == 0  # nothing loaded

    def refused(body):
        r = client.post(f"{base}/query/check", json=body)
        assert r.status_code == 422, r.text
        return r.json()["detail"]["field"]

    assert refused({"filter": "no_such_column > 1"}) == "filter"
    assert refused({"filter": "in set s1"}) == "filter"
    assert refused({"groupings": {"g": {"layers": ["equivalent"], "scope": "in set s1"}}}) == "groupings.g.scope"
    assert refused({"groupings": {"g": {"layers": ["nope"]}}}).startswith("groupings.g")
    assert refused({"filter": "query.grouping.fam.size >= 2"}) == "filter"
    assert refused({"group_by": "index.length", "group_sort": [["index.n_reads", "descending"]]}) == "group_sort[0]"
    assert refused({"columns": ["nope"]}) == "columns[0]"


def test_every_snapshot_a_filter_makes_refreshes(client, atlas) -> None:
    # Codex, 2026-12-17: a written filter is at most 2,000 characters, and a
    # canonical one (ids for aliases, every parenthesis) may be longer: a
    # 1,686-character filter recorded 2,488 and its refresh was a 422.
    from constellation.viz.explore.grammar import MAX_LENGTH

    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    text = " or ".join(f"cluster_id = {i}" for i in range(100))
    assert len(text) <= MAX_LENGTH
    t, info = _snapshot(client, base, {"filter": text, "columns": ["index.cluster_id"]})
    recorded = info["provenance"]["query"]
    assert len(recorded["filter"]) > MAX_LENGTH
    r = _arrow(client.post(f"{base}/selections/refresh",
                           json={"query": recorded, "selection": info["selection"]}))
    assert sorted(r.column(0).to_pylist()) == sorted(t.column(0).to_pylist())
    # a grouping's scope and edge filter the same way
    scope = " or ".join(f"cluster_id = {i}" for i in range(0, 200, 2))
    # an edge filter has no aliases: its canonical form grows by parentheses
    edge = " or ".join(f"weight = {i} and weight >= 0" for i in range(64))
    assert len(scope) <= MAX_LENGTH and len(edge) <= MAX_LENGTH
    q = {
        "groupings": {"g": {"layers": [{"name": "contained", "filter": edge}], "scope": scope}},
        "columns": ["index.cluster_id", "query.grouping.g.id"],
        "group_by": "query.grouping.g.id",
        "group_key": 0,
    }
    t, info = _snapshot(client, base, q)
    recorded = info["provenance"]["query"]
    g = recorded["groupings"]["g"]
    assert len(g["scope"]) > MAX_LENGTH and len(g["layers"][0]["filter"]) > MAX_LENGTH
    r = _arrow(client.post(f"{base}/selections/refresh",
                           json={"query": recorded, "selection": info["selection"]}))
    assert sorted(r.column(0).to_pylist()) == sorted(t.column(0).to_pylist())


def test_a_long_filter_is_accepted_only_as_its_own_canonical_form(client, atlas) -> None:
    from constellation.viz.explore.grammar import MAX_LENGTH

    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    # written, past the limit: refused, as before
    text = " or ".join(f"cluster_id = {i}" for i in range(130))
    assert len(text) > MAX_LENGTH
    r = client.post(f"{base}/query/check", json={"filter": text})
    assert r.status_code == 422 and "at most 2000 characters" in r.json()["detail"]["error"]
    # the same canonical: accepted
    short = " or ".join(f"cluster_id = {i}" for i in range(90))
    canon = client.post(f"{base}/query/check", json={"filter": short}).json()["query"]["filter"]
    assert len(canon) > MAX_LENGTH
    r = client.post(f"{base}/query/check", json={"filter": canon})
    assert r.status_code == 200 and r.json()["query"]["filter"] == canon
    # canonical text with one space more is not its own canonical form
    r = client.post(f"{base}/query/check", json={"filter": canon.replace(" or ", "  or ", 1)})
    assert r.status_code == 422


def test_reconcile_and_refresh_across_a_refinalized_twin(client, tmp_path) -> None:
    a = explore_atlas(tmp_path / "a")
    sid = _open(client, a.atlas_dir)
    base = _base(sid, a.atlas_dir)
    first = client.get(f"{base}/columns").json()
    handle = _upload(client, base, [0, 1, 2, 3, 10, 11], first["population"])["selection"]
    twin = explore_atlas(tmp_path / "a", twin_of=a)
    now = client.get(f"{base}/columns").json()
    assert now["revision"] == twin.revision and now["population"] != first["population"]
    # ids are not used across populations
    got = _query(client, base, {"selections": {"s": handle}, "filter": "in set s"}, 409)
    assert "reconcile" in got["error"]
    # the first revision still answers it exactly
    t, _ = _query(client, base, {"revision": first["revision"], "selections": {"s": handle}, "filter": "in set s"})
    assert t.num_rows == 6
    # reconciled by consensus: the twin's odd ids name other clusters
    r = _arrow(client.post(f"{base}/selections/reconcile",
                           json={"selection": handle, "from_revision": first["revision"]}))
    info = _meta(r, "constellation.selection")
    assert r.column(0).to_pylist() == [0, 2, 10]
    assert info["population"] == now["population"] and info["unmatched"] == [1, 3, 11]
    assert info["provenance"] == {
        "kind": "reconcile", "from": handle, "from_population": first["population"],
        "from_revision": first["revision"], "by": "consensus_digest",
    }
    # refreshed across the populations, compared by consensus digest
    q = {"filter": "cluster_id < 4"}
    old = _arrow(client.post(f"{base}/selections/query", json={**q, "revision": first["revision"]}))
    old_h = _meta(old, "constellation.selection")["selection"]
    fresh = _arrow(client.post(f"{base}/selections/refresh",
                               json={"query": q, "selection": old_h, "from_revision": first["revision"]}))
    d = _meta(fresh, "constellation.selection")["diff"]
    assert d["by"] == "consensus_digest" and d["added"] == [1, 3] and d["removed"] == [1, 3]
    # without the old revision, the comparison is said to be unavailable
    fresh = _arrow(client.post(f"{base}/selections/refresh", json={"query": q, "selection": old_h}))
    assert _meta(fresh, "constellation.selection")["diff"]["by"] is None


# ── neighbourhoods ────────────────────────────────────────────────────


def test_neighbours_of_a_cluster(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    got = client.get(f"{base}/clusters/21/neighbours").json()
    assert got["revision"] == atlas.revision
    layers = {e["layer"]: e for e in got["layers"]}
    contained = layers["contained"]
    assert contained["directed"] and contained["family"] == "relation"
    assert sorted((e["cluster_id"], e["direction"]) for e in contained["edges"]) == [(20, "in"), (22, "out")]
    gene = layers["same_gene"]
    assert gene["family"] == "equivalence" and gene["total"] == 6
    assert client.get(f"{base}/clusters/999999/neighbours").status_code == 404
    # an id above 2**53 is a string in JSON
    big = client.get(f"{base}/clusters/19/neighbours").json()
    assert isinstance({e["layer"]: e for e in big["layers"]}["same_gene"]["members"][0]["attrs"]["gene_id"], str)


def test_a_selection_restores_exactly_on_a_revision_with_the_same_population(client, tmp_path) -> None:
    from constellation.sequencing.transcriptome.annotate.export import (
        StageContent,
        publish_stages,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    a = explore_atlas(tmp_path / "a")
    sid = _open(client, a.atlas_dir)
    base = _base(sid, a.atlas_dir)
    first = client.get(f"{base}/columns").json()
    handle = _upload(client, base, [4, 7, 9], first["population"])["selection"]
    publish_stages(
        open_atlas(a.atlas_dir),
        [StageContent("genome", files={}, record={"t": 1}, inputs={"t": 1})],
    )
    now = client.get(f"{base}/columns").json()
    assert now["revision"] != first["revision"] and now["population"] == first["population"]
    t, meta = _query(client, base, {"selections": {"s": handle}, "filter": "in set s",
                                    "sort": [["cluster_id", "ascending"]]})
    assert meta["revision"] == now["revision"] and t.column("index.cluster_id").to_pylist() == [4, 7, 9]
