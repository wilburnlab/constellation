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
    assert cols["quant.level.genotype.v-WT.count"]["label"] == "genotype = WT · count"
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
    wt = ex.read(cat["quant.level.genotype.v-WT.count"]).to_pylist()
    assert wt[0] == BIG_COUNT + ex.read(cat["quant.sample.1.count"])[0].as_py()
    state = ex.read(cat["feature.annotation.orf__state"])
    assert pa.types.is_dictionary(state.type)
    assert ex.read(cat.resolve("n_reads")).to_pylist()[0] == 500


def _level_columns(ex) -> dict[str, list]:
    return {
        c.id: ex.read(c).to_pylist()
        for c in ex.catalogue
        if c.id.startswith("quant.level.") or c.id.startswith("quant.missing.")
    }


def test_a_level_column_is_named_by_its_value_not_its_place(tmp_path) -> None:
    # Codex, 2026-12-17: levels were numbered in the order the metadata TSV
    # first gave them, so ``quant.level.genotype.0.fraction`` was WT's
    # fraction in one file and KO's in the same assignments reordered.
    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.viz.modalities.transcriptome.explore.atlas import AtlasExplore

    a = AtlasExplore(open_atlas(explore_atlas(tmp_path / "a").atlas_dir))
    b = AtlasExplore(open_atlas(explore_atlas(tmp_path / "b", reverse_metadata=True).atlas_dir))
    # the same assignments, the levels recorded in the other order
    assert a.samples().metadata.levels["genotype"] == ["WT", "KO", "KI"]
    assert b.samples().metadata.levels["genotype"] == ["KI", "KO", "WT"]
    # every level column names the same level, with the same values
    got_a, got_b = _level_columns(a), _level_columns(b)
    assert got_a == got_b
    for cid in got_a:
        assert a.catalogue[cid].label == b.catalogue[cid].label
        assert a.catalogue[cid].extra == b.catalogue[cid].extra
    wt = a.catalogue["quant.level.genotype.v-WT.fraction"]
    assert wt.label == "genotype = WT · fraction" and wt.extra["level"] == "WT"
    # a positional id of before names nothing
    assert not any(".genotype.0." in cid or ".genotype.1." in cid for cid in a.catalogue.columns)


def test_a_level_keeps_its_id_when_others_come_and_go(tmp_path) -> None:
    from _explore_fixtures import GENOTYPE

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.viz.modalities.transcriptome.explore.atlas import AtlasExplore

    a = AtlasExplore(open_atlas(explore_atlas(tmp_path / "a").atlas_dir))
    # KI gone (sample 5 null) and a level added before the others (sample 4)
    other = {**GENOTYPE, 4: "AA", 5: None}
    b = AtlasExplore(open_atlas(explore_atlas(tmp_path / "b", genotype=other).atlas_dir))
    ids_a = {c.id for c in a.catalogue if c.id.startswith("quant.level.")}
    ids_b = {c.id for c in b.catalogue if c.id.startswith("quant.level.")}
    assert {i for i in ids_a - ids_b} == {f"quant.level.genotype.v-KI.{m}" for m in ("count", "mean_cpm", "fraction")}
    assert {i for i in ids_b - ids_a} == {f"quant.level.genotype.v-AA.{m}" for m in ("count", "mean_cpm", "fraction")}
    # WT and KO keep their ids, and their counts (their samples did not change)
    for level in ("WT", "KO"):
        cid = f"quant.level.genotype.v-{level}.count"
        assert a.read(a.catalogue[cid]).to_pylist() == b.read(b.catalogue[cid]).to_pylist()


def test_level_tokens() -> None:
    from constellation.viz.explore.catalogue import ID_PART
    from constellation.viz.modalities.transcriptome.explore import quant as Q

    assert Q.level_token("WT") == "v-WT" and Q.level_token("ko-2_b") == "v-ko-2_b"
    assert Q.level_token(True) == "true" and Q.level_token(False) == "false"
    odd = ["KI α", "a.b", "", "x" * 49, "WT ", "wt"]
    tokens = [Q.level_token(v) for v in odd]
    assert all(ID_PART.fullmatch(t) for t in tokens)
    assert len(set(tokens)) == len(odd)  # "wt" and "WT" are two levels
    assert tokens[0].startswith("h-") and Q.level_token("KI α") == tokens[0]  # stable


def test_a_positional_level_id_is_refused_not_read_as_another_level(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    r = client.post(
        f"{base}/query/check",
        json={"columns": ["index.cluster_id"], "filter": "quant.level.genotype.0.fraction > 0.5"},
    )
    assert r.status_code == 422 and r.json()["detail"]["field"] == "filter"
    assert "quant.level.genotype.0.fraction" in r.json()["detail"]["error"]


# ── the query (§3.3) ──────────────────────────────────────────────────


def _query(client, base, body, status=200):
    r = client.post(f"{base}/query", json=body)
    assert r.status_code == status, r.text
    if status != 200:
        return r.json()["detail"]
    t = pa.ipc.open_stream(io.BytesIO(r.content)).read_all()
    import json

    return t, json.loads(t.schema.metadata[b"constellation.query"]), r.headers


def test_a_query_answers_rows_with_its_identity(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    body = {
        "columns": ["n_reads", "homology.swissprot__identity", "read_vote__leading_gene_id"],
        "filter": "homology.swissprot__identity >= 0 or read_vote__leading_gene_id is not null",
        "sort": [["n_reads", "descending"]],
        "window": {"offset": 0, "limit": 10},
    }
    t, meta, headers = _query(client, base, body)
    assert t.column_names == [
        "index.cluster_id",
        "index.n_reads",
        "feature.annotation.homology.swissprot__identity",
        "feature.annotation.read_vote__leading_gene_id",
    ]
    assert t.schema.field("feature.annotation.read_vote__leading_gene_id").type == pa.int64()
    reads = t.column("index.n_reads").to_pylist()
    assert reads == sorted(reads, reverse=True) and t.num_rows == 10
    assert headers["x-total-rows"] == str(meta["total"]) and meta["kind"] == "rows"
    assert headers["x-query-id"] == meta["id"] and headers["x-atlas-revision"] == atlas.revision
    assert meta["filter"] == (
        "(feature.annotation.homology.swissprot__identity >= 0 or "
        "feature.annotation.read_vote__leading_gene_id is not null)"
    )
    # ids past 2^53 arrive exact
    genes, _, _ = _query(
        client, base, {"columns": ["read_vote__leading_gene_id"], "filter": f"read_vote__leading_gene_id = {2**53 + 7}"}
    )
    assert set(genes.column("feature.annotation.read_vote__leading_gene_id").to_pylist()) == {2**53 + 7}
    # the next page: the same rows, the same total
    t2, meta2, _ = _query(client, base, {**body, "window": {"offset": 10, "limit": 10}})
    assert meta2["rows_id"] == meta["rows_id"] and meta2["total"] == meta["total"]
    whole, _, _ = _query(client, base, {**body, "window": {"offset": 0, "limit": 5000}})
    assert whole.column("index.cluster_id").to_pylist()[10:20] == t2.column("index.cluster_id").to_pylist()


def test_groups_and_their_members(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    groups, meta, _ = _query(
        client,
        base,
        {"group_by": "read_vote__leading_gene", "columns": ["n_reads", "quant.sample.0.count"],
         "group_sort": [["size", "descending"]]},
    )
    assert meta["kind"] == "groups"
    assert groups.column_names == ["key", "size", "reads", "deepest", "index.n_reads", "quant.sample.0.count"]
    sizes = groups.column("size").to_pylist()
    assert sizes == sorted(sizes, reverse=True) and sum(sizes) == 60
    for g in groups.to_pylist():
        members, mmeta, _ = _query(
            client,
            base,
            {"group_by": "read_vote__leading_gene", "group_key": g["key"], "columns": ["n_reads"],
             "sort": [["n_reads", "descending"]], "window": {"limit": 5000}},
        )
        assert mmeta["kind"] == "members" and members.num_rows == g["size"]
        assert sum(members.column("index.n_reads").to_pylist()) == g["reads"] == g["index.n_reads"]
        assert members.column("index.cluster_id")[0].as_py() == g["deepest"]


def test_query_refusals(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    got = _query(client, base, {"filter": "n_reads > 1 and nope = 2"}, 422)
    assert got["position"] == 16 and got["field"] == "filter"
    assert _query(client, base, {"sort": [["consensus_digest", "ascending"]]}, 422)["field"] == "sort[0]"
    assert _query(client, base, {"population": "0" * 32}, 409)["field"] == "population"
    assert _query(client, base, {"window": {"limit": 10**6}}, 422)["field"] == "limit"
    r = client.post(f"{base}/query", content=b"{", headers={"content-type": "application/json"})
    assert r.status_code == 422
    r = client.post(f"{base}/query", json={"revision": "20990101T000000Z-00000000"})
    assert r.status_code == 404


def test_a_query_past_the_budget_is_refused_with_what_it_needs(client, atlas) -> None:
    from constellation.viz.explore.budget import BUDGET

    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    limit = BUDGET.limit
    try:
        BUDGET.set_limit(1)
        got = _query(client, base, {"filter": 'homology.swissprot__target = "x"'}, 507)
        assert got["needed"] > 1 and "needs" in got["error"]
    finally:
        BUDGET.set_limit(limit)


def test_a_query_names_the_revision_that_answered_and_a_pinned_one_keeps_it(client, tmp_path) -> None:
    from constellation.viz.explore.budget import BUDGET

    a = explore_atlas(tmp_path / "a")
    sid = _open(client, a.atlas_dir)
    base = _base(sid, a.atlas_dir)
    body = {"columns": ["n_reads"], "filter": "n_reads >= 1", "sort": [["n_reads", "descending"]]}
    _, first, _ = _query(client, base, body)
    assert first["revision"] == a.revision
    old = str(a.revision_dir.resolve())
    twin = explore_atlas(tmp_path / "a", twin_of=a)
    _, now, headers = _query(client, base, body)
    assert now["revision"] == twin.revision != first["revision"]
    assert now["population"] != first["population"] and headers["x-atlas-revision"] == twin.revision
    # what Explore held of the superseded revision is released
    def held_of(d):
        return [k for k in list(BUDGET._entries) if isinstance(k, tuple) and k and k[0] == ("atlas", d)]

    assert not held_of(old) and held_of(str(twin.revision_dir.resolve()))
    # pinned to the first revision: answered there
    _, pinned, _ = _query(client, base, {**body, "revision": first["revision"]})
    assert pinned["revision"] == first["revision"] and pinned["population"] == first["population"]
    # the first population on the current revision: a conflict, not a reinterpretation
    assert _query(client, base, {**body, "population": first["population"]}, 409)["field"] == "population"


# ── the quantity matrix in the budget (Codex, 2026-12-17) ─────────────


def _fresh_source(tmp_path):
    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.modalities.transcriptome.explore.atlas import AtlasExplore

    BUDGET.clear()
    ex = AtlasExplore(open_atlas(explore_atlas(tmp_path).atlas_dir))
    ex.index  # pinned: what an open source holds anyway
    return ex


def test_a_quantity_matrix_past_the_budget_leaves_it_usable(tmp_path, monkeypatch) -> None:
    # The matrix was pinned, which admits past the budget: one quantity
    # column left no room for any other query until the source closed.
    from constellation.viz.explore.budget import BUDGET, BudgetExceeded
    from constellation.viz.explore.engine import Run

    ex = _fresh_source(tmp_path)
    feature = "feature.annotation.orf__state"
    feature_bytes = ex.read(ex.catalogue[feature]).nbytes
    matrix_bytes = 8 * ex.n_rows * (len(ex.quant_samples()[0]) + 1)
    room = feature_bytes + 512
    assert room < matrix_bytes
    monkeypatch.setattr(BUDGET, "limit", BUDGET.held() + room)
    with BUDGET.lease() as lease:
        with pytest.raises(BudgetExceeded, match="quantity matrix"):
            Run(ex, lease, budget=BUDGET).column("quant.sample.0.count")
    assert (ex.key, "matrix") not in BUDGET
    # an unrelated cold column still loads
    with BUDGET.lease() as lease:
        got = Run(ex, lease, budget=BUDGET).column(feature)
    assert len(got) == ex.n_rows
    BUDGET.clear()


def test_a_quantity_matrix_is_let_go_when_nothing_holds_it(tmp_path) -> None:
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.engine import Run

    ex = _fresh_source(tmp_path)
    before = BUDGET.held()
    with BUDGET.lease() as lease:
        Run(ex, lease, budget=BUDGET).column("quant.sample.0.count")
    # cached while there is room, but held by nothing: evictable
    assert (ex.key, "matrix") in BUDGET
    assert BUDGET.held() == before
    BUDGET.set_limit(BUDGET.held())  # no room: everything unheld goes
    assert (ex.key, "matrix") not in BUDGET
    from constellation.viz.explore.budget import DEFAULT_BYTES

    BUDGET.set_limit(DEFAULT_BYTES)
    # and is made again when asked
    with BUDGET.lease() as lease:
        Run(ex, lease, budget=BUDGET).column("quant.sample.1.count")
    assert BUDGET.computed[(ex.key, "matrix")] == 2
    BUDGET.clear()
