"""Constellation pages over HTTP (docs/plans/explore-v2.md §3.7, P8): an
instance opened from a held selection, its limits, its frame, its tables,
eviction, revisions and cancellation."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

sys.path.insert(0, str(Path(__file__).parent))
from _explore_fixtures import explore_atlas  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from constellation.viz.modalities.transcriptome import cache, pages  # noqa: E402
from constellation.viz.server.app import create_app  # noqa: E402
from constellation.viz.server.session import derive_source_id  # noqa: E402

_RNG = np.random.default_rng(11)


def _rand(n: int) -> str:
    return "".join(_RNG.choice(list("ACGT"), n))


def _family() -> dict[int, str]:
    f = _rand(600)
    return {
        0: f,
        1: f[:200] + ("A" if f[200] != "A" else "C") + f[201:],
        2: f[:300] + f[306:],
        3: f[100:],
        4: _rand(500),  # unrelated
        5: f[:450] + "GGATCC" + f[450:],
        6: f,  # a twin of the frame
        7: _rand(30) + f,
    }


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    return explore_atlas(tmp_path_factory.mktemp("pages"), consensus=_family(), annotation=False)


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    return explore_atlas(tmp_path_factory.mktemp("pages-plain"), annotation=False)


@pytest.fixture
def client() -> TestClient:
    from constellation.viz.explore.budget import BUDGET

    cache.clear_all()
    BUDGET.clear()
    pages.PAGES.clear()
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


def _upload(client, base, ids, population) -> str:
    t = pa.table({"cluster_id": pa.array(ids, pa.int64())}).replace_schema_metadata(
        {"constellation.selection": json.dumps({"population": population})}
    )
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, t.schema) as w:
        w.write_table(t)
    r = client.post(f"{base}/selections", content=sink.getvalue())
    assert r.status_code == 200, r.text
    return r.json()["selection"]


def _population(client, base) -> str:
    return client.get(f"{base}/columns").json()["population"]


def _depths(atlas) -> dict[int, int]:
    t = pq.read_table(atlas.revision_dir / "tables" / "index.parquet", columns=["cluster_id", "n_reads"])
    return dict(zip(t.column("cluster_id").to_pylist(), t.column("n_reads").to_pylist()))


def _deepest(depths: dict[int, int], ids) -> int:
    return min(ids, key=lambda c: (-depths[c], c))


def _page(client, base, body, status=200):
    r = client.post(f"{base}/pages", json=body)
    assert r.status_code == status, r.text
    return r.json() if status == 200 else r.json()["detail"]


def _rebuild(frame: str, row: dict, deps: list[dict], ins: list[dict]) -> str:
    from constellation.sequencing.transcriptome.atlas.group import rebuild_member

    return rebuild_member(
        frame,
        row["span_lo"],
        row["span_hi"],
        row["end5_bases"],
        row["end3_bases"],
        [(d["col"], d["allele"], d["base"]) for d in deps],
        [(x["before_col"], x["bases"].decode("latin-1")) for x in ins],
    )


def test_a_page_opens_on_its_deepest_cluster_and_rebuilds_every_member(client, family) -> None:
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    pop = _population(client, base)
    ids = list(range(8))
    handle = _upload(client, base, ids, pop)
    meta = _page(client, base, {"selection": handle})
    depths = _depths(family)
    frame = _deepest(depths, ids)
    assert meta["frame"] == frame and meta["frame_kind"] == "de_novo"
    assert meta["frame_sequence"] == family.consensus[frame]
    assert meta["revision"] == family.revision and meta["population"] == pop
    assert meta["n_source"] == 8 and meta["n_members"] == 8 and meta["left_out"] == 0
    assert meta["sequence_source"] == "fasta" and meta["warnings"] == []
    # its members are held as a selection a query can name
    assert meta["members"]["count"] == 8 and meta["members"]["population"] == pop
    got = client.get(f"{base}/selections/{meta['members']['selection']}")
    assert sorted(_arrow(got).column("cluster_id").to_pylist()) == ids
    rows = _arrow(client.get(f"{base}/pages/{meta['page']}/rows")).to_pylist()
    deps = _arrow(client.get(f"{base}/pages/{meta['page']}/departures")).to_pylist()
    ins = _arrow(client.get(f"{base}/pages/{meta['page']}/insertions")).to_pylist()
    assert rows[0]["cluster_id"] == frame
    assert {r["cluster_id"] for r in rows} == set(ids)
    assert meta["n_aligned"] + meta["n_unaligned"] == 8
    for i, r in enumerate(rows):
        if not r["aligned"]:
            assert r["sequence"] == family.consensus[r["cluster_id"]]
            continue
        d = [x for x in deps if x["read_idx"] == i]
        x = [y for y in ins if y["read_idx"] == i]
        assert _rebuild(meta["frame_sequence"], r, d, x) == family.consensus[r["cluster_id"]]


def test_the_same_source_and_frame_open_the_same_instance(client, family) -> None:
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    pop = _population(client, base)
    handle = _upload(client, base, [0, 1, 2, 3], pop)
    a = _page(client, base, {"selection": handle})
    b = _page(client, base, {"selection": handle})
    assert a["page"] == b["page"]
    c = _page(client, base, {"selection": handle, "frame": 3})
    assert c["page"] != a["page"] and c["frame"] == 3
    rows = _arrow(client.get(f"{base}/pages/{c['page']}/rows"))
    assert rows.column("cluster_id")[0].as_py() == 3


def test_a_frame_outside_the_source_and_bad_requests_are_refused(client, family) -> None:
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    handle = _upload(client, base, [0, 1, 2], _population(client, base))
    got = _page(client, base, {"selection": handle, "frame": 5}, status=422)
    assert got["field"] == "frame"
    got = _page(client, base, {"selection": handle, "frame": "x"}, status=422)
    assert got["field"] == "frame"
    got = _page(client, base, {"selection": "f" * 32}, status=409)
    assert got["error"] == "selection_unknown"
    got = _page(client, base, {"selection": "nope"}, status=422)
    assert got["field"] == "selection"
    r = client.get(f"{base}/pages/{'0' * 24}/sideways")
    assert r.status_code == 404


def test_a_large_source_opens_its_deepest_and_says_what_it_left_out(client, plain, monkeypatch) -> None:
    monkeypatch.setattr(pages, "MAX_PAGE_MEMBERS", 10)
    sid = _open(client, plain.atlas_dir)
    base = _base(sid, plain.atlas_dir)
    ids = list(range(40))
    handle = _upload(client, base, ids, _population(client, base))
    depths = _depths(plain)
    meta = _page(client, base, {"selection": handle})
    assert meta["n_source"] == 40 and meta["n_members"] == 10 and meta["left_out"] == 30
    rows = _arrow(client.get(f"{base}/pages/{meta['page']}/rows"))
    kept = set(rows.column("cluster_id").to_pylist())
    ranked = sorted(ids, key=lambda c: (-depths[c], c))
    assert kept == set(ranked[:10])
    # a chosen frame outside the deepest is kept, with the 9 deepest others
    shallow = ranked[-1]
    meta = _page(client, base, {"selection": handle, "frame": shallow})
    rows = _arrow(client.get(f"{base}/pages/{meta['page']}/rows"))
    assert rows.column("cluster_id")[0].as_py() == shallow
    assert set(rows.column("cluster_id").to_pylist()) == set(ranked[:9]) | {shallow}


def test_an_evicted_page_is_unknown_and_opens_again(client, family, monkeypatch) -> None:
    monkeypatch.setattr(pages.PAGES, "size", 1)
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    pop = _population(client, base)
    a = _page(client, base, {"selection": _upload(client, base, [0, 1], pop)})
    b = _page(client, base, {"selection": _upload(client, base, [2, 3], pop)})
    r = client.get(f"{base}/pages/{a['page']}/rows")
    assert r.status_code == 404 and r.json()["detail"]["error"] == "page_unknown"
    assert client.get(f"{base}/pages/{b['page']}/rows").status_code == 200
    again = _page(client, base, {"selection": _upload(client, base, [0, 1], pop)})
    assert again["page"] == a["page"]
    assert client.get(f"{base}/pages/{a['page']}/rows").status_code == 200


def test_a_page_names_its_revision_and_a_missing_one_is_refused(client, family) -> None:
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    handle = _upload(client, base, [0, 1], _population(client, base))
    meta = _page(client, base, {"selection": handle, "revision": family.revision})
    r = client.get(f"{base}/pages/{meta['page']}/rows")
    assert r.headers["X-Atlas-Revision"] == family.revision
    r = client.post(f"{base}/pages", json={"selection": handle, "revision": "20200101T000000Z-00000000"})
    assert r.status_code == 404


def test_a_selection_of_another_population_is_a_conflict(client, family, monkeypatch) -> None:
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import Selection, hold

    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    sel = hold(BUDGET, Selection.make(np.array([0, 1]), "0" * 32, {}))
    got = _page(client, base, {"selection": sel.digest}, status=409)
    assert "population" in got["error"]


def test_a_sequences_parquet_fallback_warns(client, tmp_path) -> None:
    built = explore_atlas(tmp_path, consensus=_family(), annotation=False, fasta=False)
    sid = _open(client, built.atlas_dir)
    base = _base(sid, built.atlas_dir)
    handle = _upload(client, base, [0, 1, 2], _population(client, base))
    meta = _page(client, base, {"selection": handle})
    assert meta["sequence_source"] == "parquet"
    assert any("fasta" in w for w in meta["warnings"])


def test_a_page_whose_client_goes_away_is_cancelled(family) -> None:
    """The alignment checks the request's token between members: a client
    that has gone stops it, and nothing is cached."""
    from constellation.viz.modalities.transcriptome import endpoints as E

    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import Selection, hold

    cache.clear_all()
    BUDGET.clear()
    pages.PAGES.clear()
    app = create_app({})
    client = TestClient(app)
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    pop = _population(client, base)
    sel = hold(BUDGET, Selection.make(np.arange(8), pop, {}))

    seen = []

    def slow_align(atlas, frame, members, *, check=None):
        import time

        for _ in range(200):
            time.sleep(0.02)
            check()
        seen.append("finished")

    import constellation.sequencing.transcriptome.atlas.read as R

    class Gone:
        def __init__(self, body: dict) -> None:
            self.body = json.dumps(body).encode()
            self.app = app
            self.state = app.state

        async def json(self):
            return json.loads(self.body)

        async def is_disconnected(self):
            return True

    original = R.align_group
    R.align_group = slow_align
    try:
        with pytest.raises(E.HTTPException) as err:
            asyncio.run(E.open_page(Gone({"selection": sel.digest}), sid, base.rsplit("/", 1)[1]))
    finally:
        R.align_group = original
    assert err.value.status_code == 499
    assert seen == [] and len(pages.PAGES._pages) == 0


def test_what_a_page_says_of_its_source_is_the_requests(client, plain, monkeypatch) -> None:
    # Codex, 2026-12-17: the instance's id does not record its source's
    # size, and a cached page answered with the first source's counts.
    monkeypatch.setattr(pages, "MAX_PAGE_MEMBERS", 10)
    sid = _open(client, plain.atlas_dir)
    base = _base(sid, plain.atlas_dir)
    pop = _population(client, base)
    first = _page(client, base, {"selection": _upload(client, base, list(range(40)), pop)})
    assert (first["n_source"], first["n_members"], first["left_out"]) == (40, 10, 30)
    rows = _arrow(client.get(f"{base}/pages/{first['page']}/rows"))
    kept = sorted(rows.column("cluster_id").to_pylist())
    again = _page(client, base, {"selection": _upload(client, base, kept, pop)})
    assert again["page"] == first["page"]  # the same instance, its tables shared
    assert (again["n_source"], again["n_members"], again["left_out"]) == (10, 10, 0)
    # and the first source asked again says its own counts again
    third = _page(client, base, {"selection": _upload(client, base, list(range(40)), pop)})
    assert (third["n_source"], third["left_out"]) == (40, 30)


class _Request:
    """What ``open_page`` reads of a request, from a client that stays."""

    def __init__(self, app, body: dict) -> None:
        self.body = json.dumps(body).encode()
        self.app = app
        self.state = app.state

    async def json(self):
        return json.loads(self.body)

    async def is_disconnected(self):
        return False


def test_pages_are_aligned_within_the_heavy_slots_and_once_each(family, monkeypatch) -> None:
    # Codex, 2026-12-17: a page's alignment ran beside the budget: every
    # cold request aligned at once, the same page as often as it was asked.
    import threading
    import time

    import constellation.sequencing.transcriptome.atlas.read as R
    from constellation.viz.explore import budget as B
    from constellation.viz.explore.selections import Selection, hold
    from constellation.viz.modalities.transcriptome import endpoints as E

    one = B.MemoryBudget(B.DEFAULT_BYTES, heavy=1)
    monkeypatch.setattr(B, "BUDGET", one)
    cache.clear_all()
    pages.PAGES.clear()
    app = create_app({})
    client = TestClient(app)
    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    key = base.rsplit("/", 1)[1]
    pop = _population(client, base)
    sources = [[0, 1], [2, 3], [0, 1], [0, 1]]  # two pages, one asked thrice
    handles = [hold(one, Selection.make(np.array(ids), pop, {})).digest for ids in sources]

    lock = threading.Lock()
    inside = {"now": 0, "most": 0, "calls": 0}
    original = R.align_group

    def slow_align(atlas, frame, members, *, check=None):
        with lock:
            inside["now"] += 1
            inside["calls"] += 1
            inside["most"] = max(inside["most"], inside["now"])
        try:
            time.sleep(0.3)
            return original(atlas, frame, members, check=check)
        finally:
            with lock:
                inside["now"] -= 1

    monkeypatch.setattr(R, "align_group", slow_align)
    got, errors = [], []

    def ask(handle):
        try:
            got.append(asyncio.run(E.open_page(_Request(app, {"selection": handle}), sid, key)))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=ask, args=(h,)) for h in handles]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and len(got) == 4
    assert inside["calls"] == 2  # one alignment per page
    assert inside["most"] == 1  # one heavy slot
    assert len({r["page"] for r in got}) == 2


def test_a_page_the_budget_let_go_is_unknown_and_opens_again(client, family) -> None:
    from constellation.viz.explore.budget import BUDGET

    sid = _open(client, family.atlas_dir)
    base = _base(sid, family.atlas_dir)
    pop = _population(client, base)
    handle = _upload(client, base, [0, 1, 2], pop)
    meta = _page(client, base, {"selection": handle})
    assert any(k[1:2] == ("page",) for k in list(BUDGET._entries) if isinstance(k, tuple))
    BUDGET.drop(lambda k: isinstance(k, tuple) and k[1:2] == ("page",))
    r = client.get(f"{base}/pages/{meta['page']}/rows")
    assert r.status_code == 404 and r.json()["detail"]["error"] == "page_unknown"
    again = _page(client, base, {"selection": handle})
    assert again["page"] == meta["page"]
    assert client.get(f"{base}/pages/{meta['page']}/rows").status_code == 200
