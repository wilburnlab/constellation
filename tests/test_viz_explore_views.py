"""Explore v2's saved views over HTTP (docs/plans/explore-v2.md §3.11, P7):
the lifecycle, sidecars and their publication order, compare-and-swap, the
upgrade guard, a view of an unknown version kept, damaged sidecars."""

from __future__ import annotations

import io
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

sys.path.insert(0, str(Path(__file__).parent))
from _explore_fixtures import explore_atlas  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from constellation.viz.explore.selections import membership_digest  # noqa: E402
from constellation.viz.modalities.transcriptome import cache  # noqa: E402
from constellation.viz.server.app import create_app  # noqa: E402
from constellation.viz.server.session import derive_source_id  # noqa: E402
from constellation.viz.sessions import cache as C  # noqa: E402
from constellation.viz.sessions import views as V  # noqa: E402


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    return explore_atlas(tmp_path_factory.mktemp("explore-views"))


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "sessions"
    monkeypatch.setenv("CONSTELLATION_SESSIONS_HOME", str(root))
    return root


@pytest.fixture
def client(home) -> TestClient:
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


def _upload(client, base, ids, population):
    t = pa.table({"cluster_id": pa.array(ids, pa.int64())}).replace_schema_metadata(
        {"constellation.selection": json.dumps({"population": population, "provenance": {"kind": "hand"}})}
    )
    sink = io.BytesIO()
    with pa.ipc.new_stream(sink, t.schema) as w:
        w.write_table(t)
    r = client.post(f"{base}/selections", content=sink.getvalue(),
                    headers={"content-type": "application/vnd.apache.arrow.stream"})
    assert r.status_code == 200, r.text
    return r.json()


def _view(*selections, filter_="index.n_reads >= 2", **presentation) -> dict:
    return {
        "version": 1,
        "durable": {
            "semantics": 1,
            "query": {"filter": filter_, "columns": ["index.cluster_id"], "sort": []},
            "selections": list(selections),
        },
        "presentation": {"workspace": "explore", **presentation},
    }


def _save(client, atlas, view, *, slug=None, generation=None, status=201, label="mine"):
    body = {
        "modality": "transcriptome",
        "label": label,
        "sources": [{"path": str(atlas.atlas_dir), "kind": "atlas", "demux_dir": "/data/demux"}],
        "view": view,
    }
    if slug is not None:
        body["slug"] = slug
    if generation is not None:
        body["generation"] = generation
    r = client.post("/api/saved-sessions", json=body)
    assert r.status_code == status, r.text
    return r.json() if status == 201 else r.json()["detail"]


def _sel(name, ids, population, *, inline=False) -> dict:
    """A selection of a view; ``inline``: with its ids (a notebook's way),
    else only its handle (the server's held selection is used)."""
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    out = {
        "name": name,
        "digest": membership_digest(ids, population),
        "population": population,
        "count": int(ids.size),
        "provenance": {"kind": "hand"},
    }
    if inline:
        out["ids"] = [int(x) for x in ids]
    return out


def _sidecars(home: Path) -> list[str]:
    return sorted(p.name for p in home.iterdir() if p.name.endswith(".sel.parquet"))


def test_a_view_round_trips_and_its_selections_are_held_again(client, atlas, home) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    cat = client.get(f"{base}/columns").json()
    assert set(cat["stages"]) >= {"tables"}  # each stage's key, for §3.1's report
    up = _upload(client, base, [3, 1, 2], cat["population"])
    sel = {"name": "s1", "digest": up["selection"], "population": cat["population"],
           "count": 3, "provenance": {"kind": "hand"}, "revision": cat["revision"]}
    view = _view(sel, widths={"index.cluster_id": 90})
    view["durable"].update(revision=cat["revision"], population=cat["population"], stages=cat["stages"],
                           focus={"cluster_id": 2, "population": cat["population"]})
    saved = _save(client, atlas, view)
    assert saved["generation"] == 1 and saved["has_view"]
    raw = tomllib.loads((home / f"{saved['slug']}.toml").read_text())
    assert raw["schema_version"] == 3 and raw["generation"] == 1
    assert set(raw["view"]) == {"version", "durable", "presentation"}
    assert raw["sources"][0]["demux_dir"] == "/data/demux"

    # The server forgets every selection; reading the saved session holds
    # them again, so the client can name them at once.
    from constellation.viz.explore.budget import BUDGET

    BUDGET.clear()
    got = client.get(f"/api/saved-sessions/{saved['slug']}").json()
    assert got["generation"] == 1 and got["view_problem"] is None and got["damaged"] == []
    v = got["view"]
    assert v["presentation"] == {"workspace": "explore", "widths": {"index.cluster_id": 90}}
    assert v["durable"]["revision"] == cat["revision"] and v["durable"]["focus"]["cluster_id"] == 2
    assert v["durable"]["stages"] == cat["stages"]
    s = v["durable"]["selections"][0]
    assert s["ids"] == [1, 2, 3] and s["digest"] == up["selection"] and s["count"] == 3
    r = client.get(f"{base}/selections/{up['selection']}")
    assert r.status_code == 200
    t = pa.ipc.open_stream(io.BytesIO(r.content)).read_all()
    assert t.column("cluster_id").to_pylist() == [1, 2, 3]
    # and the source's demux_dir survived (P0's defect)
    assert got["sources"][0]["demux_dir"] == "/data/demux"


def test_a_handle_the_server_forgot_is_refused_until_uploaded(client, atlas) -> None:
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    pop = client.get(f"{base}/columns").json()["population"]
    sel = _sel("s1", [4, 5], pop)
    got = _save(client, atlas, _view(sel), status=409)
    assert got["error"] == "selection_unknown" and got["handle"] == sel["digest"]
    _upload(client, base, [4, 5], pop)
    assert _save(client, atlas, _view(sel))["generation"] == 1
    # ids that do not give the handle are refused
    bad = {**sel, "ids": [4, 6]}
    got = _save(client, atlas, _view(bad), status=422)
    assert "do not give its handle" in got["error"] and got["field"].endswith(".ids")


def test_a_large_selection_goes_to_a_sidecar_and_back(client, atlas, home) -> None:
    pop = "p" * 32
    big = _sel("big", np.arange(10, 6010), pop, inline=True)
    small = _sel("small", [1, 2], pop, inline=True)
    saved = _save(client, atlas, _view(big, small))
    slug = saved["slug"]
    files = _sidecars(home)
    assert files == [f"{slug}.1.{big['digest'][:16]}.sel.parquet"]
    raw = tomllib.loads((home / f"{slug}.toml").read_text())
    durable = json.loads(raw["view"]["durable"])
    rec = durable["selections"][0]["sidecar"]
    assert rec["count"] == 6000 and rec["generation"] == 1 and rec["schema"] == "cluster_id:int64"
    assert len(rec["sha256"]) == 64 and "ids" not in durable["selections"][0]
    assert durable["selections"][1]["ids"] == [1, 2]

    got = client.get(f"/api/saved-sessions/{slug}").json()["view"]["durable"]["selections"]
    assert got[0]["ids"] is None and got[0]["count"] == 6000
    assert got[1]["ids"] == [1, 2]

    # A save that keeps it names the same sidecar; one that shrinks it to
    # 5,000 or fewer moves it back into the TOML and removes the sidecar.
    _save(client, atlas, _view(big, small), slug=slug, generation=1)
    assert _sidecars(home) == files
    smaller = _sel("big", np.arange(10, 5010), pop, inline=True)
    _save(client, atlas, _view(smaller), slug=slug, generation=2)
    assert _sidecars(home) == []
    raw = tomllib.loads((home / f"{slug}.toml").read_text())
    assert len(json.loads(raw["view"]["durable"])["selections"][0]["ids"]) == 5000


def test_an_overwrite_names_the_generation_it_read(client, atlas, home) -> None:
    saved = _save(client, atlas, _view())
    slug = saved["slug"]
    got = _save(client, atlas, _view(), slug=slug, generation=7, status=409)
    assert got["error"] == "generation" and got["generation"] == 1 and got["saved_at"]
    got = _save(client, atlas, _view(), slug=slug, status=409)
    assert got["error"] == "generation" and "names the generation" in got["detail"]
    assert _save(client, atlas, _view(filter_=""), slug=slug, generation=1)["generation"] == 2
    view = client.get(f"/api/saved-sessions/{slug}").json()["view"]
    assert view["durable"]["query"]["filter"] == ""


def test_a_view_survives_a_layout_patch(client, atlas, home) -> None:
    pop = "q" * 32
    big = _sel("big", np.arange(6000), pop, inline=True)
    slug = _save(client, atlas, _view(big))["slug"]
    before = tomllib.loads((home / f"{slug}.toml").read_text())["view"]
    files = _sidecars(home)
    r = client.patch(f"/api/saved-sessions/{slug}/layout", json={"track_layout": []})
    assert r.status_code == 200 and r.json()["generation"] == 2
    after = tomllib.loads((home / f"{slug}.toml").read_text())["view"]
    assert after == before and _sidecars(home) == files
    assert client.get(f"/api/saved-sessions/{slug}").json()["damaged"] == []


def test_a_view_survives_a_change_to_its_live_session(client, atlas, home) -> None:
    """Changing the sources of a session opened from a saved one leaves the
    saved file as it was: only a save or a layout PATCH writes it."""
    pop = "q" * 32
    slug = _save(client, atlas, _view(_sel("big", np.arange(6000), pop, inline=True)))["slug"]
    path = home / f"{slug}.toml"
    before, files = path.read_bytes(), _sidecars(home)
    r = client.post(
        "/api/sessions/open",
        json={
            "modality": "transcriptome",
            "sources": [{"path": str(atlas.atlas_dir), "kind": "atlas"}],
            "saved_as": slug,
        },
    )
    assert r.status_code == 201, r.text
    sid = r.json()["session_id"]
    source_id = derive_source_id(atlas.atlas_dir.resolve(), "atlas")
    r = client.delete(f"/api/sessions/{sid}/sources/{source_id}")
    assert r.status_code == 200, r.text
    r = client.post(f"/api/sessions/{sid}/sources", json={"path": str(atlas.atlas_dir), "kind": "atlas"})
    assert r.status_code == 201, r.text
    assert path.read_bytes() == before and _sidecars(home) == files
    got = client.get(f"/api/saved-sessions/{slug}").json()
    assert got["view"] is not None and got["damaged"] == []


def test_a_view_of_an_unknown_version_is_refused_and_kept(client, atlas, home) -> None:
    home.mkdir(parents=True, exist_ok=True)
    slug = "future-view"
    orphan = home / f"{slug}.3.{'a' * 16}.sel.parquet"
    orphan.write_bytes(b"not ours to judge")
    (home / f"{slug}.toml").write_text(
        "schema_version = 3\ngeneration = 4\nmodality = \"transcriptome\"\nlabel = \"f\"\n"
        "saved_at = \"2027-01-01T00:00:00Z\"\n\n[[sources]]\n"
        f"path = \"{atlas.atlas_dir}\"\nkind = \"atlas\"\nlabel = \"a\"\n\n"
        "[view]\nversion = 9\ndurable = \"{\\\"shape\\\": \\\"new\\\"}\"\npresentation = \"{}\"\nextra = 1\n"
    )
    got = client.get(f"/api/saved-sessions/{slug}").json()
    assert got["view"] is None and "version 9" in got["view_problem"]
    assert got["sources"][0]["kind"] == "atlas"  # the sources still open
    r = client.patch(f"/api/saved-sessions/{slug}/layout", json={"track_layout": []})
    assert r.status_code == 200
    view = tomllib.loads((home / f"{slug}.toml").read_text())["view"]
    assert view == {"version": 9, "durable": '{"shape": "new"}', "presentation": "{}", "extra": 1}
    assert orphan.exists()  # a view it cannot read names files it cannot list
    # an overwrite without the generation is refused; with it, replaced
    assert _save(client, atlas, _view(), slug=slug, status=409)["error"] == "generation"
    assert _save(client, atlas, _view(), slug=slug, generation=5)["generation"] == 6


def test_a_newer_schema_is_never_rewritten(client, atlas, home) -> None:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "later.toml"
    text = 'schema_version = 4\ngeneration = 2\nmodality = "transcriptome"\nlabel = "l"\n'
    path.write_text(text)
    got = _save(client, atlas, _view(), slug="later", generation=2, status=409)
    assert got["error"] == "newer_schema"
    assert client.patch("/api/saved-sessions/later/layout", json={"track_layout": []}).status_code == 400
    assert path.read_text() == text


def test_a_read_and_an_overwrite_never_interleave(client, atlas, home, monkeypatch) -> None:
    # Codex, 2026-12-17: an overwrite between a read of the TOML and the
    # load of its sidecars swept the sidecar, and an intact selection was
    # reported damaged.
    import threading

    from constellation.viz.server.endpoints import saved_sessions as E

    pop = "r" * 32
    first = _sel("big", np.arange(6000), pop, inline=True)
    slug = _save(client, atlas, _view(first))["slug"]
    read_toml = threading.Event()
    go_on = threading.Event()
    real = V.load_view

    def paused(view, root):
        read_toml.set()  # the TOML is read; its sidecars not yet
        go_on.wait(10)
        return real(view, root)

    monkeypatch.setattr(V, "load_view", paused)
    got = {}
    reader = threading.Thread(target=lambda: got.update(E.get_saved(slug)), daemon=True)
    reader.start()
    assert read_toml.wait(10)
    second = _sel("big", np.arange(1, 6001), pop, inline=True)
    writer = threading.Thread(
        target=lambda: _save(client, atlas, _view(second), slug=slug, generation=1), daemon=True
    )
    writer.start()
    writer.join(1.0)  # an overwrite left free would be done by now
    go_on.set()
    reader.join(10)
    writer.join(10)
    assert not reader.is_alive() and not writer.is_alive()
    assert got["damaged"] == [] and got["generation"] == 1
    assert got["view"]["durable"]["selections"][0]["count"] == 6000
    monkeypatch.setattr(V, "load_view", real)
    again = client.get(f"/api/saved-sessions/{slug}").json()
    assert again["generation"] == 2 and again["damaged"] == []


def test_a_layout_patch_never_undoes_an_overwrite(client, atlas, home, monkeypatch) -> None:
    # the PATCH rewrites what it read; an overwrite in between is a 409
    import constellation.viz.sessions as S
    from constellation.viz.sessions import cache as SC

    slug = _save(client, atlas, _view(), label="before")["slug"]
    real = SC.read_saved

    def read_then_overwritten(s, **kw):
        out = real(s, **kw)
        monkeypatch.setattr(SC, "read_saved", real)
        _save(client, atlas, _view(filter_=""), slug=slug, generation=1, label="after")
        return out

    monkeypatch.setattr(SC, "read_saved", read_then_overwritten)
    monkeypatch.setattr(S, "read_saved", read_then_overwritten)
    r = client.patch(f"/api/saved-sessions/{slug}/layout", json={"track_layout": []})
    assert r.status_code == 409 and r.json()["detail"]["error"] == "generation"
    monkeypatch.setattr(S, "read_saved", real)
    got = client.get(f"/api/saved-sessions/{slug}").json()
    assert got["label"] == "after" and got["generation"] == 2


def test_a_stale_save_never_makes_a_deleted_view_again(client, atlas, home) -> None:
    # Codex, 2026-12-17: the generation was checked only when the file was
    # there, so an overwrite naming generation 1 after a delete made it again
    slug = _save(client, atlas, _view(), label="first")["slug"]
    assert client.delete(f"/api/saved-sessions/{slug}").status_code == 204
    got = _save(client, atlas, _view(filter_=""), slug=slug, generation=1, status=409)
    assert got["error"] == "generation" and got["generation"] == 1
    assert client.get(f"/api/saved-sessions/{slug}").status_code == 404


def test_a_slug_saved_again_after_a_delete_never_reuses_a_generation(client, atlas, home) -> None:
    # a client that read generation 1 of the deleted file must not overwrite
    # the new file, also at its first generation
    slug = _save(client, atlas, _view(), label="first")["slug"]
    assert client.delete(f"/api/saved-sessions/{slug}").status_code == 204
    again = _save(client, atlas, _view(), slug=slug, label="second")
    assert again["generation"] == 2
    got = _save(client, atlas, _view(filter_=""), slug=slug, generation=1, status=409)
    assert got["generation"] == 2
    assert client.get(f"/api/saved-sessions/{slug}").json()["label"] == "second"
    # deleted and saved again: on from 2, not from 1
    assert client.delete(f"/api/saved-sessions/{slug}").status_code == 204
    assert _save(client, atlas, _view(), slug=slug, label="third")["generation"] == 3


def test_a_layout_patch_never_makes_a_deleted_view_again(client, atlas, home, monkeypatch) -> None:
    import constellation.viz.sessions as S
    from constellation.viz.sessions import cache as SC

    slug = _save(client, atlas, _view(), label="before")["slug"]
    real = SC.read_saved

    def read_then_deleted(s, **kw):
        out = real(s, **kw)
        monkeypatch.setattr(S, "read_saved", real)
        assert client.delete(f"/api/saved-sessions/{slug}").status_code == 204
        return out

    monkeypatch.setattr(S, "read_saved", read_then_deleted)
    r = client.patch(f"/api/saved-sessions/{slug}/layout", json={"track_layout": []})
    assert r.status_code == 409 and r.json()["detail"]["error"] == "generation"
    assert client.get(f"/api/saved-sessions/{slug}").status_code == 404


def test_a_damaged_sidecar_is_named_and_its_selection_left_out(client, atlas, home) -> None:
    pop = "r" * 32
    big = _sel("big", np.arange(7000), pop, inline=True)
    small = _sel("small", [9], pop, inline=True)
    slug = _save(client, atlas, _view(big, small))["slug"]
    (sidecar,) = _sidecars(home)
    data = bytearray((home / sidecar).read_bytes())
    data[-20] ^= 0xFF
    (home / sidecar).write_bytes(bytes(data))
    got = client.get(f"/api/saved-sessions/{slug}").json()
    assert [s["name"] for s in got["view"]["durable"]["selections"]] == ["small"]
    (d,) = got["damaged"]
    assert d["name"] == "big" and d["file"] == sidecar and "SHA-256" in d["error"]
    (home / sidecar).unlink()
    got = client.get(f"/api/saved-sessions/{slug}").json()
    assert "missing" in got["damaged"][0]["error"]


def test_a_save_killed_at_each_step_leaves_a_complete_view(client, atlas, home, monkeypatch) -> None:
    pop = "s" * 32
    first = _sel("big", np.arange(6000), pop, inline=True)
    second = _sel("big", np.arange(1, 6001), pop, inline=True)
    slug = _save(client, atlas, _view(first))["slug"]
    one = _sidecars(home)

    def complete(expect_ids0: int) -> None:
        saved = C.read_saved(slug, root=home)
        loaded, damaged = V.load_view(saved.view, home)
        assert damaged == []
        assert int(loaded["durable"]["selections"][0]["ids"][0]) == expect_ids0

    # killed before the commit (after the new sidecar): the previous view,
    # an orphan sidecar beside it
    real_replace = C.os.replace

    def fail_on_toml(src, dst):
        if str(dst).endswith(".toml"):
            raise KeyboardInterrupt("killed")
        return real_replace(src, dst)

    monkeypatch.setattr(C.os, "replace", fail_on_toml)
    with pytest.raises(KeyboardInterrupt):
        C.write_saved(label="mine", modality="transcriptome", sources=[{"path": "/x", "kind": "atlas"}],
                      slug=slug, view=_view(second), expected_generation=1, root=home)
    monkeypatch.setattr(C.os, "replace", real_replace)
    complete(0)
    assert len(_sidecars(home)) == 2  # the orphan
    # killed after the commit, before the sweep: the new view, old sidecars
    real_sweep = C._sweep
    monkeypatch.setattr(C, "_sweep", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("killed")))
    with pytest.raises(KeyboardInterrupt):
        C.write_saved(label="mine", modality="transcriptome", sources=[{"path": "/x", "kind": "atlas"}],
                      slug=slug, view=_view(second), expected_generation=1, root=home)
    monkeypatch.setattr(C, "_sweep", real_sweep)
    complete(1)
    assert set(one) <= set(_sidecars(home))
    # the next save sweeps what the file does not name, and nothing else
    other = home / "someone-else.1.0123456789abcdef.sel.parquet"
    other.write_bytes(b"x")
    keep = home / f"{slug}.notes.txt"
    keep.write_text("mine")
    C.write_saved(label="mine", modality="transcriptome", sources=[{"path": "/x", "kind": "atlas"}],
                  slug=slug, view=_view(second), expected_generation=2, root=home)
    complete(1)
    left = _sidecars(home)
    assert len([f for f in left if f.startswith(f"{slug}.")]) == 1 and other.name in left
    assert keep.exists()
    assert not [p for p in home.iterdir() if ".tmp-" in p.name]


def test_delete_removes_the_file_then_its_sidecars(client, atlas, home) -> None:
    pop = "t" * 32
    slug = _save(client, atlas, _view(_sel("big", np.arange(6000), pop, inline=True)))["slug"]
    other = home / "other.1.0123456789abcdef.sel.parquet"
    other.write_bytes(b"x")
    assert len(_sidecars(home)) == 2
    assert client.delete(f"/api/saved-sessions/{slug}").status_code == 204
    assert not (home / f"{slug}.toml").exists()
    assert _sidecars(home) == [other.name]


def test_a_genome_save_without_a_view_still_overwrites(client, home) -> None:
    # Pre-view clients overwrite a file holding no view without a generation.
    body = {"label": "g", "reference_handle": "h@x-1", "sources": [{"path": "/p", "kind": "align"}]}
    slug = client.post("/api/saved-sessions", json=body).json()["slug"]
    r = client.post("/api/saved-sessions", json={**body, "slug": slug})
    assert r.status_code == 201 and r.json()["generation"] == 2
    r = client.post("/api/saved-sessions", json={**body, "view": {"version": 1, "durable": {}}})
    assert r.status_code == 400 and "keeps no views" in r.text


def test_a_view_keeps_its_open_page(client, atlas, home) -> None:
    """§3.11: the page instance (frame, members, population) is durable
    state. Its members are kept in the JSON (a page holds at most 1,000),
    held again when the view is read, and reopen the same instance."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.modalities.transcriptome import pages

    pages.PAGES.clear()
    sid = _open(client, atlas.atlas_dir)
    base = _base(sid, atlas.atlas_dir)
    pop = client.get(f"{base}/columns").json()["population"]
    up = _upload(client, base, [1, 2, 3, 4], pop)
    r = client.post(f"{base}/pages", json={"selection": up["selection"], "frame": 3})
    assert r.status_code == 200, r.text
    meta = r.json()
    members = {"name": "page", "digest": meta["members"]["selection"], "population": pop,
               "count": meta["n_members"], "provenance": meta["members"]["provenance"]}
    view = _view()
    view["durable"]["page"] = {"members": members, "frame": 3, "population": pop, "label": "selection s"}
    saved = _save(client, atlas, view)

    BUDGET.clear()
    pages.PAGES.clear()
    got = client.get(f"/api/saved-sessions/{saved['slug']}").json()
    assert got["damaged"] == []
    page = got["view"]["durable"]["page"]
    assert page["frame"] == 3 and page["label"] == "selection s"
    assert page["members"]["ids"] == [1, 2, 3, 4] and page["members"]["digest"] == members["digest"]
    again = client.post(f"{base}/pages", json={"selection": page["members"]["digest"], "frame": 3})
    assert again.status_code == 200, again.text
    assert again.json()["page"] == meta["page"]

    # a frame outside the members, or members the server does not hold
    bad = _view()
    bad["durable"]["page"] = {**view["durable"]["page"], "frame": 9}
    assert "not among its members" in _save(client, atlas, bad, status=422)["error"]
    forgotten = _view()
    forgotten["durable"]["page"] = {**view["durable"]["page"],
                                    "members": _sel("page", [5, 6], pop)}
    assert _save(client, atlas, forgotten, status=409)["error"] == "selection_unknown"

    # members whose ids no longer give their handle: the page is dropped, said
    path = home / f"{saved['slug']}.toml"
    raw = tomllib.loads(path.read_text())
    durable = json.loads(raw["view"]["durable"])
    durable["page"]["members"]["ids"] = [1, 2]
    text = path.read_text().replace(raw["view"]["durable"].replace("\\", "\\\\").replace('"', '\\"'),
                                    json.dumps(json.dumps(durable, sort_keys=True))[1:-1])
    path.write_text(text)
    got = client.get(f"/api/saved-sessions/{saved['slug']}").json()
    assert got["view"]["durable"]["page"] is None
    assert [d["name"] for d in got["damaged"]] == ["page"]
