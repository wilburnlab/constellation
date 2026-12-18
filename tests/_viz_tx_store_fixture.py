"""The transcriptome browser's store-shaped fixture: one cluster's support
view as the server sends it from an atlas (``atlas.read.atlas_support_tables``,
wire v2), for the vitest suite under
``constellation/viz/frontend/src/modalities/transcriptome/__fixtures__/data/``.

Built from ``test_transcriptome_atlas``'s hand-built members (substitutions
to IUPAC, N and lower case, deletions, interior insertions, both clips),
published as a revision of a fixed name, with cluster 7's reads given every
placement bit, every role and the columns the browser draws. The drift
guard (``tests/test_viz_frontend_fixtures.py``) rebuilds it and compares;
``scripts/build-viz-frontend-fixtures.py`` writes it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))

TX_FIXTURE_DIR: Path = (
    Path(__file__).resolve().parents[1]
    / "constellation"
    / "viz"
    / "frontend"
    / "src"
    / "modalities"
    / "transcriptome"
    / "__fixtures__"
    / "data"
)

#: The cluster the fixture shows (its consensus holds an N).
CLUSTER = 7
#: A revision name that does not change between builds.
REVISION = "20261207T000000Z-fixture"
#: What the browser is told the files are, in place of the build's paths.
PATH = "/atlas/revisions/" + REVISION


def _roles_and_flags(k: int) -> dict[str, Any]:
    """Cluster 7's ``k``-th member: its role, placement bits and the
    columns the browser draws (``k`` 8 is the unplaced read)."""
    from constellation.sequencing.transcriptome.atlas import wire

    placed = wire.PLACED
    by_k = {
        0: dict(placement=placed),
        1: dict(placement=placed | wire.EXTENT_UNJUDGED),
        2: dict(placement=placed | wire.UNDER_PLACED, role=wire.ROLE_ABSORBED),
        3: dict(placement=placed | wire.EXTENT_REFUSED),
        4: dict(placement=placed | wire.EXTENT_UNJUDGED, role=wire.ROLE_FOLDED),
        # Refused at an identity a float32 floor of 0.97 prints the same at
        # three places (the review's V4).
        5: dict(placement=placed | wire.BELOW_FLOOR, aln_identity=0.96996),
        6: dict(placement=placed | wire.EXTENT_UNJUDGED, window_start=None),
        7: dict(placement=placed),
        8: dict(placement=0, role=wire.ROLE_ABSORBED),
    }
    got = {"role": wire.ROLE_OWN, "window_start": 100 + k, **by_k[k]}
    if got["role"] != wire.ROLE_OWN:
        got["source_node"] = (1 << 40) | (20 + k)
    return got


def _members() -> tuple[dict[int, str], list[dict]]:
    from test_transcriptome_atlas import _hand_built_members

    consensus, members = _hand_built_members()
    k = 0
    for m in members:
        m.update(role=0, window_start=None, source_node=None)
        if m["cid"] != CLUSTER:
            continue
        m.update(_roles_and_flags(k))
        k += 1
    return consensus, members


def _batch(ms: list[dict]):
    import numpy as np

    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.atlas.schemas import ATLAS_READ_TABLE

    cols: dict[str, list] = {f.name: [None] * len(ms) for f in ATLAS_READ_TABLE}
    for i, m in enumerate(ms):
        placed = m["placement"] != 0
        span = (m["hi"] - m["lo"]) if placed else None
        cols["cluster_id"][i] = m["cid"]
        cols["read_row"][i] = m["row"]
        cols["read_id"][i] = m["rid"]
        cols["window_start"][i] = m.get("window_start")
        cols["sample_id"][i] = m["row"] % 3
        cols["dorado_quality"][i] = 18.0 + (m["row"] % 7)
        cols["read_length"][i] = len(m["window"])
        cols["role"][i] = m.get("role", 0)
        cols["source_node"][i] = m.get("source_node")
        cols["placement"][i] = m["placement"]
        cols["floor"][i] = 0.97
        cols["span_lo"][i] = m["lo"]
        cols["span_hi"][i] = m["hi"]
        if placed:
            n_dep = len(m["deps"])
            clip5 = sum(
                len(b) for _c, kind, b in m["ins"] if kind == wire.INSERT_CLIP_5P
            )
            clip3 = sum(
                len(b) for _c, kind, b in m["ins"] if kind == wire.INSERT_CLIP_3P
            )
            cols["q_start"][i] = clip5
            cols["q_end"][i] = len(m["window"]) - clip3
            cols["aln_len"][i] = span
            cols["n_match"][i] = span - n_dep
            cols["aln_identity"][i] = m.get("aln_identity", (span - n_dep) / span)
            cols["estep_identity"][i] = 0.98
            cols["mstep_sampled"][i] = m.get("role", 0) == 0
            cols["mstep_margin"][i] = 4.0
    reads = pa.table(cols, schema=ATLAS_READ_TABLE)
    deps = [d for m in ms for d in m["deps"]]
    ins = [i for m in ms for i in m["ins"]]
    return (
        reads,
        np.array([len(m["deps"]) for m in ms]),
        pa.table({"col": [d[0] for d in deps], "base": [d[1] for d in deps]}),
        np.array([len(m["ins"]) for m in ms]),
        pa.table(
            {
                "before_col": [i[0] for i in ins],
                "kind": [i[1] for i in ins],
                "bases": pa.array([i[2] for i in ins], pa.large_binary()),
            }
        ),
    )


def _publish(root: Path) -> Path:
    """The hand-built atlas, published as revision :data:`REVISION`."""
    import xxhash

    from constellation.core import revisions as R
    from constellation.core.manifests import write_manifest
    from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest
    from constellation.sequencing.transcriptome.atlas.store import SupportStoreWriter

    consensus, members = _members()
    ids = sorted(consensus)
    b = R.building_dir(root, REVISION)
    b.mkdir(parents=True)
    w = SupportStoreWriter(b / "support")
    half = len(members) // 2
    w.add(*_batch(members[:half]))
    w.add(*_batch(members[half:]))
    w.close()
    (b / "tables").mkdir()
    key = pa.array(ids, pa.int64())
    n_reads = [sum(1 for m in members if m["cid"] == c) for c in ids]
    pq.write_table(
        pa.table(
            {
                "cluster_id": key,
                "n_reads": pa.array(n_reads, pa.int64()),
                "consensus_digest": pa.array(
                    [xxhash.xxh3_128_digest(consensus[c].encode()) for c in ids],
                    pa.binary(16),
                ),
            }
        ),
        b / "tables" / "index.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "cluster_id": key,
                "consensus": [consensus[c] for c in ids],
                "protein": pa.nulls(len(ids), pa.string()),
            }
        ),
        b / "tables" / "sequences.parquet",
    )
    write_manifest(
        b,
        AtlasManifest(
            revision=REVISION,
            n_clusters=len(ids),
            n_reads=len(members),
            contents=["support", "tables"],
        ),
    )
    R.publish(root, b, REVISION)
    return R.revision_dir(root, REVISION)


def _encode(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)
    return sink.getvalue().to_pybytes()


def _plain(value: Any, where: str) -> Any:
    """JSON as the endpoint sends it: the build's paths replaced, ids above
    2**53 as strings, non-finite floats as null."""
    import math

    if isinstance(value, dict):
        return {k: _plain(v, where) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, where) for v in value]
    if isinstance(value, str):
        return value.replace(where, PATH)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= 2**53:
        return str(value)
    return value


def build_store_payloads(tmp_path: Path) -> dict[str, bytes]:
    """``store_<table>.arrow`` for the six tables and ``store_meta.json``."""
    from constellation.sequencing.transcriptome.atlas.read import (
        atlas_support_tables,
        open_atlas,
    )

    rev = _publish(tmp_path / "atlas")
    tables, meta = atlas_support_tables(open_atlas(rev), CLUSTER)
    out = {f"store_{name}.arrow": _encode(t) for name, t in tables.items()}
    plain = _plain(meta, str(rev.resolve()))
    out["store_meta.json"] = (
        json.dumps(plain, indent=1, sort_keys=True) + "\n"
    ).encode()
    out.update(build_page_payloads(tmp_path / "page"))
    out.update(build_neighbours_payload(tmp_path / "neighbours"))
    return out


#: A constellation page's family: a frame (cluster 0) and members of each
#: shape the wire tells apart.
def page_family() -> dict[int, str]:
    import numpy as np

    rng = np.random.default_rng(20261215)

    def rand(n: int) -> str:
        return "".join("ACGT"[int(i)] for i in rng.integers(0, 4, n))

    f = rand(240)
    swap = {"A": "C", "C": "G", "G": "T", "T": "A"}
    return {
        0: f,  # the frame
        1: f[:60] + swap[f[60]] + f[61:150] + swap[f[150]] + f[151:],  # two substitutions
        2: f[:100] + f[104:],  # four frame columns deleted
        3: f[:120] + "GATTACA" + f[120:],  # seven bases inserted
        4: rand(12) + f,  # a 5' overhang past the frame
        5: f[:200] + rand(25),  # a 3' clip beside an internal end
        6: f[40:],  # 5' short: no end
        7: rand(230),  # unrelated: not aligned
        8: f[:80] + "N" + f[81:],  # an ambiguous base
    }


def build_page_payloads(tmp_path: Path) -> dict[str, bytes]:
    """``page_<table>.arrow`` and ``page_meta.json``: the page of every
    cluster of :func:`page_family`, as the server sends it (``align_group``
    and ``pages.page_meta``)."""
    import numpy as np

    from _explore_fixtures import explore_atlas

    from constellation.sequencing.transcriptome.atlas.read import align_group, open_atlas
    from constellation.viz.explore.selections import Selection
    from constellation.viz.modalities.transcriptome.explore.atlas import for_handle
    from constellation.viz.modalities.transcriptome.pages import Page, choose_instance, page_meta

    fam = page_family()
    built = explore_atlas(tmp_path, consensus=fam, annotation=False, samples=False)
    atlas = open_atlas(built.revision_dir)
    ex = for_handle(atlas)
    index = atlas.index
    ids = np.asarray(sorted(fam), dtype=np.int64)
    depth = index.column("n_reads").to_numpy()[[atlas.row(int(i)) for i in ids]]
    inst = choose_instance(ids, depth, revision=ex.revision, population=ex.population, frame=0)
    tables = align_group(atlas, inst.frame, inst.members)
    row = atlas.row(inst.frame)
    page = Page(instance=inst, tables=tables)
    meta = page_meta(page, {c: index.column(c)[row].as_py() for c in ("orf_start", "orf_end")})
    members = Selection.make(np.asarray(inst.members), ex.population, {"kind": "page", "page": inst.page_id, "frame": inst.frame})
    meta["members"] = members.describe()
    out = {f"page_{name}.arrow": _encode(getattr(tables, name)) for name in ("rows", "departures", "insertions")}
    out["page_meta.json"] = (json.dumps(meta, indent=1, sort_keys=True) + "\n").encode()
    return out


#: The clusters whose neighbourhoods the fixture holds: 21 sits in a
#: directed chain (an edge in, an edge out) and an equivalence class; 19's
#: attributes hold an id past 2^53.
NEIGHBOUR_CLUSTERS = (21, 19)


def build_neighbours_payload(tmp_path: Path) -> dict[str, bytes]:
    """``neighbours.json``: what ``GET …/clusters/{id}/neighbours`` answers
    on the synthetic atlas for :data:`NEIGHBOUR_CLUSTERS`, through the real
    route (its revision and population replaced by fixed names)."""
    from fastapi.testclient import TestClient

    from _explore_fixtures import explore_atlas

    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.modalities.transcriptome import cache
    from constellation.viz.server.app import create_app
    from constellation.viz.server.session import derive_source_id

    built = explore_atlas(tmp_path)
    cache.clear_all()
    BUDGET.clear()
    client = TestClient(create_app({}))
    r = client.post("/api/sessions/open", json={
        "modality": "transcriptome", "sources": [{"path": str(built.atlas_dir), "kind": "atlas"}],
    })
    r.raise_for_status()
    sid = r.json()["session_id"]
    base = (f"/api/transcriptome/sessions/{sid}/runs/"
            f"{derive_source_id(built.atlas_dir.resolve(), 'atlas')}")
    out = {}
    for cid in NEIGHBOUR_CLUSTERS:
        r = client.get(f"{base}/clusters/{cid}/neighbours")
        r.raise_for_status()
        got = r.json()
        got["revision"] = REVISION
        got["population"] = "fixture"
        out[str(cid)] = got
    BUDGET.clear()
    cache.clear_all()
    return {"neighbours.json": (json.dumps(out, indent=1, sort_keys=True) + "\n").encode()}


__all__ = [
    "CLUSTER",
    "REVISION",
    "TX_FIXTURE_DIR",
    "NEIGHBOUR_CLUSTERS",
    "build_neighbours_payload",
    "build_page_payloads",
    "build_store_payloads",
    "page_family",
]
