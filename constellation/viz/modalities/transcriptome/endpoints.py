"""Transcriptome-only endpoints.

- ``GET  /api/transcriptome/sessions/{sid}/runs``                    → each EM run, described
- ``GET  …/runs/{key}/clusters?q=&sort=&descending=&min_reads=&offset=&limit=``
                                                                     → a page of the cluster index (Arrow;
                                                                       ``X-Total-Rows`` says how many matched)
- ``GET  …/runs/{key}/clusters/{cid}``                               → one cluster: index row, protein, counts by sample
- ``GET  …/runs/{key}/clusters/{cid}/support?node=&space=``          → the support view's summary (JSON)
- ``GET  …/runs/{key}/clusters/{cid}/support/{table}?node=&space=``  → one of its tables (Arrow)
- ``GET  …/runs/{key}/rounds/{r}/templates/{tid}/support[/{table}]`` → the same for any template of any round

``node`` is ``cluster`` (a cluster's own node; the default for a cluster),
``pooled`` (every read of the template against its pooled consensus — where
a split shows; the default for a template) or a haplotype id. ``space`` is
``consensus`` or ``frame``. The tables are ``reads``, ``departures``,
``insertions``, ``columns``, ``arcs`` and ``differences`` (the frame columns
where the template's nodes differ).

``revision`` pins a request to the revision a view started from: a list's
pages (the first page's ``X-Atlas-Revision``), a cluster's detail, and a
support view's tables (its summary's ``revision``), so a view is one
revision's even when another is published between its requests.

An atlas beside its run is served only while it describes the run as it is
(``session.store_state``): a run finalized again since its atlas was made
lists, describes and searches its clusters from the run, as a run without
an atlas does, and a request for the store is a 409 that says why. Store
errors are 404 (a cluster or revision it does not hold) or 409 (a store
that is not what its stamp says, or files gone under a revision).

``source`` (a cluster's support) is ``store`` (the atlas's fresh alignments
of every member: Explore), ``replay`` (the M-step re-run: Inspect) or
``auto`` — the store where the run has an atlas and the view is the
cluster's own consensus, else replay. A source the run cannot serve is a 404
that says what would; the store holds the cluster's consensus space only. A
run with an atlas lists, describes and searches its clusters from it, and
never replays to do so.

A summary and its tables come from one replay, made once however many of
them arrive together (``cache.SUPPORT``). Ids above 2**53 (content ids) are
strings in JSON, which a JavaScript number cannot hold; Arrow carries them as
int64.

Imported only through the modality's ``routers()`` factory — it needs fastapi.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fastapi import APIRouter, HTTPException, Query, Request

from constellation.viz.modalities.transcriptome.cache import (
    REPLAYS,
    STORE_SUPPORT,
    SUPPORT,
    cluster_index_for,
    run_revision,
    sort_order,
)
from constellation.viz.modalities.transcriptome.session import (
    TranscriptomeSession,
    TxRun,
    live_capabilities,
    store_state,
)
from constellation.viz.server.arrow_stream import batches_to_response

router = APIRouter(prefix="/api/transcriptome/sessions/{session_id}", tags=["transcriptome"])

CLUSTER_SORTS = (
    "n_reads",
    "length",
    "protein_length",
    "n_unique_sequences",
    "n_absorbed",
    "cluster_id",
)
SUPPORT_TABLES = ("reads", "departures", "insertions", "columns", "arcs", "differences")
#: Sorts an atlas's list also offers (what the fresh alignments found).
ATLAS_SORTS = ("median_aln_identity", "n_unplaced", "n_below_floor")
#: The columns of an atlas's index a list sends (no sequence, no digest).
ATLAS_LIST_COLUMNS = (
    "cluster_id",
    "n_reads",
    "n_unique_sequences",
    "orf_start",
    "orf_end",
    "length",
    "protein_length",
    "round",
    "parent_template_id",
    "haplotype_id",
    "node_template_id",
    "rebuilt",
    "n_absorbed",
    "consensus_content_id",
    "protein_content_id",
    "n_placed",
    "n_admitted",
    "n_below_floor",
    "n_under_placed",
    "n_extent_refused",
    "n_unplaced",
    "median_aln_identity",
    "evidence_status",
)
ATLAS_HINT = "make one with `constellation transcriptome atlas --run <run>`"
#: JSON integers a JavaScript number holds exactly.
_JS_SAFE = 2**53
#: The largest read count or offset worth asking for (an Arrow int64).
_INT64_MAX = 2**63 - 1


def _session(request: Request, session_id: str) -> TranscriptomeSession:
    session = request.app.state.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, f"unknown session_id: {session_id}")
    if getattr(session, "modality", None) != TranscriptomeSession.modality:
        raise HTTPException(404, f"session {session_id} is not a transcriptome session")
    return session


def _run(request: Request, session_id: str, key: str) -> TxRun:
    try:
        return _session(request, session_id).run(key)
    except KeyError:
        raise HTTPException(404, f"session {session_id} has no run {key!r}") from None


def _finished(run: TxRun) -> None:
    if not run.info.get("finished"):
        raise HTTPException(404, f"run {run.label} has no final clusters")


def _replayable(run: TxRun) -> None:
    if not run.can_replay:
        raise HTTPException(
            404,
            f"{run.label} was opened as an atlas without its run directory: a "
            f"replay (Inspect) needs the run",
        )


def _store(run: TxRun, revision: str | None = None):
    """The run's atlas handle where it serves now (the revision published, or
    ``revision``), else None: no atlas, or one that no longer describes the
    run, whose list and detail then come from the run. A pinned revision not
    there is a 404."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError

    try:
        return store_state(run, revision)[0]
    except AtlasError as exc:
        raise HTTPException(404, str(exc)) from None


def _atlas(run: TxRun, revision: str | None = None):
    """The run's atlas handle, or the HTTP error saying why there is none: a
    404 with no atlas (or a pinned revision not there), a 409 with one that
    does not describe the run as it is (V1)."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError

    try:
        handle, why = store_state(run, revision)
    except AtlasError as exc:
        raise HTTPException(404, str(exc)) from None
    if handle is not None:
        return handle
    if why is not None:
        raise HTTPException(409, why)
    raise HTTPException(404, f"run {run.label} has no atlas; {ATLAS_HINT}")


def _store_errors(exc: Exception) -> HTTPException | None:
    """A store error as the HTTP error it is (V6), or None for another."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError
    from constellation.sequencing.transcriptome.atlas.store import StoreError

    if isinstance(exc, AtlasError):
        return HTTPException(404, str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(404, f"not in this atlas: {exc}")
    if isinstance(exc, StoreError):
        return HTTPException(409, str(exc))
    if isinstance(exc, FileNotFoundError):
        return HTTPException(
            409, f"the atlas's files changed under the view (pruned?): {exc.filename}"
        )
    return None


def _atlas_list(handle) -> pa.Table:
    """The handle's list table (kept on it: built once per revision)."""
    got = getattr(handle, "_viz_list", None)
    if got is None:
        index = handle.index
        got = index.select([c for c in ATLAS_LIST_COLUMNS if c in index.column_names])
        handle._viz_list = got
    return got


def _atlas_page(handle, q, sort, descending, min_reads, offset, limit) -> tuple[pa.Table, int]:
    from constellation.sequencing.transcriptome.atlas.read import find_in_atlas

    table = _atlas_list(handle)
    if q and q.strip():
        found = find_in_atlas(handle, q, limit=table.num_rows)
        table = found.select([c for c in table.column_names])
        if min_reads > 0:
            table = table.filter(pc.greater_equal(table.column("n_reads"), min_reads))
        order = pc.sort_indices(
            table,
            sort_keys=[(sort, "descending" if descending else "ascending"), ("cluster_id", "ascending")],
        )
        return table.take(order.slice(offset, limit)), table.num_rows
    order = sort_order(handle, table, sort, descending)
    if min_reads > 0:
        n_reads = table.column("n_reads").to_numpy()
        order = order[n_reads[order] >= min_reads]
    return table.take(pa.array(order[offset : offset + limit])), int(order.size)


def _plain(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= _JS_SAFE:
        return str(value)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _arrow(table: pa.Table, headers: dict[str, str] | None = None):
    return batches_to_response(table.schema, table.to_batches(), headers=headers)


@router.get("/runs")
def list_runs(request: Request, session_id: str) -> list[dict[str, Any]]:
    """Each run, with what it can serve now (an atlas published since the
    session opened, or one the run has outgrown: V1, V6)."""
    out = []
    for r in _session(request, session_id).runs:
        described = r.describe()
        caps, why = live_capabilities(r)
        described["capabilities"], described["atlas_problem"] = caps, why
        out.append(_plain(described))
    return out


def _page(
    index: pa.Table,
    run: TxRun,
    q: str | None,
    sort: str,
    descending: bool,
    min_reads: int,
    offset: int,
    limit: int,
) -> tuple[pa.Table, int]:
    table = index
    if q and q.strip():
        from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
            find_clusters,
        )

        table = find_clusters(run.path, q, limit=index.num_rows, index=index)
    if min_reads > 0:
        table = table.filter(pc.greater_equal(table.column("n_reads"), min_reads))
    total = table.num_rows
    order = pc.sort_indices(
        table,
        sort_keys=[
            (sort, "descending" if descending else "ascending"),
            ("cluster_id", "ascending"),
        ],
    )
    return table.take(order.slice(offset, limit)), total


@router.get("/runs/{key}/clusters")
async def list_clusters(
    request: Request,
    session_id: str,
    key: str,
    q: str | None = None,
    sort: str = "n_reads",
    descending: bool = True,
    min_reads: int = Query(1, ge=0, le=_INT64_MAX),
    offset: int = Query(0, ge=0, le=_INT64_MAX),
    limit: int = Query(200, ge=1, le=5000),
    revision: str | None = None,
):
    run = _run(request, session_id, key)
    _finished(run)
    handle = await asyncio.to_thread(_store, run, revision)
    if handle is not None:
        if sort not in CLUSTER_SORTS + ATLAS_SORTS:
            raise HTTPException(422, f"sort must be one of {CLUSTER_SORTS + ATLAS_SORTS}")
        try:
            page, total = await asyncio.to_thread(
                _atlas_page, handle, q, sort, descending, min_reads, offset, limit
            )
        except Exception as exc:  # noqa: BLE001 - mapped or re-raised
            mapped = _store_errors(exc)
            if mapped is None:
                raise
            raise mapped from None
        # The revision the pages of this list are of (V5).
        return _arrow(
            page,
            headers={"X-Total-Rows": str(total), "X-Atlas-Revision": handle.revision},
        )
    if revision is not None:
        _atlas(run, revision)  # a pinned revision the run cannot serve: why
    if not run.can_replay:
        _atlas(run)
    if sort not in CLUSTER_SORTS:
        raise HTTPException(422, f"sort must be one of {CLUSTER_SORTS}")
    index = await cluster_index_for(run.path)
    page, total = await asyncio.to_thread(
        _page, index, run, q, sort, descending, min_reads, offset, limit
    )
    return _arrow(page, headers={"X-Total-Rows": str(total)})


def _detail(index: pa.Table, run: TxRun, cluster_id: int) -> dict[str, Any]:
    row = index.filter(pc.equal(index.column("cluster_id"), cluster_id)).to_pylist()
    if not row:
        raise HTTPException(404, f"run {run.label} has no cluster {cluster_id}")
    out = dict(row[0])
    prot = pq.read_table(
        run.path / "clusters.parquet",
        columns=["predicted_protein"],
        filters=[("cluster_id", "==", cluster_id)],
    )
    out["protein"] = prot.column(0)[0].as_py() if prot.num_rows else None
    names = run.info.get("samples") or {}
    counts = []
    fq = run.path / "feature_quant.parquet"
    if fq.exists():
        t = pq.read_table(
            fq,
            columns=["sample_id", "count", "tpm"],
            filters=[("feature_id", "==", cluster_id)],
        )
        for sid, n, tpm in zip(
            t.column("sample_id").to_pylist(),
            t.column("count").to_pylist(),
            t.column("tpm").to_pylist(),
        ):
            counts.append(
                {"sample_id": sid, "sample": names.get(str(sid)), "count": n, "tpm": tpm}
            )
    out["samples"] = sorted(counts, key=lambda c: (c["sample_id"] is None, c["sample_id"]))
    return _plain(out)


@router.get("/runs/{key}/clusters/{cluster_id}")
async def cluster_detail(
    request: Request,
    session_id: str,
    key: str,
    cluster_id: int,
    revision: str | None = None,
):
    run = _run(request, session_id, key)
    _finished(run)
    handle = await asyncio.to_thread(_store, run, revision)
    if handle is None and (revision is not None or not run.can_replay):
        _atlas(run, revision)  # why not (raises)
    if handle is not None:
        from constellation.sequencing.transcriptome.atlas.read import atlas_cluster

        try:
            out = await asyncio.to_thread(atlas_cluster, handle, cluster_id)
        except Exception as exc:  # noqa: BLE001 - mapped or re-raised
            mapped = _store_errors(exc)
            if mapped is None:
                raise
            raise mapped from None
        out.pop("consensus", None)  # a detail is small; the support view carries it
        # Names the session found (a --demux-dir given at open) where the
        # atlas holds none.
        names = run.info.get("samples") or {}
        for c in out.get("samples") or []:
            if c.get("sample") is None and c.get("sample_id") is not None:
                c["sample"] = names.get(str(c["sample_id"]))
        out["source"] = "store"
        out["revision"] = handle.revision
        return _plain(out)
    index = await cluster_index_for(run.path)
    return await asyncio.to_thread(_detail, index, run, cluster_id)


# ── Explore (docs/plans/explore-v2.md) ───────────────────────────────


def _explore(handle):
    from constellation.viz.modalities.transcriptome.explore.atlas import for_handle

    return for_handle(handle)


@router.get("/runs/{key}/columns")
async def list_columns(request: Request, session_id: str, key: str, revision: str | None = None):
    """The column catalogue of the run's atlas (``revision``, or the one
    published): revision, population, semantics version, capabilities and
    every column a query may name (§3.3.1)."""
    run = _run(request, session_id, key)
    _finished(run)
    handle = await asyncio.to_thread(_atlas, run, revision)
    try:
        got = await asyncio.to_thread(lambda: _explore(handle).describe())
    except Exception as exc:  # noqa: BLE001 - mapped or re-raised
        mapped = _store_errors(exc)
        if mapped is None:
            raise
        raise mapped from None
    return _plain(got)


def _answer(ex, query, cancel) -> tuple[pa.Table, int, Any, str, dict]:
    """The query on one revision: its table (a window of rows, of groups or
    of a group's members), the total, the plan, what kind it is, and the
    report of each grouping it read (a grouping only shown in a group
    table's columns is not computed for it)."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.engine import Run
    from constellation.viz.explore.query import resolve

    plan = resolve(
        query, ex.catalogue, revision=ex.revision, population=ex.population, layers=ex.layers()
    )
    with BUDGET.lease() as lease:
        run = Run(ex, lease, cancel)
        run.prefetch(run.needs(plan))
        if plan.group_by is not None and not plan.members:
            groups = run.groups(plan)
            total = groups.num_rows
            table = groups.slice(query.offset, query.limit)
            kind = "groups"
        else:
            rows = run.permutation(plan)
            total = int(len(rows))
            table = run.window(plan, rows)
            kind = "members" if plan.members else "rows"
    return table, total, plan, kind, dict(run.reports)


def _query_error(exc: Exception) -> HTTPException | None:
    from constellation.viz.explore.budget import BudgetExceeded
    from constellation.viz.explore.grammar import FilterError
    from constellation.viz.explore.grouping import GroupingError
    from constellation.viz.explore.query import QueryError
    from constellation.viz.explore.selections import SelectionError

    if isinstance(exc, FilterError):
        return HTTPException(422, {**exc.to_json(), "field": getattr(exc, "field", "filter")})
    if isinstance(exc, QueryError):
        # a request whose population is not the revision's is a conflict (§3.1)
        return HTTPException(exc.status, exc.to_json())
    if isinstance(exc, (SelectionError, GroupingError)):
        return HTTPException(getattr(exc, "status", 422), exc.to_json())
    from constellation.viz.modalities.transcriptome.pages import PageError

    if isinstance(exc, PageError):
        return HTTPException(422, exc.to_json())
    if isinstance(exc, BudgetExceeded):
        return HTTPException(
            507, {"error": str(exc), "needed": exc.needed, "budget": exc.budget, "held": exc.held}
        )
    return _store_errors(exc)


async def _cancellable(request: Request, fn, *args):
    """``fn(*args, cancel)`` in a thread, cancelled when the client goes
    away (at its next stage boundary); errors mapped to HTTP."""
    from constellation.viz.explore.budget import Cancel, Cancelled

    cancel = Cancel()
    task = asyncio.ensure_future(asyncio.to_thread(fn, *args, cancel))
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.1)
            if not task.done() and await request.is_disconnected():
                cancel.set()
        return task.result()
    except asyncio.CancelledError:
        cancel.set()
        raise
    except Cancelled:
        raise HTTPException(499, "the request was cancelled") from None
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - mapped or re-raised
        mapped = _query_error(exc)
        if mapped is None:
            raise
        raise mapped from None


async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(422, {"error": "the body is not JSON", "field": ""}) from None
    if not isinstance(body, dict):
        raise HTTPException(422, {"error": "the body is a JSON object", "field": ""})
    return body


def _parse(body) -> Any:
    from constellation.viz.explore.query import QueryError, parse_query

    try:
        return parse_query(body)
    except QueryError as exc:
        raise HTTPException(exc.status, exc.to_json()) from None


@router.post("/runs/{key}/query/check")
async def explore_query_check(request: Request, session_id: str, key: str):
    """Resolve a query against the revision it names (or the one published)
    and compute nothing: its canonical form, or the refusal ``/query``
    would give, with the field it names. One judge of what a query may
    hold, for a client fitting a saved query to another revision (Codex,
    2026-12-17: a restored view kept a scope or filter naming what the
    revision had not)."""
    from constellation.viz.explore.query import resolve

    run = _run(request, session_id, key)
    _finished(run)
    query = _parse(await _json_body(request))
    handle = await asyncio.to_thread(_atlas, run, query.revision)
    ex = _explore(handle)

    def make(cancel):
        plan = resolve(query, ex.catalogue, revision=ex.revision, population=ex.population, layers=ex.layers())
        return {"query": plan.canonical(), "revision": ex.revision, "population": ex.population}

    return _plain(await _cancellable(request, make))


@router.post("/runs/{key}/query")
async def explore_query(request: Request, session_id: str, key: str):
    """Answer an Explore query (docs/plans/explore-v2.md §3.3) on the run's
    atlas: a window of its rows, of its groups (``group_by``), or of one
    group's members (``group_key``), as Arrow. The schema's metadata carries
    ``constellation.query`` (the canonical query, its identity, the
    normalized filter, the revision and population that answered, the total,
    the kind, and each grouping's report); headers carry ``X-Total-Rows``,
    ``X-Atlas-Revision`` and ``X-Query-Id``. A request whose client goes
    away is cancelled at its next stage. A selection the server no longer
    holds is a 409 ``selection_unknown`` naming its handle."""
    import json

    run = _run(request, session_id, key)
    _finished(run)
    query = _parse(await _json_body(request))
    handle = await asyncio.to_thread(_atlas, run, query.revision)
    ex = _explore(handle)
    table, total, plan, kind, reports = await _cancellable(request, _answer, ex, query)
    meta = {
        "query": plan.canonical(),
        "id": plan.id,
        "rows_id": plan.rows_id,
        "groups_id": plan.groups_id,
        "filter": plan.filter_text,
        "revision": plan.revision,
        "population": plan.population,
        "total": total,
        "kind": kind,
        "groupings": _plain(reports),
    }
    table = table.replace_schema_metadata({"constellation.query": json.dumps(meta)})
    return _arrow(
        table,
        headers={
            "X-Total-Rows": str(total),
            "X-Atlas-Revision": plan.revision,
            "X-Query-Id": plan.id,
        },
    )


# ── selections (docs/plans/explore-v2.md §3.6) ───────────────────────

#: An uploaded selection's body, at most (an all-cluster selection of
#: em_261116 is 13.4 MB of ids).
MAX_SELECTION_BODY = 256 * 1024 * 1024


def _selection_response(sel, extra: dict | None = None):
    """A selection's ids as Arrow, described (and ``extra``) in its schema's
    metadata; its handle and count in bounded ASCII headers."""
    return _arrow(
        sel.to_arrow(_plain(extra or {})),
        headers={"X-Selection": sel.digest, "X-Total-Rows": str(sel.count)},
    )


def _consensus_keys(handle) -> tuple[Any, Any]:
    """Every cluster id of a revision and its consensus digest (as 16-byte
    numpy strings: compared and sorted in C)."""
    import numpy as np

    index = handle.index
    digests = index.column("consensus_digest").combine_chunks()
    width = digests.type.byte_width
    keys = np.frombuffer(
        digests.buffers()[1], dtype=f"S{width}", count=len(digests), offset=digests.offset * width
    )
    return index.column("cluster_id").to_numpy(), keys


def _keys_of(handle, ids):
    """The consensus digests of ``ids`` (clusters of the revision)."""
    import numpy as np

    all_ids, keys = _consensus_keys(handle)
    order = np.argsort(all_ids, kind="stable")
    pos = np.searchsorted(all_ids[order], ids)
    return keys[order[np.clip(pos, 0, max(0, len(order) - 1))]]


def _check_ids(ex, ids) -> None:
    import numpy as np

    from constellation.viz.explore.selections import SelectionError

    known = ex.index.column("cluster_id").to_numpy()
    missing = np.setdiff1d(ids, known)
    if missing.size:
        shown = ", ".join(str(int(i)) for i in missing[:10])
        raise SelectionError(
            f"{missing.size} id(s) are no cluster of revision {ex.revision}: {shown}"
            f"{' ...' if missing.size > 10 else ''}",
            "ids",
        )


@router.post("/runs/{key}/selections")
async def upload_selection(request: Request, session_id: str, key: str, revision: str | None = None):
    """Upload a selection's ids as Arrow IPC (one integer column; the schema
    metadata's ``constellation.selection`` gives its ``population`` and,
    optionally, ``provenance``). Returns its handle (the membership digest),
    count and population. A population that is not the revision's is a 409;
    ids that are no cluster of it, a 422."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import (
        Selection,
        SelectionError,
        SelectionPopulation,
        from_arrow,
        hold,
    )

    run = _run(request, session_id, key)
    _finished(run)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_SELECTION_BODY:
            raise HTTPException(413, {"error": f"a selection's body is at most {MAX_SELECTION_BODY} bytes"})
    try:
        table = pa.ipc.open_stream(pa.py_buffer(bytes(body))).read_all()
    except (pa.ArrowInvalid, OSError):
        raise HTTPException(422, {"error": "the body is not an Arrow IPC stream", "field": "ids"}) from None
    handle = await asyncio.to_thread(_atlas, run, revision)
    ex = _explore(handle)

    def make(cancel):
        ids, population, prov = from_arrow(table)
        if population is None:
            raise SelectionError("an upload names its population (constellation.selection)", "population")
        if population != ex.population:
            raise SelectionPopulation(
                f"the ids are of population {population}; revision {ex.revision} holds "
                f"population {ex.population}: reconcile them by consensus",
                "population",
            )
        sel = Selection.make(ids, population, prov)
        _check_ids(ex, sel.ids)
        return hold(BUDGET, sel)

    sel = await _cancellable(request, make)
    return _plain({**sel.describe(), "revision": ex.revision})


@router.get("/runs/{key}/selections/{digest}")
async def get_selection(request: Request, session_id: str, key: str, digest: str):
    """A held selection's ids (Arrow, described in its metadata); 404
    ``selection_unknown`` when not held."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import SelectionError, SelectionUnknown, held

    _run(request, session_id, key)
    with BUDGET.lease() as lease:
        try:
            sel = held(BUDGET, digest, lease)
        except SelectionUnknown as exc:
            raise HTTPException(404, exc.to_json()) from None
        except SelectionError as exc:
            raise HTTPException(422, exc.to_json()) from None
        return _selection_response(sel)


@router.post("/runs/{key}/selections/query")
async def selection_from_query(request: Request, session_id: str, key: str):
    """A snapshot of a query's rows (its filter, groupings and selections;
    with ``group_by`` and ``group_key``, that group's members) on the
    revision the query names (or the one published): the ids as Arrow, the
    selection's handle, count, population and provenance (the canonical
    query) in the metadata."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.engine import Run
    from constellation.viz.explore.query import membership, resolve
    from constellation.viz.explore.selections import Selection, hold

    run = _run(request, session_id, key)
    _finished(run)
    body = await _json_body(request)
    _parse(body)  # the whole query's shape is checked
    # only what decides the rows is resolved and recorded (§3.6)
    query = _parse({**membership(body), **{k: body[k] for k in ("revision", "population") if k in body}})
    handle = await asyncio.to_thread(_atlas, run, query.revision)
    ex = _explore(handle)

    def make(cancel):
        plan = resolve(query, ex.catalogue, revision=ex.revision, population=ex.population, layers=ex.layers())
        with BUDGET.lease() as lease:
            r = Run(ex, lease, cancel)
            r.prefetch(r.needs(plan))
            ids = r.ids(plan)
        prov = {"kind": "query", "query": membership(plan.canonical()), "rows_id": plan.rows_id}
        return hold(BUDGET, Selection.make(ids, ex.population, prov))

    sel = await _cancellable(request, make)
    return _selection_response(sel, {"revision": ex.revision})


@router.post("/runs/{key}/selections/combine")
async def combine_selections(request: Request, session_id: str, key: str):
    """``{op: union | intersection | difference, operands: [handle, ...]}``:
    a new snapshot of held selections of one population, naming them."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import SelectionError, combine, held, hold

    _run(request, session_id, key)
    body = await _json_body(request)
    operands = body.get("operands")

    def make(cancel):
        if not isinstance(operands, list) or not operands:
            raise SelectionError("operands is a list of handles", "operands")
        with BUDGET.lease() as lease:
            sels = [held(BUDGET, d, lease, field=f"operands[{i}]") for i, d in enumerate(operands)]
            return hold(BUDGET, combine(body.get("op"), sels))

    sel = await _cancellable(request, make)
    return _selection_response(sel)


def _diff_extra(added, removed, by: str | None, why: str | None = None) -> dict:
    cap = 5000
    out: dict = {"by": by}
    if by is None:
        out["unavailable"] = why
        return out
    out.update(
        n_added=int(len(added)),
        n_removed=int(len(removed)),
        added=[int(i) for i in added[:cap]],
        removed=[int(i) for i in removed[:cap]],
        truncated=bool(len(added) > cap or len(removed) > cap),
    )
    return out


@router.post("/runs/{key}/selections/refresh")
async def refresh_selection(request: Request, session_id: str, key: str):
    """Re-run a selection's provenance query (``query``) on the revision
    ``revision`` names (or the one published), beside the snapshot it would
    replace (``selection``, a held handle): the new snapshot's ids as Arrow,
    with its additions and removals in the metadata, by id when the
    population is the same, by consensus digest when it differs (which needs
    the old revision, ``from_revision``). Nothing is replaced: the client
    keeps the new handle only if the user accepts it."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.engine import Run
    from constellation.viz.explore.query import membership, resolve
    import numpy as np

    from constellation.viz.explore.selections import (
        Selection,
        SelectionError,
        diff,
        held,
        hold,
    )

    run = _run(request, session_id, key)
    _finished(run)
    body = await _json_body(request)
    raw = body.get("query")
    if not isinstance(raw, dict):
        raise HTTPException(422, {"error": "query is the provenance query", "field": "query"})
    # Only what decides the rows (§3.6), whatever a provenance recorded
    # (one made before 2026-12-17 kept its sorts and group order). A
    # provenance records each grouping with its digest; the definition is
    # the rest, and the digest is computed again from it.
    query = _parse(membership(raw, digests=False))
    handle = await asyncio.to_thread(_atlas, run, body.get("revision"))
    ex = _explore(handle)
    from_rev = body.get("from_revision")
    old_handle = None
    if from_rev is not None:
        try:
            old_handle = await asyncio.to_thread(_atlas, run, from_rev)
        except HTTPException:
            old_handle = None

    def make(cancel):
        plan = resolve(query, ex.catalogue, revision=ex.revision, population=ex.population, layers=ex.layers())
        with BUDGET.lease() as lease:
            digest = body.get("selection")
            if not isinstance(digest, str):
                raise SelectionError("selection is the handle of the snapshot to refresh", "selection")
            old = held(BUDGET, digest, lease, field="selection")
            r = Run(ex, lease, cancel)
            r.prefetch(r.needs(plan))
            ids = r.ids(plan)
        new = hold(BUDGET, Selection.make(ids, ex.population, {
            "kind": "query", "query": membership(plan.canonical()), "rows_id": plan.rows_id,
            "refreshed": old.digest,
        }))
        if old.population == new.population:
            extra = _diff_extra(*diff(old.ids, new.ids), "id")
        elif old_handle is None or _explore(old_handle).population != old.population:
            extra = _diff_extra(None, None, None, (
                f"the snapshot is of population {old.population}; name the revision it was made "
                f"on (from_revision) to compare by consensus digest"
            ))
        else:
            old_keys = _keys_of(old_handle, old.ids)
            new_keys = _keys_of(handle, new.ids)
            added = np.sort(new.ids[~np.isin(new_keys, old_keys)])
            removed = np.sort(old.ids[~np.isin(old_keys, new_keys)])
            extra = _diff_extra(added, removed, "consensus_digest")
        return new, {"revision": ex.revision, "previous": old.describe(), "diff": extra}

    new, extra = await _cancellable(request, make)
    return _selection_response(new, extra)


@router.post("/runs/{key}/selections/reconcile")
async def reconcile_selection(request: Request, session_id: str, key: str):
    """Map a selection of another population (``selection``, held; made on
    ``from_revision``) onto the revision ``revision`` names (or the one
    published) by consensus digest (§3.1, §3.6): a cluster whose consensus
    is in both is kept (every cluster holding it), the rest listed. A new
    snapshot whose provenance records the mapping."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import (
        Selection,
        SelectionError,
        held,
        hold,
        map_by_key,
    )

    run = _run(request, session_id, key)
    _finished(run)
    body = await _json_body(request)
    from_rev = body.get("from_revision")
    if not isinstance(from_rev, str):
        raise HTTPException(422, {"error": "from_revision names the revision the selection was made on",
                                  "field": "from_revision"})
    handle = await asyncio.to_thread(_atlas, run, body.get("revision"))
    old_handle = await asyncio.to_thread(_atlas, run, from_rev)
    ex, old_ex = _explore(handle), _explore(old_handle)

    def make(cancel):
        with BUDGET.lease() as lease:
            digest = body.get("selection")
            if not isinstance(digest, str):
                raise SelectionError("selection is the handle to reconcile", "selection")
            old = held(BUDGET, digest, lease, field="selection")
        if old.population != old_ex.population:
            raise SelectionError(
                f"selection {old.digest} is of population {old.population}, not revision "
                f"{from_rev}'s ({old_ex.population})",
                "from_revision",
            )
        new_ids, new_keys = _consensus_keys(handle)
        mapped, unmatched, ambiguous = map_by_key(old.ids, _keys_of(old_handle, old.ids), new_ids, new_keys)
        prov = {
            "kind": "reconcile",
            "from": old.digest,
            "from_population": old.population,
            "from_revision": old_ex.revision,
            "by": "consensus_digest",
        }
        sel = hold(BUDGET, Selection.make(mapped, ex.population, prov))
        cap = 5000
        extra = {
            "revision": ex.revision,
            "kept": int(old.count - unmatched.size),
            "n_unmatched": int(unmatched.size),
            "unmatched": [int(i) for i in unmatched[:cap]],
            "truncated": bool(unmatched.size > cap),
            "ambiguous": ambiguous,
        }
        return sel, extra

    sel, extra = await _cancellable(request, make)
    return _selection_response(sel, extra)


# ── neighbourhoods (§3.5) ────────────────────────────────────────────


# ── constellation pages (docs/plans/explore-v2.md §3.7) ──────────────

PAGE_TABLES = ("rows", "departures", "insertions")


def _depths(handle, ids):
    """The read counts of ``ids`` (clusters of the revision)."""
    import numpy as np

    index = handle.index
    all_ids = index.column("cluster_id").to_numpy()
    reads = index.column("n_reads").to_numpy()
    order = np.argsort(all_ids, kind="stable")
    pos = np.searchsorted(all_ids[order], ids)
    return reads[order[np.clip(pos, 0, max(0, len(order) - 1))]]


@router.post("/runs/{key}/pages")
async def open_page(request: Request, session_id: str, key: str):
    """Open a constellation page: ``{selection: handle, frame?: id,
    revision?: str}``. The source is a held selection (a grouping's
    component or a gene's clusters are snapshotted to one first); the frame
    is its deepest cluster (ties to the lower id) unless a member is named;
    a source of more than 1,000 clusters opens its deepest, the frame among
    them, and says how many it left out. Every member is aligned to the
    frame when the page opens (the domain's ``align_group``). Returns the
    instance's id and description (JSON); its tables are
    ``GET …/pages/{page}/{rows|departures|insertions}``."""
    from constellation.sequencing.transcriptome.atlas.read import align_group
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import Selection, SelectionPopulation, held, hold
    from constellation.viz.modalities.transcriptome.pages import (
        PAGES,
        Page,
        PageError,
        choose_instance,
        page_bytes,
        page_meta,
    )

    run = _run(request, session_id, key)
    _finished(run)
    body = await _json_body(request)
    revision = body.get("revision")
    if revision is not None and not isinstance(revision, str):
        raise HTTPException(422, {"error": "revision is a string", "field": "revision"})
    handle = await asyncio.to_thread(_atlas, run, revision)
    ex = _explore(handle)

    import numpy as np

    def make(cancel):
        frame = body.get("frame")
        if frame is not None:
            try:
                frame = int(frame)
            except (TypeError, ValueError):
                raise PageError(f"frame {frame!r} is no cluster id", "frame") from None
        with BUDGET.lease() as lease:
            sel = held(BUDGET, body.get("selection"), lease, field="selection")
            if sel.population != ex.population:
                raise SelectionPopulation(
                    f"selection {sel.digest} is of population {sel.population}; revision "
                    f"{ex.revision} holds population {ex.population}: reconcile it by consensus",
                    "selection",
                )
            ids = sel.ids
        # No _check_ids: a population digest covers the whole index, so a
        # selection of this population names only this revision's clusters
        # (and the check cost 5 s on 282k clusters).
        inst = choose_instance(
            ids, _depths(handle, ids), revision=ex.revision, population=ex.population, frame=frame
        )
        # The alignment is the budget's like any heavy computation: one at a
        # time per page however many ask (single flight), within the heavy
        # slots, cancelled with its request, counted by its size and let go
        # under pressure (Codex, 2026-12-17: it ran beside the budget, in a
        # cache bounded by count). The tables are shared by every request
        # for the instance; what is said of them is this request's, since an
        # instance does not record its source's size.
        budget_key = (ex.key, "page", inst.page_id)

        def align():
            cancel.check()
            return align_group(handle, inst.frame, inst.members, check=cancel.check)

        with BUDGET.lease() as lease:
            tables = BUDGET.get(
                budget_key, align, page_bytes, lease,
                what=f"page {inst.page_id}", heavy=True, cancel=cancel,
            )
            index = handle.index
            row = handle.row(inst.frame)
            index_row = {
                c: index.column(c)[row].as_py() for c in ("orf_start", "orf_end") if c in index.column_names
            }
            meta = page_meta(Page(instance=inst, tables=tables), index_row)
        PAGES.put((session_id, key, inst.page_id), Page(instance=inst, tables=None, key=budget_key))
        # the instance's members as a selection, so a query can read their
        # catalogue columns (``in set``); held again if it was let go
        members = hold(
            BUDGET,
            Selection.make(
                np.asarray(inst.members, dtype=np.int64),
                ex.population,
                {"kind": "page", "page": inst.page_id, "frame": inst.frame},
            ),
        )
        return meta, members

    meta, members = await _cancellable(request, make)
    return _plain({**meta, "members": members.describe()})


@router.get("/runs/{key}/pages/{page_id}/{table}")
def page_table(request: Request, session_id: str, key: str, page_id: str, table: str):
    """One table of an opened page as Arrow (``rows``, ``departures``,
    ``insertions``; their ``read_idx`` is the row of ``rows``). A page the
    server no longer holds is a 404 ``page_unknown``: open it again."""
    from constellation.viz.modalities.transcriptome.pages import PAGES

    _run(request, session_id, key)
    if table not in PAGE_TABLES:
        raise HTTPException(404, f"a page has no table {table!r}; it has {', '.join(PAGE_TABLES)}")
    from constellation.viz.explore.budget import BUDGET

    page = PAGES.get((session_id, key, page_id))
    with BUDGET.lease() as lease:
        tables = BUDGET.acquire(page.key, lease) if page is not None else None
        if tables is None:  # never opened here, or let go (by count or by the budget)
            raise HTTPException(
                404,
                {"error": "page_unknown", "page": page_id,
                 "detail": f"page {page_id} is not held here: open it again"},
            )
        got = getattr(tables, table)
        return _arrow(
            got,
            headers={
                "X-Atlas-Revision": page.instance.revision,
                "X-Page": page_id,
                "X-Total-Rows": str(got.num_rows),
            },
        )


@router.get("/runs/{key}/clusters/{cluster_id}/neighbours")
async def cluster_neighbours(
    request: Request,
    session_id: str,
    key: str,
    cluster_id: int,
    revision: str | None = None,
    limit: int = Query(200, ge=1, le=5000),
):
    """One cluster's edges in every layer of the run's atlas: for a relation
    layer its edges (the other cluster, direction, weight, attributes),
    heaviest first; for an equivalence layer its class and the class's
    members. At most ``limit`` each, with the total."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.engine import Run

    run = _run(request, session_id, key)
    _finished(run)
    handle = await asyncio.to_thread(_atlas, run, revision)
    ex = _explore(handle)

    def make(cancel):
        known = ex.index.column("cluster_id")
        if not pc.any(pc.equal(known, cluster_id)).as_py():
            raise KeyError(f"cluster {cluster_id}")
        with BUDGET.lease() as lease:
            return Run(ex, lease, cancel).neighbours(cluster_id, limit=limit)

    layers = await _cancellable(request, make)
    return _plain({
        "revision": ex.revision,
        "population": ex.population,
        "cluster_id": cluster_id,
        "layers": layers,
    })


# ── the support view ──────────────────────────────────────────────────


def _replay(run: TxRun, target: tuple):
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        replay_cluster,
        replay_template,
    )

    if target[0] == "cluster":
        return replay_cluster(run.path, target[1])
    return replay_template(run.path, target[1], target[2])


def _node(value: str) -> str | int:
    if value in ("cluster", "pooled"):
        return value
    try:
        return int(value)
    except ValueError:
        raise HTTPException(422, "node must be 'cluster', 'pooled' or a haplotype id") from None


def _make_support(rep, node: str | int, space: str) -> dict[str, Any]:
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        node_differences,
        replay_summary,
        support_tables,
    )

    is_cluster = hasattr(rep, "cluster_id")
    if node == "pooled":
        # A cluster's template, every read against the pooled consensus —
        # under the cluster's verdict. A rebuilt survivor has no template;
        # its pool is its own.
        template = getattr(rep, "template", None)
        st = support_tables(template if template is not None else rep, node=None, space=space)
        if is_cluster:
            st.verified, st.mismatch = bool(rep.verified), list(rep.mismatch)
            st.warnings = list(dict.fromkeys(list(rep.warnings) + list(st.warnings)))
    elif node == "cluster":
        st = support_tables(rep, space=space)
    else:
        st = support_tables(rep, node=int(node), space=space)
    tables = {
        "reads": st.reads,
        "departures": st.departures,
        "insertions": st.insertions,
        "columns": st.columns,
        "arcs": st.arcs,
        "differences": node_differences(rep),
    }
    meta = {
        **replay_summary(rep),
        "reference": st.reference,
        "space": st.space,
        "consensus": st.consensus,
        "n_columns": int(st.n_columns),
        "verified": bool(st.verified),
        "mismatch": list(st.mismatch),
        "warnings": list(st.warnings),
        "rows": {name: int(t.num_rows) for name, t in tables.items()},
        # Wire v2 (docs/plans/transcriptome-atlas.md, C2): what checked the
        # tables (`replay_summary` names the wire's version and source).
        "verification": {
            "kind": "replay",
            "passed": bool(st.verified),
            "detail": list(st.mismatch)[:3],
        },
    }
    return {"meta": _plain(meta), "tables": tables}


async def _support(run: TxRun, target: tuple, node: str, space: str) -> dict[str, Any]:
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import ReplayError

    # The revision makes a changed run a different key: a replay certified
    # on the files before is never served for the files after.
    rkey = (await asyncio.to_thread(run_revision, run.path), *target)
    want = _node(node)

    def compute() -> dict[str, Any]:
        rep = REPLAYS.get_here(rkey, lambda: _replay(run, target))
        return _make_support(rep, want, space)

    try:
        return await SUPPORT.aget((*rkey, want, space), compute)
    except ReplayError as exc:
        raise HTTPException(404, str(exc)) from None
    except KeyError as exc:
        raise HTTPException(404, f"not in this run: {exc}") from None


Space = Literal["consensus", "frame"]
Source = Literal["auto", "store", "replay"]


def _store_support(handle, cluster_id: int) -> dict[str, Any]:
    from constellation.sequencing.transcriptome.atlas.read import atlas_support_tables

    tables, meta = atlas_support_tables(handle, cluster_id)
    return {"meta": _plain(meta), "tables": tables}


async def _cluster_support(
    run: TxRun, cluster_id: int, node: str, space: str, source: str, revision: str | None = None
):
    """A cluster's support from the store or by replay (``source``); from
    the store, of ``revision`` when given (the summary's). ``auto`` takes the
    store only while it describes the run (V1); asked for by name, a store
    that does not is a 409 saying why."""
    store_view = node == "cluster" and space == "consensus"
    if source == "store" and not store_view:
        raise HTTPException(
            422,
            "the store holds every member against the cluster's own consensus "
            "(node=cluster, space=consensus); other nodes and the frame are "
            "replays (source=replay)",
        )
    handle = None
    if source == "store" or (source == "auto" and store_view and revision is not None):
        handle = await asyncio.to_thread(_atlas, run, revision)
    elif source == "auto" and store_view:
        handle = await asyncio.to_thread(_store, run)
        if handle is None and not run.can_replay:
            _atlas(run)  # why not (raises)
    if handle is not None:
        try:
            return await STORE_SUPPORT.aget(
                (str(handle.path), int(cluster_id)), lambda: _store_support(handle, cluster_id)
            )
        except Exception as exc:  # noqa: BLE001 - mapped or re-raised
            mapped = _store_errors(exc)
            if mapped is None:
                raise
            raise mapped from None
    _replayable(run)
    return await _support(run, ("cluster", cluster_id), node, space)


@router.get("/runs/{key}/clusters/{cluster_id}/support")
async def cluster_support(
    request: Request,
    session_id: str,
    key: str,
    cluster_id: int,
    node: str = "cluster",
    space: Space = "consensus",
    source: Source = "auto",
    revision: str | None = None,
):
    run = _run(request, session_id, key)
    _finished(run)
    return (await _cluster_support(run, cluster_id, node, space, source, revision))["meta"]


@router.get("/runs/{key}/clusters/{cluster_id}/support/{table}")
async def cluster_support_table(
    request: Request,
    session_id: str,
    key: str,
    cluster_id: int,
    table: str,
    node: str = "cluster",
    space: Space = "consensus",
    source: Source = "auto",
    revision: str | None = None,
):
    if table not in SUPPORT_TABLES:
        raise HTTPException(404, f"no support table {table!r}; one of {SUPPORT_TABLES}")
    run = _run(request, session_id, key)
    _finished(run)
    got = await _cluster_support(run, cluster_id, node, space, source, revision)
    return _arrow(got["tables"][table])


@router.get("/runs/{key}/rounds/{round_index}/templates/{template_id}/support")
async def template_support(
    request: Request,
    session_id: str,
    key: str,
    round_index: int,
    template_id: int,
    node: str = "pooled",
    space: Space = "consensus",
):
    run = _run(request, session_id, key)
    _replayable(run)
    return (await _support(run, ("template", round_index, template_id), node, space))["meta"]


@router.get("/runs/{key}/rounds/{round_index}/templates/{template_id}/support/{table}")
async def template_support_table(
    request: Request,
    session_id: str,
    key: str,
    round_index: int,
    template_id: int,
    table: str,
    node: str = "pooled",
    space: Space = "consensus",
):
    if table not in SUPPORT_TABLES:
        raise HTTPException(404, f"no support table {table!r}; one of {SUPPORT_TABLES}")
    run = _run(request, session_id, key)
    _replayable(run)
    got = await _support(run, ("template", round_index, template_id), node, space)
    return _arrow(got["tables"][table])


__all__ = ["ATLAS_LIST_COLUMNS", "ATLAS_SORTS", "CLUSTER_SORTS", "SUPPORT_TABLES", "router"]

