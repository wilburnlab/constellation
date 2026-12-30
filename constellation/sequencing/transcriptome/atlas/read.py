"""Reading an atlas (docs/plans/transcriptome-atlas.md, PR1 P7).

Plain functions over one opened revision, shared by a notebook and the
browser; nothing here replays, and nothing imports the EM::

    atlas = open_atlas("run/atlas")          # resolves CURRENT once
    atlas_index(atlas)                       # one narrow row per cluster
    atlas_cluster(atlas, 1857)               # its row, sequences, samples, evidence
    atlas_support(atlas, 1857)               # the support view's wire (v2), from the store
    find_in_atlas(atlas, "MKTAYIAK")         # ids, content ids, read ids, protein substrings

A handle holds the revision it opened: a newer revision published while it
is open is not seen until the atlas is opened again.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core import revisions as R
from constellation.sequencing.transcriptome.atlas.schemas import (
    EVIDENCE_ARCS_FILE,
    EVIDENCE_CLUSTERS_FILE,
    EVIDENCE_COLUMNS_FILE,
)
from constellation.sequencing.transcriptome.atlas.store import SupportStore
from constellation.sequencing.transcriptome.atlas.wire import (
    ARCS_SCHEMA,
    COLUMNS_SCHEMA,
    DEPARTURES_SCHEMA,
    INSERTIONS_SCHEMA,
    PLACED,
    READS_SCHEMA,
    WIRE_VERSION,
    SupportTables,
    allele_of_byte,
)

ATLAS_KIND = "transcriptome_atlas"


class AtlasError(ValueError):
    """Not an atlas, not a finished one, or not one this code reads; or a
    cluster it does not hold."""


class Atlas:
    """One revision of an atlas, opened. Its parts are read on first use and
    kept: the index (narrow), the support store (memory-mapped), the
    evidence (memory-mapped)."""

    def __init__(self, revision_dir: Path, atlas_dir: Path | None) -> None:
        from constellation.core.manifests import ManifestError, read_manifest
        from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest

        # Resolved once (C4; review of 2026-12-07, S1): a revision given
        # through ``CURRENT`` is the revision it named when opened, and every
        # part read later is that revision's, whatever CURRENT names by then.
        self.path = Path(revision_dir).resolve()
        self.atlas_dir = atlas_dir
        try:
            self.manifest = read_manifest(self.path, AtlasManifest)
        except ManifestError as exc:
            raise AtlasError(str(exc)) from None
        self.revision = self.manifest.revision or self.path.name
        self._index: pa.Table | None = None
        self._store: SupportStore | None = None
        self._evidence: tuple | None = None
        self._samples: dict | None = None
        self._ids: np.ndarray | None = None

    def __repr__(self) -> str:
        return f"Atlas({self.path}, revision={self.revision!r})"

    def has(self, part: str) -> bool:
        return (self.path / part).is_dir()

    @property
    def index(self) -> pa.Table:
        if self._index is None:
            # Ids before the index (S2): a thread that finds the index set
            # also finds its ids. Two first touches each read it once.
            index = pq.read_table(self.path / "tables" / "index.parquet")
            self._ids = index.column("cluster_id").to_numpy()
            self._index = index
        return self._index

    @property
    def store(self) -> SupportStore:
        if self._store is None:
            if not self.has("support"):
                raise AtlasError(f"{self.path}: no support/ in this revision")
            self._store = SupportStore.open(self.path / "support")
        return self._store

    def row(self, cluster_id: int) -> int:
        """The index row of ``cluster_id``; ``AtlasError`` if it has none."""
        self.index
        ids = self._ids
        i = int(np.searchsorted(ids, int(cluster_id)))
        if i >= ids.size or int(ids[i]) != int(cluster_id):
            raise AtlasError(f"atlas {self.revision} has no cluster {cluster_id}")
        return i

    def cluster_slice(self, cluster_id: int):
        """The store's rows of ``cluster_id``; ``AtlasError`` if the index or
        the store has none (S6)."""
        self.row(cluster_id)
        try:
            return self.store.cluster_slice(int(cluster_id))
        except KeyError:
            raise AtlasError(
                f"atlas {self.revision}: the support store holds no cluster "
                f"{cluster_id}"
            ) from None


def open_atlas(path: Path | str) -> Atlas:
    """Open an atlas: its directory (``CURRENT`` resolved once), one of its
    revisions, or the run it belongs to (``<run>/atlas``)."""
    from constellation.core.manifests import ManifestError, manifest_kind

    p = Path(path).expanduser()
    try:
        kind = manifest_kind(p) if p.is_dir() else None
    except ManifestError:  # a manifest of another shape: not an atlas's
        kind = None
    if kind == ATLAS_KIND:
        # A revision given through a link (``atlas/CURRENT``) is the one it
        # names now, held from here on (S1).
        p = p.resolve()
        parent = p.parent
        return Atlas(p, parent.parent if parent.name == R.REVISIONS else None)
    for candidate in (p, p / "atlas"):
        rev = R.resolve_current(candidate)
        if rev is not None:
            return Atlas(rev, candidate)
    raise AtlasError(
        f"{p}: not an atlas (no CURRENT revision and no transcriptome_atlas "
        f"manifest); make one with: constellation transcriptome atlas --run <run>"
    )


def atlas_run_mismatch(atlas: Atlas, run_dir: Path | str) -> str | None:
    """Why the revision does not describe ``run_dir`` as it is now, or None.

    Another run (by identity, or by path for a revision from before
    identities were recorded), or this run finalized again since the
    revision was made from it: every finalization rewrites the run's
    manifest, whose ``created_at`` the revision recorded (for a revision
    that did not, the sha256 of ``cluster_nodes.parquet`` its tables were
    made from). A reader that shows the atlas beside its run (the browser:
    list and detail from the atlas, Inspect by replay of the run) does so
    only when this is None (review of 2026-12-07, V1)."""
    from constellation.core.stages import file_sha256
    from constellation.sequencing.transcriptome.atlas.identity import (
        different_run,
        run_generation,
        run_identity,
    )

    run_dir = Path(run_dir)
    m = atlas.manifest
    other = different_run(m.run_identity, m.run_dir, run_identity(run_dir), run_dir)
    if other is not None:
        return f"atlas revision {atlas.revision} is of another run: {other}"
    rebuild = f"rebuild it: constellation transcriptome atlas --run {run_dir}"
    # The builder's rule (``identity.run_generation``).
    now = run_generation(run_dir)
    if m.run_created_at:
        if now != m.run_created_at:
            return (
                f"the run was finalized again ({now or 'its manifest is gone'}) "
                f"after atlas revision {atlas.revision} was made from it "
                f"({m.run_created_at}); {rebuild}"
            )
        return None
    tables = R.stage_record(atlas.path, "tables") or {}
    files = (tables.get("inputs") or {}).get("files") or {}
    want = files.get("cluster_nodes.parquet")
    path = run_dir / "cluster_nodes.parquet"
    have = file_sha256(path) if path.is_file() else None
    if want and have != want:
        return (
            f"the run's final clusters changed after atlas revision "
            f"{atlas.revision} was made from them; {rebuild}"
        )
    return None


def atlas_info(atlas: Atlas) -> dict:
    """What the revision is: its manifest, what it holds, its samples."""
    m = atlas.manifest
    return {
        "revision": atlas.revision,
        "path": str(atlas.path),
        "atlas_dir": str(atlas.atlas_dir) if atlas.atlas_dir else None,
        "run_dir": m.run_dir,
        "round": m.round,
        "n_clusters": m.n_clusters,
        "n_reads": m.n_reads,
        "contents": list(m.contents),
        "capabilities": {
            k: atlas.has(k)
            for k in ("support", "evidence", "tables", "fasta", "samples")
        },
        "stages": dict(m.stages),
        "rules": dict(m.rules),
        "orf": dict(m.orf),
        "placement": dict(m.placement),
        "by_role": dict(m.by_role),
        "verified": dict(m.verified),
        "wire": m.wire_version,
        "samples": {str(k): v for k, v in atlas_samples(atlas).items()},
    }


def atlas_samples(atlas: Atlas) -> dict[int, str]:
    """Sample id → name, from the revision's ``samples/`` (empty without)."""
    if atlas._samples is None:
        path = atlas.path / "samples" / "samples.parquet"
        names: dict[int, str] = {}
        if path.exists():
            t = pq.read_table(path, columns=["sample_id", "sample_name"])
            names = {
                int(i): str(n)
                for i, n in zip(t.column(0).to_pylist(), t.column(1).to_pylist())
            }
        atlas._samples = names
    return atlas._samples


#: The population digest's recipe; a change of it is a new version.
POPULATION_VERSION = 1


def population_digest(cluster_ids, consensus_digests, n_reads) -> str:
    """xxh3-128 (hex) over every cluster in the order given: its id (8 bytes,
    little-endian), its consensus digest (16 bytes) and its read count (8
    bytes, little-endian), then the count of clusters (8 bytes).

    Two revisions with the same digest hold the same clusters under the same
    ids (docs/plans/explore-v2.md §3.1); a cluster id names a cluster only
    within one population, since a run finalized again numbers its clusters
    afresh. ``n_reads`` is in it so that one consensus with another
    membership is another cluster for counts."""
    import xxhash

    ids = np.asarray(cluster_ids, dtype="<i8")
    reads = np.asarray(n_reads, dtype="<i8")
    digests = consensus_digests
    if isinstance(digests, (pa.Array, pa.ChunkedArray)):
        if isinstance(digests, pa.ChunkedArray):
            digests = digests.combine_chunks()
        if digests.null_count:
            raise AtlasError("a cluster without a consensus digest")
        offset = digests.offset * 16
        raw = np.frombuffer(digests.buffers()[1], np.uint8)[offset : offset + 16 * len(digests)]
    else:
        raw = np.frombuffer(b"".join(digests), np.uint8)
    n = ids.size
    if raw.size != 16 * n or reads.size != n:
        raise AtlasError("population digest: columns of different lengths")
    rows = np.empty((n, 32), np.uint8)
    rows[:, :8] = ids.view(np.uint8).reshape(n, 8)
    rows[:, 8:24] = raw.reshape(n, 16)
    rows[:, 24:] = reads.view(np.uint8).reshape(n, 8)
    h = xxhash.xxh3_128()
    h.update(rows.tobytes())
    h.update(np.int64(n).astype("<i8").tobytes())
    return h.hexdigest()


def atlas_population(atlas: Atlas) -> str:
    """The revision's population digest (:func:`population_digest` over its
    index), computed once per handle."""
    got = getattr(atlas, "_population", None)
    if got is None:
        index = atlas.index
        got = population_digest(
            index.column("cluster_id").to_numpy(),
            index.column("consensus_digest"),
            index.column("n_reads").to_numpy(),
        )
        atlas._population = got
    return got


def atlas_sample_bundle(atlas: Atlas):
    """The revision's ``samples/`` bundle as a ``sequencing.samples.Samples``
    (its ``metadata`` the typed columns per sample, or None), or None where
    the revision has no samples (docs/plans/explore-v2.md §3.2). A bundle
    whose metadata names other samples is an ``AtlasError``."""
    from constellation.sequencing.samples import SampleMetadataError, load_samples

    path = atlas.path / "samples"
    if not (path / "samples.parquet").is_file():
        return None
    got = getattr(atlas, "_sample_bundle", None)
    if got is None:
        try:
            got = load_samples(path)
        except (SampleMetadataError, ValueError) as exc:
            raise AtlasError(f"atlas {atlas.revision}: its samples/ is damaged: {exc}") from None
        atlas._sample_bundle = got
    return got


def atlas_index_descriptors() -> dict[str, dict]:
    """What each column of an atlas's index is (``schemas.ATLAS_INDEX_DESCRIPTORS``),
    with its Arrow type: a copy, by column."""
    from constellation.sequencing.transcriptome.atlas.schemas import (
        ATLAS_INDEX_DESCRIPTORS,
        ATLAS_INDEX_TABLE,
    )

    return {
        f.name: {**ATLAS_INDEX_DESCRIPTORS.get(f.name, {}), "dtype": str(f.type)}
        for f in ATLAS_INDEX_TABLE
    }


def atlas_index(atlas: Atlas, columns: list[str] | None = None) -> pa.Table:
    """One narrow row per cluster (``ATLAS_INDEX_TABLE``), sorted by id."""
    t = atlas.index
    return t.select(columns) if columns else t


def atlas_sequences(atlas: Atlas, cluster_ids) -> pa.Table:
    """``cluster_id, consensus, protein`` of ``cluster_ids`` (row groups
    pruned by their id statistics)."""
    ids = pa.array(sorted({int(i) for i in cluster_ids}), pa.int64())
    return pq.read_table(
        atlas.path / "tables" / "sequences.parquet",
        filters=pc.field("cluster_id").isin(ids),
    ).sort_by("cluster_id")


def _consensus(atlas: Atlas, cluster_id: int) -> tuple[str, str | None, bool]:
    """A cluster's consensus and protein, and whether the consensus is the
    one the index's digest names (the store's ``content_id`` check). What
    rebuilds reads from it (:func:`atlas_columns`, :func:`export_bam`) takes
    :func:`_checked_consensus`."""
    import xxhash

    seqs = atlas_sequences(atlas, [cluster_id])
    if seqs.num_rows != 1:
        raise AtlasError(
            f"atlas {atlas.revision}: no sequence for cluster {cluster_id}"
        )
    cons = seqs.column("consensus")[0].as_py() or ""
    prot = seqs.column("protein")[0].as_py()
    want = atlas.index.column("consensus_digest")[atlas.row(cluster_id)].as_py()
    return cons, prot, xxhash.xxh3_128_digest(cons.encode("ascii", "replace")) == want


def atlas_cluster(atlas: Atlas, cluster_id: int) -> dict:
    """One cluster: its index row, consensus and protein, counts by sample,
    and where its M-step evidence came from."""
    i = atlas.row(cluster_id)
    out = atlas.index.slice(i, 1).to_pylist()[0]
    for k in ("consensus_digest", "protein_digest"):
        if out.get(k) is not None:
            out[k] = out[k].hex()
    cons, prot, ok = _consensus(atlas, cluster_id)
    out.update(consensus=cons, protein=prot, consensus_checked=ok)
    names = atlas_samples(atlas)
    samples = []
    fq = atlas.path / "tables" / "feature_quant.parquet"
    if fq.exists():
        t = pq.read_table(
            fq,
            columns=["sample_id", "count", "tpm"],
            filters=[("feature_id", "==", int(cluster_id))],
        )
        for sid, n, tpm in zip(
            t.column(0).to_pylist(), t.column(1).to_pylist(), t.column(2).to_pylist()
        ):
            samples.append(
                {"sample_id": sid, "sample": names.get(sid), "count": n, "tpm": tpm}
            )
    out["samples"] = sorted(
        samples, key=lambda c: (c["sample_id"] is None, c["sample_id"])
    )
    out["evidence"] = _evidence_of(atlas, cluster_id)[2]
    return out


def _checked_consensus(atlas: Atlas, cluster_id: int) -> str:
    """A cluster's consensus, refused (``AtlasError``) unless it is the one
    the index's digest names: the store's reads are departures from it."""
    cons, _prot, ok = _consensus(atlas, cluster_id)
    if not ok:
        raise AtlasError(
            f"atlas {atlas.revision}: cluster {cluster_id}'s consensus is not the "
            f"one the index's digest names"
        )
    return cons


def atlas_reads(atlas: Atlas, cluster_id: int) -> pa.Table:
    """The store's rows of a cluster's members (``ATLAS_READ_TABLE``)."""
    return atlas.cluster_slice(cluster_id).reads


def _model(atlas: Atlas):
    from dataclasses import fields

    from constellation.sequencing.transcriptome.cluster.denovo.variants import (
        ErrorModel,
    )

    recorded = dict(atlas.manifest.error_model or {})
    names = {f.name for f in fields(ErrorModel)}
    return ErrorModel(**{k: v for k, v in recorded.items() if k in names}), float(
        recorded.get("eps_floor", 0.0) or 0.0
    )


def atlas_columns(atlas: Atlas, cluster_id: int, *, over: str = "pass") -> pa.Table:
    """Per consensus column, from the fresh alignments of the cluster's
    members (``SupportStore.columns``), under the run's ErrorModel."""
    cons = _checked_consensus(atlas, cluster_id)
    atlas.cluster_slice(cluster_id)
    model, eps_floor = _model(atlas)
    return atlas.store.columns(
        int(cluster_id), cons, over=over, model=model, eps_floor=eps_floor
    )


def _evidence_of(
    atlas: Atlas, cluster_id: int
) -> tuple[pa.Table | None, pa.Table | None, dict | None]:
    """The cluster's mapped evidence columns and arcs and its provenance
    (Nones where the revision has no evidence or the cluster none)."""
    if not atlas.has("evidence"):
        return None, None, None
    if atlas._evidence is None:
        ev = atlas.path / "evidence"
        tabs = tuple(
            pa.ipc.open_file(pa.memory_map(str(ev / name), "r")).read_all()
            for name in (
                EVIDENCE_COLUMNS_FILE,
                EVIDENCE_ARCS_FILE,
                EVIDENCE_CLUSTERS_FILE,
            )
        )
        atlas._evidence = (*tabs, tabs[2].column("cluster_id").to_numpy())
    cols, arcs, cl, ids = atlas._evidence
    i = int(np.searchsorted(ids, int(cluster_id)))
    if i >= ids.size or int(ids[i]) != int(cluster_id):
        return None, None, None
    rec = cl.slice(i, 1).to_pylist()[0]
    return (
        cols.slice(rec["col_lo"], rec["col_hi"] - rec["col_lo"]),
        arcs.slice(rec["arc_lo"], rec["arc_hi"] - rec["arc_lo"]),
        rec,
    )


def atlas_support(atlas: Atlas, cluster_id: int) -> tuple[SupportTables, dict]:
    """The support view of a cluster from the store, as the wire's tables
    (v2) and a summary: every member against the cluster's consensus, with
    the M-step's evidence marked where the revision has it (C6: it describes
    the parent template's sample, and the summary says so)."""
    cid = int(cluster_id)
    i = atlas.row(cid)
    row = atlas.index.slice(i, 1).to_pylist()[0]
    cons, _prot, checked = _consensus(atlas, cid)
    s = atlas.cluster_slice(cid)
    r = s.reads
    n = r.num_rows
    n_dep = np.diff(s.dep_start).astype(np.int32)
    q_start = r.column("q_start").to_numpy(zero_copy_only=False)
    q_end = r.column("q_end").to_numpy(zero_copy_only=False)
    length = r.column("read_length").to_numpy().astype(np.float64)
    placed = (r.column("placement").to_numpy() & PLACED) > 0

    def opt_int(values: np.ndarray, typ) -> pa.Array:
        v = np.asarray(values, dtype=np.float64)
        ok = placed & np.isfinite(v)
        return pa.array(np.where(ok, v, 0).astype(np.int64), mask=~ok).cast(typ)

    hap = row.get("haplotype_id")
    reads = pa.table(
        {
            "idx": pa.array(np.arange(n, dtype=np.int32)),
            "read_row": r.column("read_row").cast(pa.int32()),
            "read_id": r.column("read_id"),
            "window_start": r.column("window_start"),
            "sample_id": r.column("sample_id"),
            "node": pa.array(np.full(n, int(hap) if hap is not None else 0, np.int32)),
            "role": r.column("role"),
            "source_node": r.column("source_node"),
            "placement": r.column("placement"),
            "floor": r.column("floor"),
            "span_lo": r.column("span_lo"),
            "span_hi": r.column("span_hi"),
            "n_departures": pa.array(n_dep),
            "clip_5p": opt_int(q_start, pa.int32()),
            "clip_3p": opt_int(length - q_end.astype(np.float64), pa.int32()),
            **{
                c: r.column(c)
                for c in (
                    "dorado_quality",
                    "aln_identity",
                    "estep_identity",
                    "logl_delta",
                    "runner_up_template_id",
                    "runner_up_identity",
                    "runner_up_logl_gap",
                    "mstep_sampled",
                    "mstep_folded",
                    "mstep_margin",
                )
            },
        }
    ).cast(READS_SCHEMA)

    base = s.departures.column("base").to_numpy()
    lut = np.array([allele_of_byte(b) for b in range(256)], dtype=np.int8)
    departures = pa.table(
        {
            "read_idx": pa.array(np.repeat(np.arange(n, dtype=np.int32), n_dep)),
            "col": s.departures.column("col"),
            "allele": pa.array(lut[base]),
            "base": s.departures.column("base"),
        },
        schema=DEPARTURES_SCHEMA,
    )
    n_ins = np.diff(s.ins_start)
    insertions = pa.table(
        {
            "read_idx": pa.array(np.repeat(np.arange(n, dtype=np.int32), n_ins)),
            "before_col": s.insertions.column("before_col"),
            "length": pc.binary_length(s.insertions.column("bases")).cast(pa.int32()),
            "placed": pa.array(np.zeros(s.insertions.num_rows, bool)),
            "kind": s.insertions.column("kind"),
            "bases": s.insertions.column("bases"),
        },
        schema=INSERTIONS_SCHEMA,
    )

    model, eps_floor = _model(atlas)
    st = atlas.store.columns(cid, cons, over="pass", model=model, eps_floor=eps_floor)
    n_cols = st.num_rows
    ref = st.column("ref_base").to_numpy().astype(np.int8)
    ev_cols, ev_arcs, provenance = _evidence_of(atlas, cid)
    candidate = np.zeros(n_cols, bool)
    frame_col = np.full(n_cols, -1, np.int32)
    template_col = np.full(n_cols, -1, np.int32)
    route = pa.nulls(n_cols, pa.int8())
    signature = pa.nulls(n_cols, pa.int32())
    arcs = ARCS_SCHEMA.empty_table()
    # What of the evidence is drawn, and why the rest is not (S6, C6): a
    # column the consensus has no column for (an insertion, or outside it)
    # and an arc touching one, or below the linkage threshold, are counted.
    drawn = {
        "columns": 0,
        "columns_drawn": 0,
        "columns_insertion": 0,
        "columns_outside": 0,
        "arcs": 0,
        "arcs_drawn": 0,
        "arcs_unmapped": 0,
        "arcs_below_linkage": 0,
    }
    if ev_cols is not None:
        status = ev_cols.column("status").to_pylist()
        drawn["columns"] = len(status)
        drawn["columns_drawn"] = status.count("mapped")
        drawn["columns_insertion"] = status.count("insertion")
        drawn["columns_outside"] = status.count("outside")
    if ev_arcs is not None:
        unmapped = pc.invert(
            pc.and_(
                pc.is_valid(ev_arcs.column("u_col")),
                pc.is_valid(ev_arcs.column("v_col")),
            )
        )
        below = pc.and_(
            pc.invert(unmapped), pc.fill_null(ev_arcs.column("below_linkage"), False)
        )
        drawn["arcs"] = ev_arcs.num_rows
        drawn["arcs_unmapped"] = int(pc.sum(unmapped).as_py() or 0)
        drawn["arcs_below_linkage"] = int(pc.sum(below).as_py() or 0)
        drawn["arcs_drawn"] = (
            drawn["arcs"] - drawn["arcs_unmapped"] - drawn["arcs_below_linkage"]
        )
    if ev_cols is not None and ev_cols.num_rows:
        mapped = ev_cols.filter(pc.equal(ev_cols.column("status"), "mapped"))
        at = mapped.column("col").to_numpy().astype(np.int64)
        candidate[at] = True
        frame_col[at] = mapped.column("frame_col").to_numpy()
        template_col[at] = mapped.column("template_col").to_numpy()
        rt = np.full(n_cols, -1, np.int8)
        rt[at] = mapped.column("route").to_numpy()
        route = pa.array(rt, mask=~candidate)
        sg = np.full(n_cols, -1, np.int32)
        sg[at] = mapped.column("signature").to_numpy()
        signature = pa.array(sg, mask=~candidate)
    if ev_arcs is not None and ev_arcs.num_rows:
        a = ev_arcs.filter(
            pc.and_(
                pc.and_(
                    pc.is_valid(ev_arcs.column("u_col")),
                    pc.is_valid(ev_arcs.column("v_col")),
                ),
                pc.invert(pc.fill_null(ev_arcs.column("below_linkage"), False)),
            )
        )
        arcs = pa.table(
            {
                "u_col": a.column("u_col"),
                "v_col": a.column("v_col"),
                "self_edge": a.column("self_edge"),
                "n11": a.column("n11").cast(pa.float64()),
                "n": a.column("n").cast(pa.float64()),
                "phi": a.column("phi"),
                "log_odds": a.column("log_odds"),
                "p_value": pc.fill_null(a.column("p_value"), 1.0),
            }
        ).cast(ARCS_SCHEMA)
    columns = pa.table(
        {
            "col": st.column("col"),
            "frame_col": pa.array(frame_col),
            "template_col": pa.array(template_col),
            "ref_base": pa.array(np.where(ref > 5, 5, ref).astype(np.int8)),
            "depth": st.column("depth"),
            "base_cov": st.column("base_cov"),
            "major": st.column("major"),
            "minor_frac": st.column("minor_frac"),
            "eps": st.column("eps"),
            "hp_run": st.column("hp_run"),
            "candidate": pa.array(candidate),
            "route": route,
            "signature": signature,
        }
    ).cast(COLUMNS_SCHEMA)

    tables = SupportTables(
        space="consensus",
        reference="cluster",
        consensus=cons,
        n_columns=n_cols,
        reads=reads,
        departures=departures,
        insertions=insertions,
        columns=columns,
        arcs=arcs,
        verified=bool(checked),
        warnings=[],
        mismatch=[]
        if checked
        else ["the consensus is not the one the index's digest names"],
    )
    roles = r.column("role").to_numpy()
    meta = {
        "kind": "store",
        "wire": WIRE_VERSION,
        "source": "store",
        "revision": atlas.revision,
        "round": int(atlas.manifest.round),
        "cluster_id": cid,
        "haplotype_id": hap,
        "node_template_id": row.get("node_template_id"),
        "template_id": row.get("parent_template_id"),
        "rebuilt": row.get("rebuilt"),
        "n_reads": n,
        "n_sampled": int(
            np.sum(
                r.column("mstep_sampled")
                .fill_null(False)
                .to_numpy(zero_copy_only=False)
            )
        ),
        "nodes": [{"haplotype_id": int(hap) if hap is not None else 0, "n_reads": n}],
        "n_absorbed_reads": int(np.sum(roles == 1)),
        "n_folded_reads": int(np.sum(roles == 2)),
        "verified": bool(checked),
        "mismatch": list(tables.mismatch),
        "warnings": [],
        "verification": {
            "kind": "content_id",
            "passed": bool(checked),
            "detail": [] if checked else list(tables.mismatch),
        },
        "columns_source": "store",
        "rules": dict(atlas.manifest.rules),
        # C6: what the arcs and candidate columns describe, and how much of
        # the evidence is drawn.
        "evidence": provenance,
        "evidence_drawn": drawn if provenance is not None else None,
    }
    return tables, meta


def atlas_support_tables(
    atlas: Atlas, cluster_id: int
) -> tuple[dict[str, pa.Table], dict]:
    """:func:`atlas_support` as the wire's six named tables (``differences``,
    the columns where a template's nodes differ, is a replay's and empty
    here) and its summary, with the reference and row counts."""
    from constellation.sequencing.transcriptome.atlas.wire import DIFFERENCES_SCHEMA

    st, meta = atlas_support(atlas, cluster_id)
    tables = {
        "reads": st.reads,
        "departures": st.departures,
        "insertions": st.insertions,
        "columns": st.columns,
        "arcs": st.arcs,
        "differences": DIFFERENCES_SCHEMA.empty_table(),
    }
    meta = {
        **meta,
        "reference": st.reference,
        "space": st.space,
        "consensus": st.consensus,
        "n_columns": int(st.n_columns),
        "rows": {name: int(t.num_rows) for name, t in tables.items()},
    }
    return tables, meta


def find_in_atlas(atlas: Atlas, query: str, *, limit: int = 200) -> pa.Table:
    """Index rows matching ``query``: a cluster id or a content id, a protein
    substring (>= 4 upper-case residues), or a read id (the clusters of each
    of its windows)."""
    index = atlas.index
    q = query.strip()
    ids = index.column("cluster_id").to_numpy()
    hits = np.zeros(index.num_rows, dtype=bool)
    n = int(q) if q.isascii() and q.isdigit() and len(q) <= 19 else None
    if (
        q.startswith("cluster_")
        and q[8:].isascii()
        and q[8:].isdigit()
        and len(q) <= 27
    ):
        n = int(q[8:])
    if n is not None and n < 2**63:
        hits |= ids == n
        for name in ("consensus_content_id", "protein_content_id"):
            hits |= pc.fill_null(pc.equal(index.column(name), n), False).to_numpy(
                zero_copy_only=False
            )
    found: list[np.ndarray] = []
    if len(q) >= 4 and q.isalpha() and q.upper() == q:
        prot = pq.read_table(
            atlas.path / "tables" / "sequences.parquet",
            columns=["cluster_id", "protein"],
        )
        match = pc.fill_null(pc.match_substring(prot.column("protein"), q), False)
        found.append(
            prot.column("cluster_id").filter(match).to_numpy(zero_copy_only=False)
        )
    if q and atlas.has("support"):
        rows = atlas.store.rows_of_read(q)
        if rows.size:
            found.append(
                np.array([atlas.store.cluster_of_row(int(x)) for x in rows], np.int64)
            )
    if found:
        hits |= np.isin(ids, np.concatenate(found))
    return index.filter(pa.array(hits)).slice(0, limit)


def reads_by_id(atlas: Atlas, read_ids) -> pa.Table:
    """The store's rows of every window of each of ``read_ids`` (with its
    cluster), in the order asked; a single id may be given as a string.

    One-row slices, concatenated: ``take`` on the memory-mapped, many-chunk
    ``reads.arrow`` would concatenate the whole column first (C5; review of
    2026-12-07, S3)."""
    if isinstance(read_ids, (str, bytes)):
        read_ids = [read_ids]
    store = atlas.store
    rows = [r for rid in read_ids for r in store.rows_of_read(str(rid)).tolist()]
    if not rows:
        return store.reads.slice(0, 0)
    return pa.concat_tables([store.reads.slice(r, 1) for r in rows]).combine_chunks()


def export_bam(atlas: Atlas, cluster_ids, path: Path | str) -> Path:
    """The members of ``cluster_ids`` as a BAM against their consensus
    sequences (``cluster_<id>``): each read's whole window, soft-clipped at
    its ends, ``=``/``X``/``D``/``I`` from the stored rows; MAPQ 255 (not
    available: the atlas judged placement, not a mapping quality). An
    unplaced read is unmapped, and so is a placed read whose alignment
    consumes no consensus (insertions only), which no mapped record can
    express. Flagged reads keep their alignment and carry ``XP:i``, the
    placement bits. A read is named ``<read_id>:<window_start>``, or its id
    alone where the corpus kept no window start.

    The export keeps no case: BAM stores a sequence upper case, so a
    lower-case read base is ``=`` where it matches its consensus base (the
    store keeps the read's own byte; :meth:`SupportStore.reconstruct` gives
    it back). Each consensus is checked against the index's digest first."""
    import pysam

    ids = sorted({int(c) for c in cluster_ids})
    cons = {cid: _checked_consensus(atlas, cid) for cid in ids}
    slices = {cid: atlas.cluster_slice(cid) for cid in ids}
    header = {
        "HD": {"VN": "1.6", "SO": "unsorted"},
        "SQ": [{"SN": f"cluster_{c}", "LN": len(cons[c])} for c in ids],
        "PG": [{"ID": "constellation", "PN": "constellation transcriptome atlas"}],
    }
    path = Path(path)
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for k, cid in enumerate(ids):
            c = cons[cid]
            windows = atlas.store.reconstruct(cid, c)
            sl = slices[cid]
            cigars = cluster_cigars(sl, c)
            names = sl.reads.column("read_id").to_pylist()
            starts = sl.reads.column("window_start").to_pylist()
            placement = sl.reads.column("placement").to_pylist()
            span_lo = sl.reads.column("span_lo").to_pylist()
            for i, window in enumerate(windows):
                a = pysam.AlignedSegment(out.header)
                a.query_name = (
                    str(names[i]) if starts[i] is None else f"{names[i]}:{starts[i]}"
                )
                a.query_sequence = window.decode("ascii", "replace")
                a.set_tag("XP", int(placement[i]))
                ops = cigars[i]
                if ops is None or not any(op in _REF_OPS for op, _n in ops):
                    a.is_unmapped = True
                    out.write(a)
                    continue
                a.reference_id = k
                a.reference_start = int(span_lo[i])
                a.mapping_quality = 255
                a.cigartuples = ops
                out.write(a)
    return path


#: CIGAR operations that consume the reference (M, D, N, =, X).
_REF_OPS = frozenset({0, 2, 3, 7, 8})


def cluster_cigars(
    sl, consensus: str | bytes | None = None
) -> list[list[tuple[int, int]] | None]:
    """Every stored read of a cluster slice as SAM CIGAR tuples (S, =, X, D,
    I), None for an unplaced read. The slice's columns are read once, and
    each read costs its events (departures and insertions), not its span.

    With ``consensus``, a departure that differs from its consensus base in
    case alone is ``=`` (what a BAM, which keeps no case, holds); without,
    every departure that is not a gap is ``X``."""
    S, EQ, X, D, I = 4, 7, 8, 2, 1  # noqa: E741
    gap = ord("-")
    upper = (
        None
        if consensus is None
        else (
            consensus.encode() if isinstance(consensus, str) else bytes(consensus)
        ).upper()
    )
    span_lo = sl.reads.column("span_lo").to_pylist()
    span_hi = sl.reads.column("span_hi").to_pylist()
    dep_col = sl.departures.column("col").to_pylist()
    dep_base = sl.departures.column("base").to_pylist()
    ins_before = sl.insertions.column("before_col").to_pylist()
    ins_kind = sl.insertions.column("kind").to_pylist()
    ins_len = pc.binary_length(sl.insertions.column("bases")).to_pylist()
    dep_start = sl.dep_start.tolist()
    ins_start = sl.ins_start.tolist()
    out: list[list[tuple[int, int]] | None] = []
    for i, lo in enumerate(span_lo):
        if lo is None:
            out.append(None)
            continue
        hi = span_hi[i]
        events: list[tuple[int, int, int]] = []
        clip5 = clip3 = 0
        for k in range(ins_start[i], ins_start[i + 1]):
            kind = ins_kind[k]
            if kind == 0:
                events.append((ins_before[k], 0, ins_len[k]))
            elif kind == 1:
                clip5 = ins_len[k]
            elif kind == 2:
                clip3 = ins_len[k]
        for k in range(dep_start[i], dep_start[i + 1]):
            events.append((dep_col[k], 1, dep_base[k]))
        # An insertion sits before its column: ahead of a departure there.
        events.sort(key=lambda e: (e[0], e[1]))
        ops: list[tuple[int, int]] = []

        def push(op: int, n: int) -> None:
            if n <= 0:
                return
            if ops and ops[-1][0] == op:
                ops[-1] = (op, ops[-1][1] + n)
            else:
                ops.append((op, n))

        push(S, clip5)
        at = lo
        for col, is_dep, value in events:
            if col > at:
                push(EQ, col - at)
                at = col
            if is_dep:
                if value == gap:
                    push(D, 1)
                elif upper is not None and bytes([value]).upper()[0] == upper[col]:
                    push(EQ, 1)
                else:
                    push(X, 1)
                at = col + 1
            else:
                push(I, value)
        push(EQ, hi - at)
        push(S, clip3)
        out.append(ops)
    return out


def align_group(atlas: Atlas, frame: int, members, *, check=None):
    """``members`` aligned one by one to ``frame``'s consensus: a page on a
    de novo frame (docs/plans/explore-v2.md §3.7). Returns
    :class:`~constellation.sequencing.transcriptome.atlas.group.GroupTables`,
    a lossless wire (see that module)."""
    from constellation.sequencing.transcriptome.atlas.group import align_group as _align

    return _align(atlas, frame, members, check=check)


__all__ = [
    "Atlas",
    "AtlasError",
    "align_group",
    "atlas_cluster",
    "atlas_columns",
    "atlas_index",
    "atlas_index_descriptors",
    "atlas_info",
    "atlas_population",
    "atlas_reads",
    "atlas_run_mismatch",
    "atlas_sample_bundle",
    "atlas_samples",
    "atlas_sequences",
    "atlas_support",
    "atlas_support_tables",
    "cluster_cigars",
    "export_bam",
    "find_in_atlas",
    "open_atlas",
    "population_digest",
    "reads_by_id",
]
