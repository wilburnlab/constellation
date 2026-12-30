"""One atlas revision as Explore sees it (docs/plans/explore-v2.md §3.1,
§3.3.1, §3.8, §3.9): its population, its column catalogue, what it can
serve, and each column's values.

An :class:`AtlasExplore` is made once per atlas handle (``for_handle``) and
reads nothing until asked: the catalogue from schemas and descriptors, a
column when a query first needs it, the quantity matrix when a quantity
column is first asked for. Domain reads go through the names the modality
declares in ``DOMAIN_IMPORTS``.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pyarrow as pa

from constellation.viz.explore import catalogue as K
from constellation.viz.explore.columns import encode
from constellation.viz.modalities.transcriptome.explore import quant as Q

FEATURE_OWNER_PREFIX = "feature"
GROUPING_STAGE = "grouping-"
STATE_SUFFIX = "__state"
REASON_SUFFIX = "__reason"
#: What a state column's levels are (C7), in sorting order.
STATE_LEVELS = K.STATES


def _set_of(column: str) -> str | None:
    """A feature-table column's feature set: what comes before ``__``."""
    head, sep, _ = column.rpartition("__")
    return head if sep else None


def source_key(revision_dir) -> tuple:
    """What the budget keys a revision's entries by (its directory)."""
    from pathlib import Path

    return ("atlas", str(Path(revision_dir).resolve()))


class AtlasExplore:
    """Explore's view of one opened revision (an ``atlas.read.Atlas``), and
    the engine's source for it (``viz.explore.engine.Source``)."""

    id_column = "index.cluster_id"
    reads_column = "index.n_reads"

    def __init__(self, handle) -> None:
        self.handle = handle
        self.key = source_key(handle.path)
        self._lock = threading.RLock()
        self._catalogue: K.Catalogue | None = None
        self._capabilities: dict | None = None
        self._samples: Any = None
        self._samples_read = False
        self._layers: dict | None = None

    # ── what it is ────────────────────────────────────────────────────

    @property
    def revision(self) -> str:
        return self.handle.revision

    @property
    def population(self) -> str:
        from constellation.sequencing.transcriptome.atlas.read import atlas_population

        return atlas_population(self.handle)

    @property
    def n_rows(self) -> int:
        return self.index.num_rows

    @property
    def index(self) -> pa.Table:
        """The handle's index, pinned in the budget and counted (§3.3.2)."""
        from constellation.viz.explore.budget import BUDGET

        index = self.handle.index
        BUDGET.pin((self.key, "index"), index, index.nbytes)
        return index

    def samples(self):
        """The revision's ``Samples`` bundle (with its metadata), or None."""
        from constellation.sequencing.transcriptome.atlas.read import atlas_sample_bundle

        with self._lock:
            if not self._samples_read:
                self._samples = atlas_sample_bundle(self.handle)
                self._samples_read = True
        return self._samples

    def _fq_path(self):
        p = self.handle.path / "tables" / "feature_quant.parquet"
        return p if p.is_file() else None

    def capabilities(self) -> dict:
        """What the revision holds, and so what Explore offers (§3.9)."""
        from constellation.sequencing.transcriptome.annotate.export import (
            read_feature_columns,
            read_layer_descriptors,
        )

        if self._capabilities is None:
            samples = self.samples()
            self._capabilities = {
                "features": bool(read_feature_columns(self.handle)),
                "layers": sorted(read_layer_descriptors(self.handle)),
                "relations": (self.handle.path / "tables" / "cluster_edges.parquet").is_file(),
                "samples": samples is not None,
                "metadata": samples is not None and samples.metadata is not None,
                "quantities": self._fq_path() is not None,
                "fasta": (self.handle.path / "fasta" / "cluster.fa.gz").is_file(),
                "grouping_layers": sorted(self.layers()),
            }
        return self._capabilities

    # ── layers (groupings, neighbourhoods) ────────────────────────────

    #: A layer's columns that are the same on every edge (not kept).
    _CONSTANT = ("layer", "directed", "inferred")

    def layers(self) -> dict[str, dict]:
        """The layers groupings may use, by name: the annotation stages'
        (their descriptors, each with its ``family``: one written before
        families is read by name), else ``equivalent`` / ``contained`` from
        ``tables/cluster_edges.parquet`` (§3.9: a revision of ``tables/``
        alone)."""
        from constellation.sequencing.transcriptome.annotate.export import (
            read_layer_descriptors,
        )
        from constellation.viz.explore.grouping import family_of

        with self._lock:
            if self._layers is None:
                out = {}
                for name, d in read_layer_descriptors(self.handle).items():
                    out[name] = {**d, "family": family_of(name, d)}
                edges = self.handle.path / "tables" / "cluster_edges.parquet"
                if edges.is_file() and not ({"equivalent", "contained"} & set(out)):
                    from constellation.sequencing.transcriptome.annotate.layers import (
                        relation_layers,
                    )

                    for lay in relation_layers(self.handle):  # rare: read once
                        d = lay.descriptor.to_dict()
                        out[d["name"]] = {**d, "family": family_of(d["name"], d), "stage": "tables"}
                self._layers = out
            return self._layers

    def load_layer(self, name: str) -> pa.Table:
        """A layer's edges: ``src_cluster_id``, ``dst_cluster_id``,
        ``weight`` and its attributes, strings dictionary-encoded where that
        pays."""
        desc = self.layers().get(name)
        if desc is None:
            raise KeyError(f"atlas revision {self.revision} has no layer {name!r}")
        if desc.get("stage") == "tables":
            from constellation.sequencing.transcriptome.annotate.layers import relation_layers

            table = next(lay.table for lay in relation_layers(self.handle) if lay.descriptor.name == name)
        else:
            from constellation.sequencing.transcriptome.annotate.export import read_layer

            table = read_layer(self.handle, name)
        keep = [c for c in table.column_names if c not in self._CONSTANT]
        return pa.table({c: encode(table.column(c)) for c in keep})

    # ── the catalogue ─────────────────────────────────────────────────

    @property
    def catalogue(self) -> K.Catalogue:
        with self._lock:
            if self._catalogue is None:
                self._catalogue = K.Catalogue(
                    [*self._index_columns(), *self._feature_columns(), *self._quant_columns()]
                )
            return self._catalogue

    def _index_columns(self) -> list[K.Column]:
        from constellation.sequencing.transcriptome.atlas.read import atlas_index_descriptors

        held = set(self.handle.index.column_names)
        out = []
        for name, d in atlas_index_descriptors().items():
            if name not in held:
                continue
            atype = self.handle.index.schema.field(name).type
            typ = K.logical_type(atype)
            width = atype.byte_width if pa.types.is_fixed_size_binary(atype) else None
            out.append(
                K.Column(
                    id=K.column_id("index", name),
                    label=name,
                    role=K.INDEX,
                    owner="index",
                    type=typ,
                    kind=d.get("kind", ""),
                    description=d.get("description", ""),
                    provenance="the atlas's index (tables/index.parquet)",
                    licence="constellation",
                    levels=tuple(d["levels"]) if d.get("levels") else None,
                    units=d.get("units"),
                    reducer=d.get("reducer"),
                    aliases=(name,),
                    source=("index", name),
                    extra={"byte_width": width} if width else {},
                )
            )
        return out

    def _feature_columns(self) -> list[K.Column]:
        from constellation.sequencing.transcriptome.annotate.export import (
            read_feature_columns,
            read_feature_descriptors,
        )

        held = read_feature_columns(self.handle)
        if not held:
            return []
        descs = {d["column"]: d for d in read_feature_descriptors(self.handle)["descriptors"]}
        states = {
            _set_of(c): c for c in held if c.endswith(STATE_SUFFIX) and _set_of(c)
        }
        out = []
        for col, where in held.items():
            stage, dtype = where["stage"], where["dtype"]
            grouping = stage.startswith(GROUPING_STAGE)
            ns = ("stage", stage) if grouping else (FEATURE_OWNER_PREFIX, stage)
            cid = K.column_id(*ns, col)
            fset = _set_of(col)
            d = descs.get(col, {})
            base = dict(
                id=cid,
                owner=stage,
                type=K.logical_of_alias(dtype),
                provenance=d.get("source"),
                licence=d.get("licence"),
                aliases=(col,),
                source=("feature", col),
                feature_set=fset,
            )
            if col.endswith(STATE_SUFFIX) and fset:
                out.append(
                    K.Column(
                        **base,
                        label=f"{fset} · state",
                        role=K.FEATURE_STATE,
                        kind="category",
                        levels=STATE_LEVELS,
                        description=f"{fset}'s state for the cluster (hit, no_hit, refused, failed, not_in_scope)",
                    )
                )
            elif col.endswith(REASON_SUFFIX) and fset:
                out.append(
                    K.Column(
                        **base,
                        label=f"{fset} · reason",
                        role=K.FEATURE_REASON,
                        kind="label",
                        description=f"why {fset} is refused, failed or out of scope (null otherwise)",
                    )
                )
            else:
                state = states.get(fset)
                role = K.FEATURE_VALUE if state and not grouping else K.GROUPING if grouping else K.INDEX
                out.append(
                    K.Column(
                        **base,
                        label=f"{fset} · {d.get('name', col)}" if fset else col,
                        role=role,
                        kind=d.get("kind", ""),
                        description=d.get("description", ""),
                        levels=tuple(d["levels"]) if d.get("levels") else None,
                        reducer=d.get("reducer"),
                        state_column=(
                            K.column_id(FEATURE_OWNER_PREFIX, held[state]["stage"], state)
                            if role == K.FEATURE_VALUE
                            else None
                        ),
                    )
                )
        return out

    def quant_samples(self) -> tuple[list[int], dict[int, str]]:
        """The samples quantity columns are offered for, and their names."""
        import pyarrow.parquet as pq

        from constellation.sequencing.transcriptome.atlas.read import atlas_samples

        names = dict(atlas_samples(self.handle))
        ids = set(names)
        fq = self._fq_path()
        if fq is not None:
            sids = pq.read_table(fq, columns=["sample_id"]).column(0).to_numpy()
            ids |= {int(s) for s in np.unique(sids) if s >= 0}
        return sorted(ids), names

    def _quant_columns(self) -> list[K.Column]:
        if self._fq_path() is None:
            return []
        ids, names = self.quant_samples()
        prov = "tables/feature_quant.parquet"
        out = [
            K.Column(
                id=K.column_id("quant", "unassigned", "count"),
                label="unassigned · count",
                role=K.QUANTITY,
                owner="quant",
                type=K.INT,
                kind="count",
                units="reads",
                reducer="sum",
                provenance=prov,
                description="the cluster's reads assigned to no sample",
                source=("quant", "unassigned"),
            )
        ]
        for sid in ids:
            name = names.get(sid, f"sample {sid}")
            out.append(
                K.Column(
                    id=K.column_id("quant", "sample", sid, "count"),
                    label=f"{name} · count",
                    role=K.QUANTITY,
                    owner="quant",
                    type=K.INT,
                    kind="count",
                    units="reads",
                    reducer="sum",
                    provenance=prov,
                    description=f"the cluster's reads in sample {name!r} (0 where none)",
                    source=("quant", "sample", sid, "count"),
                    extra={"sample_id": sid, "sample": name},
                )
            )
            out.append(
                K.Column(
                    id=K.column_id("quant", "sample", sid, "cpm"),
                    label=f"{name} · CPM",
                    role=K.QUANTITY,
                    owner="quant",
                    type=K.FLOAT,
                    kind="cpm",
                    units="per million assigned reads",
                    provenance=prov,
                    description=(
                        f"reads per million of sample {name!r}'s assigned reads "
                        f"(null where it has none)"
                    ),
                    source=("quant", "sample", sid, "cpm"),
                    extra={"sample_id": sid, "sample": name},
                )
            )
        samples = self.samples()
        md = samples.metadata if samples is not None else None
        if md is None:
            return out
        levels = Q.metadata_levels(md.types, md.levels, md.table)
        for col, values in levels.items():
            for value in values:
                token = Q.level_token(value)
                shown = str(value).lower() if isinstance(value, bool) else str(value)
                extra = {"metadata_column": col, "level": value}
                for measure, typ, kind, desc in (
                    ("count", K.INT, "count", "reads in samples of this level"),
                    ("mean_cpm", K.FLOAT, "cpm", "mean CPM over this level's samples with reads (zeros included)"),
                    ("fraction", K.FLOAT, "fraction", f"this level's reads / the cluster's reads in samples with a {col}"),
                ):
                    out.append(
                        K.Column(
                            id=K.column_id("quant", "level", col, token, measure),
                            label=f"{col} = {shown} · {measure.replace('_', ' ')}",
                            role=K.QUANTITY,
                            owner="quant",
                            type=typ,
                            kind=kind,
                            units="reads" if measure == "count" else None,
                            reducer="sum" if measure == "count" else None,
                            provenance=f"{prov} and the samples' metadata",
                            description=desc,
                            source=("quant", "level", col, value, measure),
                            extra=extra,
                        )
                    )
            out.append(
                K.Column(
                    id=K.column_id("quant", "missing", col, "fraction"),
                    label=f"{col} missing · fraction",
                    role=K.QUANTITY,
                    owner="quant",
                    type=K.FLOAT,
                    kind="fraction",
                    provenance=f"{prov} and the samples' metadata",
                    description=f"the cluster's reads in samples with no {col} / all its assigned reads",
                    source=("quant", "missing", col),
                    extra={"metadata_column": col},
                )
            )
        return out

    # ── values ───────────────────────────────────────────────────────

    def matrix(self, lease) -> Q.QuantMatrix:
        """The counts as a dense matrix, held by ``lease``: an entry of the
        budget like any derived object, made once however many ask together
        (a heavy computation), evicted when nothing holds it and refused
        beforehand when its estimate cannot fit beside what is held. It was
        pinned, which admits past the budget: one quantity column could
        leave no room for any other query until the source closed (Codex,
        2026-12-17)."""
        import pyarrow.parquet as pq

        from constellation.viz.explore.budget import BUDGET

        fq = self._fq_path()
        if fq is None:
            raise KeyError("this revision holds no feature_quant")

        def make() -> Q.QuantMatrix:
            ids, _names = self.quant_samples()
            BUDGET.check("the quantity matrix", self.matrix_estimate(len(ids)))
            return Q.build_matrix(
                self.index.column("cluster_id").to_numpy(),
                pq.read_table(fq, columns=["feature_id", "sample_id", "count"]),
                ids,
            )

        return BUDGET.get(
            (self.key, "matrix"), make, lambda m: m.nbytes, lease,
            what="the quantity matrix", heavy=True,
        )

    def matrix_estimate(self, n_samples: int) -> int:
        """Bytes building the matrix takes at most: the matrix (int64 counts
        and unassigned) and, while it is built, the table read and its
        arrays (three int64 columns, each read and made into numpy, and the
        row and column positions)."""
        import pyarrow.parquet as pq

        rows = pq.ParquetFile(self._fq_path()).metadata.num_rows
        return 8 * self.n_rows * (n_samples + 1) + 8 * rows * 8

    def read(self, column: K.Column) -> pa.Array:
        """The column's values, one per cluster in index order, as Explore
        holds them (a string column dictionary-encoded where that pays).
        Not counted in the budget: the engine loads through ``load``."""
        return self.load(column)

    def load(self, column: K.Column) -> pa.Array:
        from constellation.sequencing.transcriptome.annotate.export import read_features

        src = column.source
        if src[0] == "index":
            return encode(self.index.column(src[1]))
        if src[0] == "feature":
            got = read_features(self.handle, [src[1]]).column(src[1])
            return encode(got)
        if src[0] == "quant":
            return self._quant(src)
        raise KeyError(f"no reader for {column.id}")

    def load_many(self, columns: list[K.Column]) -> list[pa.Array]:
        """Several columns: the feature table's in one read."""
        from constellation.sequencing.transcriptome.annotate.export import read_features

        feats = [c.source[1] for c in columns if c.source[0] == "feature"]
        table = read_features(self.handle, list(dict.fromkeys(feats))) if feats else None
        return [
            encode(table.column(c.source[1])) if c.source[0] == "feature" else self.load(c)
            for c in columns
        ]

    def _quant(self, src: tuple) -> pa.Array:
        from constellation.viz.explore.budget import BUDGET

        with BUDGET.lease() as lease:
            return self._quant_of(self.matrix(lease), src)

    def _quant_of(self, m: Q.QuantMatrix, src: tuple) -> pa.Array:
        if src[1] == "unassigned":
            return Q.unassigned_count(m)
        if src[1] == "sample":
            sid, measure = int(src[2]), src[3]
            return Q.sample_count(m, sid) if measure == "count" else Q.sample_cpm(m, sid)
        md = self.samples().metadata
        if src[1] == "missing":
            return Q.missing_fraction(m, Q.without_value(md.table, src[2]))
        col, value, measure = src[2], src[3], src[4]
        members = Q.level_members(md.table, col, value)
        if measure == "count":
            return Q.level_count(m, members)
        if measure == "mean_cpm":
            return Q.level_mean_cpm(m, members)
        return Q.level_fraction(m, members, Q.with_value(md.table, col))

    def held_bytes(self, column: K.Column, arr: pa.Array) -> int:
        """What loading ``column`` added: nothing for an index column held as
        a view of the pinned index."""
        if column.source[0] == "index":
            chunked = self.handle.index.column(column.source[1])
            if chunked.num_chunks == 1 and arr.type == chunked.type:
                return 0
        return int(arr.nbytes)

    def describe(self) -> dict:
        """The catalogue response: revision, population, semantics,
        capabilities and every column."""
        return {
            "revision": self.revision,
            "population": self.population,
            "semantics": K.SEMANTICS_VERSION,
            "n_rows": self.n_rows,
            "capabilities": self.capabilities(),
            "columns": self.catalogue.to_json(),
            # each stage's key, so a restored view can say which differ (§3.1)
            "stages": {str(k): str(v) for k, v in dict(getattr(self.handle.manifest, "stages", {}) or {}).items()},
        }


_MAKE = threading.Lock()


def for_handle(handle) -> AtlasExplore:
    """The handle's :class:`AtlasExplore` (kept on it: one per revision)."""
    got = getattr(handle, "_viz_explore", None)
    if got is None:
        with _MAKE:
            got = getattr(handle, "_viz_explore", None)
            if got is None:
                got = AtlasExplore(handle)
                handle._viz_explore = got
    return got


__all__ = ["AtlasExplore", "for_handle", "source_key"]
