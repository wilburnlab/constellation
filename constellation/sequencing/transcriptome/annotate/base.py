"""What a cluster-keyed annotator gives (docs/plans/transcriptome-atlas.md §7).

The engine in ``constellation.annotation`` is keyed by protein sequence and
shared by every run. Some features belong to a cluster of one atlas rather
than to its protein: the recorded ORF call within its consensus
(``orf_features``), and what its reads were aligned to (``read_vote``). Those
are computed here, per cluster, and never enter the shared cache.

A cluster-keyed annotator gives one :class:`ClusterFeatures`: a table with
one row per cluster asked for, the feature set's values beside its state
(C7's ``hit`` / ``no_hit`` / ``refused``, with a reason where one is needed),
and a :class:`Descriptor` per value column, which the feature table carries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.schemas import HIT, NO_HIT, REASONED_STATES, REFUSED

#: The states a cluster-keyed annotator gives (``failed`` is the cache's, for
#: a batch that can be retried; a cluster-keyed annotator either runs or
#: raises).
CLUSTER_STATES = (HIT, NO_HIT, REFUSED)

#: The columns every cluster-keyed table ends with.
STATE = "state"
REASON = "reason"


@dataclass(frozen=True)
class Descriptor:
    """What one value column of a feature set is.

    ``kind`` is how a reader should treat it: ``length`` / ``count`` (an
    integer), ``fraction`` (in [0, 1]), ``flag`` (a boolean), ``category``
    (one of ``levels``), ``id`` (an identifier, not a quantity) or ``label``
    (free text). ``reducer`` is how values of several clusters combine into
    one for a group of them (``sum``, ``max``, ``mode``, or ``None`` where no
    reduction means anything)."""

    name: str
    dtype: str
    kind: str
    description: str
    source: str
    licence: str = "constellation"
    reducer: str | None = None
    levels: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        out = {
            "name": self.name,
            "dtype": self.dtype,
            "kind": self.kind,
            "description": self.description,
            "source": self.source,
            "licence": self.licence,
            "reducer": self.reducer,
        }
        if self.levels:
            out["levels"] = list(self.levels)
        return out


@dataclass
class ClusterFeatures:
    """One feature set, computed per cluster.

    ``table`` is ``cluster_id``, then one column per descriptor (null where
    the state is not ``hit``), then ``state`` and ``reason``; one row per
    cluster asked for, sorted by ``cluster_id``. ``identity`` is plain JSON:
    what was computed and from what. ``report`` is the run's accounting."""

    feature_set: str
    table: pa.Table
    descriptors: tuple[Descriptor, ...]
    identity: dict
    report: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_cluster_table(self.table, self.descriptors)

    def state_counts(self) -> dict[str, int]:
        counts = pc.value_counts(self.table.column(STATE)).to_pylist()
        return {c["values"]: int(c["counts"]) for c in counts}


class ClusterTableError(ValueError):
    """A cluster-keyed table that breaks the contract above."""


def check_cluster_table(table: pa.Table, descriptors) -> None:
    """Raise :class:`ClusterTableError` unless ``table`` is ``cluster_id``,
    the descriptors' columns in order, ``state``, ``reason``; with each
    cluster once, in order, a known state, a reason exactly where the state
    needs one, and values only on ``hit`` rows."""
    names = [d.name for d in descriptors]
    want = ["cluster_id", *names, STATE, REASON]
    if table.column_names != want:
        raise ClusterTableError(f"columns {table.column_names}, expected {want}")
    ids = table.column("cluster_id")
    if ids.null_count:
        raise ClusterTableError("a null cluster_id")
    if table.num_rows == 0:
        return  # no clusters asked for (pc.all of nothing is null, not true)
    if table.num_rows > 1:
        a = ids.combine_chunks()
        if not pc.all(pc.greater(a.slice(1), a.slice(0, len(a) - 1))).as_py():
            raise ClusterTableError("cluster_id must be strictly increasing")
    states = table.column(STATE)
    bad = pc.invert(pc.is_in(states, pa.array(CLUSTER_STATES)))
    if states.null_count or pc.any(bad).as_py():
        raise ClusterTableError(
            f"states must be one of {CLUSTER_STATES}; got "
            f"{pc.unique(states).to_pylist()}"
        )
    needs = pc.is_in(states, pa.array(sorted(REASONED_STATES)))
    has = pc.is_valid(table.column(REASON))
    if not pc.all(pc.equal(needs, has)).as_py():
        raise ClusterTableError("a reason is given exactly for a refused cluster")
    not_hit = pc.not_equal(states, HIT)
    for name in names:
        if pc.any(pc.and_(not_hit, pc.is_valid(table.column(name)))).as_py():
            raise ClusterTableError(
                f"{name!r} has a value on a cluster that is not a hit"
            )


def as_array(values, typ: pa.DataType) -> pa.Array:
    """``values`` (an Arrow array, chunked or not, or a sequence) as one
    Arrow array of ``typ``."""
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks() if values.num_chunks else pa.array([], typ)
    if isinstance(values, pa.Array):
        return values if values.type == typ else values.cast(typ)
    return pa.array(values, typ)


def finish_table(
    cluster_id: pa.Array,
    values: dict[str, pa.Array],
    state: pa.Array,
    reason: pa.Array,
    descriptors,
) -> pa.Table:
    """The table of a feature set: values nulled wherever the state is not
    ``hit``, in the descriptors' order and types."""
    hit = pc.equal(state, HIT)
    cols = {"cluster_id": cluster_id}
    for d in descriptors:
        v = values[d.name]
        typ = pa.type_for_alias(d.dtype)
        if v.type != typ:
            v = v.cast(typ)
        cols[d.name] = pc.if_else(hit, v, pa.scalar(None, typ))
    cols[STATE] = state
    cols[REASON] = reason
    return pa.table(cols).sort_by("cluster_id")


__all__ = [
    "CLUSTER_STATES",
    "ClusterFeatures",
    "ClusterTableError",
    "Descriptor",
    "REASON",
    "STATE",
    "as_array",
    "check_cluster_table",
    "finish_table",
]
