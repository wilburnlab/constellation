"""The contract an annotator meets.

An *annotator* computes one or more *feature sets* of proteins (homology
against SwissProt, disorder, ...). It is shaped like
``massspec.library.prediction``'s predictors, with one difference that
matters: a protein it cannot take is not dropped, it is given the state
``refused`` with a reason (contract C7), so a reader can tell "not
computed" from "computed, nothing found".

It is asked about a :class:`Batch` of distinct proteins, keyed by
``(content_id, seq_digest)`` (``annotation.keys``) and already in
canonical form, and answers in two steps:

* ``check(batch)``: which proteins it cannot take and why, without running
  the tool (a residue its tool refuses, a length outside its range). The
  engine (``annotation.run``) records those as ``refused`` itself;
* ``run(batch, work_dir)``: the feature sets of the proteins ``check``
  took, as a :class:`BatchResult`: a state for every (protein, feature
  set) and long-form result rows (``annotation.schemas``) for each
  ``hit``. ``work_dir`` is the annotator's own scratch space, empty and
  removed afterwards; what is kept is what it returns. A failure of one
  protein is its state ``failed`` with a reason; an exception fails the
  whole batch, which the engine records as ``failed`` for every protein in
  it.

``identity()`` says exactly what computed the results (the adapter and its
``ADAPTER_VERSION``, the tool and its version and SHA-256, the database's
release and the checksum recorded when it was fetched, every parameter
that changes a result): results are cached under it, so anything that
could change an answer must be in it and nothing else may be (a thread
count is not).

:func:`check_batch_result` holds a result to the contract; the engine
calls it before anything is committed.

**Unavailable is not refused** (C7). ``refused`` is a property of a
protein under an identity, never of the machine: ``check`` must not
refuse a protein because the tool is missing. A tool that cannot run here
makes ``identity()`` raise (it cannot say what would compute the
results), and the engine turns that into :class:`AnnotatorUnavailable`
before any batch, writing nothing.

**Declared by the class.** An annotator class also offers
``declared_feature_sets(identity)`` (a classmethod): the feature sets an
instance with that identity computes, from the identity alone, and
``declared_licences(identity)``: each set's licence. So a store is read,
listed and published by its ``identity.json`` without constructing the
annotator or probing its tool (``registry.declared_feature_sets``). A
class lists the adapter versions whose stores it can read in
``ADAPTER_VERSIONS`` (default: its ``ADAPTER_VERSION``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.keys import PROTEIN_KEY_TABLE
from constellation.annotation.schemas import (
    ANNOTATION_STATUS_TABLE,
    CACHE_STATES,
    FEATURE_COLUMNS,
    HIT,
    RESULT_SCHEMAS,
    check_status,
)
from constellation.core.stages import stage_key

__all__ = [
    "ANNOTATOR_STATUS_TABLE",
    "Annotator",
    "AnnotatorContractError",
    "AnnotatorUnavailable",
    "Batch",
    "BatchResult",
    "Capabilities",
    "FeatureSet",
    "RESIDUE_NOT_ACCEPTED",
    "Refusals",
    "STANDARD_RESIDUES",
    "Shape",
    "TOO_LONG",
    "TOO_SHORT",
    "check_batch_result",
    "check_identity",
    "identity_key",
    "refuse_by_sequence",
    "statuses",
]

#: Which result table a feature set writes (``schemas.RESULT_SCHEMAS``).
Shape = Literal["scalars", "regions", "hits", "domains", "terms"]

#: The twenty standard residues.
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: Refusal reasons :func:`refuse_by_sequence` gives.
RESIDUE_NOT_ACCEPTED = "residue_not_accepted"
TOO_SHORT = "too_short"
TOO_LONG = "too_long"

#: What ``run`` returns as states: the cache's status table without the
#: columns the engine fills when it commits (``batch``, ``completed_at``).
ANNOTATOR_STATUS_TABLE = pa.schema(
    [
        ANNOTATION_STATUS_TABLE.field(n)
        for n in ("content_id", "seq_digest", "feature_set", "state", "reason")
    ]
)
_KEY = ["content_id", "seq_digest"]


class AnnotatorContractError(ValueError):
    """An annotator's answer broke the contract: a bug in the annotator,
    never a property of a protein."""


class AnnotatorUnavailable(RuntimeError):
    """An annotator's tool cannot run here: an error before any batch,
    never a state of a protein."""


@dataclass(frozen=True)
class FeatureSet:
    """One feature set an annotator computes: its name (unique across
    annotators, e.g. ``homology.swissprot``), the result table it writes,
    and the features in it (``feature`` of a scalar or region row, a hit
    or domain row's ``database``, a term row's ``namespace``:
    ``schemas.FEATURE_COLUMNS``). The features declared are every feature
    its rows may name, and what a reader makes columns of whether or not
    any row has them; ``text_features`` are the scalars held as ``text``,
    not ``value``."""

    name: str
    shape: Shape
    features: tuple[str, ...]
    description: str = ""
    text_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.shape not in RESULT_SCHEMAS:
            raise ValueError(
                f"feature set {self.name}: shape {self.shape!r} is not one of {sorted(RESULT_SCHEMAS)}"
            )
        if not self.name or not self.features:
            raise ValueError("a feature set needs a name and at least one feature")
        if len(set(self.features)) != len(self.features):
            raise ValueError(f"feature set {self.name}: a feature is named twice")
        if not set(self.text_features) <= set(self.features):
            raise ValueError(
                f"feature set {self.name}: text features not among its features"
            )
        if self.text_features and self.shape != "scalars":
            raise ValueError(
                f"feature set {self.name}: only scalars hold text features"
            )


@dataclass(frozen=True)
class Capabilities:
    """What the engine needs to know about an annotator."""

    feature_sets: tuple[FeatureSet, ...]
    #: Residues its tool takes (None: any canonical residue). A protein with
    #: any other is refused (:func:`refuse_by_sequence`).
    alphabet: frozenset[str] | None = None
    min_length: int = 1
    max_length: int | None = None
    #: Proteins per batch the engine gives it by default.
    batch_size: int = 10_000
    #: Runs in the engine's process (an in-process model, e.g. torch), not a
    #: subprocess tool.
    in_process: bool = False

    def __post_init__(self) -> None:
        names = [f.name for f in self.feature_sets]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"feature sets must be given, each once: {names}")

    @property
    def feature_set_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.feature_sets)

    def feature_set(self, name: str) -> FeatureSet:
        for f in self.feature_sets:
            if f.name == name:
                return f
        raise KeyError(name)


@dataclass(frozen=True)
class Batch:
    """Distinct proteins to annotate: rows of ``keys.PROTEIN_KEY_TABLE``."""

    batch_id: str
    proteins: pa.Table

    def __post_init__(self) -> None:
        if not self.proteins.schema.equals(PROTEIN_KEY_TABLE):
            raise ValueError("a batch's proteins are a PROTEIN_KEY_TABLE")
        if (
            self.proteins.num_rows
            and self.proteins.group_by(_KEY).aggregate([]).num_rows
            != self.proteins.num_rows
        ):
            raise ValueError(f"batch {self.batch_id}: a protein is listed twice")

    def __len__(self) -> int:
        return self.proteins.num_rows

    def take(self, rows: Iterable[int] | pa.Array) -> Batch:
        if not isinstance(rows, pa.Array):
            rows = pa.array(list(rows), pa.int64())
        return Batch(self.batch_id, self.proteins.take(rows))

    @property
    def sequences(self) -> list[str]:
        return self.proteins.column("protein").to_pylist()


@dataclass(frozen=True)
class Refusals:
    """Per protein of a batch, in its order: ``None`` if taken, else a
    reason and a detail."""

    reasons: tuple[str | None, ...]
    details: tuple[str | None, ...]

    @classmethod
    def none(cls, n: int) -> Refusals:
        return cls((None,) * n, (None,) * n)

    @classmethod
    def from_map(cls, n: int, *parts: Mapping[int, tuple[str, str]]) -> Refusals:
        """From ``{row: (reason, detail)}`` maps, the first to name a row winning."""
        reasons: list[str | None] = [None] * n
        details: list[str | None] = [None] * n
        for part in parts:
            for row, (reason, detail) in part.items():
                if not 0 <= row < n:
                    raise IndexError(f"refusal of row {row} of {n}")
                if reasons[row] is None:
                    reasons[row], details[row] = reason, detail
        return cls(tuple(reasons), tuple(details))

    def __post_init__(self) -> None:
        if len(self.reasons) != len(self.details):
            raise ValueError("one detail per reason")

    def __len__(self) -> int:
        return len(self.reasons)

    @property
    def refused(self) -> list[bool]:
        return [r is not None for r in self.reasons]

    @property
    def taken(self) -> list[int]:
        return [i for i, r in enumerate(self.reasons) if r is None]


@dataclass(frozen=True)
class BatchResult:
    """An annotator's answer for the proteins it was run on: one state per
    (protein, feature set) (``ANNOTATOR_STATUS_TABLE``) and result rows by
    shape (``schemas.RESULT_SCHEMAS``)."""

    status: pa.Table
    results: Mapping[Shape, pa.Table] = field(default_factory=dict)


@runtime_checkable
class Annotator(Protocol):
    """A tool that computes feature sets of proteins.

    Optional, beside the protocol's members:

    - ``auxiliary_sources() -> {name: path}``: where to copy each auxiliary
      file its identity declares (``store``) from, when its store is made;
    - ``provenance() -> {label, source, licence, attribution}``: what the
      store records of where its inputs came from (never part of the key);
    - on the class, ``provided_feature_sets(name)``, ``declared_feature_sets``,
      ``declared_licences`` (``registry``) and a summary (``summary``).
    """

    name: str
    capabilities: Capabilities

    def identity(self) -> dict[str, Any]:
        """What computes the results, exactly (``name``, ``adapter_version``,
        tool, version, SHA-256s, database, parameters): plain JSON data."""
        ...

    def check(self, batch: Batch) -> Refusals:
        """Which proteins it cannot take, without running the tool."""
        ...

    def run(self, batch: Batch, work_dir: Path) -> BatchResult:
        """The feature sets of ``batch`` (every protein of which ``check`` took)."""
        ...


def check_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """``identity`` as plain JSON data with a ``name`` and an
    ``adapter_version``, or :class:`AnnotatorContractError`."""
    if not isinstance(identity, Mapping):
        raise AnnotatorContractError(
            f"an annotator's identity is a mapping, not {type(identity).__name__}"
        )
    for key in ("name", "adapter_version"):
        if key not in identity:
            raise AnnotatorContractError(f"an annotator's identity needs {key!r}")
    try:
        return json.loads(json.dumps(dict(identity), sort_keys=True))
    except TypeError as exc:
        raise AnnotatorContractError(
            f"an annotator's identity must be plain JSON data: {exc}"
        ) from None


def identity_key(identity: Mapping[str, Any]) -> str:
    """The digest results are cached under (``core.stages.stage_key``)."""
    return stage_key(identity=check_identity(identity))


def refuse_by_sequence(batch: Batch, capabilities: Capabilities) -> Refusals:
    """Refusals by the capabilities' alphabet and length range: the check
    most annotators need, and the first a ``check`` should make."""
    alphabet = capabilities.alphabet
    out: dict[int, tuple[str, str]] = {}
    for i, seq in enumerate(batch.sequences):
        if alphabet is not None:
            bad = sorted(set(seq) - alphabet)
            if bad:
                out[i] = (RESIDUE_NOT_ACCEPTED, "".join(bad))
                continue
        if len(seq) < capabilities.min_length:
            out[i] = (TOO_SHORT, f"{len(seq)} < {capabilities.min_length}")
        elif capabilities.max_length is not None and len(seq) > capabilities.max_length:
            out[i] = (TOO_LONG, f"{len(seq)} > {capabilities.max_length}")
    return Refusals.from_map(len(batch), out)


def statuses(
    batch: Batch,
    feature_set: str,
    states: Iterable[str],
    reasons: Iterable[str | None] | None = None,
) -> pa.Table:
    """An ``ANNOTATOR_STATUS_TABLE`` of one feature set: ``states`` (and
    ``reasons``) per protein of ``batch``, in its order."""
    states = list(states)
    if len(states) != len(batch):
        raise ValueError(f"{len(states)} states for {len(batch)} proteins")
    reasons = [None] * len(states) if reasons is None else list(reasons)
    return pa.table(
        {
            "content_id": batch.proteins.column("content_id"),
            "seq_digest": batch.proteins.column("seq_digest"),
            "feature_set": pa.array([feature_set] * len(states), pa.string()),
            "state": pa.array(states, pa.string()),
            "reason": pa.array(reasons, pa.string()),
        },
        schema=ANNOTATOR_STATUS_TABLE,
    )


def _pairs(table: pa.Table) -> pa.Table:
    return table.select([*_KEY, "feature_set"])


def _check_features(name: str, fs: FeatureSet, table: pa.Table) -> None:
    """Rows of ``fs`` name only its declared features (in the shape's
    feature column), and a scalar is held as text exactly when it is
    declared a text feature."""
    mine = table.filter(pc.equal(table.column("feature_set"), fs.name))
    feats = mine.column(FEATURE_COLUMNS[fs.shape])
    undeclared = pc.invert(pc.is_in(feats, pa.array(list(fs.features), pa.string())))
    if feats.null_count or pc.any(undeclared).as_py():
        bad = sorted(set(feats.filter(undeclared).to_pylist()) - {None})
        raise AnnotatorContractError(
            f"{name}: {fs.name} rows of undeclared features {bad}"
        )
    if fs.shape == "scalars" and mine.num_rows:
        is_text = pc.is_in(feats, pa.array(list(fs.text_features), pa.string()))
        wrong = pc.or_(
            pc.and_(is_text, pc.is_null(mine.column("text"))),
            pc.and_(pc.invert(is_text), pc.is_valid(mine.column("text"))),
        )
        if pc.any(wrong).as_py():
            raise AnnotatorContractError(
                f"{name}: {fs.name} holds a text feature as a value or the reverse"
            )


#: Rows a shape holds once per protein and feature set: these columns
#: identify one (a domain by its rank; a term by namespace, term and source).
_UNIQUE_ROWS = {
    "domains": ("rank",),
    "terms": ("namespace", "term", "source"),
}


def _check_shape_rows(name: str, shape: str, table: pa.Table, batch: Batch) -> None:
    """What a shape promises of each row beyond its schema: a domain's
    spans are ordered and on the protein (its model span on the model), and
    no row is given twice."""
    if not table.num_rows:
        return
    unique = _UNIQUE_ROWS.get(shape)
    if unique:
        cols = [*_KEY, "feature_set", *unique]
        if table.select(cols).group_by(cols).aggregate([]).num_rows != table.num_rows:
            raise AnnotatorContractError(
                f"{name}: {shape} rows repeat a {'/'.join(unique)} of one protein"
            )
    if shape != "domains":
        return
    lengths = batch.proteins.select(_KEY).append_column(
        "_len", pc.utf8_length(batch.proteins.column("protein"))
    )
    on = table.join(lengths, _KEY, join_type="left outer")
    n = on.column("_len")

    def bad(lo: str, hi: str, top) -> pa.Array:
        a, b = on.column(lo), on.column(hi)
        wrong = pc.or_(pc.less(a, 0), pc.greater_equal(a, b))
        if top is not None:
            wrong = pc.or_(wrong, pc.greater(b, top))
        return pc.fill_null(wrong, False)

    for lo, hi, what in (
        ("ali_start", "ali_end", "alignment"),
        ("hmm_start", "hmm_end", "model span"),
    ):
        # A span is both ends or neither: null propagation would otherwise
        # let a lone end through every check below (review of PR3.0).
        half = pc.xor(pc.is_null(on.column(lo)), pc.is_null(on.column(hi)))
        if pc.any(half).as_py():
            raise AnnotatorContractError(f"{name}: a domain's {what} has one end")
    if pc.any(pc.fill_null(pc.less_equal(on.column("model_length"), 0), False)).as_py():
        raise AnnotatorContractError(f"{name}: a domain's model length is not positive")
    for lo, hi, top, what in (
        ("env_start", "env_end", n, "envelope"),
        ("ali_start", "ali_end", n, "alignment"),
        ("hmm_start", "hmm_end", on.column("model_length"), "model span"),
    ):
        if pc.any(bad(lo, hi, top)).as_py():
            raise AnnotatorContractError(
                f"{name}: a domain's {what} is empty, reversed or past its end"
            )
    inside = pc.or_(
        pc.is_null(on.column("ali_start")),
        pc.and_(
            pc.greater_equal(on.column("ali_start"), on.column("env_start")),
            pc.less_equal(on.column("ali_end"), on.column("env_end")),
        ),
    )
    if not pc.all(pc.fill_null(inside, True)).as_py():
        raise AnnotatorContractError(
            f"{name}: a domain's alignment leaves its envelope"
        )
    _check_domain_ranks(name, table)


def _check_domain_ranks(name: str, table: pa.Table) -> None:
    """A protein's domains of one feature set are ranked 0, 1, ... along
    it, by envelope start and then accession (the exporter orders an
    architecture by rank, so a rank out of order is a wrong architecture;
    review of PR3.0, 2026-12-10). Ranks are already unique."""
    group = [*_KEY, "feature_set"]
    counts = table.group_by(group).aggregate(
        [("rank", "min"), ("rank", "max"), ("rank", "count")]
    )
    if not (
        pc.all(pc.equal(counts.column("rank_min"), 0)).as_py()
        and pc.all(
            pc.equal(
                pc.add(counts.column("rank_max").cast(pa.int64()), 1),
                counts.column("rank_count"),
            )
        ).as_py()
    ):
        raise AnnotatorContractError(
            f"{name}: a protein's domain ranks are not 0, 1, ... in order"
        )
    t = table.select([*group, "rank", "env_start", "accession"]).sort_by(
        [(c, "ascending") for c in (*group, "rank")]
    )
    if t.num_rows < 2:
        return
    a, b = t.slice(0, t.num_rows - 1), t.slice(1)
    same = pc.equal(a.column(group[0]), b.column(group[0]))
    for c in group[1:]:
        same = pc.and_(same, pc.equal(a.column(c), b.column(c)))
    e0, e1 = a.column("env_start"), b.column("env_start")
    in_order = pc.or_(
        pc.less(e0, e1),
        pc.and_(
            pc.equal(e0, e1),
            pc.less_equal(a.column("accession"), b.column("accession")),
        ),
    )
    if pc.any(pc.and_(same, pc.invert(in_order))).as_py():
        raise AnnotatorContractError(
            f"{name}: a protein's domains are not ranked by envelope start, "
            "then accession"
        )


def check_batch_result(
    annotator: Annotator, batch: Batch, result: BatchResult
) -> BatchResult:
    """``result`` held to the contract for ``batch``, with every table cast
    to its schema; :class:`AnnotatorContractError` otherwise:

    * exactly one state for every (protein of the batch, declared feature
      set), and none for anything else;
    * states the cache holds (``refused`` with a reason is allowed: a tool
      may refuse at run time), reasons where C7 needs them;
    * result rows only of declared feature sets, each written to its
      shape's table, naming only declared features, and a ``hit`` exactly
      where a feature set has rows;
    * what a shape promises of its rows (a domain's spans on the protein
      and in order, no domain rank or term given twice).
    """
    name = annotator.name
    caps = annotator.capabilities
    try:
        status = result.status.select(ANNOTATOR_STATUS_TABLE.names).cast(
            ANNOTATOR_STATUS_TABLE
        )
    except (KeyError, pa.ArrowInvalid, ValueError) as exc:
        raise AnnotatorContractError(
            f"{name}: its status is not an ANNOTATOR_STATUS_TABLE: {exc}"
        ) from None

    declared = set(caps.feature_set_names)
    seen_sets = set(status.column("feature_set").to_pylist())
    if not seen_sets <= declared:
        raise AnnotatorContractError(
            f"{name}: states of undeclared feature sets {sorted(seen_sets - declared)}"
        )
    want = len(batch) * len(declared)
    if status.num_rows != want:
        raise AnnotatorContractError(
            f"{name}: {status.num_rows} states for {len(batch)} proteins × {len(declared)} feature sets"
        )
    full = status.append_column(
        "batch", pa.array([batch.batch_id] * status.num_rows, pa.string())
    )
    full = full.append_column(
        "completed_at", pa.nulls(status.num_rows, pa.timestamp("s", tz="UTC"))
    )
    try:
        check_status(full.select(ANNOTATION_STATUS_TABLE.names))
    except ValueError as exc:
        raise AnnotatorContractError(f"{name}: {exc}") from None
    states = set(status.column("state").to_pylist())
    if not states <= set(CACHE_STATES):
        raise AnnotatorContractError(
            f"{name}: states {sorted(states - set(CACHE_STATES))}"
        )
    # Every state names a protein of the batch (with one state per pair and
    # the right count, that is every pair exactly once).
    known = batch.proteins.select(_KEY).append_column(
        "_in", pa.array([True] * len(batch), pa.bool_())
    )
    joined = status.select(_KEY).join(known, _KEY, join_type="left outer")
    if joined.column("_in").null_count:
        raise AnnotatorContractError(
            f"{name}: a state of a protein not in batch {batch.batch_id}"
        )

    hits = _pairs(status.filter(pc.equal(status.column("state"), HIT)))
    hits = hits.append_column("_hit", pa.array([True] * hits.num_rows, pa.bool_()))
    cast: dict[Shape, pa.Table] = {}
    with_rows: list[pa.Table] = []
    for shape, table in result.results.items():
        if shape not in RESULT_SCHEMAS:
            raise AnnotatorContractError(
                f"{name}: results of an unknown shape {shape!r}"
            )
        schema = RESULT_SCHEMAS[shape]
        try:
            table = table.select(schema.names).cast(schema)
        except (KeyError, pa.ArrowInvalid, ValueError) as exc:
            raise AnnotatorContractError(
                f"{name}: its {shape} results are not that table: {exc}"
            ) from None
        sets = set(table.column("feature_set").to_pylist())
        for s in sets:
            if s not in declared:
                raise AnnotatorContractError(
                    f"{name}: {shape} rows of undeclared feature set {s!r}"
                )
            fs = caps.feature_set(s)
            if fs.shape != shape:
                raise AnnotatorContractError(
                    f"{name}: feature set {s} is {fs.shape}, not {shape}"
                )
            _check_features(name, fs, table)
        _check_shape_rows(name, shape, table, batch)
        if table.num_rows:
            on = table.select([*_KEY, "feature_set"]).join(
                hits, [*_KEY, "feature_set"], join_type="left outer"
            )
            if on.column("_hit").null_count:
                raise AnnotatorContractError(
                    f"{name}: {shape} rows of a (protein, feature set) whose state is not hit"
                )
            with_rows.append(
                _pairs(table).group_by([*_KEY, "feature_set"]).aggregate([])
            )
        cast[shape] = table
    n_with_rows = (
        pa.concat_tables(with_rows)
        .group_by([*_KEY, "feature_set"])
        .aggregate([])
        .num_rows
        if with_rows
        else 0
    )
    if n_with_rows != hits.num_rows:
        raise AnnotatorContractError(
            f"{name}: {hits.num_rows - n_with_rows} hit states with no result rows"
        )
    return BatchResult(status=status, results=cast)
