"""Annotate proteins: ``annotate(proteins, annotators) -> AnnotationReport``.

For each annotator, in its own cache (``store.Store`` under its identity):

1. the proteins (deduplicated by key) whose every feature set is already in
   a terminal state are skipped: a rerun computes only what is missing or
   ``failed``;
2. the rest go in batches of ``batch_size`` (the annotator's own by
   default). ``check`` refuses what the tool cannot take, recorded as
   ``refused`` with the reason; ``run`` computes the rest in a scratch
   directory of the cache's (removed afterwards), and its answer is held
   to the contract (``base.check_batch_result``);
3. the batch is committed in one step (``Store.commit``).

An exception from ``run`` fails that batch: every protein it was given is
recorded ``failed`` with the exception as its reason, and the next batch
goes on, so a rerun retries exactly those proteins. A broken contract
(``AnnotatorContractError``) is a bug in the annotator and stops the run;
what was committed before it stays.

Every annotator's identity is taken before any work. One that cannot say
what would compute its results (its tool or package is missing) raises
``AnnotatorUnavailable`` then, and nothing is written for any annotator:
a missing tool is never recorded as a state (C7, "unavailable is not
refused").
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.base import (
    Annotator,
    AnnotatorContractError,
    AnnotatorUnavailable,
    Batch,
    BatchResult,
    Refusals,
    check_batch_result,
    statuses,
)
from constellation.annotation.keys import PROTEIN_KEY_TABLE, protein_keys
from constellation.annotation.schemas import (
    CACHE_STATES,
    FAILED,
    REFUSED,
    RESULT_SCHEMAS,
    TERMINAL_STATES,
)
from constellation.annotation.store import Store, default_cache_root, new_batch_id

__all__ = [
    "AnnotationReport",
    "AnnotatorReport",
    "annotate",
    "distinct_proteins",
    "identity_of",
    "state_counts",
]

_KEY = ["content_id", "seq_digest"]
#: The longest reason an exception leaves.
REASON_LIMIT = 500


@dataclass
class AnnotatorReport:
    """One annotator's part of a run, over the proteins asked about."""

    name: str
    identity_key: str
    cache_dir: Path
    proteins: int
    #: Proteins already complete in the cache before this run.
    already_done: int = 0
    #: Proteins this run gave to the annotator (refused or run).
    attempted: int = 0
    batches: int = 0
    failed_batches: list[tuple[str, str]] = field(default_factory=list)
    #: Per feature set, the count of each state over the proteins asked
    #: about, after the run (a protein absent from the cache counts as
    #: ``missing``).
    states: dict[str, dict[str, int]] = field(default_factory=dict)
    seconds: float = 0.0


@dataclass
class AnnotationReport:
    proteins: int
    annotators: list[AnnotatorReport]

    def __getitem__(self, name: str) -> AnnotatorReport:
        for a in self.annotators:
            if a.name == name:
                return a
        raise KeyError(name)


def distinct_proteins(proteins: Iterable[str] | pa.Table) -> pa.Table:
    """A ``PROTEIN_KEY_TABLE`` of distinct proteins, in first-seen order:
    sequences are keyed (``keys.protein_keys``, which canonicalises them),
    a table is taken as keyed already."""
    table = proteins if isinstance(proteins, pa.Table) else protein_keys(list(proteins))
    if not table.schema.equals(PROTEIN_KEY_TABLE):
        raise ValueError("proteins are sequences or a PROTEIN_KEY_TABLE")
    if not table.num_rows:
        return table
    t = table.append_column("_row", pa.array(range(table.num_rows), pa.int64()))
    first = (
        t.group_by(_KEY, use_threads=False)
        .aggregate([("_row", "first")])
        .column("_row_first")
    )
    return table.take(pc.take(first, pc.sort_indices(first)))


def _anti_join(table: pa.Table, keys: pa.Table) -> pa.Table:
    if not keys.num_rows or not table.num_rows:
        return table
    marked = keys.select(_KEY).append_column(
        "_drop", pa.array([True] * keys.num_rows, pa.bool_())
    )
    out = table.join(marked, _KEY, join_type="left outer", use_threads=False)
    kept = out.filter(pc.is_null(out.column("_drop"))).select(table.column_names)
    return kept.cast(table.schema)  # a join makes every column nullable


def _complete(store: Store, feature_sets: Sequence[str]) -> pa.Table:
    """Keys of proteins whose every feature set is terminal."""
    status = store.status()
    keep = pc.and_(
        pc.is_in(status.column("state"), pa.array(sorted(TERMINAL_STATES))),
        pc.is_in(status.column("feature_set"), pa.array(list(feature_sets))),
    )
    done = status.filter(keep).group_by(_KEY).aggregate([("feature_set", "count")])
    return done.filter(
        pc.equal(done.column("feature_set_count"), len(feature_sets))
    ).select(_KEY)


def _reason(code: str | None, detail: str | None) -> str:
    return f"{code}: {detail}" if detail else str(code)


def _state_rows(
    batch: Batch, feature_sets: Sequence[str], state: str, reasons: list[str]
) -> pa.Table:
    return pa.concat_tables(
        [statuses(batch, fs, [state] * len(batch), reasons) for fs in feature_sets]
    )


def _combine(parts: list[BatchResult]) -> BatchResult:
    status = pa.concat_tables([p.status for p in parts])
    results: dict[str, pa.Table] = {}
    for shape in RESULT_SCHEMAS:
        tables = [p.results[shape] for p in parts if shape in p.results]
        if tables:
            results[shape] = pa.concat_tables(tables)
    return BatchResult(status, results)


def state_counts(
    store: Store, proteins: pa.Table, feature_sets: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Per feature set, the count of each state over ``proteins`` (a
    ``PROTEIN_KEY_TABLE``); a protein the store lacks is ``missing``."""
    status = store.status()
    asked = proteins.select(_KEY).append_column(
        "_asked", pa.array([True] * proteins.num_rows, pa.bool_())
    )
    mine = (
        status.join(asked, _KEY, join_type="inner", use_threads=False)
        if status.num_rows
        else status
    )
    out: dict[str, dict[str, int]] = {}
    for fs in feature_sets:
        rows = (
            mine.filter(pc.equal(mine.column("feature_set"), fs))
            if mine.num_rows
            else mine
        )
        counts = {s: 0 for s in CACHE_STATES}
        for s in rows.column("state").to_pylist() if rows.num_rows else []:
            counts[s] += 1
        counts["missing"] = proteins.num_rows - sum(counts.values())
        out[fs] = counts
    return out


def identity_of(annotator: Annotator) -> dict:
    """``annotator.identity()``, or :class:`AnnotatorUnavailable` when it
    cannot be taken (its tool or package is not here)."""
    try:
        return annotator.identity()
    except AnnotatorContractError:
        raise
    except Exception as exc:  # what a missing tool raises varies by tool
        raise AnnotatorUnavailable(
            f"{annotator.name} cannot run here ({type(exc).__name__}: {exc}); "
            "nothing was annotated"
        ) from exc


def _annotate_one(
    annotator: Annotator,
    identity: dict,
    proteins: pa.Table,
    *,
    cache_root: Path,
    batch_size: int | None,
    progress: Callable[[str], None] | None,
) -> AnnotatorReport:
    say = progress or (lambda _msg: None)
    started = time.monotonic()
    caps = annotator.capabilities
    sets = caps.feature_set_names
    sources = getattr(annotator, "auxiliary_sources", None)
    store = Store(cache_root, identity, auxiliary=sources() if sources else None)
    provenance = getattr(annotator, "provenance", None)
    if provenance is not None:
        store.record_provenance(provenance())
    report = AnnotatorReport(annotator.name, store.key, store.dir, proteins.num_rows)

    todo = _anti_join(proteins, _complete(store, sets))
    report.already_done = proteins.num_rows - todo.num_rows
    report.attempted = todo.num_rows
    size = batch_size or caps.batch_size
    say(
        f"{annotator.name}: {todo.num_rows} of {proteins.num_rows} proteins to annotate, batches of {size}"
    )
    store.work_root.mkdir(parents=True, exist_ok=True)

    for offset in range(0, todo.num_rows, size):
        batch = Batch(new_batch_id(), todo.slice(offset, size))
        refusals = annotator.check(batch)
        if not isinstance(refusals, Refusals) or len(refusals) != len(batch):
            raise TypeError(
                f"{annotator.name}: check gave no Refusals of {len(batch)} proteins"
            )
        parts: list[BatchResult] = []
        refused_rows = [i for i, r in enumerate(refusals.reasons) if r is not None]
        if refused_rows:
            refused = batch.take(refused_rows)
            reasons = [
                _reason(refusals.reasons[i], refusals.details[i]) for i in refused_rows
            ]
            parts.append(BatchResult(_state_rows(refused, sets, REFUSED, reasons)))
        taken = batch.take(refusals.taken)
        if len(taken):
            with tempfile.TemporaryDirectory(
                prefix=f"{batch.batch_id}.", dir=store.work_root
            ) as work:
                try:
                    answer = annotator.run(taken, Path(work))
                except Exception as exc:  # the batch fails; the run goes on
                    reason = f"{type(exc).__name__}: {exc}"[:REASON_LIMIT]
                    report.failed_batches.append((batch.batch_id, reason))
                    say(f"{annotator.name}: batch {batch.batch_id} failed: {reason}")
                    parts.append(
                        BatchResult(
                            _state_rows(taken, sets, FAILED, [reason] * len(taken))
                        )
                    )
                else:
                    parts.append(check_batch_result(annotator, taken, answer))
        store.commit(batch.batch_id, _combine(parts))
        report.batches += 1
        say(f"{annotator.name}: {min(offset + size, todo.num_rows)} / {todo.num_rows}")

    report.states = state_counts(store, proteins, sets)
    report.seconds = time.monotonic() - started
    return report


def annotate(
    proteins: Iterable[str] | pa.Table,
    annotators: Sequence[Annotator],
    *,
    cache_root: Path | str | None = None,
    batch_size: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> AnnotationReport:
    """Annotate ``proteins`` (sequences, or a ``PROTEIN_KEY_TABLE``) with each
    of ``annotators`` into the shared cache (``default_cache_root()``)."""
    root = Path(cache_root) if cache_root is not None else default_cache_root()
    table = distinct_proteins(proteins)
    names = [a.name for a in annotators]
    if len(set(names)) != len(names):
        raise ValueError(f"an annotator is given twice: {names}")
    identities = [identity_of(a) for a in annotators]  # before anything is written
    reports = [
        _annotate_one(
            a, ident, table, cache_root=root, batch_size=batch_size, progress=progress
        )
        for a, ident in zip(annotators, identities)
    ]
    return AnnotationReport(table.num_rows, reports)
