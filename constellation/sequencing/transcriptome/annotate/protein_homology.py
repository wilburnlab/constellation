"""The ``protein_homology`` layer's search (docs/plans/protein-annotation.md §6).

An approximate threshold graph over an atlas's distinct in-scope proteins.
The proteins are searched against themselves with mmseqs2:

1. ``prefilter`` at ``--max-seqs``;
2. ``result2stats … linecount`` on the prefilter result, which says which
   proteins it saturated;
3. ``align`` with the thresholds (``-e``, ``-c`` with ``--cov-mode 0``) and
   ``--max-accept`` of ``max_hits`` plus one for the self-hit.

What a search found is a cache entry, keyed by the proteins (never by
cluster), mmseqs's identity and the parameters, under
``<annotation cache>/_layers/protein_homology/<key>/``:

- ``proteins.parquet``: the proteins in key order, with their prefilter and
  qualifying counts and the ``saturated`` / ``capped`` flags;
- ``hits.parquet``: every qualifying non-self hit, by index into it;
- ``layer.json``: what the entry is (the proteins' digest, the parameters,
  mmseqs).

An entry copied into another cache serves the layer without mmseqs
(``find_entry``), which is how publication works from a store alone (§2.2).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

__all__ = [
    "CACHE_SUBDIR",
    "Entry",
    "HITS_SCHEMA",
    "LayerSearchError",
    "LayerUnavailable",
    "MEASURED_RECALL",
    "PROTEINS_SCHEMA",
    "SEARCH_VERSION",
    "SearchParams",
    "cache_dir",
    "distinct_keys",
    "find_entry",
    "mmseqs_for_layer",
    "recall_benchmark_for",
    "proteins_digest",
    "search",
]

#: Bumped when what an entry holds, or how it is computed, changes.
SEARCH_VERSION = 1

#: Under the annotation cache root (``_`` keeps it apart from the stores,
#: whose names are hex keys).
CACHE_SUBDIR = Path("_layers") / "protein_homology"


class LayerUnavailable(RuntimeError):
    """The layer cannot be built here: no cache entry and no mmseqs, or an
    ambiguous cache."""


@dataclass(frozen=True)
class SearchParams:
    """The search's thresholds (§10 question 1's proposal)."""

    evalue: float = 1e-5
    coverage: float = 0.8
    max_seqs: int = 4000
    max_hits: int = 1000
    sensitivity: float = 7.5

    def __post_init__(self) -> None:
        if not (self.evalue > 0):
            raise ValueError("evalue must be positive")
        if not (0.0 <= self.coverage <= 1.0):
            raise ValueError("coverage must be within [0, 1]")
        if self.max_seqs < 1 or self.max_hits < 1:
            raise ValueError("max_seqs and max_hits must be at least 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


#: A reference benchmark, not a measurement of any published graph: P0's
#: (2026-12-11), 20,000 distinct in-scope proteins of em_261116, a seeded
#: 2,000 of them as queries; the default search's qualifying non-self pairs
#: against ``--exhaustive-search`` at the same thresholds. The missing pairs
#: are the k-mer prefilter's, not the limit's (no protein saturated at
#: 4,000). The parameters are written out, never read from SearchParams'
#: defaults, so a change of default cannot relabel it (review of PR3a,
#: 2026-12-12); a graph is offered it only when made by the same mmseqs at
#: these parameters (:func:`recall_benchmark_for`).
MEASURED_RECALL: dict[str, Any] = {
    "kind": "reference benchmark (P0), not a measurement of this graph",
    "params": {
        "evalue": 1e-5,
        "coverage": 0.8,
        "max_seqs": 4000,
        "max_hits": 1000,
        "sensitivity": 7.5,
    },
    "mmseqs_version": "20.ae60e",
    "population": "em_261116, distinct in-scope proteins of clusters with >= 2 reads",
    "date": "2026-12-11",
    "proteins": 20_000,
    "queries": 2_000,
    "pairs_exhaustive": 1_070,
    "pairs_found": 1_019,
    "recall": 0.9523,
    "recall_unsaturated": 0.9523,
    "pairs_found_not_exhaustive": 22,
    "saturated_at_max_seqs": {"1000": 720, "4000": 0},
}

def recall_benchmark_for(
    params: Mapping[str, Any], mmseqs: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """:data:`MEASURED_RECALL` when a graph was made at its parameters by
    its mmseqs, else None. It describes the benchmark's proteins, not the
    graph's; the report says so."""
    if dict(params) != MEASURED_RECALL["params"]:
        return None
    if not mmseqs or mmseqs.get("version") != MEASURED_RECALL["mmseqs_version"]:
        return None
    return dict(MEASURED_RECALL)


PROTEINS_SCHEMA = pa.schema(
    [
        pa.field("content_id", pa.int64(), nullable=False),
        pa.field("seq_digest", pa.binary(16), nullable=False),
        pa.field("n_prefilter", pa.int32(), nullable=False),
        pa.field("n_qualifying", pa.int32(), nullable=False),
        pa.field("saturated", pa.bool_(), nullable=False),
        pa.field("capped", pa.bool_(), nullable=False),
    ]
)

HITS_SCHEMA = pa.schema(
    [
        pa.field("query", pa.int32(), nullable=False),
        pa.field("target", pa.int32(), nullable=False),
        pa.field("identity", pa.float64(), nullable=False),
        pa.field("q_cov", pa.float64(), nullable=False),
        pa.field("t_cov", pa.float64(), nullable=False),
        pa.field("evalue", pa.float64(), nullable=False),
        pa.field("bits", pa.float64(), nullable=False),
    ]
)

_FORMAT = ("query", "target", "fident", "qcov", "tcov", "evalue", "bits")


@dataclass(frozen=True)
class Entry:
    """A finished cache entry."""

    path: Path
    record: dict[str, Any]

    @property
    def key(self) -> str:
        return str(self.record["key"])

    def proteins(self) -> pa.Table:
        return pq.read_table(self.path / "proteins.parquet")

    def hits(self) -> pa.Table:
        return pq.read_table(self.path / "hits.parquet")

    def damage(self) -> list[str]:
        """What keeps this entry from being read: its tables missing, not
        readable, not of their schemas, or not of the counts its record
        gives. Footers only; nothing is loaded (review of PR3a, 2026-12-12:
        a stamped entry missing a table passed the preflight)."""
        faults = []
        if not (self.path / "layer.json").is_file():
            faults.append("layer.json is missing")
        for name, schema, rows in (
            ("proteins.parquet", PROTEINS_SCHEMA, self.record.get("n_proteins")),
            ("hits.parquet", HITS_SCHEMA, self.record.get("hits")),
        ):
            path = self.path / name
            if not path.is_file():
                faults.append(f"{name} is missing")
                continue
            try:
                meta = pq.read_metadata(path)
                got = meta.schema.to_arrow_schema()
            except Exception as exc:  # noqa: BLE001 - any unreadable file is damage
                faults.append(f"{name} is not readable ({type(exc).__name__}: {exc})")
                continue
            if [(f.name, f.type) for f in got] != [(f.name, f.type) for f in schema]:
                faults.append(f"{name} is not of its schema")
            elif rows is not None and meta.num_rows != rows:
                faults.append(f"{name} has {meta.num_rows} rows, its record {rows}")
        return faults

    def check(self) -> Entry:
        """This entry, or LayerUnavailable naming its damage."""
        faults = self.damage()
        if faults:
            raise LayerUnavailable(
                f"protein_homology: the cache entry {self.path} is damaged ("
                + "; ".join(faults)
                + "); remove it to search again"
            )
        return self


def distinct_keys(keys: pa.Table) -> pa.Table:
    """``content_id, seq_digest`` (plus ``protein`` if given), distinct and
    in key order: the order an entry's proteins are numbered in."""
    cols = ["content_id", "seq_digest"] + (
        ["protein"] if "protein" in keys.column_names else []
    )
    t = keys.select(cols)
    if t.num_rows:
        t = t.group_by(["content_id", "seq_digest"], use_threads=False).aggregate(
            [("protein", "first")] if "protein" in cols else []
        )
        if "protein_first" in t.column_names:
            t = t.rename_columns(
                [("protein" if c == "protein_first" else c) for c in t.column_names]
            )
        t = t.sort_by([("content_id", "ascending"), ("seq_digest", "ascending")])
    return t.select(cols).combine_chunks()


def proteins_digest(keys: pa.Table) -> str:
    """BLAKE2b of the distinct keys in key order (each ``content_id`` as 8
    little-endian bytes, then its 16-byte digest)."""
    t = distinct_keys(keys)
    h = hashlib.blake2b(digest_size=16)
    cid = t.column("content_id").to_numpy().astype("<i8").tobytes()
    for i, d in enumerate(t.column("seq_digest").to_pylist()):
        h.update(cid[8 * i : 8 * i + 8])
        h.update(d)
    h.update(str(t.num_rows).encode())
    return h.hexdigest()


def cache_dir(root: Path | str) -> Path:
    return Path(root) / CACHE_SUBDIR


def _tool_key(mmseqs: Mapping[str, Any]) -> dict[str, Any]:
    return {"version": mmseqs.get("version"), "sha256": mmseqs.get("sha256")}


def _entry_key(digest: str, params: SearchParams, mmseqs: Mapping[str, Any]) -> str:
    from constellation.core.stages import stage_key

    return stage_key(
        version=SEARCH_VERSION,
        proteins=digest,
        mmseqs=_tool_key(mmseqs),
        params=params.to_dict(),
    )


def mmseqs_for_layer() -> dict[str, Any] | None:
    """mmseqs's identity, or None where it cannot run."""
    from constellation.thirdparty.registry import ToolNotFoundError

    try:
        from constellation.thirdparty.mmseqs2_run import mmseqs_identity

        return mmseqs_identity()
    except ToolNotFoundError:
        return None


def _entries(root: Path | str) -> list[Entry]:
    from constellation.core.stages import is_done

    d = cache_dir(root)
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.iterdir()):
        if p.name.startswith(".") or not p.is_dir():
            continue
        rec_path = p / "layer.json"
        if not rec_path.is_file():
            continue
        try:
            rec = json.loads(rec_path.read_text())
        except (OSError, ValueError):
            continue
        if is_done(p, rec.get("key")):
            out.append(Entry(p, rec))
    return out


def find_entry(
    root: Path | str,
    digest: str,
    params: SearchParams,
    mmseqs: Mapping[str, Any] | None,
) -> Entry | None:
    """The finished entry for ``digest`` and ``params``.

    With mmseqs, only the entry it would make (its key); without it, the one
    entry of those proteins and parameters, whichever mmseqs made it. Several
    such entries without mmseqs to choose between them are refused, never
    picked from.
    """
    same = [
        e
        for e in _entries(root)
        if e.record.get("proteins_digest") == digest
        and e.record.get("params") == params.to_dict()
        and e.record.get("version") == SEARCH_VERSION
    ]
    if mmseqs is not None:
        want = _entry_key(digest, params, mmseqs)
        found = next((e for e in same if e.key == want), None)
        return found.check() if found is not None else None
    if len(same) > 1:
        raise LayerUnavailable(
            f"protein_homology: {len(same)} cache entries hold these proteins "
            f"at these parameters (made by mmseqs "
            f"{sorted(str(e.record.get('mmseqs', {}).get('version')) for e in same)}), "
            "and no mmseqs here to choose between them: "
            + ", ".join(str(e.path) for e in same)
        )
    return same[0].check() if same else None


class LayerSearchError(RuntimeError):
    """mmseqs finished without the outputs a whole search leaves: the build
    fails and nothing is stamped (review of PR3a, 2026-12-12)."""


def _read_tsv(path: Path, names: list[str], types: dict[str, pa.DataType]) -> pa.Table:
    if not path.is_file():
        raise LayerSearchError(f"protein_homology: mmseqs wrote no {path.name}")
    if path.stat().st_size == 0:
        return pa.table({n: pa.array([], types.get(n, pa.string())) for n in names})
    return pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=names),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
        convert_options=pacsv.ConvertOptions(column_types=types),
    )


def _index_of(names: pa.ChunkedArray, n: int, what: str) -> np.ndarray:
    """``p<i>`` names as ``i``, each below ``n``."""
    if len(names) == 0:
        return np.zeros(0, np.int64)
    if not pc.all(pc.match_substring_regex(names, r"^p[0-9]+$")).as_py():
        raise LayerSearchError(f"protein_homology: {what} names a protein it was not given")
    idx = pc.cast(pc.utf8_slice_codeunits(names, 1), pa.int64()).to_numpy()
    if idx.size and idx.max() >= n:
        raise LayerSearchError(f"protein_homology: {what} names a protein it was not given")
    return idx


def _parse(
    work: Path, n: int, params: SearchParams
) -> tuple[pa.Table, np.ndarray, np.ndarray]:
    """The qualifying non-self hits, and per protein its prefilter and
    qualifying counts."""
    stats = _read_tsv(
        work / "pref_stats.tsv",
        ["query", "count"],
        {"query": pa.string(), "count": pa.int64()},
    )
    # A whole search has one count per protein, each at least its self-hit.
    sq = _index_of(stats.column("query"), n, "pref_stats.tsv")
    if stats.num_rows != n or np.unique(sq).size != n:
        raise LayerSearchError(
            f"protein_homology: pref_stats.tsv has {stats.num_rows} rows "
            f"({np.unique(sq).size} proteins), not one for each of {n}"
        )
    n_pref = np.zeros(n, np.int64)
    n_pref[sq] = stats.column("count").to_numpy()
    if n and n_pref.min() < 1:
        raise LayerSearchError("protein_homology: a protein without its own prefilter hit")

    types = {
        "query": pa.string(),
        "target": pa.string(),
        "fident": pa.float64(),
        "qcov": pa.float64(),
        "tcov": pa.float64(),
        "evalue": pa.float64(),
        "bits": pa.float64(),
    }
    t = _read_tsv(work / "aln.tsv", list(_FORMAT), types)
    q = _index_of(t.column("query"), n, "aln.tsv")
    s = _index_of(t.column("target"), n, "aln.tsv")
    # mmseqs keeps every protein's self-hit, whatever its e-value (measured
    # down to an all-X protein at e 360): one missing is a file cut short.
    selfs = np.unique(q[q == s])
    if selfs.size != n:
        raise LayerSearchError(
            f"protein_homology: aln.tsv holds the self-hit of {selfs.size} of {n} proteins"
        )
    ev = t.column("evalue").to_numpy()
    qc = t.column("qcov").to_numpy()
    tc = t.column("tcov").to_numpy()
    bits = t.column("bits").to_numpy()
    keep = (
        (q != s)
        & (ev <= params.evalue)
        & (qc >= params.coverage)
        & (tc >= params.coverage)
    )
    idx = np.flatnonzero(keep)
    # Per query: best first (e-value, then bits, then the target's index),
    # at most max_hits.
    order = idx[np.lexsort((s[idx], -bits[idx], ev[idx], q[idx]))]
    qo = q[order]
    first = np.ones(order.size, bool)
    first[1:] = qo[1:] != qo[:-1]
    start = np.maximum.accumulate(np.where(first, np.arange(order.size), 0))
    rank = np.arange(order.size) - start
    n_qual = np.bincount(qo, minlength=n).astype(np.int64)
    if np.any(n_qual > n_pref - 1):
        raise LayerSearchError(
            "protein_homology: more qualifying hits than prefilter candidates for a protein"
        )
    take = order[rank < params.max_hits]
    take = take[np.lexsort((s[take], q[take]))]
    hits = pa.table(
        {
            "query": pa.array(q[take], pa.int32()),
            "target": pa.array(s[take], pa.int32()),
            "identity": t.column("fident").take(pa.array(take)),
            "q_cov": t.column("qcov").take(pa.array(take)),
            "t_cov": t.column("tcov").take(pa.array(take)),
            "evalue": t.column("evalue").take(pa.array(take)),
            "bits": t.column("bits").take(pa.array(take)),
        }
    ).cast(HITS_SCHEMA)
    return hits, n_pref, n_qual


def _run_search(work: Path, fasta: Path, params: SearchParams, threads: int) -> None:
    from constellation.thirdparty.mmseqs2_run import run_mmseqs

    logs = work / "logs"
    th = ["--threads", str(threads)]
    db = work / "db"
    run_mmseqs(["createdb", fasta, db, "--dbtype", "1"], log_dir=logs, name="createdb")
    pref = work / "pref"
    run_mmseqs(
        [
            "prefilter",
            db,
            db,
            pref,
            "-s",
            str(params.sensitivity),
            "--max-seqs",
            str(params.max_seqs),
            *th,
        ],
        log_dir=logs,
        name="prefilter",
    )
    stats = work / "pref_stats"
    run_mmseqs(
        ["result2stats", db, db, pref, stats, "--stat", "linecount", *th],
        log_dir=logs,
        name="result2stats",
    )
    run_mmseqs(
        ["createtsv", db, stats, work / "pref_stats.tsv", *th],
        log_dir=logs,
        name="createtsv",
    )
    aln = work / "aln"
    run_mmseqs(
        [
            "align",
            db,
            db,
            pref,
            aln,
            "-e",
            format(params.evalue, "g"),
            "-c",
            str(params.coverage),
            "--cov-mode",
            "0",
            "-a",
            "--max-accept",
            str(params.max_hits + 1),
            *th,
        ],
        log_dir=logs,
        name="align",
    )
    run_mmseqs(
        [
            "convertalis",
            db,
            db,
            aln,
            work / "aln.tsv",
            "--format-output",
            ",".join(_FORMAT),
            *th,
        ],
        log_dir=logs,
        name="convertalis",
    )


def search(
    proteins: pa.Table,
    params: SearchParams,
    *,
    root: Path | str,
    threads: int = 4,
    progress: Callable[[str], None] | None = None,
) -> tuple[Entry, bool]:
    """The cache entry for ``proteins`` (``content_id, seq_digest,
    protein``), built by mmseqs if it is not there; returns it and whether it
    was reused."""
    from constellation.core.stages import is_done, stamped_build

    say = progress or (lambda _m: None)
    t = distinct_keys(proteins)
    digest = proteins_digest(t)
    mmseqs = mmseqs_for_layer()
    if mmseqs is None:
        found = find_entry(root, digest, params, None)
        if found is not None:
            return found, True
        raise LayerUnavailable(
            "protein_homology: no cache entry for these proteins and no mmseqs "
            "to search them"
        )
    key = _entry_key(digest, params, mmseqs)
    final = cache_dir(root) / key[:32]
    reused = is_done(final, key)
    if reused:
        # A stamped entry is reused as it is: one damaged is refused, never
        # rebuilt over (its directory is not this run's to remove).
        rec_path = final / "layer.json"
        rec = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
        Entry(final, rec).check()
    record = {
        "version": SEARCH_VERSION,
        "key": key,
        "proteins_digest": digest,
        "n_proteins": t.num_rows,
        "params": params.to_dict(),
        "mmseqs": _tool_key(mmseqs),
    }

    def build(tmp: Path) -> None:
        work = tmp / "work"
        work.mkdir()
        fasta = work / "proteins.fasta"
        with fasta.open("w") as fh:
            for i, seq in enumerate(t.column("protein").to_pylist()):
                fh.write(f">p{i}\n{seq}\n")
        say(f"protein_homology: searching {t.num_rows:,} proteins against themselves")
        _run_search(work, fasta, params, threads)
        hits, n_pref, n_qual = _parse(work, t.num_rows, params)
        prot = pa.table(
            {
                "content_id": t.column("content_id"),
                "seq_digest": t.column("seq_digest"),
                "n_prefilter": pa.array(n_pref, pa.int32()),
                "n_qualifying": pa.array(n_qual, pa.int32()),
                "saturated": pa.array(n_pref >= params.max_seqs),
                "capped": pa.array(n_qual >= params.max_hits),
            }
        ).cast(PROTEINS_SCHEMA)
        pq.write_table(prot, tmp / "proteins.parquet", compression="zstd")
        pq.write_table(hits, tmp / "hits.parquet", compression="zstd")
        logs = tmp / "logs"
        shutil.copytree(work / "logs", logs)
        # mmseqs's databases: this build's own scratch, inside its directory.
        shutil.rmtree(work)
        (tmp / "layer.json").write_text(
            json.dumps(
                {
                    **record,
                    "hits": hits.num_rows,
                    "saturated": int(prot.column("saturated").to_numpy().sum()),
                    "capped": int(prot.column("capped").to_numpy().sum()),
                },
                indent=1,
                sort_keys=True,
            )
            + "\n"
        )

    path = stamped_build(final, key, build)
    return Entry(path, json.loads((path / "layer.json").read_text())), reused
