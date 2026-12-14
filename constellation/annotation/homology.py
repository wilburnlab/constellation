"""``homology``: proteins searched against protein databases by mmseqs2.

One annotator and one cache identity per target (PR3a §3), each giving one
feature set ``homology.<target>`` (``hits``): ``homology.swissprot``
against an installed SwissProt (``annotation.databases``), and
``homology.proteome`` against an organism's proteome (a reference install's
``protein.faa``, given by path; review P9). A protein with a hit has up to
``max_hits`` rows, ranked from 0 by mmseqs's own order (e-value, then bit
score); one with none is ``no_hit``. A hit row's ``database`` is the
target's name (``swissprot``, ``proteome``); what the target is called —
the release, the reference handle — is a display label kept in the store's
provenance, never in the identity, so the same bytes under two labels are
one store.

``homology`` itself is the shorthand ``transcriptome annotate`` expands to
the targets, and the reader of stores made before the split (adapter 1:
one identity over every target, the label in the identity and in each hit
row).

Each target is made into an mmseqs database and index once
(``createdb`` + ``createindex``, through ``core.stages.stamped_build``,
under the databases cache) and every batch runs ``createdb`` on its
proteins, then ``search`` and ``convertalis`` per target. Coordinates are
0-based and half-open on both sequences; ``identity`` is mmseqs's
``fident`` (identical aligned pairs over the alignment's length),
coverages are fractions of each sequence, and ``description`` is the
target's FASTA header.

mmseqs takes every canonical residue (``X``, ``U``, ``B``, ...: the survey,
``data/_raw/annotation/mmseqs2/``), so nothing is refused; a protein too
short to seed a k-mer (a single residue) is ``no_hit``, not an error.

The identity holds mmseqs's version and SHA-256, the target's content (a
database's release and fetched SHA-256; a proteome's SHA-256), and every
parameter that changes a hit. Threads and the memory split do not.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa

from constellation.annotation.base import (
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    Refusals,
    statuses,
)
from constellation.annotation.databases import (
    Database,
    cached_sha256,
    databases_root,
    open_database,
)
from constellation.annotation.schemas import ANNOTATION_HIT_TABLE, HIT, NO_HIT
from constellation.core.stages import stage_key, stamped_build

__all__ = [
    "CONVERTALIS_FORMAT",
    "Homology",
    "HomologyOutputError",
    "TARGET_NAMES",
    "Target",
    "check_complete",
    "database_target",
    "parse_convertalis",
    "proteome_target",
]

#: The targets registered as annotators (``homology.<name>``).
TARGET_NAMES = ("swissprot", "proteome")

#: The columns asked of ``convertalis``, in order (``theader`` last: a
#: header may hold anything but a tab).
CONVERTALIS_FORMAT = (
    "query",
    "target",
    "fident",
    "alnlen",
    "qstart",
    "qend",
    "qlen",
    "tstart",
    "tend",
    "tlen",
    "evalue",
    "bits",
    "qcov",
    "tcov",
    "theader",
)


@dataclass(frozen=True)
class Target:
    """A protein FASTA searched as feature set ``homology.<name>``.
    ``database`` is its display label (``<db>@<release>``, a reference
    handle), kept in provenance; ``identity`` is its content."""

    name: str
    database: str
    fasta: Path
    identity: dict[str, Any]
    #: Where its mmseqs index lives (``derived/`` of a database install).
    derived_root: Path
    db: Database | None = field(default=None, compare=False)
    #: What the index's files depend on (the FASTA's bytes; never the
    #: label). None: ``identity``.
    index_identity: dict[str, Any] | None = None
    licence: str | None = None
    attribution: str | None = None


def database_target(db: Database, *, name: str | None = None) -> Target:
    return Target(
        name=name or db.name,
        database=f"{db.name}@{db.release}",
        fasta=db.data_path,
        identity=db.identity(),
        derived_root=db.derived_dir("x", "x", {}).parent,
        db=db,
        licence=db.meta.get("licence"),
        attribution=db.meta.get("attribution"),
    )


def proteome_target(
    fasta: Path | str,
    label: str,
    *,
    name: str = "proteome",
    licence: str | None = None,
    attribution: str | None = None,
) -> Target:
    """An organism's proteome (``protein.faa`` of a reference install).
    ``label`` (its handle, e.g. ``mus_musculus@refseq-GCF_000001635.27``) is
    what the store's provenance records it as; its identity is its bytes."""
    fasta = Path(fasta)
    sha = cached_sha256(fasta)
    return Target(
        name=name,
        database=label,
        fasta=fasta,
        identity={"proteome_sha256": sha},
        derived_root=databases_root() / "_proteomes" / sha[:32] / "derived",
        index_identity={"fasta_sha256": sha},
        licence=licence,
        attribution=attribution,
    )


def _memory_limit() -> str:
    """Two thirds of physical memory, for ``--split-memory-limit``."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):  # pragma: no cover
        return "8G"
    return f"{max(1, pages * 2 // 3 // (1 << 30))}G"


class HomologyOutputError(RuntimeError):
    """mmseqs finished without the whole output its result database holds:
    the batch fails, and is searched again on the next run."""


def check_complete(text: str, counts: Mapping[str, int], n: int, what: str) -> None:
    """``text`` (``convertalis`` output of queries ``q0 … q<n-1>``) holds
    exactly the lines ``counts`` (:func:`~constellation.thirdparty.mmseqs2_run.read_line_counts`
    of its result database) gives each query, and ``counts`` names every
    query; else HomologyOutputError."""
    want = {f"q{i}" for i in range(n)}
    if set(counts) != want:
        raise HomologyOutputError(
            f"{what}: mmseqs counted the results of {len(set(counts) & want)} of "
            f"{n} queries"
            + (f" and of {len(set(counts) - want)} it was not given" if set(counts) - want else "")
        )
    got: dict[str, int] = {}
    for line in text.splitlines():
        if line:
            name = line.split("\t", 1)[0]
            got[name] = got.get(name, 0) + 1
    bad = [q for q in want if got.get(q, 0) != counts[q]] + [q for q in got if q not in want]
    if bad:
        raise HomologyOutputError(
            f"{what} holds {sum(got.values())} of the {sum(counts.values())} result "
            f"lines mmseqs made ({len(bad)} queries differ): a file cut short"
        )


def parse_convertalis(
    text: str, queries: Sequence[int], *, max_hits: int
) -> list[dict[str, Any]]:
    """Rows of ``convertalis`` output (``CONVERTALIS_FORMAT``, queries named
    ``q<index>``) as hit rows keyed by query index, ranked per query in the
    order mmseqs wrote them, at most ``max_hits`` each."""
    rows: list[dict[str, Any]] = []
    rank: dict[int, int] = {}
    n = len(CONVERTALIS_FORMAT)
    for line in text.splitlines():
        if not line:
            continue
        parts = line.split("\t", n - 1)
        if len(parts) != n:
            raise ValueError(
                f"convertalis row of {len(parts)} columns, not {n}: {line[:200]!r}"
            )
        rec = dict(zip(CONVERTALIS_FORMAT, parts))
        q = int(rec["query"].removeprefix("q"))
        if q not in rank:
            rank[q] = 0
        if rank[q] >= max_hits:
            continue
        rows.append(
            {
                "query": queries[q],
                "target": rec["target"],
                "rank": rank[q],
                "identity": float(rec["fident"]),
                "aln_length": int(rec["alnlen"]),
                "q_start": int(rec["qstart"]) - 1,
                "q_end": int(rec["qend"]),
                "q_len": int(rec["qlen"]),
                "t_start": int(rec["tstart"]) - 1,
                "t_end": int(rec["tend"]),
                "t_len": int(rec["tlen"]),
                "q_cov": float(rec["qcov"]),
                "t_cov": float(rec["tcov"]),
                "evalue": float(rec["evalue"]),
                "bits": float(rec["bits"]),
                "description": rec["theader"],
            }
        )
        rank[q] += 1
    return rows


def _feature_set(name: str, feature: str) -> FeatureSet:
    return FeatureSet(f"homology.{name}", "hits", (feature,), f"mmseqs2 hits in {name}")


def _target_label(entry: dict[str, Any]) -> str:
    """An adapter-1 target's hit-row label from its entry in an identity: a
    proteome's label, or ``<database>@<release>``."""
    if "proteome" in entry:
        return str(entry["proteome"])
    return f"{entry['database']}@{entry['release']}"


def identity_v2(
    target: Mapping[str, Any],
    *,
    mmseqs: Mapping[str, Any],
    search: list[str],
    max_hits: int,
    fmt: list[str],
) -> dict[str, Any]:
    """An adapter-2 identity: ``target`` is its name and content
    (``{"name", ...}``), ``mmseqs`` the tool's version and SHA-256. What
    :meth:`Homology.identity` returns, and what a store migrated from
    adapter 1 is made under (``annotation.migrate``)."""
    return {
        "name": f"homology.{target['name']}",
        "adapter_version": 2,
        "mmseqs2": {"version": mmseqs["version"], "sha256": mmseqs["sha256"]},
        "target": dict(target),
        "search": list(search),
        "max_hits": int(max_hits),
        "format": list(fmt),
    }


def target_from_v1(entry: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """An adapter-1 target entry as adapter 2's ``(target, label)``: a
    proteome by its FASTA's SHA-256, a database by its identity; the label
    (what adapter 1 wrote in hit rows) goes to provenance."""
    label = _target_label(dict(entry))
    if "proteome" in entry:
        return {"name": entry["name"], "proteome_sha256": entry["sha256"]}, label
    return {
        "name": entry["name"],
        "database": entry["database"],
        "release": entry["release"],
        "sha256": entry["sha256"],
    }, label


class Homology:
    """Proteins searched against one target by mmseqs2, as
    ``homology.<target>``."""

    ADAPTER_VERSION = 2
    #: 1: before the split (one identity over every target; read only).
    ADAPTER_VERSIONS = (1, 2)

    @classmethod
    def provided_feature_sets(cls, name: str) -> tuple[str, ...]:
        if not name.startswith("homology.") or name.removeprefix("homology.") not in TARGET_NAMES:
            raise ValueError(f"{name!r} is not a homology target (homology.<{'|'.join(TARGET_NAMES)}>)")
        return (name,)

    @classmethod
    def declared_feature_sets(cls, identity: dict[str, Any]) -> tuple[FeatureSet, ...]:
        """Adapter 2: the one set of its target; adapter 1: one per target
        the identity names, each labelled as it was."""
        if identity.get("adapter_version") == 1:
            return tuple(
                _feature_set(t["name"], _target_label(t)) for t in identity["targets"]
            )
        t = identity["target"]["name"]
        return (_feature_set(t, t),)

    @classmethod
    def declared_licences(cls, identity: dict[str, Any]) -> dict[str, str]:
        from constellation.annotation.databases import DATABASES

        def licence(entry: dict[str, Any]) -> str:
            if "proteome" in entry or "proteome_sha256" in entry:
                return "the proteome's source (see the store's provenance)"
            spec = DATABASES.get(str(entry.get("database")))
            return spec.licence if spec is not None else "see source"

        if identity.get("adapter_version") == 1:
            return {f"homology.{t['name']}": licence(t) for t in identity["targets"]}
        t = identity["target"]
        return {f"homology.{t['name']}": licence(t)}

    def __init__(
        self,
        *,
        target: Target | None = None,
        sensitivity: float = 7.5,
        evalue: float = 1e-3,
        max_hits: int = 5,
        threads: int = 4,
        split_memory_limit: str | None = None,
        index: bool = True,
    ) -> None:
        if target is None:
            target = database_target(open_database("swissprot"))
        self.target = target
        self.name = f"homology.{target.name}"
        self.sensitivity = sensitivity
        self.evalue = evalue
        self.max_hits = max_hits
        self.threads = threads
        self.split_memory_limit = split_memory_limit or _memory_limit()
        #: Precompute each target's k-mer index (``createindex``): about 10 s
        #: once, worth it for a database searched batch after batch; the
        #: hits are the same either way (the index is built at the search's
        #: own sensitivity).
        self.precompute_index = index
        self.capabilities = Capabilities(
            feature_sets=(_feature_set(target.name, target.name),),
            batch_size=20_000,
        )
        self._mmseqs: dict[str, Any] | None = None

    def _tool(self) -> dict[str, Any]:
        if self._mmseqs is None:
            from constellation.thirdparty.mmseqs2_run import mmseqs_identity

            self._mmseqs = mmseqs_identity()
        return self._mmseqs

    def _search_args(self) -> list[str]:
        return ["-s", str(self.sensitivity), "-e", format(self.evalue, "g"), "-a"]

    def identity(self) -> dict[str, Any]:
        return identity_v2(
            {"name": self.target.name, **self.target.identity},
            mmseqs=self._tool(),
            search=self._search_args(),
            max_hits=self.max_hits,
            fmt=list(CONVERTALIS_FORMAT),
        )

    def provenance(self) -> dict[str, Any]:
        """What the store records of its target (never part of the key)."""
        return {
            "label": self.target.database,
            "source": str(self.target.fasta),
            "licence": self.target.licence,
            "attribution": self.target.attribution,
        }

    def check(self, batch: Batch) -> Refusals:
        return Refusals.none(len(batch))

    def index(self, target: Target, *, log: Path | None = None) -> Path:
        """``target``'s mmseqs database and index, built once."""
        from constellation.thirdparty.mmseqs2_run import run_mmseqs

        tool = self._tool()
        params = {
            "createdb": ["--dbtype", "1"],
            "createindex": ["-s", str(self.sensitivity)]
            if self.precompute_index
            else None,
        }
        version = str(tool["version"])
        content = (
            target.identity if target.index_identity is None else target.index_identity
        )
        key = stage_key(target=content, tool=tool["sha256"], params=params)
        # The name says what the files are; ``by-content`` keeps an index
        # stamped by the label (before 2026-12-09) apart rather than in
        # conflict with this one.
        final = target.derived_root / (
            f"mmseqs2-{version}-{stage_key(**params)[:12]}"
            + ("-by-content" if target.index_identity is not None else "")
        )

        def build(tmp: Path) -> None:
            logs = tmp / "logs"
            run_mmseqs(
                ["createdb", target.fasta, tmp / "db", *params["createdb"]],
                log_dir=logs,
                name="createdb",
            )
            if params["createindex"] is not None:
                run_mmseqs(
                    [
                        "createindex",
                        tmp / "db",
                        tmp / "tmp",
                        *params["createindex"],
                        "--threads",
                        self.threads,
                    ],
                    log_dir=logs,
                    name="createindex",
                )
                shutil.rmtree(tmp / "tmp")  # createindex's scratch, inside this build

        if target.db is not None:
            return target.db.build_derived("mmseqs2", version, params, build) / "db"
        return stamped_build(final, key, build) / "db"

    def run(self, batch: Batch, work_dir: Path) -> BatchResult:
        from constellation.thirdparty.mmseqs2_run import (
            read_line_counts,
            run_mmseqs,
            write_line_counts,
        )

        work_dir = Path(work_dir)
        logs = work_dir / "logs"
        fasta = work_dir / "query.fasta"
        with fasta.open("w") as fh:
            for i, seq in enumerate(batch.sequences):
                fh.write(f">q{i}\n{seq}\n")
        qdb = work_dir / "qdb"
        run_mmseqs(
            ["createdb", fasta, qdb, "--dbtype", "1"], log_dir=logs, name="createdb"
        )
        threads = ["--threads", str(self.threads)]
        status_parts, hit_parts = [], []
        queries = list(range(len(batch)))
        for t in (self.target,):
            tdb = self.index(t)
            aln = work_dir / f"aln_{t.name}"
            run_mmseqs(
                [
                    "search",
                    qdb,
                    tdb,
                    aln,
                    work_dir / f"tmp_{t.name}",
                    *self._search_args(),
                    *threads,
                    "--split-memory-limit",
                    self.split_memory_limit,
                ],
                log_dir=logs,
                name=f"search_{t.name}",
            )
            out = work_dir / f"{t.name}.tsv"
            run_mmseqs(
                [
                    "convertalis",
                    qdb,
                    tdb,
                    aln,
                    out,
                    "--format-output",
                    ",".join(CONVERTALIS_FORMAT),
                    *threads,
                ],
                log_dir=logs,
                name=f"convertalis_{t.name}",
            )
            text = out.read_text()
            # A query with no line in the output is no_hit only if mmseqs's
            # own count of its results says so: the output is held to those
            # counts, so a file cut short fails the batch rather than becoming
            # terminal no_hit states (review of PR3a, 2026-12-13).
            counts_tsv = write_line_counts(
                qdb,
                tdb,
                aln,
                work_dir / f"{t.name}_counts.tsv",
                log_dir=logs,
                name=f"counts_{t.name}",
                threads=self.threads,
            )
            check_complete(text, read_line_counts(counts_tsv), len(batch), out.name)
            rows = parse_convertalis(text, queries, max_hits=self.max_hits)
            hit_q = sorted({r["query"] for r in rows})
            states = [NO_HIT] * len(batch)
            for q in hit_q:
                states[q] = HIT
            fs = f"homology.{t.name}"
            status_parts.append(statuses(batch, fs, states))
            if rows:
                idx = pa.array([r["query"] for r in rows], pa.int64())
                keys = batch.proteins.take(idx)
                cols = {
                    "content_id": keys.column("content_id"),
                    "seq_digest": keys.column("seq_digest"),
                    "feature_set": [fs] * len(rows),
                    "database": [t.name] * len(rows),
                }
                for name in ANNOTATION_HIT_TABLE.names[4:]:
                    cols[name] = [r[name] for r in rows]
                hit_parts.append(
                    pa.table(cols)
                    .select(ANNOTATION_HIT_TABLE.names)
                    .cast(ANNOTATION_HIT_TABLE)
                )
        results = {"hits": pa.concat_tables(hit_parts)} if hit_parts else {}
        return BatchResult(pa.concat_tables(status_parts), results)
