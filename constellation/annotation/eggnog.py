"""``eggnog``: eggNOG-mapper 2.1.15 against eggNOG 5.0.2 (PR3a,
docs/plans/protein-annotation.md §5; fields in
docs/plans/annotation-field-mapping.md, "eggNOG-mapper 2.1.15").

**The tool** is the conda environment ``scripts/install-eggnog-mapper.sh``
makes, run by :mod:`constellation.thirdparty.eggnog_mapper` under
:mod:`constellation.thirdparty.process` (a stop request reaches emapper and
its DIAMOND), with ``GIT_DIR=/dev/null``. Never ``--dbmem``: loading
``eggnog.db`` into memory needs more than this machine has.

**The data** is ``eggnog`` in ``annotation.databases``
(``eggnog.db``, ``eggnog_proteins.dmnd``, ``eggnog.taxa.db`` and its
``.traverse.pkl``), passed as ``--data_dir``.

**The run's settings** are written out in full rather than left to
emapper's defaults (which are these, in 2.1.15), and are in the identity:
DIAMOND at ``--sensmode sensitive --dmnd_iterate yes``, ``--evalue
0.001``, ``--dmnd_algo 0`` (``auto`` chooses by the number of queries,
which would make a protein's search depend on its batch), the seed
thresholds, ``--go_evidence``, ``--tax_scope`` / ``--tax_scope_mode``,
``--target_orthologs`` and ``--pfam_realign none``.

**Feature sets**, as the mapping lists them:

- ``eggnog.seed`` (scalars): the seed ortholog (text) and its e-value,
  bits, identity, coverages and spans (0-based, half-open);
- ``eggnog.og`` (terms): ``eggNOG_OG`` (``COG0012@1``, label the level's
  name) and ``COG_category`` (one term per letter);
- ``eggnog.function`` (terms): GO, EC, the KEGG namespaces, BRITE, CAZy,
  BiGG and ``Pfam_name``;
- ``eggnog.name`` (text scalars): ``preferred_name``, ``description``,
  ``max_annot_lvl``, and ``og_deepest``, the last of ``eggNOG_OGs`` (which
  emapper lists from the broadest level to the narrowest; the terms shape
  keeps no order, so it is kept here for the summary).

**States.** No seed: ``no_hit`` in all four. A seed and no annotations
row: ``eggnog.seed`` ``hit``, the others ``no_hit``. A set whose fields
are all ``-``: ``no_hit``. ``-`` is never a row.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.base import (
    AnnotatorUnavailable,
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    Refusals,
    statuses,
)
from constellation.annotation.schemas import HIT, NO_HIT, RESULT_SCHEMAS
from constellation.annotation.summary import SummaryColumn, SummaryContext

_KEY = ["content_id", "seq_digest"]

__all__ = [
    "ANNOTATIONS_COLUMNS",
    "Eggnog",
    "EmapperOutputError",
    "FEATURE_SETS",
    "FUNCTION_FIELDS",
    "SEED_COLUMNS",
    "parse_outputs",
]

LICENCE = (
    "eggNOG-mapper (AGPL-3.0) with eggNOG 5.0 data (licence not stated beside "
    "the files; see http://eggnog5.embl.de)"
)

#: ``<name>.emapper.seed_orthologs`` (diamond mode).
SEED_COLUMNS = (
    "qseqid", "sseqid", "evalue", "bitscore", "qstart", "qend",
    "sstart", "send", "pident", "qcov", "scov",
)  # fmt: skip

#: ``<name>.emapper.annotations``.
ANNOTATIONS_COLUMNS = (
    "query", "seed_ortholog", "evalue", "score", "eggNOG_OGs", "max_annot_lvl",
    "COG_category", "Description", "Preferred_name", "GOs", "EC", "KEGG_ko",
    "KEGG_Pathway", "KEGG_Module", "KEGG_Reaction", "KEGG_rclass", "BRITE",
    "KEGG_TC", "CAZy", "BiGG_Reaction", "PFAMs",
)  # fmt: skip

#: Function field → namespace.
FUNCTION_FIELDS = {
    "GOs": "GO",
    "EC": "EC",
    "KEGG_ko": "KEGG_ko",
    "KEGG_Pathway": "KEGG_pathway",
    "KEGG_Module": "KEGG_module",
    "KEGG_Reaction": "KEGG_reaction",
    "KEGG_rclass": "KEGG_rclass",
    "BRITE": "BRITE",
    "KEGG_TC": "KEGG_TC",
    "CAZy": "CAZy",
    "BiGG_Reaction": "BiGG",
    "PFAMs": "Pfam_name",
}

_SEED_FEATURES = (
    "seed_ortholog", "seed_evalue", "seed_bits", "seed_identity", "seed_q_cov",
    "seed_t_cov", "seed_q_start", "seed_q_end", "seed_t_start", "seed_t_end",
)  # fmt: skip
_NAME_FEATURES = ("preferred_name", "description", "max_annot_lvl", "og_deepest")

FEATURE_SETS = (
    FeatureSet(
        "eggnog.seed",
        "scalars",
        _SEED_FEATURES,
        "eggNOG-mapper's seed ortholog (DIAMOND against eggNOG 5's proteins)",
        text_features=("seed_ortholog",),
    ),
    FeatureSet(
        "eggnog.og",
        "terms",
        ("eggNOG_OG", "COG_category"),
        "the seed's orthologous groups and their COG categories",
    ),
    FeatureSet(
        "eggnog.function",
        "terms",
        tuple(dict.fromkeys(FUNCTION_FIELDS.values())),
        "functions transferred from the seed's orthologs",
    ),
    FeatureSet(
        "eggnog.name",
        "scalars",
        _NAME_FEATURES,
        "the orthologous group's preferred name and description",
        text_features=_NAME_FEATURES,
    ),
)

#: The run's settings, as emapper 2.1.15's defaults are, written out.
SETTINGS: dict[str, str] = {
    "-m": "diamond",
    "--itype": "proteins",
    "--sensmode": "sensitive",
    "--dmnd_iterate": "yes",
    "--dmnd_algo": "0",
    "--evalue": "0.001",
    "--seed_ortholog_evalue": "0.001",
    "--tax_scope": "auto",
    "--tax_scope_mode": "inner_narrowest",
    "--target_orthologs": "all",
    "--go_evidence": "non-electronic",
    "--pfam_realign": "none",
    # DIAMOND's memory: its default block (2.0, 4 index chunks) took this
    # 19 GB machine below 1.5 GB available on 20 proteins (P4, 2026-12-12).
    "--block_size": "0.5",
    "--index_chunks": "4",
}

#: Files of the data emapper reads from ``--data_dir``.
DATA_FILES = ("eggnog.db", "eggnog_proteins.dmnd", "eggnog.taxa.db", "eggnog.taxa.db.traverse.pkl")


# ── parsing ─────────────────────────────────────────────────────────────


class EmapperOutputError(RuntimeError):
    """An emapper output missing, cut short or not of its format: the batch
    fails (and is retried), never read as proteins without hits."""


_SCANNED = re.compile(r"^## (\d+) queries scanned$")


def _rows(path: Path, columns: tuple[str, ...]) -> tuple[list[dict[str, str]], int]:
    """A tab-separated emapper output's rows, and the count of queries its
    closing ``## N queries scanned`` line reports.

    emapper writes the file whole, header and closing lines included, even
    with no row; a file missing, without its column header or without the
    closing line (written last) is refused (review of PR3a, 2026-12-12: a
    missing file had read as no hit for every protein, a terminal state)."""
    if not path.is_file():
        raise EmapperOutputError(f"emapper wrote no {path.name}")
    out = []
    n = len(columns)
    header = "#" + "\t".join(columns)
    seen_header = False
    scanned = None
    for line in path.read_text().splitlines():
        if not line:
            continue
        if line.startswith("#"):
            if line == header:
                seen_header = True
            elif (m := _SCANNED.match(line)) is not None:
                scanned = int(m.group(1))
            continue
        if not seen_header or scanned is not None:
            raise EmapperOutputError(f"{path.name}: a row outside its table: {line[:200]!r}")
        parts = line.split("\t")
        if len(parts) != n:
            raise EmapperOutputError(
                f"{path.name}: a row of {len(parts)} fields, not {n}: {line[:200]!r}"
            )
        out.append(dict(zip(columns, parts)))
    if not seen_header:
        raise EmapperOutputError(f"{path.name}: no column header (not emapper's format)")
    if scanned is None:
        raise EmapperOutputError(f"{path.name}: no closing line (cut short)")
    return out, scanned


def _items(value: str) -> list[str]:
    if value in ("", "-"):
        return []
    return [v for v in (x.strip() for x in value.split(",")) if v and v != "-"]


def _text(value: str) -> str | None:
    return None if value in ("", "-") else value


def parse_outputs(
    seed_path: Path,
    annotations_path: Path,
    index: Mapping[str, int] | None = None,
    n_queries: int | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, str]]]:
    """``emapper``'s seed orthologs and annotations by query index: the
    query's name looked up in ``index``, or (by default) named ``q<index>``
    below ``n_queries`` when that is given.

    Both files must be whole (:func:`_rows`) and agree: each reports the
    number of seeded queries, which is the seed file's row count, every
    query is seeded at most once, and every annotated query is a seeded one.
    Anything else raises :class:`EmapperOutputError`."""

    def q(name: str, path: Path) -> int:
        if index is not None:
            if name not in index:
                raise EmapperOutputError(f"{path.name}: a query this batch did not send: {name!r}")
            return index[name]
        tail = name.removeprefix("q")
        if name == tail or not tail.isdigit() or (
            n_queries is not None and int(tail) >= n_queries
        ):
            raise EmapperOutputError(f"{path.name}: a query this batch did not send: {name!r}")
        return int(tail)

    seed_rows, seed_scanned = _rows(seed_path, SEED_COLUMNS)
    ann_rows, ann_scanned = _rows(annotations_path, ANNOTATIONS_COLUMNS)
    seeds = {q(r["qseqid"], seed_path): r for r in seed_rows}
    ann = {q(r["query"], annotations_path): r for r in ann_rows}
    if len(seeds) != len(seed_rows) or len(ann) != len(ann_rows):
        raise EmapperOutputError("emapper: a query listed twice in one output")
    if not (seed_scanned == ann_scanned == len(seeds)):
        raise EmapperOutputError(
            f"emapper: {len(seeds)} seeded queries, but the outputs report "
            f"{seed_scanned} and {ann_scanned} scanned"
        )
    if not set(ann) <= set(seeds):
        raise EmapperOutputError("emapper: an annotated query without a seed ortholog")
    return seeds, ann


def _scalar(cid, dig, fs: str, feature: str, value=None, text=None) -> dict:
    return {
        "content_id": cid,
        "seq_digest": dig,
        "feature_set": fs,
        "feature": feature,
        "value": value,
        "text": text,
    }


def _term(cid, dig, fs: str, ns: str, term: str, label, source: str) -> dict:
    return {
        "content_id": cid,
        "seq_digest": dig,
        "feature_set": fs,
        "namespace": ns,
        "term": term,
        "label": label,
        "source": source,
        "evidence": None,
    }


def rows_of(
    keys: pa.Table, seeds: Mapping[int, Mapping], ann: Mapping[int, Mapping]
) -> tuple[dict[str, list[str]], list[dict], list[dict]]:
    """States by feature set, scalar rows and term rows of the proteins
    ``keys`` (row ``i`` is query ``q<i>``)."""
    cids = keys.column("content_id").to_pylist()
    digs = keys.column("seq_digest").to_pylist()
    states: dict[str, list[str]] = {fs.name: [] for fs in FEATURE_SETS}
    scalars: list[dict] = []
    terms: list[dict] = []
    for i, (cid, dig) in enumerate(zip(cids, digs)):
        s = seeds.get(i)
        a = ann.get(i) if s is not None else None
        # eggnog.seed
        if s is None:
            for fs in states:
                states[fs].append(NO_HIT)
            continue
        states["eggnog.seed"].append(HIT)
        scalars += [
            _scalar(cid, dig, "eggnog.seed", "seed_ortholog", text=s["sseqid"]),
            _scalar(cid, dig, "eggnog.seed", "seed_evalue", float(s["evalue"])),
            _scalar(cid, dig, "eggnog.seed", "seed_bits", float(s["bitscore"])),
            _scalar(cid, dig, "eggnog.seed", "seed_identity", float(s["pident"]) / 100),
            _scalar(cid, dig, "eggnog.seed", "seed_q_cov", float(s["qcov"]) / 100),
            _scalar(cid, dig, "eggnog.seed", "seed_t_cov", float(s["scov"]) / 100),
            _scalar(cid, dig, "eggnog.seed", "seed_q_start", float(int(s["qstart"]) - 1)),
            _scalar(cid, dig, "eggnog.seed", "seed_q_end", float(int(s["qend"]))),
            _scalar(cid, dig, "eggnog.seed", "seed_t_start", float(int(s["sstart"]) - 1)),
            _scalar(cid, dig, "eggnog.seed", "seed_t_end", float(int(s["send"]))),
        ]
        if a is None:
            for fs in ("eggnog.og", "eggnog.function", "eggnog.name"):
                states[fs].append(NO_HIT)
            continue
        # eggnog.og
        og: list[dict] = []
        seen: set[tuple[str, str]] = set()
        ogs = _items(a["eggNOG_OGs"])
        for item in ogs:
            term, _, label = item.partition("|")
            if ("eggNOG_OG", term) not in seen:
                seen.add(("eggNOG_OG", term))
                og.append(_term(cid, dig, "eggnog.og", "eggNOG_OG", term, label or None, "eggNOG_OGs"))
        cog = _text(a["COG_category"]) or ""
        for letter in dict.fromkeys(c for c in cog if c.strip() and c not in ",-"):
            og.append(_term(cid, dig, "eggnog.og", "COG_category", letter, None, "COG_category"))
        terms += og
        states["eggnog.og"].append(HIT if og else NO_HIT)
        # eggnog.function
        fn: list[dict] = []
        for field, ns in FUNCTION_FIELDS.items():
            done: set[str] = set()
            for item in _items(a[field]):
                term = item.removeprefix("ko:") if field == "KEGG_ko" else item
                if term not in done:
                    done.add(term)
                    fn.append(_term(cid, dig, "eggnog.function", ns, term, None, field))
        terms += fn
        states["eggnog.function"].append(HIT if fn else NO_HIT)
        # eggnog.name
        nm: list[dict] = []
        for feature, value in (
            ("preferred_name", _text(a["Preferred_name"])),
            ("description", _text(a["Description"])),
            ("max_annot_lvl", _text(a["max_annot_lvl"])),
            ("og_deepest", ogs[-1].partition("|")[0] if ogs else None),
        ):
            if value is not None:
                nm.append(_scalar(cid, dig, "eggnog.name", feature, text=value))
        scalars += nm
        states["eggnog.name"].append(HIT if nm else NO_HIT)
    return states, scalars, terms


# ── the annotator ───────────────────────────────────────────────────────


class Eggnog:
    """Proteins annotated by eggNOG-mapper against eggNOG 5, as ``eggnog``."""

    name = "eggnog"
    ADAPTER_VERSION = 1
    SUMMARY_VERSION = 1

    @classmethod
    def provided_feature_sets(cls, name: str) -> tuple[str, ...]:
        return tuple(fs.name for fs in FEATURE_SETS)

    @classmethod
    def declared_feature_sets(cls, identity: Mapping[str, Any]) -> tuple[FeatureSet, ...]:
        return FEATURE_SETS

    @classmethod
    def declared_licences(cls, identity: Mapping[str, Any]) -> dict[str, str]:
        return {fs.name: LICENCE for fs in FEATURE_SETS}

    #: A run costs about 2,150 s whatever it holds (each of DIAMOND's
    #: sensitivity rounds reads the whole database) and about 0.03 s a
    #: protein (P4, 2026-12-12: 500 proteins 2,168 s, 5,000 2,302 s, 8 CPUs).
    #: Large batches keep that fixed cost down; a kill loses at most one.
    BATCH_SIZE = 200_000

    def __init__(self, *, database=None, cpus: int = 4, batch_size: int = BATCH_SIZE) -> None:
        self._db = database
        self.cpus = cpus
        self.capabilities = Capabilities(feature_sets=FEATURE_SETS, batch_size=batch_size)
        self._tool: dict[str, str] | None = None

    @property
    def db(self):
        if self._db is None:
            from constellation.annotation.databases import DatabaseError, open_database

            try:
                self._db = open_database("eggnog")
            except DatabaseError as exc:
                raise AnnotatorUnavailable(
                    f"eggnog cannot run here: {exc} (constellation databases fetch "
                    "eggnog, about 64 GB at its peak), or publish a store with --use"
                ) from None
        return self._db

    def _emapper(self) -> dict[str, str]:
        if self._tool is None:
            from constellation.thirdparty.registry import ToolNotFoundError

            try:
                from constellation.thirdparty.eggnog_mapper import emapper_identity

                self._tool = emapper_identity()
            except ToolNotFoundError as exc:
                raise AnnotatorUnavailable(
                    f"eggnog cannot run here ({exc}); bash scripts/install-eggnog-mapper.sh, "
                    "or publish a store with --use"
                ) from None
        return self._tool

    def identity(self) -> dict[str, Any]:
        tool = self._emapper()
        db = self.db
        missing = [f for f in DATA_FILES if not (db.dir / "data" / f).is_file()]
        if missing:
            raise AnnotatorUnavailable(
                f"eggnog cannot run here: {db.dir / 'data'} lacks {missing}"
            )
        return {
            "name": self.name,
            "adapter_version": self.ADAPTER_VERSION,
            "emapper": tool["version"],
            "diamond": tool["diamond"],
            "database": db.identity(),
            "settings": dict(SETTINGS),
        }

    def provenance(self) -> dict[str, Any]:
        db = self.db
        return {
            "label": f"eggnog@{db.release}",
            "source": str(db.dir),
            "licence": LICENCE,
            "attribution": str(db.meta.get("attribution", "")),
        }

    def check(self, batch: Batch) -> Refusals:
        return Refusals.none(len(batch))

    def run(self, batch: Batch, work_dir: Path) -> BatchResult:
        from constellation.thirdparty.eggnog_mapper import emapper_home, run_emapper
        from constellation.thirdparty.registry import find

        # Absolute before emapper's change of directory: a relative work
        # directory or databases root would otherwise name nothing there
        # (review of PR3a, 2026-12-13).
        work_dir = Path(work_dir).absolute()
        fasta = work_dir / "query.fasta"
        with fasta.open("w") as fh:
            for i, seq in enumerate(batch.sequences):
                fh.write(f">q{i}\n{seq}\n")
        out = work_dir / "out"
        tmp = work_dir / "tmp"
        out.mkdir(exist_ok=True)
        tmp.mkdir(exist_ok=True)
        args: list[str | Path] = []
        for k, v in SETTINGS.items():
            args += [k, v]
        args += [
            "-i", fasta, "--data_dir", Path(self.db.dir).absolute() / "data", "--output_dir", out,
            "-o", "run", "--temp_dir", tmp, "--cpu", str(self.cpus), "--override",
        ]  # fmt: skip
        run_emapper(
            args,
            log_dir=work_dir / "logs",
            home=emapper_home(find("eggnog-mapper").path),
            cwd=work_dir,
        )
        seeds, ann = parse_outputs(
            out / "run.emapper.seed_orthologs",
            out / "run.emapper.annotations",
            n_queries=batch.proteins.num_rows,
        )
        shutil.rmtree(tmp, ignore_errors=True)  # emapper's own scratch, inside this batch
        return result_of(batch, seeds, ann)

    # ── the summary ────────────────────────────────────────────────────

    @classmethod
    def summary_columns(cls, identity: Mapping[str, Any]) -> tuple[SummaryColumn, ...]:
        fn = [
            SummaryColumn(
                "eggnog.function", f"{ns}_n", "int64", "count", f"distinct {ns} terms"
            )
            for ns in dict.fromkeys(FUNCTION_FIELDS.values())
        ]
        return (
            SummaryColumn("eggnog.seed", "seed_ortholog", "string", "label", "the seed ortholog"),
            SummaryColumn("eggnog.seed", "seed_evalue", "float64", "scalar", "its e-value"),
            SummaryColumn("eggnog.seed", "seed_identity", "float64", "fraction", "its identity"),
            SummaryColumn("eggnog.og", "cog_category", "string", "category",
                          "COG category letters, joined", nullable_when_hit=True),
            SummaryColumn("eggnog.og", "eggNOG_OG_n", "int64", "count", "orthologous groups"),
            *fn,
            SummaryColumn("eggnog.name", "preferred_name", "string", "label",
                          "the orthologous group's preferred name", nullable_when_hit=True),
            SummaryColumn("eggnog.name", "description", "string", "label",
                          "its description", nullable_when_hit=True),
            SummaryColumn("eggnog.name", "og_deepest", "string", "label",
                          "the orthologous group at the narrowest level", nullable_when_hit=True),
        )  # fmt: skip

    @classmethod
    def feature_summary(cls, ctx: SummaryContext) -> pa.Table:
        # Arrow throughout: a protein's function terms run to the tens of
        # millions of rows (em_261116: 14.7M GO terms), which as Python rows
        # took 9 GB and five minutes to summarize (P6, 2026-12-12).
        n = ctx.keys.num_rows
        index = ctx.keys.select(_KEY).append_column(
            "_row", pa.array(np.arange(n, dtype=np.int64))
        )

        def key_rows(t: pa.Table) -> tuple[pa.Table, np.ndarray]:
            """``t`` joined to the keys, and each of its rows' key row (-1
            for a protein the keys do not hold)."""
            j = t.join(index, _KEY, join_type="left outer", use_threads=False)
            return j, pc.fill_null(j.column("_row"), -1).to_numpy()

        def hit_mask(fs: str) -> np.ndarray:
            st = ctx.states.filter(
                pc.and_(
                    pc.equal(ctx.states.column("feature_set"), fs),
                    pc.equal(ctx.states.column("state"), HIT),
                )
            ).select(_KEY)
            _j, rows = key_rows(st)
            mask = np.zeros(n, bool)
            mask[rows[rows >= 0]] = True
            return mask

        def masked(values: list, mask: np.ndarray) -> list:
            return [v if m else None for v, m in zip(values, mask)]

        def scalar(fs: str, feature: str, typ: pa.DataType) -> pa.Array:
            t = ctx.rows[fs]
            t = t.filter(pc.equal(t.column("feature"), feature))
            j, rows = key_rows(t.select([*_KEY, "value", "text"]))
            out: list = [None] * n
            text = j.column("text").to_pylist()
            value = j.column("value").to_pylist()
            for r, tx, v in zip(rows, text, value):
                if r >= 0:
                    out[r] = tx if tx is not None else v
            return pa.array(masked(out, hit_mask(fs)), typ)

        def distinct_counts(fs: str, namespace: str) -> pa.Array:
            t = ctx.rows[fs]
            t = t.filter(pc.equal(t.column("namespace"), namespace)).select(
                [*_KEY, "term"]
            )
            g = t.group_by(_KEY, use_threads=False).aggregate(
                [("term", "count_distinct")]
            )
            j, rows = key_rows(g)
            counts = np.zeros(n, np.int64)
            ok = rows >= 0
            counts[rows[ok]] = j.column("term_count_distinct").to_numpy()[ok]
            return pa.array(counts, pa.int64(), mask=~hit_mask(fs))

        def joined_letters(fs: str, namespace: str) -> pa.Array:
            t = ctx.rows[fs]
            t = t.filter(pc.equal(t.column("namespace"), namespace)).select(
                [*_KEY, "term"]
            )
            j, rows = key_rows(t)
            letters: dict[int, list[str]] = {}
            for r, term in zip(rows, j.column("term").to_pylist()):
                if r >= 0:
                    letters.setdefault(int(r), []).append(term)
            out = [
                "".join(sorted(letters[r])) if r in letters else None for r in range(n)
            ]
            return pa.array(masked(out, hit_mask(fs)), pa.string())

        types = {c.name: c.arrow_type for c in cls.summary_columns(ctx.identity)}
        cols: dict[str, pa.Array] = {}
        for feat in ("seed_ortholog", "seed_evalue", "seed_identity"):
            cols[feat] = scalar("eggnog.seed", feat, types[feat])
        cols["cog_category"] = joined_letters("eggnog.og", "COG_category")
        cols["eggNOG_OG_n"] = distinct_counts("eggnog.og", "eggNOG_OG")
        for ns in dict.fromkeys(FUNCTION_FIELDS.values()):
            cols[f"{ns}_n"] = distinct_counts("eggnog.function", ns)
        for feat in ("preferred_name", "description", "og_deepest"):
            cols[feat] = scalar("eggnog.name", feat, types[feat])
        return pa.table(
            {
                "content_id": ctx.keys.column("content_id"),
                "seq_digest": ctx.keys.column("seq_digest"),
                **{k: cols[k].cast(types[k]) for k in types},
            }
        )


def result_of(batch: Batch, seeds: Mapping[int, Mapping], ann: Mapping[int, Mapping]) -> BatchResult:
    states, scalar_rows, term_rows = rows_of(batch.proteins, seeds, ann)
    status = pa.concat_tables([statuses(batch, fs, st) for fs, st in states.items()])
    return BatchResult(
        status,
        {
            "scalars": pa.Table.from_pylist(scalar_rows, schema=RESULT_SCHEMAS["scalars"]),
            "terms": pa.Table.from_pylist(term_rows, schema=RESULT_SCHEMAS["terms"]),
        },
    )
