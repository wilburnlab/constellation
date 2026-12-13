"""``pfam``: Pfam-A families by pyhmmer, under the gathering thresholds
(PR3a, docs/plans/protein-annotation.md §4; fields in
docs/plans/annotation-field-mapping.md, "pyhmmer against Pfam").

**The database** is ``pfam`` in ``annotation.databases``, a release of
several files (``Pfam-A.hmm.gz``, ``Pfam-A.hmm.dat.gz``,
``Pfam-A.clans.tsv.gz``, ``relnotes.txt``, ``md5_checksums``) fetched from
the release's own directory, checked against the release's MD5s, its
release read from ``relnotes.txt``, and every family's gathering
threshold present in ``Pfam-A.hmm.dat.gz``. The models are pressed once
(``pyhmmer.hmmer.hmmpress``) into the install's ``derived/``.

**The search** runs in-process on native threads, no torch, no
subprocess. Its orientation is in the identity: ``hmmsearch`` by default
(the models against the batch, ``Z`` pinned to the model count, and each
``c_evalue`` recomputed per protein from the domain's P-value and that
protein's own count of significant models, which makes it what hmmscan
gives), or ``hmmscan`` (each protein against every model, ``Z`` the model
count, each protein's own ``domZ``). Either way every row is a property of
the protein alone. hmmsearch was chosen by the plan's rule (§4) on P0's
measurement (2026-12-11, 5,000 distinct proteins of em_261116, 8 threads):
hmmscan 274.9 s against hmmsearch 104 s (2.6×), and all 5,531 domains'
fields identical between the two.

**Feature sets.** ``pfam.domains`` (``domains``): every domain passing
the gathering thresholds, ranked from 0 by envelope start, then
accession. ``pfam.clans`` (``terms``, namespace ``pfam_clan``): one row
per clan of the protein's domains. A protein with no domain is
``no_hit`` in both; one whose domains have no clan is ``hit`` /
``no_hit``. Nothing is refused by alphabet.

**Clan competition** (:func:`compete`) is ``pfam_scan``'s rule, applied
in the summary and never in the cache (PfamScan, ``HMMResults::
remove_overlaps_by_clan``): domains in order of independent E-value; one
is dropped when its *alignment* overlaps (shares a residue with) that of
a domain already kept of the same clan, unless the two families are
declared nestable (``NE`` lines of ``Pfam-A.hmm.dat``, both ways); a
family with no clan never competes. PfamScan's sort is stable over
hmmscan's order; here ties are broken by the hit's E-value, its bit score
(higher first), the accession and the alignment start, so the rule is
total.

**The summary** (``annotation.summary``) reads the store alone, with the
dat file as an auxiliary file: ``pfam_n`` and ``pfam_architecture``
after competition, ``pfam_n_all`` before it, ``pfam_clans_n``.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

__all__ = [
    "BASE_URL",
    "DATA_FILES",
    "FEATURE_SETS",
    "Pfam",
    "PfamModel",
    "compete",
    "current_release",
    "file_url",
    "read_clans",
    "read_dat",
    "validate_release",
]

BASE_URL = "https://ftp.ebi.ac.uk/pub/databases/Pfam"
#: The release's files, the models first (the install's primary).
DATA_FILES = (
    "Pfam-A.hmm.gz",
    "Pfam-A.hmm.dat.gz",
    "Pfam-A.clans.tsv.gz",
    "relnotes.txt",
    "md5_checksums",
)
#: Files the release's ``md5_checksums`` lists, checked after a fetch.
_MD5_CHECKED = ("Pfam-A.hmm.gz", "Pfam-A.hmm.dat.gz", "Pfam-A.clans.tsv.gz")
ORIENTATIONS = ("hmmscan", "hmmsearch")
DAT = "Pfam-A.hmm.dat.gz"
CLANS = "Pfam-A.clans.tsv.gz"

FEATURE_SETS = (
    FeatureSet(
        "pfam.domains",
        "domains",
        ("pfam",),
        "Pfam-A domains above the gathering thresholds",
    ),
    FeatureSet(
        "pfam.clans",
        "terms",
        ("pfam_clan",),
        "Pfam clans of the protein's domains",
    ),
)


# ── the release ─────────────────────────────────────────────────────────


_RELEASE = re.compile(r"^\s*RELEASE\s+(\S+)", re.MULTILINE)


def release_of(relnotes: str) -> str:
    m = _RELEASE.search(relnotes)
    if not m:
        from constellation.annotation.databases import DatabaseError

        raise DatabaseError("relnotes.txt names no RELEASE")
    return m.group(1)


def current_release(timeout: int) -> str:
    """The release Pfam serves as current, from its ``relnotes.txt``."""
    from constellation.catalog._http import http_get_text

    return release_of(
        http_get_text(f"{BASE_URL}/current_release/relnotes.txt", timeout=timeout)
    )


def file_url(release: str, name: str) -> str:
    """A file of ``release``, from the release's own directory (so a
    release published during a fetch cannot mix in)."""
    return f"{BASE_URL}/releases/Pfam{release}/{name}"


@dataclass(frozen=True)
class PfamModel:
    """A family as ``Pfam-A.hmm.dat`` describes it."""

    name: str
    accession: str
    description: str | None
    gathering: tuple[float, float] | None
    clan: str | None
    nested: tuple[str, ...]
    model_length: int | None


def read_dat(path: Path | str) -> dict[str, PfamModel]:
    """``Pfam-A.hmm.dat(.gz)`` by family name (its ``ID``)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    out: dict[str, PfamModel] = {}
    cur: dict[str, Any] = {}

    def flush() -> None:
        if cur.get("name"):
            out[cur["name"]] = PfamModel(
                name=cur["name"],
                accession=cur.get("accession", ""),
                description=cur.get("description"),
                gathering=cur.get("gathering"),
                clan=cur.get("clan"),
                nested=tuple(cur.get("nested", ())),
                model_length=cur.get("model_length"),
            )

    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("//"):
                flush()
                cur = {}
                continue
            if not line.startswith("#=GF"):
                continue
            parts = line.rstrip("\n").split(None, 2)
            if len(parts) < 3:
                continue
            tag, value = parts[1], parts[2].strip()
            if tag == "ID":
                cur["name"] = value
            elif tag == "AC":
                cur["accession"] = value
            elif tag == "DE":
                cur["description"] = value
            elif tag == "GA":
                nums = [x for x in value.replace(";", " ").split() if x]
                cur["gathering"] = (float(nums[0]), float(nums[1]))
            elif tag == "CL":
                cur["clan"] = value
            elif tag == "NE":
                cur.setdefault("nested", []).append(value)
            elif tag == "ML":
                cur["model_length"] = int(value)
    flush()
    return out


def read_clans(path: Path | str) -> dict[str, tuple[str, str]]:
    """``Pfam-A.clans.tsv(.gz)``: family accession (no version) → (clan
    accession, clan name), for families that have a clan."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    out = {}
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3 and f[1]:
                out[f[0]] = (f[1], f[2])
    return out


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_release(data: Path, release: str) -> dict[str, Any]:
    """A fetched release checked: the archives against the release's
    ``md5_checksums``, the release ``relnotes.txt`` names, and a gathering
    threshold on every family. Returns what ``meta.toml`` records."""
    from constellation.annotation.databases import DatabaseError

    sums = {}
    for line in (data / "md5_checksums").read_text().splitlines():
        f = line.split()
        if len(f) == 2:
            sums[f[1]] = f[0]
    for name in _MD5_CHECKED:
        if name not in sums:
            raise DatabaseError(f"md5_checksums lists no {name}")
        got = _md5(data / name)
        if got != sums[name]:
            raise DatabaseError(f"{name}: md5 {got}, the release says {sums[name]}")
    got = release_of((data / "relnotes.txt").read_text(errors="replace"))
    if got != release:
        raise DatabaseError(f"the files fetched are release {got}, not {release}")
    models = read_dat(data / DAT)
    lacking = sorted(m for m, v in models.items() if v.gathering is None)
    if lacking:
        raise DatabaseError(
            f"{len(lacking)} famil(ies) without gathering thresholds, e.g. {lacking[:3]}"
        )
    return {"models": len(models), "clans": len({m.clan for m in models.values() if m.clan})}


# ── clan competition ────────────────────────────────────────────────────


def compete(domains: pa.Table, dat: Mapping[str, PfamModel]) -> pa.Table:
    """``pfam_scan``'s clan competition over ``domains`` (rows of
    ``pfam.domains``, any number of proteins): the rows kept, in the
    order given. See the module for the rule."""
    if not domains.num_rows:
        return domains
    rows = domains.to_pylist()
    order = sorted(
        range(len(rows)),
        key=lambda i: (
            rows[i]["content_id"],
            rows[i]["seq_digest"],
            rows[i]["i_evalue"],
            rows[i]["hit_evalue"] if rows[i]["hit_evalue"] is not None else float("inf"),
            -(rows[i]["hit_bits"] or 0.0),
            rows[i]["accession"],
            rows[i]["ali_start"] if rows[i]["ali_start"] is not None else rows[i]["env_start"],
        ),
    )
    keep = [False] * len(rows)
    kept: dict[tuple, list[int]] = {}
    for i in order:
        r = rows[i]
        model = dat.get(r["name"])
        clan = model.clan if model else None
        nested = set(model.nested) if model else set()
        start, end = _ali(r)
        mine = kept.setdefault((r["content_id"], r["seq_digest"]), [])
        beaten = False
        if clan is not None:
            for j in mine:
                other = rows[j]
                om = dat.get(other["name"])
                if om is None or om.clan != clan:
                    continue
                o_start, o_end = _ali(other)
                if start < o_end and o_start < end:  # a shared residue
                    if other["name"] in nested or r["name"] in om.nested:
                        continue
                    beaten = True
                    break
        if not beaten:
            keep[i] = True
            mine.append(i)
    return domains.filter(pa.array(keep))


def _ali(r: Mapping[str, Any]) -> tuple[int, int]:
    if r.get("ali_start") is not None and r.get("ali_end") is not None:
        return r["ali_start"], r["ali_end"]
    return r["env_start"], r["env_end"]


# ── the annotator ───────────────────────────────────────────────────────


class Pfam:
    """Proteins searched against Pfam-A by pyhmmer, as ``pfam``."""

    name = "pfam"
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
        return {fs.name: "CC0 (Pfam, EMBL-EBI)" for fs in FEATURE_SETS}

    def __init__(
        self,
        *,
        database=None,
        orientation: str = "hmmsearch",
        cpus: int = 4,
        Z: int | None = None,
    ) -> None:
        from constellation.annotation.databases import open_database

        if orientation not in ORIENTATIONS:
            raise ValueError(f"orientation {orientation!r} not in {ORIENTATIONS}")
        self.db = database if database is not None else open_database("pfam")
        self.orientation = orientation
        self.cpus = cpus
        models = self.db.meta.get("models")
        self.Z = int(Z if Z is not None else models)
        # About 21 ms a protein on 8 threads (P0): a batch is a few minutes,
        # and a kill loses at most that.
        self.capabilities = Capabilities(feature_sets=FEATURE_SETS, batch_size=10_000)
        self._versions: dict[str, str] | None = None
        self._dat: dict[str, PfamModel] | None = None
        self._clans: dict[str, tuple[str, str]] | None = None

    def _pyhmmer(self) -> dict[str, str]:
        if self._versions is None:
            try:
                import pyhmmer

                self._versions = {
                    "pyhmmer": str(pyhmmer.__version__),
                    "hmmer": _hmmer_version(),
                }
            except (ImportError, AttributeError) as exc:
                raise AnnotatorUnavailable(
                    f"pfam cannot run here (pyhmmer is not usable: {type(exc).__name__}: "
                    f"{exc}); install it (pip install pyhmmer) or publish a store with --use"
                ) from None
        return self._versions

    def identity(self) -> dict[str, Any]:
        v = self._pyhmmer()
        aux = {
            name: {"sha256": self.db.files[name].sha256, "bytes": self.db.files[name].bytes}
            for name in (DAT, CLANS)
        }
        return {
            "name": "pfam",
            "adapter_version": self.ADAPTER_VERSION,
            "pyhmmer": v["pyhmmer"],
            "hmmer": v["hmmer"],
            "database": self.db.identity(),
            "bit_cutoffs": "gathering",
            "orientation": self.orientation,
            "Z": self.Z,
            "auxiliary": aux,
        }

    def auxiliary_sources(self) -> dict[str, Path]:
        return {name: self.db.file_path(name) for name in (DAT, CLANS)}

    def provenance(self) -> dict[str, Any]:
        return {
            "label": f"pfam@{self.db.release}",
            "source": str(self.db.dir),
            "licence": self.db.meta.get("licence"),
            "attribution": self.db.meta.get("attribution"),
        }

    def check(self, batch: Batch) -> Refusals:
        return Refusals.none(len(batch))

    def pressed(self) -> Path:
        """The pressed models (``Pfam-A.hmm.h3*``), built once per pyhmmer
        version; a family without gathering thresholds is refused there."""
        v = self._pyhmmer()

        def build(tmp: Path) -> None:
            from pyhmmer import hmmer, plan7

            src = self.db.file_path("Pfam-A.hmm.gz")
            with plan7.HMMFile(gzip.open(src)) as f:
                hmms = list(f)
            lacking = [h.name for h in hmms if h.cutoffs.gathering is None]
            if lacking:
                raise ValueError(
                    f"{len(lacking)} model(s) without gathering thresholds, e.g. {lacking[:3]}"
                )
            hmmer.hmmpress(hmms, tmp / "Pfam-A.hmm")

        d = self.db.build_derived("pyhmmer", v["pyhmmer"], {"press": 1}, build)
        return d / "Pfam-A.hmm"

    def _maps(self) -> tuple[dict[str, PfamModel], dict[str, tuple[str, str]]]:
        if self._dat is None:
            self._dat = read_dat(self.db.file_path(DAT))
            self._clans = read_clans(self.db.file_path(CLANS))
        return self._dat, self._clans

    def run(self, batch: Batch, work_dir: Path) -> BatchResult:
        from pyhmmer import easel, hmmer, plan7

        alpha = easel.Alphabet.amino()
        seqs = easel.DigitalSequenceBlock(
            alpha,
            [
                easel.TextSequence(name=f"q{i}".encode(), sequence=s).digitize(alpha)
                for i, s in enumerate(batch.sequences)
            ],
        )
        prefix = self.pressed()
        found: dict[int, list[tuple[Any, Any, float]]] = {i: [] for i in range(len(batch))}
        with plan7.HMMPressedFile(prefix) as db:
            if self.orientation == "hmmscan":
                for hits in hmmer.hmmscan(
                    seqs, db, cpus=self.cpus, bit_cutoffs="gathering", Z=self.Z
                ):
                    q = int(_text(hits.query.name)[1:])
                    for h in hits:
                        if h.included:
                            model = _model_of(h)
                            for d in h.domains:
                                if d.included:
                                    found[q].append((model, h, d, d.c_evalue))
            else:
                per: dict[int, list[tuple[Any, Any, Any]]] = {
                    i: [] for i in range(len(batch))
                }
                for hits in hmmer.hmmsearch(
                    db, seqs, cpus=self.cpus, bit_cutoffs="gathering", Z=self.Z
                ):
                    # The model is the search's query here, the hit a protein.
                    model = _model_of(hits.query)
                    for h in hits:
                        if h.included:
                            q = int(_text(h.name)[1:])
                            per[q].append(
                                (model, h, [d for d in h.domains if d.included])
                            )
                for q, hs in per.items():
                    dom_z = len(hs)  # the models significant for this protein
                    for model, h, ds in hs:
                        for d in ds:
                            found[q].append((model, h, d, d.pvalue * dom_z))
        return self._result(batch, found)

    def _result(self, batch: Batch, found) -> BatchResult:
        _dat, clans = self._maps()
        keys = batch.proteins
        cids = keys.column("content_id").to_pylist()
        digs = keys.column("seq_digest").to_pylist()
        dom_rows, term_rows = [], []
        d_state, c_state = [], []
        for q in range(len(batch)):
            rows = []
            for (acc, name, desc), h, d, c_ev in found[q]:
                a = d.alignment
                rows.append(
                    {
                        "content_id": cids[q],
                        "seq_digest": digs[q],
                        "feature_set": "pfam.domains",
                        "database": "pfam",
                        "accession": acc,
                        "name": name,
                        "description": desc,
                        "env_start": d.env_from - 1,
                        "env_end": d.env_to,
                        "ali_start": a.target_from - 1,
                        "ali_end": a.target_to,
                        "hmm_start": a.hmm_from - 1,
                        "hmm_end": a.hmm_to,
                        "model_length": a.hmm_length,
                        "bits": d.score,
                        "bias": d.bias,
                        "i_evalue": d.pvalue * self.Z,
                        "c_evalue": c_ev,
                        "hit_bits": h.score,
                        "hit_evalue": h.pvalue * self.Z,
                    }
                )
            rows.sort(key=lambda r: (r["env_start"], r["accession"], r["ali_start"]))
            for rank, r in enumerate(rows):
                r["rank"] = rank
            dom_rows += rows
            d_state.append(HIT if rows else NO_HIT)
            seen = {}
            for r in rows:
                clan = clans.get(r["accession"].split(".")[0])
                if clan is not None and clan[0] not in seen:
                    seen[clan[0]] = clan[1]
            for term, label in sorted(seen.items()):
                term_rows.append(
                    {
                        "content_id": cids[q],
                        "seq_digest": digs[q],
                        "feature_set": "pfam.clans",
                        "namespace": "pfam_clan",
                        "term": term,
                        "label": label,
                        "source": "Pfam-A.clans.tsv",
                        "evidence": None,
                    }
                )
            c_state.append(HIT if seen else NO_HIT)
        status = pa.concat_tables(
            [
                statuses(batch, "pfam.domains", d_state),
                statuses(batch, "pfam.clans", c_state),
            ]
        )
        return BatchResult(
            status,
            {
                "domains": pa.Table.from_pylist(dom_rows, schema=RESULT_SCHEMAS["domains"]),
                "terms": pa.Table.from_pylist(term_rows, schema=RESULT_SCHEMAS["terms"]),
            },
        )

    # ── the summary ────────────────────────────────────────────────────

    @classmethod
    def summary_columns(cls, identity: Mapping[str, Any]) -> tuple[SummaryColumn, ...]:
        return (
            SummaryColumn(
                "pfam.domains", "pfam_n", "int64", "count",
                "domains after clan competition (pfam_scan's rule)",
            ),
            SummaryColumn(
                "pfam.domains", "pfam_architecture", "string", "category",
                "family names after clan competition, along the protein, comma-separated",
            ),
            SummaryColumn(
                "pfam.domains", "pfam_n_all", "int64", "count",
                "domains above the gathering thresholds, before clan competition",
            ),
            SummaryColumn(
                "pfam.clans", "pfam_clans_n", "int64", "count", "distinct clans of its domains"
            ),
        )  # fmt: skip

    @classmethod
    def feature_summary(cls, ctx: SummaryContext) -> pa.Table:
        dat = read_dat(ctx.auxiliary(DAT))
        doms = ctx.rows["pfam.domains"]
        kept = compete(doms, dat)
        per_all = _count(doms)
        per_kept = _count(kept)
        arch = _architecture(kept)
        clans_n = _count(ctx.rows["pfam.clans"])
        hit_d = _hit_keys(ctx.states, "pfam.domains")
        hit_c = _hit_keys(ctx.states, "pfam.clans")
        cid = ctx.keys.column("content_id").to_pylist()
        dg = ctx.keys.column("seq_digest").to_pylist()
        n, a, n_all, cn = [], [], [], []
        for k in zip(cid, dg):
            if k in hit_d:
                n.append(per_kept.get(k, 0))
                a.append(arch.get(k, ""))
                n_all.append(per_all.get(k, 0))
            else:
                n.append(None)
                a.append(None)
                n_all.append(None)
            cn.append(clans_n.get(k, 0) if k in hit_c else None)
        return pa.table(
            {
                "content_id": ctx.keys.column("content_id"),
                "seq_digest": ctx.keys.column("seq_digest"),
                "pfam_n": pa.array(n, pa.int64()),
                "pfam_architecture": pa.array(a, pa.string()),
                "pfam_n_all": pa.array(n_all, pa.int64()),
                "pfam_clans_n": pa.array(cn, pa.int64()),
            }
        )


def _hmmer_version() -> str:
    """The HMMER pyhmmer is built on, as the header of an HMM it writes
    names it (``HMMER3/f [3.4 | Aug 2023]`` → ``3.4``); pyhmmer exposes no
    attribute for it."""
    import io

    from pyhmmer import easel, plan7

    buf = io.BytesIO()
    plan7.HMM(easel.Alphabet.amino(), 1, "x").write(buf)
    head = buf.getvalue().splitlines()[0].decode()
    m = re.search(r"\[([^ |\]]+)", head)
    return m.group(1) if m else head


def _model_of(obj) -> tuple[str, str, str | None]:
    """A model's accession, name and description (an hmmscan hit, or the
    query of an hmmsearch)."""
    return _text(obj.accession), _text(obj.name), _text(obj.description) or None


def _text(v: Any) -> str:
    if v is None:
        return ""
    return v.decode() if isinstance(v, bytes) else str(v)


def _keys(t: pa.Table) -> Iterable[tuple]:
    return zip(t.column("content_id").to_pylist(), t.column("seq_digest").to_pylist())


def _count(t: pa.Table) -> dict[tuple, int]:
    out: dict[tuple, int] = {}
    for k in _keys(t):
        out[k] = out.get(k, 0) + 1
    return out


def _architecture(t: pa.Table) -> dict[tuple, str]:
    if not t.num_rows:
        return {}
    t = t.sort_by([("content_id", "ascending"), ("seq_digest", "ascending"), ("rank", "ascending")])
    out: dict[tuple, list[str]] = {}
    for k, name in zip(_keys(t), t.column("name").to_pylist()):
        out.setdefault(k, []).append(name)
    return {k: ",".join(v) for k, v in out.items()}


def _hit_keys(states: pa.Table, fs: str) -> set[tuple]:
    st = states.filter(
        pc.and_(pc.equal(states.column("feature_set"), fs), pc.equal(states.column("state"), HIT))
    )
    return set(_keys(st))
