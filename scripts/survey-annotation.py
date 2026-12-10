"""Survey the annotation tools the engine's adapters wrap, into the repo.

Runs mmseqs2 and metapredict (PR2), and pyhmmer against Pfam and
eggNOG-mapper (PR3.0 P0, the field mapping in
``docs/plans/annotation-field-mapping.md``), on ``constellation/data/_raw/
annotation/fixture_proteins.fasta`` (proteins of known features, em_261116
proteins, and edge cases: ``X``, ``U``, a terminal ``*``, lower case,
length 1, the longest) and writes what each tool says and does::

    constellation/data/_raw/annotation/mmseqs2/<version>/
        help/<module>.txt          ``mmseqs <module> -h``
        outputs/createdb.fasta     the fixture as mmseqs stores it
        outputs/self_search.tsv    the fixture searched against itself
        survey.json                versions, commands, edge cases
    constellation/data/_raw/annotation/metapredict/<version>/
        outputs/disorder.json      per protein: scores, regions, or the error
        survey.json                versions, calls, edge cases
    constellation/data/_raw/annotation/pyhmmer/<version>/
        outputs/hmmscan.json       every field, each protein against Pfam
        outputs/hmmsearch.json     Pfam's hits against the fixture, whole
                                   and protein by protein
        outputs/pfam-<release>-subset.hmm.gz   the models that hit (CC0)
        survey.json                release, edge cases, what the batch moves
    constellation/data/_raw/annotation/eggnog-mapper/<version>/
        help/emapper.txt           ``emapper.py -h``
        outputs/<run>.emapper.*    its three files, for its own test
                                   queries and for the fixture
        survey.json                versions, columns, edge cases

so the adapters' parsers and edge-case rules are tested without the tools.
Needs ``mmseqs`` (``constellation doctor``) and ``metapredict`` (v3) in the
env; pyhmmer in the env and a Pfam release (``--pfam-dir``: Pfam-A.hmm.gz,
relnotes.txt, Pfam-A.clans.tsv.gz from the EBI FTP's ``current_release``);
eggNOG-mapper in an environment of its own (``--emapper-prefix``) and its
source's ``tests/fixtures`` at the same tag (``--emapper-fixtures``, with
``--emapper-commit``). A tool whose inputs are not given is not surveyed.
Re-run when a version changes, then read the diff::

    python scripts/survey-annotation.py --pfam-dir DIR \
        --emapper-prefix PREFIX --emapper-fixtures DIR --emapper-commit SHA
    git diff constellation/data/_raw/annotation

Run from the project root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

RAW = Path("constellation/data/_raw/annotation")
FIXTURE = RAW / "fixture_proteins.fasta"

#: The modules PR2's homology adapter calls, and the one-call form beside them.
MMSEQS_MODULES = ("createdb", "createindex", "search", "convertalis", "easy-search")
#: convertalis columns and search settings: the homology adapter's own
#: (``annotation.homology``), so its parser is tested on this output.
from constellation.annotation.homology import CONVERTALIS_FORMAT  # noqa: E402

MMSEQS_FORMAT = ",".join(CONVERTALIS_FORMAT)
SEARCH_ARGS = ("-s", "7.5", "-e", "0.001", "-a")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records, header, chunks = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = line[1:], []
        elif line.strip():
            chunks.append(line.strip())
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def machine_free(text: str) -> str:
    """Help text without what depends on the machine that ran it: the
    thread count it defaults to, and trailing spaces."""
    text = re.sub(r"(--threads INT\s+.*?\[)\d+(\])", r"\g<1>N\2", text)
    return "\n".join(line.rstrip() for line in text.splitlines()).strip() + "\n"


def survey_mmseqs(records: list[tuple[str, str]]) -> dict:
    import constellation.thirdparty.mmseqs2  # noqa: F401  (registers the tool)
    from constellation.thirdparty.registry import find

    handle = find("mmseqs2")
    exe = Path(handle.path)
    version = (run([str(exe), "version"]).stdout or "").strip()
    out = RAW / "mmseqs2" / version
    (out / "help").mkdir(parents=True, exist_ok=True)
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    (out / "help" / "mmseqs.txt").write_text(machine_free(run([str(exe), "-h"]).stdout))
    for module in MMSEQS_MODULES:
        res = run([str(exe), module, "-h"])
        (out / "help" / f"{module}.txt").write_text(
            machine_free(res.stdout + res.stderr)
        )

    commands = []
    with tempfile.TemporaryDirectory(prefix="survey-mmseqs-") as tmp:
        tmp = Path(tmp)
        fasta = tmp / "fixture.fasta"
        # Named by position: the headers hold spaces, and mmseqs keys on the
        # first word.
        fasta.write_text(
            "".join(f">q{i}\n{s}\n" for i, (_, s) in enumerate(records))
        )

        def mm(*args: str) -> subprocess.CompletedProcess:
            cmd = [str(exe), *args]
            res = run(cmd)
            commands.append(
                {
                    "args": [a.replace(str(tmp), "$TMP") for a in args],
                    "exit": res.returncode,
                }
            )
            if res.returncode != 0:
                raise SystemExit(f"mmseqs {args[0]} failed:\n{res.stderr[-2000:]}")
            return res

        mm("createdb", str(fasta), str(tmp / "db"), "--dbtype", "1")
        mm("convert2fasta", str(tmp / "db"), str(tmp / "db.fasta"))
        stored = read_fasta(tmp / "db.fasta")
        (out / "outputs" / "createdb.fasta").write_text(
            "".join(f">{h}\n{s}\n" for h, s in stored)
        )
        mm("createindex", str(tmp / "db"), str(tmp / "idx"), "--threads", "1")
        mm(
            "search",
            str(tmp / "db"),
            str(tmp / "db"),
            str(tmp / "aln"),
            str(tmp / "srch"),
            "--threads",
            "1",
            *SEARCH_ARGS,
        )
        mm(
            "convertalis",
            str(tmp / "db"),
            str(tmp / "db"),
            str(tmp / "aln"),
            str(tmp / "aln.tsv"),
            "--format-output",
            MMSEQS_FORMAT,
            "--threads",
            "1",
        )
        # mmseqs's own order (the adapter ranks by it), no header.
        rows = [line.split("\t") for line in (tmp / "aln.tsv").read_text().splitlines()]
        (out / "outputs" / "self_search.tsv").write_text(
            "".join("\t".join(r) + "\n" for r in rows)
        )

    stored_by_name = dict(stored)
    edge = {}
    for i, (header, seq) in enumerate(records):
        name = f"q{i}"
        got = stored_by_name.get(name)
        hits = [r for r in rows if r[0] == name]
        edge[name] = {
            "header": header,
            "length": len(seq),
            "stored": "absent" if got is None else ("same" if got == seq else got),
            "self_hit": any(r[1] == name for r in hits),
            "n_hits": len(hits),
        }
    survey = {
        "tool": "mmseqs2",
        "version": version,
        "executable_sha256": sha256(exe),
        "source": str(handle.source),
        "fixture_sha256": sha256(FIXTURE),
        "format_output": MMSEQS_FORMAT,
        "search_args": list(SEARCH_ARGS),
        "commands": commands,
        "proteins": edge,
        "platform": platform.platform(),
    }
    (out / "survey.json").write_text(json.dumps(survey, indent=1) + "\n")
    return survey


def survey_metapredict(records: list[tuple[str, str]]) -> dict:
    import metapredict as meta
    import torch

    version = metadata.version("metapredict")
    out = RAW / "metapredict" / version
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    results = {}
    for i, (header, seq) in enumerate(records):
        name = f"q{i}"
        entry: dict = {"header": header, "length": len(seq)}
        try:
            scores = [float(x) for x in meta.predict_disorder(seq)]
            again = [float(x) for x in meta.predict_disorder(seq)]
            domains = meta.predict_disorder_domains(seq)
            entry.update(
                {
                    "n_scores": len(scores),
                    "scores": [round(x, 4) for x in scores],
                    "repeatable": scores == again,
                    "fraction_disordered": round(
                        sum(x >= 0.5 for x in scores) / max(1, len(scores)), 4
                    ),
                    "disordered_domains": [
                        [int(a), int(b)]
                        for a, b in domains.disordered_domain_boundaries
                    ],
                    "folded_domains": [
                        [int(a), int(b)] for a, b in domains.folded_domain_boundaries
                    ],
                }
            )
        except Exception as exc:  # the survey records what the tool does
            entry["error"] = {"type": type(exc).__name__, "message": str(exc)[:400]}
        results[name] = entry
    (out / "outputs" / "disorder.json").write_text(json.dumps(results, indent=1) + "\n")
    survey = {
        "tool": "metapredict",
        "version": version,
        "torch": torch.__version__.split("+")[0],
        "calls": ["predict_disorder(seq)", "predict_disorder_domains(seq)"],
        "threshold": 0.5,
        "fixture_sha256": sha256(FIXTURE),
        "proteins": {
            k: {
                "header": v["header"],
                "length": v["length"],
                "outcome": "error" if "error" in v else "scored",
                **({"error": v["error"]} if "error" in v else {}),
                **(
                    {}
                    if "error" in v
                    else {
                        "n_scores": v["n_scores"],
                        "repeatable": v["repeatable"],
                        "fraction_disordered": v["fraction_disordered"],
                    }
                ),
            }
            for k, v in results.items()
        },
    }
    (out / "survey.json").write_text(json.dumps(survey, indent=1) + "\n")
    return survey


# ── pyhmmer against Pfam ───────────────────────────────────────────────

#: Every field pyhmmer gives a hit, a domain and a domain's alignment that
#: the ``domains`` shape could hold (PR3.0 P0's field mapping reads these).
HIT_FIELDS = ("name", "accession", "description", "length", "score", "bias",
              "evalue", "pvalue", "included", "reported")
DOMAIN_FIELDS = ("env_from", "env_to", "score", "bias", "correction",
                 "envelope_score", "c_evalue", "i_evalue", "pvalue",
                 "included", "reported")
ALIGNMENT_FIELDS = ("hmm_name", "hmm_accession", "hmm_from", "hmm_to",
                    "hmm_length", "target_name", "target_from", "target_to",
                    "target_length")


def _plain(value):
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, float):
        return float(f"{value:.6g}")
    return value


def _top_hits(hits, *, per: str) -> dict:
    """One ``TopHits`` as plain data: its search sizes and every reported
    hit with its domains. ``per`` names what a hit is (``model`` under
    hmmscan, ``sequence`` under hmmsearch)."""
    out = {
        "query": _plain(hits.query.name),
        "Z": _plain(hits.Z),
        "domZ": _plain(hits.domZ),
        "hits": [],
    }
    for hit in hits:
        if not hit.reported:
            continue
        h = {f: _plain(getattr(hit, f)) for f in HIT_FIELDS}
        h["domains"] = []
        for dom in hit.domains:
            if not dom.reported:
                continue
            d = {f: _plain(getattr(dom, f)) for f in DOMAIN_FIELDS}
            d["alignment"] = {
                f: _plain(getattr(dom.alignment, f)) for f in ALIGNMENT_FIELDS
            }
            h["domains"].append(d)
        out["hits"].append(h)
    out["per_hit"] = per
    return out


#: Proteins also scanned alone: calmodulin, and its copy with an X (each
#: is the other's near-duplicate in the batch).
SCAN_ALONE = ("q3", "q13")


def survey_pyhmmer(records: list[tuple[str, str]], pfam_dir: Path) -> dict:
    """pyhmmer 0.12 against a Pfam release in both orientations, on the
    fixture: what every field holds, which proteins it takes, and whether a
    domain's values depend on what else is in the batch."""
    import gzip
    import shutil

    import pyhmmer
    from pyhmmer.easel import Alphabet, TextSequence
    from pyhmmer.hmmer import hmmpress, hmmscan, hmmsearch
    from pyhmmer.plan7 import HMMFile

    relnotes = (pfam_dir / "relnotes.txt").read_text()
    m = re.search(r"RELEASE\s+(\S+)", relnotes)
    release = m.group(1) if m else "unknown"
    version = metadata.version("pyhmmer")
    out = RAW / "pyhmmer" / version
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    amino = Alphabet.amino()

    digital, proteins = [], {}
    for i, (header, seq) in enumerate(records):
        name = f"q{i}"
        entry: dict = {"header": header, "length": len(seq)}
        try:
            d = TextSequence(name=name.encode(), sequence=seq).digitize(amino)
            entry["digitized"] = "same" if len(d) == len(seq) else f"length {len(d)}"
            digital.append(d)
        except Exception as exc:  # the survey records what the tool does
            entry["error"] = {"type": type(exc).__name__, "message": str(exc)[:400]}
        proteins[name] = entry

    with tempfile.TemporaryDirectory(prefix="survey-pyhmmer-") as tmp:
        tmp = Path(tmp)
        hmm_path = tmp / "Pfam-A.hmm"
        with gzip.open(pfam_dir / "Pfam-A.hmm.gz", "rb") as src, open(hmm_path, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        with HMMFile(hmm_path) as f:
            n_models = hmmpress(f, hmm_path)

        # hmmscan's orientation: each protein against every model.
        with HMMFile(hmm_path) as f:
            scanned = [
                _top_hits(h, per="model")
                for h in hmmscan(digital, f.optimized_profiles(), cpus=1,
                                 bit_cutoffs="gathering")
            ]
        hit_models = sorted({h["accession"] for t in scanned for h in t["hits"]})
        # The same proteins scanned one at a time: under this orientation
        # nothing should move (Z is the models, domZ the protein's own).
        with HMMFile(hmm_path) as f:
            profiles = list(f.optimized_profiles())
        scanned_alone = {
            _plain(d.name): _top_hits(
                next(iter(hmmscan([d], profiles, cpus=1, bit_cutoffs="gathering"))),
                per="model",
            )
            for d in digital
            if _plain(d.name) in SCAN_ALONE
        }
        del profiles
        scan_moved = {
            q: [k for k in ("Z", "domZ", "hits") if t[k] != scanned_alone[q][k]]
            for t in scanned
            if (q := t["query"]) in scanned_alone
        }

        # The models that hit, kept as a CC0 subset so a test can rerun
        # pyhmmer on them without fetching Pfam.
        subset = []
        with HMMFile(hmm_path) as f:
            for hmm in f:
                if _plain(hmm.accession) in hit_models:
                    subset.append(hmm)
        # gzip with no name or time in its header: the same bytes each run.
        with open(out / "outputs" / f"pfam-{release}-subset.hmm.gz", "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as fh:
                for hmm in subset:
                    hmm.write(fh)

        # hmmsearch's orientation over the same subset, Z pinned to the
        # release's model count: whole fixture, then each protein alone.
        def search(seqs):
            return {
                _plain(t.query.accession): _top_hits(t, per="sequence")
                for t in hmmsearch(subset, seqs, cpus=1, bit_cutoffs="gathering",
                                   Z=n_models)
            }

        together = search(digital)
        alone = {_plain(d.name): search([d]) for d in digital}

    # Batch dependence: a domain's fields under hmmsearch, with the protein
    # alone against with the whole fixture.
    moved: dict[str, list] = {}
    for acc, t in together.items():
        for hit in t["hits"]:
            solo = alone[hit["name"]].get(acc, {"hits": []})
            solo_hit = next((h for h in solo["hits"] if h["name"] == hit["name"]), None)
            if solo_hit is None:
                continue
            for d_all, d_one in zip(hit["domains"], solo_hit["domains"]):
                diff = sorted(f for f in DOMAIN_FIELDS if d_all[f] != d_one[f])
                if diff:
                    moved.setdefault(f"{hit['name']} {acc}", []).append(
                        {f: [d_one[f], d_all[f]] for f in diff}
                    )

    (out / "outputs" / "hmmscan.json").write_text(json.dumps(scanned, indent=1) + "\n")
    (out / "outputs" / "hmmsearch.json").write_text(
        json.dumps({"together": together, "alone": alone}, indent=1) + "\n"
    )
    for t in scanned:
        p = proteins[t["query"]]
        p["models"] = [h["accession"] for h in t["hits"]]
        p["domZ"] = t["domZ"]
    survey = {
        "tool": "pyhmmer",
        "version": version,
        "hmmer": pyhmmer.__version__,
        "pfam_release": release,
        "pfam_files_sha256": {
            n: sha256(pfam_dir / n)
            for n in ("Pfam-A.hmm.gz", "Pfam-A.hmm.dat.gz", "Pfam-A.clans.tsv.gz",
                      "relnotes.txt")
            if (pfam_dir / n).exists()
        },
        "n_models": n_models,
        "bit_cutoffs": "gathering",
        "hmmscan": "every model per protein; Z = models, domZ = models significant for that protein",
        "hmmsearch": f"the {len(subset)} models that hit, Z pinned to {n_models}; domZ = significant sequences in the batch",
        "hmmscan_fields_moved_by_batch": scan_moved,
        "hmmsearch_fields_moved_by_batch": moved,
        "fixture_sha256": sha256(FIXTURE),
        "proteins": proteins,
        "platform": platform.platform(),
    }
    (out / "survey.json").write_text(json.dumps(survey, indent=1) + "\n")
    return survey


# ── eggNOG-mapper ──────────────────────────────────────────────────────

#: emapper's output files, by the suffix it gives them.
EMAPPER_OUTPUTS = ("annotations", "seed_orthologs", "hits")


def _machine_free_emapper(text: str, paths: dict[str, str]) -> str:
    """An emapper output without what depends on the run: its date line and
    the paths it was given (named by placeholder)."""
    lines = []
    for line in text.splitlines():
        if re.match(r"^## \w{3} \w{3} [ \d]\d \d\d:\d\d:\d\d \d{4}$", line):
            line = "## <date>"
        elif line.startswith("## Total time"):
            line = "## Total time (seconds): <seconds>"
        elif line.startswith("## Rate:"):
            line = "## Rate: <rate>"
        for path, name in paths.items():
            line = line.replace(path, name)
        line = re.sub(r"emappertmp_\w+", "emappertmp_<random>", line)
        lines.append(line)
    return "\n".join(lines) + "\n"


def survey_eggnog(records: list[tuple[str, str]], prefix: Path, fixtures: Path,
                  fixtures_commit: str) -> dict:
    """eggNOG-mapper (``-m diamond``) on its own test databases: its test
    queries (real annotations) and the fixture (how each edge case comes
    out). The databases are upstream's test fixtures, not eggNOG 5; the
    field mapping needs fields, not coverage."""
    prefix, fixtures = prefix.resolve(), fixtures.resolve()
    emapper = prefix / "bin" / "emapper.py"
    pybin = prefix / "bin" / "python"
    version = run([str(pybin), "-c",
                   "from eggnogmapper.version import __VERSION__, __DB_VERSION__;"
                   "print(__VERSION__, __DB_VERSION__)"]).stdout.split()
    diamond = run([str(prefix / "bin" / "diamond"), "version"]).stdout.strip()
    build = sorted(p.name for p in (prefix / "conda-meta").glob("eggnog-mapper-*.json"))
    out = RAW / "eggnog-mapper" / version[0]
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    (out / "help").mkdir(parents=True, exist_ok=True)
    # emapper runs `git describe` beside its own code, and `git rev-parse`
    # in its working directory, and reports whatever repository it finds:
    # installed under this one it called itself our tag. GIT_DIR=/dev/null
    # makes both fail, and it reports its own version.
    env = {"PATH": f"{prefix / 'bin'}:/usr/bin:/bin", "GIT_DIR": "/dev/null",
           "HOME": str(Path.home())}
    in_repo = run([str(emapper), "--version"],
                  env={k: v for k, v in env.items() if k != "GIT_DIR"},
                  cwd=str(Path.cwd())).stdout.strip()
    clean = run([str(emapper), "--version"], env=env, cwd="/").stdout.strip()

    def version_line(text: str) -> str:
        # The line naming the version, without its colour codes (the lines
        # before it complain that no eggNOG database is installed beside it).
        text = re.sub(r"\x1b\[[0-9;]*m", "", text)
        return next((ln for ln in text.splitlines() if ln.startswith("emapper")), text)

    in_repo, clean = version_line(in_repo), version_line(clean)
    # What it took for its version inside this repository changes with every
    # commit; the survey keeps only that it was not its own.
    in_repo = re.sub(
        rf"^emapper-(?!{re.escape(version[0])} )\S+",
        "emapper-<the enclosing repository's tag>",
        in_repo,
    )
    (out / "help" / "emapper.txt").write_text(
        machine_free(run([str(emapper), "-h"], env=env, cwd="/").stdout)
    )

    runs, files = {}, {}
    with tempfile.TemporaryDirectory(prefix="survey-emapper-") as tmp:
        tmp = Path(tmp)
        fasta = tmp / "fixture.fasta"
        fasta.write_text("".join(f">q{i}\n{s}\n" for i, (_, s) in enumerate(records)))
        paths = {str(fixtures): "$FIXTURES", str(tmp): "$TMP", str(prefix): "$PREFIX"}
        for label, queries in (("upstream", fixtures / "test_queries.fa"),
                               ("fixture", fasta)):
            cmd = [str(emapper), "-m", "diamond", "-i", str(queries),
                   "--data_dir", str(fixtures), "--output_dir", str(tmp),
                   "-o", label, "--cpu", "1", "--override"]
            res = run(cmd, env=env, cwd=str(tmp))
            runs[label] = {
                "args": [_machine_free_emapper(a, paths).strip() for a in cmd[1:]],
                "exit": res.returncode,
                "stderr_tail": _machine_free_emapper(res.stderr[-1500:], paths),
            }
            for suffix in EMAPPER_OUTPUTS:
                f = tmp / f"{label}.emapper.{suffix}"
                if f.exists():
                    text = _machine_free_emapper(f.read_text(), paths)
                    (out / "outputs" / f.name).write_text(text)
                    files[f.name] = [
                        line.split("\t") for line in text.splitlines()
                        if line and not line.startswith("##")
                    ]

    def rows(name):
        table = files.get(name, [])
        return [dict(zip(table[0], r)) for r in table[1:]] if table else []

    annotated = {r["#query"] for r in rows("fixture.emapper.annotations")}
    seeded = {r["#qseqid"] for r in rows("fixture.emapper.seed_orthologs")}
    survey = {
        "tool": "eggnog-mapper",
        "version": version[0],
        "expected_db_version": version[1],
        "conda_build": build,
        "diamond": diamond,
        "version_string": {"inside_this_repository": in_repo, "with_GIT_DIR_dev_null": clean},
        "databases": "upstream test fixtures (eggnog.db, eggnog_proteins.dmnd) of tag "
                     f"v{version[0]}, commit {fixtures_commit}",
        "databases_sha256": {n: sha256(fixtures / n)
                             for n in ("eggnog.db", "eggnog_proteins.dmnd",
                                       "eggnog.taxa.db", "test_queries.fa")},
        "runs": runs,
        "columns": {name: table[0] for name, table in files.items() if table},
        "fixture_sha256": sha256(FIXTURE),
        "proteins": {
            f"q{i}": {"header": h, "length": len(s),
                      "seed": f"q{i}" in seeded, "annotated": f"q{i}" in annotated}
            for i, (h, s) in enumerate(records)
        },
        "platform": platform.platform(),
    }
    (out / "survey.json").write_text(json.dumps(survey, indent=1) + "\n")
    return survey


def check_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """A survey asked for by ``--only`` must have its inputs, and eggNOG's
    prefix and fixtures come together: a run that cannot do what it was
    asked exits 2 before surveying anything, never 0 having skipped it
    (review of PR3.0, 2026-12-10)."""
    if args.only == "pyhmmer" and args.pfam_dir is None:
        parser.error("--only pyhmmer needs --pfam-dir")
    if args.only == "eggnog" and args.emapper_prefix is None:
        parser.error("--only eggnog needs --emapper-prefix and --emapper-fixtures")
    if (args.emapper_prefix is None) != (args.emapper_fixtures is None):
        parser.error("give --emapper-prefix and --emapper-fixtures together")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=("mmseqs2", "metapredict", "pyhmmer", "eggnog"))
    parser.add_argument("--pfam-dir", type=Path,
                        help="a Pfam release: Pfam-A.hmm.gz and relnotes.txt (pyhmmer)")
    parser.add_argument("--emapper-prefix", type=Path,
                        help="the eggNOG-mapper environment (eggnog)")
    parser.add_argument("--emapper-fixtures", type=Path,
                        help="tests/fixtures of eggNOG-mapper's source at its tag (eggnog)")
    parser.add_argument("--emapper-commit", default="unknown",
                        help="the commit those fixtures come from")
    args = parser.parse_args(argv)
    check_args(parser, args)
    records = read_fasta(FIXTURE)
    print(f"{len(records)} fixture proteins", file=sys.stderr)
    if args.only in (None, "mmseqs2"):
        s = survey_mmseqs(records)
        print(f"mmseqs2 {s['version']}: {len(s['proteins'])} proteins", file=sys.stderr)
    if args.only in (None, "metapredict"):
        s = survey_metapredict(records)
        print(
            f"metapredict {s['version']}: {len(s['proteins'])} proteins",
            file=sys.stderr,
        )
    if args.only in (None, "pyhmmer"):
        if args.pfam_dir is None:
            print("pyhmmer: not surveyed (no --pfam-dir)", file=sys.stderr)
        else:
            s = survey_pyhmmer(records, args.pfam_dir)
            print(f"pyhmmer {s['version']} on Pfam {s['pfam_release']}", file=sys.stderr)
    if args.only in (None, "eggnog"):
        if args.emapper_prefix is None:
            print("eggnog-mapper: not surveyed (no --emapper-prefix)", file=sys.stderr)
        else:
            s = survey_eggnog(records, args.emapper_prefix, args.emapper_fixtures,
                              args.emapper_commit)
            print(f"eggnog-mapper {s['version']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
