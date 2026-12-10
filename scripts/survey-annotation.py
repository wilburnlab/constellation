"""Survey the annotation tools PR2's adapters wrap, into the repo.

Runs mmseqs2 and metapredict on ``constellation/data/_raw/annotation/
fixture_proteins.fasta`` (proteins of known features, em_261116 proteins,
and edge cases: ``X``, ``U``, a terminal ``*``, lower case, length 1, the
longest) and writes what each tool says and does::

    constellation/data/_raw/annotation/mmseqs2/<version>/
        help/<module>.txt          ``mmseqs <module> -h``
        outputs/createdb.fasta     the fixture as mmseqs stores it
        outputs/self_search.tsv    the fixture searched against itself
        survey.json                versions, commands, edge cases
    constellation/data/_raw/annotation/metapredict/<version>/
        outputs/disorder.json      per protein: scores, regions, or the error
        survey.json                versions, calls, edge cases

so the adapters' parsers and edge-case rules are tested without the tools.
Needs ``mmseqs`` (``constellation doctor``) and ``metapredict`` (v3) in the
env. Re-run when either version changes, then read the diff::

    python scripts/survey-annotation.py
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=("mmseqs2", "metapredict"))
    args = parser.parse_args()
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
