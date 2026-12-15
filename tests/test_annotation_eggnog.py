"""``eggnog``: eggNOG-mapper 2.1.15's outputs as feature sets (PR3a P4,
plan §5), its runner, and the database's unpacking (the data itself is
not fetched here)."""

from __future__ import annotations

import gzip
import io
import os
import signal
import stat
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pyarrow as pa
import pytest

from constellation.annotation.base import Batch, check_batch_result
from constellation.annotation.eggnog import (
    FEATURE_SETS,
    SETTINGS,
    Eggnog,
    parse_outputs,
    result_of,
    rows_of,
)
from constellation.annotation.keys import protein_keys
from constellation.annotation.schemas import HIT, NO_HIT

RAW = Path(__file__).resolve().parents[1] / "constellation" / "data" / "_raw" / "annotation"
OUT = RAW / "eggnog-mapper" / "2.1.15" / "outputs"


def _fixture() -> list[str]:
    seqs, cur = [], None
    for line in (RAW / "fixture_proteins.fasta").read_text().splitlines():
        if line.startswith(">"):
            cur = []
            seqs.append(cur)
        elif cur is not None:
            cur.append(line.strip())
    return ["".join(s) for s in seqs]


def _keys(n: int) -> pa.Table:
    return protein_keys([f"M{'A' * (i + 1)}K" for i in range(n)])


def _by(rows, fs):
    return [r for r in rows if r["feature_set"] == fs]


# ── parsing the captured outputs ───────────────────────────────────────


def test_the_upstream_outputs_parse_to_the_hand_written_rows():
    names = ["1000565.METUNv1_03812", "362663.ECP_0061"]
    seeds, ann = parse_outputs(
        OUT / "upstream.emapper.seed_orthologs",
        OUT / "upstream.emapper.annotations",
        index={n: i for i, n in enumerate(names)},
    )
    keys = _keys(2)
    states, scalars, terms = rows_of(keys, seeds, ann)
    assert states == {fs.name: [HIT, HIT] for fs in FEATURE_SETS}

    ychf = {r["feature"]: r for r in scalars if r["content_id"] == keys["content_id"][0].as_py()}
    assert ychf["seed_ortholog"]["text"] == "1000565.METUNv1_03812"
    assert ychf["seed_evalue"]["value"] == 9.1e-262
    assert ychf["seed_bits"]["value"] == 708.0
    assert ychf["seed_identity"]["value"] == 1.0
    assert (ychf["seed_q_cov"]["value"], ychf["seed_t_cov"]["value"]) == (1.0, 1.0)
    assert (ychf["seed_q_start"]["value"], ychf["seed_q_end"]["value"]) == (0.0, 363.0)
    assert (ychf["seed_t_start"]["value"], ychf["seed_t_end"]["value"]) == (0.0, 363.0)
    assert ychf["preferred_name"]["text"] == "ychF"
    assert ychf["max_annot_lvl"]["text"] == "206389|Rhodocyclales"
    assert ychf["og_deepest"]["text"] == "2KUD2@206389"
    assert ychf["description"]["text"].startswith("ATPase that binds")

    mine = [t for t in terms if t["content_id"] == keys["content_id"][0].as_py()]
    got = sorted((t["feature_set"], t["namespace"], t["term"], t["label"], t["source"]) for t in mine)
    assert got == sorted(
        [
            ("eggnog.og", "eggNOG_OG", "COG0012@1", "root", "eggNOG_OGs"),
            ("eggnog.og", "eggNOG_OG", "COG0012@2", "Bacteria", "eggNOG_OGs"),
            ("eggnog.og", "eggNOG_OG", "1MVM4@1224", "Proteobacteria", "eggNOG_OGs"),
            ("eggnog.og", "eggNOG_OG", "2VJ1W@28216", "Betaproteobacteria", "eggNOG_OGs"),
            ("eggnog.og", "eggNOG_OG", "2KUD2@206389", "Rhodocyclales", "eggNOG_OGs"),
            ("eggnog.og", "COG_category", "J", None, "COG_category"),
            ("eggnog.function", "KEGG_ko", "K06942", None, "KEGG_ko"),
            ("eggnog.function", "BRITE", "ko00000", None, "BRITE"),
            ("eggnog.function", "BRITE", "ko03009", None, "BRITE"),
            ("eggnog.function", "Pfam_name", "MMR_HSR1", None, "PFAMs"),
            ("eggnog.function", "Pfam_name", "YchF-GTPase_C", None, "PFAMs"),
        ]
    )
    assert all(t["evidence"] is None for t in terms)
    # polB: 63 GO terms, one EC.
    polb = [t for t in terms if t["content_id"] == keys["content_id"][1].as_py()]
    assert sum(t["namespace"] == "GO" for t in polb) == 62
    assert [t["term"] for t in polb if t["namespace"] == "EC"] == ["2.7.7.7"]
    # "-" is never a row.
    assert not any(r.get("text") == "-" or r.get("term") == "-" for r in scalars + terms)


def test_a_seed_without_annotations_is_a_seed_hit_and_nothing_else():
    """The survey's HRas (q4, and q15 beside it): seeded to a mosquito
    protein the test database has no annotation for."""
    seeds, ann = parse_outputs(
        OUT / "fixture.emapper.seed_orthologs", OUT / "fixture.emapper.annotations"
    )
    assert set(seeds) == {4, 15} and ann == {}
    states, scalars, terms = rows_of(_keys(17), seeds, ann)
    for i in range(17):
        want_seed = HIT if i in (4, 15) else NO_HIT
        assert states["eggnog.seed"][i] == want_seed
        for fs in ("eggnog.og", "eggnog.function", "eggnog.name"):
            assert states[fs][i] == NO_HIT
    assert terms == []
    assert {r["feature"] for r in scalars} == set(FEATURE_SETS[0].features)
    q4 = {r["feature"]: r for r in _by(scalars, "eggnog.seed")[:10]}
    assert q4["seed_ortholog"]["text"] == "7176.CPIJ005169-PA"
    assert q4["seed_identity"]["value"] == pytest.approx(0.35)
    assert (q4["seed_q_start"]["value"], q4["seed_q_end"]["value"]) == (41.0, 163.0)


def test_a_set_of_dashes_is_no_hit():
    keys = _keys(1)
    seed = {
        0: dict(
            qseqid="q0", sseqid="1.x", evalue="1e-5", bitscore="50", qstart="1", qend="9",
            sstart="1", send="9", pident="50", qcov="90", scov="80",
        )
    }  # fmt: skip
    ann = {0: {c: "-" for c in ("eggNOG_OGs", "max_annot_lvl", "COG_category", "Description",
                                 "Preferred_name", "GOs", "EC", "KEGG_ko", "KEGG_Pathway",
                                 "KEGG_Module", "KEGG_Reaction", "KEGG_rclass", "BRITE",
                                 "KEGG_TC", "CAZy", "BiGG_Reaction", "PFAMs")}}  # fmt: skip
    states, scalars, terms = rows_of(keys, seed, ann)
    assert states["eggnog.seed"] == [HIT]
    assert states["eggnog.og"] == states["eggnog.function"] == states["eggnog.name"] == [NO_HIT]
    assert terms == [] and {r["feature_set"] for r in scalars} == {"eggnog.seed"}


def test_results_pass_the_contract():
    names = ["1000565.METUNv1_03812", "362663.ECP_0061"]
    seeds, ann = parse_outputs(
        OUT / "upstream.emapper.seed_orthologs",
        OUT / "upstream.emapper.annotations",
        index={n: i for i, n in enumerate(names)},
    )
    batch = Batch("b", _keys(2))
    check_batch_result(Eggnog(), batch, result_of(batch, seeds, ann))


def test_the_summary_keeps_its_contract():
    from constellation.annotation.summary import SummaryContext, run_summary

    names = ["1000565.METUNv1_03812", "362663.ECP_0061"]
    seeds, ann = parse_outputs(
        OUT / "upstream.emapper.seed_orthologs",
        OUT / "upstream.emapper.annotations",
        index={n: i for i, n in enumerate(names)},
    )
    seeds[2] = dict(seeds[0], qseqid="x")  # a third protein: a seed, no annotation
    keys = _keys(4)  # and a fourth with nothing
    batch = Batch("b", keys)
    res = result_of(batch, seeds, ann)
    rows = {
        fs.name: res.results[fs.shape].filter(
            pa.compute.equal(res.results[fs.shape].column("feature_set"), fs.name)
        )
        for fs in FEATURE_SETS
    }
    ctx = SummaryContext({}, keys.select(["content_id", "seq_digest"]), res.status, rows)
    table, _cols = run_summary(Eggnog, ctx)
    t = table.to_pylist()
    assert t[0]["preferred_name"] == "ychF" and t[0]["cog_category"] == "J"
    assert t[0]["og_deepest"] == "2KUD2@206389" and t[0]["eggNOG_OG_n"] == 5
    assert t[0]["KEGG_ko_n"] == 1 and t[0]["GO_n"] == 0 and t[0]["Pfam_name_n"] == 2
    assert t[1]["GO_n"] == 62
    assert t[2]["seed_ortholog"] == "1000565.METUNv1_03812" and t[2]["preferred_name"] is None
    assert t[2]["GO_n"] is None  # function not hit
    assert all(v is None for k, v in t[3].items() if k not in ("content_id", "seq_digest"))


def test_the_summary_follows_the_keys_not_the_rows():
    """Each summary row is its key's, whatever order the keys come in, and a
    protein the keys leave out (out of scope) adds nothing: the summary is
    computed by joins (P6), not by position."""
    from constellation.annotation.summary import SummaryContext, run_summary

    names = ["1000565.METUNv1_03812", "362663.ECP_0061"]
    seeds, ann = parse_outputs(
        OUT / "upstream.emapper.seed_orthologs",
        OUT / "upstream.emapper.annotations",
        index={n: i for i, n in enumerate(names)},
    )
    keys = _keys(2)
    batch = Batch("b", keys)
    res = result_of(batch, seeds, ann)
    rows = {
        fs.name: res.results[fs.shape].filter(
            pa.compute.equal(res.results[fs.shape].column("feature_set"), fs.name)
        )
        for fs in FEATURE_SETS
    }
    k = keys.select(["content_id", "seq_digest"])
    whole, _ = run_summary(Eggnog, SummaryContext({}, k, res.status, rows))
    flipped, _ = run_summary(Eggnog, SummaryContext({}, k.take([1, 0]), res.status, rows))
    assert flipped.to_pylist() == whole.take([1, 0]).to_pylist()
    alone, _ = run_summary(Eggnog, SummaryContext({}, k.take([1]), res.status, rows))
    assert alone.to_pylist() == whole.take([1]).to_pylist()
    assert alone.column("GO_n").to_pylist() == [62]


# ── the runner, with a fake eggNOG-mapper ──────────────────────────────

_FAKE_PYTHON = r"""#!/usr/bin/env bash
if [ "$1" = "-c" ]; then
  if [ "$GIT_DIR" = "/dev/null" ]; then echo "2.1.15"; else echo "emapper-v0.0.1a1-616-WRONG"; fi
  exit 0
fi
shift  # emapper.py
argv="$*"
out=""; name=""; data=""; inp=""
while [ $# -gt 0 ]; do
  case "$1" in
    --output_dir) out="$2"; shift 2;; -o) name="$2"; shift 2;;
    --data_dir) data="$2"; shift 2;; -i) inp="$2"; shift 2;; *) shift;;
  esac
done
echo "$argv GIT_DIR=$GIT_DIR" > "$out/../argv.txt"
if [ -n "$FAKE_EMAPPER_PIDFILE" ]; then
  if [ -n "$FAKE_EMAPPER_STUBBORN" ]; then trap '' TERM; fi
  diamond blastp &
  echo "$$ $!" > "$FAKE_EMAPPER_PIDFILE"
  wait
  exit 0
fi
# As emapper does, the paths are read from its own working directory.
[ -d "$data" ] || { echo "no data directory $data" >&2; exit 3; }
[ -f "$inp" ] || { echo "no input $inp" >&2; exit 3; }
mode="$FAKE_EMAPPER_WRITE"
if [ -n "$FAKE_EMAPPER_ONCE" ] && [ ! -e "$FAKE_EMAPPER_ONCE" ]; then
  touch "$FAKE_EMAPPER_ONCE"; mode=none   # the first run exits 0 having written nothing
fi
seed="$out/$name.emapper.seed_orthologs"; ann="$out/$name.emapper.annotations"
case "$mode" in
  none) ;;
  seed) cp "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.seed_orthologs" "$seed" ;;
  annotations) cp "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.annotations" "$ann" ;;
  empty)
    grep -E '^#(qseqid|query)' "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.seed_orthologs" > "$seed"
    echo "## 0 queries scanned" >> "$seed"
    grep -E '^#(qseqid|query)' "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.annotations" > "$ann"
    echo "## 0 queries scanned" >> "$ann" ;;
  cut)
    grep -v "queries scanned" "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.seed_orthologs" > "$seed"
    cp "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.annotations" "$ann" ;;
  *)
    cp "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.seed_orthologs" "$seed"
    cp "$FAKE_EMAPPER_OUTPUTS/fixture.emapper.annotations" "$ann" ;;
esac
"""

_FAKE_DIAMOND = r"""#!/usr/bin/env bash
if [ "$1" = "version" ]; then echo "diamond version 2.0.15"; exit 0; fi
if [ -n "$FAKE_EMAPPER_STUBBORN" ]; then trap '' TERM; fi
sleep 300 & wait
"""


def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "emapper"
    (home / "bin").mkdir(parents=True)
    _exe(home / "bin" / "python", _FAKE_PYTHON)
    _exe(home / "bin" / "diamond", _FAKE_DIAMOND)
    (home / "bin" / "emapper.py").write_text("# fake\n")
    monkeypatch.setenv("CONSTELLATION_EGGNOG_MAPPER_HOME", str(home))
    monkeypatch.setenv("FAKE_EMAPPER_OUTPUTS", str(OUT))
    return home


class _Db:
    def __init__(self, d: Path):
        self.dir = d
        self.release = "5.0.2"
        self.meta = {"attribution": "eggNOG"}
        (d / "data").mkdir(parents=True)
        for f in ("eggnog.db", "eggnog_proteins.dmnd", "eggnog.taxa.db", "eggnog.taxa.db.traverse.pkl"):
            (d / "data" / f).write_text(f)

    def identity(self):
        return {"database": "eggnog", "release": "5.0.2", "files": []}


def test_the_version_is_read_with_git_dir_dev_null(fake_home):
    from constellation.thirdparty.eggnog_mapper import emapper_identity

    ident = emapper_identity()
    assert ident["version"] == "2.1.15" and ident["diamond"] == "2.0.15"


def test_a_run_writes_its_settings_and_reads_its_outputs(fake_home, tmp_path):
    # A batch lists each protein once; the survey's fixture repeats three
    # in canonical form (q9 is q5, q14 is q0, q15 is q4), so those are
    # made distinct here (the fake's outputs still seed q4 and q15).
    fx = _fixture()
    for i in (9, 14, 15):
        fx[i] = "M" + "W" * i + "K"
    batch = Batch("b", protein_keys(fx))
    eg = Eggnog(database=_Db(tmp_path / "db"), cpus=2)
    ident = eg.identity()
    assert ident["emapper"] == "2.1.15" and ident["settings"] == SETTINGS
    work = tmp_path / "work"
    work.mkdir()
    res = check_batch_result(eg, batch, eg.run(batch, work))
    st = {
        (r["content_id"], r["feature_set"]): r["state"] for r in res.status.to_pylist()
    }
    cids = batch.proteins.column("content_id").to_pylist()
    assert st[(cids[4], "eggnog.seed")] == HIT and st[(cids[0], "eggnog.seed")] == NO_HIT
    argv = (work / "argv.txt").read_text()
    assert "--dmnd_algo 0" in argv and "--sensmode sensitive" in argv
    assert "--dbmem" not in argv and "GIT_DIR=/dev/null" in argv


def test_relative_paths_name_the_same_files_in_emapper(fake_home, tmp_path, monkeypatch):
    """A relative databases root and work directory are made absolute
    before emapper changes directory (review of PR3a, 2026-12-13)."""
    monkeypatch.chdir(tmp_path)
    batch = Batch("b", protein_keys(_distinct_fixture()))
    eg = Eggnog(database=_Db(Path("db") / "eggnog"), cpus=1)
    work = Path("work")
    work.mkdir()
    res = check_batch_result(eg, batch, eg.run(batch, work))
    assert HIT in res.status.column("state").to_pylist()
    argv = (tmp_path / "work" / "argv.txt").read_text().split()
    data = argv[argv.index("--data_dir") + 1]
    assert data == str(tmp_path / "db" / "eggnog" / "data")


def _distinct_fixture() -> list[str]:
    fx = _fixture()
    for i in (9, 14, 15):
        fx[i] = "M" + "W" * i + "K"
    return fx


@pytest.mark.parametrize("mode", ["none", "seed", "annotations", "cut"])
def test_an_output_missing_or_cut_short_fails_the_batch(fake_home, tmp_path, monkeypatch, mode):
    """emapper exiting 0 without both whole outputs is a failed batch,
    never proteins without hits (review of PR3a, 2026-12-12)."""
    from constellation.annotation.eggnog import EmapperOutputError

    monkeypatch.setenv("FAKE_EMAPPER_WRITE", mode)
    batch = Batch("b", protein_keys(_distinct_fixture()))
    eg = Eggnog(database=_Db(tmp_path / "db"), cpus=1)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(EmapperOutputError):
        eg.run(batch, work)


def test_valid_empty_outputs_are_no_hit(fake_home, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_EMAPPER_WRITE", "empty")
    batch = Batch("b", protein_keys(_distinct_fixture()))
    eg = Eggnog(database=_Db(tmp_path / "db"), cpus=1)
    work = tmp_path / "work"
    work.mkdir()
    res = check_batch_result(eg, batch, eg.run(batch, work))
    assert set(res.status.column("state").to_pylist()) == {NO_HIT}
    assert res.status.num_rows == 4 * batch.proteins.num_rows


def test_outputs_that_disagree_are_refused(tmp_path):
    from constellation.annotation.eggnog import EmapperOutputError

    seed = (OUT / "fixture.emapper.seed_orthologs").read_text()
    ann = (OUT / "fixture.emapper.annotations").read_text()
    cases = {
        "count": (seed.replace("## 2 queries scanned", "## 3 queries scanned"), ann),
        "unsent": (seed, ann),  # q15 is past a 10-query batch
        "header": (seed.replace("#qseqid", "#qseqidx"), ann),
    }
    for name, (s_text, a_text) in cases.items():
        (tmp_path / "s").write_text(s_text)
        (tmp_path / "a").write_text(a_text)
        with pytest.raises(EmapperOutputError):
            parse_outputs(tmp_path / "s", tmp_path / "a", n_queries=10 if name == "unsent" else 17)


def test_a_failed_batch_is_retried_on_the_next_run(fake_home, tmp_path, monkeypatch):
    from constellation.annotation.run import annotate

    monkeypatch.setenv("FAKE_EMAPPER_WRITE", "empty")
    monkeypatch.setenv("FAKE_EMAPPER_ONCE", str(tmp_path / "ran_once"))
    proteins = _distinct_fixture()
    root = tmp_path / "cache"
    db = _Db(tmp_path / "db")
    first = annotate(proteins, [Eggnog(database=db, cpus=1)], cache_root=root)
    rep = first["eggnog"]
    assert len(rep.failed_batches) == 1 and "emapper wrote no" in rep.failed_batches[0][1]
    assert rep.states["eggnog.seed"].get("failed") == len(set(proteins))
    second = annotate(proteins, [Eggnog(database=db, cpus=1)], cache_root=root)
    rep = second["eggnog"]
    assert rep.failed_batches == [] and rep.attempted == len(set(proteins))
    assert rep.states["eggnog.seed"][NO_HIT] == len(set(proteins))
    assert rep.states["eggnog.seed"]["failed"] == 0


def test_without_the_tool_or_the_data_it_is_unavailable(tmp_path, monkeypatch):
    from constellation.annotation.base import AnnotatorUnavailable
    from constellation.thirdparty import registry

    monkeypatch.setenv("CONSTELLATION_EGGNOG_MAPPER_HOME", str(tmp_path / "none"))
    monkeypatch.setattr(registry, "_THIRD_PARTY_ROOT", tmp_path / "no_third_party")
    with pytest.raises(AnnotatorUnavailable, match="install-eggnog-mapper"):
        Eggnog(database=_Db(tmp_path / "db")).identity()
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "no_databases"))
    with pytest.raises(AnnotatorUnavailable, match="databases fetch eggnog"):
        _ = Eggnog().db


_WRAPPER = """
import sys
from pathlib import Path
from constellation.thirdparty import process
from constellation.thirdparty.eggnog_mapper import run_emapper
process._STOP_GRACE_S = 0.5
out = Path(sys.argv[1]); (out / "out").mkdir(parents=True, exist_ok=True)
run_emapper(["--output_dir", out / "out", "-o", "run"], log_dir=out / "logs")
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return True


def _gone_within(pid: int, seconds: float = 15.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.skipif(os.name != "posix", reason="process groups and signals")
@pytest.mark.parametrize("stubborn", [False, True], ids=["obliging", "stubborn"])
def test_a_stop_request_reaches_emapper_and_its_diamond(fake_home, tmp_path, stubborn):
    import constellation

    pidfile = tmp_path / "pids"
    wrapper = subprocess.Popen(
        [sys.executable, "-c", _WRAPPER, str(tmp_path / "run")],
        env={
            **os.environ,
            "FAKE_EMAPPER_PIDFILE": str(pidfile),
            "FAKE_EMAPPER_STUBBORN": "1" if stubborn else "",
        },
        cwd=Path(constellation.__file__).parents[1],
    )
    pids = None
    try:
        deadline = time.monotonic() + 30
        while not (pidfile.is_file() and pidfile.read_text().strip()):
            assert wrapper.poll() is None, "the wrapper exited before emapper started"
            assert time.monotonic() < deadline, "emapper never started"
            time.sleep(0.05)
        pids = list(map(int, pidfile.read_text().split()))
        assert all(_alive(p) for p in pids)
        wrapper.send_signal(signal.SIGTERM)
        assert wrapper.wait(timeout=30) == 128 + signal.SIGTERM
        assert _gone_within(pids[0]), "emapper outlived its stopped parent"
        assert _gone_within(pids[1]), "its diamond outlived the parent"
    finally:
        if wrapper.poll() is None:
            wrapper.kill()
        if pids:
            try:
                os.killpg(pids[0], signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


# ── the database's archives ────────────────────────────────────────────


def _tar_gz(path: Path, members: dict[str, bytes], prefix: str = "./") -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(prefix + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_archives_unpack_with_checksums_and_go(tmp_path):
    import hashlib

    from constellation.annotation.databases import unpack_archive

    d = tmp_path / "data"
    d.mkdir()
    with gzip.open(d / "eggnog.db.gz", "wb") as fh:
        fh.write(b"db bytes")
    _tar_gz(d / "eggnog.taxa.tar.gz", {"eggnog.taxa.db": b"taxa", "eggnog.taxa.db.traverse.pkl": b"pkl"})
    a = unpack_archive(d, "eggnog.db.gz")
    b = unpack_archive(d, "eggnog.taxa.tar.gz")
    assert a == {"eggnog.db": {"sha256": hashlib.sha256(b"db bytes").hexdigest(), "bytes": 8}}
    assert set(b) == {"eggnog.taxa.db", "eggnog.taxa.db.traverse.pkl"}
    assert sorted(p.name for p in d.iterdir()) == [
        "eggnog.db", "eggnog.taxa.db", "eggnog.taxa.db.traverse.pkl",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "members,prefix",
    [({"../escape": b"x"}, ""), ({"sub/file": b"x"}, "./"), ({"eggnog.db": b"x"}, "./")],
    ids=["dotdot", "directory", "replaces"],
)
def test_an_archive_member_that_is_not_a_plain_new_file_is_refused(tmp_path, members, prefix):
    from constellation.annotation.databases import DatabaseError, unpack_archive

    d = tmp_path / "data"
    d.mkdir()
    (d / "eggnog.db").write_text("already here")
    _tar_gz(d / "x.tar.gz", members, prefix)
    with pytest.raises(DatabaseError):
        unpack_archive(d, "x.tar.gz")
    assert (d / "eggnog.db").read_text() == "already here"


def test_a_fetch_without_the_space_is_refused_before_it_starts(tmp_path, monkeypatch):
    import shutil as sh

    from constellation.annotation import databases as dbm

    calls = []
    monkeypatch.setattr(dbm, "stamped_build", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(
        sh, "disk_usage", lambda p: sh._ntuple_diskusage(10**12, 10**12 - 10**9, 10**9)
    )
    with pytest.raises(dbm.DatabaseError, match="not enough space"):
        dbm.fetch("eggnog", root=tmp_path)
    assert calls == []


# ── the installer, with a stub conda ───────────────────────────────────

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "install-eggnog-mapper.sh"
NAME = "2.1.15-pyhdfd78af_1"

_STUB_CONDA = r"""#!/usr/bin/env bash
echo "$*" >> "$STUB_CONDA_LOG"
if [ "$1" = "create" ]; then
  while [ $# -gt 0 ]; do [ "$1" = "--prefix" ] && prefix="$2"; shift; done
  mkdir -p "$prefix/bin"
  [ -n "$STUB_CONDA_FAIL" ] && exit 1; echo "# emapper" > "$prefix/bin/emapper.py"
elif [ "$1" = "list" ]; then
  echo '[{"name": "eggnog-mapper", "version": "2.1.15"}]'
fi
"""


def _tree(root: Path) -> dict[str, str]:
    import hashlib

    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def _install(tmp_path: Path, **env) -> subprocess.CompletedProcess:
    conda = tmp_path / "conda"
    if not conda.exists():
        _exe(conda, _STUB_CONDA)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env={
            **os.environ,
            "CONSTELLATION_THIRD_PARTY": str(tmp_path / "tp"),
            "CONDA_EXE": str(conda),
            "STUB_CONDA_LOG": str(tmp_path / "conda.log"),
            **env,
        },
        capture_output=True,
        text=True,
    )


def test_the_installer_builds_aside_and_never_touches_a_sibling(tmp_path):
    import json

    root = tmp_path / "tp" / "eggnog-mapper"
    sibling = root / "2.1.15"
    (sibling / "bin").mkdir(parents=True)
    (sibling / "bin" / "emapper.py").write_text("hand-made\n")
    before = _tree(sibling)

    r = _install(tmp_path)
    assert r.returncode == 0, r.stderr
    target = root / NAME
    assert os.readlink(root / "current") == NAME
    marker = json.loads((target / ".constellation-install.json").read_text())
    assert marker["spec"]["packages"] == ["eggnog-mapper=2.1.15=pyhdfd78af_1", "diamond=2.0.15"]
    assert not list(root.glob(".partial-*")) and not list(root.glob(".current-*"))
    assert _tree(sibling) == before
    log = (tmp_path / "conda.log").read_text()
    assert "--override-channels -c conda-forge -c bioconda" in log

    # A second run builds nothing.
    (tmp_path / "conda.log").write_text("")
    r = _install(tmp_path)
    assert r.returncode == 0 and "is installed" in r.stdout
    assert (tmp_path / "conda.log").read_text() == ""
    assert _tree(sibling) == before


def test_a_target_it_did_not_make_is_refused(tmp_path):
    target = tmp_path / "tp" / "eggnog-mapper" / NAME
    target.mkdir(parents=True)
    (target / "mine").write_text("x")
    r = _install(tmp_path)
    assert r.returncode == 1 and "is not this script's install" in r.stderr
    assert (target / "mine").read_text() == "x"
    assert not (tmp_path / "conda.log").exists()
    # One with another spec, too.
    (target / ".constellation-install.json").write_text('{"spec": {"version": "2.1.12"}}')
    assert _install(tmp_path).returncode == 1
    assert not (target.parent / "current").exists()


def test_a_failed_build_is_left_and_refused_on_the_next_run(tmp_path):
    root = tmp_path / "tp" / "eggnog-mapper"
    sibling = root / "2.1.15"
    sibling.mkdir(parents=True)
    (sibling / "emapper.py").write_text("hand-made\n")
    before = _tree(sibling)
    r = _install(tmp_path, STUB_CONDA_FAIL="1")
    assert r.returncode != 0 and _tree(sibling) == before
    partials = list(root.glob(".partial-*"))
    assert len(partials) == 1 and not (root / NAME).exists() and not (root / "current").exists()
    r = _install(tmp_path)
    assert r.returncode == 1 and "did not finish" in r.stderr
    assert partials[0].exists() and _tree(sibling) == before


# ── fetching eggNOG's archives: pins and the release check ─────────────


def _fake_eggnog_archives(up: Path, *, version="5.0.2", magic=True, with_pkl=True) -> dict:
    """eggNOG's three archives in miniature, as files a fetch can be served."""
    import hashlib
    import sqlite3

    work = up / "work"
    work.mkdir(parents=True)
    db = work / "eggnog.db"
    with sqlite3.connect(db) as c:
        c.execute("create table version (version text)")
        c.execute("insert into version values (?)", (version,))
    taxa = work / "eggnog.taxa.db"
    with sqlite3.connect(taxa) as c:
        c.execute("create table species (taxid int)")
    rel = up / "emapperdb-5.0.2"
    rel.mkdir()
    with gzip.open(rel / "eggnog.db.gz", "wb") as fh:
        fh.write(db.read_bytes())
    head = (0x24AF8A415EE186D if magic else 1).to_bytes(8, "little")
    with gzip.open(rel / "eggnog_proteins.dmnd.gz", "wb") as fh:
        fh.write(head + b"\0" * 56)
    members = {"eggnog.taxa.db": taxa.read_bytes()}
    if with_pkl:
        members["eggnog.taxa.db.traverse.pkl"] = b"pkl"
    _tar_gz(rel / "eggnog.taxa.tar.gz", members)
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in rel.iterdir()
    }


def _eggnog_spec(monkeypatch, tmp_path, up: Path, pins):
    import dataclasses

    from constellation.annotation import databases as dbm

    spec = dataclasses.replace(
        dbm.DATABASES["eggnog"],
        file_url=lambda release, name: (up / f"emapperdb-{release}" / name).as_uri(),
        archive_sha256=pins,
        space_bytes=None,
    )
    monkeypatch.setitem(dbm.DATABASES, "eggnog", spec)
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    return dbm


def test_eggnog_fetched_against_its_pins_installs_and_says_so(tmp_path, monkeypatch):
    up = tmp_path / "up"
    sha = _fake_eggnog_archives(up)
    dbm = _eggnog_spec(monkeypatch, tmp_path, up, {"5.0.2": sha})
    db = dbm.fetch("eggnog")
    assert db.meta["eggnog_db_version"] == "5.0.2"
    assert db.meta["archive_check"].startswith("pinned:")
    assert {a: r["sha256"] for a, r in db.meta["archives"].items()} == sha


def test_an_archive_that_differs_from_its_pin_installs_nothing(tmp_path, monkeypatch):
    up = tmp_path / "up"
    sha = _fake_eggnog_archives(up)
    dbm = _eggnog_spec(
        monkeypatch, tmp_path, up, {"5.0.2": {**sha, "eggnog.taxa.tar.gz": "0" * 64}}
    )
    with pytest.raises(dbm.DatabaseError, match="not the 0000"):
        dbm.fetch("eggnog")
    assert dbm.installed("eggnog") == []


def test_an_unpinned_release_is_recorded_as_unchecked(tmp_path, monkeypatch):
    up = tmp_path / "up"
    _fake_eggnog_archives(up)
    dbm = _eggnog_spec(monkeypatch, tmp_path, up, {})
    assert dbm.fetch("eggnog").meta["archive_check"].startswith("none:")


@pytest.mark.parametrize(
    "fault,match",
    [
        ({"version": "4.5.1"}, "names release '4.5.1'"),
        ({"magic": False}, "not a DIAMOND database"),
        ({"with_pkl": False}, "held no eggnog.taxa.db.traverse.pkl"),
    ],
)
def test_data_that_is_not_the_release_installs_nothing(tmp_path, monkeypatch, fault, match):
    up = tmp_path / "up"
    _fake_eggnog_archives(up, **fault)
    dbm = _eggnog_spec(monkeypatch, tmp_path, up, {})
    with pytest.raises(dbm.DatabaseError, match=match):
        dbm.fetch("eggnog")
    assert dbm.installed("eggnog") == []


@pytest.mark.parametrize("kind", ["file", "directory"])
def test_a_current_that_is_not_a_link_is_refused(tmp_path, kind):
    root = tmp_path / "tp" / "eggnog-mapper"
    root.mkdir(parents=True)
    current = root / "current"
    if kind == "file":
        current.write_text("mine")
    else:
        current.mkdir()
        (current / "x").write_text("mine")
    r = _install(tmp_path)
    assert r.returncode == 1 and "is not a link" in r.stderr
    assert not (root / NAME).exists() and not list(root.glob(".partial-*"))
    assert not (tmp_path / "conda.log").exists()
    if kind == "file":
        assert current.read_text() == "mine"
    else:
        assert (current / "x").read_text() == "mine"

