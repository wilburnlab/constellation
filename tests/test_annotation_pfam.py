"""``pfam`` (PR3a, plan §4), offline: a Pfam 39.0 release made of the
survey's committed 82-model subset (CC0), fetched from local files through
the real spec's validation, scanned by pyhmmer with ``Z`` pinned to the
release's 53,275 models, so the survey's captured fields are reproduced."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pytest

from constellation.annotation import databases as dbm
from constellation.annotation.base import Batch, check_batch_result
from constellation.annotation.databases import DatabaseError, DatabaseSpec
from constellation.annotation.keys import canonical_protein, protein_keys
from constellation.annotation.run import annotate
from constellation.annotation.schemas import HIT, NO_HIT, RESULT_SCHEMAS
from constellation.annotation.store import Store

pytest.importorskip("pyhmmer")

from constellation.annotation.pfam import (  # noqa: E402
    DATA_FILES,
    Pfam,
    PfamModel,
    compete,
    read_dat,
    validate_release,
)

RAW = Path(__file__).resolve().parents[1] / "constellation" / "data" / "_raw" / "annotation"
SURVEY = RAW / "pyhmmer" / "0.12.3" / "outputs"
Z = 53_275


def _fixture() -> list[str]:
    seqs, cur = [], None
    for line in (RAW / "fixture_proteins.fasta").read_text().splitlines():
        if line.startswith(">"):
            cur = []
            seqs.append(cur)
        elif cur is not None:
            cur.append(line.strip())
    return ["".join(s) for s in seqs]


def _subset_headers() -> list[dict]:
    """NAME, ACC, DESC, GA and LENG of each model in the subset."""
    out, cur = [], {}
    with gzip.open(SURVEY / "pfam-39.0-subset.hmm.gz", "rt") as fh:
        for line in fh:
            tag = line[:6].strip()
            if tag == "NAME":
                cur = {"name": line[6:].strip()}
            elif tag in ("ACC", "DESC", "GA", "LENG"):
                cur[tag] = line[6:].strip()
            elif line.startswith("//"):
                out.append(cur)
    return out


def _write_release(d: Path, *, drop_ga: str | None = None, release: str = "39.0") -> None:
    """A release directory: the subset's models, a dat and a clan table
    written from their headers (EF-hand families in CL0220, two of them
    declared nestable), relnotes and md5_checksums."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "Pfam-A.hmm.gz").write_bytes((SURVEY / "pfam-39.0-subset.hmm.gz").read_bytes())
    dat, clans = [], []
    for h in _subset_headers():
        ef = h["name"].startswith("EF-hand")
        dat += ["# STOCKHOLM 1.0", f"#=GF ID   {h['name']}", f"#=GF AC   {h['ACC']}"]
        if "DESC" in h:
            dat.append(f"#=GF DE   {h['DESC']}")
        if h["name"] != drop_ga:
            ga = h["GA"].split()
            dat.append(f"#=GF GA   {ga[0]}; {ga[1]};")
        dat += ["#=GF TP   Domain", f"#=GF ML   {h['LENG']}"]
        if h["name"] == "EF-hand_1":
            dat.append("#=GF NE   EF-hand_6")
        if h["name"] == "EF-hand_6":
            dat.append("#=GF NE   EF-hand_1")
        if ef:
            dat.append("#=GF CL   CL0220")
        dat.append("//")
        acc = h["ACC"].split(".")[0]
        clans.append(
            f"{acc}\t{'CL0220' if ef else ''}\t{'EF_hand' if ef else ''}\t{h['name']}\t{h.get('DESC', '')}"
        )
    (d / "Pfam-A.hmm.dat.gz").write_bytes(gzip.compress(("\n".join(dat) + "\n").encode()))
    (d / "Pfam-A.clans.tsv.gz").write_bytes(gzip.compress(("\n".join(clans) + "\n").encode()))
    (d / "relnotes.txt").write_text(
        f"PFAM : Multiple alignments and profile HMMs of protein domains\n"
        f"                        RELEASE {release}\n"
    )
    sums = [
        f"{hashlib.md5((d / f).read_bytes()).hexdigest()}  {f}"
        for f in ("Pfam-A.clans.tsv.gz", "Pfam-A.hmm.dat.gz", "Pfam-A.hmm.gz")
    ]
    (d / "md5_checksums").write_text("\n".join(sums) + "\n")


@pytest.fixture
def served(tmp_path, monkeypatch):
    up = tmp_path / "upstream"
    _write_release(up / "Pfam39.0")
    spec = DatabaseSpec(
        name="pfam",
        description="test",
        licence="CC0",
        attribution="EMBL-EBI",
        current_release=lambda _t: "39.0",
        data_files=DATA_FILES,
        file_url=lambda release, f: (up / f"Pfam{release}" / f).as_uri(),
        validate=validate_release,
        pinned=True,
    )
    monkeypatch.setitem(dbm.DATABASES, "pfam", spec)
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    return up


@pytest.fixture
def db(served):
    return dbm.fetch("pfam")


def _rows(table: pa.Table, protein: str) -> list[dict]:
    key = protein_keys([protein])
    cid = key.column("content_id")[0].as_py()
    t = table.filter(pa.compute.equal(table.column("content_id"), cid))
    return sorted(t.to_pylist(), key=lambda r: (r.get("rank", 0), r.get("term", "")))


def _close(a, b, rel=2e-5):
    return abs(a - b) <= rel * max(abs(a), abs(b))


# ── the database ────────────────────────────────────────────────────────


def test_a_release_is_fetched_checked_and_identified_by_its_files(db):
    assert db.release == "39.0" and db.meta["models"] == 82
    assert db.meta["clans"] == 1
    assert sorted(db.files) == sorted(DATA_FILES)
    assert [f["name"] for f in db.identity()["files"]] == sorted(DATA_FILES)
    dat = read_dat(db.file_path("Pfam-A.hmm.dat.gz"))
    assert dat["EF-hand_1"].clan == "CL0220" and dat["EF-hand_1"].nested == ("EF-hand_6",)


def test_a_damaged_mislabelled_or_thresholdless_release_is_refused(served, tmp_path):
    bad = served / "Pfam38.0"
    _write_release(bad, release="37.0")
    with pytest.raises(DatabaseError, match="release 37.0, not 38.0"):
        dbm.fetch("pfam", release="38.0")
    _write_release(served / "Pfam38.1", drop_ga="EF-hand_1")
    (served / "Pfam38.1" / "relnotes.txt").write_text("RELEASE 38.1\n")
    with pytest.raises(DatabaseError, match="without gathering thresholds"):
        dbm.fetch("pfam", release="38.1")
    _write_release(served / "Pfam38.2", release="38.2")
    (served / "Pfam38.2" / "Pfam-A.clans.tsv.gz").write_bytes(gzip.compress(b"x\n"))
    with pytest.raises(DatabaseError, match="md5"):
        dbm.fetch("pfam", release="38.2")
    assert dbm.installed("pfam") == []


# ── the annotator ───────────────────────────────────────────────────────


@pytest.fixture
def scanned(db, tmp_path):
    root = tmp_path / "cache"
    pfam = Pfam(database=db, Z=Z, cpus=1)
    rep = annotate(_fixture(), [pfam], cache_root=root)
    return Store.open(root, rep["pfam"].identity_key)


def test_the_survey_is_reproduced(scanned):
    snap = scanned.snapshot(["domains", "terms"])
    doms = snap.results["domains"]
    survey = json.loads((SURVEY / "hmmscan.json").read_text())
    fixture = _fixture()
    n_domains = 0
    for q, seq in zip(survey, fixture):
        if seq != canonical_protein(seq):
            # The survey searched the sequence as written (q14's stop, q15's
            # case); the cache holds the canonical protein, a different
            # sequence to HMMER.
            continue
        want = sorted(
            (
                (h, d)
                for h in q["hits"]
                if h["included"]
                for d in h["domains"]
                if d["included"]
            ),
            key=lambda hd: (hd[1]["env_from"] - 1, hd[0]["accession"]),
        )
        got = _rows(doms, canonical_protein(seq))
        assert len(got) == len(want), q["query"]
        for r, (h, d) in zip(got, want):
            a = d["alignment"]
            assert (r["accession"], r["name"]) == (h["accession"], h["name"])
            assert (r["env_start"], r["env_end"]) == (d["env_from"] - 1, d["env_to"])
            assert (r["ali_start"], r["ali_end"]) == (a["target_from"] - 1, a["target_to"])
            assert (r["hmm_start"], r["hmm_end"]) == (a["hmm_from"] - 1, a["hmm_to"])
            assert r["model_length"] == a["hmm_length"]
            for mine, theirs in (
                ("bits", d["score"]),
                ("bias", d["bias"]),
                ("i_evalue", d["i_evalue"]),
                ("c_evalue", d["c_evalue"]),
                ("hit_bits", h["score"]),
                ("hit_evalue", h["evalue"]),
            ):
                assert _close(r[mine], theirs), (q["query"], mine, r[mine], theirs)
            n_domains += 1
    assert n_domains == 80  # the survey's 86, less q14's and q15's six


def test_states_say_no_domain_and_no_clan(scanned):
    snap = scanned.snapshot(["domains", "terms"])
    st = {
        (r["content_id"], r["feature_set"]): r["state"]
        for r in snap.status.to_pylist()
    }
    fx = _fixture()

    def state(seq, fs):
        cid = protein_keys([canonical_protein(seq)]).column("content_id")[0].as_py()
        return st[(cid, fs)]

    assert state(fx[12], "pfam.domains") == NO_HIT  # 30 aa, no domain
    assert state(fx[12], "pfam.clans") == NO_HIT
    assert state(fx[0], "pfam.domains") == HIT  # insulin: a family with no clan
    assert state(fx[0], "pfam.clans") == NO_HIT
    assert state(fx[3], "pfam.clans") == HIT  # calmodulin's EF-hands
    terms = _rows(snap.results["terms"], canonical_protein(fx[3]))
    assert [(t["namespace"], t["term"], t["label"]) for t in terms] == [
        ("pfam_clan", "CL0220", "EF_hand")
    ]


@pytest.mark.parametrize("orientation", ["hmmscan", "hmmsearch"])
def test_a_protein_alone_and_beside_its_near_duplicate_gives_the_same_rows(
    db, tmp_path, orientation
):
    fx = _fixture()
    calm, calm_x = canonical_protein(fx[3]), canonical_protein(fx[13])
    pfam = Pfam(database=db, Z=Z, cpus=1, orientation=orientation)
    alone = Batch("a", protein_keys([calm]))
    both = Batch("b", protein_keys([calm, calm_x, canonical_protein(fx[4])]))
    ra = check_batch_result(pfam, alone, pfam.run(alone, tmp_path)).results["domains"]
    rb = check_batch_result(pfam, both, pfam.run(both, tmp_path)).results["domains"]
    assert _rows(ra, calm) == _rows(rb, calm)


def test_hmmsearch_with_the_recomputation_gives_hmmscans_rows(db, tmp_path):
    proteins = sorted({canonical_protein(s) for s in _fixture()})
    batch = Batch("b", protein_keys(proteins))
    scan = Pfam(database=db, Z=Z, cpus=1, orientation="hmmscan")
    search = Pfam(database=db, Z=Z, cpus=1, orientation="hmmsearch")
    a = check_batch_result(scan, batch, scan.run(batch, tmp_path))
    b = check_batch_result(search, batch, search.run(batch, tmp_path))
    order = [("content_id", "ascending"), ("rank", "ascending")]
    da, db_ = a.results["domains"].sort_by(order), b.results["domains"].sort_by(order)
    assert da.num_rows == db_.num_rows > 70
    for col in RESULT_SCHEMAS["domains"].names:
        x, y = da.column(col).to_pylist(), db_.column(col).to_pylist()
        if col in ("i_evalue", "c_evalue", "hit_evalue"):
            assert all(_close(u, v, 1e-12) for u, v in zip(x, y)), col
        else:
            assert x == y, col
    assert a.results["terms"].sort_by("content_id").equals(b.results["terms"].sort_by("content_id"))
    assert scan.identity() != search.identity()  # the orientation is in the key


def test_the_identity_and_its_auxiliary_files(db, scanned):
    ident = scanned.identity
    assert ident["Z"] == Z and ident["bit_cutoffs"] == "gathering"
    assert ident["database"] == db.identity()
    assert set(ident["auxiliary"]) == {"Pfam-A.hmm.dat.gz", "Pfam-A.clans.tsv.gz"}
    copy = scanned.auxiliary_path("Pfam-A.hmm.dat.gz")
    assert copy.read_bytes() == db.file_path("Pfam-A.hmm.dat.gz").read_bytes()
    assert scanned.provenance["label"] == "pfam@39.0"


# ── clan competition ────────────────────────────────────────────────────


def _dom(acc, name, env, ali, i_e, *, hit_e=1e-10, bits=50.0, cid=1):
    return {
        "content_id": cid, "seq_digest": b"\x00" * 16, "feature_set": "pfam.domains",
        "database": "pfam", "accession": acc, "name": name, "description": None,
        "rank": 0, "env_start": env[0], "env_end": env[1], "ali_start": ali[0],
        "ali_end": ali[1], "hmm_start": 0, "hmm_end": 10, "model_length": 10,
        "bits": bits, "bias": 0.0, "i_evalue": i_e, "c_evalue": i_e,
        "hit_bits": bits, "hit_evalue": hit_e,
    }  # fmt: skip


DAT = {
    "A1": PfamModel("A1", "PF1", None, (20, 20), "CL1", ("A2",), 10),
    "A2": PfamModel("A2", "PF2", None, (20, 20), "CL1", ("A1",), 10),
    "A3": PfamModel("A3", "PF3", None, (20, 20), "CL1", (), 10),
    "B1": PfamModel("B1", "PF4", None, (20, 20), "CL2", (), 10),
    "N1": PfamModel("N1", "PF5", None, (20, 20), None, (), 10),
    "N2": PfamModel("N2", "PF6", None, (20, 20), None, (), 10),
}


def _names(rows):
    t = pa.Table.from_pylist(rows, schema=RESULT_SCHEMAS["domains"])
    return sorted(compete(t, DAT).column("name").to_pylist())


def test_same_clan_overlapping_keeps_the_more_significant():
    assert _names([_dom("PF1", "A1", (0, 50), (5, 45), 1e-5), _dom("PF3", "A3", (40, 90), (44, 80), 1e-9)]) == ["A3"]  # fmt: skip


def test_overlap_is_on_the_alignment_not_the_envelope():
    # Envelopes overlap, alignments do not: both kept.
    assert _names([_dom("PF1", "A1", (0, 50), (5, 30), 1e-5), _dom("PF3", "A3", (40, 90), (30, 80), 1e-9)]) == ["A1", "A3"]  # fmt: skip


def test_a_declared_nesting_both_kept():
    assert _names([_dom("PF1", "A1", (0, 90), (0, 90), 1e-5), _dom("PF2", "A2", (20, 40), (20, 40), 1e-9)]) == ["A1", "A2"]  # fmt: skip


def test_different_clans_and_no_clan_never_compete():
    rows = [
        _dom("PF1", "A1", (0, 50), (0, 50), 1e-5),
        _dom("PF4", "B1", (0, 50), (0, 50), 1e-9),
        _dom("PF5", "N1", (0, 50), (0, 50), 1e-3),
        _dom("PF6", "N2", (0, 50), (0, 50), 1e-2),
    ]
    assert _names(rows) == ["A1", "B1", "N1", "N2"]


def test_a_tie_goes_to_the_better_hit_then_the_accession():
    tie = [_dom("PF1", "A1", (0, 50), (0, 50), 1e-5, hit_e=1e-6), _dom("PF3", "A3", (0, 50), (0, 50), 1e-5, hit_e=1e-8)]  # fmt: skip
    assert _names(tie) == ["A3"]
    tie = [_dom("PF3", "A3", (0, 50), (0, 50), 1e-5), _dom("PF1", "A1", (0, 50), (0, 50), 1e-5)]
    assert _names(tie) == ["A1"]  # PF1 < PF3


def test_competition_is_per_protein():
    rows = [_dom("PF1", "A1", (0, 50), (0, 50), 1e-5, cid=1), _dom("PF3", "A3", (0, 50), (0, 50), 1e-9, cid=2)]  # fmt: skip
    assert _names(rows) == ["A1", "A3"]


# ── the summary ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("scope", ["empty", "no_hits", "all"])
def test_pfams_summary_keeps_its_contract(scanned, scope):
    from constellation.annotation.summary import SummaryContext, run_summary

    fx = sorted({canonical_protein(s) for s in _fixture()})
    proteins = {"empty": [], "no_hits": [canonical_protein(_fixture()[12])], "all": fx}[scope]
    keys = protein_keys(proteins).select(["content_id", "seq_digest"])
    snap = scanned.snapshot(["domains", "terms"])
    st = snap.status.select(["content_id", "seq_digest", "feature_set", "state"]).join(
        keys, ["content_id", "seq_digest"], join_type="inner"
    )
    rows = {
        "pfam.domains": snap.results["domains"].join(keys, ["content_id", "seq_digest"], join_type="inner"),
        "pfam.clans": snap.results["terms"].join(keys, ["content_id", "seq_digest"], join_type="inner"),
    }  # fmt: skip
    table, cols = run_summary(Pfam, SummaryContext(dict(scanned.identity), keys, st, rows, scanned.auxiliary_path))
    assert [c.name for c in cols] == ["pfam_n", "pfam_architecture", "pfam_n_all", "pfam_clans_n"]
    assert table.num_rows == len(proteins)
    if scope == "all":
        calm = canonical_protein(_fixture()[3])
        cid = protein_keys([calm]).column("content_id")[0].as_py()
        r = next(x for x in table.to_pylist() if x["content_id"] == cid)
        # Calmodulin's overlapping EF-hand families compete down to fewer
        # domains than pass the thresholds.
        assert r["pfam_n_all"] > r["pfam_n"] >= 2 and r["pfam_clans_n"] == 1
        assert set(r["pfam_architecture"].split(",")) <= {
            h["name"] for h in _subset_headers() if h["name"].startswith("EF-hand")
        }
