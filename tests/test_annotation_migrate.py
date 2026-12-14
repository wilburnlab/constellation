"""``constellation annotation migrate-homology`` (PR3a, plan §3): a homology
store of adapter 1 copied into one adapter-2 store per target, from its
logical snapshot, restartable, never writing the source.

Stand-ins make both kinds of store with no mmseqs: their rows are a
function of the protein alone, as mmseqs's are of a query against one
target, so a store made by adapter 2 holds the rows a migration copies.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.annotation.base import BatchResult, Capabilities, Refusals, statuses
from constellation.annotation.homology import (
    Homology,
    identity_v2,
    target_from_v1,
)
from constellation.annotation.migrate import MigrationError, migrate_homology
from constellation.annotation.registry import declared_feature_sets
from constellation.annotation.run import annotate
from constellation.annotation.schemas import HIT, NO_HIT, RESULT_SCHEMAS
from constellation.annotation.store import Store, list_stores

MMSEQS = {"version": "20.ae60e", "sha256": "c" * 64}
SEARCH = ["-s", "7.5", "-e", "0.001", "-a"]
FORMAT = ["query", "target", "fident"]
SP = {"database": "swissprot", "name": "swissprot", "release": "2026_04", "sha256": "e" * 64}
PROTEINS = [
    "MKTAYIAKQRQISFVKSHFSRQ",
    "MSEQNNTEMTFQIQRIYTKDISFEAPNAPHVFQK",
    "MKKLLP",
    "MAAWGG",
    "MQQ",
    "MSTNPKPQRKTKRNTNRRPQDVKFPGG",
    "MLLLV",
]


def proteome_entry(label: str, sha: str = "b" * 64) -> dict:
    return {"database": label, "name": "proteome", "proteome": label, "sha256": sha}


def _rows(batch, fs: str, database: str, *, salt: str = "") -> BatchResult:
    """Hits in ``fs`` for every protein but those of odd length in
    SwissProt; two ranked rows each, a function of the sequence."""
    keys = batch.proteins
    out = []
    states = []
    for i, seq in enumerate(batch.sequences):
        hit = fs != "homology.swissprot" or len(seq) % 2 == 0
        states.append(HIT if hit else NO_HIT)
        if not hit:
            continue
        for rank in (1, 2):
            out.append(
                {
                    "content_id": keys.column("content_id")[i].as_py(),
                    "seq_digest": keys.column("seq_digest")[i].as_py(),
                    "feature_set": fs,
                    "database": database,
                    "target": f"{fs}:{seq[:4]}:{rank}{salt}",
                    "rank": rank,
                    "identity": 1.0 / rank,
                    "aln_length": len(seq),
                    "q_start": 0,
                    "q_end": len(seq),
                    "q_len": len(seq),
                    "t_start": 0,
                    "t_end": len(seq),
                    "t_len": len(seq) + rank,
                    "q_cov": 1.0,
                    "t_cov": 0.9,
                    "evalue": 10.0 ** -len(seq) * rank,
                    "bits": 10.0 * len(seq) / rank,
                    "description": None if rank == 2 else f"protein {seq[:3]}",
                }
            )
    hits = pa.Table.from_pylist(out, schema=RESULT_SCHEMAS["hits"])
    return BatchResult(statuses(batch, fs, states), {"hits": hits})


class Legacy:
    """A homology store of adapter 1 (both targets in one identity)."""

    name = "homology"

    def __init__(self, targets, *, fail: bool = False):
        self.targets = targets
        self.fail = fail
        self.capabilities = Capabilities(
            feature_sets=declared_feature_sets(self.identity())
        )

    def identity(self):
        return {
            "name": "homology",
            "adapter_version": 1,
            "mmseqs2": dict(MMSEQS),
            "search": SEARCH,
            "max_hits": 5,
            "format": FORMAT,
            "targets": self.targets,
        }

    def check(self, batch):
        return Refusals.none(len(batch))

    def run(self, batch, work_dir):
        if self.fail:
            raise RuntimeError("mmseqs died")
        parts = []
        for t in self.targets:
            label = t["proteome"] if "proteome" in t else f"{t['database']}@{t['release']}"
            parts.append(_rows(batch, f"homology.{t['name']}", label))
        return BatchResult(
            pa.concat_tables([p.status for p in parts]),
            {"hits": pa.concat_tables([p.results["hits"] for p in parts])},
        )


class Current:
    """A homology store of adapter 2, made by a run (the same rows)."""

    def __init__(self, entry, *, salt: str = ""):
        self.target, self.label = target_from_v1(entry)
        self.name = f"homology.{self.target['name']}"
        self.salt = salt
        self.capabilities = Capabilities(
            feature_sets=Homology.declared_feature_sets(self.identity())
        )

    def identity(self):
        return identity_v2(self.target, mmseqs=MMSEQS, search=SEARCH, max_hits=5, fmt=FORMAT)

    def provenance(self):
        return {"label": self.label, "source": "a run", "licence": None, "attribution": None}

    def check(self, batch):
        return Refusals.none(len(batch))

    def run(self, batch, work_dir):
        return _rows(batch, self.name, self.target["name"], salt=self.salt)


def _legacy(root, proteins=PROTEINS, label="mouse@refseq-1") -> str:
    rep = annotate(list(proteins), [Legacy([SP, proteome_entry(label)])], cache_root=root)
    return rep["homology"].identity_key


def _tree_digest(directory: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(directory.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(directory)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _view(store: Store, fs: str):
    snap = store.snapshot(["hits"])
    st = snap.status.filter(pc.equal(snap.status.column("feature_set"), fs))
    st = st.select(["content_id", "seq_digest", "feature_set", "state", "reason"]).sort_by(
        [("content_id", "ascending"), ("seq_digest", "ascending")]
    )
    hits = snap.results["hits"].filter(pc.equal(snap.results["hits"].column("feature_set"), fs))
    hits = hits.drop_columns(["database"]).sort_by(
        [("content_id", "ascending"), ("seq_digest", "ascending"), ("rank", "ascending")]
    )
    return st, hits, snap.results["hits"].filter(
        pc.equal(snap.results["hits"].column("feature_set"), fs)
    ).column("database")


def migrate(root, key, **kw):
    return migrate_homology(root, key, mmseqs=MMSEQS, **kw)


# ── the copy ───────────────────────────────────────────────────────────


def test_an_empty_destination_receives_every_pair(tmp_path):
    root = tmp_path / "cache"
    key = _legacy(root)
    before = _tree_digest(root / key)
    report = migrate(root, key, chunk_proteins=3)
    assert report.ok and [t.feature_set for t in report.targets] == [
        "homology.swissprot",
        "homology.proteome",
    ]
    src = Store.open(root, key)
    for t in report.targets:
        dest = Store.open(root, t.destination)
        assert dest.identity["adapter_version"] == 2
        s_st, s_hits, _ = _view(src, t.feature_set)
        d_st, d_hits, d_db = _view(dest, t.feature_set)
        assert d_st.equals(s_st) and d_hits.equals(s_hits)  # all but database
        assert set(d_db.to_pylist()) == {t.feature_set.removeprefix("homology.")}
        assert t.committed == t.source_terminal == len(PROTEINS)
        assert len(t.batches) == 3  # 7 proteins in chunks of 3
    sp, pr = report.targets
    assert Store.open(root, sp.destination).provenance["label"] == "swissprot@2026_04"
    assert Store.open(root, sp.destination).provenance["licence"] == "CC BY 4.0"
    assert Store.open(root, pr.destination).provenance["label"] == "mouse@refseq-1"
    assert _tree_digest(root / key) == before  # the source is never written


def test_the_destination_is_the_store_a_run_would_make(tmp_path):
    root = tmp_path / "cache"
    report = migrate(root, _legacy(root))
    run = annotate(PROTEINS[:1], [Current(proteome_entry("anything"))], cache_root=root)
    assert run["homology.proteome"].identity_key == report.targets[1].destination
    assert run["homology.proteome"].attempted == 0  # every pair already there


def test_a_rerun_commits_nothing(tmp_path):
    root = tmp_path / "cache"
    key = _legacy(root)
    migrate(root, key)
    again = migrate(root, key)
    assert again.ok
    assert [t.committed for t in again.targets] == [0, 0]
    assert [t.present for t in again.targets] == [len(PROTEINS)] * 2


def _kill_after(monkeypatch, n: int):
    real = Store.commit
    calls = {"n": 0}

    def commit(self, *a, **k):
        if calls["n"] >= n:
            raise KeyboardInterrupt("killed")
        calls["n"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(Store, "commit", commit)
    return lambda: monkeypatch.setattr(Store, "commit", real)


def test_a_kill_after_the_first_chunk_is_finished_by_the_rerun(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    key = _legacy(root)
    restore = _kill_after(monkeypatch, 1)
    with pytest.raises(KeyboardInterrupt):
        migrate(root, key, chunk_proteins=3)
    restore()
    report = migrate(root, key, chunk_proteins=3)
    sp = report.targets[0]
    assert report.ok and (sp.present, sp.committed) == (3, len(PROTEINS) - 3)
    s_st, s_hits, _ = _view(Store.open(root, key), sp.feature_set)
    d_st, d_hits, _ = _view(Store.open(root, sp.destination), sp.feature_set)
    assert d_st.equals(s_st) and d_hits.equals(s_hits)


def test_a_destination_compacted_between_attempts(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    key = _legacy(root)
    restore = _kill_after(monkeypatch, 2)
    with pytest.raises(KeyboardInterrupt):
        migrate(root, key, chunk_proteins=3)
    restore()
    dest = Store(root, identity_v2(target_from_v1(SP)[0], mmseqs=MMSEQS, search=SEARCH,
                                   max_hits=5, fmt=FORMAT))  # fmt: skip
    assert dest.compact() is not None
    report = migrate(root, key, chunk_proteins=3)
    assert report.ok and report.targets[0].present == 6
    assert report.targets[0].committed == 1


def test_a_destination_already_holding_equal_results(tmp_path):
    root = tmp_path / "cache"
    key = _legacy(root)
    annotate(PROTEINS, [Current(SP), Current(proteome_entry("x"))], cache_root=root)
    report = migrate(root, key)
    assert report.ok
    assert [t.committed for t in report.targets] == [0, 0]
    assert [t.present for t in report.targets] == [len(PROTEINS)] * 2


def test_two_legacy_stores_converge_on_one_new_identity(tmp_path):
    root = tmp_path / "cache"
    first = _legacy(root, PROTEINS[:4], label="mouse@refseq-1")
    second = _legacy(root, PROTEINS[2:], label="mouse-copy")
    assert first != second  # adapter 1 keyed the label
    a = migrate(root, first)
    b = migrate(root, second)
    assert a.targets[1].destination == b.targets[1].destination
    assert (b.targets[1].present, b.targets[1].committed) == (2, len(PROTEINS) - 4)
    prov = Store.open(root, b.targets[1].destination).provenance
    assert prov["label"] == "mouse@refseq-1"
    assert prov["labels_seen"] == ["mouse@refseq-1", "mouse-copy"]


def test_a_failed_batch_retried_later_copies_the_retry(tmp_path):
    root = tmp_path / "cache"
    targets = [SP, proteome_entry("mouse@refseq-1")]
    annotate(PROTEINS, [Legacy(targets, fail=True)], cache_root=root)
    rep = annotate(PROTEINS[:3], [Legacy(targets)], cache_root=root)
    key = rep["homology"].identity_key
    assert len(Store.open(root, key).batch_ids()) == 2
    report = migrate(root, key)
    pr = report.targets[1]
    assert report.ok and pr.source_terminal == 3 and pr.committed == 3
    st, _hits, _ = _view(Store.open(root, pr.destination), pr.feature_set)
    assert st.num_rows == 3 and set(st.column("state").to_pylist()) == {HIT}


def test_a_disagreeing_result_is_reported_never_applied(tmp_path, monkeypatch, capsys):
    from constellation.cli.annotation import _cmd_migrate_homology
    from constellation.thirdparty import mmseqs2_run

    root = tmp_path / "cache"
    key = _legacy(root)
    annotate(PROTEINS[:1], [Current(proteome_entry("x"), salt="-other")], cache_root=root)
    report = migrate(root, key)
    pr = report.targets[1]
    assert not report.ok and pr.conflicts == 1
    # Every source pair is there, but one differs: covered, not equivalent.
    assert pr.source_covered and not pr.source_equivalent
    assert report.to_json()["targets"][1]["source_equivalent"] is False
    (c,) = report.conflicts
    assert c["feature_set"] == "homology.proteome" and c["source_state"] == HIT
    assert c["source_rows"][0]["target"] != c["destination_rows"][0]["target"]
    _st, hits, _ = _view(Store.open(root, pr.destination), pr.feature_set)
    assert any(t.endswith("-other") for t in hits.column("target").to_pylist())

    import argparse

    monkeypatch.setattr(mmseqs2_run, "mmseqs_identity", lambda: dict(MMSEQS))
    out = tmp_path / "report.json"
    args = argparse.Namespace(
        source=key, report=str(out), chunk_proteins=20_000, cache_dir=str(root)
    )
    assert _cmd_migrate_homology(args) == 1
    assert "1 conflict(s); none applied" in capsys.readouterr().err
    assert json.loads(out.read_text())["conflicts"][0]["feature_set"] == "homology.proteome"


def test_the_legacy_store_still_opens_lists_and_reads(tmp_path):
    root = tmp_path / "cache"
    key = _legacy(root)
    batches = Store.open(root, key).batch_ids()
    migrate(root, key)
    src = Store.open(root, key)
    assert src.batch_ids() == batches
    names = {fs.name for fs in declared_feature_sets(src.identity)}
    assert names == {"homology.swissprot", "homology.proteome"}
    listed = {s.key: s for s in list_stores(root)}
    assert listed[key].name == "homology" and len(listed) == 3


def test_only_a_legacy_homology_store_with_its_own_mmseqs_is_migrated(tmp_path):
    root = tmp_path / "cache"
    key = _legacy(root)
    with pytest.raises(MigrationError, match="can still run"):
        migrate_homology(root, key, mmseqs={"version": "18.8cc5c", "sha256": "d" * 64})
    v2 = annotate(PROTEINS[:1], [Current(SP)], cache_root=root)["homology.swissprot"]
    with pytest.raises(MigrationError, match="not homology adapter 1"):
        migrate(root, v2.identity_key)
    assert {s.key for s in list_stores(root)} == {key, v2.identity_key}


@pytest.mark.parametrize("where", ["source_identity", "link_to_source", "existing", "in_cache"])
def test_a_report_path_that_would_overwrite_is_refused_before_migrating(
    tmp_path, monkeypatch, capsys, where
):
    """The report never lands on a store's file or any file already there,
    and the check comes before the migration (review of PR3a, 2026-12-12)."""
    import argparse

    from constellation.cli.annotation import _cmd_migrate_homology
    from constellation.thirdparty import mmseqs2_run

    root = tmp_path / "cache"
    key = _legacy(root)
    before = _tree_digest(root)
    other = tmp_path / "notes.txt"
    other.write_text("mine")
    report = {
        "source_identity": root / key / "identity.json",
        "link_to_source": tmp_path / "link.json",
        "existing": other,
        "in_cache": root / "report.json",
    }[where]
    if where == "link_to_source":
        report.symlink_to(root / key / "identity.json")
    monkeypatch.setattr(mmseqs2_run, "mmseqs_identity", lambda: dict(MMSEQS))
    args = argparse.Namespace(
        source=key, report=str(report), chunk_proteins=20_000, cache_dir=str(root)
    )
    assert _cmd_migrate_homology(args) == 2
    assert "--report" in capsys.readouterr().err
    assert _tree_digest(root) == before  # nothing migrated, nothing written
    assert other.read_text() == "mine"


def test_a_report_is_written_to_a_new_path(tmp_path, monkeypatch):
    import argparse

    from constellation.cli.annotation import _cmd_migrate_homology
    from constellation.thirdparty import mmseqs2_run

    root = tmp_path / "cache"
    key = _legacy(root)
    monkeypatch.setattr(mmseqs2_run, "mmseqs_identity", lambda: dict(MMSEQS))
    out = tmp_path / "reports" / "migration.json"
    args = argparse.Namespace(source=key, report=str(out), chunk_proteins=20_000, cache_dir=str(root))
    assert _cmd_migrate_homology(args) == 0
    assert json.loads(out.read_text())["targets"]
    assert [p.name for p in out.parent.iterdir()] == ["migration.json"]
