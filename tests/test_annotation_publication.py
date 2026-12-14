"""Publication by identity (PR3.0 P3, docs/plans/transcriptome-atlas.md §8).

A store is read, listed and published by its ``identity.json``, never by
constructing its annotator: each class declares its feature sets from an
identity; ``Store.open`` opens a store by key and writes nothing;
``list_stores`` / ``constellation annotation list`` show them; and
``transcriptome annotate --use NAME=KEY`` publishes one without its tool.
And unavailable is not refused: a missing tool is an error before
anything is written, never a state, for every registered annotator.
"""

from __future__ import annotations

import json
import shutil
from importlib import metadata
from pathlib import Path

import pyarrow as pa
import pytest

from constellation.annotation.base import (
    STANDARD_RESIDUES,
    AnnotatorUnavailable,
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    Refusals,
    statuses,
)
from constellation.annotation.keys import protein_keys
from constellation.annotation.registry import (
    ANNOTATORS,
    UnknownIdentity,
    declared_feature_sets,
    declared_licences,
)
from constellation.annotation.run import annotate
from constellation.annotation.schemas import HIT, NO_HIT, RESULT_SCHEMAS
from constellation.annotation.store import CacheError, Store, list_stores

PROTEINS = ["MKTAYIAKQRQISFVKSHFSRQ", "MSEQNNTEMTFQIQRIYTKDISFEAPNAPHVFQK", "MKKLLP"]


# ── declared by the class ──────────────────────────────────────────────


def test_disorder_declares_what_an_instance_computes():
    from constellation.annotation.disorder import Disorder

    d = Disorder(threshold=0.4)
    identity = {"name": "disorder", "adapter_version": 1, "params": d.params}
    assert declared_feature_sets(identity) == d.capabilities.feature_sets
    assert set(declared_licences(identity).values()) == {"metapredict (MIT)"}


def test_homology_declares_its_targets_from_the_identity(tmp_path, monkeypatch):
    from constellation.annotation.databases import Database
    from constellation.annotation.homology import (
        Homology,
        Target,
        proteome_target,
    )

    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "dbs"))
    faa = tmp_path / "protein.faa"
    faa.write_text(">p\nMKT\n")
    db = Database.__new__(Database)  # only what database_target reads
    swiss = Target(
        name="swissprot",
        database="swissprot@2026_04",
        fasta=faa,
        identity={"database": "swissprot", "release": "2026_04", "sha256": "ab" * 32},
        derived_root=tmp_path / "derived",
        db=db,
    )
    tool = {"version": "20.ae60e", "sha256": "cd" * 32}
    for target, feature, licence in (
        (swiss, "swissprot", "CC BY 4.0"),
        (
            proteome_target(faa, "mus_musculus@refseq-X"),
            "proteome",
            "the proteome's source (see the store's provenance)",
        ),
    ):
        h = Homology(target=target, index=False)
        monkeypatch.setattr(h, "_tool", lambda: tool)
        identity = h.identity()
        assert identity["name"] == h.name == f"homology.{feature}"
        assert declared_feature_sets(identity) == h.capabilities.feature_sets
        assert [fs.features for fs in declared_feature_sets(identity)] == [(feature,)]
        assert declared_licences(identity) == {f"homology.{feature}": licence}
        # The label is provenance, never identity.
        assert "mus_musculus@refseq-X" not in str(identity)
    # A store from before the split (adapter 1) is still read as it was.
    legacy = {
        "name": "homology",
        "adapter_version": 1,
        "targets": [
            {"name": "swissprot", "database": "swissprot", "release": "2026_04", "sha256": "ab" * 32},
            {"name": "proteome", "database": "mus@x", "proteome": "mus@x", "sha256": "ef" * 32},
        ],
    }
    assert [fs.features for fs in declared_feature_sets(legacy)] == [
        ("swissprot@2026_04",),
        ("mus@x",),
    ]
    assert declared_licences(legacy) == {
        "homology.swissprot": "CC BY 4.0",
        "homology.proteome": "the proteome's source (see the store's provenance)",
    }


@pytest.mark.parametrize(
    "identity, says",
    [
        ({"name": "nope", "adapter_version": 1}, "unknown annotator"),
        ({"name": "disorder", "adapter_version": 99}, "adapter version 99"),
        ({"name": "homology", "adapter_version": 1}, "cannot read"),  # no targets
    ],
)
def test_an_identity_this_code_cannot_read_is_said_so(identity, says):
    with pytest.raises(UnknownIdentity, match=says):
        declared_feature_sets(identity)


# ── a toy annotator, to make stores ────────────────────────────────────


class Toy:
    name = "toy"
    ADAPTER_VERSION = 1

    def __init__(self, tag: str = "a"):
        self.tag = tag
        self.capabilities = Capabilities(
            feature_sets=(FeatureSet("toy.k", "scalars", ("n_k",)),),
            alphabet=STANDARD_RESIDUES,
        )

    def identity(self):
        return {"name": self.name, "adapter_version": 1, "tag": self.tag}

    def check(self, batch):
        return Refusals.none(len(batch))

    def run(self, batch, work_dir):
        keys = batch.proteins
        n = [float(s.count("K")) for s in batch.sequences]
        rows = pa.table(
            {
                "content_id": keys.column("content_id"),
                "seq_digest": keys.column("seq_digest"),
                "feature_set": ["toy.k"] * len(n),
                "feature": ["n_k"] * len(n),
                "value": n,
                "text": pa.nulls(len(n), pa.string()),
            }
        ).cast(RESULT_SCHEMAS["scalars"])
        return BatchResult(
            statuses(batch, "toy.k", [HIT] * len(n)), {"scalars": rows}
        )


# ── opening and listing stores ─────────────────────────────────────────


def test_a_store_opens_by_its_key_and_writes_nothing(tmp_path):
    root = tmp_path / "cache"
    rep = annotate(PROTEINS, [Toy()], cache_root=root)
    key = rep["toy"].identity_key
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    store = Store.open(root, key)
    assert store.identity == Toy().identity() and store.key == key
    assert store.status().num_rows == len(PROTEINS)
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before

    with pytest.raises(CacheError, match="no annotation store"):
        Store.open(root, "0" * 32)
    # A directory under another key than its identity's.
    shutil.copytree(root / key, root / ("f" * 32))
    with pytest.raises(CacheError, match="whose key is not"):
        Store.open(root, "f" * 32)


def test_list_stores_counts_states_and_names_what_is_not_a_store(tmp_path):
    root = tmp_path / "cache"
    annotate(PROTEINS, [Toy("a")], cache_root=root)
    annotate(PROTEINS[:2], [Toy("b")], cache_root=root)
    (root / "stray").mkdir()
    found = {s.key: s for s in list_stores(root)}
    tags = {s.identity["tag"]: s for s in found.values() if s.identity}
    assert tags["a"].states == {"toy.k": {"hit": 3}} and tags["a"].batches == 1
    assert tags["b"].states == {"toy.k": {"hit": 2}}
    assert found["stray"].identity is None and "no annotation store" in found[
        "stray"
    ].problem
    assert list_stores(tmp_path / "absent") == []
    # Valid JSON that is not an identity is a problem of that entry, not an
    # error of the listing (review of PR3.0, 2026-12-10: null raised
    # TypeError), and --use is refused it the same way.
    for name, text in (("null", "null"), ("list", '["name"]'), ("number", "3")):
        (root / name).mkdir()
        (root / name / "identity.json").write_text(text)
    found = {s.key: s for s in list_stores(root)}
    for name in ("null", "list", "number"):
        assert found[name].identity is None and "not an identity" in found[
            name
        ].problem
        with pytest.raises(CacheError, match="not an identity"):
            Store.open(root, name)
    assert tags["a"].key in found


def test_the_list_verb_shows_stores_and_whether_they_are_readable(tmp_path, capsys):
    from constellation.cli.__main__ import main

    root = tmp_path / "cache"
    annotate(PROTEINS, [Toy()], cache_root=root)
    assert main(["annotation", "list", "--cache-dir", str(root), "--json"]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    got = json.loads(line)
    assert got["name"] == "toy" and got["states"] == {"toy.k": {"hit": 3}}
    assert got["readable"] is False and "unknown annotator" in got[
        "unreadable_because"
    ]  # toy is not registered: listed, but not publishable
    assert main(["annotation", "list", "--cache-dir", str(root)]) == 0
    out = capsys.readouterr().out
    assert "toy v1, 1 batches" in out and "toy.k: hit 3" in out


# ── unavailable is not refused, for every registered annotator ─────────


def _target(tmp_path, which: str):
    """A homology target of each kind, needing no install."""
    from constellation.annotation.databases import Database
    from constellation.annotation.homology import Target, proteome_target

    faa = tmp_path / "protein.faa"
    faa.write_text(">p\nMKT\n")
    if which == "proteome":
        return proteome_target(faa, "x@y")
    return Target(
        name="swissprot",
        database="swissprot@2026_04",
        fasta=faa,
        identity={"database": "swissprot", "release": "2026_04", "sha256": "ab" * 32},
        derived_root=tmp_path / "derived",
        db=Database.__new__(Database),
    )


def _homology_without_mmseqs(which):
    def build(tmp_path, monkeypatch):
        from constellation.annotation.homology import Homology
        from constellation.thirdparty import mmseqs2_run
        from constellation.thirdparty.registry import ToolNotFoundError

        def missing(name):
            raise ToolNotFoundError(f"{name} is not installed")

        monkeypatch.setattr(mmseqs2_run, "find", missing)
        monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "dbs"))
        return Homology(target=_target(tmp_path, which))

    return build


def _disorder_without_metapredict(tmp_path, monkeypatch):
    import sys

    from constellation.annotation import disorder

    real = metadata.version

    def version(name):
        if name == "metapredict":
            raise metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(disorder.metadata, "version", version)
    monkeypatch.setitem(sys.modules, "metapredict", None)  # import fails
    return disorder.Disorder()


def _homology_with_mmseqs_that_does_not_run(which):
    """An mmseqs the registry resolves but which answers no version (a
    binary missing its libraries, say)."""

    def build(tmp_path, monkeypatch):
        import stat

        from constellation.annotation.homology import Homology

        home = tmp_path / "mmseqs_home"
        (home / "bin").mkdir(parents=True)
        exe = home / "bin" / "mmseqs"
        exe.write_text("#!/bin/sh\necho 'cannot load libgomp' >&2\nexit 127\n")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("CONSTELLATION_MMSEQS2_HOME", str(home))
        monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "dbs"))
        return Homology(target=_target(tmp_path, which))

    return build


def _disorder_installed_but_not_importable(tmp_path, monkeypatch):
    """metapredict's package records intact, its import failing."""
    import sys

    from constellation.annotation import disorder

    real = metadata.version

    def version(name):
        return "3.0" if name == "metapredict" else real(name)

    monkeypatch.setattr(disorder.metadata, "version", version)
    monkeypatch.setitem(sys.modules, "metapredict", None)  # import fails
    return disorder.Disorder()


def _pfam_with(pyhmmer_module):
    """pfam on a database that needs no install, with ``pyhmmer`` as given
    (None: its import fails; an empty module: installed but broken)."""

    def build(tmp_path, monkeypatch):
        import sys

        from constellation.annotation.databases import Database
        from constellation.annotation.pfam import Pfam

        monkeypatch.setitem(sys.modules, "pyhmmer", pyhmmer_module)
        db = Database(
            name="pfam",
            release="39.0",
            dir=tmp_path,
            data_path=tmp_path / "Pfam-A.hmm.gz",
            sha256="0" * 64,
            meta={"models": 1},
        )
        return Pfam(database=db, cpus=1)

    return build


def _eggnog_with(python: str | None):
    """eggNOG-mapper absent (``python`` None), or installed with an
    interpreter that cannot report its version; its data present."""

    def build(tmp_path, monkeypatch):
        import stat

        from constellation.annotation.eggnog import Eggnog
        from constellation.thirdparty import registry

        home = tmp_path / "emapper"
        if python is not None:
            (home / "bin").mkdir(parents=True)
            (home / "bin" / "emapper.py").write_text("# fake\n")
            exe = home / "bin" / "python"
            exe.write_text(python)
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("CONSTELLATION_EGGNOG_MAPPER_HOME", str(home))
        monkeypatch.setattr(registry, "_THIRD_PARTY_ROOT", tmp_path / "no_third_party")

        class Db:
            dir = tmp_path / "db"
            release = "5.0.2"
            meta: dict = {}

            def identity(self):
                return {"database": "eggnog", "release": "5.0.2"}

        return Eggnog(database=Db(), cpus=1)

    return build


#: A builder of each registered annotator with its tool absent.
WITHOUT_TOOL = {
    "homology.swissprot": _homology_without_mmseqs("swissprot"),
    "homology.proteome": _homology_without_mmseqs("proteome"),
    "disorder": _disorder_without_metapredict,
    "pfam": _pfam_with(None),
    "eggnog": _eggnog_with(None),
}
#: ... and with its tool present but unusable (review of PR3.0, 2026-12-10:
#: the first annotator committed and disorder wrote failed rows).
BROKEN_TOOL = {
    "homology.swissprot": _homology_with_mmseqs_that_does_not_run("swissprot"),
    "homology.proteome": _homology_with_mmseqs_that_does_not_run("proteome"),
    "disorder": _disorder_installed_but_not_importable,
    "pfam": _pfam_with(__import__("types").ModuleType("pyhmmer")),
    "eggnog": _eggnog_with("#!/bin/sh\nexit 1\n"),
}
#: Registered to read stores, never run: ``homology`` (before the split by
#: target, PR3a).
READ_ONLY = {"homology"}


def test_every_registered_annotator_is_tested_without_its_tool():
    assert set(WITHOUT_TOOL) == set(ANNOTATORS) - READ_ONLY
    assert set(BROKEN_TOOL) == set(ANNOTATORS) - READ_ONLY


@pytest.mark.parametrize(
    ("name", "factories"),
    [(n, WITHOUT_TOOL) for n in sorted(WITHOUT_TOOL)]
    + [(n, BROKEN_TOOL) for n in sorted(BROKEN_TOOL)],
    ids=[f"{n}-absent" for n in sorted(WITHOUT_TOOL)]
    + [f"{n}-broken" for n in sorted(BROKEN_TOOL)],
)
def test_a_missing_tool_is_an_error_before_anything_is_written(
    name, factories, tmp_path, monkeypatch
):
    a = factories[name](tmp_path, monkeypatch)
    batch = Batch("b", protein_keys(PROTEINS))
    # check() does not ask the tool, and refuses nothing for its absence.
    assert check_refuses_nothing(a, batch)
    root = tmp_path / "cache"
    # Listed after an annotator that works: that one writes nothing either.
    with pytest.raises(AnnotatorUnavailable, match=f"{name} cannot run here"):
        annotate(PROTEINS, [Toy(), a], cache_root=root)
    assert not root.exists() or not any(root.iterdir())


def check_refuses_nothing(a, batch) -> bool:
    refusals = a.check(batch)
    return isinstance(refusals, Refusals) and not any(refusals.refused)


# ── --use: publication from a named store ──────────────────────────────


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    base = tmp_path_factory.mktemp("publication_atlas")
    _demux, run = atlas_run(base)
    build_atlas(run, block_rows=16)
    return open_atlas(run / "atlas")


class OldDisorder:
    """Results stored under a disorder identity this machine could not
    make now (another metapredict), by a stand-in that needs no tool."""

    name = "disorder"

    def __init__(self):
        from constellation.annotation.disorder import FEATURE_SETS

        self.capabilities = Capabilities(feature_sets=FEATURE_SETS)

    def identity(self):
        return {
            "name": "disorder",
            "adapter_version": 1,
            "metapredict": "3.0.0-elsewhere",
            "torch": "2.0.0",
            "params": {"threshold": 0.5},
            "round": 4,
        }

    def check(self, batch):
        return Refusals.none(len(batch))

    def run(self, batch, work_dir):
        keys = batch.proteins
        n = len(batch)
        scal = pa.table(
            {
                "content_id": keys.column("content_id"),
                "seq_digest": keys.column("seq_digest"),
                "feature_set": ["disorder.summary"] * n,
                "feature": ["mean_score"] * n,
                "value": [len(s) / 1000 for s in batch.sequences],
                "text": pa.nulls(n, pa.string()),
            }
        ).cast(RESULT_SCHEMAS["scalars"])
        return BatchResult(
            pa.concat_tables(
                [
                    statuses(batch, "disorder.summary", [HIT] * n),
                    statuses(batch, "disorder.regions", [NO_HIT] * n),
                ]
            ),
            {"scalars": scal},
        )


def test_use_publishes_a_store_without_its_tool(atlas, tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.annotate.export import (
        read_features,
        read_record,
    )
    from constellation.sequencing.transcriptome.annotate.workflow import (
        annotate_atlas,
        proteins_in_scope,
        scope_of,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    copy = tmp_path / "atlas"
    shutil.copytree(Path(atlas.atlas_dir), copy, symlinks=True)
    root = tmp_path / "cache"
    a = open_atlas(copy)
    proteins = proteins_in_scope(a, scope_of(a, 1))
    assert len(proteins) > 2
    # The store holds all but the first protein in scope.
    rep = annotate(proteins[1:], [OldDisorder()], cache_root=root)
    key = rep["disorder"].identity_key
    _disorder_without_metapredict(tmp_path, monkeypatch)  # the tool is gone

    result = annotate_atlas(
        copy,
        annotators=["orf_features"],
        min_reads=1,
        cache_root=root,
        use={"disorder": key},
    )
    after = open_atlas(copy)
    ft = read_features(after)
    assert "disorder.summary__mean_score" in ft.column_names
    record = read_record(after)
    assert record["used_stores"] == {"disorder": key}
    assert record["annotators"] == ["orf_features"]
    assert record["providers"] == {
        "disorder.summary": "use:disorder",
        "disorder.regions": "use:disorder",
    }
    assert record["identities"]["disorder"] == OldDisorder().identity()
    seq = record["sequence_keyed"]["disorder"]
    assert seq["from_store"] is True and seq["identity_key"] == key
    distinct = len(set(proteins))
    assert seq["states"]["disorder.summary"]["hit"] == distinct - 1
    assert seq["states"]["disorder.summary"]["missing"] == 1
    assert result.revision == after.revision
    # Nothing was written to the store: it was read, not run.
    assert len(Store.open(root, key).batch_ids()) == 1


@pytest.mark.parametrize(
    "use, says",
    [
        ({"orf_features": "x"}, "sequence-keyed"),
        ({"disorder": "0" * 32}, "no annotation store"),
    ],
)
def test_use_refuses_what_it_cannot_publish(atlas, tmp_path, use, says):
    from constellation.sequencing.transcriptome.annotate.workflow import (
        AnnotateError,
        annotate_atlas,
    )

    with pytest.raises(AnnotateError, match=says):
        annotate_atlas(
            Path(atlas.atlas_dir),
            annotators=["orf_features"],
            min_reads=1,
            cache_root=tmp_path / "cache",
            use=use,
        )


def test_use_refuses_another_annotators_store(atlas, tmp_path):
    from constellation.sequencing.transcriptome.annotate.workflow import (
        AnnotateError,
        annotate_atlas,
    )

    root = tmp_path / "cache"
    key = annotate(PROTEINS, [OldDisorder()], cache_root=root)["disorder"].identity_key
    with pytest.raises(AnnotateError, match="that store is 'disorder'"):
        annotate_atlas(
            Path(atlas.atlas_dir),
            annotators=["orf_features"],
            min_reads=1,
            cache_root=root,
            use={"homology": key},
        )


def test_the_verb_parses_use(atlas, tmp_path, capsys):
    from constellation.cli.__main__ import main

    base = [
        "transcriptome", "annotate", "--atlas", str(atlas.atlas_dir),
        "--annotators", "orf_features", "--cache-dir", str(tmp_path / "cache"),
    ]  # fmt: skip
    assert main([*base, "--use", "disorder"]) == 2
    assert "NAME=IDENTITY_KEY" in capsys.readouterr().err
    assert main([*base, "--use", "disorder=a", "--use", "disorder=b"]) == 2
    assert "twice" in capsys.readouterr().err
    assert main([*base, "--use", f"disorder={'0' * 32}"]) == 1
    assert "no annotation store" in capsys.readouterr().err
