"""An annotator's own feature-table summary (PR3a, plan §2.4), on a toy
summarizing annotator: the schema is the declaration whatever the scope,
one row per key in key order, nulls exactly where the state is not hit, a
summary that breaks the contract publishes nothing, the version alone
moves the stage, and a store without its declared auxiliary file is not
opened."""

from __future__ import annotations

import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.annotation import registry
from constellation.annotation.base import (
    AnnotatorContractError,
    BatchResult,
    Capabilities,
    FeatureSet,
    Refusals,
    statuses,
)
from constellation.annotation.keys import protein_keys
from constellation.annotation.run import annotate
from constellation.annotation.schemas import HIT, NO_HIT, RESULT_SCHEMAS
from constellation.annotation.store import CacheError, Store, auxiliary_spec
from constellation.annotation.summary import SummaryColumn, SummaryContext, run_summary

FEATURE_SETS = (FeatureSet("toy.score", "scalars", ("length",), "a toy"),)
PROTEINS = ["MKTAYIAKQRQISFVKSHFSRQ", "MSEQNN", "MKKLLP", "MAAW"]


class Toy:
    """Hit for a protein of even length; its summary is the length and a
    label read from an auxiliary file (absent for some: nullable)."""

    name = "toy"
    ADAPTER_VERSION = 1
    SUMMARY_VERSION = 1
    #: How the summary misbehaves, for the contract tests.
    MODE = "ok"

    def __init__(self, aux: Path):
        self.aux = aux
        self.capabilities = Capabilities(feature_sets=FEATURE_SETS)

    @classmethod
    def declared_feature_sets(cls, identity):
        return FEATURE_SETS

    @classmethod
    def provided_feature_sets(cls, name):
        return ("toy.score",)

    def identity(self):
        return {
            "name": "toy",
            "adapter_version": 1,
            "auxiliary": {"labels.tsv": auxiliary_spec(self.aux)},
        }

    def auxiliary_sources(self):
        return {"labels.tsv": self.aux}

    def check(self, batch):
        return Refusals.none(len(batch))

    def run(self, batch, work_dir):
        keys = batch.proteins
        n = len(batch)
        lens = [len(s) for s in batch.sequences]
        hit = [x % 2 == 0 for x in lens]
        keep = pa.array(hit)
        scal = pa.table(
            {
                "content_id": keys.column("content_id"),
                "seq_digest": keys.column("seq_digest"),
                "feature_set": ["toy.score"] * n,
                "feature": ["length"] * n,
                "value": [float(x) for x in lens],
                "text": pa.nulls(n, pa.string()),
            }
        ).filter(keep).cast(RESULT_SCHEMAS["scalars"])
        return BatchResult(
            statuses(batch, "toy.score", [HIT if h else NO_HIT for h in hit]),
            {"scalars": scal},
        )

    @classmethod
    def summary_columns(cls, identity):
        return (
            SummaryColumn("toy.score", "toy_length", "int64", "length", "the length"),
            SummaryColumn(
                "toy.score", "toy_label", "string", "category", "a label",
                nullable_when_hit=True,
            ),
        )

    @classmethod
    def feature_summary(cls, ctx: SummaryContext) -> pa.Table:
        if cls.MODE == "raise":
            raise RuntimeError("boom")
        labels = dict(
            line.split("\t")
            for line in ctx.auxiliary("labels.tsv").read_text().splitlines()
        )
        rows = ctx.rows["toy.score"]
        by_key = {
            (c, bytes(d)): int(v)
            for c, d, v in zip(
                rows.column("content_id").to_pylist(),
                rows.column("seq_digest").to_pylist(),
                rows.column("value").to_pylist(),
            )
        }
        keys = ctx.keys
        if cls.MODE == "reversed":
            keys = keys.take(pa.array(range(keys.num_rows - 1, -1, -1)))
        lengths = [
            by_key.get((c, bytes(d)))
            for c, d in zip(
                keys.column("content_id").to_pylist(), keys.column("seq_digest").to_pylist()
            )
        ]
        if cls.MODE == "value_on_no_hit":
            lengths = [x if x is not None else 0 for x in lengths]
        out = keys.select(["content_id", "seq_digest"]).append_column(
            "toy_length", pa.array(lengths, pa.int64())
        )
        out = out.append_column(
            "toy_label",
            pa.array([labels.get(str(x)) if x is not None else None for x in lengths], pa.string()),
        )
        if cls.MODE == "wrong_type":
            out = out.set_column(2, "toy_length", pc.cast(out.column("toy_length"), pa.float64()))
        if cls.MODE == "extra_row":
            out = pa.concat_tables([out, out.slice(0, 1)])
        return out


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setitem(registry._REGISTERED, "toy", Toy)
    monkeypatch.setattr(Toy, "MODE", "ok")
    monkeypatch.setattr(Toy, "SUMMARY_VERSION", 1)
    aux = tmp_path / "labels.tsv"
    aux.write_text("6\tsix\n22\ttwenty-two\n")
    root = tmp_path / "cache"
    rep = annotate(PROTEINS, [Toy(aux)], cache_root=root)
    return Store.open(root, rep["toy"].identity_key)


def _ctx(store, proteins):
    keys = protein_keys(proteins).select(["content_id", "seq_digest"])
    snap = store.snapshot(["scalars"])
    st = snap.status.select(["content_id", "seq_digest", "feature_set", "state"])
    st = st.join(keys, ["content_id", "seq_digest"], join_type="inner")
    rows = snap.results["scalars"].join(keys, ["content_id", "seq_digest"], join_type="inner")
    return SummaryContext(dict(store.identity), keys, st, {"toy.score": rows}, store.auxiliary_path)


@pytest.mark.parametrize(
    "scope",
    [[], ["MKKLLP"], PROTEINS],  # empty, no hits, every kind
    ids=["empty", "no_hits", "mixed"],
)
def test_the_schema_is_the_declaration_whatever_the_scope(toy, scope):
    table, columns = run_summary(Toy, _ctx(toy, scope))
    assert table.column_names == ["content_id", "seq_digest", "toy_length", "toy_label"]
    assert table.schema.field("toy_length").type == pa.int64()
    assert table.num_rows == len(scope)


def test_one_row_per_key_in_key_order_with_nulls_where_not_hit(toy, monkeypatch):
    monkeypatch.setattr(Toy, "MODE", "reversed")  # answers out of order: reordered
    table, _ = run_summary(Toy, _ctx(toy, PROTEINS))
    want = protein_keys(PROTEINS).column("content_id").to_pylist()
    assert table.column("content_id").to_pylist() == want
    assert table.column("toy_length").to_pylist() == [22, 6, 6, 4]
    # MKKLLP: 6, hit; MAAW: 4, hit with no label (nullable when hit).
    assert table.column("toy_label").to_pylist() == ["twenty-two", "six", "six", None]
    table, _ = run_summary(Toy, _ctx(toy, ["MKTAYIAKQRQISFVKSHFSRQ", "MKKLLPA"]))
    assert table.column("toy_length").to_pylist() == [22, None]  # not cached: null


@pytest.mark.parametrize(
    "mode, says",
    [
        ("raise", "raised RuntimeError"),
        ("wrong_type", "is double, not int64"),
        ("extra_row", "rows for"),
        ("value_on_no_hit", "has a value where toy.score is not hit"),
    ],
)
def test_a_summary_that_breaks_the_contract_is_refused(toy, monkeypatch, mode, says):
    monkeypatch.setattr(Toy, "MODE", mode)
    with pytest.raises(AnnotatorContractError, match=says):
        run_summary(Toy, _ctx(toy, PROTEINS + ["MKKLLPA"]))


def test_a_summary_needs_an_int_version(toy, monkeypatch):
    monkeypatch.setattr(Toy, "SUMMARY_VERSION", "1")
    with pytest.raises(AnnotatorContractError, match="int SUMMARY_VERSION"):
        run_summary(Toy, _ctx(toy, PROTEINS))


def test_a_store_without_its_auxiliary_file_is_not_opened(toy, tmp_path):
    assert toy.auxiliary_path("labels.tsv").read_text().startswith("6\t")
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(toy.dir, elsewhere / toy.key)
    assert Store.open(elsewhere, toy.key).auxiliary_path("labels.tsv").is_file()
    copy = Store.open(elsewhere, toy.key).auxiliary_path("labels.tsv")
    copy.write_text("6\tsix\n")  # another size
    with pytest.raises(CacheError, match="missing or of the wrong size"):
        Store.open(elsewhere, toy.key)
    copy.unlink()
    with pytest.raises(CacheError, match="missing or of the wrong size"):
        Store.open(elsewhere, toy.key)


def test_an_auxiliary_file_changed_in_place_is_refused_before_it_is_read(toy, tmp_path):
    """Same size, other bytes: opening passes (it checks sizes), but the file
    is checked by content before a summary reads it (review of PR3a,
    2026-12-12)."""
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(toy.dir, elsewhere / toy.key)
    path = elsewhere / toy.key / "aux" / "labels.tsv"
    text = path.read_text()
    path.write_text(text.replace("six", "SIX"))
    assert path.stat().st_size == len(text)
    store = Store.open(elsewhere, toy.key)
    assert store.verify_auxiliary() and "changed since" in store.verify_auxiliary()[0]
    with pytest.raises(CacheError, match="changed since it was copied in"):
        store.auxiliary_path("labels.tsv")
    with pytest.raises(CacheError, match="changed since"):
        run_summary(Toy, _ctx(store, PROTEINS))
    assert Store.open(toy.root, toy.key).verify_auxiliary() == []


def test_an_auxiliary_file_of_other_bytes_is_never_copied_in(tmp_path, monkeypatch):
    monkeypatch.setitem(registry._REGISTERED, "toy", Toy)
    aux = tmp_path / "labels.tsv"
    aux.write_text("6\tsix\n")
    t = Toy(aux)
    ident = t.identity()
    aux.write_text("6\tSIX\n")  # same size, other bytes
    with pytest.raises(CacheError, match="is not the"):
        Store(tmp_path / "cache", ident, auxiliary={"labels.tsv": aux})


# ── through the feature table and the export ───────────────────────────


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    base = tmp_path_factory.mktemp("summary_atlas")
    _demux, run = atlas_run(base)
    build_atlas(run, block_rows=16)
    return open_atlas(run / "atlas")


def _publish(atlas_dir, root, key):
    from constellation.sequencing.transcriptome.annotate.workflow import annotate_atlas

    return annotate_atlas(
        atlas_dir, annotators=["orf_features"], min_reads=1, cache_root=root,
        use={"toy": key},
    )  # fmt: skip


def test_the_export_publishes_the_summary_and_its_version_moves_the_stage(
    atlas, tmp_path, monkeypatch
):
    from constellation.sequencing.transcriptome.annotate import workflow
    from constellation.sequencing.transcriptome.annotate.export import (
        read_features,
        read_record,
    )
    from constellation.sequencing.transcriptome.annotate.workflow import (
        proteins_in_scope,
        scope_of,
    )
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    monkeypatch.setitem(registry._REGISTERED, "toy", Toy)
    monkeypatch.setattr(workflow, "SEQUENCE_KEYED", (*workflow.SEQUENCE_KEYED, "toy"))
    copy = tmp_path / "atlas"
    shutil.copytree(Path(atlas.atlas_dir), copy, symlinks=True)
    a = open_atlas(copy)
    proteins = proteins_in_scope(a, scope_of(a, 1))
    aux = tmp_path / "labels.tsv"
    aux.write_text("1\tone\n")
    root = tmp_path / "cache"
    key = annotate(proteins, [Toy(aux)], cache_root=root)["toy"].identity_key

    _publish(copy, root, key)
    after = open_atlas(copy)
    ft = read_features(after)
    assert {"toy.score__toy_length", "toy.score__toy_label"} <= set(ft.column_names)
    hit = pc.equal(ft.column("toy.score__state"), "hit")
    assert pc.all(pc.is_valid(pc.filter(ft.column("toy.score__toy_length"), hit))).as_py()
    assert pc.all(
        pc.is_null(pc.filter(ft.column("toy.score__toy_length"), pc.invert(hit)))
    ).as_py()
    assert read_record(after)["providers"] == {"toy.score": "use:toy"}
    first = after.manifest.stages["annotation"]

    monkeypatch.setattr(Toy, "SUMMARY_VERSION", 2)  # the store is not recomputed
    _publish(copy, root, key)
    assert open_atlas(copy).manifest.stages["annotation"] != first

    monkeypatch.setattr(Toy, "MODE", "raise")
    revision = open_atlas(copy).revision
    with pytest.raises(AnnotatorContractError):
        _publish(copy, root, key)
    assert open_atlas(copy).revision == revision  # nothing published


def test_summary_reader_refuses_an_identity_it_cannot_read():
    """No silent fall back to the default summaries for a registered
    annotator (review of PR3a, 2026-12-12); a caller's own, unregistered
    annotator has none to fall back from."""
    from constellation.annotation.registry import UnknownIdentity, summary_reader

    with pytest.raises(UnknownIdentity, match="adapter version"):
        summary_reader({"name": "pfam", "adapter_version": 99})
    assert summary_reader({"name": "no_such_annotator", "adapter_version": 1}) is None
