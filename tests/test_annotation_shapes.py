"""The ``domains`` and ``terms`` result shapes (PR3.0 P1): their tables,
what the contract holds every row of them to, the store reading them
(and reading a store written before them), and their feature-table
summaries."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pytest

from constellation.annotation import schemas as S
from constellation.annotation.base import (
    AnnotatorContractError,
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    check_batch_result,
    statuses,
)
from constellation.annotation.keys import protein_keys
from constellation.annotation.store import Store
from constellation.core.io.schemas import get_schema

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
PROTS = ["MKTAYIAKQRQISFVKSHFSRQ", "MAAVLLW", "MKWKLLLLKWK"]


def domain_rows(keys: pa.Table, rows: list[dict]) -> pa.Table:
    """Domain rows for proteins of ``keys`` by position: each dict names
    ``p`` (the protein's row) and any column to change from a valid one."""
    out = {n: [] for n in S.ANNOTATION_DOMAIN_TABLE.names}
    for r in rows:
        p = r.pop("p")
        base = {
            "content_id": keys.column("content_id")[p].as_py(),
            "seq_digest": keys.column("seq_digest")[p].as_py(),
            "feature_set": "toy.domains",
            "database": "toydb",
            "accession": "TD0001.1",
            "name": "Toy",
            "description": "a toy domain",
            "rank": 0,
            "env_start": 2,
            "env_end": 6,
            "ali_start": 3,
            "ali_end": 6,
            "hmm_start": 0,
            "hmm_end": 3,
            "model_length": 10,
            "bits": 25.5,
            "bias": 0.1,
            "i_evalue": 1e-6,
            "c_evalue": 1e-7,
            "hit_bits": 26.0,
            "hit_evalue": 1e-6,
        }
        base.update(r)
        for n in out:
            out[n].append(base[n])
    return pa.table(out, schema=S.ANNOTATION_DOMAIN_TABLE)


def term_rows(keys: pa.Table, rows: list[dict]) -> pa.Table:
    out = {n: [] for n in S.ANNOTATION_TERM_TABLE.names}
    for r in rows:
        p = r.pop("p")
        base = {
            "content_id": keys.column("content_id")[p].as_py(),
            "seq_digest": keys.column("seq_digest")[p].as_py(),
            "feature_set": "toy.terms",
            "namespace": "GO",
            "term": "GO:0005509",
            "label": None,
            "source": "GOs",
            "evidence": None,
        }
        base.update(r)
        for n in out:
            out[n].append(base[n])
    return pa.table(out, schema=S.ANNOTATION_TERM_TABLE)


class Toy:
    """Domains on proteins 0 and 2 and terms on protein 0, or whatever
    ``domains`` / ``terms`` rows it is given."""

    name = "toy"
    ADAPTER_VERSION = 1

    def __init__(self, domains=None, terms=None) -> None:
        self.domains = domains
        self.terms = terms
        self.capabilities = Capabilities(
            feature_sets=(
                FeatureSet("toy.domains", "domains", ("toydb",)),
                FeatureSet("toy.terms", "terms", ("GO", "EC")),
            )
        )

    def identity(self):
        return {"name": self.name, "adapter_version": self.ADAPTER_VERSION}

    def check(self, batch):
        raise NotImplementedError

    def run(self, batch, work_dir):
        keys = batch.proteins
        doms = domain_rows(
            keys,
            self.domains
            if self.domains is not None
            else [
                {"p": 0},
                {
                    "p": 0,
                    "rank": 1,
                    "env_start": 10,
                    "env_end": 20,
                    "ali_start": 11,
                    "ali_end": 19,
                    "accession": "TD0002.1",
                    "name": "Other",
                },
                {"p": 2},
            ],
        )
        terms = term_rows(
            keys,
            self.terms
            if self.terms is not None
            else [
                {"p": 0},
                {"p": 0, "term": "GO:0005524"},
                {"p": 0, "namespace": "EC", "term": "2.7.7.7", "source": "EC"},
            ],
        )
        hit_d = set(doms.column("content_id").to_pylist())
        hit_t = set(terms.column("content_id").to_pylist())
        ids = keys.column("content_id").to_pylist()
        status = pa.concat_tables(
            [
                statuses(
                    batch,
                    "toy.domains",
                    [S.HIT if c in hit_d else S.NO_HIT for c in ids],
                ),
                statuses(
                    batch, "toy.terms", [S.HIT if c in hit_t else S.NO_HIT for c in ids]
                ),
            ]
        )
        return BatchResult(status, {"domains": doms, "terms": terms})


def checked(toy: Toy) -> BatchResult:
    b = Batch("b0", protein_keys(PROTS))
    return check_batch_result(toy, b, toy.run(b, Path(".")))


# -- the tables ---------------------------------------------------------


def test_the_new_tables_are_registered_and_pinned():
    assert S.RESULT_SCHEMAS["domains"] is S.ANNOTATION_DOMAIN_TABLE
    assert S.RESULT_SCHEMAS["terms"] is S.ANNOTATION_TERM_TABLE
    assert get_schema("AnnotationDomainTable") is S.ANNOTATION_DOMAIN_TABLE
    assert get_schema("AnnotationTermTable") is S.ANNOTATION_TERM_TABLE
    assert S.ANNOTATION_DOMAIN_TABLE.names[3:] == [
        "database",
        "accession",
        "name",
        "description",
        "rank",
        "env_start",
        "env_end",
        "ali_start",
        "ali_end",
        "hmm_start",
        "hmm_end",
        "model_length",
        "bits",
        "bias",
        "i_evalue",
        "c_evalue",
        "hit_bits",
        "hit_evalue",
    ]
    assert S.ANNOTATION_TERM_TABLE.names[3:] == [
        "namespace",
        "term",
        "label",
        "source",
        "evidence",
    ]
    assert set(S.FEATURE_COLUMNS) == set(S.RESULT_SCHEMAS)
    for shape, col in S.FEATURE_COLUMNS.items():
        assert col in S.RESULT_SCHEMAS[shape].names


def test_a_feature_set_of_either_shape_is_declared():
    FeatureSet("x.d", "domains", ("pfam",))
    FeatureSet("x.t", "terms", ("GO",))
    with pytest.raises(ValueError, match="only scalars hold text"):
        FeatureSet("x.t", "terms", ("GO",), text_features=("GO",))


# -- the contract -------------------------------------------------------


def test_good_domains_and_terms_pass():
    res = checked(Toy())
    assert res.results["domains"].num_rows == 3
    assert res.results["terms"].num_rows == 3


@pytest.mark.parametrize(
    "change, what",
    [
        ({"env_start": 6, "env_end": 2}, "envelope"),
        ({"env_start": -1}, "envelope"),
        ({"env_end": 23}, "envelope"),  # protein 0 is 22 residues
        ({"ali_start": 4, "ali_end": 4}, "alignment"),
        ({"hmm_end": 11}, "model span"),
        ({"ali_start": 1, "ali_end": 5}, "leaves its envelope"),
        # Review of PR3.0, 2026-12-10: a lone end, a negative start beside a
        # null end, and a rank that is not 0, 1, ... passed.
        ({"ali_start": None, "ali_end": 500}, "alignment has one end"),
        ({"hmm_start": -1, "hmm_end": None}, "model span has one end"),
        ({"model_length": 0, "hmm_start": None, "hmm_end": None}, "model length"),
        ({"rank": -1}, "ranks are not 0, 1"),
        ({"rank": 1}, "ranks are not 0, 1"),
    ],
)
def test_a_domain_off_its_protein_or_model_is_refused(change, what):
    with pytest.raises(AnnotatorContractError, match=what):
        checked(Toy(domains=[{"p": 0, **change}]))


def test_a_domain_at_the_protein_end_is_on_it():
    checked(
        Toy(
            domains=[
                {"p": 0, "env_start": 20, "env_end": 22, "ali_start": 20, "ali_end": 22}
            ]
        )
    )


def test_optional_spans_may_be_null():
    checked(
        Toy(
            domains=[
                {
                    "p": 0,
                    "ali_start": None,
                    "ali_end": None,
                    "hmm_start": None,
                    "hmm_end": None,
                    "model_length": None,
                    "c_evalue": None,
                }
            ]
        )
    )


def test_a_domain_rank_given_twice_is_refused():
    with pytest.raises(AnnotatorContractError, match="repeat a rank"):
        checked(
            Toy(
                domains=[
                    {"p": 0},
                    {
                        "p": 0,
                        "env_start": 8,
                        "env_end": 9,
                        "ali_start": None,
                        "ali_end": None,
                    },
                ]
            )
        )


def test_domain_ranks_follow_the_protein():
    second = {
        "env_start": 10,
        "env_end": 20,
        "ali_start": 11,
        "ali_end": 19,
        "accession": "TD0002.1",
    }
    # Ranked against the envelopes: refused.
    with pytest.raises(AnnotatorContractError, match="envelope start"):
        checked(Toy(domains=[{"p": 0, "rank": 1}, {"p": 0, "rank": 0, **second}]))
    # Ranks with a gap: refused.
    with pytest.raises(AnnotatorContractError, match="ranks are not 0, 1"):
        checked(Toy(domains=[{"p": 0}, {"p": 0, "rank": 2, **second}]))
    # At one envelope start, by accession.
    same_start = {**second, "env_start": 2, "ali_start": 3, "ali_end": 6}
    with pytest.raises(AnnotatorContractError, match="then accession"):
        checked(
            Toy(
                domains=[
                    {"p": 0, "rank": 1},
                    {"p": 0, "rank": 0, **same_start, "accession": "TD0009.1"},
                ]
            )
        )
    checked(Toy(domains=[{"p": 0}, {"p": 0, "rank": 1, **same_start}]))
    # Each protein ranks from 0.
    checked(Toy(domains=[{"p": 0}, {"p": 0, "rank": 1, **second}, {"p": 2}]))


def test_a_term_given_twice_is_refused_but_from_two_fields_is_two():
    checked(Toy(terms=[{"p": 0}, {"p": 0, "source": "other_field"}]))
    with pytest.raises(AnnotatorContractError, match="repeat a namespace/term/source"):
        checked(Toy(terms=[{"p": 0}, {"p": 0}]))


def test_an_undeclared_database_or_namespace_is_refused():
    with pytest.raises(AnnotatorContractError, match="undeclared features"):
        checked(Toy(domains=[{"p": 0, "database": "otherdb"}]))
    with pytest.raises(AnnotatorContractError, match="undeclared features"):
        checked(Toy(terms=[{"p": 0, "namespace": "KEGG_ko"}]))


def test_a_hit_rows_database_is_now_held_to_its_declaration():
    class Hits:
        name = "hits"
        capabilities = Capabilities(
            feature_sets=(FeatureSet("h.x", "hits", ("db@1",)),)
        )

        def identity(self):
            return {"name": "hits", "adapter_version": 1}

        def run(self, batch, work_dir):
            k = batch.proteins
            row = {n: [None] for n in S.ANNOTATION_HIT_TABLE.names}
            row.update(
                content_id=[k.column("content_id")[0].as_py()],
                seq_digest=[k.column("seq_digest")[0].as_py()],
                feature_set=["h.x"],
                database=["other@2"],
                target=["t"],
                rank=[0],
                identity=[1.0],
                aln_length=[5],
                q_start=[0],
                q_end=[5],
                q_len=[5],
                t_start=[0],
                t_end=[5],
                t_len=[5],
                q_cov=[1.0],
                t_cov=[1.0],
                evalue=[1e-9],
                bits=[40.0],
            )
            st = [S.HIT] + [S.NO_HIT] * (len(batch) - 1)
            return BatchResult(
                statuses(batch, "h.x", st),
                {"hits": pa.table(row, schema=S.ANNOTATION_HIT_TABLE)},
            )

    b = Batch("b0", protein_keys(PROTS))
    with pytest.raises(AnnotatorContractError, match="undeclared features"):
        check_batch_result(Hits(), b, Hits().run(b, Path(".")))


# -- the store ----------------------------------------------------------


def test_the_store_keeps_and_reads_both_shapes(tmp_path):
    toy = Toy()
    st = Store(tmp_path, toy.identity())
    st.commit("b1", checked(toy), now=T0)
    snap = st.snapshot()
    assert snap.results["domains"].num_rows == 3
    assert snap.results["terms"].num_rows == 3
    assert snap.results["domains"].schema.equals(S.ANNOTATION_DOMAIN_TABLE)
    assert sorted(snap.results["terms"].column("term").to_pylist()) == [
        "2.7.7.7",
        "GO:0005509",
        "GO:0005524",
    ]


def test_a_store_written_before_the_shapes_reads_them_as_empty(tmp_path):
    # A batch from before PR3 has files of the old shapes only.
    toy = Toy()
    st = Store(tmp_path, toy.identity())
    res = checked(toy)
    st.commit("b1", BatchResult(res.status, {}), now=T0)  # no rows written
    for b in st.batch_ids():
        assert not list((st.batches_dir / b).glob("domains.parquet"))
    snap = st.snapshot()
    assert snap.results["domains"].num_rows == 0
    assert snap.results["domains"].schema.equals(S.ANNOTATION_DOMAIN_TABLE)
    assert snap.results["terms"].schema.equals(S.ANNOTATION_TERM_TABLE)


# -- the feature table's summaries --------------------------------------


def test_domain_and_term_summaries_per_protein():
    from constellation.sequencing.transcriptome.annotate.features import (
        _per_protein_domains,
        _per_protein_terms,
    )

    res = checked(Toy())
    per, descs = _per_protein_domains(res.results["domains"], ("toydb",))
    keys = protein_keys(PROTS)
    by = {c: i for i, c in enumerate(keys.column("content_id").to_pylist())}
    got = {
        by[c]: (n, a)
        for c, n, a in zip(
            per.column("content_id").to_pylist(),
            per.column("toydb_n").to_pylist(),
            per.column("toydb_architecture").to_pylist(),
        )
    }
    assert got == {0: (2, "Toy Other"), 2: (1, "Toy")}
    assert [d.name for d in descs] == ["toydb_n", "toydb_architecture"]

    per, descs = _per_protein_terms(res.results["terms"], ("GO", "EC"))
    row = per.to_pylist()[0]
    assert (row["GO_n"], row["EC_n"]) == (2, 1)
