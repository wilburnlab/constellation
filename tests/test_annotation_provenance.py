"""Where a store's inputs came from (PR3a, plan §2.3).

An identity holds content only; the label a person reads, the source path,
its licence and attribution are the store's ``provenance.json``, written
once. A proteome store is published under a reference only when that
reference's FASTA is the one the store was made from, and without a
reference under the label it recorded, marked as such. A homology
stand-in that needs no mmseqs makes the stores.
"""

from __future__ import annotations

import shutil

import pyarrow as pa
import pytest

from constellation.annotation.base import BatchResult, statuses
from constellation.annotation.homology import Homology, proteome_target
from constellation.annotation.run import annotate
from constellation.annotation.schemas import HIT, RESULT_SCHEMAS
from constellation.annotation.store import Store

PROTEOME = ">a\nMKVLAAGIVALLLAAGCSS\n>b\nMSTNPKPQRKTKRNTNRRPQDVKFPGG\n"


class FakeHomology(Homology):
    """Homology's identity and provenance, with a fixed tool and one hit
    per protein in place of a search."""

    def __init__(self, target):
        super().__init__(target=target, threads=1, index=False)
        self._mmseqs = {"version": "fake-1", "sha256": "f" * 64}

    def run(self, batch, work_dir):
        n = len(batch)
        keys = batch.proteins
        lens = [len(s) for s in batch.sequences]
        hits = pa.table(
            {
                "content_id": keys.column("content_id"),
                "seq_digest": keys.column("seq_digest"),
                "feature_set": [self.name] * n,
                "database": [self.target.name] * n,
                "target": ["a"] * n,
                "rank": [1] * n,
                "identity": [1.0] * n,
                "aln_length": lens,
                "q_start": [0] * n,
                "q_end": lens,
                "q_len": lens,
                "t_start": [0] * n,
                "t_end": lens,
                "t_len": lens,
                "q_cov": [1.0] * n,
                "t_cov": [1.0] * n,
                "evalue": [1e-30] * n,
                "bits": [100.0] * n,
                "description": ["a"] * n,
            }
        ).cast(RESULT_SCHEMAS["hits"])
        return BatchResult(statuses(batch, self.name, [HIT] * n), {"hits": hits})


@pytest.fixture
def proteome(tmp_path, monkeypatch):
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    faa = tmp_path / "ref_a" / "protein.faa"
    faa.parent.mkdir()
    faa.write_text(PROTEOME)
    return faa


def _make(faa, label, root, proteins=("MKVLAAGIVALLLAAGCSS",)):
    h = FakeHomology(proteome_target(faa, label, licence="CC0", attribution="lab"))
    rep = annotate(list(proteins), [h], cache_root=root)
    return Store.open(root, rep["homology.proteome"].identity_key)


def test_provenance_is_written_once_and_never_keys_the_store(proteome, tmp_path):
    root = tmp_path / "cache"
    first = _make(proteome, "mouse@one", root)
    again = _make(proteome, "mouse-copy", root, proteins=("MKVLAAGIVALLLAAGCSS", "MSTNPK"))
    assert first.key == again.key  # one identity: the label is not content
    prov = Store.open(root, first.key).provenance
    assert prov["label"] == "mouse@one"  # the first run's, kept
    assert prov["source"] == str(proteome)
    assert prov["licence"] == "CC0" and prov["attribution"] == "lab"
    assert prov["labels_seen"] == ["mouse@one", "mouse-copy"]
    assert "label" not in str(first.identity)


def test_a_store_is_published_under_each_verified_handle(proteome, tmp_path):
    from constellation.sequencing.transcriptome.annotate.workflow import (
        Reference,
        proteome_label,
    )

    store = _make(proteome, "mouse@one", tmp_path / "cache")
    copy = tmp_path / "ref_b" / "protein.faa"
    copy.parent.mkdir()
    shutil.copy(proteome, copy)
    for handle, faa in (("mouse@one", proteome), ("mouse@two", copy)):
        ref = Reference(handle, faa.parent, faa, None)
        label, licence = proteome_label(store, ref)
        assert label == handle and licence == "CC0"


def test_a_reference_of_another_proteome_is_refused(proteome, tmp_path):
    from constellation.sequencing.transcriptome.annotate.workflow import (
        AnnotateError,
        Reference,
        proteome_label,
    )

    store = _make(proteome, "mouse@one", tmp_path / "cache")
    other = tmp_path / "ref_c" / "protein.faa"
    other.parent.mkdir()
    other.write_text(">z\nMQQQ\n")
    with pytest.raises(AnnotateError, match="is not the one store .* was made from"):
        proteome_label(store, Reference("rat@one", other.parent, other, None))


def test_without_a_reference_the_recorded_label_is_marked(proteome, tmp_path):
    from constellation.sequencing.transcriptome.annotate.workflow import proteome_label

    store = _make(proteome, "mouse@one", tmp_path / "cache")
    label, licence = proteome_label(store, None)
    assert label == "mouse@one (as recorded when the store was made)"
    assert licence == "CC0"


def test_a_copied_store_carries_its_provenance(proteome, tmp_path):
    root = tmp_path / "cache"
    store = _make(proteome, "mouse@one", root)
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(store.dir, elsewhere / store.key)
    assert Store.open(elsewhere, store.key).provenance["label"] == "mouse@one"
