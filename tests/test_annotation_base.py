"""The annotator contract (``annotation.base``) and the registry."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pytest

from constellation.annotation import registry
from constellation.annotation.base import (
    RESIDUE_NOT_ACCEPTED,
    STANDARD_RESIDUES,
    TOO_LONG,
    TOO_SHORT,
    Annotator,
    AnnotatorContractError,
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    Refusals,
    check_batch_result,
    check_identity,
    identity_key,
    refuse_by_sequence,
    statuses,
)
from constellation.annotation.keys import protein_keys
from constellation.annotation.schemas import (
    ANNOTATION_SCALAR_TABLE,
    FAILED,
    HIT,
    NO_HIT,
    REFUSED,
)

PROTEINS = ["MKTAYIAKQR", "MXLLV", "MUUA", "MK", "ACDEFGHIKLMNPQRSTVWY" * 3]


class Fraction:
    """A toy annotator: the fraction of K residues, a hit when there is one."""

    name = "toy"
    ADAPTER_VERSION = 1

    def __init__(self, *, threshold: float = 0.0) -> None:
        self.threshold = threshold
        self.capabilities = Capabilities(
            feature_sets=(FeatureSet("toy.lysine", "scalars", ("fraction_k",)),),
            alphabet=STANDARD_RESIDUES,
            min_length=3,
            max_length=50,
        )

    def identity(self):
        return {
            "name": self.name,
            "adapter_version": self.ADAPTER_VERSION,
            "threshold": self.threshold,
        }

    def check(self, batch):
        return refuse_by_sequence(batch, self.capabilities)

    def run(self, batch, work_dir):
        fracs = [s.count("K") / len(s) for s in batch.sequences]
        states = [HIT if f > self.threshold else NO_HIT for f in fracs]
        hit = [i for i, s in enumerate(states) if s == HIT]
        rows = batch.take(hit).proteins
        scalar = pa.table(
            {
                "content_id": rows.column("content_id"),
                "seq_digest": rows.column("seq_digest"),
                "feature_set": ["toy.lysine"] * len(hit),
                "feature": ["fraction_k"] * len(hit),
                "value": [fracs[i] for i in hit],
                "text": pa.nulls(len(hit), pa.string()),
            }
        )
        return BatchResult(statuses(batch, "toy.lysine", states), {"scalars": scalar})


def batch(proteins=PROTEINS):
    return Batch("b0", protein_keys(proteins))


def taken(b):
    return b.take(Fraction().check(b).taken)


def test_a_toy_meets_the_protocol():
    assert isinstance(Fraction(), Annotator)


def test_refusals_by_alphabet_and_length():
    r = Fraction().check(batch())
    assert r.reasons == (
        None,
        RESIDUE_NOT_ACCEPTED,
        RESIDUE_NOT_ACCEPTED,
        TOO_SHORT,
        TOO_LONG,
    )
    assert r.details[1:3] == ("X", "U")
    assert r.taken == [0]


def test_refusals_first_map_wins_and_bounds():
    r = Refusals.from_map(3, {1: ("a", "x")}, {1: ("b", "y"), 2: ("c", "z")})
    assert r.reasons == (None, "a", "c")
    with pytest.raises(IndexError):
        Refusals.from_map(2, {2: ("a", "x")})


def test_a_batch_refuses_a_protein_twice_and_a_wrong_table():
    with pytest.raises(ValueError, match="twice"):
        batch(["MKV", "MKV"])
    with pytest.raises(ValueError, match="PROTEIN_KEY_TABLE"):
        Batch("b", pa.table({"protein": ["MKV"]}))


def test_a_good_result_passes_and_is_cast():
    b = taken(batch(["MKKV", "MAAV", "MKV"]))
    out = check_batch_result(Fraction(), b, Fraction().run(b, Path(".")))
    assert out.status.column("state").to_pylist() == [HIT, NO_HIT, HIT]
    assert out.results["scalars"].schema.equals(ANNOTATION_SCALAR_TABLE)
    assert out.results["scalars"].num_rows == 2


def _broken(b, **change):
    good = Fraction().run(b, Path("."))
    return BatchResult(
        change.get("status", good.status), change.get("results", good.results)
    )


def test_a_missing_or_extra_state_is_refused():
    b = taken(batch(["MKKV", "MAAV"]))
    good = Fraction().run(b, Path("."))
    with pytest.raises(AnnotatorContractError, match="states for"):
        check_batch_result(Fraction(), b, _broken(b, status=good.status.slice(0, 1)))
    other = statuses(
        Batch("x", protein_keys(["MKKV", "MQQQ"])), "toy.lysine", [HIT, NO_HIT]
    )
    with pytest.raises(AnnotatorContractError, match="not in batch"):
        check_batch_result(Fraction(), b, _broken(b, status=other))


def test_an_undeclared_feature_set_is_refused():
    b = taken(batch(["MKKV"]))
    with pytest.raises(AnnotatorContractError, match="undeclared"):
        check_batch_result(
            Fraction(),
            b,
            _broken(b, status=statuses(b, "toy.other", [NO_HIT]), results={}),
        )


def test_a_failed_state_needs_a_reason():
    b = taken(batch(["MAAV"]))
    with pytest.raises(AnnotatorContractError, match="reason"):
        check_batch_result(
            Fraction(), b, _broken(b, status=statuses(b, "toy.lysine", [FAILED]))
        )
    ok = check_batch_result(
        Fraction(),
        b,
        _broken(b, status=statuses(b, "toy.lysine", [FAILED], ["tool crashed"])),
    )
    assert ok.status.column("state").to_pylist() == [FAILED]


def test_a_run_time_refusal_is_allowed_with_a_reason():
    b = taken(batch(["MAAV"]))
    out = check_batch_result(
        Fraction(),
        b,
        _broken(b, status=statuses(b, "toy.lysine", [REFUSED], ["tool says no"])),
    )
    assert out.status.column("reason").to_pylist() == ["tool says no"]


def test_rows_only_for_hits_and_every_hit_has_rows():
    b = taken(batch(["MKKV", "MAAV"]))
    good = Fraction().run(b, Path("."))
    # Rows for a no_hit:
    with pytest.raises(AnnotatorContractError, match="not hit"):
        check_batch_result(
            Fraction(),
            b,
            _broken(b, status=statuses(b, "toy.lysine", [NO_HIT, NO_HIT])),
        )
    # A hit without rows:
    with pytest.raises(AnnotatorContractError, match="no result rows"):
        check_batch_result(
            Fraction(), b, _broken(b, status=statuses(b, "toy.lysine", [HIT, HIT]))
        )
    # A wrong shape:
    with pytest.raises(AnnotatorContractError, match="not that table|is scalars"):
        check_batch_result(
            Fraction(), b, _broken(b, results={"regions": good.results["scalars"]})
        )


def test_identity_is_plain_data_and_keys_differ_by_parameter():
    assert identity_key(Fraction().identity()) == identity_key(Fraction().identity())
    assert identity_key(Fraction(threshold=0.1).identity()) != identity_key(
        Fraction().identity()
    )
    with pytest.raises(AnnotatorContractError, match="adapter_version"):
        check_identity({"name": "x"})
    with pytest.raises(AnnotatorContractError, match="JSON"):
        check_identity({"name": "x", "adapter_version": 1, "path": object()})


def test_feature_sets_are_validated():
    with pytest.raises(ValueError, match="shape"):
        FeatureSet("x", "matrix", ("f",))
    with pytest.raises(ValueError, match="each once"):
        Capabilities(feature_sets=(FeatureSet("x", "scalars", ("f",)),) * 2)


def test_registry_builds_and_checks(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTERED", {})
    registry.register("toy", Fraction)
    assert "toy" in registry.available()
    built = registry.annotator("toy", threshold=0.2)
    assert built.threshold == 0.2
    with pytest.raises(ValueError, match="already"):
        registry.register("toy", Fraction)
    with pytest.raises(ValueError, match="unknown annotator"):
        registry.annotator("nope")

    class Misnamed(Fraction):
        name = "other"

    registry.register("misnamed", Misnamed)
    with pytest.raises(ValueError, match="registered as"):
        registry.annotator("misnamed")
