"""One provider per feature set (PR3a, plan §2.1): ``resolve_providers``
on the plan's table and on each pair of its six rules."""

from __future__ import annotations

import pytest

from constellation.sequencing.transcriptome.annotate.workflow import (
    AnnotateError,
    resolve_providers,
)

SP = "homology.swissprot"
PR = "homology.proteome"
LEGACY = {"homology": (SP, PR)}  # a store of adapter 1 declares both


def resolve(asked, *, explicit=True, use=None, databases=("swissprot",), ref=True):
    return resolve_providers(
        asked,
        explicit=explicit,
        use_sets=use or {},
        databases=databases,
        has_reference=ref,
    )


# --- the plan's table ------------------------------------------------------


def test_defaults_with_a_legacy_store_run_nothing_of_homology():
    p = resolve(["homology", "disorder"], explicit=False, use=LEGACY)
    assert p.run == ["disorder"]
    assert p.by_set[SP] == p.by_set[PR] == "use:homology"
    assert p.by_set["disorder.summary"] == "run:disorder"


def test_a_target_store_and_the_shorthand_run_the_other_target():
    p = resolve(["homology"], use={SP: (SP,)})
    assert p.run == [PR]
    assert p.by_set == {SP: f"use:{SP}", PR: f"run:{PR}"}


def test_without_a_reference_the_implicit_proteome_is_omitted_and_noted():
    p = resolve(["homology"], use={SP: (SP,)}, ref=False)
    assert p.run == [] and p.by_set == {SP: f"use:{SP}"}
    assert any("homology.proteome omitted" in n for n in p.notes)


def test_two_stores_of_one_set_are_refused():
    with pytest.raises(AnnotateError, match=f"{PR} is provided twice"):
        resolve([], use={**LEGACY, PR: (PR,)})


def test_an_explicit_proteome_without_a_reference_is_refused():
    with pytest.raises(AnnotateError, match="needs --reference"):
        resolve([PR], ref=False)


def test_the_shorthand_and_a_target_are_one_run():
    p = resolve(["homology", SP], ref=False)
    assert p.run == [SP] and p.by_set == {SP: f"run:{SP}"}


# --- each rule, and the pairs that meet ------------------------------------


def test_expansion_follows_databases_and_the_reference():
    assert resolve(["homology"], databases=()).run == [PR]
    assert resolve(["homology"], databases=(), ref=False).run == []
    assert resolve(["homology"]).run == [SP, PR]
    with pytest.raises(AnnotateError, match="not a homology target"):
        resolve(["homology"], databases=("pdb",))


def test_a_store_provides_every_set_its_identity_declares():
    p = resolve(["disorder"], explicit=False, use={"disorder": ("disorder.summary", "disorder.regions")})
    assert p.run == [] and set(p.by_set.values()) == {"use:disorder"}


def test_explicit_store_beats_an_implicit_run_but_not_an_explicit_one():
    use = {"disorder": ("disorder.summary", "disorder.regions")}
    assert resolve(["disorder"], explicit=False, use=use).run == []
    with pytest.raises(AnnotateError, match="provided twice: by run:disorder and use:disorder"):
        resolve(["disorder"], explicit=True, use=use)
    with pytest.raises(AnnotateError, match="provided twice"):
        resolve([SP], use={SP: (SP,)})


def test_a_store_of_some_of_an_implicit_runs_sets_is_refused():
    with pytest.raises(AnnotateError, match="partly provided"):
        resolve(["disorder"], explicit=False, use={"disorder": ("disorder.summary",)})


def test_the_legacy_store_with_an_explicit_target_is_refused():
    with pytest.raises(AnnotateError, match="provided twice"):
        resolve([PR], use=LEGACY)


def test_an_implicit_target_omitted_for_its_input_is_not_refused_by_a_store():
    # rules 3 and 5: the store provides the set; nothing is run or refused.
    p = resolve(["homology"], use={PR: (PR,)}, ref=False)
    assert p.run == [SP] and p.by_set[PR] == f"use:{PR}"


def test_the_same_name_twice_is_one_provider():
    p = resolve(["disorder", "disorder", SP, SP])
    assert p.run == ["disorder", SP]


def test_every_set_has_exactly_one_provider():
    p = resolve(["homology", "disorder"], explicit=False, use={SP: (SP,)})
    assert sorted(p.by_set) == sorted([SP, PR, "disorder.summary", "disorder.regions"])
    assert all(v.startswith(("run:", "use:")) for v in p.by_set.values())
