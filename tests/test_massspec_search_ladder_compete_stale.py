"""Competition refuses a stale search space (ladder-evidence §3.10, C35; PI,
2026-12-28, on the Claude review of decisions 117–120, boundaries F6).

Every other reader of a search space made by older code warns (``peptide_families``,
``targets_from_library``, ``subset_proteins``); ``compete_ladder`` did not
check one at all, so targets and families saved over a stale space and
competed in a later process were taken, though such a space's decoys and
routes are not what the families and margins assume. It now refuses: the
library where given, and the space the families and targets record they came
from. Families made before that record are refused by their fingerprint's
version (6).

The refusal comes before the bundle or the parameters are read, so these
tests give neither.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import FAMILY_POPULATION_KEY, peptide_families
from constellation.massspec.library.search_space import Digestion, SearchSpaceSettings, build_search_space
from constellation.massspec.quant.targets import targets_from_library
from constellation.massspec.search.ladder.compete import compete_ladder

STALE = r"stale search space|search space has layout 3|rebuild it"


def _space(tmp_path: Path):
    path = tmp_path / "p.fasta"
    path.write_text(">P1\nMAGKAPEPTIDEKAPEPTIDKAG\n>P2\nMAGKSAMPLEIVDEKGG\n")
    settings = SearchSpaceSettings(digestion=Digestion(missed_cleavages=0, min_length=5, max_length=30), rules=(),
                                   charges=(2,), min_mz=0.0, max_mz=1e9, decoys=(DecoySet(),))  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_search_space([path], settings)


def _stale(lib, layout=3):
    """``lib`` as layout-3 code wrote it."""
    record = dict(lib.metadata["x.constellation.search_space"])
    record["layout"] = layout
    return lib.with_metadata({"x.constellation.search_space": record})


def _quiet(fn, *a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a)


def _compete(tmp_path, targets, families, **kw):
    return compete_ladder(tmp_path / "no-bundle", targets, families, None, **kw)


def test_a_stale_library_is_refused(tmp_path):
    lib = _space(tmp_path)
    stale = _stale(lib)
    with pytest.raises(ValueError, match=STALE):
        _compete(tmp_path, targets_from_library(lib), peptide_families(lib), library=stale)


def test_families_of_a_stale_space_are_refused_without_the_space(tmp_path):
    lib = _space(tmp_path)
    families = _quiet(peptide_families, _stale(lib))
    with pytest.raises(ValueError, match=STALE):
        _compete(tmp_path, targets_from_library(lib), families)


def test_targets_of_a_stale_space_are_refused_without_the_space(tmp_path):
    lib = _space(tmp_path)
    targets = _quiet(targets_from_library, _stale(lib))
    with pytest.raises(ValueError, match=STALE):
        _compete(tmp_path, targets, peptide_families(lib))


def test_families_made_before_the_record_are_refused(tmp_path):
    """A table of fingerprint version 5 records no space; it is refused by
    its version, as any family table of an older version is."""
    lib = _space(tmp_path)
    families = peptide_families(lib)
    stamp = families.schema.metadata[FAMILY_POPULATION_KEY].decode()
    old = "v5." + stamp.split(".", 1)[1]
    meta = {k: v for k, v in families.schema.metadata.items() if not k.startswith(b"x.massspec.search_space")}
    families = families.replace_schema_metadata({**meta, FAMILY_POPULATION_KEY: old.encode()})
    with pytest.raises(ValueError, match="not one this code makes"):
        _compete(tmp_path, targets_from_library(lib), families)


def test_a_current_space_passes_the_check(tmp_path):
    """Nothing about a current space is refused: the call goes on to the
    bundle, which this test does not give."""
    lib = _space(tmp_path)
    with pytest.raises(Exception) as caught:
        _compete(tmp_path, targets_from_library(lib), peptide_families(lib), library=lib)
    assert "stale" not in str(caught.value) and "rebuild" not in str(caught.value), caught.value


def test_other_readers_still_warn_and_do_not_refuse(tmp_path):
    stale = _stale(_space(tmp_path))
    with pytest.warns(UserWarning, match="has layout 3"):
        peptide_families(stale)
    with pytest.warns(UserWarning, match="has layout 3"):
        targets_from_library(stale)
