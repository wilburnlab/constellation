"""The fit on PR A after the §1.3 merge (ladder-evidence plan, D54): a fitted
parameter set records the feature version it was fitted on (PR A's D53), and
a fit of labelled rows carries their experimental mark (PR A's D51, D52)."""

from __future__ import annotations

import json
import warnings
from functools import partial

import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder_fit import SETTINGS, _synthetic

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.search.ladder import fit as F
from constellation.massspec.search.ladder.scorer import FEATURE_SET
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

_fit_ladder = partial(F.fit_ladder, unverified=True)
_fit_offsets = partial(F.fit_offsets, unverified=True)

PATHS = ["the lighter forms of labelled ions", "the purity floor"]


def _write(table, path, paths=None):
    if "feature_version" not in table.column_names:  # as ladder_ion_rows writes them (D59)
        import pyarrow as pa

        table = table.append_column("feature_version", pa.array([FEATURE_SET["version"]] * table.num_rows, pa.int16()))
    if paths is not None:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                               EXPERIMENTAL_KEY: json.dumps(paths).encode()})  # fmt: skip
    pq.write_table(table, path)
    return path


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [w for w in caught if issubclass(w.category, ExperimentalWarning)]


@pytest.fixture(scope="module")
def rows():
    return _synthetic()


@pytest.fixture(scope="module")
def plain(rows, tmp_path_factory):
    ions, pairs, runs = rows
    d = tmp_path_factory.mktemp("plain")
    fit, marks = _quiet(_fit_ladder, _write(ions, d / "part-0.parquet"), pairs, runs, settings=SETTINGS,
                        work_dir=d / "work")  # fmt: skip
    return fit, marks


@pytest.fixture(scope="module")
def marked(rows, tmp_path_factory):
    ions, pairs, runs = rows
    d = tmp_path_factory.mktemp("marked")
    fit, marks = _quiet(_fit_ladder, _write(ions, d / "part-0.parquet", PATHS), pairs, runs, settings=SETTINGS,
                        work_dir=d / "work")  # fmt: skip
    return fit, marks


def test_a_fit_records_the_feature_version_it_was_fitted_on(plain):
    ps = plain[0].parameters
    assert ps.feature_version == FEATURE_SET["version"]
    assert ps.meta["feature_set"] == FEATURE_SET


def test_a_fit_of_marked_rows_is_marked_and_warns(marked):
    fit, warned = marked
    assert list(fit.parameters.meta["experimental"]) == PATHS
    assert json.loads(fit.trace.schema.metadata[EXPERIMENTAL_KEY]) == PATHS
    assert len(warned) == 1 and "EXPERIMENTAL" in str(warned[0].message)


def test_the_mark_is_in_the_parameters_key(plain, marked):
    # The same rows, marked or not, fit the same numbers: only the record differs.
    a, b = plain[0].parameters, marked[0].parameters
    assert a.params.keys() == b.params.keys()
    assert a.key() != b.key()


def test_a_fit_of_unmarked_rows_is_not_marked_and_does_not_warn(plain):
    fit, warned = plain
    assert "experimental" not in fit.parameters.meta
    assert EXPERIMENTAL_KEY not in (fit.trace.schema.metadata or {})
    assert warned == []


def test_offsets_of_marked_rows_mark_the_set(plain, tmp_path):
    ions, pairs, runs = _synthetic(seed=5, n_train=150, n_null=0, offsets=(-4.0, 6.0, 1.5, -0.5), prefix="new",
                                   acq0=200)  # fmt: skip
    (ps, weak), warned = _quiet(_fit_offsets, _write(ions, tmp_path / "part-0.parquet", PATHS[:1]), pairs, runs,
                                plain[0].parameters, settings=SETTINGS, work_dir=tmp_path / "w")  # fmt: skip
    assert list(ps.meta["experimental"]) == PATHS[:1]
    assert ps.feature_version == FEATURE_SET["version"]
    assert len(warned) == 1


def test_offsets_merge_a_marked_sets_paths_with_their_rows(marked, tmp_path):
    ions, pairs, runs = _synthetic(seed=5, n_train=150, n_null=0, offsets=(-4.0, 6.0, 1.5, -0.5), prefix="new",
                                   acq0=200)  # fmt: skip
    (ps, _), _ = _quiet(_fit_offsets, _write(ions, tmp_path / "part-0.parquet", ["another path", PATHS[0]]),
                        pairs, runs, marked[0].parameters, settings=SETTINGS, work_dir=tmp_path / "w")  # fmt: skip
    # One sorted list (D56), not the order first named.
    assert list(ps.meta["experimental"]) == sorted([*PATHS, "another path"])


def test_stamps_read_the_mark_of_every_file(rows, tmp_path):
    ions = rows[0].slice(0, 10)
    files = [_write(ions, tmp_path / "a.parquet", ["y", "x"]), _write(ions, tmp_path / "b.parquet"),
             _write(ions, tmp_path / "c.parquet", ["z", "y"])]  # fmt: skip
    experimental = F._stamps(files, SETTINGS, True)[4]
    assert experimental == ["x", "y", "z"]  # sorted, D56


def test_rows_of_the_previous_feature_version_are_refused(rows, tmp_path):
    """Pin: rows of feature version 4 (before PR A's review, D50: parity
    counted own positions out) name another quantity under the same columns;
    the fit refuses them by their stamp, saying to extract them again."""
    import pyarrow as pa
    from test_massspec_search_ladder_fit import _record

    ions = rows[0].slice(0, 10)
    rec = _record(100, "run0", SETTINGS.supply, SETTINGS.raw_ppm, SETTINGS.window_ppm)
    del rec["feature_set"]
    old = {**FEATURE_SET, "version": FEATURE_SET["version"] - 1}
    meta = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": b"k",
            b"x.massspec.feature_set": json.dumps(old).encode()}  # fmt: skip
    path = tmp_path / "old.parquet"
    pq.write_table(pa.Table.from_batches(ions.to_batches(), ions.schema.with_metadata(meta)), path)
    with pytest.raises(ValueError, match="extract the rows again"):
        F._stamps([path], SETTINGS, False)
