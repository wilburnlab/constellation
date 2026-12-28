"""The ladder scorer (PR A) on §1.3's fragment envelope (merged at 0aed855;
ladder-evidence plan, "PR A on §1.3"). Each test fails on PR A before the
merge (7955ae2): an ion's own isotopes leave its shadows (feature version 4),
labels §1.3 refuses are refused by ``score_ladder`` too, a labelled plan
warns once and every ladder output, the precursor scores among them, is
marked experimental, and the ladder's key names the own-isotope settings and
the chemistry. The own positions are checked against the independent oracle
(``_own_isotope_oracle_f13e``, numpy and math only)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.massspec.search.ladder import ladder_precursor_scores
from _ladder_own import own_shifts
from test_massspec_search_ladder import PEPTIDE, _bundle, _ladder, _ms2, _pmz
from test_massspec_search_ladder_rereview import _flat, _ion
from test_massspec_search_ladder_review import _ps, _sc, _target

E, I = "ladder_evidence", "ladder_ions"
EXPERIMENTAL = b"x.massspec.sweep.experimental"  # sweep.queries.EXPERIMENTAL_KEY, frozen here
LABELLED = "<15N>LVNELTEFAK"
SP = 1.000495


def _labelled_ladder(seq: str) -> np.ndarray:
    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.peptide.ions import fragment_ladder

    t, _ = fragment_ladder(parse_proforma(seq), max_fragment_charge=1, return_tensor=False)
    keep = np.isin(t.column("ion_type").to_numpy(), [1, 4]) & t.column("loss_id").is_null().to_numpy(
        zero_copy_only=False)  # fmt: skip
    return np.sort(t.column("mz_theoretical").to_numpy()[keep])


def _scan(tmp_path, name, seq):
    pmz = _pmz(seq, 2)
    theo = _labelled_ladder(seq)
    rng = np.random.default_rng(7)
    mz = np.concatenate([theo[1:-1], rng.uniform(200.0, 1400.0, 30)])
    s = _ms2(2, 600.0, mz, 10 ** rng.uniform(3.0, 5.0, mz.size), pmz)
    s["tic"] = 1e6
    from constellation.massspec.precursor_major import build_precursor_major

    bundle = _bundle(tmp_path, [s], name)
    build_precursor_major(bundle)
    return bundle, pmz


def _experimental(warned) -> list:
    return [w for w in warned if w.category.__name__ == "ExperimentalWarning"]


# ── v4: an ion's own isotopes are not its shadows ──────────────────────


def test_the_feature_set_is_version_4_or_later_on_every_row(tmp_path):
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    assert FEATURE_SET["version"] == 5  # 3 before §1.3; 5 since D50
    bundle, pmz = _scan(tmp_path, "v4", PEPTIDE)
    r = _sc(bundle, _target(PEPTIDE, precursor_mz=pmz), _ps(_flat(np.random.default_rng(1))), mu_run=0.0)
    for name in (E, I):
        assert set(r.table(name).column("feature_version").to_pylist()) == {5}
    assert all("/v5/" in e for e in ladder_precursor_scores(r.table(E)).column("engine").to_pylist())


@pytest.mark.parametrize("k", [0, 1, 6, 8])
def test_an_unlabelled_ions_own_upper_positions_are_neither_hits_nor_exposed(tmp_path, k):
    """Every one of the ion's 40 shadow positions holds a point: the chance
    count and exposure are 40 less its own positions, which the independent
    oracle names (positive shifts only: an unlabelled ion has no isotope
    below M0). Before, 40 and 40."""
    it, _, num, fz, theo = _ladder(PEPTIDE)
    a = float(theo[k])
    mine = own_shifts(PEPTIDE, int(it[k]), int(num[k]), int(fz[k]), a)
    assert all(s > 0 for s in mine)
    shifts = [s for s in range(-23, 24) if abs(s) >= 4]
    mz = [a] + [a + s * SP / int(fz[k]) for s in shifts]
    pmz = _pmz(PEPTIDE, 2)
    s = _ms2(2, 600.0, np.asarray(mz), np.asarray([1e5] + [1e4] * 40, np.float64), pmz, lo=50.0, hi=2000.0)
    s["tic"] = 1e6
    bundle = _bundle(tmp_path, [s], f"own{k}")
    row = _ion(_sc(bundle, _target(PEPTIDE, precursor_mz=pmz), _ps(_flat(np.random.default_rng(2))), mu_run=0.0),
               a)  # fmt: skip
    n = 40 - len(mine)
    assert (row["chance_count"], row["shadow_exposed"], row["shadow_exposed_hits"]) == (n, n, n), sorted(mine)


def test_the_oracle_puts_own_positions_on_large_ions_and_none_on_small_ones():
    """The floor (10⁻⁶) decides: a small b ion's M+4 is below it, a large
    y ion's M+4 above it, so the cases above test both sides."""
    it, _, num, fz, theo = _ladder(PEPTIDE)
    counts = [len(own_shifts(PEPTIDE, int(it[k]), int(num[k]), int(fz[k]), float(theo[k]))) for k in range(theo.size)]
    assert min(counts) == 0 and max(counts) > 0


# ── CHEMISTRY_REVISION 6: what §1.3 refuses, the ladder refuses ────────


@pytest.mark.parametrize("label, match", [("<12C>", "not heavier than"), ("<13C><13C>", "both name"),
                                          ("<D><2H>", "both name")])  # fmt: skip
def test_a_depleted_or_repeated_global_label_is_refused_by_the_scorer(tmp_path, label, match):
    bundle, pmz = _scan(tmp_path, "refuse", PEPTIDE)
    with pytest.raises(ValueError, match=match):
        _sc(bundle, _target(f"{label}{PEPTIDE}", precursor_mz=pmz), _ps(_flat(np.random.default_rng(3))), mu_run=0.0)


# ── a labelled plan is experimental, through every output ──────────────


@pytest.mark.parametrize("layout, workers", [("scan_major", 1), ("precursor_major", 1), ("precursor_major", 2),
                                             ("scan_major", 2)])  # fmt: skip
def test_a_labelled_target_warns_once_and_marks_every_ladder_output(tmp_path, layout, workers):
    bundle, pmz = _scan(tmp_path, "lab", LABELLED)
    ps = _ps(_flat(np.random.default_rng(4)))
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        r = score_ladder_at(bundle, LABELLED, pmz, ps, layout=layout, workers=workers, work_dir=tmp_path / "w")
    assert len(_experimental(warned)) == 1
    for name in (E, I):
        meta = r.metadata[name]
        assert EXPERIMENTAL in meta and json.loads(meta[EXPERIMENTAL])
        assert r.table(name).schema.metadata.get(EXPERIMENTAL) == meta[EXPERIMENTAL]
    assert r.table(E).num_rows > 0
    # The marker is in the ladder's key (its record's sweep stamps).
    record = json.loads(r.metadata[E][b"x.massspec.ladder"])
    assert "x.massspec.sweep.experimental" in record["sweep"]["stamps"]


def score_ladder_at(bundle, seq, pmz, ps, **kw):
    from constellation.massspec.search.ladder import score_ladder

    return score_ladder(bundle, _target(seq, precursor_mz=pmz), ps, per_ion=True, mu_run=0.0, **kw)


def test_an_unlabelled_target_neither_warns_nor_is_marked(tmp_path):
    """Pin (passes before too)."""
    bundle, pmz = _scan(tmp_path, "plain", PEPTIDE)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        r = score_ladder_at(bundle, PEPTIDE, pmz, _ps(_flat(np.random.default_rng(5))))
    assert not _experimental(warned)
    assert EXPERIMENTAL not in (r.table(E).schema.metadata or {})
    assert EXPERIMENTAL not in (ladder_precursor_scores(r.table(E)).schema.metadata or {})


def test_the_precursor_scores_keep_the_experimental_mark(tmp_path):
    """From a table, a file, and a directory whose first file is
    unlabelled (a dataset's schema is its first file's): the mark was
    dropped by every one. The rows' own mark (``experimental``, D51) is
    dropped here so that the files' metadata alone must carry it."""
    ps = _ps(_flat(np.random.default_rng(6)))
    lab_bundle, lab_pmz = _scan(tmp_path, "lab", LABELLED)
    plain_bundle, plain_pmz = _scan(tmp_path, "plain", PEPTIDE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lab = score_ladder_at(lab_bundle, LABELLED, lab_pmz, ps).table(E)
    plain = score_ladder_at(plain_bundle, PEPTIDE, plain_pmz, ps).table(E)
    want = lab.schema.metadata[EXPERIMENTAL]
    if "experimental" in lab.column_names:
        lab, plain = (t.drop_columns(["experimental"]) for t in (lab, plain))
    assert ladder_precursor_scores(lab).schema.metadata[EXPERIMENTAL] == want
    pq.write_table(lab, tmp_path / "lab.parquet")
    assert ladder_precursor_scores(tmp_path / "lab.parquet").schema.metadata[EXPERIMENTAL] == want
    # The marked file first, in the middle of three, and last (the Claude
    # review of PR A after the §1.3 merge, F5: with it last only, reading
    # the last file alone passed; in the middle, neither the first nor the
    # last alone does).
    for at in (0, 1, 2):
        d = tmp_path / f"mixed{at}"
        d.mkdir()
        for i in range(3):
            pq.write_table(lab if i == at else plain, d / f"part-{i:05d}.parquet")
        out = ladder_precursor_scores(d)
        assert out.num_rows == 2 and out.schema.metadata[EXPERIMENTAL] == want, at
    # Its destination's own metadata is kept beside it.
    from constellation.massspec.search.schemas import PRECURSOR_SCORE_TABLE

    for k, v in (PRECURSOR_SCORE_TABLE.metadata or {}).items():
        assert out.schema.metadata[k] == v
    assert isinstance(out, pa.Table)


# ── the ladder's key over the own-isotope settings and the chemistry ───


def test_the_ladders_key_names_the_own_isotope_floor_enrichment_and_chemistry(tmp_path):
    from constellation.massspec.sweep.queries import CHEMISTRY_REVISION

    bundle, pmz = _scan(tmp_path, "key", PEPTIDE)
    r = score_ladder_at(bundle, PEPTIDE, pmz, _ps(_flat(np.random.default_rng(8))))
    record = json.loads(r.metadata[E][b"x.massspec.ladder"])
    shadows = record["sweep"]["shadows"]["2"]
    assert shadows["own_floor"] == 1e-6 and shadows["enrichment"] == 0.99 and shadows["measured"] is True
    assert record["chemistry"]["revision"] == CHEMISTRY_REVISION >= 6  # 7 since the merge of §2 with PR B
    assert isinstance(record["chemistry"]["data"], str) and record["chemistry"]["data"]
