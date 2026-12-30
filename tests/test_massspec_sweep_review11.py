"""The seventh Claude review of §1.5 (``docs/plans/sweep.md``, "The seventh
Claude review of §1.5"): one test per finding, from the reviewer's probe
(``/var/tmp/claude-review/s15g-combined/probes/curve_edges.py``), each
failing on 3fc5751."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from test_massspec_sweep_review9 import _GOOD
from test_massspec_sweep_review10 import _bundle_storing
from constellation.massspec.bundle_summary import format_bundle_summary, summarize_bundle
from constellation.massspec.mz_axis import MzAxis, save_mz_axis
from constellation.massspec.sweep import windows


def _write(table):
    return lambda p: pq.write_table(table.replace_schema_metadata({b"x.massspec.mz_axis": b"{}"}), p)


_F16 = _GOOD.set_column(2, "shift_th", pa.array(_GOOD.column("shift_th").to_numpy().astype(np.float16)))
_DUP = pa.Table.from_arrays(
    [_GOOD.column("level"), _GOOD.column("level"), _GOOD.column("mz"), _GOOD.column("shift_th")],
    names=["level", "level", "mz", "shift_th"],
)


def test_l1_a_curve_with_text_coherence_is_described_with_none(tmp_path):
    """A ``coherence`` column of text: ``MzAxis`` does not ask for one and
    took the curve, and ``summarize_bundle`` then raised a ValueError.
    Described, with no coherence."""
    _, b = _bundle_storing(tmp_path, "cohtext")
    save_mz_axis(b, MzAxis(key="t", table=_GOOD.append_column("coherence", pa.array(["x"] * 4)), parameters={}))
    summary = summarize_bundle(b)
    assert summary["mz_axis_refused"] == {}
    bins = [row for entry in summary["mz_axis"] for item in entry["lists"] for row in item["bins"].values()]
    assert bins and all(row["coherence"] is None for row in bins), summary["mz_axis"]
    format_bundle_summary(summary)


def test_l1_a_numeric_coherence_is_still_described():
    """Pins what the fix keeps: a numeric coherence is still read."""
    from constellation.massspec.bundle_summary import _binned_curve

    axis = MzAxis(key="n", table=_GOOD.append_column("coherence", pa.array([0.5, 0.7, 0.9, 0.9])), parameters={})
    bins = _binned_curve(axis, 1, None)
    assert [row["coherence"] for row in bins.values()] == [0.5, 0.7]


def test_l2_a_float16_curve_is_refused_where_it_is_made():
    """``_is_number`` took float16, which numpy's linear algebra refuses: a
    curve of it loaded and applied, and broke ``summarize_bundle``."""
    with pytest.raises(ValueError, match="shift_th"):
        MzAxis(key="h", table=_F16, parameters={})


def test_l2_a_stored_float16_curve_is_no_curve_and_described_refused(tmp_path):
    """From a file, it is refused as a ValueError, so the totals take it as
    none and the summary describes it refused instead of raising TypeError."""
    _, b = _bundle_storing(tmp_path, "f16", _write(_F16))
    assert windows.window_totals(b, store=False).unapplied_axis is None
    summary = summarize_bundle(b)
    refused = summary["mz_axis_refused"]
    assert len(refused) == 1 and "shift_th" in next(iter(refused.values())), refused
    format_bundle_summary(summary)


@pytest.mark.parametrize("name", ["level", "mz", "shift_th", "coherence"])
def test_l3_a_duplicated_column_is_a_value_error(name):
    """A duplicated ``level`` passed the presence check and gave a KeyError
    from ``table.column``, where a malformed curve is a ValueError."""
    table = _GOOD.append_column("coherence", pa.array([0.5] * 4)) if name == "coherence" else _GOOD
    table = table.append_column(name, table.column(name))
    with pytest.raises(ValueError, match="more than one"):
        MzAxis(key="d", table=table, parameters={})


def test_l3_the_reviewers_duplicated_level_table():
    with pytest.raises(ValueError, match="more than one level"):
        MzAxis(key="d", table=_DUP, parameters={})
