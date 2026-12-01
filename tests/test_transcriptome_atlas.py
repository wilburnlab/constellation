"""The transcriptome atlas (docs/plans/transcriptome-atlas.md, PR1).

P0: the fixtures hold the cases they exist for. Later phases add the store,
its builder, its reader and the atlas around them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _atlas_fixtures import (  # noqa: E402
    BELOW_FLOOR,
    EXTENT_REFUSED,
    PLACED,
    UNDER_PLACED,
    UNPLACED,
    atlas_run,
    synthetic_support,
)

pytest.importorskip("edlib")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """``(demux_dir, run_dir)``: one EM round of the panel, member cap 12."""
    return atlas_run(tmp_path_factory.mktemp("atlas_run"))


def _status(read: str, consensus: str, floor: float, tolerance: int) -> str:
    """What the final rebuild's aligner and admission rules say of a read
    (the checks in their order in `rebuild.align_to_survivor`)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import align_finalist
    from constellation.sequencing.transcriptome.cluster.denovo.em.scheduler import (
        MIN_PLACED_FRACTION,
        extent_ok,
        placed_enough,
    )

    h = align_finalist(read, consensus, q_start=0, q_end=len(read), t_start=0, t_end=len(consensus))
    if h is None:
        return UNPLACED
    if h.n_match / h.aln_len < floor:
        return BELOW_FLOOR
    if not placed_enough(
        h.q_start, h.q_end, h.t_start, h.t_end, len(read), len(consensus), fraction=MIN_PLACED_FRACTION
    ):
        return UNDER_PLACED
    if not extent_ok(h.q_start, h.q_end, len(read), h.t_start, h.t_end, len(consensus), tolerance=tolerance):
        return EXTENT_REFUSED
    return PLACED


# ── P0: the fixtures ──────────────────────────────────────────────────


def test_the_synthetic_members_get_the_status_they_are_there_for(tmp_path):
    s = synthetic_support(tmp_path)
    cluster = s.members.column("cluster_id").to_pylist()
    got = {
        row: _status(s.windows[row], s.consensus[cluster[row]], 0.97, s.end_tolerance)
        for row in s.expect
    }
    assert got == s.expect
    assert set(s.expect.values()) == {PLACED, BELOW_FLOOR, EXTENT_REFUSED, UNDER_PLACED, UNPLACED}
    # IUPAC, N and lower case, and one read's two windows in two clusters.
    assert any(set(w) & set("RYa") for w in s.windows.values())
    ids = pa.ipc.open_file(pa.memory_map(str(s.corpus))).read_all()
    concat = ids.filter(pc.equal(ids.column("read_id"), "concat"))
    assert sorted(concat.column("window_start").to_pylist()) == [10, 640]


def test_the_run_holds_a_split_a_rebuild_a_capped_template_and_a_concatemer(run):
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import ReadStore
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_templates,
    )

    _demux, run_dir = run
    nodes = pq.read_table(run_dir / "cluster_nodes.parquet")
    assert any(nodes.column("rebuilt").to_pylist()), "no rebuilt survivor"
    record = read_round_templates(run_dir / "rounds" / "r01")
    assert max(record.column("n_nodes_emitted").to_pylist()) >= 2, "no template split"
    assert max(record.column("n_assigned").to_pylist()) > 12, "no template over the cap"
    store = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:
        ids = store.read_id.to_pylist()
        starts = store.window_start.to_pylist()
    finally:
        store.close()
    concat = sorted(s for i, s in zip(ids, starts) if i == "concat_AB")
    assert len(concat) == 2 and concat[0] != concat[1]
