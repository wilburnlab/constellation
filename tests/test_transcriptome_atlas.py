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


# ── P1: refactors that change no behaviour ────────────────────────────


def _context_eps_before(major, minor, hp_run, model, eps_floor):
    """`em.columns.column_stats`'s ε as it was written inline (reference)."""
    import numpy as np

    is_gap = (major == 4) | (minor == 4)
    is_hp = is_gap & (hp_run >= 2)
    eps = np.full(major.shape[0], model.eps_sub, dtype=np.float64)
    eps[is_gap & ~is_hp] = model.eps_indel
    for i in np.flatnonzero(is_hp):
        eps[i] = model.epsilon_homopolymer(int(hp_run[i]))
    np.maximum(eps, float(eps_floor), out=eps)
    return eps


@pytest.mark.parametrize("eps_floor", [0.0, 0.004, 0.05])
def test_context_eps_is_the_m_steps_own_rule(eps_floor):
    import numpy as np

    from constellation.sequencing.transcriptome.cluster.denovo.variants import (
        ErrorModel,
        context_eps,
    )

    rng = np.random.default_rng(3)
    major = rng.integers(0, 5, 2_000)
    minor = rng.integers(0, 5, 2_000)
    hp_run = rng.integers(1, 9, 2_000)
    model = ErrorModel()
    got = context_eps(major, minor, hp_run, model, eps_floor)
    assert np.array_equal(got, _context_eps_before(major, minor, hp_run, model, eps_floor))


def test_judge_placement_names_each_rule_and_align_to_survivor_is_unchanged(tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import align_finalist
    from constellation.sequencing.transcriptome.cluster.denovo.em.rebuild import (
        align_to_survivor,
        judge_placement,
    )

    s = synthetic_support(tmp_path)
    cluster = s.members.column("cluster_id").to_pylist()
    for row, want in s.expect.items():
        read, cons = s.windows[row], s.consensus[cluster[row]]
        hit = align_finalist(read, cons, q_start=0, q_end=len(read), t_start=0, t_end=len(cons))
        why: list = []
        got = align_to_survivor(read, cons, identity_floor=0.97, end_tolerance=30, why=why)
        if hit is None:
            assert want == UNPLACED and got is None
            continue
        v = judge_placement(hit, len(read), len(cons), identity_floor=0.97, end_tolerance=30)
        assert v.below_floor == (want == BELOW_FLOOR)
        assert v.under_placed == (want == UNDER_PLACED)
        if want == PLACED:
            assert v.admitted and got == (hit.cigar, hit.t_start, hit.q_start)
        else:
            assert got is None
        assert why == (["extent"] if want == EXTENT_REFUSED else [])
        unjudged = judge_placement(hit, len(read), len(cons), identity_floor=0.97, end_tolerance=None)
        assert unjudged.extent_refused is None


def test_read_rows_by_bisection_equal_the_scan(run):
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        _corpus_in_read_id_order,
        _scan_rows_for_ids,
        read_rows_for_ids,
    )

    _demux, run_dir = run
    assert _corpus_in_read_id_order(run_dir)
    ids = ["concat_AB", "g0_r03", "gC_minor_r11", "no_such_read", "g0_r03"]
    fast = read_rows_for_ids(run_dir, ids)
    slow = _scan_rows_for_ids(run_dir / "corpus" / "reads.arrow", ids)
    assert fast.equals(slow)
    assert fast.column("read_id").to_pylist().count("concat_AB") == 2


def _square(x):
    return x * x


def test_imap_fork_keeps_order_at_any_worker_count():
    from constellation.sequencing.transcriptome.cluster.denovo.em.pool import imap_fork

    calls = [((i,), {}) for i in range(37)]
    assert list(imap_fork(_square, calls, 1)) == [i * i for i in range(37)]
    assert list(imap_fork(_square, calls, 3, in_flight=2)) == [i * i for i in range(37)]


def test_the_wire_lives_outside_the_em_and_support_re_exports_it():
    import subprocess

    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.cluster.denovo.em import support

    for name in (
        "ARCS_SCHEMA", "COLUMNS_SCHEMA", "DEPARTURES_SCHEMA", "DIFFERENCES_SCHEMA",
        "INSERTIONS_SCHEMA", "READS_SCHEMA", "SPACES", "SupportTables",
    ):
        assert getattr(support, name) is getattr(wire, name)
    probe = (
        "import sys; import constellation.sequencing.transcriptome.atlas.wire; "
        "print(any('.denovo.em' in m for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ── P2: the wire's second version, from replay ────────────────────────


def test_replay_fills_wire_v2_with_its_own_meanings(run):
    import numpy as np

    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import ReadStore
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_templates,
    )

    _demux, run_dir = run
    record = read_round_templates(run_dir / "rounds" / "r01")
    big = record.filter(pc.greater(record.column("n_assigned"), 12)).to_pylist()[0]
    rep = R.replay_template(run_dir, 1, big["template_id"])
    assert rep.verified, rep.mismatch
    st = R.support_tables(rep, space="consensus")
    reads = st.reads
    assert reads.schema.equals(wire.READS_SCHEMA)

    # Over the cap: every read is a member, the sampled ones placed (they
    # voted), the rest listed without an alignment; mstep_sampled says which.
    sampled = reads.column("mstep_sampled").to_pylist()
    assert sum(sampled) == 12 and len(sampled) == big["n_assigned"]
    placed = [p & wire.PLACED for p in reads.column("placement").to_pylist()]
    assert [bool(p) for p in placed] == sampled
    assert set(reads.column("role").to_pylist()) == {wire.ROLE_OWN}

    # aln_identity is matches over aligned length on the consensus shown.
    ins = st.insertions.group_by("read_idx").aggregate([("length", "sum")])
    ins_len = dict(zip(ins.column("read_idx").to_pylist(), ins.column("length_sum").to_pylist()))
    for r in reads.filter(reads.column("mstep_sampled")).to_pylist():
        span = r["span_hi"] - r["span_lo"]
        want = (span - r["n_departures"]) / (span + ins_len.get(r["idx"], 0))
        assert r["aln_identity"] == pytest.approx(want, rel=1e-6)
    # estep_identity is the assignment's, to the template.
    by_row = dict(zip(rep.rows.column("read_row").to_pylist(), rep.rows.column("identity").to_pylist()))
    for r in reads.to_pylist():
        assert r["estep_identity"] == pytest.approx(by_row[r["read_row"]], rel=1e-6)

    # window_start is the corpus's.
    store = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:
        rows = np.asarray(reads.column("read_row").to_numpy(), dtype=np.int64)
        want_ws = store.window_start.to_numpy()[rows]
    finally:
        store.close()
    assert reads.column("window_start").to_pylist() == want_ws.tolist()

    # A departure's byte is its allele's letter under replay.
    letters = "ACGT-N"
    for d in st.departures.to_pylist():
        assert chr(d["base"]) == letters[d["allele"]]
    assert set(st.insertions.column("kind").to_pylist()) <= {wire.INSERT_INTERIOR}
    summary = R.replay_summary(rep)
    assert summary["wire"] == wire.WIRE_VERSION and summary["source"] == "replay"
