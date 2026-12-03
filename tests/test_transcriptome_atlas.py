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
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import (
        align_finalist,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.scheduler import (
        MIN_PLACED_FRACTION,
        extent_ok,
        placed_enough,
    )

    h = align_finalist(
        read, consensus, q_start=0, q_end=len(read), t_start=0, t_end=len(consensus)
    )
    if h is None:
        return UNPLACED
    if h.n_match / h.aln_len < floor:
        return BELOW_FLOOR
    if not placed_enough(
        h.q_start,
        h.q_end,
        h.t_start,
        h.t_end,
        len(read),
        len(consensus),
        fraction=MIN_PLACED_FRACTION,
    ):
        return UNDER_PLACED
    if not extent_ok(
        h.q_start,
        h.q_end,
        len(read),
        h.t_start,
        h.t_end,
        len(consensus),
        tolerance=tolerance,
    ):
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
    assert set(s.expect.values()) == {
        PLACED,
        BELOW_FLOOR,
        EXTENT_REFUSED,
        UNDER_PLACED,
        UNPLACED,
    }
    # IUPAC, N and lower case, and one read's two windows in two clusters.
    assert any(set(w) & set("RYa") for w in s.windows.values())
    ids = pa.ipc.open_file(pa.memory_map(str(s.corpus))).read_all()
    concat = ids.filter(pc.equal(ids.column("read_id"), "concat"))
    assert sorted(concat.column("window_start").to_pylist()) == [10, 640]


def test_the_run_holds_a_split_a_rebuild_a_capped_template_and_a_concatemer(run):
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
    )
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
    assert np.array_equal(
        got, _context_eps_before(major, minor, hp_run, model, eps_floor)
    )


def test_judge_placement_names_each_rule_and_align_to_survivor_is_unchanged(tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import (
        align_finalist,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.rebuild import (
        align_to_survivor,
        judge_placement,
    )

    s = synthetic_support(tmp_path)
    cluster = s.members.column("cluster_id").to_pylist()
    for row, want in s.expect.items():
        read, cons = s.windows[row], s.consensus[cluster[row]]
        hit = align_finalist(
            read, cons, q_start=0, q_end=len(read), t_start=0, t_end=len(cons)
        )
        why: list = []
        got = align_to_survivor(
            read, cons, identity_floor=0.97, end_tolerance=30, why=why
        )
        if hit is None:
            assert want == UNPLACED and got is None
            continue
        v = judge_placement(
            hit, len(read), len(cons), identity_floor=0.97, end_tolerance=30
        )
        assert v.below_floor == (want == BELOW_FLOOR)
        assert v.under_placed == (want == UNDER_PLACED)
        if want == PLACED:
            assert v.admitted and got == (hit.cigar, hit.t_start, hit.q_start)
        else:
            assert got is None
        assert why == (["extent"] if want == EXTENT_REFUSED else [])
        unjudged = judge_placement(
            hit, len(read), len(cons), identity_floor=0.97, end_tolerance=None
        )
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
        "ARCS_SCHEMA",
        "COLUMNS_SCHEMA",
        "DEPARTURES_SCHEMA",
        "DIFFERENCES_SCHEMA",
        "INSERTIONS_SCHEMA",
        "READS_SCHEMA",
        "SPACES",
        "SupportTables",
    ):
        assert getattr(support, name) is getattr(wire, name)
    probe = (
        "import sys; import constellation.sequencing.transcriptome.atlas.wire; "
        "print(any('.denovo.em' in m for m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


# ── P2: the wire's second version, from replay ────────────────────────


def test_replay_fills_wire_v2_with_its_own_meanings(run):
    import numpy as np

    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
    )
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
    ins_len = dict(
        zip(ins.column("read_idx").to_pylist(), ins.column("length_sum").to_pylist())
    )
    for r in reads.filter(reads.column("mstep_sampled")).to_pylist():
        span = r["span_hi"] - r["span_lo"]
        want = (span - r["n_departures"]) / (span + ins_len.get(r["idx"], 0))
        assert r["aln_identity"] == pytest.approx(want, rel=1e-6)
    # estep_identity is the assignment's, to the template.
    by_row = dict(
        zip(
            rep.rows.column("read_row").to_pylist(),
            rep.rows.column("identity").to_pylist(),
        )
    )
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


# ── P3: the support store, written and read ───────────────────────────


def _hand_built_members(seed: int = 11):
    """Members of three clusters built edit by edit, so that what the store
    must give back is known without an aligner: each read's bytes, and each
    column's allele in each read. Substitutions to IUPAC, N and lower case,
    deletions, interior insertions (at a span's first and last column too),
    both clips, a failed read, an unplaced read, and one read id with two
    windows in two clusters."""
    import numpy as np

    from constellation.sequencing.transcriptome.atlas import wire

    rng = np.random.default_rng(seed)
    consensus = {
        3: "".join(rng.choice(list("ACGT"), 80)),
        7: "".join(rng.choice(list("ACGT"), 60))
        + "N"
        + "".join(rng.choice(list("ACGT"), 19)),
        12: "AAAAAAACCCGT" + "".join(rng.choice(list("ACGT"), 50)),
    }
    members = []
    row = 0
    for cid, cons in consensus.items():
        for k in range(9):
            row += 1 + int(rng.integers(0, 3))
            rid = f"r{cid}_{k}"
            if cid == 7 and k == 4:
                rid = "two_windows"
            if cid == 12 and k == 2:
                rid = "two_windows"
            if k == 8:  # unplaced: the window's bytes, nothing else
                window = "".join(rng.choice(list("ACGTN"), 50)).encode()
                members.append(
                    dict(
                        cid=cid,
                        row=row,
                        rid=rid,
                        window=window,
                        lo=None,
                        hi=None,
                        placement=0,
                        deps=[],
                        ins=[(0, wire.INSERT_UNPLACED, window)],
                        alleles={},
                    )
                )
                continue
            lo = int(rng.integers(0, 6)) if k else 0
            hi = len(cons) - (int(rng.integers(0, 6)) if k else 0)
            deps, ins, alleles = [], [], {}
            body = bytearray()
            for c in range(lo, hi):
                if k and (rng.random() < 0.06 or (k == 6 and c == lo)):
                    extra = bytes(
                        rng.choice(list(b"ACGTRa"), int(rng.integers(1, 4))).tolist()
                    )
                    ins.append((c, wire.INSERT_INTERIOR, extra))
                    body += extra
                b = ord(cons[c])
                if k and rng.random() < 0.1:
                    b = int(rng.choice([x for x in b"ACGT-NRYa" if x != b]))
                    deps.append((c, b))
                alleles[c] = wire.allele_of_byte(b)
                if b != ord("-"):
                    body.append(b)
            if k == 3:
                ins.append((hi, wire.INSERT_INTERIOR, b"GG"))
                body += b"GG"
            clip5 = b"TTAC" if k % 2 else b""
            clip3 = b"AAAAAAAA" if k % 3 == 0 else b""
            parts = []
            if clip5:
                parts.append((lo, wire.INSERT_CLIP_5P, clip5))
            parts += ins
            if clip3:
                parts.append((hi, wire.INSERT_CLIP_3P, clip3))
            placement = wire.PLACED | (wire.BELOW_FLOOR if k == 5 else 0)
            members.append(
                dict(
                    cid=cid,
                    row=row,
                    rid=rid,
                    window=clip5 + bytes(body) + clip3,
                    aligned=bytes(body),
                    lo=lo,
                    hi=hi,
                    placement=placement,
                    deps=deps,
                    ins=parts,
                    alleles=alleles,
                )
            )
    return consensus, members


def _write_store(directory, members, split_at):
    import numpy as np

    from constellation.sequencing.transcriptome.atlas.schemas import ATLAS_READ_TABLE
    from constellation.sequencing.transcriptome.atlas.store import SupportStoreWriter

    def batch(ms):
        cols = {f.name: [None] * len(ms) for f in ATLAS_READ_TABLE}
        cols["cluster_id"] = [m["cid"] for m in ms]
        cols["read_row"] = [m["row"] for m in ms]
        cols["read_id"] = [m["rid"] for m in ms]
        cols["read_length"] = [len(m["window"]) for m in ms]
        cols["role"] = [0] * len(ms)
        cols["placement"] = [m["placement"] for m in ms]
        cols["span_lo"] = [m["lo"] for m in ms]
        cols["span_hi"] = [m["hi"] for m in ms]
        reads = pa.table(cols, schema=ATLAS_READ_TABLE)
        deps = [d for m in ms for d in m["deps"]]
        ins = [i for m in ms for i in m["ins"]]
        return (
            reads,
            np.array([len(m["deps"]) for m in ms]),
            pa.table({"col": [d[0] for d in deps], "base": [d[1] for d in deps]}),
            np.array([len(m["ins"]) for m in ms]),
            pa.table(
                {
                    "before_col": [i[0] for i in ins],
                    "kind": [i[1] for i in ins],
                    "bases": pa.array([i[2] for i in ins], pa.large_binary()),
                }
            ),
        )

    w = SupportStoreWriter(directory)
    w.add(*batch(members[:split_at]))
    w.add(*batch(members[split_at:]))
    return w.close()


@pytest.fixture()
def hand_store(tmp_path):
    from constellation.sequencing.transcriptome.atlas.store import SupportStore

    consensus, members = _hand_built_members()
    # The second batch starts inside cluster 7: a cluster's range spans two.
    split = next(i for i, m in enumerate(members) if m["cid"] == 7) + 4
    stamp = _write_store(tmp_path / "support", members, split)
    return consensus, members, stamp, SupportStore.open(tmp_path / "support")


def test_the_store_gives_each_cluster_its_own_rows_back(hand_store):
    consensus, members, stamp, store = hand_store
    # The fixture holds what it is there for.
    dep_bytes = {chr(b) for m in members for _c, b in m["deps"]}
    assert {"-", "N", "R", "Y", "a"} <= dep_bytes
    assert any(i[0] == m["lo"] and i[1] == 0 for m in members for i in m["ins"])
    assert any(i[0] == m["hi"] and i[1] == 0 for m in members for i in m["ins"])
    assert stamp["n_reads"] == len(members) == store.n_reads
    assert stamp["n_clusters"] == 3 and store.cluster_ids.tolist() == [3, 7, 12]
    assert stamp["n_departures"] == sum(len(m["deps"]) for m in members)
    for cid in consensus:
        want = [m for m in members if m["cid"] == cid]
        s = store.cluster_slice(cid)
        assert s.reads.column("read_row").to_pylist() == [m["row"] for m in want]
        cols = s.departures.column("col").to_pylist()
        for r, m in enumerate(want):
            d0, d1 = int(s.dep_start[r]), int(s.dep_start[r + 1])
            assert (
                list(zip(cols[d0:d1], s.departures.column("base").to_pylist()[d0:d1]))
                == m["deps"]
            )
    with pytest.raises(KeyError):
        store.cluster_slice(4)


def test_every_window_is_rebuilt_byte_for_byte(hand_store):
    consensus, members, _stamp, store = hand_store
    for cid, cons in consensus.items():
        want = [m for m in members if m["cid"] == cid]
        assert store.reconstruct(cid, cons) == [m["window"] for m in want]
        assert store.reconstruct(cid, cons, which="aligned") == [
            m.get("aligned", b"") for m in want
        ]
    with pytest.raises(ValueError):
        store.reconstruct(3, consensus[3], which="read")


@pytest.mark.parametrize("over", ["pass", "all"])
def test_column_counts_equal_a_count_of_each_reads_alleles(hand_store, over):
    import numpy as np

    from constellation.sequencing.transcriptome.atlas import wire

    consensus, members, _stamp, store = hand_store
    for cid, cons in consensus.items():
        counts = np.zeros((len(cons), 5), dtype=np.int64)
        cover = np.zeros(len(cons), dtype=np.int64)
        for m in members:
            if m["cid"] != cid or not m["placement"] & wire.PLACED:
                continue
            if over == "pass" and m["placement"] & wire.BELOW_FLOOR:
                continue
            for c, a in m["alleles"].items():
                cover[c] += 1
                if a <= 4:
                    counts[c, a] += 1
        got = store.column_counts(cid, cons, over=over)
        assert np.array_equal(got["cover"], cover)
        assert np.array_equal(got["counts"], counts)


def test_columns_use_the_m_steps_context_rule(hand_store):
    import numpy as np

    from constellation.sequencing.transcriptome.cluster.denovo._cigar import base_codes
    from constellation.sequencing.transcriptome.cluster.denovo.variants import (
        ErrorModel,
        context_eps,
        homopolymer_runs,
    )

    consensus, _members, _stamp, store = hand_store
    model = ErrorModel()
    t = store.columns(12, consensus[12], model=model, eps_floor=0.003)
    assert t.column("hp_run").to_pylist()[:7] == [7] * 7
    counts = np.stack(
        [t.column(c).to_numpy() for c in ("n_a", "n_c", "n_g", "n_t", "n_gap")], axis=1
    )
    depth = counts.sum(axis=1)
    assert np.array_equal(t.column("depth").to_numpy(), depth)
    assert np.array_equal(t.column("major").to_numpy(), np.argmax(counts, axis=1))
    frac = np.where(depth > 0, (depth - counts.max(axis=1)) / np.maximum(depth, 1), 0.0)
    assert np.allclose(t.column("minor_frac").to_numpy(), frac)
    want = context_eps(
        t.column("major").to_numpy(),
        t.column("minor").to_numpy(),
        homopolymer_runs(base_codes(consensus[12])),
        model,
        0.003,
    )
    assert np.array_equal(t.column("eps").to_numpy(), want)


def test_a_read_id_finds_each_of_its_windows(hand_store):
    _consensus, members, _stamp, store = hand_store
    rows = store.rows_of_read("two_windows")
    assert rows.size == 2
    assert sorted(store.cluster_of_row(int(r)) for r in rows) == [7, 12]
    assert store.rows_of_read("no_such_read").size == 0
    first = store.rows_of_read(members[0]["rid"])
    assert first.tolist() == [0] and store.cluster_of_row(0) == 3


def test_an_unfinished_or_foreign_store_is_refused(tmp_path):
    import json

    import numpy as np

    from constellation.sequencing.transcriptome.atlas.schemas import STAMP_FILE
    from constellation.sequencing.transcriptome.atlas.store import (
        StoreError,
        SupportStore,
        SupportStoreWriter,
    )

    consensus, members = _hand_built_members()
    _write_store(tmp_path / "s", members, 5)
    stamp_path = tmp_path / "s" / STAMP_FILE
    stamp = json.loads(stamp_path.read_text())
    stamp_path.write_text(json.dumps({**stamp, "format": 999}))
    with pytest.raises(StoreError, match="format 999"):
        SupportStore.open(tmp_path / "s")
    stamp_path.unlink()
    with pytest.raises(StoreError, match="not a finished"):
        SupportStore.open(tmp_path / "s")

    # Batches out of cluster order are refused, within and across batches.
    from constellation.sequencing.transcriptome.atlas.schemas import ATLAS_READ_TABLE

    def reads(cids, rows):
        cols = {f.name: [None] * len(cids) for f in ATLAS_READ_TABLE}
        cols.update(
            cluster_id=cids,
            read_row=rows,
            read_id=["x"] * len(cids),
            read_length=[0] * len(cids),
            role=[0] * len(cids),
            placement=[0] * len(cids),
        )
        return pa.table(cols, schema=ATLAS_READ_TABLE)

    empty_d = pa.table(
        {"col": pa.array([], pa.int32()), "base": pa.array([], pa.uint8())}
    )
    empty_i = pa.table(
        {
            "before_col": pa.array([], pa.int32()),
            "kind": pa.array([], pa.int8()),
            "bases": pa.array([], pa.large_binary()),
        }
    )
    zeros = np.zeros(2, dtype=np.int64)
    w = SupportStoreWriter(tmp_path / "t")
    with pytest.raises(StoreError, match="order"):
        w.add(reads([5, 4], [1, 2]), zeros, empty_d, zeros, empty_i)
    w.add(reads([5, 5], [1, 2]), zeros, empty_d, zeros, empty_i)
    with pytest.raises(StoreError, match="follow"):
        w.add(reads([5, 6], [2, 3]), zeros, empty_d, zeros, empty_i)


def test_the_store_imports_nothing_of_the_em(tmp_path):
    import subprocess

    probe = (
        "import sys\n"
        "from constellation.sequencing.transcriptome.atlas import store, schemas\n"
        "s = store.SupportStore.open(sys.argv[1])\n"
        "s.columns(3, sys.argv[2])\n"
        "print(sorted(m for m in sys.modules if '.denovo.em' in m))\n"
    )
    consensus, members = _hand_built_members()
    _write_store(tmp_path / "s", members, 5)
    out = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path / "s"), consensus[3]],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"
