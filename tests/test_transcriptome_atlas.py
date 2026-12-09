"""The transcriptome atlas (docs/plans/transcriptome-atlas.md, PR1).

P0: the fixtures hold the cases they exist for. Later phases add the store,
its builder, its reader and the atlas around them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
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


def _member_counts(consensus: str, members, cid: int):
    """Per consensus column, the A C G T gap votes of the cluster's placed,
    passing members, counted from the alleles the fixture built each read
    with (not from the store)."""
    import numpy as np

    from constellation.sequencing.transcriptome.atlas import wire

    failed = wire.BELOW_FLOOR | wire.UNDER_PLACED | wire.EXTENT_REFUSED
    counts = np.zeros((len(consensus), 5))
    for m in members:
        if m["cid"] != cid or m["lo"] is None or m["placement"] & failed:
            continue
        for col, allele in m["alleles"].items():
            if allele <= 4:
                counts[col, allele] += 1
    return counts


def test_columns_use_the_m_steps_context_rule(hand_store):
    """The store's columns against the M-step's own ``column_stats`` run on
    counts made from the members as built: the same votes, major, minor,
    homopolymer runs and ε (cluster 7's consensus holds an N, which the
    M-step reads as the base most voted there)."""
    import types

    import numpy as np

    from constellation.sequencing.transcriptome.cluster.denovo.em.columns import (
        column_stats,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.variants import (
        ErrorModel,
    )

    consensus, members, _stamp, store = hand_store
    model = ErrorModel(eps_indel=0.05)
    hp, indel = False, False
    for cid, cons in consensus.items():
        counts = _member_counts(cons, members, cid)
        t = store.columns(cid, cons, model=model, eps_floor=0.003)
        got = np.stack(
            [t.column(c).to_numpy() for c in ("n_a", "n_c", "n_g", "n_t", "n_gap")],
            axis=1,
        )
        assert np.array_equal(got, counts), cid
        want = column_stats(
            types.SimpleNamespace(pwm=counts, frame=cons, members=[], plan=None),
            model=model,
            n_assigned=float(counts.sum(axis=1).max()),
            eps_floor=0.003,
        )
        assert np.array_equal(t.column("depth").to_numpy(), want.depth), cid
        assert np.array_equal(t.column("major").to_numpy(), want.major), cid
        assert np.array_equal(t.column("minor").to_numpy(), want.minor), cid
        assert np.array_equal(t.column("hp_run").to_numpy(), want.hp_run), cid
        assert np.array_equal(t.column("eps").to_numpy(), want.eps), cid
        hp |= bool(want.is_hp.any())
        indel |= bool((want.is_gap & ~want.is_hp).any())
        if cid == 12:
            assert t.column("hp_run").to_pylist()[:7] == [7] * 7
    # The fixture exercises the rule: homopolymer and plain length changes.
    assert hp and indel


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
        "from constellation.sequencing.transcriptome.atlas import derive, manifest, read, schemas, store\n"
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


# ── P4: the builder ───────────────────────────────────────────────────


def _first_failure(bits: int) -> str:
    """The status `_status` gives, from placement bits (its rule order)."""
    from constellation.sequencing.transcriptome.atlas import wire

    if not bits & wire.PLACED:
        return UNPLACED
    if bits & wire.BELOW_FLOOR:
        return BELOW_FLOOR
    if bits & wire.UNDER_PLACED:
        return UNDER_PLACED
    if bits & wire.EXTENT_REFUSED:
        return EXTENT_REFUSED
    return PLACED


def _aligned_synthetic(tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        align_members,
    )

    s = synthetic_support(tmp_path)
    m = s.members.sort_by("read_row")
    rows = m.column("read_row").to_pylist()
    cluster = m.column("cluster_id").to_pylist()
    reads = [s.windows[r].encode() for r in rows]
    conses = [s.consensus[c].encode() for c in cluster]
    floors = m.column("floor").to_numpy()
    a = align_members(reads, conses, floors, end_tolerance=s.end_tolerance)
    return s, rows, reads, conses, a


def test_every_member_is_kept_with_the_rules_that_refused_it(tmp_path):
    s, rows, reads, _conses, a = _aligned_synthetic(tmp_path)
    got = {r: _first_failure(int(b)) for r, b in zip(rows, a.placement)}
    assert {r: got[r] for r in s.expect} == s.expect
    assert len(a.read_length) == len(rows)  # nothing dropped
    # An unplaced read is its own bytes, whole.
    unplaced = [i for i, b in enumerate(a.placement) if not b & 1]
    assert unplaced and all(a.span_lo[i] is None for i in unplaced)


def test_stored_counts_are_the_walks_and_no_better_than_an_optimal_alignment(tmp_path):
    import edlib

    _s, _rows, reads, conses, a = _aligned_synthetic(tmp_path)
    dep_at = np.concatenate([[0], np.cumsum(a.n_dep)])
    ins_at = np.concatenate([[0], np.cumsum(a.n_ins)])
    for i, (read, cons) in enumerate(zip(reads, conses)):
        if a.span_lo[i] is None:
            continue
        span = a.span_hi[i] - a.span_lo[i]
        n_dep = int(dep_at[i + 1] - dep_at[i])
        kinds = a.ins_kind[ins_at[i] : ins_at[i + 1]]
        bases = a.ins_bases[ins_at[i] : ins_at[i + 1]]
        inserted = sum(len(b) for k, b in zip(kinds, bases) if k == 0)
        assert a.n_match[i] == span - n_dep
        assert a.aln_len[i] == span + inserted
        # An independent global alignment of the same two stretches never
        # needs more edits than the stored one.
        q = read[a.q_start[i] : a.q_end[i]].decode()
        t = cons[a.span_lo[i] : a.span_hi[i]].decode()
        optimal = edlib.align(q, t, mode="NW")["editDistance"]
        assert optimal <= n_dep + inserted


@pytest.fixture(scope="module")
def built(run, tmp_path_factory):
    """The fixture run's support store: blocks of 16, buckets of ~10 reads."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    _demux, run_dir = run
    base = tmp_path_factory.mktemp("built")
    b = build_support(
        run_dir,
        base / "support",
        work_dir=base / "work",
        block_rows=16,
        bucket_bytes=2_000,
        keep_work=True,
    )
    return run_dir, base, b


def _store_tables(directory):
    from constellation.sequencing.transcriptome.atlas.store import SupportStore

    s = SupportStore.open(directory)
    return s.reads, s.departures, s.insertions


def test_the_store_holds_every_member_once_with_what_the_run_recorded(built):
    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.atlas.store import SupportStore
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
    )

    run_dir, _base, b = built
    assert b.report["blocks"] > 1 and b.report["buckets"] > 1
    assert b.report["verified_reads"] == b.report["members"]
    store = SupportStore.open(b.store_dir)
    reads = store.reads
    keys = [("cluster_id", "ascending"), ("read_id", "ascending")]
    mine = reads.select(["cluster_id", "read_id"]).sort_by(keys)
    theirs = pq.read_table(
        run_dir / "cluster_membership.parquet", columns=["cluster_id", "read_id"]
    )
    assert mine.equals(theirs.sort_by(keys))
    cl = pq.read_table(
        run_dir / "clusters.parquet", columns=["cluster_id", "n_reads"]
    ).sort_by("cluster_id")
    lo, hi = store.cluster_read_ranges
    assert store.cluster_ids.tolist() == cl.column("cluster_id").to_pylist()
    assert (hi - lo).tolist() == cl.column("n_reads").to_pylist()

    # Absorbed reads are kept, and say so; the rebuilt survivor's own too.
    roles = reads.column("role").to_pylist()
    assert roles.count(wire.ROLE_ABSORBED) > 0

    # The corpus's window and the E-step's account, row by row.
    rs = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:
        rows = reads.column("read_row").to_numpy()
        assert (
            reads.column("window_start").to_pylist()
            == rs.window_start.to_numpy()[rows].tolist()
        )
    finally:
        rs.close()
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        assignments,
    )

    a = assignments(run_dir, 1, columns=["read_row", "identity", "template_id"])
    ident = dict(
        zip(a.column("read_row").to_pylist(), a.column("identity").to_pylist())
    )
    for r, e in zip(
        reads.column("read_row").to_pylist(), reads.column("estep_identity").to_pylist()
    ):
        assert e == pytest.approx(ident[r], rel=1e-6)
    assert len(store.rows_of_read("concat_AB")) == 2

    # Sampled where the record says so: every member of an uncapped template
    # voted; a capped template's read is known only where the M-step wrote it.
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_templates,
    )

    rec = read_round_templates(run_dir / "rounds" / "r01")
    full = {
        t
        for t, used, n in zip(
            rec.column("template_id").to_pylist(),
            rec.column("n_members_used").to_pylist(),
            rec.column("n_assigned").to_pylist(),
        )
        if used >= n
    }
    for t, sampled in zip(
        reads.column("estep_template_id").to_pylist(),
        reads.column("mstep_sampled").to_pylist(),
    ):
        if t in full:
            assert sampled is True


def test_replay_and_the_store_name_the_same_reads(built):
    from constellation.sequencing.transcriptome.atlas.store import SupportStore
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as R

    run_dir, _base, b = built
    store = SupportStore.open(b.store_dir)
    for cid in store.cluster_ids.tolist():
        rep = R.replay_cluster(run_dir, cid)
        st = R.support_tables(rep, space="consensus")
        want = sorted(st.reads.column("read_row").to_pylist())
        got = sorted(store.cluster_slice(cid).reads.column("read_row").to_pylist())
        assert got == want, cid


def test_the_store_is_the_same_bytes_at_one_and_three_workers(built, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    run_dir, _base, b = built
    again = build_support(
        run_dir, tmp_path / "support", block_rows=16, bucket_bytes=2_000, threads=3
    )
    for name in sorted(p.name for p in b.store_dir.glob("*.arrow")):
        assert (b.store_dir / name).read_bytes() == (
            again.store_dir / name
        ).read_bytes(), name


def test_a_store_in_one_bucket_holds_the_same_rows(built, tmp_path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    run_dir, _base, b = built
    one = build_support(
        run_dir, tmp_path / "support", block_rows=16, bucket_bytes=1 << 30
    )
    assert one.report["buckets"] == 1
    for x, y in zip(_store_tables(b.store_dir), _store_tables(one.store_dir)):
        assert x.equals(y)


def test_an_unfinished_block_is_rebuilt_and_the_rest_reused(built, tmp_path):
    import shutil

    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    run_dir, base, b = built
    work = tmp_path / "work"
    shutil.copytree(base / "work", work)
    blocks = sorted((work / "blocks").iterdir())
    (blocks[0] / "stamp.json").unlink()  # killed between its files and its stamp
    victim = next(blocks[1].glob("*-reads.arrow"))
    victim.write_bytes(victim.read_bytes()[:-8])  # a file cut short
    again = build_support(
        run_dir, tmp_path / "support", work_dir=work, block_rows=16, bucket_bytes=2_000
    )
    assert again.report["blocks_reused"] == again.report["blocks"] - 2
    for x, y in zip(_store_tables(b.store_dir), _store_tables(again.store_dir)):
        assert x.equals(y)


def test_a_run_from_before_the_extent_rule_builds_with_extent_unjudged(run, tmp_path):
    import json
    import shutil

    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    _demux, run_dir = run
    old = tmp_path / "old_run"
    shutil.copytree(run_dir, old)
    rd = old / "rounds" / "r01"
    (rd / "final_params.json").unlink(missing_ok=True)
    for path in (rd / "params.json", old / "manifest.json"):
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        for holder in (record.get("params"), record.get("parameters")):
            if isinstance(holder, dict):
                holder.pop("end_tolerance", None)
        path.write_text(json.dumps(record))
    b = build_support(old, tmp_path / "support", block_rows=64)
    assert b.report["end_tolerance"] is None and b.report["rules_source"] == "round"
    placement = _store_tables(b.store_dir)[0].column("placement").to_pylist()
    placed = [p for p in placement if p & wire.PLACED]
    assert placed and all(p & wire.EXTENT_UNJUDGED for p in placed)
    assert not any(p & wire.EXTENT_REFUSED for p in placement)


def _flip_a_departure(path: Path) -> None:
    """Change one stored departure base in place: same size, same counts, so
    the stamp cannot see it (it refuses a re-encoded file at open) and only
    rebuilding the reads can. Written to a new file and moved over the old,
    never through a link a published revision shares."""
    import shutil

    mm = pa.memory_map(str(path), "r")
    start = mm.read_buffer(1).address
    mm.seek(0)
    chunk = pa.ipc.open_file(mm).read_all().column("base").chunk(0)
    assert len(chunk)
    at = chunk.buffers()[1].address - start + chunk.offset
    data = bytearray(path.read_bytes())
    data[at] = ord("T") if data[at] != ord("T") else ord("C")
    del chunk, mm
    tmp = path.with_suffix(".new")
    tmp.write_bytes(bytes(data))
    shutil.move(tmp, path)


def test_a_store_that_does_not_rebuild_its_reads_is_refused(built, tmp_path):
    import shutil

    from constellation.sequencing.transcriptome.atlas.schemas import DEPARTURES_FILE
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
        verify_store,
    )

    run_dir, base, b = built
    bad = tmp_path / "support"
    shutil.copytree(b.store_dir, bad)
    _flip_a_departure(bad / DEPARTURES_FILE)
    with pytest.raises(AtlasBuildError, match="does not rebuild"):
        verify_store(
            bad, base / "work" / "consensus.arrow", run_dir / "corpus" / "reads.arrow"
        )


# ── P5: revisions, tables, publication, the verb ──────────────────────


def test_current_is_repointed_in_one_rename_with_a_textfile_where_links_fail(
    tmp_path, monkeypatch
):
    import errno
    import os

    from constellation.core import revisions as R

    atlas = tmp_path / "atlas"
    for rev in ("r1", "r2"):
        b = R.building_dir(atlas, rev)
        b.mkdir(parents=True)
        (b / "x").write_text(rev)
        (b / "manifest.json").write_text('{"kind": "test"}')
        R.publish(atlas, b, rev)
    assert R.current_revision(atlas) == "r2" and (atlas / R.CURRENT).is_symlink()
    assert R.list_revisions(atlas) == ["r1", "r2"]

    def refuse(*_a, **_k):
        raise OSError(errno.EPERM, "no symlinks here")

    monkeypatch.setattr(os, "symlink", refuse)
    assert R.point_current(atlas, "r1") == "textfile"
    assert not (atlas / R.CURRENT).exists() and R.current_revision(atlas) == "r1"
    monkeypatch.undo()
    assert R.point_current(atlas, "r2") == "symlink"
    assert not (atlas / R.CURRENT_TXT).exists()
    # A revision is never replaced, and pruning keeps only the current one.
    b = R.building_dir(atlas, "r2")
    b.mkdir()
    with pytest.raises(FileExistsError):
        R.publish(atlas, b, "r2")
    assert R.prune(atlas).removed == ["r1"] and R.list_revisions(atlas) == ["r2"]


def test_link_tree_shares_files_with_the_revision_it_reuses(tmp_path):
    from constellation.core.revisions import link_tree

    src = tmp_path / "a" / "support"
    (src / "sub").mkdir(parents=True)
    (src / "reads.arrow").write_bytes(b"x" * 10)
    (src / "sub" / "y").write_text("y")
    assert link_tree(src, tmp_path / "b" / "support") == 2
    assert (tmp_path / "b" / "support" / "reads.arrow").stat().st_ino == (
        src / "reads.arrow"
    ).stat().st_ino


def _samples_demux(tmp_path):
    d = tmp_path / "demux_with_samples"
    (d / "samples").mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": [0, 1, 2], "sample_name": ["s0", "s1", "s2"]}),
        d / "samples" / "samples.parquet",
    )
    return d


@pytest.fixture(scope="module")
def atlas(run, tmp_path_factory):
    """The fixture run's atlas, with samples, in its own directory."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    _demux, run_dir = run
    base = tmp_path_factory.mktemp("atlas")
    b = build_atlas(
        run_dir, base / "atlas", demux_dir=_samples_demux(base), block_rows=16
    )
    return run_dir, base, b


def test_an_atlas_is_published_whole_with_a_record_of_each_stage(atlas):
    import json

    from constellation.core.manifests import manifest_kind, read_manifest
    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest

    run_dir, base, b = atlas
    assert b.built and R.resolve_current(base / "atlas") == b.revision_dir
    assert manifest_kind(b.revision_dir) == "transcriptome_atlas"
    m = read_manifest(b.revision_dir, AtlasManifest)
    assert m.contents == ["support", "evidence", "tables", "fasta", "samples"]
    assert set(m.stages) == set(m.contents) and not m.reused
    assert m.rules["end_tolerance"] == 30 and m.orf["min_aa_length"] is not None
    assert m.verified["verified_reads"] == m.n_reads and m.placement["placed"] > 0
    for name in m.contents:
        rec = json.loads((b.revision_dir / "stages" / f"{name}.json").read_text())
        assert rec["key"] == m.stages[name] and rec["inputs"]
    assert (b.revision_dir / "samples" / "samples.parquet").exists()
    # Nothing of the build is left behind.
    assert not R.unfinished_builds(base / "atlas")
    assert not (base / "atlas" / R.WORK).exists()


def test_the_index_and_sequences_are_the_runs_clusters_with_what_the_store_found(atlas):
    import xxhash

    run_dir, _base, b = atlas
    tables = b.revision_dir / "tables"
    index = pq.read_table(tables / "index.parquet")
    clusters = pq.read_table(run_dir / "clusters.parquet").sort_by("cluster_id")
    assert index.column("cluster_id").equals(clusters.column("cluster_id"))
    for c in (
        "orf_start",
        "orf_end",
        "orf_strand",
        "codon_table",
        "n_unique_sequences",
        "representative_read_id",
    ):
        assert index.column(c).to_pylist() == clusters.column(c).to_pylist(), c
    n = index.column("n_reads").to_numpy()
    assert np.array_equal(
        index.column("read_hi").to_numpy() - index.column("read_lo").to_numpy(), n
    )
    assert np.array_equal(
        index.column("n_placed").to_numpy() + index.column("n_unplaced").to_numpy(), n
    )
    cons = clusters.column("consensus_sequence").to_pylist()
    assert index.column("length").to_pylist() == [len(c) for c in cons]
    assert index.column("consensus_digest").to_pylist() == [
        xxhash.xxh3_128_digest(c.encode()) for c in cons
    ]
    assert sum(index.column("n_absorbed_reads").to_pylist()) > 0
    seqs = pq.read_table(tables / "sequences.parquet")
    assert seqs.column("consensus").to_pylist() == cons
    assert pq.ParquetFile(tables / "sequences.parquet").metadata.num_rows == len(cons)
    assert (tables / "feature_quant.parquet").exists() and (
        tables / "cluster_edges.parquet"
    ).exists()


def test_one_record_of_the_fasta_is_fetched_by_its_index(atlas):
    import pysam

    run_dir, _base, b = atlas
    clusters = pq.read_table(
        run_dir / "clusters.parquet", columns=["cluster_id", "consensus_sequence"]
    )
    fa = pysam.FastaFile(str(b.revision_dir / "fasta" / "cluster.fa.gz"))
    for cid, seq in zip(clusters.column(0).to_pylist(), clusters.column(1).to_pylist()):
        assert fa.fetch(f"cluster_{cid}") == seq
    assert (b.revision_dir / "fasta" / "cluster.fa.gz.gzi").exists()


def test_a_rebuild_makes_only_what_changed_and_shares_the_rest(atlas, tmp_path):
    import shutil

    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    run_dir, base, b = atlas
    atlas_dir = tmp_path / "atlas"
    shutil.copytree(base / "atlas", atlas_dir, symlinks=True)
    demux = _samples_demux(tmp_path)
    same = build_atlas(run_dir, atlas_dir, demux_dir=demux, block_rows=16)
    assert not same.built and same.revision == b.revision

    # A changed quantity table: new tables and FASTA, the same support.
    run2 = tmp_path / "run"
    shutil.copytree(run_dir, run2)
    fq = pq.read_table(run2 / "feature_quant.parquet")
    pq.write_table(fq.slice(0, max(fq.num_rows - 1, 0)), run2 / "feature_quant.parquet")
    # (the run moved, but what the support depends on did not)
    again = build_atlas(run2, atlas_dir, demux_dir=demux, block_rows=16)
    assert again.built and again.revision != b.revision
    # FASTA is keyed on the clusters' sequences, which did not change.
    assert set(again.manifest.reused) == {"support", "evidence", "samples", "fasta"}
    old = R.revision_dir(atlas_dir, b.revision) / "support" / "reads.arrow"
    new = again.revision_dir / "support" / "reads.arrow"
    assert old.stat().st_ino == new.stat().st_ino
    assert R.current_revision(atlas_dir) == again.revision
    assert R.list_revisions(atlas_dir) == sorted([b.revision, again.revision])


def test_a_build_stopped_before_publication_leaves_the_current_revision(
    atlas, tmp_path, monkeypatch
):
    import shutil

    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.cluster.denovo.em import atlas as A

    run_dir, base, b = atlas
    atlas_dir = tmp_path / "atlas"
    shutil.copytree(base / "atlas", atlas_dir, symlinks=True)

    # A changed quantity table: a new revision (new tables).
    run2 = tmp_path / "run"
    shutil.copytree(run_dir, run2)
    fq = pq.read_table(run2 / "feature_quant.parquet")
    pq.write_table(fq.slice(0, max(fq.num_rows - 1, 0)), run2 / "feature_quant.parquet")

    def killed(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(R, "publish", killed)
    with pytest.raises(KeyboardInterrupt):
        A.build_atlas(run2, atlas_dir, block_rows=16)
    assert R.current_revision(atlas_dir) == b.revision
    assert R.unfinished_builds(atlas_dir)
    monkeypatch.undo()
    done = A.build_atlas(run2, atlas_dir, block_rows=16)
    assert done.built and R.current_revision(atlas_dir) == done.revision
    assert not R.unfinished_builds(atlas_dir)


def test_two_builds_of_one_atlas_do_not_run_at_once(atlas, tmp_path):
    from constellation.core.locks import LockHeld, file_lock
    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    run_dir, _base, _b = atlas
    atlas_dir = tmp_path / "atlas"
    atlas_dir.mkdir()
    with file_lock(atlas_dir / R.LOCK):
        with pytest.raises(LockHeld):
            build_atlas(run_dir, atlas_dir, block_rows=16)


def test_the_support_key_moves_with_each_input_it_names(run, tmp_path):
    import json
    import os
    import shutil

    from constellation.core.stages import stage_key
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        run_rules,
        support_inputs,
    )

    _demux, run_dir = run
    r2 = tmp_path / "run"
    shutil.copytree(run_dir, r2)

    def key() -> str:
        return stage_key(**support_inputs(r2, 1, run_rules(r2, 1)))

    before = key()
    assert key() == before
    shard = sorted((r2 / "rounds" / "r01" / "assignments").glob("*.parquet"))[0]
    os.utime(shard, ns=(shard.stat().st_atime_ns, shard.stat().st_mtime_ns + 10**9))
    k1 = key()
    assert k1 != before
    nodes = pq.read_table(r2 / "cluster_nodes.parquet")
    pq.write_table(nodes, r2 / "cluster_nodes.parquet", compression="gzip")
    k2 = key()
    assert k2 != k1
    final = r2 / "rounds" / "r01" / "final_params.json"
    record = json.loads(final.read_text())
    record["params"]["end_tolerance"] = 31
    final.write_text(json.dumps(record))
    assert key() != k2


def test_the_atlas_verb_builds_and_reports(run, tmp_path, capsys):
    from constellation.cli.__main__ import _build_parser

    _demux, run_dir = run
    out = tmp_path / "atlas"
    args = _build_parser().parse_args(
        [
            "transcriptome",
            "atlas",
            "--run",
            str(run_dir),
            "--output-dir",
            str(out),
            "--verify",
            "2",
            "--prune",
        ]
    )
    assert args.func(args) == 0
    said = capsys.readouterr().out
    assert "atlas built" in said and "member reads" in said
    assert args.func(args) == 0
    assert "up to date" in capsys.readouterr().out
    bad = _build_parser().parse_args(["transcriptome", "atlas", "--run", str(tmp_path)])
    assert bad.func(bad) == 2


# ── P6: the M-step's evidence, put on each cluster ────────────────────


def _evidence_tables(revision_dir):
    ev = revision_dir / "evidence"
    return tuple(
        pa.ipc.open_file(pa.memory_map(str(ev / f"{n}.arrow"))).read_all()
        for n in ("columns", "arcs", "clusters")
    )


def test_each_clusters_evidence_is_its_templates_said_where_it_came_from(atlas):
    run_dir, _base, b = atlas
    cols, arcs, cl = _evidence_tables(b.revision_dir)
    assert cl.num_rows >= 2 and cols.num_rows and arcs.num_rows
    assert set(cl.column("mapping").to_pylist()) == {"replay"}
    assert all(cl.column("replay_verified").to_pylist())
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_templates,
    )

    rec = read_round_templates(run_dir / "rounds" / "r01")
    by_tid = {r["template_id"]: r for r in rec.to_pylist()}
    for row in cl.to_pylist():
        t = by_tid[row["source_template_id"]]
        assert (
            row["n_assigned"] == t["n_assigned"]
            and row["n_members_used"] == t["n_members_used"]
        )
        assert (
            row["n_members_used"] < row["n_assigned"]
        )  # the capped template: a sample
        # Its rows are its own, and every row of the template's evidence is there.
        here = cols.slice(row["col_lo"], row["col_hi"] - row["col_lo"])
        assert set(here.column("cluster_id").to_pylist()) == {row["cluster_id"]}
    idx = pq.read_table(
        b.revision_dir / "tables" / "index.parquet",
        columns=["cluster_id", "evidence_status"],
    )
    status = dict(zip(idx.column(0).to_pylist(), idx.column(1).to_pylist()))
    for cid in cl.column("cluster_id").to_pylist():
        assert status.pop(cid) == "replay"
    assert set(status.values()) == {"none"}


def test_mapped_arcs_are_the_replays_own_on_the_clusters_consensus(atlas):
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as R

    run_dir, _base, b = atlas
    _cols, arcs, cl = _evidence_tables(b.revision_dir)
    for row in cl.to_pylist():
        st = R.support_tables(
            R.replay_cluster(run_dir, row["cluster_id"]), space="consensus"
        )
        want = sorted(
            (min(u, v), max(u, v))
            for u, v in zip(
                st.arcs.column("u_col").to_pylist(), st.arcs.column("v_col").to_pylist()
            )
            if u is not None and v is not None and u >= 0 and v >= 0
        )
        mine = arcs.slice(row["arc_lo"], row["arc_hi"] - row["arc_lo"])
        got = sorted(
            (min(u, v), max(u, v))
            for u, v, s in zip(
                mine.column("u_col").to_pylist(),
                mine.column("v_col").to_pylist(),
                mine.column("self_edge").to_pylist(),
            )
            if u is not None and v is not None and not s
        )
        assert got == [w for w in want if w[0] != w[1]], row["cluster_id"]


def test_an_unverified_replay_falls_back_to_the_templates_alignment(
    atlas, tmp_path, monkeypatch
):
    from constellation.sequencing.transcriptome.cluster.denovo.em import replay as RP
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    run_dir, _base, b = atlas
    exact, _arcs, _cl = _evidence_tables(b.revision_dir)
    monkeypatch.setattr(
        RP, "verify_result", lambda *a, **k: ["nodes: differs (injected)"]
    )
    fb = build_atlas(run_dir, tmp_path / "atlas", block_rows=16, fasta=False)
    cols, _arcs2, cl = _evidence_tables(fb.revision_dir)
    assert set(cl.column("mapping").to_pylist()) == {"aligned"}
    assert not any(cl.column("replay_verified").to_pylist())
    assert all("injected" in d for d in cl.column("detail").to_pylist())
    idx = pq.read_table(
        fb.revision_dir / "tables" / "index.parquet", columns=["evidence_status"]
    )
    assert "aligned" in idx.column(0).to_pylist()
    # Where the template carries the column, the alignment puts it where the
    # replay does.
    key = ["cluster_id", "frame_col"]
    a = (
        exact.select([*key, "col", "template_col"])
        .sort_by([(k, "ascending") for k in key])
        .to_pylist()
    )
    f = cols.select([*key, "col"]).sort_by([(k, "ascending") for k in key]).to_pylist()
    pairs = [(x["col"], y["col"]) for x, y in zip(a, f) if x["template_col"] >= 0]
    assert pairs and all(x == y for x, y in pairs)


def test_a_rebuilt_survivors_evidence_is_composed_through_an_alignment():
    from types import SimpleNamespace

    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_evidence import (
        map_evidence,
    )

    # A node of frame columns 0..9 (after 12 bases the frame does not
    # reach) with a gap at frame column 4 and its last frame column beyond
    # its span, [0, 21); the rebuilt cluster carries one more base inside
    # (a base two columns from an end is clipped by the aligner's score
    # trim, which leaves it outside rather than misplaced).
    node_consensus = "GATTACAGGCTC" + "TACGTACGTT"
    cres = SimpleNamespace(
        cons_of_frame=np.array([12, 13, 14, 15, -1, 16, 17, 18, 19, 21]),
        consensus=node_consensus,
    )
    lo, hi = 0, 21
    rebuilt = node_consensus[:15] + "G" + node_consensus[15:21]
    cols = pa.table(
        {
            "frame_col": pa.array([2, 4, 6, 9], pa.int32()),
            "template_col": pa.array([2, -1, 5, 8], pa.int32()),
            **{
                n: pa.array([0] * 4, pa.int32())
                for n in ("candidate", "run_len", "hp_run", "signature")
            },
            **{n: pa.array([0] * 4, pa.int8()) for n in ("route", "major", "minor")},
            **{
                n: pa.array([0.0] * 4)
                for n in (
                    "depth",
                    "base_cov",
                    "minor_frac",
                    "uncov_frac",
                    "eps",
                    "effect",
                    "p_value",
                )
            },
            "kept": pa.array([True] * 4),
        }
    )
    arcs = pa.table(
        {
            "u_frame_col": pa.array([2], pa.int32()),
            "v_frame_col": pa.array([6], pa.int32()),
            "self_edge": [False],
            "n11": [3],
            "n": [9],
            "phi": [0.9],
            "log_odds": [2.0],
            "p_value": [0.01],
        }
    )
    same, same_arcs, how = map_evidence(
        cols,
        arcs,
        cluster_consensus=node_consensus[lo:hi],
        child=(cres, lo, hi),
        template_sequence=None,
    )
    assert how == "replay"
    assert same.column("col").to_pylist() == [14, None, 17, None]
    assert same.column("status").to_pylist() == [
        "mapped",
        "insertion",
        "mapped",
        "outside",
    ]
    got, got_arcs, how = map_evidence(
        cols,
        arcs,
        cluster_consensus=rebuilt,
        child=(cres, lo, hi),
        template_sequence=None,
    )
    assert how == "replay+aligned"
    assert got.column("col").to_pylist() == [14, None, 18, None]
    assert got_arcs.column("u_col").to_pylist() == [14] and got_arcs.column(
        "v_col"
    ).to_pylist() == [18]
    # The template's columns ride on the arcs.
    assert got_arcs.column("u_template_col").to_pylist() == [2]
    assert got_arcs.column("v_template_col").to_pylist() == [5]


# ── P7: the read API ──────────────────────────────────────────────────


def test_an_atlas_opens_from_its_directory_a_revision_or_its_run(atlas, tmp_path):
    import shutil

    from constellation.sequencing.transcriptome.atlas.read import AtlasError, open_atlas

    run_dir, base, b = atlas
    for where in (base / "atlas", b.revision_dir):
        a = open_atlas(where)
        assert a.revision == b.revision and a.path == b.revision_dir
    run2 = tmp_path / "run"
    run2.mkdir()
    shutil.copytree(base / "atlas", run2 / "atlas", symlinks=True)
    assert open_atlas(run2).revision == b.revision
    with pytest.raises(AtlasError, match="not an atlas"):
        open_atlas(tmp_path / "nothing")


def test_atlas_info_and_a_clusters_detail(atlas):
    from constellation.sequencing.transcriptome.atlas.read import (
        AtlasError,
        atlas_cluster,
        atlas_info,
        open_atlas,
    )

    run_dir, base, b = atlas
    a = open_atlas(base / "atlas")
    info = atlas_info(a)
    assert info["capabilities"] == {
        k: True for k in ("support", "evidence", "tables", "fasta", "samples")
    }
    assert info["samples"] == {"0": "s0", "1": "s1", "2": "s2"} and info["wire"] == 2
    clusters = pq.read_table(run_dir / "clusters.parquet").to_pylist()
    fq = pq.read_table(run_dir / "feature_quant.parquet")
    for c in clusters:
        d = atlas_cluster(a, c["cluster_id"])
        assert d["consensus"] == c["consensus_sequence"] and d["consensus_checked"]
        assert (
            d["protein"] == c["predicted_protein"] and d["orf_start"] == c["orf_start"]
        )
        want = fq.filter(pc.equal(fq.column("feature_id"), c["cluster_id"]))
        assert sorted(x["count"] for x in d["samples"]) == sorted(
            want.column("count").to_pylist()
        )
        assert all(x["sample"] == f"s{x['sample_id']}" for x in d["samples"])
        if d["evidence_status"] == "replay":
            assert d["evidence"]["mapping"] == "replay"
        else:
            assert d["evidence"] is None
    with pytest.raises(AtlasError, match="no cluster"):
        atlas_cluster(a, 10**9)


def test_the_wire_from_the_store_rebuilds_every_member(atlas):
    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.atlas.read import (
        atlas_support,
        open_atlas,
    )
    from constellation.sequencing.transcriptome.atlas.store import rebuild_window
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
    )

    run_dir, base, _b = atlas
    a = open_atlas(base / "atlas")
    rs = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:
        for cid in a.index.column("cluster_id").to_pylist():
            t, meta = atlas_support(a, cid)
            assert (
                meta["source"] == "store"
                and meta["wire"] == 2
                and meta["verification"]["passed"]
            )
            assert t.reads.schema.equals(wire.READS_SCHEMA)
            assert t.departures.schema.equals(wire.DEPARTURES_SCHEMA)
            assert t.insertions.schema.equals(wire.INSERTIONS_SCHEMA)
            assert t.columns.schema.equals(wire.COLUMNS_SCHEMA)
            assert t.arcs.schema.equals(wire.ARCS_SCHEMA)
            assert t.n_columns == len(t.consensus) == t.columns.num_rows
            want = rs.take_sequences(t.reads.column("read_row").to_numpy())
            dep = t.departures.to_pylist()
            ins = t.insertions.to_pylist()
            for r in t.reads.to_pylist():
                d = [x for x in dep if x["read_idx"] == r["idx"]]
                i = [x for x in ins if x["read_idx"] == r["idx"]]
                got = rebuild_window(
                    t.consensus.encode(),
                    r["span_lo"],
                    r["span_hi"],
                    [x["col"] for x in d],
                    [x["base"] for x in d],
                    [x["before_col"] for x in i],
                    [x["kind"] for x in i],
                    [x["bases"] for x in i],
                )
                assert got == want[r["idx"]].encode()
                assert r["n_departures"] == len(d)
                if r["placement"] & wire.PLACED:
                    assert r["clip_5p"] == sum(
                        len(x["bases"]) for x in i if x["kind"] == 1
                    )
                    assert r["clip_3p"] == sum(
                        len(x["bases"]) for x in i if x["kind"] == 2
                    )
            # The arcs and candidate columns are the cluster's mapped evidence.
            if meta["evidence"] is not None:
                assert (
                    t.arcs.num_rows
                    and t.columns.filter(t.columns.column("candidate")).num_rows
                )
                assert meta["evidence"]["source_template_id"] == meta["template_id"]
            else:
                assert t.arcs.num_rows == 0
    finally:
        rs.close()


def test_find_in_atlas_by_id_content_id_read_id_and_protein(atlas):
    from constellation.sequencing.transcriptome.atlas.read import (
        find_in_atlas,
        open_atlas,
        reads_by_id,
    )

    run_dir, base, _b = atlas
    a = open_atlas(base / "atlas")
    idx = a.index
    cid = idx.column("cluster_id")[1].as_py()
    assert find_in_atlas(a, str(cid)).column("cluster_id").to_pylist() == [cid]
    assert find_in_atlas(a, f"cluster_{cid}").column("cluster_id").to_pylist() == [cid]
    content = idx.column("consensus_content_id")[1].as_py()
    assert cid in find_in_atlas(a, str(content)).column("cluster_id").to_pylist()
    rows = reads_by_id(a, ["concat_AB"])
    assert rows.num_rows == 2
    got = sorted(find_in_atlas(a, "concat_AB").column("cluster_id").to_pylist())
    assert got == sorted(set(rows.column("cluster_id").to_pylist()))
    prot = pq.read_table(
        run_dir / "clusters.parquet", columns=["cluster_id", "predicted_protein"]
    ).to_pylist()
    p = next(
        x for x in prot if x["predicted_protein"] and len(x["predicted_protein"]) > 12
    )
    sub = p["predicted_protein"][3:11]
    assert p["cluster_id"] in find_in_atlas(a, sub).column("cluster_id").to_pylist()
    assert find_in_atlas(a, "no_such_read").num_rows == 0


def test_export_bam_holds_every_member_aligned_to_its_consensus(atlas, tmp_path):
    import pysam

    from constellation.sequencing.transcriptome.atlas.read import export_bam, open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
    )

    run_dir, base, _b = atlas
    a = open_atlas(base / "atlas")
    ids = a.index.column("cluster_id").to_pylist()
    path = export_bam(a, ids, tmp_path / "members.bam")
    seqs = {
        f"cluster_{c}": s
        for c, s in zip(
            *pq.read_table(
                run_dir / "clusters.parquet",
                columns=["cluster_id", "consensus_sequence"],
            )
            .to_pydict()
            .values()
        )
    }
    rs = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:
        corpus = dict(
            zip(
                [
                    i if w is None else f"{i}:{w}"
                    for i, w in zip(rs.read_id.to_pylist(), rs.window_start.to_pylist())
                ],
                rs.sequence.to_pylist(),
            )
        )
    finally:
        rs.close()
    n = 0
    with pysam.AlignmentFile(str(path), "rb") as bam:
        for rec in bam:
            n += 1
            assert rec.query_sequence == corpus[rec.query_name].upper()
            if rec.is_unmapped:
                continue
            assert rec.mapping_quality == 255  # not available
            ref = seqs[rec.reference_name].upper()
            # =/X say what the bytes say, and the walk ends at the read's.
            q = rec.query_alignment_start
            t = rec.reference_start
            for op, length in rec.cigartuples:
                if op in (7, 8):
                    for k in range(length):
                        assert (rec.query_sequence[q + k] == ref[t + k]) == (op == 7)
                    q += length
                    t += length
                elif op == 1:
                    q += length
                elif op == 2:
                    t += length
            assert q == rec.query_alignment_end and t == rec.reference_end
    assert n == a.store.n_reads


# ── Codex's review of PR1 (2026-12-03) ────────────────────────────────


def test_the_floor_is_judged_at_full_precision(run, tmp_path):
    """A floor of 0.97 narrowed to float32 is 0.9700000286: a read matching
    exactly 97 of 100 bases was refused. The floor reaches the judgement as
    the run's own value; only the stored copy is narrowed."""
    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        align_members,
        build_support,
    )

    _demux, run_dir = run
    build_support(run_dir, tmp_path / "support", work_dir=tmp_path / "work", keep_work=True, verify=0)
    facts = pa.ipc.open_file(pa.memory_map(str(tmp_path / "work" / "facts.arrow"))).read_all()
    assert facts.schema.field("floor").type == pa.float64()
    assert set(facts.column("floor").to_pylist()) == {0.97}

    rng = np.random.default_rng(5)
    cons = "".join(rng.choice(list("ACGT"), 100))
    read = list(cons)
    for at in (30, 50, 70):
        read[at] = "A" if read[at] != "A" else "C"
    read = "".join(read).encode()
    a = align_members([read], [cons.encode()], np.array([0.97]), end_tolerance=30)
    assert a.n_match[0] == 97 and a.aln_len[0] == 100
    assert a.placement[0] & wire.BELOW_FLOOR == 0
    narrowed = align_members(
        [read], [cons.encode()], np.array([0.97], np.float32).astype(np.float64), end_tolerance=30
    )
    assert narrowed.placement[0] & wire.BELOW_FLOOR  # what the float32 floor did


def test_a_rebuilt_clusters_replay_reports_the_m_steps_own_sampling(run):
    """A rebuilt survivor's aligned reads are the rebuild's sample (its own
    cap); whether a read voted in the M-step is the round's record, or
    unknown where the record does not say."""
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as R
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import index_round
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_reads,
        read_round_templates,
    )

    _demux, run_dir = run
    rd = run_dir / "rounds" / "r01"
    rec = {r["template_id"]: r for r in read_round_templates(rd).to_pylist()}
    per_read = {r["read_row"]: r["sampled"] for r in read_round_reads(rd).to_pylist()}
    index = index_round(rd)
    base = 2 << 40
    rebuilt = [c for c in pq.read_table(run_dir / "cluster_nodes.parquet").to_pylist() if c["rebuilt"]]
    assert rebuilt
    seen_unknown = False
    for c in rebuilt:
        st = R.support_tables(R.replay_cluster(run_dir, c["cluster_id"]), space="consensus")
        for r in st.reads.to_pylist():
            parent = int(index.node_parent[int(r["source_node"]) - base])
            t = rec[parent]
            if r["read_row"] in per_read:
                want = per_read[r["read_row"]]
            elif t["n_members_used"] >= t["n_assigned"]:
                want = True
            elif t["n_members_used"] == 0:
                want = False
            else:
                want = None
            assert r["mstep_sampled"] == want, (c["cluster_id"], r["read_row"])
            seen_unknown |= want is None
    assert seen_unknown  # a capped template without a per-read record: not guessed


def _big_cluster(n_reads: int, seed: int = 3):
    from constellation.sequencing.transcriptome.atlas import wire

    rng = np.random.default_rng(seed)
    cons = "".join(rng.choice(list("ACGT"), 1500))
    members = []
    for k in range(n_reads):
        deps, ins, body = [], [], bytearray()
        subs = set(rng.choice(1500, 20, replace=False).tolist())
        for c in range(1500):
            if c in (400, 900) and k % 2:
                ins.append((c, wire.INSERT_INTERIOR, b"TT"))
                body += b"TT"
            b = ord(cons[c])
            if c in subs:
                b = ord("-") if c % 7 == 0 else ord("A" if cons[c] != "A" else "C")
                deps.append((c, b))
            if b != ord("-"):
                body.append(b)
        members.append(
            dict(cid=1, row=k, rid=f"r{k}", window=bytes(body), lo=0, hi=1500,
                 placement=wire.PLACED, deps=deps, ins=ins, alleles={})
        )
    return cons, members


def _member_cigar(m, consensus=None):
    """A member's CIGAR walked column by column from how the fixture built
    it, not from the store: its clips, each column's insertions and base,
    ``=`` where the read's byte is the consensus's — in any case, given a
    consensus (a BAM keeps none); without one every departure but a gap is
    ``X``."""
    from constellation.sequencing.transcriptome.atlas import wire

    if m["lo"] is None:
        return None
    deps = dict(m["deps"])
    interior, clip5, clip3 = {}, 0, 0
    for col, kind, bases in m["ins"]:
        if kind == wire.INSERT_INTERIOR:
            interior[col] = interior.get(col, 0) + len(bases)
        elif kind == wire.INSERT_CLIP_5P:
            clip5 = len(bases)
        elif kind == wire.INSERT_CLIP_3P:
            clip3 = len(bases)
    ops = []

    def push(op, n):
        if n > 0:
            if ops and ops[-1][0] == op:
                ops[-1] = (op, ops[-1][1] + n)
            else:
                ops.append((op, n))

    push(4, clip5)
    for col in range(m["lo"], m["hi"]):
        push(1, interior.get(col, 0))
        b = deps.get(col)
        if b == ord("-"):
            push(2, 1)
        elif b is None or (
            consensus is not None and chr(b).upper() == consensus[col].upper()
        ):
            push(7, 1)
        else:
            push(8, 1)
    push(1, interior.get(m["hi"], 0))
    push(4, clip3)
    return ops


def test_bam_cigars_are_the_column_walks_and_linear_in_the_reads(hand_store, tmp_path):
    """Each stored read's CIGAR against the walk of the member as it was
    built, with and without its consensus (a lower-case base matching its
    consensus base is ``=`` only with), and every query byte consumed."""
    import time

    from constellation.sequencing.transcriptome.atlas.read import cluster_cigars
    from constellation.sequencing.transcriptome.atlas.store import SupportStore

    consensus, members, _stamp, store = hand_store
    # The fixture holds a lower-case read base where its consensus has it.
    assert any(
        chr(b).islower() and chr(b).upper() == consensus[m["cid"]][c]
        for m in members
        for c, b in m["deps"]
    )
    for cid, cons in consensus.items():
        want = [m for m in members if m["cid"] == cid]
        sl = store.cluster_slice(cid)
        bare, with_cons = cluster_cigars(sl), cluster_cigars(sl, cons)
        assert bare == [_member_cigar(m) for m in want]
        assert with_cons == [_member_cigar(m, cons) for m in want]
        for m, ops in zip(want, with_cons):
            if ops is not None:
                assert sum(n for op, n in ops if op in (1, 4, 7, 8)) == len(m["window"])
    assert any(
        a != b
        for cid, cons in consensus.items()
        for a, b in zip(
            cluster_cigars(store.cluster_slice(cid)),
            cluster_cigars(store.cluster_slice(cid), cons),
        )
    )
    cons, big = _big_cluster(2_000)
    _write_store(tmp_path / "big", big, 1_000)
    sl = SupportStore.open(tmp_path / "big").cluster_slice(1)
    t = time.perf_counter()
    got = cluster_cigars(sl, cons)
    assert time.perf_counter() - t < 2.0  # quadratic before: ~25 s
    assert got[1] == _member_cigar(big[1], cons)


def test_a_run_without_compact_evidence_builds_an_empty_evidence_stage(run, tmp_path):
    import shutil

    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    _demux, run_dir = run
    legacy = tmp_path / "legacy"
    shutil.copytree(run_dir, legacy)
    for key in ("columns", "covariance", "reads", "sample_sites", "templates", "disagreements"):
        shutil.rmtree(legacy / "rounds" / "r01" / "mstep" / key, ignore_errors=True)
    b = build_atlas(legacy, tmp_path / "atlas", block_rows=64)
    assert b.built and b.report["evidence"]["clusters"] == 0
    status = pq.read_table(b.revision_dir / "tables" / "index.parquet", columns=["evidence_status"])
    assert set(status.column(0).to_pylist()) == {"none"}
    store = pa.ipc.open_file(pa.memory_map(str(b.revision_dir / "support" / "reads.arrow"))).read_all()
    assert store.column("mstep_sampled").null_count == store.num_rows  # nothing recorded


def test_a_resume_keeps_every_stage_an_interrupted_build_finished(run, tmp_path, monkeypatch):
    from constellation.sequencing.transcriptome.cluster.denovo.em import atlas_build as AB
    from constellation.sequencing.transcriptome.cluster.denovo.em import atlas_evidence as AE
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas

    _demux, run_dir = run
    atlas_dir = tmp_path / "atlas"
    real = AE.build_evidence

    def fails(*_a, **_k):
        raise RuntimeError("killed in the evidence stage")

    monkeypatch.setattr(AE, "build_evidence", fails)
    with pytest.raises(RuntimeError, match="evidence stage"):
        build_atlas(run_dir, atlas_dir, block_rows=16)
    monkeypatch.setattr(AE, "build_evidence", real)

    def realigned(*_a, **_k):
        raise AssertionError("the support was built again")

    monkeypatch.setattr(AB, "align_block", realigned)
    monkeypatch.setattr(AB, "reduce_blocks", realigned)
    done = build_atlas(run_dir, atlas_dir, block_rows=16, resume=True)
    assert done.built and done.manifest.reused["support"].startswith("unfinished build")
    from constellation.core import revisions as R

    assert not R.unfinished_builds(atlas_dir) and not (atlas_dir / R.WORK).exists()


def test_verification_asked_for_runs_whether_or_not_anything_is_built(run, tmp_path):
    import shutil

    from constellation.cli.__main__ import _build_parser
    from constellation.sequencing.transcriptome.atlas.schemas import DEPARTURES_FILE
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import build_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import AtlasBuildError

    _demux, run_dir = run
    atlas_dir = tmp_path / "atlas"
    first = build_atlas(run_dir, atlas_dir, block_rows=16, verify=0)
    assert first.manifest.verified["verified_reads"] == 0
    again = build_atlas(run_dir, atlas_dir, block_rows=16, verify="all")
    assert not again.built
    assert again.report["verify"]["verified_reads"] == first.manifest.n_reads
    some = build_atlas(run_dir, atlas_dir, block_rows=16, verify=2)
    assert some.report["verify"]["verified_clusters"] == 2
    assert build_atlas(run_dir, atlas_dir, block_rows=16).report == {}  # the default: nothing asked

    # A store that does not rebuild its reads is found on request.
    support = again.revision_dir / "support"
    _flip_a_departure(support / DEPARTURES_FILE)
    with pytest.raises(AtlasBuildError, match="does not rebuild"):
        build_atlas(run_dir, atlas_dir, block_rows=16, verify="all")

    parse = _build_parser().parse_args
    assert parse(["transcriptome", "atlas", "--run", "x", "--verify", "all"]).verify == "all"
    assert parse(["transcriptome", "atlas", "--run", "x", "--verify", "5"]).verify == 5
    with pytest.raises(SystemExit):
        parse(["transcriptome", "atlas", "--run", "x", "--verify", "-1"])
