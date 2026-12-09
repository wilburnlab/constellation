"""Fixtures for the transcriptome atlas (docs/plans/transcriptome-atlas.md, PR1).

Two kinds, because a real EM run cannot be made to hold the cases the store
must keep: every member of a final cluster passed the E-step against its
template, so against its final consensus almost every member passes too.

* :func:`atlas_run` — a real run of the three-gene panel, for what only a
  run has: membership recovered from its last round, a template that split
  (gene C's haplotypes), a survivor the final merge rebuilt, templates over
  the M-step's member cap (gene A has 40 reads, the cap is 12), and a read
  holding two windows (a concatemer of genes A and B).
* :func:`fold_run` — a copy of a run finalized again with two of its
  clusters reported the same, so the EM's own closing fold folds one into
  the other (the panel folds nothing on its own).
* :func:`synthetic_support` — a small corpus and two consensus sequences,
  where any read can be made a member of any cluster: the members that pass,
  fall below the floor, are refused for extent, are placed over too little,
  and cannot be placed at all; IUPAC and lower-case bases; and one read's two
  windows in two clusters. Each read carries the status it must get.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from _em_fixtures import mutate, random_utr, three_gene_panel


def _em_params(*, rounds: int, cap: int):
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import MStepParams
    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import EmParams

    return EmParams(
        rounds=rounds,
        threads=1,
        mstep_workers=1,
        max_window_length=None,
        min_aa_length=30,
        estep_aligner="native",
        mstep=MStepParams(max_members_per_template=cap),
    )


def atlas_run(base: Path, *, rounds: int = 1, cap: int = 12) -> tuple[Path, Path]:
    """``(demux_dir, run_dir)``: the three-gene panel with its concatemer,
    clustered by ``rounds`` EM rounds with the member cap at ``cap``."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import run_em

    demux = three_gene_panel(base, concatemer=True)
    run = base / "em"
    run_em(demux, run, params=_em_params(rounds=rounds, cap=cap), report=False)
    return demux, run


def fold_run(
    demux: Path, run_dir: Path, dest: Path, pair: tuple[int, int], *, cap: int = 12
) -> Path:
    """A copy of ``run_dir`` at ``dest``, finalized again (``--resume
    --rounds 0``) with the final clusters whose round nodes are ``pair``
    (two node template ids) reported the same by the graph of the clusters
    as written. Only that verdict is given: the EM's own closing fold
    (``rounds._fold_same_final``) groups the pair, picks the survivor,
    checks every absorbed read's extent against the survivor's consensus
    and writes the fold to ``cluster_nodes.parquet``
    (``folded_node_template_ids``), ``folded_final.parquet``, the membership
    and the counts. ``run_dir``'s final merge must have rebuilt a survivor,
    since the fold runs only then.

    The panel folds nothing on its own: two clusters are the same after
    the final rebuild only by an accident of the rebuild, which no small
    panel can be made to have on purpose.
    """
    import shutil

    import numpy as np

    from constellation.sequencing.transcriptome.cluster.denovo.em import rounds as R

    shutil.copytree(run_dir, dest, symlinks=True)
    ids: list[int] = []
    relate, mergeable = R._relate_final_clusters, R.gr.mergeable_pairs

    def related(rd, final, params, log):
        ids[:] = [int(i) for i in final["export_graph"]["ids"]]
        return relate(rd, final, params, log)

    def same(edges, predicate, *, exact_only=False):
        out = mergeable(edges, predicate, exact_only=exact_only)
        # The final merge asks too (not exact only), before the clusters
        # are related: only the closing fold is told.
        if not exact_only or not ids:
            return out
        a, b = (int(t) for t in pair)
        add = {
            "src_template_id": a,
            "dst_template_id": b,
            "src_row": ids.index(a),
            "dst_row": ids.index(b),
            "off_5p": 0,
            "off_3p": 0,
        }
        for name, value in add.items():
            out[name] = np.append(out[name], np.int64(value))
        out["identical"] = np.append(out["identical"], False)
        out["kin_exempt"] = np.append(out["kin_exempt"], True)
        return out

    R._relate_final_clusters, R.gr.mergeable_pairs = related, same
    try:
        R.run_em(demux, dest, params=_em_params(rounds=0, cap=cap), resume=True, report=False)
    finally:
        R._relate_final_clusters, R.gr.mergeable_pairs = relate, mergeable
    return dest


#: Status names a member must get (the store's placement bits, by name).
PLACED = "placed"
BELOW_FLOOR = "below_floor"
UNDER_PLACED = "under_placed"
EXTENT_REFUSED = "extent_refused"
UNPLACED = "unplaced"


@dataclass(frozen=True)
class SyntheticSupport:
    corpus: Path
    #: cluster_id -> consensus
    consensus: dict[int, str]
    #: read_row, cluster_id, role, source_node, floor — one row per member
    members: pa.Table
    #: read_row -> the status it must get
    expect: dict[int, str]
    #: read_row -> its corpus sequence (the transcript window)
    windows: dict[int, str]
    end_tolerance: int = 30


def synthetic_support(tmp_path: Path, *, seed: int = 20261203) -> SyntheticSupport:
    """A corpus of 16 windows in two clusters, written in corpus order."""
    rng = np.random.default_rng(seed)
    a = random_utr(rng, 600)
    b = random_utr(rng, 500)
    rows: list[tuple[str, int, str, int, str]] = []  # read_id, window_start, seq, cluster, expect

    for i in range(6):
        rows.append((f"a{i:02d}", 10, mutate(rng, a, 0.01), 0, PLACED))
    # IUPAC codes, an N and lower case: stored byte for byte.
    iupac = list(mutate(rng, a, 0.005))
    for pos, base in ((50, "R"), (180, "Y"), (300, "N"), (420, "a")):
        iupac[pos] = base
    rows.append(("a_iupac", 10, "".join(iupac), 0, PLACED))
    rows.append(("a_noisy", 10, mutate(rng, a, 0.10), 0, BELOW_FLOOR))
    # 80 nt the consensus does not have, before its start: another extent.
    rows.append(("a_long5", 10, random_utr(rng, 80) + mutate(rng, a, 0.005), 0, EXTENT_REFUSED))
    # Shares only its first 150 nt with the consensus: placed over too little.
    rows.append(("a_short", 10, a[:150] + random_utr(rng, 450), 0, UNDER_PLACED))
    rows.append(("a_nothing", 10, "N" * 200, 0, UNPLACED))
    # One read, two windows, two clusters.
    rows.append(("concat", 10, mutate(rng, a, 0.005), 0, PLACED))
    rows.append(("concat", 640, mutate(rng, b, 0.005), 1, PLACED))
    for i in range(3):
        rows.append((f"b{i:02d}", 10, mutate(rng, b, 0.01), 1, PLACED))

    # Corpus order: read_id, then sequence, sample_id and window_start.
    rows.sort(key=lambda r: (r[0], r[2], 0, r[1]))
    table = pa.table(
        {
            "read_id": pa.array([r[0] for r in rows], pa.string()),
            "sequence": pa.array([r[2] for r in rows], pa.large_string()),
            "sample_id": pa.array([i % 3 for i in range(len(rows))], pa.int64()),
            "dorado_quality": pa.array([25.0] * len(rows), pa.float32()),
            "window_start": pa.array([r[1] for r in rows], pa.int32()),
        }
    )
    corpus = tmp_path / "corpus" / "reads.arrow"
    corpus.parent.mkdir(parents=True)
    with pa.OSFile(str(corpus), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
        w.write_table(table)

    n = len(rows)
    members = pa.table(
        {
            "read_row": pa.array(np.arange(n), pa.int64()),
            "cluster_id": pa.array([r[3] for r in rows], pa.int64()),
            "role": pa.array([0] * n, pa.int8()),
            "source_node": pa.array([1000 + r[3] for r in rows], pa.int64()),
            "floor": pa.array([0.97] * n, pa.float32()),
        }
    )
    return SyntheticSupport(
        corpus=corpus,
        consensus={0: a, 1: b},
        members=members,
        expect={i: r[4] for i, r in enumerate(rows)},
        windows={i: r[2] for i, r in enumerate(rows)},
    )
