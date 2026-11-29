"""The single-site route end to end (2026-11-28, docs/plans/em-split-evidence.md, P4).

One gene, two alleles that differ at ONE substitution in the 3' UTR: 72 reads
of one, 48 of the other, with sequencing error in the UTRs only, so under ORF
seeding every read shares one exact ORF and one seed template. Round 1 runs
the route off (its templates are single seed reads); round 2 splits the
template on the lone site; round 3 must keep the split — the E-step must not
hand the minor child's reads back to the major one for the next M-step to
split again. No minimap2: native E-step.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _em_fixtures import mutate, random_orf, random_utr, write_demux  # noqa: E402

from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (  # noqa: E402
    read_round_templates,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import (  # noqa: E402
    EmParams,
    run_em,
)

N_MAJOR, N_MINOR = 72, 48
SITE = 150  # into the 3' UTR


def _panel(tmp_path: Path, seed: int = 20261128) -> Path:
    rng = np.random.default_rng(seed)
    utr5, orf, utr3 = random_utr(rng, 200), random_orf(rng, 150), random_utr(rng, 300)
    alt = list(utr3)
    alt[SITE - 1], alt[SITE], alt[SITE + 1] = "A", "G", "C"
    ref3 = "".join(alt)
    alt[SITE] = "T"
    alt3 = "".join(alt)
    rows = []
    for name, n, three in (("major", N_MAJOR, ref3), ("minor", N_MINOR, alt3)):
        for i in range(n):
            # Errors away from the site, so the site's columns are the alleles.
            noisy3 = mutate(rng, three[: SITE - 5], 0.01) + three[SITE - 5 : SITE + 6]
            noisy3 += mutate(rng, three[SITE + 6 :], 0.01)
            rows.append(
                (f"{name}_{i:02d}", mutate(rng, utr5, 0.01) + orf + noisy3, 30.0)
            )
    return write_demux(tmp_path, rows, n_samples=1)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("single_site")
    out = base / "em"
    params = EmParams(
        rounds=3,
        seeding="orf",
        estep_aligner="native",
        threads=1,
        mstep_workers=1,
        max_window_length=None,
        min_aa_length=30,
        # Never stop on convergence: the round after the split is the test.
        stop_frac_changed=0.0,
    )
    run_em(_panel(base), out, params=params, report=False)
    return out


def _counter(out: Path, r: int, name: str) -> int:
    t = read_round_templates(out / "rounds" / f"r{r:02d}")
    assert t is not None and t.num_rows, f"round {r} recorded no templates"
    return int(sum(v or 0 for v in t.column(name).to_pylist()))


def test_the_route_is_off_in_round_one_and_splits_in_round_two(run) -> None:
    assert _counter(run, 1, "n_signatures_single_site") == 0
    assert _counter(run, 2, "n_signatures_single_site") >= 1


def test_the_alleles_end_in_two_clusters(run) -> None:
    mem = pq.read_table(run / "cluster_membership.parquet").to_pylist()
    counts: dict[str, dict[int, int]] = {}
    for row in mem:
        c = counts.setdefault(row["read_id"].split("_")[0], {})
        c[row["cluster_id"]] = c.get(row["cluster_id"], 0) + 1
    best = {name: max(c, key=c.get) for name, c in counts.items()}
    assert best["major"] != best["minor"]
    assert counts["major"][best["major"]] >= 0.9 * N_MAJOR
    assert counts["minor"][best["minor"]] >= 0.9 * N_MINOR


def test_the_split_is_stable_not_remade_every_round(run) -> None:
    """Once the alleles are templates of their own, round 3 has nothing to
    split: a split undone by the E-step would show as another single-site
    signature here."""
    assert _counter(run, 3, "n_signatures_single_site") == 0


def test_the_minor_clusters_history_names_the_single_site_split(run) -> None:
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        split_history,
    )

    mem = pq.read_table(run / "cluster_membership.parquet").to_pylist()
    counts: dict[int, int] = {}
    for row in mem:
        if row["read_id"].startswith("minor"):
            counts[row["cluster_id"]] = counts.get(row["cluster_id"], 0) + 1
    history = split_history(run, max(counts, key=counts.get)).to_pylist()
    split = [h for h in history if h["split_kinds"]]
    assert split and split[0]["round"] == 2 and split[0]["split_kinds"] == "single_site"
    assert min(h["round"] for h in history) == 1
