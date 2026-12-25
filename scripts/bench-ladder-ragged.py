"""Bench of ladder-evidence §1.5 (docs/plans/sweep.md, "Ragged matches,
shadow channels and window channels"): one sweep of a bundle under one
configuration (rules, shadows, MS2 percentile), or its window totals, in
this process. Prints one JSON line: wall time, peak RSS of this process and
of its workers, matches, and shadow rows, their chance counts and exposure.

    python scripts/bench-ladder-ragged.py --bundle RF30 --targets targets.parquet \\
        --config nearest+shadows [--layout precursor_major] [--workers 4] [--limit N]
    python scripts/bench-ladder-ragged.py --bundle RF30 --config windows

``--targets`` is an ``XIC_TARGET_TABLE`` (the §1.4 and §1.5 benches used
3,000 predicted precursors of RF30); MS2 at 0.35 Da, as for ion-trap data.
Run each configuration in its own process, so peak RSS is its own.

``windows`` times the totals as asked: a kept stage of the same key is
read, not summed, and the line says which (``cached``); ``--recompute``
sums them whatever is kept (Codex's fourth review of §1.5: a timing of a
read was taken for one of a sum). The shadow fields sum the rows a sweep
carries, which are its cells with a hit: ``shadow_exposed_hit_rows`` is the
exposure of those rows only, a statistic of the sparse output and no
chance-rate denominator, which needs every eligible cell's exposure."""

from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.reduce import QuerySummaryReducer
from constellation.massspec.sweep.shadows import ShadowSettings
from constellation.massspec.sweep.windows import window_totals


class ShadowSums:
    """Reads the shadows a batch carries, as a scorer would, without
    building cells: the sweep's cost, not a reducer's."""

    name, gated = "shadow_sums", False
    schema = pa.schema([("query", pa.int64()), ("h", pa.int64()), ("exposed", pa.int64()),
                        ("exposed_hits", pa.int64()), ("rows", pa.int64())])  # fmt: skip

    def reduce(self, batch):
        sh = batch.shadows
        at = np.searchsorted(batch.queries, sh.query)
        n = batch.queries.size

        def per_query(values):
            return np.bincount(at, weights=values, minlength=n).astype(np.int64)

        return pa.table({"query": batch.plan.global_query(batch.queries), "h": per_query(sh.count),
                         "exposed": per_query(sh.exposed), "exposed_hits": per_query(sh.exposed_hits),
                         "rows": np.bincount(at, minlength=n).astype(np.int64)}, schema=self.schema)  # fmt: skip


CONFIGS = {
    # The §1.4 bench's own configuration, as the baseline.
    "nearest": dict(),
    "all": dict(rules={2: "all"}),
    "nearest+shadows": dict(shadows={2: ShadowSettings()}),
    "all+shadows": dict(rules={2: "all"}, shadows={2: ShadowSettings()}),
    "all+shadows+percentile": dict(rules={2: "all"}, shadows={2: ShadowSettings()},
                                   point_features={2: ("percentile",)}),  # fmt: skip
    "nearest+shadows-eligible": dict(shadows={2: ShadowSettings(cells="eligible")}),
}


def _rss() -> dict:
    return dict(rss_self_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
                rss_workers_gb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2))  # fmt: skip


def _sum(t: pa.Table, name: str) -> int:
    return int(pc.sum(t.column(name)).as_py() or 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bundle", required=True)
    p.add_argument("--config", required=True, choices=[*CONFIGS, "windows"])
    p.add_argument("--targets", help="an XIC_TARGET_TABLE parquet (not needed for windows)")
    p.add_argument("--layout", default="precursor_major", choices=["scan_major", "precursor_major"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, help="the first N targets only (a smoke run)")
    p.add_argument("--spill-dir", help="where a sweep spills (default: the system's temporary directory)")
    p.add_argument("--recompute", action="store_true", help="windows: sum the totals even where they are kept")
    a = p.parse_args()
    if a.config == "windows":
        t0 = time.perf_counter()
        totals = window_totals(a.bundle, store=False, recompute=a.recompute)
        wall = time.perf_counter() - t0
        t = totals.table
        print(json.dumps(dict(config="windows", cached=totals.path is not None, wall_s=round(wall, 1), **_rss(),
                              rows=t.num_rows,
                              null_prev=t.column("prev_total").null_count,
                              null_next=t.column("next_total").null_count,
                              partial=int(pc.sum(pc.less(t.column("prev_coverage"), 1.0)).as_py() or 0))),
              flush=True)  # fmt: skip
        return
    if not a.targets:
        p.error("--targets is needed for a sweep")
    targets = pq.read_table(a.targets)
    if a.limit:
        targets = targets.slice(0, a.limit)
    plan = compile_queries(targets, levels=[2])
    extra = CONFIGS[a.config]
    settings = SweepSettings(tolerances={2: (0.35, "Da")}, **extra)
    reducers = [QuerySummaryReducer()] + ([ShadowSums()] if "shadows" in extra else [])
    t0 = time.perf_counter()
    r = sweep(a.bundle, plan, settings, reducers=reducers, layout=a.layout, workers=a.workers,
              spill_dir=a.spill_dir)  # fmt: skip
    summary = r.table("query_summary")
    wall = time.perf_counter() - t0
    out = dict(layout=a.layout, config=a.config, workers=a.workers, wall_s=round(wall, 1), **_rss(),
               targets=targets.num_rows, matches=_sum(summary, "n_matched_ms2"))  # fmt: skip
    if "shadows" in extra:
        sh = r.table("shadow_sums")
        out.update(shadow_rows=_sum(sh, "rows"), shadow_h=_sum(sh, "h"),
                   shadow_exposed_hit_rows=_sum(sh, "exposed"), shadow_exposed_hits=_sum(sh, "exposed_hits"))  # fmt: skip
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
