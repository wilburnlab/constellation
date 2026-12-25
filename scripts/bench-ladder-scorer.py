"""Benchmark the ladder scorer's two reducers (``massspec.search.ladder``;
ladder-evidence plan §3.6, Codex's review of PR A, L4): wall time, peak RSS
and output bytes of :class:`LadderScorer` (E per eligible pair, with or
without its ion rows) and :class:`LadderIonReducer` (every candidate, what a
fit reads) on one converted bundle.

    bench-ladder-scorer.py --bundle BUNDLE --out OUT [--targets T.parquet | --random N]
                           [--rt-window MIN] [--layout precursor_major] [--workers 1]
                           [--supply scan|purity] [--reducer scorer|scorer-ions|fit]

``--targets`` reads XIC targets (``XIC_TARGET_TABLE``); ``--random N`` makes
N random tryptic sequences (charge 2 or 3, decoys every other one) with RT
centres spread over the run, which measures cost, not identification.
``--supply purity`` scores and fits with production's purity g (MS1 read at
the brackets, window totals), the plan both make (``ladder_plan``). Each
reducer runs in a process of its own and writes its output under OUT;
``run.json`` there holds the numbers.

Memory (Codex's re-review of PR A, #17): ``peak_tree_rss_gb`` is the most
the process and all its workers held at once, sampled every 50 ms over the
process tree (``psutil``; a peak shorter than that can be missed);
``peak_rss_self_gb`` and ``peak_rss_worker_max_gb`` are the kernel's
high-water marks of the process and of its largest worker, which are not
summed (two workers' peaks need not overlap). Time: ``sweep_s`` is the
sweep, ``write_s`` writing its outputs, ``wall_s`` both.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REDUCERS = ("scorer", "scorer-ions", "fit")


def random_targets(bundle: Path, n: int, seed: int = 0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from constellation.massspec.quant.schemas import XIC_TARGET_TABLE

    rng = np.random.default_rng(seed)
    rt = pq.read_table(bundle / "scan_metadata.parquet", columns=["rt"]).column("rt").to_numpy()
    lo, hi = float(np.nanmin(rt)), float(np.nanmax(rt))
    alphabet = list("ACDEFGHILMNPQSTVWY")
    rows = []
    for i in range(n):
        body = "".join(rng.choice(alphabet, int(rng.integers(6, 20))))
        rows.append({"target_id": i, "modified_sequence": body + str(rng.choice(["K", "R"])),
                     "precursor_charge": int(rng.integers(2, 4)), "is_decoy": bool(i % 2),
                     "rt_center": float(rng.uniform(lo, hi))})  # fmt: skip
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def params(supply: str = "scan"):
    from constellation.massspec.search.ladder import ALL_FOLDS, LadderParameters, ParameterSet

    rng = np.random.default_rng(1)
    f = rng.uniform(0.2, 2.0, 10)
    n_g = 12 if supply == "purity" else 6
    p = LadderParameters(a=rng.normal(0, 1.5, 360), beta=rng.normal(0, 0.5, n_g), kappa=rng.uniform(0.3, 3.0, 360),
                         f_real=f / f.mean(), f_null=np.ones(10), mu=0.0, sigma=rng.uniform(1, 5, 11),
                         g=supply, objective="production")  # fmt: skip
    return ParameterSet({("*", ALL_FOLDS): p}, fallbacks={"*": "*"})


class TreeRss:
    """The most RSS the process and its descendants held at once, sampled
    every ``interval`` seconds in a thread of its own."""

    def __init__(self, interval: float = 0.05) -> None:
        import psutil

        self.proc = psutil.Process()
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> int:
        import psutil

        total = 0
        for p in [self.proc, *self.proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._sample())
            self._stop.wait(self.interval)

    def __enter__(self) -> TreeRss:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._sample())


def one(args) -> dict:
    import pyarrow.parquet as pq

    from constellation.massspec.search.ladder import (
        LadderContext,
        LadderIonReducer,
        ladder_sweep_settings,
        score_ladder,
    )
    from constellation.massspec.search.ladder.scorer import ladder_plan
    from constellation.massspec.sweep.engine import sweep

    bundle, out = Path(args.bundle), Path(args.out) / f"{args.reducer}-{args.supply}"
    out.mkdir(parents=True, exist_ok=True)
    targets = pq.read_table(args.targets) if args.targets else random_targets(bundle, args.random)
    rt_window = args.rt_window * 60.0 if args.rt_window else None
    with TreeRss() as tree:
        t0 = time.perf_counter()
        if args.reducer.startswith("scorer"):
            r = score_ladder(bundle, targets, params(args.supply), mu_run=0.0, per_ion=args.reducer == "scorer-ions",
                             layout=args.layout, workers=args.workers, work_dir=out / "work",
                             rt_window=rt_window)  # fmt: skip
            names = list(r.metadata)
        else:
            lp = ladder_plan(bundle, targets, supply=args.supply, rt_window=rt_window)
            red = LadderIonReducer(LadderContext(window=20.0, supply=args.supply), lp.totals)
            st = ladder_sweep_settings(shadow_cells="eligible", purity=args.supply == "purity")
            r = sweep(bundle, lp.plan, st, reducers=[red], layout=args.layout, workers=args.workers,
                      work_dir=out / "work")  # fmt: skip
            names = [red.name]
        t1 = time.perf_counter()
        written, rows = 0, {}
        for name in names:
            path = r.write(name, out / f"{name}.parquet")
            written += sum(f.stat().st_size for f in ([path] if Path(path).is_file() else Path(path).rglob("*.parquet")))
            rows[name] = pq.ParquetFile(path).metadata.num_rows if Path(path).is_file() else None
        t2 = time.perf_counter()
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"reducer": args.reducer, "supply": args.supply, "targets": targets.num_rows,
            "sweep_s": round(t1 - t0, 2), "write_s": round(t2 - t1, 2), "wall_s": round(t2 - t0, 2),
            "peak_tree_rss_gb": round(tree.peak / 2**30, 3), "peak_rss_self_gb": round(self_kb / 2**20, 3),
            "peak_rss_worker_max_gb": round(child_kb / 2**20, 3), "output_bytes": written, "rows": rows,
            "layout": args.layout, "workers": args.workers, "rt_window_min": args.rt_window}  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets")
    ap.add_argument("--random", type=int, default=2000)
    ap.add_argument("--rt-window", type=float, default=2.0, help="± minutes around rt_center; 0 for none")
    ap.add_argument("--layout", default="precursor_major")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--supply", choices=("scan", "purity"), default="scan")
    ap.add_argument("--reducer", choices=REDUCERS)
    args = ap.parse_args(argv)
    if args.reducer:
        print(json.dumps(one(args)))
        return
    results = []
    for reducer in REDUCERS:
        cmd = [sys.executable, __file__, *(argv if argv is not None else sys.argv[1:]), "--reducer", reducer]
        got = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        results.append(json.loads(got))
        print(got, flush=True)
    (Path(args.out) / "run.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
