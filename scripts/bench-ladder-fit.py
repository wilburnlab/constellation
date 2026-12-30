#!/usr/bin/env python
"""Bench the ladder fit's parity port (ladder-evidence plan §3.8) against
protostar's published parameters: every local pool-DDA pair and ion, the
pilot's own offsets (``calibrate``) and folds (the gold's pool order),
``search.ladder.fit_pilot`` over them, and each fitted mode and fold
compared with ``params.json``'s, parameter by parameter. Also the time and
peak memory of the port's fit. Read-only on protostar.

params.json was fitted on the DDA set together with the sibling set; the
sibling runs' modes are not DDA/28, offsets are per run and folds come
from the gold's pool list, so DDA/28's parameters depend on the DDA set
alone, provided the local DDA set is the one params.json saw. On
2026-12-25 it was not: params.json's DDA/28 fits counted 38,146 / 47,474
training pairs, the local set gives 36,561 / 45,145 under the ladder rule
(and fewer under MaxQuant's), so ``--train auto`` refuses and a forced
rule measures a fit on other data (σ within 1–5 %, f_R and f_N within
2–5 %; the port's own parity is the unit test's 1e-9 oracle). Time and
memory are measured either way: 63 s for the fit, 4.9 GB peak with the
pilot's pandas load, over 356k pairs and 12.0M ions.

pandas appears here only because the pilot's functions take DataFrames.

    python scripts/bench-ladder-fit.py --protostar ~/projects/protostar --train mq
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa


def _load(path: Path, name: str):
    pilots = str(path.parent)
    if pilots not in sys.path:
        sys.path.insert(0, pilots)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MAP = {"kappa": "kappa", "f_null": "fN", "f_real": "fR", "mu": "mu", "sigma": "sig", "a": "a_c", "beta": "beta_g"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protostar", type=Path, default=Path.home() / "projects/protostar")
    ap.add_argument("--train", choices=["mq", "ladder", "auto"], default="auto",
                    help="training pairs as params.json's run chose them (auto: whichever matches its counts)")  # fmt: skip
    ap.add_argument("--train-s", type=float, default=4.0)
    ap.add_argument("--out", type=Path, default=None, help="write the comparison as JSON here")
    a = ap.parse_args()

    import pandas as pd

    from constellation.massspec.search.ladder.fit_pilot import fit_pilot

    root = a.protostar
    pilots = root / "pipelines/experiments/pilots"
    score = _load(pilots / "pool_dda_frag_score.py", "pilot_frag_score")
    rep = _load(pilots / "pool_confident_replicate.py", "pilot_replicate")
    figs = root / "notebooks/pool_dda_figs/ladderE/replicate"
    published = json.loads((figs / "params.json").read_text())
    gold = pd.read_parquet(figs / "replicate.parquet", columns=["pool"])
    pools = sorted(gold.pool.unique())

    t0 = time.perf_counter()
    P, I = rep.load([root / "data/pool_dda"])
    P["fold"] = P.pool.map({p: i for i, p in enumerate(pools)}).astype(np.int64) % 2
    off, _ = score.calibrate(P, I, 8.0)
    t_load = time.perf_counter() - t0
    ladder = ((P.label == "in_pool") & (P.s >= a.train_s)).to_numpy()
    mq = ((P.label == "in_pool") & P.mq_scan).to_numpy()
    ctl = (P.label == "control").to_numpy()
    fold, mode = P.fold.to_numpy(), P["mode"].astype(str).to_numpy()
    want = {k: v["n_train_pairs"] for k, v in published.items() if k != "win" and "n_train_pairs" in v}
    counts = {}
    for name, tr in (("mq", mq), ("ladder", ladder)):
        counts[name] = {f"{m}|fit_on_fold{1 - k}": int((tr & (mode == m) & (fold != k)).sum())
                        for m in np.unique(mode) for k in (0, 1)}  # fmt: skip
    choice = a.train
    if choice == "auto":
        choice = next((n for n, c in counts.items() if all(c.get(k) == v for k, v in want.items() if k in c)), None)
        if choice is None:
            print("training pair counts match neither rule:", {"published": want, **counts})
            return 1
    train = mq if choice == "mq" else ladder
    print(f"loaded {len(P)} pairs, {len(I)} ions in {t_load:.1f} s; training rule {choice}")

    pairs = pa.table({
        "run": pa.array(P.stem.astype(str).tolist()),
        "pair": pa.array(P.pair.to_numpy().astype(np.int32)),
        "rt": pa.array(P.rt.to_numpy().astype(np.float64)),
        "modified_sequence": pa.array(P.modified_sequence.astype(str).tolist()),
        "L": pa.array(P.L.to_numpy().astype(np.int16)),
        "qz": pa.array(P.qz.to_numpy().astype(np.int8)),
        "label": pa.array(P.label.astype(str).tolist()),
        "s": pa.array(P.s.to_numpy().astype(np.float64)),
        "tic": pa.array(P.tic.to_numpy().astype(np.float64)),
        "iit_s": pa.array(P.iit_s.to_numpy().astype(np.float64)),
        "win_lo": pa.array(P.win_lo.to_numpy().astype(np.float32)),
        "win_hi": pa.array(P.win_hi.to_numpy().astype(np.float32)),
        "mode": pa.array(mode.tolist()),
        "fold": pa.array(fold.astype(np.int8)),
    })  # fmt: skip
    g = I.gid.to_numpy()
    ions = pa.table({
        "run": pa.array(P.stem.astype(str).to_numpy()[g].tolist()),
        "pair": pa.array(P.pair.to_numpy()[g].astype(np.int32)),
        "ion_type": pa.array(I.ion_type.to_numpy().astype(np.int8)),
        "ion_number": pa.array(I.ion_number.to_numpy().astype(np.int8)),
        "frag_z": pa.array(I.frag_z.to_numpy().astype(np.int8)),
        "mz": pa.array(I.mz.to_numpy().astype(np.float32)),
        "err": pa.array(I.err.to_numpy().astype(np.float32)),
        "inten": pa.array(I.inten.to_numpy().astype(np.float32)),
        "pct": pa.array(I.pct.to_numpy().astype(np.float32)),
        "shift_hits": pa.array(I.shift_hits.to_numpy().astype(np.int8)),
        "offset": pa.array(np.asarray(off, np.float32)),
    })  # fmt: skip
    del I
    t1 = time.perf_counter()
    fit = fit_pilot(pairs, ions, train=train, control=ctl)
    t_fit = time.perf_counter() - t1
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

    report = {"pairs": len(P), "ions": int(ions.num_rows), "train_rule": choice, "load_s": t_load, "fit_s": t_fit,
              "peak_rss_gb": peak_gb, "skipped": [list(x) for x in fit.skipped], "modes": {}}  # fmt: skip
    for (m, f), p in sorted(fit.parameters.params.items()):
        key = f"{m}|fit_on_fold{1 - f}"
        ref = published.get(key)
        row = {"published": ref is not None}
        if ref is not None:
            for ours, theirs in _MAP.items():
                x, y = np.atleast_1d(np.asarray(getattr(p, ours), np.float64)), np.atleast_1d(np.asarray(ref[theirs], np.float64))
                row[ours] = {"max_abs": float(np.max(np.abs(x - y))),
                             "max_rel": float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-12)))}
        report["modes"][key] = row
        print(key, {k: (f"abs {v['max_abs']:.2e} rel {v['max_rel']:.2e}" if isinstance(v, dict) else v)
                    for k, v in row.items()})  # fmt: skip
    print(f"fit {t_fit:.1f} s, peak RSS {peak_gb:.2f} GB")
    if a.out:
        a.out.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
