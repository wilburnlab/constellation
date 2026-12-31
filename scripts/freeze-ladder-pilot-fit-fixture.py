#!/usr/bin/env python
"""Freeze the ladder fit's parity fixture (ladder-evidence plan §3.8, §6.1)
from protostar's pilot, read-only: a subset of the pilot's training and
control pairs of two DDA runs (one per fold), their ion rows with each run's
offset (from the pilot's ``calibrate`` over the whole run), and the
parameters the pilot's own ``fit`` (``pool_confident_replicate.py``) gives
on that subset, trained on each run in turn. Also κ from the pilot's
``fit_kappa`` with ``min_n=50``, so the per-class branch is exercised on a
subset this small. Writes ``tests/data/ladder_pilot_fit/``.

pandas appears here only because the pilot's functions take DataFrames.

    python scripts/freeze-ladder-pilot-fit-fixture.py --protostar ~/projects/protostar
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RUNS = ("03036a_BA3-TUM_HLA2_99_01_01-DDA-1h-R1", "01640c_BD3-Thermo_SRM_Pool_20_01_01-DDA-1h-R2")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path, name: str):
    pilots = str(path.parent)
    if pilots not in sys.path:
        sys.path.insert(0, pilots)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protostar", type=Path, default=Path.home() / "projects/protostar")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "tests/data/ladder_pilot_fit")
    ap.add_argument("--train-pairs", type=int, default=160)
    ap.add_argument("--control-pairs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()

    import pandas as pd

    root = a.protostar
    pilots = root / "pipelines/experiments/pilots"
    score = _load(pilots / "pool_dda_frag_score.py", "pilot_frag_score")
    rep = _load(pilots / "pool_confident_replicate.py", "pilot_replicate")
    data = root / "data/pool_dda"
    gold = pd.read_parquet(root / "notebooks/pool_dda_figs/ladderE/replicate/replicate.parquet")
    pools = sorted(gold.pool.unique())
    run_pool = gold.drop_duplicates("stem").set_index("stem").pool
    W = 20.0
    rng = np.random.default_rng(a.seed)

    Ps, Is, offs, files = [], [], [], {}
    for i, stem in enumerate(RUNS):
        P = pd.read_parquet(data / "frag/pairs" / f"{stem}.parquet")
        I = pd.read_parquet(data / "frag/ions" / f"{stem}.parquet")
        H = pd.read_parquet(data / "ms2scans" / f"{stem}.parquet").set_index("scan")
        for name in ("frag/pairs", "frag/ions", "ms2scans"):
            files[f"{name}/{stem}.parquet"] = _sha(data / name / f"{stem}.parquet")
        P["tic"] = H.tic.reindex(P.scan).to_numpy()
        P["iit_s"] = H.iit_s.reindex(P.scan).to_numpy()
        P["run"] = 0
        I["gid"] = I.pair.to_numpy()
        I["run"] = 0
        off, _ = score.calibrate(P, I, 8.0)
        train = ((P.label == "in_pool") & (P.s >= 4)).to_numpy()
        ctl = (P.label == "control").to_numpy()
        pick = np.concatenate([rng.choice(np.flatnonzero(train), a.train_pairs, replace=False),
                               rng.choice(np.flatnonzero(ctl), a.control_pairs, replace=False)])  # fmt: skip
        pick = np.sort(pick)
        keep = np.isin(I.gid.to_numpy(), pick)
        Pk = P.iloc[pick].copy()
        Pk["stem"] = stem
        Pk["fold"] = pools.index(run_pool[stem]) % 2
        Pk["mode"] = "DDA/28"
        Ik = I[keep].copy()
        Ik["stem"] = stem
        Ps.append(Pk)
        Is.append(Ik)
        offs.append(off[keep])
    P = pd.concat(Ps, ignore_index=True)
    off = np.concatenate(offs)
    I = pd.concat(Is, ignore_index=True)
    # Re-key pairs 0..n-1, as the pilot's ``load`` does (gid = row).
    key = {(s, p): g for g, (s, p) in enumerate(zip(P.stem, P.pair, strict=True))}
    I["gid"] = [key[(s, p)] for s, p in zip(I.stem, I.pair, strict=True)]
    P["log_ions"] = np.log10(np.maximum(P.tic * P.iit_s, 1.0))
    e = (I.err.to_numpy() - off).astype(np.float64)
    e = np.where(np.isfinite(e), e, np.inf)
    cls = score.ion_class(I, P)
    g = I.gid.to_numpy()
    mzi = I.mz.to_numpy()
    inwin = ~((mzi < P.win_lo.to_numpy()[g]) | (mzi > P.win_hi.to_numpy()[g]))
    e = np.where(inwin, e, np.inf)
    train = ((P.label == "in_pool") & (P.s >= 4)).to_numpy()
    ctl = (P.label == "control").to_numpy()
    fold = P.fold.to_numpy()
    expected = {}
    for k in (0, 1):  # parameters that score fold k, trained on fold 1 - k
        fitset = fold != k
        sel = fitset[g]
        prm = rep.fit(P, I[sel], e[sel], cls[sel], W, train & fitset, ctl & fitset, inwin[sel], borrow=None,
                      min_ctl_ions=50000, prior_k=100.0)  # fmt: skip
        c_ion = (ctl & fitset)[g] & inwin
        prm["kappa_min50"] = np.asarray(score.fit_kappa(score.chance_rate(I[c_ion], W), (np.abs(e) <= W)[c_ion],
                                                        cls[c_ion], min_n=50)).tolist()  # fmt: skip
        expected[str(k)] = prm
        print(f"fold {k}: {int((train & fitset).sum())} training pairs, {prm['n_ctl_ions']} control ions, mu={prm['mu']:.6f}")

    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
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
        "mode": pa.array(P["mode"].astype(str).tolist()),
        "fold": pa.array(fold.astype(np.int8)),
    }), a.out / "pairs.parquet", compression="zstd")  # fmt: skip
    pq.write_table(pa.table({
        "run": pa.array(I.stem.astype(str).tolist()),
        "pair": pa.array(I.pair.to_numpy().astype(np.int32)),
        "ion_type": pa.array(I.ion_type.to_numpy().astype(np.int8)),
        "ion_number": pa.array(I.ion_number.to_numpy().astype(np.int8)),
        "frag_z": pa.array(I.frag_z.to_numpy().astype(np.int8)),
        "mz": pa.array(I.mz.to_numpy().astype(np.float32)),
        "err": pa.array(I.err.to_numpy().astype(np.float32)),
        "inten": pa.array(I.inten.to_numpy().astype(np.float32)),
        "pct": pa.array(I.pct.to_numpy().astype(np.float32)),
        "shift_hits": pa.array(I.shift_hits.to_numpy().astype(np.int8)),
        "offset": pa.array(off.astype(np.float32)),
    }), a.out / "ions.parquet", compression="zstd")  # fmt: skip
    (a.out / "expected.json").write_text(json.dumps(expected) + "\n")
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (a.out / "provenance.json").write_text(json.dumps({
        "protostar_commit": commit,
        "pilot_code": {f: _sha(pilots / f) for f in ("pool_dda_frag_score.py", "pool_confident_replicate.py")},
        "data": files, "runs": list(RUNS), "pools": pools,
        "selection": {"train_pairs": a.train_pairs, "control_pairs": a.control_pairs, "seed": a.seed,
                      "train": "label == in_pool and s >= 4", "control": "label == control"},
        "fit": {"window_ppm": W, "min_ctl_ions": 50000, "prior_k": 100.0, "n_iter": 60, "borrow": None},
    }, indent=1) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
