#!/usr/bin/env python
"""Freeze the ladder-evidence parity fixture (ladder-evidence plan §6.1;
Codex's design review of §3.6, H1–H5) from protostar's pilot, read-only.

The pilot's E is a function of its own frozen rows: the pairs and ion rows
``pool_dda_frag_ions.py`` wrote (``data/pool_dda/frag/``), each run's offset
grid (``calibrate``, over the whole run), its scan supply
(``ms2scans/``), the fold of its pool and the parameters
``pool_confident_replicate.py`` fitted (``notebooks/pool_dda_figs/
ladderE/replicate/params.json``). This script takes a few hundred pairs of
two runs, one per fold, with those inputs, and the E the pilot's own code
(its ``calibrate``, ``ion_class``, ``strength_bin`` and ``llr``, imported
from the pilot's file) gives them, and checks those E against the pilot's
exported winners (``replicate.parquet``) where they appear. It writes
``tests/data/ladder_pilot/``:

- ``pairs.parquet``: one row per pair, the pilot's columns and ``expected_e``;
- ``ions.parquet``: the pilot's ion rows of those pairs and each one's
  float32 offset;
- ``grids.json``: each run's offset grid (seconds, ppm);
- ``parameters.parquet``: the DDA/28 parameters of both folds as a
  ``LADDER_PARAMETER_TABLE`` (fold = the fold they score);
- ``provenance.json``: the protostar commit, the files' SHA-256 and the
  selection.

pandas appears here only because the pilot's functions take DataFrames.

    python scripts/freeze-ladder-pilot-fixture.py --protostar ~/projects/protostar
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

RUNS = ("03036a_BA3-TUM_HLA2_99_01_01-DDA-1h-R1",)  # its fold is 1; a fold-0 run is chosen below
FORCED = {("03036a_BA3-TUM_HLA2_99_01_01-DDA-1h-R1", 3780)}  # two matched channels at percentile 0.9


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pilot(path: Path):
    spec = importlib.util.spec_from_file_location("pilot_frag_score", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protostar", type=Path, default=Path.home() / "projects/protostar")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "tests/data/ladder_pilot")
    ap.add_argument("--pairs-per-run", type=int, default=110)
    ap.add_argument("--seed", type=int, default=20261225)
    a = ap.parse_args()

    import pandas as pd

    root = a.protostar
    pilot_file = root / "pipelines/experiments/pilots/pool_dda_frag_score.py"
    model = root / "notebooks/pool_dda_figs/ladderE/replicate"
    data = root / "data/pool_dda"
    p = _pilot(pilot_file)
    params = json.loads((model / "params.json").read_text())
    gold = pd.read_parquet(model / "replicate.parquet")
    pools = sorted(gold.pool.unique())
    W = float(params["win"])

    # One run of each fold: the forced run (fold 1) and the first run of fold 0.
    run_pool = gold.drop_duplicates("stem").set_index("stem").pool
    fold_of = {s: pools.index(run_pool[s]) % 2 for s in run_pool.index}
    runs = list(RUNS) + [next(s for s in sorted(fold_of) if fold_of[s] == 0)]
    rng = np.random.default_rng(a.seed)

    pair_parts, ion_parts, grids, files = [], [], {}, {}
    for stem in runs:
        fold = fold_of[stem]
        P = pd.read_parquet(data / "frag/pairs" / f"{stem}.parquet")
        I = pd.read_parquet(data / "frag/ions" / f"{stem}.parquet")
        H = pd.read_parquet(data / "ms2scans" / f"{stem}.parquet").set_index("scan")
        for name in ("frag/pairs", "frag/ions", "ms2scans"):
            files[f"{name}/{stem}.parquet"] = _sha(data / name / f"{stem}.parquet")
        P["tic"] = H.tic.reindex(P.scan).to_numpy()
        P["iit_s"] = H.iit_s.reindex(P.scan).to_numpy()
        P["log_ions"] = np.log10(np.maximum(P.tic * P.iit_s, 1.0))
        P["run"] = 0
        P["mode"] = "DDA/28"
        P["fold"] = fold
        I["gid"] = I.pair.to_numpy()
        I["run"] = 0
        # The pilot's arithmetic over the whole run (its offset grid needs it).
        off, g = p.calibrate(P, I, 8.0)
        grids[stem] = {"rt": g[0][0], "offset": g[0][1], "n": g[0][2]}
        e = (I.err.to_numpy() - off).astype(np.float64)
        e = np.where(np.isfinite(e), e, np.inf)
        cls = p.ion_class(I, P)
        ix = I.gid.to_numpy()
        gb = p.strength_bin(P)[ix]
        mz = I.mz.to_numpy()
        inwin = ~((mz < P.win_lo.to_numpy()[ix]) | (mz > P.win_hi.to_numpy()[ix]))
        e = np.where(inwin, e, np.inf)
        prm = params[f"DDA/28|fit_on_fold{1 - fold}"]
        L = p.llr(I, e, cls, gb, W, prm)
        L[~inwin] = 0.0
        E = np.bincount(ix, L, len(P)) / np.log(10)
        # The pilot's exported winners agree with this arithmetic.
        ref = P.assign(E=E).merge(gold[gold.stem == stem], on=["scan", "peptide_id", "qz"])
        worst = float(np.max(np.abs(ref.E - ref.S))) if len(ref) else 0.0
        if worst > 1e-6:
            raise SystemExit(f"{stem}: the pilot's arithmetic here differs from its winners by {worst}")
        gold_s = P[["scan", "peptide_id", "qz"]].merge(gold[gold.stem == stem][["scan", "peptide_id", "qz", "S"]],
                                                       on=["scan", "peptide_id", "qz"], how="left").S.to_numpy()  # fmt: skip
        # The selection: forced pairs, the 30 best, and the rest at random.
        forced = [pr for (s, pr) in FORCED if s == stem]
        best = list(np.argsort(-E, kind="stable")[:30])
        rest = rng.choice(len(P), size=a.pairs_per_run, replace=False).tolist()
        chosen = sorted(set(forced) | set(int(x) for x in best) | set(int(x) for x in rest))
        chosen = np.array(chosen, np.int64)
        keep = np.isin(ix, chosen)
        pair_parts.append(pa.table({
            "run": pa.array([stem] * chosen.size),
            "pair": pa.array(P.pair.to_numpy()[chosen].astype(np.int32)),
            "scan": pa.array(P.scan.to_numpy()[chosen].astype(np.int64)),
            "rt": pa.array(P.rt.to_numpy()[chosen].astype(np.float64)),
            "modified_sequence": pa.array(P.modified_sequence.to_numpy()[chosen].astype(str)),
            "L": pa.array(P.L.to_numpy()[chosen].astype(np.int16)),
            "qz": pa.array(P.qz.to_numpy()[chosen].astype(np.int8)),
            "label": pa.array(P.label.to_numpy()[chosen].astype(str)),
            "tic": pa.array(P.tic.to_numpy()[chosen].astype(np.float64)),
            "iit_s": pa.array(P.iit_s.to_numpy()[chosen].astype(np.float64)),
            "win_lo": pa.array(P.win_lo.to_numpy()[chosen].astype(np.float32)),
            "win_hi": pa.array(P.win_hi.to_numpy()[chosen].astype(np.float32)),
            "mode": pa.array(["DDA/28"] * chosen.size),
            "fold": pa.array(np.full(chosen.size, fold, np.int8)),
            "expected_e": pa.array(E[chosen]),
            "gold_s": pa.array(gold_s[chosen], mask=np.isnan(gold_s[chosen])),
        }))  # fmt: skip
        ion_parts.append(pa.table({
            "run": pa.array([stem] * int(keep.sum())),
            "pair": pa.array(I.pair.to_numpy()[keep].astype(np.int32)),
            "ion_type": pa.array(I.ion_type.to_numpy()[keep].astype(np.int8)),
            "ion_number": pa.array(I.ion_number.to_numpy()[keep].astype(np.int8)),
            "frag_z": pa.array(I.frag_z.to_numpy()[keep].astype(np.int8)),
            "mz": pa.array(I.mz.to_numpy()[keep].astype(np.float32)),
            "err": pa.array(I.err.to_numpy()[keep].astype(np.float32)),
            "inten": pa.array(I.inten.to_numpy()[keep].astype(np.float32)),
            "pct": pa.array(I.pct.to_numpy()[keep].astype(np.float32)),
            "shift_hits": pa.array(I.shift_hits.to_numpy()[keep].astype(np.int8)),
            "offset": pa.array(off[keep].astype(np.float32)),
        }))  # fmt: skip
        print(stem, f"fold {fold}, {chosen.size} pairs, {int(keep.sum())} ions, winners within {worst:.2e}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from constellation.massspec.search.ladder.model import LadderParameters
    from constellation.massspec.search.ladder.parameters import ParameterSet

    def to_params(d):
        return LadderParameters(a=d["a_c"], beta=d["beta_g"], kappa=d["kappa"], f_real=d["fR"], f_null=d["fN"],
                                mu=float(d["mu"]), sigma=d["sig"], window_ppm=W, g="scan", objective="parity",
                                note=d.get("chance_from", ""),
                                extra={k: d[k] for k in ("n_train_pairs", "n_ctl_ions") if k in d})  # fmt: skip

    ps = ParameterSet({("DDA/28", k): to_params(params[f"DDA/28|fit_on_fold{1 - k}"]) for k in (0, 1)},
                      meta={"source": "protostar pool_confident_replicate.py params.json (ladderE)"})  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(pair_parts), a.out / "pairs.parquet", compression="zstd")
    pq.write_table(pa.concat_tables(ion_parts), a.out / "ions.parquet", compression="zstd")
    ps.save(a.out / "parameters.parquet")
    (a.out / "grids.json").write_text(json.dumps(grids, indent=1) + "\n")
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (a.out / "provenance.json").write_text(json.dumps({
        "protostar_commit": commit,
        "pilot_code": {str(pilot_file.relative_to(root)): _sha(pilot_file),
                       "pipelines/experiments/pilots/pool_confident_replicate.py":
                           _sha(root / "pipelines/experiments/pilots/pool_confident_replicate.py")},
        "parameters": {"params.json": _sha(model / "params.json"), "replicate.parquet": _sha(model / "replicate.parquet")},
        "data": files,
        "runs": runs,
        "pools": pools,
        "selection": {"pairs_per_run": a.pairs_per_run, "seed": a.seed, "best": 30,
                      "forced": sorted([list(x) for x in FORCED])},
        "window_ppm": W,
    }, indent=1) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
