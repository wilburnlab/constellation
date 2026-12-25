"""Benchmark competition per spectrum (``massspec.search.ladder.compete``;
ladder-evidence plan §3.10, Codex's review of PR C): wall time, peak RSS,
rows and bytes of scoring alone, of pass 1 with its streaming merge, and of
both passes, on one bundle.

    bench-ladder-compete.py --out OUT (--bundle BUNDLE | --synthetic N_SCANS)
                            [--random N] [--family-size 4] [--k 20]
                            [--rt-window MIN] [--layout precursor_major] [--workers 1]
                            [--mode score|compete|compete-localize]

``--random N`` makes N random tryptic sequences (charge 2 or 3) with RT
centres spread over the run, in identity families of ``--family-size``
members (each its own localization family; every other family decoys),
which measures cost, not identification. ``--synthetic N_SCANS`` writes a
bundle of N_SCANS MS1/MS2 pairs under OUT with wide isolation windows (so
every target is eligible at every MS2 scan: the worst case for a merge) and
one planted ladder per MS2 scan; it uses the test suite's bundle writer, so
run it from a checkout. Each mode runs in a process of its own (its RSS is
its own), on disk under OUT; ``run.json`` there holds the numbers.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MODES = ("score", "compete", "compete-localize")
ALPHABET = list("ACDEFGHILMNPQSTVWY")


def random_targets(bundle: Path, n: int, family_size: int, seed: int = 0):
    from constellation.massspec.library.families import stamp_families

    import pyarrow as pa
    import pyarrow.parquet as pq

    from constellation.massspec.quant.schemas import XIC_TARGET_TABLE

    rng = np.random.default_rng(seed)
    rt = pq.read_table(bundle / "scan_metadata.parquet", columns=["rt"]).column("rt").to_numpy()
    lo, hi = float(np.nanmin(rt)), float(np.nanmax(rt))
    rows, fam = [], []
    for i in range(n):
        f = i // family_size
        body = "".join(rng.choice(ALPHABET, int(rng.integers(6, 20))))
        rows.append({"target_id": i, "peptide_id": 10_000 + i, "precursor_id": 20_000 + i,
                     "modified_sequence": body + str(rng.choice(["K", "R"])),
                     "precursor_charge": int(rng.integers(2, 4)), "is_decoy": bool(f % 2),
                     "rt_center": float(rng.uniform(lo, hi))})  # fmt: skip
        fam.append({"peptide_id": 10_000 + i, "identity_family": f, "localization_family": i})
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), stamp_families(pa.Table.from_pylist(fam), "bench-random")


def synthetic_bundle(out: Path, n_scans: int, seed: int = 0) -> Path:
    """N_SCANS MS1/MS2 pairs, 0.5 s apart, each MS2 with 150 noise points
    and a planted tryptic ladder, isolation 350–1250."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from _massspec_fixtures import with_scan_stats, write_bundle, write_bundle_manifest

    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.peptide.ions import fragment_ladder

    rng = np.random.default_rng(seed)
    scans = []
    for j in range(n_scans):
        rt = 600.0 + j
        seq = "".join(rng.choice(ALPHABET, 10)) + "K"
        lad, _ = fragment_ladder(parse_proforma(seq), max_fragment_charge=1, return_tensor=False)
        mz = np.concatenate([lad.column("mz_theoretical").to_numpy()[:12], rng.uniform(150.0, 1500.0, 150)])
        inten = np.concatenate([np.full(min(12, lad.num_rows), 1e5), 10 ** rng.uniform(2.5, 4.5, 150)])
        o = np.argsort(mz)
        ms1_mz = np.sort(rng.uniform(360.0, 1240.0, 60))
        scans.append({"scan": 2 * j + 1, "level": 1, "rt": rt, "iit": 10.0, "mz": ms1_mz,
                      "intensity": rng.uniform(1e3, 1e5, 60), "analyzer": "FTMS",
                      "filter_string": "FTMS + p NSI Full ms [350.0000-1250.0000]"})  # fmt: skip
        scans.append({"scan": 2 * j + 2, "level": 2, "rt": rt + 0.5, "iit": 50.0, "mz": mz[o], "intensity": inten[o],
                      "isolation_lower": 350.0, "isolation_upper": 1250.0, "precursor_mz": 800.0,
                      "precursor_charge": 2, "precursor_scan": float(2 * j + 1), "ms2_isolation_offset": 0.0,
                      "activation_type": "hcd", "analyzer": "FTMS", "collision_energy": 28.0,
                      "scan_window_lower": 150.0, "scan_window_upper": 1500.0,
                      "filter_string": "FTMS + p NSI d Full ms2 800.0000@hcd28.00 [150.0000-1500.0000]"})  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(out, "synthetic", with_scan_stats(scans),
                                                acquisition={"analyzers": ["FTMS"]}))  # fmt: skip
    from constellation.massspec.precursor_major import build_precursor_major

    build_precursor_major(bundle)
    return bundle


def params():
    from constellation.massspec.search.ladder import ALL_FOLDS, LadderParameters, ParameterSet

    rng = np.random.default_rng(1)
    f = rng.uniform(0.2, 2.0, 10)
    p = LadderParameters(a=rng.normal(0, 1.5, 360), beta=rng.normal(0, 0.5, 6), kappa=rng.uniform(0.3, 3.0, 360),
                         f_real=f / f.mean(), f_null=np.ones(10), mu=0.0, sigma=rng.uniform(1, 5, 11),
                         objective="production")  # fmt: skip
    return ParameterSet({("*", ALL_FOLDS): p}, fallbacks={"*": "*"})


def _parts(result) -> dict:
    """Rows and bytes of every output a sweep left in its parts on disk."""
    import pyarrow.parquet as pq

    if result is None:
        return {}
    out = {}
    for name, files in result.parts.items():
        out[name] = {"rows": sum(pq.ParquetFile(f).metadata.num_rows for f in files),
                     "bytes": sum(Path(f).stat().st_size for f in files), "parts": len(files)}  # fmt: skip
    return out


def one(args) -> dict:
    from constellation.massspec.search.ladder import score_ladder
    from constellation.massspec.search.ladder.compete import compete_ladder

    out = Path(args.out) / args.mode
    out.mkdir(parents=True, exist_ok=True)
    bundle = Path(args.bundle)
    targets, families = random_targets(bundle, args.random, args.family_size)
    rt_window = args.rt_window * 60.0 if args.rt_window else None
    t0 = time.perf_counter()
    common = dict(mu_run=0.0, layout=args.layout, workers=args.workers, work_dir=out / "work", rt_window=rt_window)
    if args.mode == "score":
        r = score_ladder(bundle, targets, params(), **common)
        wall = time.perf_counter() - t0
        record = {"sweep": _parts(r)}
    else:
        comp = compete_ladder(bundle, targets, families, params(), k=args.k,
                              localization=args.mode == "compete-localize", **common)  # fmt: skip
        wall = time.perf_counter() - t0
        written = comp.write(out / "result")
        record = {"pass1": _parts(comp.first), "pass2": _parts(comp.second),
                  "candidates": {"rows": comp.candidates.num_rows,
                                 "bytes": (written / "candidates.parquet").stat().st_size},
                  "leader_ions": {"rows": comp.leader_ions.num_rows,
                                  "bytes": (written / "leader_ions.parquet").stat().st_size}}  # fmt: skip
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"mode": args.mode, "targets": targets.num_rows, "family_size": args.family_size, "k": args.k,
            "wall_s": round(wall, 2), "peak_rss_gb": round(max(self_kb, child_kb) / 2**20, 3), **record,
            "layout": args.layout, "workers": args.workers, "rt_window_min": args.rt_window}  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle")
    ap.add_argument("--synthetic", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--random", type=int, default=2000)
    ap.add_argument("--family-size", type=int, default=4)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--rt-window", type=float, default=0.0, help="± minutes around rt_center; 0 for none")
    ap.add_argument("--layout", default="precursor_major")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--mode", choices=MODES)
    args = ap.parse_args(argv)
    argv = list(argv if argv is not None else sys.argv[1:])
    if args.mode:
        print(json.dumps(one(args)))
        return
    if args.synthetic:
        bundle = synthetic_bundle(Path(args.out), args.synthetic)
        argv = [a for i, a in enumerate(argv) if a != "--synthetic" and (i == 0 or argv[i - 1] != "--synthetic")]
        argv += ["--bundle", str(bundle)]
    elif not args.bundle:
        ap.error("give --bundle or --synthetic")
    results = []
    for mode in MODES:
        cmd = [sys.executable, __file__, *argv, "--mode", mode]
        got = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        results.append(json.loads(got))
        print(got, flush=True)
    (Path(args.out) / "run.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
