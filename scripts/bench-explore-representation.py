#!/usr/bin/env python
"""P0's representation gate (docs/plans/explore-v2.md §7, item 1).

On an annotated atlas (em_261116 by default):

1. **Identity.** Every string column of the feature table is held plain and
   as Explore would hold it (``viz.explore.columns.encode``), and every
   operator gives the same rows both ways: equality, ``in``, substring,
   prefix, the four orders, ``!=``, null tests, and sorts by the column (both
   directions, nulls last, ``cluster_id`` last) through the rank key.
2. **Memory.** In a fresh process: the whole feature table loaded as Explore
   holds it, then four threads each running a warm query (a three-term
   filter and a two-key sort over every cluster) at once; peak RSS is
   reported against the default budget (4 GB).

    python scripts/bench-explore-representation.py [ATLAS] [--json OUT]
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
import pyarrow as pa
import pyarrow.compute as pc

DEFAULT = Path.home() / "data/Nov2026/em_261116/atlas"
BUDGET = 4 * 2**30


def _features(atlas: Path) -> pa.Table:
    from constellation.sequencing.transcriptome.annotate.export import read_features
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    return read_features(open_atlas(atlas))


def _sort_plain(ids, col, descending):
    t = pa.table({"v": col, "cluster_id": ids})
    order = "descending" if descending else "ascending"
    return pc.sort_indices(
        t, sort_keys=[("v", order), ("cluster_id", "ascending")], null_placement="at_end"
    )


def _sort_encoded(ids, col, descending):
    from constellation.viz.explore.columns import rank_key

    t = pa.table({"v": rank_key(col), "cluster_id": ids})
    order = "descending" if descending else "ascending"
    return pc.sort_indices(
        t, sort_keys=[("v", order), ("cluster_id", "ascending")], null_placement="at_end"
    )


def identity(table: pa.Table) -> dict:
    from constellation.viz.explore import columns as C

    ids = table.column("cluster_id").combine_chunks()
    out = {"columns": {}, "mismatches": []}
    rng = np.random.default_rng(0)
    for name in table.column_names:
        col = C.single(table.column(name))
        if not C.is_string(col.type):
            continue
        enc = C.encode(col)
        values = pc.drop_null(col)
        counts = pc.value_counts(values) if len(values) else None
        probes = []
        if counts is not None and len(counts):
            vals = counts.field("values").to_pylist()
            n = counts.field("counts").to_numpy()
            probes = [vals[int(np.argmax(n))], vals[int(np.argmin(n))]]
            probes += [vals[int(i)] for i in rng.integers(0, len(vals), 3)]
        probes.append("\u0000absent")
        subs = sorted({p[: max(1, len(p) // 2)] for p in probes[:4]} | {p[-2:] for p in probes[:2]})
        checks = 0

        def same(what, a, b):
            nonlocal checks
            checks += 1
            if not a.equals(b):
                out["mismatches"].append(f"{name}: {what}")

        for v in probes:
            same(f"= {v!r}", C.equal(enc, v), C.equal(col, v))
            same(f"!= {v!r}", C.compare(enc, "!=", v), C.compare(col, "!=", v))
            for op in ("<", "<=", ">", ">="):
                same(f"{op} {v!r}", C.compare(enc, op, v), C.compare(col, op, v))
        same("in", C.isin(enc, probes), C.isin(col, probes))
        for s in subs:
            same(f"contains {s!r}", C.contains(enc, s), C.contains(col, s))
            same(f"startswith {s!r}", C.startswith(enc, s), C.startswith(col, s))
        same("is null", pc.is_null(enc), pc.is_null(col))
        for desc in (False, True):
            same(
                f"sort desc={desc}",
                _sort_encoded(ids, enc, desc),
                _sort_plain(ids, col, desc),
            )
        out["columns"][name] = {
            "encoded": C.is_dictionary(enc),
            "plain_bytes": C.nbytes(col),
            "held_bytes": C.nbytes(enc),
            "dictionary": len(enc.dictionary) if C.is_dictionary(enc) else None,
            "checks": checks,
        }
    out["string_columns"] = len(out["columns"])
    out["checks"] = sum(c["checks"] for c in out["columns"].values())
    out["plain_bytes"] = sum(c["plain_bytes"] for c in out["columns"].values())
    out["held_bytes"] = sum(c["held_bytes"] for c in out["columns"].values())
    return out


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _current_rss() -> int:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * resource.getpagesize()


def memory_child(atlas: Path) -> dict:
    """Run in a fresh process: load, then four concurrent warm queries."""
    import threading

    from constellation.viz.explore import columns as C

    import pyarrow.parquet as pq

    from constellation.sequencing.transcriptome.annotate.export import read_features
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    t0 = time.perf_counter()
    handle = open_atlas(atlas)
    handle.index  # pinned, as an open handle's is
    names = pq.read_schema(handle.path / "annotation" / "features.parquet").names
    held = {}
    # One column at a time, as Explore loads them (§3.3.2): the plain
    # column is never held beside the others.
    for n in names:
        held[n] = C.encode(read_features(handle, [n]).column(n if n != "cluster_id" else 0))
        pa.default_memory_pool().release_unused()
    load_s = time.perf_counter() - t0
    after_load = _current_rss()
    ids = held["cluster_id"]
    strs = [n for n, a in held.items() if C.is_dictionary(a)]
    nums = [n for n, a in held.items() if pa.types.is_floating(a.type)]
    peak = [after_load]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], _current_rss())
            time.sleep(0.002)

    def query(k: int, out: list):
        s = strs[k % len(strs)]
        f = nums[k % len(nums)]
        t = time.perf_counter()
        for _ in range(3):
            mask = pc.and_(
                C.contains(held[s], "a"),
                pc.fill_null(pc.greater(held[f], 0.1), False),
            )
            mask = pc.or_(mask, C.equal(held["orf__state"], "no_hit"))
            rows = pc.indices_nonzero(mask)
            key = pa.table(
                {"a": C.rank_key(held[strs[(k + 1) % len(strs)]]), "b": held[f], "id": ids}
            ).take(rows)
            pc.sort_indices(
                key,
                sort_keys=[("a", "ascending"), ("b", "descending"), ("id", "ascending")],
                null_placement="at_end",
            )
        out.append(time.perf_counter() - t)

    w = threading.Thread(target=watch)
    w.start()
    times: list[float] = []
    threads = [threading.Thread(target=query, args=(k, times)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    stop.set()
    w.join()
    return {
        "load_s": round(load_s, 2),
        "rss_after_load_mb": round(after_load / 2**20, 1),
        "peak_rss_mb": round(max(peak[0], _rss_mb() * 2**20) / 2**20, 1),
        "query_s": [round(x, 3) for x in times],
        "budget_mb": BUDGET / 2**20,
        "held_feature_mb": round(sum(C.nbytes(a) for a in held.values()) / 2**20, 1),
        "index_mb": round(handle.index.nbytes / 2**20, 1),
        "memory_pool": pa.default_memory_pool().backend_name,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("atlas", nargs="?", type=Path, default=DEFAULT)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--memory-child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.memory_child:
        print(json.dumps(memory_child(args.atlas)))
        return 0
    t0 = time.perf_counter()
    report = {"atlas": str(args.atlas)}
    report["identity"] = identity(_features(args.atlas))
    report["identity_s"] = round(time.perf_counter() - t0, 1)
    child = subprocess.run(
        [sys.executable, __file__, str(args.atlas), "--memory-child"],
        check=True,
        capture_output=True,
        text=True,
    )
    report["memory"] = json.loads(child.stdout.strip().splitlines()[-1])
    ident = report["identity"]
    report["gate"] = {
        "identical": not ident["mismatches"],
        "within_budget": report["memory"]["peak_rss_mb"] * 2**20 <= BUDGET,
    }
    summary = {
        k: report[k] for k in ("atlas", "identity_s", "memory", "gate")
    }
    summary["identity"] = {
        k: ident[k] for k in ("string_columns", "checks", "plain_bytes", "held_bytes")
    }
    summary["identity"]["mismatches"] = ident["mismatches"][:20]
    print(json.dumps(summary, indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 0 if all(report["gate"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
