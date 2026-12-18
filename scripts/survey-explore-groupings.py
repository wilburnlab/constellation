#!/usr/bin/env python
"""§9 of docs/plans/explore-v2.md: groupings on one representative scope.

A ``constellation viz transcriptome`` server is started on the atlas (or
run) given. For each layer, and for the protein family (``same_gene`` +
``protein_homology`` + ``same_protein``), in both scope modes (``restrict``
and ``induced``) on the scope ``n_reads >= 2``, the grouping's group table
is read through ``POST …/query`` a window at a time. Reported: the time of
the first window (the components made), the number of groups, how many
hold two clusters or more, their median, 90th and 99th percentile size,
and the largest, with its deepest cluster.

    python scripts/survey-explore-groupings.py ATLAS_OR_RUN [--out FILE] [--scope TEXT]
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

_BENCH = Path(__file__).with_name("bench-explore.py")
_spec = importlib.util.spec_from_file_location("bench_explore", _BENCH)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

FAMILY = ["same_gene", "protein_homology", "same_protein"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--budget", default="4G")
    ap.add_argument("--scope", default="n_reads >= 2")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    s = bench.Server(args.path, args.budget)
    results = []
    try:
        layers = s.client.get(f"{s.base}/columns").json()["capabilities"]["grouping_layers"]
        for name, use in [*((x, [x]) for x in layers), ("protein family", FAMILY)]:
            if not set(use) <= set(layers):
                continue
            for mode in ("restrict", "induced"):
                g = {"g": {"layers": use, "scope": args.scope, "mode": mode}}
                sizes: list[int] = []
                keys: list = []
                first_ms = None
                while True:
                    ms, r = bench._post(s, "/query", {
                        "columns": ["n_reads"], "filter": "query.grouping.g.id is not null", "groupings": g,
                        "group_by": "query.grouping.g.id", "group_sort": [["size", "descending"]],
                        "window": {"offset": len(sizes), "limit": 5000},
                    })
                    first_ms = ms if first_ms is None else first_ms
                    t = pa.ipc.open_stream(io.BytesIO(r.content)).read_all()
                    sizes += t.column("size").to_pylist()
                    keys += t.column("key").to_pylist()
                    if t.num_rows < 5000:
                        break
                a = np.asarray(sizes)
                multi = a[a >= 2]
                row = {
                    "grouping": name, "mode": mode, "ms": round(first_ms, 1), "groups": int(a.size),
                    "groups_of_2_or_more": int(multi.size),
                    "median": float(np.median(multi)) if multi.size else None,
                    "p90": float(np.percentile(multi, 90)) if multi.size else None,
                    "p99": float(np.percentile(multi, 99)) if multi.size else None,
                    "largest": int(a.max()) if a.size else 0,
                    "largest_deepest": keys[int(np.argmax(a))] if a.size else None,
                }
                results.append(row)
                print(json.dumps(row), flush=True)
    finally:
        s.close()
    if args.out:
        args.out.write_text(json.dumps({"scope": args.scope, "rows": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
