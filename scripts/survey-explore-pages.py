#!/usr/bin/env python
"""§9 of docs/plans/explore-v2.md: a constellation page of every gene.

A ``constellation viz transcriptome`` server is started on the atlas (or
run) given. The genes are the components of ``same_gene`` among clusters
of at least two reads (the grouping's scope); for each gene of two or more
clusters, its members are snapshotted and a page opened on them, framed on
its deepest cluster, and the page's rows are read. Reported: how many
members align to the frame, the reasons of those that do not, the time
per instance by size, and the genes with the most unaligned members (with
their names, to be looked at by hand).

    python scripts/survey-explore-pages.py ATLAS_OR_RUN [--out FILE] [--limit N]
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import pyarrow as pa

_BENCH = Path(__file__).with_name("bench-explore.py")
_spec = importlib.util.spec_from_file_location("bench_explore", _BENCH)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

GENE = {"gene": {"layers": ["same_gene"], "scope": "n_reads >= 2"}}


def _table(raw: bytes) -> pa.Table:
    return pa.ipc.open_stream(io.BytesIO(raw)).read_all()


def _col(t: pa.Table, short: str):
    """A column of a reply by the name it was asked for (replies name
    columns by their canonical id)."""
    for name in t.column_names:
        if name == short or name.endswith("." + short) or name.endswith(short):
            return t.column(name)
    raise KeyError(f"{short} not among {t.column_names}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--budget", default="4G")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0, help="survey only this many genes (0: all)")
    args = ap.parse_args()

    s = bench.Server(args.path, args.budget)
    genes: list[tuple[object, int]] = []
    try:
        while True:
            _, r = bench._post(s, "/query", {
                "columns": ["n_reads"], "filter": "query.grouping.gene.id is not null", "groupings": GENE,
                "group_by": "query.grouping.gene.id", "group_sort": [["size", "descending"]],
                "window": {"offset": len(genes), "limit": 5000},
            })
            t = _table(r.content)
            genes += list(zip(t.column("key").to_pylist(), t.column("size").to_pylist()))
            if t.num_rows < 5000 or genes[-1][1] < 2:
                break
        genes = [(k, n) for k, n in genes if n >= 2]
        print(f"{len(genes):,} genes of >= 2 clusters", flush=True)
        if args.limit:
            genes = genes[: args.limit]
        rows = []
        t0 = time.time()
        for i, (key, size) in enumerate(genes):
            snap_ms, r = bench._post(s, "/selections/query", {
                "columns": ["n_reads"], "filter": "", "groupings": GENE, "group_by": "query.grouping.gene.id",
                "group_key": key, "sort": [["n_reads", "descending"]], "window": {"limit": 1},
            })
            sel = bench._selection_of(r.content)["selection"]
            page_ms, r = bench._post(s, "/pages", {"selection": sel})
            meta = r.json()
            got = s.client.get(f"{s.base}/pages/{meta['page']}/rows")
            pr = _table(got.content)
            reasons = collections.Counter(
                x for x, a in zip(pr.column("reason").to_pylist(), pr.column("aligned").to_pylist()) if not a
            )
            rows.append({
                "gene": key, "clusters": size, "members": meta["n_members"], "left_out": meta["left_out"],
                "aligned": meta["n_aligned"], "unaligned": meta["n_unaligned"], "reasons": dict(reasons),
                "frame_length": meta["frame_length"], "snapshot_ms": round(snap_ms, 1), "page_ms": round(page_ms, 1),
            })
            if (i + 1) % 500 == 0:
                print(f"{i + 1:6d} genes  {time.time() - t0:7.0f} s", flush=True)
        worst = sorted(rows, key=lambda g: (-g["unaligned"], g["gene"]))[:25]
        for g in worst:  # their names, from the frame's read vote
            _, r = bench._post(s, "/query", {
                "columns": ["cluster_id", "read_vote__leading_gene", "eggnog.name__preferred_name", "length"],
                "filter": f"cluster_id = {g['gene']}", "window": {"limit": 1},
            })
            t = _table(r.content)
            if t.num_rows:
                g["name"] = _col(t, "read_vote__leading_gene")[0].as_py()
                g["eggnog"] = _col(t, "eggnog.name__preferred_name")[0].as_py()
    finally:
        s.close()

    def summary(sel):
        ms = [g["page_ms"] for g in sel]
        return bench._stats(ms) if ms else None

    bands = {}
    for lo, hi in ((2, 5), (5, 20), (20, 100), (100, 300), (300, 1001), (1001, 10**9)):
        sel = [g for g in rows if lo <= g["members"] < hi]
        if sel:
            bands[f"{lo}-{hi - 1}"] = {
                "genes": len(sel),
                "page_ms": summary(sel),
                "members": sum(g["members"] for g in sel),
                "aligned": sum(g["aligned"] for g in sel),
            }
    reasons = collections.Counter()
    for g in rows:
        reasons.update(g["reasons"])
    total = sum(g["members"] for g in rows)
    aligned = sum(g["aligned"] for g in rows)
    out = {
        "genes": len(rows),
        "members": total,
        "aligned": aligned,
        "unaligned_reasons": dict(reasons),
        "genes_all_aligned": sum(1 for g in rows if g["unaligned"] == 0),
        "page_ms": summary(rows),
        "by_size": bands,
        "most_unaligned": worst,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "most_unaligned"}, indent=2))
    for g in worst:
        print(f"{g['gene']!s:>10} {g.get('name')!s:>14} {g.get('eggnog')!s:>12} {g['members']:5d} members "
              f"{g['unaligned']:5d} unaligned  {g['reasons']}")
    if args.out:
        args.out.write_text(json.dumps({**out, "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
