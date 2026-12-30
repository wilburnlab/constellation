#!/usr/bin/env python
"""Gate 2 of docs/plans/explore-v2.md (§7): Explore's queries through the
real HTTP path, in five states.

A ``constellation viz transcriptome`` server is started on the atlas (or
run) given, and 20 representative queries are sent to ``POST …/query``:

1. **cold process**: each query first thing in a fresh server;
2. **warm process, cold columns**: a fresh server that has answered a
   query of index columns only (the handle open, the catalogue made);
3. **warm columns, uncached query**: one server that has answered every
   query once; each is asked again with a filter term that changes its
   identity and reads nothing new (``index.cluster_id >= -k``);
4. **cached permutation**: the same query again, another window;
5. **four concurrent clients**: state 3's requests from four threads.

Times are the client's, request to last byte, in milliseconds; p50 and
p95 are reported per state, with the server's resident memory (VmRSS and
peak VmHWM).

Two of the queries group by a grouping on request (§3.5); their uncached
variants change the grouping's scope too, so the components are made
again. On the warm server, P9 adds selections and pages (§3.6, §3.7):
snapshots of a filter; pages of genes (the components of ``same_gene``)
of several sizes, each opened once, framed on its deepest cluster; and
1,000-member instances of the deepest clusters, framed each time on
another, so each is a new instance.

    python scripts/bench-explore.py ATLAS_OR_RUN [--repeats 5] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

DISPLAY = [
    "n_reads",
    "length",
    "protein_length",
    "median_aln_identity",
    "orf__completeness",
    "read_vote__leading_gene",
    "read_vote__leading_share",
    "homology.swissprot__target",
    "homology.swissprot__identity",
    "homology.swissprot__description",
    "homology.swissprot__evalue",
    "homology.proteome__target",
    "homology.proteome__identity",
    "eggnog.name__preferred_name",
    "eggnog.og__cog_category",
    "pfam.domains__pfam_architecture",
    "disorder.summary__fraction_disordered",
    "quant.sample.1.count",
    "quant.sample.2.count",
    "quant.sample.1.cpm",
]


def _q(filter_="", sort=(), **kw):
    body = {"columns": DISPLAY, "filter": filter_, "sort": [list(s) for s in sort], "window": {"offset": 0, "limit": 200}}
    body.update(kw)
    return body


D, A = "descending", "ascending"
QUERIES = {
    "all by reads": _q("", [("n_reads", D)]),
    "swissprot identity": _q("homology.swissprot__identity >= 0.5", [("homology.swissprot__identity", D)]),
    "no swissprot hit, deep": _q("homology.swissprot is no_hit and n_reads >= 10", [("n_reads", D)]),
    "name prefix": _q('eggnog.name__preferred_name startswith "Tub"', [("n_reads", D)]),
    "description substring": _q('homology.swissprot__description contains "kinase"', [("homology.swissprot__bits", D)]),
    "genes in list": _q(
        'read_vote__leading_gene in ["Actb", "Gapdh", "Tuba1a", "Eef1a1", "Rpl13a", "Hsp90ab1"]', [("n_reads", D)]
    ),
    "disordered long": _q(
        "disorder.summary__fraction_disordered > 0.5 and protein_length >= 200",
        [("disorder.summary__fraction_disordered", D)],
    ),
    "multi-domain": _q("pfam.domains__pfam_n >= 2", [("pfam.domains__pfam_n", D), ("length", A)]),
    "complete strong kozak": _q('orf__completeness = "complete" and orf__kozak = "strong"', [("n_reads", D)]),
    "not below 0.9": _q("not (homology.proteome__identity < 0.9)", [("homology.proteome__identity", A)]),
    "cog J, three keys": _q(
        'eggnog.og__cog_category contains "J"',
        [("eggnog.name__preferred_name", A), ("homology.swissprot__target", D), ("n_reads", D)],
    ),
    "sample 1 cpm": _q("quant.sample.1.cpm > 10", [("quant.sample.1.cpm", D)]),
    "split votes": _q("read_vote__leading_share < 0.5 and read_vote is hit", [("read_vote__leading_share", A)]),
    "refused reasons": _q("homology.swissprot__reason is not null", [("n_reads", D)]),
    "either annotation": _q(
        "(homology.swissprot is hit or pfam.domains is hit) and not (eggnog.name is hit)",
        [("protein_length", D)],
    ),
    "groups by gene": _q("", group_by="read_vote__leading_gene", group_sort=[["reads", D]]),
    "groups by name, hits": _q(
        "homology.swissprot is hit", group_by="eggnog.name__preferred_name", group_sort=[["size", D]]
    ),
    "groups by completeness": _q("", group_by="orf__completeness"),
    "members of a gene": _q("", [("n_reads", D)], group_by="read_vote__leading_gene", group_key="Actb"),
    "grouping gene + homology": _q(
        "",
        groupings={"fam": {"layers": ["same_gene", "protein_homology"], "scope": "n_reads >= 2"}},
        group_by="query.grouping.fam.id",
        group_sort=[["reads", D]],
    ),
    "grouping same_protein, induced": _q(
        "",
        groupings={"prot": {"layers": ["same_protein"], "scope": "n_reads >= 2", "mode": "induced"}},
        group_by="query.grouping.prot.id",
        group_sort=[["size", D]],
    ),
    "strings sorted": _q(
        "length >= 1000", [("homology.swissprot__target", A), ("eggnog.og__cog_category", D), ("n_reads", D)]
    ),
}
WARMUP = {"columns": ["n_reads", "length"], "filter": "n_reads >= 1", "sort": [["n_reads", D]], "window": {"limit": 50}}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, path: Path, budget: str) -> None:
        self.port = _free_port()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "constellation.cli.__main__", "viz", "transcriptome", "--run", str(path),
             "--no-browser", "--port", str(self.port), "--memory-budget", budget],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True,
        )
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=600)
        deadline = time.time() + 120
        while True:
            try:
                sessions = self.client.get("/api/sessions").json()
                break
            except httpx.TransportError:
                if self.proc.poll() is not None or time.time() > deadline:
                    raise RuntimeError(self.proc.stderr.read().decode()[-2000:]) from None
                time.sleep(0.2)
        sid = sessions[0]["session_id"] if isinstance(sessions, list) else sessions["sessions"][0]["session_id"]
        runs = self.client.get(f"/api/transcriptome/sessions/{sid}/runs").json()
        self.base = f"/api/transcriptome/sessions/{sid}/runs/{runs[0]['key']}"

    def query(self, body: dict, client: httpx.Client | None = None) -> tuple[float, int]:
        c = client or self.client
        t = time.perf_counter()
        r = c.post(f"{self.base}/query", json=body)
        ms = (time.perf_counter() - t) * 1000
        if r.status_code != 200:
            raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
        return ms, int(r.headers["x-total-rows"])

    def memory(self) -> dict:
        out = {}
        for line in Path(f"/proc/{self.proc.pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS", "VmHWM")):
                k, v = line.split(":")
                out[k] = int(v.split()[0]) // 1024  # MB
        return out

    def close(self) -> None:
        self.client.close()
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        self.proc.wait(30)


def _stats(ms: list[float]) -> dict:
    ms = sorted(ms)
    p95 = ms[min(len(ms) - 1, int(round(0.95 * (len(ms) - 1))))]
    return {"n": len(ms), "p50": round(statistics.median(ms), 1), "p95": round(p95, 1), "max": round(ms[-1], 1)}


def _variant(body: dict, k: int) -> dict:
    """The query with a term that changes its identity and reads nothing new
    (and so does each grouping's scope, so its components are made again)."""
    f = body["filter"]
    extra = f"index.cluster_id >= -{k}"
    out = {**body, "filter": f"({f}) and {extra}" if f else extra}
    if body.get("groupings"):
        out["groupings"] = {
            name: {**g, "scope": f"({g['scope']}) and {extra}" if g.get("scope") else extra}
            for name, g in body["groupings"].items()
        }
    return out


def _selection_of(raw: bytes) -> dict:
    import io

    import pyarrow as pa

    meta = pa.ipc.open_stream(io.BytesIO(raw)).read_all().schema.metadata
    return json.loads(meta[b"constellation.selection"])


def _post(s: "Server", path: str, body: dict) -> tuple[float, httpx.Response]:
    t = time.perf_counter()
    r = s.client.post(f"{s.base}{path}", json=body)
    ms = (time.perf_counter() - t) * 1000
    if r.status_code != 200:
        raise RuntimeError(f"{path} {r.status_code}: {r.text[:500]}")
    return ms, r


def selections_and_pages(s: "Server", repeats: int, genes: int) -> dict:
    """§3.6 and §3.7 on the warm server: snapshots; gene pages by size;
    new 1,000-member instances."""
    out: dict = {}
    snaps = []
    for k in range(repeats):
        ms, _ = _post(s, "/selections/query", {**_q(f"n_reads >= 2 and index.cluster_id >= -{k + 1}", [("n_reads", D)]),
                                               "window": {"limit": 1}})
        snaps.append(ms)
    out["snapshot of n_reads >= 2"] = _stats(snaps)
    import io

    import pyarrow as pa

    gene = {"gene": {"layers": ["same_gene"], "scope": "n_reads >= 2"}}
    keys: list = []
    sizes: list[int] = []
    while True:  # every gene of >= 2 clusters in scope, a window at a time
        _, r = _post(s, "/query", {"columns": ["n_reads"], "filter": "query.grouping.gene.id is not null",
                                   "groupings": gene, "group_by": "query.grouping.gene.id",
                                   "group_sort": [["size", D]], "window": {"offset": len(keys), "limit": 5000}})
        t = pa.ipc.open_stream(io.BytesIO(r.content)).read_all()
        keys += t.column("key").to_pylist()
        sizes += t.column("size").to_pylist()
        if t.num_rows < 5000 or sizes[-1] < 2:
            break
    out["genes of >= 2 clusters"] = sum(1 for n in sizes if n >= 2)
    picked: list[tuple[int, int]] = []
    for lo, hi in ((2, 5), (5, 20), (20, 100), (100, 300), (300, 1000), (1000, 10**9)):
        band = [(k, n) for k, n in zip(keys, sizes) if lo <= n < hi]
        step = max(1, len(band) // max(1, genes))
        picked += band[::step][:genes]
    rows = []
    for key, size in picked:
        snap_ms, r = _post(s, "/selections/query", {"columns": ["n_reads"], "filter": "", "groupings": gene,
                                                     "group_by": "query.grouping.gene.id", "group_key": key,
                                                     "sort": [["n_reads", D]], "window": {"limit": 1}})
        sel = _selection_of(r.content)["selection"]
        page_ms, r = _post(s, "/pages", {"selection": sel})
        meta = r.json()
        rows.append({"gene": key, "clusters": size, "members": meta["n_members"], "aligned": meta["n_aligned"],
                     "snapshot_ms": round(snap_ms, 1), "page_ms": round(page_ms, 1)})
        print(f"{'gene page':28s} {key!s:>12} {size:6d} clusters  {meta['n_aligned']:5d} aligned  "
              f"{page_ms:9.1f} ms", flush=True)
    out["gene pages"] = rows
    for label, lo, hi in (("pages of 100-300 members", 100, 300), ("pages of 300-1,000 members", 300, 1001)):
        ms = [g["page_ms"] for g in rows if lo <= g["members"] < hi]
        if ms:
            out[label] = _stats(ms)
    _, r = _post(s, "/selections/query", {**_q("n_reads >= 2", [("n_reads", D)]), "window": {"limit": 1}})
    deep = _selection_of(r.content)["selection"]
    _, r = _post(s, "/query", {"columns": ["cluster_id"], "filter": "n_reads >= 2", "sort": [["n_reads", D]],
                               "window": {"offset": 0, "limit": 1000}})
    frames = pa.ipc.open_stream(io.BytesIO(r.content)).read_all().column(0).to_pylist()  # index.cluster_id
    big = []
    for k in range(repeats):
        ms, r = _post(s, "/pages", {"selection": deep, "frame": frames[(k * 97 + 1) % len(frames)]})
        big.append(ms)
        print(f"{'1,000-member instance':28s} frame {r.json()['frame']!s:>10}  {ms:9.1f} ms", flush=True)
    out["new 1,000-member instance"] = _stats(big)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--budget", default="4G")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-cold", action="store_true", help="skip states 1 and 2 (a server per query)")
    ap.add_argument("--genes", type=int, default=4, help="gene pages per size band")
    args = ap.parse_args()

    names = list(QUERIES)
    result: dict = {"queries": names, "states": {}, "per_query": {n: {} for n in names}}

    if not args.skip_cold:
        for state, warm in (("cold process", False), ("warm process, cold columns", True)):
            times = []
            for n in names:
                s = Server(args.path, args.budget)
                try:
                    if warm:
                        s.query(WARMUP)
                    ms, total = s.query(QUERIES[n])
                finally:
                    s.close()
                times.append(ms)
                result["per_query"][n][state] = round(ms, 1)
                print(f"{state:28s} {n:26s} {ms:9.1f} ms  ({total:,} rows)", flush=True)
            result["states"][state] = _stats(times)

    s = Server(args.path, args.budget)
    try:
        for n in names:  # every column the workload reads, loaded
            s.query(QUERIES[n])
        uncached, cached = [], []
        k = 1
        for n in names:
            u, c = [], []
            for _ in range(args.repeats):
                ms, _ = s.query(_variant(QUERIES[n], k))
                u.append(ms)
                k += 1
                body = {**QUERIES[n], "window": {"offset": 200, "limit": 200}}
                ms, _ = s.query(body)
                c.append(ms)
            uncached += u
            cached += c
            result["per_query"][n]["warm columns, uncached"] = _stats(u)
            result["per_query"][n]["cached"] = _stats(c)
            print(f"{'uncached / cached':28s} {n:26s} {statistics.median(u):9.1f} / {statistics.median(c):.1f} ms", flush=True)
        result["states"]["warm columns, uncached query"] = _stats(uncached)
        result["states"]["cached permutation"] = _stats(cached)

        concurrent: list[float] = []
        lock = threading.Lock()
        start = threading.Barrier(4)

        def client(i: int) -> None:
            with httpx.Client(base_url=f"http://127.0.0.1:{s.port}", timeout=600) as c:
                start.wait()
                for r in range(args.repeats):
                    for j, n in enumerate(names):
                        ms, _ = s.query(_variant(QUERIES[n], 10**6 + i * 10**5 + r * 100 + j), c)
                        with lock:
                            concurrent.append(ms)

        threads = [threading.Thread(target=client, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        result["states"]["four concurrent clients"] = _stats(concurrent)
        result["memory_mb"] = s.memory()
        result["selections_and_pages"] = selections_and_pages(s, args.repeats, args.genes)
        result["memory_mb_after_pages"] = s.memory()
        # §8: every column loaded, beside the queries cached above
        every = [c["id"] for c in s.client.get(f"{s.base}/columns").json()["columns"]]
        for i in range(0, len(every), 200):
            s.query({"columns": every[i : i + 200], "window": {"limit": 10}})
        result["memory_mb_every_column"] = s.memory()
        result["n_columns"] = len(every)
        result["budget"] = args.budget
    finally:
        s.close()

    print()
    for state, st in result["states"].items():
        print(f"{state:32s} p50 {st['p50']:8.1f} ms   p95 {st['p95']:8.1f} ms   (n={st['n']})")
    for name, st in result["selections_and_pages"].items():
        if isinstance(st, dict):
            print(f"{name:32s} p50 {st['p50']:8.1f} ms   p95 {st['p95']:8.1f} ms   (n={st['n']})")
    print(f"server memory: {result['memory_mb']}; after pages {result['memory_mb_after_pages']}; "
          f"with all {result['n_columns']} columns: {result['memory_mb_every_column']}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
