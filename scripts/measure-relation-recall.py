"""PR3b P0a (docs/plans/genome-frame.md §2.7, §10). Recall of the template graph's candidate join + classifier, per relation.

Plants pairs of sequences whose relation is known by construction, runs the
real ``build_graph`` (probe join + relate_pair) over the whole panel with
every Relation written as an edge, and compares.

Usage: python scripts/measure-relation-recall.py [--seed N] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections import Counter, defaultdict

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
import pyarrow as pa
import torch

torch.set_num_threads(2)

from constellation.sequencing.transcriptome.cluster.denovo.em import graph  # noqa: E402
from constellation.sequencing.transcriptome.cluster.denovo.em.graph import (  # noqa: E402
    GraphParams,
    Relation,
    build_graph,
    edit_budget,
    relate_pair,
)

BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
L_BINS = (500, 1000, 2000, 3500)


class Planter:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.seqs: list[bytes] = []
        self.pairs: list[dict] = []

    def rand(self, n: int) -> bytes:
        return BASES[self.rng.integers(0, 4, n)].tobytes()

    def body(self, L: int, repeat: bool) -> bytes:
        """Random body of ~L nt; with ``repeat`` a tandem-repeat block of
        60-200 nt (unit 2-12 nt) sits in its middle third."""
        L = int(round(L * self.rng.uniform(0.9, 1.1)))
        b = bytearray(self.rand(L))
        if repeat:
            unit = self.rand(int(self.rng.choice([2, 3, 4, 6, 8, 12])))
            n = int(self.rng.integers(60, min(201, L // 4)))
            block = (unit * (n // len(unit) + 1))[:n]
            at = int(self.rng.integers(L // 3, 2 * L // 3 - n))
            b[at : at + n] = block
        return bytes(b)

    def substitute(self, s: bytes, positions) -> bytes:
        b = bytearray(s)
        for p in positions:
            choices = [c for c in b"ACGT" if c != b[p]]
            b[p] = int(self.rng.choice(choices))
        return bytes(b)

    def noise(self, body: bytes, avoid: list[tuple[int, int]], n_sub: int) -> bytes:
        """``n_sub`` substitutions >= 60 nt from the body's ends and from
        every ``avoid`` interval."""
        L = len(body)
        out = []
        while len(out) < n_sub:
            p = int(self.rng.integers(60, L - 60))
            if all(not (lo - 30 <= p <= hi + 30) for lo, hi in avoid):
                out.append(p)
        return self.substitute(body, out)

    def add(self, kind: str, p: bytes, q: bytes, p_off: int, q_off: int, **bins):
        """``p_off`` / ``q_off``: where the shared body starts in each."""
        i = len(self.seqs)
        self.seqs += [p, q]
        self.pairs.append(
            dict(kind=kind, a=i, b=i + 1, a_off=p_off, b_off=q_off, **bins)
        )


def plant(seed: int, reps: dict[str, int]) -> Planter:
    P = Planter(seed)
    rng = P.rng

    def flags():
        return bool(rng.random() < 0.2), int(rng.integers(0, 2))

    # EQUIVALENT: ends moved by <= 20 nt (extension or trim), 0-1 substitution.
    for L in L_BINS:
        for _ in range(reps["equivalent"]):
            rep, ns = flags()
            body = P.body(L, rep)
            while True:
                e5, e3 = (int(x) for x in rng.integers(-20, 21, 2))
                if e5 or e3 or ns:
                    break
            q = P.noise(body, [], ns)
            q = q[max(-e5, 0) : len(q) - max(-e3, 0)]
            q = P.rand(max(e5, 0)) + q + P.rand(max(e3, 0))
            P.add(
                "equivalent",
                body,
                q,
                0,
                max(e5, 0) - max(-e5, 0),
                L=L,
                repeat=rep,
                n_sub=ns,
                shift=max(abs(e5), abs(e3)),
            )

    # Byte-identical twins (the _twin_edges path).
    for L in L_BINS:
        for _ in range(reps["twin"]):
            body = P.body(L, False)
            P.add("equivalent_twin", body, body, 0, 0, L=L, repeat=False, n_sub=0)

    # CONTAINED: q = X + body + Y, |X| and/or |Y| = oh > tol, the other end <= 10.
    for L in L_BINS:
        for oh in (35, 60, 150, 500):
            for side in ("5p", "3p", "both"):
                for _ in range(reps["contained"]):
                    rep, ns = flags()
                    body = P.body(L, rep)
                    x = oh if side in ("5p", "both") else int(rng.integers(0, 11))
                    y = oh if side in ("3p", "both") else int(rng.integers(0, 11))
                    q = P.rand(x) + P.noise(body, [], ns) + P.rand(y)
                    P.add(
                        "contained",
                        body,
                        q,
                        0,
                        x,
                        L=L,
                        repeat=rep,
                        n_sub=ns,
                        overhang=oh,
                        side=side,
                    )

    # STAGGERED: p = X + body, q = body + Y.
    grid = (35, 50, 70, 100, 150, 300)
    for L in L_BINS:
        for x in grid:
            for y in grid:
                for _ in range(reps["staggered"]):
                    rep, ns = flags()
                    body = P.body(L, rep)
                    p = P.rand(x) + body
                    q = P.noise(body, [], ns) + P.rand(y)
                    P.add(
                        "staggered",
                        p,
                        q,
                        x,
                        0,
                        L=L,
                        repeat=rep,
                        n_sub=ns,
                        overhang_short=min(x, y),
                        overhang_long=max(x, y),
                    )

    # DIVERGENT: a shared body, a different end of D nt on each.
    #  random: two unrelated ends (D and D + 0..5 nt)
    #  sparse: one end, the other a copy with a substitution every 10 nt,
    #          the innermost 5 nt from the junction (no 15-nt exact run)
    for end in ("5p", "3p"):
        for L in L_BINS:
            for D in (35, 45, 60, 80, 120):
                for mode in ("random", "sparse"):
                    for _ in range(reps["divergent"]):
                        rep, ns = flags()
                        body = P.body(L, rep)
                        e1 = P.rand(D)
                        if mode == "random":
                            e2 = P.rand(D + int(rng.integers(0, 6)))
                        else:
                            # positions counted from the junction outwards
                            from_junction = range(4, D, 10)
                            if end == "5p":
                                pos = [D - 1 - k for k in from_junction]
                            else:
                                pos = list(from_junction)
                            e2 = P.substitute(e1, pos)
                        q_body = P.noise(body, [], ns)
                        if end == "5p":
                            p, q = e1 + body, e2 + q_body
                            po, qo = len(e1), len(e2)
                        else:
                            p, q = body + e1, q_body + e2
                            po, qo = 0, 0
                        P.add(
                            f"divergent_{end}",
                            p,
                            q,
                            po,
                            qo,
                            L=L,
                            repeat=rep,
                            n_sub=ns,
                            D=D,
                            mode=mode,
                        )

    # INTERNAL_VARIANT: an internal deletion of I nt in q (q is the shorter).
    for L in L_BINS:
        for I in (9, 12, 15, 20, 30, 40, 60):
            for _ in range(reps["internal"]):
                rep, ns = flags()
                body = P.body(L, rep)
                Lb = len(body)
                at = int(rng.integers(100, Lb - 100 - I))
                q = P.noise(body, [(at, at + I)], ns)
                q = q[:at] + q[at + I :]
                P.add(
                    "internal_variant",
                    body,
                    q,
                    0,
                    0,
                    L=L,
                    repeat=rep,
                    n_sub=ns,
                    indel=I,
                    budget=edit_budget(len(q), GraphParams()),
                )

    # Internal substitution block (NOT an internal variant by definition:
    # core_len_delta is 0). Planted to show what it comes out as.
    for L in L_BINS:
        for S in (10, 20, 40):
            for _ in range(reps["subblock"]):
                rep, _ns = flags()
                body = P.body(L, rep)
                at = int(rng.integers(100, len(body) - 100 - S))
                q = P.substitute(body, range(at, at + S))
                P.add("sub_block", body, q, 0, 0, L=L, repeat=rep, n_sub=0, block=S)
    return P


def oracle(P: Planter, params: GraphParams) -> list[str]:
    """relate_pair on each planted pair directly, with the true diagonal."""
    out = []
    for pr in P.pairs:
        a, b = P.seqs[pr["a"]], P.seqs[pr["b"]]
        ao, bo = pr["a_off"], pr["b_off"]
        if len(a) > len(b):
            a, b, ao, bo = b, a, bo, ao
        diag = bo - ao  # where a's position 0 sits on b
        m = relate_pair(a, b, diag, params)
        out.append(m.relation.name.lower())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    reps = dict(
        equivalent=60,
        twin=5,
        contained=6,
        staggered=3,
        divergent=5,
        internal=12,
        subblock=10,
    )
    t0 = time.perf_counter()
    P = plant(args.seed, reps)
    params = GraphParams()
    n_seq = len(P.seqs)
    assert len(set(P.seqs)) == n_seq - sum(
        1 for p in P.pairs if p["kind"] == "equivalent_twin"
    ), "unintended byte-identical sequences"

    t1 = time.perf_counter()
    truth = oracle(P, params)
    t_oracle = time.perf_counter() - t1

    # Every relation written as an edge. _relate_task reads the module global
    # at call time; threads=1 runs it in this process (no fork).
    graph.PRODUCED_RELATIONS = tuple(Relation)
    t2 = time.perf_counter()
    res = build_graph(
        pa.array([s.decode() for s in P.seqs], pa.large_string()),
        ids=np.arange(n_seq, dtype=np.int64),
        n_reads=np.ones(n_seq, dtype=np.int64),
        node_round=1,
        params=params,
        threads=args.threads,
    )
    t_graph = time.perf_counter() - t2
    e = res.edges
    assert all(v == 0 for v in res.stats["dropped"].values()), res.stats["dropped"]

    src = e.column("src_row").to_numpy()
    dst = e.column("dst_row").to_numpy()
    rel = [str(x) for x in e.column("relation").to_pylist()]
    trunc = e.column("truncation").to_pylist()
    pair_of = np.empty(n_seq, dtype=np.int64)
    for k, pr in enumerate(P.pairs):
        pair_of[pr["a"]] = pair_of[pr["b"]] = k

    per_pair: dict[int, list[tuple[str, int, str | None]]] = defaultdict(list)
    false_edges = Counter()
    false_repeat = Counter()
    for s, d, r, t in zip(src.tolist(), dst.tolist(), rel, trunc):
        if pair_of[s] == pair_of[d]:
            per_pair[int(pair_of[s])].append((r, s, t))
        else:
            false_edges[r] += 1
            ra = bool(P.pairs[pair_of[s]].get("repeat"))
            rb = bool(P.pairs[pair_of[d]].get("repeat"))
            false_repeat[f"{r}:repeat_pairs={int(ra) + int(rb)}"] += 1

    rows = []
    for k, pr in enumerate(P.pairs):
        got = per_pair.get(k, [])
        rels = sorted({r for r, _, _ in got})
        rec = dict(pr)
        rec["oracle"] = truth[k]
        rec["n_edges"] = len(got)
        rec["produced"] = "+".join(rels) if rels else "no_edge"
        if pr["kind"] == "contained":
            # contained member (p, row a) stored as src, truncation = side
            rec["contained_ok"] = any(
                r == "contained" and s == pr["a"] and t == pr["side"] for r, s, t in got
            )
        rows.append(rec)

    planted_rel = {
        "equivalent": "equivalent",
        "equivalent_twin": "equivalent",
        "contained": "contained",
        "staggered": "staggered",
        "divergent_5p": "divergent_5p",
        "divergent_3p": "divergent_3p",
        "internal_variant": "internal_variant",
        "sub_block": None,
    }
    for r in rows:
        want = planted_rel[r["kind"]]
        r["proposed"] = r["n_edges"] > 0
        r["hit"] = want is not None and want in r["produced"].split("+")
        r["oracle_hit"] = want is not None and r["oracle"] == want

    summary = dict(
        seed=args.seed,
        params=params.semantic(),
        n_sequences=n_seq,
        n_pairs=len(P.pairs),
        pairs_per_kind=Counter(r["kind"] for r in rows),
        total_bases=int(sum(len(s) for s in P.seqs)),
        seconds=dict(
            plant=round(t1 - t0, 2),
            oracle=round(t_oracle, 2),
            build_graph=round(t_graph, 2),
            total=round(time.perf_counter() - t0, 2),
        ),
        graph_seconds=res.stats["seconds"],
        n_candidate_pairs=res.stats["n_pairs_aligned"],
        n_edges=int(e.num_rows),
        n_exact_twins=res.stats["n_exact_twins"],
        peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        false_edges_by_relation=dict(false_edges),
        false_edges_by_repeat_involvement=dict(false_repeat),
        pairs_with_multiple_edges=sum(1 for r in rows if r["n_edges"] > 1),
        candidate_stats=res.stats["candidates"],
    )
    with open(os.path.join(args.out, "relation_recall_rows.json"), "w") as fh:
        json.dump(
            rows, fh, default=lambda o: o.item() if hasattr(o, "item") else str(o)
        )
    with open(os.path.join(args.out, "relation_recall_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    report(rows, summary)


def _fmt(n, d):
    return f"{n / d:.3f}" if d else "-"


def table(rows, keys, title):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    print(f"\n{title}")
    print(
        "  "
        + " ".join(f"{k:>14}" for k in keys)
        + f" {'n':>4} {'oracle':>7} {'proposed':>8} {'recall':>7} {'rec|orc':>7}"
    )
    for key in sorted(groups, key=lambda t: tuple(str(x).zfill(6) for x in t)):
        g = groups[key]
        n = len(g)
        o = sum(r["oracle_hit"] for r in g)
        pp = sum(r["proposed"] for r in g)
        h = sum(r["hit"] for r in g)
        ho = sum(r["hit"] for r in g if r["oracle_hit"])
        print(
            "  "
            + " ".join(f"{str(k):>14}" for k in key)
            + f" {n:>4} {_fmt(o, n):>7} {_fmt(pp, n):>8} {_fmt(h, n):>7} {_fmt(ho, o):>7}"
        )


def report(rows, summary):
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "candidate_stats"},
            indent=1,
            default=str,
        )
    )
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    table(rows, ["kind"], "OVERALL")
    bins = {
        "equivalent": [["L"], ["shift"], ["repeat"], ["n_sub"]],
        "equivalent_twin": [["L"]],
        "contained": [["L", "overhang"], ["side"], ["repeat"], ["n_sub"]],
        "staggered": [
            ["L", "overhang_short"],
            ["overhang_long"],
            ["repeat"],
            ["n_sub"],
        ],
        "divergent_5p": [["mode", "L", "D"], ["repeat"], ["n_sub"]],
        "divergent_3p": [["mode", "L", "D"], ["repeat"], ["n_sub"]],
        "internal_variant": [["L", "indel"], ["repeat"], ["n_sub"]],
        "sub_block": [["L", "block"]],
    }
    for kind in kinds:
        sub = [r for r in rows if r["kind"] == kind]
        for keys in bins[kind]:
            table(sub, keys, f"{kind} by {keys}")
    print("\nCONFUSION planted x produced (edge relations; 'no_edge' = not proposed)")
    for kind in kinds:
        c = Counter(r["produced"] for r in rows if r["kind"] == kind)
        print(f"  {kind:>17}: " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
    print("\nCONFUSION planted x oracle (relate_pair, true diagonal, no join)")
    for kind in kinds:
        c = Counter(r["oracle"] for r in rows if r["kind"] == kind)
        print(f"  {kind:>17}: " + ", ".join(f"{k}={v}" for k, v in c.most_common()))
    print("\nPROPOSED, oracle == planted, edge relation != oracle")
    for kind in kinds:
        c = Counter(
            (r["oracle"], r["produced"])
            for r in rows
            if r["kind"] == kind and r["proposed"] and r["produced"] != r["oracle"]
        )
        if c:
            print(
                f"  {kind:>17}: "
                + ", ".join(f"{a}->{b}={v}" for (a, b), v in c.most_common())
            )
    cont = [r for r in rows if r["kind"] == "contained"]
    print(
        f"\ncontained: correct member and truncation {sum(r['contained_ok'] for r in cont)}"
        f" / {sum(r['hit'] for r in cont)} contained edges"
    )


if __name__ == "__main__":
    main()
