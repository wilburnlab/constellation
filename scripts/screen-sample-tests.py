#!/usr/bin/env python
"""Re-run the sample route's screen of tests on a finished EM run.

The sample route (docs/plans/em-split-evidence.md, P5) records every lone
site it tested, per demux sample, in each round's ``mstep/sample_sites``.
This reads them and asks, for each candidate test:

* **calibration** — on the sites that look like error (Cramér's V below
  ``--null-max-effect``, the clearly uniform ones), what fraction reach
  p < 0.05 / 0.01 / 0.001 (a calibrated test gives about those fractions);
* **detections** — how many sites the test would split at the run's own gate
  (its alpha and minimum effect, from ``params.json``), and how many of those
  the run split;
* **dispersion** — the median adjusted chi-square per df over the null
  sites, ~1 when the null holds (above ~1.3 suggests PCR duplicates or
  technical library differences). The beta-binomial test costs ~80 ms a
  site.

Sites are grouped into the units the run itself recorded (its
``sample_units``), as its own test was. ``--sample-units TSV`` (with
``--demux-dir``) re-tests every site under another grouping of samples,
without re-running anything, and ``--per-sample`` tests each sample alone;
``--site TEMPLATE_ID:SITE`` prints one site's per-sample table.

    python scripts/screen-sample-tests.py RUN_DIR
    python scripts/screen-sample-tests.py RUN_DIR --demux-dir DEMUX --sample-units units.tsv
    python scripts/screen-sample-tests.py RUN_DIR --site 3298534883329:0

Pure Arrow + numpy/scipy; nothing is replayed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

TESTS = (
    ("pearson", "adjusted-chi2", 0.0),
    ("adjusted rho 0.01", "adjusted-chi2", 0.01),
    ("adjusted rho 0.03", "adjusted-chi2", 0.03),
    ("beta-binomial rho 0.01", "beta-binomial", 0.01),
)


def _sites(run: Path) -> pa.Table:
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_sample_sites,
    )

    pieces = []
    for rd in sorted((run / "rounds").glob("r[0-9]*")):
        t = read_round_sample_sites(rd)
        if t is not None and t.num_rows:
            pieces.append(t)
    if not pieces:
        raise SystemExit(f"{run}: no mstep/sample_sites recorded (a run from before 2026-11-28?)")
    return pa.concat_tables(pieces)


def _gate(run: Path) -> tuple[float, float, float, list | None]:
    """``(alpha, min_effect, min_sample_reads, sample_units)`` the run's last
    round used; ``sample_units`` are its recorded ``(sample_id, unit)`` pairs,
    ``None`` when every sample was its own unit."""
    for rd in sorted((run / "rounds").glob("r[0-9]*"), reverse=True):
        p = rd / "params.json"
        if p.exists():
            m = json.loads(p.read_text())["params"]["mstep"]
            return (
                float(m.get("sample_split_alpha", 1e-4)),
                float(m.get("sample_split_min_effect", 0.3)),
                float(m.get("sample_split_min_sample_reads", 5.0)),
                m.get("sample_units"),
            )
    return 1e-4, 0.3, 5.0, None


def _unit_index(pairs) -> dict[int, int]:
    """``{sample_id: unit index}`` from ``(sample_id, unit)`` pairs, ``-1``
    for an excluded sample; a sample not listed is a unit of its own."""
    names = sorted({u for _s, u in pairs if u != "-"})
    index = {u: i for i, u in enumerate(names)}
    return {int(sid): (-1 if u == "-" else index[u]) for sid, u in pairs}


def _groups(sites: pa.Table, unit_of: dict[int, int] | None):
    """One ``(key, x_per_unit, n_per_unit, split)`` per tested site."""
    rows = sites.to_pylist()
    by: dict[tuple, dict] = {}
    for r in rows:
        key = (r["round"], r["template_id"], r["site"])
        g = by.setdefault(key, {"x": {}, "n": {}, "split": r["split"]})
        u = r["sample_id"] if unit_of is None else unit_of.get(r["sample_id"], 10_000 + r["sample_id"])
        if u < 0:
            continue  # excluded from the test
        g["x"][u] = g["x"].get(u, 0.0) + r["n_minor"]
        g["n"][u] = g["n"].get(u, 0.0) + r["n_total"]
    for key, g in by.items():
        units = sorted(g["n"])
        yield (
            key,
            np.array([g["x"][u] for u in units]),
            np.array([g["n"][u] for u in units]),
            g["split"],
        )


def _units(demux: Path, tsv: Path) -> dict[int, int]:
    from constellation.sequencing.samples import load_samples
    from constellation.sequencing.transcriptome.cluster.denovo.em.profiles import (
        read_sample_units,
    )

    return _unit_index(read_sample_units(tsv, load_samples(demux / "samples")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--demux-dir", default=None)
    ap.add_argument("--sample-units", default=None)
    ap.add_argument(
        "--per-sample",
        action="store_true",
        help="test each demux sample alone, not in the run's recorded units",
    )
    ap.add_argument("--null-max-effect", type=float, default=0.1)
    ap.add_argument("--site", default=None, help="TEMPLATE_ID:SITE")
    a = ap.parse_args()

    from constellation.sequencing.transcriptome.cluster.denovo.em.covariance import (
        sample_heterogeneity,
    )

    run = Path(a.run)
    sites = _sites(run)
    if a.site:
        tid, k = (int(x) for x in a.site.split(":"))
        rows = [r for r in sites.to_pylist() if r["template_id"] == tid and r["site"] == k]
        if not rows:
            raise SystemExit(f"no tested site {a.site}")
        r0 = rows[0]
        print(f"round {r0['round']} template {tid} site {k} ({r0['site_kind']}, "
              f"frame cols {r0['frame_cols']}): p {r0['p_value']:.3g}, V "
              f"{r0['effect']:.2f}, split {r0['split']}")
        for r in rows:
            print(f"  sample {r['sample_id']:3d}  {r['n_minor']:7.0f} / {r['n_total']:7.0f}")
        return 0
    alpha, min_effect, min_n, recorded = _gate(run)
    if a.sample_units and a.per_sample:
        raise SystemExit("--sample-units and --per-sample are two different groupings")
    if a.sample_units:
        if not a.demux_dir:
            raise SystemExit("--sample-units needs --demux-dir (its names are the demux's)")
        unit_of, grouping = _units(Path(a.demux_dir), Path(a.sample_units)), a.sample_units
    elif a.per_sample or not recorded:
        unit_of, grouping = None, "each sample its own unit"
    else:
        unit_of, grouping = _unit_index(recorded), "the run's recorded sample units"
    groups = list(_groups(sites, unit_of))
    print(f"{len(groups):,} tested sites, grouped by {grouping}; the run's gate: "
          f"p < {alpha:g} and V >= {min_effect:g}")
    for label, test, rho in TESTS:
        null_p, hits, agree, per_df = [], 0, 0, []
        for _key, x, n, split in groups:
            p, v, pdf, k = sample_heterogeneity(
                x, n, test=test, overdispersion=rho, min_sample_reads=min_n
            )
            if k >= 2 and v < a.null_max_effect:
                null_p.append(p)
                if np.isfinite(pdf):
                    per_df.append(pdf)
            call = k >= 2 and p < alpha and v >= min_effect
            hits += call
            agree += call and split
        null_p = np.asarray(null_p)
        cal = (
            " / ".join(f"{np.mean(null_p < t):.4f}" for t in (0.05, 0.01, 0.001))
            if null_p.size else "—"
        )
        disp = f"{np.median(per_df):.2f}" if per_df else "—"
        print(f"  {label:24s} null (V < {a.null_max_effect:g}, {null_p.size:,} sites) "
              f"p<.05/.01/.001: {cal} | splits at the gate: {hits:,} "
              f"({agree:,} the run made) | chi2/df median {disp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
