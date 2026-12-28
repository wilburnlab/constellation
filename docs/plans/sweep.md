# The sweep: matching queries against an acquisition in one pass

Status: P0–P6 built on `feat/sweep` (2026-11-03; vocabulary renamed 2026-11-04). Plumbing for a scorer
(2026-11-07, `feat/query-plumbing`): channels from one generator with abundances (a library's
predictions, or a uniform series) and top-N, MS1 at each target's own charge, the reducer's cell view
and scan context, reducers of several outputs, sweeping a scan or RT range, and the review's sweep
defects ("Plumbing for a scorer" below). The sweep read precursor-major (2026-11-09,
`feat/precursor-major-sweep`): a bundle's points also stored by isolation window, a unit of queries
read and reduced at a time with nothing shuffled, the two-pass gate (P7) inside a unit, and the match
path's sorts and nearest rule made cheaper ("Precursor-major" below); for a DIA search this replaces
the map/reduce below.

## Why

Constellation could compare spectra and extract XICs, but had no engine that matches a set of
hypotheses against a whole acquisition efficiently. The first need is purified or enriched protein
digests, tens to hundreds of peptides and increasingly DIA. For these, FDR calibration has nothing
to stand on, and the question is whether there is a clear elution peak with co-eluting precursor
isotopes and fragments. The same engine has to grow toward proteome scale.

The PI's framing (2026-11-03):
- The engine is one pass over the scans with an active set of queries.
- A query is matched in the scans inside its retention-time interval, and for fragments the
  isolation windows its precursor falls in. No interval means a global XIC.
- Fragment-index-style pruning is a way to avoid pointless work: a peptide with fewer than a couple
  of fragments is not worth scoring.
- Enumerating the species a purified protein can produce is the query generator's job, not the
  engine's.

## Vocabulary

These words have one meaning each in the sweep's code, schemas and documentation (PI, 2026-11-04).

| term | meaning |
|---|---|
| point | One stored (m/z, intensity) value of a scan, in any bundle. A *profile point* is a sample on the instrument's m/z grid; a bundle's points are whatever it stores (`bundle.point_paths`). |
| peak | A centroid, made from profile points by the instrument, Thermo's centroider or Constellation's. A peak list's points are peaks; a profile point is never called a peak. |
| query | One hypothesis being matched: a precursor (modified sequence, charge, precursor m/z) with its retention-time interval, compiled from one extraction target. |
| channel | One m/z at which a query expects signal, with what it is: in MS1 isotope k of the precursor at charge z, in MS2 a fragment ion (ion type, number, charge, loss). Counter uses the word the same way. |
| cell | One channel in one scan: an entry of a query's scans × channels table, the place a match can occur. Counter's `(S, C)` cells are the same thing. |
| (scan, query) pair | One query in one scan, standing for all its cells there; what RT and isolation eligibility is decided for (`schedule.pair_eligible`). |
| match | A cell and the point or points its rule assigns it: `nearest` gives at most one, `all` every point within tolerance, `sum` one aggregated value. |
| candidate | A (point, channel) pair within tolerance, before the rule decides; only the point-driven kernel makes them. |
| window group | The scans of one block that share an isolation window (or every MS1 scan of the block), and so the same channels. |
| channel-driven, point-driven | The two kernels, named for which list drives the loop (below). |

"Ion" appears only in mass spectrometry's own compounds (fragment ion, y ion, ion type, precursor ion)
and for counted ions (ion counts, ions per point), never as a count of expected values. The evidence
gate says peaks on purpose: it is defined on a scan's most intense centroids.

Before 2026-11-04 the code and the P0–P6 commits said *ion* for channel, *cell-major* (`kernel="cells"`)
for channel-driven, *peak-major* (`kernel="peaks"`) for point-driven and `peak_claims` for
`point_claims`; the timing table below was measured under those names. The sweep's schemas went to
version 2 with the rename.

## What it is

`constellation/massspec/sweep/`:

| Module | Holds |
|---|---|
| `queries` | `compile_queries(XIC_TARGET_TABLE, levels=…, channels=ChannelSettings(…))` → `QueryPlan`: per-query arrays (RT interval, precursor m/z, assigned scan) and `Channels` in compressed-row form, isotopes for MS1 and fragments for MS2, in output order (isotope offsets may be negative, for labelled peptides) |
| `schedule` | which queries a scan is matched against: the active set per block (RT overlap), window groups, and `pair_eligible` (exact RT and assigned scan per (scan, query) pair) |
| `kernel` | one window group against its channels, two ways: `match_by_channel` (channel-driven: `core.signal`'s kernels on padded chunks of points) and `match_by_point` (point-driven: every point looked up in the channels sorted by m/z, then the exact predicate); identical results, chosen per group by `match_group` |
| `rules` | `Nearest`, `AllWithin`, `SumWithin` |
| `evidence` | `EvidenceGate`, the map's counts (`count_evidence`) and the reduce's verdict (`decide`) |
| `claims` | points matched by more than one cell, and the claims table (`point_claims`) |
| `reduce` | `Ledger` (the scans read), `Matches`, `QueryBatch`, the `Reducer` protocol (the scoring hook), `QuerySummaryReducer` |
| `engine` | `SweepSettings`, `sweep()`, `SweepResult`; in memory, or a map/reduce on disk over scan-range shards with worker processes |
| `schemas` | the plan, ledger, match, evidence and claim hand-off schemas, and the terminal summary and claims tables |

`bundle.iter_scan_blocks` streams a bundle as blocks of whole scans (with a scan range read from row-group
statistics), and `bundle.scan_range_shards` cuts it into ranges from the footers alone.
`quant.chromatogram.extract_xic` is the XIC entry point on top: any levels, a tolerance per level, a rule,
the gate, claims, a summary and workers. `extract_xic_scan_major` (Mode A) is one level of it, and
`massspec chromatogram extract` uses it.

## Decisions

- **Scans in order outside, the match direction chosen inside.**
  - The outer loop streams scans in stored order: one sequential read, bounded memory, every hypothesis for
    a scan present together (claims now, mixture fits later), and it works for profile points.
  - Inside, a window group is matched channel-driven when its channels are fewer than `crossover` × its
    points per scan, and point-driven otherwise. `crossover` is 0.25, measured on centroids (below):
    point-driven is never slower above that, and 2–11× faster at proteome DIA scale. On profile points
    the deciding count for `nearest` is different (below). The point-driven kernel takes candidates in a
    window widened by one part per million of the tolerance and then applies the exact test, including
    `nearest_within_tolerance`'s left-neighbour tie and duplicate-m/z handling, so the two give the same
    rows bit for bit (tested on random blocks with ties, duplicates and edge points).
  - Channel-driven matching is the definition: it calls `core.signal`'s kernels as Mode A did, and the
    point-driven kernel is held to it. A new rule is written channel-driven first (a channel's tolerance
    bounds are a contiguous slice of the scan's points); a point-driven form follows only if measured
    worth it.
  - Query-major over the mass-sorted index (Mode B) stays for random access.
- **The active set per block.** It is a vectorized interval-overlap test over all queries, with no
  enter/leave events. Within a block, scans are grouped by exact (float64) isolation bounds; each group
  shares one query vector. A run-wide sort by window is not done, because it would mean re-sorting the
  run.
- **The point-driven index is per window group, not a two-level bucket layout.** The plan named
  ScribeTwo/Sage's two-level layout. Sorting each group's channels by m/z gives the same property (no per-scan
  rebuild for DIA) with exact comparisons at window edges, and its build is amortized over the block's
  visits of the window. The bucket layout stays the option if measurements show the index build
  dominating.
- **Map/reduce, not finalizing a query when it leaves the active set.** (Superseded for DIA search on
  2026-11-09, "Precursor-major" below: the reason given here, that a query's trace crosses shards "in
  any parallel scheme", holds for scan-range shards, not for DIA MS2, where a window over the whole
  gradient holds every scan a query can be matched in; the cost of the shuffle at proteome scale was
  about 16 bytes on disk per match, some 100 GB for one GPF fraction against the human proteome.)
  A global XIC never leaves; a query's trace crosses shards; claims are per scan. So shards (contiguous scan ranges cut from the
  footers) write their matches sorted by query, and the reduce takes contiguous ranges of queries sized
  by match counts. Determinism: shard and bucket boundaries depend on the data alone, sums run in m/z
  order within a scan, every sort has a total key, and workers use one torch thread. Output is
  byte-identical for any worker count, block size, shard size or kernel (tested).
- **Memory is bounded on both paths.** A map shard writes its matches (and evidence and claims) out in
  sorted runs of `run_rows` (4M by default) instead of holding the shard; a worker peaks near 3 GB. A sweep
  run in memory stops holding past `memory_rows` matches (8M) and carries on on disk: what it holds becomes
  the first run of a single shard (and is freed once written), and the rest of the scans follow, inline, in
  a temporary directory that lives as long as its result, so outputs are read part by part. `memory_rows`
  was 32M until the timing table below showed a held match costing 200–500 bytes at peak, not the 57 of
  its arrays (sorting copies them, and the reducers build their tables beside them): one process reached
  7–11 GB. The first measurement session ended when WSL's OOM killer took
  a process holding 29.4 GB, every match of 139,067 targets across the wide-window run, on a 31 GB VM;
  neither guard existed then. `scripts/bench-sweep.py time` also kills a configuration whose processes
  together pass `--max-rss-gb`. The second session ended in a host crash (Windows Kernel-Power 41) with
  each run at about 3.4 GB and no OOM, which points at the machine rather than the sweep. The timing table
  below was then run at a lighter load (at most 4 workers and 4 torch threads, 30 s between
  configurations, the 20 GB guard) and finished.
- **Isolation gating.** The test is `lower <= precursor_mz <= upper` on each scan's float64 bounds, via
  two `searchsorted` calls over the active queries sorted by precursor m/z. A scan without bounds, or a
  query without a precursor m/z, passes. Float32 window ids are for reporting only.
- **Zero-filling** uses the scans that have points at the level, as Mode A did, through the same
  schedule the map used (`QueryBatch.eligible`). The ledger also holds scans without points for a scorer
  that wants every scan.
- **Two behaviour changes from Mode A, both fixes.**
  - A target with a sequence and a charge but no precursor m/z has one computed. Mode A matched such
    targets' fragments in every window.
  - `assigned_scans_only` restricts fragments only. At MS1 it emptied the output, while the CLI said it
    was ignored there.

  Everything else is bit-identical to Mode A, held to by a frozen copy of the old implementation
  (`tests/_xic_scan_major_oracle.py`) over planted DIA, staggered-DIA and DDA runs and every option. That
  includes NaN, not null, on unmatched values and MS1 isolation bounds, and a NaN RT bound gating nothing
  (Mode A bisected on it).
- **The gate counts distinct fragment ions, not channels.** A scan's evidence for a query is the
  number of distinct (ion type, position) pairs, an ion at any charge or with any loss counting once,
  with a channel within tolerance of one of the scan's `top_peaks` most intense peaks, capped by the
  distinct peaks that matched them. Complementary b and y ions of one bond count twice: they sit at
  different m/z, so each is a match of its own (these words said "bonds" until 2026-11-07; the
  behaviour was always this). A query passes with a run of `min_consecutive`
  such scans, each with at least `min_fragments`, within `max_gap_s`. Counting runs in the map, the
  verdict in the reduce. Gated reducers see only passing queries, with their whole traces.
- **Per-level tolerances** go in the trace's schema metadata as `x.massspec.extraction_tolerance.ms<L>`
  when a trace spans levels. The unqualified key appears when one tolerance was used, so single-level
  output is unchanged, and Counter reads the MS1 key first. `extract_xic` stamps them on every output
  itself (`SweepResult.metadata`), so a trace written from a notebook carries them as the CLI's does.
- **The reduce builds only what is eligible, and its buckets are cut by what it builds.** Eligible
  (scan, query) pairs come from per-query ranges over each window group's scans in time order, never
  a queries × scans product filtered afterwards; the summary takes their counts without building
  them, and the gate builds pairs only for queries with evidence (a query without any decides the same
  on none). Buckets on disk weigh each query by its matches, plus its pairs when a gate walks them and
  every eligible cell when a reducer zero-fills (`Reducer.zero_fills`), so unmatched queries no longer
  pile into one bucket.
- **Review of the branch (2026-11-04), nine defects fixed**, each with a test that fails without it:
  the queries × scans product above (139,067 unmatched targets over 2,242 scans asked for 311M
  entries); evidence keys packed with a `max + 1` stride, which collided once isotope offsets went
  negative, so the same scans passed in separate blocks and failed in one; `query * 16 + charge`,
  which gave a charge-17 query's evidence to the next query; `n_shared_matches` counting a `sum`
  match once per point it summed; a sweep on disk of an acquisition with no points failing; the Python
  API leaving the tolerances out of its outputs, so Counter clamped to 20 ppm instead of a trace's 8;
  `--use-index` returning success while ignoring the gate, `--only-passing`, `--mz-axis`, `--claims`,
  `--summary` and `--work-dir` (now refused); `--ms1-tolerance 0` read as 20 ppm through `or` (and
  `--min-consecutive-scans 0` as 3; it is now refused, as is a negative tolerance); and
  `bench-sweep.py gate` reporting a spilled sweep's grid bucket by bucket. The gate measurements below
  are whole: every row of the grid they come from counts all 1,745 targets and 442 decoys.

## Measurements (2026-11-03, this machine: 12 cores, WSL2; inputs copied into scratch)

Runs:
- **Purified:** BSA and ¹³C/¹⁵N lysin, ion-trap DIA, 100 windows of 8 m/z, 60 min; 1,160 MS1 and 116,000
  MS2 scans, 84M peaks.
- **U2OS GPF 900–1000:** 49 windows; 1,637 MS1 and 80,213 MS2 scans, 109M peaks.
- **U2OS wide window:** 350–1200, 8 m/z; 2,242 MS1 and 237,652 MS2 scans, 294M peaks.

Targets:
- **Purified:** the UniProt BSA (P02769) and lysin (P04552) entries digested by `precursors_from_fasta`
  (trypsin, 2 missed cleavages, charges 2–4, variable Met oxidation and Cys carbamidomethylation), lysin
  as `<13C><15N>`. 1,745 targets and 442 reversed decoys; the labelled peptides have none.
- **U2OS:** the chromatogram library's precursors at their library RT, and reversed decoys
  (`scripts/bench-sweep.py targets`).

**Same rows as Mode A on real data.** On the GPF run's first 30,000 scans (38.5M peak rows), the frozen
target-by-target extractor and the sweep gave identical tables:
- MS1 and MS2, 518 targets at ±120 s;
- MS1 and MS2, 180 targets as global XICs.

**Where a sweep spends its time.** The whole GPF run, 518 targets, both levels, ±120 s, one process: 9.8 s.
- 3.5 s reading and decoding the bundle;
- 2.0 s matching;
- 1.7 s building and sorting the trace.

The old extractor took 32 s on 35 % of the run, with the whole run's table held in memory. On the
purified run, 30 BSA queries as global XICs take 4.5 s and 1 GB.

**The gate at 0.35 Da.** Pass rates, targets / reversed decoys, by evidence peaks per scan, bonds per
scan (rows) and scans in a row (columns), on the purified run:

| top peaks | bonds | 1 scan | 2 | 3 | 5 |
|---|---|---|---|---|---|
| all | 2–8 | 91 % / 87 % | same | same | same |
| 150 | 8 | 83 / 74 | 67 / 53 | 50 / 39 | 29 / 19 |
| 50 | 4 | 80 / 71 | 60 / 49 | 45 / 35 | 26 / 19 |
| 50 | 6 | 30 / 17 | 18 / 6 | 13 / 2 | 8 / 1 |
| 50 | 8 | 13 / 1 | 9 / 0 | 7 / 0 | 5 / 0 |
| 20 | 4 | 25 / 14 | 13 / 6 | 10 / 2 | 5 / 1 |
| 20 | 5 | 12 / 3 | 7 / 1 | 6 / 0 | 3 / 0 |

- **With every peak as evidence the count saturates.** About 710 peaks over about 1,300 Th put a peak
  within 0.35 Th of a given m/z nearly half the time, so most of a peptide's bonds match by chance in
  every scan. The 9 % of targets that never pass have no MS2 scan they could be matched in.
- **Most targets are digest species that are not in the sample**, so the decoy rate is the measure;
  13 % of targets against 2 % of decoys is a gate that keeps what is there.
- **The defaults are the 50 / 6 / 3 cell.** In the full sweep they pass 230 targets and 11 of 442 decoys.
  What passes is the digest's known BSA peptides, often in long runs: KVPQVSTPTLVEVSR 66 scans,
  RHPYFYAPELLYYANK 67, LGEYGFQNALIVR 40. Their carbamidomethyl-C forms pass too (the sample was
  alkylated), and so do 32 labelled lysin peptides (TPVVGDYTR, VQIIAGFDR, SWHYVEPK, YMQTHWANYMLWINK, …).
- **The purified run is one ion-trap run.** On high-resolution fragments chance matching is far lower and
  these defaults are strict; re-measure there before relying on them.
- **Cost.** The gated sweep of the 2,187 purified queries as global XICs takes 83 s and 10 GB in memory,
  because every nearest match of every query in every scan is held. Counting with one-dimensional keys
  halved it from 177 s. On disk (`workers > 1`) memory is bounded by a shard.

**Timing and memory.** Nearest rule, Mode A's tolerances, inputs on the local disk. Seconds of sweep
(compile apart), and the peak resident memory of all the run's processes together.

| run | queries | channels (MS1 + MS2) | levels, RT | matches | workers | channel-driven | point-driven | memory |
|---|---|---|---|---|---|---|---|---|
| purified | 2,187 | 155,540 | MS2, global | 51.4M | 1 | 174 | 151 | 7.4 GB |
| | | | | | 2 | 90 | 91 | 6.4 GB |
| | | | | | 4 | 83 | 63 | 11.8 GB |
| GPF 900–1000 | 1,719 | 20,628 + 119,676 | both, global | 129.5M | 1 | 394 | 360 | 7.5 GB |
| | | | | | 4 | 178 | 180 | 12.2 GB |
| GPF 900–1000 | 6,435 | 77,220 + 447,314 | both, ±120 s | 20.4M | 1 | 44 | 44 | 10.6 GB |
| | | | | | 4 | 32 | 32 | 11.7 GB |
| wide window | 139,067 | 1.67M + 6.84M | both, ±120 s | 476.2M | 4 | 545 | 541 | 15.8 GB |

- **The kernel matters less than the rows.** Point-driven was never slower, but whole sweeps move by at
  most 25 %, because matching is a minority of the time. At proteome scale the three kernel settings
  are within 3 % of each other, at 476M matches. The time follows the matches written, which is what
  the two-pass gate is for.
- **The crossover, from the kernels alone** (one group of 4 or 16 scans, random peaks, Nearest):
  point-driven is 1.0–1.5× faster from 0.25 to 1 channel per point, 1.4–2.1× at 2–4 for 0.35 Da, and
  2–11× at 2–17 for 20 ppm. Below a quarter of a channel per point channel-driven is up to 1.2× faster,
  at under 0.6 ms a group either way. `crossover` went from a guessed 4 to 0.25. With 4, `auto` had been
  choosing channel-driven on the purified run (180 s, against 151 s forced point-driven).
- **On centroids, few channels do not make channel-driven cheap.** It copies a group's scans into a
  padded matrix before searching, a pass over every point, so at 0.02–0.1 channels per point both kernels
  take 0.3–0.5 ms a group.
- **On profile points channel-driven wins for `nearest`** (2026-11-04). The purified run was acquired
  in profile; 402 of its scans (all 100 windows), read from the `.raw` both as Thermo's centroids and as
  the stored profile points, the 2,187 queries, 0.35 Da, one thread, the kernel alone:

  | points | per scan | channels per point | rule | channel-driven | point-driven |
  |---|---|---|---|---|---|
  | Thermo's centroids | 753 | 1.9 | nearest | 100 ms | 68 ms |
  | | | | all | 123 ms | 56 ms |
  | profile points | 19,500 | 0.07 | nearest | 279 ms | 677 ms |
  | | | | all | 700 ms | 667 ms |

  A profile peak spans many grid points, so about ten lie within tolerance of each channel; point-driven
  collects all ten as candidates, sorts them and `nearest` keeps one, while channel-driven's one binary
  search per cell lands on the nearest directly. `all` wants every candidate, and the two tie. `auto`
  chose right on both, but only because these profile scans sit below the crossover: for `nearest` the
  deciding count is the points within tolerance of a channel, not channels per point, and at proteome
  scale on profile points (over 0.25 channels per point) `auto` would choose point-driven, 3.9× slower at
  0.5 in a synthetic test. Point-driven also holds a group's candidates at once, where channel-driven
  works in chunks of about 2M elements. Nothing sweeps profile points yet; the choice is to be settled
  with the profile rule.
- **Workers.** Four sweep a whole run 2.0–2.8× faster than one (purified 151 → 63 s, GPF 360 → 180 s),
  and a short RT-gated sweep 1.4×. Each worker peaks near 3 GB, so four use 12–16 GB together. The CLI's
  default went from the cores up to 8 (about 25 GB) to the cores up to 4. The library default stays one
  process.
- **One process held too much.** With `memory_rows` at 32M one process reached 7–11 GB, and the
  purified run's move to disk kept the 32M matches it had held for the rest of the sweep. After both
  fixes:

  | run, one process | before | after |
  |---|---|---|
  | purified, MS2 global (`auto`) | 180 s, 7.4 GB | 125 s, 3.0 GB |
  | GPF ±120 s, both levels | 44 s, 10.6 GB (in memory) | 54 s, 3.0 GB (moves to disk at 8M) |

- **Compiling the queries took longer than sweeping them.** The 139,067 wide-window targets took
  1,677 s to compile against a 545 s sweep, nearly all of it MS1 isotope envelopes. Each peptide's
  envelope was built once per charge in `charge_range`, and each element's polynomial power (FFT
  repeated squaring) once per peptide. `peptide.envelope.neutral_envelope` + `envelope_mz` now build
  a peptide's envelope once and put it at each charge, and `core.chem.isotopes` caches each
  (element, count) power. The plan is bit-identical, NaN abundances included, on real targets (the
  purified and GPF sets, natural and with negative isotope offsets), and tests hold both to the
  uncached computation. 180 s and 1.7 GB now, 9.3×; the GPF set 92 → 9 s.

## Plumbing for a scorer (2026-11-07, `feat/query-plumbing`)

Built before any scoring, because a scorer is a reducer and would have inherited what it reads.
Scoring, FDR and retention-time calibration are the next plans.

### What a reducer gets

- **The cell view.** `QueryBatch.cells(level, fill=True, queries=None)` gives every cell a query
  could have matched: its channels in each scan it was eligible for. Each cell has one row per match,
  plus one row (`matched=False`, intensity 0) for an eligible cell with none. Rows are in output order:
  query, scan, channel, point. Stored on each row: the ledger row, the channel, the point and its m/z
  and intensity. Derived from them: the channel's theoretical m/z, abundance, identity and evidence
  key, the error signed observed − theoretical in Da and ppm, and the scan's number, time, TIC and
  injection time. `Cells.table()` is `SWEEP_CELL_TABLE`. Under the `all` rule a cell keeps every
  point it was given; the private join the trace reducer used kept only the last, and the trace
  reducer is now built on the cell view, its output unchanged byte for byte.
- **Scan context.** The ledger carries each scan's TIC and injection time from the bundle's scan
  metadata (NaN where there is none, and for a table of points).
- **Several outputs.** A reducer either declares `outputs` (name → schema) and returns a mapping, or
  keeps `name` + `schema` and returns one table. On disk each output is `reduce/<name>/`. Every output
  is held to its schema by name at reduce time: a missing or extra column is refused, naming the
  reducer. Until now a disk write bound columns by position, so two float columns returned in
  another order were written swapped. Two reducers may not share an output name.
- **The same plan on disk as in memory.** A plan on disk (a spilled sweep, or workers) was rebuilt
  from the query table alone: the targets lost every column but the query's, and `ChannelSettings`
  went back to their defaults. `QueryPlan.write` / `read` now keep the whole target table, the
  settings and the abundance source's record.
- **Part of a run.** `sweep(..., scan_range=(first, last))` or `rt_range=(t0, t1)`, inclusive. Only
  the scans read are eligible, so zero-filled traces, the gate and the summary cover them alone, and
  every output records the range (`x.massspec.sweep.scan_range`). A general feature (PI); the
  calibration pass is expected to use calibrant queries rather than a range.

### Channels: one generator, one abundance convention

- **`massspec.peptide.channels`** makes the channels for every consumer: the sweep's queries, the
  indexed extraction (Mode B), `spectra.annotate` (the browser's ladders, annotation and trace
  targets) and the consensus basis. Each used to build its own, with its own defaults. Isotopes are
  matched at MS1 and fragment ions at MS2 and above; a per-level mapping is where MS3 (reporter ions,
  say) would go. Counter keeps its own, frozen for its revision.
- **Abundance is a channel's share of its group's whole modelled distribution**, computed before any
  selection. A group is a (query, charge) for isotopes and the query for fragments. 0 means modelled and
  predicted absent; NaN means not modelled. An isotope's abundance is its share of the full envelope,
  so `n_isotopes` no longer changes it.
- **Fragment sources.** `UNMODELLED` (NaN, the default); `Uniform`, the classic equal-intensity b/y
  series of pre-Prosit scoring, with optional weights per ion type, charge and loss; and
  `library.fragment_abundance.LibraryFragments`, a predicted or empirical library's intensities:
  - joined exactly on (precursor, ion type, bond, charge, loss);
  - 0 for an ion inside the coverage the predictor recorded (`x.massspec.prediction.fragment_coverage`)
    that it did not report, NaN outside it;
  - streamed from a library directory, keeping only the precursors compiled;
  - a loss the model covers gets a channel at every bond: the model, not the loss rules, says where
    its losses are;
  - a row's m/z must be the ladder's (1e-9 relative for our own libraries, 5 ppm otherwise), and an
    intact ion inside the settings that matches no channel is refused, since the library and the query
    then describe different molecules.
- **Top-N** (`top_isotopes`, `top_fragments`) keeps a group's N most abundant channels in the group's
  own order, and never changes an abundance. The top isotopes of a heavy peptide need not include
  M+0. Top fragments need a source that ranks them, so they are refused under `UNMODELLED` or
  `Uniform` (the browser's "longest y ions first" stays a display rule in `spectra.annotate`).
- **MS1 at each target's own charge by default** (PI). `charge_range` asks for every target at each
  charge in a range, the evidence for an analyte across its charges, which is what Counter wants. The
  old default, (1, 4) for every target, replaced a target's own charge: a 5+ precursor had no MS1 at
  5+, and a peptide's 2+ and 3+ precursors shared their channels. A target with no charge falls back
  to 1–4.
- **Times on a model's clock.** `XIC_TARGET_TABLE` v3 carries `rt_library` and `rt_scale`.
  `rt_center` is set only on the run's own clock (`observed`, or unstated), and an `rt_window` around
  model-scale times is refused until calibration lands.

### Defects fixed (from the 2026-11-06 review)

The plan on disk and outputs by name (above); NaN retention times (one scan without a time made a
block's bounds NaN and left every query of its level inactive for the block; now `nanmin` / `nanmax`,
and a scan without a time is never eligible); an empty isotope selection or a fragment charge ceiling
below 1 refused at `ChannelSettings`; a table of points too large for memory refused ("write it as a
bundle"); the gate's wording (it counts distinct fragment ions, not bonds; above); and the two costs
below.

### Measurements

- **Compiling queries is vectorized.** Distinct sequences are parsed once, envelopes and ladders
  built once, and nothing is done per target in Python. Envelopes come many at a time from one
  Fourier transform (`core.chem.isotopes.isotope_distributions`), with masses identical to the
  single-peptide function's to the bit: Python 3.12's `sum` is compensated, and the batched mass
  repeats that sum. On 209,952 targets of 1,000 human proteins (`bench-sweep.py compile`):

  | Levels | Before | After |
  |---|---|---|
  | MS1 | 174 s | 4.8 s |
  | MS2 | 8.9 s | 7.4 s |
  | both | — | 9.4 s |

- **The reduce reads its own row groups.** Every bucket of a sweep on disk decoded whole 2¹⁸-row
  groups of every sorted run, growing with the square of the matches. Runs are now written in
  groups of `run_row_group_rows` (2¹⁵), and a bucket reads only the groups whose query statistics
  overlap it. On a test sweep of 7 runs and 6 buckets, 1.1× the matches are decoded, against 5.8×.
- **Eligibility is indexed once.** Grouping scans by isolation window at every call was windows ×
  scans, quadratic on DDA. A `WindowIndex` is built once per ledger and level, and eligibility is one
  vectorized search over it with exact integer keys. On a 100,000-scan DDA ledger, 5.5 s a call
  becomes 0.35 s (0.17 s once built), with the same pairs.
- **Real data: the full ladder against the top 10 predicted fragments.** The purified BSA/lysin run
  (bovine serum albumin and *Haliotis* egg lysin; CID, ion trap, 0.35 Da) against its search space as JChronologer predicts it: 3,512 precursors,
  1,756 targets and as many interior-reversed decoys. `chromatogram extract --level 2 --gate`, 4 workers:

  | Channels | Sweep | Trace | Default gate (50 peaks / 6 ions / 3 scans) |
  |---|---|---|---|
  | full b/y ladder, fragment charge ≤ 2 | 237 s | 83.1M rows, 3.2 GB | 231 targets, 34 decoys |
  | top 10 predicted (`--fragment-abundance library --top-fragments 10`), charge ≤ 3 | 60 s | 17.7M rows, 676 MB | 96 targets, 0 decoys |

  Every query the top-10 gate passed, the ladder's passed too. The top-10 output is the same bytes from
  one process as from 4 workers, and the same tables, value for value, as a sweep held wholly in
  memory (whose file differs in its row groups alone).

  Both levels (`--level both`, top 10) took 62 s, adding 9.45M MS1 matches to the 17.7M of MS2, with
  the same verdicts (the gate reads MS2); each target's MS1 sat at its own charge, one M+0 channel per
  target at its precursor m/z.

  The gate grid (`bench-sweep.py gate`, targets / decoys passing, of 1,756 each; 1,589 of each are
  eligible in some MS2 scan):

  | Gate (top peaks / ions / scans) | Full ladder | Top 10 |
  |---|---|---|
  | 50 / 6 / 3 (the default) | 231 / 34 | 96 / 0 |
  | 50 / 8 / 2 | 161 / 2 | 47 / 0 |
  | 50 / 6 / 2 | 306 / 71 | 118 / 0 |
  | 50 / 5 / 3 | 374 / 171 | 137 / 0 |
  | 50 / 5 / 2 | 533 / 354 | 161 / 0 |
  | 50 / 4 / 3 | 804 / 685 | 177 / 10 |
  | 50 / 4 / 2 | 1,057 / 974 | 230 / 25 |
  | 150 / 6 / 3 | 1,471 / 1,424 | 201 / 9 |
  | 150 / 5 / 3 | 1,574 / 1,568 | 318 / 76 |
  | 150 / 6 / 1 | 1,589 / 1,587 | 404 / 140 |
  | 20 / 6 / 2 | 88 / 1 | 47 / 0 |
  | 20 / 5 / 3 | 101 / 4 | 51 / 0 |
  | 20 / 4 / 3 | 171 / 34 | 89 / 1 |
  | 20 / 3 / 3 | 458 / 304 | 140 / 6 |

  With no peak cap every target and decoy passes the ladder's gate, and nearly every one the top 10's.

  Ranking the ions by the prediction separates targets from decoys at least as well as the whole
  ladder, at a quarter of the sweep's time and a fifth of its trace. But six of ten is a stricter bar
  than six of a ladder: the default gate passes 96 targets under top 10 against 231. At two decoys or
  fewer, top 10 at 50 / 5 / 2 passes as many targets (161, none of the decoys) as the ladder does at
  its best (50 / 8 / 2, 161 and 2). Targets less decoys, the estimate of the true passes, is best
  under top 10 at 150 / 6 / 1 (264, against the ladder's best 235 at 50 / 6 / 1–2). The defaults are
  unchanged: this is one run of a two-protein sample, the gate is a pre-filter whose job (P7) is to be
  settled on a complex sample, and the fragment charge ceilings differ between the two columns. Under
  top 10, five ions is the place to start.

## Precursor-major (2026-11-09, `feat/precursor-major-sweep`)

Why: at proteome scale with no retention-time window, three quarters of a GPF run's cells hold a
peak within 0.35 Th, so the scan-major sweep's map wrote every one of them (6.5 billion matches for one
GPF fraction against the human proteome: about 104 GB and an estimated 2.8 h), and its workers held
10.5–11 GB. A DIA query is only matched in scans of the windows holding its precursor, so read by
window the trace crosses nothing, and a unit of queries can be read, matched and reduced in one task,
writing the reducers' rows only (EncyclopeDIA's design). A scratch prototype of that (dense traces by
`bincount`, a stand-in scorer) ran the GPF fraction in 7.3 min and 16 MB.

**The layout** (`massspec.precursor_major`; named to pair with scan-major, PI). The same points again,
ordered by the precursor m/z each can be evidence for: `precursor_major/ms<L>/part-RRRRR.parquet` (L ≥ 2:
`lower`, `scan`, `mz`, `intensity`, sorted by the scan's isolation lower bound, so a scan's points stay
together in stored order) and `ms1/part-RRRRR.parquet` (`mz`, `intensity`, `scan`, `point`, sorted by
m/z), one file per peak part, so no DIA/DDA scheme is decided; `scans.parquet` (every scan's point
count); a stage key over a digest of every byte of the peak parts and the scan metadata. A copy, not
an index into `peaks/`: Parquet reads pages, and every row group of `peaks/` holds every window.
One build writes it (`build_precursor_major`, one process per peak part at a time): `convert` runs it as
its last step, on by default (`--no-precursor-major` to skip, as `--no-profile` skips the profile), and
`centroid`, the spectra-file import and `massspec precursor-major BUNDLE` run the same build. It was first
written by convert's range workers as they read; built afterwards it is as fast and holds far less
(measurements below; PI, 2026-11-09).

**The sweep** (`sweep(..., layout='precursor_major')`, `sweep.precursor_major`). A unit is a run of
queries in (precursor m/z, query) order: whole window segments while its cells stay within
`unit_cells` (or the plan's over 16, so a small plan is still spread) and its windows within 4M points,
a segment over the budget cut by cells. It reads every scan any of its queries is eligible in (their
windows, inclusive; unbounded scans; every scan for a query without a precursor m/z) and at MS1 each
isotope channel's m/z ± its tolerance and the m/z axis's largest correction, so where units are cut
never changes what a query is matched against. Its blocks span at most half its queries' typical RT
window. Inside, batches in m/z order (`batch_cells`) run the scan-major sweep's own `_map_block`,
`_batch` and `_reduce` on a plan taken for the batch (`QueryPlan.take`, numbering queries as in the
whole plan), one part per unit and output. With every reducer gated the batch decides the gate first
and matches only what it passed (`gate_first`, P7's intent). Refused: claims (a point is claimed across
units), the gate's MS1 isotope evidence (a unit reads a slice of each MS1 scan), a table of points.

**Held to scan-major.** For every query the same rows, bit for bit: 41 synthetic cases (DIA, staggered,
DDA; both levels; every rule; RT windows, ppm and Da, the gate, ranges, a 0.3 Th m/z correction,
windows overlapping by 1 Th, a precursor on a bound, scans without bounds, queries without a precursor
m/z, tiny units and batches, two workers) and the XIC parity oracle (72 more). On real data:
the GPF fraction with the chromatogram library's 7,540 targets and decoys at ±120 s, both levels,
0.35 Da: the same 36,052,672 zero-filled trace rows and the same summaries (precursor-major 21.6 s and
23.0 s against 13.8–24.7 s and 24.2 s scan-major on 4 workers; it took 65.7 s before units were spread
and blocks bounded in time); the wide-window run with the library's 152,895 targets and decoys, the
same way: the same summaries (418M MS2 matches; precursor-major 103 s against 172 s) and the same
33,716,272 trace rows for 10,000 of them; the full human space on a 2-minute slice of the GPF run (526k
queries, 105M matches): the same summaries.

**Measured** (this machine, 12 logical cores, WSL2; scratch inputs):

| | before | now |
|---|---|---|
| GPF 900–1000 × full human space (526,013 queries, top 10, 0.35 Th, no RT window, MS2, summary) | scan-major estimate ≈ 2.8 h, ≈ 104 GB of matches | 21.7 min on 4 workers, 7.6 GB peak, 27 MB written; 6,490,106,805 matches (the cells holding a peak, as counted independently); 0.61 µs per cell per worker |
| One unit of that (a 2-minute slice, 105M matches, one process) | 108 s | 42 s: the five-key match sort (57 %) became one combined-key sort (`order_by`), and the point-driven nearest no longer sorts its candidates |
| Scan-major map on the same slice, 4 workers | 10.5–11 GB per worker | 2.3 GB per worker (flushed per window group, runs capped at `run_rows`) |
| `convert`, GPF / wide-window, 8 workers (two rounds, alternated) | 28–29 s / 60–67 s, 8.6–8.9 / 10.9–11.2 GB | with the layout (the same size as `peaks/`): built afterwards 45–46 s / 101–105 s at 8.5 / 11.0 GB; written by the range workers as they read (first version) 41–43 s / 94–96 s at 10.4–10.6 / 16.8–17.7 GB; byte-identical |
| The layout built afterwards, 4 workers | `mz_index`: 2 / 12 min | 11 s / about 30 s |
| Compile of the GPF prediction (526k targets, MS2 top 10) | 76 s (chunked by hand; the compile itself aborted on unpredicted precursors) | 72 s, 3.9 GB from an unsorted file; 56 s, 2.9 GB from one sorted by precursor |
| Prediction of the GPF library (JChronologer, 4 threads) | 300 s, 7.9 GB | 332 s, 4.8 GB; the same predictions bit for bit, written sorted by precursor |

The prototype's 7.3 min had a lighter workload (no RT test, the sum rule, no explicit match rows); the
remaining factor of three is the long-format match rows and their sort, which a dense kernel and view
for the scorer would avoid (deferred to the scorer, which decides their shape; PI). Not run: the
wide-window run against the full space unscheduled (about 177B cells, estimated 45–60 min on 4–8
workers) and the full space predicted (9.56M precursors, about 100 min at 4 threads), both beyond this
machine's run budget; nothing measured suggests either would not fit in memory.

**Review by Codex (2026-11-09).** Five defects, each fixed with a test that fails on the code before:
a precursor-major sweep's workers kept what they read by bundle, range and the literal `mz_axis`, so a
second sweep in the same process with `latest` used an older curve and named the newer one (now kept
for one sweep, with the curve and layout the parent resolved); the layout's key hashed each peak part's
size and footer, which two values swapped inside a page keep (now xxh3-128 of every byte, about 1 s for
the wide-window run's 2 GB); a scan missing only its upper isolation bound kept a finite `lower`, so its
points were never read for the queries the sweep holds it eligible for (layout version 2: either bound
missing is unbounded); a library's annotation tolerance recorded as `da` was read as ppm; and a plan
taken from another lost its query numbers on disk (`source_query` on `SWEEP_QUERY_TABLE`).

## Pre-scoring fixes and the dense view (2026-11-10, `fix/pre-scoring`)

The review of 2026-11-09 ([../reviews/pre-scoring-2026-11-09.md](../reviews/pre-scoring-2026-11-09.md))
found 25 defects on the path a scorer reads. All are fixed or refused here, one commit per phase, each
with a test that fails on the code before. The plan was the PI's, 2026-11-10; trace operations
(smoothing, peaks, boundaries) wait for a scorer session of their own.

**What a reducer gets**
- **Bounded in memory (E3).** An in-memory sweep tests `memory_rows` after every window group, on
  everything it holds (matches, evidence, claims), and carries on on disk from the next window group;
  it used to test after a whole block, on matches only (942 held at a limit of 100). Its reduce is
  bucketed by `_reduce_weights` and `reduce_rows`, as on disk, where it handed the whole plan to one
  call (1,962,000 cells against the disk path's largest, 48,000). Outputs are the one call's, row for
  row, and stay held: the review had also suggested spilling on the weights, but `table()` loads an
  output whole anyway, so that spill would cost disk time and save nothing. `zero_fills` now means
  "builds every eligible cell" (the dense view's reducers declare it).
- **Where it spills.** `spill_dir=` on `sweep()` and `extract_xic()`; the CLI spills beside its outputs.
  A spill is refused first if its estimated size does not fit the directory.
- **A directory per sweep (E1).** Each sweep writes `work_dir/sweep-<id>/` (`SweepResult.work`), so a
  later sweep into one `work_dir` no longer rewrites an earlier result's parts.
- **Claims on disk (D2).** Claims are written for whole blocks only (a block's window groups
  interleave scan numbers), so runs follow in scan order, are made into the table one at a time, and the
  on-disk `point_claims` is the in-memory table under any run size. (Sorting a shard's claims as one,
  the first fix, held them all at once, which a spilled sweep's single shard made unbounded; Codex.)
- **The ledger's scan context (E2).** Each scan's acquired m/z range and its parent scan one level down
  (`acquisition_structure.parent_scans`, the browser's rule too: the recorded master scan, else the last
  scan of the level below, at the same FAIMS voltage); `SWEEP_SCAN_TABLE`, sweep schemas v6. A cell
  whose channel lies outside its scan's range is not zero-filled, since it was never measured (PI: left
  out, not flagged). A matched cell is always kept. XIC trace schema v2; the frozen oracle's output is
  held to the rule in the tests (`drop_unacquired`), not edited.
- **Refused.** A run of several FAIMS compensation voltages (A1; PI: refuse for now). Keying windows by
  voltage alone would not fix the gate, because a query stays eligible at both and its evidence runs
  interleave. Also refused: a run of multiplexed (MSX) isolation (A4), and an m/z curve at a level whose
  branch is undetermined (A5).

**The dense view (`sweep.dense`, `QueryBatch.dense(level)`)**
- **Layout.** A batch's cells at one level as padded `[queries, scans, channels]` torch tensors:
  intensity, signed m/z error, `matched` and `acquired` (exactly the cells `cells()` gives).
- **Per slot:** row, scan, time, TIC, injection time, isolation window and parent row; padding is
  marked by `slot_valid`.
- **Per channel:** m/z, abundance and identity; padding is marked by `channel_valid`.
- **One scan axis per level** (PI: per-level axes with interpolation along RT, not one cycle axis).
  `Dense.parent_slots` finds each MS2 slot's parent on the query's MS1 axis.
- **Built from the matches and the eligible pairs**, not the long cells. A 600-query synthetic batch
  (15.8M padded cells) builds in 0.34 s, where its cell view takes 2.1 s.
- **Chunked.** `dense_chunks` cuts a batch under a cell budget.
- **One value per cell.** The `all` rule is refused.
- **Not yet:** the dense match kernel, which would write matches straight into tensors.

**Precursor-major reads**
- **A3.** A scan without isolation bounds is read by its own row groups, and no longer widens the range
  of lower bounds read. One-window units decoded 9.8× the layout's rows and now decode 1.5× (that
  scan's rows, which every unit needs).
- **E4 and E5.** The units a segment is cut into, and those of queries without a precursor m/z, read
  the same points at MS2 and above. They are now one task, its fragment levels read once, halved only
  to give every worker work; each unit still writes its own parts, and reads its own MS1, which is read
  by m/z (an MS1-only plan is one segment, and a group read of it held every unit's slices; Codex).
- **E6.** A block cut by time holds at least `MIN_BLOCK_POINTS` (2^16) points. The one-second floor
  held one scan of a window a block, and ±0.4 s windows ran 8× slower than scan-major; they are now at
  parity.

**Elsewhere**
- **Search space (B1–B7).** Resume keyed by `SEARCH_SPACE_LAYOUT`, the vocabulary's SHA-256 and the
  id scheme, not `__version__`. Peptide-level decoys on decoy proteins (`DECOY_<accession>`), so
  `subset_proteins` keeps a decoy whose target was filtered. A variable modification replaces a fixed
  one on its site (PI). `reverse-c-fixed` keeps a ringed first residue. A `:max=` limit per rule. A
  second set of an unseeded decoy method is refused, and protein-level decoys are counted as decoys.
  `<D>` and `<2H>` share one key. The scheme keeps its name, `content-v1`: no id written here changes,
  and the name is in the EncyclopeDIA workflow's stage keys.
- **Targets (C1–C4).** PSM targets keep `is_decoy`, `decoy_set` and `precursor_id`, and are of one
  run. Quantity targets are of one run and keep their windows. A target without fragment candidates
  asks the library for nothing. An ion named twice in a library takes its most intense row. The
  EncyclopeDIA projection keeps one row per stored peak, as round-tripping needs, and the MSP reader
  already gave isotope peaks no ion key.
- **Conversion (A2, A6).** The layout writer writes what it holds past `MAX_HELD_POINTS` (2^23), at a
  scan's end, as files of their own. A 30M-point part peaked at 3.4 GB and took 11.7 s; it now peaks
  at 1.6 GB and takes 6.4 s. `scan_range_shards` copes with an empty last part.
- **S1.** `l1_normalize` follows the losses module's masking rule.

**Measured on RF30.** Stellar DIA: 100 windows of 8 Th, 280M points, 234,000 MS2 scans, no recorded
master scan. A copy of the bundle in scratch, with its layout built in 66 s on 4 workers. The plan was
3,000 JChronologer-predicted precursors of 100 human proteins (targets and decoys): MS1 + MS2 top 10,
no RT window, 0.35 Da, with a query summary and a dense probe that held each process's first batch to
the cell view, 2.2M cells in the in-memory run.

| Path | Time | Peak RSS | Outputs |
|---|---|---|---|
| In memory (one worker, no `work_dir`; spilled past 8M rows, as it should) | 146 s | 2.6 GB | — |
| Scan-major on disk, 4 workers | 92 s | 1.8 GB (largest process) | identical to in memory |
| Precursor-major, 4 workers | 66 s | 1.6 GB (largest process) | identical to in memory |

- **Parent links.** Every one of the 7,015,320 MS2 slots found its parent on its query's MS1 axis.
- **Lags.** The parent comes 0.022 to 10.27 s earlier: cycles run 2.46 s median and up to 10.29 s,
  since the method allows 100 ms of injection a scan.
- **Matched cells.** 79% of the 62.6M acquired MS2 cells were matched at 0.35 Da.

**Left open**
- **Residue case: settled the same day.** The spec says "ProForma is case insensitive" (2.0 and 2.1;
  2.1 excepts CV names, written as the CV writes them but looked up in any case, and element symbols).
  Read as written, `pepTIDEK` parsed and then failed every mass, `[unimod:21]` and `[phospho]` were
  unknown modifications, and `<[Carbamidomethyl]@c>` modified nothing (57 Da light, silently). The
  parser now holds residues, residue locations, CV prefixes and group labels in one spelling,
  `ModVocab.get` finds a name in any case unless two clash (UNIMOD has none), and the id key upper-cases
  a hand-built `Peptidoform`. No producer here wrote another case, so no id on disk changes.
- **MS3 and MSX** are tested on fakes only, since no such file is on this machine.

## The second review's fixes, the peak layer and scorer v1 (2026-11-11, `feat/kl-scorer`)

The second pre-scoring review ([../reviews/pre-scoring-2026-11-10.md](../reviews/pre-scoring-2026-11-10.md))
found about 40 defects; every one is fixed except S3 (Counter's censored term: Counter is revised on
its own), each with a test that fails on the code before (the review's §9 lists where). Then §8's
steps 2 and 3, with scorer v1 redefined by the PI as a KL trace over MS2 whose peaks a picker finds.

**What changed under a reducer.**
- The dense view: `Dense.observed()` (NaN where not acquired), `point_index`, `overlap_group`,
  `n_slots`, why a slot has no parent (`parent_slots(reasons=True)`) and the MS1 slots either side
  (`brackets`), injection times imputed from the TIC (`iit_imputed`), each scan's floor and
  centroider, and whether its range is known; a 74 % duplicate check gone, per-call sorting cached.
- Ledger and schemas: an empty scan read is a slot of zeros (XIC trace v3, sweep schemas v7);
  outputs of an in-memory sweep spill past `memory_rows`; claims are bounded runs merged in scan
  order; the spill estimate scales by cells; a failed sweep stops its workers and removes its
  directory; `mz_axis='latest'` is resolved once.
- Scan context: several scan ranges, MS2 ranges of an imported `.dia` from its method text (the
  imported GPF run now gives the converted run's cells exactly), scan metadata v5's
  `intensity_floor` / `scan_windows`, validated parents, one test of unsupported runs.
- Queries: decoy PSMs with content ids and a guard against decoys without fragments; top-N among the
  acquirable ions (`compile_queries(acquired_ranges=)`, on by default in `extract`);
  `ChannelSettings.for_scoring()`; heavy atoms out of the MS1 envelope.

**The peak layer** (`core.signal`; [peak-detection.md](peak-detection.md)): masked, batched smoothing
(an exact masked Savitzky–Golay), baselines, noise, a multi-trace consensus and range tables, and
`core.signal.peaks`: detectors (`LocalMaxima`, which is `find_peaks` batched; `MatchedFilter`;
`RobustZ`), boundary rules, refiners and a `PeakPicker` of interchangeable, registered stages with a
provenance key; `core.optim.batched_least_squares` and `core.stats.peaks.PEAK_FORMS` for shape fits.

**Scorer v1** (`massspec.search.score`, `KlScorer`, `score_acquisition`): KL(observed fragment shares
‖ library shares) at every MS2 slot, `exp(−KL)` as the trace, peaks by `PeakPicker`, bounded on the
k-th largest intensity over share; `CANDIDATE_TABLE` / `CANDIDATE_FRAGMENT_TABLE`. The score is the
negative KL at the apex on the picker's smoothed trace.

**Defaults from the GPF bench** (`scripts/bench-scorer-v1.py`; the review's subsets: 1,200 of
EncyclopeDIA's 1 % identifications in the 900–1000 fraction, 300 other targets, 1,500 decoys sampled
by charge and m/z; library top 10, 0.35 Da, precursor-major, 4 workers). One factor at a time from a
base, with and without the calibrated RT window (26 runs): a sliding sum over slots hurt (AUC 0.80 →
0.72 at ±1), as did `−KL` against `exp(−KL)`; `min_observed` 2–4 changed little; a Gaussian
smoother (σ = 1 slot) placed apexes best, Savitzky–Golay rang on flat-topped stretches; the
matched-filter and robust-z detectors ranked candidates by response or z and chose the wrong peak
without an RT window (median apex error 480–560 s); walk-out boundaries beat a height fraction; and
the KL on the smoothed trace separated better than the raw KL in every setting, so it is the score.
Final settings, with `for_scoring()` channels and top-N among acquired ions:

| | No RT window | Calibrated window (±234.5 s) |
|---|---|---|
| AUC, found targets vs decoys (score) | 0.848 | 0.890 |
| Found targets' apex within 30 s of EncyclopeDIA's (median) | 84.1 % (3.1 s) | 81.1 % (3.2 s) |
| Apex inside EncyclopeDIA's boundaries | 74.6 % | 71.8 % |
| Crude target–decoy count at 1 % / 5 % | 339 / 523 | 413 / 731 |
| Wall, largest process | 78.5 s, 1.70 GB | 20.6 s, 0.89 GB |

Against the review's toy scorer (smoothed cosine, co-elution, a combined score) on the same subsets:
its AUCs were higher (0.877 / 0.915) and its apexes closer (91 % within 30 s), but it found 0 / 91 and
202 / 414 at 1 % / 5%; this finds several times that, without a window too. The counts are sampling,
not FDR: most targets are EncyclopeDIA's own, and the decoys a sample. The apex misses are a
different peak chosen, not a misplaced one: the KL is blind to intensity, so a clean match on a
peak's tail or a neighbour's can win (planted runs show it for two peptides that share most
fragments). Co-elution (`n_coeluting`, AUC 0.87–0.89) is the strongest single column; combining
columns is the rescoring step.

## The scan's header in the ledger (2026-12-24, `feat/ladder-scan-description`)

The first item of the ladder-evidence plan (`docs/plans/ladder-evidence.md` §1.1, PR #130). The
ledger and `SWEEP_SCAN_TABLE` (sweep schemas v8) now carry what scan metadata already held about
each scan's header: `analyzer`, `activation_type`, `collision_energy`, `precursor_mz`,
`precursor_charge` and `monoisotopic_mz_override` (`Ledger.monoisotopic_mz`), all nullable. Strings
are held as codes into sorted vocabularies, as the centroider was (`reduce.encode_strings`, now
shared by the three).

- `Ledger.fragmentation_modes()` keys each MS2+ scan by (analyzer, activation, collision energy
  rounded half up): a ladder model is fitted per mode. A scan missing any of the three has none
  (-1), as does every MS1 scan.
- `Ledger.one_analyzer(level, where)` refuses a level measured with several analyzers, or where
  only some scans say which. It is a helper for E's entry point, not a refusal in the sweep, so
  every sweep that ran before still runs; keying tolerances by analyzer is GE-3.
- `precursor_mz` is what the bundle stores: the instrument's monoisotopic m/z where it assigned
  one, otherwise the isolation target. The assignment alone is `monoisotopic_mz`, NaN where none
  was made, so a flag judged against the instrument's assignment is unknown there, not false. An
  imported `.dia` records the target and no analyzer, activation or energy: no scan of it has a
  mode or an assignment.
- A DIA window isolates every precursor in it, so its header's charge is not a precursor's (PI): a
  surveyed Orbitrap DIA run records charge 3 on every MS2 scan, the method's default charge state
  (the one it turns NCE into an energy at). Whether a header assigns its precursor is decided scan
  by scan, since Codex's review of 2026-12-24 (A3, in PR #132's record
  `docs/reviews/ladder-isolation-envelope-2026-12-24.md`). Until then the ledger withheld every
  charge and monoisotopic m/z of a run the acquisition test called DIA. That test takes ten visits
  per window, so a planted DIA run kept its default charge at 9 cycles and lost it at 10, and a
  targeted run could lose real assignments.
  - Scan metadata v6 records each scan's `dependent`: the scan event's `Dependent` flag, or else its
    filter string's `d` token. A surveyed DDA run had `On` and `d` on every MS2 scan; RF30 (DIA) had
    `Off` and no `d`. Thermo writes the token only when the flag is on.
  - The ledger (sweep schemas v9) keeps the header's charge and monoisotopic m/z as recorded, with
    `dependent` per scan: from the column, or for a bundle from before v6 from its filter strings,
    or -1 where nothing says (an imported `.dia`).
  - `Ledger.assignment()` gives 1 where the instrument assigned the precursor (a data-dependent
    scan recording a charge or a monoisotopic m/z); -1 where the header records one and nothing says
    whether the scan was data-dependent (an assignment that may or may not be); and 0 otherwise: a
    scan the method fixed, or a header recording neither, whatever is known of the scan, since there
    is then nothing to compare. An imported `.dia` records neither, so its scans are 0 with
    `dependent` -1. `assigned_charge()` and `assigned_monoisotopic_mz()` hold the values where it is
    1. The header flag (below, after §1.2) is unknown wherever `dependent` is not 1, and compares a
    data-dependent scan without an assignment by the m/z it isolated.
  - A targeted scan (tMS2, PRM) is not data-dependent: its charge is the inclusion list's, which the
    method fixed. It is kept, and `assignment()` gives 0.
  - The filter-string fallback reads the `d` / `!d` token among a Thermo filter's flags (an
    analyzer first, the token before the scan's level) and nothing else of the filter, so a filter
    malformed elsewhere still answers and a string that is not a Thermo filter says nothing (Codex's
    re-review of #133, findings 2 and 3; the filter parser no longer raises on an energy cut short).
  - Tests: DIA runs of 8–20 cycles give the same answer, a repeatedly targeted run keeps its
    assignments, a slice of a run gives what the whole run gives, bundles from before v6 read
    their filter strings (a malformed one included), and `assignment()`'s truth table.
- The isolation bounds are the window isolated, `target + offset ± width / 2`, with the scan
  event's width and Thermo's isolation offset (a reader test with a nonzero offset). Two real DIA
  runs surveyed (an Orbitrap run of 112,632 scans, a Stellar run of 236,340) had every offset 0
  and every window centred on `precursor_mz`; no run with a nonzero offset was at hand.

## Isolation by the isotope envelope (2026-12-24, `feat/ladder-isolation-envelope`)

§1.2 of [ladder-evidence.md](ladder-evidence.md). A query used to be MS2-eligible only when its
precursor m/z (M0) was inside a scan's isolation window, so a DDA scan triggered on M+1 or M+2, whose
window can leave M0 out, was never looked at. Now a query is eligible in a scan when any isotope of its
envelope with a share of at least ε (10⁻³) is transmitted, for every sweep (PI, 2026-12-24: XIC
extraction and scorer v1 included, not a setting the ladder scorer turns on).

**One rule (`sweep.isolation`).**
- `Isolation(transmission=Rectangle(), epsilon=1e-3, tail=1e-6, envelope="isotopes")`. The
  transmission filter is a registered stage (`TRANSMISSION_FILTERS`, `make_filter`): `support(lower,
  upper)` is the m/z range it can transmit, `weight(lower, upper, mz)` the share it transmits there. The
  rectangle (inclusive bounds) is the only one; a smooth edge is left to the Counter (§4 of the plan).
- `IsolationEnvelope`: each query's isotopes from M0 until the cumulative share reaches 1 − tail,
  ragged. `truncated` records the share beyond the last, and nothing is dropped silently. Built from
  `peptide.envelope.neutral_envelopes` and placed at `precursor_mz + (M_k − M_0)/z`, so the plan's
  precursor m/z is M0 whatever gave it. A query with a precursor m/z but no peptide or charge has M0
  alone (share 1, `modelled` false). One without a precursor m/z has none, and is in every bounded
  window, as before. Rows that need more than 40 isotopes are computed again, twice as wide.
- `window_pairs(lower, upper, points, queries, isolation)` is the one eligibility function: the
  isotopes above ε as points sorted by m/z, a `searchsorted` per window over the filter's support, each
  query taken once. A window without bounds holds every query. `iter_window_pairs` cuts it into blocks
  of windows; `windows_per_query` counts (window, isotope) hits, the cost of building the pairs.
- Its callers, which are everything that decides eligibility: the map's window groups
  (`schedule.isolation_groups`), replay (`schedule.eligible_pairs`, `reduce._eligible_ranges`),
  counting and sizing (`reduce._windows_per_query`), the spill estimate (each query counted once per
  window whose support overlaps its isotopes' extent), precursor-major's choice of windows and its
  unit sizing, and the acquired m/z range a fragment channel is made within (`compile_queries`'
  `acquired_ranges`).
- **Transmission reaches reducers.** `QueryBatch.transmission(level)` gives, per eligible (query,
  scan), the weight T_k of each isotope of the envelope and the transmitted share S = Σ p_k T_k, over
  the whole envelope (ε decides which scans are looked at; it removes no probability). A window
  without bounds transmits everything, S = 1 − truncated. `Dense` carries `envelope_mz` and
  `envelope_share` `[Q, K]`, `transmission` `[Q, S, K]` and `transmitted_share` `[Q, S]` at MS2.
- **`envelope="monoisotopic"`** is M0 alone with share 1, the gate as it was. It is kept so that what
  was measured under it can still be compared: the frozen XIC oracle (`tests/_xic_scan_major_oracle.py`,
  not edited) gates on M0, and the parity suite now has a case where an envelope crosses a window edge.
  Under the M0 gate that case is the oracle's trace bit for bit, and under the default it adds the
  window above. The planted runs never split an envelope across an edge, so on them the two rules give
  the same rows, and parity alone had not been testing the change.

**A departure from the plan.** The plan names the filter "in the settings and the stage key". It lives
on the `QueryPlan` instead (`plan.isolation`, written with the plan's channel metadata, and
`isolation.parquet` beside the plan when there is an envelope), because `compile_queries` needs it:
the acquired-range restriction asks which windows a query is eligible in before any sweep has
settings. `extract_xic`, `extract_xic_scan_major` and `score_acquisition` take `isolation=`, and the
scorer's key records it.

**Tests** (`tests/test_massspec_sweep_isolation.py`): the envelope to 1 − tail, a bare m/z and no m/z,
the widening, the same envelope by chunk, on disk and taken; the filter registry and the M0 option; the
M+2-triggered window (T = (0, 1, 1, 1, 0, …), S = p₁ + p₂ + p₃); a window holding M0 alone (S = p₀); ε
on both sides; a heavy peptide eligible only through M+3; a brute-force oracle against replay,
counting, the dense axis and the map, zero-hit scans included and the M0 pairs a strict subset;
identical rows across layouts and worker counts; the dense view's transmission against the long form.

**The cost, on RF30.** The bundle copied to scratch, its precursor-major layout built (2 min); 3,000
targets and decoys of 100 human proteins from the search space at charges 2–3, MS2 only, every b/y
channel (no library, so no top-N), 0.35 Da, a query summary, 4 workers, each configuration in a fresh
process. Main is `e6c78f0` run from a worktree.

| Code | Gate | Eligible (query, scan) | Scan-major | Precursor-major | Largest process |
|---|---|---|---|---|---|
| main | M0 | 7,015,320 | 182 s | 113 s | 1.9 / 1.7 GB |
| this branch | `monoisotopic` | 7,015,320 | 190 s | 109 s | 1.9 / 1.7 GB |
| this branch | isotopes, ε = 10⁻³ (default) | 9,130,680 (+30 %) | 274 s (+51 %) | 159 s (+41 %) | 1.9 / 2.0 GB |

- **The machinery costs nothing.** The M0 option gives main's pairs exactly, in main's time.
- **What costs is the pairs the rule adds.** RF30's windows are 8 Th, abutting, and a 2+ precursor's
  isotopes above 10⁻³ span about 2 Th, so 902 of the 3,000 queries sit in two windows. At ε = 10⁻²,
  0.05 and 0.2 that would be 657, 490 and 202 (8.56M, 8.17M and 7.49M pairs, counted with
  `window_pairs` on the run's windows; the count at 10⁻³ is the sweep's own). ε stays at the plan's
  10⁻³ until the scorer says what the extra windows are worth.
- **Fragment channels** went from 141,111 to 141,095. A query whose M0 lies in no window had been made
  every channel (its acquired range unknown); one of its isotopes is now in the first window, so it
  is made that window's.

**Codex's review (2026-12-24, [the record](../reviews/ladder-isolation-envelope-2026-12-24.md)).**
Seven findings on this branch, all fixed with a test that fails on the code before:
- a plan read from its two tables now has its envelope computed again, not M0 alone, and one written
  before isolation was recorded is read with the M0 gate;
- a plan written over another keeps none of its envelope, and a given envelope is checked against the
  plan;
- `tail` must be below `epsilon`, so nothing left out of an envelope could have been eligible;
- `core.chem.isotopes.isotope_distributions` gives each row its own bits whatever the batch, so a
  compile is chunk-invariant to the bit;
- a precursor-major read finds its windows without building the pairs (`transmitting_windows`: 1.5 GB
  → 0.8 MB for 2,000 queries without an m/z on 20,000 windows);
- a segment is sized by all its queries' envelopes;
- a filter not positive on its whole support is weighed, so no eligible scan transmits nothing.

The eighth, that the ledger's DIA test depends on the run's length (§1.1), waits for the PI.

**Not yet.** No CLI flag selects the M0 gate.

## The header flag (2026-12-24, `feat/ladder-header-flag`, §1.2 of the ladder-evidence plan)

Whether an MS2 scan's header names a query's precursor: reported for every eligible (query, MS2
scan) pair, a gate nowhere (`sweep.header`).

- **The rule is the prototype's** (protostar `pool_dda_features.ms2_targeted`, which the parity
  configuration of §3 uses): the header m/z (`Ledger.precursor_mz`) within 10 ppm of the query's M0,
  M+1 or M+2 m/z, isotopes spaced by `ISOTOPE_MASS_DIFF / z` (1.0033548378, the prototype's `C13`),
  the error in ppm of M0, at the query's charge or none recorded.
- **Known only where the header can name a precursor:** an MS2 scan with `dependent` 1 and a header
  m/z above 0, for a query with a precursor m/z above 0 and a charge. A scan the method fixed (a DIA window: its m/z
  the window's centre, its charge the method's default; a targeted scan: the inclusion list's) and a
  scan of unknown dependency (an imported `.dia`) are unknown, never false.
- **A departure from what §1.1 said** (PR #133: "null wherever `assignment()` is not 1"). A
  data-dependent scan without an assignment (charge 0, monoisotopic m/z 0: 31,313 of the 57,263 MS2
  scans of the DDA run surveyed for #133) still isolated a peak the instrument chose, and the
  bundle's `precursor_mz` is that peak's m/z. The prototype compares it, so the flag does too;
  `assigned` says whether the m/z compared was the instrument's monoisotopic m/z (one recorded) or the
  m/z it isolated. A scan recording a charge and no monoisotopic m/z is compared by the m/z isolated,
  with its charge, and is not `assigned`, though `Ledger.assignment()` counts its charge.
- **What is kept**, per pair: whether it is known, the nearest of M0..M+2, the signed error, whether
  the charges agree, and `assigned`, so that any tolerance can be applied afterwards
  (`HeaderMatch.matches(tolerance_ppm)`: 1, 0, or -1 unknown; a tolerance must be finite and at
  least 0). `QueryBatch.header(2)` gives them in
  `eligible`'s order; `Dense` gives `header_known`, `header_isotope`, `header_error_ppm`,
  `header_charge_agrees` and `header_assigned` `[Q, S]` at MS2, and `Dense.header_match()`.
- **Tests** (`tests/test_massspec_sweep_header.py`): each isotope, M+3 and elsewhere, the 10 ppm edge
  at M0 and M+2, charge equal, unrecorded and different, not data-dependent and unknown, nothing to
  compare, `assigned`, MS2 only; on a planted run of every case, a hand-written oracle of every
  eligible pair, through a reducer's output, in scan-major, scan-major on two workers and
  precursor-major (the errors identical to the bit); a scan triggered on another precursor eligible
  with flag 0 and a DIA-like scan with -1 (the flag gates nothing); the dense view against the long
  form.
- **Cost:** 0.17 µs a pair (10M pairs in 1.7 s), against 274 s to sweep RF30's 9.1M eligible pairs;
  only the pairs' own rows are read, so a small batch costs the same on 10 scans as on 250,000
  (30–115 µs for 0–1,000 pairs).
- **Codex's review** ([the record](../reviews/ladder-header-flag-2026-12-24.md)) agreed with the rule
  and the departure, matched the prototype's expression on 100,000 random pairs, and found four
  defects, each fixed with a test that fails on the code before: `assigned` was true for a charge
  alone (it read `Ledger.assignment()`, now whether a monoisotopic m/z is recorded); that same call
  computed over the whole ledger at every batch and dense view (0.5 ms a call on 250,000 scans); an
  m/z of 0 or below counted as known; and a negative, NaN or infinite tolerance was taken.
- **Not checked on real DDA data here.** The scratch DDA bundle of #133 was deleted, and how many of
  a run's eligible pairs the flag passes is §3's parity measure, against the prototype's flags.

## Point features (2026-12-24, `feat/ladder-point-features`, §1.4 of the ladder-evidence plan)

A point is (m/z, intensity, features), named by its point id (`point_index`, its position in its
scan's stored order, as before). The kernels still match on m/z alone; a sweep carries the features
its settings name to every match and cell (`sweep.features`).

- **Named and registered** (`POINT_FEATURES`). `SweepSettings.point_features` is `{level: names}`,
  checked and put in the registry's order; a name not registered is refused, as is a bare string. A
  feature nobody asks for is never read or computed: with none asked, a sweep reads the columns it
  read before and its outputs are the same bytes. A sweep that asks stamps every output with what it
  asked (`x.massspec.sweep.point_features`, `{"ms2": [...]}`); the scorer that reads them (§3 of the
  plan) puts them in its key, as `score_acquisition` does its settings.
- **Instrument features:** `peak_noise`, `peak_baseline`, `peak_resolution` (`PEAK_INSTRUMENT_COLUMNS`
  in `massspec.schemas`), read as stored, float32 widened to float64. Null where the reader recorded
  none (ion-trap and profile scans, `.dia` imports) or where a peak part has no such column.
- **Derived features**, computed per scan once its points are read and sorted, never stored:
  - `percentile`: (rank + 1) / n over every point of the scan, ascending, ties ranked as the evidence
    gate ranks them (the lower m/z the more intense), so the gate's top k are exactly the points with
    n − percentile·n < k (tested on random scans with ties);
  - `tic_share`: I / TIC (the ledger's TIC, not the sum of the points);
  - `intensity_x_iit`: I × injection time in seconds (the ledger's, imputed where it is);
  - `snr`: (I − baseline) / noise, null where the noise is null or not above 0.
- **Where they arrive:** `Matches.features` (float64 a match, NaN where the match's level carries none
  or a rule summed several points, whose point id is −1), written and read as nullable
  `feature_<name>` columns where matches go to disk, so a worker's runs keep them; `Cells.features`
  (NaN for an empty cell); `Dense.features`, `[Q, S, C]` in the view's dtype, NaN where unmatched.
  `Cells.table()` is unchanged.
- **Whole-scan features need the whole scan.** Every MS2 scan is read whole in both layouts, so the
  percentile is exact there. Precursor-major reads MS1 in m/z slices, so an MS1 `percentile` is
  refused there (E needs it at MS2 only); the other features are per point and given at MS1 in both.
- **The precursor-major layout copies the instrument columns** a peak part has (layout version 3), in
  its own sort order, null as null. Its manifest records each column's compressed size
  (`point_columns`) and `massspec precursor-major` prints it. On RF30 (ion trap, all null) the three
  columns add 1.5 MB to 5.6 GB.
- **Unmeasured: the cost where the columns hold values** (an Orbitrap centroid stream). The copy is made
  for every converted run, asked for or not, so on such a run each layout grows by what the three
  columns take in its `peaks/`: at most three float32s a point beside m/z and intensity's two float64s
  before compression, so up to most of the layout's size again, less what noise and baseline
  compress by. Spilled match runs grow by a float64 a feature a match (the spill estimate counts it).
  No Orbitrap bundle was measured (PI, 2026-12-24); the footers of any converted one's `peaks/` give
  the copy's size. Should it prove large, the copy can be made only when asked (a `convert` flag).
- **Tests** (`tests/test_massspec_sweep_point_features.py`): every derived feature exact on a
  synthetic scan with ties, zero noise and nulls; the percentile against the gate's own ranking; on
  planted DIA and DDA runs with per-point instrument columns (nulls and zero noise among them), every
  match's features and point id identical in scan-major, scan-major on two workers and
  precursor-major, for the nearest, all and sum rules, and the derived ones against the fixture's own
  scans; null instrument features and `snr` on a bundle whose columns are null and on one without
  the columns at all; the layout's copied values against the peak list's; the MS1 percentile refused
  precursor-major; cells and the dense view against the matches; no features asked giving the same
  outputs, bit for bit, in both layouts.
- **Codex's review (2026-12-24)** found seven defects, each fixed with a test that fails on the code
  before: the match table put the features a run's own matches held first, so runs holding
  different levels had different schemas and the reduce on disk failed (A1); the instrument columns
  were taken from the first peak part, losing another part's values or failing on a part without
  them (A2: `iter_scan_blocks(optional=)` now asks each part, by name); every level's features were
  computed over every scan of a block, so an MS2 percentile ranked each MS1 scan (B1); a TIC of 0 gave
  an infinite share (B2: a TIC, injection time or noise not finite and above 0 gives null); a batch's
  matches held the features of the levels that matched in memory and every one asked on disk (B3:
  `Matches.with_features`, exactly the features asked, at every batch); the spill estimate took 48
  bytes a match whatever it held (B4); and default NaN arrays were made for every feature held (C1).
- **Cost on RF30** (3,000 targets and decoys of 100 human proteins, MS2 only, every b/y channel,
  0.35 Da, 4 workers, a query summary and, with features, a reducer that reads them; each run in a
  fresh process, two rounds; main is `752e6e4` from a worktree, scan-major only, as its layout
  version is 2). Every configuration made the same 359,494,851 matches.

  | Code | Layout | Features | Wall (two rounds) | Largest worker |
  |---|---|---|---|---|
  | main | scan-major | none | 246, 301 s | 1.9 GB |
  | branch | scan-major | none | 221, 291 s | 1.9–2.0 GB |
  | branch | scan-major | all seven at MS2 | 649, 666 s | 3.1 GB |
  | branch | precursor-major | none | 269, 281 s | 1.9–2.0 GB |
  | branch | precursor-major | all seven at MS2 | 419, 440 s | 3.0 GB |

  - **None asked costs today's time**: within the rounds' spread of main.
  - **All seven asked costs much more:** 2.3× scan-major's time and 1.5× precursor-major's, and
    1.1 GB more a worker. Scan-major writes every match to disk, and seven float64s a match are about
    20 GB more than it wrote; precursor-major reduces where it reads and writes no match. Three of the
    seven are null throughout on RF30, so this is the worst case, not what the scorer will ask (E
    needs the MS2 percentile). What one feature costs is not measured here.

## Ragged matches, shadow channels and window channels (2026-12-24, `feat/ladder-ragged-matches`, §1.5 of the ladder-evidence plan)

Three inputs the ladder score needs that the sweep could not give: every candidate point of an ion,
how crowded a scan is around an ion's m/z, and how much MS1 an isolation window let through. All
three are matching, by the sweep's own rules: ions by its kernels, and shadows by a search of their
own held to the `any` rule (below).

- **A rule per level.** `SweepSettings.rules` (`{level: rule or its name}`) beside the sweep-wide
  `rule`, read through `rule_for(level)`, so E's fragments are matched by `all` while MS1 keeps
  `nearest` or `sum` and its dense view (which a sweep-wide `all` refused). The dense view refuses
  `all` at its own level only, and the XIC fill follows each level's rule. Shared points are counted
  per (point, cell) where a level matches point by point and once per cell where it matches a window
  at a time (`WINDOW_RULES`: `sum`, `any`). Outputs of a sweep with level rules are stamped
  (`x.massspec.sweep.rules`).
- **Ragged cells.** Under `all` the cell view (`QueryBatch.cells`) gives every candidate point of a
  cell with its point id and raw error, empty cells kept; two ions served by one point share its id.
  Nothing new was needed beyond the per-level rule; the tests hold it (candidates at −1 and +7 ppm,
  an offset of +8 ppm changing the pick, a shared point and an empty cell, in every layout).
- **`AnyWithin` (`any`)**: one match per cell holding a point, its point, m/z and intensity those of
  the most intense point (the lower m/z on a tie), `n_points` the count. Both kernels implement it and
  are held equal, and to a loop over the points.
- **A tolerance per channel**, the one engine extension: `Channels.tolerance` with its
  `tolerance_unit` (one unit for a kind), carried by `take` and the plan's channel table (nullable
  `tolerance` / `tolerance_unit`, sweep schemas v10) and read by both kernels (the point-driven one
  widens by the largest and tests each candidate at its own channel's), the claims, and the
  precursor-major MS1 read. `core.signal.tolerance_window` takes a tensor of tolerances. The evidence
  gate is refused on such channels (it counts by the level's tolerance).
- **Shadow channels** (`sweep.shadows`): a cell at m/z m and charge z (the fragment charge, or at MS1
  the precursor's) has 40 positions m + k·Δ/z, |k| = 4..23, Δ = `MASS_CLUSTER_SPACING` = 1.000495 Da
  (the prototype's, with its source), each matched by `any` within ±20 ppm. The chance count h is the
  positions holding a point (0–40, the pilot's); `count="points"` is the bench's (points within ±20
  ppm of the ion, capped at 40), for parity only. Each cell also gets the mean intensity of its
  positions' most intense points, and a mask of which positions hit (bit j for the j-th shift), which
  stands in for the plan's option to keep the shadow matches for diagnostics: it says which shadows
  hit at eight bytes a cell, and nothing more is ever written. `SweepSettings.shadows` names the
  levels (`{level: ShadowSettings | dict | True}`) and `cells` says which get them: `matched` (a cell
  with a match, for scoring) or `eligible` (every eligible cell, matched or not, for fitting). They are
  reduced in the map: each cell's 40 positions are looked for in its own scan by a vectorised binary
  search (`shadows.shadow_cells`, not either kernel: a cell's scan is known, so its positions need no
  pairing with the group's scans), held by a test to `AnyWithin` through `match_group` at the same
  positions and to a brute force for the top intensity, over ties, NaN m/z and intensity, points on the
  tolerance's bounds and one float step past them, and empty scans
  (`test_l20_the_shadow_search_is_the_any_rule`), and counted per cell, one row a cell with a hit
  (`SWEEP_SHADOW_TABLE`), which travels as the evidence counts do (in memory sliced by query, on disk
  as sorted runs under `shadows/`, precursor-major with the unit's matches, the gate decided first or
  not). `Cells.shadow_count` (−1 where a cell was not given shadows), `shadow_intensity`,
  `shadow_hits`, `shadow_exposed`; `Dense.shadow_count` / `shadow_intensity` / `shadow_exposed`
  (`[Q, S, C]`, NaN where not given). Since Codex's second review a cell whose channel its scan did not
  acquire gets no shadows (as it gets no cell), each cell's positions are looked for in its own scan
  only, and each row says how many of its positions the scan acquired (`exposed`, sweep schemas v11;
  1 under `count="points"`), and since its third review how many of its hits are among them
  (`exposed_hits`, sweep schemas v12; under `count="points"` the one position's occupancy, 0 or 1,
  since the fourth), so a chance rate is `exposed_hits / exposed`, at most 1, and
  there is none where `exposed` is 0. The count h is unchanged (the pilot's, for parity: it counts a
  hit whose position's centre the scan did not acquire, so h / exposed can pass 1). None
  asked matches nothing for them and gives the same matches. MS1 shadows are refused precursor-major,
  which reads MS1 by m/z slices 23 lattice steps too narrow. Outputs are stamped
  (`x.massspec.sweep.shadows`).
- **Window totals** (`sweep.windows`): for every MS2 scan, the MS1 intensity inside its isolation
  window, inclusive at the window's own bounds, in the two MS1 scans that bracket it (`ms1_brackets`:
  the last MS1 before it and the first after, by time and then scan number), each scan's points on
  the m/z axis named. Under the rectangle filter the sum is the MS1 the window transmitted; a smooth
  filter is refused until a weighted sum comes with it. `window_totals(bundle)` reads the bundle's
  scans once and keeps the result beside it (`<bundle>/window_totals/<key>/totals.parquet`,
  `WINDOW_TOTAL_TABLE`, through `core.stages.stamped_build`), keyed by the bytes of its peak parts and
  scan metadata, the filter and the **resolved** m/z axis (`latest` names a curve before the key is
  taken), so every search of the bundle reuses it. Each total records `coverage`, the share of the
  window's width its bracket acquired (the window's overlap with the scan's range less the gaps between
  its ranges), and is the MS1 of that part; it is null where the bracket acquired none of the window or
  the run has no MS1 there. (Codex's review asked for unknown where coverage is missing; the fix first
  nulled every window not acquired whole, which on RF30 lost the top window of all 2,340 cycles, whose
  MS1 stops at 1200 Th and whose window at 1200.8. A partial total is kept and marked instead; see the
  decision below.) Acquisition is judged on the sweep's m/z axis: the ledger's acquired ranges and gaps
  are moved onto the curve with the points (`Ledger.on_axis`, by the same arithmetic, so a point on a
  bound stays on it; since Codex's third review), and a point is counted where its scan acquired its
  m/z (inside a range, not in a gap between ranges: `Ledger.acquired`) and the window transmits it, the
  rule the share and the shadows' exposure apply too; a total with a counted point of no measured
  intensity (NaN, or negative) is null. The totals carry the run (`engine.run_identity`, also
  `Ledger.source`: an xxh3-128 digest of every byte of the peak parts and the scan metadata, read
  once per sweep in its parent and again before it returns, and by window totals again before they
  are kept, never reused between operations; see the fourth review's decisions), the resolved curve's
  key and a digest of its values (`MzAxis.content_digest`, also in the key, so a curve saved again
  under its key makes another key), and the filter; `co_isolation` refuses totals of another run,
  curve or filter. They were first a sweep of one MS1
  channel per MS2 scan, its own tolerance the window's half-width (the per-channel tolerance above was
  made for it); a centre and half-width cannot hold the window's bounds in floating point, so they are
  summed directly (Codex's review, below).
- **The co-isolation share** (`co_isolation(batch, totals)`, `CO_ISOLATION_TABLE`): per eligible
  (query, MS2 scan) pair, the query's own transmitted MS1 and the window's total, both at the same
  bracketing scans, each interpolated in time to the MS2 scan, then divided (1/1 and 0/99 give 0.01
  midway). The query's own is the precursor's signal, not its reporting channels: the points matched
  to the channels of the isotopes of its envelope the window transmits with a share of at least the
  isolation's ε (the isotopes that made the pair eligible; other channels, more isotopes or M−1, are
  ignored, so adding reporting channels never changes the share), **each point once** however many
  channels matched it, and only where its scan acquired it and the window transmits its own m/z, so the
  numerator is part of the total. It is known at a bracket only where the query has a channel for every
  one of those isotopes, each channel's m/z within the MS1 tolerance of the envelope's (a precursor
  m/z supplied apart from the sequence's moves the envelope and not the channels) and acquired there,
  and every point counted has a measured intensity; otherwise null. So the plan's
  MS1 channels must cover the envelope (`ChannelSettings(n_isotopes=8)` covers a 40 Th window of a
  tryptic peptide), the MS1 rule must name its points (`nearest` or `all`; `sum` and `any` are
  refused) and a charge range is refused. The unclipped value is kept and the value used clipped to 1,
  flagged where it went over by more than rounding (1e-9), which the numerator being part of the total
  leaves to a defect alone. The bracket after weighs f = (t − t_prev) / (t_next − t_prev) (½ for brackets
  at one time); a bracket of positive weight that is unusable makes the share unknown, a bracket of no
  weight takes no part, and a scan with one bracket in the run (its start or end) is shared from that
  one. `status` says which brackets were used (`both`, `prev`, `next`), with `weight_next`, each
  bracket's `coverage` and `complete` (the isotope set acquired at every bracket of positive weight).
  A share that used (with positive weight) a partial total is flagged `partial`: it is the share of the
  acquired part, and says nothing about the part not acquired, which may hold anything. The totals are joined by scan number, not written into the ledger, which
  every sweep shares. A query's MS1 cells reach both brackets when its plan is widened by
  `with_ms1_brackets`, which gives the plan an MS1 interval of its own (`QueryPlan.ms1_rt_lo` /
  `ms1_rt_hi`, read through `rt_bounds(level)` everywhere an interval is, and written with the plan for
  workers): its MS2 interval, and so its MS2 cells, are unchanged.
- **Tests** (`tests/test_massspec_sweep_ragged.py`, `tests/test_massspec_sweep_windows.py`, and the
  kernel and dense tests): the ragged cells and the rule per level above; `any` and per-channel
  tolerances against a loop over the points, and the two kernels bit for bit; both chance counts
  against a brute-force count, for matched and unmatched cells; shadows identical in memory, spilled,
  on two workers and precursor-major (with the gate decided first), in chunks of one or a few cells,
  and nothing in the output unless asked; window totals against a brute-force sum over the window's own
  bounds with points 1e-7 Th inside and outside every edge and at the bounds themselves and one float
  past them, staggered windows among them, the acquired part and its coverage where an MS1 scan stops
  inside a window (null where it acquired none), a share over such a window flagged, kept and reused, and on the curve `latest` names now; purity 1 alone, 0.7 / 0.3 shared, 0.01 between 1/1 and
  0/99, both brackets for a query whose interval cuts them (on workers in both layouts too), a point
  outside the window not counted, the transmitted envelope (unknown without its channels), M−1 not
  counted, a point two channels match counted once, and totals of another run or axis refused; and the
  tests of Codex's second review, below.

### Bench (RF30, after Codex's review)

RF30, the 3,000 predicted precursors of the §1.4 bench, MS2 at 0.35 Da, precursor-major on 4 workers,
a query summary, plus a reducer that reads every shadow a batch carries (the sweep's cost, not a
scorer's). Two rounds each, run back to back on one 10-core workstation; peak RSS is the largest
worker's. RF30 is ion trap, so shadows at ±20 ppm measure cost only, not chance counts that mean
anything.

| Configuration | Wall (s) | Worker peak (GB) | Matches | Shadow rows |
|---|---|---|---|---|
| `nearest` (the §1.4 bench's) | 168, 183 | 1.92, 2.01 | 359,494,851 | — |
| `all` at MS2 | 186, 235 | 2.13, 2.13 | 539,719,786 | — |
| `nearest` + matched shadows | 346, 395 | 2.22, 2.16 | 359,494,851 | 272,321,833 |
| `all` + matched shadows | 550, 494 | 2.50, 2.48 | 539,719,786 | 272,321,833 |
| `all` + shadows + MS2 percentile | 894, 734 | 2.66, 2.71 | 539,719,786 | 272,321,833 |
| `nearest` + eligible shadows | 777, 833 | 2.25, 2.26 | 359,494,851 | 313,703,657 |
| window totals (direct, all 234,000 MS2 scans) | 8.8–25.6 | 0.5 | — | — |

- `nearest` matched the §1.4 bench's 359,494,851 matches exactly. It ran faster than that bench's
  281 s, which was measured on a busier machine, so the comparison across the two is the match
  count, not the time.
- Matched shadows roughly double a sweep. Eligible shadows (for fitting) cost 4.5× it. Percentile on
  top of `all` adds 50–60 %. These are the costs a scorer pays per run; E's fitting sweep (eligible)
  runs on its training and null queries only.
- Window totals take seconds per run and are kept. 2,340 are partial (coverage 0.90, the top window
  of each cycle, see the decision below). None is null before its MS2 scan, and 100 are null after it
  (the last cycle has no MS1 after it).

### Codex's review of §1.5 (2026-12-24)

Eight defects, each fixed with a test that fails on the code before (216 targeted tests had passed;
Codex reproduced each outside them):

1. **The share was of the reporting channels.** Σ I_k·T_k over the plan's isotope channels: a window
   around an isolated M+3 (≈2 % of PEPTIDEK, so eligible) read 0 with the default M0–M+2, and an M−1
   channel's interference read as the query's own (25 % read 100 %). Now the precursor's points from M0
   up, the envelope's transmitted isotopes required, unknown without them.
2. **`latest` went into the totals' key as the word**, so totals of one curve were reused for the next
   after it was saved (363,433.6 against 361,861.9). The axis is resolved first.
3. **A point two channels matched was counted twice** (overlapping per-channel or level tolerances:
   25 % read 50 %, or 2.0 unclipped), and the dense view's overlap groups ignored a channel's own
   tolerance and compared m/z neighbours only. Points are counted once by their id; groups are unions
   of each channel's own window.
4. **Totals of another run were joined by scan number without a word** (25 % read 10 %). They carry
   the run, axis and filter, and are refused against another.
5. **A window's bounds were a centre and half-width**: [400.0, 401.3] ended at 401.29999999999995 and
   left out the point at 401.3 (5, not 15), and the test's oracle did the same arithmetic. Totals are
   summed over the bounds themselves; the oracle compares the stored bounds.
6. **Eligible shadows paired every scan of a group with every channel first** (1.0 GB peak for 400
   scans × 50,000 channels keeping 100,000 cells; 31 MB now), and reduce buckets did not count shadow
   rows. Cells are found from each query's interval, matched a bounded chunk at a time, each chunk in
   its own scans, and counted when buckets are sized.
7. **`rules` was inserted before `gate`**, so `SweepSettings(tolerances, Nearest(), EvidenceGate(...))`
   took the gate for rules. The new fields follow the old ones.
8. **`any` took the first point of a cell with a NaN beside its maximum** ([1, NaN, 20] gave 1):
   `maximum.reduceat` propagates NaN; `fmax` does not.

### Codex's second review of §1.5 (2026-12-24)

Six high, twelve medium and five low findings on de8fe15, each fixed with a test that fails on the
code before. The "before" values are those of Codex's probes, run again on de8fe15, and of the new tests
run against it; "after" is this commit. (This said that 48 failed there, "a few on the new API alone,
the rest on values". Codex's third review counted: of the 48 failures, 16 stopped on a missing name or
field and only 32 reached a check of values; 13 of the added cases already passed on de8fe15, the
controls of H6 and M9 and eleven kernel cases.) The test-only findings (M11, Lows 2 to 5) are shown by a mutation of the fixed code that
the old test let pass and the new one catches.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| H1 | The run was its files' sizes and footers: two runs differing in one intensity (21 against 22) were one, and either's totals passed for the other's (purity 0.9545 for 1.0) | `run_identity` is an xxh3-128 digest of every byte (`content_digest`) of the peak parts and scan metadata, cached in `.run_identity.json` (written atomically, keyed by each file's name, size and `mtime_ns`, not written if a file changed while hashed) | one identity `4b402a1a…` for both → two; refused | windows `test_two_runs_of_one_size_are_two_runs` |
| H2 | The totals' key named a curve by its key: saved again under it with other values, the old totals (402,162.7) stood for the new (398,632.9), and the check passed them | `MzAxis.content_digest()` over the curve's levels, m/z, shifts and ambiguous levels, in the key and on `WindowTotals.mz_axis_digest`; the sweep resolves the curve once and records its digest (`SweepSettings._mz_axis_digest`), which `check` compares | same key `fe47c1c9…` → another key; stale totals refused ("another curve") | windows `test_a_curve_saved_again_under_its_key_is_another_curve` |
| H3 | The total and the share judged acquisition two ways: a point in a gap in the total (0.25 for 1.0), a point stored below the scan's range in the share and not the total (0.333), the total cutting the corrected axis at the stored range (75 for 100) | One rule: acquired is the stored m/z by `Ledger.acquired` (gaps included), transmitted is the corrected m/z in the window, in both; the stored m/z of a corrected one is the curve's correction taken back by four fixed-point steps; an isotope is acquired at a bracket where its channel's m/z is; the coverage subtracts gaps | gap 0.25 → 1.0 (partial, coverage 0.8); below the range 0.333 → unknown (`complete` false); on a 0.003 Th curve total 75 → 100, share 0.25, both layouts | windows `test_the_total_and_the_share_count_one_acquired_set` |
| H4 | The numerator counted whichever isotope channels the plan reported: 25 at M0 and 75 at M+6 read 0.25 with 5 channels, 1.0 with 7 or 9 | The numerator counts only points matched to channels of the transmitted isotopes with share ≥ ε (a bit mask per point); completeness is judged on that set; other channels are ignored, not refused | 0.25 / 1.0 / 1.0 → 0.25 / 0.25 / 0.25 | windows `test_reporting_channels_do_not_change_the_share` |
| H5 | Shadows matched each chunk's scans against all its channels: N cells of one m/z, one per scan, cost N² | Each cell's positions are looked for in its own scan by a vectorised binary search (`shadows.shadow_cells`, `_segment_search`), the most intense by `fmax.reduceat`; a chunk holds about 8 position-sized arrays within `kernel_elements` | 9.9 / 39.1 / 155.2 MB at N = 250 / 500 / 1,000 → 1.0 / 2.0 / 4.1 MB | ragged `test_shadows_of_cells_sharing_points_grow_with_the_cells` |
| H6 | A null MS1 bound beside set ones became NaN in the plan, so its query's MS1 was every scan scan-major and none precursor-major (10 at purity 1.0 against 0 and 0.0) | `_ms1_bounds` fills a null with the row's own interval, refuses one bound without the other and NaN; `QueryPlan.__post_init__` holds both or neither, one value each, no NaN | plan `[0, nan]` → `[0, 5]`; precursor-major 0.0 → 1.0 | queries `test_an_ms1_interval_left_null_is_the_querys_own`, windows `test_an_ms1_interval_left_null_is_the_rows_own_in_either_layout` |
| M1 | A precursor m/z supplied 0.05 Th from the sequence's moved the envelope, not the channels: the share read 0 | A channel more than the MS1 tolerance (its own, or the level's) from its isotope's envelope m/z makes the share unknown | 0.0 → unknown | windows `test_a_precursor_mz_unlike_the_sequences_is_unknown` |
| M2 | Brackets: a scan at the next bracket's time, that bracket not acquiring M0, read 0.25 from the bracket of weight 0; a bracket missing M0 left the other to stand in (0.25); a zero-weight partial bracket flagged `partial` | f = (t − t_prev)/(t_next − t_prev); a positive-weight bracket that is unusable makes the share unknown; one-sided only where the run has one bracket; `status`, `weight_next`, `coverage_prev` / `coverage_next`, `complete` on `CoIsolation` and `CO_ISOLATION_TABLE`; `partial` from the brackets used | tied 0.25 → unknown (`weight_next` 1); one flank 0.25 → unknown; zero weight `partial` true → false, `status` `prev` | windows `test_the_brackets_used_are_those_of_positive_weight` |
| M3 | A NaN beside the window (matched, not transmitted) made the share unknown; a negative point read −0.0714; a NaN in one bracket left the other (0.25) | Points not counted are dropped before any arithmetic; a counted point of non-finite or negative intensity makes its bracket, and the total, unknown | unknown → 1.0; −0.0714 → unknown; 0.25 → unknown | windows `test_an_intensity_that_is_not_a_measurement` |
| M4 | One query's share built every query's isotopes | The share's channels, cells and pairs are the batch's queries'; the totals' columns are made once (`WindowTotals._columns`); the eligibility and cell code take a batch's channel counts from the offsets, not the plan's whole `counts()` | 0.05 / 4.1 / 40.8 MB at 100 / 10,000 / 100,000 queries → 0.03 / 0.08 / 0.80 MB | windows `test_the_share_costs_its_batch_not_the_plan` |
| M5 | Point-driven widened every point by the largest tolerance: one 9 Da channel among 0.0001 Da ones made every pair a candidate | `match_group`'s `auto` takes the channel-driven kernel when the channels' own tolerances differ (same rows) | 4.5 / 18.0 / 72.1 MB at 250 / 500 / 1,000 → 0.08 / 0.15 / 0.29 MB | kernel `test_channels_of_tolerances_that_differ_are_matched_channel_driven` |
| M6 | A cap of 40,000 stored 33,000 as int16 on disk: −32,536 | `ShadowSettings.cap` at most 32,767 (`MAX_CAP`), refused above | −32,536 on disk → refused; 32,767 in memory, on disk and precursor-major | ragged `test_a_shadow_count_past_what_is_stored_is_refused` |
| M7 | One channel's tolerance given and the rest null came back as none at all; a tolerance without its unit was taken | `_channels_from_table` refuses a kind mixing null and set tolerances, and a tolerance and unit set apart | tolerance None (purity 0.0) → refused | queries `test_tolerances_of_one_kind_are_given_for_every_channel_or_none` |
| M8 | A NaN m/z broke the channel-driven kernel's sorted search: [100, NaN] matched nothing channel-driven and point 0 point-driven | Both kernels drop non-finite m/z first and map point ids back (`kernel._finite_points`); `_sorted_within_scans` sees NaN as disorder | channel `[]` / point `[5]` → `[5]` / `[5]`, both layouts | kernel `test_a_point_of_no_m_z_is_never_a_match_and_hides_none`, ragged `test_a_point_of_no_m_z_hides_no_match_in_a_sweep` |
| M9 | The gate's refusal of per-channel tolerances sat in the scan-major map: a window holding no query passed precursor-major | Checked in `_check_gate`, before the layout | precursor-major accepted → refused | ragged `test_a_gate_with_tolerances_per_channel_is_refused_before_either_layout` |
| M10 | `with_ms1_brackets` took an average's kinds of scan for scans in time (MS1 interval −inf to inf) | `require_scans` first | → refused | windows `test_brackets_of_an_average_are_refused` |
| M11 | The bucket-weight test's ledger had no point counts, so every eligible count was 0 and the test passed on broken code | The test fills `n_points`, asserts `[4, 4]` eligible pairs and `[135, 163]`, and covers a zero-filling reducer with eligible shadows | mutation (eligible shadows not counted): old test passed, new fails (`[7, 3]` for `[135, 163]`) | ragged `test_shadow_rows_are_counted_when_reduce_buckets_are_sized` |
| M12 | A channel below its scan's range had a shadow row the cell view had no cell for; a channel at the range's edge was counted over 40 positions with half outside (h 20 of 20, λ 0.69) | No shadow row for a channel its scan did not acquire; each row has `exposed`, the positions acquired (`SWEEP_SHADOW_TABLE`, sweep schemas v11; `Cells.shadow_exposed`, `Dense.shadow_exposed`); h unchanged | shadow rows for channel 5 outside the range → none; exposure recorded | ragged `test_a_shadow_is_of_a_cell_its_scan_acquired`, `test_a_shadows_exposure_is_the_positions_its_scan_acquired` |
| L1 | Only the levels given in `rules` were stamped: `{"2": "any"}` under MS1 `nearest` (25) and `sum` (100) alike | Every swept level's rule is stamped, the default's too | → `{"1": "nearest", "2": "any"}` / `{"1": "sum", "2": "any"}` | ragged `test_the_rules_stamped_are_every_levels_own` |
| L2 | The multi-worker shadow tests made one shard and one unit (`[(1, 9)]`, `[[0]]`) | The layout test also runs with Codex's small settings and asserts several parts, shadow runs, shards and units | defaults one shard / one unit → six shards, two units, several parts each path | ragged `test_shadows_are_the_same_in_every_layout_and_worker_count` |
| L3 | The dense view's shadow intensities and NaN masks were not compared with the cells' | The shadow reducer compares count, intensity (value and NaN mask) and exposure cell by cell | mutation (0 for NaN): old tests passed, new fail | ragged `_ShadowRows` |
| L4 | `Cells.mz_error_ppm` was not tested: the test worked out its own error | The test reads `mz_error_ppm` against the planted −1 and +7 ppm | mutation (wrong denominator): old test passed, new fails (−10, 70) | ragged `test_every_candidate_of_a_cell_is_kept_with_its_point_id` |
| L5 | The totals' oracle could not hold gaps, windows of no width or partial windows | `_brute_totals` takes each scan's ranges, counts acquired points only and gives coverage; a new test plants points in and at the edges of a gap, windows of no width on a point and in the gap, and partial windows | mutation (gaps ignored): old tests passed, new fails | windows `test_window_totals_with_gaps_and_windows_of_no_width_are_a_brute_force_sum` |

### Decisions after Codex's second review (2026-12-24)

Taken by the lead session with Codex's findings, for the PI's review:

- **The numerator's isotope set (H4).** The share counts points matched to the channels of the isotopes
  the window transmits with share ≥ ε (and T > 0), and its completeness is judged on that set. Other
  channels (more isotopes, M−1) are ignored, not refused, so reporting channels never change it.
- **One acquisition rule (H3).** Acquired is judged on the stored m/z (`Ledger.acquired`, gaps
  included), transmitted on the corrected m/z, the same in the total and the share. A required
  isotope is acquired at a bracket where its channel's theoretical m/z passes `Ledger.acquired`.
  Departure: the share recovers a point's stored m/z by inverting the curve (to rounding, four
  fixed-point steps) rather than carrying the stored value through the sweep, so that both sums apply
  one function of the corrected m/z. (Superseded after Codex's third review: the ranges move onto the
  curve instead, below.)
- **Run identity (H1)** is the xxh3-128 `content_digest` of every peak part and the scan metadata,
  cached beside the bundle by (name, size, `mtime_ns`). A file rewritten with the same size and
  modification time would keep the cached identity; that is the cache's limit. (Superseded after
  Codex's third review, which did exactly that: no cache on disk, below.)
- **Axis identity (H2)** is a digest of the resolved curve's values, resolved once in `sweep()` and
  carried on `SweepSettings._mz_axis_digest` (a field set by the sweep, not by callers), which the
  totals' check compares.
- **Brackets (M2)**: f as above; unusable positive-weight brackets make the share unknown; one-sided
  only at the run's ends.
- **Shadow exposure (M12)**: `exposed` per shadow row (1 under `count="points"`: the channel's own
  position), the stored value where a row exists and computed for a cell without one; the pilot's h
  unchanged.
- **The rule stamp (L1)** names every swept level when any level rule is given; a sweep with no level
  rules writes no stamp, as before.
- **Per-channel tolerances (M5)** are matched channel-driven under `auto`.

### Decision: a window acquired in part (2026-12-24, revised after Codex's second review)

The review's fix to finding 5 first made a total null unless its MS1 scan acquired the whole window.
RF30's MS1 range ends at 1200 Th, and the top window of every cycle at 1200.796, so that rule left
2,340 of 234,000 windows with no total at either bracket. The rule now is a total over the acquired
part, with its `coverage` (0.90 for those windows), and a share computed from it (with positive weight)
is flagged `partial`. Such a share is the share of the acquired part: it says nothing about the part
not acquired, which may hold anything, so it is no bound on the whole window's share (the earlier
text called it an upper bound, which Codex's second review showed it is not). A query whose
transmitted isotope lies outside the acquired part is unknown (`complete` false). A consumer that
wants the strict rule filters on `coverage == 1` or `partial`.

### Codex's third review of §1.5 (2026-12-25)

Eight high, eight medium and four low findings on 27f82fb (`r15c.out.md`), verdict "request changes".
Every one is fixed; each has a test in `tests/test_massspec_sweep_review.py` (one per finding, from
Codex's own probe) that fails on 27f82fb and passes here, except where said. Run against 27f82fb the
file gives 27 failures and 5 passes: the passes are controls (`test_m11_a_subsets_isolation_points_
are_the_plans_restricted`, the new gather against the mask it replaces; three of L17's seven settings,
which 27f82fb already refused; and L20's comparison, which asked for a test, not a fix). Of the 27,
two (H10, both layouts) stop on the new `shadow_exposed_hits`, which is the fix; the rest fail on
values.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| H7 | A plan built with no envelope was M0 alone in memory and the whole sequence envelope after a disk round trip: 0.1 against 1, and a row on one path and none on another | `QueryPlan.__post_init__` computes the envelope from the targets when a plan with a fragment level has none (`_plan_envelope`), so the plan in memory is the plan read back; M0 alone is `Isolation(envelope="monoisotopic")` only | memory / precursor-major 0.1, disk 1 → 1 on every path; narrow window: no row → 1 | `test_h7_a_plan_without_an_envelope_has_the_same_share_on_every_path` |
| H8 | Compiled without its precursor m/z, a query had an empty envelope, so an empty set of isotopes was vacuously complete: own 0, purity 0, `complete` true for a pure signal | A query with no isotope to anchor its share is unknown and incomplete (`covered = need_mask != 0`) | 0 (complete) → null (incomplete) | `test_h8_a_query_with_no_isolation_anchor_is_unknown` |
| H9 | Points were corrected and acquired ranges were not: the coverage, the required channel's centre and the shadow exposure compared corrected masses with stored bounds | The ledger's ranges and gaps move onto the sweep's axis by the points' own arithmetic (`Ledger.on_axis`, its curve's digest on `Ledger.mz_axis_digest` and in the ledger table's metadata), in every layout and the totals; everything then compares like with like | 0.003 Th curve: null → 0.25; centre not acquired: complete 0 → unknown; narrow window total null → 25; coverage 1 → 0.97 (`partial`); shadows count / exposure −1 / −1 → 1 / 20 at MS1 and MS2 | `test_h9_acquisition_is_judged_on_the_axis_the_points_are_matched_on`, `test_h9_a_cell_on_a_curve_has_its_shadows_and_their_exposure` |
| H10 | h counts a hit whose position's centre the scan did not acquire, so 40 hits for 39 exposed, and 1 for 0 across a gap: no chance rate could be taken | `exposed_hits`, the hits among the exposed positions (a popcount of the hit mask and the exposure mask), on every shadow row (`SWEEP_SHADOW_TABLE`, sweep schemas v12), `Cells.shadow_exposed_hits`, `Dense.shadow_exposed_hits`; h kept for parity | 40 / 39 → 39 / 39; 1 / 0 → 0 / 0 (no rate) | `test_h10_a_shadow_rate_is_of_the_positions_its_scan_acquired`, ragged `_brute_shadows` |
| H11 | Four fixed-point steps put a point on a bound of a varying curve 2e-12 Th below it, and lost it | Taken away with the inversion: the bound moves with the point (H9) | own 0, total 75, 0 → 25, 100, 0.25 | `test_h11_a_point_on_a_bound_of_a_varying_curve_is_acquired` |
| H12 | `.run_identity.json` kept an identity while each file's size and mtime were unchanged: points replaced, their times restored, took the old run's totals (22/21 = 1.047) | The identity is hashed once per sweep from the bytes; no file on disk. A process keeps what it hashed while each file's device, inode, size, mtime and ctime are unchanged (ctime is not restored by setting times back) | stale identity → new one; old totals refused; 1.047 → 1 | `test_h12_points_changed_under_their_file_times_are_another_run`, windows `test_two_runs_of_one_size_are_two_runs` |
| H13 | The sweep resolved a curve's digest but every reader loaded the curve again: saved again in between, workers used the new one under the old digest | The curve itself travels in `SweepSettings._mz_axis_curve` (in memory and to spawned workers); a reader without it compares its load's digest and refuses a change | 0.25 → 0 → 0.25 (memory, two workers, precursor-major) | `test_h13_a_curve_saved_again_during_a_sweep_is_not_read` |
| H14 | Eligible shadows paired a query with every scan of its interval before applying its assigned scan: quadratic | A query with an assigned scan gets that scan's row by a search over the group's scans; free queries' pairs are built a budget at a time | 8.3 / 33.1 / 132.1 MB at 500 / 1,000 / 2,000 cells → 2.0 / 4.0 / 8.1 MB | `test_h14_shadows_of_assigned_scans_cost_their_cells` |
| M9 | A NaN `rt_lo` in an Arrow plan poisoned another query's precursor-major unit (1 scan-major, 0 precursor-major); `ms1_rt_hi` without `ms1_rt_lo` was read as no bound | A NaN ordinary bound is canonicalised to ±inf (as `_rt_bounds` has it); one MS1 bound column alone is refused | 0 → 1; silently unbounded → refused | `test_m9_a_nan_rt_bound_is_unbounded_and_one_bound_alone_is_refused` |
| M10 | Shadow chunks grew with gaps, exposure built (positions × gaps) at once, and every chunk compacted the whole group's points again | `exposure` works a budget of (position, gap) comparisons at a time (`EXPOSURE_ELEMENTS`); a sweep's blocks drop non-finite m/z once (`_placed`), so `shadow_cells(finite=True)` never compacts; the top intensity is gathered, not copied padded | 7 gaps: 77.4 → 26.6 MB (as with none); exposure of 65,536 cells with one gap 260 → 17 MB, with 32 gaps 2,965 → 13 MB; points visited 5.6 M → 0 for 0.8 M points | `test_m10_shadow_memory_is_bounded_by_the_group`, `test_m10_a_groups_points_are_looked_over_once` |
| M11 | The share's work still followed the plan: a mask over every query's isolation points and over every channel per batch, the envelope's counts, cold totals columns in every reduce bucket, totals pickled with their table | A batch's isolation points are gathered from its own isotopes (`IsolationEnvelope.points_of`, the same arrays and order as the mask, tested); counted channels are a sorted id set; stored totals pickle by path and their columns are made once per process (`_COLUMNS`) | eligibility 0.60 → 0.008 MB, the assigned share 3.30 → 0.02 MB at 100,000 queries; columns made per bucket → once per process | `test_m11_the_share_of_an_assigned_batch_costs_its_batch`, `test_m11_stored_totals_travel_by_path_and_are_made_once_per_process`, `test_m11_a_subsets_isolation_points_are_the_plans_restricted` |
| M12 | A NaN m/z point took the gate's top peak and halved a valid point's percentile | Non-finite m/z points are dropped where a block is built (stored point ids kept), before the gate, the features and both kernels | gate failed, percentile 0.5 → passed, 1 | `test_m12_a_point_of_no_mz_is_not_evidence` |
| M13 | `complete` was true for a share made null by a precursor m/z 0.05 Th from the sequence's; a channel table naming M0 twice let the second add 75 units | `complete` includes the mass convention; only the validated channel per isotope is counted, and two channels of one (charge, isotope) are refused | complete true → false; 0.25 → 1 → refused | `test_m13_a_share_at_another_mass_is_not_complete` |
| M14 | A read-only bundle could not keep `.run_identity.json`, so each call hashed every file again; storing totals there failed | Hashed once (H12); a bundle that cannot be written warns and the totals are returned unstored | 9 + 15 file hashes → 3 for the totals and the sweep together | `test_m14_a_read_only_bundle_is_read_once_per_identity` |
| M15 | Nested acquired ranges made a gap: [−2, 5], [−1, 1], [6, 8] lost 1 to 5 | Ranges merged by running maximum before gaps are taken (`gaps_from_windows`); the totals' oracle merges too | coverage 0.5, total 25 → 0.9, 100; share 0.25 (Codex expected 0.25 from points at x + 2 and x + 4, but x + 2 is within 20 ppm of M+4, so 0.75 is right for those: the test moves them off the isotopes) | `test_m15_nested_acquired_ranges_are_merged`, windows `_brute_totals` |
| M16 | The forced point-driven kernel widened every point by the largest tolerance | It matches each distinct tolerance's channels apart (past 16, channel-driven) and merges in order | 4.5 / 18.0 / 72.1 MB at 250 / 500 / 1,000 channels → 0.07 / 0.13 / 0.26 MB; same rows | `test_m16_forced_point_matching_of_mixed_tolerances_is_bounded` |
| L17 | `cap=NaN` gave INT64_MIN in memory and 0 on disk; infinite spacing and ppm were taken | `ShadowSettings` refuses a cap that is not a whole number in [1, 32,767], and spacing and tolerance that are not finite and positive | → refused | `test_l17_shadow_settings_out_of_their_domain_are_refused` |
| L18 | `with_ms1_brackets` replaced an MS1 interval, narrowing [−10, 40] to the brackets [0, 10] | It takes the union with `plan.rt_bounds(1)` | [0, 10] → [−10, 40] | `test_l18_brackets_widen_an_ms1_interval_and_never_narrow_it` |
| L19 | The dense shadow test accepted the cell sentinel (−1) where NaN was required | `_ShadowRows` branches on whether a cell was given shadows, requires NaN otherwise, and checks a non-leading query subset and the padding | Codex's mutation, adapted to the new return line: passed → 6 failures | ragged `_ShadowRows` |
| L20 | The log overstated the second review's tests; no bench script; the shadow search bypasses the kernels without saying so | The count is corrected above; `scripts/bench-ladder-ragged.py` (the §1.5 bench, runnable); the search is described and held to `AnyWithin` | — | `test_l20_the_shadow_search_is_the_any_rule` |

### Decisions after Codex's third review (2026-12-25)

Taken by the fork that fixed the review, for the PI:

- **Acquisition on the sweep's axis (H9, H11; supersedes the second review's inversion).** The
  ledger's acquired ranges and gaps are corrected with the points (`Ledger.on_axis`), so a point, a
  channel centre, a shadow position and a window bound are all compared on one axis, and a point on a
  bound stays on it because both went through the same arithmetic. This needs the curve to be
  monotone (`on_axis` refuses a shift whose slope reaches 0.5 Th/Th; real curves are a few mTh over
  100 Th), and a point within one floating-point step of a bound can still fall either side; the test
  holds the exact-bound case. A level whose branch is undetermined keeps its stored ranges (its points
  are not corrected either). A ledger is moved once; its curve's digest goes with it, and
  `WindowTotals.check` refuses a ledger on another curve.
- **Run identity (H12, M14; supersedes the second review's cache).** Hashed from the bytes once per
  sweep in the parent and handed to its workers (and once by `window_totals`); nothing is written
  beside the bundle. Within one process a hash is reused while every file's device, inode, size,
  modification and change times are what they were before and after it was read; change time is set
  by the kernel on any write and cannot be set back by a user, which is the hole Codex found in the
  mtime cache. Cost: RF30's 4.5 GB of peaks take 4–20 s to hash by the machine's load, once per sweep
  in a new process. `RUN_IDENTITY_FILE` stays as a name only, so code that removes the old file can.
- **The curve travels with the sweep (H13).** The resolved curve, not only its digest, goes to every
  reader in `SweepSettings._mz_axis_curve` (compared out of equality and repr); a reader that has to
  load it refuses a digest that changed.
- **Unanchored is unknown (H8).** A query with no isotope to anchor its share (no precursor m/z) is
  null and incomplete, never a complete zero; §3.3's fallback, not its lowest bin.
- **NaN retention-time bounds (M9)** are canonicalised to ±inf for ordinary bounds, as `_rt_bounds`
  does, rather than refused (an Arrow plan carries them); one MS1 bound column alone is still refused,
  and a NaN MS1 bound still is.
- **Non-finite m/z points are dropped where a block is built (M12)**, keeping their stored point ids,
  so the gate, the features, both kernels and the shadows see one population; the kernels still drop
  them themselves for callers outside a sweep.
- **The forced point-driven kernel (M16)** partitions channels by tolerance, falling back to
  channel-driven past 16 distinct values; `auto` was already channel-driven for mixed tolerances.
- **A read-only bundle (M14)**: its totals are computed and returned with a warning, not stored.
- **Schema changes**, for the scorer stack (feat/ladder-e-scorer → fit → competition) and
  feat/ladder-fragment-envelope, which read shadows, window totals, `CoIsolation` and `run_identity`:
  sweep schemas v11 → v12 (`SWEEP_SHADOW_TABLE.exposed_hits`, int16, not null; the ledger table's
  metadata gains `x.massspec.sweep.ledger_mz_axis_digest`; acquired ranges merged); window totals and
  `CoIsolation` v4 → v5 (acquisition on the axis, merged ranges, `complete` including the mass
  convention, unanchored queries null); `Cells.shadow_exposed_hits` and `Dense.shadow_exposed_hits`
  are new fields; `Ledger.mz_axis_digest` is a new field after `source`; `run_identity` returns the
  same digest as before for the same bytes, and no longer writes `.run_identity.json`; a plan built
  without an envelope now has one.
- **Not done, and why.** The timing refresh of the bench above: the workstation was shared (load 16
  on 10 cores) while this was fixed, and times measured so would mean nothing; the script is in place
  to rerun it. The second review's H5 bounds hold; the assigned-scan path (H14) is new and measured
  only synthetically.

### Codex's fourth review of §1.5 (2026-12-25)

Three high, eight medium and three low findings on 5f2948d (`r15d.out.md`), verdict "request
changes": two ways to join one run's window totals to another's points, a quadratic temporary in the
shadow search, a worker-only crash, a one-sided bracket regression, and smaller numeric holes. Every
one is fixed; each has a test in `tests/test_massspec_sweep_review4.py`, from Codex's own probe, that
fails on 5f2948d and passes here (21 of its 22 fail there; the 22nd, L21's float64 ledger, is the
control). The ragged oracle's `count="points"` case changed with M20 and fails on 5f2948d too.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| H15 | Peak parts rewritten through a writable memory mapping keep every stat field, so the process's cache of identities gave the new points the old identity and the old totals: 21 over 22 with one or two workers | No identity is kept between operations: `run_identity` reads the files at every call; a sweep reads them once in its parent (its workers get the identity) and again before it returns (`verify_run`), window totals before they are kept or given | 0.955 → the old totals refused, new ones 1 | `test_h15_points_rewritten_through_a_memory_mapping_are_another_run` |
| H16 | Points replaced between the hash and the sum were kept under the first run's key (22 over its 21, found again after it was put back); replaced after the parent hashed and before workers read, a sweep returned the new points under the old identity | `window_totals` reads the files again after summing, before storing or returning; `sweep` reads them again after its workers, refuses on a change and removes its own directory; `file_digests` refuses a file whose stat changed while it was read | 22/21 kept → refused, nothing kept; 22/21 returned → refused (1 and 2 workers) | `test_h16_totals_of_points_replaced_…`, `test_h16_a_sweep_whose_points_were_replaced_…` |
| H17 | Each hit position's points were gathered on their own: N channels sharing one position in a scan of N points gathered N² (5.3 / 18.7 / 69.3 MB at N = 500 / 1,000 / 2,000) | `shadows._interval_max`: each distinct point interval once, gathered `INTERVAL_POINTS` (2²⁰) at a time | 69.3 MB → linear (peak(2,000) < 6 × peak(500)) | `test_h17_crowded_shadow_positions_…`, `test_h17_the_interval_maximum_is_a_brute_force_…` |
| M17 | Totals made from a relative bundle name kept a relative path; a two-worker sweep run from another directory failed to unpickle them (`BrokenProcessPool`) | The bundle path is made absolute; totals whose file has gone travel whole | crash → 1 | `test_m17_totals_made_from_a_relative_name_…` |
| M18 | An MS2 scan with no MS1 before it and one after at 10 s left an MS1 interval of [20, 30] as it was, and the share null | The interval is the union with both brackets' times at both ends (`fmin` / `fmax` over each end's two brackets) | [20, 30], null → [10, 30], 1 | `test_m18_a_lone_next_bracket_…`, `test_m18_a_lone_previous_bracket_…` |
| M19 | A null MS1 bound beside a NaN ordinary bound was filled with the raw NaN and refused when another row gave its MS1 bounds | The row's own bound is canonicalised (NaN → ±inf) before it fills a null | refused → [−inf, inf] | `test_m19_a_null_ms1_bound_beside_a_nan_own_bound_…` |
| M20 | Under `count="points"`, three points near the ion gave `exposed_hits` 3 over `exposed` 1 | `exposed_hits` is the position's occupancy, 1 where it holds any point; `count` keeps the bench's multiplicity | 3/1 → 1/1 (count 3 kept) | `test_m20_the_bench_count_keeps_its_multiplicity_…`, ragged `_brute_shadows` |
| M21 | The forced point kernel's channel-driven fallback (over 16 tolerances) dropped the caller's budget: 640,000 cells against 4,000 | `match_by_point` takes `max_elements` and passes it on | 640,000 → 3,200 cells a chunk | `test_m21_the_point_kernel_passes_its_budget_…` |
| M22 | `exposure` diffed the whole ledger's gap offsets before indexing: 8 MB for one cell of a million-scan ledger | Gap counts of the rows asked only | 8.0 MB → 12 kB | `test_m22_exposure_reads_the_gap_counts_…` |
| M23 | A one-knot curve of NaN (or inf) shift made every corrected point and bound NaN: 0 of 0, coverage 1, complete | `Ledger.on_axis` refuses a knot of non-finite m/z or shift, and a non-finite slope | silent zero → refused (totals and sweep) | `test_m23_a_curve_with_a_non_finite_knot_…` |
| M24 | A cold precursor-major sweep read the bundle's files once for the run identity and once more for the layout key | `precursor_major.file_digests` reads them once for both (`layout_key(digests=)`, `find_precursor_major(digests=)`); the only other read is the check after the sweep | 3 + 3 (+ 0 check) → 3 + 3 check | `test_m24_a_precursor_major_sweep_reads_its_files_…` |
| L21 | `Ledger.on_axis` kept a caller's dtype: a float32 bound lay below its own corrected point, an integer one lost its fraction | Bounds and gaps are corrected in float64 | 464 / excluded → 464.997, included | `test_l21_a_ledger_on_an_axis_…` |
| L22 | The bench's `windows` timed a read of kept totals as a sum, and its shadow exposure summed hit rows only | `window_totals(recompute=True)` and `--recompute`; the line says `cached`; the field is `shadow_exposed_hit_rows`, documented as no rate's denominator | — | `test_l22_the_bench_says_whether_its_totals_…` |
| L23 | A fractional shadow shift was truncated, (4.9,) to (4,) | Refused, as a bool is | silent → refused | `test_l23_a_fractional_shadow_shift_…` |

### Decisions after Codex's fourth review (2026-12-25)

Taken by the fork that fixed the review, for the PI:

- **No run identity is reused between operations (H15, H16; supersedes the third review's in-process
  reuse).** Every check on a file's stat (device, inode, size, modification and change times) passed
  a rewrite through a writable memory mapping, so none says a file's bytes are the ones read. A sweep
  reads the bundle's peak parts and scan metadata twice: once in its parent for the identity (and the
  precursor-major layout's key, from the same read), and once after its workers, to refuse a result
  whose points were replaced meanwhile; window totals read them once more after summing, before they
  are kept. A read also refuses a file whose stat changed while it was read. **Cost:** one read of
  RF30's 4.5 GB of peaks (49 files) took 2.7 s from the page cache and 12–19 s cold under load 6 on
  this machine (2026-12-25), so a sweep pays one more of them than before; a scoring sweep of RF30
  takes minutes. (Understated, and since changed: see "Decisions after the Claude review of §1.5".) Not done: an immutable bundle generation or a reader-writer lock, which would let the
  second read go; a bundle being rewritten during a sweep is refused, not waited for. An ABA rewrite
  (B written and A put back between the two reads) still passes, and would give A's result.
- **Points mode's occupancy (M20).** `count` stays the bench's h (points near the ion, capped) for
  parity; `exposed_hits` is the one position's occupancy, 0 or 1, so `exposed_hits / exposed` is a
  rate in either mode. 0 over 0 stays unknown.
- **The shadow gather (H17)** deduplicates identical point intervals and bounds the points gathered
  at a time; distinct overlapping intervals are still gathered each (time proportional to their
  points, memory bounded by `INTERVAL_POINTS`). A range-maximum structure over each scan would make
  the time linear too, at log(points) times the block's memory; not needed at real densities.
- **Curves (M23)** must have finite knots; an undetermined branch (no knots) keeps the documented
  identity correction. Codex's note that a steep slope on the MS2 branch refuses MS1 totals is kept:
  a curve is refused whole where any branch a ledger corrects is not monotone.
- **Schema changes:** none. `exposed_hits` keeps its type (int16) and changes value under
  `count="points"` only; `window_totals` gains `recompute=`; `run_identity` gains `digests=` and
  returns the same digest for the same bytes; `verify_run` and `precursor_major.file_digests` are new;
  `layout_key` / `find_precursor_major` take `digests=`; `match_by_point` takes `max_elements=`.

### The Claude review of §1.5 (2026-12-25)

Three Claude reviewers read 06326b7 before Codex's sign-off: boundaries (one medium, five low,
`s15-boundaries.md`), science (four medium or low, one low, `s15-science.md`) and execution (one
medium, four low, one note, `s15-execution.md`; probes under `/var/tmp/claude-review/s15-*`). Every
finding is fixed, decided or moved below; each fix has a test in `tests/test_massspec_sweep_review5.py`
that fails on 06326b7 (13 of its 17 fail there: 3 pin fixes already on 06326b7 that no test held, E2
twice and E3, and 1 is a control, S1's second case; overlay of `git archive 06326b7` with this
branch's tests). M24's read count changed with E1, M23's refusal moved to `MzAxis` with L2.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| M1, E1 | Every bundle sweep read the whole bundle twice (identity, then verify) for an identity only co-isolation uses: a sweep of one scan of a 146 MB bundle hashed 293 MB; on the lab's RF30 peaks on `E:` one read takes 114 s cold, 15.5 s warm. A precursor-major sweep verified the peaks, which it never reads, and not its layout, which it does | The identity is read only when a reducer says it joins by run (`joins_by_run`, `engine.joins_by_run`); a run-joining reducer that does not say so is refused by `WindowTotals.check`, not given a ledger naming no run. A precursor-major sweep reads the files once (layout key and identity from the same read) and checks the files it read by their stat (`precursor_major.layout_stamp`: scan metadata and every layout file), never the peaks again | one scan: 293 MB → 0; precursor-major: 2 reads → 1; a layout rebuilt under the sweep: passed → refused | `test_m1_…`, `test_e1_…` |
| L1 | `WINDOW_TOTALS_VERSION` unchanged though the brackets changed (S3), so totals kept by older code were found under the same key | Version 6 | 0.9545 from 5f2948d's store → summed again | `test_l1_…` |
| L2 | A curve with a knot of NaN or inf was refused by the sweep only; `MzAxis`, `load_mz_axis`, `scans.spectrum` and `scans.xic` gave NaN spectra and empty XICs | `MzAxis.__post_init__` refuses it wherever a curve is made, read or saved; `Ledger.on_axis` no longer repeats the check | NaN m/z → refused | `test_l2_…`, `test_m23_…` (review4, updated) |
| L3 | `layout_key` / `find_precursor_major(digests=)` took another bundle's digests: a copy's judged a stale layout current | `precursor_major.check_digests`: the paths must be the bundle's own, in order (`bundle_files`); `run_identity` uses it too | current → refused | `test_l3_…` |
| L4 | `verify_run` compared content only: a part replaced by a new file of the same bytes, perhaps read half-way by a worker, passed | `read_bundle` returns the files' stat with their digests; `verify_run(stamp=)` compares it first | passed → refused | `test_l4_…` |
| L5 | `dense_view` diffed the whole ledger's gap offsets per call | The gap counts of its rows only (M22's rule) | O(scans) → O(rows) | `test_l5_…` |
| S1 | The query's own judged the window's edge at each isotope's theoretical m/z, the total at each point's observed m/z: a lone peptide whose M+1 sat on the edge read 0.67, complete | The own is every envelope isotope of share ≥ ε that has an agreeing channel, its points counted where their observed m/z is transmitted, the total's rule; the need set (what must be measured) still decides `complete` | 0.67 → 1 | `test_s1_…` |
| S2 | Shadow positions \|k\| ≥ 4 still hold the ion's own isotopes: Δ and the ¹³C spacing part by k·0.00286/z Th, inside ±20 ppm up to k ≈ 7 at 1000 Th 1+ and k ≈ 14 at 2+, so an ion alone with its envelope had h = 4 (1000 Th 1+) and 11 (2+), rising with its own intensity | Moved to §1.3 (below), not changed here | — | — |
| S3 | Brackets were the nearest MS1 scans in time whatever they acquired: with two MS1 scans a cycle over different ranges every share was null | A survey is the MS1 scans with no other scan between them; its bracket is the one that acquired most of the window (the nearer on a tie); a weighted bracket that acquired none of it gives `status = "not_acquired"` | null → 1; null → `not_acquired` | `test_s3_…` |
| S4 | A split centroid of the query's own isotope (a 5 % satellite at +15 ppm) counts as interference under `nearest` (0.952; 1 under `all`) | Decided, not changed (below) | — | — |
| S5 | A channel of NaN m/z was acquired by every scan (no comparison with NaN is true): 40 of 40 positions exposed, none hit | `Ledger.acquired` (and the dense view's copy of its rule) is False at a non-finite m/z; `QueryPlan` refuses a channel of non-finite m/z | 0/40 → refused | `test_s5_…` |
| E2 | Each half of H17 (deduplication, bounded batches) could be removed with every test green: 430 MB at N = 8,000 without batching | Tests: points gathered once per distinct interval (N, not N²) and peak memory flat over sliding distinct intervals; each goes red under its mutation | — | `test_e2_…` (two) |
| E3 | `file_digests`' changed-while-read refusal had no test | Test | — | `test_e3_…` |
| E4 | review4's docstring said "each failing on 5f2948d" though `l21[float64]` is a control; M24's count held before too | Docstring corrected; M24 now asserts one read per file (it was two, before and after the fourth review) | — | `test_m24_…` |
| E5 | A relative `work_dir` gave a result whose parts were relative: `table()` found nothing after a chdir (predates the branch, M17's neighbour) | `own_dir` makes the directory absolute | FileNotFoundError → read | `test_e5_…` |
| E6 | `shadow_cells` ignored the caller's `kernel_elements` and gathered by a fixed 2²⁰ points | The kernel's `max_elements` bounds the gather | — | `test_e6_…` |

### Decisions after the Claude review of §1.5 (2026-12-25)

Taken by the fork that fixed the review, for the PI (Codex signs off later):

- **The run is read only for a reducer that joins by it (M1, E1).** A reducer that joins its batch to
  anything else of the run by scan number (window totals, `co_isolation`) declares `joins_by_run =
  True`; only then does the sweep read the peaks and scan metadata for an identity, and only then is
  `Ledger.source` set. `WindowTotals.check` refuses a batch whose ledger names no run, so a reducer
  that forgets the flag fails loudly. PR A's reducers (`scorer.py`) must declare it on merge-up.
- **Reads per operation, and their cost (corrects the fourth review's statement).** Scan-major sweep
  joining nothing by run: 0 reads (was 2). Scan-major sweep with a run-joining reducer: 2 (the
  identity, then the check after the workers; both kept, since a scan-major sweep reads the peaks
  and a rewrite through a memory mapping keeps every stat field, H15). Precursor-major sweep: 1 (the
  layout's key, the identity from the same read), and a stat check of what it read after (was 2).
  `window_totals`: 2 when summed (identity, check before keeping), 1 when found kept (its key needs the
  identity). A scoring step (totals summed, then a precursor-major co-isolation sweep) is 3 reads, was
  4. **Measured cost of one read:** RF30's 4.5 GB of peaks (49 files) on this machine's Linux
  filesystem, 2.7 s from the page cache and 12–19 s cold (2026-12-25); RF30's centroid peaks (3.64 GB,
  16 files) where the lab's runs live, `/mnt/e` (drvfs), **114 s cold and 15.5 s warm** (execution
  review, 0.03 / 0.23 GB/s). So a scoring step on `E:` costs 47–343 s of hashing; on Linux storage
  8–57 s. Measured on a 146 MB synthetic bundle: a sweep of one scan hashed 293 MB before, 0 now.
- **Not done, for the PI: digests recorded when a bundle is written.** The execution review's
  preferred fix is to record each file's digest when the bundle is written (`convert`, `centroid`,
  `import-spectra`, the precursor-major build: each already streams every byte), take the identity
  from that record with the stat as its guard, and hash fully only on request or before keeping
  totals. It would make every count above 0 or 1, but it makes a bundle immutable by contract (a
  rewrite through a memory mapping, which the stat cannot see, would then go unnoticed) and touches
  every writer of a bundle: a decision about what a bundle is, not a fix, so it is left to the PI.
- **The stat check (L4)** compares each file's path, device, inode, size and modification and change
  times. It catches every rewrite through new files (`convert --force`), whatever bytes they end in;
  what it cannot see is a write through a memory mapping that keeps every field, which the content
  check after a scan-major sweep still catches (an ABA rewrite between the two reads still passes).
- **The query's own (S1)** is counted by the total's rule: a point is the precursor's when it is
  matched to a channel of an envelope isotope with share ≥ ε whose channel agrees with the envelope's
  m/z, and is counted where its observed m/z is transmitted. Isotopes below ε stay out of both the
  own and the need set (the second review's decision): each such isotope's point, if present, reads
  as interference, a bias of at most ε of the precursor's signal per isotope.
- **Own isotopes among the shadows (S2): moved to §1.3, not changed on §1.5.** §1.3
  (`feat/ladder-fragment-envelope`) already owns a self-shadow exclusion (`own_positions` /
  `isotope_tops` in `sweep.shadows`, applied in the map, the cells and the dense view; its decision is
  M7 in `docs/plans/ladder-evidence.md` §1.3), and S2 is that exclusion's neighbour: the ion's
  physical isotopes beyond the plan's top. A second definition here would be one quantity defined in
  two places and would conflict at the merge, so `own_positions` is to be extended on §1.3 after §1.5
  merges into it (coordinator, 2026-12-25). The measurement made before the move, for that
  extension: how many of a cell's 40 positions lie within ±20 ppm of the ion's own isotope of their
  step (`m + k·δ/z`, δ = `core.chem`'s ¹³C − ¹²C), monoisotopic channel, by m/z and charge:

  | m/z | 1+ | 2+ | 3+ | 4+ |
  |---:|---:|---:|---:|---:|
  | 200 | 0 | 0 | 1 | 2 |
  | 400 | 0 | 2 | 5 | 8 |
  | 600 | 1 | 5 | 9 | 13 |
  | 800 | 2 | 8 | 13 | 19 |
  | 1000 | 4 | 11 | 18 | 20 |
  | 1500 | 7 | 18 | 20 | 20 |
  | 2000 | 11 | 20 | 20 | 20 |

  At most the 20 positive positions (an M+2 channel's are the same: its positions below reach M0
  only past k = −2, which the shifts never take). An averagine ion alone with its envelope (Poisson
  isotope shares, λ = neutral mass / 1800 Da, isotopes down to 10⁻³ of the most abundant) had h = 0–3
  at 1+ and up to 10 at 4+ with them counted, 0 everywhere with them excluded. Not measured on RF30:
  the positions are a function of each cell's m/z, charge and isotope number alone, so RF30 would
  only weight this table. Whatever §1.3 does, the pilot's numbers need the positions kept, and a
  ladder `feature_version` that counts shadows must bump where it changes them.
- **Brackets among the MS1 scans that acquired the window (S3).** (The survey below became a cycle
  after the second Claude review: see its decisions.) A survey is a run of MS1 scans with
  no other scan between them; the bracket on each side is its survey's scan that acquired most of the
  window (`_window_coverage`), the nearer in time on a tie, so a run with one MS1 scan a cycle is
  unchanged. Where no MS1 scan of the bracketing survey acquired any of it, the bracket is still the
  nearest, and a share whose weighted bracket has coverage 0 says `status = "not_acquired"` (its
  purity null), not a bare null.
- **Split centroids stay as `nearest` reads them (S4).** Counting every point of a channel's
  tolerance (`AllWithin`) as the query's own would make a satellite of its isotope its own, but it
  also makes any interferer within tolerance its own: PR A's decision D measured `all` reading a 1/6
  share as 1. A centroider's split peak or an Orbitrap sideband therefore biases the share low by its
  share of the isotope (5 % satellite: 0.952); a known bias, documented here and in
  `sweep.windows`, not changed.
- **Non-finite m/z (S5)** is acquired nowhere (`Ledger.acquired`, the dense view's acquired mask),
  and a plan refuses a channel of non-finite m/z at construction, so neither the cell view nor the
  shadows can see one.
- **Schema and version changes:** `WINDOW_TOTALS_VERSION` 6 (the totals and `CoIsolation`); the
  share's `status` gains `"not_acquired"`; `precursor_major.{bundle_files, read_bundle,
  stat_stamp, layout_stamp, check_digests}` are new; `verify_run` takes `stamp=`; `shadow_cells`
  passes the kernel's `max_elements` to its gather; a `Reducer` may declare `joins_by_run`. No sweep
  table schema changes.

### The second Claude review of §1.5 (2026-12-26)

Two Claude reviewers read the fix round 06326b7..8073855: boundaries (one medium, six low, one
design point, one nit, `s15b-boundaries.md`) and science with execution (one medium, one low to
medium, two low, five surviving mutants, `s15b-science-exec.md`; reports under
`/var/tmp/ladder-review/claude/`, probes under `/var/tmp/claude-review/s15b-*/probes/`). Every finding
is fixed or decided below, each with a test in `tests/test_massspec_sweep_review6.py`. Of its 29
tests, 25 fail on 8073855 (18 on an assertion, 7 on an API this round adds: the totals form of
`with_ms1_brackets`, `ms1_brackets(range_id=)`, `_range_extreme`) and 4 pin behaviour already there
(L7's rule, E6's pass-through in both layouts, S5's dense rule); the file run on a worktree at
8073855. A mutation check of the changed lines (20 mutants, at least one per fix: the widening at
the ends only, range ids all equal, no cycle cap, a strict or a far tie, `range_id` not required,
the widening off the axis, no `not_swept`, no reach in the complete set, each of the six identity
checks, the old message, each curve check) ran each against this file, review 5 and 4, the windows,
m/z axis and precursor-major tests: all 20 killed, two of them only after the tests were made to
tell the interior of an interval from its ends and L2's early refusal from L1's late one.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| F1 | The widening took the brackets of the first and last MS2 scans of a query's interval, which are no longer its extremes once brackets are chosen by coverage: a query whose RT interval was narrower than the run lost a bracket, and a lone peptide's share was null in exactly the split-range cycles S3 was for | The extreme bracket time over every MS2 scan of the interval (`_range_extreme`, a sparse table: log2 n arrays, two lookups an interval) | null → 1 (both layouts) | `test_f1_…` (three) |
| M1, F3 | The totals chose brackets on the curve's ranges, the widening on the stored ones: a curve that broke a coverage tie (0.9998 against 1.0) took the totals' bracket a cycle away, outside the plan's MS1 interval, and the share was null where 06326b7 gave 1 | One choice (`_windowed_brackets`) on one axis: `with_ms1_brackets` takes the run's `WindowTotals` (their brackets, by construction) or the bundle with the totals' `mz_axis`; coverages within `COVERAGE_TIE` (10⁻³ of the window) of the largest are a tie, broken by time | null → 1 | `test_m1_…`, `test_f3_…` |
| — | A share whose bracket of positive weight was never swept for its query (a plan not widened to the totals, or a bracket outside the sweep's scan range) was a bare null, `complete` | `status = "not_swept"` | null → `not_swept` | `test_not_swept_…` |
| F2 | A "survey" was MS1 scans back to back, so a cycle of split-range MS1 scans interleaved with MS2 scans gave each its own, and every share was `not_acquired` | The candidates are a cycle: the MS1 scans back (or forward) from the MS2 scan, other scans between them or not, until one whose ranges repeat a candidate's (`range_id`), at most `MAX_CYCLE_MS1` = 64 | `not_acquired` → 1 | `test_f2_…` (two) |
| F4 | An isotope of share ≥ ε with no channel, beyond the window's bound in theory and observed inside it, was interference in a share still `complete` (0.980 for a lone peptide's 2 % M+3) | The complete set also holds each isotope of share ≥ ε whose tolerance (its channel's, else the level's; the widest channel's where tolerances are per channel) reaches into the window | 0.980 complete → null, not complete; 1 with its channel | `test_f4_…` |
| F5 | Five mutants survived: the widening on nearest brackets (F1's gap), the tie broken to the farther scan, the engine not passing `kernel_elements` to the shadows, channels disagreeing with the envelope counted, the dense view's `isfinite` | Tests for four of them (`s3_plan_nearest`: `test_f1_a_narrow_…`, `test_f1_an_interior_…`; `s3_tie_far`: `test_s3_…`, with a near tie; `e6_engine`: `test_e6_the_sweep_…`, in both layouts; `s5_dense`: `test_s5_the_dense_view_…`); the fifth (`s1_no_agree`, `counted_ch` without `e_agrees`) is equivalent: a point counts only when its isotope's bit is in `own_bits`, made from the same agreeing channels, and a query holds one channel per (charge, isotope), so the filter only spares cells | — | — |
| L1 | A precursor-major sweep joining by run checked its scan metadata's stat only, which a write through a memory mapping keeps: accepted with the run's identity changed by its end (06326b7 refused) | After the sweep, the scan metadata's bytes digested again (one small file) and compared with the identity's | accepted → refused | `test_l1_…` |
| L2 | Between the digests and the layout's stat a replaced scan metadata was never compared with the one digested: run B's times under A's identity, accepted | The layout stat's scan metadata entry must equal the digested one's | accepted → refused | `test_l2_…` |
| L3 | `window_totals` verified the run's bytes but not its files' stat: a part replaced by the same bytes while summed was kept | Digests and stat read together (`read_bundle`), `verify_run(stamp=)` | kept → refused | `test_l3_…` |
| L4 | Knots out of order or repeated, or a shift rising by 0.5 Th per Th or more, were refused by the sweep alone; `scans.xic` made an XIC of 25 into 0 | `MzAxis.__post_init__` (`mz_axis.STEEPEST_SHIFT`), wherever a curve is made, read or saved; `Ledger.on_axis` no longer repeats it | applied → refused | `test_l4_…` (three) |
| L5 | `check_digests` checked paths only: a bundle's own digests, read before its peaks changed, judged its stale layout current | Digests come with the stat they were read under (`stamp=` on `check_digests`, `layout_key`, `find_precursor_major`, `run_identity`); a changed stat, or digests with none, refused | current → refused | `test_l5_…` |
| L6 | A layout built while its peaks were replaced was keyed by the peaks after the build: a layout of the old points current (precursor-major 21 where scan-major read 50; predates the round) | The key is taken before the parts are read; `finish_precursor_major(key=, stamp=)` refuses a stat changed meanwhile | current → refused, not current | `test_l6_…` |
| L7 | A cycle has no bound in time: an MS1-only stretch before the method is in the first MS2 scan's cycle, and its bracket is 122 s before it, not 2 s | Decided, not changed (below) | — | `test_l7_…` (pin) |
| N1 | A table of points with a run-joining reducer was told to declare `joins_by_run`, which it had | The refusal says a table of points names no run | — | `test_n1_…` |

### Decisions after the second Claude review of §1.5 (2026-12-26)

Taken by the fork that fixed the review, for the PI:

- **A cycle, not a survey (F2).** The bracket before an MS2 scan is chosen among the MS1 scans back
  from it until one whose ranges (scan range and gaps, as stored) repeat a candidate's: one cycle of
  the method's MS1 scans, however interleaved with MS2 scans, at most 64. A run with one MS1 scan a
  cycle (the same ranges every time) still gets the nearest scans, bit for bit; a back-to-back
  split-range survey gets the same candidates as before. A run whose MS1 ranges never repeat costs at
  most 64 coverages per MS2 scan.
- **Brackets on the totals' axis, with a tie (M1, F3).** The choice is made where the totals are, on
  the curve's ranges when there is a curve (a scan the curve moves off M0 did not acquire it), and a
  plan is widened to the same choice by giving `with_ms1_brackets` the totals (recommended) or the
  totals' `mz_axis`. A plan widened on another axis can still miss a bracket the totals name: it then
  says `not_swept`, not a bare null. Coverages within `COVERAGE_TIE` = 10⁻³ of the largest are equal
  (0.01 Th of a 10 Th window, an m/z curve's scale), so a curve's sliver does not move a bracket a
  cycle away. The alternative the boundaries review offered (choose on the stored ranges always) was
  tried and rejected: under a −0.01 Th curve the stored choice took a scan whose corrected range no
  longer held M0, and the share was null where the corrected choice gives 1.
- **The widening covers the MS2 scans that have totals** (a window and a bracket), the totals' own
  rows, so its two forms (totals, bundle) widen alike.
- **Complete needs every isotope that can be observed inside the window (F4).** A plan of M0–M2
  channels (the default) now has an unknown share wherever M+3's tolerance meets the window's upper
  bound, where it had a share biased low by M+3's part (2 % at 930 Da; about 8–10 % at 2.5 kDa,
  averagine, not measured). For the PI: whether to keep the share there, flagged, instead.
- **For the PI: a cycle has no bound in time (L7).** An MS1-only stretch before the method (MS1 scans
  over another range) is in the first MS2 scan's cycle; if one of its scans acquired more of the
  window it is the bracket, 122 s away in the probe where the method's own was 2 s away. Not changed:
  bounding a cycle by the method's MS1 period needs a period, which a run with a gradient of methods
  or an equilibration stretch does not have. `test_l7_…` pins the behaviour.
- **For the PI: two definitions of an MS1 bracket.** `Dense.brackets` (the dense view's MS1 slot of
  an MS2 slot) is still the nearest MS1 scan in time; the co-isolation brackets are the cycle's scan
  that acquired most of the window. With one MS1 scan a cycle they are the same scan; with several, a
  scorer combining the dense view's MS1 with the share reads MS1 at different scans for one MS2 slot.
  Not changed here.
- **Reads per operation (completes the first round's statement).** A scoring step that sums its
  totals and runs a **scan-major** co-isolation sweep makes **4** reads of the run (totals: identity,
  check; sweep: identity, check); with a precursor-major sweep, 3 (that sweep's one, plus one small
  file, its scan metadata, read again at its end, L1). The layout build reads the peaks once, before
  it reads its parts (L6), as it did after them.
- **Schema and version changes:** `WINDOW_TOTALS_VERSION` 7 (the totals, whose brackets changed, and
  `CoIsolation`, whose `status` gains `"not_swept"` and whose `complete` changed); no other sweep or
  ledger schema changes. API: `ms1_brackets(range_id=)` (required with `coverage`),
  `with_ms1_brackets(plan, totals | bundle | ledger, mz_axis=)`, `stamp=` beside every `digests=`,
  `finish_precursor_major(key=, stamp=)`, `mz_axis.STEEPEST_SHIFT`.

### The third Claude review of §1.5 (2026-12-26)

Two Claude reviewers read 8073855..0137b9b: boundaries (two low, two nits, `s15c-boundaries.md`) and
science with execution (one low to medium, three low, `s15c-science-exec.md`; reports under
`/var/tmp/ladder-review/claude/`, probes under `/var/tmp/claude-review/s15c-*/probes/`). Every finding is
fixed or decided below, with tests in `tests/test_massspec_sweep_review7.py`. Of its 29 tests, 22 fail
on 0137b9b (the file run on a worktree of it, `/var/tmp/s15-fix3/fails_before.log`): 14 on an
assertion, 5 on a refusal not made or made as another error, 3 on an API this round adds
(`CANDIDATE_BUDGET`, `BundleRead`, `mz_axis_refused`). The 7 that pass there are S3's
forward cap and six of S4's: each kills a mutant of the review's that no test killed, so they pin
rules already there (two more of S4's, the reach's lower side and its per-channel tolerances, fail on
0137b9b only on the status, null there). A mutation check of the changed lines
(`/var/tmp/s15-fix3/mut/mutate.py`, 29 mutants, at least one per fix, against this file, reviews 6, 5
and 4, the windows, m/z axis and both precursor-major test files) killed all 29, three of them only
after tests were added for brackets of two analyzers and an intensity unmeasured in one bracket alone.
Two tests of earlier passes changed: `test_m1_…` (S2, below) and the windows test of brackets of
positive weight, whose unknown share now says `isotope_not_acquired`.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| S1 | Whether an isotope beyond the window is needed for `complete` was judged by the match tolerance: at an ion trap's 0.35 Da a lone peptide's M+3 0.2 Th above the window made an exact share unknown, and on RF30's windows with M0–M2 channels a third of the complete shares (633 of 1,880) were lost | Judged by how far the brackets' analyzer can put a point from its ion (`OBSERVATION_ERROR`), never wider than the match tolerance (the review round's decision, below) | null → 1 | `test_s1_…` (three, eight cases) |
| S2 | A fixed tie of 10⁻³ of the window took the nearer of two brackets though it lacked an 8 mTh sliver holding the query's M0: the share null, with no status | A tie is floating-point noise (`COVERAGE_SLACK` = 10⁻¹²), curve or not, so a scan lacking any of the window another candidate acquired is never the bracket; every unknown share says why | null → 1; a bare null → a reason | `test_s2_…` (three); `test_m1_…` of the second pass changed (below) |
| S3 | Every candidate of the cycle search judged at once: 127 M coverages and 4.2 GB at a million MS2 scans whose MS1 ranges never repeat; the forward cap untested | Candidates judged `CANDIDATE_BUDGET` = 2²² at a time, whole MS2 scans to a chunk, the same brackets for any budget; a test of the forward cap | — | `test_s3_…` (two) |
| S4 | Ten mutants of the review's survived: `_range_ids` without gaps (a BoxCar run's shares all `not_acquired`), no forward cap, the reach's width (half the tolerance, MS2's), its lower side, per-channel tolerances in it, `not_swept` on the next side and its precedence against `not_acquired`, bracketless totals rows, falling curves refused | A test for each | — | `test_s4_…` (eight), `test_s3_the_forward_…` |
| B1 | A precursor-major sweep reads its points from the layout's parts, checked by stat only: a part rewritten in place through a memory mapping (stat kept) gave a run-joining result run B's point under run A's identity (predates the round; scan-major refuses it by content) | Decided, not changed: the measured cost is over the bar (below) | — | — |
| B2 | `summarize_bundle` raised on a bundle holding a stored curve that `MzAxis` now refuses (a repeated knot, from an older build) | The curve is reported as refused, with why (`mz_axis_refused`, and a line of `format_bundle_summary`), and the bundle described | raised → described | `test_b2_…` (two) |
| N1 | The stamp was not bound to its digests: a bundle's old digests with a stat taken after its peaks were replaced judged its stale layout current and named the old run | `read_bundle` returns one sealed `BundleRead` (digests, stat and the bundle's path, sealed with a secret of the process); every check takes only that (`read=` on `check_digests`, `layout_key`, `find_precursor_major`, `finish_precursor_major`, `run_identity`, `verify_run`, `sweep_precursor_major`); it does not pickle | accepted → refused | `test_n1_…` |
| N2 | `ms1_brackets(range_id=)` took any array: fractional or NaN ids were cut to equal integers, and an array of another length was read in part | An integer (or bool) array of the scans' length, else `ValueError` | read → refused | `test_n2_…` (four) |

### Decisions after the third Claude review of §1.5 (2026-12-26)

- **S1, decided by the session leading the review round (not the fork that fixed it), for the PI
  to confirm.** Whether an isotope reaches into the isolation window is judged at its
  predicted m/z, widened only by the axis's expected error, never by the match tolerance (which is how
  far a search looks, not how far a point lies). The m/z curve records no residual of a point (its
  `se_th` is the error of a knot's shift), so the width is a stated constant of the brackets' analyzer
  (the larger of the two brackets'), about three standard deviations of a centroid's scatter about
  its ion on a right axis: `OBSERVATION_ERROR` = ion trap (`ITMS`) 0.1 Th, Orbitrap (`FTMS`) 5 ppm, TOF
  (`TOFMS`) 10 ppm, any other or unrecorded analyzer (an imported `.dia`, quadrupoles) 0.1 Th
  (`UNKNOWN_OBSERVATION_ERROR`), and never wider than the match tolerance. F4's intent is kept: an
  isotope inside the window, or within that width of it, with no channel makes the share unknown
  (`no_channel`). Measured with the review's prevalence probe (`complete_prevalence.py`: 9,575
  synthetic tryptic peptides, 11,592 precursors, ε = 10⁻³; complete shares among the eligible pairs;
  this pass's column at the ion trap's 0.1 Th):

  | Windows | MS1 tolerance, channels | 8073855 | 0137b9b | This pass |
  |---|---|---:|---:|---:|
  | RF30's 100 | 0.35 Da, M0–M2 | 1,880 (12.6 %) | 1,247 (8.4 %) | 1,820 (12.2 %) |
  | RF30's 100 | 0.35 Da, M0–M7 | 14,745 (98.9 %) | 14,738 | 14,744 |
  | RF30's 100 | 10 or 20 ppm, M0–M2 or M0–M7 | 1,880 / 14,745 | the same | the same |
  | Round edges (400 + 8k Th) | 0.35 Da, M0–M2 | 1,894 (12.7 %) | 1,466 | 1,838 |
  | Round edges | 20 ppm, M0–M2 | 1,894 | 1,879 | 1,879 |

  The 60 pairs on RF30's windows (56 on the round edges) still lost against 8073855 have an isotope within
  0.1 Th of a bound, which is what the rule is for. **For the PI:** the constants are stated, not
  measured; an uncorrected axis can read further off than them (RF30's MS1 reads about 0.15 Th low),
  and an isotope that far beyond the window and observed inside it is then counted as the rest's, the
  share low by its part. A measured residual per point, if `mz_axis` comes to record one, is the
  natural replacement.
- **S2, the tie: a third rule, simpler than the two offered (for the PI).** The review offered a tie
  only where a curve moved the ranges, sized in Th to its shift, or a fall-back among tied candidates
  to one that acquired the query's isotopes. The first was built and failed the second pass's
  `test_f3_…`: there the sliver the nearer scan lacks is exactly the curve's shift (a −0.01 Th curve
  moving its range edge above M0), so a tie sized to the shift took the scan without M0 and the share
  was null. The second makes a bracket depend on the query, where the totals hold one choice per MS2
  scan that every query and the widening share (M1, F3). So a tie is floating-point noise only
  (10⁻¹²), curve or not: a scan that lacks any of the window another candidate of its cycle acquired is
  never the bracket. What it gives up is the second pass's "a curve's sliver moves no bracket": in
  `test_m1_…` (renamed `test_m1_brackets_chosen_on_a_curve_are_reached_on_that_curve`) a 0.004 Th curve
  now moves the next bracket from the scan at 10 s (coverage 0.9998) to the one at 11 s (1.0). A plan
  widened with the totals, or on their curve, reaches it (share 1, as before); one widened on the
  stored ranges says `not_swept`, as F3 already has it. With one MS1 scan a cycle (RF30) nothing
  changes: each side has one candidate.
- **Every unknown share says why.** After `not_acquired` and `not_swept`, the first that holds:
  `no_bracket`, `no_isotopes`, `no_channel`, `off_envelope`, `isotope_not_acquired`, `unmeasured`,
  `empty_window`. A null status is a table of version 7 or before.
- **S3.** `ms1_brackets` judges candidates `CANDIDATE_BUDGET` = 2²² (about 4 M coverages) at a
  time, whole MS2 scans to a chunk.
- **B1, stat only (measured).** Digesting the layout's parts again at the end of a joining sweep (the
  preferred fix) costs an xxh3-128 pass over the layout: on RF30's (5.99 GB, 180 files) 14.5 s cold
  and 2.6 s warm, against about 257 s for RF30's scoring step on the PR C bench (5.6 % cold, 1 % warm),
  and more than the sweep itself for a narrow one, which reads a fraction of the layout. That is over
  the bar of about 5 % of the sweep, so it is not done: **a precursor-major result's run identity
  covers its layout by stat only** (the layout is keyed by the peaks' content when it is found,
  `find_precursor_major`, and its parts are checked by stat, `layout_stamp`). A part rewritten in
  place with its stat kept (a write through a memory mapping) is not seen; scan-major, which reads the
  peaks themselves, refuses it by content. For the PI: a digest of each part recorded at write and
  checked only for the parts a unit reads would bound the cost by what the sweep reads; not built.
- **Schema and version changes:** `WINDOW_TOTALS_VERSION` 8 (the totals, whose brackets' tie changed,
  and `CoIsolation`, whose `status` gains its reasons and whose `complete` changed); no other schema
  changes. API: `precursor_major.BundleRead` (`read_bundle` returns it; `file_digests` is gone),
  `read=` in place of `digests=` / `stamp=` everywhere,
  `windows.{COVERAGE_SLACK, CANDIDATE_BUDGET, OBSERVATION_ERROR, UNKNOWN_OBSERVATION_ERROR}`
  (`COVERAGE_TIE` is gone), `summarize_bundle(...)["mz_axis_refused"]`.

### The fourth Claude review of §1.5 (2026-12-26)

Two Claude reviewers read 0137b9b..5f62ecf: boundaries (two nits and a doc nit, `s15d-boundaries.md`)
and science with execution (one low to medium, three low, `s15d-science-exec.md`; reports under
`/var/tmp/ladder-review/claude/`, probes under `/var/tmp/claude-review/s15d-*/probes/`). Every finding
is fixed or decided below, with tests in `tests/test_massspec_sweep_review8.py`. Of its 42 tests, 15
fail on 5f62ecf (the file run on an archive of it, `/var/tmp/s15-fix4/fails_before.log`): 9 of S1-a,
4 of N1 (two on a refusal not made, two on `_stamped`, which this round adds), 2 of N2.
The 27 that pass there are S1-a's cases the rule keeps as they were (an isotope
beyond the new reach, a curve applied, a stored curve reading true or high) and T1's, which kill the
review's mutants and so pin rules already there. A mutation check (`/var/tmp/s15-fix4/mutate4.py`, log `mutate4.log`: the review's 23 mutants, three
re-spelled for the changed code, and 19 of this round's, at least one per fix, against this file, reviews
7 to 4, the windows, m/z axis and both precursor-major test files) killed 40 of 42; the two that
survive are those the review judged equivalent (`chunk_off_by_one_scan`, `pm_seal_no_bundle`). One of
this round's (`n1_key_now`, the key taken afresh rather than from the read) survived until
`test_n1_a_finish_takes_only_a_sealed_read` was added. Two tests of earlier passes changed:
review 7's `test_s1_a_…` (its isotope 0.3 Th beyond the window, not 0.2, which the uncorrected
widening now reaches) and review 6's `test_l6_…` (its stand-in for `_build_part` takes the build's key).

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| S1-a | The ion trap's 0.1 Th assumes a corrected axis. RF30's MS1 reads 0.10–0.15 Th low and stores no curve, so swept without one about 84 of its 1,820 complete M0–M2 shares were expected to count an isotope with no channel, read inside the window, as the rest's (purity low by a median 9 %, at most 22 %) | On an axis no curve corrects, the analyzer's error is widened by `UNCORRECTED_AXIS_ERROR` (ion trap and unknown 0.15 Th, Orbitrap and TOF 0); where the bundle stores a curve the sweep does not apply, the reach is moved by that curve's shift at the isotope's m/z instead (decided below) | complete → null, `no_channel` | `test_s1a_…` (six, 19 cases) |
| S1-b | "About three standard deviations": RF30's MS1 centroid scatter is σ ≈ 0.048 Th (from its isotope spacings), so 0.1 Th is about two | The docstring corrected; 0.1 Th kept for a corrected axis | — | — |
| S2 | "Never preferred" is false where two candidates each lack a sliver the other acquired: coverage alone took the scan without M0 (constructed; no run on disk has a cycle of two MS1 ranges: RF30 and CCIC 72292 bracket nearest in time for every MS2 scan) | The claim narrowed to what the code does: a scan whose acquired part of the window lies inside another candidate's is never preferred; two with complementary slivers are chosen between by coverage, blind to the isotopes (`isotope_not_acquired`) | — | — |
| T1 | 10 non-equivalent of the review's 23 mutants survived: six error constants (`ITMS` at 0.3 Th passed every test, the 0.2 Th test using an unrecorded analyzer) and four status reasons | A test per constant on its own analyzer, `ITMS` on ion-trap brackets, on an applied curve so the new widening does not mask it (and on none for the Orbitrap and TOF); one per reason (`no_isotopes`, `off_envelope`, a NaN total as `unmeasured`) and one for their order; a 2-D `range_id` (the review's nit) | — | `test_t1_…` (seven, 17 cases), `test_s1a_on_an_applied_curve_…` |
| N1 | `finish_precursor_major` took `key=` and `read=` apart: both taken after the peaks were replaced, it finished a layout of the old points as current | `key=` dropped and `read=` required; the key is derived from the read (`layout_key(bundle, read=read)`, which checks its seal and stat), and every part's point counts carry the layout key their build took first (`_build_part` stamps them), so counts of another build, or of the same build under a stale read, are refused | accepted → refused | `test_n1_…` (four) |
| N2 | The reach took the larger error of both brackets, even one of zero weight: an Orbitrap bracket used alone was widened by an unused ion trap's | Only the brackets of positive weight are passed to the error | null, `no_channel` → 1, `prev` | `test_n2_…` (two layouts) |
| doc | `verify_run`'s docstring named `stamp` | `read` | — | — |

### Decisions after the fourth Claude review of §1.5 (2026-12-26)

- **S1-a, decided by the session leading the review round, for the PI to confirm.** Where a point
  lies from its ion depends on the axis the sweep is on:
  - **a curve applied** (`mz_axis=`): the analyzer's scatter alone, `OBSERVATION_ERROR` (unchanged);
  - **no curve applied, none stored**: that error plus `UNCORRECTED_AXIS_ERROR`, a stated bound on
    how far an uncorrected axis reads off, symmetric. The ion trap's 0.15 Th is measured: RF30's MS1
    reads 0.103 to 0.153 Th low (`estimate_mz_axis`, the review's `rf30_axis.py`). For an Orbitrap or a
    TOF no measurement supports more than the analyzer's error (the review read CCIC 72292's Orbitrap
    curve and found it too jagged to read as an offset), so theirs is 0 until one does, and it is
    said so in the constant's comment. Unrecorded and other analyzers take the ion trap's
    (`UNKNOWN_UNCORRECTED_AXIS_ERROR`), as they take its observation error;
  - **no curve applied, one stored**: the stored curve says where the points lie (observed = true +
    shift), so the reach is the analyzer's error about the curve's shift at the isotope's m/z, signed.
    **A departure from the instruction to widen by the curve's largest |shift|**: that would require
    isotopes on the side the axis cannot move a point toward. On RF30 the signed rule keeps 26 more
    complete shares (1,650 against 1,624) for an expected 0.7 against 0.5 mis-counted. A stored curve
    that is refused on reading, undetermined at MS1 or without MS1 knots counts as none. The curve is
    found again by every `window_totals` (`WindowTotals.unapplied_axis`) and is not in the totals'
    key: it decides only which isotopes the share needs, not the totals.

  All three stay inside the match tolerance. RF30's windows, the review's population and probe
  (`axis_offset_prevalence.py`, σ 0.048 Th), re-run with the rule as built
  (`/var/tmp/s15-fix4/prevalence4.py`, log `prevalence4.log`): complete shares, and the expected
  number that count an isotope with no channel, observed inside the window, as interference:

  | MS1 axis, M0–M2 channels | Complete (before) | Mis-counted (before) | Complete (after) | Mis-counted (after) | Pairs P > 5 % (before → after) |
  |---|---:|---:|---:|---:|---:|
  | Uncorrected, no curve stored (RF30 as it is) | 1,820 | 83.5 (4.6 %) | 1,630 | 0.5 | 155 → 0 |
  | Uncorrected, RF30's curve stored, not applied | 1,820 | 83.5 | 1,650 | 0.7 | 155 → 0 |
  | (largest \|shift\|, not built) | | | 1,624 | 0.5 | 0 |
  | Corrected (the curve applied) | 1,820 | 0.9 | 1,820 | 0.9 | 0 → 0 |

  With M0–M7 channels: 14,744 complete before on every axis; after, 14,738 uncorrected and 14,744
  corrected, mis-counted 2.6 → 0.0. The 190 shares the rule gives up on RF30 as it is (10 %) are
  those with an isotope 0.1 to 0.25 Th beyond a bound; applying RF30's curve (`--mz-axis`) restores
  them. **For the PI:** the bound is per analyzer, not per run; a run whose axis reads further off than
  0.15 Th without a curve still mis-counts, and measuring the axis is the remedy.
- **S1-b.** 0.1 Th is about 2σ of RF30's MS1 centroid scatter; kept for a corrected axis (on it the
  review's probe expects 0.9 mis-counted of 1,820).
- **S2.** The docstrings say what the code does. **For the PI (the reviewer's suggestion):** with a
  split-range survey, stitch a cycle's MS1 scans (sum their acquired parts) instead of choosing one
  per side; with abutting ranges either rule picks one half of a window. Not built: no run on disk
  has such a cycle.
- **N1.** A layout is finished only with point counts of its own build: each part's counts carry, in
  their schema metadata, the layout key the build took before it read the parts, and
  `finish_precursor_major(bundle, counts, *, read)` takes the key from `read` and refuses counts
  under another (the metadata is dropped before `scans.parquet` is written).
- **N2.** The reach takes the larger error of the brackets of positive weight only.
- **Schema and version changes:** `WINDOW_TOTALS_VERSION` 9 (`CoIsolation`'s `complete` and
  `status` change on an uncorrected axis; the totals' values do not, and take the version with it).
  API: `windows.{UNCORRECTED_AXIS_ERROR, UNKNOWN_UNCORRECTED_AXIS_ERROR}`,
  `WindowTotals.unapplied_axis`; `finish_precursor_major` takes no `key=` and needs `read=`.

### The fifth Claude review of §1.5 (2026-12-26)

One Claude reviewer read 5f62ecf..539bbf4 for boundaries, science and execution at once (`s15e-combined.md`
under `/var/tmp/ladder-review/claude/`, probes under `/var/tmp/claude-review/s15e-combined/probes/`). Its
independent oracle of the reach agreed with the code on all 2,720 runs it made; it found one low-to-medium
issue in the stored-curve rule, a low regression, three untested lines and a nit. Every finding is fixed,
with tests in `tests/test_massspec_sweep_review9.py`. Of its 28 cases, 25 fail on 539bbf4 (the file run on an
archive of it, `/var/tmp/s15-fix5/fails_before.log`). The 3 that pass there pin rules already in place: the
shift still widens the side it reads toward, and F3's two. A mutation check (`/var/tmp/s15-fix5/mut/mutate.py`,
log `log.txt`) ran the review's mutants, re-pointed at the changed code, and this round's, at least one per
fix: 26 mutants against reviews 9 to 6 and the m/z axis tests. It killed 25. The survivor,
`finish_keep_metadata`, is equivalent: the `group_by(...).aggregate` that follows drops schema metadata anyway.
Two of this round's mutants on the hull's high side (`hull_high_signed`, `no_clamp_high`) survived
until the two `test_f1_…reach_up…` tests were added. Those tests use a plan whose channels are M+1 to M+3, so
that an isotope without a channel lies below the window.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| F1 | A curve stored and not applied was trusted as a signed offset. The reach moved wholly to the curve's side, or was empty where the shift exceeded the match tolerance. An Orbitrap curve of ±0.03 Th, which S1-a judged too jagged to read as an offset, so made the reach one-sided. On the reviewer's probe, an M+3 without a channel, 3 ppm beyond the window and read 4 ppm low inside it, was counted as the rest's in a share called complete | The reach is the hull of the uncorrected position and the shifted one, `[min(0, s) − e, max(0, s) + e]`, inside the match tolerance (the reviewer's first remedy; decided below). It is never empty, so the empty-reach guard is removed | 0.980 complete → null, `no_channel` (FTMS at +0.005, ±0.03 Th; ion trap at −0.5 Th) | `test_f1_…` (five, 13 cases) |
| F2 | Since 539bbf4, `window_totals` on no curve reads the stored curve. A malformed one raised `TypeError`, `AttributeError` or `KeyError`, not the `ValueError` that marks a curve refused, so the totals failed where 5f62ecf computed them | `load_mz_axis` refuses a file without `x.massspec.mz_axis` metadata, and `MzAxis` refuses parameters that are not a mapping and a table without `level`, `mz` or `shift_th`, each as a `ValueError`. `window_totals` then takes the curve as none, and `summarize_bundle` names it among the curves refused | error → none | `test_f2_…` (four, 12 cases) |
| F3 | Two changed lines were untested: the MS1 branch of a curve whose levels differ, and an MS2-only curve counting as none | A test for each (both pin 539bbf4's behaviour) | — | `test_f3_…` (two) |
| F4 | `finish_precursor_major` given another bundle's read said its points "changed while … built", because its own stat check ran first | The seal and own-files check (`_check_own_read`, shared with `check_digests`) runs first, then the stat check, then `layout_key` | wrong reason → "not of its own peak parts" | `test_f4_…` |

### Decisions after the fifth Claude review of §1.5 (2026-12-26)

- **F1, decided by the session leading the review round, for the PI to confirm.** This replaces the signed
  rule of the fourth pass. A curve stored and not applied says how far the axis may read off, but nothing
  checks it against this run's points. The reach therefore spans both positions:
  `[max(−a, min(0, s) − e), min(a, max(0, s) + e)]`, where `s` is the curve's MS1 shift at the isotope's m/z,
  `e` is the analyzer's error (`OBSERVATION_ERROR`, as on a corrected axis), and `a` is half the match
  tolerance. It keeps the signed rule's gain on the side the axis reads toward. On the other side it costs
  the analyzer's own error, which is the rule for a corrected axis. On RF30, whose curve reads low
  everywhere (−0.153 to −0.103 Th), it changes nothing: the reviewer's population re-run with the hull
  (`/var/tmp/s15-fix5/prev/prevalence5.py`, logs `hull.log` and `after.log`) gives 1,650 complete M0–M2
  shares and 0.7 expected mis-counted under both rules, and 14,738 complete with M0–M7. Only 2 eligible
  (window, isotope) pairs without a channel change their reach, both in shares already incomplete. The
  reviewer's other remedy, the signed rule for trusted analyzers only, was not taken: it needs a judgement
  of which curves to trust that the data do not yet support.
- **F2.** One error type, `ValueError`, for every malformed curve, so every caller's rule "a curve refused
  on reading counts as none" holds.
- **Schema and version changes:** `WINDOW_TOTALS_VERSION` 10 (`CoIsolation`'s `complete` and `status`
  change where a curve is stored and not applied; the totals' values do not). API: no change in names.
  `MzAxis` and `load_mz_axis` raise `ValueError` where they raised other errors or accepted a malformed
  curve.

### The sixth Claude review of §1.5 (2026-12-26)

One Claude reviewer read 539bbf4..83cd895 for boundaries, science and execution at once (`s15f-combined.md`
under `/var/tmp/ladder-review/claude/`, probes under `/var/tmp/claude-review/s15f-combined/probes/`). Its
oracle of the reach, extended to plans without M0, both window edges and shifts beyond the tolerance, agreed
with 83cd895 on all 3,840 runs. It found a low regression (G1), a low-to-medium science question for the PI
(G2), a misleading reason (G3), a pre-existing crash and a silent no-op beside F2 (G4, G5) and two surviving
mutants (G6). Every finding is fixed, with tests in `tests/test_massspec_sweep_review10.py`. Of its 56 cases,
41 fail on 83cd895 (the file run on an archive of it, `/var/tmp/s15-fix6/fails_before.log`); the 15 that pass
there pin rules already in place, as their docstrings say. A mutation check (`/var/tmp/s15-fix6/mutate_fix6.py`, log `mutate_fix6.log`) ran the review's mutants, re-pointed at the changed lines, and this round's, at least one per fix: 36 mutants against reviews 10 to 4, the m/z axis, precursor-major and averaging tests. It killed 34. The two survivors are equivalent: `unapplied_catch_all` only widens `_unapplied_axis`'s catch, and `unapplied_checks_outside_try` moves checks that can no longer raise, since `MzAxis` now refuses a malformed curve where it is made. The reviewer's oracle (`share_oracle4.py`), given this pass's rule from the decision below as its own `RULE=hull6` (`/var/tmp/s15-fix6/probes/`, log `oracle6_fix.log`), agrees with the code on all 3,840 runs of its 60 configurations.

| # | Finding | Fix | Before → after | Test |
|---|---|---|---|---|
| G1 | F2's "one error type for every malformed curve" missed `ambiguous_levels`. A curve whose `ambiguous_levels` were `1`, `["x"]` or `[null]` was made, saved and loaded; `_unapplied_axis` then called `is_determined` outside its `try`, and `window_totals` and the share on no curve raised `TypeError` (or a `ValueError` the `try` did not cover) where 5f62ecf computed them. Named with `mz_axis=`, the same curve gave `TypeError` from `window_totals`, `with_ms1_brackets`, `sweep` and `scans.spectrum` | `MzAxis` refuses `ambiguous_levels` that are not a list of integers (a bool, a float, a string or a null among them too). `_unapplied_axis` judges the curve inside its `try`, which also takes an unreadable file (`OSError`) as no curve; the bundle summary names such a file refused | error → none, or `ValueError` when named | `test_g1_…` (four, 22 cases) |
| G2 | The fifth pass's hull, `[min(0, s) − e, max(0, s) + e]`, contains the reach with no curve only where `UNCORRECTED_AXIS_ERROR` is 0. For the ion trap (U = 0.15 Th) a stored curve near 0 narrowed the reach from ±0.25 to ±0.1 Th. On the reviewer's probe, an M+3 without a channel 0.12 Th above the window and read 0.15 Th low, inside it, was the rest's in a share of 0.980 called complete, with a curve of 0 or +0.02 Th stored; with none stored it was needed | The reach of a stored curve is the hull of the reach with no curve and the shifted one, `[min(−U, s) − e, max(U, s) + e]`, inside the match tolerance (the reviewer's second remedy; decided below). Three earlier tests that pinned the narrower reach at 0.2 Th (review 8's two `test_s1a_a_stored_curve_…` and review 9's `test_f1_the_shift_still_widens…`) move to 0.28 Th, beyond the reach with no curve, where the stored shift still widens the side it reads toward | 0.980 complete → null, `no_channel` | `test_g2_…` (five, 20 cases) |
| G3 | F4's reorder named a peak part added during a precursor-major build "not of its own peak parts", losing the advice to build again | `_check_own_read` refuses a read as another bundle's only when its path differs. A changed file list on the same path falls to the stat check, which says the files changed while the layout was built (or, in `check_digests`, since they were read) | wrong reason → "changed while … built" | `test_g3_…` (three) |
| G4 | `summarize_bundle` read a `coherence` column `MzAxis` does not ask for, and raised `KeyError` on any curve without one (every hand-made curve and the tests' own); a null level or a string m/z gave `TypeError` there. Pre-existing | The summary describes a curve without `coherence` with none, and prints a blank; G5 refuses the rest where the curve is made | `KeyError` → described | `test_g4_…` |
| G5 | A string `level` column matched no level, so a curve named with `mz_axis=` corrected nothing without a word; a float level and a string m/z were taken in | `MzAxis` refuses a `level` column that is not of an integer type, an `mz` or `shift_th` column that is not numeric, and a null in any of them | silent no-op → `ValueError` | `test_g5_…` (two, 7 cases) |
| G6 | Mutants `cols_no_mz` and `version_9` survived | A curve without `mz` refused where made and where read, and the version pinned | — | `test_g6_…` (three) |

### Decisions after the sixth Claude review of §1.5 (2026-12-26)

- **G2, decided by the session leading the review round, for the PI to confirm; it amends the fifth
  pass's F1 decision.** A stored curve is not trusted at face value, and neither is the uncorrected
  position, which an ion trap's axis may read 0.15 Th off. The reach of a curve stored and not applied is
  therefore the hull of the reach with no curve and the shifted one:
  `[max(−a, min(−U, s) − e), min(a, max(U, s) + e)]`, where `U` is `UNCORRECTED_AXIS_ERROR` at the
  brackets used (0.15 Th for the ion trap and an unknown analyzer, 0 for the Orbitrap and TOF), `s` the
  curve's MS1 shift, `e` the analyzer's error and `a` half the match tolerance. A stored curve then never
  narrows the reach below having none; it only widens it toward a shift beyond U. On an Orbitrap or a TOF
  (U = 0) it is the fifth pass's rule. On RF30, whose MS1 curve reads −0.153 to −0.103 Th, the
  reviewer's population re-run with this rule (`/var/tmp/s15-fix6/prev/prevalence6.py`, log `hull6.log`)
  gives 1,630 complete M0–M2 shares and 0.5 expected mis-counted with the curve stored, against 1,650 and
  0.7 under the fifth pass's hull, the same as with no curve stored; with M0–M7, 14,738 complete under
  either. The other remedy, trusting stored ion-trap curves as measured from the bundle's own points, was
  not taken: a curve stored for one peak list is not checked against the points of the sweep reading it.
- **G1, G5.** A curve's columns are held to their kinds where the curve is made, so a malformed curve is
  one `ValueError` everywhere it is read or named.
- **Schema and version changes:** `WINDOW_TOTALS_VERSION` 11 (`CoIsolation`'s `complete` and `status`
  change for an ion trap or an unknown analyzer where a curve is stored and not applied; the totals'
  values do not). API: no change in names. `MzAxis` refuses curves it accepted (malformed
  `ambiguous_levels`, a non-integer or null level, a non-numeric or null m/z or shift);
  `summarize_bundle`'s `coherence` may be null.

### The seventh Claude review of §1.5 (2026-12-26)

One Claude reviewer read 83cd895..3fc5751 for boundaries, science and execution (`s15g-combined.md`;
probes under `/var/tmp/claude-review/s15g-combined/probes/`). Its oracle of the reach under the hull rule
agreed with 3fc5751 on all 3,840 runs, window totals resumed between versions 10 and 11 in both directions,
and the package's own RF30 curve round-tripped with the same digest; 9 mutants of the round's lines were all
killed. It found no High or Medium defect and no regression, only three Lows on hand-made curve files and
stale comments, fixed in the session leading the round with tests in `tests/test_massspec_sweep_review11.py`
(8 of its 9 cases fail on 3fc5751; the ninth pins a numeric coherence still being read).

| # | Finding | Fix | Test |
|---|---|---|---|
| L1 | A curve whose `coherence` column is text was taken by `MzAxis` (which does not ask for one), and `summarize_bundle` raised `ValueError` | The summary reads coherence only from a numeric column, otherwise describes the curve with none | `test_l1_…` |
| L2 | `MzAxis` took a float16 `mz` or `shift_th`; the curve applied, but the summary's fit raised `TypeError` (numpy's linear algebra refuses float16) | Only float32, float64 and integer columns are numbers | `test_l2_…` (two) |
| L3 | A duplicated `level` (or `mz`, `shift_th`, `coherence`) column passed the presence check and gave `KeyError` on direct construction | Refused as a `ValueError` | `test_l3_…` (five) |
| L4 | Three comments in `sweep/windows.py` still said a stored curve replaced the uncorrected-axis widening | Reworded: U applies on no curve, stored curve or not, and a stored curve adds its shift | — |

No version changes: `MzAxis` refuses curves it accepted (float16 columns, duplicated columns), which window
totals already took as none when stored.

## The fragment isotope envelope (2026-12-25, `feat/ladder-fragment-envelope`, §1.3 of the ladder-evidence plan)

When a window transmits heavier precursor isotopes, their extra neutrons go to the fragment or to its
complement, so a fragment's monoisotopic share is less than the transmitted share and some of it is
at the fragment's M+1. The model is exact for given compositions: J_F(i) = P_F(i) · Σ_k T_k P_C(k − i),
whose sum over i is the transmitted share S.

- **`massspec.peptide.fragment_envelope`**, pure (it imports nothing of the sweep):
  `fragment_compositions` (b and y ions' neutral natural-abundance fragment and complement, from
  prefix peptides in one `natural_abundance_compositions` call; F + C is the precursor's natural
  composition exactly, labels and heavy modifications included), `fragment_envelopes` (P_F and P_C to
  the precursor envelope's length K, each row computed at a fixed width so its values are its own
  whatever it is computed beside; the fragment's own `extent` at 1 − `tail` and the `truncated` share
  past it), `joint_shares` (a loop over the shift k − i, never over ions). A global label on H or O
  is refused with the reason (since the Claude review: not modelled, reason `label_refused`). Other ion types, neutral-loss ions and peptides with a bare mass delta
  are NaN with a reason code (`REASONS`).
- **Fragment isotope channels:** `ChannelSettings.fragment_isotopes` (default 1, today's channels).
  With n > 1 each fragment channel the selection kept is followed by its isotopes 1..n − 1, at
  `ISOTOPE_MASS_DIFF` / z_f apart, the same `evidence_key` (the gate counts one ion once, tested), and
  abundance NaN. The selection (minimum m/z, precursor exclusion, acquired range, top N) is the
  monoisotopic ion's, unchanged; an isotope channel past the scan's acquired range is not a cell, as
  for any channel. The setting is in the settings' JSON and repr only when it is not 1, so a plan, a
  scorer record and every key without it are the bytes they were.
- **Every table that names a channel** (the plan's channel table, `Cells.table()`, point claims, the
  XIC trace) writes a fragment's `isotope` when its plan makes fragment isotope channels, and null
  otherwise, as before. No schema version moved: the column was nullable and is filled only under the
  new setting.
- **`QueryBatch.fragment_envelope(level=2, queries=None)`** (`sweep.fragment_envelope`): per eligible
  pair, sorted as `transmission` sorts them, and each of the query's fragment channels, J at the
  channel's isotope, with S per pair, `conditional()` (J / S, NaN where S = 0), `past_extent`,
  `truncated` and the reason; `.to_dense(dense)` lays it onto a dense view's `[Q, S, C]`. It is
  computed from the plan (each distinct sequence of the call parsed once), so no plan column was added.
  Tested equal to the pure function, and identical in scan-major in memory, on two workers, spilled,
  precursor-major on one and two workers, and on a plan written and read again.
- **Consumers.** The KL scorer refuses fragment isotopes (`score_acquisition` and `KlScorer.reduce`):
  its fragment table has no isotope column and its model is the monoisotopic ladder.
  `spectra.annotate` and `spectra.consensus` build their own settings and cannot receive the setting.
  The dense view carries `isotope` per channel already; overlap groups, shadows and the evidence gate
  treat an isotope channel as any channel (its shadows are its own). `quant.chromatogram._query_ions`
  (the retired indexed mode's) drops a fragment's isotope, and nothing calls it.
- **Unmeasured:** what n > 1 costs a sweep (n times the fragment channels, cells and shadows), and
  what `fragment_envelope` costs a batch on a real run.
- **After Codex's re-review (2026-12-25; the ladder-evidence plan's §1.3 decisions 12–18):** a plan
  records its chemistry revision (`x.massspec.sweep.chemistry`, 2) and a plan of another is refused, a
  plan from before is read only where nothing since changes it; `read` holds a plan's files to the
  digest `write` records (`x.massspec.sweep.plan_digest`, and `…isolation_envelope_digest` for a
  stored envelope), and a given envelope is held to it or to the one its queries give; the channel
  table's values are cast safely, in order, and one ion per isotope block; targets match their
  queries' charges; a plan's checked arrays are read-only. Isotope channel masses are each
  composition's own, bit for bit, whatever they are compiled beside. The gate holds a fragment
  isotope channel to what its ion and complement can carry. A shadow on the ion's own isotopes is
  neither a hit nor exposed (M7, `shadows.own_positions`), in the map, cells and the dense view; with
  isotopes to M+3 nothing changes. The co-isolation share of a query whose envelope is not known is
  unknown. No sweep schema version moved: no table's columns changed (the Claude review below found
  that the shadow values had changed, and moved it).
- **After the Claude review of §1.3 (2026-12-25; the ladder-evidence plan's §1.3 decisions
  19–25).** For the sweep:
  - **Shadows (decision 20; §1.5's S2 made here).** A shadow position on the ion's own isotope is
    neither a hit nor exposed wherever the plan places that isotope (now at both ends: an MS1 plan
    with negative `isotope_offsets` counted its own M−4) and wherever the ion has it physically
    within the position's tolerance (above the plan's highest; below its lowest where that is
    negative): `shadows.own_positions(isotope, bottom, top, mz, charge, settings)` with
    `shadows.isotope_bounds(channels, at, fragment_isotopes)`, computed for the asked channels only
    (`QueryPlan.isotope_top` and `shadows.isotope_tops` are gone). The positions excluded for a
    monoisotopic channel are the table in "Decisions after the Claude review of §1.5" above, held by
    a test; an ion alone with its envelope at 1000 Th 2+ read h = 11 and now 0. **A PI decision:
    the prototype's chance count included these positions**, so its numbers need the positions
    kept, and a ladder `feature_version` that counts shadows bumps (PR A's, on merge).
    `count="points"` and the parity tests are unchanged. `SWEEP_SCHEMA_VERSION` 13 (values of the
    shadow table changed, not its columns).
  - **The gate (decisions 21, 22).** The reach rule holds wherever the reach is known, an
    unmodelled envelope relaxing only the window test; the reach is composed for the window group's
    queries alone and kept (`QueryPlan.fragment_reach_at`), not for the whole plan in every worker
    (17.7 s and 2.2 GB at 400,000 queries before, 0.017 s and nothing measurable after, for a group
    of 50). A monoisotopic channel is not judged against its complement's reach (recorded, not
    checked).
  - **Plans (decisions 19, 23).** A plan without a chemistry revision, or of other chemistry data
    (`x.massspec.sweep.chemistry_data`), is recomputed (derived precursor m/z, MS1 channels, fragment
    m/z, envelope) and refused where it differs; `targets.parquet` is bound by a digest
    (`x.massspec.sweep.targets_digest`) that a plan of a revision must have; a plan's channels and
    envelope carry their source; copies are frozen; `from_tables` refuses channel rows that
    contradict their query. A read at 200,000 queries: 2.3 → 3.1–3.4 s, peak RSS unchanged. The
    plan digest (7.1 s at 1M queries, each read) is left as it is.
  - **`QueryBatch`**: `eligible`, `header`, `cells`, `shadows_of` and `eligible_cells_of` take the
    batch's queries alone, ascending; `fragment_envelope` gives a globally H/O-labelled query NaN
    with `label_refused` instead of raising for the batch, and envelopes are exactly 0 past their
    reach.

- **After the second Claude review of §1.3 (2026-12-26; the ladder-evidence plan's §1.3 decisions
  26–30).** For the sweep:
  - **Shadows (decision 26, the PI's bounds).** An ion's own isotopes run from its lightest form (0
    unlabelled, whatever offsets the plan places; its labels' spans when labelled) to its reach,
    past which a position is chance even where the plan places the isotope, and none below
    `OWN_ISOTOPE_FLOOR` (10⁻⁶) of its apex (`ShadowSettings.own_floor`, recorded with the shadow
    settings; YLYEIARRHPYFYAPELLYYANK 3+/4+: 20 → 10 excluded); within that, a position
    is the ion's own where the plan places the isotope or where the isotope's own mean m/z
    (`isotope_mass_defects`) is within its tolerance. One computation for the map, cells and dense
    view, `QueryPlan.own_positions_at`, kept per plan for the queries asked (0.8–1.3 ms a query the
    first time at MS2 with three fragment isotopes, 62–350 µs at MS1). The measured table above
    holds where nothing is known of the ion. `SWEEP_SCHEMA_VERSION` 14.
  - **Plans (decisions 27–29).** Every plan not read whole under its own digest is recompiled,
    fragment isotope rows included; runtime modifications are in the chemistry digest; a targets
    digest binds wherever recorded, and a plan without one refuses targets its queries cannot vouch
    for; a part's source cannot be cleared; caller arrays are copied; impossible fragment charges
    and abundances are refused. `XIC_TRACE_SCHEMA_VERSION` 4 (gated traces follow the reach rule).

- **After the fourth Claude review of §1.3 (2026-12-26; the ladder-evidence plan's §1.3 decisions
  35–47).** For the sweep: a labelled ion's lighter forms are floored by each labelled atom's
  enrichment (`ShadowSettings.enrichment`, 99 atom %, `label_enrichment` per label) and convolved
  with its natural isotopes; every label path is **experimental; needs SILAC test data** (a sweep
  warns once with `core.warnings.ExperimentalWarning` and stamps `x.massspec.sweep.experimental`);
  own positions are computed at an internal tail (the floor × 10⁻⁶), not `Isolation.tail`; the
  sweep's files are read with `partitioning=None` (a `work_dir` holding `=` failed);
  `QueryPlan.verified` is the chemistry it was given under, across pickling; `with_bounds` moves
  RT, MS1 bounds and assigned scans and keeps it; `sweep_precursor_major` verifies.
  `SWEEP_SCHEMA_VERSION` stays 14.

- **After the fifth Claude review of §1.3 (2026-12-26; the ladder-evidence plan's §1.3 decisions
  48–58).** For the sweep: a labelled ion's isotope below M0 is floored on the sum of its lighter
  forms' components there, as a natural isotope is on its bin, whether the plan places it or not
  (R10 2+ owns its M−4); a plan's RT bounds and assigned scans are copied and sealed and held to its
  query count; `labelled` is decided from the resolved chemistry (a pipe-tagged label warns), and
  `sweep_precursor_major` warns and marks as `sweep` does (`queries.begin_experimental`); a source's
  inf, a loss the settings do not make and an enrichment that cannot apply are refused; heavy atoms
  are checked in `Modification` itself; `verified` keeps its chemistry key while the registries
  stand. `CHEMISTRY_REVISION` 3 (`[INFO:x|Mod]` is `Mod`); `SWEEP_SCHEMA_VERSION` stays 14.

## Still to do

- P7: the two-pass gate is built inside a precursor-major unit (`gate_first`, above); the scan-major
  sweep still writes every match. The bucket index layout, if a profile shows the per-group index
  build mattering.
- Precursor-major: claims across units, units cut by retention time as well (for calibrated windows),
  and the dense match kernel, with the scorer. (The dense view is in: 2026-11-10, above.)
- FAIMS runs of several voltages (refused since 2026-11-10): windows keyed by voltage, and evidence
  runs counted per (query, voltage). MSX scans (refused): several isolation windows a scan.
- After scorer v1 (2026-11-11, above): FDR (q-values with π₀ = 1, PAVA PEP, sets and entrapment),
  two passes (calibrants, `rt.align`, ppm(RT), windows cut by RT), the native engine writer and verb,
  rescoring over the candidate columns, and the review's §7 decisions D4–D8 and D10–D13.
- Targets from FASTA files are built (2026-11-05): `massspec search-space`
  ([search-space.md](search-space.md)) writes a library `chromatogram extract --targets` reads, with
  decoys flagged `is_decoy` through the queries and the query summary (schemas v3) instead of the
  bench's `target_id` offset. One MS1 query per precursor at its own charge is the default since
  2026-11-07 (`--charge-range` asks for a range).
- Profile-points rule, and with it a kernel choice that sees the points within tolerance of a channel
  (above) and an evidence gate for scans without peaks; mixture fits on a scan's competing queries.
