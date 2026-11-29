# EM M-step: what counts as a site, and how much evidence a split needs

Branch `fix/em-split-evidence`, one PR, one commit per phase (P0–P6). Approved by the PI 2026-11-28. Source: bench handoff
`handoff_homopolymer_and_single_site_splits.md` (2026-11-28, ledger #84 / #85), reviewed against the code. The PI's
decisions of 2026-11-28 are folded in.

## Status (2026-11-28)

Built on `fix/em-split-evidence`, one commit per phase: P0 `9bf4761`, P1 `a04f312`, P2 `1483d14`, P3 `f12cbc1`,
P4 `a6b671f`, P5 `99fe010`, P6 (profiles, CLI, report, docs, bench). The three-gene golden digests are unchanged at
every phase. Departures from the plan as written, found while building it:

- The homopolymer-same relation of P3 holds only pairs that differ in at least one run length. A pair the same over
  its shared span is `fold_same`'s to decide; letting the length rule decide it folded children under
  `fold_same=False`.
- `sample_units` is an `MStepParams` field, not an `EmParams` one: the worker needs it, replay rebuilds it from the
  round's record, and the resume check covers it with the rest of the M-step.
- A lineage row's `round` is its CHILD's round (`refine._lineage_table`), which `results.split_history` reads.
- The report's sample-route dispersion is the median chi-square per df over the sites the route tested and did NOT
  split: those are what its null describes. Real sample-structured alleles would inflate a median over every site
  (6.9 on the synthetic corpus below).

### Synthetic validation (`scripts/bench-em-loop.py build-splits`, 40 genes, 12 samples, 4 rounds, ORF seeding)

Planted truth per gene, scored by `bench-em-loop.py score`. Hotspot genes are deep (960 reads): a G6 run read as
G5 or G7 in 10–30% of reads in every sample, so its shorter and longer alleles exclude each other as at the real
hotspots. The other genes have 120 reads: a lone SNP at 25–45%; a G6 → G4 length allele in 80% of the reads of
samples 0–3 (8% hotspot error elsewhere); a SNP in 75% of the reads of samples 0–1 (~12% pooled); plain.

| profile | hotspot kept whole | lone SNP recovered | sample length allele | sample rare SNP | plain kept whole | wall |
|---|---|---|---|---|---|---|
| default | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 66 s |
| pure-covariance (main's rule) | **2 / 8** | 0 / 8 | 8 / 8 | 0 / 8 | 8 / 8 | 69 s |
| strict | 8 / 8 | 5 / 8 (bar 0.3) | 8 / 8 | 8 / 8 | 8 / 8 | 68 s |
| sensitive | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 69 s |

Under main's rule the deep hotspots split falsely (6 of 8, the em_261125 failure), the lone and sample-structured
SNPs are never sorted, and the 2-base length allele splits only because main splits any run written at two columns.
This corpus has no noisier cases where `sensitive` should cost precision; that is for the bench.

### The opt-out is exact (`scripts/bench-em-loop.py`, the standard 5,000-read corpus, 3 rounds, native E-step)

Main (`4b471b9`) against this branch under `--split-profile pure-covariance`: every table a node depends on — each
round's assignments, nodes, node membership and templates, and the final clusters and membership, 14 tables — is
byte-identical, for kmer and for ORF seeding. (The evidence tables gained columns and are not compared.) Wall time is
unchanged: kmer 211.5 s on main, 212.4 s pure-covariance, 210.1 s default; ORF 56.0, 57.4 and 57.0 s.

### Review (Codex, 2026-11-28): five findings, all fixed

1. *A run's allele depended on where an aligner placed it* (P1-grade). Lone sites grouped reads by exact column
   pattern, so one deletion placed at two columns of a run was two alleles. A uniform 30% deletion in 12 samples,
   placed at the run's first column in six and its last in six, split 1,020 / 180 at p 9.5e-18. Now a site of gap
   columns reads each read's allele as its net length change (`covariance.site_alleles`), for gating, labelling and
   the per-sample counts alike: the uniform case is one node (V 0.00), and a KO-only allele placed two ways splits.
   **Measured limit, left as a follow-up:** placements spread over three or more columns of a run still defeat the
   per-column PWM. Over three, the split is made but each column's consensus vote calls the base, so the two
   children emit the same run and the sameness fold rejoins them; over six, no column reaches candidacy (4.7% each).
   The general fix is to normalize indel placement within runs when reads are projected.
   **Measured on em_261125 (native E-step), it does not arise there.** Replaying 300 random round-12 templates with
   >= 50 reads (median 106, p90 462, max 14,244) and the seven named in the handoff, every homopolymer length allele
   carried by >= 5% and >= 10 of the reads covering its run — 257 alleles in 140 templates (175 one-base deletions,
   58 one-base insertions, 20 two-base, 4 larger; runs of 2 to 12+) — uses ONE placement: every carrier's change is at
   the same column(s). Atp11b's 2-base deletion (an A12 run, 17 of 52 reads) included. The same counting on a
   synthetic run with deletions deliberately spread over three columns reports three placements, so the instrument
   can see dispersion; edlib's traceback simply places a run's change consistently. Normalization stays a follow-up,
   now low priority; a run whose E-step was minimap2 (the shipped default aligner) has not been measured.
2. *`split_history` lost ancestry through final merges and folds.* It now starts from every node that contributed
   reads: the cluster's own, each the final merge absorbed, each the closing fold folded in.
3. *The beta-binomial test stopped working from a null dispersion of 0.4*: its fixed optimizer starts all fell
   below rho0. Starts now spread over the alternative's own interval; the CLI accepts at most 0.9.
4. *The bench scored discarded alleles as recovered*: unassigned reads (cluster -1) could count as the allele's
   cluster. They stay in the denominator and are never a cluster.
5. *The offline screen ignored the run's recorded units.* It now groups by them by default (`--per-sample` and
   `--sample-units` choose otherwise).

## Context

em_261125 (PR #117, 9.43M reads) has two kinds of oversplitting and one kind of undersplitting.
- **Homopolymer-length splits.** These are 44% of all splits in every round from round 2 on. They produce 862 frameshifted satellite
  clusters (36,827 reads).
  - 95% are one run counted twice: a single length change written at two columns of the same run, and those
    two columns co-vary perfectly with each other.
  - Per-site error hotspots run at 2–25%, and no run-length error curve captures them.
- **Lone variants are never sorted.** 226 one-node templates hold a substitution at ≥ 20% with ≥ 20 minor reads.
  Among them are genotype-perfect alleles (Mkrn1, Rab3ip) and paralog pairs (Dynlt2a, Tssk6). A split currently needs
  a covarying partner column, and these have none.

The goal is defaults that keep real variation and discard methodological noise. Variation that differs between
samples (mice) counts as biological evidence; this is the PI's prior. Every mechanism can be tuned both ways, and
there is a preset for either direction.

### The data, per template

These are the objects the rest of this plan refers to.

- **PWM.** The M-step pools a template's assigned reads into a position weight matrix over *frame columns*
  (`ConsensusResult.pwm`, shape `(F, 5)`: A/C/G/T/gap).
- **Candidate columns.** `columns.column_stats` summarises each column. `candidate_columns` admits those with a
  significant minor allele (BH over the eligible columns).
- **Read states.** Each read gets a sparse state at the candidates: major / allele / unobserved (`covariance.ReadStates`).
- **Edges.** `covariance_graph` tests every co-occurring candidate pair on a weighted 2×2 table, applies BH, and
  keeps the significant pairs as edges.
- **Signatures.** `quasi_cliques` groups edges into *signatures*, which are column sets.
- **Patterns.** `resolve_signature` grows *patterns* (allele vectors over a signature) and labels each read with one.
- **Nodes.** A read's tuple of labels across signatures is its *state-tuple*. Each surviving tuple becomes a *child*:
  a consensus on the pooled plan. Children are then folded (`fold_same`) into the output nodes.
- **Kin guard.** In the merge after the M-step, two templates separated by the same M-step split (*kin*, through the
  lineage) may not merge unless they are the same sequence (`kin_exempt="same"`).

### Where each phase acts in the loop

```
round r:  templates ─► E-step ─► M-step (per template) ──────────────────────────────────────────┐
  pooled PWM ─► column_stats [P0 site_id] ─► candidates ─► pair 2×2 [P1 no same-site pairs]        │
    ─► BH ─► [P2 effect size] ─► edges ─► quasi-cliques = signatures                               │
    ─► [P3 resolve on non-homopolymer columns; homopolymer-only signatures not resolved]           │
    ─► sites in no signature: [P4 frequency route] [P5 sample route] → two-state signatures        │
    ─► state-tuples ─► children ─► fold_same ─► [P3 homopolymer-same fold] ─► nodes ◄──────────────┘
  ─► graph ─► merge (kin guard "same", unchanged) ─► reseed ─► templates r+1
final:    merge (at the run's edit cap, NOT exact_only) ─► rebuild ─► relate ─► closing same-fold
```

## Numbers the PI asked for: reads per genotype and per mouse

Source: `results/split_siblings_em_261125.tsv`. The test is a chi-square of the minority share over mice with ≥ 5 reads
in the pair; V is Cramér's V. Mice 1–4 are KI, 5–8 KO, 9–12 WT.

| pair | KI | KO | WT | per mouse (minority/total) | chi² p | V |
|---|---|---|---|---|---|---|
| Atp11b 14014/14015 (D2 in a run) | 2/35 (6%) | 16/24 (67%) | 2/18 (11%) | KI 1/15 0/8 0/5 1/7 · KO 4/4 1/2 7/7 4/11 · WT 0/3 1/6 1/9 0/0 | 2.9e-5 | 0.69 |
| Ccl27a 21602/21603 (subs in runs) | 0/49 | 43/44 (98%) | 0/51 | KO 8/8 17/18 1/1 17/17, every other mouse 0 | 3e-25 | 0.98 |
| Spa17 1411763/1411765 (graded) | 16/369 | 11/229 | 20/469 | 4/233 … 7/28 … 8/112 | 6.7e-7 | 0.22 |
| Spa17 1411763/1411764 | 33/386 | 14/232 | 32/481 | | 0.054 | 0.13 |
| Tcp1 1605568/1605569 | 711/6520 (11%) | 293/2577 (11%) | 364/3455 (11%) | 10–16% in every mouse | 0.045 | 0.04 |

Every sibling pair by class (count passing / pairs tested):

| class | pairs | p < 1e-3 | p < 1e-3 & V ≥ 0.2 | p < 1e-3 & V ≥ 0.3 | p < 1e-4 & V ≥ 0.3 |
|---|---|---|---|---|---|
| homopolymer only | 620 | 4 | 4 | **2** (Atp11b, Ccl27a) | **2** |
| end only | 93 | 0 | 0 | 0 | 0 |
| sequence variant | 644 | 56 | 55 | 54 | 53 |
| isoform | 18 | 3 | 3 | 3 | 3 |

So a sample test at p < 1e-4 with V ≥ 0.3 keeps both real homopolymer-class alleles and none of the uniform
homopolymer errors. Spa17 is graded and is excluded by V.

### Which test: the screen (PI asked, 2026-11-28)

Real data: the 1,375 sibling pairs. The homopolymer-error class (618 pairs, without Atp11b and Ccl27a) serves as an
empirical null. Simulation: real per-mouse depth profiles under nulls (binomial, beta-binomial ρ 0.01–0.03, and PCR
duplicates whose copies share the molecule's state) and under alternatives (KO-only, 2 heterozygotes, 1 private
heterozygote, graded).

| test | real nulls p < .05 / .01 / .001 (expected .05/.01/.001) | detections, threshold set on the null | PCR-dup null, shallow (α 1e-4, +V) | Atp11b-like power, shallow | private het power, deep |
|---|---|---|---|---|---|
| Pearson χ², mice ≥ 5 reads | .068 / .018 / .0032 | 56 variant | 5.0% | 62% | 81% |
| G-test | .092 / .026 / .0065 | 58 | — | — | — |
| exact conditional (Monte Carlo) χ² | .066 / .018 / .0032 | 57 | — | — | — |
| max-cut (best split of mice into 2 groups) | .066 / .021 / .0032 | 58 | — | — | — |
| Tarone overdispersion Z | .053 / .028 / .011 | 60 | — | — | — |
| beta-binomial LRT, ρ₀ = 0 | .139 / .099 / .084 (unusable) | — | — | — | — |
| leave-one-mouse-out χ² | — | — | 0% | 37% | **0%** |
| **dispersion-adjusted χ², ρ₀ 0.01** | **.024 / .003 / .0016** | 53 at the default gate | **2.0%** | **61%** | **78%** |
| beta-binomial LRT, ρ₀ 0.01 | .011 / .000 / .000 | 53 at the default gate | 0% | 50% | 78% |

What the screen says about the assumptions:

1. **The form of the test hardly matters for discrimination.** All valid omnibus tests detect 56–60 variant pairs once
   each threshold is set on the same null. A max-cut test, aimed at the genotype-like alternative, is no better.
2. **The large-sample χ² approximation is mildly anti-conservative on real errors** (3× nominal at p < 0.001). The
   exact Monte Carlo test is no better calibrated.
3. **An exact-homogeneity null fails at depth.** Any technical per-sample difference becomes significant: 31% false
   positives at ρ 0.01 with ≥ 1,000 reads. The effect floor (V ≥ 0.3) brings that to 0%.
4. **Reads are not always independent molecules.** When PCR copies share a state (slippage early in amplification),
   every read-level test is 50–130× anti-conservative at shallow depth, and V cannot help there. This library shows
   no sign of it (median χ²/df 0.97), but another library could. A null that tolerates a little dispersion halves the
   problem (adjusted χ²) or removes it (beta-binomial LRT).
5. **Leave-one-mouse-out removes single-mouse artefacts, but it can never keep a private allele.** Rejected.
6. **Mice are assumed to be individuals.** Technical replicates entered as samples would make technical variance look
   biological. This is documented, and the route can be turned off.

Choice: the dispersion-adjusted Pearson χ², on by default.
- Each mouse's variance is n·p(1−p)·(1 + (n−1)·ρ₀), with ρ₀ = `sample_split_overdispersion` (0.01). This is the same
  ρ the candidacy test already uses (`MStepParams.overdispersion`).
- The p-value is taken over mice with ≥ 1 read; V over mice with ≥ 5 reads, so that the effect estimate is stable.
- It is closed-form and costs microseconds a site.
- `--sample-split-test beta-binomial` is the duplicate-robust option, at about 80 ms a site and less power at shallow
  depth. It is applied after the effect floor, so it runs only on sites that already pass V.

## Decisions (PI, review, and departures from the handoff)

1. **Sample-aware splitting is on by default** (PI 2026-11-28). It is a route for sites with no covarying partner (P5).
   Each split it makes is tagged. A later genotype test on such a cluster is selection-biased, and the tag says so.
   - The test is a dispersion-adjusted χ² with an effect floor, chosen by the screen above.
   - `strict` keeps the route on at a higher bar, consistent with the prior; `--no-sample-splits` and
     `pure-covariance` turn it off.
   - It does nothing in a run with fewer than two samples.
   - **Consequence, stated in the docs and the manifest:** under the default, the de novo reference depends on the
     sample sheet. Two runs of the same reads with different sample sheets can give different clusters.
     `--no-sample-splits` gives a reference that depends on the reads alone.
1b. **Sample units are flexible without re-demultiplexing** (PI, 2026-11-28).
   - What the route treats as one biological individual is a *unit*. By default a unit is a demux sample, i.e. one
     `sample_name`. Demux already collapses rows that share a name, so technical replicates (several barcodes or flow
     cells of one animal) given one name are already one unit.
   - `transcriptome cluster --sample-units FILE` (em modes) overlays this at clustering time. A TSV of `sample_name`,
     `unit` may regroup samples, merge replicates entered under different names, or exclude a sample from the test
     (`unit` = `-`; its reads are still clustered).
   - Only the sample route reads units.
   - The resolved mapping and its digest are recorded in `params.json` and the manifest, and checked on resume.
   - Exploring assumptions without re-running: the per-sample site tables (`mstep/sample_sites`, P5) are kept per
     *sample*, so `screen-sample-tests.py --sample-units OTHER.tsv` re-tests every site under another grouping offline.
   - Re-clustering under another grouping can start from round 1. The sample route is off there
     (`single_site_from_round` 2), and the resume check (P0) compares only the parameters each finished round
     actually used. So copying `corpus/`, `seed/` and `rounds/r01/` to a new directory and resuming with the new
     units reuses the seed and the round-1 E-step, the most expensive stage (2.9 h at 9.4M reads).
   - Out of scope: relabelling samples after demux for every downstream stage (quant, align, viz), and a
     `--fork-from RUN --from-round R` command. Recorded as follow-ups.
2. **Profiles plus per-flag overrides** (PI): `--split-profile {strict, default, sensitive, pure-covariance}`.
   `pure-covariance` reproduces main exactly.
3. **Homopolymer-only splits are stopped where they are made, inside the M-step, so nothing later has to undo
   them** (review finding 1; P3 has the full specification).
   - The handoff drops all-homopolymer signatures. That is not enough: homopolymer-only siblings also come out of
     signatures that hold a real site, and out of three other routes (P3's table).
   - P3 stops them in two places:
     - at the *patterns*: homopolymer columns never distinguish a pattern;
     - at the *children*: siblings whose emitted sequences differ only in run length are one node.
4. **So the merge keeps its kin guard as it is (`"same"`), and the handoff's `kin_exempt="homopolymer"` is not built.**
   - After P3 the only homopolymer-only siblings the M-step emits are deliberate: sample-route splits like Atp11b (P5).
     An exemption would merge exactly those back the next round, and the M-step would split them again, every round.
   - Building it would also need a new edge column, a graph-table version bump and resume backfills.
   - It is deferred, with ledger #55's edit-type-aware merge cap.
   - Correction to the handoff, recorded in the docs: the final merge runs at the run's cap (`rounds.py:1994`), and only
     the closing fold is exact.
5. **The effect-size floor is applied after BH, not before** (finding 3).
   - Pearson χ² = n·φ², so filtering on φ before BH selects on the test statistic. It can also *add* edges on
     small templates (shown on a 20-read case).
   - BH runs over today's family, then `strong` is required, so the edges are always a subset of today's.
   - Same-site pairs (P1) do leave the family. That filter is structural, as with PR #117's eligible family.
6. **Within-run exclusion uses `site_id`, independent of `homopolymer_min_run`** (finding 5). Two gap columns in one
   run are one site whatever the threshold. `homopolymer_min_run` governs only the suppression (P3) and does not
   change `is_hp` or ε (finding 6).
7. **The single-site round gate comes from `round_index` in `refine_one_template`, not from a per-round params
   record** (finding 12). Replay already passes the round, so the loop and replay derive the same value.
8. **M-step parameters are checked on `--resume`** (finding 8). Today any M-step field can change mid-run silently.
   The check is like the E-step's: a field missing from a record reads as its value from before (one shared map).
9. **The guard against the E-step undoing a split** (finding 11). Rounds 2+ let a ≥ 20×-better-supported
   template take a read inside the 5-nat near-tie window. A homopolymer site is worth ≈ 4.6 nats, which is inside
   that window. So both lone-site routes require a minor share above 1/(1 + `support_ratio`) (4.8%), and `EmParams`
   refuses a floor below it.

## Design by phase

All kernel work is in `constellation/sequencing/transcriptome/cluster/denovo/em/`. Each new behaviour is an `MStepParams` field
added in the five places PR #117 used: the field, `kernel_kwargs()`, the kernel signature, the `refine_template`
wrapper, and its pass-through. Each also gets a legacy default, so that replay and resume read a record without the field as before.

### P0 — Plumbing (no behaviour change)
- `mstep_pool.MSTEP_LEGACY_DEFAULTS`: one map holding the backfills now in `replay._mstep_params` plus this PR's fields.
  `replay.py` and the new resume check both read it.
- `rounds._check_mstep_state`, called from `_loop` beside `_check_estep_stamp` / `_check_merge_state`.
  - For each finished round, compares the parameters that round actually used with the invocation's, after the
    legacy map. A round-gated route below its `from_round` used nothing, so its fields (and `sample_units`) are not
    compared there. That is what makes a fork after round 1 legitimate.
  - Exempt: `min_aa_length`, which is annotation only.
  - Refuses and names the fields that differ, and the round.
- φ is computed once in `covariance.py` (`CovarianceGraph.edge_phi`); `evidence.py` reads it in place of `_phi_log_odds`.
- `ColumnStats.site_id` (int32, per frame column) is computed in `column_stats`.
  - Runs come from the major-allele string, using `homopolymer_runs`' grouping.
  - A gap-major column joins an adjacent run whose base matches its best voted base, and otherwise is its own site.
    That way an inserted base of another letter cannot cut a run in two, and a column with no base votes cannot
    invent an A run (finding 5).
  - `hp_run` / `is_hp` / ε are untouched.
- `sample_id` rides in the M-step unit projection (`mstep_pool.py:842-849`) and replay's `AssignmentLocator`. It
  becomes `member_sample` (an `(M,)` array) passed to the kernel, which does not read it yet.
- New counters go in `evidence.KERNEL_COUNTERS` and `KERNEL_COUNTERS_ADDED`. `mstep/columns` gains a nullable
  `signature_kind` (`clique` / `leftover` / `homopolymer_unresolved` / `single_site` / `sample`; null before). This
  also makes visible the existing `quasi_cliques` leftover singletons, which bypass every gate (finding 14).

### P1 — A homopolymer run is one site
- `covariance_graph(..., site_id=None)` takes a generic `(V,)` array, where −1 means "a site of its own". Pairs of gap
  columns that share a site are never tested and leave the BH family. Homopolymer semantics stay in `columns.py`.
- `MStepParams.homopolymer_one_site = True` (legacy False). Counter: `n_pairs_same_site`.

### P2 — An edge needs an effect size
- After BH, `hit &= strong`, for allelic × allelic pairs only. Cross-route tables mix denominators, so φ is undefined
  there; self-edges and coverage are untouched.
  - Co-occurring pairs: φ ≥ `min_linkage_phi`.
  - Depleted pairs: observed ≤ `depletion_max_ratio` × expected, or −φ ≥ `min_linkage_phi` (finding 4: a strong
    50/50 exclusion must not fail on the ratio).
- `min_linkage_phi = 0.5`, `depletion_max_ratio = 0.25`. φ = 0 turns off both tests (legacy 0).
- Significant-but-weak pairs are written to `mstep/covariance` with `below_linkage = true`, so Tcp1-style checks stay
  possible. Counter: `n_pairs_below_linkage`.

### P3 — Homopolymer length is not evidence on its own

**Principle.** A difference in homopolymer run length, on its own, is never what separates two nodes, unless the
sample route (P5) found it differs between animals. The rule acts at the two places in the kernel where a split is
made: when patterns are chosen, and when children become nodes. Both are behind `MStepParams.homopolymer_splits =
False` (default; legacy True, which leaves the kernel byte-for-byte as on main).

**Where homopolymer-only siblings come from, and what stops each.** The row "kin guard" says what the merge must then
do with the pair.

| source (today) | example | stopped by | kin guard |
|---|---|---|---|
| one run's length change written at two columns, which co-vary with each other | Tubb4b 479, Chchd6, 1700010I14Rik | P1: same-site pairs get no edge, so there is no signature; P5 then tests the run as one site | nothing to guard |
| homopolymer columns of *different* runs co-varying weakly (low-quality reads) | Tcp1 (φ −0.03) | P2: weak edges dropped. If an edge survives, the signature has no resolving column (step 2 below) | nothing to guard |
| a homopolymer pattern inside a signature that also holds a real site | SNP + G5→G4 + 12% hotspot: 4 nodes today | step 2: homopolymer columns do not distinguish patterns; step 5: the fold, if one is emitted anyway | nothing to guard |
| a gap state at a *substitution* column (a deletion error aligned at the SNP) | a third pattern at an SNP next to a run | step 3: a gap there is "unobserved" | nothing to guard |
| a `quasi_cliques` leftover singleton that is a homopolymer column | a star's leaf | step 2: no resolving column | nothing to guard |
| children that differ at a real site **and** at a homopolymer | consensus flips at a ~50% hotspot | not a homopolymer-only pair; the split is real | protected, correctly |
| a deliberate sample-route split of a run | Atp11b (KO 67%) | not stopped (P5); exempted from the fold (step 5) | **must stay protected**: `"same"` does this; `"homopolymer"` would undo it |

**The kernel, step by step.** These steps go in `refine_template_with_internals` between `quasi_cliques` and node
emission. Unchanged steps are kept as they are.

1. *Classify candidate columns.* With `cols = cand.columns`:
   - `hp_site = stats.is_gap[cols] & (stats.hp_run[cols] >= homopolymer_min_run)`, an `(V,)` bool. A gap is either
     allele (deletion or insertion column), in a context run of at least `min_run`.
   - `is_hp` and ε are not touched.
   - A minority insertion of a *different* base inside a run has context `hp_run` 1, so it is not `hp_site`. It is an
     inserted base, not a length change, and stays evidence.
2. *Resolve each signature on its resolving columns.* For each `s` in `quasi_cliques(...)`:
   - `res = s[~hp_site[s]]`.
   - If `res` is empty, the signature is `homopolymer_unresolved`. It is recorded and is not resolved.
   - Otherwise `resolve_signature(states, res, eps=cand.eps[res], ...)`. The homopolymer members stay in the
     signature (they joined it through edges, and the record shows them) but give no pattern any state.
   - Invariant: `assignments[j].columns == resolved[j]`. Every later step that reads signature columns uses
     `resolved`: `declared`, `_sig_eps`, `_tuple_patterns`, the allele string. So a node's `allele_string` and
     `declared_variants` list only columns that distinguish it.
   - The homopolymer columns still end up in the children's consensus, from each child's own reads. So a real allele
     that includes a length change emits it.
3. *A gap at a substitution column says nothing.* `resolve_signature` gains `gap_unobserved: (S,) bool`, set for
   resolving columns that are not gap columns (`~stats.is_gap[res]`).
   - There, a read's gap state (allele 4, stored as 5) becomes `UNOBSERVED` before `_lloyd`, so it contributes 0 to
     every pattern, as an N does.
   - Without this, a deletion error aligned at the SNP column is a third state, and BIC can grow a third pattern from
     it (finding 10).
4. *Tuples and the small-tuple fold* are unchanged, over the resolved assignments.
5. *The homopolymer-same fold of children.* `_same_groups` takes a relation, where `related[i, j]` is true when
   `same_children` says i and j are the same (as today), or `homopolymer_equivalent` (below) says their emitted
   sequences differ only in run length, with ends within the same tolerances.
   - Exemption: a pair whose tuples differ at a sample-route signature is never related by the homopolymer rule.
     Byte-identical sample children still fold as same, since that split separated nothing.
   - Grouping stays pairwise-complete, heaviest first. Each member must be related to every member, so a chain of
     tolerances cannot join two children that differ in more than either pair does.
   - A folded group is pooled and its consensus rebuilt on the pooled plan, exactly as `fold_same` does now. Its run
     lengths are therefore the majority of its pooled reads.
   - Counters: `n_folded_same` (related to its head by sameness) and `n_folded_homopolymer` (by the run-length rule).
   - Step 2 is the mechanism and step 5 the guarantee. With step 2 alone, a leak by another route would still emit a
     satellite. With step 5 alone, homopolymer patterns would take `max_nodes` slots and could push a real tuple into
     the small-tuple fold. So both are kept.
6. *Records.*
   - `KernelInternals` gains `hp_site`, `resolved` and `signature_kind`, plus the per-child relation to its head
     (`fold_kind`).
   - `mstep/columns` gains `signature_kind` and `resolving` (a nullable bool: the column distinguished patterns).
     `signature` keeps its meaning (the `quasi_cliques` index), so bench scripts that read it are unchanged.
   - `n_signatures` counts resolved signatures; `n_signatures_homopolymer` counts unresolved ones.

**The sequence rule.** Every child is on one column plan, so two children can be cut at the same plan columns at
*both* ends of their shared span, `[max(start_i, start_j), min(end_i, end_j))` in frame columns.
- `same_children` already measures the 5′ offset that way, in bases (`bases()`); the 3′ offset is measured the same
  way at the other end.
- Extent outside the shared span is judged against the tolerance exactly as `same_children` judges it.
- Inside the span the two emitted strings are compared by `homopolymer_equivalent(a, b, *, min_run) -> int | None`,
  a leaf in `denovo/variants.py` beside `homopolymer_runs`. It takes two strings that cover the same region, and
  the deferred graph-side measure can call it on an edge's two cores.
- It needs no alignment, and the answer does not depend on how an indel was placed within a run:
  - Run-length encode both: letters and lengths.
  - Any difference in the letter sequences means `None`: the pair differs by a substitution, or by an inserted or
    deleted base of a new letter.
  - At each run whose length differs by Δ, all of these hold:
    - `max(len_a, len_b) ≥ min_run` (with min_run 2, A → AA counts; a base out of nothing does not);
    - neither neighbouring run differs with the *opposite* sign. GGGAA/GGAAA is one substitution (likelihood ≈ 1.5e-3)
      rather than two length errors (≈ 1e-4), so it is `None`;
    - |Δ| adds to the returned count.
  - Same-sign changes in neighbouring runs (GGGAA → GGGGAAA) are two length changes, accepted.
  - A run cut by the span's edge is cut at the same plan column in both children, so a length difference inside the
    span is a real difference and counts.
- Cases fixed in tests (strings already cut to the shared span):

| a | b | result |
|---|---|---|
| GGGG | GGGGG | 1 |
| AT | AGT | None (new letter) |
| CTC | CC | None |
| GGGAA | GGAAA | None (boundary shift) |
| GGGTA | GGTAA | 2 |
| ACCCCG | ACCCGG | None (boundary shift at the last run) |
| AAACCCTTT | AACCCCTT | None (a shift at both boundaries) |
| AAAGGGG | AAAAGGGGG | 2 (same sign) |

- A child that ends 2 nt beyond the other at 3′ (ACTT vs ACTTTT on the plan) compares ACTT with ACTT: 0 edits, with
  a 3′ offset of 2 judged against the tolerance.

**Worked example** (finding 1's scenario). 1,000 reads; a real C>T SNP at 20% that carries G5→G4; a G5 hotspot
erring at 12%.
- On main the signature {SNP, G-run} gives patterns (=,=) 704, (T,−) 176, (=,−) 96 and (T,=) 24. That is 4 nodes,
  two of them homopolymer satellites, and the kin guard then protects them in every later round.
- Under P3, step 2 resolves on {SNP} alone: patterns (=) 800 and (T) 200, 2 children.
  - The major child's G run is called G5 (704 v 96) and the minor child's G4 (176 v 24).
  - They differ at the SNP, so step 5 does not fold them: 2 nodes.
- With step 2 switched off (the unit test of step 5 alone), the 4 children fold pairwise: (=,−) into (=,=) and (T,=)
  into (T,−). The same 2 nodes come out.

**Under `homopolymer_splits=True`** steps 2, 3 and 5's homopolymer relation are off, and the kernel is main's. In
addition, each homopolymer run becomes eligible for the P4 frequency route as one site. Without that the flag could
re-enable only the multi-run read-quality class, because a real length allele within one run gets no edge under P1
(finding 13).

**Cost.** Step 2 makes resolution slightly cheaper (fewer columns). Step 5 is O(children² · L) only for templates
that emit ≥ 2 children (≤ 28 pairs, and an RLE of each consensus once): microseconds, against the consensus builds
that dominate the M-step.

### P4 — Single-site frequency route
- After `quasi_cliques`, consider *lone sites*: the sites whose columns are in no signature, or only in a
  `homopolymer_unresolved` one.
  - A homopolymer column inside a *resolved* mixed signature is not a lone site. It rides with that signature's real
    site, and the children's consensus carries it.
  - A site's columns are the candidates sharing its `site_id`. A run's deletion and insertion columns are one site,
    whose state is the read's dominant departure pattern there.
- A lone site gets a two-state signature (its dominant minor allele against everything else, not BIC-grown;
  finding 10) when all of these hold:
  - it is an allelic candidate (passed BH at `q_candidate`);
  - it is a substitution, or a non-homopolymer indel under `single_site_indels`, or a homopolymer run under
    `homopolymer_splits`;
  - `minor_frac ≥ single_site_min_frac` (0.2) and `n_minor ≥ single_site_min_reads` (20);
  - it was not budget-dropped and is not a terminal-extension column (an explicit mask; finding 15).
- At most `single_site_max_sites` (3) per template, strongest first.
- `single_site_from_round` (2) is gated in `refine_one_template`: below it the kernel is called with the route off.
- The minor node must keep ≥ `single_site_min_reads` after resolving. New function `covariance.resolve_site`.
  Counter: `n_signatures_single_site`.

### P5 — Sample-structured site route (PI, 2026-11-28)
- Consider the lone sites (as defined in P4) that P4 did not take: homopolymer runs, and substitutions or indels
  below the frequency bar.
- Per site, build a samples × {minor allele, other} table. Split (two-state, as P4) when all of these hold:
  - at least 2 samples are tested;
  - the `sample_split_test` p-value is below `sample_split_alpha` (1e-4). The test is `adjusted-chi2` (default) or
    `beta-binomial`, as chosen by the screen above, and its p is taken over samples with ≥ 1 read;
  - Cramér's V ≥ `sample_split_min_effect` (0.3), over samples with ≥ `sample_split_min_sample_reads` (5);
  - `n_minor ≥ sample_split_min_reads` (10);
  - minor share ≥ `sample_split_min_frac` (0.05, held above 1/(1 + support_ratio)).
- The test functions are leaves in `covariance.py`: `sample_heterogeneity(x, n, *, test, overdispersion)` →
  `(p, V, chi2_per_df)`.
- Every tested site goes to compact evidence `mstep/sample_sites`: template, site columns, sample id, n_minor, n_total,
  statistic, p, V, split. At ≤ 12 rows a site this is small, and it lets the screen be repeated at scale on every lone
  site rather than only on split siblings.
- The report shows the round's median χ²/df over tested sites, which is the run's own dispersion. It warns above 1.3
  and suggests `--sample-split-test beta-binomial` or a larger ρ₀.
- Same round gate as P4.
- `sample_id` is read only here. It never reaches the E-step, consensus, merge, or the other routes.
- Units: `EmParams.sample_units` holds the resolved `(sample_name, unit)` pairs, or `None` for one unit per sample.
  - It is built in `_em_params` from `--sample-units` and the demux `Samples` container (`load_samples`).
  - A name not in the run is an error; a sample not listed is its own unit.
  - The M-step worker turns `sample_id` into a unit index through a small lookup array; replay rebuilds the same array
    from `params.json`.
  - The test pools reads by unit, while `mstep/sample_sites` stays per sample so that it can be regrouped offline.
- The minority child will also hold the other mice's error reads at that site (KI/WT 2 + 2 for Atp11b). That is unavoidable
  per read, and documented.
- Tag:
  - `signature_kind = "sample"`;
  - `mstep/templates.split_kinds`;
  - read API `results.split_history(run, cluster_id)`, which walks the lineage back and lists each ancestor split's
    kinds, so downstream analysis can exclude or adjust sample-route clusters.
- Counter: `n_signatures_sample`.

### P6 — Profiles, CLI, report, docs, bench
- `em/profiles.py`, pure Python: `SPLIT_PROFILES` maps a name to field values. Choices are hard-coded in the parser,
  as for `--organism-profile`.
- Each new flag defaults to `None`. `_em_params` resolves explicit flag > profile > `default` *after*
  `_reject_inapplicable`, so user flags and profile values never mix up.
- `EmParams.split_profile` records the name. Resume compares the resolved fields, never the name.

| field | flag | strict | **default** | sensitive | pure-covariance |
|---|---|---|---|---|---|
| homopolymer_one_site | (profile only) | on | on | on | off |
| min_linkage_phi / depletion_max_ratio | `--min-linkage-phi`, `--depletion-max-ratio` | 0.7 / 0.15 | 0.5 / 0.25 | 0.3 / 0.4 | 0 (off) |
| homopolymer_splits | `--homopolymer-splits/--no-…` | off | off | off | on |
| homopolymer_min_run | `--homopolymer-min-run` | 2 | 2 | 2 | — |
| single_site_min_frac / min_reads | `--single-site-min-frac`, `--single-site-min-reads` | 0.3 / 30 | 0.2 / 20 | 0.1 / 10 | 0 (off) |
| single_site_indels | `--single-site-indels/--no-…` | off | off | on | off |
| single_site_from_round | `--single-site-from-round` | 2 | 2 | 2 | — |
| sample_splits | `--sample-splits/--no-…` | on | on | on | off |
| sample_split_test | `--sample-split-test {adjusted-chi2,beta-binomial}` | beta-binomial | adjusted-chi2 | adjusted-chi2 | — |
| sample_split_alpha / min_effect | `--sample-split-alpha`, `--sample-split-min-effect` | 1e-5 / 0.5 | 1e-4 / 0.3 | 1e-3 / 0.2 | — |
| sample_split_overdispersion | `--sample-split-overdispersion` | 0.03 | 0.01 | 0.01 | — |
| sample_split_min_reads | `--sample-split-min-reads` | 10 | 10 | 5 | — |
| sample_units | `--sample-units FILE` | (not set by profiles: one unit per sample unless given) | | | |

- Only `default`'s sample thresholds are measured (above). The other profiles' values are unmeasured until the
  P6 sweep, and their help text says so.
- Help text uses the `"em: …"` style. Every new flag goes in the `banned` list outside `--mode em-*`.
- A flag that the resolved settings ignore is an error (the project rule). Examples: sample flags under
  `--no-sample-splits`, and single-site flags at `--single-site-min-frac 0`.
- `EmParams` refuses a lone-site floor at or below 1/(1 + support_ratio), naming `--support-ratio`.
- Report (`diagnostics.section_mstep`):
  - the profile and its resolved values;
  - the new counters per round;
  - `signature_kind` totals.
- Two stale texts fixed: the `--merge-siblings` help ("byte-identical", CLI:1518) and `diagnostics.py:583-589`.
- Docs:
  - `constellation/sequencing/CLAUDE.md`: a new "Split evidence" paragraph;
  - the covariance module docstring: its principle, amended;
  - `docs/plans/em-split-evidence.md`: this plan, with the flow chart.
  - The demux `--samples` help and the CLAUDE.md demux paragraph gain the guidance the PI asked for:
    - think about the sample sheet at demux time;
    - one `sample_name` per biological individual, with technical replicates sharing it;
    - why this matters: the sample route treats samples as independent individuals, and the de novo reference then
      depends on them;
    - `--sample-units` can regroup at clustering time.
  - The cluster `--sample-units` help says the same, and points to the fork-after-round-1 recipe.
- `scripts/bench-em-loop.py`:
  - `build` gains planted homopolymer hotspots (5–25% per site), lone SNPs (10–50%), and samples with a genotype-linked
    homopolymer allele and a lone SNP below 20%, plus a truth table;
  - `run --split-profile P`;
  - a new `score` reports split precision and recall against the truth, alongside timing and digests.
- `scripts/screen-sample-tests.py` repeats this plan's screen on a run's `mstep/sample_sites` (every lone site, every
  round), for any list of tests: calibration on the sites the run did not split, detections at matched null rates,
  and named cases. It is pure Arrow + numpy/scipy, with no replay.

## Tests (per phase; kernel loops are fast, `test_em_evidence.py` is the slow one)

- **P0**
  - Replay of PR #117-era rounds still verifies.
  - Resume is refused when an `MStepParams` field differs, and allowed for a record without the new fields when the
    invocation is pure-covariance (`test_em_graph_rounds`).
  - φ in evidence is bit-identical.
  - `site_id` cases: an inserted G inside G5; an inserted T inside a run; a column with no base votes
    (`test_em_columns`).
- **P1**
  - A same-site pair is untested, and a substitution inside a run still pairs (`test_em_covariance`).
  - A 2-base deletion in G6, and a deletion column plus an insertion column of one run, each give one node; with the
    rule off the old split returns (`test_em_mstep`).
  - A pre-field replay still matches.
- **P2**
  - Property: the edges at φ 0.5 are a subset of the edges at φ 0.
  - A small template where filtering before BH would have added an edge does not get one.
  - A Tcp1-like table (observed/expected 0.57) gets no edge.
  - A depletion edge is asserted directly on the complementary-partition fixture.
  - Linked substitutions at 3% still split (`f_min` 0.02 rules out 1%; finding 17).
- **P3** (`test_em_mstep.py`; the helper in a new `test_denovo_homopolymer.py`)
  - The worked example, through the kernel: 2 nodes, with the minor child's consensus carrying the SNP and G4. Pinned
    under `homopolymer_splits=True` too, which gives main's 4.
  - Step 5 alone: the four children of the worked example, as `_Child` fakes, fold to 2. A pair differing by one
    substitution plus one run-length change does not fold.
  - Step 3: an SNP column where 6% of minor reads carry a gap gives 2 nodes, not 3.
  - An all-homopolymer signature (forced through P2 with φ 0) is unresolved and counted, with 1 node.
  - A leftover homopolymer singleton is unresolved.
  - A mixed signature's `allele_string` / `declared_variants` list only the resolving columns. Its homopolymer column
    still appears in the minor child's consensus.
  - A sample-route-separated pair of homopolymer children (P5 fixture) is not folded. A byte-identical one is.
  - Pairwise grouping: three children A~B and B~C by run length, but A and C differ by a substitution. B joins one
    group, never both.
  - Counters: `n_folded_same` and `n_folded_homopolymer` add up to the children removed.
  - `homopolymer_equivalent` is tested on the table above, plus a property test. Random run-length edits of a
    random sequence (same sign or separated) give their count; adding one substitution gives `None`; the answer is
    symmetric in `(a, b)`.
  - Replay: a round recorded without the field (legacy True) replays and verifies, bit for bit.
- **P4** (through `refine_one_template` at round_index 2)
  - Lone substitution at 40% of 200 reads gives 2 nodes.
  - 15% gives 1 node, and 2 at `min_frac` 0.1.
  - A lone homopolymer column at 40% gives 1 node, unless `homopolymer_splits`.
  - A run-1 indel gives 2 nodes under `single_site_indels`.
  - Round 1 gives 1 node.
  - A gap state at a substitution column still gives 2 nodes, not 3.
  - Stability: a single-site split stays split for 3 rounds (`test_em_rounds`).
- **P5**
  - An Atp11b-like site (KO 67%, others 6–11%, 77 reads) splits.
  - A Tcp1-like uniform 11% site does not.
  - A Spa17-like graded site (V 0.22) does not.
  - `sample_heterogeneity` against hand-computed values: it reduces to Pearson at ρ₀ = 0, and the Atp11b table gives
    p ≈ 2e-5 and V 0.69.
  - Calibration property: under simulated binomial and beta-binomial(ρ₀) nulls, the rejection rate at α 1e-2 stays at
    or below nominal (seeded, a few hundred draws).
  - The beta-binomial option does not reject a simulated PCR-duplicate null that the adjusted χ² does.
  - Units:
    - two replicate samples of one animal, mapped to one unit, stop a site that differed only between them from
      splitting;
    - an excluded unit's reads are clustered but not tested;
    - an unknown name in `--sample-units` is an error;
    - replay reproduces a round run under units.
  - Fork: a copy of a run after round 1, resumed with other units, is accepted. The same copy resumed with another
    `min_linkage_phi` (used in round 1) is refused, naming round 1.
  - A single-sample run gives no sample splits.
  - The homopolymer-same fold spares sample-separated children.
  - `split_history` lists the kind.
- **P6**
  - `test_em_cli_modes`: flags refused outside em modes; profile resolution and override order; ignored-flag errors;
    the support-ratio refusal.
  - `test_viz_introspect` still passes.
- **Golden digests** (`test_em_evidence.py`): expected unchanged at every phase, and said so in each commit.
  - Gene C's split is three linked substitutions at 24:12, and no gene has ≥ 20 lone minor reads.
  - The fixture is single-sample, so P5 is inert.
  - A digest that moves is investigated, not re-pinned.

## Verification

- **Local.** Full pytest in the usual chunks (conda python on PATH), plus `ruff check .`.
- **Bench script.**
  - `scripts/bench-em-loop.py build/run/compare` against `main` under `pure-covariance`: digests identical, which
    proves the opt-out is exact.
  - `run` + `score` under all four profiles on the planted corpus: precision and recall of the splits, and covariance
    time (expected to fall slightly from the same-site pairs).
- **OSC (the PI's).**
  - Re-run em_261125's configuration on the PR head (`slurm/138`, a new TAG), then `slurm/139`,
    `em_evidence_qa.py`, `split_evidence_by_round.py`, `sibling_sample_makeup.py`.
  - Targets, from the handoff's §8:
    - homopolymer-only splits ≈ 0 except `sample`;
    - satellites ≪ 100;
    - Tubb4b, Ldhc, Lcn2 and Tcp1 one cluster each;
    - Dynlt2a, Tssk6, Mkrn1 and Rab3ip two each;
    - Atp11b split, with the minority from KO.
  - Watch: `frac_unsettled`, the template count, and `n_signatures_sample` per round.
  - Run `screen-sample-tests.py` on the re-run, checking that the screen's conclusions hold over all lone sites:
    - the adjusted χ² is calibrated on unsplit sites;
    - the median χ²/df is ≈ 1, i.e. no duplicate dispersion in this library;
    - the beta-binomial option changes nothing.
- **Held-out check (finding 19).** The defaults were chosen on em_261125, so confirm them on genes or chromosomes not
  used to pick them, or on a second run, before calling them calibrated.

## Out of scope (follow-ups)
- Short tandem repeats as sites (period 2–3). The `site_id` design extends to them.
- A merge kin mode and an edit-type-aware merge cap (ledger #55), using a threshold-free homopolymer measure on graph
  edges.
- Normalizing indel placement within homopolymer runs when reads are projected (the review's limit: an allele whose
  placements spread over three or more columns of a run is diluted below candidacy, or outvoted in each child's
  consensus). Low priority: every one of 257 run alleles measured in em_261125 had one placement; measure a
  minimap2-aligned run before building it.
- Collapsing a site's columns into one multi-state candidate.
- The E-step's homopolymer ε refit (ledger #40).
- 5′-end bins.
- ORF calling for mitochondrial, selenoprotein and antizyme transcripts (ledger #86).
- Gating `quasi_cliques` leftovers: recorded here, decided after measuring.
- Calibrating the sample test's ρ₀ / α per run from the previous round's `mstep/sample_sites` (an empirical null,
  like the deferred ε refit).
- A design-aware sample test (`--sample-groups`, genotype groups pooled, df = G − 1). It has more power, but it is
  more circular for a downstream group test. `--sample-units` can already pool by genotype if a user chooses to.
- Relabelling or regrouping samples after demux for every downstream stage (a relabel overlay that quant, align,
  cluster and viz all read), so a sample sheet can be corrected without re-demultiplexing.
- `transcriptome cluster --fork-from RUN --from-round R`, which links a run's finished stages into a new directory
  instead of the manual copy.
