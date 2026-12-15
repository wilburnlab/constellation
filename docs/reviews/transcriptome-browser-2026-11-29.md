# Transcriptome browser: review, and how its data could be reshaped

**Status:** for discussion with the PI, 2026-11-29. Nothing here is decided. Numbers marked *measured* were taken on the workstation from `em_261116` on ext4 (the only run copied there); the rest are extrapolations and say so.

**Reviewed:** `constellation/viz/modalities/transcriptome/` (session, endpoints, cache), `constellation/viz/frontend/src/modalities/transcriptome/` (browser, picker, support view), and the read API under it, `sequencing/.../denovo/em/{results, replay, support}.py`. Plan: [docs/plans/transcriptome-browser.md](../plans/transcriptome-browser.md). Data: `DATASET.md` of the Nov2026 dataset.

---

## 1. Summary

- **What works and should be kept:** the read-matrix renderer (`engine/matrix`, the canvas layer, 2-D pan/zoom), the covariance arcs, Compare, and the six-table wire contract (`reads`, `departures`, `insertions`, `columns`, `arcs`, `differences`). Verified replay is also right, as a QA tool.
- **What fails, in data terms:** every table is partitioned by how the pipeline *produced* it:
  - assignments by read block;
  - M-step outputs by work unit;
  - everything by round.

  Every view asks by *entity*: this cluster, this gene, this read. So each click is a scatter-gather across production partitions, plus a recomputation (replay) for the support view.
- **Performance (measured).** Opening an 11,891-read cluster costs:
  - 3.6 s to read its assignment rows, which touches all 144 shards;
  - 11.4 s to fetch its reads' sequences from the 13 GB corpus;
  - 4.2 s of M-step compute;
  - 1.5 s to build the tables.

  About three quarters of a cold view is I/O. From `/mnt/e`, where `em_261125` lives on this machine, that part multiplies.
- **History (measured).** The run records its history and nothing reads it.
  - The one history function that a view could use takes **116 s and 10 GB** for one cluster. It also answers the less useful question: cluster 1857's template lineage is 22 carries with no event, while its reads came from **291** round-1 templates.
- **Genes (measured).** Clusters have no features to compare them by. A genome-guided gene label for every cluster is a **14-second** join that today lives in bench scripts.
  - The run's own `equivalent`/`contained` edges do not group clusters into genes: 69% of genes are split across components, and one component chains 248,875 clusters together.
- **Recommendation:**
  1. Build read-optimised stores after a run, the way `convert` writes a precursor-major layout beside the scan-major one.
  2. Give the final state its own instant workspace (Explore), and the history and replay theirs (Inspect).
  3. Add an annotation stage before building more browser.

## 2. What a run is, as data

| Entity | Rows (em_261116) | Key | Where | Partitioned by |
|---|---|---|---|---|
| Read | 9,428,537 | `read_row`; the corpus is sorted by `read_id` | `corpus/reads.arrow` (13 GB) | `read_id` order |
| Template, per round | 1.67M (2.61M in r01) | `(round << 40) \| row` | `rNN/templates/` (5 GB a round) | round |
| Assignment, per round | 9.43M | `read_row` → `template_id`, plus CIGAR, identity and runner-up | `rNN/assignments/`, 144 shards | round × read block |
| Node, per round | 1.68M | `(parent_template_id, haplotype_id)` | `rNN/mstep/nodes/`, 768 shards | round × M-step unit |
| Node membership, per round | 9.42M | `read_row` → node | `rNN/mstep/node_membership/` | round × unit |
| Compact evidence, per round | 127k columns, 64k edges (r12) | `template_id` | `rNN/mstep/{columns,covariance,reads}` | round × unit |
| Lineage, per pair of rounds | about 1.68M | child ← parent, with rule | `rNN/lineage.parquet` | round |
| Final cluster | 1,672,894 | `cluster_id` | `clusters`, `cluster_nodes`, `cluster_membership`, `feature_quant` | one file each |
| Cluster relation | 5,698,699 | `(src, dst)` | `cluster_edges.parquet` | one file |

**The shape of the run:**
- a read × round matrix of assignments (9.4M × 12);
- a node table per round;
- a node → node lineage between consecutive rounds;
- final tables projected from round 12 through the final merge and fold.

Each view the browser wants is a projection of these:

| View | What it is in the data | Stored? |
|---|---|---|
| Support of a cluster | its reads (a row slice of the final membership) × per-column alleles against its consensus | **not stored**; replayed |
| A read's history | one row of the read × round matrix | yes, but scattered: 12 scans |
| How a cluster formed | the columns of that matrix restricted to its reads (the read flow) | yes, but scattered |
| A cluster's genealogy | a path in the lineage | yes, but scattered |
| The population over rounds | aggregates over the node tables and the lineage | partly (`round.json`) |
| A gene | a set of clusters | **not defined**: no features to group by |

None of these is keyed the way its data is stored. That one fact accounts for most of what follows.

## 3. Review of what is there

### 3.1 Measured costs

| Operation | Time | Note |
|---|---|---|
| Cluster index at server start | 12–23 s (plan) | streams 1.5 GB of consensus every process, to get lengths |
| Replay, 11,891-read cluster (first access) | ≈ 24 s | 3.5 s round index, 3.6 s assignments, 15.8 s refine (11.4 s of it fetching sequences, 4.2 s of compute), 1.5 s tables |
| Same, warm | 6.0 s + 1.5 s | page cache |
| Replay, 1,500-read cluster | ≈ 3.3 s | 1.3 s assignments, 1.3 s sequences, 0.5 s compute, 0.2 s tables |
| `split_history` of one cluster | 116 s, 10.3 GB peak | all 11 rounds of lineage turned into Python lists |
| `read_history`, 1 read or 11,891 reads | 26 s / 21 s | full scans of every round, whatever the read count |
| `read_rows_for_ids`, one id | 1.6 s | linear scan of a corpus already sorted by `read_id` |
| Gene label for every cluster (read vote) | 14 s | not in Constellation |
| Payload, 11,891 reads | reads 1.39 MB, departures 26,443 rows (0.24 MB), insertions 9,434 rows | **2.2 departures a read**, not the plan's estimated 18 |

`DATASET.md` measured a replay of a 10-read cluster at 200 s from `/mnt/e`, against 28–44 s from ext4. That was before the round index; the ratio is the point. Whether your 1–3 minutes are that bridge or a colder cache I cannot tell from here, but either way they are I/O.

### 3.2 Findings

**Design**

- **R1. Every view is a replay.**
  - Replay is the right tool for "is this what the run did?" and the wrong one for "show me the reads".
  - A final cluster's reads and consensus are fixed once the run ends, yet each open re-runs the M-step and pays the scatter-gather.
  - The UI copes by opening nothing on its own (`TranscriptomeBrowser.ts:16`).
- **R2. The default path speaks the algorithm.** The user meets:
  - node = cluster / pooled / a haplotype id;
  - space = consensus / frame;
  - "round 12 · template #N";
  - a Compare that switches to pooled and frame.

  That is the vocabulary of QA on the path of discovery.
- **R3. The identity column is to the round's input template, not to the consensus drawn** (`support.py:591`; `DATASET.md` known issue 5). On young templates it is off several-fold.
- **R4. Capped and merged members are second-class.**
  - Reads beyond the 20,000-member sample have null spans. `em_261125`'s largest cluster has 42,349 reads.
  - Reads the final merge absorbed, or the closing fold joined, are listed without an alignment.
- **R5. One replay at a time** (`cache.py:150`). A 20k-read replay holds every later click behind it, and leaving the view does not stop work already running. That is fine for QA with a progress line, and wrong for browsing.
- **R6. Nothing is persisted for browsing:**
  - the cluster index is rebuilt by every process (`results.py:372`);
  - a protein-fragment search reads every protein (`results.py:446`);
  - a read-id search reads the 355 MB membership file (`results.py:451`);
  - every page of the cluster list sorts the whole filtered index again (`endpoints.py:126`);
  - `read_rows_for_ids` scans a corpus it could binary-search (`results.py:304`).

**History**

- **R7. History is recorded and unread.**
  - No route or view reads the lineage, the merge records, earlier rounds' assignments, or `round.json`.
  - The only history in the read API, `split_history` (`results.py:196`), follows the *template* lineage. For cluster 1857 that is 22 carries with no event.
  - Its 11,891 reads sat in 291 templates in round 1, then 95, 48, 38, 32, 27, 24, 16, 13, 8 and 5 in rounds 2–11, and 1 in round 12.
  - The lineage says where a consensus came from. It does not say how a cluster formed.
- **R8. Both history functions break the package's own rule** against Python row loops over node- or read-cardinality data (`results.py:246–248`, `:341–348`): 116 s / 10 GB, and about 25 s per call.

**Genes**

- **R9. A cluster has no feature but its sequence, its size and its samples:** no gene, no structure, no homology. The bench computes gene labels outside Constellation (`qa_problem_clusters.tsv`'s `genes` column).
- **R10. The relations the run computes are discarded or unused.**
  - The browser never reads `cluster_edges.parquet`'s 5.7M edges.
  - `graph.py:311` keeps only `equivalent` and `contained`. It discards `staggered`, `internal_variant` and `divergent_*`, which are the relations that would join a gene's isoforms.
- **R11. Conditions (WT / KO / KI) exist only in sample names** (plan D8), so no view could compare them.

**Frontend (minor)**

- **R12.** The two-pane shell has no inspector, bus or selection sets (plan §4). That is fine for a support viewer; the exploratory workspace will want them.
- **R13.** The client waits for the summary before asking for the tables (`SupportView.ts:353–365`). One extra round trip; moot once the data are precomputed.

## 4. Performance: a final-state store

**The data.** Once the run ends, a final cluster is a consensus and a set of reads. Its support is, for each read:
- its span on the consensus;
- its departures;
- its insertions.

**The PWM is not extra data.**
- Its column counts are sums over those spans and departures.
- ε is a function of the consensus and the error model.

So "keep each final cluster's PWM" means "keep each member's alignment to its consensus", in the sparse form the view already draws.

**Layout.** Arrow IPC, memory-mapped, sorted by cluster, with one offsets table: the corpus and read-minimizer pattern already in `em/corpus.py`.

| File | One row per | Columns |
|---|---|---|
| `final/reads.arrow` | member read | cluster, `read_row`, sample, quality, span on the consensus, number of departures, identity **to the consensus**, clips, role (own / absorbed / folded), E-step identity, margin, runner-up |
| `final/departures.arrow` | departure | column, allele |
| `final/insertions.arrow` | insertion | column it precedes, length, **bases** |
| `final/index.arrow` | cluster | what `cluster_index` computes today, plus offsets into the three tables above |
| `final/evidence` | M-step candidate column or arc of the cluster's node | consensus coordinates |

**Size** (extrapolated from the two clusters measured: 2.2–2.5 departures and 0.8–1.0 insertions a read):
- about 22M departures;
- 8–10M insertions;
- 9.4M read rows;
- under 1 GB uncompressed for the whole run.

**Reading a cluster** is three slices of memory-mapped files: milliseconds, wherever the run is, after the first page-in.

**It is lossless.** With the insertion bases kept, every member's aligned bases can be rebuilt from the consensus without the corpus. So the exploratory view needs neither the 13 GB corpus nor the ~110 GB of rounds.

**How to make it. This is the decision.**

(a) **Align every member to its final consensus** with the E-step's aligner. `align_finalist` already does this for every read of a rebuilt survivor.
- Every member of every kind of cluster is treated alike: own, absorbed, folded, and beyond the cap.
- Identity means identity to what is drawn.
- It also yields CIGARs, so a BAM against `cluster.fa` comes for free. IGV and every standard tool can then read the de novo transcriptome.
- Cost: the coverage and minor-fraction tracks come from these alignments, not from the M-step's PWM. The M-step's own PWM stays one click away, in Inspect.

(b) **Replay every last-round template once and write `support_tables` in consensus space.**
- It costs about one M-step: round 12's took 177.6 s on 48 OSC workers.
- It gives exactly the M-step's numbers.
- It carries over R3, R4 and the numpy caveat for templates over the cap.

**Recommended: (a)**, with the M-step's candidate columns and arcs carried over by mapping their template columns onto the consensus. This is decision D1's opt-in full dump, made small by being one round, consensus space and sparse.

**Where it is built:**
- A verb run after the EM: re-runnable, stamped with `core.stages`, and able to fill in `em_261116/120/125`. The viz server never writes pipeline outputs (viz invariant 4).
- Later, the EM's final stage can call it by default.

**What changes:**
- `SupportView` gets a second data source behind the same six tables.
- The cluster list reads the persisted index.
- `read_id` → `read_row` becomes a binary search.
- The first cluster can open on its own.

## 5. History: read flow first, lineage second

**The data.** History is three things:
- the assignment matrix `A[read, round] = template`;
- node membership;
- the lineage.

Two projections of it matter, and they diverge:
- **genealogy:** the lineage path of a template;
- **formation:** `A` restricted to one cluster's reads.

The plan named both (§5.4); only genealogy was coded, and it is the less informative one. Formation is what shows "how the population of consensus sequences changes" and "where a read was shifted".

**Stores.** All are built by scanning 12 rounds of assignments, membership and lineage with vectorised joins, in minutes, with no replay.

| Store | One row per | Holds | Sorted by | Size |
|---|---|---|---|---|
| H1 trajectories | read | final cluster, template row in each round (int32 × 12), node, a moved-for-real bit per round | final cluster, with offsets, and a `read_row` permutation | about 0.5 GB |
| H2 flows | (round, template, final cluster) and (round, template, next-round template) | read counts | by cluster ("how did this form?") and by template ("where did this template's reads go?") | about 2M rows a round |
| H3 lifelines | lifeline: a chain of carries made one identity | birth (round, event: seed / split / reseed, parent lifeline), death (round, event: unrecruited / absorbed by X / split / final), reads and consensus content id per round | lifeline | about 3M |
| H4 events | split, merge, unrecruited, reseed or fold | kinds (`split_kinds`), the lifelines involved | round | about 1M, mostly round 1 |
| H5 population | round | `round.json`, plus distributions over H3 and H4 | round | tiny |

**What it would show on em_261116.**
- Round 1: 2.61M templates; 956,750 recruit nothing; 65,330 splits.
- Rounds 4–12: a steady 7.4–12.4k splits, 5.1–7.4k merges and 1.7–2.8k unrecruited templates each round, while churn falls from 28% to 0.8%.
- That is a steady exchange. Whether it is the same splits being made and unmade (the split/merge cycle) is a question about identity across rounds, which only lifelines (H3) answer.

**Views (Inspect):**
- **Population dashboard** (global; from H4 and H5): small multiples per round of births and deaths by kind, sizes and churn.
- **Formation** of a cluster or a gene: an alluvial over rounds (H1, H2). For cluster 1857 this is the 291 → 1 funnel.
- **Muller (fish) plot** for a gene: each lifeline's share of the gene's reads by round, with children nested in their parents. This is the clonal-evolution idiom (fishplot, Muller plots), made for exactly "variants appear and disappear".
- **Genealogy:** a lifeline tree with carries collapsed.
- **A read's trajectory:** one strip of chips per round. Clicking a round opens that round's template by replay, the one place Inspect is slow by choice.

`split_history` and `read_history` become reads of H3 and H1.

## 6. Genes: annotation before more browser

**The data.** A cluster is a consensus, a protein, reads and samples. A gene view needs features to label clusters and relations to group them. These are pipeline outputs, made by a sequencing verb, not browser code.

**Attributes** (one table: one row per cluster and source):
- **Read-vote gene** from `transcriptome align`.
  - Measured on em_261116: 14 s for the run.
  - 230,091 clusters of ≥ 2 reads are labelled; median purity 1.000; 0.74% below 0.9; 19,781 genes.
- **Consensus → genome** (splice alignment): locus, exon chain, the matched reference isoform.
  - It also gives a structural category in the style of SQANTI: full splice match, incomplete, novel in catalogue, novel not in catalogue, fusion, antisense, intergenic.
  - It also puts the de novo transcripts in the genome browser, as a track beside RefSeq.
- **Consensus → reference transcripts, and protein → reference proteins** (or SwissProt / UniRef through MMseqs2 or DIAMOND as third-party tools): label, identity, coverage, completeness. This is the only route for organisms with no genome.
- **ORF features:** completeness, UTR lengths, uORFs. Later: domains and signal peptides.
- **Expression by condition.** This needs sample metadata (D8).
- **QA attributes from the history store:** rounds since birth, the ancestor splits and their kinds, consolidation, noise conformity.

**Relations** (edge layers):
- `equivalent` / `contained`: these exist.
- `staggered`, `internal_variant` and `divergent_*`: discarded today (plan A6).
- **Shared reads.** The E-step's runner-ups and candidate sets say which clusters competed for the same reads. Corset's principle is that de novo contigs which compete for reads belong to one gene, and the run already has the evidence.
- Protein identity or containment.
- Homology.
- Same reference gene or locus.

**Constellations** group clusters by a chosen set of relations and are named by their dominant annotation.
- **Measured:** `equivalent` and `contained` alone neither connect a gene nor keep genes apart.
  - Only 31.1% of genes fall in one component; the median is 2 components a gene, the 90th percentile 9.
  - The largest component holds 248,875 clusters.
- So the grouping needs:
  - the discarded relations and shared reads;
  - community detection, or containment bounded by how much of the longer sequence it covers, rather than raw connected components.
- With a genome, the locus is the grouping, and a reference-free grouping can be scored against it. That is the test reference-free constellations need before the lab relies on them for organisms without a genome.

**The gene view** is a page for one constellation: a stack of stars, one row per cluster.
- **Shared frame:** genome coordinates where there is a genome. Otherwise each star is aligned to the constellation's deepest star and stored as sparse differences: the same departures representation, one level up. The same matrix engine then draws stars against a constellation as it draws reads against a star.
- **Each row:** its ORF, a per-sample expression strip, its read count and its relations. Clicking a row opens its support from the final store.
- **Sizes (measured):** a median of 5 stars of ≥ 2 reads per gene, a 99th percentile of 86, and a maximum of 1,102. That is a list with a small graph, which can be laid out in the browser.
- **No layout engine is needed.** The global star map needs `core.embed`; the gene view does not.

## 7. The space of re-partitions

Production layouts stay as they are, because they are right for the pipeline and for resume. Browse layouts are derived products, built by verbs and stamped so that a changed run rebuilds them.

| Key / order | Serves | Size (em_261116) | Built by | Today |
|---|---|---|---|---|
| Round (production) | resume, per-round QA, replay | 127 GB | the run | exists |
| Final cluster: reads on the consensus, with offsets | support, cluster detail, Explore | under 1 GB (extrapolated) | aligning members (to measure) | proposed |
| Final cluster: trajectories (H1) | formation, alluvial | about 0.5 GB | scanning rounds | proposed |
| Read: H1's `read_row` permutation; `read_id` → `read_row` by binary search | read search, a read's history | about 38 MB | trivial | proposed, and a fix |
| Template of round r: forward flows (H2) | where a template's reads went | about 2M rows a round | scanning rounds | proposed |
| Lifeline (H3, H4) | population, Muller plot, genealogy | about 3M + 1M rows | lineage | proposed |
| Constellation: lists of clusters (an index, not a sort) | gene view | small | annotation | proposed |
| Genomic locus: consensus alignments | genome browser track, gene by locus | 1.67M | splice alignment | proposed |
| Sample: wide cluster × sample matrix | expression, colour-by, co-expression | 1.67M × 12 floats ≈ 80 MB | pivot of `feature_quant` | proposed |
| Column: per-cluster column statistics | the tracks over the matrix | none | a function of the reads on the consensus | derive, do not store |

**Representations, and the view each serves:**
- **Sparse departures:** reads against a star, and, the same structure one level up, stars against a constellation.
- **CIGAR / BAM:** for interchange with other tools.
- **A haplotype table per cluster:** reads grouped by their alleles at its variant columns, counted by sample. It shows within-cluster variation by genotype with no matrix at all. The Atp11b 2-base deletion (KO 67% against 6–11%) would read off it directly.
- **Lifelines as intervals; flows as weighted edges; trajectories as rows of template ids.** A trajectory can also be folded to a moved/stayed mask, which aggregates to a per-cluster stability attribute.
- **Dense PWMs:** never stored; derived when shown.

**Sorting the final store by gene.** It is tempting, because a gene would then be one contiguous range. But constellations depend on annotation choices that will change. So the final store is sorted by cluster, which is stable, and constellations are kept as an index. With memory-mapping, slicing even 1,102 clusters is fast.

## 8. One browser or several

| | One blended browser (the plan today) | Separate browsers |
|---|---|---|
| For | One data model at different depths (plan §1); drill-down continuity; one session and selection; one engine | Each has one performance contract; a simpler vocabulary for each audience; the exploratory one can open a small, shareable bundle |
| Against | Two performance contracts in one UI: instant against minutes, which is today's problem. Two vocabularies. Two input sizes: about 1–2 GB to explore, the 190 GB run directory to inspect | Duplicated session code; drill-down lost unless deep-linked; selections do not flow between them |

**Recommended: split the data products and the workspaces, not the platform.** One `transcriptome` modality with two workspaces:

- **Explore:**
  - Shows: final clusters, constellations and genes, expression, annotation, and support from the final store.
  - Never replays.
  - Opens either a *release* or a run. A release is the cluster tables, the final store and the annotation: about 2 GB, with no rounds and no corpus.
- **Inspect:**
  - Shows: the population dashboard, formation, the Muller plot, genealogy, read trajectories, M-step support by replay, and Compare of split nodes.
  - Requires the run directory.

**Between the two:**
- Selection sets and deep links cross in both directions: "how was this made?" from a star, "show in Explore" from a lifeline.
- The kind of source (release or run) decides which workspaces are offered, as the mass-spec browser's bundle and experiment sources do.

The plan's "the diagnostic views are the deep end of the exploratory one" stays true of the data. What changes is that the deep end gets its own room and its own speed.

## 9. A revised order of work

**The plan's order:**
1. PR3: graph and layout engine;
2. PR4: star map;
3. PR5: history;
4. PR6: layers.

**Proposed order:**

1. **Final-state store and Explore v1.** Fixes problem (3) for every final cluster.
   - the persisted index;
   - the reads on each consensus;
   - `SupportView` on the store;
   - `read_id` lookup by binary search;
   - opening the first cluster on its own.
2. **Annotation, constellations and the gene view.** Fixes problem (1).
   - the read-vote gene (cheap, and available for mouse now);
   - sample metadata (D8);
   - writing the discarded relations (A6) and a shared-read relation;
   - consensus → genome and → transcripts;
   - protein homology through a third-party tool;
   - grouping, scored against the genome locus;
   - the constellation page.
3. **History store and Inspect.** Fixes problem (2).
   - trajectories, flows, lifelines and events;
   - the population dashboard, the formation alluvial and the Muller plot;
   - read trajectories that open a round by replay;
   - `split_history` and `read_history` rewritten on the store.
4. **Graph and layout engine, and the global star map** (the plan's PR3 and PR4), once there are attributes to paint the map with and relations to position it by.

Each step is a set of tables with read functions in `em.results` before it is a view (invariant 10).

## 10. Decisions for the PI

1. **The final store:** align every member to its consensus (recommended), or replay the last round's M-step.
2. **The browser:** one modality with Explore and Inspect workspaces (recommended), or two browsers.
3. **The order:** the gene view and annotation before the star map (recommended).
4. **Reference-free constellations:**
   - Which relations? Proposed: `equivalent`, bounded `contained`, `staggered`, `internal_variant`, shared reads, protein identity.
   - Grouped how? Proposed: communities rather than components.
   - Judged against the genome on mouse.
5. **The release:** whether a slim bundle for Explore, without the run directory, is a product worth defining.
6. **Names** for the stores, the verbs and the release. The names used here are placeholders.

## Appendix: how the numbers were taken

- **Machine and data:** workstation, `em_261116` on ext4, numpy 2.4.4; page cache not controlled.
- **Replay stages:** `index_round`, `_read_rows`, `refine_one_template(evidence="full")` under cProfile, `replay_cluster`, `support_tables`, and IPC sizes. Clusters 1857 (11,891 reads) and 23186 (1,500 reads); both verified.
- **History functions:** `split_history(1857)`; `read_history` for one read and for all of 1857's reads; `read_rows_for_ids`.
- **Gene vote:** `cluster_membership` joined to `align_261116/gene_assignments` by `read_id`, grouped by (cluster, gene).
- **Edge components:** scipy connected components over `cluster_edges`, scored against those labels for clusters of ≥ 2 reads.
- **The scripts** were session scratch files (`profile_replay.py`, `gene_vote.py`) and can be kept with this review if wanted.
