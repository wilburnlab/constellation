# The transcriptome atlas, an annotation engine, and a browser built on them

**Status:** program approved by the PI on 2026-12-01 (revision 2, after Codex's review of revision 1); contracts C1–C9 approved 2026-12-03. PR0 (#120) and PR1 (#121) merged on 2026-12-03. A review of PR1 and of this plan on 2026-12-07 ([docs/reviews/transcriptome-atlas-2026-12-07.md](../reviews/transcriptome-atlas-2026-12-07.md)) found PR1's stored data right and defects around it, four of them able to delete data; their fixes are **PR1.1** (§6), and **PR2 is revised** (§7). The PI approved both revisions on 2026-12-07, with PR1.1 as a PR of its own. PR1.1 merged as #122 (2026-12-08) and PR2 as #123 (2026-12-09). **PR3's detailed plan is §8 (revision 2, after a review of revision 1)**: PR3.0 (stages and publication, shared), PR3a (protein) and PR3b (genome). The PI decided six of its questions on 2026-12-09 and the other three on 2026-12-10 (§8, "Decisions"): no InterProScan, so nothing leaves this machine and the transfer archive is deferred. PR3.0 merged as #125 (2026-12-11); the field mapping is [annotation-field-mapping.md](annotation-field-mapping.md). On 2026-12-11 the PI set the order to PR3b next, then PR3a, and took SignalP 6, DeepTMHMM and IUPred3 out of PR3; PR3a's detailed plan is [protein-annotation.md](protein-annotation.md) (revision 2, after Codex's review of revision 1). PR3a's P0–P6 are done on `feat/protein-annotation`: Pfam, eggNOG and the protein-homology layer published on em_261116 as revision `20261213T041850Z-d92d43ea` after every release gate passed (§10, "PR3a P6 measurements").

**Companions:**
- [docs/reviews/transcriptome-browser-2026-11-29.md](../reviews/transcriptome-browser-2026-11-29.md), *the review*. It measures why the browser is slow, why history is unusable and why genes cannot be compared.
- [transcriptome-browser.md](transcriptome-browser.md), the original design. Its PR1 and PR2 shipped; this program replaces its PR order from PR3 on.

---

## 1. Why

The transcriptome browser's read-matrix renderer works. What surrounds it fails.

- **Every view is a replay** over data stored the way the pipeline produced it: assignments in 144 read-block shards, a corpus in `read_id` order.
  - An 11,891-read cluster takes about 24 s cold, three quarters of it I/O, and several times longer from `/mnt/e`.
- **History is recorded and never read.**
  - `split_history` takes 116 s and 10 GB for one cluster.
  - It also follows the template lineage (22 carries for cluster 1857) rather than the read flow: that cluster's reads came from 291 round-1 templates.
- **Clusters have no features** beyond sequence and ORF length.

The PI's goal is an interactive star field. Its positions, brightness, connections, filters, colours, labels and groupings are all driven by per-transcript features, mostly protein-level ones. Three things have to exist first:
- a read-optimised, self-contained product of a run (the **atlas**);
- an **annotation** engine;
- a **history** store.

## 2. Decisions (PI, 2026-11-30 and 2026-12-01)

| Topic | Decision |
|---|---|
| Final-state store | A **fresh alignment** of every member read to its cluster's final consensus. Not a replay. |
| Product | The **atlas**: `transcriptome atlas --run DIR` writes `<run>/atlas/`. It is self-contained and needs neither the run's rounds nor its corpus. It holds `support/` and `history/`, and annotation is exported into it. |
| Browser | One browser with two workspaces, **Explore · Inspect**. Explore never replays. Inspect replays (it needs the run directory) and reads `history/`. |
| Annotation engine | A top-level peer module **`constellation.annotation`**, which imports only `core`, `thirdparty` and `catalog`. Databases live in `~/.constellation/databases/` (`constellation databases …`). The verb is `transcriptome annotate`. |
| Renames | Clean moves, with no shims: `massspec.annotation` → `massspec.notation`. `sequencing.annotation` folds into `sequencing.reference`; `BuscoRunner` moves to `sequencing.assembly`; the `repeats` / `telomeres` / `transcripts` stubs, which nothing calls, are removed. |
| Constellations | The user's to make, in the browser. The backend supplies features, typed edge layers, and grouping and layout on request. It imposes none. |
| Embeddings | A reach goal: ProtT5 / ProstT5. ESM C 300M is optional at most. |

## 3. Contracts

Each contract is pinned by schema files and tests in the first phase of the PR that introduces it, before any code that depends on it.

### C1 · Identities

**A transcript window is `(read_id, window_start)`.**
- `window_start` is `transcript_start` in the oriented read. Two windows of one read cannot share a start, so the key is exact with no hashing.
- `read_id` alone is not unique: a read whose demux record has several windows has several corpus rows, and align names every one `@read_id`.
- PR0 carries the key from `align/map.py::_iter_demux_read_batches`, which both the corpus and the genome-guided align read:
  - into the corpus, as a new nullable `window_start` column (`corpus_digest` is unaffected);
  - into align's FASTQ comment, as a tag copied by `minimap2 -y`;
  - from there into `alignments/` and `gene_assignments/`.
- Joins between the two are decided **read by read** (`sequencing.transcriptome.windows.join_on_windows`):
  - a read every row of which names its window on both sides is joined on `(read_id, window_start)`, so two known, different starts never match;
  - a read with an unnamed row on either side (legacy data, or a null) is joined on `read_id` only with exactly one row on each side, keeping the known start;
  - every row of any other such read is left out on both sides and counted as ambiguous.
  - Only `inner` and `left outer` joins are offered; the others are refused rather than approximated.
  - em_261116 has no duplicate ids, so the fixtures carry a two-window concatemer whose windows fall in different genes.
- **The corpus orders by `window_start` last** (after `read_id`, `sequence`, `sample_id`), so two windows of one read with one sequence have one order.
  - `corpus_digest` covers `window_start` when the column exists (`rows/2`).
  - A corpus without the column digests exactly as before (`rows/1`), so a run on one resumes as itself.
- The align run and the EM run should name the same demux. *As shipped in PR2, superseding the digest-and-refuse rule written here on 2026-12-03 (review P7, 2026-12-07):* the read vote compares the manifests' `demux_dir` and only warns on a difference, since the same demux may sit at another path; what decides is the join's own accounting, and the vote is refused when fewer than half the members are found (`read_vote.DEFAULT_MIN_FOUND_FRACTION`).

**A cluster is `cluster_id` within an atlas revision.** The run identity is recorded in the manifest.

**A sequence is `content_id` (xxh64, 63 bits) plus `seq_digest` (xxh3-128).** Reuse across runs checks both, so an xxh64 collision cannot attach one protein's annotation to another.

**"Full" reconstruction** means the oriented transcript window as it stands in the corpus, not the raw sequencing read.

### C2 · Support wire, v2

The current schemas (`em/support.py`) move unchanged, in a phase that changes no behaviour. Wire v2 is then its own phase, including the frontend decoding.

`reads` gains explicit, separate fields:

| Field | Meaning |
|---|---|
| `source` | `store` / `replay` |
| `role` | own / absorbed / folded |
| `source_node` | the round node the read sat in |
| `placement` | bits: PLACED, BELOW_FLOOR, UNDER_PLACED, EXTENT_REFUSED, EXTENT_UNJUDGED |
| `floor` | the read's admission floor |
| `aln_identity` | identity to the consensus shown |
| `estep_identity` | identity to the round's template (today's `identity`, renamed) |
| `mstep_sampled` | the read voted in the M-step's PWM. Historical, and distinct from `placement`: a read beyond the 20k cap is placed now and was not sampled then. |
| `mstep_margin`, `mstep_folded` | from the M-step record |
| runner-up fields | from the E-step |

Other changes:
- `departures` carries `base u8`, the read's own byte (`-` for a gap). The wire's allele code is derived from it: 0–3 ACGT, 4 gap, 5 N, 6 any other IUPAC base, with the byte kept.
- `insertions` carries `bases`.
- `SupportMeta` gains `source` and `verification` (`{kind: content_id | replay, passed, detail}`).
- The frontend's tooltips and legend use these meanings. `sampled` keeps its historical sense under replay only.

### C3 · Lossless

The atlas stores every byte of every member's transcript window: clips, departures (`base u8`) and insertions (bytes, `large_binary` with int64 offsets).
- Reconstruction is exact for any byte, IUPAC codes included.
- The round-trip fixtures include R, Y, N, lowercase bases, and a two-window read.
- If a reconstruction check fails, the build is refused; it is never published with a warning.

### C4 · Dependencies, revisions and publication

What each stage's key covers:

| Stage | Inputs in its key |
|---|---|
| `support` | `corpus_digest`; round r's recorded `node_membership`, `mstep/reads` and `assignments` shards (`core.stages.input_identity`); sha256 of `cluster_nodes.parquet` and `clusters.parquet`; content hashes of `final_params.json` / `params.json`; the ErrorModel record; `ATLAS_SUPPORT_FORMAT`; aligner settings (`pad`, `k_anchor`); the judgement rules |
| `tables` | sha256 of `clusters`, `cluster_nodes`, `feature_quant`, `cluster_edges`; the samples digest |
| `evidence` | round r's `mstep/{columns,covariance,templates}` shards; the replay code version; the `support` key |
| `history` | every round's assignments, membership, lineage and `merged*`; `seed/read_cluster` |
| an annotator's cache identity | tool version; executable sha256; database release and sha256; model sha256s; parameters; `ADAPTER_VERSION`, so a parser fix invalidates results without a tool change |

How a revision is published:
- **Build, then swap.** A revision is built in `atlas/.building-<rev>/`, renamed to `atlas/revisions/<rev>/`, and published by atomically repointing `atlas/CURRENT`. This is the reference cache's `current` pattern, with its `current.txt` fallback.
- **Revisions are immutable.** Adding annotation or history makes a new revision. Unchanged files are hard-linked, or copied where links fail.
- **Readers resolve `CURRENT` once.** Browser handles and caches are keyed by revision. `transcriptome atlas --prune` removes old revisions.
- **Resume validates.** Each block carries a stamp (input key, row counts, byte sizes), checked on resume; an invalid block is rebuilt.
- **Failure-injection tests** cover a kill:
  - between a block and its stamp;
  - during the reduction;
  - between a result write and its completion record;
  - between building and publication.

  There is also one invalidation test per listed input.

### C5 · Bounded reduction

Alignment blocks follow corpus order (read sequentially), while the output is sorted by cluster. The reduction is bounded as follows:
- Each block writes its rows partitioned into P cluster-id buckets, with P chosen so that one bucket is at most about 256 MB.
- The reduction loads one bucket at a time, sorts it by `(cluster_id, read_row)`, and appends output batches of at most 1M rows.
- Gathers are chunk-aware: `pc.take` is never called on a multi-chunk column.
- Offsets are int64, and variable-length data is `large_binary`. This is the 2 GiB string-offset limit the EM final stage hit on em_261116.
- Peak RSS and temporary disk are measured for the reduction on its own.

### C6 · Historical evidence is labelled as such

Mapped M-step candidates and arcs keep:
- their source round and template;
- their original frame and template columns;
- the template's member count, `n_members_used` and `subsample_fraction`;
- the replay verdict;
- the mapping method and status, **per record**.

Their statistics describe the parent template's sample, siblings included. Explore's coverage and alleles describe the fresh alignments of the final members. Neither is presented as the other:
- The UI labels arcs "M-step evidence (round r, template T, n reads)".
- A cluster whose evidence came from the approximate fallback is flagged in the index.

### C7 · Annotation states

Each (entity, feature set) has exactly one state:

| State | Meaning | Suppresses a rerun |
|---|---|---|
| `hit` | a result was found | yes |
| `no_hit` | computed, and nothing found | yes |
| `refused` | permanently refused, with a reason (e.g. longer than the tool's maximum) | yes |
| `failed` | retryable, with a reason | no |
| `not_in_scope` | excluded, e.g. by `--min-reads` | no |

- **Atomic commit.** Result rows and their completion record are written into one staging directory and renamed in a single step. An interrupted run leaves no completion record and is retried.
- **Exported.** *As shipped in PR2, superseding the separate `atlas/annotation/status.parquet` written here on 2026-12-03:* the feature table carries `<set>__state` and `<set>__reason` beside each feature set, one row per cluster, and no separate status file is written. `not_in_scope` is a state of the export, never of the shared cache.
- **Refused is a property of the sequence, never of the machine** (added with PR3's plan, revision 2): a tool that cannot run here is an error before any batch, never a `refused` state.
- **Filters must say how a non-`hit` state counts.** The UI default excludes it and shows the count.

### C8 · ORF provenance

- The atlas keeps the run's ORF call as recorded: `orf_start`, `orf_end`, `orf_strand`, `codon_table`, plus `n_unique_sequences` and `representative_read_id`.
- The manifest records the caller's parameters (`min_aa_length`).
- Annotators read this call and never re-derive it. A new ORF call is a distinct, named annotation.

### C9 · History covers the whole corpus

- **One row per corpus row.** H1 has 9,428,537 rows in em_261116, including the 7,953 reads with no final cluster.
- **Nullable final cluster.** Each round's state is a template, or unassigned with its `unassigned_reason`.
- **Lookup by row.** A read absent from `support/` is still found by `read_row`.
- **Conservation tests.** Per round, assigned + unassigned = corpus. The gained / lost accounting equals `round.json`.
- **Lifelines across merges are decided first.** PR5's P0 settles what one lifeline is across a merge before H3's schema and the Muller plot's meaning are fixed.

## 4. The program

| PR | What | Depends on | Runs beside |
|---|---|---|---|
| PR0 Groundwork | renames; window identity (C1); conda-env tool discovery; reference fixes | — | PR1 P0–P2 |
| PR1 Atlas | C2–C6 and C8; `support/`; tables; read API; Explore v1; the workspace toggle | PR0's window column (an old run builds with legacy keys) | PR0 |
| PR1.1 Atlas fixes | the 2026-12-07 review's fixes; `core.revisions` and revisions that carry other builders' stages; the atlas's node table and E-step record | PR1 | — |
| PR2 Annotation foundations | C7; the engine; a content-keyed cache; databases; unlicensed annotators; feature table and layer contracts | PR0, PR1.1 | PR5 |
| PR3.0 Stages and publication | stage ownership and the feature table across stages; `domains` and `terms`; publication by identity | PR2 | PR3a, PR3b, PR5 |
| PR3a Protein annotation | pyhmmer + Pfam; eggNOG-mapper 2.1.15 (§8); homology by target; protein layers ([protein-annotation.md](protein-annotation.md)) | PR3.0; ran before PR3b in the event (merged as #126, 2026-12-13; the 2026-12-11 order is superseded) | PR4 (de novo frame), PR5 |
| PR3b Genome frame | consensus → genome; SQANTI-style categories; the browser track; locus and graph-relation layers; groupings on request | PR3.0; after PR4 if the PI approves [explore-v2.md](explore-v2.md) §11 question 6 | PR4 (de novo frame), PR5 |
| PR4 Explore v2 | feature table UI, selection sets and bus, saved views, constellation pages on a de novo frame. Pages in genome coordinates come after PR3b's genome alignment. | PR2; its genome pages PR3b | PR3a |
| PR5 History + Inspect | C9; `history/`; Inspect's views | PR1 | PR2–PR4 |
| PR6 Star field | layered CSR graph, a core layout module, graph statistics, the WebGL spike, the field | generic parts any time; integration after PR3b and PR4 (PR3a's labels are used when present, not needed) | — |
| PR7 Embeddings | ProtT5 (memory benchmarked first), kNN transfer, ProstT5 → Foldseek; TMbed lives here, since it needs ProtT5 | PR2 | PR3+ |

**Conventions:**
- One branch, one commit per phase, one PR.
- Each tool is surveyed before its adapter is written, into `constellation/data/_raw/<tool>/<version>/`.
- No torch below a fork.
- The viz server never writes; atlases and annotations are built by CLI verbs.
- Real-data checks run on em_261116 (ext4). em_261125 has to be copied, or built on OSC.

## 5. PR0 Groundwork

1. **Rename `massspec.annotation` → `massspec.notation`.** 17 import lines in 8 files; also the tests and docs (root `CLAUDE.md` invariant 2, `massspec/CLAUDE.md`, three plan docs).
2. **Fold `sequencing.annotation` into `sequencing.reference`.**
   - `annotation.py` → `sequencing/reference/annotation.py`; `io.py` → `sequencing/reference/annotation_io.py`.
   - `busco.py` → `sequencing/assembly/busco.py`.
   - Delete the `repeats`, `telomeres` and `transcripts` stubs.
   - 55 import lines in about 30 files.
3. **Window identity (C1).**
   - `window_start` from `_iter_demux_read_batches` into:
     - the corpus (`em/corpus.py`; `cluster/denovo/_io._READS_SCHEMA`, nullable);
     - align (FASTQ comment tag + `minimap2 -y` → `alignment_tags` → `gene_assignments`).
   - A helper for legacy joins.
   - The two-window fixture.
4. **Tool discovery.**
   - `thirdparty/registry.py::find` looks in `Path(sys.executable).parent` before `$PATH`.
   - The `thirdparty/__init__.py` docstring.
   - (Not done: `thirdparty/mmseqs2.py::MMSEQS2_VERSION` is the static-binary installer's pin, tied to its hash, not a statement of what is installed.)
5. **Reference fixes.**
   - `ReferenceNotInstalledError.__str__`, so multi-line messages print as text.
   - `current` and the defaults never move to a proteome-only install.
   - `summary`, `validate` and `link` branch on the install's `[contents]`.
   - Fetch errors print as messages, not tracebacks.
   - `import --to-cache` gains `--protein` / `--cdna` and records `has_annotation` truthfully; its help documents the `local_import-<date>` handle form.
   - A sha256 is kept of the stored `protein.faa` and `cdna.fna`.
   - Two stale messages are corrected.
   - Deferred, and recorded as such: one organism slug across sources; catalog lookup by taxid lineage.
6. **Tests.**
   - The existing suites pass after the moves.
   - Each fix has a test.
   - The `doctor` tests also run with `HOME` hidden.

## 6. PR1 Atlas

**Where the code lives:**
- The reader is `sequencing/transcriptome/atlas/` (`wire`, `schemas`, `store`, `manifest`, `read`, and since PR1.1 `derive`; the revisions moved to `core.revisions`). It uses numpy, pyarrow and `cluster/denovo/{variants,_cigar}.py`, and an import-boundary test forbids it importing `.../em/`.
- The builders are `em/atlas_build.py` (support), `em/atlas_evidence.py` (evidence) and `em/atlas.py` (tables, FASTA, samples, stage keys, publication: `build_atlas`).

**One revision (`atlas/revisions/<rev>/`):**

| Path | Contents |
|---|---|
| `manifest.json` | `AtlasManifest` (`core.manifests`), kind `transcriptome_atlas`, `SCHEMA_VERSION` 1 |
| `stages/*.json` | one per stage key (C4) |
| `tables/index.parquet` | one narrow row per cluster: `n_reads`, lengths, `protein_length`, the ORF call (C8), `n_unique_sequences`, round node, `rebuilt`, `n_absorbed`, `n_folded`, content ids and digests, `read_lo` / `read_hi`, `n_placed`, flags by reason, median `aln_identity`, evidence status |
| `tables/sequences.parquet` | `cluster_id`, consensus, protein (zstd, small row groups) |
| `tables/feature_quant.parquet`, `tables/cluster_edges.parquet` | copied from the run |
| `samples/` | copied from the demux output |
| `fasta/cluster.fa.gz`, `fasta/proteins.fa.gz` | bgzip, with `.fai` / `.gzi` |
| `support/reads.arrow` | Arrow IPC, memory-mapped; sorted by `(cluster_id, read_row)`; C2's fields |
| `support/read_offsets.arrow` | int64 offsets into the departures and insertions |
| `support/departures.arrow` | `col i32`, `base u8` |
| `support/insertions.arrow` | `before_col i32`, `kind i8` (interior / 5′ clip / 3′ clip / unplaced read), `bases large_binary` |
| `support/read_index.arrow` | a `read_id` permutation; a lookup returns a range |
| `support/clusters.arrow`, `support/stamp.json` | each cluster's range of reads; the format, counts and sizes, written last |
| `evidence/{columns,arcs}.arrow` | the mapped candidate columns and arcs, sorted by cluster, each with its mapping status |
| `evidence/clusters.arrow` | per cluster, C6's provenance (source round and template, `n_assigned`, `n_members_used`, the replay's verdict, the mapping) and its rows' ranges |

The evidence is a stage of its own (C4 keys it apart from the support), so it has a directory of its own rather than files in `support/`; the stages run support → evidence → tables (the index carries each cluster's evidence status) → FASTA → samples.

### Phases

| Phase | What |
|---|---|
| P0 | This document's contracts, reviewed by the PI. `scripts/bench-transcriptome-atlas.py` on em_261116: membership recovery, one 100k-read alignment block, bytes per read, the reduction's peak RSS and temporary disk on a full-scale synthetic partition set, and the replay time of a sample of the 45,272 evidence templates. Fixtures: folded reads; an old-style run (no `end_tolerance`, no `final_params.json`); members that fail the floor, the extent check or placement; IUPAC bases; a two-window read; a template over the cap; a split template. |
| P1 | Refactors that change no behaviour, bit-identical and tested: the wire schemas → `atlas/wire.py` (re-exported by `em/support.py`); `rebuild.judge_placement(...) -> Verdict`; `context_eps` → `cluster/denovo/variants.py` beside `ErrorModel`; `results.read_rows_for_ids` binary search returning ranges; `rebuild._imap` → `em/pool.py::imap_fork`. |
| P2 | Wire v2 (C2), server and frontend, with tests of both sources' meanings. |
| P3 | Store format and reader (`atlas/schemas.py`, `atlas/store.py`): `SupportStore.open`, `cluster_slice`, `columns` (from the fresh alignments; `hp_run` and `eps` through `variants.context_eps` under the recorded ErrorModel), and `reconstruct(cid, which="aligned"\|"window")`. |
| P4 | The builder (`em/atlas_build.py`). **Membership:** round r's `mstep/node_membership` → node-order row → `template_id_for` → `replay.cluster_node_map`; asserted equal to `cluster_membership.parquet`. **Per-read facts:** from `assignments/` and `mstep/reads`. **Alignment:** `realign.align_finalist(read, consensus, 0, len, 0, len)` then `judge_placement`, for every member. No member is dropped: each is flagged, or stored unplaced (kind 3). **Blocks:** 65,536 rows in corpus order through `imap_fork`, written into C5's buckets with a validated stamp. **Reduction:** one bucket at a time. Every read's reconstruction is checked before publication. |
| P5 | Publication (C4) and the CLI: `transcriptome atlas --run DIR [--output-dir] [--demux-dir] [--threads] [--resume] [--progress] [--no-evidence] [--no-fasta] [--verify all\|N] [--prune]`. |
| P6 | M-step evidence (C6): a verified build-time `replay_template` of the evidence templates on a fork pool, with the alignment fallback carrying a status per record and per cluster. Rebuilt survivors go through a node-consensus alignment. |
| P7 | Read API (`atlas/read.py`): `open_atlas` (resolves `CURRENT` once), `atlas_info`, `atlas_index`, `atlas_cluster`, `atlas_support`, `atlas_columns`, `atlas_reads`, `find_in_atlas`, `reads_by_id`, `export_bam`, `AtlasError`. |
| P8 | Viz server: the atlas as a source kind (`core.manifests.manifest_kind`); one `TxRun` with `run_dir \| None`, `atlas_rev \| None` and its capabilities; `source=auto\|store\|replay`; handles keyed by revision; a sort-permutation cache; store requests bypass the replay executor. **Search budgets:** id and read-id through the index (≤ 100 ms); a protein substring scans the memory-mapped protein column (≤ 1 s, measured; if missed, a k-mer index becomes a PR4 item). |
| P9 | Frontend: the Explore · Inspect toggle by capability (`#cluster=ID&ws=…`); Explore opens a cluster on its own, hides node / space / Compare, and draws flagged reads marked; arcs are labelled historical. |
| P10 | Documentation and the real-data checks. |

### Verification

**Tests**
- **Exact checks against the stored alignments, with an independent oracle:**
  - each member reconstructs byte for byte;
  - each stored `n_match` / `aln_len` / `score` equals one recomputed from the stored walk;
  - an independent global alignment gives an edit distance no greater than the stored one;
  - the fixture's injected mutations are recovered, modulo equivalent indel placement.
- **Narrow comparison with replay:**
  - the same read set and consensus;
  - departures that agree, up to equivalent indel placement, wherever the two alignments have equal edit distance;
  - mapped arcs equal to replay's consensus-space arcs for clusters that were not rebuilt.
- **Membership and flags:** the store's membership equals the run's; each kind of flagged read is kept.
- **Old-style run:** builds and records EXTENT_UNJUDGED.
- **Determinism:** identical bytes at 1 and 3 threads.
- **C4:** the failure-injection and invalidation tests.
- **Import boundary:** the reader imports nothing from `.../em/`.
- **Viz:**
  - an atlas without its run serves Explore and refuses replay;
  - `cluster_index` is never called;
  - a revision swap gives new handles;
  - wire v2 is checked in vitest.

**Acceptance on em_261116:**

| What | Target |
|---|---|
| A page of clusters (warm) | ≤ 100 ms |
| Cluster 1857 | ≤ 1 s on first touch, ≤ 300 ms warm |
| The 50,149-read cluster | ≤ 2 s on first touch |
| Id or read-id search | ≤ 100 ms |
| Protein substring search | ≤ 1 s |
| Server start to the first cluster drawn | ≤ 5 s |
| Server memory | ≤ 2 GB |

Also reported:
- p50 and p99 over 1,000 random clusters;
- per-stage time and peak memory, the reduction measured on its own;
- temporary and final disk;
- membership over all 9,420,584 rows;
- flagged reads by reason;
- headless-Chrome screenshots of both workspaces.

### PR1.1: the review's fixes, and what PR2 needs of the atlas (approved 2026-12-07)

The review of 2026-12-07 ([docs/reviews/transcriptome-atlas-2026-12-07.md](../reviews/transcriptome-atlas-2026-12-07.md); the letters and numbers below are its findings) found PR1's stored data right and four ways around it to delete data. They are fixed before PR2 builds on the atlas, in a PR of their own, because:
- the data-safety fixes should not wait for an annotation engine;
- PR2's three prerequisites in the atlas (the review's P1–P3) change the same publication code.

Branch `fix/atlas-review`; one commit per phase; each defect gets a test that fails on `main`.

| Phase | What |
|---|---|
| P0 | em_261116's atlas inputs back on ext4, copied (never moved) from `/mnt/e`: the corpus, the last round, the run's top-level files; demux `samples/`; align `gene_assignments/` and manifest; the mouse reference. The atlas rebuilt from them on `main` and timed against §10 as the baseline. *As built:* only what the atlas build reads went to `~/data/Nov2026/` (2026-12-07, under the data-safety procedure, two reviewers, logged in the workstation's changelog): 5,569 files, 26.8 GB; the run's top-level files, `corpus/` without `reads.fa`, `qa/`, `diagnostics/`, `rounds/estep.json`, `rounds/r12`, and the two records `atlas.identity` names a run by (`seed/params.json`, `rounds/r01/params.json`); demux `samples/`. Align and the reference wait for the PR that reads them (PR2's annotation). SHA-256 identical to E: for every file, and the corpus digest recomputed on the copy equals the one recorded at OSC. |
| P1 | **Nothing removed that the atlas did not make** (D1–D4). `prune` refuses unless `CURRENT` resolves (either pointer, agreeing when both exist), removes only revisions whose manifest is this run's atlas, runs inside the build's lock and lists what it removes. `build_support` builds into a directory it creates and marks and removes only that; an `out_dir` that is neither empty nor a store is refused. `link_tree` copies only on `EXDEV` / `EPERM` / `EMLINK` / `ENOTSUP` and never opens an existing path. The store writer writes to a temporary file and renames it, never truncating. A `CURRENT` that is not a symlink, as a copied atlas has, is refused before `publish` renames anything. Revision names are validated. A build refuses an atlas whose `CURRENT` belongs to another run (corpus digest, `clusters.parquet` sha256) unless `--force`. A test per scenario. |
| P2 | **A build that survives a kill** (R1–R6, W2–W4, the flags). One atomic JSON writer in `core.stages` for every record and stamp, and an unreadable record read as absent. A revision left between the rename and the repoint is adopted. Reuse from `CURRENT` checks the stage's paths. Samples: carried from `CURRENT` when not found; a relative demux path resolved against the run; an explicit `--demux-dir` without `samples/` an error. `evidence_templates` reads the recorded shards. The corpus file's `input_identity` in the support key. Block stamps checked for rows and range. The round from `cluster_nodes.round`. `--no-evidence` / `--no-fasta` carry the current stage instead of dropping it, and FASTA is keyed on the sequences. The CLI maps every expected error to a message and exit 1; the bgzip sink raises `AtlasBuildError` with bgzip's stderr and closes both processes. `.work/` and stale `.building-*` are removed after publication, and by `--prune` (listed). `--verify N` takes a seed. Tests: the C4 failure-injection set (a kill in the reduction, between an evidence unit and its stamp, between `sort_assignments` and its stamp, between the rename and the repoint), and the invalidation table, one parametrized case per listed input of every stage. |
| P3 | **Evidence on the right columns** (W1, W5, C6). The fallback uses the E-step's anchored aligner (`realign.align_finalist`), shorter into longer. A replay that matched nodes and membership and differs only in floats uses its own exact mapping (`replay`, with a `float_drift` detail). The round's stored values are kept, with the drift note. Provenance per record: template columns on arcs; `boundary_mass`, `boundary_expected` and `budget_kept` on columns. The evidence version is bumped, so only evidence and tables are rebuilt. Tests: a node covering the middle of its template, and one extended at 5′, against the true mapping. |
| P4 | **What PR2 needs of the atlas** (review P1–P3). `sequencing/transcriptome/atlas/revisions.py` moves to `core.revisions`, a clean move as in PR0. A stage record names its own paths and the stage keys it depends on. `derive(atlas_dir, stages)` makes a new revision from `CURRENT` plus new stages under the atlas lock: it carries every stage whose dependencies hold and drops the others by name, and `build_atlas` carries stages it does not own by the same rule. `tables/nodes.parquet` holds every last-round node (`node_template_id`, `parent_template_id`, `haplotype_id`, `n_reads`, `cluster_id`, `role`). The manifest gains an `estep` block (`aligner`, `runner_up_measured`). The tables version and the manifest's `SCHEMA_VERSION` are bumped. Tests: a foreign stage carried through an evidence rebuild and dropped by name when tables change; an absorbed node's parent template found on the fixture. *As built:* the tables version is 2, but `SCHEMA_VERSION` stays 1: `core.manifests` refuses any version it does not know, so a bump would make every revision before it unreadable, the current one included, and an added field with a default is not a bump under its rules (an old revision reads `estep` as `{}`, unknown). `estep` also records `round` and `round1_rule`. The atlas side of `derive` is `atlas.derive.derive_atlas`. A stage's paths are checked (relative, inside the revision, not `stages/` or the manifest, disjoint from every other stage's); `derive` refuses a revision whose records predate `paths` / `depends` (build it again first) and a new stage whose dependencies the new revision would not hold. A revision of this run is adopted only when it also holds every stage the build would carry. |
| P5 | **The reader and the browser** (S1–S6, V1–V6). The reader:<ul><li>`open_atlas` resolves its path;</li><li>`Atlas.index` assigns `_ids` before `_index`;</li><li>`reads_by_id` concatenates one-row slices and takes a bare string as one id;</li><li>a store is checked at open against its stamp's counts and offsets;</li><li>`cluster_of_row` is bounded;</li><li>`export_bam` compares case-insensitively and says it keeps no case, uses MAPQ 255, leaves an insertion-only read unmapped, names a windowless read by its id, and checks the consensus digest everywhere;</li><li>`atlas_support` counts the evidence columns it does not draw.</li></ul>A test for each, with the tests that cannot fail rewritten (§2 of the review). In the browser: The atlas is checked against its run when the session is described, and per request through `run_revision`; on a mismatch `store` is dropped with a warning. A run switch resets the cluster, the hash carries `run=`, and `initial` is consumed once. A pinned revision is matched by its manifest. `EXTENT_UNJUDGED` is drawn, counted and in the legend; the identity legend names its source; `flagNote` shows 4 decimals. List pages and the detail carry and accept the revision pin. Also: store errors as 404 / 409, with the client showing `detail`; `CURRENT` re-checked for a run that had none at open; superseded handles evicted; the C6 label on the export. A test for each, and vitest on a store-shaped wire (clips, unplaced reads, every placement bit, absorbed and folded roles, `large_binary` insertions) and on run switching. *As built:* two commits, the reader and the browser. `atlas.read.atlas_run_mismatch` decides whether a revision still describes its run: first by the run's identity, then by the run manifest's `created_at`, which the revision records (for an older revision, by the sha256 of `cluster_nodes.parquet` its tables were made from). The modality asks once per revision and `run_revision`. `run_identity` moved to `atlas/identity.py`, so the reader still imports nothing of the EM. `flagNote` prints the fewest places, 4 to 7, that tell two numbers apart: 0.96996 against a float32 0.97 is still equal at 4. The V6 test found that a store file of another size than its stamp raised `ArrowInvalid`, a 500; sizes are now checked before anything is read. The vitest store fixture is made by the Python reader (`tests/_viz_tx_store_fixture.py`) and held by the fixture drift guard. The protein scan's per-request read stays deferred. |
| P6 | **The rest of the verification list, and the real data.** A fixture with a fold. An independent oracle on a built store: `n_match`, `aln_len` and `score` from the walk, an edit distance no greater than the stored one, injected mutations recovered. Departures against replay at equal edit distance. A two-round fixture for the id space. em_261116 rebuilt and re-measured: evidence mapping by method, columns the fix moved, timings. `--prune` and a kill-and-resume tried on it. Docs: this plan's §10, `sequencing/CLAUDE.md`, `viz/CLAUDE.md`. *As built:* the tests are `tests/test_transcriptome_atlas_verification.py`. The fold is `_atlas_fixtures.fold_run`: the run is finalized again with the graph of its clusters saying that two of them, one split template's nodes, are the same. The EM's own closing fold does the rest (survivor, extent check, every output). The two-round run's round-2 template ids (`2 << 40`) are the numbers a one-round run gives its nodes, and the atlas keeps them apart. Against replay, 35 of the fixture's 36 comparable reads have the same span and edit distance and the same departures; the 36th needs one edit fewer in the store. None of these tests found a defect. em_261116 rebuilt on `main` and on the branch (2026-12-08, §9, "PR1.1 P6 measurements"): the same members, placements and verification; every evidence cluster now maps by replay; the columns the fix moved are all in clusters `main` had aligned. A kill and resume, a rebuild by hard link and `--prune` were tried on a separate build (same section, "Kill, resume and prune"): each gave the reference atlas file for file. |

**Deferred, and recorded as such:**
- R7: whole-run int32 string columns and the parent's whole-run membership, a limit near 55M members that 9.4M does not reach.
- The protein-substring scan's per-request read, which is within its budget.

## 7. PR2 Annotation foundations (revised and approved 2026-12-07)

Revised after the review's §3:
- the engine is keyed by sequence and knows nothing of an atlas;
- the atlas side lives in `sequencing`;
- the scope is cut to what a gene view needs first.

It depends on PR1.1. In this section "review" means [docs/reviews/transcriptome-atlas-2026-12-07.md](../reviews/transcriptome-atlas-2026-12-07.md).

**Where the code lives:**

| Where | Holds |
|---|---|
| `constellation/annotation/` | A top-level peer that imports `core`, `thirdparty` and `catalog` and nothing else; an import-boundary test holds it, and it enters the root DAG. **`base.py`** is the `Annotator`: `name`, `capabilities`, `identity()` (with `ADAPTER_VERSION`), `check() -> Refusals`, `run(batch, staging_dir)`, shaped like `massspec.library.prediction`. Unlike `predict_onto`, a refusal is a state (C7), never a dropped entity. **`schemas.py`** holds long-form results (scalars, regions, hits) keyed by `(content_id, seq_digest)`, plus the state table. **`keys.py`** holds the canonical protein and its key: `core.ids.content_id` of the protein as the EM writes it, tested equal to the atlas index's ids, and recomputed where the index's are null (review P8). Also `registry.py`, `store.py` (the shared cache), `run.py` (`annotate(...) -> AnnotationReport`) and `databases.py`. |
| `sequencing/transcriptome/annotate/` | The cluster-keyed annotators (`orf_features`, `read_vote`), the layers, the feature table, and `export`. `export` projects the cache onto one atlas (adding `not_in_scope`) and writes the result as new stages through `core.revisions.derive`. |

**C7, revised (review P5, P6).**
- **States.** The shared cache holds four states per (sequence, feature set): `hit`, `no_hit` and `refused` suppress a rerun; `failed` does not. `not_in_scope` belongs to the export, per cluster. The default scope is clusters with at least 2 reads.
- **Commit.** A batch's rows and statuses are written into one staging directory and renamed into `<identity>/batches/<batch>/` under `core.locks`. The commit drops ids that are already terminal.
- **Reading and compaction.** Readers take the union of batches, terminal states over `failed`. `compact` merges batches under the lock.
- **Identity.**
  - The database part is the release and the sha256 recorded when the database was fetched, never recomputed per run.
  - The executable's sha256 is cached by path, size and mtime.

**The databases cache.**
- **Layout.** `~/.constellation/databases/<db>/<release>/{meta.toml, data/, derived/<tool>-<ver>-<paramdigest>/}`. A derived index is built into a temporary directory, stamped, and renamed through `core.stages.stamped_build`, which is added here (review P4).
- **SwissProt** is PR2's one database: `constellation databases {fetch, list, where, index, remove}`, with `doctor` rows. A legacy `swissprot@uniprot-…` reference install is still read.
- **The organism's proteome is not a database** (review P9). It is the reference install's `protein.faa` (whose sha256 has been kept since PR0), named by `--reference` or taken from the align directory's manifest.

**Annotators in PR2:**
- `orf_features` (cluster-keyed): from the recorded call (C8), with no tool and vectorised over the atlas:
  - completeness (start, stop);
  - UTR lengths;
  - uORFs;
  - the Kozak context.
- `homology` (sequence-keyed): mmseqs2 through `thirdparty.mmseqs2_run`. It runs `createdb` / `createindex` once per database, then `search` + `convertalis`. It searches SwissProt and, given a reference, the organism's proteome. It reports the best hit, identity, query and target coverage, e-value, bit score and a completeness call.
- `disorder` (sequence-keyed): metapredict v3, run in the parent or a spawn pool, reporting regions and a fraction. It proves on an in-process, torch-using tool that the contract is not shaped by one tool. It is the first to go if time is short.
- `read_vote` (cluster-keyed): the atlas's reads joined to the align's `gene_assignments` through `join_on_windows`, primary alignments only. Per cluster it gives the leading gene, its share, the runner-up gene and the counts.
  - Its validity is the join's own accounting: reads found, windows agreeing, ambiguous and unmatched. These are reported, and the annotator refuses below a stated fraction.
  - The demux paths are compared, and a mismatch only warns (review P7).

**Layers.** Each layer is `(src, dst, layer, weight, directed, inferred, attrs…)` with a descriptor.
- `equivalent` / `contained`: from `tables/cluster_edges.parquet`.
- `same_gene`: from the read vote.
- `shared_reads`, inferred competition:
  - Each read's runner-up template is projected through `tables/nodes.parquet` onto the clusters its nodes ended in.
  - The edge is `inferred=True`, with those clusters listed, and is never divided by abundance.
  - A read from a round that did not measure runner-ups (the manifest's `estep.runner_up_measured`) counts as unknown, not as no rival.
  - Validated on the split fixture.

**The feature table** has one row per atlas cluster, in the index's order, so the list joins it by position. Each feature set's values sit beside its `<set>__state`, with descriptors for dtype, kind, source, reducer and licence.

**Phases:**

| Phase | What |
|---|---|
| P0 | C7 as revised above and the key (review P8), pinned by schema files and tests. `scripts/survey-annotation.py` runs mmseqs2 and metapredict on `constellation/data/_raw/annotation/fixture_proteins.fasta`: proteins with known signal peptides, transmembrane helices, domains and disorder, em_261116 proteins, and edge cases (`X`, `U`, a terminal `*`, length 1, the longest). It captures `--help`, the version and the outputs, so the adapters are tested without the tools in CI. |
| P1 | `constellation/annotation/`'s base, schemas, registry and keys; the DAG entry in the root `CLAUDE.md`; the import-boundary test. |
| P2 | The store and `run.py`: the state machine, batches, the commit filter and compaction. Failure injection between a result write and its commit, and a rerun that retries exactly the failed entities. |
| P3 | `databases.py` and `constellation databases …`; SwissProt; `stamped_build`; the `doctor` rows. |
| P4 | `homology`, `disorder`, `orf_features`, `read_vote`. |
| P5 | The layers, the feature table, and `export` through `core.revisions.derive`. The verb: `transcriptome annotate --atlas DIR --annotators … [--align-dir DIR] [--reference HANDLE] [--min-reads 2] [--threads N]`. |
| P6 | **em_261116 at ≥ 2 reads**, plus docs. Reported: <ul><li>timings and peak memory per annotator;</li><li>SwissProt and mouse-proteome hit rates;</li><li>the read vote, with the join's accounting, against the 2026-11-29 review: 230,091 clusters of ≥ 2 reads labelled, median purity 1.000, 0.74% below 0.9, 19,781 genes;</li><li>`shared_reads` and `same_gene` components against loci;</li><li>em_261120's proteins annotated through the cache, and the overlap reused;</li><li>a rerun after an injected failure.</li></ul> |

**Starting PR2 (2026-12-08): what the code and this machine hold.** Checked against `main` at `90b6100` (PR1.1 merged) before the first commit:

- **Already there from PR1.1:**
  - `core.revisions.derive`, which copies new stages and carries the rest by their dependencies;
  - `atlas.derive.derive_atlas`, `tables/nodes.parquet` and the manifest's `estep` block (review P1–P3).
- **Still missing:**
  - `constellation/annotation/`;
  - `core.stages.stamped_build` (review P4: PR2 adds it, in P3);
  - `sequencing/transcriptome/annotate/`.
- **The workload on em_261116** (reference atlas, `20261208T162638Z-91ce9631`):
  - 1,672,894 clusters, 1,377,368 distinct proteins;
  - at ≥ 2 reads, 282,535 clusters and **188,319 distinct proteins**;
  - the 7,236 clusters at ≥ 2 reads with no `protein_content_id` are exactly those with no protein (`protein_length` 0), so the index has no missing key there (review P8's recomputation is for older runs).
- **Tools:**
  - `mmseqs` in the env is **20.ae60e**, while `thirdparty.mmseqs2.MMSEQS2_VERSION` (`15-6f452`) is the static installer's pin. The survey records 20, and the adapter's identity takes the version it probes.
  - `metapredict` is not installed; P0 installs v3 into the env and checks it with torch 2.15.
  - DIAMOND is still absent (not needed).
- **Caches:** `~/.constellation/` does not exist since the WSL rebuild: no references, no databases.
  - SwissProt is fetched afresh by P3's `databases fetch` (UniProt, public data).
  - The mouse proteome comes from the reference install.
- **em_261116's other inputs**, read only from `/mnt/e/Davis/JT_MoUse_Testes_2026-04/Nov2026/`; each copy is its own action under the data-safety procedure. *Copied 2026-12-09* (approved by the PI, two reviewers, logged in the workstation's changelog) into `~/data/Nov2026/`: `align_261116/{gene_assignments/, manifest.json}` and `reference/mus_musculus/refseq-GCF_000001635.27/`, 108 files, 2.44 GB, SHA-256 identical to E:; the 2026-12-07 copy beside them rehashed before and after, unchanged. The align manifest still names OSC paths, so the code takes local paths explicitly:
  - `align_261116/gene_assignments/`: 99 files, 350 MB.
    - Columns `alignment_id, read_id, gene_id, overlap_fraction`, with **no `window_start`**: the run predates PR0, so the read vote joins on `read_id` alone, which `join_on_windows` allows only where each side has one row.
  - The align `manifest.json`: reference `mus_musculus@refseq-GCF_000001635.27`, demux path at OSC.
  - `reference/mus_musculus/refseq-GCF_000001635.27/`: 2.0 GB; 97,339 proteins; `meta.toml` schema 2.
    - Its `[sha256]` holds the downloads' hashes, not `stored_protein_faa`, so it goes into the cache through `reference import`/`link` (which records the stored file's hash), not as a bare copy.
    - The gene names the read vote reports come from its `annotation/features.parquet`.
- **Memory:** 19 GB RAM and 10 cores here. `mmseqs search` of 188k queries against SwissProt (~570k) runs under `--split-memory-limit`, which P4 sets from the machine. The mouse proteome is the smaller target.

**Moved out of PR2:**
- Sample metadata (D8 of the original plan) and the Explore column picker go to PR4, which builds the server-side filter and sort they need.
- DIAMOND goes to PR3, if mmseqs2's sensitivity is measured short.
- The licensed-tool pattern below stays as written. It was to be built in PR3; since 2026-12-11 it waits for a licensed tool to be chosen.

**Licensed tools you download yourself** (the pattern is fixed here; no tool is scheduled since 2026-12-11):
- A `ToolSpec` per tool, with `CONSTELLATION_<TOOL>_HOME`.
- `scripts/install-<tool>.sh --from <archive>`:
  - requires `CONSTELLATION_ACCEPT_<TOOL>_LICENSE=1` or an interactive yes;
  - records the archive's sha256 and the acceptance in `license.json`;
  - checks known hashes in `constellation/data/licensed_tools.json`;
  - installs into a per-tool venv.
- `doctor` shows each tool's licence and where to download it.
- **Local runs only.** DeepTMHMM through BioLib is refused, because the sequences would leave the machine.
- Licensed outputs are committed to `_raw/` only where the licence allows.

## 8. PR3 Annotation suite (revision 2, 2026-12-09, for the PI's approval)

**Revision 2** answers a review of revision 1 (2026-12-09, recorded in §10). Revision 1 split PR3 into a protein half and a genome half that "share no code". The review showed they do share code:
- Both publish into the atlas.
- The export replaces the whole `annotation` stage, so a protein export would erase genome fields.
- Revision 1 gave no way to publish a cache made on another machine. (Moot since 2026-12-10: with no InterProScan nothing is made on another machine, and the transfer archive is deferred.)

That shared work is now a PR of its own, done first:
- **PR3.0 Stages and publication.** Stage ownership, the feature table read across stages, the two new result shapes, and publication by identity. PR3a and PR3b both depend on it.
- **PR3a Protein annotation.** Pfam, eggNOG-mapper, homology split by target, and the `same_protein` and `protein_homology` layers. Its detailed plan is [protein-annotation.md](protein-annotation.md).
- **PR3b Genome frame.** Consensus → genome, SQANTI-style categories, the genome-browser track, the `same_locus` and `relations` layers, and the grouping.

**Order** (PI, 2026-12-11; this replaces the parallel plan of 2026-12-09): PR3.0 (merged as #125), then **PR3b**, then **PR3a**. PR3b comes first because the browser needs it (PR4's genome-frame pages and the genome track); nothing in PR4–PR7 needs PR3a. SignalP 6, DeepTMHMM and IUPred3 are taken out of PR3 (PI, 2026-12-11). *Superseded in part (2026-12-13):* PR3a ran first (merged as #126), and PR4 is proposed before PR3b, its genome-frame pages waiting for PR3b ([explore-v2.md](explore-v2.md) §2, §11 question 6).

Terms used in this section:
- "the engine" is `constellation/annotation/`;
- "the export" is `sequencing.transcriptome.annotate.export`;
- "carry" is `core.revisions.carry`: a stage is kept while every key it depends on holds, and dropped otherwise.

**Where the code lives:**

| Where | Holds |
|---|---|
| `constellation/annotation/` | PR3.0: the `domains` and `terms` shapes; class-level feature-set declarations, so a store is read without constructing its tool. PR3a: `pfam` (pyhmmer), `eggnog` (output reader plus launcher); `homology` split into one identity per target. |
| `constellation/thirdparty/` | A `ToolSpec` for eggNOG-mapper. `mmseqs2_run` forwards SIGTERM and SIGHUP (PR2 follow-up). |
| `sequencing/reference/` | PR3b: a `derived/` directory per install, for indexes built from it through `core.stages.stamped_build`; `remove`, `validate` and `summary` learn it. |
| `sequencing/transcriptome/annotate/` | PR3.0: the export split by owner, and the feature-table and layer readers across stages. PR3a: the protein layers. PR3b: the `genome` stage's builder, the `genome_features` stage (categories, `same_locus`, `relations`) and `grouping-<name>` stages. |
| `sequencing/transcriptome/cluster/denovo/em/graph.py` | PR3b: `PRODUCED_RELATIONS` becomes a parameter of the graph's entry point. The default is unchanged, so the EM's golden digests do not move. |
| `viz/modalities/genome/` | PR3b: an `atlas` source kind and a track of consensus alignments. |

### PR3.0 Stages and publication

**Stage ownership** (approved by the PI, 2026-12-10). Today one `annotation` stage holds every feature set and every layer, and each export replaces it whole. In PR3 each kind of result has one owning stage. Each stage keeps its own `features.parquet` / `features.json` and `layers/` / `layers.json`, in index order, with column and layer names unique across stages (the export refuses a clash).

| Stage | Holds | Depends on (by key) | Its own key adds |
|---|---|---|---|
| `annotation` | every feature set from an annotator (sequence- and cluster-keyed); the layers `equivalent`, `contained`, `same_gene`, `shared_reads`, `same_protein`, `protein_homology` | `tables`, `support` | the export version; per feature set, the store identity key and a digest of its snapshot |
| `genome` | `alignments.parquet`, `blocks.parquet` (no features) | `tables` | the genome FASTA's stored SHA-256, minimap2's version and SHA-256, the parameters, the index's part count |
| `genome_features` | the `genome` feature set (categories, matches, junctions, internal priming); the layers `same_locus` and `relations` | `genome`, `tables` | the reference annotation's SHA-256 (`annotation/features.parquet`, hashed by path, size and mtime), the classifier version, the relation set and candidate-join parameters |
| `grouping-<name>` | one grouping, its scores, and the input layers named with their owning stages | every stage owning one of its layers, plus `annotation` when the vote's genes are scored | the layer list, the method, and the scoring label sources |

What this guarantees, each with a test in PR3.0 (a fixture builder makes small `genome` and `genome_features` stages, so the tests do not wait for PR3b):
- **A protein export never touches genome results.** It replaces `annotation` only; `genome` and `genome_features` are carried, since `tables` holds.
- **A genome remap invalidates what was computed from the old mapping.** It gives `genome` a new key, so carry drops `genome_features` and any grouping over its layers until they are rebuilt. The verb rebuilds `genome_features` in the same revision.
- **A reference annotation change alone invalidates categories.** An identical genome FASTA keeps `genome`, but `genome_features` gets a new key and is rebuilt.
- **Order does not matter.** Protein then genome, and genome then protein, publish the same files.
- **The read API.** `read_features` / `read_layer` / `read_*_descriptors` (now in `export.py`) read across stages: the feature table is the per-stage tables joined by position (all in index order, checked by `cluster_id`), and a layer is found by name in whichever stage owns it. A revision made before PR3 has only `annotation` and reads as it does today.

**Publication by identity.**
- Publication reads stores by identity. It never constructs a tool to learn its identity.
- Each annotator class declares its feature sets as a function of its configuration (`declared_feature_sets(identity)`). Publication can then read any store whose `identity.json` names that annotator and an adapter version this code knows, without probing an executable.
- `transcriptome annotate --use NAME=IDENTITY_KEY` (repeatable) publishes from a named store: a non-default identity (an explicit eggNOG-mapper v3 run, a homology store made before the split), or a licensed tool's results after its install is gone. `constellation annotation list` shows the stores, with their identities and counts.
- An annotator whose tool is not here can be published from its store, and is refused only when asked to run.

**Unavailable is not refused.** C7's `refused` is a property of a sequence under an identity, such as an `X` for metapredict or a length over a tool's maximum. It is never a property of the machine.
- A tool that cannot run here is an error before any batch, writing nothing.
- No annotator's `check` may return a refusal for a missing tool, and a test holds every registered annotator to this with its tool absent.
- The rule keeps the cache from holding states that are false: a store whose tool was missing once would otherwise refuse, for good, proteins the tool can annotate.

**The result shapes**, frozen only after PR3.0's P0 has mapped captured outputs from each producer (pyhmmer, eggNOG-mapper 2.1.15, the three licensed tools) field by field. A table in P0 lists every field of each producer's output, the column it lands in, its coordinate convention and whether it may be null.

- **`domains`**, one row per domain *location*:
  - Columns: key, `database`, `accession`, `name`, `rank`; `env_start`, `env_end` (the envelope); `hmm_start`, `hmm_end`, `model_length` (nullable); `bits`, `bias` (nullable); `i_evalue`, `c_evalue` (both nullable).
  - No `fragments` column: it was for InterProScan's discontinuous domains, and pyhmmer reports every domain as one span. A producer that reports discontinuous domains adds it with a shape version.
  - The alignment span: `ali_start`, `ali_end` (nullable).
  - All coordinates are 0-based and half-open on the protein, converted from each producer's 1-based inclusive.
  - **Which E-value means what is declared per feature set**, in its descriptor.
- **`terms`**, one row per term:
  - Columns: key, `namespace` (`GO:BP`, `GO:MF`, `GO:CC`, `EC`, `KEGG_ko`, `KEGG_pathway`, `COG`, `Reactome`, `BiGG`, `pfam_clan`, …), `term`, `source` (the producer's field it came from), `evidence` (nullable).
- **No existing schema changes.** `hits` keeps its required columns. eggNOG-mapper's seed ortholog goes into scalars instead (`eggnog.seed`: text `seed_ortholog`; values `seed_evalue`, `seed_bits`, and from P0 its identity, coverages and spans). P0 found that its file does carry identity and coverage, but no alignment length or target length, which a `hits` row requires ([annotation-field-mapping.md](annotation-field-mapping.md)).
- Tests: a domain round-trips with every field; a seed without alignment detail is scalars; a store made before PR3 reads unchanged.

### PR3a Protein annotation

The detailed plan is [protein-annotation.md](protein-annotation.md) (2026-12-11, for the PI's approval). In short:
- **Homology, one identity per target.** `homology.swissprot` and `homology.proteome`, each keyed by its target's content and never by a label; hit rows name the target, and the label is a display name at export. The existing store is copied across by `constellation annotation migrate-homology` and left in place (decision 5).
- **`pfam`.** Pfam-A in the databases cache, pressed by pyhmmer, scanned in hmmscan's orientation unless P0's rule picks hmmsearch with per-protein c-E-values. Every domain passing GA is cached; clan competition is applied at export, through a class-level summary hook, so the feature table still names no tool.
- **`eggnog`.** eggNOG-mapper 2.1.15 with eggNOG 5.0.2 (decision 4): an install script, a `ToolSpec`, the data in the databases cache, the four feature sets of the field mapping.
- **Layers.** `same_protein` (a star per protein key) and `protein_homology` (an approximate threshold graph from one all-against-all mmseqs search, built only when asked, its recall measured against exhaustive search and its saturated and capped proteins reported, cached by its input).
- **Engine contracts** it needs: one provider per feature set, resolved before any work; a store that publishes with no tool, database or index present (auxiliary files in the store, tool-dependent layers only when asked); provenance kept beside an identity, a reference verified by hash before its label is used; an annotator's own feature-table summary, versioned into the stage key; databases of several files, with SwissProt's identity keys unchanged.
- **The run.** em_261116 at ≥ 2 reads: five release gates, then an exploratory report and the sensitivity experiment (below).

Taken out (PI, 2026-12-11): SignalP 6, DeepTMHMM and IUPred3. §7's licensed-tool pattern stays written and unbuilt; a new annotator needs no engine change (its feature sets land on the existing shapes and bring their own columns).

### PR3b Genome frame

The detailed plan is [genome-frame.md](genome-frame.md) (revision 2, 2026-12-17, after Codex's review of revision 1; for the PI's approval). It also covers the genome-frame constellation pages and the links between a cluster and its locus. It changes what follows in five places, each a question for the PI there: `relations` in a stage of its own; no written grouping stage (Explore v2 computes groupings, and P8 scores them); the short `cs` tag under a content-digest guarantee; **no split index** (a multi-part index changes which alignments are primary, so the gate below is withdrawn); and `same_locus` by exon overlap alone (a shared intron implies one), with each cluster's locus membership written as columns.

**The `genome` stage: consensus → genome.**
- **Alignment.** minimap2 `-ax splice -uf --cs=long --secondary=yes -N 5` (the consensus is in transcript sense). Supplementary alignments are kept, for fusion calls. *Superseded by genome-frame.md: short `cs`; supplementary segments are reported in columns and make no fusion call (G1, PI, 2026-12-19).*
- **Index.** Built once per reference, minimap2 version and parameters, under the reference install's `derived/` through `stamped_build`.
- **Contents.**
  - `alignments.parquet`: cluster, rank, contig, strand, start, end, CIGAR, `cs`, MAPQ, `n_match`, identity, primary or secondary or supplementary.
  - `blocks.parquet`: exon blocks, and introns with their motifs.
- **Scope.** Every cluster with a consensus.
- **A split index needs a gate.** minimap2's manual warns that MAPQ is wrong with a multi-part index (`-I` smaller than the genome), and this stage publishes MAPQ.
  - The single index is the default.
  - If it does not fit here (P0 measures), a multi-part build is allowed only after a gate: on a fixed, seeded sample of 20,000 clusters, a multi-part mapping is compared with a single-index mapping made where it fits (one chromosome set at a time), and primary placements must agree for ≥ 99.5 %.
  - Under a multi-part index MAPQ is written null, the stage records its part count, and nothing downstream reads MAPQ.

**The `genome_features` stage:**
- **Categories: SQANTI's, implemented natively; SQANTI3 is not installed or run (PI, 2026-12-09).** *They reproduce SQANTI3's classification and are not Constellation's own classification of transcript structure, which is a later, separate design (PI, 2026-12-19; genome-frame.md §2.4). Where the rules below differ from genome-frame.md's decision table, the table holds.* Each rule below cites the SQANTI3 definition it implements, from its published documentation and paper. A deliberate deviation is listed with its reason. Each category and each boundary between two categories has a hand-built case with the expected answer written by hand. On real data the check is internal: a FSM or ISM call's reference gene against the read vote's gene, which is independent of the genome.
- **The rules, written out in P0 before code:**
  - **Inputs.** The primary alignment. A cluster without one is `no_hit`, and one whose primary is below a stated identity is `refused`.
  - **Matching.** Reference transcripts on the same strand overlapping the alignment by at least one exon base. Antisense is an opposite-strand overlap with no same-strand one.
  - **Multi-exon.** FSM is an equal intron chain. ISM is a consecutive sub-chain, typed 5′ / 3′ / internal by which reference junctions are missing. NIC uses known donors and acceptors only; NNC has at least one novel site.
  - **Mono-exon.** Decided by exon overlap, not by intron chains. Mono-exon FSM overlaps a mono-exon reference transcript. Mono-exon ISM lies within an exon of a multi-exon reference transcript. Genic intron lies wholly within a reference intron. Genic genomic overlaps both exon and intron. Intergenic overlaps no gene on either strand.
  - **Precedence.** SQANTI3's documented order, with fusion first.
  - **Fusion.** Primary or supplementary segments of one cluster whose junctions match two or more genes that do not overlap each other.
  - **Ties among matching transcripts.** Most matched junctions, then the smallest sum of end distances, then transcript id.
- **Internal priming.**
  - The window is the 20 nt of genome immediately past the alignment's 3′ end in transcript sense: `[end, end+20)` on +, the reverse complement of `[start−20, start)` on −.
  - The A fraction is reported with the window's length, which is under 20 where the contig ends.
  - A threshold is applied only in a flag whose threshold is in the descriptor.
- **`same_locus`.**
  - **Edges.** Two clusters' primary alignments, on one strand, sharing an intron (same donor and acceptor) or overlapping in exon by at least 1 nt.
  - **Multi-mappers.** A cluster with a secondary alignment whose `n_match` is at least 0.98 of its primary's is a multi-mapper and enters no locus; the excluded clusters are counted. MAPQ is not read, so the rule is the same under a split index.
  - **A locus is a connected component of those edges**, as gene models usually are, so a bridge joins A and C through B though they share nothing. Bridges are reported: the descriptor counts pairs in one locus with no edge between them, and the largest component's span.
  - Held as a star on each locus's deepest cluster.
  - Fixture: A–B–C with A and C disjoint gives one locus with one bridged pair.
- **`relations`.** The template graph re-measured over the atlas's consensus sequences with `relations=` naming the set produced.
  - **Measured first.** P0 measures the candidate join's recall per relation on a synthetic panel (pairs at known stagger, divergent end and internal variant). The descriptor records it, and a relation found below 0.9 is held back.
  - **Imports.** The builder lives in `transcriptome/annotate/`, which may import `em`; only the atlas reader may not.

**Groupings, on request only:**
- **Name.** `transcriptome annotate --grouping NAME=LAYER[,LAYER…]` writes stage `grouping-<NAME>`. A slash is not allowed in a stage name (`core.revisions.STAGE_NAME`, checked: `grouping/x` is refused).
- **Method.** Connected components with directed edges taken as undirected (stated in the record), or stars.
- **What it records.** Its input layers with their owning stages' keys.
- **Scores.**
  - The grouping is scored against the read vote's genes and the genome's loci with the 2026-11-29 review's measures (purity, contiguity, ARI).
  - A score against a label source that built the grouping (loci when `same_locus` is an input, genes when `same_gene` is) is reported as **agreement**, not validation.
  - A validation claim needs an independent label source.
  - Every score reports the scored subset's coverage (clusters with both a group and a label, against those in scope).
- **Not a default.** Nothing reads a grouping unless asked.

### Phases

**PR3.0, stages and publication:**

| Phase | What |
|---|---|
| P0 | Captured outputs mapped to the shapes, field by field: pyhmmer (both orientations), eggNOG-mapper 2.1.15, SignalP 6, DeepTMHMM and IUPred3. The contracts C1 and C7 brought into line with what shipped (done in this revision). |
| P1 | The `domains` and `terms` shapes, their checks, the store's snapshot of them; a pre-PR3 store read unchanged. |
| P2 | Stage ownership: the export split by owner, the read API across stages, a fixture builder for `genome` / `genome_features`, and the four ownership tests. |
| P3 | Class-level feature-set declarations; `annotation list`; publication by `--use`; unavailable-is-not-refused, tested across the registry; `mmseqs2_run` signal forwarding. |

**PR3a, protein annotation:** P0 measurements and pins; P1 the engine contracts; P2 homology by target and the migration; P3 `pfam`; P4 `eggnog`; P5 the layers; P6 em_261116, its release gates, the report and the sensitivity experiment. Each phase with its tests and its "done when" is in [protein-annotation.md](protein-annotation.md) §7.

**The sensitivity experiment (PR3a P6), defined in advance:**
- **Sampling unit: distinct proteins.** 188,319 − 116,029 = **72,290** distinct proteins in scope have no SwissProt hit (the 95,404 of §10 counts clusters, and would overweight proteins many clusters share). A seeded sample of 5,000 of them; the seed and the denominator are recorded.
- **Acceptance**, the same in every arm: e-value ≤ 1e-3, and query and target coverage as homology reports them, against the same SwissProt release.
- **Arms:** mmseqs2 at `-s 7.5` (the baseline: no hit by construction), mmseqs2 `--exhaustive-search`, and DIAMOND `--ultra-sensitive`, installed into a tool environment for this experiment only.
- **Decisions, fixed now:**
  - If exhaustive mmseqs2 recovers ≥ 2 % of the sample, homology's default sensitivity is raised, at the cost P6 measures.
  - DIAMOND is adopted only if it recovers ≥ 2 % of the sample that *neither* mmseqs2 arm finds.
  - Otherwise DIAMOND is dropped from the program.
- **Outcome (2026-12-13):** exhaustive mmseqs2 recovered 0.12 % and DIAMOND 0.10 % that neither mmseqs2 arm found, so homology's sensitivity stays and DIAMOND is dropped (§10, "PR3a P6 measurements").

**PR3b, the genome frame:**

| Phase | What |
|---|---|
| P0 | The start-of-PR check. <ul><li>The single splice index's size and peak RSS here; the split-index gate run if needed.</li><li>The mouse reference imported into `~/.constellation/references/` through `reference import` (a copy; the copy in `~/data` stays as it is).</li><li>The category rules written out against SQANTI3's documentation, each with its citation, the deviations listed, and the hand-built cases with their expected answers.</li><li>The candidate join's recall per relation.</li></ul> |
| P1 | Reference `derived/`: `stamped_build` under the install; `validate` and `summary` show it; `remove` removes it with the install and nothing else; `align.map.map_to_genome` reuses the reference's index when its parameters match. |
| P2 | The `genome` stage and its verb, `transcriptome map-atlas --atlas DIR --reference HANDLE [--threads N]`, which also builds `genome_features` in the same revision; a resume. |
| P3 | `genome_features`: categories against the hand-built cases, internal priming (both strands and a clipped window), `same_locus` (the bridge fixture, multi-mapper exclusion). |
| P4 | The browser: an `atlas` source kind (the atlas reader declared in `DOMAIN_IMPORTS`), a track of consensus alignments coloured by category, and a link from Explore's cluster detail to its locus. |
| P5 | `relations` with `PRODUCED_RELATIONS` a parameter (golden digests unchanged); groupings on request with their scores. |
| P6 | **em_261116, every cluster mapped**, plus docs. Reported: <ul><li>mapping time, memory and rate;</li><li>categories by read depth; for FSM and ISM calls, the reference gene against the read vote's gene;</li><li>the vote's gene against the genome's, where both exist; the 15 genes PR2 P6 left untraced, looked for here;</li><li>`same_locus` against `same_gene` (independent label sources for each other);</li><li>the dropped relations' counts;</li><li>a grouping over `same_locus ∪ contained`, scored against the vote's genes (validation) and loci (agreement), with coverage.</li></ul> |

### Starting PR3 (2026-12-09): what the code and this machine hold

Checked against `main` at `b6e4301` (PR2 merged):

- **Already there:**
  - the engine (`scalars`, `regions`, `hits`), the databases cache with SwissProt 2026_04, `homology`, `disorder`;
  - the cluster-keyed annotators;
  - one `annotation` stage holding every feature set and layer, replaced whole by each export (`export.STAGE`, depending on `tables` and `support`).
- **Things the review checked in the code:**
  - The workflow opens each store from a locally constructed annotator's `identity()`. A refusal is terminal and suppresses later results.
  - `homology`'s identity lists every target (`targets`, each with its label as `database`). `max_hits` is 5.
  - Stage names are `[A-Za-z0-9][A-Za-z0-9_-]*`.
- **The graph.** `PRODUCED_RELATIONS = (EQUIVALENT, CONTAINED)` is a module constant read at three sites; the other relations are counted in the stats' `dropped`.
- **The published atlas.** em_261116, revision `20261209T222752Z-d049dd06`, at `~/data/Nov2026/em_261116/atlas/`.
- **The mouse reference** is in `~/data/Nov2026/reference/mus_musculus/refseq-GCF_000001635.27/` (`genome/` 1.3 GB, `annotation/features.parquet` 97 MB). There is no `~/.constellation/references/`.
- **Tools here:**
  - present: minimap2, samtools, mmseqs 20.ae60e, Java, metapredict 3.1.1, torch 2.15.0;
  - absent: pyhmmer, HMMER, DIAMOND, eggNOG-mapper, SignalP 6, DeepTMHMM, IUPred3.
- **Hardware here:** 10 cores, 19 GB RAM, a GTX 1650 (4 GB), 894 GB free on `/`.
- **Upstream, as found on 2026-12-09** (P0 confirms each before pinning):
  - **eggNOG-mapper v3.0.0-beta6** is a pre-release for eggNOG 7, with open output issues ([releases](https://github.com/eggnogdb/eggnog-mapper/releases), [#616](https://github.com/eggnogdb/eggnog-mapper/issues/616), [#620](https://github.com/eggnogdb/eggnog-mapper/issues/620)); eggNOG 7 is described in [NAR](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12807745/).
  - **Pfam:** 39.0 with 53,275 families, from the secondary sources cited in P0.
  - **The licensed tools:** DeepTMHMM's local copy is free for academics ([DTU](https://services.healthtech.dtu.dk/services/DeepTMHMM-1.0/)); SignalP 6's and IUPred3's licences are to be read in P0.

### Decisions (PI, 2026-12-09 and 2026-12-10)

1. **PR3.0, PR3a and PR3b run in parallel**, PR3.0's contracts settled first and PR3.0 merged first. *Superseded by 10.*
2. **The result shapes are frozen only after P0's field mapping**, with eggNOG's seed as scalars.
3. **Import is per batch and resumable** (the archive itself deferred since 2026-12-10, decision 8).
4. **eggNOG-mapper 2.1.15 + eggNOG 5 is the default**; v3 only as an explicit identity after a release (or a beta the PI accepts) passes the coverage test.
5. **Homology is split by target, and the existing results are copied across** (option A), the old store left in place.
6. **No SQANTI3**: categories are native, from its published definitions, tested on hand-built cases.
7. **Stage ownership as tabled in PR3.0** (2026-12-10): one owning stage per kind of result, each keyed by what it is made from.
8. **No InterProScan** (2026-12-10). Domains come from Pfam through pyhmmer, here; no protein sequence leaves this machine. The transfer archive, whose only consumer was an InterProScan run on OSC, is deferred (below, "Moved out of PR3"); publication by identity stays, since it serves non-default identities and stores whose tool is gone.
9. **Licensed tools: SignalP 6, DeepTMHMM and IUPred3** (2026-12-10); not DeepLoc 2.1. *Superseded by 10.*
10. **Order and scope** (2026-12-11): PR3b next, then PR3a; SignalP 6, DeepTMHMM and IUPred3 taken out of PR3.

The four questions of [protein-annotation.md](protein-annotation.md) §10 for PR3a: 1, 3 and 4 taken as proposed; 2 answered 2026-12-12 (eggNOG's data in the databases cache).

### Risks

- **Runtime at 1.38M proteins.** Homology alone projects to about 10.5 h here. From PR3a P6's runs at 188,319 proteins (§10): Pfam about 9 h, eggNOG about 12.8 h (seven runs), and `protein_homology`'s all-against-all search between 4 h (linear) and 29 h (quadratic in the protein count; P0's 137 h came from a 20,000-protein measurement). Publication's memory must come down first: the build holds each store's raw rows (PR3a P6: 9.5 GB at 188,319 proteins after eggNOG's summary was fixed).
- **Memory.** The mouse splice index and eggNOG's data on 19 GB; P0 measures both, and the split-index gate guards MAPQ.
- **Pins outside this repository** (eggNOG data, the Pfam release) are in the identities, so a change makes a new cache, never a silently different one.
- **Licences on outputs** (SwissProt, Pfam, eggNOG) are marked in the descriptors.
- **The candidate join undercounts** the relations it drops today; measured before any is published.
- **Native categories can drift from SQANTI3's definitions**, with no SQANTI3 run to catch it. Each rule cites its definition, each boundary has a hand-built case, and the real-data check against the read vote catches gross errors but not a misplaced boundary between two categories.

**Moved out of PR3:**
- TMbed stays in PR7.
- InterProScan and DeepLoc 2.1 (PI, 2026-12-10).
- SignalP 6, DeepTMHMM and IUPred3 (PI, 2026-12-11).
- **The transfer archive** (deferred 2026-12-10, its design kept here as revision 2 wrote it, for when a run needs a cluster job). Per-batch, resumable import was approved on 2026-12-09 and stays the rule if it returns.
  - `constellation annotation export --identity KEY [--keys FILE] OUT.tar` writes:
    - `transfer.json`: archive format version; the producing Constellation version; the engine's schema version for each shape; the identity key; and one entry per member with its path, size and SHA-256;
    - `identity.json`;
    - per batch, the batch's input keys (`input.parquet`, the `PROTEIN_KEY_TABLE` rows the annotator was given), its states and its rows.
    - `failed` states are not exported.
  - `constellation annotation import ARCHIVE` validates everything before committing anything:
    - **Members.** Only the entries `transfer.json` names: regular files at relative paths, no links or devices, each within a size bound and the whole within a total bound, each hash matching.
    - **Versions.** A format, schema or adapter version this code does not know is refused.
    - **Identity.** An `identity.json` that differs from the store's for that key is refused.
    - **Batches.** Each batch is checked by `check_batch_result` against its own `input.parquet` and the feature sets the *local* class declares for that identity. The trust root is this repository's code, never the archive's declarations.
  - **Atomicity is per batch, and an import is resumable.** Each batch commits whole or not at all, through the existing commit filter under the store's lock; a killed import leaves a prefix of batches committed, and running it again commits the rest. Whole-archive atomicity is rejected because it would need a transaction record over many renames, while the per-batch guarantee is the one C7 already gives every run.
  - **A conflicting state is reported, never applied.** The commit filter keeps what is already terminal. An imported state that differs from it (`hit` against `no_hit`, or different rows) is counted and written to the import report; for one identity the tool should be deterministic, so a conflict is a defect to investigate.
  - Tests:
    - a kill after the first batch's commit, then a rerun;
    - a repeated import (commits nothing);
    - a repeated import after `compact` (commits nothing: the filter works by key and state, not by batch name);
    - a conflicting terminal state;
    - a member not in the manifest, a link, an oversized member, a hash mismatch, an unknown version;
    - a round trip from a store written on a "remote" fixture to publication here, with the tool absent.
- Genome-frame constellation pages stay in PR4, after PR3b.
- A nucleotide-keyed alignment cache shared by atlases waits for PR3b P6, which measures how many consensus sequences em_261116 and em_261120 share.

## 9. PRs 4–7 in outline (each gets a detailed plan when it starts)

**PR4 Explore v2** (detailed plan: [explore-v2.md](explore-v2.md), revision 2, 2026-12-14)
- From PR2 (2026-12-07): sample metadata (D8: `--sample-metadata TSV` → a typed table on `Samples`, copied into the atlas) and the feature-column picker in the Explore list.
- Server-side filter and sort with a safe, state-aware expression grammar; columns are sent to the client on demand.
- Colour, label and group.
- Selection sets and the `TypedBus`.
- Saved views, as an opaque per-modality block in `SavedSession`.
- Constellation pages on a de novo frame: stars drawn as sparse differences against the deepest star by `engine/matrix`. A genome frame follows PR3.
- Grouping computed on request.
- A protein k-mer index if PR1's scan budget was missed.

**PR5 History + Inspect**
- P0 decides what one lifeline is across a merge.
- `history/` H1–H5 by vectorised scans: trajectories for every corpus read, flows, lifelines, events, population.
- **Inspect views:**
  - a population dashboard;
  - the formation alluvial;
  - a Muller plot;
  - the genealogy;
  - a read's trajectory, which opens a round's template by replay.
- `split_history` and `read_history` rewritten on the store.
- Conservation tests.

**PR6 Star field**
- `core.graph.LayeredGraph`.
- A core layout module after `stats`: a torch objective through `core.optim`, with warm start and anchoring, pinning, component packing and a seed.
- Assortativity and Moran's I with permutation nulls.
- A WebGL spike: our own WebGL2 against deck.gl, at 500k points.
- **The field:** positions, size and brightness, colour, labels and edges, all chosen by the user; the ≥ 2-read subset by default.
- A generality check on a mass-spec spectral network.

**PR7 Embeddings**
- **Memory first.** Benchmark ProtT5-XL-U50 in fp16 on the 4 GB GTX 1650 over em_261116's real length distribution. The model card documents 8 GB, so 4 GB is unproven.
- Define the handling of long sequences and out-of-memory errors: length buckets, a CPU fallback, and a refusal state above a maximum length.
- **Then:**
  - vector annotations;
  - blocked `torch.cdist` kNN;
  - SwissProt embedded once, as a `derived/` index, for annotation transfer;
  - TMbed.
- **Optional:** ProstT5 → Foldseek; ESM C 300M.
- **Constraints:**
  - torch only in the parent or a spawn pool;
  - a new optional dependency group;
  - the weight licences checked first.

## 10. Status

| PR | Phase | State |
|---|---|---|
| PR1 | P0: this document, measurements, fixtures | contracts approved by the PI (2026-12-03); measured on em_261116 (below); `tests/_atlas_fixtures.py` (`c3512a4`) |
| PR1 | P1: refactors that change no behaviour | `5befd3d` |
| PR1 | P2: wire v2, server and frontend | `1c50002` |
| PR1 | P3: the store's format and reader | `2980ac9` |
| PR1 | P4: the builder | `4219c94` |
| PR1 | P5: revisions, tables, the verb | `af93c3a` |
| PR1 | P6: the M-step's evidence | `13d6874` |
| PR1 | P7: the read API | `07f789b` |
| PR1 | P8: the viz server | `3b98b9d` |
| PR1 | P9: Explore · Inspect | `f056c24` |
| PR1 | P10: documentation, real data | `f765934` (measurements below) |
| PR1 | Codex's review of the branch (2026-12-03): seven findings, all fixed with a test that fails before | a view's tables pinned to its summary's revision; the floor judged at full precision (9 of em_261116's 1,287 below-floor flags were reads at exactly 0.97; `BUILD_VERSION` 2 rebuilds an older store); a rebuilt replay's `mstep_sampled` from the round's record, unknown where it does not say; BAM CIGARs in one pass per cluster; a run without compact evidence builds an empty evidence stage; a resume keeps every finished stage and the aligned blocks until publication; `--verify all\|N` honoured on an up-to-date atlas (and a store handle keyed by every file of the store) |
| PR1 | merged as #121 (2026-12-03) | the review of 2026-12-07 ([docs/reviews/transcriptome-atlas-2026-12-07.md](../reviews/transcriptome-atlas-2026-12-07.md)): stored data right; defects in deletion (4), wrong data (5), robustness (7), the browser (6); the plan's PR2 missing three things in the atlas and an import rule it broke |
| PR1.1 | P0: em_261116's inputs on ext4 | copied 2026-12-07 (approved by the PI): 5,569 files, 26.8 GB, verified by SHA-256 against E: and by the corpus digest against OSC's |
| PR1.1 | P1: nothing removed that the atlas did not make | `5e5e348` |
| PR1.1 | P2: a build that survives a kill | `ab2767f` |
| PR1.1 | P3: evidence on the right columns | `7d0b27e` |
| PR1.1 | P4: what PR2 needs of the atlas | `346ba86` |
| PR1.1 | P5: the reader, the browser | `3ba61d3`, `ec9f78e` |
| PR1.1 | P6: the verification list | `tests/test_transcriptome_atlas_verification.py` (`8c2da06`); em_261116 rebuilt on `main` and on the branch and compared (2026-12-08, below); a kill-and-resume, a FASTA-only rebuild by hard link and `--prune` tried on a separate build of it (2026-12-08, below) |
| PR1.1 | Codex's review of the branch (2026-12-08): five findings, all fixed with a test that fails before | a build or work directory is the atlas's only when it holds `core.revisions.OWNER` (`start_build`, `claim_work`): an up-to-date build had removed any `.building-*` directory whatever made it, and now leaves an unmarked one in place and names it, and a `.work` it did not make is refused, never built into; up to date means made from the run's current finalization too (`identity.run_generation`, the reader's rule), so after a re-finalization the rebuild the browser asks for publishes a revision of linked stages and the store is served again; a revision a kill left unpointed is verified before `CURRENT` names it; `derive` copies a new stage (the caller keeps a writable path to what it staged) and makes an empty stage directory, and checks every declared path before publishing. The viz tests had been skipped since the WSL rebuild (no `[viz]` extras in the env); installed, all pass |
| PR2 | P0–P6 | revised and approved 2026-12-07 (§7); after PR1.1 |
| PR2 | P0: the key, C7's tables, the survey | 2026-12-08, on `feat/annotation-foundations`: `constellation.annotation` (a top-level peer importing only `core`, `thirdparty`, `catalog`) with `keys` (`canonical_protein`, `protein_key` = `(content_id, seq_digest)`, equal to the atlas index's `protein_content_id` / `protein_digest` for every protein of a built fixture atlas; on em_261116's index, 1,615,760 proteins, none differ) and `schemas` (C7's status, scalar, region and hit tables, `check_status`); `scripts/survey-annotation.py` on a 17-protein fixture, captured for mmseqs2 20.ae60e (the env's, not the installer's pin of 15) and metapredict 3.1.1 (installed with torch 2.15.0), identical on a second run. What it found: metapredict raises on `X`, `U` and `*`, so a protein with `X` or `U` is `refused` for disorder; mmseqs2 keeps a `*` as a residue and stores lower case as given, so canonical form comes first; a single residue has no hit, not even itself |
| PR2 | P1: the contract, the registry, the boundary | `annotation.base`: `Annotator` (`name`, `capabilities`, `identity()`, `check(batch) -> Refusals`, `run(batch, work_dir) -> BatchResult`), `FeatureSet` / `Capabilities` (alphabet, length range, batch size, in-process), `Batch` of `PROTEIN_KEY_TABLE` rows, `refuse_by_sequence`, `identity_key` (`core.stages.stage_key` of the identity, which must be plain JSON with `name` and `adapter_version`), and `check_batch_result`, which the engine runs before any commit: exactly one cache state per (protein, declared feature set), reasons where C7 needs them, rows only of declared sets in their own shape's table, and a `hit` exactly where a set has rows (a tool may still refuse at run time, with a reason). `annotation.registry` (lazy by module, plus `register` for annotators outside the engine, so the boundary stays one-way). The root `CLAUDE.md`'s DAG and module index; `tests/test_annotation_import_boundary.py` (every import at any depth, a runtime import of every module, and no domain module named as a string), shown to fail on a planted import |
| PR2 | P2: the store and the runner | `annotation.store.Store`: one directory per identity under `default_cache_root()` (`$CONSTELLATION_ANNOTATION_CACHE`, else `~/.constellation/annotation`), `identity.json` written once and checked; a commit, under `core.locks`, drops the (protein, feature set) pairs already terminal, writes and fsyncs a staging directory and renames it into `batches/<batch>/` (staging a kill left is cleared by the next commit); readers take the batches as one dataset, terminal over `failed`, then the latest, and a hit's rows from its own batch; `compact` publishes one batch that names those it replaces, so a kill before their removal counts nothing twice. `annotation.run.annotate`: proteins deduplicated by key, those complete in every feature set skipped, refusals recorded as `refused` with their reason, a raising batch recorded `failed` (the run goes on), a broken contract stops the run. Tested: a kill between the write and the commit (in the store and mid-run) leaves nothing and the rerun gives the annotator exactly the uncommitted proteins; a failed batch is retried exactly; four concurrent runs of overlapping proteins hold each answer once (the test fails with the commit filter off) |
| PR2 | P3: databases, `stamped_build`, `doctor` | `core.stages.stamped_build` (review P4): a build into a temporary sibling, stamped, fsynced and renamed under a lock; a directory done with the key is returned, one with another key (or none) refused, never removed; concurrent builders take turns. `annotation.databases`: `<root>/<db>/<release>/{meta.toml, data/, derived/<tool>-<version>-<params>/}` under `$CONSTELLATION_DATABASES_HOME` (else `~/.constellation/databases`); a fetch downloads through `catalog._http.http_download` (streamed, SHA-256 while writing, length checked), counts the FASTA whole (a truncated gzip fails), reads the release again after the download (UniProt serves only the current one; a release published meanwhile is refused) and records the SHA-256 that is the database's identity; `build_derived` for indexes; a legacy reference install read, its file hashed once by path, size and mtime. `constellation databases {fetch, list, where, remove}`; `doctor` rows for each database and for metapredict (by package metadata, so `doctor` loads no torch). `databases index` moves to P4 with the mmseqs2 adapter that defines the index. **SwissProt 2026_04 fetched on this machine (2026-12-09): 576,073 sequences, 93,867,502 bytes, SHA-256 `ee99d69f…`, 25 s.** |
| PR2 | P4: the four annotators | `8cdef69` (sequence-keyed) and `7fc101d` (cluster-keyed). `annotation.homology`: mmseqs2 (`thirdparty.mmseqs2_run.run_mmseqs`) against SwissProt and, given one, the organism's proteome (`proteome_target`, its index under `_proteomes/<sha>/`); each target made into an mmseqs database and k-mer index once (`createindex` at the search's own `-s`, which `createindex` defaults to 7.5 whatever the search uses; the hits are the same with and without it), `max_hits` ranked hits per protein, 0-based half-open on both sequences; `constellation databases index` builds it ahead of a run. `annotation.disorder`: metapredict v3 in-process, `disorder.summary` and `disorder.regions`, scores rounded to 1e-4 (a batch's neighbours move them by float noise), `X` / `U` refused; about 430 proteins/s on this machine. `sequencing.transcriptome.annotate` (cluster-keyed, never in the shared cache): `orf_features` reads the recorded call (C8) in its consensus, vectorised over a batch's bytes and tested against plain loops; `read_vote` joins the members to an align's `gene_assignments/` through `join_on_windows`, refused below half the members found. On em_261116 at ≥ 2 reads (282,535 clusters): `orf_features` 26 s, 1.7 GB, 211,889 `complete` and 63,410 `5p_open`; `read_vote` 8,030,225 members, 92.7 % found by `read_id` (the corpus and the align predate the window column), none ambiguous, 230,091 labelled, median share 1.000, 0.74 % below 0.9, 19,766 genes against the 2026-11-29 review's 19,781; 24 s, 5.7 GB. Found on the way: `join_on_windows` failed on a left outer join of a left side with not-null fields, and spent 113 of the vote's 119 s in `is_in` against millions of strings; its set logic is now on integer codes (identical over 6,000 random joins against the version before) |
| PR2 | P5: layers, feature table, export, the verb | `sequencing.transcriptome.annotate.{layers, features, export, workflow}` and `transcriptome annotate`. Layers: `equivalent` / `contained` from `tables/cluster_edges.parquet`; `same_gene` held as a star on each gene's deepest cluster (the clique of a gene with thousands of clusters is millions of edges, and sameness is transitive); `shared_reads` from each read's runner-up through `tables/nodes.parquet`, never divided by abundance, unknown where the round did not measure runner-ups. Tested against a plain-loop oracle on a two-round fixture (the one-round fixture's lazy walk measures none). The feature table in index order with `<set>__state` / `<set>__reason` and descriptors; the hit completeness call from the best hit's coverages. The export a stage `annotation` of a new revision (`derive_atlas`, depending on `tables` and `support`), replaced by the next export with every other stage carried under its key. On em_261116 at ≥ 2 reads, without publishing (the real atlas is left as it is until P6): `equivalent` 895,413 edges, `contained` 4,803,286, `same_gene` 210,325 (19,766 genes, 16,146 with several clusters), `shared_reads` 648,063 from 7.62M reads, 98.4 % of its read-weighted rivalry within one gene; the 1,672,894-row table (32 columns, 300 MB in memory) in 11 s; peak 5.7 GB |
| PR2 | P6: the real data, docs | em_261116 at ≥ 2 reads annotated and published as a new revision; em_261120's proteins through the cache, the overlap reused; a rerun after an injected failure (below, "PR2 P6 measurements"). One defect found: `--reference-dir` labelled the proteome by the directory's name, so the same install named by its handle and by its directory were two homology identities and the publish began recomputing every protein; the label is now the `handle` the install's `meta.toml` records (`reference_from_dir`, with a test) |
| PR2 | Codex's review of #123 (2026-12-09) | Seven findings, all fixed, each with a test that fails on the code before. (1) The exporter read states and result rows separately, and a compaction between the two removed the batches the states named, so a hit could publish without values: readers now hold the store's lock shared (`core.locks.file_lock(shared=True)`), the exporter reads one `Store.snapshot()`, and `results()` refuses a status a compaction has made stale (`StaleStatus`). (2) `databases remove` joined the release into the path unchecked and took any `meta.toml` as ownership: a release is one plain path component, and only an install this cache made (finished stamp, `meta.toml` naming that database and release, a real directory directly under it) is removed, checked again under the release's lock. (3) The vote counted every assignment, supplementary ones included (the align's `primary_only` is off by default): non-primary alignments are dropped through `alignments/` when the align has it (else a warning), repeated assignments of one window's gene are one, a member paired with two genes is ambiguous, and `n_found + n_unmatched + n_ambiguous == n_members` is asserted (`read_vote` adapter 2). em_261116's align has one assignment per read (8,547,035 rows, 8,547,035 reads), so neither the P6 figures nor the 15-gene gap come from this. (4) A proteome's index was stamped with its label, so the same bytes under a second label met `StageConflict` and every batch failed: the index is keyed by the FASTA's SHA-256 under a new name (`…-by-content`); an index built before is left in place and built again once. (5) `--min-reads` above every cluster's depth raised `ClusterTableError` (`pc.all` of nothing is null): an empty table passes, and an unknown found fraction is reported as such. (6) Scalar and region columns were discovered from whatever the shared cache held: they come from each set's declared features (`FeatureSet.text_features` new; the batch check refuses an undeclared feature), typed and null when nothing is cached, and only in-scope proteins' rows are read. (7) `join_on_windows` raised on a null `read_id` (a null dictionary index): a null id matches nothing and is never ambiguous; with nulls on one side this is `main`'s result, checked against `main`'s join on 800 random cases; with nulls on both sides `main` counted the null as an ambiguous read and dropped the left rows, which it no longer does |
| PR2 | merged as #123 (2026-12-09) | |
| PR3 | detailed plan, revision 1 | drafted 2026-12-09: split into a protein and a genome half, two result shapes, cache transfer |
| PR3 | review of revision 1 (2026-12-09) | Nine findings, all taken; the code-level ones checked first. (1) An imported InterProScan identity had no way to publication, and a local `check` would have stored refusals that later hits could not replace: publication now reads stores by identity (`--use`, class-level feature-set declarations), and an unavailable tool is an error, never `refused` (C7 amended). (2) The archive promised more than `check_batch_result` can check from stored batches: a versioned manifest, a bounded reader, each batch's input keys, the local code as trust root, per-batch resumable atomicity. (3) One `annotation` stage replaced whole would let a protein export erase genome fields and a remap leave stale categories: one owning stage per kind of result, keyed by what it depends on (the reference annotation's digest and the classifier version included). (4) The shapes could not hold a discontinuous InterProScan domain or a seed ortholog without alignment: fragments as a list, eggNOG's seed as scalars, fields mapped from captured output before the shapes are frozen. (5) Pinning `Z` leaves the c-E-value batch-dependent under hmmsearch (`domZ`): hmmscan's orientation by default. (6) Category, priming-window and split-index rules written out, with a pinned SQANTI3 as oracle. (7) `max_hits` 5 truncated the homology graph before its filters: a threshold graph, filtered before truncation. (8) `grouping/<name>` is not a valid stage name (`STAGE_NAME`, checked), and a score against a grouping's own input is agreement: `grouping-<name>`, inputs recorded, agreement and validation told apart. (9) The sensitivity sample was of clusters (95,404) rather than distinct proteins (72,290), and exhaustive mmseqs2 cannot speak for DIAMOND: distinct proteins, seeded, three arms, decision thresholds fixed in advance. Also: C1 and C7 brought into line with what PR2 shipped; Q7's cost corrected (the combined identity recomputes both targets; homology is split by target); Pfam's release (39.0 by secondary sources) and eggNOG-mapper v3's status (a pre-release with open output issues) refreshed; the program table split; `same_locus` given a bridge rule and a multi-mapper rule |
| PR3 | detailed plan, revision 2 | 2026-12-09 (§8). The PI decided six of nine questions the same day: the three PRs in parallel, shapes frozen after the field mapping, per-batch resumable import, eggNOG-mapper 2.1.15, homology split by target with the results copied across, and no SQANTI3 (categories native, from its definitions). Open: stage ownership, InterProScan on OSC, the licensed tools |
| PR3 | the last three decisions | 2026-12-10 (§8, "Decisions" 7–9): stage ownership as tabled; no InterProScan, so nothing leaves this machine, the transfer archive is deferred and PR3.0 is renamed *Stages and publication*; SignalP 6, DeepTMHMM and IUPred3, not DeepLoc 2.1. PR3a's phases renumbered (P4 licensed tools, P5 layers, P6 the real-data run) |
| PR0 | 1–6 | merged as #120 (2026-12-03): five phase commits and one for Codex's five findings |
| PR3.0 | P0: the field mapping | pyhmmer 0.12.3 against Pfam 39.0 and eggNOG-mapper 2.1.15 surveyed (`scripts/survey-annotation.py --only pyhmmer\|eggnog`, captured under `data/_raw/annotation/`) and mapped field by field ([annotation-field-mapping.md](annotation-field-mapping.md)); the licensed tools are mapped in PR3a P0, onto the existing regions and scalars shapes |
| PR3.0 | P1: `domains` and `terms` | the shapes, their checks (`check_batch_result`: spans on the protein and the model, the alignment inside the envelope, no repeated rank or term, features held to their declaration, `hits` now included), per-protein summaries in the feature table; a store from before reads as empty for them |
| PR3.0 | P2: stage ownership | `export.publish_stages` (owners `annotation`, `genome`, `genome_features`, `grouping-<name>`, each keyed by its dependencies' keys), the clash check inside the publication, the read API across stages; `tests/_annotation_stage_fixtures.py` and the four guarantees |
| PR3.0 | P3: publication by identity | `declared_feature_sets` / `declared_licences` per class (`annotation.registry`), `Store.open` (writes nothing), `list_stores` and `constellation annotation list`, `transcriptome annotate --use NAME=KEY`, every identity taken before any work (`AnnotatorUnavailable`, tested for every registered annotator with its tool absent); `thirdparty.process` (the JVM runner's supervision, shared) and mmseqs run under it |
| PR3.0 | review fixes (Codex, 2026-12-10) | eight findings and one note, each with a test that fails on the code before: a child still running `_STOP_GRACE_S` after a stop request has its group killed by the thread waiting on it (`process._wait_for_exit`; a worker waited for ever on an mmseqs ignoring SIGTERM); disorder imports metapredict and homology refuses an mmseqs that answers no version when taking their identities, so an installed but unusable tool is `AnnotatorUnavailable` before any batch; `read_vote` refuses a reference's features unless the align recorded that reference (`workflow.check_vote_reference`, PR2's finding); an upstream ATG in a batch without stops no longer raises; `read_feature_descriptors` keeps the `annotation` stage's `report`; a domain's span has both ends or neither, its model length is positive and its ranks are 0, 1, ... by envelope start then accession; `annotation list` and `--use` report an `identity.json` that is not a mapping; the survey script refuses a survey it cannot run; database removal refuses a link standing for `<root>/<name>` |
| PR3.0 | merged as #125 (2026-12-11) | |
| PR3 | reordered (PI, 2026-12-11) | PR3b next, then PR3a; SignalP 6, DeepTMHMM and IUPred3 taken out of PR3. PR3a's detailed plan drafted ([protein-annotation.md](protein-annotation.md)), with four questions for the PI. Codex's review of it the same day (twelve findings: the homology graph is approximate, not complete; migration over the store's logical snapshot; publication with no tool present; the summary, provenance and provider contracts; the database checklist; phase order; installer paths; batch-independence policy; layer tests; release gates) answered in its revision 2 (§12 there) |
| PR3a | P0: measurements and pins | Pfam 39.0 timed on 5,000 em_261116 proteins in both orientations (hmmsearch 102.5 s, hmmscan 274.5 s, every field equal: hmmsearch adopted by the rule); `protein_homology`'s search on 20,000 (recall 0.952 against an exhaustive search; none saturated at `--max-seqs` 4,000); eggNOG 5.0.2's URLs and sizes (12.06 GB compressed, no published checksums, no licence stated beside the data). Numbers in [protein-annotation.md](protein-annotation.md) §13 |
| PR3a | P1: the engine contracts | one provider per feature set, a store that publishes on its own (the clean room: no databases, no tools, no tool homes), a store's provenance beside its identity, auxiliary files, an annotator's own summary (`annotation.summary`), databases of several files with archives unpacked inside the build and free space checked first |
| PR3a | P2: homology by target | `homology.swissprot` / `homology.proteome`, one identity each, `homology` kept as shorthand and reader of old stores; `constellation annotation migrate-homology` over a store's logical snapshot; `4c5f5f40…` copied into `9531c5b9…` and `7afb876a…` (the same state counts; the source left in place), and 300 proteins run afresh equal to the migrated rows |
| PR3a | P3: `pfam` | the database (`databases fetch pfam`), models pressed once per pyhmmer version, the annotator (hmmsearch, gathering cutoffs, batch 10,000), `pfam.compete` and the summary from the store's own copies of the clan and dat files |
| PR3a | P4: `eggnog` | `scripts/install-eggnog-mapper.sh` (bioconda 2.1.15 build `pyhdfd78af_1`, DIAMOND 2.0.15, built aside and never touching another install), the `ToolSpec` and supervised runner, the `eggnog` database spec, the annotator and its summary, tested on the survey's captured outputs and with a fake emapper; eggNOG 5.0.2 fetched (2026-12-12, 50.9 GB); DIAMOND's block pinned at 0.5 to fit in memory; batch independence passed on 500 em_261116 proteins (one batch against five); a run costs about 2,150 s plus 0.03 s a protein, so the batch is 200,000 (the plan's 10 % overhead rule cannot be met; [protein-annotation.md](protein-annotation.md) §13) |
| PR3a | P5: the layers | `same_protein` (a star on each protein's deepest cluster) always; `protein_homology` with `--layer protein_homology`, refused before any work where it can neither run nor find its cache entry, its report saying what is saturated, capped and measured |
| PR3a | Codex's review of the implementation (2026-12-12) | seven P1/P2 findings and the lower-priority items, each reproduced and fixed with a test that fails before ([protein-annotation.md](protein-annotation.md) §14) |
| PR3a | P6: em_261116 | every release gate passed, then revision `20261213T041850Z-d92d43ea` published (`CURRENT` repointed, earlier revisions kept); eggNOG's summary rewritten in Arrow (publication 16.8 → 9.5 GB, the same table); the report and the sensitivity experiment below ([protein-annotation.md](protein-annotation.md) §15) |
| PR3a | merged as #126 (2026-12-13) | with Codex's second review answered ([protein-annotation.md](protein-annotation.md) §16) |
| PR4 | detailed plan, revision 1 | 2026-12-13 ([explore-v2.md](explore-v2.md)), on `feat/explore-v2`: surveyed on em_261116 (a filter and sort over every cluster in under 0.1 s, components of the protein layers in 0.34 s, a gene's clusters aligned to its deepest at 0.4–0.7 ms a pair, its sequences through the FASTA index); six questions for the PI. Genome-frame pages wait for PR3b |
| PR4 | review of revision 1 (Codex, 2026-12-14), revision 2 | seven P1, twelve P2 and six P3 findings, the code-level ones checked first, all answered ([explore-v2.md](explore-v2.md) §12): a population digest for ids across revisions, snapshot selections, one query model whose identity covers every resolved reference, one sample bundle per revision with a preservation rule, a written two-valued truth table, layer families and two scope modes for groupings, atomic saved views with immutable sidecars; P0 made a decision gate (dictionary-level evaluation measured: strings 825 → 301 MB, substring 14 ms, rank-key sort 186 ms); two new questions for the PI |
| PR4 | P0–P8 (2026-12-14 → 15), on `feat/explore-v2`, one commit each | P0 the decision gate (strings 825 → 301 MB held, identical on 2,108 checks); P1 the sample bundle and metadata; P2 identities, the population digest and the catalogue; P3 the grammar; P4 the query model, its endpoint and the 4 GB memory budget (gate 2); P5 selections, groupings and neighbourhoods; P6 the table widget, the list, groups and selections (`NodePicker` retired); P7 saved views with sidecars; P8 constellation pages (`core.io.faidx`, `atlas.group`) ([explore-v2.md](explore-v2.md) §7) |
| PR4 | P9: em_261116 (2026-12-15) | every budget of [explore-v2.md](explore-v2.md) §8 measured over HTTP: a list window p95 220–233 ms uncached, 6–8 ms cached; groupings 0.4 s; a 1,000-member page 1.5–1.6 s; four concurrent clients met once and missed once (by 25 %); Explore holds 4,087 MB of its 4,096 with the process 0.96 GB more, after a fix that gives evicted memory back (1.76 GB before). The groupings of every layer, pages of all 16,146 genes (83.2 % of members aligned to their deepest cluster; where not, the deepest is a short part of a long gene), and a saved view through a restart and an annotation-only revision (§7, P9's report) |
| PR4 | review of the implementation (Codex, 2026-12-17), PR #128 | nine defects ([explore-v2.md](explore-v2.md) §13), each fixed with a test that fails on `9656a8b`: a cross-thread deadlock in the budget's heavy slots; snapshots of equal ids sharing one provenance; an aggregate-ordered snapshot that could not refresh; restored views keeping filters, scopes and group orders the revision cannot resolve, now settled against `…/query/check`; a column taken off a grouped list keeping its group order; a saved-view read racing an overwrite's sweep; the neighbours wire; a non-ASCII FASTA name |
| PR4 | its re-review (Codex, 2026-12-17), PR #128 | ten defects ([explore-v2.md](explore-v2.md) §14), each fixed with a test that fails on `9aaf4e9`: metadata level ids by position, now by value; the quantity matrix pinned past the budget; heavy work run outside the slots by a thread making something light; canonical filters past 2,000 characters that could not be refreshed; a grouping a filter used dropped by the group picker; a selection's page opened on the latest revision; a cached page's source counts; a stale save making a deleted view again; a filter cleared by a scan of its text; page alignments outside the budget |

### PR3a P6 measurements (em_261116, ext4, this 12-core workstation, 8 threads, 2026-12-12 and 13)

**Scope:** clusters of ≥ 2 reads: 282,535; 275,299 carry a protein; 188,319 distinct proteins. Rates below are over those proteins and those clusters.

| Step | Wall | Peak RSS | Result |
|---|---|---|---|
| `databases fetch pfam` (39.0) | 19:25 | 0.76 GB | on the second of retries 10 minutes apart; EBI refused or cut the first three attempts |
| `pfam` (hmmsearch, batches of 10,000) | 1:13:20 | 3.8 GB | domains: hit 96,765, no_hit 91,554; clans: hit 69,058; no failed batch |
| `eggnog` (one batch of 188,319) | 1:46:48 | 9.9 GB | seed, OG and name: hit 119,446; function: hit 116,006; no failed batch (P4 projected 2.2 h; its 5,000-protein batch peaked at 1.9 GB) |
| `protein_homology`'s search | 32:52 | 5.7 GB | 857,890 qualifying hits, 443,083 edges; 47,500 proteins (75,899 clusters) saturated, none capped (P0 projected 2.6 h) |
| `transcriptome annotate` publish, all from the cache | 6:50 | 16.8 GB | revision `20261213T041850Z-d92d43ea`; 1,672,894 rows, 75 declared features in 99 columns |
| the same after eggNOG's summary was fixed (on a copy) | 1:46 | 9.5 GB | the same feature table |
| the sensitivity experiment | 21:33 | 2.5 GB | below |

**Coverage** (distinct proteins / clusters): a Pfam domain 51.4 % / 56.6 %; an eggNOG seed ortholog 63.4 % / 67.3 %; eggNOG functions 61.6 % / 65.3 %. By namespace, over proteins: GO 54.9 %, `Pfam_name` 58.9 %, KEGG KO 44.2 %, BRITE 44.2 %, KEGG pathway 24.8 %, EC 13.6 %, KEGG module 7.0 %, KEGG reaction 5.9 %, KEGG rclass 5.5 %, KEGG TC 3.5 %, CAZy 0.6 %, BiGG 0 (eggNOG 5.0.2 holds BiGG reactions for 14,657 proteins, all of bacterial models, none human or mouse).

**Agreement:**
- eggNOG's `preferred_name` and the gene name (`GN=`) of homology's best SwissProt hit: 111,284 proteins have both, and 98,396 agree (88.4 %; clusters 88.4 %).
- Pfam's families (after competition) and eggNOG's `Pfam_name` terms: 91,352 proteins have both, and 79,597 share a name (87.1 %).

**Competition:** of the 96,765 proteins with a domain, 18,976 (19.6 %; 32,163 clusters) lose one to clan competition; domains 209,021 before, 161,609 after.

**`protein_homology` against the vote's genes** (components of `protein_homology` ∪ `same_protein` over in-scope clusters; the layer reads no genes): 29,529 components of ≥ 2 clusters hold 191,047 clusters, the largest 2,124. 25,398 of them hold a voted cluster, and 21,756 of those (85.7 %) one gene. Of the 19,606 voted genes, 5,037 have all their clusters in one component.

**Projection to 1.38M proteins:** eggNOG about 12.8 h (seven runs of the fixed 2,150 s plus 0.023 s a protein), Pfam about 9 h (linear), the layer search 4 h (linear) to 29 h (quadratic).

**The sensitivity experiment** (defined in §8): 5,000 of 72,290 proteins without a SwissProt hit (seed 20261212; SwissProt 2026_04; e ≤ 1e-3).

| Arm | Wall | Recovered | Median q / t coverage |
|---|---|---|---|
| mmseqs2 `-s 7.5` (the baseline) | 71 s | 0 | — |
| mmseqs2 `--exhaustive-search` | 1,071 s | 6 (0.12 %) | 0.52 / 0.28 |
| DIAMOND 2.2.9 `--ultra-sensitive` | 133 s (+5 s `makedb`) | 6, 5 of them (0.10 %) found by neither mmseqs2 arm | 0.48 / 0.17 |

Both rules miss by far (2 %): homology's sensitivity stays, and DIAMOND is dropped from the program.

**Publication's memory.** The 16.8 GB peak was eggNOG's summary, which made every result row a Python dict (14.7M GO terms; 207 s, 16.7 GB alone). Computed by Arrow joins it takes 30 s at 6.8 GB on the real store, identical in every column of all 188,319 rows. The rest is each store's raw rows, held for the build (eggNOG's: 3.1 GB), which is the next thing to stream before the whole atlas.

### PR2 P6 measurements (ext4, this 12-core workstation, 2026-12-09)

**em_261116 at ≥ 2 reads.** 282,535 clusters, 275,299 carrying a protein, 188,319 distinct proteins.

| Step | Wall | Peak RSS | Result |
|---|---|---|---|
| `disorder` (metapredict v3, in-process) | 6:53 | 2.8 GB | 155,862 proteins with IDR regions; no refusals, no failures |
| `homology` (mmseqs2, 8 threads, SwissProt + the mouse RefSeq proteome `mus_musculus@refseq-GCF_000001635.27`) | 1:27:18 | 4.9 GB | SwissProt hit 116,029 proteins (61.6 %), proteome 119,043 (63.2 %); no refusals, no failures |
| `transcriptome annotate` publish, both from the cache | 1:05 | 6.0 GB | revision `20261209T222752Z-d049dd06`; `CURRENT` repointed, `20261208T162638Z-91ce9631` kept |

The published table: 1,672,894 rows × 64 columns. By cluster of ≥ 2 reads:
- `orf_features`: hit 275,299, no_hit 7,236.
- `read_vote`: hit 230,091 (92.7 % of members found in the align); the 2026-11-29 review's 230,091 reproduced.
- SwissProt: hit 179,895, no_hit 95,404. Proteome: hit 184,045, no_hit 91,254. Of the proteome hits, the best hit's completeness is full_length 91,943, fragment 75,993, partial 14,721, extended 1,388; identity median 1.0, 154,857 at ≥ 0.98.
- `disorder` regions: hit 226,190.
- Layers: `equivalent` 895,413 edges, `contained` 4,803,286, `same_gene` 210,325, `shared_reads` 648,063 (as measured unpublished in P5).

The vote's genes are 19,766 against the review's 19,781; the 15 are not yet traced.

**em_261120 through the cache.** Copied from E: to ext4 first (verified by SHA-256 and a whole read of its clusters; `C:\Users\puddy\system\docs\CHANGELOG.md`, 2026-12-09). 371,071 clusters of ≥ 2 reads, 354,271 carrying a protein, 163,482 distinct proteins. 83,511 of them (51.1 %) are em_261116's, counted by key on their own, and the cache's `already_done` was 83,511 for both annotators; 79,971 were computed. Homology 2,192 s (about 2,200 proteins a minute, em_261116's rate), disorder 172 s; 39:33 in all at 4.9 GB. SwissProt hit 100,599, proteome 103,235, disorder regions 132,496.

**A rerun after an injected failure.** 20,000 of em_261116's proteins into a scratch cache in batches of 5,000, the second batch made to raise. Run 1: 15,000 hit, 5,000 stored `failed`, the batch's `RuntimeError` in `failed_batches`. Run 2: `already_done` 15,000, attempted 5,000, all hit. Run 3: `already_done` 20,000, attempted 0.

**Follow-ups.**
- `thirdparty.mmseqs2_run` starts mmseqs with a plain `Popen` and forwards no signal: stopped by SIGTERM, an mmseqs child outlived its parent by a few seconds. `thirdparty.jvm` is the pattern to follow. Fixed in PR3.0 P3: mmseqs now runs under `thirdparty.process`, the JVM runner's supervision moved into a module of its own.
- The proteome's label is part of the homology identity, so the same FASTA under another label is computed again. Keying the proteome by its SHA-256 alone would make the label a display name; it would also change the identity of every cache made so far.
- The stopped publish left a homology cache under the directory-name label (`~/.constellation/annotation/055fbbbea97bad077e3af4eb5cedb511/`, empty batches, 13 MB of work files). Left in place; removing it is the PI's call.

### PR1.1 P6 measurements (em_261116, ext4, `--threads 5`, 2026-12-08)

The atlas built from the copy (P0) twice on the same machine and environment (rebuilt 2026-12-08: torch 2.15.0, pyarrow 22.0.0, so the times are not comparable with 2026-12-03's): `main` (`2c4d8ad`) into a separate directory as the baseline, and the branch (`8c2da06`) into `em_261116/atlas/`. Afterwards every file of the copy still had its SHA-256 from E:, read from disk.

| | `main` | branch |
|---|---|---|
| wall time, every stage | 1:12:24 | 1:13:13 |
| peak RSS | 14.6 GB | 14.2 GB |
| members | 1,672,894 clusters, 9,420,584 reads; 9,415,066 admitted, 1,278 below floor, 3,375 under-placed, 1,245 unplaced | the same |
| store verification | all 9,420,584 reads rebuilt byte for byte | the same |
| evidence templates | 44,790, parents of 47,786 clusters; 263 unverified (`columns: p_value differs`) | 44,790; 263 `float_drift` (the same 263, `p_value` only), 5,013 with a note that floats agree within `FLOAT_RTOL` but not bit for bit; none unverified or raised |
| cluster mappings | 46,622 `replay`, 739 `replay+aligned`, 425 `aligned` | 47,029 `replay`, 757 `replay+aligned` |
| columns | 157,424: 97,114 mapped, 58,558 insertion, 1,752 outside | 157,424 (the same rows): 97,500 mapped, 58,546 insertion, 1,378 outside |
| disk | 4.3 GB | 4.4 GB (evidence 38 MB, tables 1.2 GB, FASTA 1.0 GB, support 2.2 GB) |

**The columns the fix moved.** Joined on (cluster, candidate, frame column, template column), the two builds have the same 157,424 columns. 60 mapped columns moved, with a median shift of 297 consensus columns (maximum 341), and 758 changed status (292 insertion → mapped, 278 outside → insertion, 141 outside → mapped, 45 mapped → outside, 2 mapped → insertion). All 818 are in clusters `main` did not map by replay. 785 are in 159 of the 425 `aligned` clusters, which the branch maps by replay, and 22 in 12 of them that are rebuilt survivors (`replay+aligned`). 11 moved columns are in 5 `replay+aligned` clusters, where the fallback is now `realign.align_finalist`. The other 254 formerly `aligned` clusters came out the same through the old fallback, and no cluster `main` mapped by replay changed. So the fallback put about one cluster in three of the 425 on the wrong columns, by around 300 columns where it moved them (W1).

**Kill, resume and prune** (a separate build into `~/data/atlas-trials/em_261116/` with the branch's code, each step's result checked against the branch atlas above by rules written beforehand). (1) A `--no-fasta` build killed with SIGKILL on its whole process group at support block 40 of 144 left an empty `.building-*` and a `.work/` of 1,004 files (4.5 GB), and no `CURRENT`. (2) `--no-fasta --resume` reused the 40 stamped blocks, built the rest and published revision R1 in 1:03:08 at a peak of 13.6 GB, then removed `.work/` and the donor. R1's files equal the reference's, apart from the manifest, the stage records and the absent FASTA. Its stage keys are the same, and its replays are the same (44,527 verified, 263 `float_drift`). (3) A build with FASTA took R1's four stages by hard link and wrote only the FASTA, as R2, in 1:46 at 1.5 GB. R2 equals the reference file for file, FASTA included. (4) A plain build then said `up to date` and changed nothing. `--prune` removed R1 alone and logged it. R2 was the same byte for byte afterwards, every file it had shared with R1 was back to one link, and `--verify all` rebuilt all 9,420,584 reads from it. The copy of the run, the reference atlas and the `main` baseline were unchanged throughout (SHA-256 and listings).

### P4–P10 measurements (em_261116, ext4, 6 workers of this 12-core workstation, 2026-12-03)

**The build** (`transcriptome atlas`, every stage; the support blocks of an earlier full build reused under the same key):

| Stage | Result |
|---|---|
| support, built whole | 18.5 min: membership, facts and the consensus copy 72 s (parent peak 4.5 GB), alignment 951 s (0.7 ms a read a worker: `pairwise_align` 0.41 ms, the walk, the judgement and the per-read rebuild check about 0.2 ms), the reduction 32 s in 8 buckets, the verification of a 2,000-cluster sample 10 s. Each worker held about 1.6 GB of its own. |
| support, verification of every read | 159 s: all 9,420,584 members rebuilt from the finished store, byte for byte. |
| members | 9,420,584 in 1,672,894 clusters (9,319,217 own, 101,367 absorbed, no fold); 9,415,057 admitted, 1,287 below their floor, 3,375 placed over less than half, 1,245 with no alignment (kept whole). The run predates the extent rule: every placed read is `EXTENT_UNJUDGED`. |
| evidence | 14 min: 44,790 templates replayed (the parents of 47,786 clusters; assignments sorted in 27 s); 44,527 verified, 263 did not (all on `columns: p_value differs` — the run was made on OSC, and some recomputed p-values differ beyond `replay.FLOAT_RTOL`; nodes, membership and records matched), none raised. Mappings: 46,622 `replay`, 739 `replay+aligned`, 425 `aligned`. Each worker about 2 GB of its own. 157,424 columns, 147,191 arcs. |
| tables | 42 s. |
| FASTA | 474 s through pysam's single-threaded BGZF writer; 93 s once streamed through `bgzip -@ threads` (fixed in P10). |
| disk | support 2.2 GB (`reads.arrow` 1.5 GB: about 160 bytes a read of fixed columns), tables 1.2 GB, FASTA 1.0 GB, evidence 34 MB; the work directory about 3 GB while building. |

**The browser** (in-process through its HTTP API, a fresh server for each run of the measurements):

| What | Target | Measured |
|---|---|---|
| A page of clusters (warm) | ≤ 100 ms | 35 ms (the first, with the index loaded and sorted: 0.37 s) |
| Cluster 1857 (11,891 reads) | ≤ 1 s first, ≤ 300 ms warm | 0.18 s first, 0.024 s warm (by replay: about 24 s) |
| The 50,149-read cluster (1172) | ≤ 2 s first | 0.38 s |
| Id / read-id search | ≤ 100 ms | 23 ms / 13 ms |
| Protein substring | ≤ 1 s | 0.73–0.80 s (a scan of the protein column; no k-mer index needed) |
| Server start to the first cluster | ≤ 5 s | ready in 2.7 s, then 0.37 s for the list and about 0.2 s for the cluster |
| Server memory | ≤ 2 GB | 2.1 GB resident after 1,000 views, of which 0.93 GB memory-mapped atlas pages the kernel can drop; 1.19 GB anonymous |
| 1,000 random clusters, first touch | reported | p50 67–73 ms, p99 100–201 ms (one 3.7 s outlier in one of two runs, not repeated) |

**Found on the way, for later:** a frame column a node does not carry (an insertion of a sibling) has no consensus column, so an arc between two of them is not drawn (cluster 1046: 236 of its template's 243 arcs); they could be drawn at their insertion points. A replay that differs from the run only beyond `FLOAT_RTOL` in an evidence float still has an exact frame-to-consensus mapping, which the evidence could use instead of the alignment fallback. Under replay, a rebuilt cluster's sample column is empty (before this PR too).

### P0 measurements (em_261116, ext4, `scripts/bench-transcriptome-atlas.py`)

| Mode | Result |
|---|---|
| `membership` | 13 s, peak 5 GB. All 9,420,584 member rows recovered from round 12's node membership; every cluster's count, and every `(cluster, read_id)` pair, equals `cluster_membership.parquet`. 9,319,217 reads of a cluster's own node, 101,367 of nodes the final merge absorbed; no fold in this run. |
| `align` (100k reads in corpus order) | 0.30 ms a read (48 CPU-minutes for the run); 4.1 departures, 1.5 insertions (1.8 inserted bases) and 4.8 clipped bases a read; 13 unplaced; about 148 bytes a read in the store (1.4 GB for the run). |
| `evidence` (40 of the 45,272 templates with candidates) | replay median 0.41 s, mean 0.75 s, all verified: 9.5 CPU-hours for the run one template at a time. Each call rereads the round's assignment shards, so P6 replays in a batch — the round's assignments read once, the run's own per-template code in a fork pool — which costs about what the M-step did. |

