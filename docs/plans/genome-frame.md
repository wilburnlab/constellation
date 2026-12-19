# PR3b: the genome frame

**Status:** detailed plan, revision 2 (2026-12-17), **approved by the PI as proposed the same day** (§9: questions 1–7, 9 and 10 as proposed; 8 deferred to P0b). **P0a done** (§10): the decision table, the relations' recall, the multi-part index pinned, and the page experiment designed. **G1 passed (2026-12-19):** the table approved, both open choices decided as SQANTI3 has them, and the categories' purpose stated (§2.4, §9). **P1 done (2026-12-19, §10.5):** the content digest, `derived/` and its three entries, the release lock, `import --install`. **Its review (Codex, 2026-12-19, PR #129) found five P1 and six P2 defects, all fixed (§10.6).** **P0b is next, on OSC** (PI, 2026-12-19: this machine is busy). **PR3b is split** (PI, 2026-12-19): the first PR holds P0a, G1 and P1 (this plan, the decision table, the references); later PRs hold P2–P3 (the `genome` and `genome_features` stages), then P4–P8.
- Revision 1 was reviewed by Codex the same day. Its five P1 findings, nine P2 findings and five planning gaps are answered here, each in the section it changes, and listed in §12.
- Built: P0a and P1 (§10, §10.5, §10.6). Not built: P2–P8.
- Branch `feat/genome-frame` from `main` at `49b4e7d` (PR4 merged).
- This is PR3b of [transcriptome-atlas.md](transcriptome-atlas.md) §8, which keeps the summary, the decisions and the status.
- It also covers:
  - the genome-frame constellation pages that [explore-v2.md](explore-v2.md) §2 and §3.7 deferred to after PR3b;
  - the links between a cluster and its locus.

**What it adds:**
- **References:**
  - a `derived/` directory in each reference install, for what is built from it;
  - a release-level lock;
  - `reference import --install DIR`, to copy an install into the cache.
- **The `genome` stage:** every consensus mapped to the genome with one whole-reference index, with its blocks and introns.
- **The `genome_features` stage:**
  - SQANTI3's structural categories, reproduced natively from a versioned decision table. They are a reproduction for compatibility, not Constellation's own classification of transcript structure (§2.4);
  - internal priming;
  - each cluster's locus membership;
  - the `same_locus` layer.
- **The `relations` stage:** the template graph's other relations, measured over the atlas's consensus sequences.
- **The genome browser:**
  - an `atlas` source pinned to a revision;
  - a track of consensus alignments coloured by category;
  - a URL locus.
- **Genome-frame constellation pages:** a locus's clusters against the genome's exons, with introns as breaks.
- **Links in both directions** between a cluster in Explore and its locus in the genome browser. A link carries the atlas revision, the population and the reference's content.

**What it changes from §8 of the atlas plan** (each a question for the PI in §9; Codex approved each, some with conditions now met here):
- **`relations` gets a stage of its own**, since it reads no genome (§2.7).
- **Groupings are not written as stages.** Explore v2 already computes them on request, so their scores move into P8's report (§2.8).
- **The `genome` stage keeps the short `cs` tag**, not the long one, under a guarantee: anything that needs the genome's bases checks the reference's content digest first (§2.1, §2.2).
- **A split index is not allowed in PR3b** (§2.3). §8 allowed one behind a gate, and the review showed the gate could not make it correct.
- **`same_locus` is defined by exon overlap alone** (§2.6). A shared intron always implies an exon overlap under the block definition used here, so this changes no locus.

## 1. What the code and this machine hold (2026-12-17, `main` at `49b4e7d`)

**Reference installs** (`sequencing/reference/`):
- **Layout:** `<root>/<organism>/<source>-<release>/{genome/, annotation/, protein.faa, cdna.fna, meta.toml}`.
  - `<root>` is `$CONSTELLATION_REFERENCES_HOME`, then `$XDG_DATA_HOME/constellation/references`, then `~/.constellation/references`.
  - The genome is stored as parquet (`genome/{contigs,sequences}.parquet`, `manifest.json`), never as FASTA.
- **Digests.** `meta.toml`'s `[sha256]` holds the downloads' digests and those of the stored `protein.faa` and `cdna.fna`. **No digest of the genome's content exists.** The mouse install's `fasta` digest is the downloaded `.gz`'s.
- **`reference import` takes files only** (`--fasta`, `--gff3`, `--protein`, `--cdna`) and calls `install_local_release`. That function stages into `.partial/`, renames into place, and moves `current` and the default. It writes `assembly_accession` as null.
- **Locks.**
  - `acquire_fetch_lock` serialises installs per organism.
  - `core.locks.file_lock(path, shared=True)` gives a reader's lock, but no reference code takes one. A release can be removed while something reads it.
- **The mouse install** is `~/data/Nov2026/reference/mus_musculus/refseq-GCF_000001635.27/`: handle `mus_musculus@refseq-GCF_000001635.27`, GRCm39.
  - `genome/` 1.3 GB; `annotation/features.parquet` 97 MB; `cdna.fna` 563 MB; `protein.faa` 72 MB.
  - It holds no FASTA or GFF3, so `reference import` cannot take it.
  - `~/.constellation/references/` does not exist.
- **Nothing knows a `derived/` directory.**
  - `remove_release` deletes the whole release directory.
  - `validate` and `summary` know only genome, annotation, proteome and cdna.
  - `list_installed` sizes every file under a release.
  - `materialise_genome_fasta` writes a FASTA keyed by a BLAKE2b of names, lengths and sequences.
  - `minimap2_build_index` skips a rebuild when the `.mmi` is newer than the FASTA (mtime, no key).

**The annotation** (`features.parquet`, `FEATURE_TABLE`, 0-based half-open):
- **Size:** 3,110,422 rows.
- **Rows by type:** exon 1,584,265; CDS 1,204,385; mRNA 97,339; gene 40,402; lnc_RNA 23,635; transcript 11,595; pseudogene 10,364.
- **Every exon has a parent.**
  - Most parents are transcripts: mRNA 1,322,910; transcript 163,740; lnc_RNA 86,216.
  - Others are gene-like features: pseudogene 4,069; small RNAs; V, J and C gene segments.
- **Ids.** Gene ids are in `attributes_json` (`Dbxref` `GeneID:…`). A transcript's gene is its `parent_id`.
- **No intron-chain representation exists.**

**Alignment** (`sequencing/align/`):
- **`map_to_genome` takes a demux directory and a `GenomeReference` object, not a handle.**
  - The object may come from an install, from a FASTA, or from memory.
  - Defaults: `-ax splice -uf --cs=long --secondary=no -y`.
  - It writes `genome.fa` and `genome.mmi` into each output directory.
- **Reusable as they are:**
  - `minimap2_run` / `minimap2_stream`;
  - the alignment, block and intron schemas;
  - `parse_cigar_blocks`, `parse_cs_long_blocks`, `blocks_to_junctions`.
- **`_motif_at` is strand-naive:** an intron on − reads `CT-AC`.
- **minimap2.** The env holds 2.31 (`2.31-r1302`), and CI installs minimap2 and samtools. `thirdparty/minimap2.py` is a stub pinned at 2.28.
- **A multi-part index changes which alignments are primary** (Codex's finding, reproduced here, §2.3).
  - The setup: a 2,000-nt query that matches two identical contigs equally well.
  - Mapped against a one-part `.mmi`, minimap2 gives a primary and a secondary, both at MAPQ 0.
  - Mapped against a `.mmi` built with `-I` so that each contig is its own part, it gives **two primaries at MAPQ 60**.
  - `--split-prefix`, minimap2's remedy, refuses `--cs`: `--cs or --MD doesn't work with --split-prefix`.

**The atlas and its stages** (`transcriptome/annotate/export.py`):
- **Ownership.** `OWNERS` names `genome` (depends on `tables`) and `genome_features` (depends on `genome` and `tables`).
- **Stage keys.** `publish_stages` keys a stage by its version, its dependencies' keys, its files' SHA-256s and its declared inputs. Those are known only after the work.
- **What exists and what doesn't.**
  - `tests/_annotation_stage_fixtures.py` makes stand-in `genome` / `genome_features` stages.
  - `--grouping` and `map-atlas` do not exist.
- **Layer families.** A layer's family is read from its descriptor first (`viz/explore/grouping.py::family_of`).
- **Groupings.** Explore's groupings make every in-scope cluster without an edge a group of one.
- **The reference.** `AtlasManifest` records none.
- **`equivalent` and `contained`** are annotation-owned layers (`layers.py`), from the EM's final cluster edges. Publication refuses a layer name owned by two stages.

**The template graph** (`em/graph.py`). Three paths produce edges, not the two revision 1 counted:
- `_relate_task` reads `PRODUCED_RELATIONS` (`:1572`), below a fork, through the module global `_KERNEL_STATE`;
- `build_graph`'s `dropped` statistics read it (`:2141`);
- **`_twin_edges`** (`:1636`, called at `:2105`) emits `equivalent` edges between byte-identical sequences without either.

The tuple is pinned by `tests/test_em_graph.py:207`, and the EM's outputs by golden digests in `tests/test_em_evidence.py`.

**No SQANTI-like code exists:** no FSM, ISM, NIC, NNC, internal priming or intron chain anywhere.

**The browsers:**
- **Genome modality source kinds** are `Literal["align","cluster"]`. An `atlas` kind touches:
  - `_load_source`, `inspect_source`, `viz/cli.py` and the kernels' `discover`;
  - `DOMAIN_IMPORTS`;
  - six hard-coded frontend lists: `types.ts:12`, `DatasetManagerPopover.ts:16`, `GenomeBrowser.ts:96`, `GenomeBrowserForm.ts:33`/`:384`, `fake_server.ts`, and `descriptors.test.ts`, which counts six kinds.
- **The genome SPA keeps no locus in its URL**, and `parseLocus` is private.
- **The transcriptome SPA ignores which session a URL names, and falls back silently.**
  - It takes the first transcriptome session (`main_transcriptome.ts:26`).
  - It falls back to the first run when the URL's run is not found (`TranscriptomeBrowser.ts:286`).
  - Its URL takes no revision.
- **Pages.**
  - `pages.py::Instance` has no frame kind, and `page_id` hashes the literal `de_novo|`.
  - A saved view's page is read with `frame = int(page.get("frame"))` (`views.py:101`).
  - `engine/matrix` draws one span per row.

**The data:** em_261116, revision `20261213T041850Z-d92d43ea`, holds 1,672,894 clusters, 282,535 of them with ≥ 2 reads. Its layers are listed in [explore-v2.md](explore-v2.md) §1.

**This machine:**
- **Resources:** 10 cores, 19 GB RAM, 816 GB free on `/`.
- **At the time of writing:** a 14 GB-heap EncyclopeDIA job that is not this work's holds about 10 GB, leaving about 1 GB.
- **P0b's measurements wait until it is done.** This work never stops it.

## 2. The atlas side

### 2.1 References: `derived/`, a release lock, content identity

**The content digest.**
- **Definition.** SHA-256 over each contig's name, length and sequence, in stored order. It identifies the sequence, not a file's formatting: a re-write with other row groups keeps it.
- **Computed once, at import or fetch,** and written to `meta.toml` (`[sha256] genome_content`).
- **Checked against a fast identity.** `derived/identities.json` keeps it beside the identity (path, size, mtime) of `genome/{contigs,sequences}.parquet` (§10.5).
  - A reader compares that identity before it trusts the digest.
  - A changed identity means the content is hashed again, under the release lock (below).

**`derived/`.**
- An install gains `<release>/derived/<name>-<key16>/`, each entry built by `core.stages.stamped_build`.
- The key is in the name, since `stamped_build` refuses another key at the same path. A changed parameter makes a new entry beside the old one and removes nothing.
- **An entry's files are recorded** (§10.6). Its `record.json` lists each file it was published with: SHA-256, size and mtime.
  - Reuse checks size and mtime, and hashes a file in full when its identity changed.
  - A missing, unexpected or altered file makes the entry damaged. It is refused, never reused, and never rebuilt in place.
  - The FASTA is published only when the content digest computed from the written file, read through its `.fai`, is the genome's.
  - The index is published only when minimap2 reports one part. The count is recorded, and an entry recording anything else is refused.

| Entry | Holds | Key |
|---|---|---|
| `genome_fasta-<key>` | `genome.fa`, `.fai` | the content digest, the writer's version |
| `minimap2-<key>` | `genome.mmi` | the FASTA entry's key, minimap2's version and SHA-256, the preset and every indexing flag (`-I` set above the genome's length, §2.3) |
| `intron_chains-<key>` | the annotation's transcripts as exon and intron chains (§2.5) | the annotation's SHA-256, the builder's version |

**The release lock.**
- `<root>/.locks/<organism>/<release>.release.lock`, taken through `core.locks.file_lock` (§10.6). It lives outside the release and its organism's directory and is never removed, so a waiter and the next holder always share one lock.
  - **Shared** by every operation that reads the release's files: a derived build, a mapping, a page's FASTA read, the intron-chain build.
  - **Exclusive** for `remove` and a forced refresh's swap.
  - **Once, at the operation's boundary.** What runs under it uses `derived`'s `*_locked` forms, which take nothing.
- **The fetch lock** (`<root>/.locks/<organism>/<release>.fetch.lock`) and **the organism lock** (`<root>/.locks/<organism>.organism.lock`):
  - every installer holds the organism lock shared;
  - removing an organism whole takes it exclusive and lists the organism's releases only after that.
- **A forced refresh** stages the new install and checks it whole first. Then, under the release lock exclusive, it renames the old install aside to `.<release>.retired-*`, renames the new one into place, and renames the old one back on failure. It removes the retired one after publication.
- **Across processes** the guarantee is `fcntl`'s (Linux, WSL, macOS). Without `fcntl`, the lock is a readers–writer lock between the threads of one process and excludes no other process (`core.locks.CROSS_PROCESS`).
- **Lifetime.** A shared holder keeps the lock for the whole operation, so a release cannot be removed or replaced under a mapping or a build.
- **Browser reads** take it per request, never across requests. Each request checks the content digest (above), so a release replaced between two requests is noticed by the second.
- **Order.** Organism lock, then fetch lock, then release lock, never the reverse.

**What reuses `derived/`.**
- Only an installed reference reached by handle reuses it.
- `map_to_genome` given a `GenomeReference` from an install, with flags equal to an entry's, reuses that entry. The genome's content digest must be the install's, checked under the lock. `transcriptome align` takes the lock before it loads the genome and annotation and holds it until it returns, so all three come from one snapshot (§10.6).
- Given anything else (a FASTA, an object in memory, a read-only root), it keeps today's output-local `genome.fa` / `genome.mmi`. A read-only root is detected by a failed lock or write and reported, not an error.
- `map-atlas` takes only an installed reference.

**`validate`, `summary`, `list_installed`.**
- They report `derived/` apart from the four components.
- `validate` checks each entry's `_SUCCESS` against its `record.json` and hashes every file it records. It lists unfinished builds (`.building-*`) without removing them.
- `remove` is unchanged in what it deletes (the release directory, whole), and now takes the release lock exclusive.

**`reference import --install DIR`.**
- **What it does.** It copies an existing install into the cache, under the fetch lock, through `.partial/` and a rename, keeping its handle, `assembly_accession` and `annotation_release`.
- **Checks.**
  - Each copied file's SHA-256 is checked against the source's.
  - Where `meta.toml` stores digests (protein, cDNA), the files are checked against those too.
  - The copy must be whole before it is published (`reference.validate.validate_release`, deep, the same check as `reference validate`). That means:
    - every component `[contents]` declares, with every file it needs;
    - the genome loading, and the annotation's keys closing into it;
    - no component declared absent present, or with a stored digest;
    - more than metadata.
  - The content digest is computed and written.
- **`derived/` is not copied:** it is rebuilt where it is used.
- **The source is only read.** An existing release is refused. There is no `--replace` (§10.5): removing and then importing does the same, each step under the data-safety procedure.

### 2.2 The `genome` stage

**Mapping.**
- **The command:** `minimap2 -ax splice -uf --secondary=yes -N 5 --cs -t N <derived index> cluster.fa.gz`. The consensus is in transcript sense.
- **SAM, parsed as it streams**, because PAF cannot tell supplementary from primary. Supplementary alignments are kept, for fusions.
- **One primary per mapped cluster is an invariant of the parser.** A second primary for one query, or a secondary or supplementary with no primary, stops the mapping and publishes nothing (§2.3).
- **Short `cs`.** The short tag plus the consensus and the genome's bases rebuild the long form exactly.
  - Every use that needs bases checks the reference's content digest against the stage's (below).
  - The track's mismatch marks need no bases: a short `cs` substitution carries both of its bases.
- **Scope:** every cluster with a consensus.

**Work identity and restart** (Codex's gap 3.3).
- A run has a **work key**, fixed before any work. It covers:
  - the atlas's `tables` stage key and the FASTA's digest (the consensus input and its order);
  - the reference's content digest;
  - minimap2's version, SHA-256 and full argument list;
  - the parser's and schema's versions;
  - the part size;
  - the thread count, recorded but not in the key: it does not change minimap2's output for a given index.
- **Where the work goes.** `<atlas>/work/map-atlas-<workkey16>/`.
  - A part is a contiguous range of the index's rows.
  - Each part writes `part-NNNNN.parquet` and then `part-NNNNN.json`, holding its first and last cluster ids, its row count, its file's SHA-256 and `complete: true`.
  - A part is used on restart only if its JSON exists, matches its file's hash, and covers exactly its range.
- **Other work directories.** Another key's directory is never read, and never deleted. The verb lists it, with its key and size, as a candidate for the user to remove.
- **Publication** concatenates the parts in order, writes the stage, and keys it as `publish_stages` does. The stage's record carries the work key.

**`alignments.parquet`**, one row per alignment, sorted by `(cluster_id, rank)`:

| Column | Type | Meaning |
|---|---|---|
| `cluster_id` | int64 | |
| `rank` | int16 | 0 the primary; then supplementary, then secondary, each in minimap2's order |
| `kind` | dictionary string | `primary`, `supplementary`, `secondary` |
| `contig` | dictionary string | |
| `strand` | string | the consensus's sense on the genome |
| `ref_start`, `ref_end` | int64 | 0-based half-open |
| `query_start`, `query_end`, `query_length` | int32 | on the consensus, in its own sense |
| `cigar` | string | |
| `cs` | string | short form |
| `mapq` | int16 | |
| `n_match`, `n_mismatch`, `n_insert`, `n_delete` | int32 | from `cs`; introns are not deletions |
| `identity` | float32 | `n_match / (n_match + n_mismatch + n_insert + n_delete)` |
| `aligned_fraction` | float32 | `(query_end − query_start) / query_length` |
| `alignment_score` | int32 | `AS` |
| `n_blocks` | int16 | |

**`blocks.parquet`**, one row per exon block or intron, sorted by `(cluster_id, rank, index)`:
- **Columns:** `kind` (`exon` / `intron`); `ref_start` / `ref_end`; `query_start` / `query_end` (equal for an intron); `motif`.
- **An intron is an `N` operation, and only that.** A block is the reference interval between two introns, or between an end and an intron, deletions included. A block always begins and ends with a matched base, as minimap2 writes them. A test pins both.
- **The motif** is read in the consensus's sense (on −, the reverse complement, so a canonical intron is `GT-AG` either way). It is null within 2 nt of a contig's end.

**`by_locus/`**, a second copy for window reads:
- Partitioned by contig and sorted by `(strand, ref_start)`, one row per alignment, with its blocks inline (`list<struct>`).
- Row groups of at most 16,384 rows, so each group's statistics on `ref_start` (min) and `ref_end` (max) are tight enough to prune (§3.1).

**The stage's record** names:
- the reference handle, `assembly_accession` and content digest;
- minimap2's version and SHA-256, the flags, and the index entry's key (one part);
- the work key;
- the clusters mapped, those with no alignment, and those whose primary was refused (§2.4).

**The stage key** adds the content digest, minimap2's identity, the flags and the work key's parts.

**Reference integrity in use** (Codex's P1.2). Each operation that needs a reference says which kind it needs:

| Needs | Operations | When the installed reference's content digest differs from the stage's |
|---|---|---|
| exact bases | a genome page's frame sequence; rebuilding a long `cs`; internal priming at build | refused, naming both digests. Another installed release whose digest matches is used instead, and its handle is reported. |
| coordinates only | the genome browser's track drawn over a session's reference | drawn with a warning, provided every contig the atlas names has the same name and length; refused otherwise |
| the annotation | categories at build; a page's reference transcripts | the annotation's SHA-256 must equal `genome_features`' recorded one: refused at build; for a page, `with_reference` is refused and the page may be opened without it |

When no installed release has the digest, the refusal says which reference to install (handle and digest). The atlas's own consensus sequences need no reference and are always available.

### 2.3 One whole-reference index; no split index in PR3b

- **The finding.** A multi-part index gives each part its own primary (§1), so it breaks:
  - one primary per cluster;
  - multi-mapper detection through secondaries;
  - every rule downstream of them.

  The remedy, `--split-prefix`, refuses `--cs`.
- **Why §8's gate cannot help.** It compared against single-index mappings made one chromosome set at a time, and those lack competition between chromosome sets themselves. A gate of that kind cannot establish that a global primary is right.
- **So PR3b publishes only from a one-part index of the whole reference.**
  - The index entry is built with `-I` set above the genome's total length, and records one part.
  - The mapper refuses an index entry recording more than one.
  - The parser's one-primary invariant (§2.2) is the second guard.
- **If the index does not fit here.** P0b measures the peak RSS of building it and of mapping with it, with nothing else running. If the peak does not fit, PR3b stops at P0b and the PI chooses:
  - **(a)** map on a larger machine (OSC) with the same verb, and bring the atlas revision back;
  - **(b)** a later PR that specifies a global reconciliation of per-part results and validates it on cases built for it: identical placements on two parts; a primary and a supplementary on two parts; paralogs and repeats, stratified.

  Neither is built in PR3b.
- **Tests:**
  - a two-part index of the two-identical-contigs fixture is refused;
  - a SAM stream with two primaries for one query stops the parse.

### 2.4 Categories

**SQANTI's categories, implemented natively; SQANTI3 is not installed or run** (PI, 2026-12-09).

**What these categories are, and are not** (PI, 2026-12-19).
- **The goal is to reproduce SQANTI3's classification.** A cluster gets the category SQANTI3 would give it, including where SQANTI3's rule is not what a biologically motivated rule would give (§10.1, open choice A). The labels then mean what they mean in the literature that uses them.
- **They are not Constellation's own classification of transcript structure.** That is a separate design, not begun and not part of PR3b. It would have its own table and its own columns, and would not edit this one.
- **The names say so.** The columns are `sqanti3_category` and `sqanti3_subcategory`, and the descriptor names the vocabulary (`sqanti3-structural_category`) and the table's SQANTI3 commit, so a later classification can take a name of its own without a rename.
- **Departures stay few.** The table departs from SQANTI3 only where SQANTI3's answer depends on the order it finds candidates, where its code contradicts its own stated intent, or where Constellation's input differs (§10.1). Each departure records SQANTI3's answer.
- **Sources.** Every rule cites the SQANTI3 definition it implements: the SQANTI3 paper (Pardo-Palacios et al., *Nature Methods*, 2024), the original SQANTI paper (Tardaguila et al., *Genome Research*, 2018), and the SQANTI3 documentation's isoform-classification page at a recorded commit.
- **Where they are silent**, the table states a decision and marks it as one.

**A decision table, versioned, approved before code** (Codex's P1.5). *Written in P0a (§10.1); where it differs from the outline below, the table holds, and §10.1 lists the corrections.*
- **P0a writes it** as `constellation/data/isoform_categories.toml`:
  - an ordered list of rules, each with its applicability, inputs, output category and subcategory, citation (quoted text), and fallback;
  - the hand-built cases, each with its expected answer.
- **Identity.** The classifier's identity is the table's SHA-256 with the code's version. It is in `genome_features`' stage key, so a changed table rebuilds the stage.
- **The table's approval by the PI is gate G1, before P3.**

**The procedure the table fills in.** It is fixed here, so the table cannot leave an order unstated.
1. **Admission.** No alignment: `no_hit`. A primary with `identity` < 0.90 or `aligned_fraction` < 0.5: `refused`, with the reason. The thresholds are in the descriptor; their final values wait for P0b's distributions (§9 question 8).
2. **Fusion, as SQANTI3 defines it** (open choice B, decided at G1, §9): one alignment reaching two or more non-overlapping genes (the table's NOVEL rules). It is reached only after FSM and ISM fail.
   - Supplementary segments play no part in any category. They are reported in `n_supplementary` and `supplementary_genes`.
   - *Superseded:* revision 2's outline here made fusion a property of the primary and its supplementary segments, and listed the cases that would need. The G1 decision withdrew it.
3. **Candidates.** The primary's matching reference transcripts: same strand, at least one exonic base shared.
4. **Each candidate gives one category.** The candidate's own category is computed against that candidate alone, by the table's multi-exon or mono-exon rules.
5. **The cluster's category** is the best category among the candidates, by SQANTI3's documented precedence. The cluster's matched transcript is the winning category's best candidate, by:
   - most matched junctions;
   - then the smallest sum of end distances;
   - then transcript id, then transcript feature id (the table's D1: a transcript id can repeat, a feature id cannot).

   Precedence comes before the tie-break.
6. **No candidate.** Then, in order: `antisense` (an opposite-strand exon overlap); `genic_intron` (wholly within a reference intron of a gene on either strand); `intergenic` (no gene on either strand).
   - A multi-exon cluster takes these as a mono-exon one would.
   - A cluster overlapping both strands' genes, with a same-strand candidate, is decided at step 5. Sense wins over antisense.
7. **Every admitted primary gets exactly one category or a named refusal** (`unclassifiable`, with the rule that failed). There is no default branch.
   - The classifier's last line raises if reached.
   - A test feeds generated inputs (random chains against random annotations) and asserts one row each, none from a fallthrough.

**What the table must settle**, with a case each:
- **Intron retention** appears in SQANTI3 under both ISM and NIC. The table states the boundary: a retention in a consecutive sub-chain is ISM; otherwise NIC.
- **Known splice sites from two genes:**
  - when the genes overlap: NIC against the candidate that wins;
  - when they do not: fusion, if one alignment reaches both (open choice B); otherwise NNC against the winner, with the second gene named.
- **A cluster spanning overlapping genes** gives a candidate from each, and step 5 decides.
- **Missing or partial annotation:**
  - **Gene-like parents.** An exon whose parent is gene-like (gene, pseudogene, V/D/J/C segment, small-RNA gene) is a transcript of its own, and that parent is its gene.
  - **No ancestor.** An exon with no gene-like ancestor gives `gene_id` null and `gene_status = unresolved`; it is still classified, as a gene of its own (`gene_key` is its feature id).
  - **A gene with no `GeneID`** has `gene_id` null and `gene_status = feature_id`. It is grouped by `gene_key`, its feature id, an integer kept apart from any source id (§10.6).
  - **Chains that are not one chain** are never candidates. These are exons on several contigs or strands, exons on another contig or strand than their transcript, a block or an intron of no length, and overlapping exons. `chain_status` names which, and only `ok` chains are classified against.
- **Subcategories:** FSM's `reference_match` / `alternative_3end` / `alternative_5end` / `alternative_3end5end`, under SQANTI3's end tolerance, cited (50 nt in the paper, to be confirmed there).

**Columns** (feature set `genome`):

| Column | Meaning |
|---|---|
| `sqanti3_category`, `sqanti3_subcategory` | dictionary strings, SQANTI3's values (`[output]` in the table) |
| `gene_id`, `gene`, `gene_status`, `transcript_id` | the matched transcript's |
| `n_junctions`, `n_known_junctions`, `n_novel_donors`, `n_novel_acceptors` | |
| `diff_to_tss`, `diff_to_tts` | signed, in transcript sense |
| `n_canonical`, `n_noncanonical` | introns by motif, counted as SQANTI3 counts them |
| `contig`, `strand`, `start`, `end` | the primary's |
| `fusion_genes` | null unless `fusion` (one alignment across non-overlapping genes) |
| `n_supplementary`, `supplementary_genes` | the primary's supplementary segments, and the genes whose exons they overlap on their own strand. They change no category (§10.1, open choice B) |
| `n_candidates` | candidates considered at step 3 |
| `__state`, `__reason` | as every feature set's |

**Validation** (Codex's gap 3.5) is in three separate parts:
- **Mapping:**
  - the known-answer set below;
  - simulated consensus sequences with errors, from known transcripts.
- **Gene assignment:** the matched gene against the read vote's gene, which is independent of the genome.
- **Category:**
  - **Hand-built cases**, including pairs differing in exactly one property: one donor shifted; one exon removed; strand flipped; an end moved across the tolerance.
  - **Strand symmetry.** The whole fixture reverse-complemented, contigs, features and consensus alike, gives the same categories, except where decision A keeps SQANTI3's dependence on genomic side. Terminal intron retention is ISM on one side and NIC on the other (cases C11 and C12). Those cases are expected to swap, and the test says so.
  - **Input-order invariance.** Features and alignments permuted give identical output.
  - **A known-answer set from the reference itself**, on em_261116's reference in P8. Its samples:
    - a seeded sample of 5,000 RefSeq transcripts from `cdna.fna`, unmodified;
    - each with its first or last exon removed;
    - each with an internal exon skipped.

    **The expected answer is computed against the whole annotation, not assumed from the edit.**
    - A modified chain that equals another isoform's chain is FSM against that isoform. One that is a consecutive part of another isoform is ISM against it.
    - A transcript of two exons with one removed is mono-exon, and follows the mono-exon rules.
    - A skip is NIC only where the new junction joins sites known in the annotation; otherwise NNC.

    The expected answers come from the table's rules applied to the edited chain, and are made independently of the classifier: the chain is known, so no alignment is involved.

    **The report keeps three things apart:**
    - **mapper failures:** the modified sequence's primary is not on its source locus, or does not reproduce the edited chain within the junction tolerance;
    - **annotation ambiguity:** the expected answer is not unique (several isoforms tie on the rule's measure), counted and set aside;
    - **classifier disagreement:** the mapping reproduced the chain, the answer was unique, and the classifier gave another.

    The confusion matrix is of the last kind only.
  - **Hand review.** A seeded sample of 10 clusters per category and subcategory goes on a sheet (alignment, matched transcript, call, and a genome-browser link) for the PI, or someone they name, to review. Agreement is reported.
- **The report** lists disagreements and refusals with their reasons.

### 2.5 Internal priming

As §8 has it:
- **The window** is the 20 nt past the alignment's 3′ end in transcript sense: `[end, end+20)` on +, and the reverse complement of `[start−20, start)` on −.
- **Columns:**
  - `a_fraction_downstream`;
  - `downstream_window`, under 20 where the contig ends;
  - `internal_priming`, a flag whose threshold is in the descriptor (0.6, SQANTI3's documented default, cited in the table).
- **It reads the genome's bases**, so it needs the exact reference (§2.2's table).

### 2.6 Loci: membership columns and `same_locus`

**Per-cluster membership is explicit** (Codex's P1.4). Three columns in the feature set `genome`:

| Column | Values |
|---|---|
| `locus_status` | `assigned`; `ambiguous` (a secondary with `n_match` ≥ 0.98 of its primary's); `refused` (primary below admission); `no_hit` |
| `locus_id` | the locus's representative cluster id for `assigned`; null otherwise. A singleton is its own representative. |
| `locus_size` | members of its locus, for `assigned` |

- **Only `assigned` clusters are in a locus.**
- **The `same_locus` layer stays**, as a star on each locus's representative, with `family="equivalence"` and attributes `locus_id`, `contig`, `strand`, `start` and `end`. A singleton has no edge there, and its column says it is a locus all the same.
- **In Explore**, the columns are ordinary feature columns. A grouping over `same_locus` scoped to `feature.genome.locus_status = 'assigned'` gives exactly the loci, and P8's scoring script reads `locus_id` directly (§2.8).
- **"Page of its locus"** is offered only for `assigned`.

**Edges, and so loci.** Two `assigned` clusters' primaries are joined when they are on one contig and strand and their exon blocks overlap by at least 1 nt.
- **The shared-intron rule of §8 is dropped:** it adds no edge. Two alignments sharing an intron `[d, a)` both have a block ending at `d`, and every block holds at least one base, so both hold `d − 1` (Codex's P2.7). The atlas plan's definition is kept in substance.
- **The boundary fixture:** blocks `[x, y)` and `[y, z)` touch and do not overlap, so there is no edge; a 1-nt overlap gives one.
- **A locus is a connected component.**
  - Built by a sweep over each (contig, strand)'s blocks sorted by start, with union-find. It is never all-against-all.
  - Multi-mappers are `ambiguous` and in no locus. MAPQ is not read.

**Bridges, counted exactly within a bound** (Codex's P2.6).
- For a locus of `n` members, the bridged pairs are `n(n−1)/2` minus the distinct directly joined pairs.
- Direct pairs are enumerated and deduplicated as `(min, max)` keys, which is exact whatever the number of overlap events between two clusters.
- **This is done for loci with `n` ≤ 2,000** (at most about 2M pairs each). A larger locus has its bridged count left null and is listed with `n` and its span.
- **The descriptor gives:**
  - the bridged-pair total over counted loci;
  - the number of loci left uncounted;
  - the largest locus's span and size.
- **A dense fixture** (one locus of 50 clusters with repeated overlaps and several shared junctions per pair) checks the count against a brute-force oracle, and the build's time.

### 2.7 `relations`, in a stage of its own

- **A `relations` stage, depending on `tables` alone** (one new row of `OWNERS`). A remap or an annotation change keeps it, and a test checks that.
- **The layer `relations` holds only relations the atlas does not already have.**
  - Its candidates are `staggered`, `divergent_5p`, `divergent_3p` and `internal_variant`, each with a `relation` attribute.
  - **`equivalent` and `contained` stay where they are:** annotation-owned, from the EM's own final graph, and authoritative. The `relations` layer never holds them, so no name is owned twice.
- **`build_graph(..., relations=PRODUCED_RELATIONS)`** (Codex's P2.1):
  - The set goes into `_KERNEL_STATE` beside the params, so the forked workers read it from there.
  - All three paths obey it: `_relate_task`, the statistics, and `_twin_edges`. Twin edges are `equivalent`, so a set without `equivalent` emits none of them.
  - The statistics count the rows actually written, by relation, beside those measured and dropped.
  - Byte-identical sequences are one class when measured. P4 checks how the builder gives a class's relations to its members, and the test below covers it.
- **The default is today's tuple.** The EM never passes the argument, so its golden digests do not move.
- **Tests:**
  - the golden fixture through the default and through an explicit `relations=PRODUCED_RELATIONS`, giving identical digests;
  - a forked worker seeing a non-default set;
  - **byte-identical inputs with `equivalent` excluded**, giving no `equivalent` edge;
  - statistics equal to the rows written.
- **Measured first (P0a; §10.2: the join's recall is 1.000 for all four, and their reach is bounded by the edit budget):** the candidate join's recall per relation, on a synthetic panel at known stagger, divergent end and internal variant.
  - A relation recalled below 0.9 is held back: not produced, and named in the descriptor with its recall.
  - Each produced relation's recall is recorded.
- **Scope:** clusters with ≥ 2 reads by default (282,535), every cluster on request. P0b measures the cost on a sample.
- **The verb:** `transcriptome annotate --relations [--relations-scope …]`. It publishes the `relations` stage alone and reruns nothing else (`publish_stages` with one stage; the others are carried).

### 2.8 Groupings

- **No `grouping-<name>` stage in PR3b.** Explore v2 computes a grouping on request from any layers, edge filters and scope ([explore-v2.md](explore-v2.md) §3.5). A written grouping would be a second implementation that could disagree with it.
- **The scores move into `scripts/score-grouping.py`**, which P8 runs.
  - It takes a `GroupingDef` and computes the components with Explore's own code.
  - It records the definition's digest, the atlas revision and the stage keys of every layer and label column it reads, so a score can be reproduced.
  - **Label sources:** the read vote's genes, and the loci from `locus_id` restricted to `locus_status = 'assigned'`.
  - Measures: purity, contiguity and ARI.
  - A label source that built the grouping is reported as **agreement**, not validation.
  - Every score gives its coverage: clusters with both a group and a label, against those in scope, with the `ambiguous`, `refused` and `no_hit` clusters counted separately.
- `export.grouping_stage()` stays unused.

## 3. The browsers

### 3.1 An `atlas` source in the genome browser

**The source.**
- `GenomeSource.kind` gains `atlas`. Its entry is the atlas directory and **a revision**.
  - Opened from a link, the source has the link's revision.
  - Opened directly, it has the revision `CURRENT` names at that moment.
  - The source keeps that revision for its life. A newer published revision is a warning in the Datasets popover, and switching is an explicit re-add.
  - A revision no longer on disk is refused at open, `revision_unavailable`, and the client offers to open `CURRENT` instead, saying it is another revision.
- **Loading reads the `genome` stage's record** for the reference handle and content digest.
  - An atlas without the stage is refused, naming `transcriptome map-atlas`.
  - The session's reference is checked by §2.2's table: coordinates only for this track.
- **`DOMAIN_IMPORTS`** gains, used inside functions: `atlas.read.open_atlas`, `AtlasError`, and a new pure function `atlas.read.genome_window(atlas, contig, start, end, *, kinds) -> pa.Table`.

**Window reads** (Codex's P2.5):
- **Overlap is half-open on both ends:** a row is in the window when `ref_start < end` and `ref_end > start`. A row ending exactly at `start` is not in it.
- **Pruning.** `genome_window` reads `by_locus/<contig>` and skips a row group only when its `min(ref_start)` ≥ `end` or its `max(ref_end)` ≤ `start`. That is conservative and correct whatever the alignments' lengths, and the row filter then applies the exact test.
- **An alignment comes whole, with all its blocks**, so a window inside one of its introns draws the line joining the two flanking blocks.
- **Fixtures:**
  - a long intron spanning the window;
  - an alignment starting before the first selected row group;
  - boundary-touching rows on each side.

  The test asserts the rows and the number of row groups read.

**A kernel, `atlas_alignments`.**
- **Its query** is `GenomeQuery` plus `kinds` (primary by default) and `min_reads`.
- **Its vector schema** follows `cluster_pileup`'s members view (`_alignment_view`):
  - `alignment_id` (`cluster_id << 8 | rank`);
  - blocks;
  - mismatch positions from `cs`;
  - `cluster_id`, `n_reads`, `kind`, `sqanti3_category`, `sqanti3_subcategory`, `gene`, `identity` and `locus_status`.

  It is hybrid above its glyph limit.
- **The renderer:**
  - colours by category by default, with a palette validated against the dark surface and every category in the legend;
  - `_alignment_view.ts`'s colour key is widened from numbers to strings;
  - a gear control picks category, subcategory, depth, identity or locus status.
- **Kind lists and fixtures:**
  - the six lists gain the kind, and `descriptors.test.ts` counts seven;
  - `tests/_viz_frontend_fixtures.py` adds an atlas source at index 2 and one `_VECTOR_CASES` tuple, so only the new Arrow file and `metadata.json` change;
  - the three genome fixtures this branch carries modified, with identical contents, are left as they are.

### 3.2 A locus in the genome browser's URL

- **The URL.** The genome SPA reads `#session=ID&locus=CONTIG:START-END`, 1-based inclusive, as typed in its Go-to box.
  - `parseLocus` moves to `modalities/genome/locus.ts`, exported and tested.
  - An unknown contig, or a window off its end, is clamped and reported in the status line.
  - An unknown session is an error that says so. It never opens another session.
- **`GenomeBrowser` takes `initialLocus`** and writes its locus back to the hash, debounced, with `replaceState`.

### 3.3 Links that keep identity (Codex's P1.3)

**A link names what it points at.**

| Part | Why |
|---|---|
| the session id, or a source to open one from | two sessions can hold overlapping cluster ids |
| the atlas path and revision | a revision published between clicks must not change what is shown |
| the population digest | for the explicit fallback below |
| the cluster id | |
| the reference's content digest | the genome side checks it (§2.2) |

**Explore → genome browser.**
- The cluster detail gains a **Locus** line: the primary's `contig:start-end (strand)`, category, gene and locus status. Its server route adds the `genome` feature columns of the revision the client is pinned to.
- **Genome browser** opens a genome session through the generic `POST /api/sessions/open`:
  - `modality: "genome"`;
  - the reference by handle, with the content digest to check;
  - an `atlas` source with **the revision Explore is pinned to**.

  It then opens `/static/genome/…#session=SID&locus=…` in a new tab, the locus padded by 10 % a side.
  - One session per (reference digest, atlas path, revision) is reused while the server runs.
  - The transcriptome client builds a URL and calls a generic route, and imports no genome code.

**Genome browser → Explore.**
- A click on an alignment opens `/static/transcriptome/…#session=SID&run=KEY&revision=REV&population=POP&cluster=ID&ws=explore`.
- **Where SID comes from:**
  - an atlas source opened from a link keeps the originating transcriptome session and run;
  - one opened directly has the client open a transcriptome session for the atlas through `POST /api/sessions/open` first.

**The transcriptome SPA honours the URL, and never falls back silently.**
- **The session.** `#session=` picks it. An unknown one is an error page that offers the server's transcriptome sessions by name.
- **The run.** An unknown run is an error that offers the session's runs. It no longer falls back to the first run when the URL named one.
- **The revision.** `#revision=` pins it; it is passed to the list, detail and support routes as now. A revision no longer on disk is reported, and the user may open `CURRENT`:
  - **with the cluster** only when `CURRENT`'s population digest equals the link's `population`, so the id still names the same cluster, with a note;
  - **without it** otherwise, with a note saying the ids are of another population.

**The dashboard.** Both directions open browser tabs, as standalone does. A dock panel needs a `viz:open` event the dashboard lacks (§9 question 7).

**Tests:**
- two transcriptome sessions with overlapping cluster ids;
- a revision published between opening a cluster and clicking its locus, where the genome side shows the pinned revision;
- a pruned revision, with the explicit `CURRENT` offer, for both an equal and a different population;
- an unknown session or run, which gives an error, not another one;
- a reference replaced under the same handle between two clicks, where the page is refused and the track warns.

## 4. Genome-frame constellation pages

**What it is.**
- A page of kind `genome` shows a set of clusters against one (contig, strand)'s genomic exons, with introns as breaks in the ruler.
- Each member is placed by its own genome alignment, and no member is aligned to another.
- A page needs the exact reference (§2.2).

**The instance, chosen deterministically** (Codex's P2.9). Counts are recorded at every step and shown on the page:
1. **The source's members are sorted by `locus_status`:**
   - `assigned` are eligible;
   - `ambiguous` are eligible for drawing, marked, but never choose the frame;
   - `refused` and `no_hit` are listed, unaligned, with their status as the reason.
2. **The frame's (contig, strand)** is chosen over the whole source before any truncation. It is the one whose `assigned` members hold the most reads; ties go to more members, then the reference's contig order, then `+`.
   - With no `assigned` member, the page is refused, with the counts.
3. **On the frame:** eligible members on the frame's contig and strand. Eligible members elsewhere are listed as `other_locus`, and do not count against the limit.
4. **Truncation:** the 1,000 deepest members on the frame, ties to the lower id. Those left out are counted.
5. **The frame's columns:**
   - **Members:** the union of the retained members' exon blocks (for `ambiguous`, their primary's), merged where they overlap or touch.
   - **Reference exons** (`with_reference`, on by default): the exons of the reference transcripts those members matched, merged in, so an exon no member has is drawn.
   - **The width limit:** at most 200,000 columns, checked after the reference exons. Past it, with `with_reference` the page is refused with both widths, and the client offers it without them. Without them, the page is refused with its width.
6. **Orientation and sequence.** Columns run in transcript sense: on −, the intervals are reversed and the sequence reverse-complemented. The frame's sequence is read from the derived FASTA after the digest check.

**Identities, kept apart** (Codex's P2.2):

| Identity | Covers | Used for |
|---|---|---|
| the page id | kind; revision; population; member ids; frame (contig, strand); `with_reference` | the instance |
| the tables' key | the page id; the `genome` and `genome_features` stage keys; the reference's content digest; the annotation's SHA-256; the frame builder's version | the budget's cache of the aligned tables |
| the reference track | the annotation's SHA-256, `with_reference` | the matched transcripts drawn |
| the request's own | labels, colours, catalogue columns | built per request, never cached with the tables |

- **A de novo page's id is unchanged:** its hash begins with the literal `de_novo|` as now.
- **A test toggles `with_reference`** where the reference adds no column, and checks the two pages differ.

**The wire** extends [explore-v2.md](explore-v2.md) §3.7 and stays lossless: a decoder given only the frame's sequence and the tables rebuilds each member's consensus exactly.
- **Rows** gain `blocks` (`list<struct<lo, hi>>`), the frame columns covered. A column between two of a member's blocks is **skipped** (its intron, or an exon it lacks), never deleted.
- **Ends.** `end5` / `end3` keep their kinds. A soft clip is `clip` unless its block reaches that end of the frame.
- **Departures and insertions** come from the alignment's `cs`, mapped through the column map.
- **A de novo page** writes `blocks` as its one span, so one decoder serves both. The de novo decoding test runs again unchanged.

**Memory** (Codex's gap 3.4). The largest page is 1,000 × 200,000 positions; no structure that size is ever built.
- The server holds spans, blocks, departures and insertions.
- The client holds the same, decoded.
- The matrix draws only the viewport's rows and columns, at its level of detail.
- An acceptance test opens a synthetic page at the limits and checks the server's tables and the client's decoded data against §8's budget.

**`engine/matrix`** gains blocks within a row: blocks joined by a thin line across skipped columns. It is generic and tested without transcriptome input. A one-block row draws exactly as today, with the snapshot unchanged.

**Tracks:**
- the ruler, with breaks labelled with the omitted intron's length;
- the matched reference transcripts in frame columns;
- the instance's coverage;
- the members' catalogue columns, by category by default.

**Order:** by category, then first column, then depth. Any catalogue column is also offered.

**Not here:** a multiple alignment of the members; the page says so.

**Saved views** (Codex's P2.3, P2.4).
- **A genome page is saved as a typed subdocument:**
  - `frame_kind: "genome"`;
  - the members (as now);
  - `contig`, `strand`, `with_reference`;
  - the `genome` and `genome_features` stage keys, the reference's content digest, the annotation's SHA-256 and the frame builder's version.
- **Where it goes is decided by an experiment against `49b4e7d`'s code** (P7), before it is fixed:
  - **(a)** in `page`, with no `frame`; or
  - **(b)** a sibling key, `genome_page`, with `page` null.
- **The experiment runs `49b4e7d`'s `views.py` and `view.ts`** on a view holding each form. It records whether the old reader:
  - restores the rest of the view;
  - reports the page as not restored;
  - keeps the subdocument when it rewrites the view.

  The form chosen is the one under which the old reader restores the rest of the view and reports the page. The view's version is bumped only if neither form does.
  - **A known limit:** an old client that saves a view writes its own state, which has no genome page. That is what a save by that client means. It is said in the release notes, not worked around.
- **Restore:**
  - **Exact** when every recorded key and digest equals the revision's.
  - **A new frame** when the population matches but a stage key, the annotation or the builder differs. The frame is recomputed and the restore report says "a newly computed frame", naming what changed.
  - **Refused** when the reference's digest is not installed, with the reference to install named.

## 5. Phases

| Phase | What | Done when |
|---|---|---|
| P0a | **Written down; synthetic.** <ul><li>The decision table (§2.4), its citations, decisions and cases.</li><li>The candidate join's recall per relation on the synthetic panel.</li><li>The multi-part index behaviour pinned in a fixture.</li><li>The page compatibility experiment's design.</li></ul> | The table and recall in this document (§10) |
| **G1** | **The PI approves the decision table.** | P3 starts after this |
| P1 | **References:** <ul><li>the content digest;</li><li>`derived/` and its three entries;</li><li>the release lock;</li><li>`import --install`;</li><li>`validate` / `summary` / `list_installed`;</li><li>`map_to_genome` reusing an installed reference's index;</li><li>the minimap2 `ToolSpec` made real.</li></ul> | Tests below |
| P0b | **Measured on the real reference**, once the machine is free: <ul><li>the mouse install imported (`import --install`);</li><li>the one-part index's size, and peak RSS building and mapping;</li><li>a seeded 20,000-cluster sample mapped, with throughput, disk per alignment and multi-mapper rate;</li><li>refusal distributions for §2.4's thresholds;</li><li>locus widths and sizes against §2.6 and §4;</li><li>`relations`' cost on a sample.</li></ul> | Numbers in this document. If the index does not fit, stop for the PI (§2.3). |
| P2 | **The `genome` stage** and `transcriptome map-atlas --atlas DIR [--reference HANDLE] [--threads N]`: <ul><li>the work key, parts and restart;</li><li>SAM parsing with the one-primary invariant;</li><li>`by_locus/`;</li><li>the record;</li><li>the integrity checks.</li></ul> | The fixture atlas mapped; restart tests; the multi-part index refused |
| P3 | **`genome_features`:** <ul><li>intron chains;</li><li>categories from the approved table;</li><li>internal priming;</li><li>locus membership and `same_locus`;</li></ul>built by `map-atlas` in the same revision. | Every case in the table; PR3.0's ownership tests on real stages |
| P4 | **`relations`:** the stage, the parameter on all three paths, held-back relations, `annotate --relations` | Golden digests unchanged; recall recorded |
| P5 | **The genome browser:** <ul><li>the `atlas` source pinned to a revision;</li><li>`atlas_alignments`, the window reads and the renderer;</li><li>`#session=` / `#locus=`.</li></ul> | Python and frontend tests; a headless screenshot on the fixture |
| P6 | **The links:** <ul><li>the Locus line;</li><li>both directions;</li><li>the transcriptome SPA's URL handling.</li></ul> | §3.3's tests |
| P7 | **Genome-frame pages:** <ul><li>the instance algorithm;</li><li>identities;</li><li>the wire's `blocks`;</li><li>the matrix's blocks;</li><li>tracks;</li><li>the compatibility experiment, then saved pages.</li></ul> | §4's tests, including the old-reader experiment's |
| P8 | **em_261116, every cluster mapped;** docs; the report (§7) | The report here and in the atlas plan's §10 |

**Dependencies** (Codex's gap 3.2):
- P5–P7 build on P2's fixture stage. Their unit tests can start once P2 is in.
- **Integration acceptance of P6 and P7 waits for P3:** locus membership, matched transcripts, categories and the ambiguous-placement policy.

## 6. Tests

Beyond those written in §§2–4.

**References (P1):**
- An entry is built once and reused; a changed flag makes a second beside it; a killed build leaves `.building-*`, which `validate` lists.
- `remove` takes `derived/` and nothing outside the release, and waits for a shared holder.
- `import --install`:
  - copies and checks every file;
  - refuses an existing release;
  - leaves the source's bytes and mtimes unchanged;
  - keeps the handle and accession;
  - copies no `derived/`.
- The content digest survives a re-write with other row groups.
- **A replace while a derived build holds the lock** waits; **a replace between two browser requests** is noticed by the second.
- **The same handle with different genome content** refuses a page and rebuilding a long `cs`, warns on the track, and reports another release with a matching digest when one is installed.
- **An annotation-only replacement** keeps `genome`, rebuilds `genome_features` at its next `map-atlas`, and refuses a page's `with_reference` until then.

**The `genome` stage (P2).** The fixture is a synthetic genome of three contigs with genes on both strands, and an atlas whose consensus sequences are cut from it. It includes:
- a spliced cluster on each strand, and a mono-exon cluster;
- a fusion;
- a multi-mapper;
- a cluster with no hit;
- a cluster near a contig's end.

What is checked:
- **Alignments:** rows and ranks; the long `cs` rebuilt from the short one; identities from `cs`.
- **Blocks:** introns from `N` only, and motifs in transcript sense.
- **Restart:**
  - a kill after one part, then a rerun, gives identical files;
  - **a truncated part** (a file without its JSON, or with a mismatched hash) is redone;
  - **a changed part size** gives a new work directory;
  - **a missing part** is redone;
  - **a stale work directory** of another key is listed and untouched;
  - **changed input order with completed parts present** gives a new work key.
- **Ownership:** a remap drops `genome_features` and keeps `annotation` and `relations`.

**Categories (P3):**
- every case of the table, one test each, naming its citation;
- **competing transcripts giving different candidate categories**, where precedence decides;
- **mono-exon and partially annotated fusion partners**;
- strand symmetry and input-order invariance;
- the generated-input fallthrough test.

**Loci:**
- **a singleton, an excluded multi-mapper and an unmapped cluster together**, giving three different `locus_status` values, of which only the singleton is a locus;
- the A–B–C bridge;
- the boundary-touching fixture;
- the dense locus against brute force.

**Pages:**
- the lossless decoder on both kinds;
- **no `assigned` member** (refused) and **tied frame candidates** (the stated order);
- `with_reference` pushing past the width limit;
- `with_reference` toggled with identical geometry;
- **the same population with a different mapping stage**, restored as a new frame, said;
- − strand columns in transcript sense;
- a de novo page's id equal to `49b4e7d`'s;
- the old-reader experiment's outcome pinned.

## 7. P8: what is reported on em_261116

- **Mapping:** time, peak memory and rate; clusters with and without a primary, and refused, by read depth; the multi-mapper rate.
- **Categories by read depth.**
- **Validation, in its three parts** (§2.4):
  - the known-answer set's confusion matrix;
  - the matched gene against the read vote's;
  - the hand-review sheet and its agreement;
  - disagreements and refusals with their reasons.
- **The 15 genes PR2 P6 left untraced**, looked for here.
- **`same_locus` against `same_gene`** (independent label sources for each other): purity both ways, with coverage and the excluded counts.
- **`relations`:** each produced relation's count, and the held-back relations' counts.
- **Groupings** (`scripts/score-grouping.py`): `same_locus ∪ contained`, scored against the vote's genes (validation) and the loci (agreement), with coverage and the inputs' identities.
- **Shared consensus sequences** between em_261116 and em_261120, for the nucleotide-keyed alignment cache §8 deferred.
- **Pages:** locus widths and sizes against the limits; time to open a page of the largest locus within them.

## 8. Budgets

P0b sets the numbers marked *measured*. A budget missed in P8 is reported with what was done about it.

| What | Budget |
|---|---|
| Mapping em_261116 | *measured* in P0b from the sample; expected to be hours on 8 threads |
| minimap2's peak RSS | must fit beside the parser's, below, on this machine with nothing else running (§2.3) |
| `map-atlas`' own peak RSS (parsing, parts, writing both orderings), minimap2 aside | ≤ 3 GB. `by_locus/` is written per contig from the parts, never from the whole table in memory. |
| Building `genome_features` (intron chains, categories, loci) | ≤ 4 GB |
| The intron-chain cache | ≤ 1 GB on disk, ≤ 1.5 GB in memory |
| The `genome` stage on disk, both orderings, with metadata | *measured* per alignment on the sample, including multi-mappers and supplementaries; ≤ 2 GB projected, or the PI is told |
| Temporary disk during a run | ≤ 2× the stage's size, in the work directory |
| An atlas track's window (one gene, primary only) | p95 ≤ 300 ms uncached |
| A genome page of 1,000 members | ≤ 2.5 s to open (the de novo budget, [explore-v2.md](explore-v2.md) §8); its tables under Explore's memory budget, built in its heavy slots |
| The page at its limits (1,000 × 200,000) | server tables ≤ 200 MB; client decoded data ≤ 200 MB; no dense array anywhere |
| A page build and track requests at once | track p95 ≤ 2× its single-request figure while a page builds |

## 9. For the PI

Codex's assessment of each question is given with it.

1. **The mouse reference.** Import it by copying the install with `reference import --install`, or point `$CONSTELLATION_REFERENCES_HOME` at `~/data/Nov2026/reference`, which writes `derived/` into `~/data`?
   - *Proposed:* the copy.
   - *Codex:* approve, with the source preserved and the release's lifetime guaranteed (§2.1).
2. **`relations` in a stage of its own**, holding only relations the atlas lacks (§2.7)?
   - *Proposed:* yes.
   - *Codex:* approve, with ownership explicit and filtering complete (§2.7).
3. **No written grouping stage** (§2.8)?
   - *Proposed:* yes.
   - *Codex:* approve, with explicit locus membership and reproducible scoring inputs (§2.6, §2.8).
4. **`transcriptome annotate --relations`** for the `relations` stage?
   - *Proposed:* yes.
   - *Codex:* approve, provided it publishes without rerunning other work (§2.7).
5. **Short `cs`?**
   - *Proposed:* yes.
   - *Codex:* approve, with digest enforcement (§2.2) and a split-index policy (§2.3: none).
6. **The matched reference transcripts' exons in a genome page by default?**
   - *Proposed:* yes.
   - *Codex:* approve, with frame identity, width and restore specified (§4).
7. **Links open new tabs**, in the dashboard too?
   - *Proposed:* yes.
   - *Codex:* approve, once identity survives navigation (§3.3).
8. **The `refused` thresholds** (identity 0.90, aligned fraction 0.5)? *Deferred, as Codex advises,* until P0b reports their distributions and boundary cases.
9. **New:** if the one-part index does not fit here, which of §2.3's (a) and (b)? *Proposed:* (a), mapping on OSC, if it comes to it.
10. **New:** G1, the decision table's approval, as a gate before P3? *Proposed:* yes.

### Decisions (PI, 2026-12-17)

Revision 2 approved as proposed: the copy of the mouse install (1); `relations` in its own stage (2), built by `annotate --relations` (4); no written grouping stage (3); short `cs` under the digest guarantee (5); the matched transcripts' exons in a page by default (6); links as new tabs (7); mapping on OSC if the one-part index does not fit here (9); G1 before P3 (10). The `refused` thresholds (8) wait for P0b.

### G1 (PI, 2026-12-19)

- **The categories' purpose.** They reproduce SQANTI3's classification; they are not Constellation's own classification of transcript structure, which is a separate design for later (§2.4). The columns carry the `sqanti3_` prefix to keep the two apart.
- **The decision table** (`constellation/data/isoform_categories.toml`) is approved, with its eight departures.
- **Open choice A:** SQANTI3's behaviour. Terminal intron retention is ISM or NIC by genomic side (cases C11, C12, excluded from the strand-symmetry test).
- **Open choice B:** SQANTI3's behaviour. `fusion` is one alignment across non-overlapping genes; supplementary segments are reported in `n_supplementary` and `supplementary_genes` and change no category. The atlas plan's §8 rule (fusion from supplementary segments) is withdrawn.

## 10. P0a's decision table and recall

P0a's results (2026-12-17). The decision table and the relation recall go to the PI at G1; P3 starts after it.

### 10.1 The decision table

**`constellation/data/isoform_categories.toml`**: 18 rules, 8 departures, 2 open choices, a hand-built reference of 12 transcripts in 8 genes, 36 cases (every category, every subcategory, both admission states) and 4 internal-priming windows. `tests/test_isoform_categories_table.py` holds it to its own structure. The classifier's tests in P3 are generated from its cases.

**What SQANTI3 defines, and where.**
- **The documentation** (SQANTI3 at `589dfd4`, the same text as its wiki at `b541877`) names the categories in a sentence each. It gives the FSM and ISM subcategories only as figures, and the NIC/NNC ones in a paragraph. It says nothing of how a reference is chosen, how genes are combined, or what fusion means in the classification.
- **The implementation** is therefore the only complete definition. The table was written from it, reading its behaviour (`classification_classifiers.py`, `classification_utils.py`, cDNA Cupcake's `compare_junctions`, the filter's R code). It describes that behaviour in its own words and copies no code.
- **Policy.** The table quotes the documentation where it speaks and follows the implementation where it is a deterministic function of the query and the annotation. It departs only for:
  - iteration order;
  - the code contradicting its own stated intent;
  - Constellation's input differing from SQANTI3's.

**Corrections to §2.4's outline, which the table supersedes:**

| §2.4 said | SQANTI3 does, and the table follows |
|---|---|
| fusion first, from the primary and its supplementary segments | Fusion is one alignment reaching two or more non-overlapping genes on its strand. It is reached only after FSM and ISM fail, and supplementary segments play no part (open choice B). |
| candidates overlap the alignment by an exonic base | Candidates overlap the alignment's span, on either strand; exon overlap is judged per level. |
| antisense: an opposite-strand exon overlap | A multi-exon query is antisense to any opposite-strand transcript whose span it overlaps, even from inside its intron. A mono-exon query needs exon overlap with a multi-exon transcript (C21 against C29). |
| NNC: at least one novel site | NNC also needs the query to reach the "known junction" or "known site" level. A spliced query sharing no splice site, whose leftmost block lies in an intron, is `genic` (C17 against C18). |
| the matched-transcript tie: most junctions, then end distance, then id | Within FSM and ISM: the smallest total end distance. Among other levels: splice-site agreement, exon overlap, block-count difference. Then the lowest id, where SQANTI3 takes the first found (D1). |
| intron retention under ISM or NIC, a boundary to state | ISM `intron_retention` when a query block overlaps two blocks of the matched transcript. NIC/NNC/fusion take it when a block contains a known junction of the strand. Which applies depends on the genomic side of the retention (open choice A). |

**Departures** (each with SQANTI3's answer, in the table):
- **Iteration order:** D1 (ties), D2 (a mono-exon FSM's gene), D3 (antisense within one gene id), D5 (mono-exon antisense against sense), D6 (mono-exon ISM and NIC choice).
- **Stated intent:** D4. Intron retention for novel queries checks every junction; SQANTI3 checks one per block.
- **Input:**
  - D7: a clipped priming window gives no flag.
  - D8: references from the GFF3-derived annotation table, not a GTF.

**Two things in SQANTI3's own sources disagree, and the table follows the code in both:**
- **Internal priming.** The filter's documentation says both "12 or more adenines" and "more than 60 %"; its code flags `> 60`, so 13 of 20 (cases P01, P02).
- **ISM fragment names.** `categorize_incomplete_matches`' docstring calls a query "with less 5' exons" a 5′ fragment; its code names a fragment by the end of the reference it keeps (C08, C09, C33).

**Open choices, decided at G1 (§9): both as SQANTI3 has them.**
- **A. Terminal intron retention depends on genomic side.** The junction comparison anchors at the leftmost block on both strands.
  - A query whose rightmost block runs across a reference intron is ISM `intron_retention`; one whose leftmost block does is NIC `intron_retention` (C11, C12). So on a + gene a 3′-terminal retention is ISM and a 5′-terminal one NIC, and on a − gene the reverse.
  - *Proposed:* keep SQANTI3's behaviour, so the categories are SQANTI3's. The two cases pin it, and the strand-symmetry test excludes it.
- **B. Chimeric alignments.** The atlas plan's §8 made primary plus supplementary segments a fusion; SQANTI3's classification has no such rule. It handles chimeric fusions in a separate mode, on fusion components called beforehand.
  - *Proposed:* `fusion` only as SQANTI3 defines it. Supplementary segments go in their own columns (`n_supplementary`, `supplementary_genes`) and change no category, and §8's rule is withdrawn.

**What the table does not decide:** the `refused` thresholds (ADM1), which wait for P0b, as approved.

### 10.2 The relations' recall

**The measurement.** `scripts/measure-relation-recall.py`, run on the graph's default `GraphParams`, one thread, seeds 20261217 and 7.
- **The panel:** 1,836 planted pairs over 3,672 independent sequences (500–3,500 nt; 20 % carrying a tandem repeat; half with one substitution).
- **Every relation written**, by setting the module's `PRODUCED_RELATIONS` to every relation for the run; P4 makes this a parameter.
- **Each planted pair also related directly by `relate_pair`** on its true diagonal (the "oracle").
- **Cost:** 48 s and 1.45 GB peak.

**The candidate join proposed every planted pair: recall 1.000 for every relation, in every bin and both seeds.** §2.7's gate, the join's recall ≥ 0.9, is met for all four candidate relations.

**What the join's recall does not show** is how many pairs of each relation end up as that relation. Every edge the join produced carried the oracle's relation, so all the loss is in the classifier's definitions:

| Planted | n | Edge = planted relation | Misses go to | Within reach |
|---|---|---|---|---|
| equivalent, contained (controls) | 548 | 1.000 | — | everywhere |
| staggered | 432 | 0.690 (seed 7: 0.681) | `no_placement` | the shorter sequence's overhang ≤ about budget + 60 nt: 35–50 nt always, 70 nt from 2 kb, 100 nt or more never |
| divergent 5′ / 3′ | 200 each | 0.465 / 0.475 | `below_floor` | different ends costing no more edits than the budget (1 % of length, at least 3): unrelated ends of 35–60 nt only at ≥ 2–3.5 kb, ends differing every 10 nt up to 80–120 nt |
| internal variant | 336 | 0.318 (0.336) | `below_floor` | a length change from 9 nt (`internal_indel_min`) up to the budget: 9 nt from 1 kb, 9–15 nt at 2 kb, 9–30 nt at 3.5 kb |

- **No false edge of any of the four relations** was made between unrelated pairs.
- The 1,875 false edges were all `no_placement`, between repeat-carrying sequences; that relation is not produced.

**What follows:**
- All four relations pass the join gate and are produced.
- **The reach goes into each relation's descriptor:**
  - the table above;
  - the parameters;
  - a statement that a pair beyond the budget is not that relation in the layer but `no_placement` / `below_floor`, which are not produced.

  A reader can then not take the layer for a census of staggered or divergent pairs. The layer's relations are the graph's, within its edit budget.
- Widening the reach, a budget for these relations apart from `equivalent`'s, would change the graph's definitions. It is not proposed in PR3b.

**Limits of the measurement:**
- Independent pairs only, so the join's caps (bucket and candidate limits) were never exercised. Families are measured on em_261116 in P0b.
- No sequence under 450 nt.
- No related-but-not-substituted divergent ends (paralogous exons).

### 10.3 The multi-part index, pinned

`tests/test_minimap2_index_parts.py` builds §1's case: two contigs holding the same 20 kb, and a query from inside it. On minimap2 2.31 it checks three things:
- a one-part index gives one primary and one secondary at MAPQ 0;
- an index built with `-I 10k` gives two primaries at MAPQ 60;
- `--split-prefix` refuses `--cs`.

A minimap2 release that changes any of these fails the test.

### 10.4 The page compatibility experiment (run in P7)

**What `49b4e7d` does with a saved page:**
- **Saving** (`views.prepare_view`) takes the frame as an integer among the members, and refuses the whole view otherwise.
- **Restoring** (`view.ts`) passes `frame` to the page route and reports "its page is not opened" when the page cannot be opened.

**The experiment:**
1. Write two views on a fixture atlas, each holding the same selections, groupings and columns, plus a genome page:
   - **(a)** in `page` with `frame_kind: "genome"`, no `frame`, and the genome subdocument;
   - **(b)** in a sibling key `genome_page`, with `page` null.
2. Restore each through `49b4e7d`'s server (`views.present_view` over the saved-session route) and its client (`view.ts`, under vitest, against a fake server answering as `49b4e7d`'s page route does).
3. **Record for each:**
   - whether the rest of the view is restored;
   - whether the report says a page was not opened;
   - whether a re-save by `49b4e7d`'s server keeps the subdocument, or refuses the view.
4. **Choose** a form under which the rest is restored and the report names the page. If neither does, bump the view's version.
5. **Pin** the outcome in a test that checks out `49b4e7d`'s files into a scratch tree, as the review fixes' "fails before" checks did.

### 10.5 P1: references (2026-12-19)

**What is in:**
- **`sequencing/reference/derived.py`:**
  - the content digest (`genome_content_digest`);
  - the three entries, `genome_fasta`, `minimap2_index` and `intron_chains`, each built by `stamped_build` under its key;
  - `list_derived` / `validate_derived`.
- **In `handle.py`:**
  - `release_lock`, at `<organism>/.<release>.release.lock` (moved to `<root>/.locks/` by §10.6);
  - `remove_release` takes the fetch lock, then the release lock exclusive. With `wait=False` it raises `LockHeld`, and the CLI then says the release is in use and waits.
- **`fetch.install_release_copy`** (`reference import --install DIR`). Every install of a genome records `[sha256] genome_content`.
- **`map_to_genome(reference=...)`:** reuses the installed index under the release lock, held shared for the whole mapping. `transcriptome align --reference HANDLE` passes it.
- **`thirdparty.minimap2`:** a minimum version (2.28; 2.31 tested) and `minimap2_identity()` (version and SHA-256 of the binary).
- **`reference list / summary / validate`** report `derived/` apart from the install's own files.
- **Tests:** `tests/test_reference_derived.py` (19); `tests/test_reference_lifetime.py` from the review (§10.6).

**Where it differs from §2.1:**
- **The fast identity is kept in `derived/identities.json`, not in the FASTA entry's `record.json`.**
  - The entry's name is derived from the digest, so the digest has to be known before the entry can be found.
  - The identity is each file's path relative to the release, its size and its mtime, so it survives the rename of a staged install into place.
  - An install seeds it, so nothing is hashed on first use.
  - An install from before the digest gets one computed once and kept there; its `meta.toml` is never rewritten.
- **`import --install` has no `--replace`.** §2.1 made replacing a covered action, and nothing in PR3b needs it. Removing and then importing does the same, each step under the data-safety procedure.
- **The intron chains' gene-like types include D gene segments.** The mouse annotation has 24 of them as exon parents. REF1 now reads "V/D/J/C" and states that a transcript's own gene-likeness comes first.

**On the mouse install, read in place and nothing written:**

| | |
|---|---|
| The content digest of GRCm39 (2.7 Gb) | `3f7275017e0b…`, 18 s |
| Transcripts | 141,898, built in 3.8 s at 1.7 GB peak RSS (attributes read only for features that are not exons or CDSs) |
| Multi-exon transcripts | 130,569 |
| Genes resolved by GeneID | every transcript |
| Orphan exons, mixed contigs or strands, overlapping exons | none |

### 10.6 The review of P1 (Codex, 2026-12-19, PR #129)

Codex's adversarial review of the PR found five P1 and six P2 defects in what P1 built. Each is fixed here, and each has a test in `tests/test_reference_lifetime.py` (or the table's tests) that fails on the reviewed head (`27737dd`) and passes on the fix. The check was run on a worktree of that commit.

| Finding | Fix |
|---|---|
| **P1** A forced refresh removed the release under the fetch lock alone, before its replacement was staged | Stage, then check the stage whole (shallow), then swap under the release lock exclusive: the old install renamed aside, the new one in, the old one back on failure, the retired one removed after publication (`fetch.publish_release`). A failure while staging removes only the stage. |
| **P1** Nested shared release locks deadlocked on the lock without `fcntl` | The lock is taken once, at each operation's boundary; `derived`'s `*_locked` forms take nothing. The fallback is a readers–writer lock with `flock`'s rules, so a nested shared take is safe on both. The guarantee across processes is stated: `fcntl`'s, or none (`core.locks.CROSS_PROCESS`). The fetch lock's fallback, a sentinel file, is gone; it uses the same lock. |
| **P1** A damaged derived file was reused, and seeded an index under the genome's identity | `record.json` lists every file with SHA-256, size and mtime. Reuse checks size and mtime and hashes a changed file in full. A confirmed new identity is remembered in `identities.json`. A damaged entry is refused (`DerivedEntryDamaged`). `validate` hashes every file. The FASTA's digest is computed from the written file through its `.fai`. |
| **P1** An import could publish an incomplete install | `reference.validate.validate_release`, one library check for `reference validate`, an import (deep) and a fetch's stage (shallow). A failed import publishes nothing and moves no pointer. |
| **P1** A mapping could pair an in-memory genome with another install's index | `map_to_genome` checks the genome's digest (`derived.genome_reference_digest`, the same encoding) against the install's under the lock. `transcriptome align` takes the lock before loading genome and annotation and holds it to the end, and maps against the directory it loaded from. |
| **P2** Removal deleted lock files a waiter might hold, and whole-organism removal listed releases before locking | Locks live in `<root>/.locks/` and are never removed. An organism lock is held shared by installers and exclusive by whole-organism removal, which lists the releases only once it holds it. A shared reader that waited out a removal gets `ReferenceNotInstalledError`. |
| **P2** Intron chains took exon coordinates against their parent's contig and strand, and accepted touching exons | `chain_status` gains `parent_mismatch`, `empty_exon` and `touching_exons`, decided in a stated order. Only `ok` chains are classified against. |
| **P2** Attributes were read by regex over JSON, and a transcript without `transcript_id` took its display name | Attributes are decoded as JSON. `transcript_id` comes from the attribute, else an `ID` a reader kept, else `feature:<id>`. `transcript_id_source` and `transcript_name` are kept apart. `gene_id` is a source id only (GeneID, or `gene_id`), never a feature id as text. `gene_key` (int64, never null) is the gene's feature id, or an unresolved transcript's own. `INTRON_CHAINS_VERSION` is 2. |
| **P2** The one-part index was not recorded or enforced on reuse | minimap2's log is read for its parts at build (`minimap2_index_parts`). One is required and recorded, and the record is checked on reuse. A substituted two-part index is refused by its hash. |
| **P2** The table's boundaries | IP1 / D7: a window of length 0 has no fraction (case P05). ADM1: a value equal to its threshold is admitted, and a refusal names every threshold that fails. A test now requires the boundary cases once P0b sets a threshold, the gate before P3. D1 ends on the transcript feature id and the gene key. The table is version 2. The SHA-256-length test is gone. |
| **P2** The known-answer experiment assumed its answers | §2.4. The answers come from the table's rules applied to the edited chain against the whole annotation. Mapper failures, annotation ambiguity and classifier disagreement are reported apart. Strand symmetry excludes decision A's cases. |

On the mouse install, read in place and nothing written, the chain builder after the fix:
- 141,898 transcripts, every chain `ok`, in 7.4 s at 2.0 GB peak RSS (from 1.7 GB: JSON is decoded per transcript and gene);
- 136,225 ids from `transcript_id` and 5,673 from the feature (pseudogenes, gene segments and others without one);
- 2 `transcript_id`s that occur twice, which D1's feature-id tie-break now settles.

Deliberately not done:
- **The GFF reader still drops `ID` from `attributes_json`.** Keeping it would change every new install's feature table, and `write_gff3` writes the attributes back out. Without it, a transcript with no `transcript_id` is `feature:<id>`, which is unique within an install and says where it came from.
- **A damaged entry is refused, not rebuilt.** Rebuilding would mean removing a directory that a reader under the same shared lock might hold open. The message names the directory to remove.

## 11. Risks

- **Memory.** The one-part splice index of a 2.7 Gb genome may not fit on 19 GB. PR3b then stops for the PI rather than split (§2.3).
- **Native categories can drift from SQANTI3's definitions.**
  - The safeguards are G1, the table's citations, a case per boundary, the known-answer set from the reference, and hand review.
  - None of them is a SQANTI3 run.
- **Fusions and multi-mappers** depend on `-N 5` and the supplementary alignments minimap2 reports.
  - A family with more than five near-equal copies is still `ambiguous`, since one near-equal secondary is enough, but its secondaries are incomplete.
  - The descriptor says so.
- **Bridged loci.** Components can chain genes into wide loci. They are reported, bridged pairs are counted where bounded, and pages refuse what exceeds the width limit.
- **Skip versus deletion** in a page follows minimap2's `N` against `D`. A short intron written as a deletion would draw as one. P0b counts such cases on the sample.
- **Old clients and saved genome pages.** An old client that saves a view drops a genome page (§4). This is said, not hidden.

## 12. Revision 1's review (Codex, 2026-12-17)

Codex recommended revising before approval. It reviewed revision 1 against `49b4e7d` and reproduced the split-index behaviour with minimap2 2.31; this revision reproduced it too (§1).

| Finding | Answer |
|---|---|
| **P1.1** A split index changes primaries; `--split-prefix` refuses `--cs`; the gate lacks global competition | No split index in PR3b; one-part index enforced at build and by the parser's one-primary invariant; a stop for the PI if it does not fit (§2.3) |
| **P1.2** Reference identity too weak for short `cs` | A content digest; a table of what each operation needs; refusals by digest; a replaced-handle test (§2.1, §2.2, §6) |
| **P1.3** Navigation loses the revision and the session | The atlas source is pinned to a revision; links carry session, revision, population, cluster and digest; the transcriptome SPA honours them and never falls back silently (§3.1, §3.3) |
| **P1.4** `same_locus` cannot tell singletons from excluded clusters | `locus_status`, `locus_id`, `locus_size` per cluster, beside the star layer; scoring and pages read them (§2.6, §2.8, §4) |
| **P1.5** The rules are not a complete function | A fixed procedure (precedence before the tie-break); a versioned table with every listed case; no default branch; gate G1 (§2.4) |
| **P2.1** `_twin_edges` is a third path; ownership of `equivalent` / `contained` | All three paths obey the set; the layer holds only new relations; the annotation layers stay authoritative; a twin test (§2.7) |
| **P2.2** The page id omits `with_reference` | Four identities kept apart; a toggle test (§4) |
| **P2.3** Old readers take the frame as an integer | A typed subdocument whose place is decided by an experiment on `49b4e7d`'s code; old clients' saves stated (§4) |
| **P2.4** A saved frame is not reproducible across a remap | Stage keys and digests saved; restore exact, as a new frame said, or refused (§4) |
| **P2.5** Start-only window filters miss overlaps | Half-open overlap on both ends; pruning by min start and max end; alignments whole; fixtures (§3.1) |
| **P2.6** Exact bridged pairs are not union-find | Deduplicated pairs, exact for loci of ≤ 2,000; null and listed above; a brute-force oracle (§2.6) |
| **P2.7** A shared intron without exon overlap cannot occur | Agreed; the rule adds no edge and is dropped; a realizable boundary fixture (§2.6) |
| **P2.8** No release lifetime contract | A release lock, shared and exclusive; `derived/` only for installed references; output-local fallback kept; import does not copy `derived/` (§2.1) |
| **P2.9** Frame selection order unspecified | A numbered algorithm, counts at each step (§4) |
| **Gap 3.1** P0 needs P1's import | P0a (synthetic), P1, P0b (real) (§5) |
| **Gap 3.2** P5–P7 depend on P3 | Unit work after P2; integration after P3 (§5) |
| **Gap 3.3** Restart lacks a work identity | A work key fixed before work; parts with ranges, hashes and completion; five failure tests (§2.2, §6) |
| **Gap 3.4** Budgets lack memory and concurrency | Memory, disk, page-at-the-limit and concurrency budgets; sparse storage required (§4, §8) |
| **Gap 3.5** Gene agreement does not validate categories | Mapping, gene and category validated apart; a known-answer set from the reference; symmetry, invariance and paired cases; hand review (§2.4, §7) |
