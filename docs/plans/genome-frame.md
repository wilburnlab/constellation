# PR3b: the genome frame

**Status:** detailed plan, revision 1 (2026-12-17), for a Codex review and the PI's approval. Nothing is built yet. Branch `feat/genome-frame` from `main` at `49b4e7d` (PR4 merged). This is PR3b of [transcriptome-atlas.md](transcriptome-atlas.md) §8, which keeps the summary, the decisions and the status. It also covers the genome-frame constellation pages that [explore-v2.md](explore-v2.md) §2 and §3.7 deferred to after PR3b, and the link from a cluster to its locus.

**What it adds:**
- a `derived/` directory in each reference install, for indexes built from it, and `reference import --install DIR` to copy an install into the cache;
- the atlas's `genome` stage: every consensus mapped to the genome, with its blocks and introns;
- the `genome_features` stage: SQANTI-style categories implemented natively, internal priming, and the `same_locus` layer;
- the `relations` layer: the template graph's other relations, re-measured over the atlas's consensus sequences;
- the genome browser's `atlas` source kind, a track of consensus alignments coloured by category, and a URL locus;
- genome-frame constellation pages: a locus's clusters drawn against the genome's exons, introns as breaks;
- from Explore, a link from a cluster to its locus in the genome browser.

**What it changes from §8 of the atlas plan** (each a question for the PI in §9):
- `relations` gets a stage of its own, since it reads no genome (§2.6).
- Groupings are not written as stages. Explore v2 already computes them on request, so the grouping scores move into P6's report (§2.7).
- The `genome` stage keeps the short `cs` tag, not the long one. The long form is derivable from the consensus and the genome (§2.2).

## 1. What the code and this machine hold (2026-12-17, `main` at `49b4e7d`)

**Reference installs** (`sequencing/reference/`):
- The layout is `<root>/<organism>/<source>-<release>/{genome/, annotation/, protein.faa, cdna.fna, meta.toml}`.
  - `<root>` is `$CONSTELLATION_REFERENCES_HOME`, then `$XDG_DATA_HOME/constellation/references`, then `~/.constellation/references`.
  - The genome is stored as parquet (`genome/{contigs,sequences}.parquet`, `manifest.json`), never as FASTA.
- `meta.toml`'s `[sha256]` holds digests of the downloads, and of the stored `protein.faa` and `cdna.fna`. **No digest of the genome's content exists.** The mouse install's `fasta` digest is the downloaded `.gz`'s.
- **`reference import` takes files only** (`--fasta`, `--gff3`, `--protein`, `--cdna`). It parses them and calls `install_local_release`, which stages into `.partial/`, renames into place, and moves `current` and the default. It writes `assembly_accession` as null. It cannot take an existing install.
- **The mouse install** is `~/data/Nov2026/reference/mus_musculus/refseq-GCF_000001635.27/`. It has `handle = "mus_musculus@refseq-GCF_000001635.27"` and GRCm39. Sizes: `genome/` 1.3 GB, `annotation/features.parquet` 97 MB, `cdna.fna` 563 MB, `protein.faa` 72 MB. It holds no FASTA or GFF3, so `reference import` cannot take it as it stands.
- `~/.constellation/references/` does not exist.
- **Nothing knows a `derived/` directory.**
  - `remove_release` deletes the whole release directory, so it would already take `derived/` with it.
  - `validate` and `summary` know only the four components: genome, annotation, proteome, cdna.
  - `list_installed` sizes every file under a release.
- **Existing near-equivalents:**
  - `materialise_genome_fasta` writes a FASTA keyed by a BLAKE2b of names, lengths and sequences.
  - `minimap2_build_index` skips a rebuild when the `.mmi` is newer than the FASTA (by mtime, no key) and builds without `-I`.

**The annotation** (`features.parquet`, `FEATURE_TABLE`; 0-based half-open):
- 3,110,422 rows.
- Rows by type: exon 1,584,265; CDS 1,204,385; mRNA 97,339; gene 40,402; lnc_RNA 23,635; transcript 11,595; pseudogene 10,364.
- Every exon has a parent:
  - mRNA 1,322,910; transcript 163,740; lnc_RNA 86,216; pseudogene 4,069;
  - small RNAs, and V, J and C gene segments.
- Gene ids are in `attributes_json` (`Dbxref` `GeneID:…`, `gene`, `transcript_id`). A transcript's gene is its `parent_id`.
- **No intron-chain representation exists.** `TranscriptReference.from_annotation` walks transcripts to exons; `quant/junctions.py` builds per-contig donor and acceptor sets, not per-transcript chains.

**Alignment** (`sequencing/align/`):
- **`map_to_genome` takes a demux directory only**, streaming FASTQ into minimap2. Its defaults are `-ax splice -uf --cs=long --secondary=no -y`. It writes `genome.fa` and `genome.mmi` into each output directory.
- **Reusable as they are:**
  - `minimap2_run` / `minimap2_stream`;
  - the schemas `ALIGNMENT_TABLE`, `ALIGNMENT_BLOCK_TABLE` and `INTRON_TABLE`;
  - `parse_cigar_blocks`, `parse_cs_long_blocks`, `blocks_to_junctions`;
  - `read_bam_alignments`.
- **`_motif_at` is strand-naive:** an intron on − reads `CT-AC`. It also decodes a whole chromosome per call.
- The atlas's `fasta/cluster.fa.gz` (bgzip, `.fai`, records `cluster_<id>`) can be given to minimap2 as it is.
- `thirdparty/minimap2.py` is a stub pinned at 2.28 with a version probe. The env holds 2.31 (`2.31-r1302`), and CI installs minimap2 and samtools.

**The atlas and its stages** (`transcriptome/annotate/export.py`):
- `OWNERS` already names `genome` (depends on `tables`) and `genome_features` (depends on `genome` and `tables`).
- `publish_stages` keys a stage by its version, its dependencies' keys, its files' SHA-256s and its declared inputs.
- `tests/_annotation_stage_fixtures.py` makes stand-in `genome` and `genome_features` stages for PR3.0's four ownership tests.
- `transcriptome annotate` is one flat parser. **`--grouping` and `map-atlas` do not exist.**
- **A layer's family is read from its descriptor first** (`viz/explore/grouping.py::family_of`); a name list is the fallback for descriptors from before families. A `same_locus` layer written with `family="equivalence"` is grouped as a class, with nothing in Explore changed.
- `AtlasManifest` records no reference.

**The template graph** (`em/graph.py`):
- `PRODUCED_RELATIONS = (EQUIVALENT, CONTAINED)` is read at **two** code sites, not the three §8 counted:
  - `_relate_task` (`:1572`), which runs below a fork and reads the module global `_KERNEL_STATE`;
  - `build_graph`'s `dropped` statistics (`:2141`).
- Its value is pinned by `tests/test_em_graph.py:207` and `test_em_graph_build.py`. The EM's outputs are pinned by golden digests in `tests/test_em_evidence.py`.
- **No SQANTI-like code exists:** no FSM, ISM, NIC, NNC, internal priming or intron chain anywhere.

**The browser:**
- The genome modality's source kinds are `Literal["align","cluster"]`. An `atlas` kind touches `_load_source`, `inspect_source`, `viz/cli.py`, each kernel's `discover`, `DOMAIN_IMPORTS`, and the frontend's hard-coded kind lists:
  - `types.ts:12`;
  - `DatasetManagerPopover.ts:16`;
  - `GenomeBrowser.ts:96`;
  - `GenomeBrowserForm.ts:33` and `:384`;
  - `fake_server.ts`;
  - `descriptors.test.ts`, which counts six kinds.
- **The genome browser keeps no locus in its URL.** It always opens at the first contig, and `parseLocus` is private.
- **A page instance** (`pages.py::Instance`) has no frame kind. `page_id` hashes the literal `de_novo`, and `page_meta` writes `frame_kind: "de_novo"`.
- `engine/matrix`'s model is one span per row, with sparse departures and end marks.
- Explore's cluster detail has "Page of its gene" (`TranscriptomeBrowser.ts` `renderDetail`) and no locus data.

**The data:** em_261116, revision `20261213T041850Z-d92d43ea`:
- 1,672,894 clusters, 282,535 of them with ≥ 2 reads;
- the layers of [explore-v2.md](explore-v2.md) §1;
- the `same_gene` layer covers 19,766 genes.

**This machine:**
- 10 cores and 19 GB RAM; 816 GB free on `/`.
- At the time of writing, a 14 GB-heap EncyclopeDIA job that is not this work's holds about 10 GB, leaving about 1 GB available.
- **P0's memory measurement waits until that job is done.** This work never stops it.

## 2. The atlas side

### 2.1 Reference installs: `derived/` and an import of an install

**`derived/`.**
- An install gains `<release>/derived/<name>-<key16>/`, each entry built by `core.stages.stamped_build`.
- The key is in the directory name because `stamped_build` refuses a different key at the same path (`StageConflict`). A changed parameter therefore makes a new entry beside the old one and removes nothing.
- **Entries in PR3b:**

  | Entry | Holds | Key |
  |---|---|---|
  | `genome_fasta-<key>` | `genome.fa` (+ `.fai`), written from `genome/` | the genome's content digest (below) and the writer's version |
  | `minimap2-<key>` | `genome.mmi` | the FASTA entry's key, minimap2's version and SHA-256, the preset and every indexing flag, the part count |

- **The genome's content digest.** SHA-256 over each contig's name, length and sequence in stored order, computed once.
  - It is recorded in the FASTA entry's `record.json` with the `input_identity` (path, size, mtime) of `genome/sequences.parquet` and `contigs.parquet`.
  - It is recomputed only when those change.
  - This is the "genome FASTA's stored SHA-256" of §8's stage table: it identifies the sequence, not a file's formatting.
- **What changes:**
  - `validate` checks each entry's `_SUCCESS` against its `record.json`, and lists an unfinished build (`.building-*`) without removing it.
  - `summary` and `list_installed` report `derived/` separately from the four components.
  - `remove` is unchanged: the release directory goes whole, as now. A test checks that it removes `derived/` and nothing outside the release.
- **`map_to_genome` reuses the reference's index** when its flags match an entry's, instead of writing `genome.fa` and `genome.mmi` into each align output. Its default flags are unchanged. A changed flag builds a new entry.

**`reference import --install DIR`.**
- It copies an existing install into the cache, keeping its handle, `assembly_accession` and `annotation_release` from `meta.toml`.
  - The copy goes through the same lock, `.partial/` stage and rename as `install_local_release`.
  - Each copied file's SHA-256 is checked against the source's before the rename, and against `meta.toml`'s stored digests where it has them (protein, cDNA).
  - `meta.toml` gains `imported_from` (the source path) and the genome's content digest.
- **The source is only read.** If the release already exists, the import refuses unless `--replace` is given. A replace is a covered action under the data-safety procedure, and P0 does not use it.
- P0 imports the mouse install this way: about 2 GB written into a new directory under `~/.constellation/references/`, with nothing modified in `~/data`.

### 2.2 The `genome` stage

**Mapping.**
- `minimap2 -ax splice -uf --secondary=yes -N 5 --cs -t N genome.mmi cluster.fa.gz`, the consensus being in transcript sense (§8).
- **The output is SAM**, because PAF cannot tell a supplementary alignment from a primary one.
  - It is parsed as it streams, in batches, into Arrow. No BAM is written.
  - Supplementary alignments are kept, for fusion calls.
- **The short `cs` tag.** `--cs=long` repeats every matched base. The short form with the consensus and the genome rebuilds the long form exactly, and both are in the atlas or the reference. A test rebuilds the long form from the short one on the fixtures.
- **Scope.** Every cluster with a consensus.
- **Restartable by part.** Clusters are mapped in parts of the index's row order, each part written to a stage-private directory under the work area. A rerun skips parts already written under the same key.

**`alignments.parquet`**, one row per alignment, sorted by `(cluster_id, rank)`:

| Column | Type | Meaning |
|---|---|---|
| `cluster_id` | int64 | |
| `rank` | int16 | 0 the primary; then supplementary, then secondary, each in minimap2's order |
| `kind` | dictionary string | `primary`, `secondary`, `supplementary` |
| `contig` | dictionary string | the reference's contig name |
| `strand` | string | `+` / `-`: the consensus's sense on the genome |
| `ref_start`, `ref_end` | int64 | 0-based half-open |
| `query_start`, `query_end` | int32 | on the consensus, in its own sense |
| `query_length` | int32 | |
| `cigar` | string | |
| `cs` | string | short form |
| `mapq` | int16, nullable | null under a split index |
| `n_match`, `n_mismatch`, `n_insert`, `n_delete` | int32 | from `cs`; introns are not deletions |
| `identity` | float32 | `n_match / (n_match + n_mismatch + n_insert + n_delete)` |
| `aligned_fraction` | float32 | `(query_end − query_start) / query_length` |
| `alignment_score` | int32 | `AS` |
| `n_blocks` | int16 | |

A cluster with no alignment has no row. Its absence is the `no_hit` of the categories (§2.4).

**`blocks.parquet`**, one row per block or intron of each alignment, sorted by `(cluster_id, rank, index)`:
- `kind` is `exon` or `intron`.
- **Coordinates:** `ref_start`, `ref_end` on the genome; `query_start`, `query_end` on the consensus (equal for an intron).
- **Motif.** An intron's donor and acceptor dinucleotides are read **in the consensus's sense**: on −, the reverse complement, so a canonical intron is `GT-AG` on either strand. The motif is null when the intron is within 2 nt of a contig's end.
- **What counts as an intron:** an `N` operation. A deletion of 25 nt or more not written as `N` stays a deletion, since minimap2's `-uf` splice mode writes introns as `N`. A test pins this.
- `_motif_at`'s strand-naive reading is left as it is for the align path, with a note. Its callers' outputs are not this stage's.

**The stage's record** names:
- the reference handle, `assembly_accession` and the genome's content digest;
- minimap2's version and SHA-256, the flags, and the index's part count;
- the clusters mapped, with and without a primary.

The genome browser reads the reference from this record (§3.1).

**The stage key** adds the genome's content digest, minimap2's version and SHA-256, the flags and the part count, as §8 tabled it.

### 2.3 The split-index gate

- The single index is the default.
- minimap2's `-I` default (8 Gb of target per part) is larger than the mouse genome (2.7 Gb), so the default build is one part. **What is not known is its peak RSS while mapping with the splice preset (`-k15 -w5`) on this 19 GB machine.** P0 measures it with nothing else running.
- **If it does not fit,** a multi-part index is allowed only after §8's gate:
  - a fixed, seeded sample of 20,000 clusters (the seed and the sample's ids recorded);
  - mapped with the multi-part index;
  - and compared with a single-index mapping made where it fits, one chromosome set at a time;
  - primary placements (contig, strand, and a reciprocal overlap ≥ 0.5) must agree for ≥ 99.5 %.
  - The gate's result is recorded in the stage's record.
- **Under a multi-part index:**
  - MAPQ is written null and the part count recorded;
  - nothing downstream reads MAPQ: the multi-mapper rule (§2.5) uses `n_match`;
  - a test asserts that no `genome_features` code reads the column.

### 2.4 Categories

**SQANTI's categories, implemented natively; SQANTI3 is not installed or run** (PI, 2026-12-09).
- **Each rule cites the SQANTI3 definition it implements.** The sources are:
  - the SQANTI3 paper (Pardo-Palacios et al., *Nature Methods*, 2024);
  - the original SQANTI paper (Tardaguila et al., *Genome Research*, 2018);
  - the SQANTI3 documentation's page on isoform classification (its wiki, at a recorded commit).
- **P0 writes the rules in full, before code**, each with its citation (paper section or documentation heading, quoted). A deliberate deviation is listed with its reason. Each category and each boundary between two categories gets a hand-built case whose expected answer is written by hand.
- The outline below is §8's. P0 may refine it only where the cited definition says otherwise, and says so.

**Inputs.**
- Each cluster's primary alignment.
- A primary with `identity` below 0.90 or `aligned_fraction` below 0.5 makes the cluster `refused`, with the reason. Both thresholds are in the descriptor.
- No alignment makes it `no_hit`.

**The reference transcripts** come from `features.parquet`.
- **Exons by parent**, for every parent type with exons:
  - mRNA, transcript, lnc_RNA, and the small-RNA types;
  - pseudogene transcripts and V/J/C segments, kept and marked by type.
- **Intron chains** are built once per annotation and cached as a `derived/` entry keyed by the annotation's SHA-256 and the builder's version: one row per transcript, with its exons and introns.
- A transcript's gene is its parent gene's `GeneID`. A transcript whose parent is not a gene (a V/J/C segment's chain) takes the nearest gene ancestor.

**The rules:**
- **Matching.**
  - A reference transcript matches when it is on the same strand and overlaps the alignment by at least one exonic base.
  - The cluster is `antisense` when it overlaps a reference exon only on the opposite strand.
- **Multi-exon clusters** (by intron chain):
  - **FSM:** an equal intron chain.
  - **ISM:** a consecutive sub-chain. It is typed `5prime` / `3prime` / `internal` by which reference junctions are missing, and `intron_retention` where an exon spans a reference intron.
  - **NIC:** only known donors and acceptors, in a new combination, or retaining an intron.
  - **NNC:** at least one novel donor or acceptor.
- **Mono-exon clusters** (by exon overlap):
  - **mono-exon FSM:** overlaps a mono-exon reference transcript;
  - **mono-exon ISM:** lies within one exon of a multi-exon reference transcript;
  - **genic intron:** lies wholly within a reference intron;
  - **genic genomic:** overlaps both exon and intron;
  - **intergenic:** overlaps no gene on either strand.
- **Fusion.** The primary and supplementary segments of one cluster whose junctions match two or more genes that do not overlap each other.
- **Precedence.** SQANTI3's documented order, with fusion first.
- **Ties among matching transcripts:** most matched junctions, then the smallest sum of end distances, then transcript id.
- **Subcategories.** FSM's `reference_match` / `alternative_3end` / `alternative_5end` / `alternative_3end5end` use SQANTI3's end tolerance, which P0 cites (50 nt in the paper, to be confirmed there).

**Columns** (feature set `genome`, its columns named as the feature table names them):

| Column | Meaning |
|---|---|
| `category`, `subcategory` | dictionary strings |
| `gene_id`, `gene`, `transcript_id` | the best match's |
| `n_junctions`, `n_known_junctions`, `n_novel_donors`, `n_novel_acceptors` | |
| `diff_to_tss`, `diff_to_tts` | signed, in transcript sense, against the matched transcript |
| `n_canonical`, `n_noncanonical` | introns by motif (`GT-AG`, `GC-AG`, `AT-AC` canonical, as SQANTI3 counts them) |
| `contig`, `strand`, `start`, `end` | the primary's, for the locus link |
| `fusion_genes` | null unless `category = fusion` |
| `n_secondary_near` | secondaries with `n_match` ≥ 0.98 of the primary's |
| `__state`, `__reason` | as every feature set's |

**The check on real data is internal.** For each FSM or ISM call, the reference gene is compared against the read vote's gene, which is independent of the genome. P6 reports it.

### 2.5 Internal priming and `same_locus`

**Internal priming** (§8, unchanged):
- **The window** is the 20 nt of genome immediately past the alignment's 3′ end in transcript sense: `[end, end+20)` on +, and the reverse complement of `[start−20, start)` on −.
- **Columns:**
  - `a_fraction_downstream`;
  - `downstream_window`, under 20 where the contig ends;
  - `internal_priming`, a flag whose threshold is in the descriptor (0.6, SQANTI3's documented default, to be cited in P0).
- A cluster whose consensus ends in a poly-A tail is not exempt. The column says what the genome holds, not what the read did.

**`same_locus`** (§8, unchanged):
- **Edges.** Two clusters' primary alignments on one contig and strand that share an intron (the same donor and acceptor) or overlap in exon by at least 1 nt.
- **Multi-mappers.** A cluster with a secondary alignment whose `n_match` is at least 0.98 of its primary's enters no locus.
  - The excluded clusters are counted in the descriptor.
  - MAPQ is not read, so the rule is the same under a split index.
- **A locus is a connected component** of those edges.
  - Bridges are reported: the descriptor counts pairs in one locus with no edge between them, and gives the largest locus's span and member count.
  - Built by a sweep over each (contig, strand)'s exon blocks sorted by start, with a union-find. A shared intron is a hash join on (contig, strand, donor, acceptor). Neither is all-against-all.
- **Stored as a star on each locus's deepest cluster** (ties to the lower id), with `family="equivalence"` and attributes `locus_id` (the representative's id), `contig`, `strand`, `start` and `end` (the locus's span).
- **Fixtures:**
  - A–B–C, where A and C are disjoint: one locus with one bridged pair;
  - a multi-mapper excluded;
  - opposite strands kept apart.

### 2.6 `relations`, in a stage of its own

**What it is.** The template graph re-measured over the atlas's consensus sequences, with `relations=` naming the set produced (§8).

**Proposed change: a `relations` stage depending on `tables` alone.**
- §8 put the layer in `genome_features`. That would make a genome remap or an annotation change drop a layer that reads neither.
- The change is one row of `OWNERS`, with a test that a remap keeps `relations`.

**`PRODUCED_RELATIONS` becomes a parameter.**
- `build_graph(..., relations=PRODUCED_RELATIONS)` carries the set into `_KERNEL_STATE` beside the params, so the forked workers read it from there and not from the module global.
- Both code sites read the parameter.
- The default is the current tuple. The EM never passes it, so its outputs and golden digests do not move, and a test runs the golden fixture through both paths.

**Measured first (P0).**
- The candidate join's recall per relation, on a synthetic panel of pairs at known stagger, divergent end and internal variant.
- A relation recalled below 0.9 is held back: not produced, and named in the descriptor with its recall.
- The descriptor records each produced relation's recall.

**Scope and cost.**
- Clusters with ≥ 2 reads by default (282,535 on em_261116), and every cluster on request.
- P0 measures the cost on a sample and projects it.
- **Imports.** The builder lives in `transcriptome/annotate/`, which may import `em`. Only the atlas reader may not.

### 2.7 Groupings

**Proposed: no `grouping-<name>` stage in PR3b.**
- §8 wrote one per `--grouping NAME=LAYER,…`. Explore v2 (PR4, merged since) computes a grouping on request from any layers with edge filters and scope modes, caches it under the memory budget, and never writes it ([explore-v2.md](explore-v2.md) §3.5).
- A written grouping would be a second implementation of the same definition, and its components could disagree with what the browser shows for the same layers.
- **What §8 wanted from groupings is their scores.** Those move into a script that P6 runs, `scripts/score-grouping.py`:
  - it takes a `GroupingDef` (Explore's own, so the components are computed by the same code);
  - it scores against the read vote's genes and the genome's loci with the 2026-11-29 review's measures (purity, contiguity, ARI);
  - a label source that built the grouping is reported as **agreement**, not validation;
  - every score gives its coverage.
- `export.grouping_stage()` stays, unused, for a grouping that must be published later.

## 3. The browser

### 3.1 An `atlas` source in the genome browser

**The source.**
- `GenomeSource.kind` gains `atlas`. The source is the atlas directory or its run; its handle follows `CURRENT`.
- **Loading** reads the `genome` stage's record for the reference handle and assembly.
  - An atlas with no `genome` stage is refused at open, with a message naming `transcriptome map-atlas`.
  - A mismatch with the session's reference is a warning, as for align and cluster sources.
- **`DOMAIN_IMPORTS`** gains the reader names used inside functions: `atlas.read.open_atlas`, `AtlasError`, and a new pure function `atlas.read.genome_alignments(atlas, contig, start, end, *, kinds) -> pa.Table`.
  - The function filters `alignments.parquet` and `blocks.parquet` by row-group statistics on `(contig, ref_start)`. The stage writes both sorted by `(contig, strand, ref_start)` in a second, locus-ordered copy, `by_locus/`, so a window reads a few row groups.
  - The `cluster_id`-ordered files stay for per-cluster lookups.
  - It joins the categories from `genome_features`.

**A kernel, `atlas_alignments`.**
- **Its query** is `GenomeQuery`, plus `kinds` (primary by default) and `min_reads`.
- **Its vector schema** follows the members view of `cluster_pileup` (`_alignment_view`): `alignment_id` (`cluster_id << 8 | rank`), blocks, mismatch positions from `cs`. It adds:
  - `cluster_id`, `n_reads`, `kind`;
  - `category`, `subcategory`, `gene`;
  - `identity`.
- **Hybrid** above its glyph limit, as the pile-ups are.

**Its renderer** colours by category by default: a palette over the categories, validated against the dark surface, with every category named in the legend.
- `_alignment_view.ts`'s colour key is numeric; it is widened to take a string column.
- A gear control picks the colouring: category, subcategory, depth or identity.
- A click on an alignment opens the cluster in the transcriptome browser (§3.3).

**Kind lists.** The six hard-coded lists of §1 gain the kind. `descriptors.test.ts` counts seven.

**Fixtures.** `tests/_viz_frontend_fixtures.py` adds an atlas source at index 2 and one `_VECTOR_CASES` tuple. Only the new Arrow file and `metadata.json` change. The three genome fixtures this branch carries modified, with identical contents, are left as they are.

### 3.2 A locus in the URL

- The genome SPA reads `#locus=CONTIG:START-END` (1-based inclusive, as typed in its Go-to box), with `#session=ID` naming an open session.
  - `parseLocus` moves to `modalities/genome/locus.ts`, exported and tested.
  - An unknown contig or a window off its end is clamped and reported in the status line, never an error page.
- **The `GenomeBrowser` widget takes `initialLocus`.** Its locus is written back to the hash as it moves, debounced, with `replaceState`, so a reload keeps the view.

### 3.3 From a cluster to its locus, and back

**Explore's cluster detail gains a Locus line.**
- It shows the primary's `contig:start-end (strand)`, the category, and its gene.
- Two actions:
  - **Genome browser.** Opens a genome session through the generic `POST /api/sessions/open` (`modality: "genome"`, the atlas's reference handle, the atlas as an `atlas` source). It then opens `/static/genome/…#session=ID&locus=…` in a new tab, the locus padded by 10 % on each side.
    - The transcriptome client builds a URL and calls a generic route. It imports no genome code, so `boundary.test.ts` holds.
    - One session per (reference, atlas revision) is reused while the server runs.
  - **Page of its locus** (§4).
- **The detail's server route** adds the `genome_features` columns when the atlas has them. Nothing is computed per request.

**Back.** The genome browser's atlas track opens `/static/transcriptome/…#run=KEY&cluster=ID&ws=explore`, the URL the transcriptome browser already reads, in a new tab.

**The dashboard.** Both directions open browser tabs, the same as standalone. Opening a sibling task panel inside the dock is deferred: it needs a `viz:open` event the dashboard does not have.

## 4. Genome-frame constellation pages

**A page whose frame is the genome.** A page of kind `genome` shows a set of clusters against one (contig, strand)'s genomic exons, with introns as breaks in the ruler. Each member is placed by its own genome alignment, so no member is aligned to another. That is what a de novo page cannot do for two isoforms that share no exon.

**The instance.** `Instance` gains `frame_kind` (`de_novo` or `genome`).
- **For `genome`:**
  - the frame is a **frame description**: the contig, the strand, and the frame's intervals (below);
  - the members, at most 1,000, the deepest first, as now;
  - the revision and population, as now.
- **`page_id`.** A de novo page's id is unchanged: its hash already begins with the literal `de_novo|`. A genome page's hashes `genome|`, the revision, the population, the contig, the strand, the frame's intervals and the members.
- **A saved view** keeps a page by its selection and its frame (`view.ts`: `frame: number | string`). A genome page saves its frame as the string `genome:<contig>:<strand>`, with `with_reference`, and its intervals are recomputed on restore, since they follow from the members.
  - Code from before PR3b reads that string as a frame cluster. Its server refuses the frame, and the view is restored without its page, which the restore report says.
  - The view's version is therefore not bumped, so an older reader keeps the rest of the view. Both directions are tested.
- **A source** is a selection, a `same_locus` component (from "Page of its locus"), or a gene's clusters through `same_gene`.
  - Members with no primary are listed unaligned with reason `no_hit`.
  - So are members on another contig or strand than the frame's, with reason `other_locus`.
  - The frame's (contig, strand) is the one holding most of the source's reads.

**The frame's columns.**
- The union of the members' primary exon blocks on the frame's (contig, strand), merged where they overlap or touch.
- Also, on request (`with_reference`, on by default), the exons of the reference transcripts the members' categories matched, so an exon no member has is still drawn.
- **Columns run in transcript sense:** on −, the intervals are reversed and the sequence reverse-complemented, so 5′ is on the left for either strand.
- **The frame's sequence** is the genome's bases over those intervals, read through the reference's `derived/` FASTA and its `.fai`.
- **A column map** gives each frame column its genomic position. The ruler shows genomic coordinates and a break mark between intervals, labelled with the omitted intron's length.
- **The limit:** at most 200,000 frame columns. A wider frame (a bridged locus of many genes) is refused, with its width and a suggestion to page a selection instead. P8 measures em_261116's loci against this.

**The wire.** It extends §3.7 of the Explore plan and stays lossless: a decoder given only the frame's sequence and the tables rebuilds each member's consensus exactly.
- **Rows:**
  - `span_lo` and `span_hi` stay;
  - a new `blocks` column (`list<struct<lo, hi>>`) gives the frame columns the member covers. A column between two of its blocks is **skipped** (an intron of the member's, or an exon it lacks), not deleted;
  - `end5` / `end3` keep their kinds. A soft clip is `clip` unless the block reaches that end of the frame.
- **Departures and insertions** are as for de novo, from the alignment's `cs`, mapped through the column map.
- **A de novo page** writes `blocks` as its one span, so one decoder serves both. The de novo fixture's decoding test is run again unchanged.

**`engine/matrix`** gains blocks within a row: a row is drawn as its blocks, joined by a thin line across skipped columns, as a genome browser draws a spliced read. This is a generic change, tested with no transcriptome input. A row of one block draws exactly as today, with the snapshot unchanged.

**Tracks above the members:**
- the ruler with breaks;
- the reference transcripts the members matched, drawn in frame columns;
- the instance's coverage;
- the members' catalogue columns, coloured and labelled as the list is (category by default).

**Order.** By category, then by the first frame column, then by depth. Any catalogue column is offered, as for de novo.

**Not here:** a multiple alignment of the members against each other. Two members' insertions at one frame column are not aligned to each other, and the page says so, as the de novo page does.

## 5. Phases

| Phase | What | Done when |
|---|---|---|
| P0 | **Measure and write down.** <ul><li>**Import:** the mouse install imported with `reference import --install` (§2.1), checked by hash.</li><li>**Index:** the single splice index built, its size, its peak RSS while building and while mapping a seeded 20,000-cluster sample, and its throughput, measured with nothing else running. The split-index gate is run if the index does not fit.</li><li>**Categories:** the rules written out against SQANTI3's documentation, each with its citation and quoted text, the deviations listed, and the hand-built cases with their expected answers, in this document's §10.</li><li>**Relations:** the candidate join's recall per relation, and their cost on a sample.</li><li>**Loci:** em_261116's locus widths from the sample, against §4's limit.</li></ul> | Every number in a P0 report in this document; the PI has seen the rules |
| P1 | **References:** `derived/` and its two entries, the genome's content digest, `import --install`, `validate` / `summary` / `list_installed`, `map_to_genome` reusing the index, the minimap2 `ToolSpec` made real (version and SHA-256) | Tests below pass; the mouse index is in `derived/` |
| P2 | **The `genome` stage** and `transcriptome map-atlas --atlas DIR [--reference HANDLE] [--threads N] [--parts-dir DIR]` (the reference defaults to the one the atlas's EM run was made against, when it names one); SAM parsed as it streams; restart by part; `by_locus/`; the record | A fixture atlas mapped to a synthetic genome; a kill and rerun gives identical files |
| P3 | **`genome_features`:** reference intron chains (a `derived/` entry), categories against every hand-built case, internal priming (both strands, a clipped window), `same_locus` (the bridge, a multi-mapper, opposite strands); built by `map-atlas` in the same revision | Every hand-built case passes; PR3.0's ownership tests pass on real stages, not stand-ins |
| P4 | **`relations`:** `PRODUCED_RELATIONS` a parameter, the `relations` stage, the held-back relations; `transcriptome annotate --relations` (or a `map-atlas`-like verb of its own, §9 question 4) | The EM's golden digests unchanged; recall recorded |
| P5 | **The genome browser:** the `atlas` source kind and `atlas_alignments` kernel, the renderer and fixtures, `#locus=` / `#session=`, `initialLocus` | Python and frontend tests; a headless screenshot of the track on the fixture |
| P6 | **The links:** Explore's Locus line, the genome session opened from it, and the track's click back | A black-box test of each direction against the fake servers |
| P7 | **Genome-frame pages:** `frame_kind`, the frame's columns and map, the wire's `blocks`, the matrix's blocks, the tracks, "Page of its locus" | The lossless decoder test on both kinds; the matrix snapshot of one-block rows unchanged |
| P8 | **em_261116, every cluster mapped,** plus docs (CLAUDE.md, `viz/CLAUDE.md`, the sequencing and atlas plans) and the report of §7 | The report in this document and in the atlas plan's §10 |

P5–P7 depend on P2's stage but not on P3's categories, beyond the colouring. They can start on the fixture once P2 is in.

## 6. Tests

**References (P1):**
- An entry built once and reused; a changed flag makes a second entry beside the first.
- A killed build leaves `.building-*`, which `validate` lists and a rerun ignores.
- `remove` takes `derived/` and nothing outside the release.
- `import --install`:
  - copies and checks every file;
  - refuses an existing release;
  - leaves the source's bytes and mtimes unchanged;
  - keeps the handle and accession.
- The content digest is unchanged by a re-write of the parquet with other row groups.

**The `genome` stage (P2):** on a synthetic genome of three contigs with genes on both strands, and an atlas whose consensus sequences are cut from it (`_explore_fixtures.explore_atlas(consensus=…)`). The fixture includes:
- a spliced cluster on each strand;
- a mono-exon cluster;
- a fusion (two segments on two contigs);
- a multi-mapper (a duplicated gene);
- a cluster with no hit;
- a cluster near a contig's end.

What is checked:
- **Alignments:** rows and ranks as minimap2 writes them; the long `cs` rebuilt from the short one; `n_match` / `identity` from `cs`.
- **Blocks:** exon blocks; introns from `N` only; motifs in transcript sense (`GT-AG` on −); a null motif at a contig's end.
- **Restart:** a kill after one part, then a rerun, gives identical files.
- **Split index:** forced on the fixture writes null MAPQ and the part count, and nothing in `genome_features` reads MAPQ (an AST check).
- **Ownership:** a remap drops `genome_features` and keeps `annotation` and `relations`.

**Categories (P3):**
- Every hand-built case of §10, one test per case, each naming its citation.
- One test per boundary between two categories (FSM / ISM; ISM / NIC on intron retention; NIC / NNC by one shifted donor; genic intron / genic genomic by 1 nt; antisense / intergenic; fusion before everything else).
- Ties broken as written.
- A mono-exon cluster against a mono-exon and a multi-exon transcript.

**Internal priming:** an A-rich window on +, the same on −, and a window clipped at a contig's end.

**`same_locus`:**
- the A–B–C bridge;
- a shared intron without exon overlap;
- the multi-mapper excluded and counted;
- opposite strands apart;
- the star's representative.

**`relations` (P4):**
- The golden EM fixture gives identical digests through the default and an explicit `relations=PRODUCED_RELATIONS`.
- A forked worker sees a non-default set.
- A held-back relation is named in the descriptor.

**The browser (P5–P7):**
- **Sessions:** an atlas source opens; an atlas without `genome` is refused with the verb named; the boundary test accepts the new `DOMAIN_IMPORTS` and rejects an undeclared one.
- **Kernel:** windows read by row-group statistics (row groups read, counted); vector and hybrid.
- **Renderers:** the renderer snapshot, the settings snapshot, and `descriptors.test.ts` with no dead control.
- **The SPA:** `#locus=` parsing, clamping and write-back.
- **Links:** both directions against the fake servers. The transcriptome client posts the generic open and builds the URL; the genome track's click builds the transcriptome URL.
- **Pages:**
  - the lossless decoder on a genome page and a de novo page;
  - a member skipping an exon is drawn as a skip, not a deletion;
  - `other_locus` and `no_hit` members listed;
  - the frame's width limit refused with its width;
  - a de novo page's id unchanged from `49b4e7d`'s; a saved genome page restored, and refused cleanly by `49b4e7d`'s restore;
  - − strand columns in transcript sense;
  - the matrix snapshot of one-block rows unchanged.

## 7. P8: what is reported on em_261116

- **Mapping:** time, peak memory and rate, and clusters with and without a primary, by read depth.
- **Categories by read depth.** For FSM and ISM calls, the reference gene against the read vote's gene, where both exist.
- **The 15 genes PR2 P6 left untraced**, looked for here.
- **`same_locus` against `same_gene`.** They are independent label sources for each other: purity both ways, with coverage.
- **`relations`:** each relation's count, and the held-back relations' counts.
- **Groupings** (by `scripts/score-grouping.py`, §2.7): `same_locus ∪ contained`, scored against the vote's genes (validation) and the loci (agreement), with coverage.
- **Shared consensus sequences.** How many consensus sequences em_261116 and em_261120 share, which decides whether a nucleotide-keyed alignment cache is worth building (§8, "Moved out of PR3").
- **Pages:** locus widths against the 200,000-column limit, and the time to open a page of a large locus.

## 8. Budgets

| What | Budget |
|---|---|
| Mapping em_261116 (1.67M consensus sequences) | P0 projects it from the 20,000 sample. Expected to be hours, not days, on 8 threads. |
| The `genome` stage's size on disk | under 1.5 GB, with short `cs` |
| An atlas track's window (one gene, primary only) | p95 under 300 ms uncached |
| A genome page of 1,000 members | ≤ 2.5 s to open, the de novo page's budget ([explore-v2.md](explore-v2.md) §8) |

## 9. For the PI

1. **The mouse reference.** Import it into `~/.constellation/references/` by copying the install in `~/data` with a new `reference import --install` (proposed), or point `$CONSTELLATION_REFERENCES_HOME` at `~/data/Nov2026/reference`? The second writes `derived/` into `~/data`.
2. **`relations` in its own stage** (§2.6), depending on `tables` alone, rather than in `genome_features`? *Proposed: yes.*
3. **No written grouping stage** (§2.7). Explore computes groupings, and P8 scores them with a script. *Proposed: yes; the `--grouping` flag is not built.*
4. **How `relations` is built:** `transcriptome annotate --relations`, or a verb of its own? *Proposed: a flag on `annotate`, since it publishes one stage from the atlas alone.*
5. **Short `cs`** in the `genome` stage (§2.2)? *Proposed: yes.*
6. **The genome page's frame:** the members' exons only, or with the matched reference transcripts' exons too? *Proposed: with them, on by default.*
7. **The locus link in the dashboard:** a new browser tab, as standalone (proposed for PR3b), or a dock panel, which needs a `viz:open` event?
8. **The `refused` thresholds** for categories: identity 0.90, aligned fraction 0.5? *Proposed: yes, in the descriptor.*

## 10. P0's rules and cases

To be written in P0 (§5), before any category code: each rule with its citation and quoted text, the deviations, and the hand-built cases with their expected answers.

## 11. Risks

- **Memory.**
  - The splice index of a 2.7 Gb genome may not fit beside other work on 19 GB. P0 measures it alone, and the gate guards a split.
  - The measurement waits for the machine to be free.
- **Native categories can drift from SQANTI3's definitions**, with no SQANTI3 run to catch it.
  - Each rule cites its definition, and each boundary has a hand-built case.
  - The read-vote check catches gross errors, but not a misplaced boundary between two categories.
- **Fusions and multi-mappers** depend on `-N 5` and the supplementary alignments minimap2 reports. A paralog family with more than five near-equal copies is still caught (any near-equal secondary excludes), but its secondaries are incomplete. The descriptor says so.
- **Bridged loci.** Connected components can chain genes into very wide loci. They are reported, and §4's limit refuses a page wider than 200,000 columns rather than drawing it badly.
- **The genome page's skip versus deletion** is decided by the alignment's `N` against `D`. A short intron minimap2 writes as a deletion would draw as one. P0 counts such cases on the sample.
