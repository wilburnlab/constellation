# Annotation field mapping (PR3.0 P0)

**Status:** PR3.0 P0 of [transcriptome-atlas.md](transcriptome-atlas.md) §8, 2026-12-10. Every field of each producer's output, the column it lands in, its coordinate convention and whether it may be null, read from output captured on this machine. The `domains` and `terms` shapes (`annotation.schemas`) are frozen on this mapping.

**What was captured** (by `scripts/survey-annotation.py`, into `constellation/data/_raw/annotation/<tool>/<version>/`):

| Producer | Version | Run on | What it shows |
|---|---|---|---|
| pyhmmer | 0.12.3 | the 17 fixture proteins against Pfam 39.0 (53,275 models; `relnotes.txt` names the release, and the archives' MD5s match the release's `md5_checksums`), in both orientations, with the gathering thresholds | every field of a hit, a domain and its alignment; which proteins it takes; which fields move with the batch |
| eggNOG-mapper | 2.1.15 (bioconda `pyhdfd78af_1`, DIAMOND 2.0.15) | its own test queries, and the fixture, against its own test databases (tag `v2.1.15`) | every column of its three output files; how a protein with no annotation comes out |

The test databases are upstream's fixtures, not eggNOG 5. The mapping needs fields, not coverage: coverage, timing and the data's checksums are PR3a P0's.

**What was not captured:** SignalP 6, DeepTMHMM and IUPred3 are not installed (the PI downloads them). Their outputs map onto shapes that already exist (`regions` and `scalars`), so the frozen shapes do not depend on them; their field mapping is PR3a P0's, on captured output.

## Conventions

- Coordinates on the protein are 0-based and half-open: a producer's 1-based inclusive `[a, b]` is stored as `[a − 1, b)`. A model's positions (`hmm_start`, `hmm_end`) are converted the same way.
- Percentages become fractions in [0, 1].
- A producer's "nothing here" (eggNOG-mapper's `-`) is no row, never a row holding `-`.
- A field the producer gives for the run rather than per row (an evidence filter, a database release) is in the annotator's identity, not in a column.

## pyhmmer against Pfam

`pyhmmer.hmmer.hmmscan` (each protein against every model) and `hmmsearch` (the models against the proteins), both with `bit_cutoffs="gathering"`. Each gives a `TopHits` per query, a `Hit` per (protein, model) and a `Domain` per location, with its `Alignment`. pyhmmer's coordinates are 1-based inclusive, HMMER's own.

**What the batch moves** (the survey's two checks, on calmodulin and its copy with an `X`, which are each other's near-duplicates):

- hmmscan: nothing. Scanned alone and with the other 16, every field of both is identical. `Z` is the number of models (53,275) and `domZ` the number of models significant for that protein (15 for calmodulin), so both E-values are properties of the protein.
- hmmsearch with `Z` pinned to 53,275: only `c_evalue` moves. With the copy in the batch, each of calmodulin's domains has twice the c-E-value it has alone (`domZ` counts the significant sequences in the batch: 2, not 1), and `i_evalue` and every other field hold.
- The arithmetic, checked on calmodulin's first EF-hand: `i_evalue` = domain `pvalue` × `Z` (5.93e-14 × 53,275 = 3.16e-9) and `c_evalue` = `pvalue` × `domZ` (× 15 = 8.89e-13). So the hmmsearch fallback can recompute a per-protein c-E-value from `pvalue` and the protein's own count of significant models, as the plan proposed; pyhmmer exposes `Domain.pvalue`.

So the adapter scans (PR3a's default). Measured here: holding all 53,275 optimized profiles in memory, as scanning one protein at a time needs, took the survey's peak to 3.4 GB. PR3a P0 times the scan at scale.

**Which proteins it takes.** Every fixture protein was digitized as given: `X`, `U`, a terminal `*` and lower case alike. `X` and `U` change no hits beyond the domain the residue sits in (calmodulin with an `X` at 20 loses two of its fifteen models), a terminal `*` none, lower case none. So `pfam` refuses nothing by alphabet; the engine's canonical form (`annotation.keys`) is what it sees. A single residue and the 30-residue em_261116 protein have no hits (`no_hit`).

| Field | Lands in (`pfam.domains`, `domains`) | Convention | Null |
|---|---|---|---|
| `Hit.name` | `name` | `EF-hand_1` | — |
| `Hit.accession` | `accession` | with its version, `PF00036.40` | — |
| `Hit.description` | `description` | as given | if empty |
| `Domain.env_from`, `env_to` | `env_start`, `env_end` | 0-based half-open | — |
| `Alignment.target_from`, `target_to` | `ali_start`, `ali_end` | 0-based half-open; inside the envelope | — |
| `Alignment.hmm_from`, `hmm_to` | `hmm_start`, `hmm_end` | 0-based half-open on the model | — |
| `Alignment.hmm_length` | `model_length` | residues of the model (= `Hit.length` under hmmscan) | — |
| `Domain.score` | `bits` | null2-corrected | — |
| `Domain.bias` | `bias` | the null2 contribution to `bits` | — |
| `Domain.i_evalue` | `i_evalue` | `pvalue` × the models searched | — |
| `Domain.c_evalue` | `c_evalue` | `pvalue` × the models significant for the protein | null if made under hmmsearch without the recomputation |
| `Hit.score`, `Hit.evalue` | `hit_bits`, `hit_evalue` | the whole sequence's match to the model | — |
| (order along the protein) | `rank` | from 0, by `env_start`, then accession | — |
| — | `database` | `pfam` | — |

Not kept: `Domain.pvalue` (it is `i_evalue` ÷ `Z`, with `Z` in the identity), `Domain.correction` and `envelope_score` (intermediates of `bits`), `Hit.pvalue`, `pre_score`, `sum_score`, `bias` (the hit's), `included` and `reported` (under the gathering thresholds both are the threshold: all 86 domains reported were included). The alignment's sequences and posterior probabilities are not kept.

**Clans.** `Pfam-A.clans.tsv.gz` gives each family its clan (`PF00036  CL0220  EF_hand  EF-hand_1  EF hand domain`; 53,275 rows, a family without a clan has an empty clan). `pfam.clans` (`terms`) holds one row per clan of a protein's domains: namespace `pfam_clan`, term `CL0220`, label `EF_hand`, source `Pfam-A.clans.tsv`. Clan competition (overlapping domains of one clan, the best kept, as `pfam_scan` does) is applied at export, so the cache keeps every domain above GA: calmodulin's EF-hand families (`EF-hand_1`, `EF-hand_7`, `EF-hand_6`, ...) overlap and are all `CL0220`.

**In the identity:** pyhmmer's and HMMER's versions, Pfam's release and the archives' SHA-256s, `bit_cutoffs="gathering"`, the orientation, and `Z` (the model count).

**Kept for tests** (Pfam is CC0): `outputs/pfam-39.0-subset.hmm.gz`, the 82 models that hit the fixture, so a test reruns pyhmmer without fetching Pfam.

## eggNOG-mapper 2.1.15

`emapper.py -m diamond` writes three files per run; the adapter reads the first two.

**`<name>.emapper.seed_orthologs`**: the seed ortholog, one row per query that found one. Its columns are `#qseqid sseqid evalue bitscore qstart qend sstart send pident qcov scov` (the diamond-mode form; 1-based inclusive spans, percentages).

**`<name>.emapper.annotations`**: one row per query whose seed carried annotations. Columns: `#query seed_ortholog evalue score eggNOG_OGs max_annot_lvl COG_category Description Preferred_name GOs EC KEGG_ko KEGG_Pathway KEGG_Module KEGG_Reaction KEGG_rclass BRITE KEGG_TC CAZy BiGG_Reaction PFAMs`. A list field is comma-separated; `-` is empty.

**`<name>.emapper.hits`**: DIAMOND's own table (`qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qcovhsp scovhsp`), up to `--top 3` targets per query. Not read: under `--iterate` it repeats rows (each target three times in the upstream run), and the seed is already in the first file.

| Field | Lands in | Column(s) | Convention | Null |
|---|---|---|---|---|
| `sseqid` / `seed_ortholog` | `eggnog.seed` (scalars) | `seed_ortholog` (text) | eggNOG's `<taxid>.<protein>` | no row without a seed |
| `evalue` | `eggnog.seed` | `seed_evalue` | as given | — |
| `bitscore` / `score` | `eggnog.seed` | `seed_bits` | as given | — |
| `pident` | `eggnog.seed` | `seed_identity` | ÷ 100 | — |
| `qcov`, `scov` | `eggnog.seed` | `seed_q_cov`, `seed_t_cov` | ÷ 100 | — |
| `qstart`, `qend` | `eggnog.seed` | `seed_q_start`, `seed_q_end` | 0-based half-open | — |
| `sstart`, `send` | `eggnog.seed` | `seed_t_start`, `seed_t_end` | 0-based half-open on the target | — |
| `eggNOG_OGs` | `eggnog.og` (terms) | namespace `eggNOG_OG`, term `<og>@<taxid>`, label the level's name | `COG0012@1|root` → term `COG0012@1`, label `root` | — |
| `COG_category` | `eggnog.og` | namespace `COG_category`, one term per letter | `KT` → `K`, `T` | — |
| `max_annot_lvl` | `eggnog.name` (scalars) | `max_annot_lvl` (text) | `206389|Rhodocyclales` as given | no row if `-` |
| `Preferred_name` | `eggnog.name` | `preferred_name` (text) | as given | no row if `-` |
| `Description` | `eggnog.name` | `description` (text) | as given | no row if `-` |
| `GOs` | `eggnog.function` (terms) | namespace `GO` | `GO:0003674` as given; no aspect (BP/MF/CC), which eggNOG-mapper does not write | `evidence` null: `--go_evidence` is one filter for the run, in the identity |
| `EC` | `eggnog.function` | namespace `EC` | `2.7.7.7` as given | — |
| `KEGG_ko` | `eggnog.function` | namespace `KEGG_ko` | `ko:` dropped: `K06942` | — |
| `KEGG_Pathway` | `eggnog.function` | namespace `KEGG_pathway` | as given (`ko00230` and `map00230` name one pathway twice; both kept) | — |
| `KEGG_Module`, `KEGG_Reaction`, `KEGG_rclass`, `BRITE`, `KEGG_TC` | `eggnog.function` | namespaces `KEGG_module`, `KEGG_reaction`, `KEGG_rclass`, `BRITE`, `KEGG_TC` | as given | — |
| `CAZy`, `BiGG_Reaction` | `eggnog.function` | namespaces `CAZy`, `BiGG` | as given | — |
| `PFAMs` | `eggnog.function` | namespace `Pfam_name` | Pfam **names** (`MMR_HSR1`), not accessions: the orthologous group's annotation, not a search of this protein (which is `pfam`'s) | — |
| `#query`, `evalue`, `score` of the annotations file | — | — | repeats of the seed's | — |

**States.** A query with no seed: `no_hit` in all four sets. A query with a seed and no annotations row: `eggnog.seed` `hit`, the other three `no_hit` (the survey's HRas, q4, seeded to a mosquito protein the test database has no annotation for). A set whose fields are all `-`: `no_hit`.

**Why the seed is scalars and not a `hits` row.** A hit row needs the alignment's length and the target's length, and the seed file gives neither (the alignment length is in `.hits`, the target length nowhere; deriving it from `scov` is rounded to 0.1 %). Revision 2 of the plan said the seed has no identity or alignment detail; the captured output shows it has both, so they are kept as scalars beside it.

**The version string.** `emapper.py --version` runs `git describe` beside its own code and `git rev-parse` in its working directory, and reports whatever repository it finds: installed under this repository it called itself `emapper-v0.0.1a1-616-g2ea490b`, our tag. The same string is written into every output file's header. The adapter reads `eggnogmapper.version.__VERSION__` and runs emapper with `GIT_DIR=/dev/null`, under which both lookups fail and it reports `emapper-2.1.15`.

**Run settings in the identity.** The search mode and its DIAMOND settings (emapper's own: `--sensitive --iterate -e 0.001 --top 3`), `--go_evidence`, `--tax_scope`, `--target_orthologs`, the seed thresholds, and the eggNOG data's release and SHA-256s.

## The shapes as frozen

`annotation.schemas`, as this mapping leaves them:

**`domains`** (`ANNOTATION_DOMAIN_TABLE`): the key; `database`, `accession`, `name`, `description` (nullable), `rank`; `env_start`, `env_end`; `ali_start`, `ali_end`, `hmm_start`, `hmm_end`, `model_length` (nullable); `bits`, `bias` (nullable); `i_evalue`, `c_evalue` (nullable); `hit_bits`, `hit_evalue` (nullable). A feature set declares its databases.

- No `fragments`: pyhmmer reports every domain as one span, and InterProScan, which reported discontinuous ones, is out (PI, 2026-12-10). A producer that needs it adds it with a shape version.
- `hit_bits` / `hit_evalue` were not in the plan's draft: the sequence-level score is half of Pfam's gathering rule, and clan competition and a reader comparing families want it.
- The contract checks every row (`annotation.base.check_batch_result`): the envelope, the alignment and the model span non-empty and on the protein (the model span on the model), the alignment inside the envelope, no rank given twice.

**`terms`** (`ANNOTATION_TERM_TABLE`): the key; `namespace`, `term`, `label` (nullable), `source`, `evidence` (nullable). A feature set declares its namespaces.

- `label` was not in the plan's draft: an orthologous group's level and a clan's name are what a reader shows.
- GO terms carry no aspect: eggNOG-mapper does not write one, so the namespace is `GO`, not `GO:BP` / `GO:MF` / `GO:CC` as the plan's draft had it. An aspect is a join against the ontology, at read time.
- No term is given twice for one protein, namespace and source.

**`hits`** is unchanged. Its rows are now held to their declared databases, as scalars and regions were to their features.

**The feature table's summaries** (shape-level; an annotator may add its own): a `domains` set gives per database `<db>_n` (domains) and `<db>_architecture` (their names in order, every domain the cache holds); a `terms` set gives per namespace `<ns>_n` (distinct terms).
