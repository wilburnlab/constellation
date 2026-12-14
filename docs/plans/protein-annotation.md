# PR3a: protein annotation

**Status:** detailed plan, revision 2 (2026-12-11); under way on `feat/protein-annotation`. P0–P5 are in (P4's batch-independence test passed on eggNOG 5; §5's overhead rule could not be met, §13), Codex's review of the implementation is answered (§14) and its second pass on the PR too (§16), and P6 is done (§15): em_261116 published as revision `20261213T041850Z-d92d43ea` with every release gate passed, the report in the atlas plan's §10, and neither default changed by the sensitivity experiment. Defaults taken as proposed in §10 (questions 1, 3, 4), and question 2 answered. P0's numbers are in §13 and in the atlas plan's §10. Revision 1 was reviewed by Codex the same day; its twelve findings and six consistency items are answered here (§12). PR3a of [transcriptome-atlas.md](transcriptome-atlas.md) §8, which keeps the summary, the decisions and the status. PR3a starts after PR3b (PI, 2026-12-11), on a branch `feat/protein-annotation` from `main` once PR3b has merged.

**What it adds:**
- homology split into one cache identity per target, and the existing results copied across;
- Pfam domains through pyhmmer;
- eggNOG-mapper 2.1.15 against eggNOG 5;
- the `same_protein` and `protein_homology` layers;
- the feature table's columns for each;
- four engine contracts these need (§2): one provider per feature set, a store that publishes on its own, a store's own record of where its inputs came from, and an annotator's own feature-table summary.

**What it no longer holds:** SignalP 6, DeepTMHMM and IUPred3 are taken out of PR3 (PI, 2026-12-11). The licensed-tool pattern of §7 of the atlas plan stays written and is not built here. A signal-peptide and topology predictor is an open question for later; TMbed stays in PR7. A new annotator lands on the existing `regions` and `scalars` shapes, its feature sets bring their own columns, and the atlas's manifest gains no field.

## 1. What the code and this machine hold (2026-12-11, `main` at `baf8ef6`)

- **The engine** (PR2, PR3.0):
  - five result shapes (`scalars`, `regions`, `hits`, `domains`, `terms`);
  - the registry, name → class, with class-level `declared_feature_sets` / `declared_licences`;
  - `Store.open`, `Store.snapshot` (states and rows under one shared lock), `list_stores`;
  - `transcriptome annotate --use NAME=KEY`, which adds a named store's annotator to the run and checks only its name and readable identity;
  - every identity taken before any work (`AnnotatorUnavailable`);
  - tools run under `thirdparty.process`.
- **What the store does not do:** `Store.commit` refuses a batch id already committed before it applies its terminal-state filter. The filter is by (protein, feature set), not by batch, so a compaction does not change what it drops.
- **`homology`, adapter 1:**
  - One identity lists every target. The target's label sits in the identity and in each hit row's `database` (`swissprot@2026_04`, or the reference handle).
  - `max_hits` is 5.
  - The workflow builds one `Homology` over every target. The runner refuses two annotators of one `name`.
- **The feature table:** built one feature set at a time from that set's rows. The domain summary lists "every domain the cache holds". The export, the feature table, the atlas reader and the viz code name no annotator.
- **Stores in `~/.constellation/annotation/`:**
  - `4c5f5f40…`: homology over SwissProt 2026_04 and the mouse proteome labelled `mus_musculus@refseq-GCF_000001635.27`; 14 batches, 95 MB. This is the store P2 migrates.
  - `055fbbbe…`: homology with the proteome labelled by its directory; no batches.
  - `12e81521…`: disorder.
  - PR3a removes no store; removing one is the PI's call under the data-safety procedure.
- **Indexes:** SwissProt's and the proteome's mmseqs indexes, both keyed by content, so the split reuses them.
- **Tools:**
  - pyhmmer 0.12.3 is importable in the env (installed for the survey), but declared in neither `environment.yml` nor `pyproject.toml`.
  - eggNOG-mapper 2.1.15 is a conda environment at `third_party/eggnog-mapper/2.1.15/`, made by hand for the survey. It has no `current` link, no install script and no `ToolSpec`. It holds DIAMOND 2.0.15.
  - The Pfam copy the survey read was temporary. Nothing is in the databases cache but SwissProt.
- **mmseqs `--max-seqs`** (captured help) bounds the candidates the prefilter passes to alignment, so it limits sensitivity, not only the number of results.
- **Captured outputs and the field mapping:** `data/_raw/annotation/{pyhmmer,eggnog-mapper}/`, and [annotation-field-mapping.md](annotation-field-mapping.md). The shapes are frozen on it.
- **Hardware:** 10 cores, 19 GB RAM, about 890 GB free on `/`.

## 2. Engine contracts (P1)

### 2.1 One provider per feature set

Before any annotator is built or any store opened for writing, `annotate_atlas` resolves its arguments into a map, feature set → provider. A provider is a run of an annotator, or a store named by `--use`. The rules:

1. **Expansion.** `homology` in `--annotators` is shorthand for `homology.<db>` for each name in `--databases`, plus `homology.proteome` when a reference is given. The expansion is *implicit*; a name written out is *explicit*.
2. **A store's sets.** `--use NAME=KEY` provides every feature set the store's identity declares. `NAME` may be a target (`homology.swissprot`) or the legacy `homology`, whose stores declare both sets.
3. **Explicit beats implicit.** A set provided by a `--use` store is dropped from the implicit expansion. Nothing is run for it.
4. **One explicit provider per set.** Two explicit providers of one set (two `--use`, or a `--use` and an explicitly named annotator) are refused, naming the set and both providers.
5. **An implicit target without its input** (the shorthand's `homology.proteome` with no reference) is omitted, with a note in the report. **An explicit one** is refused.
6. **The same name twice** is one provider. A `--use` name given twice is refused, never last-wins.

| Invocation | Result |
|---|---|
| default annotators, plus `--use homology=OLD` (legacy, both targets) | both sets from the store; nothing of homology runs |
| `homology`, plus `--use homology.swissprot=KEY`, with a reference | `homology.swissprot` from the store; `homology.proteome` runs |
| the same without a reference | `homology.swissprot` from the store; `homology.proteome` omitted, noted |
| `--use homology=OLD --use homology.proteome=NEW` | refused: `homology.proteome` has two providers |
| `--annotators homology.proteome`, no reference | refused before any work |
| `--annotators homology,homology.swissprot` | one `homology.swissprot` run |

`resolve_providers(...)` is a pure function, tested on this table and on every pair of the six rules. The workflow then builds annotators only for the run providers.

### 2.2 A store publishes on its own

PR3.0's guarantee (atlas plan §8, PR3.0) is extended to say exactly what publication may assume.

- **Present:** the store directories named by `--use` (identity, batches, provenance, auxiliary files), and the atlas.
- **Not assumed:** any tool, any database install, any derived index, any layer cache, any reference install.
- **Feature sets and their summaries** publish from the store alone. A summary reads its store's rows and auxiliary files (§2.4), never a database.
- **Layers** fall into three kinds:
  - **atlas-only** (`equivalent`, `contained`, `shared_reads`, `same_protein`), built whenever the export runs;
  - **input-dependent** (`same_gene`, which needs the align, as now);
  - **tool-dependent** (`protein_homology`), built only when asked (`--layer protein_homology`), never by default. When asked, it is built from its cache entry for exactly its key if one is present, else by mmseqs. If neither is available it is refused before any work.
- A layer is never silently omitted: the export's report lists each layer as built, not asked, or refused.

**Test, a clean room.**
- The stores of a fixture run are copied into a fresh cache root.
- Then: the databases root is empty, `PATH` holds no mmseqs and no emapper, every `CONSTELLATION_*_HOME` is unset, and `import pyhmmer` fails.
- Publication with `--use` for every store succeeds, and its feature table equals the one published with the tools present.
- `--layer protein_homology` is refused before any work, and succeeds once its cache entry is copied in.

### 2.3 Where a store's inputs came from: provenance

An identity holds content only (hashes, versions, parameters), never a display label. What a person needs to read the results — a label, where the input lived, its licence and attribution — is kept beside it.

- **The record:** `provenance.json` in the store, written once when the store is made, under its lock. It holds the label, the source path and the licence and attribution as the run that made the store knew them. It is never part of the key.
- **A later run of the same identity under another label** adds that label to the record's `labels_seen`. The record never changes what the store holds.
- **At publication:**
  - **A reference given and verified:** its FASTA's SHA-256 (`cached_sha256`) equals the store identity's. Its current handle is the display label.
  - **A reference given that does not match:** refused, naming both hashes. A store is never published under another reference's name.
  - **No reference given:** the label is the one recorded, marked "as recorded when the store was made", with the identity's hash.
- **Licence and attribution** come from the record for a proteome, and from `declared_licences` for a database. Both work with nothing installed.
- **Tests:** one proteome under two handles (one identity, both labels seen, each published under its own verified handle); a mismatched reference (refused); publication with no reference (the recorded label, marked).

### 2.4 An annotator's own summary

The feature table builds a shape's default summary for each feature set. An annotator class may replace it with its own, for all of its sets together.

```python
@classmethod
def summary_columns(cls, identity) -> tuple[Descriptor, ...]:
    """The columns the summary gives, declared from the identity alone, so
    the table's schema depends on the request, never on what is cached."""

@classmethod
def feature_summary(cls, ctx: SummaryContext) -> pa.Table:
    """One row per protein key of ``ctx.keys``: the key columns, then
    exactly ``summary_columns(ctx.identity)``, in that order and type."""

SUMMARY_VERSION: int  # on the class
```

- **`SummaryContext`:** `identity`; `keys` (the in-scope protein keys); `states` (each key's state per feature set of this identity); `rows` (feature set → its result rows, read from one `Store.snapshot`); `auxiliary` (read-only access to the store's auxiliary files).
- **Dependencies:** a summary reads only its own identity's feature sets and auxiliary files. It never reads another annotator's results, a database or a tool.
- **Auxiliary files:** an annotator may declare files a summary needs (Pfam's clan table and family data), each with its SHA-256 in the identity. The store copies them into `aux/` when it is made, checking each hash. A store copied elsewhere carries them. A store whose declared auxiliary file is missing or of the wrong size is a `CacheError` when opened.
- **Nulls:** a key whose feature set is not `hit` has null in every column the summary derives from that set (the set's state columns say why). A `hit` key has non-null values.
- **Versioning:** each summarizing class's `SUMMARY_VERSION` enters the `annotation` stage's key and its descriptors. A change publishes a new stage on the next export; the store is not recomputed.
- **Failure:** a summary that raises, or returns another schema or row count, stops the export with `AnnotatorContractError`, and nothing is published.
- **Contract tests**, on a fake summarizing annotator:
  - the schema equals the declaration for an empty scope, a scope with no hits and a scope of all hits;
  - one row per key, in key order;
  - nulls exactly where the state is not `hit`;
  - a raise or a wrong schema publishes nothing;
  - a version change alone changes the stage's key;
  - a missing auxiliary file is a `CacheError`.

### 2.5 Databases of several files

`annotation.databases` assumes one data file and one SHA-256 throughout: identity, `meta.toml`, reopening and derived builds. It learns several, with a compatibility checklist.

- **`meta.toml`:** a multi-file install records `data_files` and a `[files]` table (name → SHA-256 and size), ordered by name. A single-file install keeps `data_file` and `sha256`, so every existing install reads unchanged.
- **Identity:** a single-file database's stays `{"database", "release", "sha256"}`, byte for byte, so SwissProt's existing homology keys do not move. A multi-file database's is `{"database", "release", "files": [{"name", "sha256"}, ...]}`, sorted by name.
- **A spec** gives `data_files`, `fetch_files(tmp)` and `validate(tmp)` (Pfam: the release's `md5_checksums`, and the model count from `Pfam-A.hmm.dat.gz`), and whether a non-current release can be fetched (Pfam: yes, from `releases/Pfam<release>/`; SwissProt: no).
- **Opening:** every recorded file must be present at its recorded size, else `DatabaseError` names it. `constellation databases list --verify` re-hashes every file.
- **Derived builds** are keyed by the identity, so a change in any file invalidates them.
- **`list`, `where`, `remove` and `doctor`:** `list` shows the file count and total size; `remove` is unchanged (it removes a whole release, as checked today).
- **Regression tests:**
  - an existing SwissProt install opens unchanged;
  - its identity, and the homology identity key built on it, are equal to the values on `main`;
  - a two-file fixture database: hash order independent of fetch order, a missing file and a resized file refused, a damaged file found by `--verify`, a derived build invalidated by a changed file;
  - `remove` of a multi-file release;
  - a pinned release fetched, and a release mismatch refused.

## 3. Homology, one identity per target (P2)

**Annotator names.** The registry gains `homology.swissprot` and `homology.proteome`, both resolving to `Homology`.
- An instance holds one target, and its `name` is the registered one.
- Another database added to `annotation.databases` is one more registry line.
- `homology` stays registered at adapter version 1, as the reader of the stores made before the split (published with `--use homology=KEY`, §2.1).

**Identities (adapter version 2):**
- `homology.swissprot`: mmseqs's version and SHA-256, the database's identity (§2.5), the search arguments, `max_hits`, the output format.
- `homology.proteome`: the same, with the FASTA's SHA-256 in place of the database. The label is in provenance (§2.3), not here.

**Hit rows.** `database` is the target's name (`swissprot`, `proteome`), and each feature set declares that name.

**Migration, `constellation annotation migrate-homology --from KEY [--report PATH]`.**
- **What is copied is the source's logical snapshot**, never its batches. `Store.snapshot()` gives each (protein, feature set)'s chosen state, terminal over `failed` and then the latest, as every reader does, and each hit's rows. `failed`-only pairs are not copied: a run retries them.
- **Destination identity:** for each target in the source's identity, the new identity is made from it (the same mmseqs, search, `max_hits` and format, and the target's part). The mmseqs SHA-256 is checked against the binary here, so a migrated store names a tool that can still run.
  - The proteome's provenance gets the source's label. A destination that already exists gets it added to `labels_seen`.
- **Commits:** chunks of 20,000 proteins, each under a new batch id. The existing commit filter drops every pair already terminal in the destination, whatever batch holds it.
- **Restart:** a rerun reads the source snapshot again and commits only the pairs not yet terminal in the destination. It is correct after a kill at any point, after a compaction of the destination, and after another migration or a run has filled the destination meanwhile.
- **A destination that already holds a pair:**
  - the same state, and the same rows apart from `database`: counted as present;
  - otherwise a conflict, written to the report (pair, both states, both rows) and never applied. For one identity mmseqs should be deterministic, so a conflict is a defect to look into, and the command exits non-zero if there is any.
- **What is checked, and what is not:**
  - **Source equivalence:** every pair terminal in the source snapshot is, in the destination, present and equal (apart from `database`), or listed as a conflict. This is checked after the last commit.
  - **No destination-wide equality** is claimed: the destination may hold proteins the source never had.
- **The source is never written.** It is left in place.
- **Tests:**
  - an empty destination: counts and every column equal, apart from `database`;
  - a kill after the first chunk, then the rerun;
  - a rerun commits nothing;
  - a destination compacted between attempts;
  - a destination holding independently computed, equal results (all present, none committed);
  - two legacy stores that converge on one new identity (the second migration commits only the new pairs);
  - a source with a `failed` batch retried later (the retry's state is copied);
  - a disagreeing terminal result (reported, not applied, non-zero exit);
  - the legacy store still opens, lists and publishes.
- **Soundness, on real rows:** 300 proteins of the old store annotated afresh under each new identity give rows equal to the copied ones, apart from `database`. mmseqs ranks each query against one target, independent of the other queries and the other target, and this checks it.

## 4. `pfam` (P3)

**The database.** `pfam` in `annotation.databases` (§2.5).
- Layout: `pfam/<release>/data/{Pfam-A.hmm.gz, Pfam-A.hmm.dat.gz, Pfam-A.clans.tsv.gz, relnotes.txt}`, the release read from `relnotes.txt` and checked against the one asked for.
- Licence CC0, attribution EMBL-EBI.
- `constellation databases fetch pfam [--release 39.0]`, and a `doctor` row.

**The pressed models.** `pyhmmer.hmmer.hmmpress` into `derived/pyhmmer-<version>-pressed/`, through `Database.build_derived`.

**The annotator, `annotation/pfam.py`.**
- In-process, native threads (`cpus=`), no torch, no subprocess.
- **Orientation, decided in P0 by a rule fixed now:**
  - The default is hmmscan: each protein against every model, `Z` = the model count, `domZ` per protein. Every persisted field is then a property of the protein alone (the field mapping).
  - hmmsearch is adopted instead only if both hold on P0's 5,000 proteins:
    - hmmscan is more than twice as slow;
    - hmmsearch with `Z` pinned and each `c_evalue` recomputed per protein (domain `pvalue` × that protein's own count of models passing GA, which pyhmmer exposes) gives every persisted field equal to hmmscan's, to 1e-12 relative.
  - The orientation enters the identity, so changing it makes a new store.
- **Thresholds:** `bit_cutoffs="gathering"`. Every Pfam-A family carries gathering thresholds; a model without them is refused when the index is built, never scanned under another cut.
- **Feature sets:**
  - `pfam.domains` (`domains`, database `pfam`): every domain passing GA, fields as the mapping lists. Ranks go from 0 by `env_start`, then accession.
  - `pfam.clans` (`terms`, namespace `pfam_clan`): one row per clan of the protein's domains, label the clan's name.
- **States:** a protein with no domain is `no_hit` in both sets; one with domains but no clan is `hit` / `no_hit`. Nothing is refused by alphabet (the mapping).
- **Auxiliary files** (§2.4): `Pfam-A.clans.tsv.gz` and `Pfam-A.hmm.dat.gz`, their SHA-256s in the identity, copied into the store.
- **Identity:** pyhmmer's and HMMER's versions, the database's identity, the cutoffs, the orientation, `Z`.
- **Batch size:** set from P0's timing so one batch is a few minutes; a kill loses at most that.
- **P0's result (§13):** hmmsearch. On 5,000 proteins (8 threads) hmmscan took 274.5 s and hmmsearch 102.5 s (2.7×), and every persisted field of all 5,531 domains was equal, so both conditions held. The default orientation is `hmmsearch`, and the batch size 10,000 proteins (about 3.5 min).

**Clan competition, in the summary, never in the cache.**
- `pfam.compete(domains, clans, nesting)` applies `pfam_scan`'s rule. Among overlapping domains of one clan, the most significant is kept. A pair Pfam declares nestable (the `NE` lines of `Pfam-A.hmm.dat.gz`) does not compete, and a domain with no clan never competes.
- P3 reads `pfam_scan.pl` for which E-value it compares, and how it breaks ties, before writing the rule.
- Pfam's summary (§2.4), from the store alone: `pfam_n` and `pfam_architecture` after competition, `pfam_n_all` before it, `pfam_clans_n`.
- The full rows stay in the cache, read with or without competition through `pfam.compete`.

**Tests:**
- Against the committed 82-model subset (`pfam-39.0-subset.hmm.gz`, CC0), with no fetch:
  - the survey's captured fields reproduced;
  - a protein alone and in a batch beside its near-duplicate give identical rows (both orientations, hmmsearch with the recomputation);
  - every row passes `check_batch_result`.
- Clan competition on hand-made overlaps: same clan overlapping (one kept), a declared nesting (both kept), different clans overlapping (both kept), no clan (kept), a tie (as `pfam_scan` breaks it).
- The summary's contract tests (§2.4) on Pfam's summary, and the clean room (§2.2) with a Pfam store.

## 5. `eggnog` (P4)

**The tool.** `scripts/install-eggnog-mapper.sh`:
- **Where:** it installs into `third_party/eggnog-mapper/2.1.15-pyhdfd78af_1/` from bioconda's pinned build (`eggnog-mapper=2.1.15=pyhdfd78af_1`, DIAMOND 2.0.15). The survey's hand-made `third_party/eggnog-mapper/2.1.15/` is never read, written or removed.
- **How:**
  - it builds into `…/.partial-<timestamp>/`;
  - it writes `.constellation-install.json` (the spec and the environment's package list) last;
  - it renames the build into place;
  - it repoints `current` with an atomic rename of a new link.
- **What it finds there first:**
  - its own install, with the same spec: a no-op;
  - a directory without its marker, or with another spec: refused, naming it;
  - a `.partial-*` left by a killed run: refused, naming it, and never removed by the script (the person removes it).
- **Tests** (a stub `conda`, a temporary `third_party/`): the sibling `2.1.15/` hashes equal before and after a successful install and after a killed one; a rerun is a no-op; a foreign directory and a leftover partial are refused.
- A `ToolSpec` (`CONSTELLATION_EGGNOG_MAPPER_HOME`), a version probe through `eggnogmapper.version.__VERSION__`, and a `doctor` row.

**The data: eggNOG 5.0.2 in the databases cache** (§2.5).
- `eggnog/5.0.2/data/{eggnog.db, eggnog.taxa.db, eggnog_proteins.dmnd}`: the served archives' SHA-256s recorded, then the decompressed files'.
- About 50 GB decompressed. P0 records the URLs, sizes and licence without downloading. P0 found (§13): the archives are served from `http://eggnog5.embl.de/download/emapperdb-5.0.2/` (the older `eggnogdb.embl.de` host did not answer); `eggnog.db.gz` 6,776,977,123 bytes, `eggnog_proteins.dmnd.gz` 5,208,806,170, `eggnog.taxa.tar.gz` 72,797,584 (12.06 GB in all, last modified 2021-03-02); no checksums are published beside them, so the SHA-256s recorded at fetch are the identity; no licence is stated beside the data files. P4 fetches only after the PI has approved the space (§10, question 2).
- `constellation databases fetch eggnog` refuses to start without the space it needs plus 10 %, checked first. The install belongs to the databases cache like any other: removed only by `databases remove`.

**The annotator, `annotation/eggnog.py`.**
- **Running emapper:** a subprocess under `thirdparty.process`, the same supervision mmseqs has:
  - `emapper.py -m diamond --data_dir … --cpu N`;
  - emapper's own DIAMOND settings, written out in the identity rather than left to its defaults;
  - with `GIT_DIR=/dev/null`, so it reports its own version (the mapping).
  - Never `--dbmem`: loading `eggnog.db` into memory needs more than this machine has.
- **Feature sets, parsing and states as the mapping lists:**
  - `eggnog.seed` (scalars);
  - `eggnog.og` (terms: `eggNOG_OG`, `COG_category`);
  - `eggnog.function` (terms: GO, EC, the KEGG namespaces, BRITE, CAZy, BiGG, `Pfam_name`);
  - `eggnog.name` (text scalars).
- **Identity:** emapper's and DIAMOND's versions, the data's identity, the search mode and its settings, `--go_evidence`, `--tax_scope`, `--target_orthologs`, the seed thresholds.
- **Batch size:** measured in P4, once the data is in place. The per-run overhead (DIAMOND loads its database each run) must be under 10 % of a batch.

**Batch independence, and what an instability means.** Tested on the fixture against the test databases, alone and in a batch, and on 500 real proteins against eggNOG 5 at two batch sizes. Two kinds of failure are told apart:
- **Field-level:** the same rows, the same states and the same seed and terms, but a value moves (an e-value in its last digits, say). That feature is dropped from its set's declaration, the adapter version is raised, and the descriptor says why.
- **Result-level:** a row present in one batch and not the other, a different state, a different seed ortholog, or a different term set. The sequence-keyed cache cannot hold such a tool as it stands. `eggnog` is not accepted: P4 stops, and the findings go to the PI before any eggNOG result is cached.

**Its summary** (§2.4):
- `preferred_name` and `description`;
- `cog_category` (the letters joined);
- `og_deepest` (the OG at the deepest level the protein has);
- `<ns>_n` per function namespace.

**Tests:**
- The captured `fixture` and `upstream` outputs parsed into rows equal to a hand-written expectation, the HRas no-annotation case included.
- `-` is no row.
- The version string under `GIT_DIR=/dev/null`.
- A stop request reaches emapper and its DIAMOND (the `thirdparty.process` tests' pattern, with a fake emapper that ignores SIGTERM).
- `AnnotatorUnavailable` with the tool or the data absent.
- The summary's contract tests, and the clean room with an eggNOG store.

## 6. Layers (P5)

**`same_protein`** (atlas-only).
- Clusters sharing a protein key (the index's `protein_content_id`, `protein_digest`), held as a star on each protein's deepest cluster (most reads, then the lower id), as `same_gene` is.
- Weight 1. No tool.

**`protein_homology`** (tool-dependent, built only when asked, §2.2). **An approximate threshold graph.**
- **Search:** one mmseqs search of the distinct in-scope proteins against themselves, with the thresholds given to mmseqs (`-e`, `-c` with `--cov-mode 0`) and `max_hits` 1,000, plus one for the self-hit, which is then dropped. `--max-seqs` is a prefilter limit, so qualifying pairs can be missed whatever the result count, and the graph is not complete by construction.
- **What its report guarantees:**
  - **`saturated`:** proteins whose prefilter returned `--max-seqs` candidates (read from the prefilter result with `result2stats … linecount`).
  - **`capped`:** proteins whose qualifying hits reached `max_hits` after alignment.
  - For every other protein, every pair the prefilter proposed and the thresholds accept is an edge. Pairs the k-mer prefilter never proposed may still be missing.
  - **Recall**, measured in P0 and recorded in the descriptor: the default search's qualifying pairs against `--exhaustive-search` on a seeded sample of 2,000 query proteins, overall and for the unsaturated proteins alone.
- **Proposed thresholds:** e-value ≤ 1e-5 and coverage ≥ 0.8 of both sequences, `--max-seqs` 4,000 (P0's recall decides; §10, question 1).
- **Edges:**
  - A pair is one undirected edge, weighted by the better direction's bits (ties to the lower key).
  - Attributes: both directions' identity, coverages and e-value; null where a direction did not qualify.
  - Placed on each protein's deepest cluster.
- **Cache:** the search result is a stamped build under `<cache>/_layers/protein_homology/<key>/`. The key is the digest of the sorted protein keys, mmseqs's identity and the parameters. Re-exporting the same scope reuses it, and a copied entry serves publication without mmseqs (§2.2).

**Acceptance tests**, on fixture atlases:
- empty scope; a singleton scope;
- several clusters sharing a protein key; ties in depth (the lower id is the star's centre);
- out-of-scope clusters and clusters without a protein (no edge, counted);
- no self-edge and no duplicate edge (both directions qualifying give one edge with both attribute sets); one direction qualifying (the other's attributes null);
- the same edges, bit for bit, under a permutation of the input proteins;
- the cache: reused on the same scope, rebuilt on a changed scope or parameter, and a kill during the build leaves no entry (`stamped_build`);
- `saturated` on a fixture whose prefilter is forced to the limit; `capped` and the sixth-hit fixture (a qualifying hit sixth among raw hits is an edge);
- an older revision without the new layers reads as before, and the layer list says they are absent.

## 7. Phases

| Phase | What | Done when |
|---|---|---|
| P0 | **Measurements and pins, with no new code and no download into a cache.** <ul><li>Pfam's current release; Pfam 39.0 downloaded into the session scratchpad (a few hundred MB, temporary), and `pfam` timed with pyhmmer on 5,000 distinct in-scope proteins of em_261116 in both orientations. The orientation rule (§4) applied.</li><li>`protein_homology`'s search timed on 20,000 proteins, its recall against `--exhaustive-search` on 2,000 queries, and the saturated fraction at `--max-seqs` 1,000 / 4,000.</li><li>eggNOG 5.0.2's URLs, sizes (by `HEAD`), checksums where published, and licence.</li></ul> Projections to 188,319 and 1.38M proteins, recorded in §10 of the atlas plan. | the numbers recorded; the orientation chosen by its rule; the PI's answers to §10 |
| P1 | The engine contracts (§2): provider resolution, provenance, auxiliary files, the summary hook, databases of several files, and the clean-room harness on the existing annotators (legacy homology, disorder) | §2's tests; the full suite with SwissProt's identity keys unchanged |
| P2 | Homology by target, and `migrate-homology`; `4c5f5f40…` migrated (a copy; the old store left in place) | §3's tests; the migrated stores publish em_261116's homology columns equal to the current revision's, apart from the display label |
| P3 | `pfam`: the database, the pressed models, the annotator, `compete`, its summary | §4's tests |
| P4 | `eggnog`: the install script, the `ToolSpec`, the data fetch (after approval), the batch size, the batch-independence test, the annotator, its summary | §5's tests, and batch independence passed (or P4 stopped for the PI) |
| P5 | `same_protein`, `protein_homology` | §6's tests |
| P6 | em_261116 at ≥ 2 reads: the release gates, then the report and the sensitivity experiment (§8); the root and `sequencing` CLAUDE.md, the atlas plan's status | every gate passed; the report in §10 of the atlas plan |

Each phase lands as one or more commits. Shared infrastructure (the database spec, the summary hook, provenance, provider resolution) may land in a commit of its own ahead of the adapter that first uses it. The suite and `ruff check .` pass at every commit.

## 8. P6: release gates, report, experiment

**Release gates.** Each blocks publication of the em_261116 revision until fixed:
1. Every annotator ran with no failed batch left after one retry. Scope: the 188,319 distinct proteins of clusters with ≥ 2 reads.
2. Every in-scope (protein, feature set) has a terminal state, and every state count adds up to the scope.
3. The new revision opens with the atlas reader, its `CURRENT` names it, and its feature table's schema equals the declared columns.
4. Homology's columns equal the previous revision's for every in-scope cluster, apart from the display label (the migration, end to end).
5. The clean room (§2.2) on copies of the real stores publishes a feature table equal to the published one.

**Report** (exploratory; nothing here blocks publication). Every rate gives its denominator in distinct proteins and in clusters, and counts what is missing rather than dropping it:
- wall time and peak memory per annotator;
- coverage: proteins with a Pfam domain; with an eggNOG seed; with each function namespace;
- agreement:
  - eggNOG's `preferred_name` against the gene name (`GN=`) of homology's best SwissProt hit, case-insensitive, over proteins with both;
  - Pfam's families against eggNOG's `Pfam_name` terms, as a shared name, over proteins with both;
- `pfam_architecture` before and after competition (the proteins it changes);
- `protein_homology`: components against the vote's genes (the layer does not read them), with the saturated and capped counts;
- the projection to 1.38M proteins.

**The sensitivity experiment**, as decided on 2026-12-09:
- **Sample:** a seeded sample of 5,000 of the 72,290 distinct in-scope proteins with no SwissProt hit. The seed and the denominator are recorded.
- **Acceptance**, the same in every arm: e-value ≤ 1e-3 and the coverages homology reports, against SwissProt 2026_04.
- **Arms:** mmseqs2 at `-s 7.5` (the baseline), mmseqs2 `--exhaustive-search`, and DIAMOND `--ultra-sensitive`. DIAMOND is installed into a tool environment for this experiment only, not eggNOG-mapper's (2.0.15 is behind the current release).
- **Decisions:**
  - If exhaustive mmseqs2 recovers ≥ 2 % of the sample, homology's default sensitivity is raised.
  - DIAMOND is adopted only if it recovers ≥ 2 % that neither mmseqs2 arm finds; otherwise it is dropped from the program.
- **A decision to change a default is follow-up work:** recorded in the atlas plan, done in a later PR, never by rebuilding the revision P6 publishes.

## 9. What a later annotator needs

A signal-peptide or topology predictor, TMbed, or a predictor of our own is one class:
- feature sets on the existing `regions` and `scalars` shapes;
- an identity of content;
- optionally a summary (§2.4).

Registered, it publishes through the same stage with no manifest field, no shape version and no change to the export.

## 10. For the PI

1. **`protein_homology`'s thresholds:** e ≤ 1e-5, coverage ≥ 0.8 of both sequences and `--max-seqs` 4,000 (proposed; P0's recall may change the last). *P0: recall 0.952 at both 1,000 and 4,000 (§13), but 720 of 2,000 queries saturate at 1,000 and none at 4,000, so 4,000 is kept: the report's guarantee then covers every protein. Taken as proposed.* A looser coverage joins domain-sharing proteins, a different and much larger graph; if wanted, that would be a second layer.
2. **eggNOG's 50 GB** in `~/.constellation/databases/` (ext4, about 890 GB free), rather than on a data drive. Needed before P4 fetches. *Answered 2026-12-12: the databases cache; fetched (§13).*
3. **pyhmmer as a dependency:** in `environment.yml`'s pip block and in `pyproject.toml` (a new `annotation` extra, which also takes metapredict, currently undeclared there too). A pip wheel, MIT, no torch. *Taken as proposed.*
4. **Annotator names** `homology.swissprot` / `homology.proteome`, with `homology` kept as the CLI shorthand and as the reader of old stores (§2.1). *Taken as proposed.*

## 11. Risks

- **Pfam at scale.** hmmscan holds all 53,275 optimized profiles in memory (3.4 GB measured) and may be slow at 1.38M proteins; P0's rule picks the orientation on measured numbers.
- **eggNOG's data host.** It has been slow and has moved before; the fetch is resumable only as a whole archive. P0 records the URLs, and a failed fetch leaves nothing behind (`stamped_build`).
- **DIAMOND's batch dependence** is unmeasured. A result-level instability stops P4 (§5).
- **`protein_homology` is approximate.** Its recall is measured and published with it; the all-against-all search grows with the square of family sizes, and P0 times it before P5 runs it on the whole scope.
- **Migration soundness** rests on mmseqs treating each query and target independently; §3's fresh-run comparison checks it on real rows.

## 12. Revision 1's review (Codex, 2026-12-11)

| Finding | Answer |
|---|---|
| 1. `--max-seqs` is a prefilter limit, so the graph is not complete | the graph is approximate; `saturated` and `capped` reported; recall measured against exhaustive search (§6) |
| 2. Migration not idempotent (`commit` refuses a batch id first) | the logical snapshot, new batch ids, conflicts reported and never applied, source equivalence only; nine tests (§3) |
| 3. Store-only publication had undeclared dependencies | what publication assumes; auxiliary files; tool-dependent layers only when asked; the clean room (§2.2, §2.4) |
| 4. The summary hook was under-specified | the full contract: declaration, context, dependencies, nulls, versioning, failure, tests (§2.4) |
| 5. A label from the export's arguments could mislabel a store | provenance in the store; a reference verified by hash or refused; publication without one (§2.3) |
| 6. Shorthand and legacy reader could give duplicate feature sets | one provider per set, resolved before any work, six rules and a table (§2.1) |
| 7. The database change was larger than described | the compatibility checklist and its tests (§2.5) |
| 8. P0 needed data P3 fetched | P0 downloads nothing into a cache; eggNOG is fetched and measured in P4, after approval (§7) |
| 9. The installer would write where it promised not to | a distinct path, a marker, refusal of anything it did not make, never a removal (§5) |
| 10. Batch-independence policy too narrow | field-level against result-level instability; the latter stops the adapter (§5) |
| 11. Layer tests missing | the acceptance list (§6) |
| 12. P6 mixed gates and reporting | five release gates, a report with denominators, defaults changed only in follow-up (§8) |
| Consistency | the atlas plan's status line, dependency table and decision 1 updated; both packaging files named; the GA sentence rewritten; commits per phase relaxed |

## 13. P0 measurements (ext4, this 12-core workstation, 2026-12-11)

**Pfam 39.0 through pyhmmer 0.12.3,** 5,000 distinct in-scope proteins of em_261116, 8 threads:

| | first pass | second pass | domains |
|---|---|---|---|
| hmmsearch (`Z` pinned, `c_evalue` recomputed) | 102.5 s | 106.1 s | 5,531 |
| hmmscan (profiles loaded once, 14.0 s) | 274.5 s | 274.9 s | 5,531 |

Every persisted field equal between the two; hmmsearch adopted (§4). About 21 ms a protein, so 188,319 proteins take about 65 min and 1.38M about 8 h (hmmscan: 2.9 h and 21 h).

**`protein_homology`'s search,** mmseqs2 20.ae60e, 20,000 distinct in-scope proteins against themselves at the defaults (e ≤ 1e-5, coverage ≥ 0.8 both ways, `-s 7.5`): the prefilter took 1 min 46 s at 1.0 GB. Recall against `--exhaustive-search` on a seeded 2,000 of them as queries: 1,019 of 1,070 qualifying pairs (0.952), the same at `--max-seqs` 1,000 and 4,000 and the same for unsaturated proteins alone; 22 pairs were found that the exhaustive search did not report. Saturated queries: 720 at 1,000, none at 4,000. Projected with the square of the protein count: about 2.6 h for 188,319 proteins; at 1.38M about 137 h, so the whole atlas needs another approach before this layer is built on it.

**eggNOG 5.0.2:** the URLs, sizes and licence are in §5.

**eggNOG-mapper 2.1.15, installed by the script (P4, without eggNOG 5's data):** `doctor` reports it at 2.1.15 with DIAMOND 2.0.15. Against upstream's test databases (tag v2.1.15, commit `74cec656…`, SHA-256s equal to the survey's), the annotator with its own settings gives rows and states equal to the survey's captured run on upstream's two test queries, and the fixture's and those queries' 16 distinct proteins give identical rows and states in one batch and each alone. The batch size and the 500-protein test against eggNOG 5 waited on the data (§10, question 2, answered 2026-12-12: the databases cache).

**eggNOG 5.0.2 fetched (2026-12-12):** `constellation databases fetch eggnog` took 48 min at 0.66 GB, and the archives' sizes equal P0's (their SHA-256s are in `meta.toml`). Unpacked, `eggnog.db` is 41.4 GB and `eggnog_proteins.dmnd` 9.3 GB, 50.9 GB in all; emapper reports the installed data as 5.0.2.

**DIAMOND's memory:** at its default block (2.0, 4 index chunks), 20 proteins took this 19 GB machine below 1.5 GB available, and the run was stopped. The settings now pin `--block_size 0.5 --index_chunks 4` (in the identity), at which the largest process peaked at 1.9 GB.

**Batch independence (§5), passed:** 500 em_261116 proteins (the first 500 of P0's seeded 5,000), in one batch and in five of 100: identical scalars (5,463 rows), terms (48,965) and states. 392 have a seed ortholog, and 379 transferred functions.

**Per-run cost:** about 2,050 s a run whatever it holds (100 proteins: 2,038–2,078 s; 500: 2,168 s; 20: 375 s, all seeded in DIAMOND's first round, so the later rounds had nothing to search). Each of `--dmnd_iterate`'s sensitivity rounds reads the whole database. One batch of 5,000 took 2,302 s (3,140 seeded, 3,038 with functions; largest process 1.9 GB), so a run costs about 2,150 s plus about 0.03 s a protein. §5's rule (that cost under 10 % of a batch) would need about 650,000 proteins a batch, so it cannot be met at P6's scope. The batch size is 200,000 instead (`Eggnog.BATCH_SIZE`): P6's 188,319 proteins in one run of about 2.2 h (the fixed cost 28 % of it), and 1.38M in seven of about 2.3 h (about 16 h in all), a kill losing at most one.

**The homology migration (P2):** `4c5f5f40…` copied into `homology.swissprot` `9531c5b9…` (hit 173,621, no_hit 94,669) and `homology.proteome` `7afb876a…` (hit 177,718, no_hit 90,572), the same counts as the source, which was left in place. On 300 proteins run afresh against each target, the rows equal the migrated ones (821 and 823 rows).

## 14. The implementation's review (Codex, 2026-12-12)

Each finding was reproduced before it was fixed, and each has a test that fails on the code before.

| Finding | Answer |
|---|---|
| P1-1. A missing or cut eggNOG output was read as no hits | both files need their column header and the `## N queries scanned` trailer, and N must equal the batch's seeded queries in both; names must be the batch's, with no duplicates, and every annotated query must be seeded (`EmapperOutputError`); otherwise the batch is `failed` and retried, while a valid empty output is `no_hit` |
| P1-2. A missing or cut mmseqs output made a layer entry | every query's self-hit and one `pref_stats` row per query are required (mmseqs keeps a self-hit at any e-value), and names must be `p<i>` in range (`LayerSearchError`); no entry is written |
| P1-3. Each feature set of a multi-set annotator read its store again | one store per annotator in a run; snapshots and summaries are keyed by the store's path, not its object |
| P2-1. `migrate --report` could overwrite a file | an existing path or symlink, or one inside the cache, is refused before anything is migrated; the report is linked into place, never replaced |
| P2-2. `databases index` offered mmseqs for eggNOG | each database declares the tools that index it (`indexers`); eggNOG has none, and any other tool is refused |
| P2-3. eggNOG's integrity was only what it hashed at fetch | the three archives pinned on first use (eggNOG publishes no checksums), checked before unpacking; the unpacked set validated (files, `eggnog.db` version, taxa table, DIAMOND magic number); `databases list --verify` says whether the archives were checked against a pin |
| P2-4. A changed auxiliary file of the same size passed | its SHA-256 checked on first use in a process (`Store.verify_auxiliary` for all) |
| P2-5. An incomplete layer entry passed preflight | an entry is checked against its record (files present and readable, schema, row counts); a damaged one is refused, never used or searched over |
| P2-6. Recall measured at one setting was attached to others | the measured parameters and mmseqs version are fixed in code; the report's `recall_benchmark` appears only for the same ones |
| P2-7. A damaged release blocked a healthy one | `open_database` opens only the release asked for, or the latest; `databases list` marks a damaged release instead of stopping |
| Lower priority | help text names Pfam, eggNOG and the layers; `summary_reader` no longer hides an identity its registered class cannot read (an annotator that is not registered still has no summary); the installer refuses a `current` that is not its link; the migration's conflict report is built by a join; the feature table no longer filters a set's rows when its summary replaces them |

## 15. P6 on em_261116 (2026-12-12 and 13)

**Scope:** clusters of ≥ 2 reads: 282,535, of which 275,299 carry a protein; 188,319 distinct proteins. Homology and disorder were already in the cache (PR2); Pfam, eggNOG and the `protein_homology` search were run here, one at a time, 8 threads each. The measurements and the report are in the atlas plan's §10, "PR3a P6 measurements".

**Release gates, all passed before publication:**
1. No failed batch in any of the five stores (Pfam, eggNOG, both homology targets, disorder).
2. Every in-scope (protein, feature set) terminal, each state count adding up to 188,319.
3. Tried first on a copy of the atlas (all stores and the layer entry from the cache): the revision opens, `CURRENT` names it, and its 99 columns are the 75 declared plus each set's state and reason, with the declared types.
4. Homology's 22 columns equal revision `20261209T222752Z-d049dd06`'s for all 282,535 in-scope clusters.
5. The clean room, on a second copy, published from copies of the five stores and the layer entry, with no tool resolvable (an empty `PATH`, `HOME` and databases root, no `CONSTELLATION_*`, pyhmmer and metapredict unimportable, and the repository's `third_party/` hidden, where eggNOG-mapper is installed; the clean-room test now hides it too). Its feature table equals the trial's on all 84 store-published columns, and its `protein_homology`, `same_protein`, `equivalent` and `shared_reads` layers equal the trial's edge for edge.

Then the real atlas: revision `20261213T041850Z-d92d43ea`, `CURRENT` repointed, the two earlier revisions kept. Gates 3 and 4 hold on it, and its feature table equals the trial's in every column, `read_vote` included.

**Found on the way, and fixed:**
- **Publication's memory.** Publishing took 6:50 at 16.8 GB on this 19 GB machine (PR2's took 1:05 at 6.0 GB). A profile put the peak in eggNOG's summary, which made every result row a Python dict (14.7M GO terms): 207 s and 16.7 GB on its own. It is now computed by Arrow joins and group-bys (`Eggnog.feature_summary`): 30 s at 6.8 GB on the real store, identical in every column of all 188,319 rows. Publication from the stores now takes 1:46 at 9.5 GB, with a feature table equal to the published one. What remains is each store's raw rows held for the build (eggNOG's add 3.1 GB at this scope), which at 1.38M proteins would not fit: the summaries are to be computed batch by batch before the whole atlas is published (follow-up).
- **`databases fetch` on a dropped connection** printed a traceback; it now says the download failed and that nothing was installed (exit 1). EBI refused or cut Pfam's download three times; a retry every 10 minutes fetched it on its second try (19:25 at 0.76 GB). The failed builds' `.39.0.building-*` directories are left in place, as `stamped_build` leaves any build it does not own.

**The sensitivity experiment:** 5,000 of the 72,290 proteins with no SwissProt hit (seed 20261212), SwissProt 2026_04, e ≤ 1e-3 in every arm. The baseline (`-s 7.5`) recovered none, as it should on a sample of its own misses; `--exhaustive-search` recovered 6 (0.12 %), DIAMOND 2.2.9 `--ultra-sensitive` 6, of which 5 (0.10 %) neither mmseqs2 arm found. Both are far below the 2 % rules: homology's default sensitivity stays, and DIAMOND is dropped from the program.

## 16. The PR's second review (Codex, 2026-12-13)

A second pass over §14's answers found two inadequate and one partial, plus one GitHub finding still open; each was reproduced, and each fix has tests that fail on the code before.

| Finding | Answer |
|---|---|
| P1-2 again. An `aln.tsv` cut after its last self-hit passed | mmseqs counts each query's lines in the alignment database itself (`result2stats linecount`, `mmseqs2_run.write_line_counts`), and `aln.tsv` must hold exactly those counts; a counts table that is not one row per protein fails too |
| P2-5 again. An entry missing a count, or whose readable tables disagreed with its record, passed preflight | one contract for the cache and its readers, `Entry.tables()`, which the preflight and publication both read through: every record field present and typed, the version and parameters valid, the proteins distinct and in key order with the record's digest, counts and flags consistent with each other and with the record, hits in range, never a self-hit, distinct pairs in order, as many per protein as its qualifying count allows, and each one accepted by the parameters. The published em_261116 entry passes it, in 0.4 s |
| P2-7 again. A malformed `meta.toml` stopped the listing | anything wrong with an install's metadata (not TOML, a key missing, a structure malformed, or a name and release other than its directory's) is a `DatabaseError` naming it: listed as damaged, refused when opened |
| GitHub. A relative eggNOG database path failed | paths given as `Path` are made absolute before emapper changes directory (`run_emapper`, and the batch's own work directory and data path) |
| Homology states (cross-cutting) | `homology.swissprot` and `homology.proteome` hold their output to mmseqs's own counts the same way, so an incomplete output fails the batch (retried next run) instead of becoming terminal `no_hit` states; the stores' identities are unchanged |
| Migration report (cross-cutting) | `source_covered` (every source pair is in the destination) is now apart from `source_equivalent` (covered and no conflict), which coverage alone had been called |
