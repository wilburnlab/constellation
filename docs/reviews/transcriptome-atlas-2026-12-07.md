# Transcriptome atlas: review of PR1 (#121) and of the plan, before PR2

**Status:** 2026-12-07. The PI approved the fixes as PR1.1, a PR of its own; nothing here is fixed yet. The fixes and the revised PR2 are in [docs/plans/transcriptome-atlas.md](../plans/transcriptome-atlas.md) (§6 "PR1.1" and §7).

**Why now.** Development resumes after a system failure. The machine was reformatted; any partial PR2 work is gone (a fresh clone of `main` at `2c4d8ad`, no PR2 branch on the remote). The `constellation` env was rebuilt (`environment.yml` + `[viz]`); the 128 atlas, viz-transcriptome and evidence tests pass on it. em_261116's ext4 copy is gone; the run, its demux, its align and the mouse reference survive on `/mnt/e/Davis/JT_MoUse_Testes_2026-04/Nov2026/` (128, 209, 14 and 2 GB).

**How.** Four independent reviews of PR1's code, by area (the reader and store; the support builder; evidence, tables, FASTA and publication; the viz server and client), each given the code and the plan but not a conclusion, then a review of the plan against the code PR2 builds on. Most findings were reproduced on copies of the `tests/_atlas_fixtures.atlas_run` fixture (scripts kept in the session's scratch directory, not in the repository); the rest were traced through the code. Each says which. Codex's seven findings (plan §9) were not re-reported.

**Verdict.** What the atlas stores is right: membership, the walk, the placement judgement and the reconstruction hold against concrete inputs, the output is byte-identical at 1 and 3 workers, and wire v2 matches the client. The defects are around it: four ways to delete data the atlas did not make or should keep, evidence mapped to the wrong columns near a node's ends, a rebuild that can drop samples, completion records that a kill leaves unreadable, and a browser that can show one run's cluster under another's id. The plan's PR2 has three structural gaps (§3).

---

## 1. PR1: defects

Numbered by area: **D** deletes data, **W** wrong data, **R** robustness, **V** viewer, **S** the reader and store.

### D. Deleting what should be kept (data-safety commandment)

**D1. `--prune` can remove every revision, the current one included.** `atlas/revisions.py:133` (`prune`), called at `cli/__main__.py:4717`. *Reproduced.*
- It keeps only `current_revision()`, and removes everything else when that is `None`: `CURRENT` missing (a kill between the rename into `revisions/` and the repoint, on a first build), or `CURRENT` a dangling symlink — `current_revision` then does not fall back to `CURRENT.txt`, which may name a good revision.
- The same happens when `CURRENT` was copied as a directory or a plain file. That is what `shutil.copytree` does by default, and also `rsync` without `-l` and Windows Explorer. In a copied atlas, prune removed r1, r2 and r3 (*reproduced*).
- `current_revision` does not validate the name it reads, so `.` and `..` pass its `is_dir()` check.
- In text-file mode, a stale `CURRENT` symlink whose unlink fails is passed over (`except OSError: pass`, `revisions.py:114`). Readers prefer the symlink, so a prune would then remove the revision just published. *Plausible.*
- It removes any directory under `revisions/` without checking it holds an atlas manifest of this run.
- The CLI calls it after `build_atlas` has released the lock, so it races another build's publication; it prints a count, not the names.
- Fix: refuse unless `CURRENT` resolves (either pointer, and both agree when both exist); remove only directories whose manifest is `transcriptome_atlas` of the same run; prune inside the lock; list what goes.

**D2. `build_support` removes directories its caller passed.** `em/atlas_build.py:966` (`reduce_blocks`: `shutil.rmtree(out_dir)` on any existing `out_dir`), `:1348` (`shutil.rmtree(work)` on the caller's `work_dir` when `keep_work=False`, the default). *Reproduced*: a `work_dir` holding a file, and an `out_dir` holding a file, were both removed.
- `build_support` is public (`__all__`), and notebooks are a stated audience: `build_support(run, run / "atlas")` destroys the atlas. `build_atlas` is safe only because it passes fresh subdirectories.
- Fix: build into a directory the builder creates and marks, and remove only that; refuse an `out_dir` that is neither empty nor a support store.

**D3. An atlas directory is not tied to its run.** `em/atlas.py::_build_locked`. *Traced.*
- Nothing compares the current revision's run with the run being built. `--output-dir` naming another run's atlas repoints its `CURRENT` to this run, and `--prune` then removes the other run's revisions — which cannot be rebuilt once that run's rounds or corpus are gone, the case the atlas exists for.
- Fix: refuse, unless forced, when the current manifest's run identity (corpus digest, `clusters.parquet` sha256) differs.

**D4. `link_tree` can write through a published file.** `atlas/revisions.py:158`: any `OSError` from `os.link` falls back to `shutil.copy2`, including `EEXIST`; `copy2` opens an existing destination for writing, and a destination hard-linked into a published revision is rewritten in place. *Reproduced with a constructed link*; no current caller pre-creates a destination, so latent.
- `SupportStoreWriter` (`atlas/store.py:83`) has the same hazard. It opens its files with `OSFile(…, "wb")`, which truncates in place, so a directory that ever held links would be written through.
- Fix:
  - fall back only on `EXDEV` / `EPERM` / `EMLINK` / `ENOTSUP`, and never open an existing path;
  - the writer writes to a temporary file and renames it.

### W. Wrong data

**W1. The evidence fallback maps columns near a node's ends to the wrong place.** `em/atlas_evidence.py:79` (`col_map`, edlib global) and `map_evidence` (`:139–171`, the `aligned` and `replay+aligned` mappings). *Reproduced.*
- Unit-cost global alignment of a consensus that covers part of its template spreads matches into the overhangs: with a template of 800 + 1,200 + 900 nt and the middle 1,200 as consensus, about 470 template columns per trial were mapped wrongly (about 210 outside the node mapped, 210 inside it not). Through `map_evidence`, column 590 (outside the node) went to consensus column 158, 610 to 164 instead of 10, and an arc lost its 5′ end; all carried `mapped` or `outside`. A 40-nt extension on one side (`replay+aligned`) put 9–18 end columns wrong.
- These are the coverage-route and boundary candidates, at the columns where nodes differ. On em_261116: 425 `aligned` and 739 `replay+aligned` clusters.
- Fix: the E-step's anchored aligner (`realign.align_finalist`: infix, anchor-trimmed, ends re-extended), shorter into longer. And where a replay matched nodes and membership and differed only in floats beyond `FLOAT_RTOL` (263 templates on em_261116, the OSC libm), use its exact frame-to-consensus mapping instead of any alignment (plan §9 already noted this).

**W2. A rebuild can drop samples, or take the wrong ones.** `em/atlas.py:441–455, 563, 579`. *Reproduced.*
- When the demux directory is not found (moved, archived; em_261116 records an OSC path), `samples` leaves the stage keys, `held != keys`, and a new revision is published without `samples/` while every other stage is linked — under `--verify all` too. `--prune` then removed the only revision that had samples.
- An explicit `--demux-dir` without `samples/` silently falls back to the manifest's path.
- The EM handler does not resolve `--demux-dir` (`cli/__main__.py:4251`), so a relative `manifest.demux_dir` is resolved against the atlas command's working directory: run from elsewhere it picked up a different `demux/samples`.
- Fix: when samples cannot be found and `CURRENT` holds a samples stage, carry it (or refuse); resolve a relative path against the run; an explicit `--demux-dir` without `samples/` is an error; the EM handler records an absolute path.

**W3. `evidence_templates` reads stale shards.** `em/atlas_evidence.py:221` globs `mstep/columns/*.parquet` rather than the round's recorded shards (`round_io.round_mstep_shards`, the rule every other reader follows since 2026-11-14). *Reproduced*: a shard left by an attempt with more units gave cluster 3 an empty evidence row, `evidence_status='replay'` instead of `none`, and a replay.

**W4. The support key does not identify the corpus file it reads.** `em/atlas_build.py:1166` keys the corpus by the digest round r's `params.json` recorded (`read_id`, `sequence`, `window_start`); the builder also reads `sample_id` and `dorado_quality` (the floor under `--p-floor-quality-scale`). *Reproduced*: a rewritten row's sample and quality were served as "up to date". Low: the EM does not rewrite its corpus. Fix: `input_identity` of `reads.arrow` in the key.

**W5. A verified replay stores recomputed floats, not the round's.** `em/atlas_evidence.py:543, 556`: the replay's values (within `FLOAT_RTOL`) are stored, its drift note is dropped (`[]` passed as the warnings list), and `replay_verified=True` with `mapping='aligned'` is possible (missing haplotype, or no internals), against the schema's comment. *Traced.*

### R. Robustness

**R1. A completion record cut short blocks `--resume` for good.** `stages/<name>.json` (`em/atlas.py:680`), `prep.json` (`em/atlas_build.py:1285`) and the `sort_assignments` stamp (`em/atlas_evidence.py:452–462`, written after the output's rename) are written in place; their readers do not catch `JSONDecodeError`. *Reproduced.* Every later `--resume` dies with a traceback, and the way out, a run without `--resume`, removes the finished stages and the aligned blocks (about 30 min). Fix: write through a temporary file and `os.replace`; an unreadable record is absent.

**R2. A kill between the rename and the repoint orphans a finished revision.** `atlas/revisions.py:121` (`publish`). *Reproduced.* The revision is complete but unpublished, is not a donor (donors are `.building-*` only), so the next build rebuilds what the old `CURRENT` lacks beside it, and a prune removes it. A `CURRENT` that is a real directory, as a copied atlas has, does the same on every build: `point_current`'s `os.replace` raises `EISDIR`, but only after `publish` has moved the revision into `revisions/`. Fix: refuse, or set aside, a `CURRENT` that is not a symlink before anything is renamed; and at the start of a build, adopt a revision newer than `CURRENT` whose stage keys match (publish it, or use it as a donor).

**R3. Reuse from `CURRENT` does not check the stage's files exist.** `em/atlas.py:595, 654`; `finished_in` checks donors only. A stage directory removed by hand is recorded as reused, and the atlas reports itself up to date from then on. *Traced.*

**R4. Errors the CLI does not map.** `cli/__main__.py:4652–4719`: only `LockHeld` and `AtlasBuildError` are; `ReplayError` and `StaleShardsError` (from `_targets` / `index_round`), `PermissionError` (a read-only `--output-dir`), `FileExistsError` end in tracebacks, and a prune failure aborts after "atlas built" was printed. The FASTA sink (`em/atlas.py:385–429`): a bgzip that dies raises `BrokenPipeError`, not `AtlasBuildError`; `nt.close()` raising leaves the protein bgzip running; bgzip's stderr is discarded. *Traced.*

**R5. Work is never cleaned up.** Neither the up-to-date path nor `--prune` removes `.work/` (about 3 GB at em_261116's scale) or a `.building-*` an interrupted build left. In one-worker mode `_HANDLES` (`em/atlas_build.py:816`) keeps the removed work files mapped (`facts.arrow (deleted)` in `/proc/self/maps`), so their disk is not reclaimed in a long-lived process. *Reproduced.*

**R6. Smaller.** A block stamp is checked for its key and file sizes, not its row counts or its `lo` / `hi` (C4 says counts); the final verification catches damaged departures but not damaged scalar columns. `verify_store` samples with seed 0, so `--verify N` always checks the same N clusters. The round is `last_round` (the latest `_SUCCESS`), not `cluster_nodes.round`, so a run whose later round finished and whose final stage did not fails with a misleading message (loudly). *Traced or reproduced.*

**R7. Scale (not a defect at 9.4M reads).** Whole-run `string` columns with int32 offsets — `read_id` through `chunked_take` → `concat_arrays` in `member_facts` (`em/atlas_build.py:377`), the two sorts in `_check_pairs`, the unsorted branch of `write_consensus` — overflow near 2 GiB of read ids (about 55–60M members), against C5's `large_*` rule; membership recovery, the facts and the pair check are whole-run in the parent (4.5 GB at 9.4M). *Plausible, not run.*

### V. The browser

**V1. The atlas is served without checking it still matches its run.** `viz/modalities/transcriptome/endpoints.py:246, 299`, `session.py:263`. With a store, the list, detail and search read the atlas, Inspect included, while Inspect's support replays the run as it is now. A run finalized again after its atlas was published shows the atlas's cluster N in the list and replays the new run's cluster N — another transcript under one id. *Traced.* Fix: compare the manifest's recorded inputs with the run's files when the session is described (and cheaply per request, as `run_revision` does); on a mismatch drop `store` with a warning, or have Inspect read the run's own index.

**V2. Cluster state carries across runs.** `TranscriptomeBrowser.ts`: `selectRun` does not reset `shownCluster` (so Explore opens the previous run's cluster id in the new run), the hash records `cluster` and `ws` but no run (a reload opens that id in `runs[0]`), and `opts.initial` is applied on every run switch. *Traced.* Fix: reset on switch, `run=<key>` in the hash, consume `initial` once.

**V3. A revision opened under another directory name loses its tables.** `cache.py:291` (`revision_dir_named`) compares the pinned directory's *name* with the revision the client sends, which is the manifest's. A revision copied out as `my_atlas` serves its summary and then 404s all six tables. *Traced.* Fix: compare with the pinned revision's manifest revision.

**V4. Every placed read of em_261116 looks admitted.** `support_data.ts:21` defines `EXTENT_UNJUDGED` and nothing reads it: no flag, legend entry or count. em_261116 predates the extent rule, so every placed read carries it, and Explore presents all of them as judged at their extent. *Traced.* Also: the legend says "identity to the template" for a column that, from the store, is identity to the cluster's consensus; `flagNote` prints float32 values to 3 decimals, so a read refused at 0.96996 reads "(0.970 < 0.970)".

**V5. `CURRENT` is resolved once only for the tables.** C4 says readers resolve once; the list pages, the detail and the support summary each resolve it, so paging across a publication can skip or repeat rows and a detail can come from revision N+1 beside support from N. Fix: return the revision with each page and detail and accept it as a pin, as the tables do.

**V6. Smaller.** The `Atlas.index` race (S2) gives a 500 on a concurrent first touch. `_cluster_support` maps only `AtlasError`, so `StoreError`, a `KeyError` from the range lookup and a `FileNotFoundError` from a pruned revision are 500s, and the client drops the server's `detail`. Capabilities are frozen at session open (a run opened before its first atlas never gains `store`). `kind="atlas"` given a run directory reports a store and 404s every request. Superseded revisions' handles (each holding a ~400 MB index) stay cached; the protein-substring search reads the whole column per request and NodePicker does not abort the request it superseded. The C6 label is not on the SVG export (Explore and Inspect exports of one cluster get one title); the atlas-only sorts are not offered in NodePicker. *Traced or plausible.*

### Reader and store

This review ran while the env was being rebuilt, so it loaded the atlas modules alone through a shim (stub schema registration, no torch) and reproduced each finding with a script. The findings are confirmed against the code below.

**S1. `open_atlas` does not resolve its path** (C4). `atlas/read.py:104`. *Reproduced.*
- Given a revision through a link (`atlas/CURRENT`), it returns `Atlas(p)` on the unresolved path.
- The manifest and the store are read at open. The index, sequences, samples, evidence and `feature_quant` are read lazily through `CURRENT/…`.
- After a publication, one handle reported revision r1 and returned r2's samples and index beside r1's store.
- The viz is not affected (`_load_source` resolves). Notebooks are.
- Fix: resolve in `open_atlas` (or in `Atlas.__init__`).

**S2. `Atlas.index` sets `_index` before `_ids`.** `atlas/read.py:81`. *Reproduced, 30 of 30 runs.*
- A concurrent `row()` calls `np.searchsorted(None, …)` and gets a `ValueError`, which is not an `AtlasError`.
- The viz shares one handle per revision and runs the list and the detail in threads, so the first requests after a source opens can be 500s.
- Fix: build both locally, then assign `_ids` first, or lock.

**S3. `reads_by_id` takes from the memory-mapped, multi-chunk `reads.arrow`** (C5). `atlas/read.py:572`. *Reproduced.*
- Taking 2 rows from a 10-chunk, 256 MB file raised RSS from 70 to 534 MB. One-row slices, concatenated, stayed at 149 MB.
- At em_261116's 1.5 GB `reads.arrow`, one lookup needs about 3 GB.
- A bare string argument is iterated by character.
- Fix: take one-row slices and concatenate, and wrap a `str` in a list.

**S4. A store is opened on its format alone** (C3 at read time). `atlas/store.py:306`. *Reproduced.*
- The stamp records counts and byte sizes (`store.py:200`), and nothing reads them back.
- A valid 3-row `departures.arrow` in place of the stamped 8 opened without complaint, and 3 of 4 reads were reconstructed wrong, silently.
- A partial copy or a hand-repaired file passes the same way.
- Fix, at open:
  - check `n_reads`, `n_clusters`, `n_departures` and `n_insertions`;
  - check that the offsets have `n_reads + 1` rows and end at the two counts;
  - optionally check the byte sizes.

**S5. `cluster_of_row` has no bounds.** `atlas/store.py:388`. *Reproduced.* `-1` and `n_reads + k` both return the last cluster. Fix: `KeyError` outside `[0, n_reads)`.

**S6. `export_bam` is not the lossless view it is described as.** `atlas/read.py:575–679`. *Reproduced.*
- **Case.** A lower-case read base is recorded as `X` against an upper-case consensus, but BAM's 4-bit sequence stores it upper case. The CIGAR then calls a mismatch over equal bases, and the case is lost.
- **MAPQ** is 0 for every read, which many tools treat as unmapped or filter out (255, "unavailable", is the SAM spec's value).
- **An insertion-only placed read** is given `nI`, which consumes no reference, an invalid mapped record.
- **Missing `window_start`.** `query_name` is `id:None` for a read without one.
- **Digest.** `export_bam` and `atlas_columns` skip the consensus digest check that `_consensus` makes.
- **Errors.** A cluster missing from the sequences or the store raises `KeyError`, not `AtlasError`.
- Fix:
  - compare case-insensitively for `=` / `X`, and say the export keeps no case;
  - MAPQ 255;
  - such a read unmapped, with its bits;
  - the read id alone when there is no window;
  - the digest check everywhere a consensus is read.

The reader review also extends three findings above. A `CURRENT` that is not a symlink extends **D1**. The store writer's truncation extends **D4**. `point_current` refusing after the rename extends **R2**.

---

## 2. PR1: divergences from the contracts

- **C3.** At read time, a store is trusted on its format alone (S4).
- **C4.** `open_atlas` does not resolve `CURRENT` once (S1). Invalidation is tested for four of the inputs the table lists (an assignment shard's mtime, `cluster_nodes`' bytes, `end_tolerance` in `final_params`, `feature_quant`); none for the evidence's inputs, the corpus, `node_membership`, `mstep/reads`, `round.json`, the ErrorModel, `clusters.parquet`, `cluster_membership.parquet`, `cluster_edges`, samples or FASTA. Failure injection is missing for a kill during the reduction, between an evidence unit's result and its stamp, between `sort_assignments`' output and its stamp, and inside `publish` (the existing test replaces `publish` whole).
- **C5.** `reads_by_id` takes from a multi-chunk memory-mapped column (S3).
- **C6.**
  - Provenance (round, template, mapping method) is per cluster, not per record.
  - Arc rows carry frame columns but no template columns.
  - `boundary_mass`, `boundary_expected` and `budget_kept` are dropped from the column rows.
  - `atlas_support` keeps only evidence columns whose status is `mapped` (`read.py:388`). Insertion and outside columns, and the arcs that touch them, disappear with no count in `meta`.
- **Flags.** `--no-evidence` / `--no-fasta` on an existing atlas publish a revision without those stages: they mean "drop", not "do not build".
- **Keys.** FASTA is keyed on the tables key, so a version bump of support or evidence rebuilds it (93 s) though it reads only sequences; the tables key has no samples digest (harmless: tables never reads samples).
- **§6 Verification.** Not tested: a fold (the fixture folds nothing; recovery of `ROLE_FOLDED` was checked by hand on an edited copy and works), injected mutations recovered, `n_match` / `aln_len` / edit distance against an independent oracle on a built store (only on synthetic `AlignedReads`; the stored `score` recomputed from the store matched 112 of 112 by hand), departures agreeing with replay at equal edit distance, a multi-round id space (the fixture runs one round), what `build_support` deletes, prune, the copy fallback, the evidence fallback on a node covering part of its template, the CLI's error paths; in the viz, a pinned or renamed revision, a stale atlas, a concurrent first touch, Inspect on a run with an atlas, a revision swap beyond the summary; in vitest, a store-shaped wire (clips, unplaced reads, the failure bits, absorbed and folded roles, `large_binary` insertions — the fixture builds `Binary`) and run switching. Tests that cannot fail:
  - `test_columns_use_the_m_steps_context_rule` feeds the store's own major and minor alleles to `context_eps`.
  - The `export_bam` test's corpus is upper-case ACGT only.
  - The revision tests copy with `copytree(symlinks=True)`, which hides the copied-`CURRENT` case.
  - Nothing exercises `open_atlas` through `CURRENT`, `cluster_of_row` out of range, or an arc marked `below_linkage`.
  - The viz import-boundary check is a runtime probe, with no static check of `read.py`'s function-level imports.

## 3. The plan, against the code PR2 builds on

**P1. `annotation.store.export(atlas)` breaks the module's own import rule.** §2 says `constellation.annotation` imports only `core`, `thirdparty` and `catalog`; the revision machinery is `sequencing/transcriptome/atlas/revisions.py`, and an export must also read the atlas's index to project sequence-keyed results onto clusters. `revisions.py` is pure standard library and nothing in it is about transcripts. Fix: move it to `core.revisions`; keep `constellation.annotation` sequence-keyed and atlas-agnostic; put the export and the cluster-keyed annotators in `sequencing/transcriptome/annotate/` (the plan already puts the read vote there). `sequencing` importing a top-level peer has precedent (`sequencing.reference.fetch` imports `catalog`). Add `annotation` to the root DAG and an import-boundary test.

**P2. No revision can hold a stage `build_atlas` does not know.** `_build_locked` compares and links only `STAGE_PATHS` (support, evidence, tables, fasta, samples). A revision an annotation export makes would lose its `annotation/`, `features/` and `layers/` the next time `transcriptome atlas` rebuilds any stage — silently, and `--prune` would then remove the last revision that had them. Fix: a stage record names its own paths and the keys it depends on; a new revision carries every stage of `CURRENT` it does not rebuild whose dependencies still hold, and drops the others by name; one function makes a revision from `CURRENT` plus new stages, under the atlas lock (`core.revisions.derive`).

**P3. The atlas cannot project `shared_reads` on its own.** The runner-up is a round-r template; its clusters are that template's M-step nodes, wherever they ended. The index keeps each cluster's own node (`parent_template_id`, `node_template_id`) and only counts the nodes it absorbed or folded; an absorbed node's parent template is not in `cluster_nodes.parquet` either. So a runner-up whose child was absorbed into another parent's survivor projects onto nothing. And "unmeasured runner-ups told apart from absent ones" needs `runner_up_measured`, which the manifest does not record. Fix: `tables/nodes.parquet` — every last-round node (node and parent template ids, haplotype, reads, the cluster it ended in, own / absorbed / folded), which `recover_membership` already walks — and an `estep` block in the manifest (aligner, `runner_up_measured`).

**P4. `core.stages.stamped_build` does not exist.** The databases cache is specified as built through it. Either PR2 adds it (build into a temporary directory, stamp, rename) or the plan names `is_done` / `mark_done`.

**P5. `not_in_scope` is not a state of a cache shared across runs.** C7 lists five states per (entity, feature set), but `--min-reads` is a property of one atlas, and the sequence-keyed cache is shared by every run. The cache holds four states (`hit`, `no_hit`, `refused`, `failed`); `not_in_scope` is added when an export projects the cache onto one atlas's clusters.

**P6. The shared cache's concurrency is unspecified.** Two annotations of overlapping proteins (two runs) compute the same ids; batches committed by rename then hold duplicates. The plan should fix: a commit filters ids already terminal under `core.locks`; readers take the union with terminal over `failed`; a `compact` under the lock merges batches; the identity's database checksum is the one recorded at fetch, never rehashed (eggNOG is 45 GB).

**P7. The read vote's demux check by path proves little.** em_261116's and align_261116's manifests both name `/fs/ess/PAS2254/.../demux_261116` — equal, and neither exists here. A path says where a demux was, not what it held. What decides whether a read vote is valid is the join itself: report the atlas reads found in the align, the windows agreeing and ambiguous, and the unmatched, and refuse below a stated fraction; a path mismatch is a warning.

**P8. The cache key's sequence must be pinned.** Annotation is keyed on `content_id` + `seq_digest`; the index's `protein_content_id` is `content_id(protein)` of the node's protein as written, and is null where `cluster_node_map` fails (older runs). The engine should compute keys from the sequence with that recipe, test equality with the index's ids, and say what a tool is given (a terminal `*`, lower case).

**P9. "The organism's RefSeq proteome" has no source.** The EM manifest's `reference_handle` is null for de novo runs. It comes from `--reference`, or from the align directory's manifest (`mus_musculus@refseq-GCF_000001635.27` for align_261116), whose install keeps a sha256 of `protein.faa` since PR0.

**P10. Scope.** PR2 as written is nine phases: the engine, a cache, a databases cache with its own CLI, four tools surveyed, four annotators, layers, sample metadata, a verb and a column picker in the browser. The sample metadata (D8) and the Explore column picker belong with PR4, which builds server-side filter and sort anyway; DIAMOND is not in the env and mmseqs2 covers homology.

**P11. Housekeeping.** The plan's status line still says "Nothing is built yet". Real-data checks need em_261116 back on ext4: the atlas reads the corpus, the last round and the top-level tables, not all 128 GB; the read vote needs align's `gene_assignments/` and manifest; the samples need demux's `samples/`.

## 4. Checked and sound

- **Membership.** The index's node order equals the final stage's (`read_round_nodes` / `in_node_order`), so ids line up with `cluster_nodes`; own, absorbed and folded nodes map correctly; duplicate nodes or reads are refused; a run without `cluster_nodes.parquet` gives identical store rows through the derived map; the count and pair checks are independent of `build_cluster_tables`.
- **C1.** Everything keys on `read_row`; `window_start` comes from the corpus (null in an old one); the read index breaks ties by row.
- **C3 at the byte level.** A fuzz of 3,000 random walks checked `rebuild_window` and `reconstruct`. It covered IUPAC bases, lower case, clips, indels at column 0 and at the end, consecutive indels, kind-3 reads, zero-length unplaced reads, and stores spanning two batches. `cluster_cigars` agreed with an independent oracle in every case.
- **The read lookups.**
  - `rows_of_read` is right for duplicate, prefix (`ab` / `abc`), absent and empty ids across chunks.
  - `cluster_range` gives `KeyError` for negative, absent and huge ids.
  - `column_counts` and `columns` match replay's definitions, with `eps` from the recorded ErrorModel plus `eps_floor`.
  - `find_in_atlas` guards its parsing.
  - Offsets are int64 and insertions `large_binary`.
- **The walk and reconstruction.** `=` / `X` / `M` compared byte by byte (IUPAC and lower case kept), `D` stored as gap departures, `I` before its column, clips handled; score-trimming makes every CIGAR start and end on `=`; the per-read rebuild check runs before any write.
- **The judgement.** `judge_placement` is called as `align_to_survivor` calls it, under the same floors and tolerance; `EXTENT_UNJUDGED` where the run had no tolerance.
- **The reduction.** Contiguous cluster ranges per bucket, a giant cluster alone; each bucket combined before `take`, sorted by `(cluster_id, read_row)`, the writer enforcing order. Support and evidence byte-identical at 1 and 3 workers.
- **Keys and publication.** The support key covers the shards, the cluster tables, the records, the rules, the aligner, the format and `BUILD_VERSION` (but W4); evidence's includes support's; tables' covers both and the four run files. The lock is held through publication; the rename and symlink swap and the `CURRENT.txt` fallback are atomic; revision ids are unique; no build step writes into a linked file.
- **Evidence.** `sort_assignments` reproduces the M-step's row order; no torch in the forked replay; `col_map`'s I/D orientation matches edlib's.
- **Tables.** The plan's columns; the ORF call copied as recorded; content ids equal `content_id(consensus)`, a rebuilt cluster included; `protein_content_id` and `protein_digest` describe the same protein (both from the post-rebuild nodes).
- **The viz.** The revision regex refuses traversal; `source=replay` never serves the store and `auto` never replays a cluster with an atlas; store requests for another node or space are 422; a replay without a run is a clean 404; `STORE_SUPPORT` is keyed by the resolved revision; `SingleFlight` releases on exception and cancellation; huge, negative and > 2^53 ids are 404s; wire v2 (allele codes, placement bits, roles, kind-0 insertions in the matrix) matches the client; `DOMAIN_IMPORTS` matches the code.
- **P1's refactors** (`context_eps`, `judge_placement`, `verify_result`, the `RoundIndex` cache, the bisection in `read_rows_for_ids`, `mstep_read_record`) are equivalent to what they replaced.
