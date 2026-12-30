> **Note (2026-12-30).** This is the analysis that the [review process](../development/review.md) and the
> [coding rules](../development/coding-rules.md) R1–R14 grew out of, kept as written. Its per-finding ledger is now
> rows `#136`–`#141` and `plan:ladder-evidence` of [`findings-ledger.tsv`](../development/findings-ledger.tsv). The
> `/tmp` and `/var/tmp` paths below were scratch on the machine where it was written, and no longer exist
> there. The probe scripts were archived outside the repo; R13's check is now
> [`scripts/review/fails_before.py`](../../scripts/review/fails_before.py).

# What Codex keeps finding in the ladder-evidence stack, and how to find it first

Corpus: all 15 review files listed in the brief, plus the 8 fuller versions (the duplicates `reA` = a3r, `a3audit` = a3s and `ladrev.McwZ` = d8r were counted once). **248 distinct findings: 72 High, 120 Medium, 56 Low**, across 15 Codex runs on six branches and one plan.

The full per-finding ledger (branch, round, severity, origin, category, probe, description) is `/tmp/claude-1000/s/500178241247/scratchpad/review/codex-findings-table.md`, machine-readable as `/tmp/claude-1000/s/500178241247/scratchpad/review/analysis/findings.tsv`. Ids are `<review>.<Codex id>`, e.g. `r15c.H7`.

## 1. Frequencies

### By root cause and severity

| Family | Category | All | H | M | L |
|---|---|---:|---:|---:|---:|
| **Boundary hygiene (66, 27 %)** | VAL: validation missing at a public boundary | 39 | 3 | 28 | 8 |
| | UNK: an unknown silently becomes a value | 14 | 6 | 8 | 0 |
| | GUARD: a guard on one entry point, bypassed on another | 13 | 2 | 9 | 2 |
| **Identity and provenance (56, 23 %)** | ID: identity lost in a transform or a join | 20 | 7 | 9 | 4 |
| | KEY: a stage or cache key misses an input, or is not canonical | 15 | 5 | 4 | 6 |
| | STALE: stale or mutable data reused | 11 | 8 | 2 | 1 |
| | MIX: populations mixed | 10 | 6 | 3 | 1 |
| **One definition, two implementations** | DUAL | 27 | **14** | 8 | 5 |
| **Scale** | SCALE: whole-dataset materialisation, quadratic or repeated whole-plan work | 28 | 7 | 19 | 2 |
| **Science** | SCI: a scientific or statistical model is unsound | 21 | 9 | 12 | 0 |
| **Mechanics** | NUM: numerical determinism and precision | 10 | 4 | 2 | 4 |
| | LOGIC: a plain edge-case logic error | 10 | 0 | 8 | 2 |
| | ENV: paths, work directories, pickling to workers | 4 | 1 | 3 | 0 |
| **Tests and documents** | TEST: a test passes on wrong code | 19 | 0 | 4 | 15 |
| | DOC: an overclaim in a document | 7 | 0 | 1 | 6 |

**Most High findings are in identity/provenance (26) and DUAL (14).** Boundary hygiene is the largest family, but its findings are mostly Medium.

### By round, and whether the previous fix caused them

| Branch | Rounds (findings) | Origin of findings after the first round |
|---|---|---|
| §1.5 sweep | r15 23 → r15c 20 → r15d 14 | r15c: 11 F, 7 P, 2 N. r15d: 10 F, 3 P, 1 N |
| §1.3 envelope | f13 15 → f13r 15 | 8 F, 7 P, 0 N |
| §2 candidates | s2 16 → s2r 13 → s2s 11 | s2r: 4 F, 7 P, 2 N. s2s: 5 F, 5 P, 1 N |
| PR A scorer | a3 25 → a3r 18 → a3s 14 | a3r: 8 F, 7 P, 3 N. a3s: 6 F, 4 P, 4 N |
| PR B fit | d8 21 → d8r 9 (partial review) | 3 F, 6 P |
| PR C competition | c10 16 | — |
| §3.6 plan | d3 18 | — |

Origin: **F** = a new defect in code written to fix the previous round; **P** = a partial fix, the same class surviving on an adjacent input (other entry point, layout, interval end, deserialiser); **N** = independent.

**Yes, later rounds mostly find defects the previous fixes introduced.** Of the 114 findings in rounds with a recorded predecessor, **55 (48 %) are new defects in fix code, 46 (40 %) are incomplete fixes and only 13 (11 %) are independent**; among Highs, 32 of 33. Round counts fall slowly (§1.5: 23 → 20 → 14) because each fix adds code nearly as fast as it closes findings: r15c.H7 (a layout split "new in 27f82fb") and r15d.H17 (a gather regressing from 7.9 to 69 MB) were both created by fixes. Fix-origin findings cluster in SCALE (11), NUM, STALE and DUAL (5 each); partial fixes are mostly VAL (15), where the fix rejected only the reproduced value.

**"Defects introduced by merges" is not supported:** no finding was caused by a merge (f13r only advises reconciling two `__post_init__` methods at integration), so I dropped the category.

### By the probe that found them

| Probe | Findings | H | What it is |
|---|---:|---:|---|
| Adversarial inputs (A) | 114 | 29 | NaN, null, bool, 2.5, −1, dtype max + 1, empty, alternate entry point |
| Independent oracle (O) | 47 | 21 | Hand or SciPy derivation, pilot replay |
| Scale probe (S) | 34 | 7 | tracemalloc or visit counts as N doubles |
| Layout/worker/partition parity (P) | 16 | 5 | Forced fan-out, shuffled files, chunk sizes |
| Mutation or fails-before audit (M) | 13 | 0 | New tests on the parent; fix monkeypatched out |
| Cross-version or resume (R) | 9 | 5 | Old build resumed by HEAD; old reader |
| Injected interleaving (I) | 6 | 5 | Inputs rewritten between hash and use |
| Contract reading (C) | 9 | 0 | Code against the plan or an invariant |

R and I are rare, but **10 of their 15 findings are High**, and each costs about 10 minutes: always run them.

## 2. Root-cause categories, with examples

**VAL: validation missing at a public boundary (39).**
- r15.M6: shadow `cap` unbounded, cast to int16 only on the disk path, so 33,000 becomes −32,536.
- s2r.M13: `DecoySet(…, 0.5)` silently merges into set 0, and charge 2.9 becomes 2.
- a3s.E: fold `True`, `1.5` and `−1.1` silently become 1, 1 and pooled.

The same holes recur over three rounds (s2.L4 → s2r.M13 → s2s.M19), because each fix rejected only the reproduced value.

**GUARD: a guard on one entry point, bypassed on another (13).**
- f13.M2 → f13r.M6: the memory guard was added to the method, but the exported `fragment_envelope_rows` still bypasses it.
- a3.M6 → a3r.7 → a3s.D: the validator lives in the reducers, and `ladder_cells` bypasses it twice.
- a3.H1: the analyzer refusal sits inside the offset-lookup branch only.
- r15d.M21: the memory budget is dropped at a kernel's fallback.

**UNK: an unknown silently becomes a value (14).**
- r15c.H8: no precursor anchor gives purity 0 with `complete=True`.
- f13.H1: a zero-width batch gives 0 where NaN is expected.
- d8.H9: an empty histogram gives κ = exp(−6), the solver's lower bracket.
- d8.H6: an empty supply bin gives π = 0.98.
- c10.M8: NaN evidence is ranked first.

**DUAL: one definition, two implementations (27, 14 High).** This category was not among your candidates, and it is the largest source of Highs.
- r15.H3, r15.H4, r15c.H10 and r15d.M20: the numerator and denominator of the same ratio use different masks or channels.
- r15c.H7: the constructor and the deserialiser build different envelopes.
- d8.H2: the EM fits with one chance model and returns another.
- a3r.10: the fitting preset and the scoring wrapper disagree on g.
- a3.H2: a home-made ProForma parser instead of `parse_proforma`.

**KEY: a key misses an input, or is not canonical (15).**
- a3.H4: the target set, the acquisition, the effective offset and `per_ion` are absent from the stage key.
- s2s.H8: the family fingerprint omits the vocabulary.
- r15.H1: `run_identity` uses file sizes, not contents.
- a3r.15 and a3s.K: `0` versus `0.0`, and `0.0` versus `−0.0`, give different keys.
- d8.L2: `("a","bc")` and `("ab","c")` collide because the digest has no length framing.

**STALE: stale or mutable data reused (11, 8 High).**
- s2r.H4 and s2s.H7: the fixes changed the output but not the layout key, so `--resume` restores the old defects.
- f13r.H4: saved plans mix old and new chemistry.
- r15c.H12, r15d.H15 and r15d.H16: a size/mtime identity cache, defeated by an mmap rewrite.
- a3r.6 and a3s.B: mutable arrays and dicts sit behind a cached parameter key, and a pickle round-trip makes them writable again.

**ID: identity lost in a transform or a join (20).**
- c10.H1: pass 2 renumbers queries.
- a3.H5: a decoy is lost because rows group by the local query number.
- a3r.1: the projection drops sequence and charge.
- d8.H5: one physical point counts as 100 anchors because the key includes the query.
- s2.H1: an equivalence key is built from a non-normalised residue.

**MIX: populations mixed (10).**
- a3r.3 and a3s.A: a pooled fit, or an older feature version, wins a held-out score.
- d8.H1, d8r.1 and d8r.2: one fold's or run's numbers change another's.
- s2s.M14: `concat_tables` keeps only the first fingerprint.
- c10.M3: a duplicate pruned in both partitions inflates the counts.

**SCALE: unbounded or repeated work (28).**
- d8.H7, c10.H2 and d8r.3: `SweepResult.table()` or `pa.concat_tables` between stages, which breaks invariant 3.
- r15.H5, r15c.H14 and r15d.H17: Cartesian products made before filtering.
- r15.M4, a3.M9, f13r.M7 and r15d.M22: `np.diff` over the whole plan inside a per-chunk loop.

**NUM: numerical determinism and precision (10).**
- f13r.H5: a batched matmul makes masses depend on the compile chunk size, by up to 20 Th.
- d8.H8: the order of files flips a null hit and κ.
- r15c.H11: an iterative inverse misses an inclusive bound by 1.9e−12 Th.
- c10.L1: a null sentinel of INT64_MAX collides with a valid id.

**SCI: an unsound scientific or statistical model (21).**
- f13.H2 and f13r.M2: physically impossible isotope evidence passes the gate.
- f13.H3: selenium's isotope zero is at the wrong mass.
- s2r.H6: transitive family closure.
- d8.H4 and d8r.4: an ECM/GEM that does not ascend.
- a3s.I: the nearest-null error density.

**TEST: a test passes on wrong code (19).**
- r15.M11: the ledger was never populated, so the test was vacuous.
- a3.M12 and c10.L1: the oracle imports production constants.
- a3s.H: a numerator swap passes all 102 tests.
- r15.L2 and a3.M13: "layout" tests that never fan out.

Every audit qualified the author's "each new test fails before" claim. In r15c, 16 of 48 failures were missing APIs. In s2r, 5 of 42 tests passed before. In s2s, 6 of 39 passed and 5 failed only on missing symbols.

**DOC (7).** "Every finding has a failing test" (r15c.L20, a3s.N). Unconditional off-mode byte equality (s2r.L10). A margin said to be recoverable when it is not (c10.M5).

**LOGIC and ENV (14).** Interval unions (r15c.M15, r15d.M18); `np.convolve(mode="same")` with a long kernel (d8.M1); a relative path that breaks only in workers (r15d.M17); a work directory inside the input tree (d8.M9 → d8r.8).

## 3. Coding rules

`[mech]` marks a rule that can be enforced mechanically, with a sketch.

**R1. Validate once, in shared helpers, before any cast, clamp or allocation.** Every `__post_init__`, `from_dict`, `from_tables` and CLI parser uses a new `core.validate` (`integral(x, lo, hi)` rejecting bool and non-integral floats, with bounds taken from the Arrow storage type; `finite`, `positive`, `probability`, `nonempty`, `paired_nullable`). A nullable column is filled row by row from its documented default, or refused. `[mech]` A `hostile_values` fixture (NaN, ±inf, −0.0, None, True, 2.5, −1, 0, dtype max + 1, an empty table, a mixed-null column) is fed to every field of every public settings class and every column of every `from_tables`; each must raise or round-trip exactly. A grep lint refuses `int(`, `.astype(np.int8|int16)` and `np.clip` on inputs outside `core.validate`. Covers VAL and most of UNK (about 50 findings).

**R2. A guard lives in the lowest exported function whose invariant it protects.** Methods, reducers and wrappers call it, never the reverse. No early return precedes validation, and a budget passes through every fallback. `[mech]` An entry-point matrix: for each guard's message, every public callable reaching the guarded computation (from `__all__`) must raise on the same bad input.

**R3. Unknown is explicit.** An unmeasurable quantity is null with a reason, never 0, NaN or a sentinel. A solver whose target is unreachable returns `unsupported`, never its bracket end. Integer columns use Arrow nulls, never in-band sentinels. `[mech]` A lint for `INT64_MAX`, `nan_to_num`, `fillna` and `-1` sentinels; a shared bracket-solver wrapper returning `(value, status)`.

**R4. One definition, one function.** Numerator and denominator, fit and score, constructor and deserialiser, pure API and sweep each call one shared function; a ratio's two sides take the same mask object. ProForma is parsed only by `parse_proforma`, and constants come only from `core.chem`. `[mech]` (1) A round-trip test for every plan, settings and library class: `from_tables(x.to_tables())` equals `x` and a fresh compile, field by field (catches r15c.H7, f13.M8, f13r.H4). (2) A lint for float literals matching core constants and for regexes over ProForma. (3) A "fit reproduces score" test on every path, including fallback and borrowing.

**R5. A stage key is the digest of one canonical spec object, and the computation receives only that object.** `canonical()` sorts, length-frames, maps −0.0 to 0.0, unifies int and float, and spells out defaults. Data enters by content digest, never by path, size or mtime. A fingerprint digests the full mapping it certifies. `[mech]` (1) Key-sensitivity fixture: perturbing each field or input changes the key exactly when the output changes; no-op perturbations (row order, −0.0, int/float) leave it alone. (2) An attribute-access spy asserting every setting read during computation is in the key.

**R6. Any change to what a stage writes bumps its version in the same commit, and reuse is refused on a mismatch.** Resume compares key and version. Readers check the stored schema version before casting. A required new feature writes a marker old readers reject. Mutable inputs are hashed once per operation in the parent, and workers get the digest or an immutable snapshot that stays immutable after unpickling. `[mech]` `tests/golden/stages.json` holds `{stage: (version, output_digest)}` on a fixed fixture; the test fails when the digest changes and the version does not. A resume test builds at the merge base (`git worktree`) and resumes with HEAD.

**R7. A table crossing a stage boundary carries its producer's identity columns.** These are acquisition, global query and target id, content ids, pass, role, decoy set, fold, feature version, parameter key and the physical point key `(run, level, scan, point_index)`. Filters preserve global ids (`plan.take`), and joins use the full declared key. Equivalence keys come from parsed, normalised forms. `[mech]` Schemas declare `identity_columns` and `KEY`, and a test asserts every producer emits them non-null. A `checked_join(left, right, key=Schema.KEY)` refuses partial keys and non-unique right sides, and a lint requires its use.

**R8. A combining reduction groups by, or refuses to mix, every population dimension, and verifies partition disjointness before pruning.** A fold's arrays are shaped only from its own strata. `[mech]` A population-invariance helper: add another fold's, acquisition's, mode's or partition's rows, and the first group's output must stay bit-identical (template: d8.H1, d8r.1–2).

**R9. Bound the work.** Package code never calls `SweepResult.table()`, `pa.concat_tables` or `to_pylist` on stage data outside terminal exports. Per-chunk code indexes only active rows (`offsets[q+1] − offsets[q]`). An expansion is budgeted on its size before filtering. `[mech]` A grep lint with an allow-list; `assert_scales(f, sizes, metric)`, which fails when doubling N grows the tracemalloc peak or a visit counter more than about 2.5×; a "fixed batch, growing plan" test for each reducer.

**R10. Reductions are order-independent.** Sort by the logical key before accumulating floats. No batched matmul for values compared across compiles. One boundary predicate per comparison. Inputs are cast to float64 at the boundary. `[mech]` A permutation fixture: shuffled rows, reversed files, chunk 1 versus `None`, workers 1 versus 2, all giving a byte-identical output digest.

**R11. Every new model quantity has a written definition and an independent oracle.** The oracle imports nothing from production and covers a degenerate case. Physical possibility is checked before something counts as evidence. EM ascent is checked on adversarial support (weak runs, empty bins). `[mech]` A partial lint: `tests/oracles/` imports only the public API under test.

**R12. Make the environment safe.** Paths are made absolute when created. Each operation gets a unique work directory, which discovery excludes. Callables are never sent to workers. `[mech]` A fixture that runs disk tests with `workers=2` after a `chdir`.

**R13. "Fails before" is proven by machine.** A script overlays the new tests on the parent and classifies each result as an assertion failure, a missing API or a pass. Monkeypatching each fix out must turn an assertion red. Layout tests assert that fan-out happened. `[mech]` `scripts/fails-before.sh` and `scripts/mutate-fix.py`, prototyped in `scratchpad/review/failsbefore/` and `mut_test.py`.

**R14. No unconditional claim without the command and counts behind it.** This covers "bounded", "exact", "byte-identical" and "every test fails before". Generate the decision-log table from R13's output.

## 4. Pre-review checklist and reviewer prompt

The checklist is ordered by expected yield (findings and Highs per hour in this corpus). Probe scripts Codex left behind are reusable templates, but they sit in `/tmp` and `/var/tmp`. **They will not survive a reboot. Copy them into a tracked `scripts/review/` directory.**

1. **Attack each fix's neighbours (101 of 114 later-round findings).** For every fix since the last review, try the other entry points, the deserialiser, the other layout, the other interval end, the other MS level, supplied versus derived values, mixed-null and all-null columns, and the empty or zero-width batch. *Needs* the previous review and the fix diff; 20–40 min.
2. **Hostile inputs at every public boundary (114 findings, 29 High).** NaN, ±inf, −0.0, null in some rows, bool, 2.5, −1, 0, dtype max + 1 and empty, on every new field, column and entry point. Template: `/var/tmp/ladder-codex/a3audit/audit.py`, `nulls.py`. 20 min with R1's fixture.
3. **Two-implementations audit (27 findings, 14 High).** List every quantity computed in two places and diff the definitions. Run round trips (compiled versus `from_tables`, wrapper versus direct reducer, fit versus score), and compare numerator with denominator on gaps, edges and corrected axes. 30 min.
4. **Independent science oracle (47 findings, 21 High).** Hand or SciPy calculations with no production imports, on unusual chemistry (Se, Br, 34S, Cys→Dha, I/L, global 13C, INFO tags). Check physical possibility, EM ascent, and the fit's likelihood against the scorer's. Templates: `/tmp/f13rev/independent.py`, `/tmp/ladfit.qgD6/stat.py`. 30–60 min; give this to the strongest reviewer.
5. **Scale probes (34 findings).** Hold active work fixed while the plan grows (1, 10k, 100k queries). Double N on crowded inputs (shared m/z, one point claimed by many queries, gaps). Grep `.table(`, `concat_tables` and whole-array `np.diff(`. Templates: `/var/tmp/ladder-codex/r15d-1798223878607/memory.py`, `/tmp/a3review.kjlLEx/perf.py`. 5 min per probe.
6. **Key completeness and canonicality (15).** Changing any input changes the key; no-op changes (order, −0.0, int/float) do not. 15 min.
7. **Cross-version resume and old reader (9 findings, 5 High).** Build at the merge base with `git worktree add`, resume with HEAD, compare with a fresh build, and read HEAD's output with the old reader. Template: `/var/tmp/ladder-codex/s2check.npz3/stale.py`. 10–15 min.
8. **Mutable-input interleavings (6, 5 High).** Rewrite inputs between key and use (through an mmap, mtime restored), and mutate and pickle a returned snapshot. Template: `/var/tmp/ladder-codex/r15d-1798223878607/check.py`, `mixed.py`. 15 min.
9. **Layout, worker and partition parity on an adversarial fixture (16).** Force 6 shards, 2 or more units, spill (`memory_rows=1`), workers 1 and 2 and precursor-major; shuffle files; set chunk size to 1; assert the fan-out happened. Template: `layout.py` in the r15d directory (1,365 rows across five paths). 1–5 min per run.
10. **Population invariance (10, 6 High).** Add another fold, acquisition, mode or partition, and check that unaffected outputs are bitwise identical. *Template:* `/tmp/ladfit.qgD6/defaults.py`. *Time:* 15 min.
11. **Fails-before and mutation audit (13 findings, plus every DOC claim).** Overlay the new tests on the parent and classify the failures. Monkeypatch each fix out. *Time:* about 10 min; the selected suites run 480–570 s.
12. **Invariants.** Imports, invariant 3, `require_scans` for temporal operations, and no pandas.

### Reviewer prompt (for each Claude reviewer)

> You are an adversarial reviewer of Constellation. Read `CLAUDE.md` and `constellation/massspec/CLAUDE.md` first. You are given a diff, the previous review's findings, and a focus (below). Your job is to produce **reproduced failures**, not opinions. For each finding give file:line, a script under `/tmp/claude-…/scratchpad/review/<pr>/` that runs with `/home/dbwilburn/miniforge3/envs/constellation/bin/python` from the worktree root (confirm `constellation.__file__`), observed versus expected values, severity, and a fix.
>
> This codebase's recurring defects, in order of yield:
> 1. a fix that covers the reproduced input but not its neighbours: other entry point, deserialiser, layout, interval end, MS level, mixed-null column, empty batch;
> 2. boundary validation: NaN, inf, −0.0, null, bool, non-integral float, out-of-storage-range, empty;
> 3. one quantity implemented in two places that disagree;
> 4. unknown becoming 0, NaN, a sentinel or a solver's bracket end;
> 5. identity dropped or re-derived from position, or a join on too few keys;
> 6. stage keys missing an input or not canonical, and outputs changed without a version bump;
> 7. populations (folds, feature versions, acquisitions, partitions) combined;
> 8. whole-dataset or per-chunk whole-plan work;
> 9. order- or chunk-dependent floating point;
> 10. tests that pass on wrong code.
>
> Run your focus's checklist probes. Verify every "fails before", "bounded", "exact" or "identical" claim. Do not modify tracked files. Mark unreproduced findings unconfirmed. End with the findings table and every probe you ran, including those that found nothing.

## 5. Process recommendation

**Use three Claude reviewers per PR-sized change, run in parallel. Give each the code, the plan and the previous findings, never the author's conclusions.**

| Reviewer | Focus | Checklist items | Categories it targets (share of Codex findings) |
|---|---|---|---|
| 1. Boundaries and identity | Hostile inputs, entry-point matrix, keys, resume, interleavings, population invariance | 1, 2, 6, 7, 8, 10 | VAL, GUARD, UNK, KEY, STALE, ID, MIX (49 %) |
| 2. Science and definitions | Independent oracles, two-implementation audit, numerics, EM and likelihood | 3, 4, plus numeric boundaries | DUAL, SCI, NUM (23 %) |
| 3. Execution and evidence | Scale probes, forced-layout and permutation parity, fails-before and mutation audit, invariants | 5, 9, 11, 12 | SCALE, ENV, LOGIC, TEST, DOC (27 %) |

**On a fix-only round,** all three run item 1 against the fix diff first, and reviewer 3 runs R13's fails-before script. That is where 89 % of later-round findings came from, and it is cheap because the previous reproductions already exist.

**When to use Codex:**
- **Plan reviews:** keep Codex. d3 found 18 findings before any code existed, and 8 were High.
- **First implementation review:** use Codex once, *after* the Claude pass is clean. It is the independent read, and in this corpus it was strongest on SCI and DUAL.
- **Fix-only rounds:** do not use Codex. Use the Claude pass, R13's fails-before table and rerunning Codex's own probe scripts, which reproduce its earlier findings without a new Codex session.
- **Final sign-off:** use Codex only when the PR changes a scientific model, a stage key or the on-disk layout, or when a Claude fix round found a High. This would cut the observed 2–3 Codex runs per branch to 1–1.5.

**How to judge whether the Claude pass is working.** Keep `findings.tsv` as a running ledger. For every Codex finding, record its category, whether a checklist item covers it, and whether the Claude pass ran that item. Then track:

1. **Escape rate by category:** the share of Codex findings in categories the checklist covers that the Claude pass missed. Target below 25 % after three PRs. A high escape rate in one category means the probe or prompt for it is weak.
2. **Codex first-round yield:** currently 15–25 findings, with 2–9 Highs. Target at most 8, with at most 1 High.
3. **Fix-origin share of Codex findings** in any round Codex still runs: currently 89 %. Target below 30 %, meaning neighbour-attack and fails-before work.
4. **Rounds to approval:** currently 2–3+ with none approved. Target 1 Codex round plus at most 1 sign-off.
5. **Claude false-positive rate:** the share of Claude findings refuted on reproduction. If it rises above about 20 %, tighten the requirement to supply a script for each finding.

Review the ledger after every two PRs. Promote any probe that caught a Codex-only finding twice into a pytest fixture under R1–R13. That is the route by which rules replace reviews.
