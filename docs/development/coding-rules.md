# Coding rules

These rules come from defects that reviews found, not from taste. Each one names the root-cause category
it prevents (the categories are defined in [review.md](review.md#categories)), the evidence for it, and
how it is checked. They apply to the whole package: `core`, every domain module, `viz` and the CLI.

The rules are the *parameters* of our development process and are expected to change. A review that
finds a defect a rule should have prevented strengthens that rule's check. A defect class with no rule
gets a new one when it is seen in two different changes, or once at High with an obvious general form,
and only after checking that no existing rule can be widened to cover it. A rule that has caught
nothing across the reviews that covered it is a candidate for removal. New and removed rules are
approved by the PI. [review.md](review.md) describes that loop; [findings-ledger.tsv](findings-ledger.tsv)
and [review-runs.tsv](review-runs.tsv) are its record.

**Check status** says how a rule is enforced today:
- *mechanical*: a test, lint or script fails when the rule is broken;
- *review*: a reviewer's checklist item, until a mechanical check exists;
- *proposed*: a mechanical check is sketched but not built.

The goal is that every rule ends up mechanical.

Evidence counts are from the first ledger: 248 findings in Codex's reviews of the ladder-evidence stack,
2026-12 ([analysis](../reviews/ladder-evidence-findings-2026-12-25.md)). Rules first written for one
module are stated here in the general form.

---

## R1. Validate once, in a shared helper, before any cast, clamp or allocation

*Prevents VAL (and the boundary half of UNK, R3). Evidence: 39 findings. Example: a cap of 33,000 cast to int16 on the disk path
only, giving −32,536. A fold of `True`, `1.5` or `−1.1` silently became 1, 1 and "pooled".*

- Every `__post_init__`, `from_dict` / `from_tables` / deserializer and CLI parser validates its
  inputs, and refuses bad ones, before it casts or clamps them.
- Integers reject `bool` and non-integral floats, and their bounds come from the storage type they will
  be written as.
- Floats say whether NaN and ±inf are allowed. A nullable column is filled row by row from its
  documented default, or refused; never filled from the first row's value.
- A fix for a validation finding validates the *class* of input, not the reproduced value.
  The same hole survived three rounds when each fix rejected only the value in the last report.

*Check:* partly mechanical. [`core.validate`](../../constellation/core/validate.py) exists, with
`integral(name, value, *, lo, hi)`, `finite`, `integral_array` and `probability_array`, and the ladder and
NMR code use it. Proposed: extend it (`nonempty`, bounds from an Arrow storage type) and use it in every
module, plus a `hostile_values` pytest fixture (NaN, ±inf, −0.0, None, True, 2.5, −1, 0,
dtype max + 1, an empty table, a column with some nulls) fed to every field of every public settings
class and every column of every `from_tables`; each must raise or round-trip exactly.

## R2. A guard lives in the lowest exported function whose invariant it protects

*Prevents GUARD. Evidence: 13. Example: a memory guard added to a method while the exported function
that does the work still bypassed it, and the same for a validator that lived only in the reducers.*

- Methods, reducers, wrappers and CLI handlers call the guarded function; the guard is never only in
  the caller.
- No early return comes before validation: an empty input must not skip a refusal.
- A budget (memory, rows, time) is passed through every fallback path.

*Check:* review. Proposed: an entry-point matrix. For each guard's error message, every public
callable that reaches the guarded computation raises on the same bad input.

## R3. Unknown is explicit

*Prevents UNK. Evidence: 14, 6 High. Example: an empty histogram fitted to κ = exp(−6), the solver's
lower bracket. No precursor anchor gave purity 0 with `complete=True`. NaN evidence ranked first. Widened
2026-12-31 (#127): three guards let an unknown through, one of which stamped noise as the TMS reference
where the noise estimate was 0 or NaN, and arPLS could stop at `max_iter` without a word.*

- A quantity that cannot be measured is null with a reason, never 0, NaN or a sentinel standing in
  for a value.
- A solver whose target is unreachable reports `unsupported`; it never returns its bracket end.
- A guard is written so that an unknown value fails it: `if not snr >= min_snr: refuse`, never
  `if snr < min_snr: refuse`, which NaN passes. It is not skipped because its threshold or scale is 0,
  NaN or null.
- A scale that could not be seen (a robust noise of 0, where most of a row is one value) is handled once,
  in the accessor that returns it, so that every user gets the same answer. It may neither pass everything
  nor refuse everything. (Found 2026-12-31: dividing by it made round-off a peak; refusing it, the first
  fix, lost every peak of a trace that is mostly zeros; and a third user of it had neither fix.) The
  accessor also states the least number of values the estimate needs. Below it the scale is unknown, not
  0: the median deviation of two values is 0 whatever they are, and a floor under it made a score of 1e12.
- An iterative fit that stops at its limit before it has settled says so, by a status or a warning.
- Integer columns use Arrow nulls, never in-band sentinels such as `INT64_MAX` or `-1`. The project's
  `-1.0` "not observed" sentinel in older float fields is the exception, and is not extended.

*Check:* proposed. A lint for `nan_to_num`, `fill_null`/`fillna` on inputs, and new integer
sentinels. A shared bracket-solver wrapper returning `(value, status)`. A guard's tests include NaN, 0 and
null for the value it judges and for its scale; an iterative fit's include one that hits its limit.

## R4. One definition, one function

*Prevents DUAL. Evidence: 27 findings, 14 of them High; the largest source of Highs. Example: a ratio's
numerator and denominator used different masks. A constructor and a deserializer built different
objects. An EM fitted with one chance model and returned another. A home-made ProForma parser was used
instead of `parse_proforma`.*

- A quantity used in two places (fit and score, numerator and denominator, constructor and
  deserializer, in-memory and on-disk path, wrapper and direct call) comes from one shared function.
- A ratio's two sides take the same mask object.
- Shared vocabularies have one parser each: ProForma through `core.sequence.proforma`, masses and
  constants from `core.chem`, FASTA through `core.io.fasta`.

*Check:* proposed. A round-trip test for every plan, settings and library class:
`from_tables(x.to_tables())` equals `x` and a fresh build, field by field. A "fit reproduces score"
test on every path, including fallbacks. A lint for float literals that match `core.chem` constants.

## R5. A stage key is the digest of one canonical spec, and the computation reads only that spec

*Prevents KEY. Evidence: 15. Example: a key that omitted the target set and the effective offset. A
`run_identity` built from file sizes, not contents. `0` and `0.0`, and `0.0` and `−0.0`, giving
different keys. `("a","bc")` and `("ab","c")` colliding because the digest had no length framing.*

- `core.stages` keys are built from one spec object whose canonical form sorts, length-frames, maps
  −0.0 to 0.0, unifies int and float, and spells out defaults.
- Data enters a key by content digest, never by path, size or mtime.
- A fingerprint digests the whole mapping it certifies.

*Check:* proposed. A key-sensitivity fixture: perturbing each input changes the key exactly when the
output changes, and no-op perturbations (row order, −0.0, int versus float) do not. An attribute-access
spy asserting that every setting read during the computation is in the key.

## R6. Changing what a stage writes bumps its version in the same commit, and reuse is refused on a mismatch

*Prevents STALE. Evidence: 11, 8 High. Example: fixes changed a search space's output but not its
layout version, so `--resume` restored the old defects. A size/mtime cache was defeated by an mmap
rewrite. Arrays behind a cached key became writable again after a pickle round trip. In sequencing: a
resume that read stale M-step shards, and a demux directory from before a fix that would have been
re-stamped as current.*

- Resume compares key *and* version.
- Readers check the stored schema version before casting.
- A required new feature writes a marker that old readers reject.
- Mutable inputs are hashed once per operation, in the parent process. Workers get the digest, or an
  immutable snapshot that stays immutable after unpickling.

*Check:* proposed. A golden file of `{stage: (version, output digest)}` on a fixed fixture; the test
fails when a digest changes and its version does not. A resume test that builds at the merge base
(`git worktree add`) and resumes with HEAD.

## R7. A table crossing a stage boundary carries its producer's identity columns

*Prevents ID. Evidence: 20, 7 High. Example: pass 2 renumbered queries. A decoy was lost because rows
were grouped by a local query number. One physical point counted as 100 anchors because its key
included the query.*

- Identity columns travel with the rows: content ids, acquisition or sample, global query or target
  id, pass, role, decoy set, fold, feature version, parameter key, and the physical key of an
  observation (for example `(run, level, scan, point_index)` or `(read_id, …)`).
- Filters preserve global ids (`take`, not renumbering).
- Joins use the schema's full declared key.
- Equivalence keys are built from parsed, normalised forms.

*Check:* proposed. Schemas declare their identity columns and key; a test asserts that every producer
emits them non-null. A `checked_join(left, right, key=Schema.KEY)` that refuses partial keys and a
non-unique right side.

## R8. A combining step groups by every population dimension, or refuses to mix them

*Prevents MIX. Evidence: 10, 6 High. Example: one fold's data changed another fold's parameters, and an
older feature version won a held-out score. `concat_tables` kept only the first table's fingerprint. A
duplicate pruned in both partitions inflated the counts.*

- Folds, acquisitions, samples, modes, feature versions and partitions are grouped by, or a mixture is
  refused.
- Partition disjointness is verified before anything is pruned or counted.

*Check:* proposed. A population-invariance helper: add another fold's, sample's or partition's rows,
and the first group's output must stay bit-identical.

## R9. Bound the work

*Prevents SCALE. Evidence: 28. Example: `pa.concat_tables` and whole-result materialisation between
stages (invariant 3). Cartesian products built before filtering. `np.diff` over the whole plan inside a
per-chunk loop. A fix that took a gather from 7.9 to 69 MB.*

- Package code never calls `concat_tables`, `to_pylist` or a whole-result `.table()` on stage data,
  except in terminal, human-facing exports.
- Per-chunk code touches only that chunk's rows.
- An expansion is budgeted on its size before it is filtered.
- A fix states its memory and time effect, measured.

*Check:* proposed. A grep lint with an allow-list. An `assert_scales(f, sizes, metric)` helper that
fails when doubling N grows peak memory or a visit counter by more than about 2.5×. A "fixed batch,
growing plan" test for each per-batch hook.

## R10. Results do not depend on order, chunking, worker count or CPU

*Prevents NUM. Evidence: 10. Example: a batched matmul made masses depend on the compile chunk size, by
up to 20 Th. File order flipped a fitted parameter. numpy's float32 `log10` differs in its last bit
between CPU SIMD paths, so GitHub runners binned intensities differently (D65).*

- Sort by the logical key before accumulating floats.
- No batched linear algebra for values that are compared across runs.
- One boundary predicate per comparison.
- Inputs are cast at the boundary, and a float32 transcendental that decides a discrete outcome is
  computed in float64 and rounded.
- CPU and CUDA agree to round-off, so a discrete outcome may differ between them only where the data tie
  to round-off. A docstring says where, and a test bounds how often.

*Check:* proposed. A permutation fixture: shuffled rows, reversed files, chunk size 1 versus `None`,
workers 1 versus 2, all giving byte-identical output digests. Existing layout-parity tests (scan-major
versus precursor-major) already do part of this for the sweep.

## R11. Every new model quantity has a written definition and an independent oracle

*Prevents SCI. Evidence: 21, 9 High. Example: physically impossible isotope evidence passing a gate.
Selenium's isotope zero at the wrong mass. An EM that did not ascend on weak support. A transitive
family closure that merged molecules 42 Da apart. Widened 2026-12-31 (#127): one noise estimate was fixed
for quiet stretches, then for crowded lines, then four times for straight-line stretches, because each
fix was tried only on the input last reported.*

- The definition is written in the plan or docstring before the code.
- The oracle imports nothing from production code and covers a degenerate case.
- Physical possibility is checked before something counts as evidence.
- An EM or other iterative fit is checked for ascent on adversarial support: empty bins, one
  observation, all-null groups.
- A noise or scale estimate, and a background fit, is tried on constant input, a quiet stretch, a
  gradient, a straight-line stretch, and input that is mostly signal (60 to 95 % of the row, several
  seeds). What is measured is the signal kept, not only the residual.
- A detector is tried on the same backgrounds with noise on them, straight and curved, looking at the
  row's ends, and on rows about as short as its window. Both errors are counted: peaks found where there
  are none, and real ones lost. (Found 2026-12-31: a fix that ended the false peaks of a slope lost the
  real ones of short rows, and gave one near an end a second peak at the end itself.)

*Check:* review. `core.signal`'s noise estimate has such tests
([`tests/test_core_signal_noise.py`](../../tests/test_core_signal_noise.py)). Proposed: the same inputs as a
shared fixture for every noise estimate and background fit; oracle tests under `tests/oracles/` that a
lint keeps free of production imports beyond the public API under test.

## R12. Make the environment safe

*Prevents ENV. Evidence: 4. Example: a relative path that broke only in worker processes. A work
directory inside the input tree.*

- Paths are made absolute when created.
- Each operation gets a unique work directory, which input discovery excludes.
- Callables are never sent to worker processes.

*Check:* proposed. A fixture that runs disk tests with two workers after a `chdir`.

## R13. "Fails before" is proven by a script, not asserted

*Prevents TEST. Evidence: 19. Every audit qualified an author's claim that each new test failed before
the fix. In one round, 16 of 48 "failing" tests failed only because the API did not exist yet. Another
had 5 of 42 tests that passed on the old code. A test whose numerator and denominator were swapped
still passed all 102 tests.*

- Each fix's tests are run on the parent's code, with the test harness held at the change. Only an
  assertion failure in the test body counts as evidence. A missing name or keyword, an error in a
  fixture or teardown, an unexpected exception, a skip or an xfail does not.
- The parent fails at the assertion that names the fix: `fails_before.py` prints where (`at
  tests/test_x.py:42`). A test that fails before only because something unrelated changed, such as
  an output format, is not evidence for the fix.
- For the main fixes, monkeypatching the fix out (a mutation) must turn a test red. Every refusal,
  abort or guard has a test that fails without it. That test asserts the exit status, exception
  type or message it expects, so a crash cannot pass it. (Found 2026-12-30: four guards in
  `fails_before.py` could each be removed with every test still passing, and the symlink test passed
  because the script crashed before reaching the code it was written for.)
- A differential check (fails-before, a mutation, a before/after comparison) has a control run on the
  same harness that passes, and, where it judges changes, a negative control: a change that alters no
  behaviour must come out not caught. A red control means no evidence, never a positive result. A test
  whose outcome depends on the text being changed (a drift or self-check test) stays out of the runs
  being judged. (Found 2026-12-30: the first mutation check of `fails_before.py` ran no control, so a
  test that failed anyway made every mutation read as caught; then a drift test inside the judged
  runs did the same.)
- A layout or parallelism test asserts that the fan-out it exercises actually happened.
- A test's oracle does not import the constants it checks.
- An `.all()` over a result whose length the code decides follows an assertion of that length: it is true
  of an empty one. (Found 2026-12-31: the test of a fix for lost peaks passed with every peak lost.)
- A regression test's tolerance is smaller than the defect it guards, and it is seen to fail on the commit
  that had the defect, not only on the parent. (Found 2026-12-31: a test of second peaks near an end
  allowed them within 12 samples, where they were.)
- A test that claims every X lists X from the registry or the package, and names its exemptions with a
  reason that is itself checked.
- A strict expected failure on a measured quantity stands beside a passing case of the same measure, or a
  broken measure passes as the expected failure. (Found 2026-12-31, #127.)

*Check:* mechanical for the first point.
[`scripts/review/fails_before.py`](../../scripts/review/fails_before.py) classifies each new test as
fails-before, missing-api, error-before, passes-before, skipped-before, not-run-before, fails-now or
skipped-now, with the line where each fails-before test failed. It never runs in the caller's
checkout, and `--strict` exits non-zero unless there is evidence. Its own hostile cases are in
`tests/test_review_fails_before.py`, and
[`scripts/review/mutate_fails_before.py`](../../scripts/review/mutate_fails_before.py) checks, after a
passing control run and a no-op that must not be caught, that each of its guards has a test that fails
without it. Mutation of other code
is by review.

## R14. No unconditional claim without the command and counts behind it

*Prevents DOC. Evidence: 7. Example: "every finding has a failing test", "byte-identical in off mode",
"the margin is recoverable", none of which held.*

- "Bounded", "exact", "identical", "every test fails before" and "N× faster" carry the command that
  showed it and the counts.
- A claim of speed times repeated calls after a warm-up, both versions alternately. (Found 2026-12-31:
  "130 times faster" was CUDA's first call.)
- A property a document states of a method ("removes a slope") is tested over the range the sentence
  covers (length, scale, sign, offset, every registered member of a kind), or the sentence names what it
  was measured on. (Found 2026-12-31, twice running: one length, then written as a rule.)
- A decision log's table is generated from R13's output.
- Evidence that a committed document cites lives in the repo (a test, a script under `scripts/`, a
  review under `docs/reviews/`), or is reproducible by a command written in the document. It never
  lives only at a scratch path. (Found 2026-12-30: the ladder plans cited about 46 probe and log
  files under `/var/tmp`, which a cleanup would have deleted.)

*Check:* review. Proposed: a lint that refuses `/tmp/` and `/var/tmp/` paths in `docs/plans/` and
`docs/development/` (historical reviews under `docs/reviews/` keep the paths they were written with).

---

The five rules below came from classifying 241 findings of earlier reviews of sequencing, viz,
annotation and mass-spec code (2026-11 → 12). None of these defect classes appeared in the mass-spec
corpus behind R1–R14. They are why these rules cover the whole package.

## R15. Delete or overwrite only what the operation made and recorded as its own

*Prevents DESTROY. Evidence: 9, all in sequencing publication and annotation databases. Example:
`--prune` could remove every atlas revision including the current one. A builder `rmtree`'d a
caller-passed directory. A fallback copy wrote through hard-linked published files. `databases remove`
took any `meta.toml` as proof of ownership and followed a link out of its root.*

- An operation that deletes checks an ownership marker it wrote itself, resolves the path and checks
  that it lies inside its own root, and never deletes a caller-passed path, a link target, or what
  `CURRENT` names.
- Writes go to a new path and are renamed into place; never write through a path that may be a hard
  link to published data.
- A rebuild carries forward stages it does not own, rather than dropping them.
- This is the package-level form of the workstation's data-safety rule: code must be as careful with
  a user's data as a person is.

*Check:* review. Proposed: a fixture that runs every `--prune` / `remove` / rebuild path against a
directory holding foreign files, symlinks out of the root and hard links, and asserts that none of them
changes.

## R16. Publication is atomic, and concurrency is tested

*Prevents CONC. Evidence: 11, in sequencing, viz and annotation. Example: completion records written in
place, so a truncated JSON blocked `--resume` forever. A kill between rename and repoint orphaned a
finished revision. A lazy attribute set before its companion failed concurrent readers. A deadlock in
heavy-work slots, whose fix then let work bypass the slots.*

- Records and stages are written to a temporary path and renamed.
- A completion marker is written last.
- At every step a kill leaves either the old state or the new one, and a restart recognises both.
- Shared caches state their locking.
- A fix to a lock or slot is tested for both deadlock and bypass.

*Check:* proposed. A kill-injection helper that interrupts a publish at each step and asserts the
store opens as either old or new. A threaded test for every budgeted slot (`core.locks`, viz heavy
slots).

## R17. Evidence and failures are kept, counted and reconciled

*Prevents OBS. Evidence: 9, mostly the sequencing EM. Example: M-step evidence computed and then
discarded. A per-template exception swallowed, so its reads vanished from membership and quantities. A
stage's report dropped by the reader.*

- What a decision was based on is persisted wherever a reader will need to audit it.
- A per-item failure is recorded with its reason and counted, never swallowed.
- Each stage reconciles its counts: items in equals items out plus items refused, by reason.

*Check:* proposed. Conservation assertions at the end of each stage (`n_in == n_out + Σ refused`),
tested on a fixture where some items fail.

## R18. A value's frame, clock and unit travel with it

*Prevents FRAME. Evidence: 5, plus the unit seams the ladder plan review found. Example: a read's
identity reported against the round's template while the consensus was drawn. Evidence columns mapped
to wrong consensus columns near node ends. A library's RT taken without its clock. Injection time in
milliseconds in one table and seconds in the next.*

- A column names its frame or unit (template or consensus coordinates; model or run RT; ms or s; ppm
  or Da) in its name or schema metadata.
- A conversion happens once, at a named boundary, never implicitly by the reader.

*Check:* review. Proposed: schema metadata for frame and unit on every coordinate and time column, and
a test that each producer stamps it.

## R19. Errors are typed at boundaries

*Prevents ERR. Evidence: 3. Example: unmapped exceptions reached the CLI as tracebacks. Store errors
became HTTP 500s. An old `.dia` version failed with a raw sqlite error.*

- A refused input is a typed exception with a message that names the input and what to do.
- The CLI maps known exceptions to a message and a non-zero exit code; the viz server maps them to 4xx
  responses.
- A version mismatch says which versions are involved.

*Check:* review.

---

The three rules below came from the review of the NMR port (#127, 2026-12-30), and the PI approved them
there.

## R20. A tensor is made on its input's device

*Prevents ENV. Evidence: 3 changes. Example: `baseline_anchors`, two baseline stages and
`find_peak_in_window` crashed on a CUDA trace (#127), as did all three smoothers and `PeakPicker`,
merged a month earlier with every test passing. The change that fixed those said it checked every
`core.signal` function while three it did not list still crashed.*

- `torch.arange`, `full`, `zeros`, `tensor`, `eye`, `linspace` and the like take `device=` from an input
  whenever their result meets one. A `_like` constructor does it by itself.
- A step that must run on the CPU (LAPACK through scipy, numpy) moves its inputs there explicitly, says
  so in its docstring, and returns its result on the input's device.

*Check:* mechanical for `core.signal`, on any machine:
[`tests/test_core_signal_devices.py`](../../tests/test_core_signal_devices.py) calls each function with
CPU inputs while PyTorch's default device is `meta`, so a tensor made without a device cannot meet one.
It lists the public functions from the package, `peaks` included, so one that is not called fails unless it
is exempt by name, and takes every registered peak-picker stage. On a machine with a GPU, which CI is not, the CUDA
results are compared with the CPU ones too. A new module that computes on tensors adds its functions to such a test. Elsewhere by review.

## R21. A default holds when the sampling changes

*Prevents SCI. Evidence: 12 findings in one change, 5 High. Example: a baseline stiffness of 1e5 per sample
took a fifth of a 20 Hz NMR line's area, and more once the FID was zero-filled. The fix set the stiffness
from the sweep and left the same stage's window in samples, so the next round found it again. A noise
sigma from neighbouring differences, which takes samples to be independent, read 0.1 to 0.3 of the truth
after line broadening and zero-filling. Widened 2026-12-31: the window, by then in Hz, still failed on long
acquisitions, on narrow sweeps and on lines as wide as itself, each found by a later check. Tuned on simulated
spectra through eight reviews, the default then kept 1 % of the amide area of real protein spectra (median of 37).*

- A default window, stiffness, width or tolerance is given in the axis's unit (Hz, s, m/z, a share of the
  sweep), or derived from the data. A generic function that can only count samples says so, and its
  domain wrapper does the conversion, for every parameter that counts samples, or requires it.
- A default is tried over the whole range it is meant for: record lengths as *measured* (not only
  zero-filled), axis widths, and feature widths up to its own. One that is the larger or smaller of two
  terms is tried on both sides of the crossover. Where it fails, the docstring says so.
- A default that decides a result is tried on real data of the kind it is meant for before it is a default.
  Until then the argument is required, and the docstring says what it has been tried on.
- An estimator states what it assumes of neighbouring samples (independent, evenly spaced) and is not
  used after a step that breaks it (zero-filling, smoothing, interpolation).

*Check:* review. Proposed: a resampling fixture. The same signal at 1, 2 and 4 times the points, through
every default, gives the same answer within a stated tolerance
(`test_arpls_keeps_a_lines_area` and
`test_a_fit_through_anchors_keeps_the_same_area_after_a_zero_fill` are the first instances).
[`scripts/bench-nmr-baseline.py`](../../scripts/bench-nmr-baseline.py) runs the NMR baseline's defaults over acquisition lengths, sweep widths and line widths.

## R22. A linear solve says when its answer is unreliable

*Prevents NUM (the solver half of UNK, R3). Evidence: 1 class found by three reviewers in #127. Example: a
banded Cholesky of a smoother's normal equations was off by hundreds on a straight line, without an
error, and raised for a whole batch because one row was singular.*

- Solve a least-squares problem as one (QR, `lstsq`, an augmented system), not through its normal
  equations, whose condition number is the square.
- What the solve cannot determine (too few observations, a rank deficiency) is counted before the
  solve and returned as undefined; whether LAPACK happens to notice depends on round-off.
- One bad row is undefined alone. It does not raise for its batch.
- An overflow is never read as convergence, at the start, after a step or at the end. (Found 2026-12-31:
  an infinite norm was a zero gradient.) A scale no data has (1e-160) is a documented limit, not a special
  case: three rounds of guards for it each refused a fit that was right.

*Check:* review. A solver's tests hold an exact case at the extremes of its conditioning (a straight line
through the widest gap, the stiffest setting) and a batch with one undefined row. Proposed: a shared
`(value, status)` wrapper with R3's.
