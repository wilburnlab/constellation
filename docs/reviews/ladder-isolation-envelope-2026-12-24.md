# Review of PRs #131 and #132 (ladder-evidence §1.1 and §1.2), 2026-12-24

By Codex, of #131 (`fc9ce5f`, merged) and #132 (`675ade8`, open) together against their common
predecessor: the scan ledger, the isotope envelope, scheduling, replay, precursor-major reads,
serialization and the scorer. **Recommendation: request changes before merging #132.** Kept here
as given (lightly shortened), with what was done under "Status".

| ID | Severity | PR | Finding | Status |
|---|---|---|---|---|
| A1 | High | 132 | Plan serialization silently changes isolation eligibility | Fixed |
| A2 | High | 132 | Precursor-major reads can materialize an unbounded intermediate | Fixed |
| A3 | High | 131 | DIA header interpretation depends on acquisition length | Fixed in #133 |
| B1 | Medium | 132 | Rewriting a plan can retain stale isotope envelopes | Fixed |
| B2 | Medium | 132 | Envelope truncation can discard eligible isotopes | Fixed |
| B3 | Medium | 132 | Compilation is not bitwise invariant to chunk size | Fixed |
| B4 | Medium | 132 | Precursor-major point budgeting assumes equivalent isotope coverage | Fixed |
| C1 | Low | 132 | The transmission filter interface does not enforce its eligibility contract | Fixed |

## Findings

**A1. Plan serialization silently changes isolation eligibility** (`queries.py`). `plan.to_tables()`
then `QueryPlan.from_tables(queries, channels)` kept `Isolation(envelope="isotopes")` but fell back
to M0 alone: LVNELTEFAK 2+ went from shares (0.514, 0.326, 0.119, 0.032) to (1.0), so an M+1-only
window became ineligible while the settings still described the isotopes. `write()` / `read()`
worked when the sidecar existed. Required: rebuild the envelope from the stored peptides, or require
it, with a deliberate legacy path; test eligible pairs and transmitted shares after every
serialization path.

**A2. Precursor-major reads can materialize an unbounded intermediate** (`precursor_major.py`,
`isolation.py`). `_read_fragment_level()` built every eligible (window, query) pair of a read group to
take the unique windows. Queries without a precursor m/z are in every window: 10,000 of them on
100,000 DDA windows is 10⁹ pairs, 16 GB in two int64 arrays before sorting. Required: a window
bitmap over `iter_window_pairs()`, or a window-existence operation on the sorted isotopes; a stress
test with a memory bound.

**A3. DIA header interpretation depends on acquisition length** (#131, `sweep/engine.py`,
`acquisition_structure.py`). The ledger withholds precursor charge and monoisotopic m/z when
`infer_acquisition_structure()` calls the run DIA, which takes ten visits per distinct window.
Planted DIA runs carrying the instrument's default charge 3 kept it at 8 and 9 cycles and lost it
at 10, 11 and 20; a repeatedly targeted acquisition could lose genuine assignments. Required: keep
the raw instrument assignments apart from their inferred validity, prefer explicit acquisition
metadata, allow "unknown" for too little evidence; test short DIA runs, repeated targeted windows
and run slices.

**B1. Rewriting a plan can retain stale isotope envelopes** (`queries.py`). `write()` never removed
an earlier `isolation.parquet`, and `read()` loaded it whenever present: an MS1 plan written over a
two-query MS2 plan failed to read (`provided out is the wrong size`), and an equal-sized plan would
inherit another's envelope silently. Required: record whether a sidecar is stored, remove obsolete
ones, check counts and alignment on read.

**B2. Envelope truncation can discard eligible isotopes** (`isolation.py`). `tail` and `epsilon`
were validated apart: `Isolation(epsilon=0.001, tail=0.4)` stopped LVNELTEFAK at M+1 and dropped an
M+2 of 11.95 %. The defaults are safe. Required: `tail < epsilon`, or an envelope long enough that
nothing left out could be eligible.

**B3. Compilation is not bitwise invariant to chunk size** (`isolation.py`,
`core/chem/isotopes.py`). `isotope_distributions()` took its FFT length from the batch's largest
composition: LVNELTEFAK's M+1 share was 0.32570727043659436 beside a 100-residue poly-W and
0.3257072704365958 alone (2.1e-15). An epsilon at that value made the eligible sets differ, against
the promise of chunk invariance. Required: group by the length each composition needs, or a
deterministic convention; a mixed-length test across a length boundary.

**B4. Precursor-major point budgeting assumes equivalent isotope coverage** (`precursor_major.py`).
Each query's points were computed from its envelope, and a segment was then sized by its first
query's alone. Under isotope gating, queries between the same two bounds can reach different
neighbouring windows, so the estimate could fall short (memory, not rows). Required: the union of
the segment's windows, or a conservative bound; a test of two precursors of one segment reaching
different windows.

**C1. Transmission support and positive transmission are different predicates**
(`isolation.py`). Eligibility asked only whether an isotope was inside the filter's support. A smooth
filter reaching 0 at its ends, or with a notch, could make a scan eligible with nothing transmitted.
Required: positive weight everywhere in the support, or weigh after the range search.

**What held up:** eligibility centralized across map, replay, counting and acquired ranges; the
envelope independent of the MS1 channels reported; eligibility's epsilon kept apart from the
transmitted share; no duplicate (query, window) pairs; the M0 gate kept; the isolation in the
scorer's stage key; dense and ragged transmission ready for the fragment-envelope work. No
default-setting disagreement between the layouts was found. Verified on the combined code: 554
passed, 1 skipped (sweep, XIC parity, Thermo reader, scorer), again with one numerical thread.

## Status

Fixed on `feat/ladder-isolation-envelope` after merging `main` (#131); each new test fails on the
code before the fix (run against the merge commit, with stand-ins for the two private names the
tests import), except A2's 10⁹-pair case, which the old code cannot run: at 2,000 queries without an
m/z on 20,000 windows its read peaked at 1.5 GB, now 0.8 MB.

- **A1.** A plan without its envelope (the two tables alone, or a written plan without the file)
  has it computed again from its query table under its isolation (`queries._plan_envelope`, the
  compile's own code), which with B3 is the compile's to the bit. A plan whose tables record no
  isolation was compiled under the M0 gate and is read with it. Test: the two tables, the plan on
  disk and a chunked compile give the same envelope, pairs and shares (M+1-only windows included).
- **B1.** The channel table records whether the envelope is stored (`x.massspec.sweep.
  isolation_envelope`); `write()` removes an earlier one when there is none; a given envelope is
  checked: no query beyond the plan, rows in query order, isotopes exactly for the queries with a
  precursor m/z, M0 at it.
- **B2.** `Isolation` refuses `tail >= epsilon`: what an envelope leaves out is at most `tail`.
- **B3.** `isotope_distributions` takes each row's own transform length, computes rows in groups of
  one length and one set of elements, and adds the elements' logarithms in a fixed order instead of
  a matrix product: a row's bits depend on its composition alone (a core test across a length
  boundary and an element the row lacks). The shares moved by at most 3e-15; 200,000 compositions
  took 1.29 s against 1.14 s.
- **A2.** `isolation.transmitting_windows` finds the windows holding any of a set of queries from
  the sorted isotopes alone (a free window, a query without an m/z, or an isotope in the support),
  weighing blocks of hits for a filter that needs it; the precursor-major read uses it.
- **B4.** `precursor_major._segment_points`: a segment is sized by the extent of all its queries'
  eligible isotopes.
- **C1.** A filter declares `positive_on_support`; for one that does not (or does not say), every
  isotope the range search finds is weighed and kept only where its weight is above 0, in
  `window_pairs`, `iter_window_pairs` and `transmitting_windows`. `windows_per_query` still counts
  the support's hits, an upper bound on the cost.
- **A3** was on #131, already merged, and changed what the PI ruled ("DIA runs can't have a defined
  charge"), so it went to the PI, who chose a flag on each scan over any test of the whole run. Fixed
  in #133: scan metadata v6 records whether each scan was data-dependent (the scan event's flag,
  else the filter string's `d`), the ledger (sweep schemas v9) keeps the header as recorded, and
  `Ledger.assignment()` says scan by scan whether it is the instrument's assignment.

## Re-review of #132 and #133

By Codex, of #132 at `ed50514` and #133 at `0cdbe2d`, merged together in a temporary checkout.
**#132: approve, merge first** (merged); **#133: approve with minor corrections.** All seven of
#132's findings above were judged fixed, and A3 resolved by #133.

| ID | Severity | PR | Finding | Status |
|---|---|---|---|---|
| R1 | Medium | 132 | An interrupted plan overwrite can still change eligibility | Open |
| R2 | Low | 132 | The missing-sidecar test claims a case it does not test | Fixed in #133 |
| R3 | Medium | 133 | The PR said `assignment()` is -1 for an imported `.dia`; it is 0 | Fixed in #133 |
| R4 | Low | 133 | The filter-string fallback reads `d` from strings that are not filters | Fixed in #133 |
| R5 | Low | 133 | A malformed filter string raised while building a ledger | Fixed in #133 |

**R1** (`queries.py`). A monoisotopic plan overwritten by an isotope-envelope plan for the same
targets, with the write failing just before the new envelope file, read back with the isotope
settings and the old monoisotopic envelope (lengths [1, 1] for [9, 15]; an M+1-only window not
eligible). `_check_envelope` checks M0, which both envelopes share. Suggested: bind the envelope to
the plan by a content digest, or publish the plan whole and atomically; useful for compiled plans
kept between runs and SLURM jobs that are stopped. Not blocking: it needs a failed overwrite.

**R2** (`tests/test_massspec_sweep_isolation.py`). The test of every way of reading a plan again
claimed a plan whose envelope file is missing, and never removed it; removing a file the plan says
it stored raises `FileNotFoundError`, which is failing closed. The docstring now says so (fixed in
#133, since #132 had merged).

**R3** (#133, `reduce.py`). Its description said `assignment()` is -1 for an imported `.dia`; on a
bundle exported and imported again it is 0 with `dependent` -1, because a `.dia` records neither a
charge nor a monoisotopic m/z. Codex recommended keeping the implementation (dependency and a
recorded header are separate questions) and stating it, with a truth table: 1 for dependent with a
header; 0 for dependent without one, for not dependent, and for unknown without one; -1 for unknown
with one. A feature comparing a query with the header stays null wherever the assignment is not 1.
Done: the docstring, the plan and a test of all ten combinations.

**R4** (#133, `_filter.py`). `dependent_from_filter("d")` and `("not a d filter")` gave True, and
`("FTMS")` False. Now only a filter Thermo would write answers (an analyzer as its first token, a
level among its tokens), and only a `d` / `!d` among its flags, before the level; the three give
None. On 71,151 real filters (a DDA and a DIA run) the answers are unchanged.

**R5** (#133, `engine.py`). The fallback ran the whole filter parser to get one flag, and
`FTMS + c NSI Full ms2 500.00@hcd. [100.0-900.0]` raised `ValueError` from `float('.')`, which would
stop a ledger for an old bundle. The flag is read from the tokens alone, and the parser, which
promises never to raise, gives an energy it cannot read as None. The parser's fault predates #133.

The re-review also simulated merging #132 then #133: one conflict, the sweep row of the massspec
`CLAUDE.md`, both sides kept.
