# Review of PR #134 (ladder-evidence §1.2, the header flag), 2026-12-24

By Codex, of `f4fd240` against `523cad7` (#133 merged). **Recommendation: one small correction
before merging.** Kept here as given (lightly shortened), with what was done under "Status".

The rule and the departure from #133 were judged sound. The header matching agreed with the
prototype's expression on 100,000 random precursor/header pairs, with M0, M+1 and M+2 at the right
spacing, the ppm denominator consistently M0, an unrecorded charge accepted and a conflicting one
refused. DIA and unknown-dependency scans gave unknown, the flag stayed independent of eligibility,
and the dense and ragged forms agreed. On the departure: a data-dependent instrument can select and
isolate a peak without assigning its monoisotopic m/z or charge, and that selection is evidence of
what triggered the scan; requiring `assignment() == 1` would discard it.

| ID | Severity | Finding | Status |
|---|---|---|---|
| A1 | Medium | `assigned` calls a charge-only assignment a monoisotopic m/z assignment | Fixed |
| B1 | Medium | Every header evaluation scans the whole acquisition ledger | Fixed |
| C1 | Low | Nonpositive precursor m/z values are treated as known | Fixed |
| C2 | Low | Invalid tolerances silently produce misleading flags | Fixed |

## Findings

**A1. `assigned` does not mean what its documentation promises** (`header.py`). It was
`known & (ledger.assignment()[row] == 1)`, and `assignment()` is 1 where the instrument recorded a
charge *or* a monoisotopic m/z. A data-dependent scan isolating 500.25 Th with charge 2 and
monoisotopic m/z 0.0000 is compared by the m/z it isolated (the reader falls back to the isolation
target), yet was reported `assigned`. Of the four combinations, charge-only was wrong. The match
itself was right; the provenance of the m/z compared was not, and the test oracle shared the
mistake. Recommended: `known & np.isfinite(ledger.monoisotopic_mz[row])`, `assignment()` left as it
is, and a charge-only case in the unit test and the planted-run oracle.

**B1. Header evaluation does acquisition-wide work for every batch** (`header.py`). The same call
built arrays over every scan before indexing the rows asked for, at every batch and every MS2 dense
view (the KL scorer's included): 0 pairs took 34 µs on a 10-scan ledger and 542 µs on 250,000 scans;
1,000 pairs 112 against 631 µs. The 10M-pair benchmark amortizes it. A1's fix removes it; also index
the query charges before converting them. Benchmark small batches as well as large ones.

**C1. Invalid m/z values are considered known** (`header.py`). `known` required finite m/z values,
not positive ones: a query and header at 0 gave 0 with division warnings, both at -600.3 gave 1, and
a header at 0 against 600.3 gave 0. Require both above 0.

**C2. Invalid tolerances silently produce misleading flags** (`header.py`, `dense.py`). A negative or
NaN tolerance fails every known comparison and +inf accepts every finite error with an agreeing
charge, indistinguishable downstream from real outcomes. Validate it as finite and non-negative in
one shared helper.

A note for parity: the prototype restricts its input to FTMS scans. The shared helper rightly does
not; E's parity configuration must keep that restriction itself.

## Status

Fixed on `feat/ladder-header-flag`. Each new test fails on `f4fd240`.

- **A1.** `assigned` is whether the scan records a monoisotopic m/z, which is exactly when the
  bundle's `precursor_mz` is it (`readers.thermo._scans`: the monoisotopic m/z above 0, else the
  isolation target). Tests: the four combinations directly, and a charge-only scan triggered on M+1
  in the planted run, whose oracle now reads the monoisotopic m/z alone.
- **B1.** Only the pairs' rows and queries are read, the charges indexed before conversion. A test
  makes `Ledger.assignment()` raise. 0, 10 and 1,000 pairs: 29, 52 and 114 µs on 10 scans; 31, 52 and
  115 µs on 250,000. 10M pairs: 1.7 s, from 3.9.
- **C1.** `known` requires both m/z above 0; the five nonpositive cases give unknown with warnings
  treated as errors.
- **C2.** `header.check_tolerance`, used by `HeaderMatch.matches` and `Dense.header_match`, refuses
  a tolerance that is negative, NaN or infinite; 0 is accepted.
