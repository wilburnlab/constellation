# Search spaces made by earlier code

Each directory is a finished `massspec search-space` output (with its `_SUCCESS` stage key) made from
the FASTA beside it by the code of the commit in its name, run from a `git archive` of that commit:

    constellation massspec search-space --fasta reverse.fasta  -o reverse-7a7674b  --min-mz 0 --missed-cleavages 0 --decoys reverse-protein
    constellation massspec search-space --fasta deletion.fasta -o deletion-6c58c43 --min-mz 0 --missed-cleavages 0 --deletions
    constellation massspec search-space --fasta deletion.fasta -o deletion-f3834a3 --min-mz 0 --missed-cleavages 0 --deletions

`7a7674b` is main before ladder-evidence §2; `6c58c43` and `f3834a3` are §2 before Codex's first and
second reviews were fixed. `tests/test_search_space_deletions_review.py` resumes each with the current
code (it must rebuild, not keep them: Codex's second review of §2, H4). Synthetic data, about 40 KB each.
