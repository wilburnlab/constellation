"""The routes of a search space through a residue loss, for tests.

Since decision 126 (ladder-evidence §2, the Claude review of decision 125,
H-1) every row is written as its molecule (``[UNIMOD:765]-MPEPTIDEK`` is the
row ``PEPTIDEK``), and a residue loss is recorded on the edge of the route
that takes it (``SPAN_PEPTIDE_EDGE.n_loss`` / ``c_loss``) or on a deletion
row. A test that asked whether ``[UNIMOD:765]-MPEPTIDEK`` was built now asks
whether ``("PEPTIDEK", "UNIMOD:765", None)`` is one of :func:`loss_routes`.
"""

from __future__ import annotations


def loss_routes(library, *, decoys: bool | None = None) -> set[tuple[str, str | None, str | None]]:
    """``(modified_sequence, n_loss, c_loss)`` of every edge and deletion row
    through a residue loss (``decoys``: only decoys, only targets, or both)."""
    rows = {r["peptide_id"]: r for r in library.peptides.to_pylist()}
    out: set[tuple[str, str | None, str | None]] = set()
    for table in (library.span_peptide, library.peptide_deletions):
        if "n_loss" not in table.column_names:
            continue
        for e in table.select(["peptide_id", "n_loss", "c_loss"]).to_pylist():
            if e["n_loss"] is None and e["c_loss"] is None:
                continue
            r = rows[e["peptide_id"]]
            if decoys is not None and bool(r["is_decoy"]) is not decoys:
                continue
            out.add((r["modified_sequence"], e["n_loss"], e["c_loss"]))
    return out

