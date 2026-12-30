"""``Library`` container — five theoretical Arrow tables + helpers.

Holds the protein → peptide → precursor → fragment DAG and the only
genuine M:N edge (protein ↔ peptide). Sample-agnostic: no per-run
observations, no calibrated transmission efficiencies — those live in
``massspec.quant``.

Construction shape:
    Library(
        proteins,                 # PROTEIN_TABLE
        peptides,                 # PEPTIDE_TABLE
        precursors,               # PRECURSOR_TABLE
        fragments,                # LIBRARY_FRAGMENT_TABLE
        protein_peptide,          # PROTEIN_PEPTIDE_EDGE
        peptide_spans=...,        # PEPTIDE_SPAN_TABLE         (optional)
        span_peptide=...,         # SPAN_PEPTIDE_EDGE          (optional)
        peptide_modifications=...,# PEPTIDE_MODIFICATION_TABLE (optional)
        peptide_deletions=...,    # PEPTIDE_DELETION_TABLE     (optional)
    )

The last four record how a peptide was made when the library was built
from a FASTA (``massspec.library.search_space``) and are empty otherwise;
the deletion rows only when the search space was asked for single-residue
deletions (2026-12-24).

Validation enforces PK uniqueness on each tier table and FK closure
across the FK columns (precursor → peptide, fragment → precursor,
protein_peptide → both endpoints; span → protein, span_peptide → span
and peptide with the span's sequence the peptide's, modification →
peptide, decoy_of → a target peptide; a deletion row → its parent span,
whose sequence less the deleted residue is the peptide's, or for a decoy
made from a deletion its decoy protein and a parent it permutes), with Arrow
compute rather than Python sets so that it costs little at a proteome's
size. When spans are present, ``protein_peptide`` must be the projection
of the span edges and the deletion rows.

``to_network`` projects to ``core.graph.Network`` using prefixed string
node ids (``"P:<id>"`` / ``"K:<id>"`` / ``"C:<id>"``) so a single graph
can hold mixed-tier nodes without id collisions.

``assign_ids`` is a convenience builder for tests and ad-hoc library
construction; it accepts plain dicts keyed on symbolic identifiers and
synthesises sequential int64 ids.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.graph.network import Network
from constellation.core.io.schemas import cast_to_schema
from constellation.core.sequence.proforma import (
    MultiPeptidoform,
    ProFormaSyntaxError,
    parse_proforma,
)
from constellation.massspec.library.schemas import (
    LIBRARY_FRAGMENT_TABLE,
    PEPTIDE_DELETION_TABLE,
    PEPTIDE_MODIFICATION_TABLE,
    PEPTIDE_SPAN_TABLE,
    PEPTIDE_TABLE,
    PRECURSOR_TABLE,
    PROTEIN_PEPTIDE_EDGE,
    PROTEIN_TABLE,
    SPAN_PEPTIDE_EDGE,
)

#: The span key: a span is where it is in which protein.
SPAN_KEY = ("protein_id", "start", "end")

#: (protein, peptide) pairs, nullability aside, for the projection check.
_PAIRS = pa.schema([("protein_id", pa.int64()), ("peptide_id", pa.int64())])

#: How a search space names the decoys of a protein (``DECOY_<accession>``,
#: ``DECOY<n>_<accession>`` for decoy set n).
_DECOY_PREFIX = re.compile(r"^DECOY\d*_")

# ──────────────────────────────────────────────────────────────────────
# Container
# ──────────────────────────────────────────────────────────────────────


_TIER_PREFIXES = {"protein": "P", "peptide": "K", "precursor": "C"}


@dataclass(frozen=True, slots=True)
class Library:
    proteins: pa.Table
    peptides: pa.Table
    precursors: pa.Table
    fragments: pa.Table
    protein_peptide: pa.Table
    metadata_extras: dict[str, Any] = field(default_factory=dict)
    peptide_spans: pa.Table = field(default_factory=PEPTIDE_SPAN_TABLE.empty_table)
    span_peptide: pa.Table = field(default_factory=SPAN_PEPTIDE_EDGE.empty_table)
    peptide_modifications: pa.Table = field(default_factory=PEPTIDE_MODIFICATION_TABLE.empty_table)
    peptide_deletions: pa.Table = field(default_factory=PEPTIDE_DELETION_TABLE.empty_table)

    def __post_init__(self) -> None:
        object.__setattr__(self, "proteins", cast_to_schema(self.proteins, PROTEIN_TABLE))
        object.__setattr__(self, "peptides", cast_to_schema(self.peptides, PEPTIDE_TABLE))
        object.__setattr__(
            self, "precursors", cast_to_schema(self.precursors, PRECURSOR_TABLE)
        )
        object.__setattr__(
            self, "fragments", cast_to_schema(self.fragments, LIBRARY_FRAGMENT_TABLE)
        )
        object.__setattr__(
            self,
            "protein_peptide",
            cast_to_schema(self.protein_peptide, PROTEIN_PEPTIDE_EDGE),
        )
        _refuse_old_deletion_table(self.peptide_deletions)
        for name, schema in (
            ("peptide_spans", PEPTIDE_SPAN_TABLE),
            ("span_peptide", SPAN_PEPTIDE_EDGE),
            ("peptide_modifications", PEPTIDE_MODIFICATION_TABLE),
            ("peptide_deletions", PEPTIDE_DELETION_TABLE),
        ):
            object.__setattr__(self, name, cast_to_schema(getattr(self, name), schema))
        self.validate()

    # ── validation ──────────────────────────────────────────────────
    def validate(self) -> None:
        _check_unique(self.proteins, "protein_id")
        _check_unique(self.peptides, "peptide_id")
        _check_unique(self.precursors, "precursor_id")

        protein_ids = self.proteins.column("protein_id")
        peptide_ids = self.peptides.column("peptide_id")
        precursor_ids = self.precursors.column("precursor_id")

        _check_fk(self.precursors, "peptide_id", peptide_ids, "PEPTIDE_TABLE")
        _check_fk(self.fragments, "precursor_id", precursor_ids, "PRECURSOR_TABLE")
        _check_fk(
            self.protein_peptide, "protein_id", protein_ids, "PROTEIN_TABLE"
        )
        _check_fk(
            self.protein_peptide, "peptide_id", peptide_ids, "PEPTIDE_TABLE"
        )
        self._validate_provenance(protein_ids, peptide_ids)

    def _validate_provenance(self, protein_ids: pa.ChunkedArray, peptide_ids: pa.ChunkedArray) -> None:
        """The span, edge, modification and decoy tables (all in Arrow)."""
        spans, edges = self.peptide_spans, self.span_peptide
        # ``decoy_of`` records the peptide a decoy was made from. It is not
        # a foreign key: a decoy stands on its own (PI, 2026-11-07), and a
        # library may keep it without its target. What it names, if held,
        # is not itself a decoy, and only a decoy names one.
        decoys = self.peptides.filter(pc.is_valid(self.peptides.column("decoy_of")))
        if decoys.num_rows:
            if not pc.all(pc.fill_null(decoys.column("is_decoy"), False)).as_py():
                raise ValueError("decoy_of is set on a peptide that is not a decoy")
            targets = self.peptides.filter(pc.is_in(peptide_ids, value_set=decoys.column("decoy_of").combine_chunks()))
            if pc.any(pc.fill_null(targets.column("is_decoy"), False)).as_py():
                raise ValueError("decoy_of names a peptide that is itself a decoy")
        if self.peptide_modifications.num_rows:
            _check_fk(self.peptide_modifications, "peptide_id", peptide_ids, "PEPTIDE_TABLE")
        deletion_pairs = self._validate_deletions(peptide_ids)
        if not (spans.num_rows or edges.num_rows or deletion_pairs.num_rows):
            return
        _check_unique_key(spans, SPAN_KEY, "PEPTIDE_SPAN_TABLE")
        _check_fk(spans, "protein_id", protein_ids, "PROTEIN_TABLE")
        _check_fk(edges, "peptide_id", peptide_ids, "PEPTIDE_TABLE")
        _check_unique_key(edges, (*SPAN_KEY, "peptide_id"), "SPAN_PEPTIDE_EDGE")
        # Every edge names a span, and the span's sequence is the peptide's.
        joined = edges.join(
            spans.select([*SPAN_KEY, "sequence"]), keys=list(SPAN_KEY), join_type="left outer"
        ).join(
            self.peptides.select(["peptide_id", "sequence"]).rename_columns(["peptide_id", "peptide_sequence"]),
            keys="peptide_id",
            join_type="left outer",
        )
        orphan = pc.is_null(joined.column("sequence"))
        if pc.any(orphan).as_py():
            sample = joined.filter(orphan).select(list(SPAN_KEY)).slice(0, 3).to_pylist()
            raise ValueError(f"SPAN_PEPTIDE_EDGE names spans not in PEPTIDE_SPAN_TABLE: {sample}")
        # A span making its peptide through a residue loss (``n_loss`` /
        # ``c_loss``) is the peptide's sequence with that residue.
        lossy = pc.or_(pc.is_valid(joined.column("n_loss")), pc.is_valid(joined.column("c_loss")))
        plain = joined.filter(pc.invert(lossy))
        differ = pc.not_equal(plain.column("sequence"), plain.column("peptide_sequence"))
        if pc.any(differ).as_py():
            sample = plain.filter(differ).select(["peptide_id", "sequence", "peptide_sequence"]).slice(0, 3).to_pylist()
            raise ValueError(f"a span's sequence is not its peptide's: {sample}")
        through = joined.filter(lossy).select(["sequence", "peptide_sequence", "n_loss", "c_loss"])
        for row in through.group_by(through.column_names).aggregate([]).to_pylist():
            if _less_losses(row["sequence"], row["n_loss"], row["c_loss"]) != row["peptide_sequence"]:
                raise ValueError(
                    f"a span's sequence less its residue loss is not its peptide's: {row}"
                )
        projected = _sorted_pairs(
            pa.concat_tables([edges.select(["protein_id", "peptide_id"]).cast(_PAIRS), deletion_pairs])
            .group_by(["protein_id", "peptide_id"])
            .aggregate([])
        )
        stated = _sorted_pairs(
            self.protein_peptide.group_by(["protein_id", "peptide_id"]).aggregate([])
        )
        if not projected.equals(stated):
            raise ValueError(
                "PROTEIN_PEPTIDE_EDGE is not the projection of SPAN_PEPTIDE_EDGE and PEPTIDE_DELETION_TABLE "
                f"({stated.num_rows} pairs stated, {projected.num_rows} from the spans and deletions)"
            )

    def _validate_deletions(self, peptide_ids: pa.ChunkedArray) -> pa.Table:
        """The deletion rows. Each names a held peptide, and has a parent
        sequence, position, run length and residue. ``start`` and ``end``
        are both set or both null, and set only with a protein. A row with
        a span names a span of PEPTIDE_SPAN_TABLE whose sequence is its
        ``parent_sequence``. A row without one is a decoy's (made from a
        deletion), on a decoy protein when it names one. A row's protein is
        a decoy exactly when its peptide is: a target's deletion has target
        parents, and a decoy's are its decoy proteins. In every row the run
        is the maximal run of ``residue`` at ``position``, and the parent
        less that residue is the peptide's sequence (a row with a span) or
        is a permutation of it (a decoy's row without one, whose sequence
        the decoy permutes). Until 2026-12-25 a decoy's row could name half
        a span, any parent, or no position (Codex's review of §2, M5).
        Returns the (protein, peptide) pairs of the rows that name a
        protein, which ``protein_peptide`` projects."""
        rows = self.peptide_deletions
        if not rows.num_rows:
            return _PAIRS.empty_table()
        _check_fk(rows, "peptide_id", peptide_ids, "PEPTIDE_TABLE")
        for name in ("parent_sequence", "position", "run_length", "residue"):
            if rows.column(name).null_count:
                raise ValueError(f"PEPTIDE_DELETION_TABLE has rows with no {name}")
        _check_unique_key(
            rows, ("peptide_id", "protein_id", "start", "end", "parent_sequence", "position"), "PEPTIDE_DELETION_TABLE"
        )
        has_protein = pc.is_valid(rows.column("protein_id"))
        has_start, has_end = pc.is_valid(rows.column("start")), pc.is_valid(rows.column("end"))
        spanned = pc.and_(has_start, has_end)
        if pc.any(pc.xor(has_start, has_end)).as_py() or pc.any(pc.and_(spanned, pc.invert(has_protein))).as_py():
            raise ValueError(
                "a PEPTIDE_DELETION_TABLE row names part of a span: start and end go together, and with a protein"
            )
        # A peptide a span makes may also be recorded as a deletion: one
        # molecule, every route kept (PI, 2026-12-28; ladder-evidence §2,
        # decision 113). Codex's second review of §2 (M10) had refused it,
        # because whether such a peptide reads as a deletion depends on which
        # proteins a subset keeps; under the PI's rule that is so (a subset
        # without the span's protein holds it only as a deletion), and a
        # family reads both routes (``library.families``).
        peptides = self.peptides.select(["peptide_id", "sequence", "is_decoy", "decoy_of", "decoy_set"])
        proteins = self.proteins.select(["protein_id", "is_decoy"]).rename_columns(["protein_id", "protein_is_decoy"])
        sources = self.peptides.select(["peptide_id", "sequence"]).rename_columns(["decoy_of", "source_sequence"])
        joined = (
            rows.append_column("spanned", spanned)
            .join(peptides, keys="peptide_id", join_type="left outer")
            .join(proteins, keys="protein_id", join_type="left outer")
            .join(sources, keys="decoy_of", join_type="left outer")
        )
        peptide_decoy = pc.fill_null(joined.column("is_decoy"), False)
        unspanned = pc.invert(joined.column("spanned"))
        if not pc.all(pc.or_(pc.invert(unspanned), peptide_decoy)).as_py():
            raise ValueError("a PEPTIDE_DELETION_TABLE row without a parent span is on a peptide that is not a decoy")
        named = joined.filter(pc.is_valid(joined.column("protein_id")))
        if named.num_rows:
            differ = pc.not_equal(
                pc.fill_null(named.column("is_decoy"), False), pc.fill_null(named.column("protein_is_decoy"), False)
            )
            if pc.any(differ).as_py():
                sample = named.filter(differ).select(["peptide_id", "protein_id"]).slice(0, 3).to_pylist()
                raise ValueError(
                    "a PEPTIDE_DELETION_TABLE row puts a target on a decoy protein or a decoy on a target one: "
                    f"{sample}"
                )
        with_span = rows.filter(spanned)
        if with_span.num_rows:
            joined_spans = with_span.join(
                self.peptide_spans.select([*SPAN_KEY, "sequence"]).rename_columns([*SPAN_KEY, "span_sequence"]),
                keys=list(SPAN_KEY),
                join_type="left outer",
            )
            missing = pc.is_null(joined_spans.column("span_sequence"))
            if pc.any(missing).as_py():
                sample = joined_spans.filter(missing).select(list(SPAN_KEY)).slice(0, 3).to_pylist()
                raise ValueError(f"PEPTIDE_DELETION_TABLE names parent spans not in PEPTIDE_SPAN_TABLE: {sample}")
            differ = pc.not_equal(joined_spans.column("span_sequence"), joined_spans.column("parent_sequence"))
            if pc.any(differ).as_py():
                sample = joined_spans.filter(differ).select(["parent_sequence", "span_sequence"]).slice(0, 3).to_pylist()
                raise ValueError(f"a deletion's parent_sequence is not its span's sequence: {sample}")
        # The edit itself, once per distinct (parent, run, peptide sequence,
        # spanned, source sequence). A decoy's row without a span is its
        # deletion's: where that deletion is held, the parent less the run's
        # residue is its sequence exactly, not only a permutation of the
        # decoy's (M10: a decoy of PPTIDEK could name EPTPIDEK less its E),
        # as its target spells it or less the losses the row records (a
        # decoy is its target's molecule, written plainly, where the target
        # is written through a residue loss: Codex's review of §2 at
        # 21b0705, M1).
        columns = ["parent_sequence", "position", "run_length", "residue", "sequence", "spanned", "source_sequence",
                   "n_loss", "c_loss"]  # fmt: skip
        edits = joined.select(columns).group_by(columns).aggregate([])
        for parent, position, run, residue, sequence, has_span, source, n_loss, c_loss in zip(
            *(edits.column(c).to_pylist() for c in columns), strict=True
        ):  # fmt: skip
            end = position + run
            less = parent[:position] + parent[position + 1 :] if 0 <= position < len(parent) else None
            if less is not None and (n_loss is not None or c_loss is not None):
                less = _less_losses(less, n_loss, c_loss)
            if not (
                0 <= position < end <= len(parent)
                and len(residue) == 1
                and parent[position:end] == residue * run
                and (position == 0 or parent[position - 1] != residue)
                and (end == len(parent) or parent[end] != residue)
                and sequence is not None
                and (sequence == less if has_span else sorted(sequence) == sorted(less))
                and (has_span or source is None or _spelled_source(source, n_loss, c_loss, less))
            ):
                raise ValueError(
                    f"a PEPTIDE_DELETION_TABLE row is not a deletion of the run of {residue!r} at {position} "
                    f"(length {run}) of {parent!r} giving {sequence!r}"
                    + ("" if has_span else " (or a permutation of it, for a decoy, whose deletion it is when held)")
                )
        self._validate_decoy_deletion_proteins(joined)
        return rows.filter(has_protein).select(["protein_id", "peptide_id"]).cast(_PAIRS)

    def _validate_decoy_deletion_proteins(self, joined: pa.Table) -> None:
        """In a search space (whose decoy proteins are named
        ``DECOY_<accession>``, ``DECOY<n>_<accession>`` for set n), a decoy's
        deletion row without a span names a decoy protein of the decoy's own
        set, made from a protein its deletion has a row on, with the same
        parent and run, wherever that protein and that deletion are held
        (where either was subset away, there is nothing to compare). Until
        2026-12-25 a set-0 decoy's row moved to ``DECOY1_B`` or to another
        target protein's decoy was accepted, and a protein subset then lost
        the decoy (Codex's second review of §2, M10)."""
        from constellation.massspec.library.search_space import SEARCH_SPACE_METADATA_KEY

        if SEARCH_SPACE_METADATA_KEY not in self.metadata_extras:
            return
        # A search space makes every such row with its decoy protein, the
        # deletion it was made from and its set: a row missing one passed
        # every check below that compares it (a null protein, decoy_of or
        # set is not compared), and a protein subset then lost the decoy or
        # its family took another namespace (Codex's third review of §2,
        # M15). Where the deletion itself was subset away, its id is still
        # recorded (a record, not a link).
        unspanned = joined.filter(pc.invert(joined.column("spanned")))
        for column, what in (
            ("protein_id", "the decoy protein it is on"),
            ("decoy_of", "the deletion it was made from (decoy_of)"),
            ("decoy_set", "its decoy set"),
        ):
            if unspanned.column(column).null_count:
                sample = unspanned.filter(pc.is_null(unspanned.column(column))).column("peptide_id")
                raise ValueError(
                    f"a search space's deletion decoys name {what} in every row; "
                    f"{sample.unique().slice(0, 3).to_pylist()} do not"
                )
        rows = joined.filter(pc.and_(pc.invert(joined.column("spanned")), pc.is_valid(joined.column("protein_id"))))
        if not rows.num_rows:
            return
        accession_of = self.proteins.select(["protein_id", "accession"])
        rows = rows.join(accession_of, keys="protein_id", join_type="left outer")
        cols = ["accession", "decoy_set", "decoy_of", "parent_sequence", "position", "run_length", "residue"]
        distinct = rows.select(cols).group_by(cols).aggregate([])
        targets = self.proteins.filter(pc.invert(pc.fill_null(self.proteins.column("is_decoy"), False)))
        # Sequences stay with the target proteins, looked up once per
        # distinct (accession, parent) pair: joined onto every decoy row,
        # one protein sequence a row, they raised a load's peak memory by
        # 21-35 % at 300-900 proteins (the second Claude review of §2's
        # fourth round, boundaries F2, science F1).
        sequences = targets.select(["accession", "sequence"])
        targets = targets.select(["accession", "protein_id"]).rename_columns(["source_accession", "source_protein"])
        key = ["decoy_of", "source_protein", "parent_sequence", "position", "run_length", "residue"]
        held = self.peptide_deletions.filter(pc.is_valid(self.peptide_deletions.column("start")))
        held = held.select(["peptide_id", "protein_id", "parent_sequence", "position", "run_length", "residue"])
        held = held.rename_columns(key).group_by(key).aggregate([])
        held_peptides = self.peptides.column("peptide_id").combine_chunks()
        for decoy_set in distinct.column("decoy_set").unique().to_pylist():
            of_set = distinct.filter(
                pc.is_null(distinct.column("decoy_set")) if decoy_set is None
                else pc.equal(distinct.column("decoy_set"), decoy_set)
            )  # fmt: skip
            prefix = "DECOY_" if not decoy_set else f"DECOY{decoy_set}_"
            named = pc.fill_null(pc.starts_with(of_set.column("accession"), prefix), False)
            if not pc.all(named).as_py():
                sample = of_set.filter(pc.invert(named)).column("accession").slice(0, 3).to_pylist()
                raise ValueError(
                    f"decoys of decoy set {decoy_set} have deletion rows on proteins {sample}, which are not "
                    f"decoy proteins of their set ({prefix}<accession>)"
                )
            of_set = of_set.append_column(
                "source_accession", pc.utf8_slice_codeunits(of_set.column("accession"), len(prefix))
            )
            sourced = of_set.join(targets, keys="source_accession", join_type="inner")
            # Where the source protein is held, its sequence holds the row's
            # parent, whatever decoy_of says: a dangling decoy_of (999, not
            # held) skipped the comparison below, and a decoy's rows moved to
            # another protein's decoy then passed (the Claude review of §2's
            # third fix round, boundaries F3).
            self._check_parents_on_sources(sourced, sequences)
            # Where the source protein and the deletion are held, the row is one of the deletion's.
            compared = sourced.filter(pc.is_in(pc.field("decoy_of"), value_set=held_peptides))
            if not compared.num_rows:
                continue
            missing = compared.select(key).join(held, keys=key, join_type="left anti")
            if missing.num_rows:
                raise ValueError(
                    "decoys' deletion rows name runs their deletions have no row of on the source protein: "
                    f"{missing.slice(0, 3).to_pylist()}"
                )

    @staticmethod
    def _check_parents_on_sources(sourced: pa.Table, sequences: pa.Table) -> None:
        """Refuses a decoy's deletion row whose parent is not in the
        sequence of the target protein its decoy protein names (where that
        protein's sequence is held). ``sequences`` is the target proteins'
        (accession, sequence); each is read once, for the distinct
        (accession, parent) pairs of ``sourced``, never joined onto its rows."""
        pairs = sourced.select(["source_accession", "parent_sequence"]).group_by(
            ["source_accession", "parent_sequence"]
        ).aggregate([])
        if not pairs.num_rows:
            return
        accessions = pairs.column("source_accession").unique()
        held = sequences.filter(
            pc.and_(pc.is_in(sequences.column("accession"), value_set=accessions), pc.is_valid(sequences.column("sequence")))
        )
        sequences_of: dict[str, list[str]] = {}
        for accession, sequence in zip(held.column("accession").to_pylist(), held.column("sequence").to_pylist(), strict=True):
            sequences_of.setdefault(accession, []).append(sequence)
        bad = [
            (accession, parent)
            for accession, parent in zip(
                pairs.column("source_accession").to_pylist(), pairs.column("parent_sequence").to_pylist(), strict=True
            )
            # Every sequence held under the accession holds the parent (a
            # library may hold an accession twice; each is compared, as
            # before); an accession with no sequence held is not compared.
            if any(parent not in sequence for sequence in sequences_of.get(accession, ()))
        ]
        if bad:
            raise ValueError(
                "decoys' deletion rows name parents their decoy protein's target protein does not hold "
                f"(accession, parent): {bad[:3]}"
            )

    # ── views ───────────────────────────────────────────────────────
    @property
    def n_proteins(self) -> int:
        return self.proteins.num_rows

    @property
    def n_peptides(self) -> int:
        return self.peptides.num_rows

    @property
    def n_precursors(self) -> int:
        return self.precursors.num_rows

    @property
    def n_fragments(self) -> int:
        return self.fragments.num_rows

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.metadata_extras)

    def with_metadata(self, extras: dict[str, Any]) -> Library:
        merged = dict(self.metadata_extras)
        merged.update(extras)
        return replace(self, metadata_extras=merged)

    # ── derived structures ──────────────────────────────────────────
    def to_network(
        self,
        tier: Literal["protein-peptide", "peptide-precursor", "full"],
    ) -> Network:
        if tier == "protein-peptide":
            return _bipartite_network(
                self.proteins, "protein_id", "protein",
                self.peptides, "peptide_id", "peptide",
                self.protein_peptide, "protein_id", "peptide_id",
            )
        if tier == "peptide-precursor":
            edges = _peptide_precursor_edges(self.precursors)
            return _bipartite_network(
                self.peptides, "peptide_id", "peptide",
                self.precursors, "precursor_id", "precursor",
                edges, "peptide_id", "precursor_id",
            )
        if tier == "full":
            return _full_directed_network(
                self.proteins, self.peptides, self.precursors,
                self.protein_peptide,
            )
        raise ValueError(
            f"unknown tier {tier!r}; "
            "expected 'protein-peptide' | 'peptide-precursor' | 'full'"
        )

    def subset_proteins(self, protein_ids: Iterable[int]) -> Library:
        """The library of these proteins, their decoy proteins (the decoys a
        search space made of them, named ``DECOY_<accession>`` or
        ``DECOY<n>_<accession>``), and the peptides with an edge to one of
        them, with what those peptides need. A decoy is kept by its own
        edges, so one whose target was filtered away is kept with its
        protein (until 2026-11-10 a peptide-level decoy had no protein and
        followed its target through ``decoy_of``, so it was lost with it);
        a decoy with no protein edge at all (a library made otherwise) still
        follows the target it was made from. A search space made by older
        code, whose decoys may have no proteins, is refused
        (``search_space.check_search_space_layout``; warned about from
        2026-11-11, review of 2026-11-10, B8, when it was subset without a
        word, losing decoys; refused since decision 124)."""
        from constellation.massspec.library.search_space import check_search_space_layout

        check_search_space_layout(self)
        named = pa.array(list(protein_ids), type=pa.int64())
        proteins = self.proteins
        chosen = proteins.filter(pc.is_in(proteins.column("protein_id"), value_set=named))
        accessions = set(chosen.column("accession").to_pylist())
        decoy_rows = proteins.filter(pc.fill_null(proteins.column("is_decoy"), False))
        theirs = [
            pid for pid, acc in zip(decoy_rows.column("protein_id").to_pylist(),
                                    decoy_rows.column("accession").to_pylist(), strict=True)  # fmt: skip
            if _DECOY_PREFIX.sub("", acc, count=1) in accessions
        ]
        keep_proteins = pc.unique(pa.concat_arrays([named, pa.array(theirs, pa.int64())]))
        protein_mask = pc.is_in(
            self.proteins.column("protein_id"), value_set=keep_proteins
        )
        new_proteins = self.proteins.filter(protein_mask)

        edge_mask = pc.is_in(
            self.protein_peptide.column("protein_id"), value_set=keep_proteins
        )
        new_pp_edges = self.protein_peptide.filter(edge_mask)

        with_edges = pc.unique(new_pp_edges.column("peptide_id").combine_chunks())
        # A decoy with no protein edge at all follows the target it was made from.
        edged = pc.unique(self.protein_peptide.column("peptide_id").combine_chunks())
        unedged = pc.invert(pc.is_in(self.peptides.column("peptide_id"), value_set=edged))
        follows = pc.and_(unedged, pc.fill_null(pc.is_in(self.peptides.column("decoy_of"), value_set=with_edges), False))
        keep_peptides = pc.unique(
            pa.chunked_array(
                [with_edges, self.peptides.filter(follows).column("peptide_id").combine_chunks()],
                type=pa.int64(),
            ).combine_chunks()
        )
        peptide_mask = pc.is_in(
            self.peptides.column("peptide_id"), value_set=keep_peptides
        )
        new_peptides = self.peptides.filter(peptide_mask)

        precursor_mask = pc.is_in(
            self.precursors.column("peptide_id"), value_set=keep_peptides
        )
        new_precursors = self.precursors.filter(precursor_mask)

        keep_precursors = new_precursors.column("precursor_id").combine_chunks()
        fragment_mask = pc.is_in(
            self.fragments.column("precursor_id"), value_set=keep_precursors
        )
        new_fragments = self.fragments.filter(fragment_mask)

        return replace(
            self,
            proteins=new_proteins,
            peptides=new_peptides,
            precursors=new_precursors,
            fragments=new_fragments,
            protein_peptide=new_pp_edges,
            peptide_spans=self.peptide_spans.filter(
                pc.is_in(self.peptide_spans.column("protein_id"), value_set=keep_proteins)
            ),
            span_peptide=self.span_peptide.filter(
                pc.is_in(self.span_peptide.column("protein_id"), value_set=keep_proteins)
            ),
            peptide_modifications=self.peptide_modifications.filter(
                pc.is_in(self.peptide_modifications.column("peptide_id"), value_set=keep_peptides)
            ),
            # A row is kept with its protein: a decoy's names its decoy
            # protein, so it keeps the parents of the proteins kept (until
            # 2026-12-25 a decoy's row named none and kept every parent;
            # Codex's review of §2, M2). A row naming no protein (a library
            # made otherwise) is kept with its peptide.
            peptide_deletions=self.peptide_deletions.filter(
                pc.and_(
                    pc.is_in(self.peptide_deletions.column("peptide_id"), value_set=keep_peptides),
                    pc.or_(
                        pc.is_null(self.peptide_deletions.column("protein_id")),
                        pc.is_in(self.peptide_deletions.column("protein_id"), value_set=keep_proteins),
                    ),
                )
            ),
        )

    def subset_precursors(self, precursor_ids: Iterable[int] | pa.Array | pa.ChunkedArray) -> Library:
        """The library holding only these precursors and what they need:
        their fragments; the peptides left with a precursor; those
        peptides' modification rows, deletion rows, span edges and protein
        edges, and the spans still making one or parent to one. Proteins are
        kept. A decoy is kept without
        its target (``decoy_of`` is a record, not a link; until 2026-11-07
        a decoy whose target had no precursor left was dropped). A stale
        search space is refused (decision 124)."""
        from constellation.massspec.library.search_space import check_search_space_layout

        check_search_space_layout(self)
        if isinstance(precursor_ids, pa.ChunkedArray):
            precursor_ids = precursor_ids.combine_chunks()
        elif not isinstance(precursor_ids, pa.Array):
            precursor_ids = pa.array(list(precursor_ids), type=pa.int64())
        precursors = self.precursors.filter(pc.is_in(self.precursors.column("precursor_id"), value_set=precursor_ids))
        with_precursor = pc.unique(precursors.column("peptide_id").combine_chunks())
        peptides = self.peptides.filter(pc.is_in(self.peptides.column("peptide_id"), value_set=with_precursor))
        keep = peptides.column("peptide_id").combine_chunks()
        precursors = precursors.filter(pc.is_in(precursors.column("peptide_id"), value_set=keep))
        span_peptide = self.span_peptide.filter(pc.is_in(self.span_peptide.column("peptide_id"), value_set=keep))
        deletions = self.peptide_deletions.filter(pc.is_in(self.peptide_deletions.column("peptide_id"), value_set=keep))
        spans = self.peptide_spans
        if spans.num_rows:
            # A span stays while a kept peptide is made from it or is a deletion of it.
            parents = deletions.filter(pc.is_valid(deletions.column("start"))).select(list(SPAN_KEY))
            keys = pa.schema([(k, spans.schema.field(k).type) for k in SPAN_KEY])
            used = (
                pa.concat_tables([span_peptide.select(list(SPAN_KEY)).cast(keys), parents.cast(keys)])
                .group_by(list(SPAN_KEY))
                .aggregate([])
            )
            spans = spans.join(used, keys=list(SPAN_KEY), join_type="left semi")
            spans = spans.take(pc.sort_indices(spans, sort_keys=[(k, "ascending") for k in SPAN_KEY]))
        return replace(
            self,
            peptides=peptides,
            precursors=precursors,
            fragments=self.fragments.filter(
                pc.is_in(self.fragments.column("precursor_id"), value_set=precursors.column("precursor_id").combine_chunks())
            ),
            protein_peptide=self.protein_peptide.filter(pc.is_in(self.protein_peptide.column("peptide_id"), value_set=keep)),
            peptide_spans=spans,
            span_peptide=span_peptide,
            peptide_modifications=self.peptide_modifications.filter(
                pc.is_in(self.peptide_modifications.column("peptide_id"), value_set=keep)
            ),
            peptide_deletions=deletions,
        )


#: The precursor values a prediction carries onto a library, each unset
#: at −1 or null (a predictor that did not predict one leaves the source's).
_PREDICTED_PRECURSOR_VALUES = ("rt_predicted", "ccs_predicted", "charge_probability")


#: Bracketed text of a modified sequence (a modification's payload, which
#: may hold '+' and '/').
_BRACKETED_TEXT = re.compile(r"\[[^\]]*\]|\{[^}]*\}|<[^>]*>")
#: What, outside brackets, makes a modified sequence several chains ('//')
#: or several peptides ('+').
_SEVERAL = re.compile(r"/|\+")


def attach_predictions(source: Library, predicted: Library) -> tuple[Library, dict[str, int]]:
    """``source`` with ``predicted``'s fragments, retention times, CCS and
    charge probabilities.

    What a prediction of a library's own precursors should return: the
    source library, with everything it says about them (which are decoys
    and of what, the spans that make each peptide, each modification and
    why), not the flat library a predictor rebuilds from bare
    (sequence, charge) pairs. Precursors are matched on (modified
    sequence, charge); a predicted retention time, CCS or charge
    probability replaces the source's unless it is unset (null, NaN or
    exactly the −1.0 sentinel; a negative iRT is a value, and until
    2026-11-07 every negative value was taken as unset). An iRT of exactly
    −1.0 cannot be told from unset. A source precursor the predictor did
    not return (a modification the model cannot take, skipped) is left out,
    with what only it needed (:meth:`Library.subset_precursors`), and
    counted. Returns the library and the counts. Either library a stale
    search space is refused (decision 124; Codex's review of §2 at 21b0705,
    M4: a prediction of a stale space put onto a current one passed).
    """
    from constellation.massspec.library.search_space import check_search_space_layout

    check_search_space_layout(source)
    check_search_space_layout(predicted)
    values = list(_PREDICTED_PRECURSOR_VALUES)

    def keyed(lib: Library) -> pa.Table:
        return lib.precursors.select(["precursor_id", "peptide_id", "charge", *values]).join(
            lib.peptides.select(["peptide_id", "modified_sequence"]), keys="peptide_id"
        )

    src = keyed(source).select(["precursor_id", "modified_sequence", "charge"])
    got = keyed(predicted).select(["precursor_id", "modified_sequence", "charge", *values])
    got = got.rename_columns(["predicted_id", "modified_sequence", "charge", *(f"predicted_{v}" for v in values)])
    pairs = src.join(got, keys=["modified_sequence", "charge"], join_type="inner")
    out = source.subset_precursors(pairs.column("precursor_id"))

    at = pc.index_in(out.precursors.column("precursor_id"), value_set=pairs.column("precursor_id").combine_chunks())
    precursors = out.precursors
    for name in values:
        new = pc.take(pairs.column(f"predicted_{name}"), at)
        old = precursors.column(name)
        unset = pc.or_(pc.is_null(new, nan_is_null=True), pc.fill_null(pc.equal(new, -1.0), True))
        merged_values = pc.if_else(unset, old, new)
        precursors = precursors.set_column(precursors.schema.get_field_index(name), name, merged_values)
    fragments = predicted.fragments
    to = pc.index_in(fragments.column("precursor_id"), value_set=pairs.column("predicted_id").combine_chunks())
    fragments = fragments.set_column(
        fragments.schema.get_field_index("precursor_id"), "precursor_id", pc.take(pairs.column("precursor_id"), to)
    ).filter(pc.is_valid(to))
    counts = {
        "precursors": out.precursors.num_rows,
        "precursors_not_predicted": source.precursors.num_rows - out.precursors.num_rows,
        "fragments": fragments.num_rows,
    }
    # The source's own record (its search space, its id scheme) stays: the
    # prediction adds what it says about its predictions
    # (``x.massspec.prediction.*``, which replace the source's) and keys the
    # source has not (until 2026-12-25 every key of the prediction replaced
    # the source's, so a search space's record described the prediction's
    # own input; Codex's review of §2, L3).
    # The id scheme and the search-space record describe the source's own
    # ids and how they were made, so they are the source's whether it has
    # them or not: a prediction's were taken where the source had none, and
    # a sequentially numbered source then read as content-keyed (Codex's
    # second review of §2, M9).
    from constellation.massspec.library.ids import ID_SCHEME_METADATA_KEY
    from constellation.massspec.library.search_space import SEARCH_SPACE_METADATA_KEY

    source_owned = {ID_SCHEME_METADATA_KEY, SEARCH_SPACE_METADATA_KEY}
    merged = {
        **{
            k: v
            for k, v in predicted.metadata_extras.items()
            if k not in source.metadata_extras and k not in source_owned
        },
        **source.metadata_extras,
        **{k: v for k, v in predicted.metadata_extras.items() if k.startswith(_PREDICTION_METADATA_PREFIX)},
    }
    return replace(out, precursors=precursors, fragments=fragments, metadata_extras=merged), counts


#: The metadata a prediction owns (``library.prediction``, ``library.koina``).
_PREDICTION_METADATA_PREFIX = "x.massspec.prediction."


# ──────────────────────────────────────────────────────────────────────
# Validation helpers
# ──────────────────────────────────────────────────────────────────────


def _spelled_source(source: str, n_loss: str | None, c_loss: str | None, less: str | None) -> bool:
    """Whether a decoy's source (its target's sequence as spelled) is the
    deletion ``less`` (its parent less the run's residue and the row's
    losses), as written or less some of the row's losses: those its target
    writes rather than its route takes (a decoy is its target's molecule,
    written plainly)."""
    return any(
        _less_losses(source, n, c) == less
        for n in dict.fromkeys((None, n_loss)) for c in dict.fromkeys((None, c_loss))
    )


def _less_losses(sequence: str, n_loss: str | None, c_loss: str | None) -> str | None:
    """``sequence`` less the terminal residues ``n_loss`` and ``c_loss``
    remove (each a residue loss of ``RESIDUE_LOSS_RESIDUE``, which must be
    the residue there); None where one is not a residue loss, is not that
    residue's, or would leave nothing."""
    from constellation.core.sequence.protein import RESIDUE_LOSS_RESIDUE

    for loss, at in ((n_loss, 0), (c_loss, -1)):
        if loss is None:
            continue
        if RESIDUE_LOSS_RESIDUE.get(loss) is None or not sequence or sequence[at] != RESIDUE_LOSS_RESIDUE[loss]:
            return None
        sequence = sequence[1:] if at == 0 else sequence[:-1]
    return sequence or None


def _refuse_old_deletion_table(table: pa.Table) -> None:
    """Refuse a deletion table that says it is an older version than
    ``PEPTIDE_DELETION_TABLE``'s. Version 1 (2026-12-24 to 25, never on
    main) gave a decoy of a deletion no protein and ``run_length`` int16:
    cast to version 2 it read as version 2 without the decoy proteins that
    keep such a decoy through ``subset_proteins`` (Codex's second review of
    §2, H4). A table that names no version (made in memory) is cast."""
    from constellation.massspec.library.schemas import PEPTIDE_DELETION_SCHEMA_VERSION

    meta = table.schema.metadata or {}
    if meta.get(b"schema_name") != b"PeptideDeletionTable" or b"schema_version" not in meta:
        return
    try:
        version = int(meta[b"schema_version"])
    except ValueError:
        version = -1
    if version != PEPTIDE_DELETION_SCHEMA_VERSION:
        raise ValueError(
            f"this library's PEPTIDE_DELETION_TABLE is version {meta[b'schema_version'].decode(errors='replace')}, "
            f"and this code reads version {PEPTIDE_DELETION_SCHEMA_VERSION}: it was made by other code, and "
            "what it holds (the decoy proteins of deletion decoys) is not what this code builds; rebuild it "
            "with `massspec search-space`"
        )


def _check_unique(table: pa.Table, column: str) -> None:
    col = table.column(column)
    if pc.count_distinct(col, mode="all").as_py() == len(col):
        return
    counts = table.select([column]).group_by(column).aggregate([([], "count_all")])
    dups = counts.filter(pc.greater(counts.column("count_all"), 1)).column(column).to_pylist()
    raise ValueError(
        f"{column} contains duplicate values: "
        f"{dups[:5]}{'...' if len(dups) > 5 else ''}"
    )


def _check_unique_key(table: pa.Table, columns: Sequence[str], name: str) -> None:
    counts = table.select(list(columns)).group_by(list(columns)).aggregate([([], "count_all")])
    if counts.num_rows == table.num_rows:
        return
    dups = counts.filter(pc.greater(counts.column("count_all"), 1)).select(list(columns)).slice(0, 5)
    raise ValueError(f"{name} has duplicate {tuple(columns)}: {dups.to_pylist()}")


def _check_fk(
    table: pa.Table,
    column: str,
    valid_ids: pa.Array | pa.ChunkedArray,
    target_name: str,
) -> None:
    values = table.column(column)
    if isinstance(valid_ids, pa.ChunkedArray):
        valid_ids = valid_ids.combine_chunks()
    present = pc.is_in(values, value_set=valid_ids)
    if pc.all(present).as_py() in (True, None):
        return
    missing = pc.unique(values.filter(pc.invert(present))).to_pylist()
    sample = sorted(missing)[:5]
    raise ValueError(
        f"{column} references ids not present in {target_name}: "
        f"{sample}{'...' if len(missing) > 5 else ''}"
    )


def _sorted_pairs(t: pa.Table) -> pa.Table:
    t = t.select(["protein_id", "peptide_id"]).cast(_PAIRS)
    return t.take(pc.sort_indices(t, sort_keys=[("protein_id", "ascending"), ("peptide_id", "ascending")])).combine_chunks()


# ──────────────────────────────────────────────────────────────────────
# Network projection helpers
# ──────────────────────────────────────────────────────────────────────


def _peptide_precursor_edges(precursors: pa.Table) -> pa.Table:
    return pa.table(
        {
            "peptide_id": precursors.column("peptide_id"),
            "precursor_id": precursors.column("precursor_id"),
        }
    )


def _bipartite_network(
    a_nodes: pa.Table,
    a_id_col: str,
    a_tier: str,
    b_nodes: pa.Table,
    b_id_col: str,
    b_tier: str,
    edges: pa.Table,
    edge_a_col: str,
    edge_b_col: str,
) -> Network:
    a_prefix = _TIER_PREFIXES[a_tier]
    b_prefix = _TIER_PREFIXES[b_tier]
    a_ids = [f"{a_prefix}:{i}" for i in a_nodes.column(a_id_col).to_pylist()]
    b_ids = [f"{b_prefix}:{i}" for i in b_nodes.column(b_id_col).to_pylist()]
    nodes = pa.table(
        {
            "id": a_ids + b_ids,
            "tier": [a_tier] * len(a_ids) + [b_tier] * len(b_ids),
        }
    )
    src = [f"{a_prefix}:{i}" for i in edges.column(edge_a_col).to_pylist()]
    dst = [f"{b_prefix}:{i}" for i in edges.column(edge_b_col).to_pylist()]
    edges_tbl = pa.table({"src": src, "dst": dst})
    return Network(nodes, edges_tbl, directed=False)


def _full_directed_network(
    proteins: pa.Table,
    peptides: pa.Table,
    precursors: pa.Table,
    protein_peptide: pa.Table,
) -> Network:
    p_ids = [f"P:{i}" for i in proteins.column("protein_id").to_pylist()]
    k_ids = [f"K:{i}" for i in peptides.column("peptide_id").to_pylist()]
    c_ids = [f"C:{i}" for i in precursors.column("precursor_id").to_pylist()]
    nodes = pa.table(
        {
            "id": p_ids + k_ids + c_ids,
            "tier": (
                ["protein"] * len(p_ids)
                + ["peptide"] * len(k_ids)
                + ["precursor"] * len(c_ids)
            ),
        }
    )

    pp_src = [f"P:{i}" for i in protein_peptide.column("protein_id").to_pylist()]
    pp_dst = [f"K:{i}" for i in protein_peptide.column("peptide_id").to_pylist()]
    kc_src = [f"K:{i}" for i in precursors.column("peptide_id").to_pylist()]
    kc_dst = [f"C:{i}" for i in precursors.column("precursor_id").to_pylist()]
    edges = pa.table(
        {
            "src": pp_src + kc_src,
            "dst": pp_dst + kc_dst,
            "kind": (
                ["protein->peptide"] * len(pp_src)
                + ["peptide->precursor"] * len(kc_src)
            ),
        }
    )
    return Network(nodes, edges, directed=True)


# ──────────────────────────────────────────────────────────────────────
# assign_ids — convenience builder
# ──────────────────────────────────────────────────────────────────────


def assign_ids(
    *,
    proteins: Sequence[dict[str, Any]],
    peptides: Sequence[dict[str, Any]],
    precursors: Sequence[dict[str, Any]],
    fragments: Sequence[dict[str, Any]] = (),
    protein_peptide: Sequence[tuple[str, str]] = (),
    metadata: dict[str, Any] | None = None,
) -> Library:
    """Build a ``Library`` from records keyed by symbolic identifiers.

    ``proteins``    rows with at least ``accession``; optional ``sequence``
                    (nullable per PROTEIN_TABLE) and ``description``.
                    ``protein_id`` is assigned sequentially in input order.
    ``peptides``    rows with at least ``modified_sequence`` (a ProForma
                    2.0 string); ``sequence`` auto-derived via
                    ``parse_proforma(modseq).sequence`` when omitted.
                    Symbolic key = ``modified_sequence``.
    ``precursors``  rows with ``modified_sequence`` (or ``peptide_key``),
                    ``charge``, ``precursor_mz``; optional
                    ``rt_predicted`` / ``ccs_predicted`` (default -1.0).
                    Symbolic key = ``(modified_sequence, charge)``.
    ``fragments``   rows with ``modified_sequence``, ``charge`` (the
                    parent precursor's), and the LIBRARY_FRAGMENT_TABLE
                    fields (``ion_type``, ``position``, ion ``charge``,
                    optional ``loss_id``, ``mz_theoretical``,
                    ``intensity_predicted``, optional ``annotation``).
                    ``ion_type`` / ``position`` / ``charge`` may be
                    ``None`` (or absent) for partial-ID rows whose raw
                    annotation didn't structurally resolve; the raw
                    string rides in ``annotation`` for later re-parsing.
                    To disambiguate parent-charge from fragment-charge,
                    use ``precursor_charge`` and ``charge`` (fragment).
    ``protein_peptide`` iterable of ``(accession, modified_sequence)``.
    """
    proteins_rows = [
        {
            "protein_id": i,
            "accession": p["accession"],
            "sequence": p.get("sequence"),
            "description": p.get("description"),
        }
        for i, p in enumerate(proteins)
    ]
    accession_to_id = {p["accession"]: p["protein_id"] for p in proteins_rows}

    peptides_rows: list[dict[str, Any]] = []
    modseq_to_id: dict[str, int] = {}
    for i, k in enumerate(peptides):
        modseq = k["modified_sequence"]
        seq = k.get("sequence")
        # A supplied sequence is taken as it is, but a modified sequence of
        # several chains ('//') or several peptides ('+') is parsed and
        # refused whatever was supplied: until the third Claude review of
        # §2 only a derived sequence was, so PEPKTIDE//KR and PEPTIDE+ACDEK
        # with sequence= made a library (boundaries F6).
        supplied = seq
        if seq is not None and _SEVERAL.search(_BRACKETED_TEXT.sub("", modseq)):
            seq = None
        if seq is None:
            try:
                parsed = parse_proforma(modseq)
            except ProFormaSyntaxError as exc:
                raise ValueError(
                    f"modified_sequence {modseq!r} is not valid ProForma 2.0: {exc}"
                ) from exc
            if isinstance(parsed, MultiPeptidoform):
                # ``A//B``: several chains, which a library peptide is not
                # (an AttributeError before; the second Claude review of
                # §2's fourth round, science F6).
                raise ValueError(
                    f"modified_sequence {modseq!r} holds several chains ('//'); a library peptide is one chain"
                )
            if parsed.charge is not None or parsed.adducts:
                # ``PEPTIDEK/2``: a precursor's charge, not a peptide's (it
                # was kept, and families merged it with ``PEPTIDEK`` while
                # content ids refused the pair; the fourth Claude review of
                # §2, boundaries I2).
                raise ValueError(
                    f"modified_sequence {modseq!r} holds a charge ('/'); a library peptide has none, its "
                    "precursors their charge"
                )
            seq = parsed.sequence
            if supplied is not None and supplied != seq:
                raise ValueError(f"sequence {supplied!r} is not that of modified_sequence {modseq!r} ({seq!r})")
        peptides_rows.append(
            {"peptide_id": i, "sequence": seq, "modified_sequence": modseq}
        )
        modseq_to_id[modseq] = i

    precursors_rows: list[dict[str, Any]] = []
    pkey_to_id: dict[tuple[str, int], int] = {}
    for i, c in enumerate(precursors):
        modseq = c["modified_sequence"]
        charge = int(c["charge"])
        precursors_rows.append(
            {
                "precursor_id": i,
                "peptide_id": modseq_to_id[modseq],
                "charge": charge,
                "precursor_mz": float(c["precursor_mz"]),
                "rt_predicted": float(c.get("rt_predicted", -1.0)),
                "ccs_predicted": float(c.get("ccs_predicted", -1.0)),
            }
        )
        pkey_to_id[(modseq, charge)] = i

    fragment_rows: list[dict[str, Any]] = []
    for f in fragments:
        modseq = f["modified_sequence"]
        parent_charge = int(f["precursor_charge"])
        fragment_rows.append(
            {
                "precursor_id": pkey_to_id[(modseq, parent_charge)],
                # ion_type / position / charge stay NULL when the source
                # couldn't structurally resolve the annotation — see the
                # nullability rationale on LIBRARY_FRAGMENT_TABLE. Coercing
                # None through int() here would reject exactly the
                # partial-ID rows the schema exists to preserve.
                "ion_type": _opt_int(f.get("ion_type")),
                "position": _opt_int(f.get("position")),
                "charge": _opt_int(f.get("charge")),
                "loss_id": f.get("loss_id"),
                "mz_theoretical": float(f["mz_theoretical"]),
                "intensity_predicted": float(f.get("intensity_predicted", -1.0)),
                "annotation": f.get("annotation"),
            }
        )

    pp_rows = [
        {
            "protein_id": accession_to_id[acc],
            "peptide_id": modseq_to_id[modseq],
        }
        for acc, modseq in protein_peptide
    ]

    return Library(
        proteins=_to_table(proteins_rows, PROTEIN_TABLE),
        peptides=_to_table(peptides_rows, PEPTIDE_TABLE),
        precursors=_to_table(precursors_rows, PRECURSOR_TABLE),
        fragments=_to_table(fragment_rows, LIBRARY_FRAGMENT_TABLE),
        protein_peptide=_to_table(pp_rows, PROTEIN_PEPTIDE_EDGE),
        metadata_extras=dict(metadata or {}),
    )


def _opt_int(value: Any) -> int | None:
    """``int(value)``, passing ``None`` through unchanged."""
    return None if value is None else int(value)


def _to_table(rows: Sequence[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    if not rows:
        return schema.empty_table()
    return pa.Table.from_pylist(list(rows), schema=schema)


__all__ = ["Library", "assign_ids", "attach_predictions"]
