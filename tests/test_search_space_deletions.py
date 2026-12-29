"""Single-residue deletions as a search-space stage, and family keys
(``docs/plans/ladder-evidence.md`` §2, "Design (2026-12-24)" and "§2 as
built, revised after Codex's review"; that review's own cases are in
``test_search_space_deletions_review.py``)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pyarrow.compute as pc
import pytest

from constellation.massspec.library.decoys import DecoySet
from constellation.massspec.library.families import peptide_families
from constellation.massspec.library.ids import with_content_ids
from constellation.massspec.library.io import load_library, save_library
from constellation.massspec.library.search_space import (
    SEARCH_SPACE_METADATA_KEY,
    Deletions,
    Digestion,
    ModRule,
    SearchSpaceBudgetError,
    SearchSpaceSettings,
    build_search_space,
    count_search_space,
    deletions_of,
    search_space_key,
)

# ── byte identity with deletions off ─────────────────────────────────

#: Proteins for the byte-identity check: a protein N-terminus with an
#: initiator Met, I/L twins (PEPTIDEK / PEPTLDEK), runs (GGG, PPP),
#: methionines, a cysteine and an albumin-like start.
BASELINE_PROTEINS = {
    "PA": "MPEPTIDEKAGGGLMSTWKPPPLEDMAKQVLDIMSER",
    "PB": "SAKPEPTLDEKVNEMTEFAKLLTEMQRYCAK",
    "PC": "MKWVTFISLLLLFSSAYSRGVFRRDTHK",
}


def _write_baseline_fasta(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "baseline.fasta"
    path.write_text("".join(f">{acc}\n{seq}\n" for acc, seq in BASELINE_PROTEINS.items()))
    return path


def _baseline_settings(**kw) -> SearchSpaceSettings:
    base = dict(
        digestion=Digestion(missed_cleavages=1, min_length=5, max_length=30),
        rules=(
            ModRule.parse("Carbamidomethyl@C", "fixed"),
            ModRule.parse("Oxidation@M:max=2", "variable"),
            ModRule.parse("Acetyl@Protein N-term", "variable"),
        ),
        charges=(2, 3),
        min_mz=0.0,
        max_mz=1e9,
        decoys=(DecoySet("reverse-interior", 0), DecoySet("shuffle-interior", 1, 7)),
    )
    base.update(kw)
    return SearchSpaceSettings(**base)


BASELINE_CONFIGS = {
    "peptide_decoys": _baseline_settings(),
    # without initiator-Met excision since decision 126 (2026-12-29, the
    # Claude review of decision 125, M-2): reverse-protein is refused beside
    # it, so main's digests here are of this configuration, built by main
    "reverse_protein": _baseline_settings(
        decoys=(DecoySet("reverse-protein"),),
        digestion=Digestion(missed_cleavages=1, min_length=5, max_length=30, excise_initiator_met=False),
    ),
    "labelled_windowed": _baseline_settings(
        labels=(("PB", ("13C", "15N")), ("PB", ())), min_mz=400.0, max_mz=900.0, charges=(2, 3, 4)
    ),
}


def library_digest(library) -> dict[str, str]:
    """A SHA-256 per table of its values and its schema (each column's type,
    nullability and metadata, and the schema's metadata), and one of the
    metadata with input paths reduced to file names: independent of the
    Parquet writer's version, which a file's bytes are not. (The schema was
    added 2026-12-25, after Codex's review of §2, L5.)"""
    out = {}
    for name in ("proteins", "peptides", "precursors", "fragments", "protein_peptide",
                 "peptide_spans", "span_peptide", "peptide_modifications"):  # fmt: skip
        table = getattr(library, name)
        schema = table.schema
        text = json.dumps(
            {
                "types": [f"{f.name}:{f.type}" for f in schema],
                "nullable": [f.nullable for f in schema],
                "field_metadata": [sorted((f.metadata or {}).items()) for f in schema],
                "schema_metadata": sorted((schema.metadata or {}).items()),
                "values": table.to_pydict(),
            },
            sort_keys=True,
            default=repr,
        )
        out[name] = hashlib.sha256(text.encode()).hexdigest()
    meta = json.loads(json.dumps(library.metadata, default=repr))
    # A mode's revision (``search_space.MODE_REVISIONS``, 2026-12-25) is what
    # tells a reverse-protein space made since from one made before; the
    # rest of the record is main's.
    meta.get("x.constellation.search_space", {}).pop("revisions", None)
    # A labelled space says what of it is experimental since the fifth
    # Claude review of §2 (F5); the rest of its record is main's.
    meta.pop("x.massspec.search_space.experimental", None)
    # The budgets are opt-in since 2026-12-28 (decision 115): main recorded
    # its default 5M of each, a space now records none; the rest is main's.
    recorded = meta.get("x.constellation.search_space", {}).get("settings", {})
    for name in ("max_peptidoforms", "max_precursors"):
        if recorded.get(name) is None:
            recorded[name] = 5_000_000
    # The layout is 3 since 2026-12-28 (decision 117: I and L two residues
    # in decoys), 4 since decision 123 (I/L classes in decoy making); none of
    # these spaces holds an I/L twin, so the rest is main's, layout 2.
    if meta.get("x.constellation.search_space", {}).get("layout") in (3, 4):
        meta["x.constellation.search_space"]["layout"] = 2
    for record in meta.get("x.constellation.search_space", {}).get("inputs", []):
        record["path"] = Path(record["path"]).name
    out["metadata"] = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    return out


#: ``library_digest`` of each ``BASELINE_CONFIGS`` search space as main's
#: code (``7a7674b``, before deletions existed) built it.
MAIN_DIGESTS = {
    "peptide_decoys": {
        "proteins": "b91e3a0155f10ac00171d9bc70b108ddf770ce0ec6217bc5d749e96374cb0b35",
        "peptides": "118c4c37f9cffc24a1d4584b749b15af971b6c9e9519eb6c6b2f5d8e5297b493",
        "precursors": "1b23f49d3202a9019d9cd10929c20706eac98f8b4f1bb9f465e3430a5c3ad2a9",
        "fragments": "d141daa82cc5ede93fea3f6a10fe01db05e329461dc81281316bcc8e51970f09",
        "protein_peptide": "10dc95ab0a2718575270a73b16c428230cab34618df01d0fea6a4f31ffd96ffd",
        "peptide_spans": "e7a9a44fcd7b2b257863971bf7b5eecfa224562fcc0892d31e673e34159a8442",
        "span_peptide": "aa321310817dfbeb50e7321a27aad9834e828bbafbdcdaea1c35336fcbd2550f",
        "peptide_modifications": "f1da976bc40a6499294c256d05c6fcb2fdcdad656e47274c92dfdda403eefccd",
        "metadata": "8de04f57811a20a6e836268f96ef90c6e7187c0f9106325e9976312a547241c3",
    },
    "reverse_protein": {
        "proteins": "14463a436995dbc893370993374271308fd59b4dabc0a6b4b3537ebf745368e2",
        "peptides": "e8997a90e1d711312747e46575a0e2bf6a69891ecda660aee8936457f7730639",
        "precursors": "a5e6c9306f8f1338e9a15858bf9f996224cdaf0005fe2fd92037373dded8bfd5",
        "fragments": "d141daa82cc5ede93fea3f6a10fe01db05e329461dc81281316bcc8e51970f09",
        "protein_peptide": "0dec18feaf55ba96dec8a8075dbeb4ce44b17a26b9ab7221f04cda0a442e1ab7",
        "peptide_spans": "c99da9eeea866b1e56a9c0cb6699ec9999d818bf3473a7706ab79f0e717fa094",
        "span_peptide": "b5750f6a09580f601c7d57a83b0d3655a50cba04d562188c0672c34611e29660",
        "peptide_modifications": "c025860f2f0fe4a14bd8913089a94fd8f63c1d8d87e8c6a20d57f214205a61d8",
        "metadata": "56a3b42fb152e3dc48b4304b189a7a0c6de1d0e4c8b6cb436bbce3e83b48476c",
    },
    "labelled_windowed": {
        "proteins": "b91e3a0155f10ac00171d9bc70b108ddf770ce0ec6217bc5d749e96374cb0b35",
        "peptides": "5e9a9c06052bb0a0a93acc5aeca2b1db60962458ca034fcd13945aee2d4229b7",
        "precursors": "8f7f4ed9c6d2a6616186f47764a92d885eebdbadc6b6d93265e96aa7b33a1c01",
        "fragments": "d141daa82cc5ede93fea3f6a10fe01db05e329461dc81281316bcc8e51970f09",
        "protein_peptide": "45873559e1dddeaa368fc2a546aee0ed99fb18fdc6be1d2c042537b59001bcf9",
        "peptide_spans": "d7f0b25aeb9060c88a1c4770cc98f74a80e0f5a25cfd29fcd8781e73c0658af5",
        "span_peptide": "045c6eb76b9587ed9e0b0c620c0ac1e05e1f60389d9c96e4edf6d4e18e89baa7",
        "peptide_modifications": "7b1ef08aca4586467356062eca902e3a2c9dada213babd9f5f0c8023bd19fd85",
        "metadata": "d73d8f3cde48185885f7a26eb659d1326c959ab1bc496ea3ad0d6a5d04ebbd6f",
    },
}

#: Their stage keys on main's code: deletions off adds nothing to the key.
MAIN_KEYS = {
    "peptide_decoys": "1b29b0083458e126a5c9c9b90c31ce3b",
    "reverse_protein": "6a0bf1e78206d16e2a482cd83129b890",
    "labelled_windowed": "c2aa66e6301aa166a1b90c521e4f71de",
}


class _WithEdges:
    """A library read with another SPAN_PEPTIDE_EDGE (a Library would cast
    it back to its schema)."""

    def __init__(self, library, span_peptide) -> None:
        self._library, self.span_peptide = library, span_peptide

    def __getattr__(self, name):
        return getattr(self._library, name)


@pytest.mark.parametrize("name", sorted(BASELINE_CONFIGS))
def test_without_deletions_the_output_is_mains(name: str, tmp_path: Path) -> None:
    fasta = _write_baseline_fasta(tmp_path)
    settings = BASELINE_CONFIGS[name]
    library = build_search_space([fasta], settings)
    # SPAN_PEPTIDE_EDGE gained n_loss / c_loss in the tenth Claude review of
    # §2, null on every edge of a space without a residue loss: with them
    # dropped, main's bytes
    edges = library.span_peptide
    assert edges.column("n_loss").null_count == edges.num_rows == edges.column("c_loss").null_count
    assert library_digest(_WithEdges(library, edges.drop_columns(["n_loss", "c_loss"]))) == MAIN_DIGESTS[name]
    # A reverse-protein space has a revision of its own since Codex's second
    # review of §2 (H4): one main made is rebuilt on --resume, since the
    # first review's H2 changed what such a space holds where a reversed
    # protein makes a target's sequence. A labelled space's key holds which
    # labels each input's name binds, even none, since the third review
    # (H7): main's held none, and one main made from a file a label bound
    # resumed as a byte-identical file of another name. Every other key is
    # main's.
    revisions = library.metadata["x.constellation.search_space"].get("revisions")
    # A labelled space has the labels revision (the fifth Claude review of
    # §2, F5: its metadata says it is experimental), 2 since the tenth (its
    # experimental record no longer lists a light entry, boundaries F5).
    assert revisions == {"reverse_protein": {"reverse_protein": 2}, "labelled_windowed": {"labels": 3}}.get(name)
    # No key is main's since decision 115 (2026-12-28): a budget is not in
    # the key, and main's held its default, so a space main made is rebuilt
    # once on --resume. A budget given or not leaves the key as it is.
    assert search_space_key([fasta], settings) != MAIN_KEYS[name]
    assert search_space_key([fasta], replace(settings, max_peptidoforms=7, max_precursors=9)) == \
        search_space_key([fasta], settings)  # fmt: skip
    assert "deletions" not in settings.as_dict()
    save_library(library, tmp_path / name, format="parquet_dir")
    assert not (tmp_path / name / "peptide_deletions.parquet").exists()
    assert library.peptide_deletions.num_rows == 0


def test_deletions_enter_the_key_only_when_on(tmp_path: Path) -> None:
    fasta = _write_baseline_fasta(tmp_path)
    off = BASELINE_CONFIGS["peptide_decoys"]
    on = replace(off, deletions=Deletions())
    seven = replace(off, deletions=Deletions(min_parent_length=7))
    keys = {search_space_key([fasta], s) for s in (off, on, seven)}
    assert len(keys) == 3
    assert on.as_dict()["deletions"] == {"min_parent_length": 6}


# ── the synthetic pool ───────────────────────────────────────────────

#: One protein per peptide, as a synthetic pool is: PEPTIDEK / PEPTLDEK
#: (I = L), a permutation of PEPTIDEK's residues, two methionines, a run
#: of three prolines, and a parent of an E-run deletion that is
#: PEPTIDEK's reverse-interior decoy (PEDITPEK).
POOL = {
    "T1": "PEPTIDEK",
    "T2": "PEPTLDEK",
    "T3": "EPTPIDEK",
    "T4": "AMSAMEGLR",
    "T5": "SAPPPGLTK",
    "T6": "PEDITPEEK",
}


def _pool(tmp_path: Path, proteins: dict[str, str] = POOL, name: str = "pool.fasta") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / name
    path.write_text("".join(f">{acc}\n{seq}\n" for acc, seq in proteins.items()))
    return path


def _settings(**kw) -> SearchSpaceSettings:
    base = dict(
        digestion=Digestion(missed_cleavages=0, min_length=5, max_length=30, excise_initiator_met=False),
        rules=(ModRule.parse("Oxidation@M:max=3", "variable"),),
        charges=(2, 3),
        min_mz=0.0,
        max_mz=1e9,
        decoys=(DecoySet(),),
        deletions=Deletions(),
    )
    base.update(kw)
    return SearchSpaceSettings(**base)


def _rows(library, modseq: str) -> dict:
    t = library.peptides.filter(pc.equal(library.peptides.column("modified_sequence"), modseq))
    assert t.num_rows == 1, modseq
    return t.to_pylist()[0]


def _families(library) -> dict[str, dict]:
    fam = peptide_families(library).join(
        library.peptides.select(["peptide_id", "modified_sequence", "is_decoy"]), keys="peptide_id"
    )
    return {r["modified_sequence"]: r for r in fam.to_pylist()}


def _deletion_rows(library, peptide_id: int) -> list[dict]:
    d = library.peptide_deletions
    return d.filter(pc.equal(d.column("peptide_id"), peptide_id)).to_pylist()


def test_deletions_of_runs() -> None:
    assert deletions_of("SAPPPGLTK") == [
        (0, 1, "APPPGLTK"), (1, 1, "SPPPGLTK"), (2, 3, "SAPPGLTK"), (5, 1, "SAPPPLTK"),
        (6, 1, "SAPPPGTK"), (7, 1, "SAPPPGLK"), (8, 1, "SAPPPGLT"),
    ]  # fmt: skip
    assert deletions_of("AAA") == [(0, 3, "AA")]
    with pytest.raises(ValueError, match="at least 3"):
        Deletions(min_parent_length=2)


def test_the_pool_gives_the_expected_deletions_and_provenance(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    counts = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]
    deletions = lib.peptides.filter(pc.invert(lib.peptides.column("is_decoy")))
    # An oracle apart from deletions_of: every sequence less any one residue,
    # less those a target is (no terminal rule or label here sets a
    # deletion's forms apart from a target's; I and L two residues, decision
    # 114: an I/L twin of a target is a deletion of its own).
    targets = set(POOL.values())
    every = {seq[:i] + seq[i + 1 :] for seq in POOL.values() for i in range(len(seq))}
    expected = {d for d in every if d not in targets}
    held = set(deletions.column("sequence").to_pylist()) - set(POOL.values())
    assert held == expected
    # Every non-decoy peptide is a target or a deletion, and a deletion is a hypothesis.
    fam = _families(lib)
    for modseq, row in fam.items():
        if row["is_deletion"] and not row["is_decoy"]:
            assert _rows(lib, modseq)["decoy_set"] is None
    # The run of three prolines is one candidate, with the run's extent.
    pid = _rows(lib, "SAPPGLTK")["peptide_id"]
    acc = dict(zip(lib.proteins.column("protein_id").to_pylist(), lib.proteins.column("accession").to_pylist(), strict=True))
    rows = _deletion_rows(lib, pid)
    assert [(acc[r["protein_id"]], r["start"], r["end"], r["parent_sequence"], r["position"], r["run_length"],
             r["residue"]) for r in rows] == [("T5", 0, 9, "SAPPPGLTK", 2, 3, "P")]  # fmt: skip
    ps = [r for r in lib.peptide_deletions.to_pylist()
          if r["parent_sequence"] == "SAPPPGLTK" and r["residue"] == "P" and r["start"] is not None]  # fmt: skip
    assert {r["peptide_id"] for r in ps} == {pid}
    # A deletion has no span edges of its own; its protein edge is its parent's.
    assert lib.span_peptide.filter(pc.equal(lib.span_peptide.column("peptide_id"), pid)).num_rows == 0
    pp = lib.protein_peptide.filter(pc.equal(lib.protein_peptide.column("peptide_id"), pid))
    assert [acc[p] for p in pp.column("protein_id").to_pylist()] == ["T5"]
    # every distinct deletion sequence of a target span, before the targets
    # are compared (none of this pool's is a target's)
    assert counts["deletion_sequences"] == len(every)
    assert counts["deletions_equal_to_target"] == len(every - expected) == 0
    fam = peptide_families(lib).join(lib.peptides.select(["peptide_id", "is_decoy"]), keys="peptide_id")
    is_deletion, is_decoy = fam.column("is_deletion"), fam.column("is_decoy")
    assert counts["deletion_peptidoforms"] == int(pc.sum(pc.and_(is_deletion, pc.invert(is_decoy))).as_py())
    assert counts["decoy_deletion_peptidoforms"] == int(pc.sum(pc.and_(is_deletion, is_decoy)).as_py())


def test_identical_deletions_collapse_with_a_row_per_parent(tmp_path: Path) -> None:
    # PEPTIDEK less I and PEPTDDEK less one D are one molecule, PEPTDEK.
    lib = build_search_space([_pool(tmp_path, {"A": "PEPTIDEK", "B": "PEPTDDEK"})], _settings(rules=()))
    pid = _rows(lib, "PEPTDEK")["peptide_id"]
    rows = sorted((r["parent_sequence"], r["position"], r["run_length"]) for r in _deletion_rows(lib, pid))
    assert rows == [("PEPTDDEK", 4, 2), ("PEPTIDEK", 4, 1)]
    assert lib.peptides.filter(pc.equal(lib.peptides.column("sequence"), "PEPTDEK")).num_rows == 1


def test_a_deletion_equal_to_a_target_is_its_route_and_counted(tmp_path: Path) -> None:
    # APEPTIDEK less A is the target PEPTIDEK: one molecule, one row, the
    # deletion recorded on it as a route (PI, 2026-12-28, decision 113).
    # WPEPTLDEK less W is PEPTLDEK, PEPTIDEK's I/L twin: another molecule, a
    # row of its own (decision 114; both were dropped before).
    lib = build_search_space(
        [_pool(tmp_path, {"A": "APEPTIDEK", "B": "PEPTIDEK", "C": "WPEPTLDEK"})], _settings(rules=(), decoys=())
    )
    counts = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]
    assert counts["deletions_equal_to_target"] == 1
    seqs = lib.peptides.column("sequence").to_pylist()
    assert seqs.count("PEPTIDEK") == 1
    assert seqs.count("PEPTLDEK") == 1
    pid = _rows(lib, "PEPTIDEK")["peptide_id"]
    assert [(r["parent_sequence"], r["position"], r["residue"]) for r in _deletion_rows(lib, pid)] == [
        ("APEPTIDEK", 0, "A")
    ]
    twin = _rows(lib, "PEPTLDEK")["peptide_id"]
    assert [(r["parent_sequence"], r["residue"]) for r in _deletion_rows(lib, twin)] == [("WPEPTLDEK", "W")]
    # the target is a target, and its family reads both routes
    fam = {r["peptide_id"]: r for r in peptide_families(lib).to_pylist()}
    assert fam[pid]["is_deletion"] is False and fam[twin]["is_deletion"] is True


def test_met_ox_applies_to_deletions(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    forms = set(lib.peptides.column("modified_sequence").to_pylist())
    # AMSAMEGLR less S: both methionines, alone and together
    assert {"AM[UNIMOD:35]AMEGLR", "AMAM[UNIMOD:35]EGLR", "AM[UNIMOD:35]AM[UNIMOD:35]EGLR", "AMAMEGLR"} <= forms
    pid = _rows(lib, "AM[UNIMOD:35]AMEGLR")["peptide_id"]
    mods = lib.peptide_modifications.filter(pc.equal(lib.peptide_modifications.column("peptide_id"), pid)).to_pylist()
    assert [(m["position"], m["modification"], m["origin"], m["rule"]) for m in mods] == [
        (1, "UNIMOD:35", "variable", "Oxidation@M:max=3")
    ]
    assert _deletion_rows(lib, pid)[0]["residue"] == "S"


def test_a_deletion_keeps_its_parents_protein_terminal_context(tmp_path: Path) -> None:
    rules = (ModRule.parse("Acetyl@Protein N-term", "variable"),)
    # SAPPPGLTK is its protein's N-terminus; STPEPTIDEK is internal (after K).
    lib = build_search_space(
        [_pool(tmp_path, {"A": "SAPPPGLTK", "B": "LLGKSTPEPTIDEK"})], _settings(rules=rules, decoys=())
    )
    modseq = dict(zip(lib.peptides.column("peptide_id").to_pylist(),
                      lib.peptides.column("modified_sequence").to_pylist(), strict=True))  # fmt: skip
    forms_of: dict[str, set[str]] = {}
    for r in lib.peptide_deletions.to_pylist():
        forms_of.setdefault(r["parent_sequence"], set()).add(modseq[r["peptide_id"]])
    # every deletion of the protein-N-terminal span has its acetylated form,
    # the one without its first residue included
    terminal = forms_of["SAPPPGLTK"]
    assert "[UNIMOD:1]-APPPGLTK" in terminal
    assert {f for f in terminal if f.startswith("[UNIMOD:1]-")} == {f"[UNIMOD:1]-{f}" for f in terminal if "[" not in f}
    # no deletion of the internal span has one
    internal = forms_of["STPEPTIDEK"]
    assert len(internal) == len(deletions_of("STPEPTIDEK"))
    assert not any(f.startswith("[UNIMOD:1]") for f in internal)


def test_decoys_are_deduplicated_against_deletions(tmp_path: Path) -> None:
    fasta = _pool(tmp_path)
    off = build_search_space([fasta], _settings(deletions=None))
    on = build_search_space([fasta], _settings())
    def decoy_of(lib, seq):
        target = _rows(lib, seq)["peptide_id"]
        d = lib.peptides.filter(pc.equal(lib.peptides.column("decoy_of"), target))
        return d.column("sequence")[0].as_py()
    # PEPTIDEK's reverse-interior decoy is PEDITPEK, a deletion of PEDITPEEK:
    # with deletions on it falls back to a shuffle.
    assert decoy_of(off, "PEPTIDEK") == "PEDITPEK"
    assert decoy_of(on, "PEPTIDEK") != "PEDITPEK"
    assert _rows(on, "PEDITPEK")["is_decoy"] is False
    hypotheses = set(on.peptides.filter(pc.invert(on.peptides.column("is_decoy"))).column("sequence").to_pylist())
    decoys = set(on.peptides.filter(on.peptides.column("is_decoy")).column("sequence").to_pylist())
    assert not hypotheses & decoys


def test_deletions_get_decoys_of_their_own(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    fam = peptide_families(lib).join(lib.peptides.select(["peptide_id", "is_decoy", "decoy_of"]), keys="peptide_id")
    deletion = fam.filter(pc.and_(fam.column("is_deletion"), pc.invert(fam.column("is_decoy"))))
    decoys = fam.filter(pc.and_(fam.column("is_deletion"), fam.column("is_decoy")))
    assert deletion.num_rows == decoys.num_rows > 0
    assert set(decoys.column("decoy_of").to_pylist()) == set(deletion.column("peptide_id").to_pylist())
    # A decoy of a deletion records its deletion's parent, on the decoy
    # protein of the parent's protein, without a span.
    one = decoys.column("peptide_id")[0].as_py()
    rows = _deletion_rows(lib, one)
    acc = dict(zip(lib.proteins.column("protein_id").to_pylist(), lib.proteins.column("accession").to_pylist(), strict=True))
    assert rows and all(acc[r["protein_id"]].startswith("DECOY_") and r["start"] is None for r in rows)
    made_from = _deletion_rows(lib, decoys.column("decoy_of")[0].as_py())
    assert {(r["parent_sequence"], r["position"]) for r in rows} == {(r["parent_sequence"], r["position"]) for r in made_from}


def test_reverse_protein_decoys_are_deduplicated_against_deletions(tmp_path: Path) -> None:
    # PEPTIDEK reversed is KEDITPEP, whose span EDITPEP is a deletion of
    # the target EDITTPEP (one T less): the decoy is dropped, not the deletion.
    fasta = _pool(tmp_path, {"A": "PEPTIDEK", "B": "EDITTPEP"})
    off = build_search_space([fasta], _settings(rules=(), deletions=None, decoys=(DecoySet("reverse-protein"),)))
    on = build_search_space([fasta], _settings(rules=(), decoys=(DecoySet("reverse-protein"),)))
    assert _rows(off, "EDITPEP")["is_decoy"] is True
    assert _rows(on, "EDITPEP")["is_decoy"] is False
    # ... and on B alone: the reversed A does not claim it (Codex's review, H2)
    pid = _rows(on, "EDITPEP")["peptide_id"]
    acc = dict(zip(on.proteins.column("protein_id").to_pylist(), on.proteins.column("accession").to_pylist(), strict=True))
    pp = on.protein_peptide.filter(pc.equal(on.protein_peptide.column("peptide_id"), pid))
    assert [acc[p] for p in pp.column("protein_id").to_pylist()] == ["B"]
    hypotheses = set(on.peptides.filter(pc.invert(on.peptides.column("is_decoy"))).column("sequence").to_pylist())
    decoys = on.peptides.filter(on.peptides.column("is_decoy"))
    assert not hypotheses & set(decoys.column("sequence").to_pylist())
    # deletions of decoy proteins' spans are decoys of their set
    fam = peptide_families(on).join(on.peptides.select(["peptide_id", "is_decoy", "decoy_set"]), keys="peptide_id")
    decoy_deletions = fam.filter(pc.and_(fam.column("is_deletion"), fam.column("is_decoy")))
    assert decoy_deletions.num_rows > 0
    assert set(decoy_deletions.column("decoy_set").to_pylist()) == {0}
    for pid in decoy_deletions.column("peptide_id").to_pylist():
        assert all(r["protein_id"] is not None for r in _deletion_rows(on, pid))


def test_min_parent_length(tmp_path: Path) -> None:
    fasta = _pool(tmp_path, {"A": "PEPTIDEK", "B": "SAPPPGLTK"})
    lib = build_search_space([fasta], _settings(rules=(), decoys=(), deletions=Deletions(min_parent_length=9)))
    counts = lib.metadata[SEARCH_SPACE_METADATA_KEY]["counts"]
    assert counts["deletion_parents_too_short"] == 1
    assert set(lib.peptide_deletions.column("parent_sequence").to_pylist()) == {"SAPPPGLTK"}


# ── budgets ──────────────────────────────────────────────────────────


def test_budgets_count_deletions(tmp_path: Path) -> None:
    fasta = _pool(tmp_path)
    off = count_search_space([fasta], _settings(deletions=None))
    on = count_search_space([fasta], _settings())
    assert on["peptidoforms_planned"] > off["peptidoforms_planned"]
    assert on["deletion_precursors"] > 0
    assert "deletion_precursors" not in off
    total_off = off["precursors"] + off["decoy_precursors"]
    total_on = on["precursors"] + on["deletion_precursors"] + on["decoy_precursors"]
    assert total_on > total_off
    build_search_space([fasta], _settings(deletions=None, max_precursors=total_off))
    with pytest.raises(SearchSpaceBudgetError, match="from deletions"):
        build_search_space([fasta], _settings(max_precursors=total_on - 1))
    build_search_space([fasta], _settings(max_precursors=total_on))
    with pytest.raises(SearchSpaceBudgetError, match="peptidoforms"):
        count_search_space([fasta], _settings(max_peptidoforms=on["peptidoforms_planned"] - 1))
    built = build_search_space([fasta], _settings())
    assert built.peptides.num_rows == on["peptidoforms"] + on["deletion_peptidoforms"] + on["decoy_peptidoforms"]
    assert built.precursors.num_rows == total_on


# ── family keys ──────────────────────────────────────────────────────


def test_family_keys_of_the_plans_examples(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    fam = _families(lib)
    ident = {k: v["identity_family"] for k, v in fam.items()}
    local = {k: v["localization_family"] for k, v in fam.items()}
    # I and L two residues (PI, 2026-12-28, decision 117): two targets, two
    # identities, each the other's identity competitor (until then one
    # identity and one localization, never each other's competitors)
    assert ident["PEPTLDEK"] != ident["PEPTIDEK"]
    assert local["PEPTLDEK"] != local["PEPTIDEK"]
    # two placements of one Met-ox: one identity, different localization
    assert ident["AM[UNIMOD:35]SAMEGLR"] == ident["AMSAM[UNIMOD:35]EGLR"]
    assert local["AM[UNIMOD:35]SAMEGLR"] != local["AMSAM[UNIMOD:35]EGLR"]
    assert ident["AMSAMEGLR"] != ident["AMSAM[UNIMOD:35]EGLR"]
    # a deletion and its parent: different identity families
    assert ident["PPTIDEK"] != ident["PEPTIDEK"]
    # deletions of one residue type at two positions: one identity, different localization
    assert ident["PPTIDEK"] == ident["PEPTIDK"]
    assert local["PPTIDEK"] != local["PEPTIDK"]
    # ... but not of different residues
    assert ident["PPTIDEK"] != ident["EPTIDEK"]
    # an unrelated permutation of the same residues: a different identity
    assert ident["EPTPIDEK"] != ident["PEPTIDEK"]
    # Met-ox on a deletion: the deletion's family with one more edit
    assert ident["AM[UNIMOD:35]AMEGLR"] == ident["AMAM[UNIMOD:35]EGLR"] != ident["AMAMEGLR"]
    # every decoy is apart from every target
    targets = {v["identity_family"] for v in fam.values() if not v["is_decoy"]}
    decoys = {v["identity_family"] for v in fam.values() if v["is_decoy"]}
    assert not targets & decoys


def test_a_family_is_a_peptides_not_a_charges(tmp_path: Path) -> None:
    from constellation.massspec.quant.targets import targets_from_library

    lib = build_search_space([_pool(tmp_path)], _settings())
    targets = targets_from_library(lib)
    joined = targets.join(peptide_families(lib), keys="peptide_id")
    assert joined.num_rows == targets.num_rows
    pid = _rows(lib, "PPTIDEK")["peptide_id"]
    rows = joined.filter(pc.equal(joined.column("peptide_id"), pid))
    assert sorted(rows.column("precursor_charge").to_pylist()) == [2, 3]
    assert len(set(rows.column("identity_family").to_pylist())) == 1
    assert len(set(rows.column("localization_family").to_pylist())) == 1


def test_decoy_families_mirror_their_targets(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    fam = _families(lib)

    def decoy(modseq: str) -> dict:
        target = fam[modseq]["peptide_id"]
        rows = [v for v in fam.values() if v["is_decoy"] and _rows(lib, v["modified_sequence"])["decoy_of"] == target]
        assert len(rows) == 1, modseq
        return rows[0]

    # I/L twins are two targets with a decoy each, of two families (decision
    # 117; until then I/L-twin decoys of one family)
    assert decoy("PEPTIDEK")["identity_family"] != decoy("PEPTLDEK")["identity_family"]
    # Met-ox placements: one identity, different localization
    a, b = decoy("AM[UNIMOD:35]SAMEGLR"), decoy("AMSAM[UNIMOD:35]EGLR")
    assert a["identity_family"] == b["identity_family"] and a["localization_family"] != b["localization_family"]
    # decoys of deletions of one residue at two positions of one parent: one identity
    a, b = decoy("PPTIDEK"), decoy("PEPTIDK")
    assert a["is_deletion"] and b["is_deletion"]
    assert a["identity_family"] == b["identity_family"] and a["localization_family"] != b["localization_family"]
    # a decoy of a deletion and the decoy of its parent: different identity
    assert decoy("PPTIDEK")["identity_family"] != decoy("PEPTIDEK")["identity_family"]


def test_family_keys_survive_content_ids_and_disk(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    save_library(lib, tmp_path / "lib", format="parquet_dir")
    back = load_library(tmp_path / "lib")
    assert back.peptide_deletions.equals(lib.peptide_deletions)
    assert peptide_families(back).equals(peptide_families(lib))
    assert peptide_families(with_content_ids(lib)).equals(peptide_families(lib))
    assert peptide_families(lib).schema.metadata[b"schema_version"] == b"2"
    assert back.peptide_deletions.schema.metadata[b"schema_version"] == b"2"


def test_a_library_without_deletions_has_family_keys(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings(deletions=None))
    fam = peptide_families(lib)
    assert fam.num_rows == lib.peptides.num_rows
    assert not pc.any(fam.column("is_deletion")).as_py()


# ── subsets ──────────────────────────────────────────────────────────


def test_subsets_carry_deletions(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    acc = dict(zip(lib.proteins.column("accession").to_pylist(), lib.proteins.column("protein_id").to_pylist(), strict=True))
    one = lib.subset_proteins([acc["T5"]])
    seqs = set(one.peptides.column("sequence").to_pylist())
    assert "SAPPGLTK" in seqs and "PPTIDEK" not in seqs
    # the decoy of a deletion stays with its decoy protein
    fam = peptide_families(one).join(one.peptides.select(["peptide_id", "is_decoy"]), keys="peptide_id")
    assert pc.any(pc.and_(fam.column("is_deletion"), fam.column("is_decoy"))).as_py()
    # a deletion's precursor alone keeps its row and its parent span
    pid = _rows(lib, "SAPPGLTK")["peptide_id"]
    prec = lib.precursors.filter(pc.equal(lib.precursors.column("peptide_id"), pid)).column("precursor_id")
    sub = lib.subset_precursors(prec)
    assert sub.peptides.column("sequence").to_pylist() == ["SAPPGLTK"]
    assert sub.peptide_deletions.num_rows == 1
    assert sub.peptide_spans.column("sequence").to_pylist() == ["SAPPPGLTK"]


def test_validation_refuses_a_row_that_is_not_a_deletion(tmp_path: Path) -> None:
    lib = build_search_space([_pool(tmp_path)], _settings())
    d = lib.peptide_deletions
    bad = d.set_column(d.schema.get_field_index("position"), "position",
                       pc.add(d.column("position"), 1).cast(d.schema.field("position").type))  # fmt: skip
    with pytest.raises(ValueError, match="not a deletion"):
        replace(lib, peptide_deletions=bad)


# ── determinism and the CLI ──────────────────────────────────────────


def test_writes_the_same_bytes_twice(tmp_path: Path) -> None:
    fasta = _pool(tmp_path)
    for name in ("one", "two"):
        save_library(build_search_space([fasta], _settings()), tmp_path / name, format="parquet_dir")
    files = sorted((tmp_path / "one").glob("*.parquet"))
    assert "peptide_deletions.parquet" in {f.name for f in files}
    for f in files:
        assert f.read_bytes() == (tmp_path / "two" / f.name).read_bytes(), f.name
    assert peptide_families(load_library(tmp_path / "one")).equals(peptide_families(load_library(tmp_path / "two")))


def _cli(*argv: str) -> int:
    from constellation.cli.__main__ import _build_parser

    args = _build_parser().parse_args(["massspec", "search-space", *argv])
    return args.func(args)


def test_the_cli_flags(tmp_path: Path, capsys) -> None:
    from constellation.cli.__main__ import _build_parser
    from constellation.massspec.cli.search_space import _settings as cli_settings

    fasta = _pool(tmp_path)

    def parse(*argv):
        return _build_parser().parse_args(["massspec", "search-space", "--fasta", str(fasta), "-o", "x", *argv])

    assert cli_settings(parse()).deletions is None
    assert cli_settings(parse("--deletions")).deletions == Deletions(6)
    assert cli_settings(parse("--deletions", "--deletion-min-parent-length", "8")).deletions == Deletions(8)
    with pytest.raises(ValueError, match="needs --deletions"):
        cli_settings(parse("--deletion-min-parent-length", "8"))
    out = tmp_path / "space"
    assert _cli("--fasta", str(fasta), "-o", str(out), "--deletion-min-parent-length", "8") == 2
    assert "needs --deletions" in capsys.readouterr().err
    assert _cli("--fasta", str(fasta), "-o", str(out), "--deletions", "--deletion-min-parent-length", "2") == 2
    assert "at least 3" in capsys.readouterr().err
    assert _cli("--fasta", str(fasta), "-o", str(out), "--deletions", "--count") == 0
    assert "deletion precursors" in capsys.readouterr().out
    assert _cli("--fasta", str(fasta), "-o", str(out), "--deletions", "--min-mz", "0") == 0
    lib = load_library(out)
    assert lib.peptide_deletions.num_rows > 0
    assert _cli("--fasta", str(fasta), "-o", str(out), "--deletions", "--min-mz", "0", "--resume") == 0
    assert "already built" in capsys.readouterr().out
