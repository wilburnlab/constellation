"""A synthetic atlas for Explore v2 (docs/plans/explore-v2.md, P0).

A real EM run cannot be made to hold what Explore's query model must be
tested on (every C7 state and reason, a hit whose value is null, a sample
with no reads, counts above 2**24, punctuation in sample names), so this
writes one revision of an atlas directly, laid out as ``transcriptome
atlas`` and ``transcriptome annotate`` lay it out:

- ``tables/``: ``index.parquet`` (``ATLAS_INDEX_TABLE``), ``sequences.parquet``,
  ``feature_quant.parquet`` (sparse, one row per cluster and sample with a
  count, unassigned reads under ``sample_id -1``) and ``cluster_edges.parquet``;
- ``samples/``: a demultiplexing's ``Samples`` bundle;
- ``annotation/``: a feature table of four feature sets and six layers,
  written by the export's own ``write_stage_dir``;
- ``fasta/``: ``cluster.fa.gz`` bgzipped and indexed (``fasta=False`` leaves
  it out);
- ``stages/`` records and the manifest, and ``CURRENT``.

There is no ``support/``: Explore never reads the store. ``twin_of`` makes
the atlas of the same run finalized again: the same ids, half of them
naming another consensus (``§3.1``'s re-finalized twin).

Everything is a function of ``seed``, so two calls with equal arguments
write equal tables.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N_CLUSTERS = 60
#: Sample ids and names: punctuation, a space and a unicode letter in names.
SAMPLES = {
    0: "WT_1",
    1: "WT 2 (rep)",
    2: "KO-1",
    3: "KO/2",
    4: "KI_α",
    5: "empty",  # no assigned reads at all
}
#: Each sample's genotype, for metadata: 4 is null (missing).
GENOTYPE = {0: "WT", 1: "WT", 2: "KO", 3: "KO", 4: None, 5: "KI"}
#: A count above 2**24 (exact only as int64).
BIG_COUNT = 2**24 + 3
REVISION = "20261214T000000Z-0000e4f1"
TWIN_REVISION = "20261214T010000Z-0000e4f2"
STATES = ("hit", "no_hit", "refused", "failed", "not_in_scope")


@dataclass(frozen=True)
class ExploreAtlas:
    atlas_dir: Path
    revision_dir: Path
    revision: str
    #: cluster_id -> consensus
    consensus: dict[int, str]
    #: the index as written
    index: pa.Table
    features: pa.Table


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _seq(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), size=n))


def _digest16(text: str) -> bytes:
    import xxhash

    return xxhash.xxh3_128(text.encode()).digest()


def _content_id(text: str) -> int:
    from constellation.core.ids import content_id

    return int(content_id(text))


def consensus_of(seed: int, n: int = N_CLUSTERS) -> dict[int, str]:
    rng = _rng(seed)
    return {i: _seq(rng, int(rng.integers(300, 900))) for i in range(n)}


def _index(consensus: dict[int, str], n_reads: np.ndarray) -> pa.Table:
    from constellation.sequencing.transcriptome.atlas.schemas import ATLAS_INDEX_TABLE

    n = len(consensus)
    ids = np.arange(n, dtype=np.int64)
    lengths = np.array([len(consensus[i]) for i in ids], np.int32)
    orf_start = np.where(ids % 7 == 3, -1, 20 + (ids % 5)).astype(np.int32)
    orf_end = np.where(orf_start < 0, -1, lengths - 30 - (ids % 3)).astype(np.int32)
    has_orf = orf_start >= 0
    protein_length = np.where(has_orf, (orf_end - orf_start) // 3 - 1, 0).astype(np.int32)
    protein = [("M" + "A" * (int(p) - 1)) if p > 0 else None for p in protein_length]
    lo = np.concatenate([[0], np.cumsum(n_reads)[:-1]]).astype(np.int64)
    cols = {
        "cluster_id": ids,
        "n_reads": n_reads.astype(np.int32),
        "length": lengths,
        "protein_length": protein_length,
        "orf_start": pa.array(np.where(has_orf, orf_start, 0), pa.int32(), mask=~has_orf),
        "orf_end": pa.array(np.where(has_orf, orf_end, 0), pa.int32(), mask=~has_orf),
        "orf_strand": pa.array(["+" if h else None for h in has_orf], pa.string()),
        "codon_table": pa.array([1] * n, pa.int32()),
        "n_unique_sequences": n_reads.astype(np.int32),
        "representative_read_id": pa.array([f"read{i:04d}" for i in ids]),
        "round": pa.array([3] * n, pa.int32()),
        "parent_template_id": pa.array((3 << 40) + ids // 2, pa.int64()),
        "haplotype_id": pa.array(ids % 2, pa.int32()),
        "node_template_id": pa.array((4 << 40) + ids, pa.int64()),
        "rebuilt": pa.array(ids % 11 == 0, pa.bool_()),
        "n_absorbed": pa.array(ids % 3, pa.int32()),
        "n_folded": pa.array([0] * n, pa.int32()),
        "consensus_content_id": pa.array([_content_id(consensus[i]) for i in ids], pa.int64()),
        "protein_content_id": pa.array(
            [_content_id(p) if p else None for p in protein], pa.int64()
        ),
        "consensus_digest": pa.array(
            [_digest16(consensus[i]) for i in ids], pa.binary(16)
        ),
        "protein_digest": pa.array(
            [_digest16(p) if p else None for p in protein], pa.binary(16)
        ),
        "read_lo": lo,
        "read_hi": lo + n_reads,
        "n_placed": n_reads.astype(np.int32),
        "n_admitted": n_reads.astype(np.int32),
        "n_below_floor": np.zeros(n, np.int32),
        "n_under_placed": np.zeros(n, np.int32),
        "n_extent_refused": np.zeros(n, np.int32),
        "n_unplaced": (ids % 4 == 0).astype(np.int32),
        "n_absorbed_reads": np.zeros(n, np.int32),
        "n_folded_reads": np.zeros(n, np.int32),
        "median_aln_identity": pa.array(
            0.9 + (ids % 10) / 100.0, pa.float32()
        ),
        "evidence_status": pa.array(["mapped"] * n, pa.string()),
    }
    return pa.table(
        {f.name: pa.array(cols[f.name], f.type) if not isinstance(cols[f.name], pa.Array) else cols[f.name] for f in ATLAS_INDEX_TABLE},
        schema=ATLAS_INDEX_TABLE,
    )


def _n_reads(seed: int, n: int) -> np.ndarray:
    rng = _rng(seed + 1)
    out = rng.integers(1, 40, size=n)
    out[0] = 500  # the deepest
    out[5:9] = 1  # below the in-scope line (2 reads)
    return out.astype(np.int64)


def _feature_quant(n_reads: np.ndarray) -> pa.Table:
    """Counts per cluster and sample: every sample but 5 (none at all);
    sample 4 only for some clusters; cluster 0's reads in sample 0 above
    2**24; unassigned reads (-1) for every third cluster."""
    fid, sid, count = [], [], []
    for c, total in enumerate(n_reads.tolist()):
        if c == 0:
            fid += [0, 0, 0]
            sid += [0, 1, -1]
            count += [BIG_COUNT, total, 2]
            continue
        held = [0, 1, 2, 3] + ([4] if c % 4 == 1 else [])
        share = max(1, total // len(held))
        for s in held:
            if (c + s) % 5 == 0:
                continue  # an absent row: a measured zero
            fid.append(c)
            sid.append(s)
            count.append(share)
        if c % 3 == 0:
            fid.append(c)
            sid.append(-1)
            count.append(1)
    n = len(fid)
    # Not sorted by cluster, as the real table is not.
    order = np.argsort(np.array(sid) * 1000 + np.array(fid), kind="stable")
    take = lambda xs: [xs[i] for i in order]  # noqa: E731
    return pa.table(
        {
            "feature_id": pa.array(take(fid), pa.int64()),
            "sample_id": pa.array(take(sid), pa.int64()),
            "engine": pa.array(["em"] * n),
            "feature_origin": pa.array(["de_novo"] * n),
            "count": pa.array([float(c) for c in take(count)], pa.float64()),
            "tpm": pa.array([float(c) for c in take(count)], pa.float64()),
            "cpm": pa.array([None] * n, pa.float64()),
            "coverage_mean": pa.array([None] * n, pa.float32()),
            "coverage_median": pa.array([None] * n, pa.float32()),
            "coverage_fraction": pa.array([None] * n, pa.float32()),
            "multimap_fraction": pa.array([None] * n, pa.float32()),
        }
    )


def _cluster_edges(n: int) -> pa.Table:
    """Equivalent pairs (2k, 2k+1) for k < 5, and a contained chain 20 →
    21 → 22 plus 30 → 31."""
    pairs = [(2 * k, 2 * k + 1, "equivalent", None) for k in range(5)]
    pairs += [(20, 21, "contained", "5p"), (21, 22, "contained", "3p"), (30, 31, "contained", "both")]
    m = len(pairs)
    zeros = pa.array([0] * m, pa.int32())
    return pa.table(
        {
            "src_cluster_id": pa.array([p[0] for p in pairs], pa.int64()),
            "dst_cluster_id": pa.array([p[1] for p in pairs], pa.int64()),
            "relation": pa.array([p[2] for p in pairs]).dictionary_encode(),
            "truncation": pa.array([p[3] for p in pairs], pa.string()).dictionary_encode(),
            "src_len": zeros,
            "dst_len": zeros,
            "n_edits": pa.array([k % 3 for k in range(m)], pa.int32()),
            "delta_5p": zeros,
            "delta_3p": zeros,
            "identity": pa.array([1.0 - 0.001 * k for k in range(m)], pa.float64()),
            "mergeable": pa.array([p[2] == "equivalent" for p in pairs]),
            "same_split_origin": pa.array([False] * m),
        }
    )


def _state_plan(n: int, n_reads: np.ndarray, seed: int, nset: int) -> list[str]:
    """Each cluster's state in one feature set: not_in_scope below 2 reads,
    then hits mostly, and at least one of each other state."""
    rng = _rng(seed + 100 + nset)
    out = []
    for c in range(n):
        if n_reads[c] < 2:
            out.append("not_in_scope")
            continue
        r = rng.random()
        out.append("hit" if r < 0.6 else "no_hit" if r < 0.8 else "refused" if r < 0.9 else "failed")
    # Every state at least once, on fixed clusters in scope.
    for state, c in zip(("hit", "no_hit", "refused", "failed"), (10, 11, 12, 13)):
        out[c] = state
    return out


_REASONS = {
    "refused": "protein length 12 below 30",
    "failed": "the tool exited with status 1",
    "not_in_scope": "fewer than 2 reads",
}


def _features(n: int, n_reads: np.ndarray, seed: int):
    """``FeatureTable``: four feature sets covering the truth table's rows."""
    from constellation.sequencing.transcriptome.annotate.base import Descriptor
    from constellation.sequencing.transcriptome.annotate.features import FeatureTable

    rng = _rng(seed + 7)
    cols: dict[str, pa.Array] = {"cluster_id": pa.array(np.arange(n), pa.int64())}
    descs: list[dict] = []
    report_sets: dict[str, dict] = {}

    def add_set(name: str, values: dict[str, tuple[Descriptor, list]], states: list[str]):
        for col, (d, vals) in values.items():
            masked = [v if s == "hit" else None for v, s in zip(vals, states)]
            cols[f"{name}__{col}"] = pa.array(masked, pa.type_for_alias(d.dtype))
            descs.append({**d.to_dict(), "column": f"{name}__{col}", "feature_set": name})
        cols[f"{name}__state"] = pa.array(states, pa.string())
        cols[f"{name}__reason"] = pa.array([_REASONS.get(s) for s in states], pa.string())
        counts: dict[str, int] = {}
        for s in states:
            counts[s] = counts.get(s, 0) + 1
        report_sets[name] = counts

    src = "a test"
    orf = _state_plan(n, n_reads, seed, 0)
    add_set(
        "orf",
        {
            "cds_length": (Descriptor("cds_length", "int32", "length", "ORF length", src, reducer="max"),
                           [int(x) for x in rng.integers(90, 900, n)]),
            "completeness": (
                Descriptor("completeness", "string", "category", "complete or not", src,
                           reducer="mode", levels=("complete", "5p_open", "3p_open", "open")),
                [("complete", "5p_open", "3p_open", "open")[i % 4] for i in range(n)],
            ),
            "start_atg": (Descriptor("start_atg", "bool", "flag", "begins with ATG", src),
                          [bool(i % 3) for i in range(n)]),
        },
        orf,
    )
    hom = _state_plan(n, n_reads, seed, 1)
    targets = ["sp|P12345|ACTB_MOUSE", "sp|Q9XYZ1|TUBA_MOUSE", "sp|P0DTC2|SPIKE \"quoted\"", "sp|Z|ünïcode"]
    add_set(
        "homology.swissprot",
        {
            "target": (Descriptor("target", "string", "label", "best hit", src, licence="CC BY 4.0"),
                       [targets[i % 4] for i in range(n)]),
            "identity": (Descriptor("identity", "float", "fraction", "identity", src, licence="CC BY 4.0"),
                         [round(float(x), 3) for x in rng.uniform(0.2, 1.0, n)]),
            "evalue": (Descriptor("evalue", "double", "fraction", "e-value", src, licence="CC BY 4.0"),
                       [float(10.0 ** -k) for k in rng.integers(1, 80, n)]),
        },
        hom,
    )
    # A hit whose value may be null (``nullable_when_hit``): every fifth.
    og = _state_plan(n, n_reads, seed, 2)
    cog = [None if i % 5 == 0 else "JKL"[i % 3] for i in range(n)]
    add_set(
        "eggnog.og",
        {"cog_category": (Descriptor("cog_category", "string", "category", "COG letters", src), cog)},
        og,
    )
    vote = _state_plan(n, n_reads, seed, 3)
    genes = _genes(n)
    add_set(
        "read_vote",
        {
            "leading_gene_id": (Descriptor("leading_gene_id", "int64", "id", "the gene", src),
                                [g for g, _ in genes]),
            "leading_gene": (Descriptor("leading_gene", "string", "label", "its name", src, reducer="mode"),
                             [name for _, name in genes]),
        },
        vote,
    )
    table = pa.table(cols)
    report = {"clusters": n, "in_scope": int((n_reads >= 2).sum()), "min_reads": 2, "sets": report_sets}
    return FeatureTable(table, descs, report)


def _genes(n: int) -> list[tuple[int, str]]:
    """Six genes over clusters 0..35 (gene g holds clusters 6g..6g+5), the
    rest none; gene 3's id is above 2**53."""
    out = []
    for c in range(n):
        g = c // 6
        if g < 6:
            gid = (2**53 + 7) if g == 3 else 1000 + g
            out.append((gid, f"Gene{g}"))
        else:
            out.append((None, None))
    return out


def _layers(n: int, n_reads: np.ndarray, consensus: dict[int, str]):
    from constellation.sequencing.transcriptome.annotate import layers as L

    def fill(desc, src, dst, extra=None):
        attrs = {}
        for a in desc.attrs:
            if extra and a.name in extra:
                attrs[a.name] = extra[a.name]
            elif a.dtype == "string":
                attrs[a.name] = [None] * len(src)
            elif a.dtype == "bool":
                attrs[a.name] = [False] * len(src)
            else:
                attrs[a.name] = [0] * len(src)
        table = L._layer_table(desc, src, dst, np.ones(len(src)), attrs)
        return L.Layer(desc, table, {"edges": len(src)})

    out = []
    # same_gene: a star on each gene's deepest cluster (src a member, dst
    # the representative, as layers.same_gene_layer writes it).
    genes = _genes(n)
    src, dst, gid, gname = [], [], [], []
    by_gene: dict[int, list[int]] = {}
    for c, (g, _name) in enumerate(genes):
        if g is not None:
            by_gene.setdefault(g, []).append(c)
    for g, members in by_gene.items():
        rep = max(members, key=lambda c: (n_reads[c], -c))
        for c in members:
            if c != rep:
                src.append(c)
                dst.append(rep)
                gid.append(g)
                gname.append(genes[c][1])
    out.append(fill(L.SAME_GENE, src, dst, {"gene_id": gid, "gene": gname}))
    # same_protein: clusters 40..43 share a protein, star on the deepest.
    members = [40, 41, 42, 43]
    rep = max(members, key=lambda c: (n_reads[c], -c))
    out.append(fill(L.SAME_PROTEIN, [c for c in members if c != rep], [rep] * 3))
    # protein_homology: 44 - 45 - 46, and 0 - 50.
    out.append(fill(L.PROTEIN_HOMOLOGY, [44, 45, 0], [45, 46, 50]))
    # equivalent and contained, from the EM's relations.
    out.append(fill(L.EQUIVALENT, [2 * k for k in range(5)], [2 * k + 1 for k in range(5)]))
    out.append(
        fill(L.CONTAINED, [20, 21, 30], [21, 22, 31], {"truncation": ["5p", "3p", "both"]})
    )
    # shared_reads: directed, 1 -> 7.
    out.append(fill(L.SHARED_READS, [1], [7]))
    return out


def _write_fasta(path: Path, consensus: dict[int, str]) -> None:
    import pysam

    plain = path.with_suffix("")  # cluster.fa
    with open(plain, "w") as fh:
        for cid, seq in consensus.items():
            fh.write(f">cluster_{cid}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i : i + 60] + "\n")
    pysam.tabix_compress(str(plain), str(path), force=True)
    plain.unlink()
    pysam.faidx(str(path))


def _sha(path: Path) -> str:
    from constellation.core.stages import file_sha256

    return file_sha256(path)


def _files(root: Path, under: Path) -> dict[str, str]:
    return {str(p.relative_to(under)): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def write_samples_bundle(
    directory: Path,
    names: dict[int, str] = SAMPLES,
    *,
    genotype: dict | None = GENOTYPE,
    reverse_rows: bool = False,
) -> Path:
    """A demultiplexing's ``samples/`` bundle (``Samples`` as a ParquetDir),
    with metadata (``genotype:category``, ``batch:int``) unless ``genotype``
    is None; ``reverse_rows``: its TSV's rows in the other order."""
    from constellation.sequencing.samples import Samples, read_sample_metadata, save_samples

    ids = sorted(names)
    samples = Samples.from_records(
        [{"sample_id": i, "sample_name": names[i]} for i in ids],
        [{"sample_id": i, "acquisition_id": 0, "barcode_id": i + 1} for i in ids],
    )
    if genotype is not None:
        directory.mkdir(parents=True, exist_ok=True)
        tsv = directory.parent / f".{directory.name}-metadata.tsv"
        rows = ["sample_name\tgenotype:category\tbatch:int"]
        for i in (reversed(ids) if reverse_rows else ids):
            g = genotype.get(i)
            rows.append(f"{names[i]}\t{'' if g is None else g}\t{i % 2}")
        tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        samples = samples.with_metadata(read_sample_metadata(tsv, samples))
        tsv.unlink()
    save_samples(samples, directory)
    return directory


def explore_atlas(
    base: Path,
    *,
    seed: int = 20261214,
    fasta: bool = True,
    samples: bool = True,
    annotation: bool = True,
    twin_of: ExploreAtlas | None = None,
    n: int = N_CLUSTERS,
    consensus: dict[int, str] | None = None,
    genotype: dict | None = GENOTYPE,
    reverse_metadata: bool = False,
) -> ExploreAtlas:
    """Write an atlas directory under ``base / 'atlas'`` with one revision;
    with ``twin_of``, a new revision of that atlas whose odd ids name other
    clusters (the run finalized again)."""
    from constellation.core import revisions as R
    from constellation.core.manifests import write_manifest
    from constellation.core.stages import stage_key
    from constellation.sequencing.transcriptome.annotate.export import (
        StageContent,
        write_stage_dir,
    )
    from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest

    # ``consensus``: the clusters' sequences, ids 0..n-1 (a page's tests
    # want a family of related sequences, not random ones).
    if consensus is not None:
        n = len(consensus)
        assert list(consensus) == list(range(n)), "consensus ids must be 0..n-1"
    else:
        consensus = consensus_of(seed, n)
    revision = REVISION
    atlas_dir = Path(base) / "atlas"
    if twin_of is not None:
        other = consensus_of(seed + 99, n)
        consensus = {c: (other[c] if c % 2 else s) for c, s in consensus.items()}
        atlas_dir = twin_of.atlas_dir
        revision = TWIN_REVISION
    n_reads = _n_reads(seed, n)
    building = R.start_build(atlas_dir, revision)
    tables = building / "tables"
    tables.mkdir()
    index = _index(consensus, n_reads)
    pq.write_table(index, tables / "index.parquet")
    pq.write_table(
        pa.table(
            {
                "cluster_id": pa.array(list(consensus), pa.int64()),
                "consensus": pa.array(list(consensus.values())),
                "protein": pa.array([None] * n, pa.string()),
            }
        ),
        tables / "sequences.parquet",
        row_group_size=16,
    )
    pq.write_table(_feature_quant(n_reads), tables / "feature_quant.parquet")
    pq.write_table(_cluster_edges(n), tables / "cluster_edges.parquet")
    keys: dict[str, str] = {}
    contents = ["tables"]
    tkey = stage_key(stage="tables", files=_files(tables, tables))
    keys["tables"] = tkey
    R.write_stage_record(building, "tables", key=tkey, paths=["tables"], depends={})
    if samples:
        write_samples_bundle(
            building / "samples", genotype=genotype, reverse_rows=reverse_metadata
        )
        inputs = {"files": _files(building / "samples", building / "samples"), "version": 1}
        skey = stage_key(**inputs)
        keys["samples"] = skey
        contents.append("samples")
        R.write_stage_record(
            building, "samples", key=skey, paths=["samples"], depends={}, inputs=inputs
        )
    if fasta:
        (building / "fasta").mkdir()
        _write_fasta(building / "fasta" / "cluster.fa.gz", consensus)
        fkey = stage_key(stage="fasta", files=_files(building / "fasta", building / "fasta"))
        keys["fasta"] = fkey
        contents.append("fasta")
        R.write_stage_record(building, "fasta", key=fkey, paths=["fasta"], depends={})
    features = None
    if annotation:
        ft = _features(n, n_reads, seed)
        features = ft.table
        content = StageContent(
            "annotation",
            features=ft,
            layers=_layers(n, n_reads, consensus),
            record={"annotators": ["test"]},
        )
        files = write_stage_dir(building, content)
        akey = stage_key(stage="annotation", depends={"tables": tkey}, files=files)
        keys["annotation"] = akey
        contents.append("annotation")
        R.write_stage_record(
            building, "annotation", key=akey, paths=["annotation"], depends={"tables": tkey},
            inputs={"files": files},
        )
    write_manifest(
        building,
        AtlasManifest(
            revision=revision,
            run_dir=str(Path(base) / "no-such-run"),
            run_created_at="2026-12-14T00:00:00Z" if twin_of is None else "2026-12-14T01:00:00Z",
            round=3,
            n_clusters=n,
            n_reads=int(n_reads.sum()),
            contents=contents,
            stages=keys,
        ),
    )
    revision_dir = R.publish(atlas_dir, building, revision)
    return ExploreAtlas(
        atlas_dir=atlas_dir,
        revision_dir=revision_dir,
        revision=revision,
        consensus=consensus,
        index=index,
        features=features,
    )


__all__ = [
    "BIG_COUNT",
    "ExploreAtlas",
    "GENOTYPE",
    "N_CLUSTERS",
    "SAMPLES",
    "STATES",
    "consensus_of",
    "explore_atlas",
    "write_samples_bundle",
]
