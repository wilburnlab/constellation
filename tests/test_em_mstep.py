"""Stage 3 of the EM: consensus, haplotypes, and the ORF as an annotation.

The headline case is the one the design exists for: a homopolymer deletion
that produces a readthrough ORF must surface as its own node with its own read
count. The ORF itself is `best_sense_orf` on each node's consensus, under the
run's floor, and nothing more — the support gate that used to stand between
them is gone (ledger #52).
"""

from __future__ import annotations

import numpy as np
import pytest

edlib = pytest.importorskip("edlib")

from constellation.sequencing.transcriptome.cluster.denovo.consensus import (  # noqa: E402
    MemberSpec,
    frame_consensus,
)
from constellation.sequencing.transcriptome.cluster.denovo.orf import (  # noqa: E402
    best_sense_orf,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (  # noqa: E402
    pooled_node,
    refine_template,
    specs_from_assignments,
)


_CODONS = ["GCT", "TGT", "GAT", "GAA", "TTT", "GGT", "CAT", "ATC", "AAA", "CTG"]
_STOPS = ("TAA", "TAG", "TGA")


def _rand(rng, n):
    return "".join(rng.choice(list("ACGT"), n))


def _flank(rng, n):
    return _rand(rng, n).replace("ATG", "ATC")


def _spec(frame, member, weight=1.0, member_id=-1):
    short, long = (frame, member) if len(frame) <= len(member) else (member, frame)
    a = edlib.align(short, long, mode="HW", task="path")
    assert a["editDistance"] >= 0
    return MemberSpec(
        member_seq=member,
        weight=weight,
        cigar=a["cigar"],
        centroid_is_query=(frame == short),
        ref_start=a["locations"][0][0],
        member_id=member_id,
    )


def _specs(frame, members, weight=1.0):
    return [_spec(frame, m, weight, i) for i, m in enumerate(members)]


# ── the ORF is an annotation of the consensus ─────────────────────────


def _one_read_flank(rng):
    """A template whose 3' flank is covered by exactly ONE read, with an ORF
    that runs into it: the shape the support gate was built for."""
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(120))
    tail = "".join(rng.choice(_CODONS) for _ in range(40))  # no stop in here
    frame = _flank(rng, 30) + body + tail + "TAA" + _flank(rng, 30)
    short = frame[: 33 + len(body)]  # members stop before the tail
    return frame, short


def test_the_orf_is_the_consensus_s_longest_sense_orf_whatever_the_depth():
    """No support gate. Measured on 9.4M reads the gate cost 9.7% of
    full-length RefSeq proteins: a per-node certification evaluated on a
    3-read node was noise, and under kmer seeding there was never a seed
    interval to anchor it. The protein is what the consensus encodes."""
    rng = np.random.default_rng(11)
    frame, short = _one_read_flank(rng)

    starved = refine_template(frame, _specs(frame, [short] * 25 + [frame]))
    assert len(starved) == 1, "one read is not a node"
    assert starved[0].n_reads == 26, "…and it is not discarded either"
    node = starved[0]
    expect = best_sense_orf(node.consensus, min_aa_length=30)
    assert expect is not None
    assert (node.protein, node.orf_start, node.orf_end) == expect
    assert not hasattr(node, "orf_is_truncated_by_support")
    assert not hasattr(node, "orf_certified_end")

    covered = refine_template(frame, _specs(frame, [short] * 25 + [frame] * 25))
    assert len(covered) == 2, "25 reads of extra 3' extent is a clique"
    # The short form holds no stop codon, so it has no ORF to report; the
    # long one reports the full protein, uncertified flank or not.
    orfs = {
        (n.protein, n.orf_start, n.orf_end) == (
            best_sense_orf(n.consensus, min_aa_length=30) or (None, -1, -1)
        )
        for n in covered
    }
    assert orfs == {True}
    assert sorted(len(n.protein or "") for n in covered) == [0, 161]


def test_the_floor_is_applied_and_is_the_only_thing_that_is():
    """Prm1 is 51 aa, so the floor is 30, not 60. And it IS applied: a floor
    of 1 shipped 14,813 sub-30-aa proteins in one round."""
    rng = np.random.default_rng(12)
    tiny = "ATG" + "GCT" * 9 + "TAA"  # 10 aa
    frame = _flank(rng, 40) + tiny + _flank(rng, 40)
    members = _specs(frame, [frame] * 8)
    assert refine_template(frame, members)[0].protein is None
    assert refine_template(frame, members, min_aa_length=10)[0].protein == "MAAAAAAAAA"
    assert refine_template(frame, members, min_aa_length=11)[0].protein is None

    prm1 = "ATG" + "".join(rng.choice(_CODONS) for _ in range(50)) + "TAA"  # 51 aa
    frame = _flank(rng, 40) + prm1 + _flank(rng, 40)
    members = _specs(frame, [frame] * 8)
    assert len(refine_template(frame, members)[0].protein) == 51
    assert refine_template(frame, members, min_aa_length=60)[0].protein is None


def test_nothing_in_the_mstep_reads_a_seed_orf_or_a_support_threshold():
    import inspect

    from constellation.sequencing.transcriptome.cluster.denovo.em import mstep
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )

    params = inspect.signature(refine_template).parameters
    assert "min_aa_length" in params and "coverage_route" in params
    for gone in ("seed_orf", "support_min_depth", "support_min_agreement"):
        assert gone not in params
    for gone in ("gated_orf", "certified_columns", "_NO_LENGTH_FLOOR"):
        assert not hasattr(mstep, gone)
    assert MStepParams().min_aa_length == 30
    assert "min_aa_length" in MStepParams().kernel_kwargs()
    assert not hasattr(MStepParams(), "support_min_depth")


# ── the pooled node: the consensus step without the split ─────────────


def test_a_pooled_node_is_the_consensus_of_every_member_with_its_orf():
    """What the final merge rebuilds a survivor from. The members of a
    merged group, aligned to the survivor, give one consensus — trimmed to
    what they cover, with the deepest form's bases — and its ORF."""
    rng = np.random.default_rng(14)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(120)) + "TAA"
    frame = _flank(rng, 60) + body + _flank(rng, 60)
    # 30 members carry a substitution the frame lacks; 5 agree with it.
    at = 60 + 3 * 50 + 1
    other = "C" if frame[at] != "C" else "G"
    variant = frame[:at] + other + frame[at + 1 :]
    members = _specs(frame, [variant] * 30 + [frame] * 5)
    node = pooled_node(frame, members, template_id=7, haplotype_id=2)
    assert node is not None
    assert node.consensus == variant
    assert (node.parent_template_id, node.haplotype_id) == (7, 2)
    assert node.n_reads == 35 and node.node_weight == 35.0
    assert node.member_ids.tolist() == list(range(35))
    assert (node.protein, node.orf_start, node.orf_end) == best_sense_orf(
        variant, min_aa_length=30
    )
    assert node.protein != best_sense_orf(frame, min_aa_length=30)[0]

    # Trimmed to the covered span, like any node.
    short = frame[40:-40]
    trimmed = pooled_node(frame, _specs(frame, [short] * 10))
    assert trimmed is not None
    assert abs(len(trimmed.consensus) - len(short)) <= 5
    assert trimmed.n_trimmed_5p + trimmed.n_trimmed_3p >= 70

    assert pooled_node(frame, []) is None
    assert pooled_node(frame, members, min_aa_length=200).protein is None


# ── the coverage route is a parameter ─────────────────────────────────


def test_the_coverage_route_can_be_switched_off():
    """Every bench result since 2026-09-23 was measured with it off. Off,
    the alternative start below is one node; the allelic split still fires."""
    rng = np.random.default_rng(31)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(150)) + "TAA"
    frame = _flank(rng, 200) + body + _flank(rng, 40)
    short = frame[200:]
    members = _specs(frame, [frame] * 40 + [short] * 40)
    by_extent = refine_template(frame, members, coverage_route=True)
    assert len(by_extent) == 2
    assert by_extent[0].stats["n_coverage"] > 0

    alone = refine_template(frame, members, coverage_route=False)
    assert len(alone) == 1
    assert alone[0].n_reads == 80
    assert alone[0].stats["n_coverage"] == 0

    # Two linked substitutions: a column earns a node only by co-varying
    # with another, so one alone never splits.
    variant = list(frame)
    for at in (200 + 3 * 40 + 1, 200 + 3 * 90 + 1):
        variant[at] = "C" if frame[at] != "C" else "G"
    variant = "".join(variant)
    allelic = refine_template(
        frame, _specs(frame, [frame] * 40 + [variant] * 40), coverage_route=False
    )
    assert len(allelic) == 2
    assert sorted(n.n_reads for n in allelic) == [40, 40]


def test_a_node_is_trimmed_to_the_sequence_its_own_reads_support():
    """Zero coverage is not thin coverage. A child built on the pooled column
    plan has a column for every position of the parent, and the kernel falls
    back to the template base where nobody voted — so without trimming, a node
    emits parent sequence no read of it ever supported. That is the mechanism
    behind references inflating 1,558 → 2,346 nt across six rounds."""
    rng = np.random.default_rng(13)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(120)) + "TAA"
    tail = _flank(rng, 150)
    frame = _flank(rng, 30) + body + tail
    short = frame[: 33 + len(body)]
    nodes = refine_template(frame, _specs(frame, [short] * 25))
    assert len(nodes) == 1
    # Within a few nt: edlib's HW placement can carry the alignment a base or
    # two past the planted cut, which is coverage, not fabrication.
    assert abs(nodes[0].n_trimmed_3p - len(tail)) <= 5
    assert abs(len(nodes[0].consensus) - len(short)) <= 5
    assert not nodes[0].consensus.endswith(tail[-20:])


# ── haplotypes ────────────────────────────────────────────────────────


def test_a_lone_readthrough_deletion_does_not_become_its_own_node():
    """**Inverted deliberately.** Under pure covariance a column earns a node
    only by co-varying with another, and a lone systematic indel co-varies
    with nothing. So the H3f3b-style readthrough — a 1-nt deletion in a 5-G
    run three codons before the stop, bypassing it and reading ~60 residues
    out of the 3' UTR — is **not** created.

    That reverses ledger #22 ("kept with its 97 reads and flagged, not deleted
    or believed") and it is the stated cost of the decision, not an accident:
    the same rule is what removes the 53,239 single-indel nodes encoding an
    identical protein and the 22%-homopolymer artifacts that a fitted null
    expects anyway. The sibling test below shows the node IS created as soon
    as the deletion has a covarying partner, so the rule is pinned in both
    directions rather than only where it happens to be convenient.
    """
    rng = np.random.default_rng(17)
    head = "ATG" + "".join(rng.choice(_CODONS) for _ in range(99))  # 100 codons
    run, stop = "GGGGGG", "TAA"  # in-frame homopolymer, then the real stop
    # GCT has no stop in any of its three reading frames, so a -1 frameshift
    # reads straight through it to an explicit terminator.
    downstream = "GCT" * 60 + "TAATTAATTAA"
    frame = _flank(rng, 40) + head + run + stop + downstream + _flank(rng, 40)
    deleted = frame.replace(run + stop, "GGGGG" + stop, 1)

    # The fixture really does encode a readthrough — otherwise the test proves
    # nothing about what was given up.
    assert len(best_sense_orf(frame)[0]) == 102
    assert len(best_sense_orf(deleted)[0]) == 164

    nodes = refine_template(
        frame, _specs(frame, [frame] * 100 + [deleted] * 25)
    )
    assert len(nodes) == 1, "a lone indel has no covarying partner"
    assert nodes[0].n_reads == 125, "…and its reads are not lost, only unsplit"
    assert len(nodes[0].protein) == 102, "the majority protein"


def test_the_same_deletion_with_a_covarying_partner_does_become_a_node():
    """The sibling. Identical readthrough deletion, plus one substitution the
    same 25 reads carry. One edge is the whole difference."""
    rng = np.random.default_rng(17)
    head = "ATG" + "".join(rng.choice(_CODONS) for _ in range(99))
    run, stop = "GGGGGG", "TAA"
    downstream = "GCT" * 60 + "TAATTAATTAA"
    frame = _flank(rng, 40) + head + run + stop + downstream + _flank(rng, 40)
    deleted = frame.replace(run + stop, "GGGGG" + stop, 1)
    # A linked substitution 60 nt upstream, inside the CDS and synonymous to
    # the argument: what matters is that the same reads carry both.
    at = 100
    linked = deleted[:at] + ("A" if deleted[at] != "A" else "C") + deleted[at + 1 :]

    nodes = refine_template(
        frame, _specs(frame, [frame] * 100 + [linked] * 25)
    )
    assert len(nodes) == 2
    assert sorted(n.n_reads for n in nodes) == [25, 100]
    # The readthrough node is the longer protein on the smaller read count —
    # exactly the form a length-only heuristic would have thrown away.
    by_reads = sorted(nodes, key=lambda n: -n.n_reads)
    assert len(by_reads[0].protein) < len(by_reads[1].protein)


def test_a_minority_with_no_edge_is_not_split_off():
    """Replaces the read-floor test. The mechanism is now "no edge, not
    retained" — there is no ``min_haplotype_reads`` to fall below."""
    rng = np.random.default_rng(19)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(100)) + "TAA"
    frame = _flank(rng, 40) + body + _flank(rng, 40)

    def _alt(n_pos):
        out = list(frame)
        for p in (80, 140)[:n_pos]:
            out[p] = "A" if frame[p] != "A" else "G"
        return "".join(out)

    linked = refine_template(
        frame, _specs(frame, [frame] * 60 + [_alt(2)] * 20)
    )
    lone_reads = _specs(frame, [frame] * 60 + [_alt(1)] * 20)
    lone = refine_template(frame, lone_reads, single_site_min_frac=0.0)
    tiny = refine_template(
        frame, _specs(frame, [frame] * 60 + [_alt(2)] * 2)
    )
    assert len(linked) == 2, "two linked columns split"
    assert len(lone) == 1, "one column alone does not, by covariance"
    assert len(tiny) == 1, "and two reads give an expected cell below 5"
    assert tiny[0].n_reads == 62, "unsplit reads keep their weight"
    # Since 2026-11-28 a lone substitution at 25% of 80 reads, carried by 20,
    # splits through the single-site route.
    route = refine_template(frame, lone_reads)
    assert sorted(n.n_reads for n in route) == [20, 60]
    assert route[0].stats["n_signatures_single_site"] == 1


def test_a_minority_is_kept_by_evidence_not_by_fraction_of_the_template():
    """Replaces ``min_haplotype_frac``, whose 1% default on a 20,000-read
    template was 200 reads. There is no fraction floor now: 20 linked reads
    against 500 survive, and ``f_min`` is the only fraction in the path."""
    rng = np.random.default_rng(23)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(100)) + "TAA"
    frame = _flank(rng, 40) + body + _flank(rng, 40)
    alt = list(frame)
    for p in (80, 140):
        alt[p] = "A" if frame[p] != "A" else "G"
    members = _specs(frame, [frame] * 500 + ["".join(alt)] * 20)

    kept = refine_template(frame, members)
    assert len(kept) == 2, "20 of 520 is 3.8% — above f_min, and linked"
    assert sorted(n.n_reads for n in kept) == [20, 500]
    # Raising f_min above the effect size is what discards it, explicitly.
    coarse = refine_template(frame, members, f_min=0.10)
    assert len(coarse) == 1
    assert coarse[0].n_reads == 520, "unsplit reads keep their weight"


def test_an_alternative_start_gives_two_nodes_of_different_length():
    """Consensus length is an OUTPUT of the signature, not a constraint — which
    is how extent differences produce different-length references and why no
    separate split operation is needed. A block of coverage columns with
    identical uncovered read-sets is a clique; a ramp is not."""
    rng = np.random.default_rng(31)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(150)) + "TAA"
    frame = _flank(rng, 200) + body + _flank(rng, 40)
    short = frame[200:]  # an alternative start exactly 200 nt in
    nodes = refine_template(frame, _specs(frame, [frame] * 40 + [short] * 40))
    assert len(nodes) == 2
    assert sorted(n.n_reads for n in nodes) == [40, 40]
    lengths = sorted(len(n.consensus) for n in nodes)
    assert lengths[1] - lengths[0] > 150, "the two references differ in length"


def test_a_degradation_ramp_gives_one_node():
    """The same total extent variation, spread continuously. Every read ends
    somewhere different, so no boundary is a mode and no node is created."""
    rng = np.random.default_rng(37)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(150)) + "TAA"
    frame = _flank(rng, 200) + body + _flank(rng, 40)
    members = _specs(frame, [frame[5 * i :] for i in range(40)])
    nodes = refine_template(frame, members)
    assert len(nodes) == 1
    assert nodes[0].n_reads == 40


def test_the_major_node_carries_the_refit_substrate_and_the_counters():
    """Unit 8: ``disagreement_stats`` is components-only today, which is why
    the indel bypass existed. Exposing it here lets the round loop merge round
    r's disagreements and pass the fitted model in as round r+1's prior —
    which sidesteps the components path's hardest part entirely. There, a
    refit is retro-applied via ``reclassify_variants`` and then needs
    ``_reconcile_haplotypes_after_reclassification`` to undo columns the refit
    demoted, and that reconciliation explicitly cannot handle *promotions*.
    Consuming the fit in the next round means no second consensus pass, no
    reclassify, no reconciliation, and no promotion problem.
    """
    rng = np.random.default_rng(41)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(100)) + "TAA"
    frame = _flank(rng, 40) + body + _flank(rng, 40)
    nodes = refine_template(frame, _specs(frame, [frame] * 30))
    st = nodes[0].stats
    assert "disagreements" in st
    assert st["n_reads"] == 30
    # "The method returned one template in the tail" has to be visible rather
    # than inferred from a quiet result.
    for key in ("n_candidates", "n_allelic", "n_coverage", "n_signatures", "n_nodes"):
        assert key in st, key
    assert all(n.stats == {} for n in nodes[1:]), "diagnostics on the major only"


def test_haplotype_read_counts_sum_to_the_template_total():
    """A hard invariant, and the reason nodes are emitted by state-tuple: every
    read lands in exactly one, so quant adds up. Two independent signatures
    would otherwise give two marginals that each count every read once."""
    rng = np.random.default_rng(29)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(100)) + "TAA"
    frame = _flank(rng, 40) + body + _flank(rng, 40)
    alt = list(frame)
    for p in (80, 140):
        alt[p] = "A" if frame[p] != "A" else "G"
    short = frame[60:]
    members = _specs(frame, [frame] * 40 + ["".join(alt)] * 15 + [short] * 20)
    nodes = refine_template(frame, members)
    assert len(nodes) >= 2, "the fixture must actually split"
    assert sum(n.n_reads for n in nodes) == 75


# ── minimap2 CIGARs feed the PWM directly ─────────────────────────────


def test_specs_from_minimap2_alignments_project_correctly():
    """Round 1 needs no alignment work: minimap2's cg:Z is already a
    read→template alignment in the convention project_member wants."""
    rng = np.random.default_rng(31)
    truth = _rand(rng, 600)
    frame = truth[:300] + truth[301:]  # template missing base 300
    # A read that is the full truth, soft-clipped 20 at each end by minimap2.
    read = truth
    rows = [
        {
            "read_id": f"r{i}",
            # query=read, target=frame: the read has one base the frame lacks
            "cigar": "300=1I299=",
            "t_start": 0,
            "q_start": 0,
            "weight": 1.0,
        }
        for i in range(21)
    ]
    specs = specs_from_assignments(rows, {f"r{i}": read for i in range(21)})
    assert len(specs) == 21
    assert all(s.centroid_is_query is False for s in specs)
    res = frame_consensus(frame, specs)
    assert res.consensus == truth, "the majority insertion was not folded"


def test_specs_skips_rows_without_a_cigar():
    rows = [
        {"read_id": "a", "cigar": None, "t_start": 0, "q_start": 0},
        {"read_id": "b", "cigar": "100=", "t_start": 0, "q_start": 0},
    ]
    specs = specs_from_assignments(rows, {"a": "A" * 100, "b": "C" * 100})
    assert [s.member_seq[0] for s in specs] == ["C"]


def test_refined_orf_is_recallable_from_its_own_consensus():
    """Translation-late: the ORF the node reports must be the ORF you get by
    predicting on its consensus, not something read off haplotype columns."""
    rng = np.random.default_rng(37)
    body = "ATG" + "".join(rng.choice(_CODONS) for _ in range(120)) + "TAA"
    frame = _flank(rng, 40) + body + _flank(rng, 40)
    nodes = refine_template(frame, _specs(frame, [frame] * 30))
    node = nodes[0]
    again = best_sense_orf(node.consensus)
    assert again is not None
    assert again[0] == node.protein


def test_removing_the_floor_is_monotone():
    """It can only ADD short ORFs, never change a long one.

    `best_sense_orf` keeps the longest ATG→stop per (frame, stop) and takes
    the global max, and the longest for a given stop is its earliest in-frame
    ATG — which does not depend on the floor. That is why every M-step test
    above passes unchanged.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.orf import (
        best_sense_orf,
    )

    rng = np.random.default_rng(31)
    codons = ["GCT", "TGC", "GAT", "GAA", "TTT", "GGT", "CAT", "ATT", "AAA", "CTT"]
    long_orf = "ATG" + "".join(rng.choice(codons) for _ in range(99)) + "TAA"
    seq = "GGCACT" + long_orf + "CCTAGG"
    assert best_sense_orf(seq, min_aa_length=1) == best_sense_orf(
        seq, min_aa_length=60
    )
    # ...and where the floor found nothing, no floor finds the short one.
    short = "GGCACT" + "ATG" + "GCT" * 4 + "TAA" + "CCTAGG"
    assert best_sense_orf(short, min_aa_length=60) is None
    assert best_sense_orf(short, min_aa_length=1) is not None


def test_a_node_s_ends_are_its_reads_median_ends() -> None:
    """2026-11-20: a node keeps from its reads' median start to their median
    end. Four full-length reads among six starting 25 nt in (or ending 20
    nt early) made the union node as long as the four; the median node is
    the extent most of its reads share."""
    import random

    from constellation.sequencing.transcriptome.cluster.denovo.consensus import MemberSpec
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import pooled_node

    rng = random.Random(5)
    frame = "".join(rng.choice("ACGT") for _ in range(400))
    full = [MemberSpec(frame, 1.0, "400=", False, 0, 0, i) for i in range(4)]
    late = [MemberSpec(frame[25:], 1.0, "375=", False, 25, 0, 4 + i) for i in range(6)]
    early = [MemberSpec(frame[:380], 1.0, "380=", False, 0, 0, 4 + i) for i in range(6)]
    assert pooled_node(frame, full + late, node_extent="union").consensus == frame
    median = pooled_node(frame, full + late, node_extent="median")
    assert median.consensus == frame[25:] and median.n_trimmed_5p == 25
    assert pooled_node(frame, full + early, node_extent="union").consensus == frame
    assert pooled_node(frame, full + early, node_extent="median").consensus == frame[:380]
    # A majority of full-length reads keeps the full extent either way.
    assert pooled_node(frame, full + late[:3], node_extent="median").consensus == frame
    with pytest.raises(ValueError):
        pooled_node(frame, full, node_extent="longest")


def test_a_run_recorded_before_node_extent_replays_as_union() -> None:
    import dataclasses

    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import MStepParams
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import _mstep_params

    old = {k: v for k, v in dataclasses.asdict(MStepParams()).items() if k != "node_extent"}
    assert _mstep_params(old, MStepParams).node_extent == "union"
    assert MStepParams().node_extent == "median"
    assert _mstep_params(dataclasses.asdict(MStepParams()), MStepParams).node_extent == "median"


# ── molecule ends are extent, not a reason to split (2026-11-24) ──────


def _at(frame: str, read: str, start: int, member_id: int, cigar: str | None = None):
    """``read`` aligned to all of ``frame`` from read offset ``start``: the
    read bases before ``start`` and after the frame are its 5'/3' flanks,
    which is how the E-step's alignments reach the PWM."""
    return MemberSpec(read, 1.0, cigar or f"{len(frame)}M", False, 0, start, member_id)


def _ragged_ends(rng, frame: str, n: int, first_id: int = 0, body: str | None = None):
    """``n`` reads of ``body`` (default ``frame``) in four end classes: a
    quarter as the frame, a quarter running 3 nt past its 3' end, a quarter
    12 nt past its 5' end, a quarter past both. The extent rule admits all of
    them to one template; only the flanks differ."""
    body = body or frame
    ext5, ext3 = _rand(rng, 12), "GAT"
    reads = []
    for i in range(n):
        five, three = (i % 4) in (2, 3), (i % 4) in (1, 3)
        seq = (ext5 if five else "") + body + (ext3 if three else "")
        reads.append(_at(frame, seq, 12 if five else 0, first_id + i))
    return reads


def test_molecule_end_variation_alone_does_not_split():
    """The Nov2026 twins (Tubb4b 1378/1379): a template split by which reads
    end one cleavage site later and which carry an alternative start. Every
    one of those columns is a terminal extension; ruled out, the template is
    one node. Admitted, as before, they split it."""
    rng = np.random.default_rng(83)
    frame = _rand(rng, 600)
    members = _ragged_ends(rng, frame, 100)

    nodes = refine_template(frame, members)
    assert len(nodes) == 1
    assert nodes[0].n_reads == 100
    assert nodes[0].stats["n_excluded_extension"] > 0

    before = refine_template(frame, members, candidate_extensions=True, fold_same=False)
    assert len(before) > 1
    assert before[0].stats["n_excluded_extension"] == 0


def test_an_interior_variant_near_an_end_still_splits():
    """The Prm2 C/C pair: two linked substitutions 40 and 45 nt from the 5'
    end in a minority, among reads whose ends vary. Only the interior pair
    splits the template, and the minority node carries it."""
    rng = np.random.default_rng(89)
    frame = _rand(rng, 600)
    alt = list(frame)
    for p in (40, 45):
        alt[p] = "A" if frame[p] != "A" else "C"
    alt = "".join(alt)
    members = _ragged_ends(rng, frame, 70) + _ragged_ends(
        rng, frame, 30, first_id=70, body=alt
    )

    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [30, 70]
    minor = min(nodes, key=lambda n: n.n_reads)
    assert alt[30:60] in minor.consensus
    assert frame[30:60] not in minor.consensus


def test_an_insertion_at_the_first_interior_junction_is_still_a_candidate():
    """Only the blocks before the template's first base and after its last are
    extent. An insertion between its first two bases is an interior column
    (``COL_INSERTED``) and stays a candidate."""
    from constellation.sequencing.transcriptome.cluster.denovo.consensus import (
        COL_INSERTED,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        refine_template_with_internals,
    )

    rng = np.random.default_rng(97)
    frame = _rand(rng, 600)
    ins = "T" if frame[1] != "T" else "A"
    sub = "A" if frame[300] != "A" else "C"
    carrier = frame[0] + ins + frame[1:300] + sub + frame[301:]
    members = [_at(frame, frame, 0, i) for i in range(70)] + [
        _at(frame, carrier, 0, 70 + i, cigar="1M1I599M") for i in range(30)
    ]
    nodes, internals = refine_template_with_internals(frame, members)
    kind = internals.pooled.column_kind
    inserted = [c for c in internals.cand.columns.tolist() if kind[c] == COL_INSERTED]
    assert inserted, "the first-junction insertion column is a candidate"
    assert sorted(n.n_reads for n in nodes) == [30, 70]


def test_a_run_recorded_before_the_extension_rule_replays_with_extensions() -> None:
    import dataclasses

    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import MStepParams
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import _mstep_params

    old = {
        k: v
        for k, v in dataclasses.asdict(MStepParams()).items()
        if k != "candidate_extensions"
    }
    assert _mstep_params(old, MStepParams).candidate_extensions is True
    assert MStepParams().candidate_extensions is False
    assert MStepParams().kernel_kwargs()["candidate_extensions"] is False


# ── a split never emits two children the graph would call the same ────


def test_children_that_are_the_same_are_one_node():
    """With extension columns admitted (the rule before), the ragged-ends
    template splits on its ends — and every child emits the same sequence
    over the span it shares with the others, its ends within 12 nt. The
    graph would call them `equivalent` with no edits; they are one node."""
    rng = np.random.default_rng(101)
    frame = _rand(rng, 600)
    members = _ragged_ends(rng, frame, 100)

    apart = refine_template(frame, members, candidate_extensions=True, fold_same=False)
    assert len(apart) > 1
    folded = refine_template(frame, members, candidate_extensions=True)
    assert len(folded) == 1
    assert folded[0].n_reads == 100
    assert folded[0].stats["n_folded_same"] == len(apart) - 1
    assert folded[0].stats["n_nodes"] == 1
    # The same under the median extent the loop runs with.
    assert len(
        refine_template(frame, members, candidate_extensions=True, node_extent="median")
    ) == 1


def test_same_children_fold_and_a_real_variant_stays_apart():
    """Ends split three ways and an interior pair a fourth: the children that
    differ only at their ends are one node, the carriers of the pair another."""
    rng = np.random.default_rng(103)
    frame = _rand(rng, 600)
    alt = list(frame)
    for p in (300, 305):
        alt[p] = "A" if frame[p] != "A" else "C"
    alt = "".join(alt)
    members = _ragged_ends(rng, frame, 70) + _ragged_ends(
        rng, frame, 30, first_id=70, body=alt
    )
    nodes = refine_template(frame, members, candidate_extensions=True)
    assert sorted(n.n_reads for n in nodes) == [30, 70]
    minor = min(nodes, key=lambda n: n.n_reads)
    assert alt[290:320] in minor.consensus
    assert [n.haplotype_id for n in nodes] == [0, 1]
    assert nodes[0].n_reads == 70, "ids follow weight after the fold"


def test_a_template_with_no_same_children_is_emitted_as_before():
    """The fold is inert where nothing is the same: node for node, read for
    read, the emission is the one before the rule."""
    rng = np.random.default_rng(89)
    frame = _rand(rng, 600)
    alt = list(frame)
    for p in (40, 45):
        alt[p] = "A" if frame[p] != "A" else "C"
    alt = "".join(alt)
    members = [_at(frame, frame, 0, i) for i in range(70)] + [
        _at(frame, alt, 0, 70 + i) for i in range(30)
    ]
    on = refine_template(frame, members)
    off = refine_template(frame, members, fold_same=False)
    assert [(n.haplotype_id, n.consensus, n.member_ids.tolist()) for n in on] == [
        (n.haplotype_id, n.consensus, n.member_ids.tolist()) for n in off
    ]
    assert on[0].stats["n_folded_same"] == 0


class _Child:
    """The fields the sameness test reads, on a plan with no gaps."""

    def __init__(self, codes: np.ndarray):
        self.winner = codes
        self.frame_of_cons = np.arange(codes.shape[0])
        self.consensus = "".join("ACGT"[int(c)] for c in codes)


def test_sameness_is_a_tolerance_and_does_not_chain():
    """Children starting 0, 25 and 50 nt in: each neighbouring pair is within
    the 30-nt tolerance, the outer pair is not. Grouped as the merge groups
    (the heaviest claiming, the group's ends held to the tolerance), the
    middle child takes one neighbour and the other stays apart, never all
    three — which union-find over the pairs would give."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        _same_groups,
        same_children,
    )

    rng = np.random.default_rng(7)
    codes = rng.integers(0, 4, 600).astype(np.int8)
    plan = _Child(codes)
    mid, early, late = (plan, 25, 600), (plan, 0, 600), (plan, 50, 600)
    built = [mid, early, late]  # heaviest first
    a, b, off_5p, _ = same_children(built, tol_5p=30, tol_3p=30, short_tol_div=10)
    assert sorted(zip(a.tolist(), b.tolist())) == [(0, 1), (0, 2)]
    assert dict(zip(b.tolist(), off_5p.tolist())) == {1: 25, 2: -25}
    head = _same_groups(built, tol_5p=30, tol_3p=30, short_tol_div=10)
    assert head.tolist() == [0, 0, 2]

    # One base different inside the shared span: not the same.
    other = codes.copy()
    other[300] = (other[300] + 1) % 4
    a, *_ = same_children(
        [(plan, 0, 600), (_Child(other), 0, 600)], tol_5p=30, tol_3p=30, short_tol_div=10
    )
    assert a.size == 0
    # A short template's tolerance is a tenth of it, as in the graph.
    a, *_ = same_children(
        [(plan, 0, 200), (plan, 25, 200)], tol_5p=30, tol_3p=30, short_tol_div=10
    )
    assert a.size == 0


def test_a_run_recorded_before_the_fold_replays_without_it() -> None:
    import dataclasses

    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import MStepParams
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import _mstep_params
    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import EmParams

    old = {
        k: v for k, v in dataclasses.asdict(MStepParams()).items()
        if k not in ("fold_same", "same_tol_5p", "same_tol_3p", "same_short_tol_div")
    }
    assert _mstep_params(old, MStepParams).fold_same is False
    assert MStepParams().fold_same is True
    # The M-step judges sameness at the merge's tolerance.
    assert EmParams().mstep.same_tol_5p == 30
    narrowed = EmParams(merge_tol_5p=10)
    assert (narrowed.mstep.same_tol_5p, narrowed.mstep.same_tol_3p) == (10, 30)
    assert EmParams(end_tolerance=20).mstep.same_tol_3p == 20


def test_children_with_one_sequence_in_different_columns_are_the_same():
    """Every read is the same molecule, one A short of a 5-A run. Seventy
    alignments put the deletion at the run's first column and thirty at its
    last: two co-optimal placements, two anticorrelated columns, a split —
    and two children that emit the same sequence. Sameness is decided on the
    sequence, not the columns (Codex's review, 2026-11-25)."""
    rng = np.random.default_rng(107)
    left, right = _flank(rng, 300), _flank(rng, 295)
    left = left[:-1] + ("C" if left[-1] == "A" else left[-1])
    right = ("G" if right[0] == "A" else right[0]) + right[1:]
    frame = left + "AAAAA" + right
    read = left + "AAAA" + right
    first = f"300M1D{len(frame) - 301}M"
    last = f"304M1D{len(frame) - 305}M"
    members = [_at(frame, read, 0, i, cigar=first) for i in range(70)] + [
        _at(frame, read, 0, 70 + i, cigar=last) for i in range(30)
    ]
    # Under the rule before 2026-11-28 the two columns are tested as a pair
    # and split the template, and the fold undoes it.
    old_rule = dict(homopolymer_one_site=False, homopolymer_splits=True)
    apart = refine_template(frame, members, fold_same=False, **old_rule)
    assert [n.n_reads for n in apart] == [70, 30]
    assert apart[0].consensus == apart[1].consensus == read
    folded = refine_template(frame, members, **old_rule)
    assert [n.n_reads for n in folded] == [100]
    assert folded[0].consensus == read
    assert folded[0].stats["n_folded_same"] == 1
    # Now the two columns are one site: never a pair, never a split.
    one = refine_template(frame, members, fold_same=False)
    assert [n.n_reads for n in one] == [100] and one[0].consensus == read
    assert one[0].stats["n_pairs_same_site"] == 1
    assert one[0].stats["n_signatures"] == 0


def test_a_child_related_to_none_does_not_change_whether_others_fold():
    """300 and 273 nt, 27 apart: the same, at the shorter's tolerance (27).
    A 268-nt child related to neither must not lower it."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        _same_groups,
    )

    rng = np.random.default_rng(11)
    plan = _Child(rng.integers(0, 4, 300).astype(np.int8))
    unrelated = _Child(rng.integers(0, 4, 268).astype(np.int8))
    kw = dict(tol_5p=30, tol_3p=30, short_tol_div=10)
    alone = [(plan, 0, 300), (plan, 27, 300)]
    assert _same_groups(alone, **kw).tolist() == [0, 0]
    for built in (alone + [(unrelated, 0, 268)], [(unrelated, 0, 268)] + alone):
        head = _same_groups(built, **kw).tolist()
        pair = [i for i, b in enumerate(built) if b[0] is plan]
        lone = next(i for i, b in enumerate(built) if b[0] is unrelated)
        assert head[pair[0]] == head[pair[1]] == pair[0]
        assert head[lone] == lone


def test_a_group_holds_every_pair_to_sameness():
    """A child lacking the first 20 nt is the same as two full-length ones
    that differ inside those 20 nt; they are not the same as each other. It
    takes one, never both."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        _same_groups,
    )

    rng = np.random.default_rng(13)
    codes = rng.integers(0, 4, 900).astype(np.int8)
    other = codes.copy()
    other[[5, 10]] = (other[[5, 10]] + 1) % 4
    short, full, variant = (_Child(codes), 20, 900), (_Child(codes), 0, 900), (
        _Child(other),
        0,
        900,
    )
    head = _same_groups(
        [short, full, variant], tol_5p=30, tol_3p=30, short_tol_div=10
    ).tolist()
    assert head == [0, 0, 2]


# ── a homopolymer run is one site (2026-11-28, ledger #84) ────────────


def _run_frame(rng, run: str, n_left=300, n_right=300):
    """A frame with ``run`` between flanks that do not extend it."""
    left, right = _flank(rng, n_left), _flank(rng, n_right)
    b = run[0]
    other = "C" if b != "C" else "A"
    left = left[:-1] + (other if left[-1] == b else left[-1])
    right = (other if right[0] == b else right[0]) + right[1:]
    return left, right


def test_a_two_base_deletion_written_at_two_columns_does_not_split():
    """Tubb4b 479's mechanism: 10% of reads are two G short of a G6, and the
    two missing bases are two gap columns of one run that co-vary perfectly
    (phi 1). Before, that was an edge and a split; one site, it is neither."""
    rng = np.random.default_rng(84)
    left, right = _run_frame(rng, "GGGGGG")
    frame = left + "GGGGGG" + right
    short = left + "GGGG" + right
    cig = f"{len(left)}M2D{len(right) + 4}M"
    members = [_at(frame, frame, 0, i) for i in range(180)] + [
        _at(frame, short, 0, 180 + i, cigar=cig) for i in range(20)
    ]
    one = refine_template(frame, members)
    assert [n.n_reads for n in one] == [200]
    assert one[0].stats["n_pairs_same_site"] >= 1
    before = refine_template(
        frame, members, homopolymer_one_site=False, fold_same=False, homopolymer_splits=True
    )
    assert len(before) == 2 and sorted(n.n_reads for n in before) == [20, 180]
    # With the pair tested again but the length rule on, the edge is made
    # and the signature holds nothing but run lengths: not resolved.
    caught = refine_template(frame, members, homopolymer_one_site=False)
    assert [n.n_reads for n in caught] == [200]
    assert caught[0].stats["n_signatures_homopolymer"] == 1
    assert caught[0].stats["n_signatures"] == 0
    assert caught[0].consensus == frame


def test_a_runs_shorter_and_longer_alleles_are_one_site():
    """1700010I14Rik / Chchd6: a run's deletion column and its insertion
    column carry its shorter and longer alleles. They exclude each other
    perfectly, which the depletion tail calls an edge; one site, they are
    not a pair."""
    rng = np.random.default_rng(85)
    left, right = _run_frame(rng, "AAAAAA")
    frame = left + "AAAAAA" + right
    shorter = left + "AAAAA" + right
    longer = left + "AAAAAAA" + right
    cut = len(left) + 6
    members = (
        [_at(frame, frame, 0, i) for i in range(140)]
        + [
            _at(frame, shorter, 0, 140 + i, cigar=f"{len(left) + 5}M1D{len(right)}M")
            for i in range(30)
        ]
        + [
            _at(frame, longer, 0, 170 + i, cigar=f"{cut}M1I{len(right)}M")
            for i in range(30)
        ]
    )
    one = refine_template(frame, members)
    assert [n.n_reads for n in one] == [200]
    assert one[0].stats["n_pairs_same_site"] >= 1


def test_a_substitution_inside_a_run_still_pairs():
    """Ccl27a: a base change inside a run is a different base, not a length
    change, and is a site of its own. Two linked ones split as before."""
    rng = np.random.default_rng(86)
    left, right = _run_frame(rng, "GGGGGG")
    frame = left + "GGGGGG" + right
    var = left + "GGAGGG" + right
    var = var[:100] + ("T" if var[100] != "T" else "C") + var[101:]
    members = [_at(frame, frame, 0, i) for i in range(150)] + [
        _at(frame, var, 0, 150 + i) for i in range(50)
    ]
    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [50, 150]
    assert nodes[0].stats["n_pairs_same_site"] == 0


def test_a_run_recorded_before_one_site_replays_without_it():
    from dataclasses import asdict

    from constellation.sequencing.transcriptome.cluster.denovo.em import replay
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )

    old = {k: v for k, v in asdict(MStepParams()).items() if k != "homopolymer_one_site"}
    assert replay._mstep_params(old, MStepParams).homopolymer_one_site is False
    assert MStepParams().homopolymer_one_site is True


# ── an edge needs an effect size (2026-11-28) ─────────────────────────


def _with_subs(seq: str, at: list[int]) -> str:
    s = list(seq)
    for i in at:
        s[i] = "T" if s[i] != "T" else "C"
    return "".join(s)


def test_linked_substitutions_at_three_percent_still_split():
    """phi ~1 at any frequency: 15 of 500 reads carry two linked
    substitutions. f_min 0.02 keeps 1% columns out of candidacy."""
    rng = np.random.default_rng(90)
    frame = _flank(rng, 600)
    var = _with_subs(frame, [150, 420])
    members = [_at(frame, frame, 0, i) for i in range(485)] + [
        _at(frame, var, 0, 485 + i) for i in range(15)
    ]
    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [15, 485]
    assert nodes[0].stats["n_pairs_below_linkage"] == 0


def _weakly_covarying(rng, n=2000):
    """Two substitution-like error columns, each minor in 10% of reads and
    together in 2% (1% expected): low-quality reads err at both. phi ~0.11,
    significant at this depth."""
    frame = _flank(rng, 600)
    both, only_u, only_v = int(0.02 * n), int(0.08 * n), int(0.08 * n)
    u, v = 150, 420
    seqs = (
        [_with_subs(frame, [u, v])] * both
        + [_with_subs(frame, [u])] * only_u
        + [_with_subs(frame, [v])] * only_v
        + [frame] * (n - both - only_u - only_v)
    )
    return frame, [_at(frame, s, 0, i) for i, s in enumerate(seqs)]


def test_a_weak_co_variation_does_not_split_a_template():
    rng = np.random.default_rng(91)
    frame, members = _weakly_covarying(rng)
    nodes = refine_template(frame, members)
    assert [n.n_reads for n in nodes] == [2000]
    assert nodes[0].stats["n_pairs_below_linkage"] == 1
    assert nodes[0].stats["n_significant_edges"] == 0
    before = refine_template(frame, members, min_linkage_phi=0.0)
    assert len(before) > 1


def test_a_refused_pair_is_in_the_evidence_but_not_an_edge():
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        compact_evidence,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        refine_template_with_internals,
    )

    rng = np.random.default_rng(92)
    frame, members = _weakly_covarying(rng)
    nodes, internals = refine_template_with_internals(frame, members)
    m = len(members)
    ev = compact_evidence(
        round_index=2,
        template_id=7,
        internals=internals,
        read_row=np.arange(m),
        haplotype_of_read=np.zeros(m, np.int32),
        member_pos=np.arange(m),
    )
    cov = ev["covariance"].to_pylist()
    assert len(cov) == 1 and cov[0]["below_linkage"] is True
    assert cov[0]["phi"] == pytest.approx(0.111, abs=0.02)
    cols = ev["columns"].to_pylist()
    assert all(c["signature"] == -1 and not c["kept"] for c in cols)


def test_a_run_recorded_before_the_effect_floor_replays_without_it():
    from dataclasses import asdict

    from constellation.sequencing.transcriptome.cluster.denovo.em import replay
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )

    old = {k: v for k, v in asdict(MStepParams()).items() if k != "min_linkage_phi"}
    assert replay._mstep_params(old, MStepParams).min_linkage_phi == 0.0
    with pytest.raises(ValueError, match="min_linkage_phi"):
        MStepParams(min_linkage_phi=1.5)


# ── homopolymer length is not evidence on its own (2026-11-28, P3) ────


class _PlanChild:
    """A child on a plan WITH gaps: ``codes`` are frame winners, 4 a gap."""

    def __init__(self, codes):
        self.winner = np.asarray(codes, dtype=np.int8)
        self.frame_of_cons = np.flatnonzero(self.winner != 4)
        self.consensus = "".join("ACGT"[int(c)] for c in self.winner if c != 4)


def _plan_children(rng, *, n=400, run_at=300, snp_at=100):
    """The worked example's four children on one plan: SNP major/minor by
    a G5 run read as G5 or G4 (its last column a gap)."""
    codes = rng.integers(0, 4, n).astype(np.int8)
    codes[codes == 2] = 0  # no stray G runs
    codes[run_at : run_at + 5] = 2
    snp_minor = (int(codes[snp_at]) + 1) % 4
    if snp_minor == 2:
        snp_minor = 3

    def child(snp: bool, g4: bool):
        c = codes.copy()
        if snp:
            c[snp_at] = snp_minor
        if g4:
            c[run_at + 4] = 4
        return _PlanChild(c)

    # Heaviest first: (=, G5) 704, (T, G4) 176, (=, G4) 96, (T, G5) 24.
    return [
        (child(False, False), 0, n),
        (child(True, True), 0, n - 1),
        (child(False, True), 0, n - 1),
        (child(True, False), 0, n),
    ]


def test_the_length_rule_folds_satellites_whatever_made_them():
    """Step 5 alone: four children of the worked example fold to two. Each
    satellite differs from its own allele only in the run; the two alleles
    differ at the SNP as well, and stay apart."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        FOLD_HOMOPOLYMER,
        _fold_groups,
    )

    built = _plan_children(np.random.default_rng(3))
    kw = dict(tol_5p=30, tol_3p=30, short_tol_div=10)
    head, kind = _fold_groups(built, hp_min_run=2, **kw)
    assert head.tolist() == [0, 1, 0, 1]
    assert kind == [None, None, FOLD_HOMOPOLYMER, FOLD_HOMOPOLYMER]
    # Without the rule nothing folds: none of them is the same as another.
    assert _fold_groups(built, **kw)[0].tolist() == [0, 1, 2, 3]
    # A split the sample route made on purpose is never undone by it.
    protected = np.zeros((4, 4), dtype=bool)
    protected[0, 2] = protected[2, 0] = True
    head, _ = _fold_groups(built, hp_min_run=2, protected=protected, **kw)
    assert head.tolist() == [0, 1, 2, 1]


def test_a_byte_identical_protected_pair_still_folds_as_same():
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        FOLD_SAME,
        _fold_groups,
    )

    built = _plan_children(np.random.default_rng(4))
    twin = [built[0], (built[0][0], 0, built[0][2])]
    protected = np.ones((2, 2), dtype=bool)
    head, kind = _fold_groups(
        twin, tol_5p=30, tol_3p=30, short_tol_div=10, hp_min_run=2, protected=protected
    )
    assert head.tolist() == [0, 0] and kind == [None, FOLD_SAME]


def test_the_union_relation_still_holds_every_pair():
    """A starts 25 nt before B and B 25 before C; each neighbour pair is
    within 30 nt (and differs in one run), the outer pair is not. B joins A;
    C stays apart."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        _fold_groups,
    )

    rng = np.random.default_rng(5)
    codes = rng.integers(0, 4, 600).astype(np.int8)
    codes[codes == 2] = 0
    codes[400:405] = 2
    short = codes.copy()
    short[404] = 4
    a, b, c = _PlanChild(codes), _PlanChild(short), _PlanChild(codes)
    built = [(a, 0, 600), (b, 25, 599), (c, 50, 600)]
    head, _ = _fold_groups(built, tol_5p=30, tol_3p=30, short_tol_div=10, hp_min_run=2)
    assert head.tolist() == [0, 0, 2]


def _worked_example(rng):
    """1,000 reads: a C>T-like SNP at 20% that carries G5 -> G4, and the G5
    run a hotspot erring 12% of the time in either direction."""
    left, right = _run_frame(rng, "GGGGG")
    frame = left + "GGGGG" + right
    snp = 150
    swap = "T" if left[snp] != "T" else "C"
    minor_left = left[:snp] + swap + left[snp + 1 :]
    g4_cigar = f"{len(left) + 4}M1D{len(right)}M"
    groups = [
        (704, left, "GGGGG", None),
        (96, left, "GGGG", g4_cigar),
        (176, minor_left, "GGGG", g4_cigar),
        (24, minor_left, "GGGGG", None),
    ]
    members = []
    for n, lft, run, cig in groups:
        for _ in range(n):
            members.append(_at(frame, lft + run + right, 0, len(members), cigar=cig))
    return frame, members, minor_left + "GGGG" + right


def test_a_homopolymer_pattern_inside_a_real_signature_is_not_a_node():
    """Review finding 1: the SNP and the G run co-vary (phi ~0.68, an edge),
    so they are one signature, and on main the hotspot's error reads grow
    their own patterns: four nodes, two of them homopolymer satellites the
    kin guard would protect for good. Resolved on the SNP alone: two."""
    rng = np.random.default_rng(1128)
    frame, members, minor = _worked_example(rng)
    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [200, 800]
    major = next(n for n in nodes if n.n_reads == 800)
    minor_node = next(n for n in nodes if n.n_reads == 200)
    assert major.consensus == frame
    assert minor_node.consensus == minor  # the SNP and G4: the length change rides
    assert len(minor_node.allele_string) == 1  # only the SNP distinguishes it
    assert len(minor_node.declared_variants) == 1
    st = nodes[0].stats
    assert st["n_signatures"] == 1 and st["n_signatures_homopolymer"] == 0
    old = refine_template(frame, members, homopolymer_splits=True)
    assert len(old) == 4


def test_the_mixed_signature_records_which_columns_resolved():
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        compact_evidence,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
        refine_template_with_internals,
    )

    rng = np.random.default_rng(1128)
    frame, members, _minor = _worked_example(rng)
    _nodes, internals = refine_template_with_internals(frame, members)
    m = len(members)
    ev = compact_evidence(
        round_index=2,
        template_id=1,
        internals=internals,
        read_row=np.arange(m),
        haplotype_of_read=np.zeros(m, np.int32),
        member_pos=np.arange(m),
    )
    cols = {c["frame_col"]: c for c in ev["columns"].to_pylist()}
    in_sig = [c for c in cols.values() if c["signature"] == 0]
    assert sorted(c["resolving"] for c in in_sig) == [False, True]
    assert all(c["signature_kind"] == "clique" for c in in_sig)
    gap_col = next(c for c in in_sig if c["minor"] == 4 or c["major"] == 4)
    assert gap_col["resolving"] is False and gap_col["hp_run"] >= 2


def test_a_gap_at_a_substitution_column_grows_no_pattern():
    """A deletion aligned at the SNP column in 8 of the minor reads is a
    third state on main and BIC grows a pattern of it; it says nothing about
    the base, so it is unobserved, and the reads are placed by the linked
    column."""
    rng = np.random.default_rng(31)
    frame = list(_flank(rng, 600))
    for p in (200, 400):  # bases that are not part of a run
        frame[p - 1], frame[p + 1] = "A", "C"
        frame[p] = "G"
    frame = "".join(frame)
    var = frame[:200] + "T" + frame[201:400] + "T" + frame[401:]
    gapped = frame[:200] + frame[201:400] + "T" + frame[401:]
    members = [_at(frame, frame, 0, i) for i in range(300)]
    members += [_at(frame, var, 0, 300 + i) for i in range(92)]
    members += [
        _at(frame, gapped, 0, 392 + i, cigar=f"200M1D{len(frame) - 201}M") for i in range(8)
    ]
    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [100, 300]
    old = refine_template(frame, members, homopolymer_splits=True)
    assert len(old) == 3


def test_two_runs_weakly_co_varying_do_not_split_even_without_the_floor():
    """Tcp1-like: two homopolymer columns of different runs, each in error in
    10% of reads and together in 2%. With the effect floor off the edge is
    made; the signature holds nothing but run lengths and is not resolved."""
    rng = np.random.default_rng(32)
    left, mid = _run_frame(rng, "GGGGG", n_right=200)
    mid, right = _run_frame(np.random.default_rng(33), "AAAAA", n_left=200)
    frame = left + "GGGGG" + mid + "AAAAA" + right
    g = len(left) + 4
    a = g + 1 + len(mid) + 4
    cig_g = f"{g}M1D{len(frame) - g - 1}M"
    cig_a = f"{a}M1D{len(frame) - a - 1}M"
    cig_b = f"{g}M1D{a - g - 1}M1D{len(frame) - a - 1}M"
    del_g = frame[:g] + frame[g + 1 :]
    del_a = frame[:a] + frame[a + 1 :]
    both = frame[:g] + frame[g + 1 : a] + frame[a + 1 :]
    n = 2000
    members = []
    for k, (seq, cig) in enumerate(
        [(both, cig_b)] * 40 + [(del_g, cig_g)] * 160 + [(del_a, cig_a)] * 160
        + [(frame, None)] * (n - 360)
    ):
        members.append(_at(frame, seq, 0, k, cigar=cig))
    nodes = refine_template(frame, members, min_linkage_phi=0.0)
    assert [x.n_reads for x in nodes] == [n]
    assert nodes[0].stats["n_signatures_homopolymer"] == 1
    old = refine_template(frame, members, min_linkage_phi=0.0, homopolymer_splits=True)
    assert len(old) > 1


def test_a_run_recorded_before_the_length_rule_replays_with_homopolymer_splits():
    from dataclasses import asdict

    from constellation.sequencing.transcriptome.cluster.denovo.em import replay
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )

    old = {k: v for k, v in asdict(MStepParams()).items() if k != "homopolymer_splits"}
    assert replay._mstep_params(old, MStepParams).homopolymer_splits is True
    assert MStepParams().homopolymer_splits is False
    with pytest.raises(ValueError, match="homopolymer_min_run"):
        MStepParams(homopolymer_min_run=1)


# ── the single-site route (2026-11-28, ledger #85) ────────────────────


def _lone(rng, *, n=200, frac=0.4, pos=300, kind="sub", run=None):
    """A template whose minority differs at ONE site: a substitution, a
    run-1 deletion, or a homopolymer length change."""
    if kind == "hp":
        left, right = _run_frame(rng, run)
        frame = left + run + right
        var = left + run[:-1] + right
        cig = f"{len(left) + len(run) - 1}M1D{len(right)}M"
    else:
        frame = list(_flank(rng, 600))
        frame[pos - 1], frame[pos], frame[pos + 1] = "A", "G", "C"  # not in a run
        frame = "".join(frame)
        if kind == "sub":
            var, cig = frame[:pos] + "T" + frame[pos + 1 :], None
        else:  # a deletion of the lone G
            var, cig = frame[:pos] + frame[pos + 1 :], f"{pos}M1D{len(frame) - pos - 1}M"
    k = int(round(frac * n))
    members = [_at(frame, frame, 0, i) for i in range(n - k)] + [
        _at(frame, var, 0, n - k + i, cigar=cig) for i in range(k)
    ]
    return frame, var, members


def test_a_lone_substitution_splits_through_the_route():
    """Mkrn1 / Rab3ip: a genotype-perfect allele alone in its template."""
    frame, var, members = _lone(np.random.default_rng(40))
    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [80, 120]
    assert next(n for n in nodes if n.n_reads == 80).consensus == var
    assert nodes[0].stats["n_signatures_single_site"] == 1
    assert len(refine_template(frame, members, single_site_min_frac=0.0)) == 1


def test_the_frequency_and_read_floors_bound_the_route():
    frame, _var, members = _lone(np.random.default_rng(41), frac=0.15)
    assert len(refine_template(frame, members)) == 1
    assert len(refine_template(frame, members, single_site_min_frac=0.1)) == 2
    frame, _var, few = _lone(np.random.default_rng(42), n=50, frac=0.3)
    assert len(refine_template(frame, few)) == 1  # 15 minor reads < 20
    assert len(refine_template(frame, few, single_site_min_reads=10)) == 2


def test_a_lone_homopolymer_length_never_splits_by_frequency():
    frame, _var, members = _lone(np.random.default_rng(43), kind="hp", run="GGGGG")
    for kw in ({}, {"single_site_min_frac": 0.05}, {"single_site_indels": True}):
        assert len(refine_template(frame, members, **kw)) == 1
    allowed = refine_template(frame, members, homopolymer_splits=True)
    assert sorted(n.n_reads for n in allowed) == [80, 120]


def test_a_lone_run_one_indel_splits_only_when_indels_are_admitted():
    frame, var, members = _lone(np.random.default_rng(44), kind="indel")
    assert len(refine_template(frame, members)) == 1
    nodes = refine_template(frame, members, single_site_indels=True)
    assert sorted(n.n_reads for n in nodes) == [80, 120]
    assert next(n for n in nodes if n.n_reads == 80).consensus == var


def test_a_gap_at_the_lone_substitution_makes_no_third_node():
    """A two-state split: the minor allele against everything else. Six of
    the minor reads carry a deletion there instead; they are not a third
    pattern of their own."""
    rng = np.random.default_rng(45)
    frame, var, members = _lone(rng)
    pos = 300
    gapped = frame[:pos] + frame[pos + 1 :]
    cig = f"{pos}M1D{len(frame) - pos - 1}M"
    members = members[:-6] + [
        _at(frame, gapped, 0, len(members) - 6 + i, cigar=cig) for i in range(6)
    ]
    nodes = refine_template(frame, members)
    assert sorted(n.n_reads for n in nodes) == [74, 126]


def test_at_most_max_sites_lone_sites_split_a_template():
    rng = np.random.default_rng(46)
    frame = list(_flank(rng, 900))
    sites = [100, 250, 400, 550, 700]
    for p in sites:
        frame[p - 1], frame[p], frame[p + 1] = "A", "G", "C"
    frame = "".join(frame)
    members = []
    for i in range(300):
        s = list(frame)
        for k, p in enumerate(sites):
            if (i >> k) & 1 and rng.random() < 0.8:
                s[p] = "T"
        members.append(_at(frame, "".join(s), 0, i))
    nodes = refine_template(frame, members, max_nodes=64, min_node_reads=1)
    assert nodes[0].stats["n_signatures_single_site"] == 3
    one = refine_template(frame, members, single_site_max_sites=1)
    assert one[0].stats["n_signatures_single_site"] == 1 and len(one) == 2


def test_a_floor_the_estep_would_undo_is_refused():
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import EmParams

    with pytest.raises(ValueError, match="support_ratio"):
        EmParams(mstep=MStepParams(single_site_min_frac=0.04))
    EmParams(mstep=MStepParams(single_site_min_frac=0.05))
    EmParams(mstep=MStepParams(single_site_min_frac=0.04), support_ratio=30.0)
    EmParams(mstep=MStepParams(single_site_min_frac=0.0))


def test_a_run_recorded_before_the_route_replays_without_it():
    from dataclasses import asdict

    from constellation.sequencing.transcriptome.cluster.denovo.em import replay
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )

    old = {
        k: v
        for k, v in asdict(MStepParams()).items()
        if not k.startswith("single_site")
    }
    assert replay._mstep_params(old, MStepParams).single_site_min_frac == 0.0
