import { Binary, Int32, Int8, Table, Uint8, vectorFromArray } from 'apache-arrow';
import { describe, expect, it } from 'vitest';
import { ALLELE_N, alleleAt, indexMatrix } from '../../engine/matrix/model';
import { storeMeta, storeTables } from './__fixtures__/store';
import { supportMeta, supportTables } from './__fixtures__/support';
import { arcEffect, arcGeometry, arcOpacity, arcPath, arcWidth, ARC_NEGATIVE, ARC_POSITIVE, MIN_ARC_HEIGHT } from './arcs';
import {
  ALLELE_OTHER,
  BELOW_FLOOR,
  EXTENT_REFUSED,
  EXTENT_UNJUDGED,
  PLACED,
  ROLE_ABSORBED,
  ROLE_FOLDED,
  UNDER_PLACED,
  apart,
  countFlags,
  defaultOrder,
  extentUnjudged,
  flagNote,
  identityNote,
  isFlagged,
  provenanceLabel,
  departureExcess,
  joinedFrom,
  notPlacedNote,
  otherByte,
  differingColumns,
  orderByPair,
  patternColumns,
  restrictColumns,
  supportFromTables,
} from './support_data';

const data = () => supportFromTables(supportMeta(), supportTables());

describe('decoding the support tables', () => {
  it('builds the matrix: spans, departures, insertions and the reference', () => {
    const d = data();
    expect(d.reads.n).toBe(6);
    expect(Array.from(d.matrix.spanLo)).toEqual([0, 0, 2, 0, 1, -1]);
    expect(Array.from(d.matrix.refAllele!)).toEqual([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]);
    expect(alleleAt(d.index, 3, 3)).toBe(2); // node 1's G
    expect(alleleAt(d.index, 0, 3)).toBe(3); // the reference's T
    expect(alleleAt(d.index, 5, 3)).toBe(-1); // unsampled: no span
    expect(d.reads.sampleId).toEqual([0, 1, 0, 1, 2, null]);
    expect(d.reads.runnerUp[2]).toBe('9');
    expect(Number.isNaN(d.reads.mstepMargin[5])).toBe(true);
    expect(Array.from(d.columnRow)).toEqual(Array.from({ length: 12 }, (_, i) => i));
  });

  it('reads wire v2: placement, role, both identities, the window', () => {
    const d = data();
    expect(Array.from(d.reads.placement).map((p) => p & PLACED)).toEqual([1, 1, 1, 1, 1, 0]);
    expect(d.reads.mstepSampled).toEqual([true, true, true, true, true, false]);
    expect(d.reads.alnIdentity[0]).toBe(1);
    expect(d.reads.estepIdentity[1]).toBeCloseTo(0.995, 6);
    expect(d.reads.windowStart).toEqual([10, 10, 10, 10, 10, 10]);
    expect(joinedFrom(d.reads, 0)).toBeNull();
    // Beyond the cap under replay: not in the PWM sample.
    expect(notPlacedNote(d.reads, 5, 'replay')).toContain('beyond the member cap');
  });

  it('names how a read joined, and keeps a byte drawn as N', () => {
    const t = supportTables();
    const roles = [0, 0, 0, 0, ROLE_ABSORBED, ROLE_FOLDED];
    const reads = t.reads.assign(
      new Table({
        role: vectorFromArray(roles, new Int8()),
        source_node: vectorFromArray([null, null, null, null, 77n, 88n]),
      }),
    );
    // Read 1 has an R at column 10: allele 6, drawn as N, its byte kept.
    const departures = new Table({
      read_idx: vectorFromArray([2, 3, 3, 4, 4, 1], new Int32()),
      col: vectorFromArray([5, 3, 8, 3, 8, 10], new Int32()),
      allele: vectorFromArray([3, 2, 1, 2, 1, ALLELE_OTHER], new Int8()),
      base: vectorFromArray([84, 71, 67, 71, 67, 82], new Uint8()),
    });
    // A 5' clip is the read's, not an insertion into the consensus.
    const insertions = new Table({
      read_idx: vectorFromArray([1, 0], new Int32()),
      before_col: vectorFromArray([6, 0], new Int32()),
      length: vectorFromArray([2, 4], new Int32()),
      placed: vectorFromArray([true, false]),
      kind: vectorFromArray([0, 1], new Int8()),
      bases: vectorFromArray([null, new Uint8Array([65, 67, 71, 84])], new Binary()),
    });
    const d = supportFromTables(supportMeta(), { ...t, reads, departures, insertions });
    expect(joinedFrom(d.reads, 4)).toBe('77');
    expect(joinedFrom(d.reads, 5)).toBe('88');
    expect(notPlacedNote(d.reads, 4, 'replay')).toContain('merged in');
    expect(notPlacedNote(d.reads, 5, 'replay')).toContain('folded in');
    expect(alleleAt(d.index, 1, 10)).toBe(ALLELE_N);
    expect(otherByte(d, 1, 10)).toBe('R');
    expect(otherByte(d, 2, 5)).toBeNull();
    expect(Array.from(d.matrix.insRow)).toEqual([1]);
  });
});

describe('row order', () => {
  it('groups by node, then pattern at the signature columns, then start; unsampled last', () => {
    const d = data();
    expect(patternColumns(d)).toEqual([3, 8]);
    // Reads 0 and 1 tie on pattern and start; the better identity to the
    // consensus shown (read 0, 1.0; read 1 carries a 2-base insertion) goes
    // first.
    expect(Array.from(defaultOrder(d))).toEqual([0, 1, 2, 5, 3, 4]);
  });

  it('an arc sorts the reads by their joint state at its two columns', () => {
    // Ties within a joint state break as the default order does (identity
    // to the consensus shown: read 0 before read 1).
    expect(Array.from(orderByPair(data(), 3, 8))).toEqual([3, 4, 0, 1, 2, 5]);
  });
});

describe('comparison', () => {
  it('restricts to the columns where the nodes differ', () => {
    const d = data();
    const cols = differingColumns(d);
    expect(Array.from(cols)).toEqual([3, 8]);
    const m = restrictColumns(d.matrix, cols);
    expect(m.nCols).toBe(2);
    expect(Array.from(m.spanLo)).toEqual([0, 0, 0, 0, 0, -1]);
    expect(Array.from(m.spanHi)).toEqual([2, 2, 2, 2, 2, -1]);
    // Read 2's error at column 5 is not a shown column.
    expect(Array.from(m.depRow)).toEqual([3, 3, 4, 4]);
    expect(Array.from(m.depCol)).toEqual([0, 1, 0, 1]);
    expect(Array.from(m.refAllele!)).toEqual([3, 0]);
    expect(m.insRow.length).toBe(0);
  });

  it('a read hotter than its expected error says so', () => {
    const x = departureExcess(data(), 0.012);
    expect(x[0]).toBe(0);
    expect(x[3]).toBeCloseTo(2 / (12 * 0.012));
    expect(Number.isNaN(x[5])).toBe(true);
  });

  it('an ambiguous base is no evidence: not a departure, and off the span it is judged over', () => {
    const d = data();
    // Read 3 (span 12) departs at two columns; make one of them an N.
    const i = Array.from(d.matrix.depRow).findIndex((r) => r === 3);
    d.matrix.depAllele[i] = ALLELE_N;
    d.index = indexMatrix(d.matrix);
    let x = departureExcess(d, 0.012);
    expect(x[3]).toBeCloseTo(1 / (11 * 0.012));
    // Only Ns: no excess at all (it was 2 / 0.144 = 13.9x before).
    d.matrix.depAllele.fill(ALLELE_N);
    d.index = indexMatrix(d.matrix);
    x = departureExcess(d, 0.012);
    expect(x[3]).toBe(0);
    expect(x[4]).toBe(0);
  });

  it('a read with no comparable column gets no indicator', () => {
    const d = data();
    // Read 3 covers 12 columns; make every one an N.
    const n = d.matrix.spanHi[3] - d.matrix.spanLo[3];
    d.matrix.depRow = Int32Array.from({ length: n }, () => 3);
    d.matrix.depCol = Int32Array.from({ length: n }, (_, c) => d.matrix.spanLo[3] + c);
    d.matrix.depAllele = new Int8Array(n).fill(ALLELE_N);
    d.index = indexMatrix(d.matrix);
    expect(Number.isNaN(departureExcess(d)[3])).toBe(true);
  });
});

describe('long alignments', () => {
  it('decodes 150,000 columns (no argument spread over the columns)', () => {
    const n = 150_000;
    const tables = supportTables();
    tables.columns = new Table({
      col: vectorFromArray(Array.from({ length: n }, (_, i) => i), new Int32()),
      frame_col: vectorFromArray(Array.from({ length: n }, (_, i) => i), new Int32()),
    });
    const d = supportFromTables(supportMeta({ n_columns: n, consensus: 'A'.repeat(n) }), tables);
    expect(d.colOfFrame.length).toBe(n);
    expect(d.colOfFrame[n - 1]).toBe(n - 1);
  });
});

describe('arcs', () => {
  it('colour by effect, opacity by significance, width by reads', () => {
    const d = data();
    expect(arcEffect(d.arcs, 0)).toBeCloseTo(0.9);
    expect(arcOpacity(1e-10)).toBe(1);
    expect(arcOpacity(0.5)).toBe(0.2);
    expect(arcWidth(1)).toBe(0.75);
    expect(arcWidth(1000)).toBe(3.75);
    const geoms = arcGeometry(d.arcs, (c) => c * 10 + 5, 120, 80, 12);
    expect(geoms).toHaveLength(1);
    expect(geoms[0]).toMatchObject({ x1: 35, x2: 85, colour: ARC_POSITIVE });
    // Half the distance on screen, at least MIN_ARC_HEIGHT, at most the cap.
    expect(geoms[0].height).toBe(25);
    expect(arcGeometry(d.arcs, (c) => c * 1, 120, 80, 12)[0].height).toBe(MIN_ARC_HEIGHT);
    expect(arcGeometry(d.arcs, (c) => c * 100, 2000, 80, 12)[0].height).toBe(80);
    expect(arcPath(geoms[0], 100)).toBe(`M 35 100 Q 60 ${100 - 2 * geoms[0].height} 85 100`);
  });

  it('drops arcs out of view, and draws the tallest first', () => {
    const d = data();
    const two = {
      ...d.arcs,
      n: 2,
      u: Int32Array.from([3, 0]),
      v: Int32Array.from([8, 11]),
      phi: Float64Array.from([0.9, -0.5]),
      pValue: Float64Array.from([1e-6, 1e-3]),
      total: Float64Array.from([5, 5]),
      logOdds: Float64Array.from([4, -2]),
      n11: Float64Array.from([2, 0]),
      selfEdge: Uint8Array.from([0, 0]),
    };
    const g = arcGeometry(two, (c) => c * 10, 200, 80, 12);
    expect(g.map((a) => a.index)).toEqual([1, 0]);
    expect(g[0].colour).toBe(ARC_NEGATIVE);
    expect(arcGeometry(two, (c) => c * 10 - 500, 200, 80, 12)).toEqual([]);
  });
});

describe('placement under the store (wire v2)', () => {
  it('names the rules a read failed, and what is flagged', async () => {
    const { BELOW_FLOOR, EXTENT_REFUSED, PLACED, UNDER_PLACED, flagNote, isFlagged, notPlacedNote } = await import('./support_data');
    const reads = {
      placement: Uint8Array.from([PLACED, PLACED | BELOW_FLOOR, PLACED | UNDER_PLACED | EXTENT_REFUSED, 0]),
      floor: Float64Array.from([0.97, 0.97, 0.97, NaN]),
      alnIdentity: Float64Array.from([0.99, 0.93, 0.98, NaN]),
      role: Int8Array.from([0, 0, 1, 1]),
      mstepSampled: [true, true, true, null],
    } as unknown as import('./support_data').ReadInfo;
    expect(flagNote(reads, 0)).toBeNull();
    expect(flagNote(reads, 1)).toBe('refused by the final stage: below its identity floor (0.9300 < 0.9700)');
    expect(flagNote(reads, 2)).toContain('less than half');
    expect(flagNote(reads, 2)).toContain('end tolerance');
    expect([0, 1, 2, 3].map((r) => isFlagged(reads, r))).toEqual([false, true, true, true]);
    // The store aligns joined reads too: only the aligner can leave one out.
    expect(notPlacedNote(reads, 3, 'store')).toContain('no alignment to this consensus');
    expect(notPlacedNote(reads, 3, 'replay')).toContain('merged in by the final merge');
  });

  it('says what the arcs are, and how they were mapped', async () => {
    const { evidenceLabel } = await import('./support_data');
    const meta = supportMeta({
      kind: 'store',
      evidence: {
        source_round: 12,
        source_template_id: 12 * 2 ** 40 + 1234,
        haplotype_id: 1,
        n_assigned: 30000,
        n_members_used: 20000,
        subsample_fraction: 2 / 3,
        replay_verified: false,
        mapping: 'aligned',
        detail: 'columns: p_value differs',
      },
    });
    const label = evidenceLabel(meta)!;
    expect(label).toContain('round 12 · template #1234');
    expect(label.match(/round 12/g)).toHaveLength(1);
    expect(label).toContain('20,000 of its 30,000 reads');
    expect(label).toContain('did not verify');
    expect(evidenceLabel(supportMeta())).toBeNull();
  });
});

describe('the store-shaped wire (atlas_support_tables, as the server sends it)', () => {
  const store = () => supportFromTables(storeMeta(), storeTables());

  it('decodes every placement bit, role, clip and large_binary insertion', () => {
    const d = store();
    const reads = d.reads;
    expect(d.meta.kind).toBe('store');
    expect(reads.n).toBe(9);
    expect(Array.from(reads.placement)).toEqual([
      PLACED,
      PLACED | EXTENT_UNJUDGED,
      PLACED | UNDER_PLACED,
      PLACED | EXTENT_REFUSED,
      PLACED | EXTENT_UNJUDGED,
      PLACED | BELOW_FLOOR,
      PLACED | EXTENT_UNJUDGED,
      PLACED,
      0,
    ]);
    expect(Array.from(reads.role)).toEqual([0, 0, ROLE_ABSORBED, 0, ROLE_FOLDED, 0, 0, 0, ROLE_ABSORBED]);
    // An int64 node id survives as a string; a joined read names it.
    expect(joinedFrom(reads, 2)).toBe(String(2 ** 40 + 22));
    expect(joinedFrom(reads, 4)).toBe(String(2 ** 40 + 24));
    expect(joinedFrom(reads, 0)).toBeNull();
    expect(reads.windowStart[6]).toBeNull();
    expect(reads.windowStart[0]).toBe(100);
    // Clips are the read's: counted on the read, never drawn as insertions.
    const ins = storeTables().insertions;
    const kinds = Array.from({ length: ins.numRows }, (_, i) => Number(ins.getChild('kind')!.get(i)));
    expect(new Set(kinds)).toEqual(new Set([0, 1, 2, 3]));
    expect(ins.getChild('bases')!.get(0)).toBeInstanceOf(Uint8Array);
    expect(d.matrix.insRow.length).toBe(kinds.filter((k) => k === 0).length);
    expect(Array.from(d.matrix.insRow)).not.toContain(8);
    expect(reads.clip5.some((v) => v > 0) && reads.clip3.some((v) => v > 0)).toBe(true);
    // The unplaced read has no span; its whole window is one insertion row.
    expect(d.matrix.spanLo[8]).toBe(-1);
    expect(notPlacedNote(reads, 8, 'store')).toContain('no alignment to this consensus');
  });

  it('keeps an IUPAC or lower-case departure\'s own byte, drawn as an N', () => {
    const d = store();
    const dep = storeTables().departures;
    let seen = 0;
    for (let i = 0; i < dep.numRows; i += 1) {
      if (Number(dep.getChild('allele')!.get(i)) !== ALLELE_OTHER) continue;
      const row = Number(dep.getChild('read_idx')!.get(i));
      const col = Number(dep.getChild('col')!.get(i));
      expect(otherByte(d, row, col)).toBe(String.fromCharCode(Number(dep.getChild('base')!.get(i))));
      expect(alleleAt(d.index, row, col)).toBe(ALLELE_N);
      seen += 1;
    }
    expect(seen).toBeGreaterThan(0);
  });

  it('flags, counts and explains each read (V4)', () => {
    const reads = store().reads;
    expect(countFlags(reads)).toEqual({ refused: 3, unplaced: 1, unjudged: 3, placed: 8 });
    expect([0, 1, 2, 3, 4, 5, 6, 7, 8].map((r) => extentUnjudged(reads, r))).toEqual([
      false, true, false, false, true, false, true, false, false,
    ]);
    // Refused at 0.96996 against a float32 0.97: told apart, not "0.970 < 0.970".
    expect(flagNote(reads, 5)).toBe('refused by the final stage: below its identity floor (0.96996 < 0.97000)');
    expect(flagNote(reads, 1)).toBeNull();
    expect(isFlagged(reads, 1)).toBe(false);
    expect([2, 3, 5, 8].every((r) => isFlagged(reads, r))).toBe(true);
  });

  it('names what made the tables and what the identity is of (C6)', () => {
    const meta = storeMeta();
    expect(provenanceLabel(meta)).toBe(
      'Explore: the atlas (revision 20261207T000000Z-fixture), every member aligned afresh',
    );
    expect(identityNote(meta)).toContain("the cluster's consensus");
    expect(provenanceLabel(supportMeta())).toBe('Inspect: the M-step replayed');
    expect(provenanceLabel(supportMeta({ verified: false }))).toContain('not verified');
    expect(identityNote(supportMeta())).toContain('the consensus shown');
  });

  it('prints two numbers at the fewest places that tell them apart', () => {
    expect(apart(0.93, 0.97)).toEqual(['0.9300', '0.9700']);
    expect(apart(0.96996, Math.fround(0.97))).toEqual(['0.96996', '0.97000']);
    expect(apart(0.5, 0.5)).toEqual(['0.5000000', '0.5000000']);
  });
});
