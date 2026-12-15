import { describe, expect, it } from 'vitest';
import { binMatrix } from './bin';
import {
  DEFAULT_MATRIX_STYLE,
  END_STUB_MAX_PX,
  MatrixSink,
  MatrixViewport,
  binColour,
  drawMatrix,
  matrixGlyphCost,
  matrixLod,
} from './draw';
import { chooseLod, isCellwise } from './lod';
import { ALLELE_N, END_CLIP, END_NONE, END_OVERHANG, MatrixData, alleleAt, indexMatrix } from './model';
import { svgSink } from './sinks';

/** Four rows over ten columns:
 *  row 0  [0,10)  departs at 2 (T) and 7 (gap)
 *  row 1  [2, 8)  departs at 2 (T), an N at 5
 *  row 2  no span (unsampled)
 *  row 3  [5,10)  departs at 9 (A); an insertion before column 6 */
function data(): MatrixData {
  return {
    nRows: 4,
    nCols: 10,
    spanLo: Int32Array.from([0, 2, -1, 5]),
    spanHi: Int32Array.from([10, 8, -1, 10]),
    // Deliberately out of (row, column) order.
    depRow: Int32Array.from([0, 3, 1, 0, 1]),
    depCol: Int32Array.from([7, 9, 5, 2, 2]),
    depAllele: Int8Array.from([4, 0, ALLELE_N, 3, 3]),
    insRow: Int32Array.from([3]),
    insBefore: Int32Array.from([6]),
    insLength: Int32Array.from([2]),
    refAllele: Int8Array.from([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]),
  };
}

const ORDER = Int32Array.from([0, 1, 2, 3]);

interface Op {
  op: 'rect' | 'text' | 'image';
  args: unknown[];
}

function recorder(): MatrixSink & { ops: Op[] } {
  const ops: Op[] = [];
  return {
    ops,
    rect: (...args) => ops.push({ op: 'rect', args }),
    text: (...args) => ops.push({ op: 'text', args }),
    image: (...args) => ops.push({ op: 'image', args }),
  };
}

function vp(widthPx: number, heightPx: number, cols: [number, number] = [0, 10], rows: [number, number] = [0, 4]): MatrixViewport {
  return { cols, rows, widthPx, heightPx };
}

describe('the model', () => {
  it('rebuilds every row from its span, departures and the reference', () => {
    const index = indexMatrix(data());
    const ref = data().refAllele!;
    const want: number[][] = [
      [0, 1, 3, 3, 0, 1, 2, 4, 0, 1],
      [-1, -1, 3, 3, 0, ALLELE_N, 2, 3, -1, -1],
      Array(10).fill(-1),
      [-1, -1, -1, -1, -1, 1, 2, 3, 0, 0],
    ];
    for (let r = 0; r < 4; r += 1) {
      const got = Array.from({ length: 10 }, (_, c) => alleleAt(index, r, c));
      expect(got, `row ${r}`).toEqual(want[r]);
    }
    expect(ref.length).toBe(10);
  });
});

describe('level of detail', () => {
  it('follows the 3 x 3 table on each axis independently', () => {
    expect(chooseLod(8, 10)).toEqual({ x: 'letters', y: 'legible' });
    expect(chooseLod(7.9, 9.9)).toEqual({ x: 'ticks', y: 'thin' });
    expect(chooseLod(1, 1)).toEqual({ x: 'ticks', y: 'thin' });
    expect(chooseLod(0.99, 0.99)).toEqual({ x: 'density', y: 'aggregated' });
    expect(chooseLod(20, 0.5)).toEqual({ x: 'letters', y: 'aggregated' });
    expect(chooseLod(0.5, 20)).toEqual({ x: 'density', y: 'legible' });
    expect(isCellwise(chooseLod(2, 2))).toBe(true);
    expect(isCellwise(chooseLod(20, 0.5))).toBe(false);
    expect(isCellwise(chooseLod(0.5, 20))).toBe(false);
  });
});

describe('binning', () => {
  it('one bin per column and row is the matrix itself', () => {
    const b = binMatrix(indexMatrix(data()), ORDER, { cols: [0, 10], rows: [0, 4] }, 10, 4);
    const covered = Array.from(b.covered);
    expect(covered.slice(0, 10)).toEqual(Array(10).fill(1));
    expect(covered.slice(10, 20)).toEqual([0, 0, 1, 1, 1, 1, 1, 1, 0, 0]);
    expect(covered.slice(20, 30)).toEqual(Array(10).fill(0));
    expect(covered.slice(30, 40)).toEqual([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);
    // Departures that are evidence: the N at (1, 5) is covered, not departed.
    expect(b.departed[0 * 10 + 2]).toBe(1);
    expect(b.departed[1 * 10 + 5]).toBe(0);
    expect(b.alleles[(1 * 10 + 5) * 6 + ALLELE_N]).toBe(1);
    expect(b.departed[3 * 10 + 9]).toBe(1);
  });

  it('coarser bins add their cells up', () => {
    // Two column bins of five, one row bin of all four rows.
    const b = binMatrix(indexMatrix(data()), ORDER, { cols: [0, 10], rows: [0, 4] }, 2, 1);
    expect(Array.from(b.cells)).toEqual([20, 20]);
    expect(Array.from(b.covered)).toEqual([5 + 3 + 0 + 0, 5 + 3 + 5]);
    expect(Array.from(b.departed)).toEqual([2, 2]); // (0,2),(1,2) | (0,7),(3,9)
  });

  it('a bin colour is grey where nothing departs and its allele where much does', () => {
    const index = indexMatrix(data());
    const b = binMatrix(index, ORDER, { cols: [0, 10], rows: [0, 4] }, 10, 4);
    const grey = binColour(b, 0, DEFAULT_MATRIX_STYLE);
    expect(grey.slice(0, 3)).toEqual([0x3b, 0x3a, 0x46]);
    const t = binColour(b, 2, DEFAULT_MATRIX_STYLE); // row 0, column 2: a T
    expect(t.slice(0, 3)).toEqual([0xff, 0x4f, 0x5f]);
    expect(binColour(b, 20, DEFAULT_MATRIX_STYLE)[3]).toBe(0); // uncovered
  });
});

describe('drawing', () => {
  it('letters, with the reference faint at matches, when columns and rows are legible', () => {
    const sink = recorder();
    const res = drawMatrix(sink, indexMatrix(data()), ORDER, vp(100, 40));
    expect(res.lod).toEqual({ x: 'letters', y: 'legible' });
    expect(res.mode).toBe('cells');
    const texts = sink.ops.filter((o) => o.op === 'text');
    // 10 + 6 + 0 + 5 covered cells and the insertion's length; its mark
    // is a rect.
    expect(texts).toHaveLength(22);
    expect(sink.ops.filter((o) => o.op === 'rect')).toHaveLength(1);
    const strong = texts.filter((o) => o.args[4] === 1).map((o) => o.args[2]);
    expect(strong.sort()).toEqual(['-', '2', 'A', 'N', 'T', 'T']);
    expect(res.glyphs).toBe(matrixGlyphCost(indexMatrix(data()), ORDER, vp(100, 40)));
  });

  it('ticks on a grey span when columns are narrower than a letter', () => {
    const sink = recorder();
    const res = drawMatrix(sink, indexMatrix(data()), ORDER, vp(40, 20));
    expect(res.lod).toEqual({ x: 'ticks', y: 'thin' });
    const rects = sink.ops.filter((o) => o.op === 'rect');
    // 3 spans, 5 departures, 1 insertion mark.
    expect(rects).toHaveLength(9);
    expect(sink.ops.some((o) => o.op === 'text')).toBe(false);
    expect(res.glyphs).toBe(9);
    expect(matrixGlyphCost(indexMatrix(data()), ORDER, vp(40, 20))).toBe(9);
  });

  it('one image when rows aggregate, bins of whole columns', () => {
    const sink = recorder();
    // 10 columns over 100 px (10 px each), 4 rows over 2 px.
    const res = drawMatrix(sink, indexMatrix(data()), ORDER, vp(100, 2));
    expect(res.lod).toEqual({ x: 'letters', y: 'aggregated' });
    expect(res.mode).toBe('image');
    const img = sink.ops.filter((o) => o.op === 'image');
    expect(img).toHaveLength(1);
    const [rgba, w, h, x, y, dw, dh] = img[0].args as [Uint8ClampedArray, number, number, number, number, number, number];
    expect([w, h, x, y, dw, dh]).toEqual([10, 2, 0, 0, 100, 2]);
    expect(rgba.length).toBe(10 * 2 * 4);
  });

  it('one image of pixels when columns are under a pixel', () => {
    const sink = recorder();
    const res = drawMatrix(sink, indexMatrix(data()), ORDER, vp(5, 40));
    expect(res.lod).toEqual({ x: 'density', y: 'legible' });
    const [, w, h] = sink.ops[0].args as [Uint8ClampedArray, number, number];
    expect([w, h]).toEqual([5, 4]);
    expect(matrixLod(vp(5, 40))).toEqual(res.lod);
  });

  it('draws only what is in view', () => {
    const sink = recorder();
    // Columns [5, 7) of rows [3, 4), at 5 px a column (ticks): row 3's span
    // from 5 and the insertion before 6; its departure at 9 is out of view.
    drawMatrix(sink, indexMatrix(data()), ORDER, vp(10, 10, [5, 7], [3, 4]));
    const rects = sink.ops.filter((o) => o.op === 'rect');
    expect(rects).toHaveLength(2);
    expect(rects[0].args.slice(0, 4)).toEqual([0, 0, 10, 9]);
  });

  it('writes the same cells into SVG for a vector export', () => {
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g') as SVGGElement;
    const sink = svgSink(g);
    drawMatrix(sink, indexMatrix(data()), ORDER, vp(40, 20));
    expect(g.querySelectorAll('rect')).toHaveLength(9);
    const texts = svgSink(g);
    drawMatrix(texts, indexMatrix(data()), ORDER, vp(100, 40));
    // five departures and the insertion's length
    expect(Array.from(g.querySelectorAll('text')).filter((t) => !t.hasAttribute('fill-opacity'))).toHaveLength(6);
  });
});

describe('ends and insertion lengths', () => {
  /** Two rows over ten columns: row 0 [0,10) with an overhang of 12 past
   *  the low end and a clip of 3 at the high end... which is the
   *  reference's end, so it is an overhang too; row 1 [3,7) clipped by 4
   *  at its low end, and an insertion of 7 before column 5. */
  function ended(): MatrixData {
    return {
      nRows: 2,
      nCols: 10,
      spanLo: Int32Array.from([0, 3]),
      spanHi: Int32Array.from([10, 7]),
      depRow: new Int32Array(0),
      depCol: new Int32Array(0),
      depAllele: new Int8Array(0),
      insRow: Int32Array.from([1]),
      insBefore: Int32Array.from([5]),
      insLength: Int32Array.from([7]),
      refAllele: Int8Array.from([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]),
      end5Kind: Int8Array.from([END_OVERHANG, END_CLIP]),
      end5Length: Int32Array.from([12, 4]),
      end3Kind: Int8Array.from([END_OVERHANG, END_NONE]),
      end3Length: Int32Array.from([3, 0]),
    };
  }
  const ORDER2 = Int32Array.from([0, 1]);
  const S = DEFAULT_MATRIX_STYLE;

  it('marks each end outside its span, by kind, with its length at the letters level', () => {
    const index = indexMatrix(ended());
    // 10 px a column from column -2 to 12; 2 rows of 20 px: letters
    const rec = recorder();
    drawMatrix(rec, index, ORDER2, vp(140, 40, [-2, 12], [0, 2]));
    const rects = rec.ops.filter((o) => o.op === 'rect');
    const overhang = rects.filter((o) => o.args[4] === S.overhang);
    const clip = rects.filter((o) => o.args[4] === S.clip);
    expect(overhang).toHaveLength(2);
    expect(clip).toHaveLength(1);
    // row 0's low overhang ends at column 0 (x 20), at most END_STUB_MAX_PX wide
    const low = overhang.find((o) => (o.args[0] as number) < 20)!;
    expect((low.args[0] as number) + (low.args[2] as number)).toBeCloseTo(20);
    expect(low.args[2]).toBe(END_STUB_MAX_PX);
    // the high one starts at column 10 (x 120), 3 bases → 10 px, capped
    const high = overhang.find((o) => (o.args[0] as number) >= 120)!;
    expect(high.args[0]).toBeCloseTo(120);
    // row 1's clip ends at its span's low edge (column 3, x 50), half height
    expect((clip[0].args[0] as number) + (clip[0].args[2] as number)).toBeCloseTo(50);
    expect(clip[0].args[3] as number).toBeLessThan(19);
    const labels = rec.ops.filter((o) => o.op === 'text').map((o) => o.args[2]);
    expect(labels).toEqual(expect.arrayContaining(['12', '3', '4', '7']));
    // the insertion's length is in its colour
    const seven = rec.ops.find((o) => o.op === 'text' && o.args[2] === '7')!;
    expect(seven.args[3]).toBe(S.insertion);
    expect(matrixGlyphCost(index, ORDER2, vp(140, 40, [-2, 12], [0, 2]))).toBe(
      rec.ops.length,
    );
  });

  it('draws stubs but no lengths below the letters level, and nothing of them as an image', () => {
    const index = indexMatrix(ended());
    const rec = recorder();
    drawMatrix(rec, index, ORDER2, vp(56, 8, [-2, 12], [0, 2])); // 4 px a column, 4 px a row: ticks
    expect(rec.ops.filter((o) => o.op === 'text')).toHaveLength(0);
    expect(rec.ops.filter((o) => o.op === 'rect' && (o.args[4] === S.overhang || o.args[4] === S.clip))).toHaveLength(3);
    const img = recorder();
    drawMatrix(img, index, ORDER2, vp(5, 1, [0, 10], [0, 2]));
    expect(img.ops.every((o) => o.op === 'image')).toBe(true);
  });

  it('leaves out an end whose edge is out of view, and keeps one at the edge of a span out of view', () => {
    const index = indexMatrix(ended());
    const rec = recorder();
    drawMatrix(rec, index, ORDER2, vp(40, 40, [4, 8], [0, 2]));
    // row 1's clip is at column 3 and row 0's ends at 0 and 10: none shown
    expect(rec.ops.filter((o) => o.op === 'rect' && (o.args[4] === S.overhang || o.args[4] === S.clip))).toHaveLength(0);
    const edge = recorder();
    // columns [7, 10): row 1's span [3,7) is out of view, its high end has no mark
    drawMatrix(edge, index, ORDER2, vp(30, 40, [7, 10], [0, 2]));
    expect(edge.ops.filter((o) => o.op === 'rect' && o.args[4] === S.overhang)).toHaveLength(1);
  });

  it('marks no end when the data does not say', () => {
    const rec = recorder();
    drawMatrix(rec, indexMatrix(data()), ORDER, vp(100, 40));
    expect(rec.ops.some((o) => o.args[4] === S.overhang || o.args[4] === S.clip)).toBe(false);
  });

  it('writes the same marks through the SVG sink', () => {
    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    drawMatrix(svgSink(g), indexMatrix(ended()), ORDER2, vp(140, 40, [-2, 12], [0, 2]));
    expect(g.querySelectorAll(`rect[fill="${S.overhang}"]`)).toHaveLength(2);
    expect(g.querySelectorAll(`rect[fill="${S.clip}"]`)).toHaveLength(1);
    expect([...g.querySelectorAll('text')].map((t) => t.textContent)).toEqual(expect.arrayContaining(['12', '7']));
  });
});
