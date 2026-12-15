import { tableFromArrays } from 'apache-arrow';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { DataTable, MAX_SCROLL_PX, plainValue } from './DataTable';
import { FakeSource, Frames, numbered } from './__fixtures__/sources';
import type { ColumnSpec, RowSource, SortKey, TableStatus } from './types';

const COLUMNS: ColumnSpec[] = [
  { id: 'id', label: 'id', width: 60, align: 'right', firstDirection: 'descending' },
  { id: 'name', label: 'name', width: 120 },
];

let host: HTMLDivElement;
let frames: Frames;

beforeEach(() => {
  host = document.createElement('div');
  document.body.appendChild(host);
  frames = new Frames();
});
afterEach(() => {
  host.remove();
});

function make(source: RowSource, extra: Partial<ConstructorParameters<typeof DataTable>[0]> = {}): DataTable {
  return new DataTable({
    host,
    columns: COLUMNS,
    source,
    rowHeight: 20,
    blockSize: 50,
    viewportHeight: () => 200,
    schedule: frames.schedule,
    ...extra,
  });
}

const shown = (t: DataTable) =>
  Array.from(t.root.querySelectorAll('.ct-spacer > .ct-row'))
    .map((r) => Number((r as HTMLElement).dataset.index))
    .sort((a, b) => a - b);

const cellText = (t: DataTable, index: number, col = 1) =>
  (t.root.querySelector(`.ct-spacer > .ct-row[data-index="${index}"]`)?.children[col] as HTMLElement | undefined)
    ?.textContent;

describe('DataTable', () => {
  it('never reads more than a window of rows when its host lets it grow to its content', async () => {
    // A host with no bounded height gives the scroller its content's height
    // (282,535 rows in Explore's first real-browser run), so every block
    // was in view and every one was read in turn.
    const src = numbered(100_000);
    const t = make(src, { viewportHeight: () => 2_000_000 });
    await frames.settle();
    const rows = shown(t);
    expect(rows.length).toBeLessThanOrEqual(Math.ceil(window.innerHeight / 20) + 6 + 2);
    // The window (768 px in jsdom: 39 rows) and one block of margin.
    expect(src.calls.map((c) => c.offset)).toEqual([0, 50]);
    t.dispose();
  });

  it('fetches the first block, then draws only the rows in view and the overscan', async () => {
    const src = numbered(10_000);
    const t = make(src);
    await frames.settle();
    expect(t.totalRows).toBe(10_000);
    const rows = shown(t);
    // 200 px / 20 px = 10 rows in view, 6 below; none above the first.
    expect(rows[0]).toBe(0);
    expect(rows.length).toBeLessThanOrEqual(10 + 6 + 2);
    expect(cellText(t, 3)).toBe('row 3');
    // The view and one block of margin: blocks 0 and 1.
    expect(src.calls.map((c) => c.offset)).toEqual([0, 50]);
    expect(t.contentHeight).toBe(200_000);
    t.dispose();
  });

  it('scrolling draws the rows there and fetches only their blocks', async () => {
    const src = numbered(10_000);
    const t = make(src);
    await frames.settle();
    t.scrollTop = 5_000 * 20;
    await frames.settle();
    const rows = shown(t);
    expect(rows[0]).toBeGreaterThanOrEqual(5_000 - 6);
    expect(rows[rows.length - 1]).toBeLessThanOrEqual(5_000 + 10 + 6);
    expect(cellText(t, 5_001)).toBe('row 5001');
    const offsets = src.calls.map((c) => c.offset);
    expect(offsets).toContain(5_000);
    expect(offsets.every((o) => o <= 100 || Math.abs(o - 5_000) <= 100)).toBe(true);
    t.dispose();
  });

  it('aborts a fetch the view has left, and drops its late answer', async () => {
    const src = numbered(10_000);
    src.hold = true;
    const t = make(src);
    frames.flush();
    src.release();
    await frames.settle();
    t.scrollTop = 3_000 * 20;
    frames.flush();
    const left = src.held.filter((c) => c.offset >= 2_900);
    expect(left.length).toBeGreaterThan(0);
    t.scrollTop = 8_000 * 20;
    frames.flush();
    expect(left.every((c) => c.signal.aborted)).toBe(true);
    src.release();
    await frames.settle();
    expect(cellText(t, 8_002)).toBe('row 8002');
    expect(t.stats().inflight).toBe(0);
    t.dispose();
  });

  it('keeps a bounded number of blocks, never those in view', async () => {
    const src = numbered(100_000);
    const t = make(src, { maxBlocks: 4 });
    await frames.settle();
    for (const r of [10_000, 20_000, 30_000, 40_000, 50_000]) {
      t.scrollTop = r * 20;
      await frames.settle();
    }
    expect(t.stats().blocks).toBeLessThanOrEqual(4);
    expect(cellText(t, 50_003)).toBe('row 50003');
    t.dispose();
  });

  it('a header click asks for a sort, a shift-click adds a key, up to the limit', async () => {
    const asked: SortKey[][] = [];
    const t = make(numbered(10), { onSort: (k) => asked.push(k), maxSortKeys: 2 });
    await frames.settle();
    const header = (id: string) => t.root.querySelector(`.ct-hcell[data-column="${id}"]`) as HTMLElement;
    header('name').click();
    expect(asked.at(-1)).toEqual([{ column: 'name', direction: 'ascending' }]);
    t.setSort(asked.at(-1)!);
    header('name').click();
    expect(asked.at(-1)).toEqual([{ column: 'name', direction: 'descending' }]);
    t.setSort([{ column: 'name', direction: 'ascending' }]);
    header('id').dispatchEvent(new MouseEvent('click', { shiftKey: true, bubbles: true }));
    // id's first direction is its own: descending.
    expect(asked.at(-1)).toEqual([
      { column: 'name', direction: 'ascending' },
      { column: 'id', direction: 'descending' },
    ]);
    t.setSort(asked.at(-1)!);
    expect(header('id').textContent).toContain('▼2');
    expect(header('name').textContent).toContain('▲1');
    // A third key replaces the last at the limit of two; a key clicked twice
    // with shift goes.
    header('id').dispatchEvent(new MouseEvent('click', { shiftKey: true, bubbles: true }));
    expect(asked.at(-1)).toEqual([
      { column: 'name', direction: 'ascending' },
      { column: 'id', direction: 'ascending' },
    ]);
    t.setSort(asked.at(-1)!);
    header('id').dispatchEvent(new MouseEvent('click', { shiftKey: true, bubbles: true }));
    expect(asked.at(-1)).toEqual([{ column: 'name', direction: 'ascending' }]);
    t.dispose();
  });

  it('columns resize from the header edge and reorder by drag, and say so', async () => {
    const said: Array<Array<{ id: string; width: number }>> = [];
    const t = make(numbered(5), { onColumns: (c) => said.push(c) });
    await frames.settle();
    const grip = t.root.querySelector('.ct-hcell[data-column="name"] .ct-resize') as HTMLElement;
    grip.dispatchEvent(new MouseEvent('pointerdown', { clientX: 100, bubbles: true }));
    window.dispatchEvent(new MouseEvent('pointermove', { clientX: 140 }));
    window.dispatchEvent(new MouseEvent('pointerup', { clientX: 140 }));
    expect(said.at(-1)).toEqual([
      { id: 'id', width: 60 },
      { id: 'name', width: 160 },
    ]);
    frames.flush();
    const row = t.root.querySelector('.ct-spacer > .ct-row') as HTMLElement;
    expect((row.children[1] as HTMLElement).style.width).toBe('160px');
    const name = t.root.querySelector('.ct-hcell[data-column="name"]') as HTMLElement;
    const id = t.root.querySelector('.ct-hcell[data-column="id"]') as HTMLElement;
    name.dispatchEvent(new Event('dragstart', { bubbles: true }));
    id.dispatchEvent(new Event('drop', { bubbles: true, cancelable: true }));
    expect(said.at(-1)!.map((c) => c.id)).toEqual(['name', 'id']);
    frames.flush();
    expect(cellText(t, 0, 0)).toBe('row 0');
    t.dispose();
  });

  it('moves a cursor by keyboard and activates its row with Enter', async () => {
    const activated: number[] = [];
    const t = make(numbered(1_000), { onActivate: (r) => activated.push(Number(r.get('id'))) });
    await frames.settle();
    const scroller = t.root.querySelector('.ct-scroller') as HTMLElement;
    const key = (k: string) => scroller.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
    key('ArrowDown');
    key('ArrowDown');
    expect(t.cursorIndex).toBe(1);
    key('PageDown');
    expect(t.cursorIndex).toBe(1 + 9);
    key('End');
    expect(t.cursorIndex).toBe(999);
    await frames.settle();
    expect(shown(t)).toContain(999);
    key('Enter');
    expect(activated).toEqual([999]);
    key('Home');
    expect(t.cursorIndex).toBe(0);
    await frames.settle();
    expect(t.root.querySelector('.ct-row.ct-cursor')?.getAttribute('data-index')).toBe('0');
    t.dispose();
  });

  it('a click activates its row; renderers, row classes and decorations are the consumer\'s', async () => {
    const got: string[] = [];
    const t = make(numbered(20), {
      columns: [
        { id: 'id', label: 'id', render: (v) => `#${v}` },
        {
          id: 'name',
          label: 'chip',
          render: (v) => {
            const s = document.createElement('b');
            s.textContent = String(v).toUpperCase();
            return s;
          },
        },
      ],
      onActivate: (r) => got.push(String(r.get('name'))),
      rowClass: (r) => (Number(r.get('id')) === 2 ? 'mine' : null),
      decorate: (el, r) => el.setAttribute('data-colour', Number(r.get('id')) % 2 ? 'odd' : 'even'),
    });
    await frames.settle();
    const row = t.root.querySelector('.ct-row[data-index="2"]') as HTMLElement;
    expect(row.classList.contains('mine')).toBe(true);
    expect(row.dataset.colour).toBe('even');
    expect(row.children[0].textContent).toBe('#2');
    expect(row.querySelector('b')!.textContent).toBe('ROW 2');
    (row.children[1] as HTMLElement).click();
    expect(got).toEqual(['row 2']);
    t.dispose();
  });

  it('says what it is doing, an empty list, and a failed fetch', async () => {
    const said: TableStatus[] = [];
    const t = make(numbered(0), { onStatus: (s) => said.push(s), empty: 'no clusters match' });
    await frames.settle();
    expect(said.at(-1)).toEqual({ total: 0, loading: false, error: null });
    expect(t.root.querySelector('.ct-empty')!.textContent).toBe('no clusters match');
    const bad = numbered(10);
    bad.fail = 'the server is gone';
    t.setSource(bad);
    await frames.settle();
    expect(said.at(-1)!.error).toBe('the server is gone');
    // A failed block is not asked for again until refreshed.
    const n = bad.calls.length;
    t.scrollTop = 0;
    await frames.settle();
    expect(bad.calls.length).toBe(n);
    bad.fail = null;
    t.refresh();
    await frames.settle();
    expect(said.at(-1)).toEqual({ total: 10, loading: false, error: null });
    t.dispose();
  });

  it('a new source drops what the old one fetched, even its late answers', async () => {
    const a = numbered(100);
    a.hold = true;
    const t = make(a);
    frames.flush();
    const b = new FakeSource(3, (o, n) => tableFromArrays({ id: Int32Array.from({ length: n }, (_, k) => 900 + o + k), name: ['x', 'y', 'z'].slice(o, o + n) }));
    t.setSource(b);
    a.release();
    await frames.settle();
    expect(t.totalRows).toBe(3);
    expect(cellText(t, 0)).toBe('x');
    expect(shown(t)).toEqual([0, 1, 2]);
    t.dispose();
  });

  it('a list taller than a browser scrolls is drawn through a compressed range, to its last row', async () => {
    const n = 2_000_000;
    const t = make(numbered(n));
    await frames.settle();
    expect(t.contentHeight).toBe(n * 20);
    const spacer = t.root.querySelector('.ct-spacer') as HTMLElement;
    expect(spacer.style.height).toBe(`${MAX_SCROLL_PX}px`);
    t.scrollTop = MAX_SCROLL_PX - 200;
    await frames.settle();
    const rows = shown(t);
    expect(rows.at(-1)).toBe(n - 1);
    expect(cellText(t, n - 1)).toBe(`row ${n - 1}`);
    // The last row ends at the bottom of the viewport.
    const last = t.root.querySelector(`.ct-row[data-index="${n - 1}"]`) as HTMLElement;
    expect(parseFloat(last.style.top) + 20).toBeCloseTo(MAX_SCROLL_PX, 0);
    t.scrollTop = (MAX_SCROLL_PX - 200) / 2;
    await frames.settle();
    const mid = shown(t);
    expect(mid.some((i) => Math.abs(i - (n - 10) / 2) < 20)).toBe(true);
    t.dispose();
  });

  it('writes values plainly: 64-bit ints exactly, bytes as hex', () => {
    expect(plainValue(2n ** 60n + 1n)).toBe('1152921504606846977');
    expect(plainValue(1234567)).toBe('1,234,567');
    expect(plainValue(0.123456)).toBe('0.1235');
    expect(plainValue(null)).toBe('');
    expect(plainValue(new Uint8Array([0, 255, 16]))).toBe('00ff10');
    expect(plainValue(true)).toBe('true');
  });

  it('dispose removes the widget and stops every fetch', async () => {
    const src = numbered(1_000);
    src.hold = true;
    const t = make(src);
    frames.flush();
    t.dispose();
    expect(host.children).toHaveLength(0);
    expect(src.held.every((c) => c.signal.aborted)).toBe(true);
  });
});

describe('a second consumer: mass spec identifications', () => {
  // The drawer's identifications are plain rows sorted and filtered on the
  // client; adapted here (not in the drawer) into a RowSource.
  it('lists identifications sorted on the client, with its own renderers', async () => {
    const ids = tableFromArrays({
      modified_sequence: ['PEPTIDEK', 'LVNELTEFAK', 'AC[Carbamidomethyl]DEK'],
      charge: Int8Array.from([2, 2, 3]),
      rt: Float64Array.from([600, 1200, 300]),
      qvalue: Float64Array.from([0.001, 0.0001, 0.009]),
    });
    let sort: SortKey[] = [{ column: 'qvalue', direction: 'ascending' }];
    const source = (): RowSource => {
      const order = Array.from({ length: ids.numRows }, (_, i) => i);
      const k = sort[0];
      const col = ids.getChild(k.column as 'rt')!;
      order.sort((a, b) => {
        const x = col.get(a) as number | string;
        const y = col.get(b) as number | string;
        return (x < y ? -1 : x > y ? 1 : 0) * (k.direction === 'ascending' ? 1 : -1);
      });
      return {
        total: () => ids.numRows,
        fetch: async (offset, limit) => {
          const rows = order.slice(offset, offset + limit);
          return tableFromArrays({
            modified_sequence: rows.map((i) => ids.getChild('modified_sequence')!.get(i) as string),
            rt: Float64Array.from(rows.map((i) => ids.getChild('rt')!.get(i) as number)),
            qvalue: Float64Array.from(rows.map((i) => ids.getChild('qvalue')!.get(i) as number)),
          });
        },
      };
    };
    const t = new DataTable({
      host,
      columns: [
        { id: 'modified_sequence', label: 'Peptide', width: 160 },
        { id: 'rt', label: 'RT', align: 'right', render: (v) => ((v as number) / 60).toFixed(2) },
        { id: 'qvalue', label: 'q', align: 'right', render: (v) => (v as number).toExponential(1) },
      ],
      source: source(),
      sort,
      viewportHeight: () => 200,
      schedule: frames.schedule,
      onSort: (keys) => {
        sort = keys;
        t.setSource(source(), keys);
      },
    });
    await frames.settle();
    const peptides = () =>
      Array.from(t.root.querySelectorAll('.ct-spacer > .ct-row'))
        .sort((a, b) => Number((a as HTMLElement).dataset.index) - Number((b as HTMLElement).dataset.index))
        .map((r) => r.children[0].textContent);
    expect(peptides()).toEqual(['LVNELTEFAK', 'PEPTIDEK', 'AC[Carbamidomethyl]DEK']);
    expect(t.root.querySelector('.ct-row[data-index="0"]')!.children[1].textContent).toBe('20.00');
    (t.root.querySelector('.ct-hcell[data-column="rt"]') as HTMLElement).click();
    await frames.settle();
    expect(peptides()).toEqual(['AC[Carbamidomethyl]DEK', 'PEPTIDEK', 'LVNELTEFAK']);
    t.dispose();
  });
});
