// Gate 3 of docs/plans/explore-v2.md §7: grouped display, two levels of
// lists, against a fake source of 100,000 groups. It must scroll and expand
// cleanly: bounded DOM and fetches wherever it is scrolled, open groups kept
// while scrolled away and back, members paged on offsets of their own, and
// each step cheap enough to draw at frame rate.

import { tableFromArrays } from 'apache-arrow';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { DataTable } from './DataTable';
import { FakeSource, Frames } from './__fixtures__/sources';
import type { GroupSource, RowView } from './types';

const N_GROUPS = 100_000;
const ROW = 20;
const VIEW = 400;
const MEMBER_ROWS = 10;

/** A deterministic size per group: mostly small, some very large. */
function sizeOf(g: number): number {
  const x = Math.sin(g * 12.9898) * 43758.5453;
  const u = x - Math.floor(x);
  return 1 + Math.floor(u ** 6 * 5_000);
}

let host: HTMLDivElement;
let frames: Frames;
const memberSources = new Map<number, FakeSource>();

function groupSource(): { groups: FakeSource; spec: GroupSource } {
  const groups = new FakeSource(N_GROUPS, (offset, len) =>
    tableFromArrays({
      key: Int32Array.from({ length: len }, (_, k) => offset + k),
      size: Int32Array.from({ length: len }, (_, k) => sizeOf(offset + k)),
      label: Array.from({ length: len }, (_, k) => `group ${offset + k}`),
    }),
  );
  const spec: GroupSource = {
    groups,
    columns: [
      { id: 'label', label: 'group', width: 140 },
      { id: 'size', label: 'size', width: 70, align: 'right' },
    ],
    keyOf: (r: RowView) => String(r.get('key')),
    sizeOf: (r: RowView) => Number(r.get('size')),
    members: (r: RowView) => {
      const g = Number(r.get('key'));
      const n = Number(r.get('size'));
      const src = new FakeSource(n, (offset, len) =>
        tableFromArrays({
          member: Int32Array.from({ length: len }, (_, k) => offset + k),
          name: Array.from({ length: len }, (_, k) => `g${g} m${offset + k}`),
        }),
      );
      memberSources.set(g, src);
      return { source: src };
    },
  };
  return { groups, spec };
}

function make(spec: GroupSource): DataTable {
  return new DataTable({
    host,
    columns: [
      { id: 'member', label: 'member', width: 80, align: 'right' },
      { id: 'name', label: 'name', width: 140 },
    ],
    groups: spec,
    rowHeight: ROW,
    blockSize: 100,
    memberRows: MEMBER_ROWS,
    viewportHeight: () => VIEW,
    schedule: frames.schedule,
  });
}

const outerRows = (t: DataTable) =>
  Array.from(t.root.querySelectorAll(':scope > .ct-scroller > .ct-spacer > .ct-row')).map((r) =>
    Number((r as HTMLElement).dataset.index),
  );
const groupLabel = (t: DataTable, i: number) =>
  t.root.querySelector(`:scope > .ct-scroller > .ct-spacer > .ct-row[data-index="${i}"]`)?.children[0].textContent;

beforeEach(() => {
  host = document.createElement('div');
  document.body.appendChild(host);
  frames = new Frames();
  memberSources.clear();
});
afterEach(() => host.remove());

describe('gate 3: grouped display over 100,000 groups', () => {
  it('scrolls anywhere with bounded DOM and fetches, drawing the groups there', async () => {
    const { groups, spec } = groupSource();
    const t = make(spec);
    await frames.settle();
    expect(t.totalRows).toBe(N_GROUPS);
    expect(t.contentHeight).toBe(N_GROUPS * ROW);
    const visible = VIEW / ROW;
    const bound = visible + 2 * 6 + 2;
    let worstRows = 0;
    let rng = 7;
    const times: number[] = [];
    for (let k = 0; k < 200; k += 1) {
      rng = (rng * 1103515245 + 12345) % 2 ** 31;
      const target = rng % N_GROUPS;
      t.scrollTop = target * ROW;
      const t0 = performance.now();
      frames.flush();
      times.push(performance.now() - t0);
      await frames.settle(2);
      const rows = outerRows(t);
      worstRows = Math.max(worstRows, rows.length);
      const first = Math.min(target, N_GROUPS - visible);
      expect(rows).toContain(first);
      expect(groupLabel(t, first)).toBe(`▸group ${first}`);
    }
    console.info(`gate 3 · ${groups.calls.length} group fetches over 200 jumps`);
    expect(worstRows).toBeLessThanOrEqual(bound);
    expect(t.stats().blocks).toBeLessThanOrEqual(48);
    // Every fetch was of a block near a place scrolled to: at most four per
    // jump (a view straddling two blocks, and a block of margin each side).
    expect(groups.calls.length).toBeLessThanOrEqual(2 + 200 * 4);
    const mean = times.reduce((a, b) => a + b, 0) / times.length;
    const p95 = [...times].sort((a, b) => a - b)[Math.floor(times.length * 0.95)];
    console.info(`gate 3 · jump: mean ${mean.toFixed(2)} ms, p95 ${p95.toFixed(2)} ms, ≤ ${worstRows} rows in the DOM`);
    // jsdom is several times slower than a browser, and the suite shares the
    // machine: a ceiling, not the measurement (which is printed).
    expect(p95).toBeLessThan(60);
    t.dispose();
  }, 60_000);

  it('expands groups anywhere: members in a list of their own, on their own offsets', async () => {
    const { spec } = groupSource();
    const t = make(spec);
    await frames.settle();
    // Find a large group near the middle and the end.
    const big = [...Array(2_000).keys()].map((k) => 50_000 + k).find((g) => sizeOf(g) > 1_000)!;
    const last = N_GROUPS - 1;
    for (const g of [0, big, last]) {
      t.scrollTop = g * ROW;
      await frames.settle();
      t.toggle(g);
      await frames.settle();
      expect(t.isOpen(g)).toBe(true);
      const members = t.membersOf(g)!;
      expect(members).not.toBeNull();
      expect(members.totalRows).toBe(sizeOf(g));
      // Its first fetch is its own offset 0, whatever the group's position.
      expect(memberSources.get(g)!.calls[0].offset).toBe(0);
      const firstMember = members.root.querySelector('.ct-row[data-index="0"]')!;
      expect(firstMember.children[1].textContent).toBe(`g${g} m0`);
    }
    const panels = (h: number) => ROW * (Math.min(h, MEMBER_ROWS) + 1) + 2;
    expect(t.contentHeight).toBe(N_GROUPS * ROW + panels(sizeOf(0)) + panels(sizeOf(big)) + panels(sizeOf(last)));

    // The large group's members scroll to their own end, fetching near it.
    t.scrollTop = big * ROW;
    await frames.settle();
    const members = t.membersOf(big)!;
    members.scrollTop = sizeOf(big) * ROW;
    await frames.settle();
    const n = sizeOf(big);
    const lastMember = members.root.querySelector(`.ct-row[data-index="${n - 1}"]`);
    expect(lastMember?.children[1].textContent).toBe(`g${big} m${n - 1}`);
    const offsets = memberSources.get(big)!.calls.map((c) => c.offset);
    expect(offsets.every((o) => o <= 100 || o >= n - 300)).toBe(true);
    // The DOM holds the outer view and the open panels in it, each bounded.
    const s = t.stats();
    expect(s.rows).toBeLessThanOrEqual(VIEW / ROW + 14 + 2 * (MEMBER_ROWS + 10));
    t.dispose();
  });

  it('an open group scrolled away and back keeps its members and where they were', async () => {
    const { spec } = groupSource();
    const t = make(spec);
    await frames.settle();
    const g = [...Array(1_000).keys()].map((k) => 30_000 + k).find((x) => sizeOf(x) > 500)!;
    t.scrollTop = g * ROW;
    await frames.settle();
    t.toggle(g);
    await frames.settle();
    const members = t.membersOf(g)!;
    members.scrollTop = 200 * ROW;
    await frames.settle();
    const fetched = memberSources.get(g)!.calls.length;
    t.scrollTop = 90_000 * ROW;
    await frames.settle();
    expect(t.stats().panels).toBe(0);
    expect(members.root.isConnected).toBe(false);
    t.scrollTop = t.contentHeight > 0 ? (g * ROW) : 0;
    await frames.settle();
    expect(t.membersOf(g)).toBe(members);
    expect(members.root.isConnected).toBe(true);
    expect(members.scrollTop).toBe(200 * ROW);
    expect(memberSources.get(g)!.calls.length).toBe(fetched);
    t.dispose();
  });

  it('collapsing a group drops its members and restores the layout; keys open and close groups', async () => {
    const { spec } = groupSource();
    const t = make(spec);
    await frames.settle();
    const scroller = t.root.querySelector(':scope > .ct-scroller') as HTMLElement;
    const key = (k: string) => scroller.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }));
    key('ArrowDown');
    key('ArrowDown');
    expect(t.cursorIndex).toBe(1);
    key('ArrowRight');
    await frames.settle();
    expect(t.isOpen(1)).toBe(true);
    const members = t.membersOf(1)!;
    // Rows below an open group move down by its panel.
    const row2 = t.root.querySelector(':scope > .ct-scroller > .ct-spacer > .ct-row[data-index="2"]') as HTMLElement;
    const panel = ROW * (Math.min(sizeOf(1), MEMBER_ROWS) + 1) + 2;
    expect(parseFloat(row2.style.top)).toBe(2 * ROW + panel);
    key('ArrowLeft');
    await frames.settle();
    expect(t.isOpen(1)).toBe(false);
    expect(members.root.isConnected).toBe(false);
    expect(t.contentHeight).toBe(N_GROUPS * ROW);
    const row2b = t.root.querySelector(':scope > .ct-scroller > .ct-spacer > .ct-row[data-index="2"]') as HTMLElement;
    expect(parseFloat(row2b.style.top)).toBe(2 * ROW);
    // A click on a group row opens it; a click in its members does not close it.
    (t.root.querySelector(':scope > .ct-scroller > .ct-spacer > .ct-row[data-index="3"]') as HTMLElement).click();
    await frames.settle();
    expect(t.isOpen(3)).toBe(true);
    (t.membersOf(3)!.root.querySelector('.ct-row') as HTMLElement).click();
    expect(t.isOpen(3)).toBe(true);
    t.dispose();
  });

  it('many open groups stay cheap to lay out and draw', async () => {
    const { spec } = groupSource();
    const t = make(spec);
    await frames.settle();
    // Open 500 groups spread over the list (each must be loaded to open).
    const open: number[] = [];
    for (let k = 0; k < 500; k += 1) {
      const g = k * 199;
      // Scroll to the group (its position includes the panels above it).
      t.scrollToIndex(g);
      await frames.settle(3);
      t.toggle(g);
      open.push(g);
    }
    await frames.settle();
    expect(open.every((g) => t.isOpen(g))).toBe(true);
    const times: number[] = [];
    let rng = 3;
    for (let k = 0; k < 100; k += 1) {
      rng = (rng * 1103515245 + 12345) % 2 ** 31;
      t.scrollTop = (rng / 2 ** 31) * (t.contentHeight - VIEW);
      const t0 = performance.now();
      frames.flush();
      times.push(performance.now() - t0);
      await frames.settle(2);
    }
    const p95 = [...times].sort((a, b) => a - b)[Math.floor(times.length * 0.95)];
    console.info(`gate 3 · 500 open groups: p95 ${p95.toFixed(2)} ms per jump; DOM rows ${t.stats().rows}`);
    // jsdom is several times slower than a browser, and the suite shares the
    // machine: a ceiling, not the measurement (which is printed).
    expect(p95).toBeLessThan(60);
    expect(t.stats().rows).toBeLessThanOrEqual(VIEW / ROW + 14 + 6 * (MEMBER_ROWS + 10));
    t.dispose();
  }, 60_000);
});
