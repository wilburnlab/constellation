// Constellation pages (docs/plans/explore-v2.md §3.7): the page's tables as
// the Python reader writes them (__fixtures__/page.ts) decoded into an
// engine/matrix, its orders and coverage; the page view over a fake server
// (opening, a page let go and opened again, a selection uploaded again,
// labels and colour from the list, the unaligned listed, close, export);
// and the selections panel's Page button.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { alleleAt, ALLELE_GAP, ALLELE_N, END_CLIP, END_NONE, END_OVERHANG, indexMatrix } from '../../engine/matrix/model';
import { ExploreServer } from './__fixtures__/explore_server';
import { pageMeta, pageTables } from './__fixtures__/page';
import { ExploreClient } from './explore/client';
import { ExploreList } from './explore/ExploreList';
import { ExploreState } from './explore/state';
import { decodePage, describePage, pageCoverage, pageOrder } from './page_data';
import { PageView } from './PageView';

const BASE = '/api/transcriptome/sessions/s/runs/r';

async function settle(rounds = 25): Promise<void> {
  for (let i = 0; i < rounds; i += 1) await new Promise((r) => setTimeout(r, 0));
}

function decoded() {
  const t = pageTables();
  return decodePage(pageMeta(), t.rows, t.departures, t.insertions);
}

const rowOf = (data: ReturnType<typeof decoded>, id: string) => data.rows.findIndex((r) => r.clusterId === id);

describe('the page’s tables', () => {
  it('decode into a matrix over the frame: each member’s span, departures, insertions and ends', () => {
    const data = decoded();
    const meta = pageMeta();
    expect(data.matrix.nCols).toBe(meta.frame_length);
    expect(data.rows[0].clusterId).toBe('0'); // the frame first
    const index = indexMatrix(data.matrix);
    const frame = data.rows[0];
    expect([frame.spanLo, frame.spanHi]).toEqual([0, 240]);
    // the frame departs from itself nowhere
    expect(Array.from({ length: 240 }, (_, c) => alleleAt(index, 0, c)).every((a, c) => a === data.matrix.refAllele![c])).toBe(true);
    // 1: two substitutions
    const one = rowOf(data, '1');
    expect(data.rows[one].nSubstitutions).toBe(2);
    expect(alleleAt(index, one, 60)).not.toBe(data.matrix.refAllele![60]);
    expect(alleleAt(index, one, 150)).not.toBe(data.matrix.refAllele![150]);
    // 2: four columns deleted
    const two = rowOf(data, '2');
    expect(data.rows[two].nDeleted).toBe(4);
    const gaps = Array.from({ length: 240 }, (_, c) => alleleAt(index, two, c)).filter((a) => a === ALLELE_GAP);
    expect(gaps).toHaveLength(4);
    // 3: seven bases inserted, inside the span
    const three = rowOf(data, '3');
    const ins = Array.from(data.matrix.insRow).map((r, k) => [r, data.matrix.insBefore[k], data.matrix.insLength[k]]);
    const its = ins.filter(([r]) => r === three);
    expect(its.reduce((s, [, , n]) => s + n, 0)).toBe(7);
    for (const [, before] of its) expect(before).toBeGreaterThan(0);
    // 4: a 12-nt overhang past the frame's 5' end; 5: a 25-nt clip at 3'
    const four = data.rows[rowOf(data, '4')];
    expect([four.spanLo, four.end5Kind, four.end5Length]).toEqual([0, END_OVERHANG, 12]);
    const five = data.rows[rowOf(data, '5')];
    expect([five.end3Kind, five.end3Length]).toEqual([END_CLIP, 25]);
    expect(five.spanHi).toBeLessThan(240);
    // 6: starts at column 40 with nothing before it
    const six = data.rows[rowOf(data, '6')];
    expect([six.spanLo, six.end5Kind]).toEqual([40, END_NONE]);
    // 8: an N, covered with no evidence
    expect(alleleAt(index, rowOf(data, '8'), 80)).toBe(ALLELE_N);
    // 7: not aligned, its whole sequence kept, not drawn
    const seven = data.rows[rowOf(data, '7')];
    expect(seven.aligned).toBe(false);
    expect(seven.spanLo).toBe(-1);
    expect(seven.sequence).toHaveLength(230);
    expect(seven.reason).toBeTruthy();
  });

  it('orders the aligned rows by identity, start or a value, leaving out the unaligned', () => {
    const data = decoded();
    const ids = (o: Int32Array) => Array.from(o, (i) => data.rows[i].clusterId);
    const sim = ids(pageOrder(data, 'similarity'));
    expect(sim[0]).toBe('0');
    expect(sim).not.toContain('7');
    expect(sim).toHaveLength(8);
    const start = pageOrder(data, 'start');
    const starts = Array.from(start, (i) => data.rows[i].spanLo);
    expect(starts).toEqual([...starts].sort((a, b) => a - b));
    const values = new Map<string, number | null>([['5', 9], ['3', 4], ['1', null]]);
    const byValue = ids(pageOrder(data, 'value', values));
    expect(byValue.slice(0, 2)).toEqual(['5', '3']);
    // the rest (null, or no value) after, in similarity order
    expect(byValue.slice(2)).toEqual(sim.filter((id) => id !== '5' && id !== '3'));
    expect(ids(pageOrder(data, 'value', values, false)).slice(0, 2)).toEqual(['3', '5']);
  });

  it('counts the page’s coverage per frame column, and says what the page is', () => {
    const data = decoded();
    const cov = pageCoverage(data);
    expect(cov[0]).toBe(data.rows.filter((r) => r.aligned && r.spanLo === 0).length);
    expect(cov[239]).toBe(data.rows.filter((r) => r.aligned && r.spanHi === 240).length);
    expect(Math.max(...cov)).toBeLessThanOrEqual(8);
    expect(describePage(pageMeta())).toBe("9 clusters on cluster 0's frame: 8 aligned, 1 not (listed below)");
    expect(describePage({ ...pageMeta(), n_source: 3000, n_members: 1000, left_out: 2000, n_unaligned: 0 })).toBe(
      "1,000 clusters on cluster 0's frame: all aligned · the 1,000 deepest of 3,000 (2,000 left out)",
    );
  });
});

describe('PageView', () => {
  let host: HTMLElement;
  let server: ExploreServer;
  let view: PageView | null = null;

  beforeEach(() => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    host = document.createElement('div');
    document.body.appendChild(host);
    server = new ExploreServer(BASE);
    server.held.set('sel-src', [0, 1, 2]);
  });

  afterEach(() => {
    view?.dispose();
    view = null;
    host.remove();
    vi.restoreAllMocks();
  });

  function make(extra: Partial<ConstructorParameters<typeof PageView>[0]> = {}) {
    view = new PageView({ host, client: new ExploreClient(BASE, server.fetch as typeof fetch), ...extra });
    return view;
  }

  it('opens on a selection, draws the aligned rows and lists the rest', async () => {
    const v = make();
    await v.open({ selection: 'sel-src', label: 'selection s1' });
    expect(server.pagesOpened).toEqual([{ selection: 'sel-src' }]);
    const tables = server.calls.filter((c) => c.path.startsWith('/pages/')).map((c) => c.path.split('/').at(-1));
    expect(tables.sort()).toEqual(['departures', 'insertions', 'rows']);
    expect(v.loaded!.rows).toHaveLength(9);
    expect(v.order).toHaveLength(8);
    expect(host.querySelector('.tx-title')!.textContent).toBe('Page · frame cluster 0 · selection s1');
    const note = host.querySelector('.tx-page-note')!.textContent!;
    expect(note).toContain("9 clusters on cluster 0's frame: 8 aligned, 1 not");
    expect(note).toContain('its own pairwise alignment');
    expect(host.querySelectorAll('.tx-page-unaligned-row')).toHaveLength(1);
    expect(host.querySelector('.tx-page-unaligned-row')!.textContent).toContain('#7');
    // the members' values asked by the page's own selection
    const q = server.queries().at(-1)!;
    expect(q.filter).toBe('in set page');
    expect(q.selections.page.digest).toBe(pageMeta().members.selection);
    expect(q.revision).toBe(pageMeta().revision);
    // labels for the rows in view, the frame marked
    const labels = Array.from(host.querySelectorAll('.tx-page-label text')).map((t) => t.textContent!);
    expect(labels[0]).toContain('#0');
    expect(labels[0]).toContain('frame');
    // tracks: an ORF bar and coverage
    expect(host.querySelector(`.tx-tracks rect[fill="#a277ff"]`)).not.toBeNull();
  });

  it('names a frame when asked', async () => {
    const v = make();
    await v.open({ selection: 'sel-src', frame: 3, revision: 'rev1' });
    expect(server.pagesOpened[0]).toEqual({ selection: 'sel-src', frame: 3, revision: 'rev1' });
  });

  it('opens a page again when the server let it go between', async () => {
    server.pageForgotten = true;
    const v = make();
    await v.open({ selection: 'sel-src' });
    expect(server.pagesOpened).toHaveLength(2);
    expect(v.loaded!.rows).toHaveLength(9);
  });

  it('uploads a selection the server let go, and opens the page on it', async () => {
    server.forget();
    const reupload = vi.fn(async (d: string) => {
      server.held.set(d, [0, 1, 2]);
      return true;
    });
    const v = make({ reupload });
    await v.open({ selection: 'sel-src' });
    expect(reupload).toHaveBeenCalledWith('sel-src');
    expect(v.loaded).not.toBeNull();
  });

  it('says why when a page cannot be opened', async () => {
    server.forget();
    const v = make();
    await v.open({ selection: 'sel-src' });
    expect(v.loaded).toBeNull();
    expect(host.querySelector('.tx-loading')!.textContent).toContain('could not be opened');
  });

  it('closes, opens a cluster from its label, reorders and exports', async () => {
    const onClose = vi.fn();
    const onOpenCluster = vi.fn();
    const v = make({ onClose, onOpenCluster });
    await v.open({ selection: 'sel-src' });
    (host.querySelector('.tx-page-label[data-cluster="0"] text') as SVGElement).dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(onOpenCluster).toHaveBeenCalledWith('0');
    const order = host.querySelector('.tx-page-order') as HTMLSelectElement;
    order.value = 'start';
    order.dispatchEvent(new Event('change'));
    const starts = Array.from(v.order, (i) => v.loaded!.rows[i].spanLo);
    expect(starts).toEqual([...starts].sort((a, b) => a - b));
    const svg = v.exportSvg()!;
    expect(svg).toContain('Page · frame cluster 0');
    expect(svg).toContain('each row its own pairwise alignment');
    (host.querySelector('.tx-page-close') as HTMLButtonElement).click();
    expect(onClose).toHaveBeenCalled();
  });
});

describe('the selections panel opens a page', () => {
  it('offers Page on a selection of this population and hands over its handle', async () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    const host = document.createElement('div');
    document.body.appendChild(host);
    const server = new ExploreServer(BASE);
    const state = new ExploreState();
    const onPage = vi.fn();
    const list = new ExploreList({
      host,
      client: new ExploreClient(BASE, server.fetch as typeof fetch),
      state,
      schedule: (fn) => queueMicrotask(fn),
      viewportHeight: () => 400,
      onPage,
    });
    await list.mount();
    await settle();
    const button = (root: ParentNode, text: string) =>
      Array.from(root.querySelectorAll('button')).find((b) => b.textContent === text) as HTMLButtonElement;
    button(host, 'Selections').click();
    button(host.querySelector('.xp-selections')!, 'Snapshot list').click();
    await settle();
    const s1 = state.get().selections.get('s1')!;
    button(host.querySelector('.xp-sel-row')!, 'Page').click();
    expect(onPage).toHaveBeenCalledWith({ digest: s1.digest, name: 's1', count: s1.count });
    list.dispose();
    state.dispose();
    host.remove();
    vi.restoreAllMocks();
  });
});
