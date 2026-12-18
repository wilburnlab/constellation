// A constellation page on a de novo frame (docs/plans/explore-v2.md §3.7):
// a group of clusters, each aligned on its own to one of them (the frame),
// drawn as rows of an engine/matrix over the frame's columns.
//
//   ┌────────┬──────────────────────────────────────────────┐
//   │        │ ruler · ORF · coverage of this page          │  tracks (SVG)
//   ├────────┼──────────────────────────────────────────────┤
//   │ labels │ the matrix: one row per aligned member       │  canvas
//   └────────┴──────────────────────────────────────────────┘
//
// The instance (frame, members, revision) is the server's, fixed when it
// opens. Each row is its own pairwise alignment, so insertions at one
// column are not aligned to each other; the page says so. Members that did
// not align are listed below with their reason, never drawn.

import { createCanvasLayer, type CanvasLayer, type CanvasLayerOptions } from '../../engine/canvas_layer';
import { buildGridSvg, downloadSvg, layerSvg, type ExportCell } from '../../engine/export';
import { DEFAULT_MATRIX_STYLE, drawMatrix, matrixGlyphCost } from '../../engine/matrix/draw';
import { indexMatrix, type MatrixIndex } from '../../engine/matrix/model';
import { canvasSink, svgSink } from '../../engine/matrix/sinks';
import { attachPanZoom2D, type View2D } from '../../engine/pan_zoom';
import { clear, svgEl } from '../../engine/svg_layer';
import { encoderFor, type Encoder } from './explore/cells';
import { ExploreError, type ExploreClient } from './explore/client';
import { inSet } from './explore/filter_text';
import type { Catalogue, PageMeta } from './explore/types';
import { decodePage, describePage, pageCoverage, pageOrder, type PageData, type PageOrder } from './page_data';

export interface PageSource {
  /** A held selection's handle. */
  selection: string;
  frame?: number | string | null;
  revision?: string | null;
  /** What the source is, in words (a selection's name, a gene). */
  label?: string;
}

export interface PageViewOptions {
  host: HTMLElement;
  client: ExploreClient;
  /** The list's catalogue and encodings: rows are coloured and labelled
   *  as the list is. */
  catalogue?: Catalogue | null;
  colour?: string | null;
  label?: string | null;
  onClose?(): void;
  /** A row's label clicked: show that cluster. */
  onOpenCluster?(clusterId: string): void;
  /** A selection the server let go: upload it again (true when done). */
  reupload?(digest: string): Promise<boolean>;
  canvas?: CanvasLayerOptions;
}

const LABEL_W = 190;
const TRACKS_H = 64;
const ROW = { ruler: [0, 16], orf: [20, 30], coverage: [34, 62] } as const;
const PAD_COLS = 12;
const FALLBACK = { w: 800, h: 400 };
const ORF_COLOUR = '#a277ff';
const COVERAGE_COLOUR = '#61ffca';

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function niceStep(span: number, px: number, minPx = 70): number {
  const raw = (span * minPx) / Math.max(1, px);
  const pow = 10 ** Math.floor(Math.log10(Math.max(raw, 1e-9)));
  for (const m of [1, 2, 5, 10]) if (m * pow >= raw) return Math.max(1, m * pow);
  return Math.max(1, 10 * pow);
}

function isPageUnknown(err: unknown): boolean {
  return err instanceof ExploreError && err.status === 404 && err.refusal.error === 'page_unknown';
}

function isSelectionUnknown(err: unknown): boolean {
  return err instanceof ExploreError && err.refusal.error === 'selection_unknown';
}

export class PageView {
  readonly root: HTMLDivElement;
  private readonly title: HTMLSpanElement;
  private readonly note: HTMLDivElement;
  private readonly orderSel: HTMLSelectElement;
  private readonly body: HTMLDivElement;
  private readonly tracks: SVGSVGElement;
  private readonly labels: SVGSVGElement;
  private readonly matrixHost: HTMLDivElement;
  private readonly loading: HTMLDivElement;
  private readonly unaligned: HTMLDivElement;
  private readonly layer: CanvasLayer;
  private readonly detach: () => void;
  private gen = 0;
  private source: PageSource | null = null;
  private data: PageData | null = null;
  private index: MatrixIndex | null = null;
  private orderRows: Int32Array = new Int32Array(0);
  private coverage: Int32Array = new Int32Array(0);
  private values = new Map<string, Record<string, unknown>>();
  private encoder: Encoder | null = null;
  private view: View2D = { x: [0, 1], y: [0, 1] };
  private size = { ...FALLBACK };

  constructor(private readonly opts: PageViewOptions) {
    this.root = el('div', 'tx-page');
    const bar = el('div', 'tx-toolbar');
    this.title = el('span', 'tx-title', 'Page');
    this.orderSel = el('select', 'tx-select tx-page-order');
    this.orderSel.title = 'order the rows';
    const save = el('button', 'tx-btn', 'Save SVG');
    const close = el('button', 'tx-btn tx-page-close', 'Close page');
    close.title = 'back to the cluster';
    bar.append(this.title, this.orderSel, save, close);
    this.note = el('div', 'tx-page-note');
    this.body = el('div', 'tx-body tx-page-body');
    this.body.style.gridTemplateColumns = `${LABEL_W}px 1fr`;
    this.body.style.gridTemplateRows = `${TRACKS_H}px 1fr`;
    const corner = svgEl('svg', { width: LABEL_W, height: TRACKS_H }) as SVGSVGElement;
    this.tracks = svgEl('svg', { class: 'tx-tracks', height: TRACKS_H }) as SVGSVGElement;
    this.labels = svgEl('svg', { class: 'tx-side tx-page-labels', width: LABEL_W }) as SVGSVGElement;
    this.matrixHost = el('div', 'tx-matrix');
    this.loading = el('div', 'tx-loading', 'opening the page…');
    this.body.append(corner, this.tracks, this.labels, this.matrixHost, this.loading);
    for (const [text, y] of [['ORF', ROW.orf[1]], ['coverage (this page)', ROW.coverage[1] - 6]] as const) {
      const t = svgEl('text', { x: LABEL_W - 6, y, fill: '#adacae', 'font-size': 10, 'text-anchor': 'end' });
      t.textContent = text;
      corner.appendChild(t);
    }
    this.unaligned = el('div', 'tx-page-unaligned');
    this.root.append(bar, this.note, this.body, this.legend(), this.unaligned);
    opts.host.appendChild(this.root);

    this.layer = createCanvasLayer(this.matrixHost, (ctx, s) => this.paint(ctx, s.widthPx, s.heightPx), opts.canvas);
    close.addEventListener('click', () => opts.onClose?.());
    save.addEventListener('click', () => {
      const svg = this.exportSvg();
      if (svg && this.data) downloadSvg(`page-${this.data.meta.frame}.svg`, svg);
    });
    this.orderSel.addEventListener('change', () => this.reorder());
    this.labels.addEventListener('click', (e) => {
      const t = (e.target as Element | null)?.closest('[data-cluster]');
      const id = t?.getAttribute('data-cluster');
      if (id) opts.onOpenCluster?.(id);
    });
    this.detach = attachPanZoom2D({
      surface: this.matrixHost,
      plotRect: () => {
        const r = this.matrixHost.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width || this.size.w, height: r.height || this.size.h };
      },
      get: () => this.view,
      set: (v) => {
        this.view = v;
        this.render();
      },
      limitsX: () => ({ min: -PAD_COLS, max: (this.data?.meta.frame_length ?? 1) + PAD_COLS, minSpan: 8 }),
      limitsY: () => ({ min: 0, max: Math.max(1, this.orderRows.length), minSpan: 1 }),
    });
  }

  private legend(): HTMLDivElement {
    const box = el('div', 'tx-legend');
    const S = DEFAULT_MATRIX_STYLE;
    const items: Array<[string, string]> = [
      [S.allele[0], 'A'], [S.allele[1], 'C'], [S.allele[2], 'G'], [S.allele[3], 'T'],
      [S.allele[4], 'deleted'], [S.insertion, 'inserted (length beside it)'],
      [S.overhang, 'past the frame’s end'], [S.clip, 'unplaced beside an internal end'],
    ];
    for (const [colour, text] of items) {
      const item = el('span', 'tx-swatch');
      const sw = el('i');
      sw.style.background = colour;
      item.append(sw, document.createTextNode(text));
      box.appendChild(item);
    }
    return box;
  }

  /** The page shown, decoded (tests). */
  get loaded(): PageData | null {
    return this.data;
  }

  /** What the page was opened on. */
  get opened(): PageSource | null {
    return this.source;
  }

  /** The aligned rows in display order (tests). */
  get order(): Int32Array {
    return this.orderRows;
  }

  async open(source: PageSource): Promise<void> {
    const gen = ++this.gen;
    this.source = source;
    this.loading.hidden = false;
    this.loading.textContent = 'aligning the page’s clusters to the frame…';
    let meta: PageMeta;
    let tables: Awaited<ReturnType<PageView['tables']>>;
    try {
      meta = await this.openMeta(source);
      if (gen !== this.gen) return;
      try {
        tables = await this.tables(meta.page);
      } catch (err) {
        if (!isPageUnknown(err)) throw err;
        meta = await this.openMeta(source); // let go between: open it again
        tables = await this.tables(meta.page);
      }
    } catch (err) {
      if (gen !== this.gen) return;
      this.loading.textContent = `the page could not be opened: ${(err as Error).message}`;
      return;
    }
    if (gen !== this.gen) return;
    this.data = decodePage(meta, tables[0], tables[1], tables[2]);
    this.index = indexMatrix(this.data.matrix);
    this.coverage = pageCoverage(this.data);
    await this.readValues(meta, gen);
    if (gen !== this.gen) return;
    this.fillOrder();
    this.reorder(false);
    this.view = { x: [-2, meta.frame_length + 2], y: [0, Math.max(1, Math.min(this.orderRows.length, 40))] };
    this.describe(source);
    this.loading.hidden = true;
    this.render();
  }

  private async openMeta(source: PageSource): Promise<PageMeta> {
    const body = { selection: source.selection, frame: source.frame, revision: source.revision };
    try {
      return await this.opts.client.openPage(body);
    } catch (err) {
      if (!isSelectionUnknown(err) || !this.opts.reupload) throw err;
      if (!(await this.opts.reupload(source.selection))) throw err;
      return this.opts.client.openPage(body);
    }
  }

  private tables(page: string) {
    const c = this.opts.client;
    return Promise.all([c.pageTable(page, 'rows'), c.pageTable(page, 'departures'), c.pageTable(page, 'insertions')]);
  }

  /** The members' read counts and the list's colour and label columns. */
  private async readValues(meta: PageMeta, gen: number): Promise<void> {
    this.values = new Map();
    this.encoder = null;
    const cols = ['index.cluster_id', 'index.n_reads'];
    for (const c of [this.opts.colour, this.opts.label]) if (c && !cols.includes(c)) cols.push(c);
    try {
      const got = await this.opts.client.query({
        revision: meta.revision,
        population: meta.population,
        columns: cols,
        filter: inSet('page'),
        selections: { page: { digest: meta.members.selection, population: meta.population, count: meta.members.count } },
        sort: [['index.cluster_id', 'ascending']],
        window: { offset: 0, limit: Math.max(1, meta.n_members) },
      });
      if (gen !== this.gen) return;
      const t = got.table;
      const ids = t.getChild('index.cluster_id');
      for (let i = 0; i < t.numRows; i += 1) {
        const rec: Record<string, unknown> = {};
        for (const c of cols) rec[c] = t.getChild(c)?.get(i) ?? null;
        this.values.set(String(ids?.get(i)), rec);
      }
    } catch {
      // labels without values: the page itself is shown
      return;
    }
    const cat = this.opts.catalogue;
    const colour = this.opts.colour;
    const column = cat && colour ? cat.columns.find((c) => c.id === colour) : undefined;
    if (column) {
      const nums = [...this.values.values()].map((r) => Number(r[colour!])).filter(Number.isFinite);
      this.encoder = encoderFor(column, nums.length ? Math.min(...nums) : undefined, nums.length ? Math.max(...nums) : undefined);
    }
  }

  private fillOrder(): void {
    const prev = this.orderSel.value;
    this.orderSel.innerHTML = '';
    const add = (value: string, text: string) => {
      const o = el('option', undefined, text);
      o.value = value;
      this.orderSel.appendChild(o);
    };
    add('similarity', 'by identity to the frame (this page)');
    add('start', 'by start on the frame');
    add('index.n_reads', 'by reads');
    for (const c of [this.opts.colour, this.opts.label]) {
      if (c && c !== 'index.n_reads' && c !== 'index.cluster_id') add(c, `by ${c}`);
    }
    if ([...this.orderSel.options].some((o) => o.value === prev)) this.orderSel.value = prev;
  }

  private reorder(render = true): void {
    if (!this.data) return;
    const v = this.orderSel.value || 'similarity';
    let by: PageOrder = 'similarity';
    let values: Map<string, number | null> | undefined;
    if (v === 'start') by = 'start';
    else if (v !== 'similarity') {
      by = 'value';
      values = new Map();
      for (const [id, rec] of this.values) {
        const x = Number(rec[v]);
        values.set(id, rec[v] === null || rec[v] === undefined || !Number.isFinite(x) ? null : x);
      }
    }
    this.orderRows = pageOrder(this.data, by, values);
    if (render) this.render();
  }

  private describe(source: PageSource): void {
    const meta = this.data!.meta;
    this.title.textContent = `Page · frame cluster ${meta.frame}${source.label ? ` · ${source.label}` : ''}`;
    const lines = [
      describePage(meta),
      'Each row is its own pairwise alignment to the frame: insertions at one column are not aligned to each ' +
        'other, and the coverage and the identity order describe this page.',
      ...meta.warnings,
    ];
    this.note.innerHTML = '';
    for (const l of lines) this.note.appendChild(el('div', undefined, l));
    this.unaligned.innerHTML = '';
    const missing = this.data!.rows.filter((r) => !r.aligned);
    if (missing.length) {
      this.unaligned.appendChild(el('div', 'tx-page-unaligned-title', 'Not aligned to the frame'));
      for (const r of missing) {
        const row = el('div', 'tx-page-unaligned-row');
        row.append(
          el('span', 'tx-page-id', `#${r.clusterId}`),
          el('span', undefined, r.reason ?? ''),
          el('span', 'tx-page-len', r.sequence ? `${r.sequence.length.toLocaleString('en-US')} nt` : ''),
        );
        this.unaligned.appendChild(row);
      }
    }
  }

  // ── drawing ───────────────────────────────────────────────────────

  private render(): void {
    const w = this.matrixHost.clientWidth || FALLBACK.w;
    const h = this.matrixHost.clientHeight || FALLBACK.h;
    if (w !== this.size.w || h !== this.size.h || this.layer.size().widthPx !== w) {
      this.size = { w, h };
      this.layer.resize(w, h);
    } else {
      this.layer.drawNow();
    }
    this.drawTracks(this.tracks, this.size.w);
    this.drawLabels(this.labels, this.size.h);
  }

  private paint(ctx: CanvasRenderingContext2D, w: number, h: number): void {
    if (!this.index) return;
    drawMatrix(canvasSink(ctx), this.index, this.orderRows, { cols: this.view.x, rows: this.view.y, widthPx: w, heightPx: h });
  }

  private drawTracks(svg: SVGSVGElement, width: number): void {
    clear(svg);
    svg.setAttribute('width', String(width));
    const data = this.data;
    if (!data) return;
    const [x0, x1] = this.view.x;
    const ppc = width / Math.max(1e-9, x1 - x0);
    const x = (c: number) => (c - x0) * ppc;
    const n = data.meta.frame_length;
    const j0 = Math.max(0, Math.floor(x0));
    const j1 = Math.min(n, Math.ceil(x1));
    const step = niceStep(x1 - x0, width);
    for (let j = Math.ceil(j0 / step) * step; j < j1; j += step) {
      const px = x(j) + ppc / 2;
      svg.appendChild(svgEl('line', { x1: px, x2: px, y1: 10, y2: ROW.ruler[1], stroke: '#6d6d6d' }));
      const t = svgEl('text', { x: px, y: 9, fill: '#adacae', 'font-size': 9, 'text-anchor': 'middle' });
      t.textContent = String(j + 1);
      svg.appendChild(t);
    }
    svg.appendChild(svgEl('rect', { x: x(0), y: ROW.orf[0] + 4, width: n * ppc, height: 2, fill: '#3b3a46' }));
    const { orf_start: os, orf_end: oe } = data.meta;
    if (os !== null && oe !== null && oe > os) {
      svg.appendChild(svgEl('rect', { x: x(os), y: ROW.orf[0], width: (oe - os) * ppc, height: ROW.orf[1] - ROW.orf[0], fill: ORF_COLOUR, rx: 2 }));
    }
    // coverage, a rect per pixel (the most covered column in it)
    const max = Math.max(1, ...this.coverage);
    const hgt = ROW.coverage[1] - ROW.coverage[0];
    const bins = new Map<number, number>();
    for (let j = j0; j < j1; j += 1) {
      const key = ppc >= 1 ? j : Math.floor(x(j));
      bins.set(key, Math.max(bins.get(key) ?? 0, this.coverage[j]));
    }
    for (const [key, v] of bins) {
      if (v <= 0) continue;
      const h = (hgt * v) / max;
      const rx = ppc >= 1 ? x(key) : key;
      const rw = ppc >= 1 ? Math.max(1, ppc - (ppc >= 4 ? 1 : 0)) : 1;
      svg.appendChild(svgEl('rect', { x: rx, y: ROW.coverage[1] - h, width: rw, height: h, fill: COVERAGE_COLOUR, 'fill-opacity': 0.6 }));
    }
    const t = svgEl('text', { x: 4, y: ROW.coverage[0] + 9, fill: '#adacae', 'font-size': 9 });
    t.textContent = `${max} of ${data.meta.n_aligned}`;
    svg.appendChild(t);
  }

  private drawLabels(svg: SVGSVGElement, height: number): void {
    clear(svg);
    svg.setAttribute('height', String(height));
    const data = this.data;
    if (!data) return;
    const [r0, r1] = this.view.y;
    const ppr = height / Math.max(1e-9, r1 - r0);
    if (ppr < 9) return; // too thin to label
    const label = this.opts.label;
    for (let r = Math.max(0, Math.floor(r0)); r < Math.min(this.orderRows.length, Math.ceil(r1)); r += 1) {
      const row = data.rows[this.orderRows[r]];
      const y = (r - r0) * ppr;
      const rec = this.values.get(row.clusterId);
      const g = svgEl('g', { 'data-cluster': row.clusterId, class: 'tx-page-label' });
      const colour = rec && this.encoder && this.opts.colour ? this.encoder(rec[this.opts.colour]) : null;
      if (colour) g.appendChild(svgEl('rect', { x: 0, y, width: 4, height: Math.max(1, ppr - 1), fill: colour }));
      const frame = row.clusterId === String(data.meta.frame);
      const parts = [`#${row.clusterId}`];
      if (rec && rec['index.n_reads'] !== null) parts.push(`${Number(rec['index.n_reads']).toLocaleString('en-US')} r`);
      if (!frame && row.identity !== null) parts.push(`${(100 * row.identity).toFixed(1)}%`);
      if (frame) parts.push('frame');
      if (label && rec && rec[label] !== null && rec[label] !== undefined && label !== 'index.n_reads') parts.push(String(rec[label]));
      const t = svgEl('text', {
        x: 8,
        y: y + ppr / 2,
        fill: frame ? '#61ffca' : '#d6d5dc',
        'font-size': Math.min(11, ppr * 0.8),
        'dominant-baseline': 'central',
      });
      t.textContent = parts.join(' · ');
      g.appendChild(t);
      svg.appendChild(g);
    }
  }

  /** The page as shown, as SVG: labels, tracks and the matrix (vectors
   *  under the export budget, else an image). */
  exportSvg(): string | null {
    if (!this.data || !this.index) return null;
    const w = this.size.w;
    const h = this.size.h;
    const vp = { cols: this.view.x, rows: this.view.y, widthPx: w, heightPx: h };
    const index = this.index;
    const order = this.orderRows;
    const tracks = svgEl('svg', { width: w, height: TRACKS_H }) as SVGSVGElement;
    this.drawTracks(tracks, w);
    const labels = svgEl('svg', { width: LABEL_W, height: h }) as SVGSVGElement;
    this.drawLabels(labels, h);
    const matrix = layerSvg({
      widthPx: w,
      heightPx: h,
      glyphs: matrixGlyphCost(index, order, vp),
      vector: (g) => drawMatrix(svgSink(g), index, order, vp),
      raster: () => {
        try {
          return this.layer.canvas.toDataURL('image/png');
        } catch {
          return null;
        }
      },
    });
    const title = `Page · frame cluster ${this.data.meta.frame} · revision ${this.data.meta.revision}`;
    const cells: ExportCell[] = [
      { svg: tracks, x: LABEL_W, y: 0, width: w, height: TRACKS_H, title: 'each row its own pairwise alignment to the frame' },
      { svg: labels, x: 0, y: TRACKS_H, width: LABEL_W, height: h },
      { svg: matrix.svg, x: LABEL_W, y: TRACKS_H, width: w, height: h },
    ];
    return buildGridSvg(cells, { title, widthPx: LABEL_W + w, heightPx: TRACKS_H + h }).svg;
  }

  dispose(): void {
    this.gen += 1;
    this.detach();
    this.layer.dispose();
    this.root.remove();
  }
}
