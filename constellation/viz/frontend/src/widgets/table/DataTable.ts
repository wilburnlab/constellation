// A virtualized table over a RowSource (docs/plans/explore-v2.md §4).
//
// Only the rows in view (and an overscan) are in the DOM; rows are fetched
// in blocks, the blocks in view plus a margin, and a fetch the view has left
// behind is aborted. Columns resize (drag a header's right edge) and
// reorder (drag a header); a header click sorts and a shift-click adds a
// key; the arrow keys, Page Up / Down, Home and End move a cursor, Enter
// activates its row. Cells are drawn by the consumer's renderers.
//
// Grouped display (§3.3.4) is two levels of lists: one row per group, and a
// group expanded opens its members as a table of their own in a panel under
// its row, with its own source, scroller and offsets. The outer list is one
// item per group whose height grows by its panel; a few open groups among
// 100,000 cost a walk over the open ones, not over the groups.
//
// A list taller than browsers can scroll (about 1.6M rows) is drawn through
// a compressed scroll range: the scrollbar's position is mapped onto the
// content, and the rows in view are drawn where the viewport is.

import type { Table as ArrowTable } from 'apache-arrow';
import type { ColumnSpec, GroupSource, RowSource, RowView, SortKey, TableStatus } from './types';
import './table.css';

/** The tallest scroll range drawn as it is (browsers cap an element's height
 *  between about 17M and 33M pixels). */
export const MAX_SCROLL_PX = 8_000_000;
const DEFAULT_WIDTH = 90;
const MIN_WIDTH = 32;

export interface DataTableOptions {
  host: HTMLElement;
  /** The rows' columns (in a grouped table, the members'). */
  columns: ColumnSpec[];
  source?: RowSource;
  groups?: GroupSource;
  /** Pixels (default 22). */
  rowHeight?: number;
  /** Rows a fetch asks for (default 100). */
  blockSize?: number;
  /** Rows fetched beyond the view on each side (default one block). */
  margin?: number;
  /** Rows drawn beyond the view on each side (default 6). */
  overscan?: number;
  /** Blocks kept (default 48); those in view are never dropped. */
  maxBlocks?: number;
  sort?: SortKey[];
  /** Keys a shift-click may add up to (default 3). */
  maxSortKeys?: number;
  /** Rows an open group's panel shows at once (default 10). */
  memberRows?: number;
  /** Draw the header (default true). */
  header?: boolean;
  /** What an empty list says. */
  empty?: string;
  className?: string;
  /** The viewport's height when the page has no layout to measure (tests,
   *  a panel not yet attached). */
  viewportHeight?(): number;
  /** Runs a redraw (default: the next animation frame). */
  schedule?(fn: () => void): void;
  onSort?(keys: SortKey[]): void;
  onColumns?(columns: Array<{ id: string; width: number }>): void;
  onActivate?(row: RowView): void;
  onCursor?(row: RowView): void;
  onStatus?(status: TableStatus): void;
  /** Classes for a row (the open cluster, an encoding). */
  rowClass?(row: RowView): string | null | undefined;
  /** Anything else a row's element needs (a colour). */
  decorate?(el: HTMLElement, row: RowView): void;
}

interface Block {
  table: ArrowTable;
  used: number;
}

interface PanelEntry {
  el: HTMLDivElement;
  table: DataTable;
  key: string;
  scrollTop: number;
}

const px = (v: number) => `${Math.round(v)}px`;

/** A value written plainly: ints with separators, other numbers to four
 *  significant digits, 64-bit ints exactly, bytes as hex. */
export function plainValue(v: unknown): string {
  if (v === null || v === undefined) return '';
  if (typeof v === 'bigint') return v.toString();
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return String(v);
    return Number.isInteger(v) ? v.toLocaleString('en-US') : String(Number(v.toPrecision(4)));
  }
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (v instanceof Uint8Array) return Array.from(v, (b) => b.toString(16).padStart(2, '0')).join('');
  return String(v);
}

function defaultSchedule(fn: () => void): void {
  if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => fn());
  else setTimeout(fn, 16);
}

export class DataTable {
  readonly root: HTMLDivElement;
  private readonly opts: DataTableOptions;
  private readonly headerEl: HTMLDivElement;
  private readonly headerRow: HTMLDivElement;
  private readonly scroller: HTMLDivElement;
  private readonly spacer: HTMLDivElement;
  private readonly emptyEl: HTMLDivElement;
  private readonly rowH: number;
  private readonly blockSize: number;
  private readonly margin: number;
  private readonly overscan: number;
  private readonly maxBlocks: number;
  private readonly memberRows: number;
  private readonly schedule: (fn: () => void) => void;

  private memberColumns: ColumnSpec[];
  private source: RowSource | null;
  private groups: GroupSource | null;
  private cols: ColumnSpec[];
  private widths = new Map<string, number>();
  private sortKeys: SortKey[];

  private generation = 0;
  private total = -1;
  private blocks = new Map<number, Block>();
  private inflight = new Map<number, AbortController>();
  private failed = new Set<number>();
  private clock = 0;
  private fetches = 0;
  private error: string | null = null;
  private lastStatus = '';

  /** Open groups: index → its panel's height; and the indices in order. */
  private exp = new Map<number, number>();
  private sortedExp: number[] = [];
  private panels = new Map<number, PanelEntry>();
  private rowEls = new Map<number, HTMLDivElement>();
  private drawVersion = 0;
  private ratio = 1;
  private cursor = -1;
  private frame = false;
  private disposed = false;
  private dragging: string | null = null;
  private readonly cleanup: Array<() => void> = [];

  constructor(opts: DataTableOptions) {
    this.opts = opts;
    this.rowH = opts.rowHeight ?? 22;
    this.blockSize = Math.max(1, opts.blockSize ?? 100);
    this.margin = opts.margin ?? this.blockSize;
    this.overscan = opts.overscan ?? 6;
    this.maxBlocks = Math.max(2, opts.maxBlocks ?? 48);
    this.memberRows = Math.max(1, opts.memberRows ?? 10);
    this.schedule = opts.schedule ?? defaultSchedule;
    this.memberColumns = opts.columns;
    this.source = opts.groups ? opts.groups.groups : (opts.source ?? null);
    this.groups = opts.groups ?? null;
    this.cols = this.groups ? this.groups.columns : opts.columns;
    this.sortKeys = opts.sort ?? [];

    this.root = document.createElement('div');
    this.root.className = `ct-table${opts.className ? ` ${opts.className}` : ''}`;
    this.headerEl = document.createElement('div');
    this.headerEl.className = 'ct-header';
    this.headerRow = document.createElement('div');
    this.headerRow.className = 'ct-header-row';
    this.headerEl.appendChild(this.headerRow);
    this.headerEl.hidden = opts.header === false;
    this.scroller = document.createElement('div');
    this.scroller.className = 'ct-scroller';
    this.scroller.tabIndex = 0;
    this.spacer = document.createElement('div');
    this.spacer.className = 'ct-spacer';
    this.emptyEl = document.createElement('div');
    this.emptyEl.className = 'ct-empty';
    this.emptyEl.hidden = true;
    this.scroller.append(this.spacer);
    this.root.append(this.headerEl, this.scroller, this.emptyEl);
    opts.host.appendChild(this.root);

    this.buildHeader();
    const onScroll = () => {
      this.headerRow.style.transform = `translateX(${-this.scroller.scrollLeft}px)`;
      this.request();
    };
    this.scroller.addEventListener('scroll', onScroll);
    this.spacer.addEventListener('click', (e) => this.onClick(e as MouseEvent));
    this.scroller.addEventListener('keydown', (e) => this.onKey(e as KeyboardEvent));
    this.request();
  }

  // ── public ────────────────────────────────────────────────────────────

  /** Replace what is listed (a flat source, or groups); everything fetched,
   *  opened and scrolled is dropped. */
  setSource(source: RowSource | GroupSource | null, sort?: SortKey[]): void {
    const groups = source && 'groups' in source ? source : null;
    this.reset();
    this.groups = groups;
    this.source = groups ? groups.groups : (source as RowSource | null);
    this.cols = groups ? groups.columns : this.memberColumns;
    if (sort) this.sortKeys = sort;
    this.scroller.scrollTop = 0;
    this.buildHeader();
    this.request();
  }

  /** New columns for the rows (and, ungrouped, the header). */
  setColumns(columns: ColumnSpec[], groupColumns?: ColumnSpec[]): void {
    this.memberColumns = columns;
    if (this.groups && groupColumns) this.groups = { ...this.groups, columns: groupColumns };
    this.cols = this.groups ? this.groups.columns : columns;
    this.buildHeader();
    this.redraw();
  }

  setSort(keys: SortKey[]): void {
    this.sortKeys = keys;
    this.buildHeader();
  }

  get sort(): SortKey[] {
    return this.sortKeys;
  }

  /** The source's rows again (same source: a refetch). */
  refresh(): void {
    const source = this.groups ?? this.source;
    const top = this.scroller.scrollTop;
    this.setSource(source, this.sortKeys);
    this.scroller.scrollTop = top;
  }

  /** Draw every row again (a renderer's inputs changed). */
  redraw(): void {
    this.drawVersion += 1;
    for (const p of this.panels.values()) p.table.redraw();
    this.request();
  }

  get totalRows(): number {
    return this.total;
  }

  get cursorIndex(): number {
    return this.cursor;
  }

  /** The row at ``index`` as the widget holds it. */
  row(index: number): RowView {
    return this.view(index);
  }

  /** Move the cursor (and the view to it). */
  setCursor(index: number): void {
    if (this.total <= 0) return;
    const i = Math.max(0, Math.min(this.total - 1, index));
    const was = this.rowEls.get(this.cursor);
    was?.classList.remove('ct-cursor');
    this.cursor = i;
    this.rowEls.get(i)?.classList.add('ct-cursor');
    this.scrollToIndex(i);
    this.opts.onCursor?.(this.view(i));
  }

  /** Bring a row into view. */
  scrollToIndex(index: number): void {
    const viewH = this.viewH();
    const y = this.offsetOf(index);
    const v = this.scroller.scrollTop * this.ratio;
    let target: number | null = null;
    if (y < v) target = y;
    else if (y + this.rowH > v + viewH) target = y + this.rowH - viewH;
    if (target === null) return;
    this.scroller.scrollTop = Math.max(0, target / this.ratio);
    this.request();
  }

  /** Open or close a group (grouped tables). */
  toggle(index: number): void {
    if (!this.groups) return;
    const row = this.view(index);
    if (this.exp.has(index)) {
      this.exp.delete(index);
      const p = this.panels.get(index);
      if (p) {
        p.table.dispose();
        p.el.remove();
        this.panels.delete(index);
      }
    } else {
      if (!row.loaded) return;
      const size = Math.max(1, this.groups.sizeOf(row));
      const height = this.rowH * (Math.min(size, this.memberRows) + 1) + 2;
      this.exp.set(index, height);
    }
    this.sortedExp = [...this.exp.keys()].sort((a, b) => a - b);
    this.drawVersion += 1;
    this.request();
  }

  isOpen(index: number): boolean {
    return this.exp.has(index);
  }

  /** An open group's members table. */
  membersOf(index: number): DataTable | null {
    return this.panels.get(index)?.table ?? null;
  }

  /** What is in the DOM and in memory (for tests and the gate). */
  stats(): { rows: number; panels: number; blocks: number; inflight: number; fetches: number } {
    let rows = this.rowEls.size;
    let blocks = this.blocks.size;
    let inflight = this.inflight.size;
    let fetches = this.fetches;
    let panels = 0;
    for (const p of this.panels.values()) {
      if (!p.el.isConnected) continue;
      panels += 1;
      const s = p.table.stats();
      rows += s.rows;
      blocks += s.blocks;
      inflight += s.inflight;
      fetches += s.fetches;
    }
    return { rows, panels, blocks, inflight, fetches };
  }

  get scrollTop(): number {
    return this.scroller.scrollTop;
  }

  set scrollTop(v: number) {
    this.scroller.scrollTop = v;
    this.request();
  }

  /** The content's height in pixels (rows and open panels). */
  get contentHeight(): number {
    return this.content();
  }

  /** Draw now (normally a frame after a change). */
  render(): void {
    this.frame = false;
    if (this.disposed) return;
    const h = this.rowH;
    const total = this.total;
    if (!this.source) {
      this.clearRows();
      this.status();
      return;
    }
    if (total < 0) {
      this.ensure(0, 0);
      this.status();
      return;
    }
    const viewH = this.viewH();
    const content = this.content();
    const spacerPx = Math.min(content, MAX_SCROLL_PX);
    this.spacer.style.height = px(spacerPx);
    this.spacer.style.width = px(this.width());
    this.ratio = content > spacerPx && spacerPx > viewH ? (content - viewH) / (spacerPx - viewH) : 1;
    const top = this.scroller.scrollTop;
    const v = top * this.ratio;
    this.emptyEl.hidden = total !== 0;
    this.emptyEl.textContent = total === 0 ? (this.opts.empty ?? 'nothing to list') : '';
    if (total === 0) {
      this.clearRows();
      this.status();
      return;
    }
    const over = this.overscan * h;
    const first = this.indexAt(Math.max(0, v - over));
    const last = this.indexAt(Math.min(content - 1, v + Math.max(viewH, h) + over));
    for (const [i, el] of this.rowEls) {
      if (i < first || i > last) {
        el.remove();
        this.rowEls.delete(i);
      }
    }
    for (const [i, p] of this.panels) {
      if ((i < first || i > last) && p.el.isConnected) {
        p.scrollTop = p.table.scrollTop;
        p.el.remove();
      }
    }
    const version = String(this.drawVersion);
    for (let i = first; i <= last; i += 1) {
      const y = top + this.offsetOf(i) - v;
      const loaded = this.isLoaded(i);
      let el = this.rowEls.get(i);
      if (!el || el.dataset.v !== version || (el.dataset.loaded === '0' && loaded)) {
        const fresh = this.drawRow(i);
        if (el) el.replaceWith(fresh);
        else this.spacer.appendChild(fresh);
        el = fresh;
        this.rowEls.set(i, el);
      }
      el.style.top = px(y);
      if (this.exp.has(i)) this.placePanel(i, y + h);
    }
    this.ensure(first - this.margin, last + this.margin);
    this.status();
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.reset();
    for (const f of this.cleanup) f();
    this.root.remove();
  }

  // ── layout ────────────────────────────────────────────────────────────

  /** The height rows are drawn and fetched for. Never more than the
   *  window: a scroller its host lets grow to its content would otherwise
   *  make every row visible, and every block of a long list be read. */
  private viewH(): number {
    const h = this.scroller.clientHeight || this.opts.viewportHeight?.() || 0;
    const cap = typeof window !== 'undefined' && window.innerHeight > 0 ? window.innerHeight : h;
    return Math.min(h, cap);
  }

  private width(): number {
    let w = 0;
    for (const c of this.cols) w += this.widthOf(c);
    return w;
  }

  private widthOf(c: ColumnSpec): number {
    return this.widths.get(c.id) ?? c.width ?? DEFAULT_WIDTH;
  }

  private content(): number {
    let extra = 0;
    for (const e of this.sortedExp) extra += this.exp.get(e)!;
    return Math.max(0, this.total) * this.rowH + extra;
  }

  private offsetOf(i: number): number {
    let extra = 0;
    for (const e of this.sortedExp) {
      if (e >= i) break;
      extra += this.exp.get(e)!;
    }
    return i * this.rowH + extra;
  }

  /** The item at content position ``v``. */
  private indexAt(v: number): number {
    const h = this.rowH;
    let extra = 0;
    for (const e of this.sortedExp) {
      const start = e * h + extra;
      if (v < start) break;
      const panel = this.exp.get(e)!;
      if (v < start + h + panel) return e;
      extra += panel;
    }
    return Math.max(0, Math.min(this.total - 1, Math.floor((v - extra) / h)));
  }

  // ── data ──────────────────────────────────────────────────────────────

  private isLoaded(i: number): boolean {
    return this.blocks.has(Math.floor(i / this.blockSize));
  }

  private view(i: number): RowView {
    const b = Math.floor(i / this.blockSize);
    const block = this.blocks.get(b);
    const local = i - b * this.blockSize;
    return {
      index: i,
      loaded: block !== undefined,
      get: (id: string) => {
        if (!block || local >= block.table.numRows) return null;
        const v = block.table.getChild(id)?.get(local);
        return v === undefined ? null : v;
      },
    };
  }

  private ensure(lo: number, hi: number): void {
    const want = new Set<number>();
    const bs = this.blockSize;
    if (this.total < 0) want.add(0);
    else {
      const a = Math.max(0, lo);
      const z = Math.min(this.total - 1, hi);
      for (let b = Math.floor(a / bs); a <= z && b <= Math.floor(z / bs); b += 1) want.add(b);
    }
    for (const [b, ctl] of this.inflight) {
      if (!want.has(b)) {
        ctl.abort();
        this.inflight.delete(b);
      }
    }
    for (const b of want) {
      const have = this.blocks.get(b);
      if (have) have.used = ++this.clock;
      else if (!this.inflight.has(b) && !this.failed.has(b)) this.load(b);
    }
    if (this.blocks.size > this.maxBlocks) {
      const old = [...this.blocks.entries()].filter(([b]) => !want.has(b)).sort((x, y) => x[1].used - y[1].used);
      for (const [b] of old.slice(0, this.blocks.size - this.maxBlocks)) this.blocks.delete(b);
    }
  }

  private load(b: number): void {
    const source = this.source;
    if (!source) return;
    const ctl = new AbortController();
    const gen = this.generation;
    this.inflight.set(b, ctl);
    this.fetches += 1;
    source.fetch(b * this.blockSize, this.blockSize, ctl.signal).then(
      (table) => {
        if (gen !== this.generation || ctl.signal.aborted || this.disposed) return;
        this.inflight.delete(b);
        this.blocks.set(b, { table, used: ++this.clock });
        this.total = Math.max(0, source.total());
        this.error = null;
        this.request();
      },
      (err: unknown) => {
        if (gen !== this.generation || this.disposed) return;
        if (this.inflight.get(b) === ctl) this.inflight.delete(b);
        if (ctl.signal.aborted || (err as Error)?.name === 'AbortError') return;
        this.failed.add(b);
        this.error = (err as Error)?.message ?? String(err);
        this.request();
      },
    );
  }

  private reset(): void {
    this.generation += 1;
    for (const ctl of this.inflight.values()) ctl.abort();
    this.inflight.clear();
    this.blocks.clear();
    this.failed.clear();
    this.error = null;
    this.total = -1;
    for (const p of this.panels.values()) {
      p.table.dispose();
      p.el.remove();
    }
    this.panels.clear();
    this.exp.clear();
    this.sortedExp = [];
    this.clearRows();
    this.cursor = -1;
    this.lastStatus = '';
  }

  private clearRows(): void {
    for (const el of this.rowEls.values()) el.remove();
    this.rowEls.clear();
  }

  private request(): void {
    if (this.frame || this.disposed) return;
    this.frame = true;
    this.schedule(() => this.render());
  }

  private status(): void {
    const s: TableStatus = {
      total: this.total,
      loading: this.total < 0 || this.inflight.size > 0,
      error: this.error,
    };
    const key = JSON.stringify(s);
    if (key === this.lastStatus) return;
    this.lastStatus = key;
    this.opts.onStatus?.(s);
  }

  // ── drawing ───────────────────────────────────────────────────────────

  private drawRow(i: number): HTMLDivElement {
    const row = this.view(i);
    const el = document.createElement('div');
    el.className = 'ct-row';
    el.dataset.index = String(i);
    el.dataset.v = String(this.drawVersion);
    el.dataset.loaded = row.loaded ? '1' : '0';
    el.style.height = px(this.rowH);
    el.style.width = px(this.width());
    if (!row.loaded) el.classList.add('ct-pending');
    if (i === this.cursor) el.classList.add('ct-cursor');
    if (i % 2) el.classList.add('ct-odd');
    if (this.groups) {
      el.classList.add('ct-group');
      if (this.exp.has(i)) el.classList.add('ct-open');
    }
    if (row.loaded) {
      const extra = this.opts.rowClass?.(row);
      if (extra) el.classList.add(...extra.split(/\s+/).filter(Boolean));
    }
    this.cols.forEach((c, k) => {
      const cell = document.createElement('div');
      cell.className = `ct-cell ct-${c.align ?? 'left'}`;
      cell.style.width = px(this.widthOf(c));
      if (k === 0 && this.groups) {
        const t = document.createElement('span');
        t.className = 'ct-toggle';
        t.textContent = this.exp.has(i) ? '▾' : '▸';
        cell.appendChild(t);
      }
      if (row.loaded) {
        const value = row.get(c.id);
        const content = c.render ? c.render(value, row) : plainValue(value);
        if (typeof content === 'string') cell.append(content);
        else cell.appendChild(content);
        if (typeof content === 'string' && content) cell.title = content;
      }
      el.appendChild(cell);
    });
    if (row.loaded) this.opts.decorate?.(el, row);
    return el;
  }

  private placePanel(i: number, y: number): void {
    let p = this.panels.get(i);
    if (!p && this.groups) {
      const row = this.view(i);
      if (!row.loaded) return;
      const { source, columns } = this.groups.members(row);
      const el = document.createElement('div');
      el.className = 'ct-panel';
      el.style.height = px(this.exp.get(i)! - 2);
      const height = this.rowH * Math.min(Math.max(1, this.groups.sizeOf(row)), this.memberRows);
      const table = new DataTable({
        host: el,
        columns: columns ?? this.memberColumns,
        source,
        rowHeight: this.rowH,
        blockSize: Math.min(this.blockSize, 100),
        maxBlocks: 8,
        overscan: 4,
        className: 'ct-members',
        viewportHeight: () => height,
        schedule: this.schedule,
        onActivate: this.opts.onActivate,
        onCursor: this.opts.onCursor,
        rowClass: this.opts.rowClass,
        decorate: this.opts.decorate,
      });
      p = { el, table, key: this.groups.keyOf(row), scrollTop: 0 };
      this.panels.set(i, p);
    }
    if (!p) return;
    p.el.style.top = px(y);
    p.el.style.width = px(Math.max(this.width(), 0));
    if (!p.el.isConnected) {
      this.spacer.appendChild(p.el);
      if (p.scrollTop) p.table.scrollTop = p.scrollTop;
    }
  }

  private buildHeader(): void {
    this.headerRow.innerHTML = '';
    this.headerRow.style.width = px(this.width());
    for (const c of this.cols) {
      const cell = document.createElement('div');
      cell.className = `ct-hcell ct-${c.align ?? 'left'}`;
      cell.dataset.column = c.id;
      cell.style.width = px(this.widthOf(c));
      if (c.title) cell.title = c.title;
      const label = document.createElement('span');
      label.className = 'ct-hlabel';
      label.textContent = c.label;
      cell.appendChild(label);
      const k = this.sortKeys.findIndex((s) => s.column === c.id);
      if (k >= 0) {
        const mark = document.createElement('span');
        mark.className = 'ct-sortmark';
        mark.textContent =
          (this.sortKeys[k].direction === 'ascending' ? '▲' : '▼') + (this.sortKeys.length > 1 ? String(k + 1) : '');
        cell.appendChild(mark);
        cell.classList.add('ct-sorted');
      }
      if (c.sortable !== false && this.opts.onSort) cell.classList.add('ct-sortable');
      const grip = document.createElement('span');
      grip.className = 'ct-resize';
      cell.appendChild(grip);
      cell.draggable = true;
      cell.addEventListener('click', (e) => {
        if ((e.target as Element).closest('.ct-resize')) return;
        this.onHeaderClick(c, (e as MouseEvent).shiftKey);
      });
      cell.addEventListener('dragstart', () => {
        this.dragging = c.id;
      });
      cell.addEventListener('dragover', (e) => {
        if (this.dragging && this.dragging !== c.id) e.preventDefault();
      });
      cell.addEventListener('drop', (e) => {
        e.preventDefault();
        if (this.dragging) this.moveColumn(this.dragging, c.id);
        this.dragging = null;
      });
      cell.addEventListener('dragend', () => {
        this.dragging = null;
      });
      grip.addEventListener('pointerdown', (e) => this.startResize(c, e as PointerEvent));
      this.headerRow.appendChild(cell);
    }
  }

  private onHeaderClick(c: ColumnSpec, shift: boolean): void {
    if (c.sortable === false || !this.opts.onSort) return;
    const max = this.opts.maxSortKeys ?? 3;
    const first = c.firstDirection ?? 'ascending';
    const other = first === 'ascending' ? 'descending' : 'ascending';
    let keys = [...this.sortKeys];
    const at = keys.findIndex((k) => k.column === c.id);
    if (shift && max > 1) {
      if (at < 0) {
        if (keys.length >= max) keys = keys.slice(0, max - 1);
        keys.push({ column: c.id, direction: first });
      } else if (keys[at].direction === first) keys[at] = { column: c.id, direction: other };
      else keys.splice(at, 1);
    } else if (at === 0 && keys.length === 1) {
      keys = [{ column: c.id, direction: keys[0].direction === 'ascending' ? 'descending' : 'ascending' }];
    } else keys = [{ column: c.id, direction: first }];
    this.opts.onSort(keys);
  }

  private moveColumn(id: string, before: string): void {
    const from = this.cols.findIndex((c) => c.id === id);
    const to = this.cols.findIndex((c) => c.id === before);
    if (from < 0 || to < 0 || from === to) return;
    const cols = [...this.cols];
    const [moved] = cols.splice(from, 1);
    cols.splice(cols.findIndex((c) => c.id === before) + (from < to ? 1 : 0), 0, moved);
    this.cols = cols;
    if (this.groups) this.groups = { ...this.groups, columns: cols };
    else this.memberColumns = cols;
    this.buildHeader();
    this.redraw();
    this.emitColumns();
  }

  private startResize(c: ColumnSpec, e: PointerEvent): void {
    e.preventDefault();
    e.stopPropagation();
    const x0 = e.clientX;
    const w0 = this.widthOf(c);
    const move = (ev: Event) => {
      const w = Math.max(MIN_WIDTH, Math.round(w0 + (ev as PointerEvent).clientX - x0));
      this.widths.set(c.id, w);
      const cell = Array.from(this.headerRow.children).find(
        (x) => (x as HTMLElement).dataset.column === c.id,
      ) as HTMLElement | undefined;
      if (cell) cell.style.width = px(w);
      this.headerRow.style.width = px(this.width());
      this.redraw();
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      this.emitColumns();
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    this.cleanup.push(up);
  }

  private emitColumns(): void {
    this.opts.onColumns?.(this.cols.map((c) => ({ id: c.id, width: this.widthOf(c) })));
  }

  private onClick(e: MouseEvent): void {
    const rowEl = (e.target as Element).closest('.ct-row') as HTMLElement | null;
    if (!rowEl || rowEl.parentElement !== this.spacer) return;
    const i = Number(rowEl.dataset.index);
    this.setCursor(i);
    if (this.groups) this.toggle(i);
    else {
      const row = this.view(i);
      if (row.loaded) this.opts.onActivate?.(row);
    }
  }

  private onKey(e: KeyboardEvent): void {
    if (e.target !== this.scroller || this.total <= 0) return;
    const page = Math.max(1, Math.floor(this.viewH() / this.rowH) - 1);
    const at = this.cursor < 0 ? -1 : this.cursor;
    let next: number | null = null;
    switch (e.key) {
      case 'ArrowDown':
        next = at + 1;
        break;
      case 'ArrowUp':
        next = Math.max(0, at - 1);
        break;
      case 'PageDown':
        next = at + page;
        break;
      case 'PageUp':
        next = at - page;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = this.total - 1;
        break;
      case 'Enter':
        if (at >= 0) {
          if (this.groups) this.toggle(at);
          else {
            const row = this.view(at);
            if (row.loaded) this.opts.onActivate?.(row);
          }
        }
        break;
      case 'ArrowRight':
        if (this.groups && at >= 0 && !this.exp.has(at)) this.toggle(at);
        break;
      case 'ArrowLeft':
        if (this.groups && at >= 0 && this.exp.has(at)) this.toggle(at);
        break;
      default:
        return;
    }
    e.preventDefault();
    if (next !== null) this.setCursor(next);
  }
}
