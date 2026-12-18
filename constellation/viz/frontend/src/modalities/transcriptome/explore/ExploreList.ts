// Explore's list (docs/plans/explore-v2.md §3.3, §4): a table of any
// column the atlas holds, filtered on the server in the grammar, sorted by
// up to three keys, grouped (by a column, or by the components of chosen
// layers) as two levels of lists, coloured and labelled by a column, with
// the selections under it. Everything it shows is the state owner's; it
// asks the owner for changes and redraws when the owner says so.

import { DataTable } from '../../../widgets/table/DataTable';
import type { ColumnSpec, RowView, SortKey } from '../../../widgets/table/types';
import { columnSpec, encoderFor, headerLabel, isSequential, reasonColumn, type Encoder } from './cells';
import { ColumnPicker } from './ColumnPicker';
import { ExploreError, type ExploreClient } from './client';
import { FilterBar } from './FilterBar';
import { ident } from './filter_text';
import { GroupPicker } from './GroupPicker';
import { SelectionsPanel } from './SelectionsPanel';
import { groupedSource, keyJson, QueryRowSource } from './sources';
import { applyGrouping, DEFAULT_QUERY, displayGrouping, type ExploreState } from './state';
import type { Catalogue, CatalogueColumn, GroupingReport, QueryMeta, SortSpec } from './types';
import './explore.css';

export interface ExploreListOptions {
  host: HTMLElement;
  client: ExploreClient;
  state: ExploreState;
  /** The revision to read (the run's atlas revision), or the published one. */
  revision?: string | null;
  /** Open the first cluster listed when none is open (Explore's store
   *  answers in a moment; a replay would not). */
  autoFocus?: boolean;
  /** Tests: the table's frame scheduler and viewport height. */
  schedule?(fn: () => void): void;
  viewportHeight?(): number;
  /** A saved view's presentation: column widths and order, the
   *  selections panel open. */
  layout?: ListLayout;
  /** Open a constellation page on a selection (the selections panel's
   *  Page button). */
  onPage?(sel: { digest: string; name: string; count: number }): void;
}

/** What the list keeps of its presentation (a saved view's part). */
export interface ListLayout {
  widths?: Record<string, number>;
  order?: string[];
  selectionsOpen?: boolean;
}

const VIEW = 'explore-list';
/** Label-like feature columns shown by default when the atlas has them. */
const DEFAULT_FEATURES = [/read_vote__leading_gene$/, /name__preferred_name$/];

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** The query's grouping columns, as the catalogue would describe them. */
export function groupingColumns(name: string): CatalogueColumn[] {
  const base = {
    role: 'grouping' as const,
    owner: 'query',
    provenance: null,
    licence: null,
    levels: null,
    units: null,
    feature_set: null,
    state_column: null,
    reducer: null,
    filterable: true,
    sortable: true,
  };
  return [
    { ...base, id: `query.grouping.${name}.id`, label: `${name} · group`, type: 'int', kind: 'id', description: 'the group: its deepest cluster in the scope' },
    { ...base, id: `query.grouping.${name}.size`, label: `${name} · size`, type: 'int', kind: 'count', description: 'clusters of the group in the scope' },
    { ...base, id: `query.grouping.${name}.reads`, label: `${name} · reads`, type: 'int', kind: 'count', units: 'reads', description: "reads of the group's clusters in the scope" },
  ];
}

const toKeys = (s: SortSpec): SortKey[] => s.map(([column, direction]) => ({ column, direction }));
const toSpec = (k: SortKey[]): SortSpec => k.map((x) => [x.column, x.direction]);

export class ExploreList {
  readonly root: HTMLDivElement;
  private readonly filterBar: FilterBar;
  private readonly columnsBtn: HTMLButtonElement;
  private readonly groupBtn: HTMLButtonElement;
  private readonly colourSel: HTMLSelectElement;
  private readonly labelSel: HTMLSelectElement;
  private readonly selBtn: HTMLButtonElement;
  private readonly status: HTMLDivElement;
  private readonly tableHost: HTMLDivElement;
  private readonly selHost: HTMLDivElement;
  private readonly picker: ColumnPicker;
  private readonly grouper: GroupPicker;
  private readonly selections: SelectionsPanel;
  private table: DataTable | null = null;
  private catalogue: Catalogue | null = null;
  private columns = new Map<string, CatalogueColumn>();
  private encoder: Encoder | null = null;
  private colourGen = 0;
  private meta: QueryMeta | null = null;
  private readonly unsub: Array<() => void> = [];
  private disposed = false;
  private autoFocused = false;
  /** Lists read again because a page answered another list, in a row. */
  private stale = 0;
  /** The current list's failure was already said, in its own words. */
  private errorSaid = false;
  /** Column widths and order as the user left them. */
  private widths: Record<string, number>;
  private order: string[];

  constructor(private readonly opts: ExploreListOptions) {
    this.widths = { ...(opts.layout?.widths ?? {}) };
    this.order = [...(opts.layout?.order ?? [])];
    this.root = el('div', 'xp-list');
    const top = el('div', 'xp-toolbar');
    const filterHost = el('div', 'xp-filter-host');
    this.filterBar = new FilterBar({
      host: filterHost,
      text: opts.state.get().query.filter,
      onApply: (text) => opts.state.setQuery({ filter: text }),
    });
    const controls = el('div', 'xp-controls');
    this.columnsBtn = el('button', 'tx-btn', 'Columns');
    this.groupBtn = el('button', 'tx-btn', 'Group');
    this.colourSel = el('select', 'tx-select xp-colour');
    this.colourSel.title = 'colour rows by a column';
    this.labelSel = el('select', 'tx-select xp-label');
    this.labelSel.title = 'label rows by a column (shown first)';
    this.selBtn = el('button', 'tx-btn', 'Selections');
    controls.append(this.columnsBtn, this.groupBtn, this.colourSel, this.labelSel, this.selBtn);
    this.status = el('div', 'xp-status');
    top.append(filterHost, controls, this.status);
    this.tableHost = el('div', 'xp-table');
    this.selHost = el('div', 'xp-selhost');
    this.selHost.hidden = !opts.layout?.selectionsOpen;
    this.root.append(top, this.tableHost, this.selHost);
    opts.host.appendChild(this.root);

    this.picker = new ColumnPicker({ anchor: this.columnsBtn, onChange: (ids) => opts.state.setQuery({ columns: ids }) });
    this.grouper = new GroupPicker({
      anchor: this.groupBtn,
      onApply: (c) => opts.state.setQuery(applyGrouping(opts.state.get().query, c)),
    });
    this.groupBtn.addEventListener('click', () => this.fillGrouper());
    this.selections = new SelectionsPanel({
      host: this.selHost,
      state: opts.state,
      client: opts.client,
      say: (t) => this.say(t),
      onPage: opts.onPage,
    });
    this.selBtn.classList.toggle('active', !this.selHost.hidden);
    this.selBtn.addEventListener('click', () => {
      this.selHost.hidden = !this.selHost.hidden;
      this.selBtn.classList.toggle('active', !this.selHost.hidden);
    });
    this.colourSel.addEventListener('change', () => opts.state.setEncodings({ colour: this.colourSel.value || null }));
    this.labelSel.addEventListener('change', () => opts.state.setEncodings({ label: this.labelSel.value || null }));

    this.unsub.push(
      opts.state.on(VIEW, 'state:changed', (e) => {
        // A colour or label column is fetched and shown: list again.
        if (e.parts.includes('query') || e.parts.includes('encodings')) this.rebuild(false);
        else if (e.parts.includes('selections')) this.rebuild(true);
      }),
      opts.state.on(VIEW, 'focus:cluster', () => this.table?.redraw()),
    );
  }

  /** Read the catalogue, choose the first columns, and list. */
  async mount(): Promise<void> {
    this.say('reading the catalogue…');
    let cat: Catalogue;
    try {
      cat = await this.opts.client.catalogue(this.opts.revision ?? this.opts.state.get().revision);
    } catch (err) {
      this.say(`the catalogue failed: ${(err as Error).message}`);
      return;
    }
    if (this.disposed) return;
    this.setCatalogue(cat);
    this.opts.state.setRevision(cat.revision, cat.population);
    const s = this.opts.state.get();
    // A restored view (it brings a layout) keeps its columns as saved.
    if (!this.opts.layout && JSON.stringify(s.query.columns) === JSON.stringify(DEFAULT_QUERY.columns)) {
      const extra = DEFAULT_FEATURES.map((re) => cat.columns.find((c) => c.role === 'feature_value' && re.test(c.id)))
        .filter((c): c is CatalogueColumn => !!c)
        .map((c) => c.id);
      // A change of query lists by itself (state:changed).
      if (extra.length) {
        this.opts.state.setQuery({ columns: [...s.query.columns, ...extra] });
        return;
      }
    }
    this.rebuild(false);
  }

  /** The first page's account of the list shown (tests, the status). */
  get lastMeta(): QueryMeta | null {
    return this.meta;
  }

  private setCatalogue(cat: Catalogue): void {
    this.catalogue = cat;
    this.refreshColumns();
  }

  /** The catalogue's columns and this query's grouping columns. */
  private refreshColumns(): void {
    const cat = this.catalogue;
    if (!cat) return;
    const all = [...cat.columns];
    for (const name of Object.keys(this.opts.state.get().query.groupings)) all.push(...groupingColumns(name));
    this.columns = new Map(all.map((c) => [c.id, c]));
    const columns = this.columns;
    this.opts.state.setAggregatable((id) => !!columns.get(id)?.reducer);
    const withQuery: Catalogue = { ...cat, columns: all };
    this.picker.set(withQuery, [...this.opts.state.get().query.columns]);
    const sels = [...this.opts.state.get().selections.keys()];
    this.filterBar.setColumns(all, sels);
    const fill = (sel: HTMLSelectElement, none: string, ok: (c: CatalogueColumn) => boolean, current: string | null) => {
      sel.innerHTML = '';
      const o = el('option', undefined, none);
      o.value = '';
      sel.appendChild(o);
      for (const c of all.filter(ok)) {
        const x = el('option', undefined, headerLabel(c));
        x.value = c.id;
        sel.appendChild(x);
      }
      sel.value = current && this.columns.has(current) ? current : '';
    };
    const enc = this.opts.state.get().encodings;
    fill(this.colourSel, 'no colour', (c) => c.role !== 'feature_reason' && c.type !== 'binary', enc.colour);
    fill(this.labelSel, 'no label', (c) => c.type === 'string' || c.kind === 'id', enc.label);
  }

  private fillGrouper(): void {
    const cat = this.catalogue;
    if (!cat) return;
    const q = this.opts.state.get().query;
    this.grouper.set([...this.columns.values()], cat.capabilities.grouping_layers ?? [], {
      group_by: q.group_by,
      groupings: q.groupings,
    });
  }

  private say(text: string): void {
    this.status.textContent = text;
  }

  /** The columns a query fetches: those shown, the reasons beside shown
   *  states, and the colour and label columns. */
  private fetchColumns(shown: string[]): string[] {
    const out = new Set<string>(['index.cluster_id', ...shown]);
    const cat = this.catalogue!;
    for (const id of shown) {
      const c = this.columns.get(id);
      if (c?.role === 'feature_state') {
        const r = reasonColumn(cat, c);
        if (r) out.add(r.id);
      }
    }
    const enc = this.opts.state.get().encodings;
    if (enc.colour && this.columns.has(enc.colour)) out.add(enc.colour);
    if (enc.label && this.columns.has(enc.label)) out.add(enc.label);
    return [...out];
  }

  private shownColumns(): string[] {
    const s = this.opts.state.get();
    let shown = s.query.columns.filter((id) => this.columns.has(id));
    if (this.order.length) {
      // the order the user dragged them into; columns added since go last
      const at = (id: string) => {
        const k = this.order.indexOf(id);
        return k < 0 ? this.order.length + shown.indexOf(id) : k;
      };
      shown = [...shown].sort((a, b) => at(a) - at(b));
    }
    const label = s.encodings.label;
    if (label && this.columns.has(label)) return [label, ...shown.filter((id) => id !== label)];
    return shown;
  }

  private specs(ids: string[]): ColumnSpec[] {
    const label = this.opts.state.get().encodings.label;
    return ids.map((id) => {
      const spec = columnSpec(this.columns.get(id)!, this.catalogue!, this.widths[id]);
      if (id === label) spec.label = `▸ ${spec.label}`;
      return spec;
    });
  }

  /** The group list's columns: its key, size, reads and deepest cluster,
   *  and the shown columns that aggregate. */
  private groupSpecs(groupBy: string, shown: string[]): ColumnSpec[] {
    const key = this.columns.get(groupBy);
    const keySpec: ColumnSpec = key
      ? { ...columnSpec(key, this.catalogue!), id: 'key', label: displayGrouping(groupBy) ? 'group (deepest cluster)' : headerLabel(key), width: 160 }
      : { id: 'key', label: 'group', width: 160 };
    const out: ColumnSpec[] = [
      keySpec,
      { id: 'size', label: 'clusters', align: 'right', width: 80, firstDirection: 'descending' },
      { id: 'reads', label: 'reads', align: 'right', width: 90, firstDirection: 'descending', render: (v) => (v === null ? '' : Number(v).toLocaleString('en-US')) },
      { id: 'deepest', label: 'deepest', width: 80, sortable: false, render: (v) => (v === null || v === undefined ? '' : String(v)) },
    ];
    for (const id of shown) {
      const c = this.columns.get(id);
      if (c && c.reducer && id !== groupBy) {
        const spec = columnSpec(c, this.catalogue!);
        spec.label = `${c.reducer}(${spec.label})`;
        out.push(spec);
      }
    }
    return out;
  }

  /** A new source for the state's query (``keep``: the same rows, only the
   *  selections changed and the filter names none: nothing to read again). */
  private rebuild(keep: boolean): void {
    if (!this.catalogue || this.disposed) return;
    const s = this.opts.state.get();
    const usesSets = /\bin\s+set\b/i.test(s.query.filter) || Object.values(s.query.groupings).some((g) => /\bin\s+set\b/i.test(g.scope ?? ''));
    this.refreshColumns();
    if (keep && !usesSets && this.table) return;
    this.filterBar.setText(s.query.filter);
    this.filterBar.showError(null);
    this.errorSaid = false;
    const shown = this.shownColumns();
    const fetch = this.fetchColumns(shown);
    const specs = this.specs(shown);
    const client = this.opts.client;
    const reupload = (d: string) => this.selections.reupload(d);
    const onError = (err: unknown) => this.onError(err);
    const onMeta = (meta: QueryMeta, total: number) => this.onMeta(meta, total);
    // A page of another list (the revision moved under an unpinned query):
    // read the list again from its first page, a few times at most.
    const onStale = () => {
      if (this.stale >= 3) return;
      this.stale += 1;
      setTimeout(() => this.rebuild(false), 0);
    };
    if (!this.table) {
      this.table = new DataTable({
        host: this.tableHost,
        columns: specs,
        rowHeight: 22,
        blockSize: 200,
        schedule: this.opts.schedule,
        viewportHeight: this.opts.viewportHeight,
        empty: 'no cluster matches',
        onSort: (keys) => this.onSort(keys),
        onColumns: (cols) => {
          for (const c of cols) this.widths[c.id] = c.width;
          this.order = cols.map((c) => c.id);
        },
        onActivate: (row) => this.activate(row),
        onStatus: (st) => {
          if (st.error) {
            if (!this.errorSaid) this.say(st.error);
          }
          else if (st.loading && st.total < 0) this.say('listing…');
          if (this.opts.autoFocus && !this.autoFocused && !st.loading && st.total > 0) {
            this.autoFocused = true;
            const id = this.table ? this.clusterOf(this.table.row(0)) : null;
            if (id !== null && this.opts.state.get().focus === null) this.opts.state.focus(id);
          }
        },
        rowClass: (row) => this.rowClass(row),
        decorate: (elt, row) => this.decorate(elt, row),
      });
    }
    if (s.query.group_by) {
      const groupBy = s.query.group_by;
      const groupCols = this.groupSpecs(groupBy, shown);
      const source = groupedSource({
        client,
        reupload,
        onError,
        onMeta,
        onStale,
        columns: groupCols,
        memberColumns: specs,
        body: (w, key) =>
          key === undefined
            ? this.opts.state.body(w, { columns: fetch.filter((id) => this.columns.get(id)?.reducer) })
            : this.opts.state.body(w, { columns: fetch, group_key: keyJson(key) }),
      });
      this.table.setColumns(specs, groupCols);
      this.table.setSource(source, toKeys(s.query.group_sort));
    } else {
      const source = new QueryRowSource({
        client,
        reupload,
        onError,
        onMeta,
        onStale,
        body: (w) => this.opts.state.body(w, { columns: fetch }),
      });
      this.table.setColumns(specs);
      this.table.setSource(source, toKeys(s.query.sort));
    }
    void this.encode();
  }

  private onSort(keys: SortKey[]): void {
    const s = this.opts.state.get();
    if (s.query.group_by) this.opts.state.setQuery({ group_sort: toSpec(keys) });
    else this.opts.state.setQuery({ sort: toSpec(keys) });
  }

  private onMeta(meta: QueryMeta, total: number): void {
    this.meta = meta;
    this.stale = 0;
    const s = this.opts.state.get();
    if (meta.revision && meta.revision !== s.revision) this.opts.state.setRevision(meta.revision, meta.population);
    this.filterBar.showError(null);
    const n = total.toLocaleString('en-US');
    if (meta.kind === 'groups') {
      const shown = displayGrouping(s.query.group_by);
      const report: GroupingReport | undefined = shown ? meta.groupings?.[shown] : undefined;
      let text = `${n} group${total === 1 ? '' : 's'}`;
      if (report) {
        text += ` · ${report.in_scope.toLocaleString('en-US')} clusters in scope`;
        const big = report.largest?.[0];
        if (big) text += ` · largest ${Number(big.size).toLocaleString('en-US')}`;
        if (report.notes?.length) text += ` · ${report.notes.join('; ')}`;
      }
      this.say(text);
    } else this.say(`${n} cluster${total === 1 ? '' : 's'}`);
    this.filterBar.root.title = meta.filter ? `as read: ${meta.filter}` : '';
  }

  private onError(err: unknown): void {
    this.errorSaid = true;
    if (err instanceof ExploreError) {
      const r = err.refusal;
      const field = r.field ?? '';
      if (field === 'filter') this.filterBar.showError(r);
      else if (field.startsWith('groupings')) {
        this.grouper.showMessage(`${field}: ${r.error}`);
        this.say(`the grouping was refused: ${r.error}`);
        return;
      }
      if (err.status === 409 && r.error !== 'selection_unknown') {
        this.say(`${r.error}`);
        return;
      }
      this.say(field && field !== 'filter' ? `${field}: ${r.error}` : r.error);
      return;
    }
    this.say(`failed: ${(err as Error)?.message ?? String(err)}`);
  }

  private clusterOf(row: RowView): number | null {
    const v = row.get('index.cluster_id');
    return v === null || v === undefined ? null : Number(v);
  }

  private activate(row: RowView): void {
    const id = this.clusterOf(row);
    if (id !== null) this.opts.state.focus(id);
  }

  private rowClass(row: RowView): string | null {
    return this.clusterOf(row) === this.opts.state.get().focus ? 'xp-focus' : null;
  }

  private decorate(elt: HTMLElement, row: RowView): void {
    const enc = this.opts.state.get().encodings;
    if (!enc.colour || !this.encoder) return;
    const colour = this.encoder(row.get(enc.colour));
    if (colour) {
      elt.style.boxShadow = `inset 4px 0 0 ${colour}`;
      elt.dataset.colour = colour;
    }
  }

  /** The colour encoder: a sequential one needs the range of the list. */
  private async encode(): Promise<void> {
    const gen = ++this.colourGen;
    const s = this.opts.state.get();
    const id = s.encodings.colour;
    const col = id ? this.columns.get(id) : undefined;
    if (!col) {
      this.encoder = null;
      this.table?.redraw();
      return;
    }
    if (!isSequential(col)) {
      this.encoder = encoderFor(col);
      this.table?.redraw();
      return;
    }
    try {
      const ends = await Promise.all(
        (['ascending', 'descending'] as const).map((dir) =>
          this.opts.client.query({
            ...this.opts.state.body({ offset: 0, limit: 1 }, { columns: ['index.cluster_id', col.id], group_by: null }),
            filter: s.query.filter ? `(${s.query.filter}) and (${ident(col.id)} is not null)` : `${ident(col.id)} is not null`,
            sort: [[col.id, dir]],
          }),
        ),
      );
      if (gen !== this.colourGen) return;
      const v = (k: number) => {
        const t = ends[k].table;
        return t.numRows ? Number(t.getChild(col.id)?.get(0)) : NaN;
      };
      this.encoder = encoderFor(col, v(0), v(1));
    } catch {
      if (gen !== this.colourGen) return;
      this.encoder = encoderFor(col);
    }
    this.table?.redraw();
  }

  /** The current table (tests). */
  get list(): DataTable | null {
    return this.table;
  }

  /** The catalogue the list was read with (null before it is). */
  get catalogueRead(): Catalogue | null {
    return this.catalogue;
  }

  /** The presentation to save: widths and order, the panel open. */
  get layout(): ListLayout {
    return { widths: { ...this.widths }, order: [...this.order], selectionsOpen: !this.selHost.hidden };
  }

  /** Give the server a selection's ids again (it evicted them). */
  reupload(digest: string): Promise<boolean> {
    return this.selections.reupload(digest);
  }

  dispose(): void {
    this.disposed = true;
    for (const u of this.unsub) u();
    this.picker.dispose();
    this.grouper.dispose();
    this.selections.dispose();
    this.filterBar.dispose();
    this.table?.dispose();
    this.root.remove();
  }
}
