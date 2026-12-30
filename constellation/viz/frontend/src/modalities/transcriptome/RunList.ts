// A run's own cluster list (`GET …/clusters`), for Inspect and for a run
// without an atlas: the table widget over the run's index, one sort key at
// a time from those the route offers, a search (cluster, content id,
// protein fragment or read id) and a minimum of reads. Its later pages ask
// for the revision its first page was of, so a revision published while
// paging neither skips nor repeats rows.

import { DataTable } from '../../widgets/table/DataTable';
import type { ColumnSpec, RowView, SortKey } from '../../widgets/table/types';
import { RunListSource } from './explore/sources';

export interface RunListOptions {
  host: HTMLElement;
  /** `/api/transcriptome/sessions/{sid}/runs/{key}` */
  base: string;
  /** ``revision``: the atlas revision the list is of (null from the run). */
  onSelect(clusterId: number, revision: string | null): void;
  /** The run's list comes from its atlas: offer the store's sorts too. */
  atlas?: boolean;
  schedule?(fn: () => void): void;
  viewportHeight?(): number;
}

/** The route's sorts: the column, and whether it runs high to low first. */
export const RUN_SORTS: Array<[string, boolean]> = [
  ['n_reads', true],
  ['length', true],
  ['protein_length', true],
  ['n_absorbed', true],
  ['cluster_id', false],
];
/** What the atlas's fresh alignments found: the worst first. */
export const ATLAS_SORTS: Array<[string, boolean]> = [
  ['median_aln_identity', false],
  ['n_unplaced', true],
  ['n_below_floor', true],
];

const int = (v: unknown) => (v === null || v === undefined ? '' : Number(v).toLocaleString('en-US'));

export class RunList {
  readonly root: HTMLDivElement;
  private readonly search: HTMLInputElement;
  private readonly minReads: HTMLInputElement;
  private readonly status: HTMLDivElement;
  private readonly table: DataTable;
  private readonly sorts: Map<string, boolean>;
  private sort: SortKey = { column: 'n_reads', direction: 'descending' };
  private source: RunListSource | null = null;
  private selected: number | null = null;
  private debounce: ReturnType<typeof setTimeout> | null = null;

  constructor(private readonly opts: RunListOptions) {
    this.sorts = new Map([...RUN_SORTS, ...(opts.atlas ? ATLAS_SORTS : [])]);
    this.root = document.createElement('div');
    this.root.className = 'tx-picker tx-runlist';
    const controls = document.createElement('div');
    controls.className = 'tx-picker-controls';
    this.search = document.createElement('input');
    this.search.type = 'search';
    this.search.placeholder = 'cluster, protein fragment or read id';
    this.search.className = 'tx-input tx-picker-search';
    this.minReads = document.createElement('input');
    this.minReads.type = 'number';
    this.minReads.min = '0';
    this.minReads.value = '2';
    this.minReads.title = 'minimum reads';
    this.minReads.className = 'tx-input tx-picker-min';
    const minLabel = document.createElement('label');
    minLabel.className = 'tx-field';
    minLabel.append('≥', this.minReads, 'reads');
    controls.append(this.search, minLabel);
    this.status = document.createElement('div');
    this.status.className = 'tx-picker-status';
    const host = document.createElement('div');
    host.className = 'tx-runlist-table';
    this.root.append(controls, this.status, host);
    opts.host.appendChild(this.root);

    const column = (id: string, label: string, width: number, title?: string): ColumnSpec => ({
      id,
      label,
      width,
      title,
      align: 'right',
      sortable: this.sorts.has(id),
      firstDirection: this.sorts.get(id) ? 'descending' : 'ascending',
      render: id === 'cluster_id' ? (v) => (v === null ? '' : String(v)) : int,
    });
    const columns: ColumnSpec[] = [
      column('cluster_id', 'cluster', 70),
      column('n_reads', 'reads', 70),
      column('length', 'nt', 60),
      column('protein_length', 'aa', 50),
      {
        ...column('n_absorbed', '', 30, 'merged in the final merge (⊕ rebuilt, ⊘ rebuild failed)'),
        align: 'center',
        render: (v: unknown, row: RowView) => {
          const n = Number(v ?? 0);
          return n > 0 ? (row.get('rebuilt') ? '⊕' : '⊘') : '';
        },
      },
    ];
    if (opts.atlas) {
      columns.push(
        { ...column('median_aln_identity', 'identity', 70, 'median identity of the members aligned afresh'), render: (v) => (v === null || v === undefined ? '' : Number(v).toFixed(4)) },
        column('n_unplaced', 'unplaced', 70),
        column('n_below_floor', 'below floor', 80),
      );
    }
    this.table = new DataTable({
      host,
      columns,
      rowHeight: 22,
      blockSize: 200,
      maxSortKeys: 1,
      sort: [this.sort],
      schedule: opts.schedule,
      viewportHeight: opts.viewportHeight,
      empty: 'no cluster matches',
      onSort: (keys) => {
        const k = keys[0];
        if (!k || !this.sorts.has(k.column)) return;
        this.sort = k;
        this.load();
      },
      onActivate: (row) => this.choose(row),
      onStatus: (s) => {
        if (s.error) this.status.textContent = `failed: ${s.error}`;
        else if (s.total < 0) this.status.textContent = 'loading clusters… (the first listing indexes the run)';
        else this.status.textContent = `${s.total.toLocaleString('en-US')} cluster${s.total === 1 ? '' : 's'}`;
      },
      rowClass: (row) => (Number(row.get('cluster_id')) === this.selected ? 'selected' : null),
    });
    const reload = () => this.load();
    this.search.addEventListener('input', () => {
      if (this.debounce) clearTimeout(this.debounce);
      this.debounce = setTimeout(reload, 250);
    });
    this.minReads.addEventListener('change', reload);
  }

  /** List from the first page (a new source). */
  load(): void {
    this.source = new RunListSource({
      base: this.opts.base,
      sort: this.sort.column,
      descending: this.sort.direction === 'descending',
      minReads: Math.max(0, Number(this.minReads.value) || 0),
      q: this.search.value.trim(),
    });
    this.table.setSource(this.source, [this.sort]);
  }

  /** The atlas revision the listing is of, or null (the run's own index). */
  get listRevision(): string | null {
    return this.source?.revision ?? null;
  }

  /** The widget (tests). */
  get list(): DataTable {
    return this.table;
  }

  private choose(row: RowView): void {
    const id = Number(row.get('cluster_id'));
    this.selected = id;
    this.table.redraw();
    this.opts.onSelect(id, this.listRevision);
  }

  dispose(): void {
    if (this.debounce) clearTimeout(this.debounce);
    this.table.dispose();
    this.root.remove();
  }
}
