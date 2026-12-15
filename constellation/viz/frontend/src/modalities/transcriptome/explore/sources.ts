// Row sources for the table widget: Explore's query (rows, groups, a
// group's members) and the run's own cluster list (Inspect, or a run
// without an atlas).
//
// A query source pins the revision its first page answered for, so its
// later pages are of that revision too, and checks that every page answers
// the same list (the query's identity without its window): a page of
// another list is refused rather than shown beside the first. A selection
// the server no longer holds is uploaded again and the page asked again.

import { tableFromIPC, type Table } from 'apache-arrow';
import { failureDetail } from '../../../engine/arrow_client';
import type { GroupSource, RowSource, RowView, ColumnSpec } from '../../../widgets/table/types';
import { ExploreError, type ExploreClient, type QueryAnswer } from './client';
import type { QueryBody, QueryMeta } from './types';

export class StaleList extends Error {
  constructor() {
    super('the list changed while it was paged; it is being read again');
    this.name = 'StaleList';
  }
}

export interface QuerySourceOptions {
  client: ExploreClient;
  /** The query for a window (bound to one state of the browser). */
  body(window: { offset: number; limit: number }): QueryBody;
  /** Give the server a selection's ids again; false when unknown here. */
  reupload?(digest: string): Promise<boolean>;
  /** The first page's account of the query (its revision, normalized
   *  filter, groupings' reports). */
  onMeta?(meta: QueryMeta, total: number): void;
  /** A page answered another list. */
  onStale?(): void;
  /** A refusal or failure (before the table shows its message). */
  onError?(err: unknown): void;
}

export class QueryRowSource implements RowSource {
  private known = -1;
  private revision: string | null = null;
  private listId: string | null = null;
  meta: QueryMeta | null = null;

  constructor(private readonly opts: QuerySourceOptions) {}

  total(): number {
    return this.known;
  }

  async fetch(offset: number, limit: number, signal: AbortSignal): Promise<Table> {
    const body = this.opts.body({ offset, limit });
    if (this.revision) body.revision = this.revision;
    let answer: QueryAnswer;
    try {
      answer = await this.ask(body, signal);
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') this.opts.onError?.(err);
      throw err;
    }
    const id = answer.meta.kind === 'groups' ? answer.meta.groups_id : answer.meta.rows_id;
    if (this.listId === null) {
      this.listId = id;
      this.revision = answer.meta.revision ?? null;
      this.meta = answer.meta;
      this.known = answer.total;
      this.opts.onMeta?.(answer.meta, answer.total);
    } else if (id !== this.listId) {
      this.opts.onStale?.();
      throw new StaleList();
    } else this.known = answer.total;
    return answer.table;
  }

  private async ask(body: QueryBody, signal: AbortSignal): Promise<QueryAnswer> {
    try {
      return await this.opts.client.query(body, signal);
    } catch (err) {
      const handle = err instanceof ExploreError ? err.refusal.handle : undefined;
      if (
        err instanceof ExploreError &&
        err.status === 409 &&
        err.refusal.error === 'selection_unknown' &&
        handle &&
        this.opts.reupload &&
        (await this.opts.reupload(handle))
      ) {
        return this.opts.client.query(body, signal);
      }
      throw err;
    }
  }
}

/** A group's key as JSON: exact integers stay numbers where they can. */
export function keyJson(v: unknown): unknown {
  if (typeof v === 'bigint') return Number.isSafeInteger(Number(v)) ? Number(v) : v.toString();
  return v ?? null;
}

export interface GroupedOptions extends Omit<QuerySourceOptions, 'body'> {
  /** The query (with ``group_by``) for a window. */
  body(window: { offset: number; limit: number }, groupKey?: unknown): QueryBody;
  columns: ColumnSpec[];
  memberColumns?: ColumnSpec[];
}

/** Grouped display (§3.3.4): the groups, and each group's members as a
 *  query restricted to its key, a list of its own. */
export function groupedSource(opts: GroupedOptions): GroupSource {
  const groups = new QueryRowSource({ ...opts, body: (w) => opts.body(w) });
  return {
    groups,
    columns: opts.columns,
    keyOf: (r: RowView) => String(keyJson(r.get('key'))),
    sizeOf: (r: RowView) => Number(r.get('size') ?? 1),
    members: (r: RowView) => {
      const key = keyJson(r.get('key'));
      return {
        source: new QueryRowSource({
          client: opts.client,
          reupload: opts.reupload,
          onError: opts.onError,
          body: (w) => ({ ...opts.body(w, key), group_key: key }),
        }),
        columns: opts.memberColumns,
      };
    },
  };
}

export interface RunListOptions {
  /** `/api/transcriptome/sessions/{sid}/runs/{key}` */
  base: string;
  sort: string;
  descending: boolean;
  minReads: number;
  q: string;
  onRevision?(revision: string | null, total: number): void;
}

/** The run's own cluster list (`GET …/clusters`), one sort key. Its later
 *  pages ask for the revision its first page was of. */
export class RunListSource implements RowSource {
  private known = -1;
  revision: string | null = null;
  private first = true;

  constructor(private readonly opts: RunListOptions) {}

  total(): number {
    return this.known;
  }

  url(offset: number, limit: number): string {
    const params = new URLSearchParams({
      sort: this.opts.sort,
      descending: String(this.opts.descending),
      min_reads: String(Math.max(0, this.opts.minReads)),
      offset: String(offset),
      limit: String(limit),
    });
    if (this.opts.q) params.set('q', this.opts.q);
    if (!this.first && this.revision) params.set('revision', this.revision);
    return `${this.opts.base}/clusters?${params.toString()}`;
  }

  async fetch(offset: number, limit: number, signal: AbortSignal): Promise<Table> {
    const response = await fetch(this.url(offset, limit), { signal });
    if (!response.ok) throw new Error(`${response.status} ${await failureDetail(response)}`);
    const total = Number(response.headers.get('X-Total-Rows') ?? '0');
    if (this.first) {
      this.first = false;
      this.revision = response.headers.get('X-Atlas-Revision');
      this.opts.onRevision?.(this.revision, total);
    }
    this.known = total;
    return tableFromIPC(new Uint8Array(await response.arrayBuffer()));
  }
}
