// Explore's routes, from the client (docs/plans/explore-v2.md §3.3, §3.6):
// the catalogue, queries, selections and neighbourhoods of one run's atlas.
//
// A refusal is an ExploreError carrying the server's body (the filter's
// error position, the selection handle it no longer holds, …). The client
// keeps every selection's ids, so a query naming a handle the server has
// evicted (409 ``selection_unknown``) is answered by uploading those ids
// again and asking once more.

import { Schema, Table, tableFromArrays, tableFromIPC, tableToIPC } from 'apache-arrow';
import type {
  Catalogue,
  Neighbours,
  PageMeta,
  PageTableName,
  QueryBody,
  QueryMeta,
  RefreshDiff,
  Refusal,
  SelectionInfo,
} from './types';

export class ExploreError extends Error {
  constructor(
    readonly status: number,
    readonly refusal: Refusal,
  ) {
    super(refusal.error || `HTTP ${status}`);
    this.name = 'ExploreError';
  }
}

export interface QueryAnswer {
  table: Table;
  meta: QueryMeta;
  total: number;
}

/** A selection's ids as the client keeps them, and the server's account. */
export interface HeldSelection {
  info: SelectionInfo;
  ids: BigInt64Array;
}

/** Ids from a selection's Arrow answer, its description from the metadata. */
export function selectionOf(table: Table): HeldSelection & { extra: Record<string, unknown> } {
  const raw = table.schema.metadata.get('constellation.selection');
  const meta = raw ? (JSON.parse(raw) as Record<string, unknown>) : {};
  const col = table.getChild('cluster_id');
  const ids = new BigInt64Array(table.numRows);
  if (col) for (let i = 0; i < table.numRows; i += 1) ids[i] = BigInt(col.get(i) as bigint | number);
  const info: SelectionInfo = {
    selection: String(meta.selection ?? ''),
    population: String(meta.population ?? ''),
    count: Number(meta.count ?? ids.length),
    provenance: (meta.provenance as Record<string, unknown>) ?? {},
    revision: meta.revision as string | undefined,
  };
  return { info, ids, extra: meta };
}

async function refusalOf(response: Response): Promise<Refusal> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    return { error: `${response.status} ${response.statusText}` };
  }
  const detail = (body as { detail?: unknown })?.detail ?? body;
  if (typeof detail === 'string') return { error: detail };
  if (detail && typeof detail === 'object') {
    const d = detail as Record<string, unknown>;
    return { ...(d as unknown as Refusal), error: String(d.error ?? d.detail ?? JSON.stringify(d)) };
  }
  return { error: `${response.status}` };
}

export class ExploreClient {
  /** ``base``: `/api/transcriptome/sessions/{sid}/runs/{key}` */
  constructor(
    readonly base: string,
    private readonly fetchFn: typeof fetch = (...a) => fetch(...a),
  ) {}

  private async call(path: string, init: RequestInit = {}): Promise<Response> {
    const response = await this.fetchFn(`${this.base}${path}`, init);
    if (!response.ok) throw new ExploreError(response.status, await refusalOf(response));
    return response;
  }

  private async post(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
    return this.call(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
  }

  async catalogue(revision?: string | null, signal?: AbortSignal): Promise<Catalogue> {
    const q = revision ? `?revision=${encodeURIComponent(revision)}` : '';
    return (await this.call(`/columns${q}`, { signal })).json() as Promise<Catalogue>;
  }

  async query(body: QueryBody, signal?: AbortSignal): Promise<QueryAnswer> {
    const response = await this.post('/query', body, signal);
    const table = tableFromIPC(new Uint8Array(await response.arrayBuffer()));
    const raw = table.schema.metadata.get('constellation.query');
    const meta = (raw ? JSON.parse(raw) : {}) as QueryMeta;
    const total = Number(response.headers.get('X-Total-Rows') ?? meta.total ?? table.numRows);
    return { table, meta, total };
  }

  /** Resolve ``body`` on its revision and compute nothing
   *  (`/query/check`): its canonical form, or the refusal `/query` would
   *  give (an {@link ExploreError} naming the field). */
  async check(body: QueryBody, signal?: AbortSignal): Promise<{ query: Record<string, unknown>; revision: string; population: string }> {
    return (await this.post('/query/check', body, signal)).json();
  }

  /** Upload ids as a selection of ``population``; its handle is the digest. */
  async upload(
    ids: BigInt64Array,
    population: string,
    provenance?: Record<string, unknown>,
    revision?: string | null,
  ): Promise<SelectionInfo> {
    const t = tableFromArrays({ cluster_id: ids });
    const meta = JSON.stringify(provenance ? { population, provenance } : { population });
    const schema = new Schema(t.schema.fields, new Map([['constellation.selection', meta]]));
    const body = tableToIPC(new Table(schema, t.batches), 'stream') as Uint8Array<ArrayBuffer>;
    const q = revision ? `?revision=${encodeURIComponent(revision)}` : '';
    const response = await this.call(`/selections${q}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/vnd.apache.arrow.stream' },
      body,
    });
    return (await response.json()) as SelectionInfo;
  }

  private async selectionAnswer(response: Response) {
    return selectionOf(tableFromIPC(new Uint8Array(await response.arrayBuffer())));
  }

  /** A held selection's ids, by its handle. */
  async selection(digest: string) {
    return this.selectionAnswer(await this.call(`/selections/${encodeURIComponent(digest)}`));
  }

  /** A snapshot of a query's rows (or, with ``group_key``, a group's). */
  async fromQuery(body: QueryBody) {
    return this.selectionAnswer(await this.post('/selections/query', body));
  }

  async combine(op: 'union' | 'intersection' | 'difference', operands: string[]) {
    return this.selectionAnswer(await this.post('/selections/combine', { op, operands }));
  }

  /** The provenance query re-run beside the snapshot; nothing replaced. */
  async refresh(query: Record<string, unknown>, selection: string, revision?: string | null, fromRevision?: string | null) {
    const got = await this.selectionAnswer(
      await this.post('/selections/refresh', {
        query,
        selection,
        revision: revision ?? undefined,
        from_revision: fromRevision ?? undefined,
      }),
    );
    return { ...got, diff: (got.extra.diff ?? { by: null }) as RefreshDiff };
  }

  /** A selection of another revision mapped onto this one by consensus. */
  async reconcile(selection: string, fromRevision: string, revision?: string | null) {
    return this.selectionAnswer(
      await this.post('/selections/reconcile', { selection, from_revision: fromRevision, revision: revision ?? undefined }),
    );
  }

  /** Open a constellation page on a held selection (§3.7): every member
   *  aligned to the frame (its deepest cluster unless one is named). */
  async openPage(
    body: { selection: string; frame?: number | string | null; revision?: string | null },
    signal?: AbortSignal,
  ): Promise<PageMeta> {
    const sent: Record<string, unknown> = { selection: body.selection };
    if (body.frame !== undefined && body.frame !== null) sent.frame = body.frame;
    if (body.revision) sent.revision = body.revision;
    return (await this.post('/pages', sent, signal)).json() as Promise<PageMeta>;
  }

  /** One table of an opened page; a 404 ``page_unknown`` once let go. */
  async pageTable(page: string, table: PageTableName, signal?: AbortSignal): Promise<Table> {
    const response = await this.call(`/pages/${encodeURIComponent(page)}/${table}`, { signal });
    return tableFromIPC(new Uint8Array(await response.arrayBuffer()));
  }

  async neighbours(clusterId: number | string, revision?: string | null, limit = 50, signal?: AbortSignal): Promise<Neighbours> {
    const params = new URLSearchParams({ limit: String(limit) });
    if (revision) params.set('revision', revision);
    return (await this.call(`/clusters/${clusterId}/neighbours?${params}`, { signal })).json() as Promise<Neighbours>;
  }
}
