// Test-only: an atlas's support view of one cluster as the server sends it
// (`atlas_support_tables`, wire v2), made by the Python reader itself
// (tests/_viz_tx_store_fixture.py; regenerate with
// scripts/build-viz-frontend-fixtures.py, which a drift test holds).
//
// Cluster 7 of the hand-built store: an N in its consensus; IUPAC, N, lower
// case and gap departures; interior insertions, both clips and an unplaced
// read's whole window (`large_binary`); and nine reads, one per placement
// and role:
//   0 placed · 1 extent not judged · 2 under-placed, absorbed ·
//   3 extent refused · 4 extent not judged, folded · 5 below its floor
//   (0.96996 < 0.97) · 6 extent not judged, no window start · 7 placed ·
//   8 unplaced, absorbed.

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Table, tableFromIPC } from 'apache-arrow';
import type { SupportMeta } from '../types';

const DATA_DIR = join(dirname(fileURLToPath(import.meta.url)), 'data');

/** The raw Arrow IPC bytes of one of the six tables. */
export function storeTableBytes(name: string): Uint8Array {
  return new Uint8Array(readFileSync(join(DATA_DIR, `store_${name}.arrow`)));
}

export function storeTables(): Record<string, Table> {
  const out: Record<string, Table> = {};
  for (const name of ['reads', 'departures', 'insertions', 'columns', 'arcs', 'differences']) {
    out[name] = tableFromIPC(storeTableBytes(name));
  }
  return out;
}

export function storeMeta(): SupportMeta {
  return JSON.parse(readFileSync(join(DATA_DIR, 'store_meta.json'), 'utf-8')) as SupportMeta;
}

export const STORE_CLUSTER = 7;
export const STORE_REVISION = '20261207T000000Z-fixture';
