// Test-only: what `GET …/clusters/{id}/neighbours` answers on the synthetic
// atlas (tests/_viz_tx_store_fixture.py's build_neighbours_payload, through
// the real route; regenerate with scripts/build-viz-frontend-fixtures.py,
// which a drift test holds). Cluster 21 sits in a directed chain and an
// equivalence class; 19's attributes hold an id past 2^53.

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Neighbours } from '../explore/types';

const DATA_DIR = join(dirname(fileURLToPath(import.meta.url)), 'data');

export function neighboursOf(clusterId: 19 | 21): Neighbours {
  const all = JSON.parse(readFileSync(join(DATA_DIR, 'neighbours.json'), 'utf8')) as Record<string, Neighbours>;
  return all[String(clusterId)];
}
