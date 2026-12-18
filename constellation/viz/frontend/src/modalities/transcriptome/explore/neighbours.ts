// One cluster's neighbourhood in every layer (docs/plans/explore-v2.md
// §3.5), for the detail panel: a relation layer's edges, heaviest first,
// with their direction; an equivalence layer's class and its members. A
// neighbour is a link that opens it.

import type { Neighbours } from './types';

const ARROW: Record<string, string> = { out: '→', in: '←', both: '↔', member: '' };

export function renderNeighbours(n: Neighbours, open: (clusterId: number) => void, shown = 8): HTMLDivElement {
  const box = document.createElement('div');
  box.className = 'xp-neighbours';
  // the wire is a list of layer records (an object by name was never sent:
  // Codex, 2026-12-17, the detail showed 0, 1, … for the layers' names)
  const layers = Array.isArray(n.layers) ? [...n.layers].sort((a, b) => a.layer.localeCompare(b.layer)) : [];
  if (!layers.length) {
    box.textContent = 'this revision holds no layers';
    return box;
  }
  for (const layer of layers) {
    const name = layer.layer;
    const row = document.createElement('div');
    row.className = 'xp-nb-layer';
    row.dataset.layer = name;
    const label = document.createElement('span');
    label.className = 'xp-nb-name';
    const edges = layer.family === 'equivalence' ? (layer.members ?? []) : (layer.edges ?? []);
    label.textContent =
      layer.family === 'equivalence'
        ? `${name} (${layer.total.toLocaleString('en-US')} in its class${layer.class !== null && layer.class !== undefined ? `, by ${layer.class}` : ''}):`
        : `${name} (${layer.total.toLocaleString('en-US')}):`;
    row.appendChild(label);
    if (!layer.total) row.append('—');
    for (const e of edges.slice(0, shown)) {
      const id = Number(e.cluster_id);
      const a = document.createElement('span');
      a.className = 'xp-nb-link';
      a.dataset.cluster = String(e.cluster_id);
      a.textContent = `${ARROW[e.direction ?? ''] ?? ''}${e.cluster_id}`;
      const attrs = e.attrs ? Object.entries(e.attrs).map(([k, v]) => `${k} ${v}`) : [];
      a.title = [e.weight !== null && e.weight !== undefined ? `weight ${e.weight}` : '', ...attrs].filter(Boolean).join('\n');
      if (Number.isSafeInteger(id)) a.addEventListener('click', () => open(id));
      row.appendChild(a);
    }
    if (edges.length > shown || layer.truncated) row.append(`… ${(layer.total - Math.min(shown, edges.length)).toLocaleString('en-US')} more`);
    box.appendChild(row);
  }
  return box;
}
