"""Drift guard for the frontend's Arrow fixtures.

``constellation/viz/frontend/src/modalities/genome/__fixtures__/data/`` holds kernel
output that the vitest renderer snapshots are drawn from, and
``.../transcriptome/__fixtures__/data/`` an atlas's support view of one
cluster as the server sends it. This test
rebuilds those payloads from the live kernels and compares them with the
committed files, so a kernel change that alters the wire shape cannot
leave the frontend tests passing against a stale format.

On failure, run ``python scripts/build-viz-frontend-fixtures.py`` and
commit the result together with the renderer snapshot updates it causes.
"""

from __future__ import annotations

import json
from pathlib import Path

from _viz_frontend_fixtures import FIXTURE_DIR, build_fixture_payloads, decode
from _viz_tx_store_fixture import TX_FIXTURE_DIR, build_store_payloads


_REGEN = "run `python scripts/build-viz-frontend-fixtures.py` and commit the result"


def test_frontend_fixtures_match_kernels(tmp_path: Path, monkeypatch) -> None:
    payloads = build_fixture_payloads(tmp_path, monkeypatch)

    committed = {p.name for p in FIXTURE_DIR.iterdir() if p.is_file()}
    assert committed == set(payloads), f"fixture file set drifted — {_REGEN}"

    for name, data in payloads.items():
        on_disk = (FIXTURE_DIR / name).read_bytes()
        if name.endswith(".arrow"):
            want, got = decode(on_disk), decode(data)
            assert got.schema.equals(want.schema, check_metadata=True), (
                f"{name}: wire schema drifted — {_REGEN}"
            )
            assert got.equals(want), f"{name}: kernel output drifted — {_REGEN}"
        else:
            assert json.loads(data) == json.loads(on_disk), (
                f"{name}: kernel metadata drifted — {_REGEN}"
            )


def test_the_transcriptome_store_fixture_matches_the_reader(tmp_path: Path) -> None:
    """The browser's store-shaped wire is what ``atlas_support_tables``
    sends: a change to the store's wire must reach the vitest suite."""
    payloads = build_store_payloads(tmp_path)
    committed = {p.name for p in TX_FIXTURE_DIR.iterdir() if p.is_file()}
    assert committed == set(payloads), f"fixture file set drifted — {_REGEN}"
    for name, data in payloads.items():
        on_disk = (TX_FIXTURE_DIR / name).read_bytes()
        if name.endswith(".arrow"):
            want, got = decode(on_disk), decode(data)
            assert got.schema.equals(want.schema, check_metadata=True), (
                f"{name}: wire schema drifted — {_REGEN}"
            )
            assert got.equals(want), f"{name}: store output drifted — {_REGEN}"
        else:
            assert json.loads(data) == json.loads(on_disk), (
                f"{name}: store summary drifted — {_REGEN}"
            )
