#!/usr/bin/env python
"""Regenerate the Arrow fixtures used by the viz frontend's renderer tests.

Runs the real track kernels against a small synthetic session and writes
their output to
``constellation/viz/frontend/src/modalities/genome/__fixtures__/data/``;
and the transcriptome browser's store-shaped support view (an atlas's
support tables for one cluster) to
``constellation/viz/frontend/src/modalities/transcriptome/__fixtures__/data/``.
The builders live in ``tests/_viz_frontend_fixtures.py`` and
``tests/_viz_tx_store_fixture.py`` so the drift guard
(``tests/test_viz_frontend_fixtures.py``) and this script share one
definition of the fixture data.

    python scripts/build-viz-frontend-fixtures.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from _viz_frontend_fixtures import FIXTURE_DIR, build_fixture_payloads  # noqa: E402
from _viz_tx_store_fixture import TX_FIXTURE_DIR, build_store_payloads  # noqa: E402


def _write(directory: Path, payloads: dict[str, bytes]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.iterdir():
        if stale.is_file() and stale.name not in payloads:
            stale.unlink()
            print(f"removed {stale.name}")
    for name, data in sorted(payloads.items()):
        (directory / name).write_bytes(data)
        print(f"wrote {name} ({len(data):,} bytes)")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        payloads = build_fixture_payloads(Path(tmp), mp)
    _write(FIXTURE_DIR, payloads)
    # The transcriptome browser's store-shaped support view.
    with tempfile.TemporaryDirectory() as tmp:
        _write(TX_FIXTURE_DIR, build_store_payloads(Path(tmp)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
