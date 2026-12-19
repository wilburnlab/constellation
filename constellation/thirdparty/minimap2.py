"""minimap2 (long-read aligner): ToolSpec registration and identity.

Installed from bioconda (``environment.yml``; CI installs it with samtools).
Resolved like every tool (``$CONSTELLATION_MINIMAP2_HOME`` → ``third_party/``
→ the interpreter's ``bin/`` → ``$PATH``); ``constellation doctor`` reports
an install older than :data:`MINIMUM_VERSION` as too old.

:func:`minimap2_identity` names the binary an index was built with: its
version and the SHA-256 of the file, both in a derived index's key
(``sequencing.reference.derived``), so a different build of one version still
builds its own index.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from constellation.thirdparty.registry import ToolSpec, register

#: The version the splice mapping and the one-part index behaviour were
#: checked against (``tests/test_minimap2_index_parts.py`` pins the latter).
MINIMAP2_VERSION = "2.31"
#: The oldest version accepted. Constellation has not been run on earlier ones.
MINIMUM_VERSION = "2.28"


def _probe_version(path: Path) -> str | None:
    """``minimap2 --version`` prints ``"2.31-r1302"``."""
    try:
        result = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (result.stdout or "") + (result.stderr or "")
    m = re.search(r"(\d+\.\d+(?:\.\d+)?)", output)
    return m.group(1) if m else None


register(
    ToolSpec(
        name="minimap2",
        env_var="CONSTELLATION_MINIMAP2_HOME",
        artifact=("bin/minimap2", "minimap2"),
        path_bin="minimap2",
        install_script=None,  # bioconda only: `conda install -c bioconda minimap2`
        version_probe=_probe_version,
        min_version=MINIMUM_VERSION,
    )
)


@dataclass(frozen=True)
class Minimap2Identity:
    path: Path
    version: str | None
    sha256: str


@lru_cache(maxsize=8)
def _identity_of(path: str, size: int, mtime_ns: int) -> Minimap2Identity:
    from constellation.core.stages import file_sha256

    p = Path(path)
    return Minimap2Identity(p, _probe_version(p), file_sha256(p))


def minimap2_identity() -> Minimap2Identity:
    """The resolved minimap2: its path (links followed), version and SHA-256.

    Raises ``FileNotFoundError`` with an install hint when there is none, and
    ``RuntimeError`` when it is older than :data:`MINIMUM_VERSION`."""
    from constellation.thirdparty.registry import ToolNotFoundError, find, meets_min_version

    try:
        handle = find("minimap2")
    except ToolNotFoundError as exc:
        raise FileNotFoundError(
            "minimap2 not found; install it with `conda install -c bioconda minimap2 samtools`"
        ) from exc
    if not meets_min_version(handle):
        raise RuntimeError(
            f"minimap2 at {handle.path} is version {handle.version}; "
            f"Constellation needs {MINIMUM_VERSION} or later"
        )
    real = Path(handle.path).resolve()
    st = real.stat()
    return _identity_of(str(real), st.st_size, st.st_mtime_ns)


__all__ = ["MINIMAP2_VERSION", "MINIMUM_VERSION", "Minimap2Identity", "minimap2_identity"]
