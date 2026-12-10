"""Shared stdlib-HTTP helpers for catalog fetchers.

Matches the conventions established in
``constellation.sequencing.reference.fetch`` — ``urllib.request``,
no third-party deps, transparent gzip decoding via ``.gz`` suffix
sniffing.
"""

from __future__ import annotations

import gzip
import urllib.request

from constellation import __version__ as _CONSTELLATION_VERSION


_USER_AGENT = f"constellation/{_CONSTELLATION_VERSION}"


def http_get_bytes(url: str, *, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
    if url.endswith(".gz") or url.endswith(".gzip"):
        return gzip.decompress(body)
    return body


def http_get_text(url: str, *, timeout: int = 120, encoding: str = "utf-8") -> str:
    return http_get_bytes(url, timeout=timeout).decode(encoding, errors="replace")


def http_download(url: str, dest, *, timeout: int = 600, chunk: int = 1 << 20) -> tuple[int, str]:
    """Stream ``url`` to ``dest`` as served (no decompression), fsynced.
    Returns (bytes written, their SHA-256). ``dest`` must not exist."""
    import hashlib
    import os
    from pathlib import Path

    dest = Path(dest)
    h = hashlib.sha256()
    n = 0
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("xb") as out:
        expected = resp.headers.get("Content-Length")
        for block in iter(lambda: resp.read(chunk), b""):
            out.write(block)
            h.update(block)
            n += len(block)
        out.flush()
        os.fsync(out.fileno())
    if expected is not None and int(expected) != n:
        raise OSError(f"{url}: {n} bytes received of {expected}")
    return n, h.hexdigest()


__all__ = ["http_download", "http_get_bytes", "http_get_text"]
