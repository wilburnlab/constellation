"""A saved session's view (docs/plans/explore-v2.md §3.11).

A view has two parts, serialized apart: the *durable* query state (the run,
revision and population, the query, the groupings, the selections, an open
cluster or page) and the *presentation* (column widths, encodings, the
workspace, pins, panels). The saved session holds them as ``[view]``:
``version`` (the view's own, an integer), and ``durable`` and
``presentation``, each one JSON string.

A selection of more than :data:`INLINE_MAX` ids is written to an immutable
sidecar beside the TOML, ``<slug>.<generation>.<digest16>.sel.parquet``,
named here and nowhere else. Its record, in the selection's durable entry,
gives the file, the generation it was written at, its SHA-256, its schema
and its count. A smaller selection keeps its ids in the JSON.

Nothing here knows what a selection means. The modality that saves a view
gives each selection its ids; this module only stores and checks them.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path
from typing import Any

#: The version of the view written here. A view of any other is refused
#: on reading (the sources still open) and kept as it is on a rewrite.
VIEW_VERSION = 1
#: A selection of more ids than this goes to a sidecar.
INLINE_MAX = 5000
#: What a sidecar holds: one column of ids.
SIDECAR_SCHEMA = "cluster_id:int64"
#: A presentation, and a durable state without its ids, at most this much JSON.
MAX_PRESENTATION = 256 * 1024
MAX_DURABLE = 1024 * 1024

_DIGEST16 = re.compile(r"[0-9a-f]{16}")


class ViewError(ValueError):
    """A view that cannot be saved as given, or a sidecar that cannot be
    trusted."""


def sidecar_pattern(slug: str) -> re.Pattern:
    """The names of ``slug``'s sidecars, and of their temporary files: the
    only files a save or a delete may remove beside the TOML."""
    return re.compile(
        rf"{re.escape(slug)}\.\d+\.[0-9a-f]{{16}}\.sel\.parquet(?:\.tmp-[0-9a-f]+)?"
    )


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platforms without directory fds
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover
        pass
    finally:
        os.close(fd)


def _sha256(path: Path) -> str:
    from constellation.core.stages import file_sha256

    return file_sha256(path)


def write_sidecar(root: Path, slug: str, generation: int, digest: str, ids) -> dict:
    """Write ``ids`` to a new sidecar (temporary name, fsync, rename) and
    return its record."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    d16 = str(digest)[:16].lower()
    if not _DIGEST16.fullmatch(d16):
        raise ViewError(f"selection handle {digest!r} is not hexadecimal")
    name = f"{slug}.{int(generation)}.{d16}.sel.parquet"
    final = root / name
    tmp = root / f"{name}.tmp-{secrets.token_hex(4)}"
    arr = np.ascontiguousarray(np.asarray(ids, dtype=np.int64))
    pq.write_table(pa.table({"cluster_id": pa.array(arr, pa.int64())}), tmp)
    with open(tmp, "rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    _fsync_dir(root)
    return {
        "file": name,
        "generation": int(generation),
        "sha256": _sha256(final),
        "schema": SIDECAR_SCHEMA,
        "count": int(arr.size),
    }


def read_sidecar(root: Path, record: dict):
    """A sidecar's ids, checked against its record; :class:`ViewError`
    naming the file when it is missing, altered or of another count."""
    import numpy as np
    import pyarrow.parquet as pq

    name = str(record.get("file") or "")
    if "/" in name or "\\" in name or name.startswith("."):
        raise ViewError(f"sidecar {name!r} is not a file name")
    path = root / name
    if not path.is_file():
        raise ViewError(f"sidecar {name} is missing")
    if record.get("schema") != SIDECAR_SCHEMA:
        raise ViewError(f"sidecar {name} is of schema {record.get('schema')!r}, not {SIDECAR_SCHEMA}")
    got = _sha256(path)
    if got != record.get("sha256"):
        raise ViewError(f"sidecar {name} has SHA-256 {got}, not the {record.get('sha256')} recorded")
    table = pq.read_table(path)
    if table.schema.names != ["cluster_id"]:
        raise ViewError(f"sidecar {name} holds {table.schema.names}, not cluster_id")
    ids = table.column("cluster_id").to_numpy().astype(np.int64, copy=False)
    if int(ids.size) != int(record.get("count", -1)):
        raise ViewError(f"sidecar {name} holds {ids.size} ids, not the {record.get('count')} recorded")
    return ids


def _ids_of(sel: dict):
    import numpy as np

    raw = sel.get("ids")
    if raw is None:
        return None
    try:
        return np.asarray([int(x) for x in raw] if isinstance(raw, list) else raw, dtype=np.int64)
    except (TypeError, ValueError):
        raise ViewError(f"selection {sel.get('name')!r}: its ids are not integers") from None


def encode_view(
    view: dict,
    *,
    root: Path,
    slug: str,
    generation: int,
    previous: dict[str, dict] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """``[view]``'s three keys for ``view`` (``{version, durable,
    presentation}``, every selection with its ``ids``), writing the
    sidecars it needs. A sidecar the previous generation wrote for the same
    handle, still intact, is named again rather than written again.

    Returns the keys and the sidecar files they name."""
    if not isinstance(view, dict):
        raise ViewError("a view is a JSON object")
    version = view.get("version")
    if version != VIEW_VERSION:
        raise ViewError(f"this constellation writes views of version {VIEW_VERSION}, not {version!r}")
    durable = view.get("durable")
    presentation = view.get("presentation") or {}
    if not isinstance(durable, dict) or not isinstance(presentation, dict):
        raise ViewError("a view's durable and presentation parts are JSON objects")
    pres_text = json.dumps(presentation, sort_keys=True)
    if len(pres_text) > MAX_PRESENTATION:
        raise ViewError(f"a view's presentation is at most {MAX_PRESENTATION} bytes of JSON")
    out = dict(durable)
    sels: list[dict] = []
    names: list[str] = []
    for raw in durable.get("selections") or []:
        if not isinstance(raw, dict):
            raise ViewError("a view's selections are JSON objects")
        sel = {k: v for k, v in raw.items() if k not in ("ids", "sidecar")}
        ids = _ids_of(raw)
        if ids is None:
            raise ViewError(f"selection {raw.get('name')!r} has no ids to keep")
        if ids.size > INLINE_MAX:
            digest = str(raw.get("digest") or "")
            old = (previous or {}).get(digest)
            record = None
            if old is not None:
                try:
                    read_sidecar(root, old)
                    record = dict(old)
                except ViewError:
                    record = None
            if record is None or record.get("count") != int(ids.size):
                record = write_sidecar(root, slug, generation, digest, ids)
            sel["sidecar"] = record
            names.append(record["file"])
        else:
            sel["ids"] = [int(x) for x in ids]
        sels.append(sel)
    if "selections" in durable:
        out["selections"] = sels
    without_ids = {**out, "selections": [{k: v for k, v in s.items() if k != "ids"} for s in sels]}
    if len(json.dumps(without_ids)) > MAX_DURABLE:
        raise ViewError(f"a view's durable state is at most {MAX_DURABLE} bytes of JSON, ids aside")
    keys = {
        "version": VIEW_VERSION,
        "durable": json.dumps(out, sort_keys=True),
        "presentation": pres_text,
    }
    return keys, names


def decode_view(raw: Any) -> tuple[dict | None, str | None]:
    """``[view]`` as written → (the view, or None; why it is refused).

    A view of another version, or one whose JSON does not parse, is refused
    with a reason; the caller keeps the raw table so a rewrite never drops
    it."""
    if not isinstance(raw, dict):
        return None, "the view is not a table"
    version = raw.get("version")
    if version != VIEW_VERSION:
        return None, (
            f"the view is of version {version!r}; this constellation reads version {VIEW_VERSION}. "
            "The sources open; the view is kept as it is"
        )
    try:
        durable = json.loads(raw.get("durable") or "{}")
        presentation = json.loads(raw.get("presentation") or "{}")
    except (TypeError, ValueError) as exc:
        return None, f"the view's JSON does not parse ({exc}); it is kept as it is"
    if not isinstance(durable, dict) or not isinstance(presentation, dict):
        return None, "the view's parts are not JSON objects; it is kept as it is"
    return {"version": VIEW_VERSION, "durable": durable, "presentation": presentation}, None


def sidecar_records(view: dict | None) -> dict[str, dict]:
    """The sidecar records of a decoded view, by selection handle."""
    out: dict[str, dict] = {}
    for sel in ((view or {}).get("durable") or {}).get("selections") or []:
        if isinstance(sel, dict) and isinstance(sel.get("sidecar"), dict):
            out[str(sel.get("digest") or "")] = sel["sidecar"]
    return out


def load_view(view: dict, root: Path) -> tuple[dict, list[dict]]:
    """A decoded view with every selection's ``ids`` (from the JSON or its
    sidecar). A selection whose sidecar fails its checks is left out and
    listed as damaged, with why."""
    durable = dict(view.get("durable") or {})
    sels: list[dict] = []
    damaged: list[dict] = []
    for sel in durable.get("selections") or []:
        if not isinstance(sel, dict):
            continue
        sel = dict(sel)
        record = sel.pop("sidecar", None)
        if isinstance(record, dict):
            try:
                sel["ids"] = read_sidecar(root, record)
            except ViewError as exc:
                damaged.append({"name": sel.get("name"), "file": record.get("file"), "error": str(exc)})
                continue
        else:
            try:
                ids = _ids_of(sel)
            except ViewError as exc:
                damaged.append({"name": sel.get("name"), "file": None, "error": str(exc)})
                continue
            sel["ids"] = ids if ids is not None else _ids_of({"ids": []})
        sels.append(sel)
    if "selections" in durable:
        durable["selections"] = sels
    return {**view, "durable": durable}, damaged


__all__ = [
    "INLINE_MAX",
    "SIDECAR_SCHEMA",
    "VIEW_VERSION",
    "ViewError",
    "decode_view",
    "encode_view",
    "load_view",
    "read_sidecar",
    "sidecar_pattern",
    "sidecar_records",
    "write_sidecar",
]
