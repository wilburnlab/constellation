"""The transcriptome browser's saved views (docs/plans/explore-v2.md §3.11).

``prepare_view`` gives each selection of a view being saved its ids: those
it was sent, checked against its handle, or those the server holds under
the handle (a 409 ``selection_unknown`` when it holds none, so the client
uploads them and saves again). ``present_view`` takes a view read back with
its ids, holds each selection again under its handle so the client can
name it at once, and sends a large selection without its ids (the client
reads them from ``…/selections/{digest}``).

Imported when the modality registers, so nothing here may need the
``[viz]`` extras at import time.
"""

from __future__ import annotations

from typing import Any

#: Ids sent with a selection in a view read back; more are read by handle.
SEND_IDS_MAX = 5000
#: The largest integer a JSON client reads exactly.
_SAFE = 2**53 - 1


def _json_id(x: int) -> int | str:
    return int(x) if -_SAFE <= x <= _SAFE else str(int(x))


def prepare_view(view: dict) -> dict:
    """``view`` with every selection's ``ids``; ``ValueError`` (a
    ``SelectionError`` with its own status) when one cannot be kept."""
    import numpy as np

    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import (
        DIGEST,
        SELECTION_NAME,
        SelectionError,
        held,
        membership_digest,
    )

    if not isinstance(view, dict) or not isinstance(view.get("durable"), dict):
        raise ValueError("a view is {version, durable, presentation}")
    durable = dict(view["durable"])
    raw = durable.get("selections") or []
    if not isinstance(raw, list):
        raise ValueError("a view's selections are a list")
    seen: set[str] = set()
    out: list[dict] = []
    for k, sel in enumerate(raw):
        where = f"view.durable.selections[{k}]"
        if not isinstance(sel, dict):
            raise SelectionError("a selection is a JSON object", where)
        name, digest, population = sel.get("name"), sel.get("digest"), sel.get("population")
        if not isinstance(name, str) or not SELECTION_NAME.fullmatch(name):
            raise SelectionError(f"{name!r} is no selection name", f"{where}.name")
        if name in seen:
            raise SelectionError(f"two selections are named {name}", f"{where}.name")
        seen.add(name)
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise SelectionError(f"{digest!r} is no selection handle", f"{where}.digest")
        if not isinstance(population, str) or not population:
            raise SelectionError("a selection names its population", f"{where}.population")
        if sel.get("ids") is not None:
            try:
                ids = np.unique(np.asarray([int(x) for x in sel["ids"]], dtype=np.int64))
            except (TypeError, ValueError):
                raise SelectionError("a selection's ids are integers", f"{where}.ids") from None
            if membership_digest(ids, population) != digest:
                raise SelectionError(
                    f"the ids of {name} do not give its handle {digest}", f"{where}.ids"
                )
        else:
            with BUDGET.lease() as lease:
                got = held(BUDGET, digest, lease, field=f"{where}.digest")
                if got.population != population:
                    raise SelectionError(
                        f"{name} is held as of population {got.population}, not {population}",
                        f"{where}.population",
                    )
                ids = np.array(got.ids, copy=True)
        out.append({**sel, "ids": ids, "count": int(ids.size)})
    if "selections" in durable:
        durable["selections"] = out
    return {**view, "durable": durable}


def present_view(view: dict, damaged: list) -> dict:
    """A view read back (each selection with its ``ids``) as the client is
    sent it. A selection whose ids no longer give its handle is moved to
    ``damaged``."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import Selection, SelectionError, hold

    durable = dict(view.get("durable") or {})
    sent: list[dict[str, Any]] = []
    for sel in durable.get("selections") or []:
        ids = sel.get("ids")
        base = {k: v for k, v in sel.items() if k != "ids"}
        try:
            made = Selection.make(ids, str(sel.get("population") or ""), sel.get("provenance") or {})
        except SelectionError as exc:
            damaged.append({"name": sel.get("name"), "file": None, "error": str(exc)})
            continue
        if made.digest != sel.get("digest"):
            damaged.append({
                "name": sel.get("name"),
                "file": None,
                "error": f"its ids give handle {made.digest}, not the {sel.get('digest')} recorded",
            })
            continue
        hold(BUDGET, made)
        base["count"] = made.count
        base["ids"] = [_json_id(int(x)) for x in made.ids] if made.count <= SEND_IDS_MAX else None
        sent.append(base)
    if "selections" in durable:
        durable["selections"] = sent
    return {**view, "durable": durable}


__all__ = ["SEND_IDS_MAX", "prepare_view", "present_view"]
