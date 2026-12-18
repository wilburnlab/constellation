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


def _prepare_selection(sel: Any, where: str) -> dict:
    """One selection of a view being saved, with its ``ids``: those it was
    sent, checked against its handle, or those held under the handle."""
    import numpy as np

    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import (
        DIGEST,
        SelectionError,
        held,
        membership_digest,
    )

    if not isinstance(sel, dict):
        raise SelectionError("a selection is a JSON object", where)
    name, digest, population = sel.get("name"), sel.get("digest"), sel.get("population")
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
            raise SelectionError(f"the ids of {name} do not give its handle {digest}", f"{where}.ids")
    else:
        with BUDGET.lease() as lease:
            got = held(BUDGET, digest, lease, field=f"{where}.digest")
            if got.population != population:
                raise SelectionError(
                    f"{name} is held as of population {got.population}, not {population}",
                    f"{where}.population",
                )
            ids = np.array(got.ids, copy=True)
    return {**sel, "ids": ids, "count": int(ids.size)}


def prepare_view(view: dict) -> dict:
    """``view`` with every selection's ``ids``, and those of its page's
    members; ``ValueError`` (a ``SelectionError`` with its own status) when
    one cannot be kept."""
    from constellation.viz.explore.selections import SELECTION_NAME, SelectionError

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
        name = sel.get("name") if isinstance(sel, dict) else None
        if isinstance(sel, dict):
            if not isinstance(name, str) or not SELECTION_NAME.fullmatch(name):
                raise SelectionError(f"{name!r} is no selection name", f"{where}.name")
            if name in seen:
                raise SelectionError(f"two selections are named {name}", f"{where}.name")
            seen.add(name)
        out.append(_prepare_selection(sel, where))
    if "selections" in durable:
        durable["selections"] = out
    page = durable.get("page")
    if page is not None:
        # The open page (§3.11): its members, the frame among them.
        if not isinstance(page, dict):
            raise SelectionError("a view's page is a JSON object", "view.durable.page")
        members = _prepare_selection(page.get("members"), "view.durable.page.members")
        try:
            frame = int(page.get("frame"))
        except (TypeError, ValueError):
            raise SelectionError("a page names its frame", "view.durable.page.frame") from None
        if frame not in set(int(x) for x in members["ids"]):
            raise SelectionError(
                f"the page's frame {frame} is not among its members", "view.durable.page.frame"
            )
        from constellation.viz.modalities.transcriptome.pages import MAX_PAGE_MEMBERS

        if members["count"] > MAX_PAGE_MEMBERS:
            raise SelectionError(
                f"a page holds at most {MAX_PAGE_MEMBERS} members, not {members['count']}",
                "view.durable.page.members",
            )
        # At most a page's members: kept in the view's JSON, never a sidecar.
        members["ids"] = [int(x) for x in members["ids"]]
        durable["page"] = {**page, "frame": frame, "members": members}
    return {**view, "durable": durable}


def _present_selection(sel: dict) -> tuple[dict | None, str | None]:
    """A selection read back, held again under its handle, as the client is
    sent it; or why it cannot be."""
    from constellation.viz.explore.budget import BUDGET
    from constellation.viz.explore.selections import Selection, SelectionError, hold

    ids = sel.get("ids")
    base = {k: v for k, v in sel.items() if k != "ids"}
    try:
        made = Selection.make(ids, str(sel.get("population") or ""), sel.get("provenance") or {})
    except SelectionError as exc:
        return None, str(exc)
    if made.digest != sel.get("digest"):
        return None, f"its ids give handle {made.digest}, not the {sel.get('digest')} recorded"
    hold(BUDGET, made)
    base["count"] = made.count
    base["ids"] = [_json_id(int(x)) for x in made.ids] if made.count <= SEND_IDS_MAX else None
    return base, None


def present_view(view: dict, damaged: list) -> dict:
    """A view read back (each selection with its ``ids``) as the client is
    sent it. A selection whose ids no longer give its handle is moved to
    ``damaged``; so is a page whose members do not (and the page is
    dropped)."""
    durable = dict(view.get("durable") or {})
    sent: list[dict[str, Any]] = []
    for sel in durable.get("selections") or []:
        got, error = _present_selection(sel)
        if got is None:
            damaged.append({"name": sel.get("name"), "file": None, "error": error})
        else:
            sent.append(got)
    if "selections" in durable:
        durable["selections"] = sent
    page = durable.get("page")
    if isinstance(page, dict) and isinstance(page.get("members"), dict):
        got, error = _present_selection(page["members"])
        if got is None:
            damaged.append({"name": "page", "file": None, "error": f"the page's members: {error}"})
            durable["page"] = None
        else:
            durable["page"] = {**page, "members": got}
    return {**view, "durable": durable}


__all__ = ["SEND_IDS_MAX", "prepare_view", "present_view"]
