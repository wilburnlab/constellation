"""Predictions put onto a library, property by property.

``predict_onto(library, {property: predictor}, collision_energy=...)``:

1. **Requests.** ``build_requests``: each precursor's unlabelled peptide
   and charge, asked once (``prediction.requests``).
2. **Checks before anything runs.** Every predictor says which requests
   it cannot take (``Predictor.check``). A precursor any of them refuses
   is dropped, by itself: target or decoy, each precursor is judged on
   its own prediction by the same rule (PI, 2026-11-07). False-discovery
   rates are estimated against a decoy population, not target by target,
   so a target is not lost because its decoy was refused, and a decoy
   with no target in the library is judged like any other (until then a
   target and its decoys at one charge were kept or dropped together,
   and a decoy was judged only through its target). Each drop is counted
   by property and reason, and by targets and decoys.
   With ``min_charge_probability``, the charge-state predictor runs
   first and a precursor whose charge it makes less likely than that is
   refused the same way (``below_min_charge_probability``).
3. **Predictions**, in chunks of requests in canonical order; with
   ``fragments_sink`` each chunk's fragments go to it (a file being
   written) rather than into the result.
4. **One library**: the source library (its decoys' provenance, spans,
   modification provenance) less the dropped precursors, with each
   predicted value put on the precursors that asked it: ``rt_predicted``
   (seconds on the predictor's scale, recorded), ``ccs_predicted`` (Å²),
   ``charge_probability``, and the fragments (``prediction.assemble``) in
   place of the source's. A value a predictor did not give (NaN) leaves
   the source's. The library's metadata records which predictor made each
   property, the collision energy per charge, the retention-time scale and
   the counts, and what the fragment model covers (ion types, charges,
   ion numbers, intensity floor: ``x.massspec.prediction.fragment_coverage``,
   so an ion it covers and left out is known to be predicted below its
   floor, not unmodelled) (``x.massspec.prediction.*``); a property not
   predicted here keeps the record of whatever predicted it before.

Deuterium shifts retention time and no model here knows it; such a
peptide is predicted as its light form (a caveat the report carries when
labels were removed).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.library.library import Library
from constellation.massspec.library.prediction.assemble import Ladders, fragment_table, reported_mz_error_ppm
from constellation.massspec.library.prediction.base import (
    PROPERTIES,
    FragmentArrays,
    Predictor,
    Property,
    ValueArray,
    sites_key,
)
from constellation.massspec.library.prediction.collision_energy import CollisionEnergy
from constellation.massspec.library.prediction.requests import RequestPlan, build_requests
from constellation.massspec.library.schemas import LIBRARY_FRAGMENT_TABLE

__all__ = ["DEFAULT_CHUNK", "PredictionRefused", "PredictionReport", "predict_onto"]

#: Requests predicted at a time: bounds the memory of a chunk's model
#: outputs and fragments, not the result.
DEFAULT_CHUNK = 100_000
#: Library precursor columns each value property fills.
_COLUMN = {"retention_time": "rt_predicted", "ccs": "ccs_predicted", "charge_state": "charge_probability"}
_EXAMPLES = 5


@dataclass(frozen=True)
class PredictionReport:
    """What a prediction did: counts, drops by reason, the models and
    settings. ``to_dict()`` is what the library's metadata and a run's
    manifest record."""

    precursors: int
    precursors_kept: int
    requests: int
    requests_predicted: int
    fragments: int
    refused: dict[str, dict[str, int]]
    examples: dict[str, dict[str, list[str]]]
    dropped_targets: int
    dropped_decoys: int
    labelled_peptides: int
    predictors: dict[str, dict[str, Any]]
    collision_energy: dict[str, Any] | None
    rt_scale: str | None
    #: The worst disagreement between the m/z a backend reported and the
    #: peptide sent (None when the backend reports none).
    max_reported_mz_error_ppm: float | None = None
    caveats: list[str] = field(default_factory=list)
    #: Predicted fragments left out because they sit on a bond a residue
    #: loss leaves without a fragment (``[UNIMOD:765]-MPEPTIDEK``'s b1, the
    #: methionine's; the sixth Claude review of §2, boundaries F1).
    fragments_on_dead_bonds: int = 0

    @property
    def dropped(self) -> int:
        return self.precursors - self.precursors_kept

    def to_dict(self) -> dict[str, Any]:
        return {
            "precursors": self.precursors,
            "precursors_kept": self.precursors_kept,
            "dropped": self.dropped,
            "dropped_targets": self.dropped_targets,
            "dropped_decoys": self.dropped_decoys,
            "requests": self.requests,
            "requests_predicted": self.requests_predicted,
            "fragments": self.fragments,
            "refused": self.refused,
            "examples": self.examples,
            "labelled_peptides": self.labelled_peptides,
            "predictors": self.predictors,
            "collision_energy": self.collision_energy,
            "rt_scale": self.rt_scale,
            "max_reported_mz_error_ppm": self.max_reported_mz_error_ppm,
            "fragments_on_dead_bonds": self.fragments_on_dead_bonds,
            "caveats": list(self.caveats),
        }


class PredictionRefused(ValueError):
    """Precursors a predictor cannot take, under ``strict``."""

    def __init__(self, refused: dict[str, dict[str, int]], examples: dict[str, dict[str, list[str]]]) -> None:
        self.refused = refused
        self.examples = examples
        lines = [
            f"{prop} ({reason}): {n} precursor(s), e.g. {'; '.join(examples.get(prop, {}).get(reason, [])[:3])}"
            for prop, reasons in refused.items()
            for reason, n in reasons.items()
        ]
        super().__init__("precursors the predictors cannot take:\n  " + "\n  ".join(lines))


#: The library metadata key recording the ``PREDICTION_LAYOUT`` its
#: fragments were predicted at (since the tenth Claude review of §2; absent
#: on a library predicted before).
LAYOUT_KEY = "x.massspec.prediction.layout"

def _check_predictors(predictors: Mapping[str, Predictor], collision_energy: CollisionEnergy | None) -> None:
    if not predictors:
        raise ValueError("no predictors given")
    for prop, predictor in predictors.items():
        if prop not in PROPERTIES:
            raise ValueError(f"unknown property {prop!r} (one of {', '.join(PROPERTIES)})")
        if predictor.capabilities.property != prop:
            raise ValueError(f"{predictor.name} predicts {predictor.capabilities.property}, not {prop}")
        if predictor.capabilities.needs_collision_energy and collision_energy is None:
            raise ValueError(f"{predictor.name} needs a collision energy (collision_energy=)")


def predict_onto(
    library: Library,
    predictors: Mapping[Property, Predictor],
    *,
    collision_energy: CollisionEnergy | None = None,
    min_charge_probability: float | None = None,
    chunk: int = DEFAULT_CHUNK,
    fragments_sink: Callable[[pa.Table], None] | None = None,
    strict: bool = False,
) -> tuple[Library, PredictionReport]:
    """``library`` with ``predictors``' properties put on its precursors
    (module docstring). Returns the library and the report.

    ``min_charge_probability`` keeps a precursor, target or decoy, only
    if the ``charge_state`` predictor gives its charge at least that
    probability; it is predicted before anything else, so dropped
    precursors cost nothing more.
    ``fragments_sink`` receives the fragment table chunk by chunk instead
    of the result holding it (the returned library's fragments are then
    empty): what a command writing millions of precursors streams to disk.
    With ``strict``, a refusal raises :class:`PredictionRefused` (naming
    the reasons and examples) before any model runs, instead of dropping.
    """
    _check_predictors(predictors, collision_energy)
    # A stale search space is refused (decision 124); until then only the
    # predict-library CLI warned.
    from constellation.massspec.library.search_space import check_search_space_layout

    check_search_space_layout(library)
    if min_charge_probability is not None and "charge_state" not in predictors:
        raise ValueError("min_charge_probability needs a charge_state predictor")
    plan = build_requests(library, collision_energy)
    n = len(plan.precursor_id)

    # ── checks: which source precursors are refused, and why ────────
    refused = np.zeros(n, dtype=bool)
    counts: dict[str, dict[str, int]] = {}
    examples: dict[str, dict[str, list[str]]] = {}

    def note(prop: str, reason: str, detail: str) -> None:
        counts.setdefault(prop, {})[reason] = counts.get(prop, {}).get(reason, 0) + 1
        shown = examples.setdefault(prop, {}).setdefault(reason, [])
        if len(shown) < _EXAMPLES and detail not in shown:
            shown.append(detail)

    for row, (reason, detail) in plan.unrequestable.items():
        refused[row] = True
        note("input", reason, detail)
    has_request = plan.request >= 0
    for prop, predictor in predictors.items():
        if not len(plan.requests):
            break
        refusals = predictor.check(plan.requests)
        bad = refusals.refused
        hit = np.flatnonzero(has_request & ~refused & bad[np.where(has_request, plan.request, 0)])
        for row in hit.tolist():
            r = plan.request[row]
            note(prop, refusals.reasons[r], refusals.details[r])
        refused[hit] = True

    if min_charge_probability is not None:
        _refuse_unlikely_charges(plan, predictors["charge_state"], float(min_charge_probability), refused, note)

    if strict and refused.any():
        raise PredictionRefused(counts, examples)

    # A refused precursor goes alone.
    kept_rows = np.flatnonzero(~refused)
    out = library.subset_precursors(pa.array(plan.precursor_id[kept_rows], type=pa.int64()))
    if out.precursors.num_rows != kept_rows.size:
        raise AssertionError("the library kept other precursors than the ones not refused")

    # ── predictions, chunk by chunk ─────────────────────────────────
    kept_requests = np.unique(plan.request[kept_rows])
    values = {prop: np.full(len(kept_requests), np.nan) for prop in predictors if prop != "fragments"}
    fragment_parts: list[pa.Table] = []
    n_fragments = 0
    worst_ppm: float | None = None
    dropped: dict[str, int] = {}
    fragments_predictor = predictors.get("fragments")
    kept_request_of_row = np.searchsorted(kept_requests, plan.request[kept_rows])
    # Kept rows by request chunk, each chunk's in precursor id order: a
    # chunk's fragments come out sorted by precursor, and its peptides'
    # ladders are built for it alone (all of them at once did not fit at
    # proteome scale, 2026-11-09). Requests are still predicted in their
    # canonical order and batches, so no predicted value moves.
    rows_by_request = np.argsort(kept_request_of_row, kind="stable")
    peptide_ids = library.peptides.column("peptide_id").to_numpy()
    peptide_order = np.argsort(peptide_ids, kind="stable")
    for start in range(0, len(kept_requests), max(1, int(chunk))):
        stop = min(start + int(chunk), len(kept_requests))
        sub = plan.requests.take(kept_requests[start:stop])
        for prop, predictor in predictors.items():
            answer = predictor.predict(sub)
            if prop == "fragments":
                lo = np.searchsorted(kept_request_of_row[rows_by_request], start, side="left")
                hi = np.searchsorted(kept_request_of_row[rows_by_request], stop, side="left")
                rows = rows_by_request[lo:hi]
                rows = rows[np.argsort(plan.precursor_id[kept_rows[rows]], kind="stable")]
                ladders, source_peptide = _source_ladders(library, plan, kept_rows[rows], predictor,
                                                          (peptide_ids, peptide_order))  # fmt: skip
                part = fragment_table(
                    _as_fragments(answer, predictor.name),
                    kept_request_of_row[rows] - start,
                    plan.precursor_id[kept_rows[rows]],
                    source_peptide,
                    ladders,
                    dropped,
                )
                n_fragments += part.num_rows
                predicted = _as_fragments(answer, predictor.name)
                if predicted.mz_reported is not None:
                    caps = predictor.capabilities
                    worst_ppm = max(
                        worst_ppm or 0.0, reported_mz_error_ppm(predicted, sub, caps.ion_types, caps.max_fragment_charge)
                    )
                if fragments_sink is not None:
                    fragments_sink(part)
                else:
                    fragment_parts.append(part)
            else:
                values[prop][start:stop] = _as_values(answer, predictor.name, len(sub)).values

    # ── one library ────────────────────────────────────────────────
    precursors = out.precursors
    at = pc.index_in(precursors.column("precursor_id"), value_set=pa.array(plan.precursor_id[kept_rows]))
    at = at.to_numpy(zero_copy_only=False).astype(np.int64)
    for prop, by_request in values.items():
        column = _COLUMN[prop]
        new = by_request[kept_request_of_row][at]
        old = precursors.column(column).to_numpy(zero_copy_only=False).astype(np.float64)
        # NaN is "not predicted": the source's value stays (null for a
        # charge probability, −1 for the others).
        merged = pa.array(np.where(np.isnan(new), old, new), type=pa.float64(), from_pandas=(prop == "charge_state"))
        precursors = precursors.set_column(precursors.schema.get_field_index(column), column, merged)
    if fragments_predictor is not None:
        fragments = pa.concat_tables(fragment_parts) if fragment_parts else LIBRARY_FRAGMENT_TABLE.empty_table()
        # By precursor across chunks too (stable: a precursor's rows keep
        # their ion order), as a streamed prediction is written.
        fragments = fragments.take(pc.sort_indices(fragments, sort_keys=[("precursor_id", "ascending")]))
    else:
        fragments = out.fragments
        n_fragments = fragments.num_rows

    rt_predictor = predictors.get("retention_time")
    report = PredictionReport(
        precursors=n,
        precursors_kept=precursors.num_rows,
        requests=len(plan.requests),
        requests_predicted=len(kept_requests),
        fragments=n_fragments,
        refused=counts,
        examples=examples,
        dropped_targets=int((refused & ~plan.is_decoy).sum()),
        dropped_decoys=int((refused & plan.is_decoy).sum()),
        labelled_peptides=plan.labelled_peptides,
        predictors={prop: p.identity() for prop, p in predictors.items()},
        collision_energy=(
            collision_energy.describe(sorted({int(z) for z in plan.requests.charge[kept_requests].tolist()}))
            if collision_energy is not None and fragments_predictor is not None
            else None
        ),
        rt_scale=rt_predictor.capabilities.rt_scale if rt_predictor is not None else None,
        max_reported_mz_error_ppm=worst_ppm,
        fragments_on_dead_bonds=dropped.get("fragments_on_dead_bonds", 0),
        caveats=(
            ["isotope labels were removed before prediction: fragment m/z are the labelled peptide's, "
             "intensities and retention times its light form's (deuterium's retention shift is not modelled)"]
            if plan.labelled_peptides
            else []
        ),
    )
    extras = _metadata(out.metadata_extras, report, predictors)
    return replace(out, precursors=precursors, fragments=fragments, metadata_extras=extras), report


def _metadata(source: Mapping[str, Any], report: PredictionReport, predictors: Mapping[str, Predictor]) -> dict[str, Any]:
    """The source library's metadata with this prediction's added. What
    made each property is kept property by property: a property predicted
    here takes this run's predictor (and its collision energy or time
    scale, or none), one left alone keeps whatever made it before, as its
    values do."""
    extras = dict(source)
    made_by = extras.get("x.massspec.prediction.predictors")
    extras["x.massspec.prediction.predictors"] = {
        **(made_by if isinstance(made_by, dict) else {}),
        **report.predictors,
    }
    extras["x.massspec.prediction.report"] = {
        k: v for k, v in report.to_dict().items() if k not in ("predictors", "examples")
    }
    fragments = predictors.get("fragments")
    if "fragments" in predictors:
        # the layout its fragments were made at, which a reader of them
        # names when they do not fit its ions (the tenth Claude review of
        # §2, boundaries I2)
        from constellation.massspec.library.prediction import PREDICTION_LAYOUT

        extras[LAYOUT_KEY] = PREDICTION_LAYOUT
    for prop, key, value in (
        ("fragments", "x.massspec.prediction.collision_energy", report.collision_energy),
        (
            "fragments",
            "x.massspec.prediction.fragment_coverage",
            fragments.capabilities.fragment_coverage() if fragments is not None else None,
        ),
        ("retention_time", "x.massspec.prediction.rt_scale", report.rt_scale),
    ):
        if prop not in predictors:
            continue
        if value is None:
            extras.pop(key, None)
        else:
            extras[key] = value
    return extras


def _refuse_unlikely_charges(plan: RequestPlan, predictor: Predictor, minimum: float, refused: np.ndarray, note) -> None:
    """Refuse precursors, targets and decoys alike, whose charge
    ``predictor`` makes less likely than ``minimum``. A decoy is judged on
    its own sequence's prediction: until 2026-11-07 decoys were never
    judged and followed their target, so a decoy without one (a reversed
    protein) was always kept, at any charge."""
    judged = np.flatnonzero(~refused & (plan.request >= 0))
    if not len(judged):
        return
    requests = np.unique(plan.request[judged])
    probability = _as_values(predictor.predict(plan.requests.take(requests)), predictor.name, len(requests)).values
    p = probability[np.searchsorted(requests, plan.request[judged])]
    low = judged[~(p >= minimum)]
    for row, value in zip(low.tolist(), p[~(p >= minimum)].tolist()):
        request = plan.request[row]
        key = sites_key(plan.requests.peptides[plan.requests.peptide[request]])
        note("charge_state", "below_min_charge_probability", f"{key}/{plan.requests.charge[request]}: {value:.3g}")
    refused[low] = True


def _as_fragments(out: Any, name: str) -> FragmentArrays:
    if not isinstance(out, FragmentArrays):
        raise TypeError(f"{name} returned {type(out).__name__} for fragments, not FragmentArrays")
    return out


def _as_values(out: Any, name: str, n: int) -> ValueArray:
    if not isinstance(out, ValueArray) or len(out.values) != n:
        raise TypeError(f"{name} must return a ValueArray of {n} values")
    return out


def _source_ladders(
    library: Library, plan: RequestPlan, kept_rows: np.ndarray, predictor: Predictor,
    lookup: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[Ladders, np.ndarray]:
    """Ladders of the given precursors' own (labelled) peptides, and each
    precursor's index into them. ``lookup`` is the library's peptide ids
    and their sort order, found once for every chunk."""
    peptide_ids = plan.peptide_id[kept_rows]
    unique_ids, local = np.unique(peptide_ids, return_inverse=True)
    peptides = library.peptides
    if lookup is None:
        ids = peptides.column("peptide_id").to_numpy()
        lookup = (ids, np.argsort(ids, kind="stable"))
    ids, order = lookup
    at = order[np.searchsorted(ids[order], unique_ids)]
    sequences = pc.take(peptides.column("modified_sequence"), pa.array(at)).to_pylist()
    caps = predictor.capabilities
    ladders = Ladders(sequences, caps.ion_types, caps.max_fragment_charge)
    return ladders, local.astype(np.int64)
