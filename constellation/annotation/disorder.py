"""``disorder``: intrinsically disordered regions predicted by metapredict v3.

Two feature sets, from one prediction:

* ``disorder.summary`` (``scalars``): ``fraction_disordered`` (residues
  scoring at least the threshold, over the length), ``mean_score`` and
  ``n_regions``;
* ``disorder.regions`` (``regions``): each disordered region metapredict
  calls (its own domain decomposition: smoothing, a minimum IDR size,
  gap closure), 0-based and half-open, its ``score`` the mean disorder
  over it. A protein with no disordered region is ``no_hit`` here.

metapredict runs in this process (torch), in batches. It takes only the
twenty standard residues: the survey (``data/_raw/annotation/metapredict/``)
saw it raise on ``X``, ``U`` and ``*``, so ``check`` refuses any other
residue with ``residue_not_accepted`` and the residues it found, a state
rather than a failure.

A protein's scores depend on the other proteins in its batch only by
float noise (measured: at most 2e-6), so stored values are rounded to
1e-4 and the regions, which were identical, are kept as given. The
identity holds metapredict's version, its network version, torch's
version and every parameter of the decomposition.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import Any

import pyarrow as pa

from constellation.annotation.base import (
    STANDARD_RESIDUES,
    Batch,
    BatchResult,
    Capabilities,
    FeatureSet,
    Refusals,
    refuse_by_sequence,
    statuses,
)
from constellation.annotation.schemas import (
    ANNOTATION_REGION_TABLE,
    ANNOTATION_SCALAR_TABLE,
    HIT,
    NO_HIT,
)

__all__ = ["Disorder"]

ROUND = 4


#: What every instance computes, whatever its parameters.
FEATURE_SETS = (
    FeatureSet(
        "disorder.summary",
        "scalars",
        ("fraction_disordered", "mean_score", "n_regions"),
        "metapredict disorder, summarised",
    ),
    FeatureSet(
        "disorder.regions",
        "regions",
        ("idr",),
        "metapredict disordered regions",
    ),
)
LICENCE = "metapredict (MIT)"


class Disorder:
    """metapredict v3 disorder of proteins."""

    name = "disorder"
    ADAPTER_VERSION = 1
    ADAPTER_VERSIONS = (1,)

    @classmethod
    def provided_feature_sets(cls, name: str) -> tuple[str, ...]:
        return tuple(f.name for f in FEATURE_SETS)

    @classmethod
    def declared_feature_sets(cls, identity: dict[str, Any]) -> tuple[FeatureSet, ...]:
        return FEATURE_SETS

    @classmethod
    def declared_licences(cls, identity: dict[str, Any]) -> dict[str, str]:
        return {fs.name: LICENCE for fs in FEATURE_SETS}

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        minimum_idr_size: int = 12,
        minimum_folded_domain: int = 50,
        gap_closure: int = 10,
        network: str = "V3",
        device: str | None = "cpu",
    ) -> None:
        self.params = {
            "threshold": threshold,
            "minimum_IDR_size": minimum_idr_size,
            "minimum_folded_domain": minimum_folded_domain,
            "gap_closure": gap_closure,
            "version": network,
        }
        self.device = device
        self.capabilities = Capabilities(
            feature_sets=FEATURE_SETS,
            alphabet=STANDARD_RESIDUES,
            batch_size=5_000,
            in_process=True,
        )

    def identity(self) -> dict[str, Any]:
        # The runtime itself, not only its metadata: an install whose
        # package records are intact but which cannot be imported must be
        # unavailable before any batch, not a batch of failed rows (review
        # of PR3.0, 2026-12-10).
        import metapredict  # noqa: F401

        torch_version = metadata.version("torch").split("+")[0]
        return {
            "name": self.name,
            "adapter_version": self.ADAPTER_VERSION,
            "metapredict": metadata.version("metapredict"),
            "torch": torch_version,
            "params": self.params,
            "round": ROUND,
        }

    def check(self, batch: Batch) -> Refusals:
        return refuse_by_sequence(batch, self.capabilities)

    def run(self, batch: Batch, work_dir: Path) -> BatchResult:
        import numpy as np

        import metapredict

        p = self.params
        seqs = batch.sequences
        out = metapredict.predict_disorder(
            seqs,
            version=p["version"],
            device=self.device,
            return_domains=True,
            round_values=False,
            disorder_threshold=p["threshold"],
            minimum_IDR_size=p["minimum_IDR_size"],
            minimum_folded_domain=p["minimum_folded_domain"],
            gap_closure=p["gap_closure"],
            silence_warnings=True,
        )
        by_seq = {o.sequence: o for o in out}
        if len(by_seq) != len(seqs) or set(by_seq) != set(seqs):
            raise RuntimeError(
                "metapredict did not answer for every protein of the batch"
            )

        keys = batch.proteins
        scal: dict[str, list] = {c: [] for c in ("row", "feature", "value")}
        reg: dict[str, list] = {c: [] for c in ("row", "start", "end", "score")}
        region_states = []
        for i, seq in enumerate(seqs):
            o = by_seq[seq]
            scores = np.asarray(o.disorder, dtype=np.float64)
            if scores.shape != (len(seq),):
                raise RuntimeError(
                    f"metapredict gave {scores.shape[0]} scores for {len(seq)} residues"
                )
            bounds = [(int(a), int(b)) for a, b in o.disordered_domain_boundaries]
            values = {
                "fraction_disordered": float(np.mean(scores >= p["threshold"])),
                "mean_score": float(np.mean(scores)),
                "n_regions": float(len(bounds)),
            }
            for f, v in values.items():
                scal["row"].append(i)
                scal["feature"].append(f)
                scal["value"].append(round(v, ROUND))
            for a, b in bounds:
                reg["row"].append(i)
                reg["start"].append(a)
                reg["end"].append(b)
                reg["score"].append(round(float(np.mean(scores[a:b])), ROUND))
            region_states.append(HIT if bounds else NO_HIT)

        def keyed(
            rows: list[int], feature_set: str, cols: dict, schema: pa.Schema
        ) -> pa.Table:
            k = keys.take(pa.array(rows, pa.int64()))
            data = {
                "content_id": k.column("content_id"),
                "seq_digest": k.column("seq_digest"),
                "feature_set": [feature_set] * len(rows),
                **cols,
            }
            return pa.table(data).select(schema.names).cast(schema)

        scalars = keyed(
            scal["row"],
            "disorder.summary",
            {
                "feature": scal["feature"],
                "value": scal["value"],
                "text": [None] * len(scal["row"]),
            },
            ANNOTATION_SCALAR_TABLE,
        )
        regions = keyed(
            reg["row"],
            "disorder.regions",
            {
                "feature": ["idr"] * len(reg["row"]),
                "start": reg["start"],
                "end": reg["end"],
                "score": reg["score"],
                "label": [None] * len(reg["row"]),
            },
            ANNOTATION_REGION_TABLE,
        )
        status = pa.concat_tables(
            [
                statuses(batch, "disorder.summary", [HIT] * len(seqs)),
                statuses(batch, "disorder.regions", region_states),
            ]
        )
        return BatchResult(status, {"scalars": scalars, "regions": regions})
