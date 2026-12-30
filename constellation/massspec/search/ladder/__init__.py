"""The ladder evidence score E (``docs/plans/ladder-evidence.md`` §3): a
per-(query, MS2 scan) log-likelihood ratio of the query's b/y ladder against
chance, with the prototype's model (protostar's pilot) held to it by a
parity configuration and a production configuration beside it.

- ``model``: constants, ion classes, :class:`LadderParameters`, the per-ion LLR;
- ``parameters``: :class:`ParameterSet`, a table of parameters by mode and fold;
- ``evidence``: the one feature function, :func:`ladder_cells`;
- ``scorer``: the reducers and :func:`score_ladder`;
- ``fit``: the production fit (``fit_pilot``: the prototype's, for parity);
- ``compete``: competition per spectrum, ranks and margins;
- ``schemas``: the tables.
"""

from constellation.massspec.search.ladder.evidence import LadderCells, LadderContext, ParityOffset, ladder_cells
from constellation.massspec.search.ladder.model import LadderParameters, ion_classes, ion_llr, ladder_s
from constellation.massspec.search.ladder.parameters import ALL_FOLDS, ParameterSet, mode_key
from constellation.massspec.search.ladder.schemas import (
    LADDER_EVIDENCE_TABLE,
    LADDER_ION_TABLE,
    LADDER_PARAMETER_TABLE,
)
from constellation.massspec.search.ladder.scorer import (
    FEATURE_SET,
    LadderIonReducer,
    LadderScorer,
    ladder_engine,
    ladder_ion_rows,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)

__all__ = [
    "ALL_FOLDS",
    "FEATURE_SET",
    "LADDER_EVIDENCE_TABLE",
    "LADDER_ION_TABLE",
    "LADDER_PARAMETER_TABLE",
    "LadderCells",
    "LadderContext",
    "LadderIonReducer",
    "LadderParameters",
    "LadderScorer",
    "ParameterSet",
    "ParityOffset",
    "ion_classes",
    "ion_llr",
    "ladder_cells",
    "ladder_engine",
    "ladder_ion_rows",
    "ladder_precursor_scores",
    "ladder_s",
    "ladder_sweep_settings",
    "mode_key",
    "score_ladder",
]
