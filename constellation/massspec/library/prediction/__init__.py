"""Predicted properties put onto a library, with interchangeable predictors.

A *predictor* produces one property of a library's precursors (fragment
intensities, retention time, CCS, charge-state probability) behind one
contract: say which requests it cannot take, then predict the rest into
plain arrays. Koina (over the network) and JChronologer's models (read
from the installed EncyclopeDIA jar, run in-process) are predictors; an
in-house model joins the same way. See ``docs/plans/library-prediction.md``.

    base               the contract: ``Predictor``, ``Capabilities``,
                       ``Requests``, ``Refusals``, ``FragmentArrays``,
                       ``ValueArray``
    collision_energy   the energy a fragment predictor is run at, as a
                       property of each precursor charge
    requests           a library's precursors as unique unlabelled
                       (peptide, charge, energy) requests, each precursor's
                       request, each precursor on its own
    torch_runner       batched TorchScript inference whose output does not
                       depend on the thread count
    assemble           predicted fragments onto the library's own
                       precursors, m/z from their (labelled) peptides
    run                ``predict_onto``: check, drop each refused precursor
                       on its own, predict, one library and a report
    registry           ``backend:model`` → predictor, imported lazily

Importing this package loads no model and not koinapy.
"""

from constellation.massspec.library.prediction.base import (
    PROPERTIES,
    Capabilities,
    FragmentArrays,
    Predictor,
    Property,
    Refusals,
    Requests,
    ValueArray,
)
from constellation.massspec.library.prediction.collision_energy import (
    DEFAULT_REFERENCE_CHARGE,
    OUTSIDE_FACTOR,
    SEARLE_2020_FACTORS,
    CollisionEnergy,
    parse_energy_table,
)
from constellation.massspec.library.prediction.registry import default_predictors, predictor
from constellation.massspec.library.prediction.run import PredictionReport, predict_onto

#: Bumped when what a prediction writes changes (which precursors are kept,
#: what is recorded beside them), so that a prediction made by older code
#: is not taken for finished by newer code (the ``UNIT_LAYOUT``
#: convention). Not ``__version__``: in an editable install it is written
#: once at install and never again, so it changes with nothing (it read a
#: version from 2026-05-28 in November); and a key that did change with
#: every commit would discard a prediction that took an hour and a half.
#:
#: 1: until 2026-11-07; a refused precursor took its target/decoy partners.
#: 2: each precursor judged on its own; fragment coverage recorded.
#: 3: a predicted fragment on a bond a residue loss leaves without one
#:    (``[UNIMOD:765]-MPEPTIDEK``'s b1) dropped and counted, never written
#:    as an ion; a residue loss inside a peptide kills its own bond too (the
#:    sixth Claude review of §2, boundaries F1, science F5).
PREDICTION_LAYOUT = 3

__all__ = [
    "DEFAULT_REFERENCE_CHARGE",
    "PREDICTION_LAYOUT",
    "OUTSIDE_FACTOR",
    "PROPERTIES",
    "SEARLE_2020_FACTORS",
    "Capabilities",
    "CollisionEnergy",
    "FragmentArrays",
    "PredictionReport",
    "Predictor",
    "Property",
    "Refusals",
    "Requests",
    "ValueArray",
    "default_predictors",
    "parse_energy_table",
    "predict_onto",
    "predictor",
]
