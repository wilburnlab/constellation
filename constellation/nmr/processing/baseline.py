"""Baseline correction of an NMR spectrum, by any registered baseline stage.

The methods are ``core.signal.baseline``'s, through the peak-detection
stage registry (``core.signal.peaks.BASELINES``): ``arpls`` (the default;
no baseline regions needed), ``whittaker`` and ``polynomial`` (through the
samples ``baseline_anchors`` finds), ``rolling_quantile``, ``opening``,
``snip``, or any stage registered later. :func:`subtract_baseline` fits
the chosen stage to the absorption-mode (real) spectrum, subtracts it from
the real part, and records the stage's ``identity()`` in the processing
history, so a baseline step is as reproducible as the steps before it.

The imaginary part is left as it is: a baseline is fitted to the
absorption spectrum after phasing, and the dispersion part no longer
pairs with it.
"""

from __future__ import annotations

import pyarrow as pa
import torch

from constellation.nmr.io.schemas import fid_to_complex, log_step, replace_fid_data, require_domain


def subtract_baseline(table: pa.Table, stage="arpls", **parameters) -> pa.Table:
    """The spectrum less a baseline of its real part.

    Parameters
    ----------
    table : pa.Table
        ``NMR_FID_TABLE`` holding a phased spectrum (frequency domain).
    stage : str or Stage
        A ``core.signal.peaks.BASELINES`` stage, or its name, made with
        ``parameters`` (e.g. ``subtract_baseline(t, "arpls", lam=1e6)``).

    Returns
    -------
    pa.Table
        The corrected spectrum, the stage's identity logged as
        ``baseline.subtract_baseline``.
    """
    from constellation.core.signal.peaks.stages import Stage, make_stage

    require_domain(table, "freq", "baseline.subtract_baseline")
    if isinstance(stage, str):
        stage = make_stage("baseline", stage, **parameters)
    elif parameters:
        raise ValueError("parameters are given to a stage by name; a Stage carries its own")
    if not isinstance(stage, Stage) or stage.kind != "baseline":
        raise ValueError(f"not a baseline stage: {stage!r}")

    spectrum = fid_to_complex(table)
    real = spectrum.real.reshape(-1, spectrum.shape[-1])
    base = stage(real, torch.isfinite(real)).reshape(spectrum.shape)
    if bool(torch.isnan(base).any()):
        raise ValueError(f"the {stage.name} baseline is undefined at some samples; see its documentation")
    corrected = torch.complex(spectrum.real - base, spectrum.imag)
    out = replace_fid_data(table, corrected)
    return log_step(out, "baseline.subtract_baseline", stage=stage.identity())


__all__ = ["subtract_baseline"]
