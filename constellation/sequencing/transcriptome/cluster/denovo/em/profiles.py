"""Split-evidence profiles: how much evidence a split needs, as one choice.

``--split-profile`` sets every field below at once, and an explicit flag
overrides its field, as ``--organism-profile`` and its per-flag overrides do
for minimap2 (2026-11-28, PI; docs/plans/em-split-evidence.md). What a run
records and a resume compares is the RESOLVED value of every field, never the
profile's name, so a profile whose values change in a later release cannot
silently change a resumed run.

* ``default`` — the calibrated rule: ``MStepParams``' own defaults.
* ``strict`` — fewer splits: a stronger linkage effect, a higher single-site
  bar, and the sample route at a higher bar with the PCR-duplicate-robust test.
* ``sensitive`` — more splits: weaker linkage effects, a lower single-site
  bar with run-1 indels admitted, and the sample route at a lower bar.
* ``pure-covariance`` — the rule before 2026-11-28 exactly: every pair of
  columns tested, no effect size, homopolymer length splits like any other
  change, and no single-site or sample route. One flag to compare against
  main, and to resume a run recorded before.

Only ``default``'s values were measured (on em_261125); ``strict`` and
``sensitive`` bracket it and are unmeasured until the bench sweeps them.

Pure Python, no numpy at import: the CLI resolves a profile while building
``EmParams`` and must not import the clusterer to print ``--help``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: The names `--split-profile` takes, in the order the help lists them.
SPLIT_PROFILE_NAMES: tuple[str, ...] = ("default", "strict", "sensitive", "pure-covariance")

#: Each profile's MStepParams values. ``default`` is empty: the dataclass's
#: own defaults are the calibrated rule.
SPLIT_PROFILES: dict[str, dict[str, Any]] = {
    "default": {},
    "strict": {
        "min_linkage_phi": 0.7,
        "depletion_max_ratio": 0.15,
        "single_site_min_frac": 0.3,
        "single_site_min_reads": 30.0,
        "sample_split_test": "beta-binomial",
        "sample_split_alpha": 1e-5,
        "sample_split_min_effect": 0.5,
        "sample_split_overdispersion": 0.03,
    },
    "sensitive": {
        "min_linkage_phi": 0.3,
        "depletion_max_ratio": 0.4,
        "single_site_min_frac": 0.1,
        "single_site_min_reads": 10.0,
        "single_site_indels": True,
        "sample_split_alpha": 1e-3,
        "sample_split_min_effect": 0.2,
        "sample_split_min_reads": 5.0,
    },
    "pure-covariance": {
        "homopolymer_one_site": False,
        "min_linkage_phi": 0.0,
        "homopolymer_splits": True,
        "single_site_min_frac": 0.0,
        "sample_splits": False,
    },
}

#: The flags that override a profile's fields: flag -> MStepParams field.
SPLIT_FLAGS: dict[str, str] = {
    "--min-linkage-phi": "min_linkage_phi",
    "--depletion-max-ratio": "depletion_max_ratio",
    "--homopolymer-splits": "homopolymer_splits",
    "--homopolymer-min-run": "homopolymer_min_run",
    "--single-site-min-frac": "single_site_min_frac",
    "--single-site-min-reads": "single_site_min_reads",
    "--single-site-indels": "single_site_indels",
    "--single-site-from-round": "single_site_from_round",
    "--sample-splits": "sample_splits",
    "--sample-split-test": "sample_split_test",
    "--sample-split-alpha": "sample_split_alpha",
    "--sample-split-min-effect": "sample_split_min_effect",
    "--sample-split-overdispersion": "sample_split_overdispersion",
    "--sample-split-min-reads": "sample_split_min_reads",
}


def split_settings(profile: str | None, explicit: dict[str, Any]) -> dict[str, Any]:
    """MStepParams values: the profile's (``default`` when ``None``), each
    overridden by an explicit flag (``explicit`` maps field -> value, only for
    flags that were given)."""
    name = "default" if profile is None else str(profile)
    if name not in SPLIT_PROFILES:
        raise ValueError(f"--split-profile must be one of {SPLIT_PROFILE_NAMES}, got {name!r}")
    out = dict(SPLIT_PROFILES[name])
    out.update(explicit)
    return out


def check_split_flags(explicit: dict[str, Any], resolved) -> None:
    """Refuse a flag the resolved settings ignore (a swept value that did
    nothing makes the run look like evidence about it)."""
    flag_of = {v: k for k, v in SPLIT_FLAGS.items()}

    def given(*fields: str) -> list[str]:
        return [flag_of[f] for f in fields if f in explicit]

    if not resolved.sample_splits:
        dead = given(
            "sample_split_test",
            "sample_split_alpha",
            "sample_split_min_effect",
            "sample_split_overdispersion",
            "sample_split_min_reads",
        )
        if resolved.sample_units is not None:
            dead.append("--sample-units")
        if dead:
            raise ValueError(
                f"{', '.join(dead)} set the sample route, which is off "
                f"(--no-sample-splits or --split-profile pure-covariance)."
            )
    if not resolved.single_site_min_frac > 0:
        dead = given("single_site_min_reads", "single_site_indels")
        if dead:
            raise ValueError(
                f"{', '.join(dead)} set the single-site route, which "
                f"--single-site-min-frac 0 switches off."
            )
    if not resolved.single_site_min_frac > 0 and not resolved.sample_splits:
        dead = given("single_site_from_round")
        if dead:
            raise ValueError(
                "--single-site-from-round gates the single-site and sample "
                "routes, and both are off."
            )
    if not resolved.min_linkage_phi > 0:
        dead = given("depletion_max_ratio")
        if dead:
            raise ValueError(
                "--depletion-max-ratio is the depleted side of the linkage "
                "effect floor, which --min-linkage-phi 0 switches off."
            )


def read_sample_units(path: str | Path, samples) -> tuple[tuple[int, str], ...]:
    """``(sample_id, unit)`` pairs from a ``--sample-units`` TSV.

    The file has a header ``sample_name<TAB>unit`` and one line per sample to
    regroup: samples sharing a unit are one individual for the sample route;
    ``-`` excludes a sample from the test (its reads are still clustered).
    A sample not listed is a unit of its own. ``samples`` is the demux
    ``Samples`` container, whose names are what the file must use.
    """
    names = samples.samples.column("sample_name").to_pylist()
    ids = samples.samples.column("sample_id").to_pylist()
    id_of = dict(zip(names, ids))
    lines = [
        ln.rstrip("\n")
        for ln in Path(path).read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    if not lines:
        raise ValueError(f"{path}: empty --sample-units file")
    header = [h.strip() for h in lines[0].split("\t")]
    if header[:2] != ["sample_name", "unit"]:
        raise ValueError(
            f"{path}: --sample-units needs a header 'sample_name<TAB>unit', got {lines[0]!r}"
        )
    out: dict[int, str] = {}
    for n, ln in enumerate(lines[1:], start=2):
        parts = [p.strip() for p in ln.split("\t")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"{path}:{n}: expected 'sample_name<TAB>unit', got {ln!r}")
        name, unit = parts[0], parts[1]
        if name not in id_of:
            raise ValueError(
                f"{path}:{n}: no sample named {name!r} in this run's demux "
                f"(it has: {', '.join(sorted(names))})"
            )
        sid = int(id_of[name])
        if sid in out:
            raise ValueError(f"{path}:{n}: sample {name!r} is listed twice")
        out[sid] = unit
    return tuple(sorted(out.items()))


__all__ = [
    "SPLIT_FLAGS",
    "SPLIT_PROFILES",
    "SPLIT_PROFILE_NAMES",
    "check_split_flags",
    "read_sample_units",
    "split_settings",
]
