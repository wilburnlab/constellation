# Annotation survey data

What the tools wrapped by `constellation.annotation` say and do, captured
by `scripts/survey-annotation.py` so the adapters' parsers and edge-case
rules are tested without the tools installed. Re-run the script when a
tool's version changes and read the diff; two runs on one machine are
identical (the help text's default thread count is masked).

## `fixture_proteins.fasta`

17 proteins, named in the survey outputs by position (`q0` … `q16`):

- `uniprot:<accession>`: nine reviewed mouse proteins chosen for a known
  feature (signal peptide, transmembrane helices, EF-hands, a GTPase domain,
  disorder, selenocysteine). Sequences from UniProtKB/Swiss-Prot, release
  current on 2026-12-08, © the UniProt Consortium, used under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  (<https://www.uniprot.org>).
- `em_261116:<cluster>`: proteins of the em_261116 mouse testes run (the
  deepest two clusters with a protein, the longest and the shortest).
- `edge:<case>`: an `X`, a terminal `*`, lower case, and a single residue.

## What the survey found

| Protein | mmseqs2 20.ae60e | metapredict 3.1.1 |
|---|---|---|
| `X` (q13) | stored and searched | `ValueError` |
| `U` (q8) | stored and searched | `ValueError` |
| terminal `*` (q14) | kept as a residue (`qlen` 111) | `ValueError` |
| lower case (q15) | stored as given, still matches | scored as upper case |
| length 1 (q16) | stored; no hit, not even itself | scored |

So the engine canonicalises a protein (`annotation.keys.canonical_protein`)
before either tool sees it, and a protein with `X` or `U` is `refused` for
disorder rather than `failed`.

## `pyhmmer/<version>/` and `eggnog-mapper/<version>/` (PR3.0 P0)

The tools PR3a wraps, surveyed so that the `domains` and `terms` shapes
could be frozen from what they actually write
([docs/plans/annotation-field-mapping.md](../../../../docs/plans/annotation-field-mapping.md)
maps every field):

- `pyhmmer/0.12.3/`: the fixture against Pfam 39.0 (gathering thresholds),
  every field of every hit and domain, in hmmscan's orientation
  (`outputs/hmmscan.json`, each protein alone and the batch together) and
  in hmmsearch's with `Z` pinned (`outputs/hmmsearch.json`); and
  `outputs/pfam-39.0-subset.hmm.gz`, the 82 models that hit the fixture
  (Pfam is CC0), so a test runs pyhmmer without the 1.5 GB release.
  Found: in hmmscan's orientation no field moves with the batch; in
  hmmsearch's only `c_evalue` does. pyhmmer digitizes `X`, `U`, `*` and
  lower case without error.
- `eggnog-mapper/2.1.15/`: `emapper.py -h`, and its three output files for
  its own test queries and for the fixture (DIAMOND mode), with run times,
  paths and the date masked. Found: run inside a git repository, it takes
  that repository's tag as its own version and writes it into every
  header, unless run with `GIT_DIR=/dev/null` (`survey.json`,
  `version_string`); a query can have a seed and no annotation row.

Re-run with `--only pyhmmer --pfam-dir DIR` or `--only eggnog
--emapper-prefix PREFIX --emapper-fixtures DIR --emapper-commit SHA`
(the script's docstring).

