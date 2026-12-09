# Annotation survey data

What the tools wrapped by `constellation.annotation` say and do, captured
by `scripts/survey-annotation.py` so the adapters' parsers and edge-case
rules are tested without the tools installed. Re-run the script when a
tool's version changes and read the diff; two runs on one machine are
identical (the help text's default thread count is masked).

## `fixture_proteins.fasta`

17 proteins, named in the survey outputs by position (`p00` … `p16`):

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
| `X` (p13) | stored and searched | `ValueError` |
| `U` (p08) | stored and searched | `ValueError` |
| terminal `*` (p14) | kept as a residue (`qlen` 111) | `ValueError` |
| lower case (p15) | stored as given, still matches | scored as upper case |
| length 1 (p16) | stored; no hit, not even itself | scored |

So the engine canonicalises a protein (`annotation.keys.canonical_protein`)
before either tool sees it, and a protein with `X` or `U` is `refused` for
disorder rather than `failed`.
