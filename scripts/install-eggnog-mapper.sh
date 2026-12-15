#!/usr/bin/env bash
# Install eggNOG-mapper 2.1.15 (bioconda build pyhdfd78af_1, DIAMOND 2.0.15)
# into Constellation's third_party/ layout (docs/plans/protein-annotation.md §5).
#
# Layout (the thirdparty.registry contract):
#   third_party/eggnog-mapper/2.1.15-pyhdfd78af_1/      a conda environment
#   third_party/eggnog-mapper/current -> 2.1.15-pyhdfd78af_1
#
# How it installs, so that nothing it finds is ever changed:
#   - the environment is built into third_party/eggnog-mapper/.partial-<time>-<pid>/;
#   - .constellation-install.json (the spec and the environment's package
#     list) is written into it last;
#   - it is renamed into place, and `current` repointed by an atomic rename
#     of a new link.
# What it finds first:
#   - its own install with the same spec: nothing to do (current repointed);
#   - the target without the marker, or with another spec: refused, named;
#   - a .partial-* left by a run that did not finish: refused, named, and
#     never removed here (remove it yourself).
# Any other directory beside it (e.g. a hand-made 2.1.15/) is never read,
# written or removed.
#
# A conda environment records its prefix in its scripts' shebangs, so the
# renamed environment's `emapper.py` is run as `<env>/bin/python
# <env>/bin/emapper.py`, with `<env>/bin` first on PATH for DIAMOND
# (constellation.thirdparty.eggnog_mapper does this).
#
# The eggNOG data (about 50 GB) is not installed here: it is a database,
# fetched by `constellation databases fetch eggnog`.
#
# Usage:
#   bash scripts/install-eggnog-mapper.sh
# Environment:
#   CONSTELLATION_THIRD_PARTY  install under this directory instead of <repo>/third_party
#   CONDA_EXE                  the conda (or mamba) to build with
#
# eggNOG-mapper is AGPL-3.0; DIAMOND is GPL-3.0.
set -euo pipefail

VERSION="2.1.15"
BUILD="pyhdfd78af_1"
DIAMOND="2.0.15"
NAME="${VERSION}-${BUILD}"
MARKER=".constellation-install.json"
SPEC="{\"tool\": \"eggnog-mapper\", \"version\": \"${VERSION}\", \"build\": \"${BUILD}\", \"packages\": [\"eggnog-mapper=${VERSION}=${BUILD}\", \"diamond=${DIAMOND}\"], \"channels\": [\"conda-forge\", \"bioconda\"]}"

case "${1:-}" in
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    "") ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT="${CONSTELLATION_THIRD_PARTY:-${REPO_ROOT}/third_party}/eggnog-mapper"
TARGET="${ROOT}/${NAME}"

CONDA="${CONDA_EXE:-}"
if [[ -z "${CONDA}" ]]; then
    CONDA="$(command -v mamba || command -v conda || true)"
fi
if [[ -z "${CONDA}" ]]; then
    echo "error: no conda or mamba found (set CONDA_EXE)" >&2
    exit 1
fi
PY="$(command -v python3 || true)"
if [[ -z "${PY}" ]]; then
    echo "error: python3 is needed to read and write ${MARKER}" >&2
    exit 1
fi

# `current` is only ever a link this script repoints; anything else there
# (a file, a directory) is refused, before anything is built.
check_current() {
    if [[ -e "${ROOT}/current" || -L "${ROOT}/current" ]] && [[ ! -L "${ROOT}/current" ]]; then
        echo "error: ${ROOT}/current exists and is not a link; nothing was changed" >&2
        exit 1
    fi
}

repoint_current() {
    check_current
    local tmp="${ROOT}/.current-${$}"
    ln -s "${NAME}" "${tmp}"
    mv -T "${tmp}" "${ROOT}/current"
}

mkdir -p "${ROOT}"
check_current

shopt -s nullglob
partials=("${ROOT}"/.partial-*)
shopt -u nullglob
if (( ${#partials[@]} )); then
    for p in "${partials[@]}"; do
        echo "error: ${p} is left from an install that did not finish;" >&2
    done
    echo "  nothing was changed. Remove it yourself, then run this again." >&2
    exit 1
fi

if [[ -e "${TARGET}" || -L "${TARGET}" ]]; then
    if [[ -f "${TARGET}/${MARKER}" ]] && "${PY}" - "${TARGET}/${MARKER}" "${SPEC}" <<'PYEOF'
import json, sys
have = json.load(open(sys.argv[1])).get("spec")
sys.exit(0 if have == json.loads(sys.argv[2]) else 1)
PYEOF
    then
        repoint_current
        echo "eggnog-mapper ${NAME} is installed: ${TARGET}"
        exit 0
    fi
    echo "error: ${TARGET} exists and is not this script's install of ${NAME}" >&2
    echo "  (no ${MARKER}, or one with another spec); nothing was changed." >&2
    exit 1
fi

PARTIAL="${ROOT}/.partial-$(date +%Y%m%d%H%M%S)-$$"
echo "building eggnog-mapper ${NAME} in ${PARTIAL}"
"${CONDA}" create --yes --quiet --prefix "${PARTIAL}" \
    --override-channels -c conda-forge -c bioconda \
    "eggnog-mapper=${VERSION}=${BUILD}" "diamond=${DIAMOND}"
"${CONDA}" list --prefix "${PARTIAL}" --json > "${PARTIAL}/.packages.json"
"${PY}" - "${PARTIAL}" "${SPEC}" "${MARKER}" <<'PYEOF'
import json, os, sys
partial, spec, marker = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
packages = json.load(open(os.path.join(partial, ".packages.json")))
tmp = os.path.join(partial, marker + ".tmp")
with open(tmp, "w") as fh:
    json.dump({"spec": spec, "packages": packages}, fh, indent=1, sort_keys=True)
    fh.write("\n")
os.replace(tmp, os.path.join(partial, marker))
PYEOF
mv -T "${PARTIAL}" "${TARGET}"
repoint_current
echo "eggnog-mapper ${NAME} installed: ${TARGET}"
