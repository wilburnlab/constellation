"""Adapters for external binaries/jars/DLLs (not vendored source).

`registry.find(tool_name)` returns a `ToolHandle` resolving (in order):
    1. $CONSTELLATION_<TOOL>_HOME env var
    2. ~/.constellation/<tool>/current/ (tools that declare a user cache)
    3. <repo>/third_party/<tool>/current/ symlink
    4. the running interpreter's bin/ (a conda env, activated or not)
    5. $PATH lookup via `shutil.which`
    6. raise ToolNotFoundError with install-script hint

Per-tool adapter modules (thermo, encyclopedia, mmseqs2, dorado, ...)
go here as they're wired. Each registers a `ToolSpec`: where a valid
install keeps its artifact, an optional version probe, and an optional
`min_version` that `constellation doctor` reports an older install against.
"""

from constellation.thirdparty.registry import (
    ToolHandle,
    ToolNotFoundError,
    find,
    register,
)

# Eagerly import per-tool adapter modules so their ToolSpec
# registrations fire on package import — otherwise the registry stays
# empty until some downstream module happens to import a specific
# adapter first, and `registered()` / `constellation doctor` see a
# partial set depending on call-site ordering.
from constellation.thirdparty import (  # noqa: F401  (import-for-side-effect)
    bgzip,
    busco,
    cactus,
    dorado,
    eggnog_mapper,
    encyclopedia,
    hifiasm,
    iqtree,
    minimap2,
    mmseqs2,
    ragout,
    ragtag,
    samtools,
    thermo,
)

__all__ = ["ToolHandle", "ToolNotFoundError", "find", "register"]
