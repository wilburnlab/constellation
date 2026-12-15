"""eggNOG-mapper 2.1.15 (with DIAMOND 2.0.15): ToolSpec and runner.

Installed by :file:`scripts/install-eggnog-mapper.sh` as a conda
environment at ``third_party/eggnog-mapper/2.1.15-pyhdfd78af_1/`` (or
wherever ``$CONSTELLATION_EGGNOG_MAPPER_HOME`` points). A conda
environment records its prefix in its scripts' shebangs and the installer
renames it into place, so ``emapper.py`` is always run as
``<home>/bin/python <home>/bin/emapper.py``, with ``<home>/bin`` first on
``PATH`` (where emapper looks for ``diamond``).

``emapper.py --version`` reports whatever git repository it finds beside
its code or in its working directory (installed under this repository it
called itself by our tag), so it is run with ``GIT_DIR=/dev/null``, and
its version is read from ``eggnogmapper.version`` (the field mapping,
"The version string"). Runs are supervised by :mod:`.process`: in a
session of their own, stopped with their parent, DIAMOND with them.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from constellation.thirdparty.registry import ToolNotFoundError, ToolSpec, find, register

__all__ = [
    "EGGNOG_MAPPER_VERSION",
    "EXPECTED_DB_VERSION",
    "EmapperRunError",
    "emapper_env",
    "emapper_home",
    "emapper_identity",
    "run_emapper",
]

EGGNOG_MAPPER_VERSION = "2.1.15"
#: The eggNOG data release 2.1.15 is built for.
EXPECTED_DB_VERSION = "5.0.2"
DIAMOND_VERSION = "2.0.15"

_PROBE = "from eggnogmapper.version import __VERSION__; print(__VERSION__)"


def emapper_home(artifact: Path) -> Path:
    """The environment of ``<home>/bin/emapper.py``."""
    return Path(artifact).parent.parent


def emapper_env(home: Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["PATH"] = f"{Path(home) / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["GIT_DIR"] = os.devnull
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    return env


def _probe_version(path: Path) -> str | None:
    home = emapper_home(path)
    try:
        r = subprocess.run(
            [str(home / "bin" / "python"), "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=60,
            env=emapper_env(home),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    out = (r.stdout or "").strip()
    return out.splitlines()[-1].strip() if r.returncode == 0 and out else None


def _diamond_version(home: Path) -> str | None:
    try:
        r = subprocess.run(
            [str(home / "bin" / "diamond"), "version"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    # "diamond version 2.0.15"
    out = (r.stdout or "").strip().split()
    return out[-1] if r.returncode == 0 and out else None


register(
    ToolSpec(
        name="eggnog-mapper",
        env_var="CONSTELLATION_EGGNOG_MAPPER_HOME",
        artifact="bin/emapper.py",
        install_script="scripts/install-eggnog-mapper.sh",
        version_probe=_probe_version,
        min_version=EGGNOG_MAPPER_VERSION,
    )
)


def emapper_identity() -> dict[str, str]:
    """The resolved eggNOG-mapper and its DIAMOND: their versions and where
    they are. Raises :class:`ToolNotFoundError` when either cannot answer
    for its version (one that cannot do that cannot run a search either)."""
    handle = find("eggnog-mapper")
    home = emapper_home(handle.path)
    if handle.version is None:
        raise ToolNotFoundError(
            f"eggnog-mapper at {home} did not report its version; it cannot be run here"
        )
    diamond = _diamond_version(home)
    if diamond is None:
        raise ToolNotFoundError(
            f"eggnog-mapper at {home} has no working diamond in {home / 'bin'}"
        )
    return {
        "tool": "eggnog-mapper",
        "version": handle.version,
        "diamond": diamond,
        "home": str(home),
    }


@dataclass
class EmapperRunError(RuntimeError):
    returncode: int
    argv: Sequence[str]
    stderr_log: Path

    def __str__(self) -> str:
        tail = ""
        try:
            tail = "\n".join(self.stderr_log.read_text(errors="replace").splitlines()[-20:])
        except OSError:
            pass
        return (
            f"emapper exited {self.returncode}: {' '.join(map(str, self.argv))}\n"
            f"(stderr in {self.stderr_log})\n{tail}"
        )


def run_emapper(
    args: Sequence[str | Path],
    *,
    log_dir: Path,
    name: str = "emapper",
    home: Path | None = None,
    cwd: Path | None = None,
) -> int:
    """Run ``emapper.py <args>`` under supervision, its output in
    ``log_dir/<name>.{stdout,stderr}.log``; raise :class:`EmapperRunError`
    on a non-zero exit. Arguments given as :class:`~pathlib.Path` are passed
    absolute (against this process's directory), whatever ``cwd`` is."""
    from constellation.thirdparty.process import (
        launch,
        retire,
        supervised,
        wait_for_exit,
    )

    if home is None:
        home = emapper_home(find("eggnog-mapper").path)
    home = Path(home).absolute()
    # emapper runs in ``cwd``: every path given as a Path is made absolute
    # here, against the caller's directory, so that a relative one (a
    # relative CONSTELLATION_DATABASES_HOME, say) names the same file on both
    # sides of the change of directory (review of PR3a, 2026-12-13).
    argv = [
        str(home / "bin" / "python"),
        str(home / "bin" / "emapper.py"),
        *(str(a.absolute()) if isinstance(a, Path) else str(a) for a in args),
    ]
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_log, err_log = log_dir / f"{name}.stdout.log", log_dir / f"{name}.stderr.log"
    returncode = -1
    with supervised(), open(out_log, "wb") as out, open(err_log, "wb") as err:
        proc = None
        try:
            proc = launch(
                argv,
                stdout=out,
                stderr=err,
                stdin=subprocess.DEVNULL,
                cwd=str(Path(cwd).absolute()) if cwd is not None else None,
                env=emapper_env(home),
            )
            wait_for_exit(proc)
        finally:
            if proc is not None:
                returncode = retire(proc)
    if returncode != 0:
        raise EmapperRunError(returncode, argv, err_log)
    return returncode
