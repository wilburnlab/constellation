"""`constellation <subcommand>` dispatcher + per-domain shims.

Usage:
    constellation --help
    constellation doctor

Domain subcommands (mzpeak, koina, pod5, structure) are wired as the
underlying modules are ported. Thin legacy binaries (``mzpeak``,
``koina-library``) forward to the same handlers via the ``main_*``
entry points declared in ``pyproject.toml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

# Import adapter modules for their side-effect of registering ToolSpecs.
# Each adapter calls constellation.thirdparty.registry.register(...) at
# import time so the `doctor` subcommand sees every known tool.
from constellation.thirdparty import (  # noqa: F401
    busco,
    cactus,
    dorado,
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
from constellation.thirdparty.registry import meets_min_version, registered, try_find


_LIBSTDCXX_REEXEC_SENTINEL = "_CONSTELLATION_LIBSTDCXX_REEXECED"


def _interpreter_prefix() -> Path:
    return Path(sys.prefix)


def _env_prefix() -> Path | None:
    """The conda env whose ``lib`` this process should resolve against.

    That is the env the running interpreter lives in, not the activated
    one. After ``conda activate`` the two are the same. They differ when
    ``constellation`` is called by full path from another env or from
    ``base`` (an sbatch script, a wrapper, an editor's terminal), and
    then ``$CONDA_PREFIX/lib`` holds a *different* env's libstdc++:
    putting it first is the skew this code exists to prevent, and judged
    against it the interpreter's own libstdc++ looked foreign, so every
    command printed the skew note and re-executed itself. ``$CONDA_PREFIX``
    stays as the fallback for an interpreter that is not in a conda env
    (a venv layered on one). ``None`` when there is no conda env at all.
    """
    import os

    prefix = _interpreter_prefix()
    if (prefix / "conda-meta").is_dir():
        return prefix
    conda_prefix = os.environ.get("CONDA_PREFIX")
    return Path(conda_prefix) if conda_prefix else None


def _ensure_env_libstdcxx_priority() -> None:
    """Defend against libstdc++ ABI skew at process startup AND set up
    the environment so spawned subprocesses inherit the right load order.

    Called at the top of :func:`main` — *before* :func:`_build_parser`
    fires, because parser construction transitively imports
    ``massspec.cli`` → ``massspec.io.encyclopedia._sql`` → ``sqlite3``
    → ``libicui18n`` → ``libstdc++`` and dies at that chain on HPC
    clusters where the spack / system libstdc++ is ahead of the env's
    on ``LD_LIBRARY_PATH``.

    Three steps, in order:

    1. **Prep ``LD_LIBRARY_PATH`` for child processes.** Prepend
       the env's ``lib`` (:func:`_env_prefix`) to ``os.environ["LD_LIBRARY_PATH"]`` if it
       isn't already first. This has no effect on the *parent's*
       already-resolved libstdc++ (the dynamic linker cached its lookup
       at process startup) — but :mod:`multiprocessing.spawn` workers
       inherit ``os.environ`` and their fresh startup linker reads the
       corrected value. This step matters even when the parent looks
       healthy: the parent may have loaded env's libstdc++ via
       ``DT_RPATH`` baked into the python binary (which wins over
       ``LD_LIBRARY_PATH``), but C extensions in the env use
       ``DT_RUNPATH`` (which loses to ``LD_LIBRARY_PATH``). A spawn
       child's first libstdc++ trigger is typically a C extension
       (e.g. ``_sqlite3.so`` reached via ``massspec.io.encyclopedia._sql``
       during work-item unpickling), so ``LD_LIBRARY_PATH`` ordering
       *does* govern the child even when it didn't govern the parent.

    2. **sqlite3 import probe.** Catches the broken-startup case where
       importing a stdlib module that NEEDs libstdc++ raises immediately
       in the parent (the original motivating failure: sqlite3 via
       massspec.cli at parser-construction time on HPC clusters with
       old system libs). If the error mentions libstdc++/CXXABI/GLIBCXX,
       re-exec.

    3. **Path-resolution probe.** Catches the more common case where
       Python startup *succeeds* but the libstdc++ that got mapped into
       the process is from outside the env's ``lib`` (:func:`_env_prefix`). The dynamic
       linker registers a libstdc++.so.6 SONAME the first time anything
       in the NEEDED chain pulls one in; any later runtime ``dlopen``
       (pythonnet → CoreCLR, matplotlib's compiled extensions, ...)
       reuses the already-loaded copy. When that copy is the system's
       and is older than what the just-dlopen'd native code expects,
       you get a ``CXXABI_1.3.15`` / ``GLIBCXX_3.4.30`` / ... runtime
       error. The probe forces a CDLL load (idempotent if already
       loaded) and scans ``/proc/self/maps`` for the backing path. If
       that path is outside the env, we re-exec.

    Linux-specific (the path probe degrades to a no-op on systems
    without ``/proc/self/maps``); other platforms keep the legacy
    sqlite3-only behaviour.

    Defense-in-depth complement to :func:`_preload_matplotlib_for_reports`,
    which keeps the same re-exec logic gated on a matplotlib failure
    inside the report-emitting handlers.
    """
    import os

    debug = bool(os.environ.get("CONSTELLATION_DIAGNOSE_DEBUG"))

    def _log(msg: str) -> None:
        if debug:
            sys.stderr.write(f"[libstdcxx-pin] {msg}\n")
            sys.stderr.flush()

    # Step 1: always prep LD_LIBRARY_PATH for child processes, even when
    # the parent itself looks healthy — child-vs-parent libstdc++
    # resolution can differ when the parent's was loaded via DT_RPATH
    # but the child's first trigger is a C extension using DT_RUNPATH.
    _ensure_env_lib_on_ld_library_path(_log)

    if os.environ.get(_LIBSTDCXX_REEXEC_SENTINEL):
        _log("sentinel set; skipping skew detection (already re-exec'd this run)")
        return

    # Steps 2 + 3: detect skew in the PARENT and re-exec to fix.
    skew_reason = _detect_libstdcxx_skew(_log)
    if skew_reason is None:
        return

    sys.stderr.write(
        f"NOTE: detected libstdc++ ABI skew ({skew_reason}); re-launching "
        f"python with the conda env's lib first on LD_LIBRARY_PATH.\n"
    )
    sys.stderr.flush()
    _reexec_with_env_libstdcxx_first(_log)


def _ensure_env_lib_on_ld_library_path(log: Callable[[str], None]) -> None:
    """Prepend the env's ``lib`` (:func:`_env_prefix`) to ``os.environ["LD_LIBRARY_PATH"]``
    so spawn-mode children inherit a search order that puts env libs
    first. Idempotent: no-op when already first, when no env libstdc++
    exists at the expected location, or when there is no conda env.

    Mutates :data:`os.environ` only. The parent's *already-loaded*
    libraries are unaffected (the dynamic linker's cache is set in
    stone after process startup); subsequent ``dlopen`` calls in the
    parent and the startup pass of every later spawned subprocess both
    pick up the corrected value.

    Why this runs even when the parent's libstdc++ probe says "inside
    env": on HPC hosts where Spack-installed miniconda's lib is ahead
    of the user's env on ``LD_LIBRARY_PATH``, the parent's python
    binary may have ``DT_RPATH`` baked in (modern conda-build still
    sets it on the python interpreter) that wins over
    ``LD_LIBRARY_PATH`` and pulls env libstdc++ into the parent's
    mapping. But C extensions in the env use ``DT_RUNPATH``, which the
    ELF spec orders *after* ``LD_LIBRARY_PATH``. A spawn child's first
    libstdc++ trigger is typically an extension (``_sqlite3.so`` etc.),
    so the child's resolution differs from the parent's even though
    they share ``sys.executable``.
    """
    import os

    env_prefix = _env_prefix()
    if env_prefix is None:
        log("LD_LIBRARY_PATH prep: no conda env; skipping")
        return
    env_lib = env_prefix / "lib"
    if not (env_lib / "libstdc++.so.6").is_file():
        log(f"LD_LIBRARY_PATH prep: no libstdc++.so.6 in {env_lib}; skipping")
        return
    env_lib_str = str(env_lib)

    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = current.split(":") if current else []
    if parts and parts[0] == env_lib_str:
        log(f"LD_LIBRARY_PATH prep: {env_lib_str} already first; no-op")
        return

    # Drop any later occurrence so the path doesn't end up duplicated
    # on the search list.
    deduped = [p for p in parts if p and p != env_lib_str]
    new_value = ":".join([env_lib_str, *deduped])
    os.environ["LD_LIBRARY_PATH"] = new_value
    log(f"LD_LIBRARY_PATH prep: prepended {env_lib_str} (was {current!r})")


def _detect_libstdcxx_skew(log: Callable[[str], None]) -> str | None:
    """Two-stage libstdc++ skew detection. Returns a short reason string
    when a skew is detected (re-exec is warranted) or ``None`` when the
    environment looks healthy. Helper for
    :func:`_ensure_env_libstdcxx_priority`."""
    # Stage 1: sqlite3 import probe. Bails out early ONLY when the import
    # surfaces a libstdc++-signature error; non-libstdc++ failures
    # (genuinely broken sqlite3) fall through so the path probe can still
    # run — they're not what we're trying to fix here.
    log("stage 1: importing sqlite3 as a NEEDED-chain probe")
    try:
        import sqlite3  # noqa: F401
        log("  sqlite3 imported OK")
    except Exception as exc:  # noqa: BLE001
        err_text = str(exc)
        if any(s in err_text for s in ("libstdc++", "CXXABI", "GLIBCXX")):
            log(f"  sqlite3 raised libstdc++-signature error: {exc}")
            return f"sqlite3 import failed: {type(exc).__name__}: {exc}"
        log(f"  sqlite3 raised non-libstdc++ error (continuing): {exc}")

    # Stage 2: path-resolution probe. Catches the parent-loads-clean case
    # where a later dlopen (CoreCLR, matplotlib, ...) will reuse a
    # mis-resolved SONAME.
    log("stage 2: checking libstdc++ resolution path")
    out_of_env_path = _libstdcxx_loaded_outside_env(log)
    if out_of_env_path is not None:
        return f"libstdc++.so.6 mapped from {out_of_env_path}"
    return None


def _libstdcxx_loaded_outside_env(log: Callable[[str], None]) -> str | None:
    """Return the on-disk path of the currently-loaded ``libstdc++.so.6``
    when that path is outside the env's ``lib`` (:func:`_env_prefix`); ``None`` otherwise.

    Triggers a ``ctypes.CDLL("libstdc++.so.6")`` to ensure the SONAME is
    resolved (idempotent if already loaded — the kernel just bumps the
    refcount on the existing mapping), then scans ``/proc/self/maps``
    to find the backing file. Silent no-op on non-Linux hosts where
    ``/proc/self/maps`` is absent, when there is no conda env, and
    when ``libstdc++.so.6`` isn't installed system-wide.
    """
    import ctypes
    import os

    env_prefix = _env_prefix()
    if env_prefix is None:
        log("  no conda env; path probe skipped")
        return None
    # /proc/self/maps shows resolved paths; the prefix may be spelled
    # through a symlink (a linked home directory), so accept either.
    env_lib = env_prefix / "lib"
    env_lib_prefixes = tuple({str(env_lib), os.path.realpath(env_lib)})

    try:
        ctypes.CDLL("libstdc++.so.6")
    except OSError as exc:
        log(f"  libstdc++.so.6 not loadable via SONAME ({exc}); skipping")
        return None

    proc_maps = Path("/proc/self/maps")
    if not proc_maps.is_file():
        log("  /proc/self/maps absent; path probe skipped")
        return None

    try:
        maps_text = proc_maps.read_text()
    except OSError as exc:
        log(f"  reading /proc/self/maps failed ({exc}); skipping")
        return None

    for line in maps_text.splitlines():
        # Lines look like:
        #   7f.. r-xp 00000000 00:00 12345 /usr/lib/.../libstdc++.so.6.0.32
        # Pseudo-entries ([vdso], [stack], anonymous) don't match the
        # absolute-path prefix check.
        if "libstdc++.so" not in line:
            continue
        path = line.rsplit(maxsplit=1)[-1]
        if not path.startswith("/"):
            continue
        if path.startswith(env_lib_prefixes):
            log(f"  libstdc++ loaded from {path} (inside env)")
            return None
        log(f"  libstdc++ loaded from {path} (OUTSIDE env)")
        return path

    log("  no libstdc++ entry in /proc/self/maps; skipping")
    return None


def _reexec_with_env_libstdcxx_first(debug_log) -> None:
    """If the env's ``lib`` (:func:`_env_prefix`) isn't first on ``LD_LIBRARY_PATH``,
    re-exec this Python process with it prepended.

    The dynamic linker reads ``LD_LIBRARY_PATH`` once at process
    startup; modifying it via ``os.environ`` in a running process has
    no effect on subsequent ``dlopen`` calls. The only way to actually
    fix the load order from inside Python is to start a new process
    with the corrected environment.

    The sentinel env var :data:`_LIBSTDCXX_REEXEC_SENTINEL` prevents
    infinite re-exec loops if the path manipulation somehow doesn't
    stick.

    Silent no-op when the env doesn't ship its own libstdc++ (rare —
    conda-forge envs always do), when it's already first on
    LD_LIBRARY_PATH, or when re-exec fails (in which case we fall
    through to the ctypes-based defensive pin below).
    """
    import os

    if os.environ.get(_LIBSTDCXX_REEXEC_SENTINEL):
        debug_log("  already re-exec'd this run; skipping")
        return

    env_prefix = _env_prefix() or Path(sys.executable).parent.parent
    env_lib = str(env_prefix / "lib")
    if not (Path(env_lib) / "libstdc++.so.6").is_file():
        debug_log(f"  no libstdc++.so.6 under {env_lib}; skipping re-exec")
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = current.split(":") if current else []
    if parts and parts[0] == env_lib:
        debug_log(f"  {env_lib} already first on LD_LIBRARY_PATH")
        return

    new_env = os.environ.copy()
    new_env["LD_LIBRARY_PATH"] = (
        env_lib + ":" + current if current else env_lib
    )
    new_env[_LIBSTDCXX_REEXEC_SENTINEL] = "1"

    debug_log(
        f"  re-execing python with LD_LIBRARY_PATH={env_lib}:<prev>"
    )
    try:
        os.execve(sys.executable, [sys.executable, *sys.argv], new_env)
        # os.execve does not return on success
    except OSError as exc:
        debug_log(f"  re-exec FAILED: {exc}; falling through to ctypes pin")


def _pin_env_libstdcxx(debug_log) -> None:
    """Defensive secondary: ctypes-dlopen the env's libstdc++ with
    ``RTLD_GLOBAL``.

    Only relevant when :func:`_reexec_with_env_libstdcxx_first` was
    skipped (env doesn't ship libstdc++, or path was already correct,
    or sentinel is set after re-exec). Pinning by SONAME via ctypes
    helps in some configurations but is NOT sufficient on its own
    when glibc resolves NEEDED entries by absolute path (the spack
    libstdc++ at one path and the env's at another are independent
    objects to the loader even with matching SONAME). The re-exec
    above is the load-bearing fix.
    """
    import ctypes

    env_prefix = _env_prefix() or Path(sys.executable).parent.parent
    candidate = env_prefix / "lib" / "libstdc++.so.6"
    debug_log(f"  env libstdc++ candidate: {candidate}")
    if not candidate.is_file():
        debug_log("  candidate not present; skipping")
        return
    try:
        ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
        debug_log(f"  dlopened {candidate} (RTLD_GLOBAL)")
    except OSError as exc:
        debug_log(f"  dlopen FAILED: {exc}")


def _preload_matplotlib_for_reports(*, verbose: bool = False) -> None:
    """Pre-import matplotlib so its libstdc++ wins the dynamic linker's
    resolution over later-loaded C extensions.

    Two-step:
      1. Force-load the conda env's libstdc++ by explicit path (see
         :func:`_pin_env_libstdcxx`).  Defends against HPC shells where
         ``LD_LIBRARY_PATH`` has a system / spack libstdc++ ahead of
         the env's.
      2. Import ``matplotlib.pyplot`` so its compiled extensions dlopen
         while the pinned libstdc++ is the SONAME-registered copy.

    Called at the very top of CLI handlers that auto-emit or regenerate
    diagnostic reports. Kept in this module (not under
    ``constellation.sequencing.*``) so calling it doesn't side-effect
    import pyarrow first, defeating the purpose.

    Failures are logged to stderr but never raise — the per-section
    safe-plot wrapper still degrades gracefully.

    ``verbose=True`` (set via the ``CONSTELLATION_DIAGNOSE_DEBUG``
    env var) prints each stage's success/failure to stderr.
    """
    import os
    debug = verbose or bool(os.environ.get("CONSTELLATION_DIAGNOSE_DEBUG"))

    def _log(msg: str) -> None:
        if debug:
            sys.stderr.write(f"[preload-matplotlib] {msg}\n")
            sys.stderr.flush()

    _log("entering")
    # Try matplotlib as-is first. Most environments load fine on the
    # first attempt; the re-exec workaround below only fires when
    # there's an actual libstdc++ skew to fix.
    try:
        import matplotlib
        _log(f"  matplotlib {matplotlib.__version__} from {matplotlib.__file__}")
        matplotlib.use("Agg")
        _log("  backend set to Agg")
        import matplotlib.pyplot  # noqa: F401
        _log("  matplotlib.pyplot imported on first attempt")
        return
    except Exception as exc:  # noqa: BLE001
        _log(f"  first attempt FAILED: {type(exc).__name__}: {exc}")
        first_error = exc

    # First attempt failed. If the error is the well-known libstdc++
    # / CXXABI skew, try the load-bearing fix: re-exec python with
    # the env's lib prepended to LD_LIBRARY_PATH. Other ImportError
    # causes (e.g. matplotlib not installed) skip the re-exec and fall
    # through to the warning below.
    err_text = str(first_error)
    looks_like_libstdcxx_skew = (
        "libstdc++" in err_text or "CXXABI" in err_text or "GLIBCXX" in err_text
    )
    if looks_like_libstdcxx_skew:
        sys.stderr.write(
            "NOTE: detected libstdc++ ABI skew (env's libstdc++ not "
            "first on LD_LIBRARY_PATH); re-launching python with the "
            "load order fixed.\n"
        )
        sys.stderr.flush()
        _reexec_with_env_libstdcxx_first(_log)
        # If we got here, re-exec was skipped or failed. Try the
        # ctypes pin as a last-resort defensive measure.
        _pin_env_libstdcxx(_log)
        # Re-attempt matplotlib once (only reached when re-exec didn't fire).
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot  # noqa: F401
            _log("  matplotlib.pyplot imported on second attempt")
            return
        except Exception as exc:  # noqa: BLE001
            first_error = exc

    sys.stderr.write(
        f"WARNING: matplotlib preload failed "
        f"({type(first_error).__name__}: {first_error}). Diagnostic "
        f"figures will be unavailable for this run. Set "
        f"CONSTELLATION_DIAGNOSE_DEBUG=1 to get a verbose trace.\n"
    )
    sys.stderr.flush()


def _cmd_doctor(_args: argparse.Namespace) -> int:
    """Print a tool-status table."""
    tools = registered()
    rows: list[tuple[str, str, str, str]] = []
    for spec in tools:
        handle = try_find(spec.name)
        if handle is None:
            status = "not found"
            where = f"(set {spec.env_var} or run {spec.install_script or '—'})"
            version = "—"
        elif not meets_min_version(handle):
            # Resolved, but below the tool's declared floor: the commands
            # that use it will refuse to run, so don't call it "ok".
            status = "too old"
            where = (
                f"{handle.source}: {handle.path} "
                f"(needs >= {spec.min_version}; run {spec.install_script or '—'})"
            )
            version = handle.version or "—"
        else:
            status = "ok"
            where = f"{handle.source}: {handle.path}"
            version = handle.version or "—"
        rows.append((spec.name, status, version, where))

    # Frontend bundle row(s) — one per known entry. Doesn't depend on the
    # [viz] extras (we just stat a directory + read JSON), so this runs
    # even when fastapi / uvicorn / datashader aren't installed.
    rows.extend(_doctor_frontend_rows())

    # Reference cache row — single line summarising the per-user cache.
    rows.append(_doctor_reference_cache_row())

    # Taxonomy + catalog rows — surface bundled vs fetched + per-source counts.
    rows.append(_doctor_taxonomy_row())
    rows.append(_doctor_catalogs_row())
    rows.extend(_doctor_annotation_rows())
    rows.append(_doctor_koina_row())
    rows.extend(_doctor_percolator_rows())
    rows.extend(_doctor_jchronologer_rows())

    if not rows:
        print("no third-party tools or frontend bundles registered")
        return 0

    name_w = max(len(r[0]) for r in rows + [("tool", "", "", "")])
    status_w = max(len(r[1]) for r in rows + [("", "status", "", "")])
    ver_w = max(len(r[2]) for r in rows + [("", "", "version", "")])

    header = f"{'tool':<{name_w}}  {'status':<{status_w}}  {'version':<{ver_w}}  location"
    print(header)
    print("-" * len(header))
    for name, status, version, where in rows:
        print(f"{name:<{name_w}}  {status:<{status_w}}  {version:<{ver_w}}  {where}")
    # exit nonzero if any tool is missing — lets CI gate on it
    return 0 if all(r[1] == "ok" for r in rows) else 1


def _doctor_frontend_rows() -> list[tuple[str, str, str, str]]:
    """Probe ``constellation/viz/static/<entry>/`` for installed bundles.

    One row per entry: every entry the frontend source knows
    (``index.<entry>.html``) and every one installed under ``static/``. Reads `bundle.json` via
    `constellation.viz.install.read_bundle_metadata` — a stdlib-only
    helper, so this runs even without the `[viz]` extras installed.
    """
    from pathlib import Path

    from constellation.viz.install import read_bundle_metadata

    from constellation.viz.frontend.build import known_entries

    static_root = Path(__file__).resolve().parents[1] / "viz" / "static"
    installed = (
        {p.name for p in static_root.iterdir() if p.is_dir()} if static_root.is_dir() else set()
    )
    rows: list[tuple[str, str, str, str]] = []
    for entry in sorted(set(known_entries()) | installed):
        entry_dir = static_root / entry
        metadata = read_bundle_metadata(entry_dir)
        # Vite's HTML output is named after the source file
        # (`index.<entry>.html` in the current source layout); accept
        # either that or a vanilla `index.html` for forward-compat with
        # future builds that rename the output.
        bundle_present = entry_dir.is_dir() and (
            (entry_dir / f"index.{entry}.html").is_file()
            or (entry_dir / "index.html").is_file()
        )
        name = f"viz frontend ({entry})"
        if bundle_present:
            version = (
                str(metadata.get("constellation_version", "unknown"))
                if metadata
                else "unknown"
            )
            rows.append((name, "ok", version, str(entry_dir)))
        else:
            rows.append(
                (
                    name,
                    "not installed",
                    "—",
                    "(run: constellation viz install-frontend --from <tarball>)",
                )
            )
    return rows


def _doctor_percolator_rows() -> list[tuple[str, str, str, str]]:
    """Whether the Percolator build an EncyclopeDIA search uses by default
    can start here; no row when the jar is not installed.

    The build is unpacked from the jar at run time, so there is nothing
    to locate. The one thing that stops it is known and cheap to test:
    the bundled Linux 3.01 needs the legacy vsyscall page, which a kernel
    booted with ``vsyscall=none`` (WSL2) does not map. A search on such a
    machine scores the whole run and then dies in Percolator.
    """
    if try_find("encyclopedia") is None:
        return []
    from constellation.massspec.search.encyclopedia.percolator import (
        default_percolator_version,
        percolator_blocker,
    )

    version = default_percolator_version()
    if percolator_blocker() is None:
        return [("percolator", "ok", version, "bundled in the encyclopedia jar")]
    return [
        (
            "percolator",
            "blocked",
            version,
            "the jar's default build cannot run on a vsyscall=none kernel; "
            "`massspec search` refuses and lists the fixes "
            "(--percolator-version v3-05 or a path, or boot with vsyscall=emulate)",
        )
    ]


def _doctor_jchronologer_rows() -> list[tuple[str, str, str, str]]:
    """Whether JChronologer's models (EncyclopeDIA's predictor, run by
    ``predict-library --backend jchronologer``) can be read from the
    installed EncyclopeDIA; no row when EncyclopeDIA is not installed.

    Reads the jar's member list and hashes the members, but loads no
    model: ``ok`` means every model is the one Constellation was checked
    against; ``unverified`` a JChronologer it was not checked against (or a
    member whose hash differs); ``missing`` no JChronologer jar where the
    EncyclopeDIA manifest says.
    """
    handle = try_find("encyclopedia")
    if handle is None:
        return []
    from constellation.massspec.library.jchronologer import locate_bundle
    from constellation.massspec.tokenize.jchronologer import UnknownModelError
    from constellation.thirdparty.encyclopedia import MINIMUM_VERSION
    from constellation.thirdparty.registry import meets_min_version

    # The install the encyclopedia row reports on, not a second lookup.
    if not meets_min_version(handle):
        return [(
            "jchronologer", "missing", "-",
            f"EncyclopeDIA {handle.version} is older than {MINIMUM_VERSION}, the first to ship JChronologer's models",
        )]
    try:
        bundle = locate_bundle(encyclopedia=handle)
    except FileNotFoundError as exc:
        return [("jchronologer", "missing", "-", str(exc))]
    except UnknownModelError as exc:
        return [("jchronologer", "unverified", "-", str(exc))]
    try:
        for role in bundle.models:
            bundle.read(role, "model")
            bundle.read(role, "preprocessing")
    except UnknownModelError as exc:
        return [("jchronologer", "unverified", bundle.version, str(exc))]
    return [("jchronologer", "ok", bundle.version, f"{bundle.jar} ({len(bundle.models)} models)")]


def _doctor_koina_row() -> tuple[str, str, str, str]:
    """Report local readiness for the Koina prediction backend.

    Deliberately **never touches the network**: `doctor` is run on
    offline machines and in CI, and a row that hangs on a gRPC connect
    or reports "down" because the user is on a plane would be worse than
    useless. It answers only "is koinapy importable, and where would we
    connect to" — the server itself is probed when a prediction actually
    runs.
    """
    from constellation.massspec.library.koina.client import resolve_server

    server = resolve_server()
    try:
        from importlib.metadata import version

        koinapy_version = version("koinapy")
    except Exception:
        return (
            "koina",
            "missing",
            "-",
            f"koinapy not installed (pip install 'constellation-bio[ms]'); "
            f"would use {server}",
        )
    return ("koina", "ok", koinapy_version, server)


def _doctor_reference_cache_row() -> tuple[str, str, str, str]:
    """Report on the per-user reference cache.

    Status: ``ok`` if at least one installed reference parses; ``empty``
    if the cache root exists but has no entries; ``warn`` if any entry
    has issues (dangling current symlink, missing meta.toml, leftover
    ``.partial/`` scratch dirs).
    """
    from constellation.sequencing.reference.handle import (
        cache_root,
        format_size,
        list_installed,
    )

    root = cache_root()
    name = "reference cache"
    # An empty/missing cache is expected on a fresh install — report "ok"
    # so doctor doesn't fail CI for users who haven't fetched anything yet.
    if not root.is_dir():
        return (name, "ok", "0 refs", f"(not yet populated: {root})")
    entries = list_installed()
    warnings = _cache_integrity_warnings(root)
    total_size = sum((e.size_bytes or 0) for e in entries)
    if not entries and not warnings:
        return (name, "ok", "0 refs", f"(no installs under {root})")
    if warnings:
        # Surface a one-line warning; full detail visible via `reference list`.
        first = warnings[0]
        suffix = f" (+{len(warnings) - 1} more)" if len(warnings) > 1 else ""
        return (
            name,
            "warn",
            f"{len(entries)} refs",
            f"{root} — {first}{suffix}",
        )
    return (
        name,
        "ok",
        f"{len(entries)} refs",
        f"{format_size(total_size)} at {root}",
    )


def _doctor_taxonomy_row() -> tuple[str, str, str, str]:
    """Single-line summary of the active taxonomy source + count."""
    name = "taxonomy"
    try:
        from constellation.core.taxonomy import (
            TaxonomyResolver,
            resolve_current,
            taxonomy_root,
        )
    except Exception as exc:  # pragma: no cover — import error path
        return (name, "warn", "—", f"import error: {exc}")

    root = taxonomy_root()
    try:
        r = TaxonomyResolver.auto()
    except Exception as exc:  # pragma: no cover — corrupt bundle
        return (name, "warn", "—", f"resolver init failed: {exc}")

    source = str(r.source_meta().get("source", "?"))
    n_taxa = r.n_taxa()
    if source.startswith("constellation-v1"):
        suffix = f"bundled starter ({root} empty — run `taxonomy update`)"
    else:
        current = resolve_current(root)
        suffix = f"{source} at {current or root}"
    return (name, "ok", f"{n_taxa} taxa", suffix)


def _doctor_catalogs_row() -> tuple[str, str, str, str]:
    """Single-line summary of installed assembly catalogs."""
    name = "catalogs"
    try:
        from constellation.catalog import catalogs_root, list_installed
    except Exception as exc:  # pragma: no cover
        return (name, "warn", "—", f"import error: {exc}")

    root = catalogs_root()
    if not root.exists():
        return (
            name,
            "ok",
            "0 sources",
            f"(not yet populated: {root})",
        )
    bundles = list_installed(root=root)
    if not bundles:
        return (name, "ok", "0 sources", f"(empty: {root})")
    total = sum(b.table.num_rows for b in bundles)
    by_src = sorted({b.source for b in bundles})
    return (
        name,
        "ok",
        f"{len(bundles)} bundles",
        f"{', '.join(by_src)} — {total} rows at {root}",
    )


def _doctor_annotation_rows() -> list[tuple[str, str, str, str]]:
    """The annotation engine's databases and its in-process tools."""
    rows: list[tuple[str, str, str, str]] = []
    try:
        from constellation.annotation.databases import DATABASES, databases_root, installed
    except Exception as exc:  # pragma: no cover
        return [("databases", "warn", "—", f"import error: {exc}")]
    for name in sorted(DATABASES):
        try:
            found = installed(name)
        except Exception as exc:  # a broken install, reported, not raised
            rows.append((name, "warn", "—", f"{exc}"))
            continue
        if not found:
            rows.append(
                (name, "ok", "—", f"(not fetched: constellation databases fetch {name}; {databases_root()})")
            )
            continue
        db = found[-1]
        where = f"{db.dir / 'data' if db.files else db.data_path}" + (
            " (legacy reference install)" if db.legacy else ""
        )
        rows.append((name, "ok", db.release, where))
    # metapredict runs in-process (the disorder annotator): report the
    # installed package without importing it (it loads torch).
    from importlib import metadata

    try:
        version = metadata.version("metapredict")
    except metadata.PackageNotFoundError:
        rows.append(("metapredict", "not found", "—", "(pip install 'metapredict>=3')"))
    else:
        status = "ok" if int(version.split(".")[0]) >= 3 else "too old"
        rows.append(("metapredict", status, version, "python package (in-process)"))
    # pyhmmer runs in-process (the pfam annotator), pinned to the minor
    # version its fields were surveyed under.
    try:
        version = metadata.version("pyhmmer")
    except metadata.PackageNotFoundError:
        rows.append(("pyhmmer", "not found", "—", "(pip install 'pyhmmer>=0.12.3,<0.13')"))
    else:
        parts = tuple(int(x) for x in version.split(".")[:3] if x.isdigit())
        status = "ok" if (0, 12, 3) <= parts < (0, 13) else "unsupported"
        rows.append(("pyhmmer", status, version, "python package (in-process)"))
    return rows


def _cache_integrity_warnings(root) -> list[str]:
    """Walk the cache and collect human-readable warning lines."""
    from constellation.sequencing.reference.handle import (
        CURRENT_SYMLINK,
        CURRENT_TEXTFILE,
        META_FILENAME,
    )

    warnings: list[str] = []
    for organism_dir in sorted(root.iterdir()):
        if not organism_dir.is_dir():
            continue
        # Dangling current symlink?
        sym = organism_dir / CURRENT_SYMLINK
        if sym.is_symlink() and not sym.exists():
            warnings.append(f"dangling current symlink: {sym}")
        # current.txt without matching dir?
        txt = organism_dir / CURRENT_TEXTFILE
        if txt.exists():
            target = (organism_dir / txt.read_text(encoding="utf-8").strip())
            if not target.is_dir():
                warnings.append(f"stale current.txt: {txt} → {target}")
        for entry in organism_dir.iterdir():
            name = entry.name
            if name in (CURRENT_SYMLINK, CURRENT_TEXTFILE):
                continue
            if name.endswith(".partial"):
                warnings.append(f"leftover partial fetch: {entry}")
                continue
            if name.endswith(".lock"):
                continue
            if entry.is_dir() and not entry.is_symlink():
                if not (entry / META_FILENAME).exists():
                    warnings.append(f"missing meta.toml: {entry}")
    return warnings


def _cmd_not_wired(name: str) -> Callable[[argparse.Namespace], int]:
    def handler(_args: argparse.Namespace) -> int:
        print(
            f"subcommand `{name}` is scaffolded but not implemented yet. "
            "See the 90-day roadmap in CLAUDE.md.",
            file=sys.stderr,
        )
        return 2

    return handler


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="constellation")
    subs = parser.add_subparsers(dest="subcommand", required=True)

    p_doctor = subs.add_parser("doctor", help="Report third-party tool status")
    p_doctor.set_defaults(func=_cmd_doctor)

    # Sequencing transcriptomics pipeline (S1 — demultiplex shipped).
    _build_transcriptome_parser(subs)

    # Genome assembly pipeline (HiFiASM + Dorado + RagTag) + top-level
    # `basecall` (cross-modal — genomics + transcriptomics).
    _build_genome_parser(subs)
    _build_basecall_parser(subs)

    # Reference imports / fetch / summary / validate.
    _build_reference_parser(subs)

    # Taxonomy + catalog management.
    _build_taxonomy_parser(subs)
    _build_catalog_parser(subs)

    # The databases the annotation engine searches (SwissProt).
    from constellation.cli.databases import build_parser as _build_databases_parser
    _build_databases_parser(subs)
    # The annotation cache's stores (what `transcriptome annotate --use` names).
    from constellation.cli.annotation import build_parser as _build_annotation_parser
    _build_annotation_parser(subs)

    # Mass-spectrometry workflows (EncyclopeDIA jar wrappers + the novel
    # peptide classifier + DIA collision filter). Lazy import so the
    # massspec parser dependencies (which currently are pure-stdlib +
    # already-merged Constellation modules) don't slow `--help` for
    # unrelated subcommands.
    from constellation.massspec.cli import build_parser as _build_massspec_parser
    _build_massspec_parser(subs)

    # Cross-modality orchestrator: protein counts → predicted .dlib →
    # GPF library → per-injection searches → quant report → novel
    # peptide classifications. Single-purpose top-level verb (no
    # ``pipeline`` umbrella) per the project's "≥2 workflows before
    # an umbrella" rule — when a second cross-modality workflow lands,
    # this and that can collapse under a shared umbrella.
    from constellation.cli.transcriptome_to_proteome import (
        build_parser as _build_t2p_parser,
    )
    _build_t2p_parser(subs)

    # Visualization subtree — `constellation viz genome --reference <handle> ...`.
    # The full `[viz]` extras (fastapi / uvicorn / datashader) are
    # only required when the user actually invokes a viz subcommand;
    # the parser registration is cheap import-wise.
    from constellation.viz.cli import (
        build_dashboard_parser as _build_dashboard_parser,
    )
    from constellation.viz.cli import build_parser as _build_viz_parser
    _build_viz_parser(subs)
    # Top-level `constellation dashboard` (also the bare-argv default).
    _build_dashboard_parser(subs)

    # Placeholders so `--help` advertises the intended surface. Wire as
    # the underlying modules are ported.
    for name, summary in [
        ("mzpeak", "Convert raw MS files to Parquet-backed mzpeak (TODO)"),
        # `koina` is deliberately absent: Koina prediction ships as
        # `massspec predict-library --backend koina`, beside the
        # EncyclopeDIA backend it shares an argument surface with. A
        # second top-level entry point would drift from it.
        ("pod5", "Ingest POD5 signal to Parquet (TODO)"),
        ("structure", "Prepare structures for MD (TODO)"),
        # `basecall` is now top-level (real); `assemble` / `scaffold` /
        # `polish` are now `constellation genome {assemble,scaffold,polish}`.
        ("annotate", "BUSCO + repeat / telomere annotation (TODO)"),
        ("project", "Initialize / inspect a Constellation project (TODO)"),
    ]:
        p = subs.add_parser(name, help=summary)
        p.set_defaults(func=_cmd_not_wired(name))

    return parser


def _build_transcriptome_parser(subs) -> None:
    """Wire the ``constellation transcriptome ...`` sub-tree.

    S1 ships ``demultiplex`` (segments + classifies + barcode-assigns +
    ORF-predicts + builds count matrix). ``cluster`` is a future
    placeholder. Each subcommand defers its real handler until imported,
    so the top-level CLI stays cheap to load.
    """
    p_tx = subs.add_parser(
        "transcriptome",
        help="Long-read cDNA / direct-RNA pipeline",
    )
    tx_subs = p_tx.add_subparsers(dest="tx_subcommand", required=True)

    p_dem = tx_subs.add_parser(
        "demultiplex",
        help=(
            "Segment + classify + barcode-assign + ORF-predict + count "
            "matrix; replaces NanoporeAnalysis transcriptome_nf"
        ),
    )
    p_dem.add_argument(
        "--reads",
        required=True,
        nargs="+",
        help=(
            "path(s) to Dorado-emitted SAM or BAM. Accepts: a single "
            "file, multiple files, or a directory (auto-globs *.bam "
            "and *.sam). Multi-file mode requires the samples TSV to "
            "include a 'file' column tying each (sample_id, barcode_id) "
            "to its source file."
        ),
    )
    p_dem.add_argument(
        "--sample-metadata",
        default=None,
        metavar="TSV",
        help=(
            "typed columns per sample (a genotype, an age), kept in "
            "<output-dir>/samples/ and carried into the atlas. First column "
            "sample_name, one row per sample; every other column is name or "
            "name:type with type string, int, float, bool or category (an "
            "undeclared column is a string). Empty cells are null."
        ),
    )
    p_dem.add_argument(
        "--library-design",
        default="cdna_wilburn_v1",
        help="LibraryDesign name (see designs.available_designs())",
    )
    p_dem.add_argument(
        "--samples",
        required=True,
        help=(
            "TSV mapping reads → samples. Required columns: "
            "sample_name (str) + barcode_id (int, 0-indexed into the "
            "design's barcode panel). Optional: 'file' (enables "
            "multi-file mode — each row's file cell matches a basename "
            "or path under --reads), 'description'. Header row is "
            "required. sample_id is auto-assigned per unique "
            "sample_name; rows sharing a sample_name aggregate into "
            "one sample with multiple (file, barcode) edges, which is "
            "how multi-barcode multiplexing and multi-flowcell "
            "aggregation are expressed. The resolved Samples container "
            "is persisted under <output-dir>/samples/ so downstream "
            "stages (align, cluster) don't need --samples re-supplied. "
            "Think about it here: give each biological individual one "
            "sample_name and let its technical replicates share it. The "
            "de novo clusterer (cluster --mode em-*) treats samples as "
            "independent individuals and splits a site whose allele share "
            "differs between them, so its reference depends on this sheet; "
            "cluster --sample-units can regroup samples later without "
            "re-demultiplexing."
        ),
    )
    p_dem.add_argument(
        "--output-dir",
        required=True,
        help="output directory (created if missing)",
    )
    p_dem.add_argument(
        "--acquisition-id",
        type=int,
        default=1,
        help="acquisition_id stamped onto every read (default 1)",
    )
    p_dem.add_argument(
        "--min-aa-length",
        type=int,
        default=60,
        help=(
            "minimum protein length (in amino acids) for ORF prediction "
            "(default 60 — matches NanoporeAnalysis _fixed1 baseline)"
        ),
    )
    p_dem.add_argument(
        "--min-protein-count",
        type=int,
        default=2,
        help=(
            "drop proteins with fewer than this many total reads from "
            "the FASTA / counts.tab (default 2 — matches NanoporeAnalysis "
            "_fixed1 baseline)"
        ),
    )
    p_dem.add_argument(
        "--threads",
        type=int,
        default=1,
        help=(
            "number of worker processes for the demux stage (default 1; "
            "≥2 enables ProcessPoolExecutor fan-out — replaces NA's "
            "Nextflow per-batch parallelism)"
        ),
    )
    p_dem.add_argument(
        "--batch-size",
        type=int,
        default=100_000,
        help=(
            "rows per demux worker batch (default 100000, matches NA's "
            "transcriptome_nf default)"
        ),
    )
    p_dem.add_argument(
        "--resume",
        action="store_true",
        help=(
            "skip stages whose output is already present + marked "
            "complete; rerun missing shards in partially-written stages"
        ),
    )
    p_dem.add_argument(
        "--progress",
        action="store_true",
        help="print one-line progress events to stderr",
    )
    p_dem.add_argument(
        "--emit-fastq",
        action="store_true",
        help=(
            "after demux + resolve, write one gzipped FASTQ per sample to "
            "<output-dir>/fastq/<sample_name>.fq.gz (transcript-trimmed, "
            "Complete-status reads only; aggregates across all "
            "(acquisition, barcode) edges sharing sample_id). Safe to add on "
            "a re-run with --resume — the demux + resolve stages skip and "
            "only the FASTQ emission stage executes."
        ),
    )
    p_dem.set_defaults(func=_cmd_transcriptome_demultiplex)

    # ── transcriptome align — Mode A reference-guided gene counting ──
    p_aln = tx_subs.add_parser(
        "align",
        help=(
            "Align demuxed reads to a reference + filter + count reads "
            "per gene (Mode A). Future: Mode B de novo clustering "
            "shares the same verb (auto-dispatched on --reference presence)."
        ),
    )
    p_aln.add_argument(
        "--demux-dir",
        required=True,
        help=(
            "directory written by `constellation transcriptome demultiplex` "
            "— provides read_demux/, manifest.json (with input BAM paths), "
            "and the implicit acquisition map"
        ),
    )
    p_aln.add_argument(
        "--reference",
        default=None,
        help=(
            "reference cache handle, e.g. `homo_sapiens@ensembl-111` (or a "
            "bare organism slug when defaults.toml resolves it). The handle "
            "is resolved against the per-user reference cache populated by "
            "`constellation reference fetch` / `import`. Presence selects "
            "Mode A; absence errors with the Mode B not-yet-implemented "
            "message. For an off-cache ad-hoc reference dir, use "
            "`--reference-dir <PATH>` instead (escape hatch)."
        ),
    )
    p_aln.add_argument(
        "--reference-dir",
        default=None,
        help=(
            "escape hatch — bare path to a `genome/` + `annotation/` "
            "reference root, used for one-off runs against a reference "
            "that hasn't been imported into the cache. Mutually exclusive "
            "with `--reference`. Manifests written this way omit the "
            "`reference_handle` field and cannot be opened in the genome "
            "browser dashboard until the reference is imported via "
            "`constellation reference import`."
        ),
    )
    p_aln.add_argument("--output-dir", required=True)
    p_aln.add_argument("--threads", type=int, default=1)
    p_aln.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="records per BAM-decode worker chunk (default 100000)",
    )
    p_aln.add_argument(
        "--min-length",
        type=int,
        default=300,
        help="minimum reference span (bp); default 300",
    )
    p_aln.add_argument(
        "--min-aligned-fraction",
        type=float,
        default=0.85,
        help=(
            "minimum aligned-bp / read-length per SAM v1 §1.4.6; "
            "default 0.85 (tighter than ENCODE's 0.7 published floor — "
            "appropriate for clean full-length cDNA libraries)"
        ),
    )
    p_aln.add_argument(
        "--min-mapq",
        type=int,
        default=0,
        help="minimum minimap2 MAPQ (default 0 — no filter)",
    )
    p_aln.add_argument(
        "--allow-antisense",
        action="store_true",
        help="keep antisense alignments at the gene-overlap step",
    )
    p_aln.add_argument(
        "--min-overlap-fraction",
        type=float,
        default=0.5,
        help=(
            "minimum overlap_bp / ref_span at the gene-overlap step "
            "(default 0.5)"
        ),
    )
    p_aln.add_argument(
        "--matrix-format",
        choices=("count", "tpm", "both", "none"),
        default="both",
        help=(
            "wide gene × sample TSV outputs to write alongside "
            "feature_quant.parquet: 'count' → gene_counts.tsv only, "
            "'tpm' → gene_tpm.tsv only, 'both' (default) → both, "
            "'none' → skip the wide TSV writes (parquet still emitted)"
        ),
    )
    p_aln.add_argument(
        "--matrix-min-count",
        type=int,
        default=0,
        help=(
            "drop gene rows whose summed count across all samples is "
            "below this threshold (default 0 — keep all annotated "
            "genes including zero-observation rows for stable indexing)"
        ),
    )
    # Alignment-derived intermediates. Block extraction + intron
    # clustering run by default — they're a structural characteristic
    # of mapping transcripts to a genome, not an opt-in. The --no-*
    # flags exist for diagnostic / footprint-sensitive runs.
    p_aln.add_argument(
        "--no-cluster-junctions",
        action="store_true",
        help=(
            "skip the support-ranked intron-clustering pass. introns.parquet "
            "still emits, but each row gets intron_id=row_index and "
            "is_intron_seed=True (each observed position is its own "
            "singleton cluster — equivalent to --intron-tolerance-bp 0). "
            "Use for diagnostic comparisons against unclustered Dorado "
            "output; not the recommended default."
        ),
    )
    p_aln.add_argument(
        "--intron-tolerance-bp",
        type=int,
        default=5,
        help=(
            "absorption window for the intron clustering pass — a raw "
            "junction at (d, a) is absorbed into an existing seed at "
            "(d_s, a_s) iff |d-d_s| <= W AND |a-a_s| <= W on both axes. "
            "Default 5 absorbs basecaller jitter while preserving genuine "
            "alt-5'SS / alt-3'SS events."
        ),
    )
    p_aln.add_argument(
        "--intron-motif-priority",
        type=str,
        default="GT-AG,GC-AG,AT-AC",
        help=(
            "comma-separated motif tiebreak order for intron clustering. "
            "Earlier entries win on read_count ties. Default GT-AG,GC-AG,"
            "AT-AC follows the canonical splice biology hierarchy."
        ),
    )
    p_aln.add_argument(
        "--no-coverage",
        action="store_true",
        help=(
            "skip writing coverage.parquet — the RLE-encoded per-(contig, "
            "sample) depth track. When --no-derived-annotation is also "
            "set, the in-memory pile-up isn't computed at all (saves "
            "resolve-stage time); otherwise it's computed for the "
            "derived-annotation pass but not persisted."
        ),
    )
    p_aln.add_argument(
        "--no-derived-annotation",
        action="store_true",
        help=(
            "skip the derived-annotation pass. When set, "
            "derived_annotation/ + block_exon_assignments.parquet + "
            "exon_psi.parquet are NOT written."
        ),
    )
    p_aln.add_argument(
        "--min-exon-depth",
        type=int,
        default=5,
        help=(
            "derived-annotation: minimum per-position coverage depth "
            "to seed an exon candidate. Default 5."
        ),
    )
    p_aln.add_argument(
        "--min-intron-read-count",
        type=int,
        default=3,
        help=(
            "derived-annotation: minimum reads supporting an intron "
            "cluster (group_by(intron_id).sum(read_count)) to treat it "
            "as a trusted boundary. Default 3."
        ),
    )
    p_aln.add_argument(
        "--emit-cs-tags",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "write alignment_cs/ partitioned dataset preserving "
            "minimap2's cs:long string per alignment. Required by "
            "'transcriptome cluster --build-consensus' for base-resolution "
            "PWM accumulation AND by the genome browser's read pile-up "
            "track for per-base mismatch glyphs. On by default; "
            "--no-emit-cs-tags opts out and emits a stderr warning that "
            "read pile-up visualization is disabled for this run."
        ),
    )
    p_aln.add_argument(
        "--intron-min-bp",
        type=int,
        default=25,
        help=(
            "CIGAR D operations >= this length break a block (used as "
            "intron proxy for assembly-vs-genome where minimap2 emits "
            "D rather than N). Default 25; ignored on the cs:long path "
            "which has its own splice operator."
        ),
    )
    # minimap2 splice-mode tuning. The base splice flags (-ax splice -uf
    # --cs=long --secondary=no) always apply; these add organism-aware
    # caps + escape hatches on top. See
    # constellation/sequencing/align/presets.py for the resolver.
    p_aln.add_argument(
        "--organism-profile",
        choices=("compact_eukaryote", "intermediate_eukaryote", "animal"),
        default=None,
        help=(
            "minimap2 splice-mode preset bundle. compact_eukaryote "
            "(Pichia / yeast / fungi: -G 5000 -C 5), intermediate_eukaryote "
            "(Drosophila / C. elegans / Arabidopsis: -G 50000 -C 5), "
            "animal (mouse / human: -G 200000 -C 5). Default None leaves "
            "minimap2's stock splice defaults in place — usually wrong "
            "for anything but vertebrates."
        ),
    )
    p_aln.add_argument(
        "--max-intron-length",
        type=int,
        default=None,
        help=(
            "minimap2 -G override. Caps the maximum intron length the "
            "splice DP will insert. Overrides the preset value when both "
            "are supplied. Pichia: ~5000; yeast: ~3000; mammals: ~200000."
        ),
    )
    p_aln.add_argument(
        "--non-canonical-cost",
        type=int,
        default=None,
        help=(
            "minimap2 -C override. Score penalty for non-canonical splice "
            "motifs. Default (preset) is 5; raise to disfavor cryptic "
            "junctions more aggressively. 0 = no penalty (minimap2 stock)."
        ),
    )
    p_aln.add_argument(
        "--junc-bed",
        type=str,
        default=None,
        help=(
            "Path to a BED file of annotated junctions to hint minimap2. "
            "Emits --junc-bed PATH; pairs with --junc-bonus to weight "
            "annotated junctions over de novo discoveries."
        ),
    )
    p_aln.add_argument(
        "--junc-bonus",
        type=int,
        default=None,
        help=(
            "minimap2 --junc-bonus N. Score bonus for junctions matching "
            "the --junc-bed file. Only meaningful with --junc-bed."
        ),
    )
    p_aln.add_argument(
        "--minimap2-extra",
        type=str,
        default=None,
        help=(
            "Raw minimap2 extra-args escape hatch (shlex-split). Use for "
            "flags not exposed as kwargs (e.g. --splice-flank=no, -k 14). "
            "Conflicts with the explicit kwarg-managed flags (-G, -C, "
            "--junc-bed, --junc-bonus) raise an error."
        ),
    )
    p_aln.add_argument(
        "--report",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "auto-emit a diagnostic report (report.md + figures/*.svg) "
            "under <output-dir>/diagnostics/ after the resolve stage. "
            "Pass --no-report to skip. Report generation failures are "
            "logged but never break a successful align run."
        ),
    )
    p_aln.add_argument("--resume", action="store_true")
    p_aln.add_argument("--progress", action="store_true")
    p_aln.set_defaults(func=_cmd_transcriptome_align)

    # ── Cluster (Phase 2 genome-guided shipped; --mode de-novo TBD) ──
    p_cluster = tx_subs.add_parser(
        "cluster",
        help=(
            "group reads into transcript / isoform clusters. "
            "Phase 2 --mode genome-guided is wired; --mode de-novo "
            "(Phase 3) and --mode validate (Phase 4) reserved."
        ),
    )
    p_cluster.add_argument(
        "--align-dir",
        required=False,
        default=None,
        help=(
            "directory produced by `transcriptome align` "
            "(must contain alignments/ + alignment_blocks/ + introns.parquet). "
            "Required for --mode genome-guided; ignored for --mode de-novo."
        ),
    )
    p_cluster.add_argument(
        "--demux-dir",
        required=True,
        help="S1 demux output dir; supplies reads/ + read_demux/.",
    )
    p_cluster.add_argument(
        "--reference",
        default=None,
        help=(
            "reference cache handle (e.g. `homo_sapiens@ensembl-111`); "
            "required when --build-consensus is set, and otherwise inherits "
            "from the upstream align manifest. For an off-cache ad-hoc "
            "reference dir, use `--reference-dir <PATH>` (escape hatch)."
        ),
    )
    p_cluster.add_argument(
        "--reference-dir",
        default=None,
        help=(
            "escape hatch — bare path to a `genome/` + `annotation/` "
            "reference root. Mutually exclusive with `--reference`. "
            "Manifests written this way omit `reference_handle` and "
            "cannot be opened in the genome browser dashboard."
        ),
    )
    p_cluster.add_argument(
        "--output-dir",
        required=True,
        help="cluster output dir (clusters.parquet, cluster.fa, ...).",
    )
    p_cluster.add_argument(
        "--mode",
        # The first four are canonical. `em` is an accepted under-specified
        # spelling of em-orf; the last two are the pre-rename spellings,
        # accepted so existing scripts and manifests keep working.
        choices=(
            "genome",
            "kmer",
            "em-orf",
            "em-kmer",
            "em",
            "genome-guided",
            "de-novo",
        ),
        default="genome",
        metavar="{genome,kmer,em-orf,em-kmer}",
        help=(
            "clustering mode, named for the MECHANISM rather than the "
            "provenance. genome keys on splicing topology against a "
            "reference; kmer is reference-free connected components over a "
            "minimizer + edit-distance graph; em-orf and em-kmer both iterate "
            "align -> refine to converged reference transcripts and differ "
            "only in how round 1 is SEEDED — one template per distinct ORF, "
            "or one per read cluster. At 9.4M reads kmer seeding is 4.4x "
            "fewer templates and a 2.9 h round-1 E-step against 13.95 h, at "
            "the same gene agreement. 'em' is accepted for em-orf; "
            "'genome-guided' and 'de-novo' are deprecated aliases for genome "
            "and kmer."
        ),
    )
    # ── em (--mode em) flags ────────────────────────────────────────
    p_cluster.add_argument(
        "--rounds",
        type=int,
        default=6,
        help="em: EM rounds to run. On --resume this is how many MORE, and "
        "--resume --rounds 0 runs only the final stage (graph, merge, "
        "rebuild, outputs) from the last finished round. At "
        "9.4M reads the templates stopped changing at round 6 (reference "
        "length, ORF length and fidelity flat from 6 to 12).",
    )
    p_cluster.add_argument(
        "--stop-frac-changed",
        type=float,
        default=0.005,
        help="em: stop when fewer than this fraction of reads change template, "
        "measured LINEAGE-AWARE so a read whose template merely split "
        "does not count.",
    )
    p_cluster.add_argument(
        "--p-floor",
        type=float,
        default=0.97,
        help="em: absolute admission floor on n_match/aln_len. A read with no "
        "candidate above it is emitted unassigned rather than forced "
        "somewhere. This is the pipeline's only absolute quality gate.",
    )
    p_cluster.add_argument(
        "--end-tolerance",
        type=_end_tolerance_arg,
        default=None,
        metavar="NT|none",
        help="em: how far (nt) each end of a read may lie from its template's "
        "for the read to join it (default 30). The EM removes sequencing "
        "error only: a shorter or longer molecule (template-switching "
        "artefact, another start or cleavage site, degradation) is a "
        "relation between templates, answered after clustering by the "
        "graph's `contained` edges. Also bounds --mode em-kmer's seed "
        "overhangs (unless given), the final rebuild and the graph's "
        "`equivalent` relation. 'none' turns the rule off (node ends still "
        "follow their reads' medians, MStepParams.node_extent).",
    )
    p_cluster.add_argument(
        "--minimap2-n",
        type=int,
        default=500,
        help="em: minimap2 -N. A CORRECTNESS parameter, not a cost one — the "
        "candidate pool must hold every template within --p-floor, and "
        "minimap2 truncates by score, so a truncated pool means the "
        "ranking arbitrated over an arbitrary subset. Raise it if the "
        "saturation warning fires.",
    )
    p_cluster.add_argument(
        "--template-graph",
        choices=("rounds", "final", "off"),
        default=None,
        help="em: relate the templates to each other after the M-step — which "
        "are the same transcript within an end tolerance (`equivalent`), which "
        "are contained in which (`contained`) — by kmer candidates and two "
        "edlib infix alignments per pair. 'rounds' (default) does it for every "
        "round's nodes and writes rounds/rNN/graph/edges.parquet plus "
        "cluster_edges.parquet; 'final' only for the last round's; 'off' runs "
        "nothing at all after the M-step. A report: nothing is collapsed "
        "unless --merge is passed.",
    )
    p_cluster.add_argument(
        "--merge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="em: collapse the pairs the merge predicate accepts, between "
        "rounds and in the final output (default: --merge, unless "
        "--template-graph off). Between rounds the deepest member survives "
        "and the next M-step rebuilds its consensus; in the final output the "
        "deepest survives too, and its consensus is rebuilt here from the "
        "pooled reads of the group before its ORF is called. Measured on "
        "9.4M reads: protein recovery flat against --no-merge, node growth "
        "between rounds nearly stopped.",
    )
    p_cluster.add_argument(
        "--merge-max-edits",
        type=int,
        default=None,
        help="em: a pair is mergeable only within this many edits over the "
        "span the two share (default 2). An absolute count like the end "
        "tolerances — a fraction lets two differences through above 2 kb and "
        "blocks them below. 2 is the conservative point of a 1-6 sweep: "
        "substitutions carry alleles, so a larger cap wants to be edit-type-"
        "aware rather than a bigger number. The graph's edit budget follows "
        "it (min_budget = max(3, this)), so the identity floor can never "
        "block a merge the cap allows. Defines the `mergeable` column whether "
        "or not the run merges.",
    )
    p_cluster.add_argument(
        "--merge-5p-tolerance",
        type=int,
        default=None,
        help="em: nt by which a mergeable pair's 5' ends may differ (default: "
        "--graph-5p-tolerance, which it may not exceed).",
    )
    p_cluster.add_argument(
        "--merge-3p-tolerance",
        type=int,
        default=None,
        help="em: nt by which a mergeable pair's 3' ends may differ (default: "
        "--graph-3p-tolerance, which it may not exceed).",
    )
    p_cluster.add_argument(
        "--merge-min-reads",
        type=int,
        default=None,
        help="em: a pair is mergeable only if both templates hold at least "
        "this many reads (default 0: no depth gate).",
    )
    p_cluster.add_argument(
        "--merge-siblings",
        action="store_true",
        help="em: let templates an M-step split apart be merged again. Off by "
        "default: 51.6%% of the old merge's pairs were exactly that, a "
        "split/merge cycle moving ~7.5%% of reads a round. Templates that are "
        "the same (equivalent, no edits) are mergeable either way.",
    )
    p_cluster.add_argument(
        "--merge-from-round",
        type=int,
        default=None,
        help="em, --merge only: merge after rounds >= this (default 1: every "
        "round).",
    )
    p_cluster.add_argument(
        "--graph-identity-floor",
        type=float,
        default=None,
        help="em: a pair is an edge only at or above this identity over the "
        "span the two share (default 0.99).",
    )
    p_cluster.add_argument(
        "--graph-5p-tolerance",
        type=int,
        default=None,
        help="em: two templates are `equivalent` when neither reaches more "
        "than this many nt beyond the other at the 5' end (default 30; "
        "min(30, length // 10) below 300 nt).",
    )
    p_cluster.add_argument(
        "--graph-3p-tolerance",
        type=int,
        default=None,
        help="em: the same at the 3' end (default 30).",
    )
    # Removed. Kept so that passing one says what replaced it, which
    # argparse's "unrecognized arguments" would not.
    p_cluster.add_argument(
        "--p-merge", type=float, default=None, help=argparse.SUPPRESS
    )
    p_cluster.add_argument(
        "--merge-min-coverage", type=float, default=None, help=argparse.SUPPRESS
    )
    p_cluster.add_argument(
        "--estep-aligner",
        choices=("minimap2", "edlib", "native"),
        default="minimap2",
        help="em: the E-step's base aligner. 'minimap2' (default) base-aligns "
        "every candidate with minimap2 -c. 'edlib' is the two-pass path: "
        "minimap2 without -c shortlists on chaining score, and only the "
        "shortlist is base-aligned with edlib (~67%% of E-step wall time "
        "was -c). 'native' replaces the candidate SOURCE as well: "
        "Constellation's own minimizer join supplies the candidates with no "
        "minimap2 anywhere — minimap2 masks high-frequency minimizers as "
        "repeats, and here those are usually near-duplicate templates the "
        "loop has not consolidated yet, exactly what the E-step must see. "
        "Alignment, admission and ranking are the edlib path's, unchanged. "
        "Both are opt-in until their operating points are measured.",
    )
    p_cluster.add_argument(
        "--estep-shortlist-k",
        type=int,
        default=None,
        help="em, --estep-aligner edlib/native only: at most this many "
        "candidates per read are base-aligned, by the shortlist key "
        "(chaining score under edlib, shared probes under native), ties to "
        "the better-supported template so dense templates absorb reads "
        "rather than fragment them (default 32). Each read's "
        "`shortlist_truncated` reports whether the cut could have changed "
        "its answer.",
    )
    p_cluster.add_argument(
        "--estep-shortlist-frac",
        type=float,
        default=None,
        help="em, --estep-aligner edlib/native only: a candidate is "
        "shortlisted only if its shortlist key is at least this fraction of "
        "the read's best (default 0.8). UNMEASURED operating point.",
    )
    p_cluster.add_argument(
        "--estep-align-workers",
        type=int,
        default=None,
        help="em, --estep-aligner edlib/native only: processes base-aligning "
        "the shortlist (default --threads). Under edlib they run "
        "concurrently with minimap2's chaining; under native they run the "
        "candidate join too.",
    )
    p_cluster.add_argument(
        "--estep-probes-per-read",
        type=int,
        default=None,
        help="em, --estep-aligner native only: probes per read in the "
        "candidate join, one per position stratum (default 32). Also the "
        "resolution of the shortlist key — shared probes cannot exceed it — "
        "so raising it is what lets the shortlist discriminate inside a "
        "deep family. Stamped: a resume under a different value is refused.",
    )
    p_cluster.add_argument(
        "--p-floor-quality-scale",
        type=float,
        default=None,
        help="em: let each read's admission floor ease with its own quality "
        "— min(--p-floor, 1 - SCALE * 10^(-Q/10)), so a read may miss its "
        "template by SCALE times its expected error rate before it is "
        "rejected. Unset (the default) every read is held to the flat "
        "--p-floor, under which a below-Q20 read cannot clear 0.97 against "
        "ANY template. UNCALIBRATED: run flat once — the E-step records "
        "every read's identity beside its quality — then set the scale from "
        "that run's data. A read with no quality keeps the flat floor.",
    )
    p_cluster.add_argument(
        "--index-batch-size",
        default="16G",
        help="em: minimap2 -I. Must exceed the template total: a multi-part "
        "index double-counts read mass AND breaks the query contiguity "
        "the E-step reducer's grouping depends on.",
    )
    p_cluster.add_argument(
        "--near-tie-delta-logl",
        type=float,
        default=5.0,
        help="em: how close in log-likelihood (nats) a candidate must be to "
        "the argmax for abundance to override it. ~5 is one "
        "discriminating substitution's worth of evidence.",
    )
    p_cluster.add_argument(
        "--support-ratio",
        type=float,
        default=20.0,
        help="em: how much more abundant a near-tie candidate must be to win. "
        "Deliberately extreme: the override should be rare and decisive.",
    )
    p_cluster.add_argument(
        "--near-tie-z",
        type=float,
        default=2.0,
        help="em: width of the AS shortlist the likelihood is computed over, "
        "in SDs of Binomial(L, e) mismatch noise. z=2 reproduces the "
        "hand-tuned band_abs=40 at the median 1.2 kb read.",
    )
    p_cluster.add_argument(
        "--read-error-rate",
        type=float,
        default=0.01,
        help="em: per-base error rate for the shortlist width.",
    )
    p_cluster.add_argument(
        "--seed-representative",
        default="longest-above-quality",
        choices=(
            "longest-above-quality",
            "median-length",
            "longest-template",
            "most-5p-flank",
            "most-replicated",
        ),
        help="em: which read of a seed group becomes the round-1 template. "
        "Default is the longest read clearing Q22 — quality selects read "
        "accuracy ~4x where length selects it not at all. One policy is "
        "em-orf only: most-5p-flank ranks on the ORF's position in the read, "
        "which kmer seeding has not predicted at election time.",
    )
    p_cluster.add_argument(
        "--min-seed-reads",
        type=int,
        default=1,
        help="em: drop seed groups (ORF groups / read clusters) below this "
        "many reads BEFORE the E-step. Keep at 1: a pre-E-step filter erases "
        "minority proteoforms before they can be tested, and there is no "
        "prune downstream to compensate. Under em-kmer, 2 is the extreme "
        "operating point — 112k templates and a 9-minute round-1 E-step at "
        "9.4M reads, but transcript template recall halves (0.52 vs 0.87).",
    )
    p_cluster.add_argument(
        "--fold-identity",
        type=float,
        default=None,
        help=(
            "em-orf: ORF-level fold identity for seed grouping. Default 0.97. "
            "Not used by --mode em-kmer, which has no ORF-level fold."
        ),
    )
    p_cluster.add_argument(
        "--max-members-per-template",
        type=int,
        default=20000,
        help="em: cap on PWM members per template, abundance-weighted. LPT "
        "cannot split one mega-template, so this is what bounds the "
        "M-step's critical path.",
    )
    p_cluster.add_argument(
        "--mstep-evidence",
        choices=["compact", "none"],
        default=None,
        help="em: what the M-step keeps beyond its nodes (default compact). "
        "Every template's record and its disagreement statistics are always "
        "written; compact adds each template's candidate columns, its "
        "significant covariance edges with their 2x2 counts, and per-read "
        "margins of the templates that split — the evidence the transcriptome "
        "browser reads. Report-only: changes no node.",
    )
    p_cluster.add_argument(
        "--mstep-workers",
        type=int,
        default=0,
        help="em: M-step pool size (0 = --threads).",
    )
    p_cluster.add_argument(
        "--coverage-route",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="em: let the M-step admit a candidate column for its covered "
        "read-set — an alternative start or end — as well as for a minor "
        "allele (default: --no-coverage-route). Off is the operating point "
        "every bench result since 2026-09-23 was measured at; with it the "
        "templates split on alleles and never on extent.",
    )
    # ── how much evidence an M-step split needs (2026-11-28) ─────────
    # Every flag defaults to None: a --split-profile sets them all, and a flag
    # given explicitly overrides its field (the --organism-profile pattern).
    p_cluster.add_argument(
        "--split-profile",
        choices=["default", "strict", "sensitive", "pure-covariance"],
        default=None,
        help="em: how much evidence an M-step split needs, as one choice "
        "(default: default, the calibrated rule). strict asks for more "
        "(fewer splits), sensitive for less (more splits); both are "
        "unmeasured brackets of default. pure-covariance is the rule before "
        "2026-11-28 exactly: every column pair tested, no effect size, "
        "homopolymer length splitting like any change, no single-site or "
        "sample route (for comparing against it, and for resuming a run made "
        "before). Each flag below overrides its own field of the profile; "
        "the resolved values are recorded and compared on --resume.",
    )
    p_cluster.add_argument(
        "--min-linkage-phi",
        type=float,
        default=None,
        help="em: a covariance edge needs an effect, not only a significant "
        "p-value: phi at least this for co-occurring columns (default 0.5; "
        "0 switches the effect floor off). Real splits sit at |phi| ~ 1; "
        "low-quality reads erring at two homopolymers together co-vary at "
        "0.1-0.3.",
    )
    p_cluster.add_argument(
        "--depletion-max-ratio",
        type=float,
        default=None,
        help="em: for columns that co-occur LESS than independence expects "
        "(two minor alleles on different molecules), the edge needs "
        "co-occurrence at most this fraction of the expectation, or "
        "-phi >= --min-linkage-phi (default 0.25).",
    )
    p_cluster.add_argument(
        "--homopolymer-splits",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="em: let a homopolymer run-length difference on its own separate "
        "two nodes (default: --no-homopolymer-splits). Per-site homopolymer "
        "error runs at 2-25%% on nanopore cDNA; off, run lengths never "
        "distinguish a pattern, children differing only in run length are one "
        "node, and a length allele splits only when it rides with another "
        "site or differs between samples (--sample-splits). On also lets a "
        "run split through the single-site route.",
    )
    p_cluster.add_argument(
        "--homopolymer-min-run",
        type=int,
        default=None,
        help="em: a gap column in a run at least this long is a homopolymer "
        "length change for --no-homopolymer-splits (default 2). The error "
        "model's homopolymer class is unchanged.",
    )
    p_cluster.add_argument(
        "--single-site-min-frac",
        type=float,
        default=None,
        help="em: a site with no covarying partner (a substitution) splits on "
        "its own minor allele when that allele is at least this frequent "
        "(default 0.2; 0 switches the route off). Substitution error is "
        "~0.15%%; --single-site-min-reads is what keeps a lower fraction safe. "
        "RNA editing (A>G) splits edited from unedited molecules.",
    )
    p_cluster.add_argument(
        "--single-site-min-reads",
        type=float,
        default=None,
        help="em: ...and carried by at least this many reads (default 20).",
    )
    p_cluster.add_argument(
        "--single-site-indels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="em: let a non-homopolymer single-base indel split through the "
        "single-site route too (default: substitutions only).",
    )
    p_cluster.add_argument(
        "--single-site-from-round",
        type=int,
        default=None,
        help="em: the first round the single-site and sample routes act in "
        "(default 2: round-1 templates are single seed reads; 1 includes "
        "them).",
    )
    p_cluster.add_argument(
        "--sample-splits",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="em: let a site with no covarying partner split when its minor "
        "allele's share differs between samples beyond one shared error rate "
        "(default on: per-sample variation is taken as biological; inert with "
        "one sample). This is what keeps a real homopolymer length allele "
        "(Atp11b: KO 67%% vs 6-11%%). The reference then depends on the sample "
        "sheet, and a later genotype test on a cluster split this way is "
        "selection-biased: such splits are recorded (results.split_history). "
        "--no-sample-splits gives a reference that depends on the reads alone.",
    )
    p_cluster.add_argument(
        "--sample-split-test",
        choices=["adjusted-chi2", "beta-binomial"],
        default=None,
        help="em: the sample route's test (default adjusted-chi2: Pearson with "
        "each sample allowed a little technical dispersion). beta-binomial is "
        "robust to PCR duplicates sharing a state at shallow depth, at ~80 ms "
        "a site and some power. Chosen by a screen of tests, "
        "docs/plans/em-split-evidence.md.",
    )
    p_cluster.add_argument(
        "--sample-split-alpha",
        type=float,
        default=None,
        help="em: the sample route splits at p below this (default 1e-4)...",
    )
    p_cluster.add_argument(
        "--sample-split-min-effect",
        type=float,
        default=None,
        help="em: ...and Cramér's V at least this across samples (default "
        "0.3): the effect, which stops a technical per-sample difference "
        "splitting at depth.",
    )
    p_cluster.add_argument(
        "--sample-split-overdispersion",
        type=float,
        default=None,
        help="em: the between-sample dispersion the sample route's null "
        "tolerates (rho, default 0.01).",
    )
    p_cluster.add_argument(
        "--sample-split-min-reads",
        type=float,
        default=None,
        help="em: the sample route tests a site only when at least this many "
        "reads carry its minor allele (default 10).",
    )
    p_cluster.add_argument(
        "--sample-units",
        default=None,
        metavar="TSV",
        help="em: regroup the demux samples for the sample route without "
        "re-demultiplexing: a TSV with header 'sample_name<TAB>unit'; samples "
        "sharing a unit are one individual (technical replicates entered "
        "under different names), '-' excludes a sample from the test (its "
        "reads are still clustered), a sample not listed is its own unit. "
        "Better still, give replicates one sample_name at demux. The units "
        "are recorded and checked on --resume; the route is off in round 1, "
        "so a copy of a run's corpus/, seed/ and rounds/r01/ resumes under "
        "other units and reuses round 1.",
    )
    # ── kmer (--mode kmer) flags ────────────────────────────────────
    # The read-to-read gate. Shared by --mode kmer and --mode em-kmer, whose
    # right defaults DIFFER (0.98/30:30 vs 0.93/inf:100) — so the default is
    # None and each handler resolves it, the same treatment --overdispersion
    # already gets below. Measured: 0.98/30:30 costs the EM the same 14 h as
    # ORF seeding, and relaxing to 0.93/inf:100 is the 4.8x cut.
    p_cluster.add_argument(
        "--identity",
        type=float,
        default=None,
        help=(
            "kmer / em-kmer: minimum pairwise sequence identity for two reads "
            "to share a cluster edge (edit_distance / shorter_len ≤ "
            "1-identity). Note this is read-to-read: two reads each ~1%% from "
            "the true transcript are ~2%% apart, so ~0.96-0.97 reduces tail "
            "fragmentation for ~1%% error reads. Default 0.98 for --mode "
            "kmer, 0.93 for --mode em-kmer."
        ),
    )
    p_cluster.add_argument(
        "--max-5p-overhang",
        type=_overhang,
        default=None,
        help=(
            "kmer / em-kmer: max 5' length overhang (bp) to still collapse; "
            "'inf' (or a negative value) means unbounded. Default 30 for "
            "--mode kmer, inf for --mode em-kmer — 30%% of Complete windows "
            "are 5'-partial, so 5'-unbounded recruitment is the point, and "
            "the 3' cap is what makes it safe."
        ),
    )
    p_cluster.add_argument(
        "--max-3p-overhang",
        type=_overhang,
        default=None,
        help=(
            "kmer / em-kmer: max 3' length overhang (bp) to still collapse; "
            "'inf' means unbounded. Default 30 for --mode kmer, 100 for "
            "--mode em-kmer. Load-bearing: at 9.4M reads, unbounded ends put "
            "76%% of the corpus in ONE connected component at purity 0.154, "
            "and even 500 leaves a 410k-read one."
        ),
    )
    p_cluster.add_argument(
        "--min-shared",
        type=int,
        default=2,
        help=(
            "kmer / em-kmer: minimum shared minimizers for a candidate pair. "
            "Raising it to 3 costs 2-10 points of gene contiguity; 2 is the "
            "measured operating point."
        ),
    )
    p_cluster.add_argument(
        "--diag-span-max",
        type=int,
        default=20,
        help=(
            "kmer / em-kmer: max diagonal span for candidate consistency. "
            "60 buys ~1 point of contiguity over 20, so this is the one of "
            "the two worth relaxing."
        ),
    )
    p_cluster.add_argument(
        "--seed-grouping",
        choices=("components", "greedy"),
        default="components",
        help=(
            "em-kmer: how verified edges become clusters. components is the "
            "measured default; greedy (radius-1 set cover) cannot chain by "
            "construction — largest cluster 60k vs 7.1M — at ~1.4x the "
            "templates and 10 points of contiguity, so it is the fallback if "
            "a hard no-chaining guarantee is wanted."
        ),
    )
    p_cluster.add_argument(
        "--max-seed-cluster-frac",
        type=float,
        default=None,
        help=(
            "em-kmer: fail seeding if one cluster holds more than this "
            "fraction of the reads (and at least --min-chain-cluster-reads of "
            "them). Default 0.25 — a quarter of a corpus is never one "
            "transcript, and the chained-component failure it catches costs a "
            "multi-hour round. 0 disables."
        ),
    )
    p_cluster.add_argument(
        "--min-chain-cluster-reads",
        type=int,
        default=None,
        help=(
            "em-kmer: absolute read floor below which the chaining guard says "
            "nothing — a fraction needs a corpus to be a fraction of. "
            "Default 10000."
        ),
    )
    p_cluster.add_argument(
        "--kmer", type=int, default=15, help="de-novo: minimizer k-mer length."
    )
    p_cluster.add_argument(
        "--window", type=int, default=10, help="de-novo: minimizer window size."
    )
    p_cluster.add_argument(
        "--minimizers-per-seq",
        type=int,
        default=50,
        help=(
            "de-novo: cap each sequence's sketch to its N smallest-hash "
            "minimizers (bottom-N MinHash). The dominant memory lever at "
            "scale — lower it (or raise --window) if RAM is tight; 0 = "
            "uncapped. Default 50."
        ),
    )
    p_cluster.add_argument(
        "--min-abundance",
        type=int,
        default=1,
        help=(
            "de-novo: drop a lone singleton cluster whose total read count is "
            "below this (multi-read clusters always kept). Default 1."
        ),
    )
    p_cluster.add_argument(
        "--max-cluster-rounds",
        type=int,
        default=1,
        help="de-novo: iterative-refinement rounds (v1 ships round 1). Default 1.",
    )
    p_cluster.add_argument(
        "--error-model",
        choices=("default", "empirical"),
        default="default",
        help="de-novo: variant-confidence error model (Cut 2+). Default 'default'.",
    )
    p_cluster.add_argument(
        "--overdispersion",
        type=float,
        default=None,
        # The right default DIFFERS by mode, so it is resolved in each handler
        # rather than baked in here: kmer's call_variants wants rho off, em's
        # candidate-column test wants it on at 0.01. Sharing one default would
        # silently hand the EM path the setting known not to work.
        help=(
            "beta-binomial overdispersion rho; caps effective depth at ~1/rho, "
            "which is the depth penalty on the variant test. Default 0.0 for "
            "--mode kmer, 0.01 for --mode em."
        ),
    )
    p_cluster.add_argument(
        "--max-window-length",
        type=int,
        default=15000,
        help=(
            "de-novo: drop transcript windows longer than this before "
            "seeding and alignment (0 disables). Oversized windows are "
            "concatemers, not transcripts; they seed giant templates and "
            "reserve terminal blocks on other templates. Default 15000."
        ),
    )
    p_cluster.add_argument(
        "--fold-insertions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "de-novo: let the consensus splice in insertions a majority of "
            "members carry and extend past the centroid's ends, so a deletion "
            "error in the centroid is repairable and the result does not "
            "depend on which read became the frame. Default on."
        ),
    )
    p_cluster.add_argument(
        "--predict-orfs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="de-novo: predict ORFs on each consensus (populates proteins.fasta).",
    )
    p_cluster.add_argument(
        "--min-aa-length",
        type=int,
        default=None,
        help=(
            "minimum ORF length (AA). **em-***: the protein-annotation floor "
            "on every node's consensus, default 30 (60 cannot report Prm1, "
            "51 aa, the most abundant transcript in mouse testis) — and under "
            "em-orf also the SEEDING key, since there a template exists "
            "because a distinct ORF of at least this length did. The ORF is "
            "an annotation: nothing in the loop reads it, so the floor "
            "changes what is reported, never how a template is split. "
            "**kmer**: the same floor on each consensus, default 60."
        ),
    )
    p_cluster.add_argument(
        "--emit-cluster-detail",
        action="store_true",
        help=(
            "de-novo: write per-cluster haplotype-map SVGs + variant TSVs "
            "(Cut 3; off by default — these are the verbose per-cluster "
            "printouts)."
        ),
    )
    p_cluster.add_argument(
        "--emit-alignments",
        action="store_true",
        help=(
            "de-novo: write cluster_alignments.parquet — the per-member CIGAR "
            "alignments (to each cluster's representative/centroid sequence) "
            "that built the consensus PWM (for assembly QC: reconstruct a "
            "pileup, inspect each member's identity / indels / overhangs). "
            "~one row per unique member; off by default."
        ),
    )
    p_cluster.add_argument(
        "--detail-top-n",
        type=int,
        default=50,
        help="de-novo: limit --emit-cluster-detail to the top-N clusters by reads.",
    )
    p_cluster.add_argument(
        "--max-5p-drift",
        type=int,
        default=25,
        help=(
            "drop a read from a fingerprint cluster when its 5' end "
            "(strand-aware) deviates from the cluster median by more "
            "than this many bp. Default 25."
        ),
    )
    p_cluster.add_argument(
        "--max-3p-drift",
        type=int,
        default=75,
        help=(
            "as --max-5p-drift but on the 3' end (polyA scatter is wider). "
            "Default 75."
        ),
    )
    p_cluster.add_argument(
        "--intron-tolerance-bp",
        type=int,
        default=None,
        help=(
            "intron-clustering tolerance (the +/- bp absorption window). "
            "When omitted, the value baked into the upstream align run "
            "(read from align_dir/manifest.json) is used as-is. When "
            "set, cluster re-runs cluster_junctions on the raw per-"
            "position rows in introns.parquet before fingerprinting — "
            "no need to re-run align. Replaces the retired "
            "--intron-quantum-bp."
        ),
    )
    p_cluster.add_argument(
        "--min-cluster-size",
        type=int,
        default=1,
        help=(
            "drop clusters whose surviving (post-drift-filter) size is "
            "below this. Default 1 keeps singletons."
        ),
    )
    p_cluster.add_argument(
        "--drop-drift-filtered",
        action="store_true",
        help=(
            "drop drift-filtered reads from cluster_membership "
            "entirely. Default keeps them with role='drift_filtered' "
            "for Phase 4 cross-validation."
        ),
    )
    p_cluster.add_argument(
        "--build-consensus",
        action="store_true",
        help=(
            "populate consensus_sequence per cluster via the shared "
            "weighted-PWM kernel against the genome window. Requires "
            "the upstream align run to have alignment_cs/ (default; "
            "absent only when align was invoked with --no-emit-cs-tags)."
        ),
    )
    p_cluster.add_argument(
        "--per-sample-clusters",
        action="store_true",
        help=(
            "partition by sample_id in addition to (contig, strand). "
            "Default treats clusters as spanning samples."
        ),
    )
    p_cluster.add_argument(
        "--write-fasta",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "write cluster.fa with cluster representative sequences "
            "(or consensus when --build-consensus is set). "
            "Default on; pass --no-write-fasta to disable."
        ),
    )
    p_cluster.add_argument(
        "--write-summary",
        action="store_true",
        help=(
            "write cluster_summary.tsv (cluster-size histogram + "
            "n_singletons + fraction_clustered). Default off."
        ),
    )
    p_cluster.add_argument("--threads", type=int, default=1)
    p_cluster.add_argument(
        "--report",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "auto-emit a diagnostic report (report.md + figures/*.svg) "
            "under <output-dir>/diagnostics/ after clustering. Pass "
            "--no-report to skip. Report failures are logged but never "
            "break a successful cluster run."
        ),
    )
    p_cluster.add_argument("--resume", action="store_true")
    p_cluster.add_argument("--progress", action="store_true")
    p_cluster.set_defaults(func=_cmd_transcriptome_cluster)

    # ── Diagnose (standalone report regenerator) ────────────────────
    p_diag = tx_subs.add_parser(
        "diagnose",
        help=(
            "Regenerate diagnostic report(s) for an existing "
            "transcriptome align and/or cluster output dir. "
            "Read-only: never re-runs any pipeline stages, only "
            "rebuilds report.md + figures/*.svg from the parquet "
            "outputs already present."
        ),
    )
    p_diag.add_argument(
        "--align-dir",
        default=None,
        help=(
            "generate <align-dir>/diagnostics/report.md for this "
            "transcriptome-align output dir. Optional; at least one of "
            "--align-dir / --cluster-dir is required."
        ),
    )
    p_diag.add_argument(
        "--cluster-dir",
        default=None,
        help=(
            "generate <cluster-dir>/diagnostics/report.md for this "
            "transcriptome-cluster output dir. Optional; at least one "
            "of --align-dir / --cluster-dir is required."
        ),
    )
    p_diag.add_argument(
        "--reference",
        default=None,
        help=(
            "reference cache handle override. Defaults to the value in "
            "the input dir's manifest.json."
        ),
    )
    p_diag.add_argument(
        "--reference-dir",
        default=None,
        help=(
            "escape-hatch reference dir override. Mutually exclusive "
            "with --reference."
        ),
    )
    p_diag.add_argument(
        "--organism-profile",
        choices=("compact_eukaryote", "intermediate_eukaryote", "animal"),
        default=None,
        help=(
            "override the organism-profile recorded in the manifest. "
            "Affects only the flag thresholds (e.g. biological-"
            "plausibility intron-length cap)."
        ),
    )
    p_diag.set_defaults(func=_cmd_transcriptome_diagnose)

    # ── Atlas (a finished EM run, read-optimised) ───────────────────
    p_atlas = tx_subs.add_parser(
        "atlas",
        help=(
            "Make a finished de novo EM run (transcriptome cluster --mode "
            "em-*) into an atlas: every member read aligned afresh to its "
            "cluster's consensus and kept whole, with the run's tables and "
            "FASTA, as an immutable revision under <run>/atlas/ that the "
            "browser reads without the run's rounds or corpus. Re-running "
            "builds only what changed."
        ),
    )
    p_atlas.add_argument(
        "--run", required=True, help="the EM run directory (holds clusters.parquet and rounds/)"
    )
    p_atlas.add_argument(
        "--output-dir",
        default=None,
        help="the atlas directory (default: <run>/atlas)",
    )
    p_atlas.add_argument(
        "--demux-dir",
        default=None,
        help=(
            "the run's demultiplexing directory, for its samples (default: "
            "the one the run's manifest names, when it is there)"
        ),
    )
    meta = p_atlas.add_mutually_exclusive_group()
    meta.add_argument(
        "--sample-metadata",
        default=None,
        metavar="TSV",
        help=(
            "attach typed columns per sample to the atlas's samples (replacing "
            "any it has): first column sample_name, one row per sample, every "
            "other column name or name:type (string, int, float, bool, "
            "category). Without it a rebuild keeps the current revision's "
            "metadata while the samples are the ones it was attached to, and "
            "stops if they changed"
        ),
    )
    meta.add_argument(
        "--no-sample-metadata",
        action="store_true",
        help="build without sample metadata (the current revision's is not kept)",
    )
    p_atlas.add_argument("--threads", type=int, default=1, help="alignment workers")
    p_atlas.add_argument(
        "--resume",
        action="store_true",
        help=(
            "keep an interrupted build's aligned blocks, each checked by its "
            "stamp before it is reused (without it they are cleared)"
        ),
    )
    p_atlas.add_argument("--progress", action="store_true", help="say each step on stderr")
    p_atlas.add_argument(
        "--no-fasta", action="store_true", help="leave out fasta/ (bgzip FASTA with .fai/.gzi)"
    )
    p_atlas.add_argument(
        "--no-evidence",
        action="store_true",
        help=(
            "leave out evidence/: the last round's M-step evidence (candidate "
            "columns and covariance arcs), replayed and put on each cluster's "
            "consensus"
        ),
    )
    p_atlas.add_argument(
        "--verify",
        type=_atlas_verify_arg,
        default=None,
        metavar="all|N",
        help=(
            "rebuild reads from the finished store and compare them with the "
            "corpus: every read (all) or those of N random clusters, whether "
            "or not anything is built (an up-to-date atlas is checked too). "
            "Default: every read when the store is built, nothing otherwise; "
            "0: none beyond the check of each read made while aligning it"
        ),
    )
    p_atlas.add_argument(
        "--verify-seed",
        type=int,
        default=0,
        metavar="SEED",
        help="the seed that draws the N clusters of --verify N (default 0)",
    )
    p_atlas.add_argument(
        "--prune",
        action="store_true",
        help=(
            "afterwards, remove this run's revisions that the current one "
            "supersedes (another run's are kept; refused unless CURRENT names "
            "a revision soundly)"
        ),
    )
    p_atlas.add_argument(
        "--force",
        action="store_true",
        help=(
            "build here even though the atlas directory's current revision was "
            "made from another run (that run's revisions are kept)"
        ),
    )
    p_atlas.set_defaults(func=_cmd_transcriptome_atlas)

    # ── Annotate an atlas ───────────────────────────────────────────
    p_ann = tx_subs.add_parser(
        "annotate",
        help=(
            "Annotate an atlas's clusters (those with at least --min-reads "
            "reads): their proteins by homology, disorder, Pfam and eggNOG into "
            "the shared annotation cache, the clusters by their ORF call and the "
            "gene their reads were aligned to; then the layers (equivalent, "
            "contained, same_gene, shared_reads, same_protein, and "
            "protein_homology when asked) and one feature table, "
            "published as a new revision of the atlas."
        ),
    )
    p_ann.add_argument(
        "--atlas", required=True, help="the atlas directory (or the run it belongs to)"
    )
    p_ann.add_argument(
        "--annotators",
        default=None,
        help=(
            "comma-separated, of orf_features, homology (shorthand for "
            "homology.swissprot and, given a reference, homology.proteome), "
            "homology.swissprot, homology.proteome, disorder, pfam, eggnog, "
            "read_vote (default: orf_features, homology, disorder, read_vote; read_vote "
            "needs --align-dir). Each feature set has one provider: a set a "
            "--use store gives is not run, and naming it here as well is refused"
        ),
    )
    p_ann.add_argument(
        "--align-dir",
        default=None,
        help="a genome-guided `transcriptome align` of the same reads, for read_vote",
    )
    p_ann.add_argument(
        "--reference",
        default=None,
        help=(
            "a reference handle: its proteome is searched by homology and its "
            "genes name the read vote (default: the align's reference, if installed)"
        ),
    )
    p_ann.add_argument(
        "--reference-dir",
        default=None,
        help="a reference install's directory, instead of --reference",
    )
    p_ann.add_argument(
        "--databases",
        default="swissprot",
        help="comma-separated databases homology searches (default swissprot; '' for none)",
    )
    p_ann.add_argument(
        "--min-reads", type=int, default=2, help="the clusters in scope (default 2)"
    )
    p_ann.add_argument("--threads", type=int, default=4)
    p_ann.add_argument(
        "--cache-dir",
        default=None,
        help="the annotation cache (default $CONSTELLATION_ANNOTATION_CACHE or ~/.constellation/annotation)",
    )
    p_ann.add_argument(
        "--min-found-fraction",
        type=float,
        default=None,
        help="read_vote is refused below this fraction of members found in the align (default 0.5)",
    )
    p_ann.add_argument(
        "--use",
        action="append",
        default=[],
        metavar="NAME=IDENTITY_KEY",
        help=(
            "publish a sequence-keyed annotator (homology.swissprot, "
            "homology.proteome, disorder, pfam, eggnog, or homology for a store made before "
            "the split by target) from that store of the cache, as it is, "
            "without running it (repeatable; `constellation annotation list` "
            "shows the stores)"
        ),
    )
    p_ann.add_argument(
        "--layer",
        action="append",
        default=[],
        choices=["protein_homology"],
        help=(
            "also build a layer that is built only when asked (repeatable): "
            "protein_homology, an mmseqs2 search of the in-scope proteins "
            "against themselves, from its cache entry if present; refused "
            "before any work when neither the entry nor mmseqs is available"
        ),
    )
    p_ann.add_argument("--progress", action="store_true", help="say each step on stderr")
    p_ann.set_defaults(func=_cmd_transcriptome_annotate)


def _resolve_input_paths(reads_args: list[str]) -> list[Path]:
    """Expand --reads arguments into a deterministic list of files.

    Accepts (a) one or more file paths, (b) a single directory (auto-
    globs ``*.bam`` and ``*.sam``), or any mix. Sorts the result so
    acquisition_id assignment is deterministic across runs.
    """
    from pathlib import Path

    files: list[Path] = []
    for raw in reads_args:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.glob("*.bam")))
            files.extend(sorted(p.glob("*.sam")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"--reads target not found: {p}")
    if not files:
        raise ValueError(
            f"no .sam or .bam files found under --reads {reads_args}"
        )
    # Deduplicate while preserving sort order.
    seen: set[Path] = set()
    deduped: list[Path] = []
    for f in sorted(files):
        if f not in seen:
            seen.add(f)
            deduped.append(f)
    return deduped


def _parse_samples_tsv(
    tsv_path: str,
    *,
    input_files: list[Path],
    default_acquisition_id: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[Path, int]]:
    """Parse the samples TSV.

    Required columns: ``sample_name`` (str) + ``barcode_id`` (int).
    Optional columns: ``file`` (enables multi-file mode), ``description``.

    The user-facing identity is ``sample_name``; ``sample_id`` is
    auto-assigned internally as ``1..N`` over the *unique* sample_names
    in sort order. Multiple rows sharing a ``sample_name`` resolve to the
    same auto-assigned ``sample_id`` and contribute additional rows to
    the SAMPLE_ACQUISITION_EDGE table — that's how multi-barcode
    multiplexing and multi-flowcell aggregation are expressed.

    Single-file mode (TSV header lacks ``file``): every row gets
    ``acquisition_id = default_acquisition_id``. All rows must reference
    barcode_ids from a single panel.

    Multi-file mode (TSV header includes a ``file`` column): each row's
    ``file`` cell is matched against the supplied ``input_files`` by
    basename or full path. Each unique referenced file gets a
    deterministic acquisition_id (1..N in sorted-path order).

    Returns ``(sample_rows, edge_rows, file_to_acquisition_id)`` ready
    for ``Samples.from_records`` and the chunk planner.
    """
    from pathlib import Path

    by_basename = {f.name: f for f in input_files}
    by_path = {str(f): f for f in input_files}

    file_to_acq: dict[Path, int] = {
        f: i + 1 for i, f in enumerate(sorted(input_files))
    }

    with open(tsv_path, encoding="utf-8") as fh:
        lines = [
            ln.rstrip("\r\n")
            for ln in fh
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
    if not lines:
        raise ValueError(f"samples TSV {tsv_path!r} has no rows")

    # Header is required (no headerless legacy mode). Reject the legacy
    # `sample_id` column with a migration hint — it's now auto-assigned.
    first_cells = [c.strip() for c in lines[0].split("\t")]
    canonical_columns = {"file", "sample_name", "barcode_id", "description"}
    if not (set(first_cells) & canonical_columns):
        raise ValueError(
            f"samples TSV {tsv_path!r} has no header row — header is "
            f"required and must include at least 'sample_name' and "
            f"'barcode_id' (plus optional 'file' / 'description')"
        )
    if "sample_id" in first_cells:
        raise ValueError(
            f"samples TSV {tsv_path!r} has a 'sample_id' column — "
            f"sample_id is now auto-assigned from unique sample_name "
            f"values, so the column is no longer accepted. Drop the "
            f"column and rerun; rows sharing a sample_name aggregate "
            f"into one sample with multiple (acquisition, barcode) edges"
        )

    header = first_cells
    body = lines[1:]

    multi_file_mode = "file" in header
    if not multi_file_mode and len(input_files) > 1:
        raise ValueError(
            f"--reads passed {len(input_files)} files but the samples "
            f"TSV has no 'file' column — multi-file inputs require a "
            f"'file' column tying each (sample_name, barcode_id) row "
            f"to its source file"
        )

    col_idx = {name: i for i, name in enumerate(header)}
    required = {"sample_name", "barcode_id"}
    missing = required - set(col_idx)
    if missing:
        raise ValueError(
            f"samples TSV missing required columns: {sorted(missing)}"
        )

    # Pass 1: collect (sample_name, acquisition_id, barcode_id) edge
    # triples + description-per-name, deferring sample_id assignment
    # until all unique sample_names are known.
    raw_edges: list[tuple[str, int, int]] = []
    description_by_name: dict[str, str | None] = {}

    for raw in body:
        cells = [c.strip() for c in raw.split("\t")]
        if len(cells) < len(header):
            continue  # malformed row — skip
        sname = cells[col_idx["sample_name"]]
        if not sname:
            continue
        try:
            bid = int(cells[col_idx["barcode_id"]])
        except ValueError:
            continue
        if multi_file_mode:
            file_cell = cells[col_idx["file"]]
            file_path = by_basename.get(file_cell) or by_path.get(file_cell)
            if file_path is None:
                p = Path(file_cell)
                if p.is_file():
                    file_path = p.resolve()
                    by_path[str(file_path)] = file_path
                    if file_path not in file_to_acq:
                        file_to_acq[file_path] = len(file_to_acq) + 1
                else:
                    raise ValueError(
                        f"samples TSV references file {file_cell!r} "
                        f"which is not in --reads inputs (basenames: "
                        f"{sorted(by_basename)})"
                    )
            acq_id = file_to_acq[file_path]
        else:
            acq_id = default_acquisition_id

        if "description" in col_idx:
            desc = cells[col_idx["description"]].strip() or None
            if desc is not None:
                # First non-empty description wins on collision.
                description_by_name.setdefault(sname, desc)
        description_by_name.setdefault(sname, None)
        raw_edges.append((sname, acq_id, bid))

    if not raw_edges:
        raise ValueError(
            f"samples TSV {tsv_path!r} parsed zero usable edge rows; "
            f"check that sample_name / barcode_id columns are populated"
        )

    # Auto-assign sample_id: 1..N over unique sample_names in sort order.
    unique_names = sorted(set(name for name, _, _ in raw_edges))
    name_to_sid: dict[str, int] = {n: i + 1 for i, n in enumerate(unique_names)}

    sample_rows: list[dict[str, object]] = [
        {
            "sample_id": name_to_sid[name],
            "sample_name": name,
            "description": description_by_name.get(name),
        }
        for name in unique_names
    ]

    # Dedup truly-identical (sample_name, acquisition_id, barcode_id)
    # tuples; the user's TSV duplicating a row shouldn't blow up FK
    # closure with two indistinguishable edges.
    seen_edges: set[tuple[str, int, int]] = set()
    edge_rows: list[dict[str, object]] = []
    duplicate_edges: list[tuple[str, int, int]] = []
    for name, acq_id, bid in raw_edges:
        key = (name, acq_id, bid)
        if key in seen_edges:
            duplicate_edges.append(key)
            continue
        seen_edges.add(key)
        edge_rows.append(
            {
                "sample_id": name_to_sid[name],
                "acquisition_id": acq_id,
                "barcode_id": bid,
            }
        )
    if duplicate_edges:
        sys.stderr.write(
            f"warning: dropped {len(duplicate_edges)} duplicate "
            f"(sample_name, acquisition_id, barcode_id) row(s) from "
            f"{tsv_path}: {duplicate_edges[:3]}"
            f"{'...' if len(duplicate_edges) > 3 else ''}\n"
        )

    return sample_rows, edge_rows, file_to_acq


def _cmd_transcriptome_demultiplex(args: argparse.Namespace) -> int:
    """Run the full S1 demux + ORF + quant pipeline on one or more SAM/BAMs."""
    # Defer heavy imports until the subcommand actually fires so
    # `constellation --help` stays fast.
    from pathlib import Path

    from constellation.core.progress import (
        NullProgress,
        StreamProgress,
    )
    from constellation.sequencing.samples import Samples, save_samples
    from constellation.sequencing.transcriptome.manifest import (
        write_demux_manifest,
    )
    from constellation.sequencing.transcriptome.stages import (
        DemuxResumeError,
        run_demux_pipeline,
    )

    input_files = _resolve_input_paths(args.reads)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_rows, edge_rows, file_to_acq = _parse_samples_tsv(
        args.samples,
        input_files=input_files,
        default_acquisition_id=args.acquisition_id,
    )
    samples = Samples.from_records(samples=sample_rows, edges=edge_rows)
    if args.sample_metadata:
        from constellation.sequencing.samples import (
            SampleMetadataError,
            read_sample_metadata,
        )

        # Read before any work, so a bad sheet costs nothing.
        try:
            samples = samples.with_metadata(
                read_sample_metadata(Path(args.sample_metadata).expanduser(), samples)
            )
        except SampleMetadataError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    # Build (file, acquisition_id) input list for the pipeline.
    if len(input_files) == 1 and len(file_to_acq) <= 1:
        # Single-file mode — keep using the user's --acquisition-id as
        # the stamped value.
        pipeline_inputs: list[tuple[Path, int]] = [
            (input_files[0], args.acquisition_id)
        ]
    else:
        pipeline_inputs = [(f, file_to_acq[f]) for f in input_files]

    cb = StreamProgress() if args.progress else NullProgress()

    try:
        artefacts = run_demux_pipeline(
            pipeline_inputs,
            library_design=args.library_design,
            samples=samples,
            output_dir=output_dir,
            batch_size=args.batch_size,
            n_workers=args.threads,
            min_aa_length=args.min_aa_length,
            min_protein_count=args.min_protein_count,
            progress_cb=cb,
            resume=args.resume,
            emit_fastq=args.emit_fastq,
        )
    except DemuxResumeError as exc:
        # The directory holds another run's shards; nothing was touched.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    n_reads = artefacts["n_reads"]
    quant_table = artefacts["quant_table"]
    fasta_records = artefacts["fasta_records"]
    fastq_dir = artefacts.get("fastq_dir")

    # Persist the resolved Samples container so align + cluster can
    # consume it without re-parsing the user's TSV.
    samples_dir = output_dir / "samples"
    save_samples(samples, samples_dir)

    outputs: dict[str, str] = {
        "feature_quant": str(output_dir / "feature_quant.parquet"),
        "proteins_fasta": str(output_dir / "proteins.fasta"),
        "protein_counts_tsv": str(output_dir / "protein_counts.tsv"),
        "read_demux": str(output_dir / "read_demux"),
        "samples": str(samples_dir),
    }
    if fastq_dir is not None:
        outputs["fastq_dir"] = str(fastq_dir)

    # What is TRUE of the outputs, not what this invocation asked for: under
    # --resume over a directory from before the poly-A fix the shards were
    # reused, and stamping them `polyA_merge = "gap"` here claimed a
    # trimming they never had (review of 91e7c69).
    settings = dict(artefacts["settings"])
    library_design = settings.pop("library_design")
    parameters: dict[str, object] = {
        "n_workers": args.threads,
        "batch_size": args.batch_size,
        "resumed": args.resume,
        "emit_fastq": args.emit_fastq,
        **settings,
    }
    stages: dict[str, object] = {
        "n_reads": n_reads,
        "n_proteins_kept": len(fasta_records),
    }
    if fastq_dir is not None:
        fastq_files = {
            p.name.removesuffix(".fq.gz"): str(p)
            for p in sorted(Path(fastq_dir).glob("*.fq.gz"))
        }
        stages["fastq_files"] = fastq_files

    write_demux_manifest(
        output_dir / "manifest.json",
        input_files=[str(f) for f in input_files],
        acquisition_map={str(f): aid for f, aid in pipeline_inputs},
        library_design=library_design,
        parameters=parameters,
        stages=stages,
        outputs=outputs,
    )

    if not args.progress:
        # Print a one-shot summary when --progress isn't on.
        print(
            f"demultiplex done: {n_reads} reads → "
            f"{len(fasta_records)} proteins, {quant_table.num_rows} quant rows",
            flush=True,
        )
    return 0


def _cmd_transcriptome_align(args: argparse.Namespace) -> int:
    """Mode A — align demuxed reads to a reference + count reads per gene.

    Three stages: align (minimap2 → sorted indexed BAM), decode_filter_overlap
    (N-way fused worker → partitioned shards), count (resolve-stage hash-join
    against read_demux + group_by-sum to FEATURE_QUANT). Memory budget at
    200M-read scale: ~3 GB gene_assignments + ~10 GB read_demux at the
    resolve stage; alignment table never materialised whole.
    """
    # Must precede any pyarrow / torch / sequencing import — see
    # _preload_matplotlib_for_reports docstring for the libstdc++
    # ordering rationale.
    _preload_matplotlib_for_reports()

    import sys
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.dataset as pa_dataset
    import pyarrow.parquet as pq

    import shlex

    from constellation.sequencing.align.map import _GENOME_MODE_ARGS, map_to_genome
    from constellation.sequencing.align.presets import resolve_minimap2_args
    from constellation.sequencing.reference.annotation_io import load_annotation
    from constellation.sequencing.parallel import run_batched
    from constellation.core.progress import (
        NullProgress,
        StreamProgress,
    )
    from constellation.sequencing.quant import (
        aggregate_junctions,
        build_gene_matrix,
        build_pileup,
        build_read_samples,
        cluster_junctions,
        count_reads_per_gene,
        fused_decode_filter_overlap_worker,
        gene_set_from_annotation,
        render_gene_matrix_tsv,
        serialise_gene_set,
    )
    from constellation.sequencing.readers.sam_bam import _bam_alignment_chunks
    from constellation.sequencing.reference.io import load_genome_reference
    from constellation.sequencing.samples import load_samples
    from constellation.sequencing.transcriptome.manifest import (
        read_manifest_dir,
    )

    # ── Mode dispatch ────────────────────────────────────────────────
    if args.reference is None and args.reference_dir is None:
        print(
            "error: transcriptome align needs a reference: --reference <handle> "
            "(or --reference-dir <PATH> as an escape hatch). Clustering without "
            "one is `transcriptome cluster --mode kmer | em-kmer | em-orf`.",
            file=sys.stderr,
        )
        return 2
    if args.reference is not None and args.reference_dir is not None:
        print(
            "error: --reference and --reference-dir are mutually exclusive",
            file=sys.stderr,
        )
        return 2

    demux_dir = Path(args.demux_dir).expanduser().resolve()
    if not demux_dir.is_dir():
        raise FileNotFoundError(f"--demux-dir not found: {demux_dir}")
    if not (demux_dir / "read_demux").is_dir():
        raise FileNotFoundError(
            f"--demux-dir missing read_demux/: {demux_dir}"
        )
    demux_manifest = read_manifest_dir(demux_dir)
    if demux_manifest.kind != "demux":
        raise ValueError(
            f"--demux-dir {demux_dir} has manifest kind="
            f"{demux_manifest.kind!r}; expected 'demux'"
        )
    samples_dir = demux_dir / "samples"
    if not samples_dir.is_dir():
        sys.exit(
            f"--demux-dir {demux_dir} does not contain a 'samples/' "
            f"directory — it was produced by an older version of "
            f"constellation; re-run `constellation transcriptome "
            f"demultiplex` to upgrade its schema"
        )
    samples = load_samples(samples_dir)

    reference, reference_handle, assembly_accession = _resolve_reference_args(
        handle_arg=args.reference, dir_arg=args.reference_dir
    )
    if reference is None:
        return 1  # error already printed
    genome_dir = reference / "genome"
    annotation_dir = reference / "annotation"
    if not genome_dir.is_dir() or not annotation_dir.is_dir():
        missing = [d.name for d in (genome_dir, annotation_dir) if not d.is_dir()]
        print(
            f"error: transcriptome align needs a reference with a genome and its "
            f"annotation; {reference_handle or reference} has no "
            f"{' or '.join(m + '/' for m in missing)}"
            + (
                " (a proteome- or cDNA-only install). Name a genome install by its "
                "qualified handle; `constellation reference list` shows them."
                if args.reference
                else "."
            ),
            file=sys.stderr,
        )
        return 1

    # Resolve --output-dir to an absolute path before any artifact paths
    # are constructed: manifest.json writes record `outputs.*` as `str(
    # output_dir / 'coverage.parquet')` etc., and downstream readers
    # (the viz session loader, future cross-validation passes) require
    # those paths to be unambiguous regardless of which directory the
    # consumer is running from.
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "_SUCCESS").exists() and not args.resume:
        print(
            f"output dir already complete: {output_dir} "
            f"(pass --resume to short-circuit; refusing to overwrite)",
            file=sys.stderr,
        )
        return 1

    cb = StreamProgress() if args.progress else NullProgress()

    genome = load_genome_reference(genome_dir)
    annotation = load_annotation(annotation_dir)
    annotation.validate_against(genome)

    # Source BAM paths from the S1 demux manifest are kept solely for
    # the align manifest's provenance record. We DO NOT open them —
    # alignment streams trimmed transcript windows from the demux
    # parquet partitions instead, so the raw BAMs may be moved /
    # archived after demux without breaking the align stage.
    bam_inputs = [Path(p) for p in demux_manifest.input_files]

    # ── Resolve minimap2 arg list (preset + overrides + escape hatch) ──
    # Always computed even on --resume so the manifest reflects the
    # parameters the user requested *this* invocation. The resolved tuple
    # is also written into the manifest for downstream reproducibility.
    try:
        minimap2_resolved_args = resolve_minimap2_args(
            base_args=_GENOME_MODE_ARGS,
            profile=args.organism_profile,
            max_intron_length=args.max_intron_length,
            non_canonical_cost=args.non_canonical_cost,
            junc_bed=Path(args.junc_bed) if args.junc_bed else None,
            junc_bonus=args.junc_bonus,
            extra_args=(
                tuple(shlex.split(args.minimap2_extra))
                if args.minimap2_extra else ()
            ),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.organism_profile is None and args.max_intron_length is None:
        print(
            "WARNING: no --organism-profile or --max-intron-length set; "
            "minimap2 will use its stock -G 200000 intron-length cap. "
            "For compact genomes (e.g. Pichia, yeast, fungi) this lets "
            "the splice DP collapse adjacent genes into one read with a "
            "fictional 50-200 kb 'intron'. Pass `--organism-profile "
            "compact_eukaryote` for sane defaults.",
            file=sys.stderr,
            flush=True,
        )

    # ── Stage 1: align ───────────────────────────────────────────────
    bam_success = output_dir / "bam" / "_SUCCESS"
    aligned_bam = output_dir / "bam" / "aligned.bam"
    if args.resume and bam_success.exists() and aligned_bam.exists():
        cb_path = aligned_bam
    else:
        installed = None
        if reference_handle is not None:
            # An installed reference keeps its index in derived/, built once
            # and reused by every mapping against it.
            from constellation.sequencing.reference.installed import Reference

            installed = Reference.open(reference_handle)
        cb_path = map_to_genome(
            demux_dir,
            genome,
            output_dir=output_dir,
            threads=args.threads,
            minimap2_args=minimap2_resolved_args,
            progress_cb=cb,
            reference=installed,
        )
        bam_success.parent.mkdir(parents=True, exist_ok=True)
        bam_success.write_bytes(b"")

    # ── Stage 2: decode_filter_overlap (N-way fused worker) ──────────
    # Block extraction is unconditional now — it's the substrate for
    # the always-on intron-clustering and (when not opted out)
    # derived-annotation passes downstream.
    emit_blocks = True
    emit_cs = bool(args.emit_cs_tags)
    if not emit_cs:
        print(
            "WARNING: --no-emit-cs-tags disables read pile-up "
            "visualization in the genome browser (the read_pileup "
            "track requires per-alignment cs:long strings to render "
            "exonic geometry + per-base mismatch glyphs). Re-run without "
            "--no-emit-cs-tags to restore viz support.",
            file=sys.stderr,
            flush=True,
        )
    cluster_introns = not bool(args.no_cluster_junctions)
    emit_coverage = not bool(args.no_coverage)
    emit_derived_annotation = not bool(args.no_derived_annotation)
    intron_motif_priority = tuple(
        m.strip() for m in str(args.intron_motif_priority).split(",")
        if m.strip()
    )

    chunks = _bam_alignment_chunks(cb_path, chunk_size=args.chunk_size)
    chunk_specs = [
        (str(cb_path), int(vo), int(n), idx)
        for idx, (vo, n) in enumerate(chunks)
    ]
    gene_set = gene_set_from_annotation(annotation, genome)
    gene_set_bytes = serialise_gene_set(gene_set)
    filter_kwargs = {
        "min_length": args.min_length,
        "min_aligned_fraction": args.min_aligned_fraction,
        "min_mapq": args.min_mapq,
    }
    overlap_kwargs = {
        "min_overlap_fraction": args.min_overlap_fraction,
        "allow_antisense": args.allow_antisense,
    }
    output_keys: tuple[str, ...] = (
        "alignments", "alignment_tags", "gene_assignments", "stats"
    )
    if emit_blocks:
        output_keys = output_keys + ("alignment_blocks",)
    if emit_cs:
        output_keys = output_keys + ("alignment_cs",)
    worker_kwargs: dict = {
        "gene_set_bytes": gene_set_bytes,
        "filter_kwargs": filter_kwargs,
        "overlap_kwargs": overlap_kwargs,
    }
    if emit_blocks:
        worker_kwargs["emit_blocks"] = True
        worker_kwargs["intron_min_bp"] = int(args.intron_min_bp)
    if emit_cs:
        worker_kwargs["emit_cs"] = True
    stage_outputs = run_batched(
        worker_fn=fused_decode_filter_overlap_worker,
        batches=chunk_specs,
        output_dir=output_dir,
        output_keys=output_keys,
        n_workers=args.threads,
        worker_kwargs=worker_kwargs,
        progress_cb=cb,
        resume=args.resume,
        stage_label="decode_filter_overlap",
        total=len(chunk_specs),
    )

    # ── Stage 3: count (resolve stage — hash-join + group_by-sum) ────
    gene_assignments = pa_dataset.dataset(
        stage_outputs["gene_assignments"].directory
    ).to_table()
    read_demux = pa_dataset.dataset(demux_dir / "read_demux").to_table()
    feature_quant, count_stats = count_reads_per_gene(
        gene_assignments, read_demux, samples
    )

    fq_dir = output_dir / "feature_quant" / "feature_origin=gene_id"
    fq_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(feature_quant, fq_dir / "part-00000.parquet")
    (output_dir / "feature_quant" / "_SUCCESS").write_bytes(b"")
    pq.write_table(feature_quant, output_dir / "feature_quant.parquet")

    # ── Resolve-stage aggregations ────────────────────────────────────
    # alignments + alignment_blocks are materialised on demand here.
    # Memory at 200M-read scale: ~25 GB blocks + ~30 GB alignments;
    # cluster-node-friendly but a workstation-RAM stress test.
    # Streaming variant lifts in when we cross 1B alignments.
    emit_outputs: dict[str, str] = {}
    # Project only the columns the resolve stage actually consumes;
    # skips ~10 GB of unused string + small columns (cigar_string,
    # nm_tag, as_tag, read_group, acquisition_id, mapq, flag) at scan
    # time. cigar_string alone is 5-20 GB at PromethION scale.
    alignments_table = pa_dataset.dataset(
        stage_outputs["alignments"].directory
    ).to_table(columns=[
        "alignment_id", "read_id", "ref_name", "strand",
        "ref_start", "ref_end",
        "is_secondary", "is_supplementary",
    ])
    blocks_table = pa_dataset.dataset(
        stage_outputs["alignment_blocks"].directory
    ).to_table()

    # ── Intron clustering — always-on (introns.parquet) ──────────────
    # The clustered INTRON_TABLE is the canonical splice-junction
    # artifact downstream consumers (transcriptome cluster,
    # derived-annotation pass) consume.
    introns = aggregate_junctions(
        blocks_table, alignments_table, genome, annotation=annotation,
    )
    if cluster_introns:
        introns = cluster_junctions(
            introns,
            tolerance_bp=int(args.intron_tolerance_bp),
            motif_priority=intron_motif_priority,
        )
    introns_path = output_dir / "introns.parquet"
    pq.write_table(introns, introns_path)
    emit_outputs["introns"] = str(introns_path)

    # ── Per-read sample resolution (always emitted) ──────────────────
    # read_samples.parquet is the viz-facing per-read sample assignment
    # the genome browser's read pile-up track joins against to color
    # alignments by sample. Also used downstream as `read_to_sample` for
    # the coverage + derived-annotation passes' per-sample
    # stratification, so the reduction runs once and feeds both
    # consumers. Chimera policy lives inside `build_read_samples` — the
    # same agreement rule the count stage uses.
    read_samples_table = build_read_samples(read_demux, samples)
    read_samples_path = output_dir / "read_samples.parquet"
    pq.write_table(read_samples_table, read_samples_path)
    emit_outputs["read_samples"] = str(read_samples_path)
    read_to_sample_table = read_samples_table.select(["read_id", "sample_id"])

    # ── Coverage pile-up + derived annotation ─────────────────────────
    # The two functions are now siblings with path-based handoff:
    # build_pileup streams COVERAGE_TABLE batches to coverage.parquet;
    # build_derived_annotation re-reads that file (small post-RLE), and
    # streams BLOCK_EXON_ASSIGNMENT_TABLE to block_exon_assignments.parquet
    # which compute_exon_psi consumes as a dataset. No giant in-memory
    # handoffs between these passes anymore.
    need_pileup = emit_coverage or emit_derived_annotation
    coverage_path: Path | None = None
    if need_pileup:
        coverage_path = output_dir / "coverage.parquet"
        build_pileup(
            blocks_table, alignments_table, genome.contigs,
            output_path=coverage_path,
            read_to_sample=read_to_sample_table,
        )

    if emit_derived_annotation and coverage_path is not None:
        # Local import: derived_annotation depends on Part B schemas
        # registered when the module is imported.
        from constellation.sequencing.quant.derived_annotation import (
            build_derived_annotation,
        )
        from constellation.sequencing.reference.annotation_io import save_annotation

        block_assignments_path = output_dir / "block_exon_assignments.parquet"
        derived_annotation, _ba_path, exon_psi = build_derived_annotation(
            coverage=coverage_path,
            introns=introns,
            alignment_blocks=blocks_table,
            alignments=alignments_table,
            contigs=genome.contigs,
            read_to_sample=read_to_sample_table,
            block_assignments_output_path=block_assignments_path,
            min_exon_depth=int(args.min_exon_depth),
            min_intron_read_count=int(args.min_intron_read_count),
        )
        derived_dir = output_dir / "derived_annotation"
        save_annotation(derived_annotation, derived_dir, format="parquet_dir")
        exon_psi_path = output_dir / "exon_psi.parquet"
        pq.write_table(exon_psi, exon_psi_path)
        emit_outputs["derived_annotation"] = str(derived_dir)
        emit_outputs["block_exon_assignments"] = str(block_assignments_path)
        emit_outputs["exon_psi"] = str(exon_psi_path)

    if emit_coverage and coverage_path is not None:
        emit_outputs["coverage"] = str(coverage_path)
    elif coverage_path is not None and not emit_coverage:
        # Coverage was needed for derived_annotation but the user opted
        # out of the final output — unlink the transient file.
        try:
            coverage_path.unlink()
        except FileNotFoundError:
            pass

    # ── Wide gene × sample TSVs (human-facing) ───────────────────────
    matrix_outputs: dict[str, str] = {}
    if args.matrix_format != "none":
        if args.matrix_format in ("count", "both"):
            counts_matrix = build_gene_matrix(
                feature_quant, annotation, genome, samples,
                value="count", min_count=args.matrix_min_count,
            )
            counts_path = output_dir / "gene_counts.tsv"
            counts_path.write_text(render_gene_matrix_tsv(counts_matrix))
            matrix_outputs["gene_counts_tsv"] = str(counts_path)
        if args.matrix_format in ("tpm", "both"):
            tpm_matrix = build_gene_matrix(
                feature_quant, annotation, genome, samples,
                value="tpm", min_count=args.matrix_min_count,
            )
            tpm_path = output_dir / "gene_tpm.tsv"
            tpm_path.write_text(render_gene_matrix_tsv(tpm_matrix))
            matrix_outputs["gene_tpm_tsv"] = str(tpm_path)

    # ── Aggregate per-worker stats for the manifest ──────────────────
    if stage_outputs["stats"].shard_paths:
        stats_table = pa_dataset.dataset(
            stage_outputs["stats"].directory
        ).to_table()
        per_stage = {
            "decoded": int(pa.compute.sum(stats_table.column("decoded")).as_py()),
            "after_filter": int(
                pa.compute.sum(stats_table.column("after_filter")).as_py()
            ),
            "after_overlap": int(
                pa.compute.sum(stats_table.column("after_overlap")).as_py()
            ),
        }
    else:
        per_stage = {"decoded": 0, "after_filter": 0, "after_overlap": 0}
    per_stage.update(
        {
            "reads_with_sample": count_stats["reads_with_sample"],
            "reads_without_sample": count_stats["reads_without_sample"],
            "unique_(gene,sample)_pairs": count_stats["unique_(gene,sample)_pairs"],
            "total_count": count_stats["total_count"],
            "samples_normalised": count_stats.get("samples_normalised", 0),
        }
    )

    manifest_outputs: dict[str, str] = {
        "bam": str(aligned_bam),
        "alignments": str(stage_outputs["alignments"].directory),
        "alignment_tags": str(stage_outputs["alignment_tags"].directory),
        "gene_assignments": str(stage_outputs["gene_assignments"].directory),
        "feature_quant": str(output_dir / "feature_quant.parquet"),
    }
    if emit_blocks and "alignment_blocks" in stage_outputs:
        manifest_outputs["alignment_blocks"] = str(
            stage_outputs["alignment_blocks"].directory
        )
    if emit_cs and "alignment_cs" in stage_outputs:
        manifest_outputs["alignment_cs"] = str(
            stage_outputs["alignment_cs"].directory
        )
    manifest_outputs.update(emit_outputs)
    manifest_outputs.update(matrix_outputs)

    from constellation.sequencing.transcriptome.manifest import write_align_manifest

    sample_names = (
        sorted(set(samples.samples.column("sample_name").to_pylist()))
        if samples.samples.num_rows > 0 else None
    )
    write_align_manifest(
        output_dir / "manifest.json",
        reference_handle=reference_handle,
        reference_path=str(reference),
        assembly_accession=assembly_accession,
        demux_dir=str(demux_dir),
        input_files=[str(p) for p in bam_inputs],
        parameters={
            "threads": args.threads,
            "chunk_size": args.chunk_size,
            "min_length": args.min_length,
            "min_aligned_fraction": args.min_aligned_fraction,
            "min_mapq": args.min_mapq,
            "allow_antisense": args.allow_antisense,
            "min_overlap_fraction": args.min_overlap_fraction,
            "matrix_format": args.matrix_format,
            "matrix_min_count": args.matrix_min_count,
            "no_cluster_junctions": bool(args.no_cluster_junctions),
            "intron_tolerance_bp": int(args.intron_tolerance_bp),
            "intron_motif_priority": str(args.intron_motif_priority),
            "no_coverage": bool(args.no_coverage),
            "no_derived_annotation": bool(args.no_derived_annotation),
            "min_exon_depth": int(args.min_exon_depth),
            "min_intron_read_count": int(args.min_intron_read_count),
            "emit_cs_tags": bool(emit_cs),
            "intron_min_bp": int(args.intron_min_bp),
            "organism_profile": args.organism_profile,
            "max_intron_length": args.max_intron_length,
            "non_canonical_cost": args.non_canonical_cost,
            "junc_bed": args.junc_bed,
            "junc_bonus": args.junc_bonus,
            "minimap2_extra": args.minimap2_extra,
        },
        stages=per_stage,
        outputs=manifest_outputs,
        samples=sample_names,
        minimap2_resolved_args=list(minimap2_resolved_args),
    )
    (output_dir / "_SUCCESS").write_bytes(b"")

    # ── Diagnostic report ──────────────────────────────────────────────
    # Always attempt unless the user opts out. Failures are logged but
    # never break a successful pipeline run.
    if getattr(args, "report", True):
        try:
            from constellation.sequencing.transcriptome.align.diagnostics import (
                build_align_diagnostics_report,
            )
            report_path = build_align_diagnostics_report(
                output_dir,
                reference=genome,
                annotation=annotation,
                organism_profile=args.organism_profile,
            )
            if not args.progress:
                print(
                    f"diagnostic report: {report_path}",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"WARNING: diagnostic report generation failed: "
                f"{type(exc).__name__}: {exc}. The align outputs are "
                f"complete; re-run with `constellation transcriptome "
                f"diagnose --align-dir {output_dir}` to retry.",
                file=sys.stderr,
                flush=True,
            )

    if not args.progress:
        print(
            f"align done: {per_stage['decoded']} alignments decoded → "
            f"{per_stage['after_filter']} kept → "
            f"{per_stage['after_overlap']} overlapping a gene → "
            f"{per_stage['unique_(gene,sample)_pairs']} (gene, sample) cells, "
            f"total count {per_stage['total_count']}",
            flush=True,
        )
    return 0


def _trim_sequences_to_large_string(
    seq_col,  # pa.Array | pa.ChunkedArray, string or large_string
    starts,  # pa.Array | pa.ChunkedArray, integer
    ends,  # pa.Array | pa.ChunkedArray, integer
    *,
    chunk_size: int = 5_000_000,
):
    """Per-row slice of a string/large_string column → LargeStringArray.

    pyarrow's ``pc.utf8_slice_codeunits`` accepts scalar start/stop only,
    so a per-row trim (transcript-window extraction at PromethION scale)
    has to drop to numpy. The buffer-construction approach copies bytes
    directly between the input values buffer and a new output values
    buffer (no Python-string round-trip), bounding intermediate memory
    to ``chunk_size`` rows' worth of output. Replaces the prior
    ``4 × to_pylist + Python loop`` that materialised tens of GB of
    Python strings on a single thread.

    Null sequences in the input become **empty strings** in the output
    (matches the prior CLI semantics — not nulls, so the output array
    has ``null_count=0``).
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    if isinstance(seq_col, pa.ChunkedArray):
        seq_col = seq_col.combine_chunks()
    if isinstance(starts, pa.ChunkedArray):
        starts = starts.combine_chunks()
    if isinstance(ends, pa.ChunkedArray):
        ends = ends.combine_chunks()
    if pa.types.is_string(seq_col.type):
        seq_col = pc.cast(seq_col, pa.large_string())

    n = len(seq_col)
    if n == 0:
        return pa.chunked_array([], type=pa.large_string())

    seq_offsets = np.frombuffer(seq_col.buffers()[1], dtype=np.int64)
    seq_buf = np.frombuffer(seq_col.buffers()[2], dtype=np.uint8)
    ts_arr = np.asarray(starts).astype(np.int64, copy=False)
    te_arr = np.asarray(ends).astype(np.int64, copy=False)

    # Null sequences → length 0 (empty string in output).
    seq_valid = pc.is_valid(seq_col).to_numpy(zero_copy_only=False)
    ts_eff = np.where(seq_valid, ts_arr, 0).astype(np.int64, copy=False)
    te_eff = np.where(seq_valid, te_arr, 0).astype(np.int64, copy=False)

    chunks: list = []
    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        chunk_n = chunk_end - chunk_start
        chunk_row_offsets = seq_offsets[chunk_start:chunk_end]
        abs_starts_c = chunk_row_offsets + ts_eff[chunk_start:chunk_end]
        abs_ends_c = chunk_row_offsets + te_eff[chunk_start:chunk_end]
        new_lens = (abs_ends_c - abs_starts_c).astype(np.int64, copy=False)
        new_offsets = np.empty(chunk_n + 1, dtype=np.int64)
        new_offsets[0] = 0
        np.cumsum(new_lens, out=new_offsets[1:])
        total_out = int(new_offsets[-1])
        new_buf = np.empty(total_out, dtype=np.uint8)
        for i in range(chunk_n):
            a = int(abs_starts_c[i])
            b = int(abs_ends_c[i])
            if b > a:
                new_buf[new_offsets[i] : new_offsets[i + 1]] = seq_buf[a:b]
        chunks.append(
            pa.LargeStringArray.from_buffers(
                length=chunk_n,
                value_offsets=pa.py_buffer(new_offsets.tobytes()),
                data=pa.py_buffer(new_buf.tobytes()),
                null_bitmap=None,
                null_count=0,
            )
        )
    return pa.chunked_array(chunks, type=pa.large_string())


def _cmd_transcriptome_cluster(args: argparse.Namespace) -> int:
    """Phase 2 — group reads into transcript / isoform clusters.

    Inputs: a `transcriptome align` output dir (alignment_blocks/ +
    introns.parquet) + the S1 demux dir (whose ``samples/`` subdir
    carries the resolved Samples container — no ``--samples`` TSV
    needed). Outputs: clusters.parquet, cluster_membership.parquet,
    optional cluster.fa + cluster_summary.tsv.

    Fingerprints are derived fresh at every invocation against the
    INTRON_TABLE in introns.parquet, so the ``--intron-tolerance-bp``
    knob is a clustering parameter rather than an alignment parameter
    — sweeping it never requires re-running align (we re-cluster the
    raw per-position rows on the fly).
    """
    # Must precede any pyarrow / torch / sequencing import — see
    # _preload_matplotlib_for_reports docstring for the libstdc++
    # ordering rationale.
    _preload_matplotlib_for_reports()

    from collections import Counter
    from pathlib import Path

    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as pa_dataset
    import pyarrow.parquet as pq

    from constellation.core.progress import (
        NullProgress,
        StreamProgress,
    )
    from constellation.sequencing.quant import cluster_junctions
    from constellation.sequencing.reference.io import load_genome_reference
    from constellation.sequencing.samples import load_samples
    from constellation.sequencing.transcriptome.cluster.cluster_genome import (
        cluster_by_fingerprint,
    )
    from constellation.sequencing.transcriptome.cluster.fingerprints import (
        compute_read_fingerprints,
    )
    from constellation.sequencing.transcriptome.manifest import (
        read_manifest_dir,
    )

    mode = _normalise_cluster_mode(args.mode)
    seeding = _em_seeding(args.mode) if mode == "em" else "orf"
    problem = _reject_inapplicable(args, mode, seeding)
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if mode == "em":
        return _cmd_transcriptome_cluster_em(args, seeding=seeding)
    if mode == "kmer":
        return _cmd_transcriptome_cluster_denovo(args)

    if args.align_dir is None:
        print(
            "--mode genome requires --align-dir "
            "(a `transcriptome align` output dir).",
            file=sys.stderr,
        )
        return 2
    align_dir = Path(args.align_dir)
    blocks_success = align_dir / "alignment_blocks" / "_SUCCESS"
    if not blocks_success.exists():
        print(
            f"--align-dir missing alignment_blocks/_SUCCESS: {align_dir}\n"
            "rerun `transcriptome align` (block extraction is now "
            "always-on; alignment_blocks/ should always be present in "
            "a successful align output).",
            file=sys.stderr,
        )
        return 2
    introns_path = align_dir / "introns.parquet"
    if not introns_path.exists():
        print(
            f"--align-dir missing introns.parquet: {align_dir}\n"
            "rerun `transcriptome align` (intron emission is now "
            "always-on; introns.parquet is the cluster-key substrate).",
            file=sys.stderr,
        )
        return 2
    if args.reference is not None and args.reference_dir is not None:
        print(
            "error: --reference and --reference-dir are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    if args.build_consensus:
        cs_success = align_dir / "alignment_cs" / "_SUCCESS"
        if not cs_success.exists():
            print(
                f"--build-consensus requires alignment_cs/_SUCCESS in "
                f"{align_dir}; the upstream align run was invoked with "
                "--no-emit-cs-tags. Rerun `transcriptome align` without "
                "that flag (cs:long is on by default).",
                file=sys.stderr,
            )
            return 2
        if args.reference is None and args.reference_dir is None:
            print(
                "--build-consensus requires --reference <handle> (or "
                "--reference-dir <PATH>) for the genome window.",
                file=sys.stderr,
            )
            return 2

    demux_dir = Path(args.demux_dir)
    if not demux_dir.is_dir():
        raise FileNotFoundError(f"--demux-dir not found: {demux_dir}")
    if not (demux_dir / "read_demux").is_dir():
        raise FileNotFoundError(
            f"--demux-dir missing read_demux/: {demux_dir}"
        )
    if not (demux_dir / "reads").is_dir():
        raise FileNotFoundError(
            f"--demux-dir missing reads/: {demux_dir}"
        )

    # Resolve --output-dir to absolute so manifest.json's `outputs.*`
    # paths are unambiguous to downstream readers (the viz session
    # loader, future cross-validation passes). See the matching comment
    # in `_cmd_transcriptome_align`.
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "_SUCCESS").exists() and not args.resume:
        print(
            f"output dir already complete: {output_dir} "
            f"(pass --resume to short-circuit; refusing to overwrite)",
            file=sys.stderr,
        )
        return 1
    if (output_dir / "_SUCCESS").exists() and args.resume:
        print(f"--resume: output already complete: {output_dir}", flush=True)
        return 0

    # Phase 2 v1 runs single-process; the progress callback is plumbed
    # in when we lift cluster_by_fingerprint into run_batched (per-
    # contig partition parallelism). Until then there are no
    # well-defined inner stages to emit start/progress/done events on,
    # so we leave NullProgress as a no-op placeholder.
    _ = StreamProgress() if args.progress else NullProgress()

    # Stage-boundary timing logger. Under --progress we print
    # `[cluster +Xs] msg` to stderr at every well-known checkpoint
    # below + every K clusters inside cluster_by_fingerprint. Flushes
    # immediately so a cluster job's stdout buffer doesn't hide
    # progress when the wall time runs into hours. No-op when
    # --progress is off.
    import time as _time
    _t0 = _time.perf_counter()
    if args.progress:
        def _log(msg: str) -> None:
            elapsed = _time.perf_counter() - _t0
            print(f"[cluster +{elapsed:8.1f}s] {msg}",
                  file=sys.stderr, flush=True)
    else:
        def _log(msg: str) -> None:
            return None
    _log("start")

    # ── Resolve align-dir manifest for downstream provenance ─────────
    align_manifest = read_manifest_dir(align_dir)
    if align_manifest.kind != "align":
        raise ValueError(
            f"--align-dir {align_dir} has manifest kind="
            f"{align_manifest.kind!r}; expected 'align'"
        )

    # Reference identity: inherit from the upstream align manifest unless
    # the user explicitly overrides via --reference / --reference-dir.
    # The handle (when present) and assembly_accession ride forward into
    # this stage's manifest so downstream consumers can match cluster
    # outputs to the same reference axis as the align outputs.
    inherited_handle: str | None = align_manifest.reference_handle
    inherited_ref_path: str | None = align_manifest.reference_path
    inherited_assembly: str | None = align_manifest.assembly_accession

    reference: Path | None = None
    reference_handle: str | None = inherited_handle
    reference_path_str: str | None = inherited_ref_path
    assembly_accession: str | None = inherited_assembly

    if args.reference is not None or args.reference_dir is not None:
        ref_path, ref_handle, ref_assembly = _resolve_reference_args(
            handle_arg=args.reference, dir_arg=args.reference_dir
        )
        if ref_path is None:
            return 1
        reference = Path(ref_path)
        reference_handle = ref_handle
        reference_path_str = str(ref_path)
        assembly_accession = ref_assembly
        if inherited_handle and ref_handle and inherited_handle != ref_handle:
            print(
                f"warning: --reference {ref_handle!r} overrides align "
                f"manifest's {inherited_handle!r}",
                file=sys.stderr,
            )
    elif inherited_ref_path is not None:
        candidate = Path(inherited_ref_path)
        if candidate.is_dir():
            reference = candidate

    # ── Genome (only when --build-consensus) ─────────────────────────
    genome = None
    if args.build_consensus:
        if reference is None:
            print(
                "--build-consensus requires a reference but none could be "
                "resolved (align manifest carries no reference_path and no "
                "--reference / --reference-dir was passed).",
                file=sys.stderr,
            )
            return 1
        genome_dir = reference / "genome"
        if not genome_dir.is_dir():
            raise FileNotFoundError(
                f"reference must contain genome/: {reference}"
            )
        genome = load_genome_reference(genome_dir)

    # ── Samples (loaded from the demux output's persisted bundle) ────
    samples_dir = demux_dir / "samples"
    if not samples_dir.is_dir():
        sys.exit(
            f"--demux-dir {demux_dir} does not contain a 'samples/' "
            f"directory — it was produced by an older version of "
            f"constellation; re-run `constellation transcriptome "
            f"demultiplex` to upgrade its schema"
        )
    samples = load_samples(samples_dir)
    _log("resolved manifest + samples")

    # ── Materialise alignments + alignment_blocks ────────────────────
    # Project columns at scan time — cluster_by_fingerprint +
    # compute_read_fingerprints don't need cigar_string / read_group /
    # nm_tag / as_tag / mapq / flag / acquisition_id / ref_end /
    # query_start / query_end. At PromethION scale dropping the wide
    # string columns (cigar_string in particular) cuts the alignments
    # load from ~30 GB to ~8 GB.
    _alignments_cols = [
        "alignment_id", "read_id", "ref_name", "ref_start", "strand",
        "is_secondary", "is_supplementary",
    ]
    _blocks_cols = [
        "alignment_id", "block_index", "ref_start", "ref_end",
        "n_match", "n_mismatch", "n_insert", "n_delete",
    ]
    alignments_table = pa_dataset.dataset(
        align_dir / "alignments"
    ).to_table(columns=_alignments_cols)
    _log(f"loaded alignments_table ({alignments_table.num_rows:,} rows)")
    blocks_table = pa_dataset.dataset(
        align_dir / "alignment_blocks"
    ).to_table(columns=_blocks_cols)
    _log(f"loaded blocks_table ({blocks_table.num_rows:,} rows)")
    # alignment_cs is opened as a dataset (not eagerly materialised) when
    # --build-consensus is on — the consensus path filters per-cluster
    # rather than carrying the full cs:long column (~50 GB at full scale)
    # through to every _emit_cluster call. See Fix 5 in the cluster
    # refactor plan.
    alignment_cs_dataset: pa_dataset.Dataset | None = None
    if args.build_consensus:
        alignment_cs_dataset = pa_dataset.dataset(align_dir / "alignment_cs")
        _log("opened alignment_cs dataset (lazy)")

    # Genome contig table for fingerprint derivation. When --build-
    # consensus is off we still need contig names → contig_ids, but
    # we don't need full sequences. If no --reference, build the contig
    # table inline from alignments.
    if genome is not None:
        contigs_table = genome.contigs
    else:
        unique_refs = pc.unique(alignments_table.column("ref_name"))
        contigs_table = pa.table(
            {
                "contig_id": pa.array(
                    list(range(len(unique_refs))), type=pa.int64()
                ),
                "name": unique_refs,
                "length": pa.array(
                    [0] * len(unique_refs), type=pa.int64()
                ),
            }
        )

    _log("built contigs_table")

    # ── Load introns.parquet; optionally re-cluster ─────────────────
    introns_table = pq.read_table(align_dir / "introns.parquet")
    _log(f"loaded introns_table ({introns_table.num_rows:,} rows)")

    # When the user explicitly overrides --intron-tolerance-bp at
    # cluster time, re-run cluster_junctions against the raw per-position
    # rows (each row in introns.parquet is still a distinct observed
    # (donor, acceptor) pair). The motif-priority list rides as a
    # comma-separated align-manifest value.
    align_params = align_manifest.parameters
    align_tolerance = align_params.get("intron_tolerance_bp")
    align_motif_priority = str(
        align_params.get("intron_motif_priority", "GT-AG,GC-AG,AT-AC")
    )
    intron_motif_priority = tuple(
        m.strip() for m in align_motif_priority.split(",") if m.strip()
    )
    effective_tolerance: int | None = args.intron_tolerance_bp
    if (
        effective_tolerance is not None
        and align_tolerance is not None
        and int(effective_tolerance) != int(align_tolerance)
    ):
        # Override differs from align — re-cluster.
        introns_table = cluster_junctions(
            introns_table,
            tolerance_bp=int(effective_tolerance),
            motif_priority=intron_motif_priority,
        )
        _log(
            f"re-clustered introns at tolerance_bp={effective_tolerance} "
            f"({introns_table.num_rows:,} rows)"
        )
    if effective_tolerance is None:
        effective_tolerance = (
            int(align_tolerance) if align_tolerance is not None else 5
        )

    # ── Derive fingerprints fresh against the (possibly re-clustered)
    # INTRON_TABLE ───────────────────────────────────────────────────
    _log("compute_read_fingerprints: start")
    fingerprints_table = compute_read_fingerprints(
        blocks_table,
        alignments_table,
        contigs_table,
        introns_table,
    )
    _log(
        f"compute_read_fingerprints: done "
        f"({fingerprints_table.num_rows:,} fingerprints)"
    )

    # ── Pull trimmed transcript-window sequences for clustered reads ─
    # The fingerprints_table.column("read_id") ChunkedArray rides
    # directly into the dataset filter — no to_pylist + set round-trip
    # (which materialised ~7 GB of Python strings at PromethION scale).
    fp_read_id_chunked = fingerprints_table.column("read_id")

    read_demux_columns = [
        "read_id", "transcript_start", "transcript_end", "sample_id",
        "transcript_segment_index",
    ]
    read_demux_filter = pc.is_in(
        pa_dataset.field("read_id"), value_set=fp_read_id_chunked
    )
    _log("read_demux: scan start")
    read_demux = pa_dataset.dataset(demux_dir / "read_demux").to_table(
        columns=read_demux_columns,
        filter=read_demux_filter,
    )
    _log(f"read_demux: scan done ({read_demux.num_rows:,} rows before dedup)")
    # One transcript window per read for clustering — pick the lowest
    # transcript_segment_index per read_id (chimera resolution downstream
    # is out of scope for genome-guided clustering v1). The dedup replaces
    # the prior to_pylist + Python-set loop with a sort + numpy boundary
    # scan on dict-encoded read_id indices: comparing int32 codes instead
    # of strings cuts the dedup from a 30 GB Python-string Set to a
    # ~1.6 GB int32 numpy array at PromethION scale.
    if read_demux.num_rows > 0:
        read_demux = read_demux.sort_by(
            [
                ("read_id", "ascending"),
                ("transcript_segment_index", "ascending"),
            ]
        )
        rid_col = read_demux.column("read_id")
        rid_da = pc.dictionary_encode(rid_col)
        if isinstance(rid_da, pa.ChunkedArray):
            rid_da = rid_da.combine_chunks()
        rid_idx = rid_da.indices.to_numpy(zero_copy_only=False)
        n_rd = len(rid_idx)
        is_first = np.empty(n_rd, dtype=bool)
        is_first[0] = True
        if n_rd > 1:
            is_first[1:] = rid_idx[1:] != rid_idx[:-1]
        if not bool(np.all(is_first)):
            read_demux = read_demux.filter(pa.array(is_first))
    _log(f"read_demux: dedup done ({read_demux.num_rows:,} rows after dedup)")

    reads_columns = ["read_id", "sequence"]
    reads_dataset = pa_dataset.dataset(demux_dir / "reads")
    reads_schema_names = reads_dataset.schema.names
    if "dorado_quality" in reads_schema_names:
        reads_columns.append("dorado_quality")
    reads_filter = pc.is_in(
        pa_dataset.field("read_id"), value_set=fp_read_id_chunked
    )
    _log("raw_reads: scan start")
    raw_reads = reads_dataset.to_table(
        columns=reads_columns, filter=reads_filter
    )
    _log(f"raw_reads: scan done ({raw_reads.num_rows:,} rows)")
    # Cast sequence to large_string defensively — at PromethION scale
    # (~200M reads × ~500 bytes/window ≈ 100 GB) the column blows past
    # Arrow's 2 GiB int32 string-offset limit when carried through
    # joins / takes / combine_chunks downstream.
    if (
        raw_reads.num_rows > 0
        and pa.types.is_string(raw_reads.schema.field("sequence").type)
    ):
        raw_reads = raw_reads.set_column(
            raw_reads.schema.get_field_index("sequence"),
            "sequence",
            pc.cast(raw_reads.column("sequence"), pa.large_string()),
        )
        _log("raw_reads: sequence cast string → large_string")

    # Join + slice trimmed windows into a flat (read_id, sequence,
    # dorado_quality) table for cluster_by_fingerprint. The trim itself
    # uses _trim_sequences_to_large_string (numpy buffer construction)
    # to avoid the prior 4 × to_pylist + Python loop that materialised
    # tens of GB of Python strings at PromethION scale.
    trimmed_table: pa.Table
    if raw_reads.num_rows == 0 or read_demux.num_rows == 0:
        trimmed_table = pa.table(
            {
                "read_id": pa.array([], type=pa.string()),
                "sequence": pa.array([], type=pa.large_string()),
                "dorado_quality": pa.array([], type=pa.float32()),
            }
        )
    else:
        _log("raw_reads ⨝ read_demux: join start")
        joined = raw_reads.join(
            read_demux.select(
                ["read_id", "transcript_start", "transcript_end"]
            ),
            keys="read_id",
            join_type="inner",
        )
        _log(f"raw_reads ⨝ read_demux: join done ({joined.num_rows:,} rows)")
        _log("trim: vectorized buffer construction start")
        trimmed_seq = _trim_sequences_to_large_string(
            joined.column("sequence"),
            joined.column("transcript_start"),
            joined.column("transcript_end"),
        )
        _log("trim: done")
        cols: dict[str, pa.Array | pa.ChunkedArray] = {
            "read_id": joined.column("read_id"),
            "sequence": trimmed_seq,
        }
        if "dorado_quality" in joined.schema.names:
            cols["dorado_quality"] = pc.cast(
                joined.column("dorado_quality"), pa.float32()
            )
        else:
            cols["dorado_quality"] = pa.nulls(
                joined.num_rows, type=pa.float32()
            )
        trimmed_table = pa.table(cols)
    _log(f"trimmed_table built ({trimmed_table.num_rows:,} rows)")

    # ── read_to_sample for --per-sample-clusters ─────────────────────
    # 2-column Arrow table replaces the prior ~200M-entry Python dict
    # that materialised at this point at mouse scale. The downstream
    # cluster_by_fingerprint consumer joins it via Arrow.
    read_to_sample_table: pa.Table | None = None
    if args.per_sample_clusters and read_demux.num_rows > 0:
        rd_valid = read_demux.filter(
            pc.is_valid(read_demux.column("sample_id"))
        )
        read_to_sample_table = rd_valid.select(["read_id", "sample_id"])
        _log(
            f"read_to_sample built ({read_to_sample_table.num_rows:,} rows)"
        )

    # ── Cluster ──────────────────────────────────────────────────────
    _log("cluster_by_fingerprint: enter")
    clusters, membership = cluster_by_fingerprint(
        fingerprints_table,
        trimmed_table,
        alignments=alignments_table,
        alignment_blocks=blocks_table,
        alignment_cs=alignment_cs_dataset,
        genome=genome,
        read_to_sample=read_to_sample_table,
        max_5p_drift=int(args.max_5p_drift),
        max_3p_drift=int(args.max_3p_drift),
        min_cluster_size=int(args.min_cluster_size),
        build_consensus_seq=bool(args.build_consensus),
        drop_drift_filtered=bool(args.drop_drift_filtered),
        per_sample_clusters=bool(args.per_sample_clusters),
        cluster_id_seed=0,
        consensus_threads=int(args.threads),
        progress=_log if args.progress else None,
    )
    _log(
        f"cluster_by_fingerprint: done "
        f"({clusters.num_rows:,} clusters, {membership.num_rows:,} membership rows)"
    )

    # ── Write outputs ────────────────────────────────────────────────
    pq.write_table(clusters, output_dir / "clusters.parquet")
    pq.write_table(membership, output_dir / "cluster_membership.parquet")
    _log("wrote clusters.parquet + cluster_membership.parquet")

    cluster_outputs: dict[str, str] = {
        "clusters": str(output_dir / "clusters.parquet"),
        "cluster_membership": str(output_dir / "cluster_membership.parquet"),
    }

    # cluster.fa — representative sequence (or consensus when available).
    if args.write_fasta:
        rep_lookup: dict[str, str] = {
            str(rid): str(seq)
            for rid, seq in zip(
                trimmed_table.column("read_id").to_pylist(),
                trimmed_table.column("sequence").to_pylist(),
                strict=True,
            )
        }
        from constellation.core.io.fasta import write_fasta

        fasta_path = output_dir / "cluster.fa"
        rows = clusters.to_pylist()
        write_fasta(
            fasta_path,
            [
                r.get("consensus_sequence") or rep_lookup.get(r["representative_read_id"], "")
                for r in rows
            ],
            [f"cluster_{r['cluster_id']}" for r in rows],
            descriptions=[f"representative={r['representative_read_id']}" for r in rows],
            skip_empty=True,
        )
        cluster_outputs["cluster_fa"] = str(fasta_path)
        _log("wrote cluster.fa")

    # cluster_summary.tsv — size histogram + n_singletons + fraction.
    if args.write_summary:
        n_clusters = clusters.num_rows
        sizes = clusters.column("n_reads").to_pylist() if n_clusters else []
        size_hist = Counter(sizes)
        n_singletons = sum(1 for s in sizes if s == 1)
        n_input_reads = fingerprints_table.num_rows
        n_clustered = sum(sizes)
        fraction_clustered = (
            float(n_clustered) / float(n_input_reads)
            if n_input_reads > 0 else 0.0
        )
        summary_path = output_dir / "cluster_summary.tsv"
        with summary_path.open("w") as fh:
            fh.write("metric\tvalue\n")
            fh.write(f"n_clusters\t{n_clusters}\n")
            fh.write(f"n_singletons\t{n_singletons}\n")
            fh.write(f"n_input_reads\t{n_input_reads}\n")
            fh.write(f"n_clustered_reads\t{n_clustered}\n")
            fh.write(f"fraction_clustered\t{fraction_clustered:.6f}\n")
            fh.write("\n")
            fh.write("cluster_size\tn_clusters\n")
            for size in sorted(size_hist.keys()):
                fh.write(f"{size}\t{size_hist[size]}\n")
        cluster_outputs["cluster_summary_tsv"] = str(summary_path)
        _log("wrote cluster_summary.tsv")

    # ── Manifest + _SUCCESS ──────────────────────────────────────────
    from constellation.sequencing.transcriptome.manifest import (
        write_cluster_manifest,
    )

    sample_names = (
        sorted(set(samples.samples.column("sample_name").to_pylist()))
        if samples.samples.num_rows > 0 else None
    )
    write_cluster_manifest(
        output_dir / "manifest.json",
        reference_handle=reference_handle,
        reference_path=reference_path_str,
        assembly_accession=assembly_accession,
        align_dir=str(align_dir),
        demux_dir=str(demux_dir),
        parameters={
            "mode": str(args.mode),
            "max_5p_drift": int(args.max_5p_drift),
            "max_3p_drift": int(args.max_3p_drift),
            "intron_tolerance_bp": int(effective_tolerance),
            "intron_motif_priority": ",".join(intron_motif_priority),
            "min_cluster_size": int(args.min_cluster_size),
            "drop_drift_filtered": bool(args.drop_drift_filtered),
            "build_consensus": bool(args.build_consensus),
            "per_sample_clusters": bool(args.per_sample_clusters),
            "write_fasta": bool(args.write_fasta),
            "write_summary": bool(args.write_summary),
            "threads": int(args.threads),
        },
        stages={
            "n_input_fingerprints": int(fingerprints_table.num_rows),
            "n_clusters": int(clusters.num_rows),
            "n_membership_rows": int(membership.num_rows),
            "n_samples": int(len(list(samples.ids))),
        },
        outputs=cluster_outputs,
        samples=sample_names,
    )
    (output_dir / "_SUCCESS").write_bytes(b"")

    # ── Diagnostic report ──────────────────────────────────────────────
    # Failures don't break the pipeline; they log a re-run hint pointing
    # at the standalone `transcriptome diagnose` verb.
    if getattr(args, "report", True):
        try:
            from constellation.sequencing.transcriptome.cluster.diagnostics import (
                build_cluster_diagnostics_report,
            )
            report_path = build_cluster_diagnostics_report(
                output_dir,
                reference=genome,
            )
            if not args.progress:
                print(
                    f"diagnostic report: {report_path}",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"WARNING: diagnostic report generation failed: "
                f"{type(exc).__name__}: {exc}. The cluster outputs are "
                f"complete; re-run with `constellation transcriptome "
                f"diagnose --cluster-dir {output_dir}` to retry.",
                file=sys.stderr,
                flush=True,
            )

    if not args.progress:
        print(
            f"cluster done: {fingerprints_table.num_rows} input fingerprints → "
            f"{clusters.num_rows} clusters "
            f"({membership.num_rows} membership rows)",
            flush=True,
        )
    return 0


def _overhang(value: str) -> int:
    """`--max-{5,3}p-overhang`: an int, or 'inf' / 'none' / negative.

    The verify gate is a plain `overhang > max` comparison, so "unbounded" is
    a value no real overhang reaches. Parsed here rather than spelled as a
    magic number at the call site, so `inf:100` round-trips into the manifest
    legibly.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.verify import (
        UNBOUNDED_OVERHANG,
    )

    if value.strip().lower() in {"inf", "none", "unbounded"}:
        return UNBOUNDED_OVERHANG
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer or 'inf', got {value!r}"
        ) from None
    return UNBOUNDED_OVERHANG if n < 0 else n


#: Pre-rename --mode spellings, accepted so existing scripts and manifests
#: keep working. They describe provenance where the canonical names describe
#: the mechanism, which is what a user actually chooses between.
_CLUSTER_MODE_ALIASES = {"genome-guided": "genome", "de-novo": "kmer"}

#: The EM spellings. All three are the same MECHANISM — an EM loop — and
#: differ only in how round 1 is seeded, so they collapse to one mode plus a
#: seeding choice rather than becoming separate values of the `mode` column.
#: That keeps `clusters.parquet` and the viz colour maps untouched, and makes
#: the eventual `--mode em --seeding kmer` consolidation a pure CLI change.
_EM_SEEDING = {"em": "orf", "em-orf": "orf", "em-kmer": "kmer"}


def _normalise_cluster_mode(mode: str) -> str:
    """Canonical --mode, warning once on a deprecated spelling."""
    if mode in _EM_SEEDING:
        return "em"
    canonical = _CLUSTER_MODE_ALIASES.get(mode)
    if canonical is None:
        return mode
    print(
        f"note: --mode {mode} is deprecated; use --mode {canonical}. "
        "The modes are named for the mechanism now "
        "(genome / kmer / em-orf / em-kmer).",
        file=sys.stderr,
    )
    return canonical


def _em_seeding(mode: str) -> str:
    """Which round-1 seeder `--mode` asked for: 'orf' or 'kmer'.

    Bare `em` means `em-orf` — under-specified rather than wrong, so it is a
    note rather than a deprecation. The default deliberately does NOT flip to
    kmer seeding yet: it dominates ORF seeding on every measured round-1 axis,
    but the multi-round comparison that would justify the flip is the reason
    this exists, and flipping first destroys the baseline it is measured
    against.
    """
    if mode == "em":
        print(
            "note: --mode em now names its seeder explicitly. This run uses "
            "--mode em-orf (one template per distinct ORF); --mode em-kmer "
            "seeds from read clusters instead.",
            file=sys.stderr,
        )
    return _EM_SEEDING.get(mode, "orf")


#: Flags of the merge this version removed, and what to say when one is
#: passed. Keyed by argparse dest.
_REMOVED_CLUSTER_FLAGS = {
    "p_merge": (
        "--p-merge was removed: identity is no longer measured on a local "
        "alignment, and a fraction is length-dependent. Use --merge-max-edits "
        "(edits over the shared span; default 0) with --merge."
    ),
    "merge_min_coverage": (
        "--merge-min-coverage was removed: end tolerance is in nucleotides "
        "now, not a proportion. Use --merge-5p-tolerance / "
        "--merge-3p-tolerance (default 30 / 30)."
    ),
}


def _reject_inapplicable(args, mode: str, seeding: str) -> str | None:
    """A flag that does nothing under this mode is an error, not a no-op.

    Silently ignoring `--fold-identity` under kmer seeding means a swept
    parameter had no effect and the run looks like evidence about it.
    """
    # Removed flags first, and in every mode: what they meant is gone, so
    # "this mode does not use it" would be the wrong thing to say.
    for dest, message in _REMOVED_CLUSTER_FLAGS.items():
        if getattr(args, dest, None) is not None:
            return message

    em = mode == "em"
    banned: list[tuple[str, bool, str]] = [
        # (flag, is-set, what to use instead)
        (
            "--identity",
            args.identity is not None and em and seeding == "orf",
            "--fold-identity (the ORF-level fold gate)",
        ),
        (
            "--max-5p-overhang",
            args.max_5p_overhang is not None and em and seeding == "orf",
            "nothing — the ORF fold verifies with unbounded ends by design",
        ),
        (
            "--max-3p-overhang",
            args.max_3p_overhang is not None and em and seeding == "orf",
            "nothing — the ORF fold verifies with unbounded ends by design",
        ),
        (
            "--fold-identity",
            args.fold_identity is not None and em and seeding == "kmer",
            "--identity (the read-to-read gate)",
        ),
        (
            "--coverage-route" if args.coverage_route else "--no-coverage-route",
            args.coverage_route is not None and not em,
            "nothing — only the --mode em-* M-step has a coverage route",
        ),
        (
            "--seed-grouping",
            args.seed_grouping != "components" and not (em and seeding == "kmer"),
            "nothing — only --mode em-kmer groups reads into seed clusters",
        ),
        (
            "--estep-aligner",
            args.estep_aligner != "minimap2" and not em,
            "nothing — only the --mode em-* E-step has an aligner choice",
        ),
        (
            "--p-floor-quality-scale",
            args.p_floor_quality_scale is not None and not em,
            "nothing — only the --mode em-* E-step admits on a floor",
        ),
        (
            "--end-tolerance",
            getattr(args, "end_tolerance", None) is not None and not em,
            "nothing — only the --mode em-* loop matches extents",
        ),
        (
            "--mstep-evidence",
            getattr(args, "mstep_evidence", None) is not None and not em,
            "nothing — only the --mode em-* M-step keeps evidence",
        ),
        (
            "--estep-probes-per-read",
            args.estep_probes_per_read is not None
            and not (em and args.estep_aligner == "native"),
            "--estep-aligner native, whose candidate join is what chooses "
            "the probes",
        ),
    ]
    for flag in (
        "--split-profile",
        "--min-linkage-phi",
        "--depletion-max-ratio",
        "--homopolymer-splits",
        "--homopolymer-min-run",
        "--single-site-min-frac",
        "--single-site-min-reads",
        "--single-site-indels",
        "--single-site-from-round",
        "--sample-splits",
        "--sample-split-test",
        "--sample-split-alpha",
        "--sample-split-min-effect",
        "--sample-split-overdispersion",
        "--sample-split-min-reads",
        "--sample-units",
    ):
        value = getattr(args, flag[2:].replace("-", "_"), None)
        if isinstance(value, bool) and flag in (
            "--homopolymer-splits",
            "--single-site-indels",
            "--sample-splits",
        ):
            shown = flag if value else "--no-" + flag[2:]
        else:
            shown = flag
        banned.append(
            (
                shown,
                value is not None and not em,
                "nothing — only the --mode em-* M-step splits on this evidence",
            )
        )
    graph_mode = "rounds" if args.template_graph is None else args.template_graph
    graph_on = em and graph_mode != "off"
    # Merge is on by default wherever there is a graph; `--template-graph
    # off` with neither spelling of --merge is the one case that resolves
    # it off, since there is nothing to merge on.
    merging = em and (args.merge is True or (args.merge is None and graph_on))
    if args.merge is True and graph_mode == "off":
        return (
            "--merge needs the template graph, and --template-graph off runs "
            "nothing after the M-step. Drop one of them."
        )
    banned.append(
        (
            "--template-graph",
            args.template_graph is not None and not em,
            "nothing — only the --mode em-* loop relates its templates",
        )
    )
    banned.append(
        (
            "--merge" if args.merge else "--no-merge",
            args.merge is not None and not em,
            "nothing — only the --mode em-* loop merges templates",
        )
    )
    for flag in (
        "--graph-identity-floor",
        "--graph-5p-tolerance",
        "--graph-3p-tolerance",
    ):
        banned.append(
            (
                flag,
                getattr(args, flag[2:].replace("-", "_")) is not None
                and not graph_on,
                "--mode em-* with the template graph on, which is the only "
                "thing that reads it",
            )
        )
    # The predicate defines the `mergeable` column of the graph whether or
    # not the run merges, so its knobs act whenever there is a graph.
    for flag in (
        "--merge-max-edits",
        "--merge-5p-tolerance",
        "--merge-3p-tolerance",
        "--merge-min-reads",
    ):
        banned.append(
            (
                flag,
                getattr(args, flag[2:].replace("-", "_")) is not None
                and not graph_on,
                "--mode em-* with the template graph on: it defines which "
                "edges are `mergeable`",
            )
        )
    banned.append(
        (
            "--merge-siblings",
            args.merge_siblings and not graph_on,
            "--mode em-* with the template graph on: it defines which edges "
            "are `mergeable`",
        )
    )
    banned.append(
        (
            "--merge-from-round",
            args.merge_from_round is not None and not merging,
            "--merge; it only schedules merging",
        )
    )
    if merging and graph_mode == "final":
        # No graph between rounds, so only the final output merges.
        banned.append(
            (
                "--merge-from-round",
                args.merge_from_round is not None,
                "--template-graph rounds; under 'final' only the final "
                "output merges",
            )
        )
    two_pass = em and args.estep_aligner in ("edlib", "native")
    for flag in (
        "--estep-shortlist-k",
        "--estep-shortlist-frac",
        "--estep-align-workers",
    ):
        banned.append(
            (
                flag,
                getattr(args, flag[2:].replace("-", "_")) is not None
                and not two_pass,
                "--estep-aligner edlib or native, the two E-steps with a "
                "shortlist",
            )
        )
    for flag, is_set, instead in banned:
        if is_set:
            return f"--mode {args.mode} does not use {flag}; use {instead}."
    return None


def _cmd_transcriptome_cluster_em(
    args: argparse.Namespace, *, seeding: str = "orf"
) -> int:
    """`transcriptome cluster --mode em-{orf,kmer}` — the iterative EM clusterer."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.graph import (
        GraphParams,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.rounds import (
        EmParams,
        run_em,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.seed_kmer import (
        ChainedClusterError,
    )

    demux_dir = Path(args.demux_dir).expanduser().resolve()
    for sub in ("read_demux", "reads"):
        if not (demux_dir / sub).exists():
            print(
                f"{demux_dir} is not a `transcriptome demultiplex` output dir "
                f"(missing {sub}/).",
                file=sys.stderr,
            )
            return 2

    output_dir = Path(args.output_dir)
    if (output_dir / "_SUCCESS").exists() and not args.resume:
        print(
            f"{output_dir} already holds a completed run; pass --resume to "
            "continue it or choose another --output-dir.",
            file=sys.stderr,
        )
        return 2

    log = (
        (lambda m: print(f"[em] {m}", file=sys.stderr, flush=True))
        if args.progress
        else None
    )
    try:
        params = _em_params(args, seeding, EmParams, GraphParams, MStepParams)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        results = run_em(
            demux_dir, output_dir, params=params, resume=args.resume, progress=log
        )
    except ChainedClusterError as exc:
        # A seeding failure is a parameter problem the user can fix, not a
        # crash: print the guidance the exception carries and exit 2.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        # The resume stamp mismatch, and the policy refusals, land here.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not results:
        print("no clusters were produced", file=sys.stderr)
        return 1
    (output_dir / "_SUCCESS").write_bytes(b"")
    last = results[-1]
    # Counted from what was written: a final merge makes it fewer than the
    # last round's nodes.
    import pyarrow.parquet as pq

    clusters = output_dir / "clusters.parquet"
    n_clusters = (
        pq.read_metadata(clusters).num_rows if clusters.exists() else last.n_nodes
    )
    print(
        f"{len(results)} round(s); {n_clusters:,} clusters over "
        f"{last.estep.get('n_assigned', 0):,} assigned reads "
        f"({last.estep.get('n_unassigned', 0):,} unassigned)"
    )
    return 0


def _end_tolerance_arg(text: str) -> int | str:
    """``--end-tolerance``: a count of nucleotides, or ``none``."""
    if text.strip().lower() == "none":
        return "none"
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("--end-tolerance must be >= 0 or 'none'")
    return value


def _end_tolerance_kwargs(args) -> dict:
    """``end_tolerance`` for EmParams: absent keeps its default."""
    value = getattr(args, "end_tolerance", None)
    if value is None:
        return {}
    return {"end_tolerance": None if value == "none" else int(value)}


def _split_evidence_kwargs(args) -> dict:
    """The M-step's split-evidence fields: ``--split-profile``'s values, each
    overridden by its flag when given, and ``--sample-units`` resolved
    against the demux's samples. Refuses a flag the resolved settings ignore.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MStepParams,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.profiles import (
        SPLIT_FLAGS,
        check_split_flags,
        read_sample_units,
        split_settings,
    )

    explicit = {}
    for flag, name in SPLIT_FLAGS.items():
        value = getattr(args, flag[2:].replace("-", "_"), None)
        if value is not None:
            explicit[name] = value
    kwargs = split_settings(getattr(args, "split_profile", None), explicit)
    units_path = getattr(args, "sample_units", None)
    if units_path is not None:
        from constellation.sequencing.samples import load_samples

        samples_dir = Path(args.demux_dir) / "samples"
        if not samples_dir.is_dir():
            raise ValueError(
                f"--sample-units names samples, and {args.demux_dir} has no "
                f"samples/ (demultiplexed without --samples)"
            )
        kwargs["sample_units"] = read_sample_units(units_path, load_samples(samples_dir))
    check_split_flags(explicit, MStepParams(**kwargs))
    return kwargs


def _em_params(args, seeding, EmParams, GraphParams, MStepParams):  # noqa: N803
    """`EmParams` from the parsed flags, every `None` resolved for this mode.

    The classes are passed in because the handler imports them lazily — the
    CLI must not import the clusterer to print `--help`.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.seed_kmer import (
        DEFAULT_MAX_CLUSTER_READ_FRAC,
        DEFAULT_MIN_CHAIN_CLUSTER_READS,
        DEFAULT_SEED_IDENTITY,
    )

    mstep = MStepParams(
        # `min_aa_length` comes from EmParams, which sets it here itself.
        # OFF unless asked for: the operating point of every bench result
        # since 2026-09-23.
        coverage_route=bool(args.coverage_route),
        # rho defaults ON for the EM path's candidate-column test: at 1,525
        # reads a point binomial under a 1% null admits 1,924 columns where
        # rho=0.01 admits none. The shared flag's None default is resolved
        # per mode for exactly this reason.
        overdispersion=(
            0.01 if args.overdispersion is None else float(args.overdispersion)
        ),
        max_members_per_template=int(args.max_members_per_template),
        **_split_evidence_kwargs(args),
    )

    return EmParams(
        seeding=seeding,
        rounds=int(args.rounds),
        stop_frac_changed=float(args.stop_frac_changed),
        p_floor=float(args.p_floor),
        **_end_tolerance_kwargs(args),
        minimap2_n=int(args.minimap2_n),
        index_batch_size=str(args.index_batch_size),
        estep_aligner=str(args.estep_aligner),
        estep_shortlist_k=(
            32 if args.estep_shortlist_k is None else int(args.estep_shortlist_k)
        ),
        estep_shortlist_frac=(
            0.8
            if args.estep_shortlist_frac is None
            else float(args.estep_shortlist_frac)
        ),
        estep_align_workers=(
            0 if args.estep_align_workers is None else int(args.estep_align_workers)
        ),
        estep_probes_per_read=(
            32
            if args.estep_probes_per_read is None
            else int(args.estep_probes_per_read)
        ),
        mstep_evidence=(
            "compact"
            if getattr(args, "mstep_evidence", None) is None
            else str(args.mstep_evidence)
        ),
        p_floor_quality_scale=(
            None
            if args.p_floor_quality_scale is None
            else float(args.p_floor_quality_scale)
        ),
        template_graph=(
            "rounds" if args.template_graph is None else str(args.template_graph)
        ),
        graph=GraphParams(
            identity_floor=(
                0.99
                if args.graph_identity_floor is None
                else float(args.graph_identity_floor)
            ),
            tol_5p=(
                30 if args.graph_5p_tolerance is None else int(args.graph_5p_tolerance)
            ),
            tol_3p=(
                30 if args.graph_3p_tolerance is None else int(args.graph_3p_tolerance)
            ),
        ),
        # ON unless asked otherwise: `--merge` is None when neither spelling
        # was passed, and the default is to merge wherever there is a graph.
        merge=(
            args.template_graph != "off" if args.merge is None else bool(args.merge)
        ),
        merge_max_edits=(
            2 if args.merge_max_edits is None else int(args.merge_max_edits)
        ),
        # None is "the graph's tolerance", resolved by EmParams.
        merge_tol_5p=(
            None if args.merge_5p_tolerance is None else int(args.merge_5p_tolerance)
        ),
        merge_tol_3p=(
            None if args.merge_3p_tolerance is None else int(args.merge_3p_tolerance)
        ),
        merge_min_reads=(
            0 if args.merge_min_reads is None else int(args.merge_min_reads)
        ),
        merge_siblings=bool(args.merge_siblings),
        merge_from_round=(
            1 if args.merge_from_round is None else int(args.merge_from_round)
        ),
        delta_logl=float(args.near_tie_delta_logl),
        support_ratio=float(args.support_ratio),
        near_tie_z=float(args.near_tie_z),
        read_error_rate=float(args.read_error_rate),
        # The protein-annotation floor on every node (MStepParams below), and
        # under em-orf the SEEDING key as well. 30, not the parser's 60: at
        # 60 there is no Prm1 (51 aa), the most abundant transcript in the
        # tissue this pipeline was built for.
        min_aa_length=(30 if args.min_aa_length is None else int(args.min_aa_length)),
        seed_representative=str(args.seed_representative),
        min_seed_reads=int(args.min_seed_reads),
        # Per-mode defaults for the shared flags. The kmer gate's right
        # answer (0.93 / inf:100) is not the --mode kmer gate's (0.98 /
        # 30:30), so neither can be baked into the parser.
        fold_identity=(
            0.97 if args.fold_identity is None else float(args.fold_identity)
        ),
        seed_identity=(
            DEFAULT_SEED_IDENTITY if args.identity is None else float(args.identity)
        ),
        # Unset: the end tolerance (EmParams resolves it).
        seed_max_5p_overhang=(
            None if args.max_5p_overhang is None else int(args.max_5p_overhang)
        ),
        seed_max_3p_overhang=(
            None if args.max_3p_overhang is None else int(args.max_3p_overhang)
        ),
        seed_grouping=str(args.seed_grouping),
        min_shared=int(args.min_shared),
        diag_span_max=int(args.diag_span_max),
        max_cluster_read_frac=(
            DEFAULT_MAX_CLUSTER_READ_FRAC
            if args.max_seed_cluster_frac is None
            else float(args.max_seed_cluster_frac)
        ),
        min_chain_cluster_reads=(
            DEFAULT_MIN_CHAIN_CLUSTER_READS
            if args.min_chain_cluster_reads is None
            else int(args.min_chain_cluster_reads)
        ),
        kmer=int(args.kmer),
        window=int(args.window),
        # 0 means uncapped, and the kernel spells that None — passing 0
        # through literally caps every sketch at zero minimizers, so the
        # graph has no edges and every read becomes its own template.
        minimizers_per_seq=(
            int(args.minimizers_per_seq)
            if int(args.minimizers_per_seq) > 0
            else None
        ),
        max_window_length=(
            int(args.max_window_length) if args.max_window_length > 0 else None
        ),
        threads=int(args.threads),
        mstep_workers=int(args.mstep_workers),
        mstep=mstep,
        split_profile=getattr(args, "split_profile", None),
    )


def _cmd_transcriptome_cluster_denovo(args: argparse.Namespace) -> int:
    """Phase 3 — reference-free de novo first-round assembly.

    Collapses the Complete, non-fragment transcript windows from an S1
    demux dir into clusters via minimizer sketching + edit-distance
    verification + connected-components grouping, emitting a consensus +
    per-sample quant + (optional) predicted protein per cluster.
    """
    import sys
    from pathlib import Path

    from constellation.sequencing.transcriptome.cluster.denovo import (
        cluster_transcripts,
    )

    demux_dir = Path(args.demux_dir)
    if not demux_dir.is_dir():
        raise FileNotFoundError(f"--demux-dir not found: {demux_dir}")
    for sub in ("read_demux", "reads"):
        if not (demux_dir / sub).is_dir():
            print(
                f"--demux-dir missing {sub}/: {demux_dir}",
                file=sys.stderr,
            )
            return 2

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    success = output_dir / "_SUCCESS"
    if success.exists() and not args.resume:
        print(
            f"output dir already complete: {output_dir} "
            "(pass --resume to short-circuit; refusing to overwrite)",
            file=sys.stderr,
        )
        return 1
    if success.exists() and args.resume:
        print(f"--resume: output already complete: {output_dir}", flush=True)
        return 0

    # Optional Samples container (for sample-named count columns).
    samples = None
    samples_dir = demux_dir / "samples"
    if samples_dir.is_dir():
        try:
            from constellation.sequencing.samples import load_samples

            samples = load_samples(samples_dir)
        except Exception as exc:  # noqa: BLE001
            print(
                f"WARNING: could not load samples from {samples_dir}: {exc}; "
                "count columns will use numeric sample ids.",
                file=sys.stderr,
            )

    paths = cluster_transcripts(
        demux_dir,
        output_dir=output_dir,
        identity=(0.98 if args.identity is None else float(args.identity)),
        # The shared read-to-read gate: None means "this mode's default",
        # which is 0.98 / 30:30 here and 0.93 / inf:100 under --mode em-kmer.
        max_5p_overhang=(
            30 if args.max_5p_overhang is None else int(args.max_5p_overhang)
        ),
        max_3p_overhang=(
            30 if args.max_3p_overhang is None else int(args.max_3p_overhang)
        ),
        min_shared=int(args.min_shared),
        diag_span_max=int(args.diag_span_max),
        kmer=int(args.kmer),
        window=int(args.window),
        minimizers_per_seq=(
            int(args.minimizers_per_seq) if int(args.minimizers_per_seq) > 0 else None
        ),
        min_cluster_size=int(args.min_cluster_size),
        min_abundance=int(args.min_abundance),
        max_cluster_rounds=int(args.max_cluster_rounds),
        error_model=str(args.error_model),
        overdispersion=float(args.overdispersion or 0.0),
        fold_insertions=bool(args.fold_insertions),
        max_window_length=(
            int(args.max_window_length) if args.max_window_length > 0 else None
        ),
        predict_orfs=bool(args.predict_orfs),
        min_aa_length=(60 if args.min_aa_length is None else int(args.min_aa_length)),
        emit_cluster_detail=bool(args.emit_cluster_detail),
        detail_top_n=int(args.detail_top_n),
        emit_alignments=bool(args.emit_alignments),
        threads=int(args.threads),
        samples=samples,
        write_fasta=bool(args.write_fasta),
        report=bool(getattr(args, "report", True)),
        verbose=bool(args.progress),
        resume=bool(args.resume),
    )

    if not args.progress and "report" in paths:
        print(f"diagnostic report: {paths['report']}", flush=True)

    if not args.progress:
        import pyarrow.parquet as pq

        n_clusters = pq.read_metadata(paths["clusters"]).num_rows
        print(
            f"de-novo cluster done: {n_clusters} clusters → {output_dir}",
            flush=True,
        )
    return 0


def _atlas_verify_arg(text: str):
    """``--verify``: ``all`` or a count of clusters, 0 or more."""
    if text == "all":
        return "all"
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("--verify takes 'all' or a number of clusters") from None
    if n < 0:
        raise argparse.ArgumentTypeError("--verify must be 0 or more")
    return n


def _cmd_transcriptome_annotate(args: argparse.Namespace) -> int:
    """Annotate an atlas and publish the result as a new revision."""
    import sys
    from pathlib import Path

    from constellation.annotation.base import AnnotatorUnavailable
    from constellation.annotation.databases import DatabaseError
    from constellation.core.locks import LockHeld
    from constellation.core.revisions import RevisionError
    from constellation.sequencing.transcriptome.annotate.read_vote import ReadVoteRefused
    from constellation.sequencing.transcriptome.annotate.workflow import (
        AnnotateError,
        align_reference_handle,
        annotate_atlas,
        reference_from_dir,
        reference_from_handle,
    )
    from constellation.sequencing.transcriptome.atlas.read import AtlasError
    from constellation.thirdparty.registry import ToolNotFoundError

    def err(msg: str, code: int = 1) -> int:
        print(f"error: {msg}", file=sys.stderr)
        return code

    names = (
        None
        if args.annotators is None
        else list(dict.fromkeys(a.strip() for a in args.annotators.split(",") if a.strip()))
    )
    databases = [d.strip() for d in args.databases.split(",") if d.strip()]
    use: dict[str, str] = {}
    for item in args.use:
        name, sep, key = item.partition("=")
        name, key = name.strip(), key.strip()
        if not sep or not name or not key:
            return err(f"--use {item!r}: give NAME=IDENTITY_KEY", 2)
        if name in use:
            return err(f"--use names {name} twice", 2)
        use[name] = key
    if args.reference and args.reference_dir:
        return err("give --reference or --reference-dir, not both", 2)
    if args.threads < 1:
        return err("--threads must be at least 1", 2)
    align = Path(args.align_dir).expanduser() if args.align_dir else None
    say = (lambda m: print(m, file=sys.stderr, flush=True)) if args.progress else None
    try:
        reference = None
        if args.reference_dir:
            reference = reference_from_dir(args.reference_dir)
        elif args.reference:
            reference = reference_from_handle(args.reference)
        elif align is not None and (handle := align_reference_handle(align)):
            try:
                reference = reference_from_handle(handle)
            except AnnotateError as exc:
                print(
                    f"note: the align's reference {handle} is not installed here "
                    f"({exc}); no proteome search and no gene names. Give "
                    f"--reference-dir to name one.",
                    file=sys.stderr,
                )
        result = annotate_atlas(
            Path(args.atlas).expanduser(),
            annotators=names,
            align_dir=align,
            reference=reference,
            databases=databases,
            min_reads=args.min_reads,
            threads=args.threads,
            cache_root=Path(args.cache_dir).expanduser() if args.cache_dir else None,
            min_found_fraction=args.min_found_fraction,
            use=use,
            optional_layers=args.layer,
            progress=say,
        )
    except LockHeld:
        return err(f"another build of {args.atlas} is running (it holds the atlas's lock)")
    except ReadVoteRefused as exc:
        return err(f"read_vote refused: {exc}")
    except (
        AnnotateError,
        AtlasError,
        DatabaseError,
        RevisionError,
        ToolNotFoundError,
        AnnotatorUnavailable,
        FileNotFoundError,
    ) as exc:
        return err(str(exc))
    print(f"annotated: revision {result.revision} at {result.directory}")
    for name, states in result.record["feature_table"]["sets"].items():
        print(f"  {name}: " + ", ".join(f"{k} {v:,}" for k, v in sorted(states.items())))
    for name, status in result.record.get("layers", {}).items():
        print(f"  layer {name}: {status}")
    return 0


def _cmd_transcriptome_atlas(args: argparse.Namespace) -> int:
    """Build (or bring up to date) a finished EM run's atlas."""
    import sys
    from pathlib import Path

    from constellation.core.locks import LockHeld
    from constellation.core.manifests import ManifestError
    from constellation.sequencing.transcriptome.atlas.store import StoreError
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        AtlasBuildError,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        ReplayError,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        StaleShardsError,
    )

    run = Path(args.run).expanduser()
    if not (run / "clusters.parquet").exists() or not (run / "rounds").is_dir():
        print(
            f"error: {run} is not a finished EM run (no clusters.parquet and rounds/)",
            file=sys.stderr,
        )
        return 2
    if args.threads < 1:
        print("error: --threads must be at least 1", file=sys.stderr)
        return 2
    out = Path(args.output_dir).expanduser() if args.output_dir else None
    say = (lambda m: print(m, file=sys.stderr, flush=True)) if args.progress else None
    try:
        b = build_atlas(
            run,
            out,
            demux_dir=Path(args.demux_dir).expanduser() if args.demux_dir else None,
            sample_metadata=(
                False
                if args.no_sample_metadata
                else Path(args.sample_metadata).expanduser()
                if args.sample_metadata
                else None
            ),
            threads=args.threads,
            resume=args.resume,
            fasta=not args.no_fasta,
            evidence=not args.no_evidence,
            verify=args.verify,
            verify_seed=args.verify_seed,
            force=args.force,
            prune=args.prune,
            progress=say,
        )
    except LockHeld:
        where = out or run / "atlas"
        print(f"error: another build of {where} is running (it holds {where}/.lock)", file=sys.stderr)
        return 1
    except (
        AtlasBuildError,
        ReplayError,
        StaleShardsError,
        StoreError,
        ManifestError,
        OSError,
    ) as exc:
        # OSError: a read-only or full --output-dir, a file in the way.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    m = b.manifest
    if b.built:
        state = "built"
    elif "adopted" in b.report:
        state = "published (a finished revision that holds every stage)"
    else:
        state = "up to date"
    print(f"atlas {state}: {b.revision_dir}")
    for name, note in sorted(b.report.get("notes", {}).items()):
        print(f"  {name}: {note}")
    print(f"  {m.n_clusters:,} clusters, {m.n_reads:,} member reads (round {m.round})")
    if m.placement:
        p = m.placement
        print(
            f"  placed {p.get('placed', 0):,} (admitted {p.get('admitted', 0):,}; below floor "
            f"{p.get('below_floor', 0):,}, under-placed {p.get('under_placed', 0):,}, extent "
            f"refused {p.get('extent_refused', 0):,}), unplaced {p.get('unplaced', 0):,}"
        )
    if m.reused and b.built:
        print(f"  reused: {', '.join(f'{k} (from {v})' for k, v in sorted(m.reused.items()))}")
    checked = b.report.get("verify")
    if checked:
        print(
            f"  verified: {checked['verified_reads']:,} reads of "
            f"{checked['verified_clusters']:,} clusters rebuilt from the store"
        )
    cleared = b.report.get("cleared")
    if cleared:
        print(f"  removed what an earlier build left: {', '.join(cleared)}")
    pruned = b.report.get("pruned")
    if pruned is not None:
        removed = pruned["removed"]
        print(f"  pruned {len(removed)} older revision(s){': ' if removed else ''}{', '.join(removed)}")
        for rev, why in sorted(pruned["spared"].items()):
            print(f"  kept {rev}: {why}")
        if pruned.get("leftovers"):
            print(f"  removed what an earlier build left: {', '.join(pruned['leftovers'])}")
    if "prune_error" in b.report:
        print(f"error: the atlas is published, but pruning failed: {b.report['prune_error']}", file=sys.stderr)
        return 1
    return 0


def _cmd_transcriptome_diagnose(args: argparse.Namespace) -> int:
    """Regenerate diagnostic report(s) for an existing align / cluster dir.

    Read-only — never re-runs pipeline stages. Loads each input dir's
    manifest, resolves a reference (from --reference / --reference-dir
    override or the manifest), and calls the corresponding
    build_*_diagnostics_report orchestrator. Output paths default to
    ``<input-dir>/diagnostics/`` per stage.
    """
    # Must precede any pyarrow / sequencing import — see
    # _preload_matplotlib_for_reports docstring for the libstdc++
    # ordering rationale.
    _preload_matplotlib_for_reports()

    import sys
    from pathlib import Path

    if args.reference is not None and args.reference_dir is not None:
        print(
            "error: --reference and --reference-dir are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    if not args.align_dir and not args.cluster_dir:
        print(
            "error: at least one of --align-dir / --cluster-dir is required",
            file=sys.stderr,
        )
        return 2

    # Reference resolution — try the override first; if no override and
    # both stages share the same reference (via manifest), the orchestrators
    # auto-load it themselves. We only resolve here if an override was given.
    reference = None
    annotation = None
    if args.reference is not None or args.reference_dir is not None:
        from constellation.sequencing.reference.annotation_io import load_annotation
        from constellation.sequencing.reference.io import load_genome_reference

        ref_path, _ref_handle, _ref_assembly = _resolve_reference_args(
            handle_arg=args.reference, dir_arg=args.reference_dir
        )
        if ref_path is None:
            return 1
        if (ref_path / "genome").is_dir():
            reference = load_genome_reference(ref_path / "genome")
        if (ref_path / "annotation").is_dir():
            annotation = load_annotation(ref_path / "annotation")

    rc = 0
    if args.align_dir:
        from constellation.sequencing.transcriptome.align.diagnostics import (
            build_align_diagnostics_report,
        )
        align_dir = Path(args.align_dir).expanduser().resolve()
        if not align_dir.is_dir():
            print(f"error: --align-dir not found: {align_dir}", file=sys.stderr)
            return 1
        try:
            report_path = build_align_diagnostics_report(
                align_dir,
                reference=reference,
                annotation=annotation,
                organism_profile=args.organism_profile,
            )
            print(f"align report: {report_path}", flush=True)
        except Exception as exc:
            print(
                f"error: align report generation failed: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            rc = 1

    if args.cluster_dir:
        cluster_dir = Path(args.cluster_dir).expanduser().resolve()
        if not cluster_dir.is_dir():
            print(f"error: --cluster-dir not found: {cluster_dir}", file=sys.stderr)
            return 1
        # A de-novo cluster dir has no reference, no gene spans, no
        # drift filter and no intron chains, so the genome-guided
        # builder produces a report of failures and irrelevant stubs —
        # and, since this command exists to recover a failed automatic
        # report, it failed exactly where it was needed. Dispatch on
        # what the directory actually contains.
        is_denovo = (cluster_dir / "cluster_variants.parquet").is_file()
        try:
            if is_denovo:
                from constellation.sequencing.transcriptome.cluster.denovo.diagnostics import (  # noqa: E501
                    build_denovo_diagnostics_report,
                )

                report_path = build_denovo_diagnostics_report(cluster_dir)
            else:
                from constellation.sequencing.transcriptome.cluster.diagnostics import (  # noqa: E501
                    build_cluster_diagnostics_report,
                )

                report_path = build_cluster_diagnostics_report(
                    cluster_dir,
                    reference=reference,
                    annotation=annotation,
                )
            print(f"cluster report: {report_path}", flush=True)
        except Exception as exc:
            print(
                f"error: cluster report generation failed: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            rc = 1

    return rc


def _build_taxonomy_parser(subs) -> None:
    """Wire ``constellation taxonomy ...`` — name lookup + tree queries.

    Verbs:
        resolve <query>       exact lookup; prints taxid + scientific name + rank
        search <substring>    case-insensitive substring search across names
        lineage <query>       root → taxon lineage
        descendants <query>   all descendants (optionally filter by rank)
        update                fetch NCBI taxdump.tar.gz → refold to parquet
        where                 print active taxonomy source + counts
    """
    p_tax = subs.add_parser(
        "taxonomy",
        help=(
            "Name / taxid lookup over NCBI taxonomy; manage the lazy-fetched "
            "full taxonomy cache (bundled starter ships with the package)"
        ),
    )
    tax_subs = p_tax.add_subparsers(dest="tax_subcommand", required=True)

    p_resolve = tax_subs.add_parser(
        "resolve",
        help="Exact lookup of a species name or taxid",
    )
    p_resolve.add_argument(
        "query", help="scientific / common name, or integer taxid"
    )
    p_resolve.add_argument("--json", action="store_true")
    p_resolve.set_defaults(func=_cmd_taxonomy_resolve)

    p_search = tax_subs.add_parser(
        "search",
        help="Substring search across scientific + common + synonym names",
    )
    p_search.add_argument("query", help="substring to match (case-insensitive)")
    p_search.add_argument("--limit", type=int, default=25)
    p_search.add_argument(
        "--rank",
        default=None,
        help="restrict to taxa at a given rank (species / genus / family / ...)",
    )
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_taxonomy_search)

    p_lineage = tax_subs.add_parser(
        "lineage",
        help="Print the root → taxon lineage (one rank per line)",
    )
    p_lineage.add_argument("query", help="scientific / common name, or integer taxid")
    p_lineage.add_argument(
        "--ranks-only",
        action="store_true",
        help="emit only rank + name (drop taxid + division)",
    )
    p_lineage.add_argument("--json", action="store_true")
    p_lineage.set_defaults(func=_cmd_taxonomy_lineage)

    p_desc = tax_subs.add_parser(
        "descendants",
        help="Print every descendant taxon below a node",
    )
    p_desc.add_argument("query", help="scientific / common name, or integer taxid")
    p_desc.add_argument(
        "--rank",
        default=None,
        help="restrict to descendants at a given rank",
    )
    p_desc.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="cap depth below the queried node (1 → direct children only)",
    )
    p_desc.add_argument("--json", action="store_true")
    p_desc.set_defaults(func=_cmd_taxonomy_descendants)

    p_update = tax_subs.add_parser(
        "update",
        help="Fetch the latest NCBI taxdump.tar.gz and refold to local parquet",
    )
    p_update.add_argument(
        "--force", action="store_true", help="re-fetch even if already installed today"
    )
    p_update.add_argument(
        "--timeout", type=int, default=900, help="HTTP timeout in seconds"
    )
    p_update.set_defaults(func=_cmd_taxonomy_update)

    p_where = tax_subs.add_parser(
        "where",
        help="Print active taxonomy source + taxon counts",
    )
    p_where.set_defaults(func=_cmd_taxonomy_where)


def _build_catalog_parser(subs) -> None:
    """Wire ``constellation catalog ...`` — assembly / proteome catalog management.

    Verbs:
        update <source>   fetch the source's species/assembly index
        list              one line per installed (source, release)
        show <source> <query>  print every catalog row matching <query>
    """
    p_cat = subs.add_parser(
        "catalog",
        help=(
            "Fetch + browse genome / proteome catalogs from Ensembl / Ensembl "
            "Genomes / RefSeq / UniProt"
        ),
    )
    cat_subs = p_cat.add_subparsers(dest="cat_subcommand", required=True)

    p_update = cat_subs.add_parser(
        "update",
        help="Fetch the source's species/assembly index into the local catalog cache",
    )
    p_update.add_argument(
        "source",
        choices=["ensembl", "ensembl_genomes", "refseq", "uniprot", "all"],
    )
    p_update.add_argument(
        "--release",
        default=None,
        help=(
            "Ensembl / Ensembl Genomes release number, or a UniProt release "
            "tag (e.g. '2024_02'). Defaults to the latest published release "
            "for Ensembl / Ensembl Genomes (probed from the source's FTP "
            "directory listing); defaults to today's date for RefSeq / "
            "UniProt. Pass an older release to download a historical build."
        ),
    )
    p_update.add_argument(
        "--force",
        action="store_true",
        help="re-fetch even if the requested release is already installed",
    )
    p_update.add_argument(
        "--timeout", type=int, default=900, help="HTTP timeout in seconds"
    )
    p_update.set_defaults(func=_cmd_catalog_update)

    p_list = cat_subs.add_parser(
        "list",
        help="List every installed catalog (one line per source/release)",
    )
    p_list.set_defaults(func=_cmd_catalog_list)

    p_show = cat_subs.add_parser(
        "show",
        help="Print every catalog row matching a species name or taxid",
    )
    p_show.add_argument("source", help="source to search (or 'all')")
    p_show.add_argument("query", help="species name, taxid, or substring")
    p_show.add_argument("--limit", type=int, default=25)
    p_show.add_argument("--json", action="store_true")
    p_show.set_defaults(func=_cmd_catalog_show)


def _build_reference_parser(subs) -> None:
    """Wire the ``constellation reference ...`` sub-tree.

    Verbs:
        import        local-files in (FASTA + optional GFF3) →
                      ParquetDir bundles
        fetch         <source>:<id> → download via stdlib HTTP →
                      cache (default) and/or --output-dir
        list          print every (organism, release) installed in the cache
        where         print absolute cache path for a handle
        link          symlink a cached reference into an analysis directory
        default       inspect or pin per-organism default handles
        summary       print contig/feature counts on a saved bundle
        validate      load + run ``.validate()`` + cross-check
    """
    p_ref = subs.add_parser(
        "reference",
        help=(
            "Import / fetch / summarise / validate genome+annotation references; "
            "manage the per-user reference cache"
        ),
    )
    ref_subs = p_ref.add_subparsers(dest="ref_subcommand", required=True)

    p_imp = ref_subs.add_parser(
        "import",
        help=(
            "Import local files into ParquetDir bundles or the reference cache: "
            "a genome FASTA (+ optional GFF3), a protein FASTA and/or a cDNA FASTA"
        ),
    )
    p_imp.add_argument(
        "--fasta",
        default=None,
        help=(
            "genome FASTA path (gzip-aware via .gz suffix); optional when "
            "--protein or --cdna is given (a proteome- or transcriptome-only "
            "reference, e.g. a de novo one)"
        ),
    )
    p_imp.add_argument(
        "--protein",
        default=None,
        help="protein FASTA, stored as protein.faa (with --to-cache)",
    )
    p_imp.add_argument(
        "--cdna",
        default=None,
        help="cDNA / transcript FASTA, stored as cdna.fna (with --to-cache)",
    )
    p_imp.add_argument(
        "--gff3",
        default=None,
        help="optional GFF3 path; when omitted, only the GenomeReference is written",
    )
    p_imp.add_argument(
        "--output-dir",
        default=None,
        help=(
            "output directory; receives ``genome/`` and (when --gff3 is given) "
            "``annotation/`` ParquetDir subdirectories. Required unless --to-cache."
        ),
    )
    p_imp.add_argument(
        "--to-cache",
        action="store_true",
        help=(
            "write into the per-user reference cache; requires --handle "
            "<organism_slug>@local_import-<YYYYMMDD>"
        ),
    )
    p_imp.add_argument(
        "--handle",
        default=None,
        help=(
            "handle for cache writes; required when --to-cache. Example: "
            "'pichia_pastoris@local_import-20260516'"
        ),
    )
    p_imp.add_argument(
        "--install",
        default=None,
        metavar="DIR",
        help=(
            "copy an existing install (a release directory with its meta.toml, "
            "e.g. one under another reference root) into the cache under its own "
            "handle: every file is checked against its source, the genome's "
            "content digest is recorded, derived/ is not copied, and the source "
            "is only read. Refused when that release is already installed. Not "
            "combined with the file options."
        ),
    )
    p_imp.set_defaults(func=_cmd_reference_import)

    p_fetch = ref_subs.add_parser(
        "fetch",
        help=(
            "Fetch a genome+GFF3 from Ensembl / Ensembl Genomes / RefSeq via "
            "stdlib HTTP; writes to the reference cache by default"
        ),
    )
    p_fetch.add_argument(
        "spec",
        help=(
            "<source>:<id> — e.g. 'ensembl_genomes:saccharomyces_cerevisiae', "
            "'refseq:GCF_001708105.1', 'ensembl:human', 'uniprot:swissprot'. "
            "Also accepts a bare species name (e.g. 'Haliotis rufescens', "
            "'red abalone') or an integer taxid (e.g. '9606'), routed through "
            "the taxonomy + catalog layer."
        ),
    )
    p_fetch.add_argument(
        "--source",
        choices=["refseq", "ensembl", "ensembl_genomes", "genbank", "uniprot"],
        default=None,
        help=(
            "pin the catalog source when resolving a bare species name / "
            "taxid (default: RefSeq-first precedence)"
        ),
    )
    p_fetch.add_argument(
        "--output-dir",
        default=None,
        help=(
            "optional additional destination; when set alongside the cache, "
            "a second copy is written here. Combine with --no-cache to "
            "preserve the legacy scratch-fetch behaviour."
        ),
    )
    p_fetch.add_argument(
        "--release",
        default=None,
        help=(
            "pin a release identifier: an Ensembl / Ensembl Genomes release "
            "number (e.g. '111') or a UniProt release tag (e.g. '2026_02'). "
            "RefSeq/GenBank accessions already pin their assembly version. "
            "UniProt accepts a release tag for ``uniprot:swissprot``; omit "
            "to auto-detect the current release."
        ),
    )
    p_fetch.add_argument(
        "--no-cache",
        action="store_true",
        help="skip the reference cache write; --output-dir then becomes mandatory",
    )
    p_fetch.add_argument(
        "--no-verify-checksums",
        action="store_true",
        help=(
            "skip source-published checksum verification (sha256 of the "
            "downloaded bytes is still computed and recorded locally)"
        ),
    )
    p_fetch.add_argument(
        "--force",
        action="store_true",
        help="re-download even if the cache already has a complete copy",
    )
    p_fetch.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="HTTP timeout in seconds (default 600)",
    )
    p_fetch.set_defaults(func=_cmd_reference_fetch)

    p_search = ref_subs.add_parser(
        "search",
        help=(
            "Search installed catalogs (Ensembl / RefSeq / UniProt / ...) "
            "for assemblies matching a species name or taxid"
        ),
    )
    p_search.add_argument(
        "query",
        help=(
            "species name (scientific / common / vernacular) or substring; "
            "or an integer taxid"
        ),
    )
    p_search.add_argument(
        "--source",
        choices=["refseq", "ensembl", "ensembl_genomes", "genbank", "uniprot"],
        default=None,
        help="restrict to a single catalog source",
    )
    p_search.add_argument(
        "--limit",
        type=int,
        default=25,
        help="maximum rows to print (default 25)",
    )
    p_search.add_argument(
        "--json",
        action="store_true",
        help="emit JSON lines instead of the human-readable table",
    )
    p_search.set_defaults(func=_cmd_reference_search)

    p_list = ref_subs.add_parser(
        "list",
        help="List every (organism, release) installed in the reference cache",
    )
    p_list.set_defaults(func=_cmd_reference_list)

    p_where = ref_subs.add_parser(
        "where",
        help="Print absolute cache path for a handle (exit 1 if not installed)",
    )
    p_where.add_argument(
        "handle",
        help="handle to resolve, e.g. 'homo_sapiens@ensembl-111' or 'homo_sapiens'",
    )
    p_where.set_defaults(func=_cmd_reference_where)

    p_link = ref_subs.add_parser(
        "link",
        help=(
            "Create <analysis>/{genome,annotation,protein.faa,cdna.fna} symlinks "
            "pointing into the reference cache, for whichever the install holds"
        ),
    )
    p_link.add_argument("handle", help="handle to link (e.g. 'homo_sapiens')")
    p_link.add_argument(
        "--into",
        required=True,
        help="analysis directory to receive the symlinks",
    )
    p_link.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing genome/annotation entries in --into",
    )
    p_link.set_defaults(func=_cmd_reference_link)

    p_def = ref_subs.add_parser(
        "default",
        help="Inspect or pin the per-organism default release used for shorthand handles",
    )
    p_def.add_argument(
        "organism",
        nargs="?",
        default=None,
        help=(
            "organism slug; omit to print all pinned defaults. With an "
            "argument: print the resolution for that organism."
        ),
    )
    p_def.add_argument(
        "release",
        nargs="?",
        default=None,
        help=(
            "release portion (e.g. 'ensembl-111') or full handle "
            "(e.g. 'homo_sapiens@ensembl-111') to pin"
        ),
    )
    p_def.add_argument(
        "--unset",
        action="store_true",
        help="remove the pinned default for <organism>",
    )
    p_def.add_argument(
        "--use-current",
        action="store_true",
        help="snapshot the current-symlink target as the new default",
    )
    p_def.set_defaults(func=_cmd_reference_default)

    p_rm = ref_subs.add_parser(
        "remove",
        help="Delete a cached reference; cleans up defaults + current pointers",
    )
    p_rm.add_argument(
        "handle",
        help=(
            "fully-qualified handle ('homo_sapiens@ensembl-111') or bare "
            "organism slug ('homo_sapiens'). Bare slug removes the single "
            "installed release when unambiguous; with 2+ releases use a "
            "qualified handle or --all-releases."
        ),
    )
    p_rm.add_argument(
        "--all-releases",
        action="store_true",
        help=(
            "remove every installed release for the given organism (handle "
            "must be a bare organism slug, not <organism>@<release>)"
        ),
    )
    p_rm.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="skip the confirmation prompt (only consulted for --all-releases)",
    )
    p_rm.add_argument(
        "--dry-run",
        action="store_true",
        help="print the cleanup plan without deleting anything",
    )
    p_rm.set_defaults(func=_cmd_reference_remove)

    p_sum = ref_subs.add_parser(
        "summary",
        help="Print contig + feature stats for a saved reference bundle",
    )
    p_sum.add_argument(
        "ref_dir",
        help=(
            "directory containing ``genome/`` (and optionally ``annotation/``) "
            "ParquetDir bundles, as written by ``import`` or ``fetch``. "
            "Accepts a cache handle too (e.g. 'homo_sapiens@ensembl-111')."
        ),
    )
    p_sum.set_defaults(func=_cmd_reference_summary)

    p_val = ref_subs.add_parser(
        "validate",
        help="Load + validate (PK/FK closure + cross-check) a reference bundle",
    )
    p_val.add_argument(
        "ref_dir",
        help=(
            "directory containing ``genome/`` + ``annotation/`` ParquetDir "
            "bundles. Accepts a cache handle too."
        ),
    )
    p_val.set_defaults(func=_cmd_reference_validate)


def _resolve_reference_argument(arg: str) -> "tuple[object, str]":
    """Resolve a CLI ``ref_dir`` / ``--reference`` argument to a Path.

    Accepts either an on-disk path (current behaviour) or a reference-cache
    handle (e.g. ``'homo_sapiens@ensembl-111'`` or ``'homo_sapiens'``).
    Returns ``(path, source)`` where ``source`` is ``"path"`` or
    ``"handle"`` for error-message attribution.
    """
    from pathlib import Path

    candidate = Path(arg).expanduser()
    if candidate.exists() and candidate.is_dir():
        return candidate, "path"
    # Treat as handle. Lazy-import to keep base CLI startup cheap.
    from constellation.sequencing.reference.handle import resolve as resolve_handle

    return resolve_handle(arg), "handle"


def _build_basecall_parser(subs) -> None:
    """Wire top-level ``constellation basecall`` (cross-modal Dorado)."""
    p = subs.add_parser(
        "basecall",
        help="Dorado simplex/duplex basecalling of POD5 → BAM",
    )
    p.add_argument("--pod5", nargs="+", help="POD5 file(s) or directory")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--output", default=None, help="Output BAM (default <output-dir>/calls.bam)")
    p.add_argument("--model", default=None,
                   help="Dorado model, passed as written: a variant such as sup, hac@v5.0.0 or "
                        "sup@latest,5mCG_5hmCG (Dorado picks the chemistry from the "
                        "POD5), a full model name such as "
                        "dna_r10.4.1_e8.2_400bps_sup@v5.2.0, or a model directory. "
                        "Dorado downloads models at run time; on an offline node keep "
                        "them with --dorado-extra '--models-directory DIR'")
    p.add_argument("--modified-bases", default=None,
                   help="Comma list of Dorado modification codes, e.g. 5mCG_5hmCG or "
                        "6mA,5mC_5hmC (Dorado checks them against the model); or name "
                        "them in a --model variant, not both")
    p.add_argument("--device", default=None,
                   help="Dorado device, e.g. cuda:0, cuda:all, cpu or metal "
                        "(default: Dorado's own auto, its GPUs, else the CPU)")
    p.add_argument("--duplex", action="store_true")
    p.add_argument("--emit-moves", action=argparse.BooleanOptionalAction, default=True,
                   help="Emit the `mv` move-table tag (required for move-aware `dorado polish`; on by default)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--detach", action="store_true", help="Fork dorado + write a PID file, return immediately")
    p.add_argument("--follow", action="store_true", help="Attach to a detached run in --output-dir and stream progress")
    p.add_argument("--resume", action="store_true",
                   help="Continue an interrupted run: Dorado's --resume-from on the "
                        "output's reads, kept as <output>.partial until the run succeeds")
    p.add_argument("--progress", action="store_true")
    p.add_argument("--dorado-extra", default=None, help="shlex-split extra args appended to dorado")
    p.set_defaults(func=_cmd_basecall)


def _build_genome_parser(subs) -> None:
    """Wire the ``constellation genome ...`` sub-tree."""
    p_genome = subs.add_parser(
        "genome",
        help="Long-read genome assembly pipeline (HiFiASM + Dorado + RagTag)",
    )
    gsubs = p_genome.add_subparsers(dest="genome_subcommand", required=True)

    # ── assemble (umbrella) ─────────────────────────────────────────
    pa_ = gsubs.add_parser(
        "assemble",
        help="POD5/BAM → harmonize @RG → HiFiASM → (scaffold) → (polish) → analysis",
    )
    src = pa_.add_mutually_exclusive_group(required=True)
    src.add_argument("--reads", nargs="+", help="Dorado BAM/SAM file(s) or dir (multi-flow-cell)")
    src.add_argument("--pod5", nargs="+", help="POD5 file(s)/dir → basecalled inline (requires --model)")
    pa_.add_argument("--output-dir", required=True)
    pa_.add_argument("--model", default=None,
                     help="Required with --pod5. " + "Dorado model, passed as written: a variant such as sup, hac@v5.0.0 or "
                        "sup@latest,5mCG_5hmCG (Dorado picks the chemistry from the "
                        "POD5), a full model name such as "
                        "dna_r10.4.1_e8.2_400bps_sup@v5.2.0, or a model directory. "
                        "Dorado downloads models at run time; on an offline node keep "
                        "them with --dorado-extra '--models-directory DIR'")
    pa_.add_argument("--modified-bases", default=None,
                     help="Comma list of Dorado modification codes, e.g. 5mCG_5hmCG or "
                        "6mA,5mC_5hmC (Dorado checks them against the model); or name "
                        "them in a --model variant, not both")
    pa_.add_argument("--device", default=None,
                     help="Dorado device, e.g. cuda:0, cuda:all, cpu or metal "
                          "(default: Dorado's own auto, its GPUs, else the CPU)")
    pa_.add_argument("--duplex", action="store_true")
    pa_.add_argument("--emit-moves", action=argparse.BooleanOptionalAction, default=True,
                     help="Emit the `mv` move-table tag during inline basecalling "
                          "(required for move-aware `dorado polish`; on by default)")
    pa_.add_argument("--dorado-extra", default=None)
    pa_.add_argument("--threads", type=int, default=None,
                     help="Worker threads per stage (default: $SLURM_CPUS_PER_TASK "
                          "or all detected cores)")
    pa_.add_argument("--reads-compression", choices=("auto", "bgzf", "gzip", "none"),
                     default="auto",
                     help="Compression of the intermediate reads FASTQ: auto/bgzf "
                          "(multithreaded bgzip pipe), gzip (single-threaded), or none "
                          "(plain FASTQ — fastest, ~3x disk; pair with --scratch-dir)")
    pa_.add_argument("--scratch-dir", default=None,
                     help="Route the throwaway reads FASTQ to node-local storage: a "
                          "path, or 'auto' for $SLURM_TMPDIR/$TMPDIR (default: in the "
                          "output dir)")
    pa_.add_argument("--keep-intermediates", action=argparse.BooleanOptionalAction,
                     default=True,
                     help="Keep the reads FASTQ after assembly (on by default; "
                          "--no-keep-intermediates deletes it once hifiasm succeeds)")
    pa_.add_argument("--resume", action="store_true")
    pa_.add_argument("--progress", action="store_true")
    pa_.add_argument("--no-report", action="store_true")
    pa_.add_argument("--read-group", default="constellation_unified")
    pa_.add_argument("--allow-multi-model", action="store_true",
                     help="Skip the single-basecaller-model guard (dorado polish may fail)")
    pa_.add_argument("--hifiasm-mode", choices=("ont", "hifi"), default="ont")
    pa_.add_argument("--hifiasm-extra", default=None)
    sref = pa_.add_mutually_exclusive_group()
    sref.add_argument("--scaffold-reference", default=None, help="Reference cache handle for RagTag scaffolding")
    sref.add_argument("--scaffold-reference-dir", default=None, help="Escape hatch: a release dir with a genome/ subdir")
    pa_.add_argument("--ragtag-extra", default=None)
    pa_.add_argument("--polish-rounds", type=int, default=0)
    pa_.add_argument("--dorado-polish-extra", default=None)
    pa_.add_argument("--busco-lineage", default=None)
    pa_.set_defaults(func=_cmd_genome_assemble)

    # ── scaffold (re-entry) ─────────────────────────────────────────
    ps = gsubs.add_parser("scaffold", help="RagTag-scaffold an existing assemble output dir")
    ps.add_argument("--assembly-dir", required=True, help="A `genome assemble` output dir")
    sref2 = ps.add_mutually_exclusive_group(required=True)
    sref2.add_argument("--scaffold-reference", default=None)
    sref2.add_argument("--scaffold-reference-dir", default=None)
    ps.add_argument("--output-dir", required=True)
    ps.add_argument("--threads", type=int, default=8)
    ps.add_argument("--ragtag-extra", default=None)
    ps.add_argument("--busco-lineage", default=None)
    ps.add_argument("--no-report", action="store_true")
    ps.add_argument("--progress", action="store_true")
    ps.set_defaults(func=_cmd_genome_scaffold)

    # ── polish (re-entry) ───────────────────────────────────────────
    pp = gsubs.add_parser("polish", help="Dorado-polish an existing assemble output dir")
    pp.add_argument("--assembly-dir", required=True)
    pp.add_argument("--reads", nargs="+", default=None,
                    help="Harmonized reads BAM, or several Dorado BAMs to harmonize "
                         "here (default: harmonized_bam from the manifest)")
    pp.add_argument("--polish-rounds", type=int, default=1)
    pp.add_argument("--output-dir", required=True)
    pp.add_argument("--threads", type=int, default=8)
    pp.add_argument("--device", default=None,
                    help="Dorado device, e.g. cuda:0, cuda:all, cpu or metal "
                         "(default: Dorado's own auto, its GPUs, else the CPU)")
    pp.add_argument("--dorado-polish-extra", default=None)
    pp.add_argument("--allow-multi-model", action="store_true",
                    help="With several --reads, skip the single-basecaller-model "
                         "guard; the merged reads then name no model, so pass one "
                         "to dorado polish (--dorado-polish-extra '--model-override M')")
    pp.add_argument("--busco-lineage", default=None)
    pp.add_argument("--no-report", action="store_true")
    pp.add_argument("--progress", action="store_true")
    pp.set_defaults(func=_cmd_genome_polish)

    # ── diagnose (read-only) ────────────────────────────────────────
    pd = gsubs.add_parser("diagnose", help="Regenerate assembly diagnostic reports (read-only)")
    pd.add_argument("--assembly-dir", required=True)
    pd.add_argument("--scaffold-dir", default=None)
    pd.add_argument("--polish-dir", default=None)
    pd.add_argument("--output-dir", default=None, help="Default <assembly-dir>/diagnostics")
    pd.set_defaults(func=_cmd_genome_diagnose)


def _shlex_tuple(value: str | None) -> tuple[str, ...]:
    import shlex

    return tuple(shlex.split(value)) if value else ()


def _resolve_threads(requested: int | None) -> int:
    """Resolve the per-stage thread budget.

    Explicit ``--threads`` wins; otherwise auto-detect from the SLURM
    allocation (``$SLURM_CPUS_PER_TASK`` / ``$SLURM_CPUS_ON_NODE``) and fall
    back to all detected cores. The previous default of ``1`` silently left
    every stage single-threaded on multi-core nodes — a real footgun for the
    bgzip / hifiasm stages.
    """
    import os

    if requested is not None:
        return max(1, int(requested))
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        val = os.environ.get(var)
        if val and val.isdigit():
            return max(1, int(val))
    return os.cpu_count() or 1


def _cmd_basecall(args: argparse.Namespace) -> int:
    import sys
    from pathlib import Path

    from constellation.sequencing.basecall.dorado import DoradoRunner, RunHandle
    from constellation.sequencing.basecall.dorado_run import DoradoVersionError
    from constellation.sequencing.basecall.models import DoradoModel

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.follow:
        # --detach writes the PID file beside the OUTPUT, which may live
        # outside --output-dir; searching only output_dir meant the
        # command printed after detaching could never reattach.
        search_dirs = [output_dir]
        if getattr(args, "output", None):
            search_dirs.append(Path(args.output).expanduser().resolve().parent)
        pids = sorted(
            {q for d in search_dirs for q in d.glob("*.pid")}
        )
        if not pids:
            where = ", ".join(str(d) for d in search_dirs)
            print(f"--follow: no .pid file under {where}", file=sys.stderr)
            return 1
        handle = RunHandle.attach(pids[0])
        for event in handle.tail_progress():
            print(event.raw, file=sys.stderr)
        rc = handle.wait()
        print(f"basecall {'completed' if rc == 0 else 'failed'} (rc={rc})", file=sys.stderr)
        # Nothing is removed here: a detached run that resumed from a
        # partial removes it itself. An exit code left behind can be an
        # earlier run's, and clearing the partial on it deleted the reads
        # a later, failed run had kept there.
        return 0 if rc == 0 else 1

    if not args.pod5 or not args.model:
        print("error: --pod5 and --model are required (except with --follow)", file=sys.stderr)
        return 2
    try:
        model = DoradoModel.parse(args.model)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output = Path(args.output).expanduser().resolve() if args.output else output_dir / "calls.bam"
    pod5 = [Path(p) for p in args.pod5]
    mods = tuple(m for m in args.modified_bases.split(",") if m) if args.modified_bases else ()
    runner = DoradoRunner(device=args.device, threads=args.threads, extra_args=_shlex_tuple(args.dorado_extra))
    try:
        if args.duplex:
            if args.resume:
                # DoradoRunner.duplex has no resume path and _launch opens
                # the output "wb", so this would truncate a partial
                # multi-day result and silently restart from zero.
                print(
                    "error: --resume is not supported with --duplex "
                    "(duplex basecalling has no resume path; re-running "
                    "would truncate the existing output). Drop --resume "
                    "to restart deliberately, or basecall simplex.",
                    file=sys.stderr,
                )
                return 2
            handle = runner.duplex(
                model, pod5, output,
                modified_bases=mods, device=args.device, detach=args.detach,
            )
        else:
            handle = runner.basecaller(
                model, pod5, output,
                modified_bases=mods, device=args.device,
                emit_moves=args.emit_moves,
                resume=args.resume, detach=args.detach,
            )
    except ValueError as exc:  # modifications given in two places
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, FileExistsError, DoradoVersionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.detach:
        print(f"detached: pid={handle.pid}  pid_file={handle.pid_file}", file=sys.stderr)
        # --follow looks for the PID file beside the output, so name the
        # output when it is not the default one under --output-dir.
        follow = f"constellation basecall --follow --output-dir {output_dir}"
        if args.output:
            follow += f" --output {output}"
        print(f"follow with: {follow}", file=sys.stderr)
        return 0
    if args.progress:
        for event in handle.tail_progress():
            print(event.raw, file=sys.stderr)
    rc = handle.wait()  # a run that resumed from the partial removes it on exit 0
    if rc == 0:
        print(f"basecalled → {output}", file=sys.stderr)
        return 0
    print(f"dorado basecaller failed (rc={rc}); see {handle.stderr_log}", file=sys.stderr)
    return 1


def _resolve_scaffold_reference(handle_arg, dir_arg):
    """Resolve a scaffold reference → (GenomeReference, handle, path, accession)
    or (None, ...) on error (message already printed)."""
    import sys
    from pathlib import Path

    from constellation.sequencing.reference.io import load_genome_reference

    release, handle, accession = _resolve_reference_args(handle_arg=handle_arg, dir_arg=dir_arg)
    if release is None:
        return None, None, None, None
    genome_dir = Path(release) / "genome"
    if not genome_dir.is_dir():
        print(f"error: scaffold reference missing genome/: {release}", file=sys.stderr)
        return None, None, None, None
    return load_genome_reference(genome_dir), handle, str(release), accession


def _cmd_genome_assemble(args: argparse.Namespace) -> int:
    import sys
    from pathlib import Path

    from constellation.core.progress import NullProgress, StreamProgress
    from constellation.sequencing.assembly.pipeline import run_assembly_pipeline

    output_dir = Path(args.output_dir).expanduser().resolve()
    if (output_dir / "_SUCCESS").exists() and not args.resume:
        print(f"output dir already complete: {output_dir} (pass --resume)", file=sys.stderr)
        return 1
    if args.pod5 and not args.model:
        print("error: --pod5 requires --model", file=sys.stderr)
        return 2

    scaffold_reference = sref_handle = sref_path = sref_acc = None
    if args.scaffold_reference or args.scaffold_reference_dir:
        scaffold_reference, sref_handle, sref_path, sref_acc = _resolve_scaffold_reference(
            args.scaffold_reference, args.scaffold_reference_dir
        )
        if scaffold_reference is None:
            return 1

    if not args.no_report:
        _preload_matplotlib_for_reports()
    cb = StreamProgress() if args.progress else NullProgress()

    threads = _resolve_threads(args.threads)
    if args.reads_compression == "none" and args.scratch_dir is None:
        print(
            "warning: --reads-compression none writes a plain (uncompressed) FASTQ "
            "into the output dir; pass --scratch-dir to keep ~100 GB off shared storage",
            file=sys.stderr,
        )

    mods = tuple(m for m in args.modified_bases.split(",") if m) if args.modified_bases else ()
    try:
        run_assembly_pipeline(
            output_dir=output_dir,
            reads=[Path(p) for p in args.reads] if args.reads else None,
            pod5=[Path(p) for p in args.pod5] if args.pod5 else None,
            basecall_model=args.model,
            modified_bases=mods,
            dorado_extra=_shlex_tuple(getattr(args, "dorado_extra", None)),
            device=args.device,
            duplex=args.duplex,
            emit_moves=args.emit_moves,
            read_group=args.read_group,
            allow_multi_model=args.allow_multi_model,
            hifiasm_mode=args.hifiasm_mode,
            hifiasm_extra=_shlex_tuple(args.hifiasm_extra),
            scaffold_reference=scaffold_reference,
            scaffold_reference_handle=sref_handle,
            scaffold_reference_path=sref_path,
            assembly_accession=sref_acc,
            ragtag_extra=_shlex_tuple(args.ragtag_extra),
            polish_rounds=args.polish_rounds,
            dorado_polish_extra=_shlex_tuple(args.dorado_polish_extra),
            busco_lineage=args.busco_lineage,
            threads=threads,
            reads_compression=args.reads_compression,
            scratch_dir=args.scratch_dir,
            keep_intermediates=args.keep_intermediates,
            resume=args.resume,
            emit_report=not args.no_report,
            progress_cb=cb,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"assembly complete → {output_dir}", file=sys.stderr)
    return 0


def _stage_progress_cb(args):
    """StreamProgress when --progress was asked for, else NullProgress.

    The standalone scaffold / polish parsers advertise --progress but
    neither handler read it, so these multi-hour re-entry commands ran
    silent even when progress was explicitly requested.
    """
    from constellation.core.progress import NullProgress, StreamProgress

    return StreamProgress() if getattr(args, "progress", False) else NullProgress()


def _latest_assembly_bundle(
    assembly_dir: Path,
    *,
    prefer: tuple[str, ...] = ("polish", "scaffold", "assembly"),
) -> Path | None:
    """The most advanced completed bundle under a pipeline root.

    Always taking ``assembly/assembly`` restarted standalone POLISHING
    from the original unscaffolded, unpolished draft even when the
    directory already held later stages, silently discarding the lineage
    the user expected to build on.

    ``prefer`` orders the search because the right answer differs per
    verb. Polishing continues from whatever is furthest along. Scaffolding
    does NOT: the canonical order is assemble → scaffold → polish, so
    reaching into a polish bundle would scaffold already-polished
    contigs, and reaching into a scaffold bundle would scaffold twice —
    both re-orderings a user should have to ask for explicitly rather
    than inherit from directory contents.
    """
    import json as _json

    manifest = assembly_dir / "manifest.json"
    if manifest.is_file():
        try:
            outputs = _json.loads(manifest.read_text()).get("outputs", {})
        except (OSError, _json.JSONDecodeError):
            outputs = {}
        for stage in prefer:
            rel = outputs.get(f"{stage}_bundle")
            if not rel:
                continue
            cand = Path(rel)
            if not cand.is_absolute():
                cand = assembly_dir / rel
            if cand.is_dir():
                return cand
    for stage in prefer:
        cand = assembly_dir / stage / "assembly"
        if cand.is_dir():
            return cand
    if "assembly" in prefer and (assembly_dir / "assembly").is_dir():
        return assembly_dir / "assembly"
    return None


def _cmd_genome_scaffold(args: argparse.Namespace) -> int:
    import dataclasses
    import sys
    from pathlib import Path

    from constellation.sequencing.assembly.busco import BuscoRunner
    from constellation.sequencing.assembly.diagnostics import generate_assembly_report
    from constellation.sequencing.assembly.io import load_assembly, save_assembly
    from constellation.sequencing.assembly.ragtag import RagTagRunner
    from constellation.sequencing.assembly.stats import apply_busco

    assembly_dir = Path(args.assembly_dir).expanduser().resolve()
    bundle = _latest_assembly_bundle(assembly_dir, prefer=("assembly",))
    if bundle is None:
        print(f"error: no assembly bundle under {assembly_dir}", file=sys.stderr)
        return 1
    draft = load_assembly(bundle)

    scaffold_reference, _h, _p, _a = _resolve_scaffold_reference(
        args.scaffold_reference, args.scaffold_reference_dir
    )
    if scaffold_reference is None:
        return 1

    output_dir = Path(args.output_dir).expanduser().resolve()
    if not args.no_report:
        _preload_matplotlib_for_reports()
    try:
        scaffolded = RagTagRunner(
            threads=args.threads, extra_args=_shlex_tuple(args.ragtag_extra)
        ).run(
            draft,
            scaffold_reference,
            output_dir / "scaffold",
            progress_cb=_stage_progress_cb(args),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.busco_lineage:
        busco_row, _f = BuscoRunner(lineage=args.busco_lineage, threads=args.threads).run(
            scaffolded, output_dir / "scaffold" / "busco"
        )
        scaffolded = dataclasses.replace(
            scaffolded, stats=apply_busco(scaffolded.stats, busco_row)
        )
    save_assembly(scaffolded, output_dir / "assembly")
    if not args.no_report:
        generate_assembly_report(
            scaffolded, output_dir=output_dir / "diagnostics", stage_label="scaffold"
        )
    print(f"scaffolded → {output_dir}", file=sys.stderr)
    return 0


def _cmd_genome_polish(args: argparse.Namespace) -> int:
    import dataclasses
    import sys
    from pathlib import Path

    from constellation.sequencing.assembly.busco import BuscoRunner
    from constellation.sequencing.assembly.diagnostics import generate_assembly_report
    from constellation.sequencing.assembly.io import load_assembly, save_assembly
    from constellation.sequencing.assembly.manifest import read_manifest_dir
    from constellation.sequencing.assembly.polish import PolishRunner
    from constellation.sequencing.assembly.stats import apply_busco

    assembly_dir = Path(args.assembly_dir).expanduser().resolve()
    bundle = _latest_assembly_bundle(assembly_dir)
    if bundle is None:
        print(f"error: no assembly bundle under {assembly_dir}", file=sys.stderr)
        return 1
    working = load_assembly(bundle)

    if args.reads:
        reads = [Path(p) for p in args.reads]
    else:
        try:
            manifest = read_manifest_dir(assembly_dir)
            harmonized = manifest.outputs.get("harmonized_bam")
            if not harmonized:
                raise ValueError("manifest has no harmonized_bam")
            reads = [assembly_dir / harmonized]
        except ValueError as exc:
            print(f"error: --reads omitted and {exc}", file=sys.stderr)
            return 1

    output_dir = Path(args.output_dir).expanduser().resolve()
    if not args.no_report:
        _preload_matplotlib_for_reports()
    try:
        polished = PolishRunner(
            rounds=args.polish_rounds, threads=args.threads, device=args.device,
            dorado_polish_extra=_shlex_tuple(args.dorado_polish_extra),
            allow_multi_model=args.allow_multi_model,
        ).run(
            working,
            reads,
            output_dir / "polish",
            progress_cb=_stage_progress_cb(args),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.busco_lineage:
        busco_row, _f = BuscoRunner(lineage=args.busco_lineage, threads=args.threads).run(
            polished, output_dir / "polish" / "busco"
        )
        polished = dataclasses.replace(
            polished, stats=apply_busco(polished.stats, busco_row)
        )
    save_assembly(polished, output_dir / "assembly")
    if not args.no_report:
        generate_assembly_report(
            polished, output_dir=output_dir / "diagnostics", stage_label="polish"
        )
    print(f"polished → {output_dir}", file=sys.stderr)
    return 0


def _cmd_genome_diagnose(args: argparse.Namespace) -> int:
    import sys
    from pathlib import Path

    from constellation.sequencing.assembly.diagnostics import (
        generate_assembly_report,
        generate_comparative_report,
    )
    from constellation.sequencing.assembly.io import load_assembly

    _preload_matplotlib_for_reports()

    def _load(dir_arg: str) -> object:
        d = Path(dir_arg).expanduser().resolve()
        bundle = d / "assembly" / "assembly"
        if not bundle.is_dir():
            bundle = d / "assembly"
        return load_assembly(bundle)

    stage_stats = {}
    try:
        draft = _load(args.assembly_dir)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out_base = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path(args.assembly_dir).expanduser().resolve() / "diagnostics"
    )
    generate_assembly_report(draft, output_dir=out_base, stage_label="draft")
    stage_stats["draft"] = draft.stats
    if args.scaffold_dir:
        sc = _load(args.scaffold_dir)
        generate_assembly_report(sc, output_dir=out_base / "scaffold", stage_label="scaffold")
        stage_stats["scaffold"] = sc.stats
    if args.polish_dir:
        po = _load(args.polish_dir)
        generate_assembly_report(po, output_dir=out_base / "polish", stage_label="polish")
        stage_stats["polish"] = po.stats
    if len(stage_stats) >= 2:
        generate_comparative_report(stage_stats, output_dir=out_base)
    print(f"diagnostics → {out_base}", file=sys.stderr)
    return 0


def _resolve_reference_args(
    *,
    handle_arg: str | None,
    dir_arg: str | None,
) -> "tuple[object | None, str | None, str | None]":
    """Resolve the new dual --reference / --reference-dir CLI shape.

    Returns ``(release_path, reference_handle, assembly_accession)``. When
    the handle path is taken, the release dir is resolved via the
    reference cache and ``assembly_accession`` is read from
    ``meta.toml``. The escape-hatch path returns ``(path, None, None)`` —
    no handle, no assembly_accession, which downstream consumers (the
    dashboard) use to refuse opening the resulting outputs until the user
    runs ``constellation reference import``.

    On error, prints an actionable message to stderr and returns
    ``(None, None, None)``.
    """
    from pathlib import Path
    import sys

    if handle_arg is not None:
        from constellation.sequencing.reference.handle import (
            ReferenceNotInstalledError,
            read_meta_toml,
            resolve as resolve_handle,
        )

        try:
            release_path = resolve_handle(handle_arg)
        except (ValueError, ReferenceNotInstalledError) as exc:
            print(f"error: --reference {handle_arg!r}: {exc}", file=sys.stderr)
            return None, None, None
        meta = read_meta_toml(release_path) or {}
        assembly_accession = meta.get("assembly_accession")
        # Canonical handle string from meta.toml — preserves the qualified
        # form even when the user passed a bare organism slug that the
        # resolver expanded via defaults.toml / current.
        canonical_handle = str(meta.get("handle") or handle_arg)
        return (
            release_path,
            canonical_handle,
            (str(assembly_accession) if assembly_accession is not None else None),
        )

    if dir_arg is not None:
        path = Path(dir_arg).expanduser().resolve()
        if not path.is_dir():
            print(
                f"error: --reference-dir {dir_arg!r}: not a directory",
                file=sys.stderr,
            )
            return None, None, None
        return path, None, None

    return None, None, None


def _cmd_reference_import(args: argparse.Namespace) -> int:
    """Local files → ParquetDir bundles and/or a reference-cache install.

    A genome FASTA (+ optional GFF3), a protein FASTA and a cDNA FASTA, in
    any combination with at least one. ``--to-cache`` installs them the way
    ``reference fetch`` installs downloads (``install_local_release``):
    staged and renamed into place under the fetch lock, ``[contents]``
    saying what is there, and the organism's ``current`` / default moved
    by the same rule.
    """
    import sys
    from pathlib import Path

    from constellation.sequencing.readers.fastx import read_fasta_genome
    from constellation.sequencing.readers.gff import read_gff3
    from constellation.sequencing.reference.annotation_io import save_annotation
    from constellation.sequencing.reference.fetch import install_local_release
    from constellation.sequencing.reference.handle import parse_handle
    from constellation.sequencing.reference.io import save_genome_reference

    if getattr(args, "install", None):
        return _reference_import_install(args)
    if not args.to_cache and not args.output_dir:
        print(
            "error: reference import requires either --output-dir or --to-cache",
            file=sys.stderr,
        )
        return 2
    if not (args.fasta or args.protein or args.cdna):
        print(
            "error: give at least one of --fasta (a genome), --protein or --cdna",
            file=sys.stderr,
        )
        return 2
    if args.gff3 and not args.fasta:
        print("error: --gff3 annotates a genome; it needs --fasta", file=sys.stderr)
        return 2
    for flag, value in (("--fasta", args.fasta), ("--gff3", args.gff3),
                        ("--protein", args.protein), ("--cdna", args.cdna)):
        if value and not Path(value).is_file():
            print(f"error: {flag} {value}: no such file", file=sys.stderr)
            return 2
    if (args.protein or args.cdna) and not args.to_cache:
        print(
            "error: --protein / --cdna are stored only in the reference cache; "
            "add --to-cache",
            file=sys.stderr,
        )
        return 2
    handle = None
    if args.to_cache:
        if not args.handle:
            print(
                "error: --to-cache requires --handle "
                "<organism_slug>@local_import-<YYYYMMDD>",
                file=sys.stderr,
            )
            return 2
        try:
            handle = parse_handle(args.handle)
        except ValueError as exc:
            print(f"error: --handle {args.handle!r}: {exc}", file=sys.stderr)
            return 2
        if not handle.is_qualified():
            print(
                f"error: --handle must be fully qualified "
                f"(<organism>@local_import-<YYYYMMDD>); got {args.handle!r}",
                file=sys.stderr,
            )
            return 2

    genome = read_fasta_genome(args.fasta) if args.fasta else None
    annotation = None
    if args.gff3:
        contig_name_to_id = {
            row["name"]: row["contig_id"] for row in genome.contigs.to_pylist()
        }
        annotation = read_gff3(args.gff3, contig_name_to_id=contig_name_to_id)
        annotation.validate_against(genome)

    if args.output_dir and genome is not None:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_genome_reference(genome, out / "genome")
        if annotation is not None:
            save_annotation(annotation, out / "annotation")

    if handle is not None:
        urls = {
            kind: {"url": f"file://{Path(value).resolve()}"}
            for kind, value in (("fasta", args.fasta), ("gff3", args.gff3),
                                ("protein", args.protein), ("cdna", args.cdna))
            if value
        }
        try:
            install_local_release(
                handle,
                genome=genome,
                annotation=annotation,
                protein_fasta=Path(args.protein) if args.protein else None,
                cdna_fasta=Path(args.cdna) if args.cdna else None,
                urls=urls,
            )
        except FileExistsError as exc:
            print(
                f"error: {exc}. Pass a different --handle date or remove the "
                "existing entry (`constellation reference remove`).",
                file=sys.stderr,
            )
            return 1
        except ValueError as exc:
            # An empty or non-FASTA input: refused before anything is staged.
            print(f"error: {exc}; nothing was installed", file=sys.stderr)
            return 2

    parts: list[str] = []
    if genome is not None:
        n_features = annotation.n_features if annotation else 0
        parts.append(f"{genome.n_contigs} contigs ({genome.total_length} bp) + {n_features} features")
    if args.protein:
        parts.append(f"{_count_fasta_records(Path(args.protein)):,} proteins")
    if args.cdna:
        parts.append(f"{_count_fasta_records(Path(args.cdna)):,} cDNA sequences")
    destinations: list[str] = []
    if args.output_dir and genome is not None:
        destinations.append(str(Path(args.output_dir)))
    if handle is not None:
        destinations.append(f"cache:{handle}")
    print(f"imported {', '.join(parts)} → {', '.join(destinations)}", flush=True)
    return 0


def _reference_import_install(args: argparse.Namespace) -> int:
    """``reference import --install DIR``: copy an install into the cache."""
    import sys
    from pathlib import Path

    from constellation.sequencing.reference.fetch import install_release_copy
    from constellation.sequencing.reference.handle import format_size

    others = [flag for flag, value in (
        ("--fasta", args.fasta), ("--gff3", args.gff3), ("--protein", args.protein),
        ("--cdna", args.cdna), ("--output-dir", args.output_dir), ("--handle", args.handle),
    ) if value]
    if others:
        print(
            f"error: --install copies an install as it is; it takes none of {', '.join(others)}",
            file=sys.stderr,
        )
        return 2
    source = Path(args.install).expanduser()
    if not source.is_dir():
        print(f"error: --install {source}: no such directory", file=sys.stderr)
        return 2
    try:
        release_dir, report = install_release_copy(source)
    except FileExistsError as exc:
        print(f"error: {exc}; nothing was copied", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}; nothing was installed", file=sys.stderr)
        return 2
    print(
        f"installed {report['handle']} from {source.resolve()} → {release_dir}: "
        f"{report['n_files']} files, {format_size(report['n_bytes'])}, each checked against its source",
        flush=True,
    )
    if report.get("genome_content"):
        print(f"  genome content digest {report['genome_content']}")
    if report["skipped"]:
        print(f"  not copied: {', '.join(report['skipped'])} (rebuilt where it is used)")
    return 0


def _cmd_reference_fetch(args: argparse.Namespace) -> int:
    """``<source>:<id>`` → ParquetDir bundles via stdlib HTTP."""
    import sys

    from constellation.sequencing.reference.fetch import fetch_reference

    if args.no_cache and not args.output_dir:
        print(
            "error: --no-cache requires --output-dir (no destination otherwise)",
            file=sys.stderr,
        )
        return 2

    import urllib.error

    try:
        result = fetch_reference(
            args.spec,
            output_dir=args.output_dir,
            release=args.release,
            source=args.source,
            timeout=args.timeout,
            use_cache=not args.no_cache,
            verify_source_checksums=not args.no_verify_checksums,
            force=args.force,
        )
    except (ValueError, LookupError, FileNotFoundError, urllib.error.URLError, TimeoutError) as exc:
        # An unknown species, a catalog not yet downloaded, a spec no source
        # recognises, an unreachable server: a message, not a traceback.
        # (KeyError.__str__ is its argument's repr, hence args[0].)
        text = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: reference fetch {args.spec!r}: {text}", file=sys.stderr)
        return 1
    destinations: list[str] = []
    if result.cache_path is not None:
        prefix = "cache (cached)" if result.skipped_cache else "cache"
        destinations.append(f"{prefix}: {result.cache_path}")
    if result.output_path is not None:
        destinations.append(str(result.output_path))
    if result.genome is None:
        # Proteome-only install (UniProt source).
        n_proteins = _count_fasta_records(result.protein_fasta_path)
        suffix = f"{n_proteins:,} sequences" if n_proteins else "proteome FASTA"
        print(
            f"fetched proteome only: {suffix} → handle {result.handle} → "
            f"{'; '.join(destinations)}",
            flush=True,
        )
    else:
        n_features = result.annotation.n_features if result.annotation else 0
        print(
            f"fetched {result.genome.n_contigs} contigs "
            f"({result.genome.total_length} bp) + {n_features} features → "
            f"handle {result.handle} → {'; '.join(destinations)}",
            flush=True,
        )
    if not result.skipped_cache:
        for kind in ("genome", "annotation", "protein", "cdna"):
            if kind in result.sources:
                print(f"  {kind}: {result.sources[kind]}")
    return 0


def _count_fasta_records(path: Path | None) -> int:
    """Count FASTA records by ``>`` header lines; 0 if unreadable."""
    from constellation.core.io.fasta import count_fasta_records

    if path is None or not path.is_file():
        return 0
    try:
        return count_fasta_records(path)
    except OSError:
        return 0


# ──────────────────────────────────────────────────────────────────────
# Taxonomy command handlers
# ──────────────────────────────────────────────────────────────────────


def _cmd_taxonomy_resolve(args: argparse.Namespace) -> int:
    import json
    import sys

    from constellation.core.taxonomy import TaxonomyResolver

    node = TaxonomyResolver.auto().lookup(args.query)
    if node is None:
        print(f"no taxon matches {args.query!r}", file=sys.stderr)
        return 1
    if args.json:
        import dataclasses

        print(json.dumps(dataclasses.asdict(node)))
        return 0
    print(
        f"taxid={node.taxid}  rank={node.rank}  name={node.scientific_name}  "
        f"parent_taxid={node.parent_taxid}  division={node.division}"
    )
    return 0


def _cmd_taxonomy_search(args: argparse.Namespace) -> int:
    import json
    import sys

    from constellation.core.taxonomy import TaxonomyResolver

    hits = TaxonomyResolver.auto().search(
        args.query, limit=args.limit, rank=args.rank
    )
    if not hits:
        print(f"no matches for {args.query!r}", file=sys.stderr)
        return 1
    if args.json:
        import dataclasses

        for node, matched in hits:
            print(
                json.dumps(
                    {"matched_name": matched, **dataclasses.asdict(node)}
                )
            )
        return 0
    print(f"{'taxid':>8}  {'rank':<14}  matched_name")
    for node, matched in hits:
        print(
            f"{node.taxid:>8}  {node.rank:<14}  {matched}  → {node.scientific_name}"
        )
    return 0


def _cmd_taxonomy_lineage(args: argparse.Namespace) -> int:
    import json
    import sys

    from constellation.core.taxonomy import TaxonomyResolver, UnknownTaxonError

    r = TaxonomyResolver.auto()
    try:
        node = r.lookup_strict(args.query)
    except UnknownTaxonError:
        print(f"no taxon matches {args.query!r}", file=sys.stderr)
        return 1
    lineage = r.lineage(node.taxid)
    if args.json:
        import dataclasses

        print(json.dumps([dataclasses.asdict(n) for n in lineage]))
        return 0
    if args.ranks_only:
        for n in lineage:
            print(f"{n.rank:<14}  {n.scientific_name}")
    else:
        for n in lineage:
            print(
                f"{n.rank:<14}  {n.scientific_name:<40}  taxid={n.taxid}"
            )
    return 0


def _cmd_taxonomy_descendants(args: argparse.Namespace) -> int:
    import json
    import sys

    from constellation.core.taxonomy import TaxonomyResolver, UnknownTaxonError

    r = TaxonomyResolver.auto()
    try:
        node = r.lookup_strict(args.query)
    except UnknownTaxonError:
        print(f"no taxon matches {args.query!r}", file=sys.stderr)
        return 1
    desc = r.descendants(node.taxid, rank=args.rank, max_depth=args.max_depth)
    if not desc:
        print(f"no descendants for {args.query!r}", file=sys.stderr)
        return 0
    if args.json:
        import dataclasses

        for d in desc:
            print(json.dumps(dataclasses.asdict(d)))
        return 0
    print(f"# {len(desc)} descendant(s) of {node.scientific_name} (taxid {node.taxid})")
    for d in desc:
        print(f"{d.taxid:>8}  {d.rank:<14}  {d.scientific_name}")
    return 0


def _cmd_taxonomy_update(args: argparse.Namespace) -> int:
    import sys

    from constellation.core.taxonomy import fetch_taxdump

    print("fetching NCBI taxdump.tar.gz (this may take a minute)...", file=sys.stderr)

    def _progress(seen: int, total: int) -> None:
        pct = (seen / total) * 100 if total else 0
        sys.stderr.write(
            f"\r  downloaded {seen / (1 << 20):.1f} / {total / (1 << 20):.1f} "
            f"MiB ({pct:.0f}%)"
        )
        sys.stderr.flush()

    bundle_dir = fetch_taxdump(timeout=args.timeout, progress_cb=_progress)
    sys.stderr.write("\n")
    print(f"installed taxonomy bundle at {bundle_dir}")
    return 0


def _cmd_taxonomy_where(_args: argparse.Namespace) -> int:
    from constellation.core.taxonomy import (
        TaxonomyResolver,
        list_installed,
        resolve_current,
        taxonomy_root,
    )

    root = taxonomy_root()
    print(f"taxonomy_root: {root}")
    current = resolve_current(root)
    if current is not None:
        print(f"current:       {current}")
    installed = list_installed(root)
    if installed:
        print("installed:")
        for p in installed:
            print(f"  {p.name}")
    else:
        print("installed:     (none — using bundled starter)")
    r = TaxonomyResolver.auto()
    src = r.source_meta().get("source", "?")
    print(f"active source: {src}  ({r.n_taxa()} taxa)")
    return 0


# ──────────────────────────────────────────────────────────────────────
# Catalog command handlers
# ──────────────────────────────────────────────────────────────────────


def _cmd_catalog_update(args: argparse.Namespace) -> int:
    import sys
    from datetime import datetime, timezone

    from constellation.catalog import (
        ensembl,
        ensembl_genomes,
        refseq,
        release_dir,
        uniprot,
        write_catalog,
    )

    src = args.source

    def _fetch_one(source_name: str) -> int:
        if source_name == "ensembl":
            if args.release is None:
                try:
                    release_int = ensembl.latest_release(timeout=args.timeout)
                except (RuntimeError, OSError) as exc:
                    print(
                        f"error: could not determine latest Ensembl release ({exc}); "
                        "pass --release N explicitly",
                        file=sys.stderr,
                    )
                    return 2
                print(f"  ensembl: latest release detected as {release_int}", file=sys.stderr)
            else:
                release_int = int(args.release)
            table, meta = ensembl.fetch_catalog(release_int, timeout=args.timeout)
            rel = str(release_int)
        elif source_name == "ensembl_genomes":
            if args.release is None:
                try:
                    release_int = ensembl_genomes.latest_release(timeout=args.timeout)
                except (RuntimeError, OSError) as exc:
                    print(
                        f"error: could not determine latest Ensembl Genomes release ({exc}); "
                        "pass --release N explicitly",
                        file=sys.stderr,
                    )
                    return 2
                print(
                    f"  ensembl_genomes: latest release detected as {release_int}",
                    file=sys.stderr,
                )
            else:
                release_int = int(args.release)
            table, meta = ensembl_genomes.fetch_catalog(
                release_int, timeout=args.timeout
            )
            rel = str(release_int)
        elif source_name == "refseq":
            rel = args.release or datetime.now(timezone.utc).strftime("%Y%m%d")
            table, meta = refseq.fetch_catalog(release_tag=rel, timeout=args.timeout)
        elif source_name == "uniprot":
            rel = args.release or datetime.now(timezone.utc).strftime("%Y%m%d")
            table, meta = uniprot.fetch_catalog(release=rel, timeout=args.timeout)
        else:
            raise ValueError(f"unknown source {source_name!r}")
        bundle = release_dir(source_name, rel)
        if bundle.exists() and not args.force:
            print(
                f"  {source_name}/{rel} already installed (pass --force to refresh)"
            )
            return 0
        write_catalog(bundle, table=table, meta=meta)
        print(f"  {source_name}/{rel}: wrote {table.num_rows} rows to {bundle}")
        return 0

    if src == "all":
        rc = 0
        for s in ("ensembl", "ensembl_genomes", "refseq", "uniprot"):
            print(f"updating {s}...", file=sys.stderr)
            sub_rc = _fetch_one(s)
            if sub_rc != 0:
                rc = sub_rc
        return rc
    return _fetch_one(src)


def _cmd_catalog_list(_args: argparse.Namespace) -> int:
    from constellation.catalog import catalogs_root, list_installed

    root = catalogs_root()
    print(f"catalogs_root: {root}")
    bundles = list_installed(root=root)
    if not bundles:
        print("installed:     (none — run `constellation catalog update <source>`)")
        return 0
    print("installed:")
    for b in bundles:
        n = b.table.num_rows
        print(f"  {b.source:<16}  release={b.release:<16}  n_rows={n}")
    return 0


def _cmd_catalog_show(args: argparse.Namespace) -> int:
    import json
    import sys

    from constellation.catalog import CatalogResolver
    from constellation.core.taxonomy import TaxonomyResolver

    catalogs = CatalogResolver.from_cache()
    if catalogs.is_empty():
        print("no catalogs installed", file=sys.stderr)
        return 2
    src = None if args.source == "all" else args.source

    node = TaxonomyResolver.auto().lookup(args.query)
    if node is not None:
        rows = catalogs.all_for(node.taxid, source=src)
    else:
        rows = catalogs.search(args.query, source=src, limit=args.limit)
    rows = rows[: args.limit]
    if not rows:
        print(f"no catalog hits for {args.query!r}", file=sys.stderr)
        return 1
    if args.json:
        import dataclasses

        for r in rows:
            print(json.dumps(dataclasses.asdict(r)))
        return 0
    for r in rows:
        print(
            f"[{r.source}/{r.release}] taxid={r.taxid} "
            f"{r.species_name} ({r.assembly_accession or r.assembly_name or '-'})"
        )
        print(f"    fasta:   {r.fasta_url}")
        if r.gff_url:
            print(f"    gff:     {r.gff_url}")
        if r.protein_url:
            print(f"    protein: {r.protein_url}")
        if r.cdna_url:
            print(f"    cdna:    {r.cdna_url}")
        print()
    return 0


def _cmd_reference_search(args: argparse.Namespace) -> int:
    """Search installed catalogs by species name / taxid / substring."""
    import json
    import sys

    from constellation.catalog import CatalogResolver
    from constellation.core.taxonomy import TaxonomyResolver

    catalogs = CatalogResolver.from_cache()
    if catalogs.is_empty():
        print(
            "no catalogs installed — run `constellation catalog update refseq` "
            "(and/or ensembl / ensembl_genomes / uniprot)",
            file=sys.stderr,
        )
        return 2

    query = args.query.strip()
    # Try taxonomy first; if it resolves, list every catalog hit for that taxid.
    rows = []
    tax = TaxonomyResolver.auto()
    node = tax.lookup(query)
    if node is not None:
        rows = catalogs.all_for(node.taxid, source=args.source)
        if rows:
            print(
                f"# resolved {query!r} -> taxid {node.taxid} "
                f"({node.scientific_name})",
                file=sys.stderr,
            )
    if not rows:
        rows = catalogs.search(query, source=args.source, limit=args.limit)
    rows = rows[: args.limit]
    if not rows:
        print(f"no catalog hits for {query!r}", file=sys.stderr)
        return 1

    if args.json:
        import dataclasses

        for r in rows:
            print(json.dumps(dataclasses.asdict(r)))
        return 0

    # Human-readable table.
    print(
        f"{'source':<16}  {'taxid':>8}  {'release':<24}  {'assembly':<28}  "
        f"species_name"
    )
    for r in rows:
        print(
            f"{r.source:<16}  {(r.taxid or 0):>8}  {r.release[:24]:<24}  "
            f"{(r.assembly_accession or r.assembly_name or '-')[:28]:<28}  "
            f"{r.species_name}"
        )
    return 0


def _cmd_reference_list(_args: argparse.Namespace) -> int:
    """Print every (organism, release) entry in the reference cache."""
    from constellation.sequencing.reference.handle import (
        cache_root,
        format_size,
        list_installed,
        read_defaults,
    )

    entries = list_installed()
    if not entries:
        print(f"reference cache empty: {cache_root()}")
        print(
            "  run: constellation reference fetch <spec> [--source SOURCE]"
        )
        print(
            "       (e.g. `'Homo sapiens'`, `9606`, `ensembl:human`, "
            "`uniprot:swissprot`)"
        )
        return 0
    defaults = read_defaults()
    rows: list[tuple[str, str, str, str, str, str, str]] = []
    for entry in entries:
        marker = "*" if entry.is_default(defaults) else " "
        fetched = (entry.fetched_at or "")[:10]
        size = format_size(entry.size_bytes or 0)
        if entry.derived_bytes:
            size += f" (+{format_size(entry.derived_bytes)} derived)"
        rows.append(
            (
                entry.handle,
                marker,
                entry.organism,
                entry.release_slug,
                fetched,
                size,
                _presence_badges(entry),
            )
        )
    headers = ("handle", "*", "organism", "release", "fetched", "size", "contents")
    widths = [
        max(len(h), max(len(r[i]) for r in rows)) for i, h in enumerate(headers)
    ]

    def _fmt(row: tuple[str, ...]) -> str:
        return "  ".join(c.ljust(w) for c, w in zip(row, widths))

    print(_fmt(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(_fmt(row))
    print(f"\ncache root: {cache_root()}")
    return 0


def _presence_badges(entry) -> str:
    """Compact presence indicator: ``[genome,annotation,proteome,cdna]``
    badges flagged with ``+`` (present), ``-`` (absent), or ``?``
    (unknown / legacy v1 cache without the [contents] block).
    """
    def _flag(value: bool | None) -> str:
        if value is None:
            return "?"
        return "+" if value else "-"
    return (
        f"{_flag(entry.has_genome)}g"
        f"{_flag(entry.has_annotation)}a"
        f"{_flag(entry.has_proteome)}p"
        f"{_flag(entry.has_cdna)}c"
    )


def _cmd_reference_where(args: argparse.Namespace) -> int:
    """Print absolute cache path for a handle (exit 1 if not installed)."""
    import sys

    from constellation.sequencing.reference.handle import (
        ReferenceNotInstalledError,
        resolve,
    )

    try:
        path = resolve(args.handle)
    except (ValueError, ReferenceNotInstalledError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(path)
    return 0


def _cmd_reference_link(args: argparse.Namespace) -> int:
    """Symlink a cached reference into an analysis directory."""
    import os
    import sys
    from pathlib import Path

    from constellation.sequencing.reference.handle import (
        ReferenceNotInstalledError,
        resolve,
    )

    try:
        release_dir = resolve(args.handle)
    except (ValueError, ReferenceNotInstalledError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    target_root = Path(args.into).expanduser().resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    # Whatever the install holds: a proteome- or cDNA-only install has no
    # genome/ or annotation/.
    sources = [
        release_dir / name
        for name in ("genome", "annotation", "protein.faa", "cdna.fna")
        if (release_dir / name).exists()
    ]
    if not sources:
        print(f"error: {args.handle} at {release_dir} holds nothing to link", file=sys.stderr)
        return 1
    for src in sources:
        dst = target_root / src.name
        if dst.exists() or dst.is_symlink():
            if not args.force:
                print(
                    f"error: {dst} already exists; pass --force to overwrite",
                    file=sys.stderr,
                )
                return 1
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                import shutil as _shutil

                _shutil.rmtree(dst)
        try:
            os.symlink(src, dst)
        except OSError as exc:
            # WSL/Windows fallback: record the handle in a session.toml
            # stub instead of symlinks. Nothing reads this file any more
            # (the viz `Session.from_root` walker that did was removed in
            # the reference-cache-first cutover), so the message below
            # points the user at `--reference <handle>` instead.
            session_toml = target_root / "session.toml"
            session_toml.write_text(
                f"schema_version = 1\n\n[reference]\nhandle = \"{args.handle}\"\n",
                encoding="utf-8",
            )
            print(
                f"warning: symlink creation failed ({exc}); wrote "
                f"{session_toml} recording the handle instead. No "
                f"constellation command reads that file — pass "
                f"`--reference {args.handle}` to them directly.",
                file=sys.stderr,
            )
            return 0
    print(f"linked {args.handle} → {target_root}")
    return 0


def _cmd_reference_default(args: argparse.Namespace) -> int:
    """Inspect or pin per-organism default handles."""
    import sys

    from constellation.sequencing.reference.handle import (
        ReferenceNotInstalledError,
        list_installed,
        parse_release_slug,
        read_defaults,
        resolve,
        set_default,
        unset_default,
        _read_current,
        cache_root,
    )

    if args.organism is None:
        defaults = read_defaults()
        if not defaults:
            print("no defaults pinned. Use: constellation reference default <organism> <release>")
            return 0
        widths = (
            max(len(o) for o in defaults),
            max(len(v) for v in defaults.values()),
        )
        for organism in sorted(defaults):
            print(f"{organism.ljust(widths[0])}  {defaults[organism]}")
        return 0

    organism = args.organism

    if args.unset:
        removed = unset_default(organism)
        if removed:
            print(f"unset default for {organism}")
            return 0
        print(f"no default to unset for {organism}", file=sys.stderr)
        return 1

    if args.use_current:
        organism_dir = cache_root() / organism
        current = _read_current(organism_dir)
        if current is None:
            print(f"error: no current pointer for {organism}", file=sys.stderr)
            return 1
        release_slug = current.name
        set_default(organism, release_slug)
        print(f"pinned default for {organism}: {release_slug}")
        return 0

    if args.release is None:
        # Inspection: print where bare `<organism>` resolves and why.
        defaults = read_defaults()
        pinned = defaults.get(organism)
        try:
            resolved = resolve(organism)
        except (ValueError, ReferenceNotInstalledError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        installed = [
            e.release_slug for e in list_installed() if e.organism == organism
        ]
        if pinned:
            reason = f"pinned in defaults.toml ({pinned})"
        elif (cache_root() / organism / "current").exists() or (
            cache_root() / organism / "current.txt"
        ).exists():
            reason = "current pointer"
        elif len(installed) == 1:
            reason = "single install"
        else:
            reason = "(ambiguous)"
        print(f"{organism} → {resolved.name}  [{reason}]")
        return 0

    # Pin a default.
    try:
        handle = parse_release_slug(args.release, organism=organism)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # Verify the cache slot actually exists before pinning.
    try:
        resolve(handle)
    except ReferenceNotInstalledError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    set_default(organism, handle.release_slug())
    print(f"pinned default for {organism}: {handle.release_slug()}")
    return 0


def _cmd_reference_remove(args: argparse.Namespace) -> int:
    """Delete a cached reference (one release, or all releases for an organism)."""
    import sys

    from constellation.sequencing.reference.handle import (
        ReferenceNotInstalledError,
        _installed_release_slugs,
        _read_current,
        cache_root,
        format_size,
        most_recent_release,
        parse_handle,
        parse_release_slug,
        read_defaults,
        remove_organism_all_releases,
        remove_release,
    )

    try:
        handle = parse_handle(args.handle)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    root = cache_root()
    organism_dir = root / handle.organism

    # ── --all-releases branch ─────────────────────────────────────────
    if args.all_releases:
        if handle.is_qualified():
            print(
                "error: --all-releases requires a bare <organism> handle "
                f"(got qualified handle {args.handle!r})",
                file=sys.stderr,
            )
            return 2
        if not organism_dir.is_dir():
            print(
                f"error: no cached releases for organism {handle.organism!r}",
                file=sys.stderr,
            )
            return 1
        slugs = sorted(_installed_release_slugs(organism_dir))
        if not slugs:
            print(
                f"error: no cached releases for organism {handle.organism!r}",
                file=sys.stderr,
            )
            return 1

        # Show what we're about to do, both for dry-run and for the
        # confirmation prompt.
        sizes_bytes = {
            slug: _dir_size_safe(organism_dir / slug) for slug in slugs
        }
        total_bytes = sum(sizes_bytes.values())

        if args.dry_run:
            print(
                f"would remove {len(slugs)} release(s) "
                f"({format_size(total_bytes)} total) for {handle.organism}:"
            )
            for slug in slugs:
                print(
                    f"  would remove {handle.organism}@{slug} "
                    f"({format_size(sizes_bytes[slug])})"
                )
            if handle.organism in read_defaults(root):
                print(f"  would unset defaults.toml entry for {handle.organism}")
            if _read_current(organism_dir) is not None:
                print(f"  would unlink current pointer for {handle.organism}")
            print(f"  would remove organism dir {handle.organism}")
            return 0

        if not args.yes:
            print(
                f"This will remove {len(slugs)} release(s) "
                f"({format_size(total_bytes)} total) for {handle.organism}:"
            )
            for slug in slugs:
                print(
                    f"  {handle.organism}@{slug}  ({format_size(sizes_bytes[slug])})"
                )
            try:
                reply = input("Proceed? [y/N]: ").strip().lower()
            except EOFError:
                reply = ""
            if reply not in {"y", "yes"}:
                print("aborted", file=sys.stderr)
                return 1

        try:
            results = remove_organism_all_releases(handle.organism)
        except ReferenceNotInstalledError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for r in results:
            print(f"removed {r.handle} ({format_size(r.size_bytes)})")
        last = results[-1]
        if last.default_changed:
            print(f"unset defaults.toml entry for {handle.organism}")
        if last.current_changed:
            print(f"unlinked current pointer for {handle.organism}")
        if last.organism_dir_removed:
            print(
                f"removed organism dir {handle.organism} "
                f"(no releases remaining)"
            )
        return 0

    # ── Single-release branch ─────────────────────────────────────────
    if not handle.is_qualified():
        if not organism_dir.is_dir():
            print(
                f"error: no cached releases for organism {handle.organism!r}",
                file=sys.stderr,
            )
            return 1
        slugs = sorted(_installed_release_slugs(organism_dir))
        if not slugs:
            print(
                f"error: no cached releases for organism {handle.organism!r}",
                file=sys.stderr,
            )
            return 1
        if len(slugs) > 1:
            print(
                f"error: ambiguous handle {handle.organism!r}: "
                f"{len(slugs)} releases installed.",
                file=sys.stderr,
            )
            print(f"Installed: {slugs}", file=sys.stderr)
            print(
                f"Qualify it (e.g. {handle.organism}@{slugs[0]}) "
                f"or pass --all-releases to remove every release for "
                f"{handle.organism}.",
                file=sys.stderr,
            )
            return 1
        try:
            handle = parse_release_slug(slugs[0], organism=handle.organism)
        except ValueError as exc:
            # Defensive — the slug came from the cache so it should parse.
            print(f"error: {exc}", file=sys.stderr)
            return 1

    release_slug = handle.release_slug()
    release_dir = organism_dir / release_slug
    if not release_dir.is_dir():
        print(
            f"error: no cached release at {release_dir}; nothing to remove",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        defaults = read_defaults(root)
        default_targeted = defaults.get(handle.organism) == release_slug
        current_path = _read_current(organism_dir)
        current_targeted = (
            current_path is not None and current_path.name == release_slug
        )
        new_handle = (
            most_recent_release(handle.organism, exclude={release_slug})
            if (default_targeted or current_targeted)
            else None
        )
        new_target = new_handle.release_slug() if new_handle is not None else None
        size_bytes = _dir_size_safe(release_dir)
        print(f"would remove {handle} ({format_size(size_bytes)})")
        if default_targeted:
            if new_target:
                print(
                    f"would retarget defaults.toml: {handle.organism} → {new_target}"
                )
            else:
                print(f"would unset defaults.toml entry for {handle.organism}")
        if current_targeted:
            if new_target:
                print(
                    f"would retarget current pointer: {handle.organism} → {new_target}"
                )
            else:
                print(f"would unlink current pointer for {handle.organism}")
        remaining_after = _installed_release_slugs(organism_dir) - {release_slug}
        if not remaining_after:
            print(f"would remove organism dir {handle.organism} (last release)")
        return 0

    from constellation.core.locks import LockHeld

    try:
        try:
            removed = remove_release(handle, wait=False)
        except LockHeld:
            # Something reads the release (a mapping, an index build, a
            # browser request): wait for it rather than remove under it.
            print(
                f"{handle} is in use by another process; waiting for it to finish",
                file=sys.stderr,
                flush=True,
            )
            removed = remove_release(handle)
    except ReferenceNotInstalledError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"removed {removed.handle} ({format_size(removed.size_bytes)})")
    if removed.default_changed:
        if removed.default_retargeted_to:
            print(
                f"retargeted defaults.toml: {handle.organism} → "
                f"{removed.default_retargeted_to}"
            )
        else:
            print(f"unset defaults.toml entry for {handle.organism}")
    if removed.current_changed:
        if removed.current_retargeted_to:
            print(
                f"retargeted current pointer: {handle.organism} → "
                f"{removed.current_retargeted_to}"
            )
        else:
            print(f"unlinked current pointer for {handle.organism}")
    if removed.organism_dir_removed:
        print(f"removed organism dir {handle.organism} (last release)")
    return 0


def _dir_size_safe(path) -> int:
    """Like ``handle._dir_size`` but tolerates a missing path (returns 0)."""
    from constellation.sequencing.reference.handle import _dir_size
    try:
        return _dir_size(path)
    except OSError:
        return 0


def _cmd_reference_summary(args: argparse.Namespace) -> int:
    """Print stats for a saved reference bundle."""
    from collections import Counter
    from pathlib import Path

    from constellation.sequencing.reference.annotation_io import load_annotation
    from constellation.sequencing.reference.handle import read_meta_toml
    from constellation.sequencing.reference.io import load_genome_reference

    root, _ = _resolve_reference_argument(args.ref_dir)
    root = Path(root)
    # Surface the meta.toml header (organism / strain / accession / fetched_at)
    # so users can confirm what's on disk without poking at the file directly.
    meta = read_meta_toml(root)
    if meta:
        for key in (
            "handle",
            "organism",
            "scientific_name",
            "strain",
            "assembly_accession",
            "assembly_name",
            "annotation_release",
            "taxid",
            "fetched_at",
        ):
            value = meta.get(key)
            if value is None or value == "":
                continue
            print(f"{key}: {value}")
    genome_dir = root / "genome" if (root / "genome").is_dir() else root
    declared = _declared_contents(root)
    damaged = False
    genome_declared = (
        declared.get("has_genome", False) if declared is not None
        else (genome_dir / "contigs.parquet").exists()
    )
    if genome_declared:
        try:
            genome = load_genome_reference(genome_dir)
            print(
                f"GenomeReference: {genome.n_contigs} contig(s), "
                f"{genome.total_length} bp total"
            )
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            damaged = True
            print(
                f"GenomeReference: DAMAGED — declared but unreadable ({type(exc).__name__}); "
                "run `constellation reference validate`"
            )
    else:
        print("GenomeReference: (none — a proteome- or cDNA-only install)")
    if declared is not None:
        for name, key, where, _digest in _REFERENCE_COMPONENTS[1:]:
            if declared.get(key) and not (root / where).exists():
                damaged = True
                print(f"{where}: DAMAGED — declared in [contents] but missing")
    for name, label in (("protein.faa", "proteins"), ("cdna.fna", "cDNA sequences")):
        if (root / name).is_file():
            print(f"{name}: {_count_fasta_records(root / name):,} {label}")

    annotation_dir = root / "annotation"
    if annotation_dir.is_dir():
        annotation = load_annotation(annotation_dir)
        print(f"Annotation: {annotation.n_features} feature(s)")
        type_counts = Counter(annotation.features.column("type").to_pylist())
        for ftype, n in sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {ftype}: {n}")
        # Are exons present? — informs whether TranscriptReference.from_annotation
        # would yield non-empty output.
        if "exon" in type_counts and ("mRNA" in type_counts or "transcript" in type_counts):
            print("  → TranscriptReference.from_annotation is viable")
    elif genome_declared:
        print("Annotation: (none — only genome was imported/fetched)")
    _print_derived_summary(root)
    return 1 if damaged else 0


def _print_derived_summary(root: "Path") -> None:
    """``derived/``, reported apart from the install's own components."""
    from constellation.sequencing.reference import derived
    from constellation.sequencing.reference.handle import format_size

    recorded = derived.recorded_genome_content(root)
    if recorded:
        print(f"genome content digest: {recorded}")
    entries = derived.list_derived(root)
    if not entries:
        return
    print(f"derived/ ({format_size(derived.derived_bytes(root))}, built from the install):")
    for entry in entries:
        state = "ok" if entry.finished else (entry.problem or "unfinished build")
        print(f"  {entry.path.name}: {format_size(entry.size_bytes)}, {state}")


#: What an install can hold: its ``[contents]`` key, where it lives, and
#: its digest key in ``[sha256]`` when it is a stored FASTA.
_REFERENCE_COMPONENTS = (
    ("genome", "has_genome", "genome", None),
    ("annotation", "has_annotation", "annotation", None),
    ("proteome", "has_proteome", "protein.faa", "stored_protein_faa"),
    ("cdna", "has_cdna", "cdna.fna", "stored_cdna_fna"),
)


def _declared_contents(root: "Path") -> "dict[str, bool] | None":
    """The install's own ``[contents]`` block, or ``None`` when it has none
    (a bare bundle directory, or a ``meta.toml`` from before the block,
    whose contents ``read_meta_toml`` would only infer from the disk)."""
    import tomllib

    meta_path = root / "meta.toml"
    if not meta_path.is_file():
        return None
    try:
        raw = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    contents = raw.get("contents")
    return {k: bool(v) for k, v in contents.items()} if isinstance(contents, dict) else None


def _cmd_reference_validate(args: argparse.Namespace) -> int:
    """Check a reference bundle against what it says it holds.

    An install's ``[contents]`` is the authority: a component declared there
    must be present and sound — the genome loads and passes its invariants,
    the annotation's foreign keys close into the genome, each stored FASTA
    holds records and matches the sha256 recorded when it was installed — and
    a component it declares absent must not be there. A declared component
    that is missing or unreadable is a damaged install, not an absent one.
    Without a ``[contents]`` block (a bare bundle directory, an install from
    before the block) what is on disk is checked.
    """
    import hashlib
    import sys
    from pathlib import Path

    from constellation.sequencing.reference.annotation_io import load_annotation
    from constellation.sequencing.reference.handle import read_meta_toml
    from constellation.sequencing.reference.io import load_genome_reference

    root, _ = _resolve_reference_argument(args.ref_dir)
    root = Path(root)
    declared = _declared_contents(root)
    recorded = (read_meta_toml(root) or {}).get("sha256", {})
    failures: list[str] = []

    def located(name: str, where: str) -> "Path | None":
        if name == "genome":
            if (root / "genome").is_dir():
                return root / "genome"
            return root if (root / "contigs.parquet").exists() else None
        path = root / where
        return path if path.exists() else None

    genome = None
    for name, key, where, digest_key in _REFERENCE_COMPONENTS:
        path = located(name, where)
        wanted = declared.get(key, False) if declared is not None else path is not None
        if not wanted:
            if path is not None:
                failures.append(
                    f"{name}: {path} is present but [contents] {key} = false"
                )
            else:
                print(f"  {name}: not part of this install")
            continue
        if path is None:
            failures.append(f"{name}: declared in [contents] but {root / where} is missing")
            continue
        try:
            if name == "genome":
                genome = load_genome_reference(path)
                print(f"  genome: {genome.n_contigs} contigs ok")
            elif name == "annotation":
                annotation = load_annotation(path)
                if genome is None:
                    failures.append("annotation: no genome to check its foreign keys against")
                    continue
                annotation.validate_against(genome)
                print(f"  annotation: {annotation.n_features} features, FK closure ok")
            else:
                n = _count_fasta_records(path)
                if n == 0:
                    failures.append(f"{name}: {path.name} holds no FASTA records")
                    continue
                want = recorded.get(digest_key)
                if want is None:
                    print(f"  {name}: {n:,} records (no stored digest to check; installed before 2026-12-01)")
                    continue
                h = hashlib.sha256()
                with path.open("rb") as fh:
                    for block in iter(lambda: fh.read(1 << 20), b""):
                        h.update(block)
                if h.hexdigest() != want:
                    failures.append(f"{name}: {path.name} sha256 differs from the one recorded at install")
                else:
                    print(f"  {name}: {n:,} records, sha256 ok")
        except Exception as exc:  # noqa: BLE001 — any load failure is damage, reported
            failures.append(f"{name}: cannot be read ({type(exc).__name__}: {exc})")

    if declared is None and genome is None and not any(
        located(n, w) for n, _k, w, _d in _REFERENCE_COMPONENTS
    ):
        failures.append(f"nothing to validate at {root}")

    # The genome's content digest and what is built from the install.
    from constellation.sequencing.reference import derived

    want_content = derived.recorded_genome_content(root)
    if genome is not None and (root / "genome" / "contigs.parquet").is_file():
        have = derived.genome_content_digest(root / "genome")
        if want_content is None:
            print("  genome content: no digest recorded (installed before 2026-12-19)")
        elif have != want_content:
            failures.append("genome: its content digest differs from the one recorded at install")
        else:
            print("  genome content digest ok")
    d_failures, d_notes = derived.validate_derived(root)
    failures.extend(d_failures)
    for note in d_notes:
        print(f"  {note}")
    n_entries = sum(1 for e in derived.list_derived(root) if e.finished)
    if n_entries:
        print(f"  derived: {n_entries} entr{'y' if n_entries == 1 else 'ies'} ok")
    for failure in failures:
        print(f"  FAILED: {failure}", file=sys.stderr)
    if failures:
        return 1
    print("validation passed", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    # Must run before _build_parser() — parser construction triggers
    # massspec.cli → sqlite3 → libicui18n → libstdc++ which dies on
    # HPC clusters where LD_LIBRARY_PATH has a stale libstdc++ ahead
    # of the env's. The canary is reactive — no-op when sqlite3
    # imports cleanly (normal envs).
    _ensure_env_libstdcxx_priority()

    raw = list(sys.argv[1:] if argv is None else argv)
    # Bare `constellation` → open the dashboard. PR 2 wires the
    # `dashboard` subcommand; until that ships the rewrite is a no-op
    # (parser will emit "subcommand required" as before).
    if not raw:
        raw = ["dashboard"]
    parser = _build_parser()
    args = parser.parse_args(raw)
    # Kept for commands that start themselves again (`--detach`).
    args._raw_argv = raw
    return args.func(args)


# Thin legacy shims — `mzpeak`, `koina-library`, etc. Each forces the
# subcommand so the Cartographer muscle memory still works.
def main_mzpeak(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    return main(["mzpeak", *raw])


def main_koina(argv: list[str] | None = None) -> int:
    """`koina-library` → `massspec predict-library --backend koina`.

    The console script keeps working; it just forwards to where the
    implementation actually lives rather than to a placeholder.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    return main(["massspec", "predict-library", "--backend", "koina", *raw])


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
