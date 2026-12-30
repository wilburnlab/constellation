"""CLI parser + handler for ``constellation viz <subcommand>`` and
``constellation dashboard``.

Subcommands:

- ``constellation viz genome --reference <handle> --align-dir DIR [...]
  [--cluster-dir DIR ...]`` (or ``--saved-session <slug>``) — focused
  IGV-style genome browser over one cached reference plus the attached
  ``transcriptome align`` / ``cluster`` output dirs. Boots a local
  FastAPI server via uvicorn and (unless ``--no-browser``) opens the
  browser at the served URL.
- ``constellation viz massspec --acquisition DIR [...] --experiment DIR
  [...]`` (or ``--saved-session <slug>``) — mass-spec browser over
  converted acquisitions and what searches found in them: chromatograms
  and spectra by MS level.
- ``constellation viz transcriptome --run DIR [...]`` (or
  ``--saved-session <slug>``) — transcriptome browser over de novo EM runs
  and their atlases:
  their clusters, and the read support behind any one of them.
- ``constellation viz install-frontend --from <tarball>`` — extract a
  prebuilt frontend bundle into the package's ``static/<entry>/`` dir.
  Used by source-checkout / HPC installs where the JS toolchain isn't
  available (or doesn't work — e.g. OSC's TLS proxy refuses npm). See
  ``constellation.viz.install`` for the extraction implementation.
- ``constellation dashboard`` — JupyterLab-style soft GUI wrapping every
  CLI subcommand as a form + xterm.js terminal. Bare ``constellation``
  (no args) routes here. See [docs/plans/viz-and-dashboard.md] for the
  PR 2 design.
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path


def build_parser(subs: argparse._SubParsersAction) -> None:
    """Mount the ``viz`` subtree on the parent ``constellation`` parser."""
    p_viz = subs.add_parser(
        "viz",
        help="Open a focused visualization (genome browser, ...)",
    )
    viz_subs = p_viz.add_subparsers(dest="viz_subcommand", required=True)

    p_genome = viz_subs.add_parser(
        "genome",
        help="IGV-style genome browser over a session's parquet outputs",
    )
    p_genome.add_argument(
        "--saved-session",
        default=None,
        help=(
            "open a saved session by slug (see "
            "`~/.constellation/sessions/`). Mutually exclusive with the "
            "`--reference + --align-dir + --cluster-dir` shape."
        ),
    )
    p_genome.add_argument(
        "--reference",
        default=None,
        help=(
            "reference cache handle (e.g. `homo_sapiens@ensembl-111`). "
            "Resolved against the per-user reference cache. For an "
            "off-cache ad-hoc reference dir, use `--reference-dir` "
            "(escape hatch)."
        ),
    )
    p_genome.add_argument(
        "--reference-dir",
        default=None,
        type=Path,
        help=(
            "escape hatch — bare path to a `genome/` + `annotation/` "
            "reference root. Mutually exclusive with `--reference`."
        ),
    )
    p_genome.add_argument(
        "--align-dir",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "directory written by `constellation transcriptome align`. "
            "Repeatable — pass multiple `--align-dir` flags to layer "
            "additional align sources onto the same reference."
        ),
    )
    p_genome.add_argument(
        "--cluster-dir",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "directory written by `constellation transcriptome cluster`. "
            "Repeatable; layered alongside `--align-dir` sources."
        ),
    )
    p_genome.add_argument(
        "--label",
        default=None,
        help="human-readable label for the standalone session (default: reference name).",
    )
    _add_server_arguments(p_genome)
    p_genome.set_defaults(func=cmd_viz_genome)

    p_ms = viz_subs.add_parser(
        "massspec",
        help="mass-spec browser over converted acquisitions (chromatograms and spectra)",
    )
    p_ms.add_argument(
        "--acquisition",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "a converted acquisition: the directory `massspec convert` writes "
            "for a .raw, or `massspec encyclopedia import-spectra` for an "
            "EncyclopeDIA spectra file. Repeatable."
        ),
    )
    p_ms.add_argument(
        "--experiment",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "a search experiment (the directory `massspec search` writes): its "
            "searched runs, with what was identified in them. A run searched from "
            "an EncyclopeDIA spectra file needs its converted acquisition given "
            "with --acquisition too. Repeatable."
        ),
    )
    p_ms.add_argument(
        "--saved-session",
        default=None,
        help="open a saved session by slug (see `~/.constellation/sessions/`).",
    )
    p_ms.add_argument(
        "--label",
        default=None,
        help="human-readable label for the session (default: the first acquisition's name).",
    )
    _add_server_arguments(p_ms)
    p_ms.set_defaults(func=cmd_viz_massspec)

    p_tx = viz_subs.add_parser(
        "transcriptome",
        help="transcriptome browser over de novo EM runs (clusters and their read support)",
    )
    p_tx.add_argument(
        "--run",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "an EM run (the directory `transcriptome cluster --mode em-orf / em-kmer` "
            "writes; its atlas, when it has one, serves the cluster views) or an "
            "atlas (`transcriptome atlas`; on its own, Explore only). Repeatable."
        ),
    )
    p_tx.add_argument(
        "--demux-dir",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "the runs' demultiplexing directory, for sample names, when it is not "
            "where their manifest says (a run made elsewhere and copied here)."
        ),
    )
    p_tx.add_argument(
        "--saved-session",
        default=None,
        help="open a saved session by slug (see `~/.constellation/sessions/`).",
    )
    p_tx.add_argument(
        "--label",
        default=None,
        help="human-readable label for the session (default: the first run's name).",
    )
    p_tx.add_argument(
        "--memory-budget",
        default="4G",
        metavar="SIZE",
        help=(
            "what Explore may hold at once: loaded columns, quantities, sorted "
            "rows, groups (e.g. 4G, 1500M; default 4G). A query needing more is "
            "refused with what it would need."
        ),
    )
    _add_server_arguments(p_tx)
    p_tx.set_defaults(func=cmd_viz_transcriptome)

    p_install = viz_subs.add_parser(
        "install-frontend",
        help=(
            "Install the prebuilt frontend bundle into the package's "
            "static/ dir (for source-checkout / HPC installs that can't "
            "run pnpm/npm). With no source flag, fetches the GitHub "
            "Release matching `constellation.__version__`; pass "
            "`--from PATH` for a local tarball or `--version X.Y.Z` to "
            "fetch a specific release."
        ),
    )
    source_group = p_install.add_mutually_exclusive_group()
    source_group.add_argument(
        "--from",
        dest="from_path",
        type=Path,
        default=None,
        help=(
            "path to a local `constellation-viz-frontend-<version>"
            ".tar.gz` produced by the build helper's --pack flag. The "
            "adjacent <tarball>.sha256 sidecar is read for integrity "
            "verification (skip with --no-verify)."
        ),
    )
    source_group.add_argument(
        "--version",
        dest="version",
        default=None,
        help=(
            "explicit version to fetch from GitHub Releases (e.g. "
            "0.0.1 or 0.0.1rc1). Default is `constellation.__version__`."
        ),
    )
    p_install.add_argument(
        "--entry",
        nargs="+",
        default=None,
        metavar="NAME",
        help=(
            "bundle entry/entries to install. Default: install every "
            "entry found in the tarball (genome + dashboard for a "
            "release bundle). Pass a subset to narrow the install "
            "(`--entry genome`)."
        ),
    )
    p_install.add_argument(
        "--force",
        action="store_true",
        help=(
            "replace any existing bundle at static/<entry>/. Without "
            "this, install refuses to overwrite a non-empty target."
        ),
    )
    p_install.add_argument(
        "--no-verify",
        action="store_true",
        help=(
            "skip sha256 verification against the sidecar (warning "
            "printed to stderr)"
        ),
    )
    p_install.add_argument(
        "--cache-dir",
        dest="cache_dir",
        type=Path,
        default=None,
        help=(
            "cache directory for downloaded release assets (default: "
            "~/.cache/constellation/viz-frontend/). Useful on HPC where "
            "$HOME quotas are tight — point at /scratch or similar."
        ),
    )
    p_install.add_argument(
        "--repo",
        dest="repo",
        default=None,
        help=(
            "GitHub `owner/repo` slug to fetch from (default: "
            "wilburnlab/constellation). Lets forks override the URL "
            "target without a code change."
        ),
    )
    p_install.set_defaults(func=cmd_viz_install_frontend)


def _add_server_arguments(parser: argparse.ArgumentParser) -> None:
    """``--host`` / ``--port`` / ``--no-browser`` / ``--root``, as every viz tool takes them."""
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind host (default 127.0.0.1 — localhost only)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help=(
            "bind port (default 0 = pick a free ephemeral port). The "
            "URL is printed to stdout on startup."
        ),
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="don't auto-open a browser (just print the URL)",
    )
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "extra directory the file picker is allowed to browse. "
            "Repeatable. Added on top of the default roots (home + "
            "working dir + WSL drives); paths outside every root are "
            "refused by `/api/fs/list`."
        ),
    )


def build_dashboard_parser(subs: argparse._SubParsersAction) -> None:
    """Mount the top-level ``dashboard`` subcommand.

    Called from ``constellation/cli/__main__.py::_build_parser``. The
    bare-argv path in ``main()`` rewrites ``[]`` to ``["dashboard"]``,
    so users can type just ``constellation`` to launch the GUI.
    """
    p_dash = subs.add_parser(
        "dashboard",
        help=(
            "Open the JupyterLab-style dashboard GUI wrapping every CLI "
            "subcommand as a form + xterm.js terminal. Bare "
            "`constellation` (no args) dispatches here."
        ),
    )
    p_dash.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind host (default 127.0.0.1 — localhost only)",
    )
    p_dash.add_argument(
        "--port",
        type=int,
        default=0,
        help=(
            "bind port (default 0 = pick a free ephemeral port). The "
            "URL is printed to stdout on startup."
        ),
    )
    p_dash.add_argument(
        "--no-browser",
        action="store_true",
        help="don't auto-open a browser (just print the URL)",
    )
    p_dash.add_argument(
        "--root",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help=(
            "extra directory the file picker is allowed to browse. "
            "Repeatable. Added on top of the default roots (home + "
            "working dir + WSL drives); paths outside every root are "
            "refused by `/api/fs/list`. Widen this when your data lives "
            "outside $HOME."
        ),
    )
    p_dash.set_defaults(func=cmd_dashboard)


def _fs_roots_from_args(args: argparse.Namespace) -> list[Path] | None:
    """Combine the default file-picker roots with any ``--root`` flags.

    Returns ``None`` when no ``--root`` was passed so ``create_app`` uses
    its own ``default_fs_roots()``. Otherwise returns defaults + extras
    (create_app resolves + dedups).
    """
    extra = getattr(args, "root", None)
    if not extra:
        return None
    from constellation.viz.server.endpoints.fs import default_fs_roots

    return default_fs_roots() + [Path(r) for r in extra]


def cmd_dashboard(args: argparse.Namespace) -> int:
    """Handler for ``constellation dashboard`` (and bare ``constellation``).

    Mirrors ``cmd_viz_genome`` but mounts the dashboard SPA entry and
    starts with no sessions bound (the in-app session picker hits
    ``/api/sessions`` to discover any added by completed pipeline runs).
    Heavy imports stay lazy so unrelated subcommands don't pay for them.
    """
    from constellation.viz.server.app import create_app

    port = args.port if args.port != 0 else _free_port(args.host)
    url = f"http://{args.host}:{port}"
    print("constellation dashboard")
    print(f"  url:  {url}")

    if not args.no_browser:
        _open_browser_when_ready(args.host, port, url)

    import uvicorn

    app = create_app(
        {}, default_entry="dashboard", fs_roots=_fs_roots_from_args(args)
    )
    config = uvicorn.Config(app, host=args.host, port=port, log_level="info")
    server = uvicorn.Server(config)
    server.run()
    return 0


def cmd_viz_genome(args: argparse.Namespace) -> int:
    """Handler — lazy-imports uvicorn + the FastAPI app factory.

    Heavy imports stay inside the handler so the top-level
    `constellation` CLI doesn't pay for them on unrelated subcommands
    (matches the `_cmd_doctor` pattern for thirdparty discovery).

    Two mutually-exclusive entry shapes:
      1. `--saved-session <slug>` — load a previously persisted session.
      2. `--reference <handle> [--reference-dir <PATH>]` + at least one
         `--align-dir` / `--cluster-dir` — ad-hoc one-shot session.
    """
    from constellation.viz.modalities.genome.session import (
        GenomeSession,
        session_from_saved,
    )
    from constellation.viz.sessions import read_saved

    align_dirs = list(args.align_dir or [])
    cluster_dirs = list(args.cluster_dir or [])

    if args.saved_session is not None:
        # Cannot mix the two entry shapes.
        if (
            args.reference is not None
            or args.reference_dir is not None
            or align_dirs
            or cluster_dirs
        ):
            print(
                "error: --saved-session is mutually exclusive with "
                "--reference / --reference-dir / --align-dir / --cluster-dir",
                file=sys.stderr,
            )
            return 2
        try:
            saved = read_saved(args.saved_session)
        except (FileNotFoundError, ValueError) as exc:
            # ValueError: an unreadable file (unsupported schema version,
            # a genome session with no reference handle).
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if saved.modality != GenomeSession.modality:
            print(
                f"error: saved session {args.saved_session!r} is a "
                f"{saved.modality!r} session; `viz genome` opens genome "
                f"sessions only",
                file=sys.stderr,
            )
            return 2
        try:
            session = session_from_saved(saved)
        except ValueError as exc:
            print(f"error opening saved session: {exc}", file=sys.stderr)
            return 1
    else:
        if args.reference is None and args.reference_dir is None:
            print(
                "error: pass either --saved-session <slug> or "
                "--reference <handle> (+ at least one --align-dir or "
                "--cluster-dir)",
                file=sys.stderr,
            )
            return 2
        if args.reference is not None and args.reference_dir is not None:
            print(
                "error: --reference and --reference-dir are mutually exclusive",
                file=sys.stderr,
            )
            return 2
        if not align_dirs and not cluster_dirs:
            print(
                "error: at least one --align-dir or --cluster-dir is required",
                file=sys.stderr,
            )
            return 2
        if args.reference_dir is not None:
            print(
                "error: --reference-dir is not supported for the genome "
                "browser entry — import the reference into the cache via "
                "`constellation reference import` and pass --reference "
                "<handle> instead.",
                file=sys.stderr,
            )
            return 2
        sources = [
            {"path": str(p), "kind": "align", "label": Path(p).name}
            for p in align_dirs
        ] + [
            {"path": str(p), "kind": "cluster", "label": Path(p).name}
            for p in cluster_dirs
        ]
        try:
            session = GenomeSession.open(
                reference_handle=args.reference,
                sources=sources,
                label=args.label,
            )
        except ValueError as exc:
            print(f"error opening session: {exc}", file=sys.stderr)
            return 1

    return _serve(
        args,
        session,
        title="genome",
        details=[
            ("reference", session.reference_handle),
            ("sources", str(len(session.sources))),
        ],
        default_entry="genome",
    )


def _serve(
    args: argparse.Namespace,
    session,
    *,
    title: str,
    details: list[tuple[str, str]],
    default_entry: str,
) -> int:
    """Print where the server will be, open a browser when asked, and run it."""
    from constellation.viz.server.app import create_app

    port = args.port if args.port != 0 else _free_port(args.host)
    url = f"http://{args.host}:{port}"
    print(f"constellation viz {title} — session: {session.label}")
    for name, value in details:
        print(f"  {name + ':':<10} {value}")
    print(f"  {'url:':<10} {url}")
    for warning in session.warnings:
        print(f"  warning:  {warning}")

    if not args.no_browser:
        # Defer the browser open until uvicorn has actually bound the
        # port — otherwise the auto-launched tab races the server and
        # shows "unable to connect" on first load. We poll the bind
        # state on a background thread and call `webbrowser.open` once
        # the server is ready (or give up after a short window).
        _open_browser_when_ready(args.host, port, url)

    import uvicorn

    app = create_app(session, default_entry=default_entry, fs_roots=_fs_roots_from_args(args))
    config = uvicorn.Config(app, host=args.host, port=port, log_level="info")
    server = uvicorn.Server(config)
    server.run()
    return 0


def cmd_viz_massspec(args: argparse.Namespace) -> int:
    """Handler for ``viz massspec``: a saved session, or the acquisitions given."""
    from constellation.viz.modalities.massspec.session import (
        MassSpecSession,
        session_from_saved,
    )
    from constellation.viz.sessions import read_saved

    acquisitions = list(args.acquisition or [])
    experiments = list(args.experiment or [])
    if args.saved_session is not None:
        if acquisitions or experiments:
            print(
                "error: --saved-session is mutually exclusive with --acquisition / --experiment",
                file=sys.stderr,
            )
            return 2
        try:
            saved = read_saved(args.saved_session)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if saved.modality != MassSpecSession.modality:
            print(
                f"error: saved session {args.saved_session!r} is a {saved.modality!r} "
                f"session; `viz massspec` opens mass-spec sessions only",
                file=sys.stderr,
            )
            return 2
        try:
            session = session_from_saved(saved)
        except ValueError as exc:
            print(f"error opening saved session: {exc}", file=sys.stderr)
            return 1
    else:
        if not acquisitions and not experiments:
            print(
                "error: pass --saved-session <slug>, or at least one --acquisition DIR "
                "or --experiment DIR",
                file=sys.stderr,
            )
            return 2
        try:
            session = MassSpecSession.open(
                sources=[{"path": str(p), "kind": "experiment"} for p in experiments]
                + [{"path": str(p), "kind": "acquisition"} for p in acquisitions],
                label=args.label,
            )
        except ValueError as exc:
            print(f"error opening session: {exc}", file=sys.stderr)
            return 1

    return _serve(
        args,
        session,
        title="massspec",
        details=[
            ("runs", ", ".join(a.label for a in session.acquisitions) or "none"),
            ("searched", str(sum(bool(a.links) for a in session.acquisitions))),
        ],
        default_entry="massspec",
    )


def cmd_viz_transcriptome(args: argparse.Namespace) -> int:
    """Handler for ``viz transcriptome``: a saved session, or the runs given."""
    from constellation.viz.modalities.transcriptome.session import (
        TranscriptomeSession,
        session_from_saved,
    )
    from constellation.viz.explore.budget import BUDGET, parse_size
    from constellation.viz.sessions import read_saved

    try:
        budget = getattr(args, "memory_budget", None)  # absent: keep the default
        if budget is not None:
            BUDGET.set_limit(parse_size(budget))
    except ValueError as exc:
        print(f"error: --memory-budget: {exc}", file=sys.stderr)
        return 2
    runs = list(args.run or [])
    if args.saved_session is not None:
        if runs:
            print("error: --saved-session is mutually exclusive with --run", file=sys.stderr)
            return 2
        try:
            saved = read_saved(args.saved_session)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if saved.modality != TranscriptomeSession.modality:
            print(
                f"error: saved session {args.saved_session!r} is a {saved.modality!r} "
                f"session; `viz transcriptome` opens transcriptome sessions only",
                file=sys.stderr,
            )
            return 2
        try:
            session = session_from_saved(saved)
        except ValueError as exc:
            print(f"error opening saved session: {exc}", file=sys.stderr)
            return 1
    else:
        if not runs:
            print("error: pass --saved-session <slug>, or at least one --run DIR", file=sys.stderr)
            return 2
        demux = str(args.demux_dir) if args.demux_dir else None
        try:
            session = TranscriptomeSession.open(
                sources=[{"path": str(p), "demux_dir": demux} for p in runs],
                label=args.label,
            )
        except ValueError as exc:
            print(f"error opening session: {exc}", file=sys.stderr)
            return 1

    return _serve(
        args,
        session,
        title="transcriptome",
        details=[
            ("runs", ", ".join(r.label for r in session.runs) or "none"),
            (
                "clusters",
                ", ".join(f"{r.info.get('n_clusters', 0):,}" for r in session.runs) or "0",
            ),
        ],
        default_entry="transcriptome",
    )


def _open_browser_when_ready(host: str, port: int, url: str) -> None:
    """Open the URL in the user's browser once the server is listening.

    Polls the bind state on a background thread (one TCP connect per
    50ms, up to ~10s) and calls `webbrowser.open` exactly once when the
    handshake succeeds. Non-fatal: any failure is swallowed and the
    URL is left for the user to copy from the startup banner.
    """
    import socket
    import threading
    import time
    import webbrowser

    def _wait_then_open() -> None:
        deadline = time.monotonic() + 10.0
        connect_host = host if host != "0.0.0.0" else "127.0.0.1"
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((connect_host, port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            return
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001 — non-fatal
            pass

    threading.Thread(target=_wait_then_open, daemon=True).start()


def cmd_viz_install_frontend(args: argparse.Namespace) -> int:
    """Handler for ``constellation viz install-frontend``.

    Dispatches between the local-tarball path (``--from PATH``) and the
    URL-fetch path (default — uses ``constellation.__version__``, or
    ``--version X.Y.Z`` for an explicit pin). When ``--entry`` is omitted
    the handler installs every entry present in the bundle (today: both
    ``genome`` and ``dashboard``); explicit ``--entry NAME [NAME ...]``
    narrows the install. Lazy-imports ``constellation.viz.install`` so
    the top-level CLI doesn't pay for the import on unrelated
    subcommands. Surfaces ``InstallError`` messages verbatim — they're
    already formatted for the user.
    """
    from constellation.viz.install import (
        InstallError,
        install_frontend_from_tarball,
        install_frontend_from_url,
        list_tarball_entries,
    )

    # Resolve the entry list before dispatching. For --from we can
    # introspect the tarball directly; for the URL path we trust the
    # release contract (current tarballs ship genome + dashboard).
    # Future-proof the URL fallback by deferring the discovery to the
    # downloaded tarball: install_frontend_from_url caches the file
    # under ~/.cache/, so the first call materializes it and a follow-
    # up call from the same cache uses the local tarball discovery
    # path. For v1 simplicity, fall back to a hardcoded list when --version
    # is in play and the user didn't say otherwise.
    requested_entries: list[str] | None = args.entry  # None when omitted

    try:
        if args.from_path is not None:
            entries = (
                requested_entries
                if requested_entries is not None
                else list_tarball_entries(args.from_path)
            )
            results = [
                install_frontend_from_tarball(
                    local_path=args.from_path,
                    entry=entry,
                    force=args.force,
                    verify=not args.no_verify,
                )
                for entry in entries
            ]
        else:
            import constellation as _constellation

            version = args.version or _constellation.__version__
            # No introspection available without downloading first; the
            # release tarballs ship every entry the source tree knows
            # about, so use that as the source of truth.
            from constellation.viz.frontend.build import known_entries

            entries = (
                requested_entries
                if requested_entries is not None
                else known_entries()
            )
            results = []
            for entry in entries:
                kwargs: dict[str, object] = {
                    "version": version,
                    "entry": entry,
                    "force": args.force,
                    "verify": not args.no_verify,
                    "cache_dir": args.cache_dir,
                }
                if args.repo is not None:
                    kwargs["github_owner_repo"] = args.repo
                results.append(install_frontend_from_url(**kwargs))  # type: ignore[arg-type]
    except InstallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for result in results:
        version = result.bundle_metadata.get("constellation_version") or "unknown"
        print(
            f"installed constellation viz frontend ({result.entry}, "
            f"version {version}) at {result.dest_dir}"
        )
    return 0


def _free_port(host: str) -> int:
    """Bind a temporary socket to discover an available port. The
    returned number is reused immediately by uvicorn — there's a tiny
    race window in theory but it's practically irrelevant for a
    localhost dev tool."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]
