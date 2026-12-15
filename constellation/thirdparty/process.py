"""Child processes stopped with their parent: one session each, stop
signals passed on, whatever they leave behind reaped.

A tool run as a subprocess in a session of its own (so that it and
anything it starts form one process group that can be stopped as a unit)
does not receive what is sent to its parent: not the terminal's Ctrl-C,
not a ``kill`` of the parent, not a signal to the parent's process group.
This module is how every such subprocess of Constellation's is started
and stopped (:mod:`.jvm`'s jars, :mod:`.mmseqs2_run`'s mmseqs):

- :func:`launch` starts one in its own session and registers it;
  :func:`retire` stops what is left of its group and reaps it (call it in
  a ``finally``); :func:`supervised` brackets one run, from before the
  process starts until its cleanup is done.
- While a run is supervised from the main thread, SIGTERM and SIGHUP
  (``kill``, ``timeout``, a batch system cancelling a job, a closed
  terminal) stop every registered process's group, give runs in other
  threads time to clean up, and unwind the main thread with
  ``SystemExit(128 + signal)`` (:func:`cancellation_scope`). By default
  they would end Python at once with no ``finally``, leaving the child
  running. A child still running ``_STOP_GRACE_S`` after the request
  (one that ignores SIGTERM) has its group killed by the thread waiting
  on it in :func:`wait_for_exit`, so a worker thread is never left
  blocked on a child that will not stop. Code that runs children in worker threads enters the scope
  in the main thread around the whole fan-out, and calls
  :func:`request_stop` when it catches a ``KeyboardInterrupt``.
- SIGKILL of the parent cannot be intercepted; the children run on.

The mechanism was written for the JVM (:mod:`.jvm`'s module docstring,
"Being cancelled", has the measurements that motivated it) and moved here
unchanged when mmseqs needed it (2026-12-10).
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time
from collections.abc import Iterator, Sequence

__all__ = [
    "cancellation_requested",
    "cancellation_scope",
    "launch",
    "reap_process_group",
    "request_stop",
    "retire",
    "supervised",
    "wait_for_exit",
]


# Child processes currently running, by pid (which is also their process-group id).
# Read by the signal handler, which runs in the main thread between
# bytecodes; plain dict operations, so no lock (a lock held by the main
# thread when the signal arrived would deadlock the handler).
_LIVE: dict[int, subprocess.Popen] = {}
#: Signals that mean "stop", beyond SIGINT (which Python already turns
#: into KeyboardInterrupt).
_CANCEL_SIGNALS: tuple[int, ...] = tuple(
    getattr(signal, name) for name in ("SIGTERM", "SIGHUP") if hasattr(signal, name)
)
_PREVIOUS_HANDLERS: dict[int, object] = {}
# One token per run_jar / capture_jar call in progress, (thread id, tag),
# from before its JVM starts until its cleanup has finished.
_RUNS: set[tuple[int, object]] = set()
#: How long a stop request waits for runs in other threads to finish
#: cleaning up before the main thread unwinds: the SIGTERM-then-SIGKILL
#: grace of :func:`reap_process_group`, twice over, and some slack.
_CANCEL_WAIT_S = 15.0
#: How long a child may take to stop after a stop request before the
#: thread waiting on it kills its group (:func:`_wait_for_exit`); the
#: grace :func:`reap_process_group` gives too.
_STOP_GRACE_S = 5.0
#: How often :func:`_wait_for_exit` looks at its child and at a stop request.
_WAIT_POLL_S = 0.05
_scope_depth = 0
_cancelled: int | None = None  # the signal that asked us to stop, once one has
_stop_requested_at: float | None = None  # time.monotonic() of that request
_main_is_launching = False


def request_stop(signum: int = signal.SIGINT) -> None:
    """Ask every running JVM to stop, as a SIGTERM to this process would.

    For code running JVMs in worker threads that is stopped some other
    way than the signals :func:`cancellation_scope` handles: Ctrl-C
    reaches only the main thread (as ``KeyboardInterrupt``), and the
    JVMs, each in a session of its own, never see it. Afterwards the
    threads see their JVMs exit, :func:`cancellation_requested` returns
    ``signum``, and no JVM is started until the outermost scope is
    entered again.
    """
    global _cancelled, _stop_requested_at
    _cancelled = signum
    _stop_requested_at = time.monotonic()
    for proc in list(_LIVE.values()):
        _signal_group(proc.pid, signal.SIGTERM)


def _on_cancel_signal(signum: int, frame: object) -> None:
    """Pass a stop request on to every running JVM, then unwind."""
    global _cancelled
    request_stop(signum)
    previous = _PREVIOUS_HANDLERS.get(signum)
    if callable(previous):
        # The application had its own handler: it decides what happens
        # next. If it returns, the program carries on, so later launches
        # must not be refused.
        _cancelled = None
        previous(signum, frame)
        return
    # Runs in other threads now see their JVM exit and clean up after it
    # (stop its helpers, remove its temp directory). Let them finish
    # before unwinding this thread. It is not safe to leave that to
    # interpreter shutdown: if the exception below lands while the main
    # thread is inside Thread.join(), CPython 3.12 marks that thread as
    # finished (its bpo-45274 workaround releases a lock the running
    # thread still holds), stops waiting for it, and the process exits
    # with the cleanup half done.
    me = threading.get_ident()
    deadline = time.monotonic() + _CANCEL_WAIT_S
    while time.monotonic() < deadline and any(
        owner != me for owner, _tag in list(_RUNS)
    ):
        time.sleep(0.02)
    if _main_is_launching:
        # The main thread is between starting a JVM and registering it.
        # Raising here could lose track of that process; _launch raises
        # as soon as it is registered.
        return
    raise SystemExit(128 + signum)


def cancellation_requested() -> int | None:
    """The signal that asked running JVMs to stop, or ``None``.

    For code running a JVM in a worker thread: a JVM that exits because
    the run was cancelled looks, from that thread, like one that failed;
    this tells the two apart. Reset when the outermost
    :func:`cancellation_scope` is entered.
    """
    return _cancelled


@contextlib.contextmanager
def cancellation_scope() -> Iterator[None]:
    """While active, SIGTERM and SIGHUP stop the running JVMs instead of
    orphaning them (module docstring, "Being cancelled").

    Re-entrant. Effective only when entered from the main thread, the
    only place signal handlers can be set; entered elsewhere it does
    nothing. The previous handlers are restored on exit, so the scope
    costs nothing outside it.
    """
    global _scope_depth, _cancelled, _stop_requested_at
    active = (
        os.name == "posix" and threading.current_thread() is threading.main_thread()
    )
    if active:
        if _scope_depth == 0:
            _cancelled = None
            _stop_requested_at = None
            for sig in _CANCEL_SIGNALS:
                previous = signal.getsignal(sig)
                if previous is signal.SIG_IGN or previous is None:
                    continue  # ignored on purpose (nohup), or not ours to replace
                _PREVIOUS_HANDLERS[sig] = previous
                signal.signal(sig, _on_cancel_signal)
        _scope_depth += 1
    try:
        yield
    finally:
        if active:
            _scope_depth -= 1
            if _scope_depth == 0:
                for sig, previous in _PREVIOUS_HANDLERS.items():
                    signal.signal(sig, previous)  # type: ignore[arg-type]
                _PREVIOUS_HANDLERS.clear()


@contextlib.contextmanager
def _supervised() -> Iterator[None]:
    """One run, from before its JVM starts until its cleanup is done:
    inside a :func:`cancellation_scope`, and counted in ``_RUNS`` so a
    stop request can wait for it."""
    token = (threading.get_ident(), object())
    with cancellation_scope():
        _RUNS.add(token)
        try:
            yield
        finally:
            _RUNS.discard(token)


def _launch(argv: Sequence[str], **popen_kwargs: object) -> subprocess.Popen:
    """Start a JVM in its own session and register it as running.

    Its own session, so the JVM and anything it spawns form a process
    group that can be stopped as a unit. Registered, so a stop request
    reaches it. Pair with :func:`_retire`.
    """
    global _main_is_launching
    in_main = threading.current_thread() is threading.main_thread()
    if in_main:
        _main_is_launching = True
    try:
        proc = subprocess.Popen(argv, start_new_session=True, **popen_kwargs)  # type: ignore[call-overload]
        _LIVE[proc.pid] = proc
    finally:
        if in_main:
            _main_is_launching = False
    if _cancelled is not None:
        # A stop request arrived before this process was in the registry,
        # so the handler did not reach it. Stop it here.
        _retire(proc)
        raise SystemExit(128 + _cancelled)
    return proc


def _retire(proc: subprocess.Popen) -> int:
    """Stop what is left of ``proc``'s group, reap it, and forget it."""
    try:
        return reap_process_group(proc)
    finally:
        _LIVE.pop(proc.pid, None)


def _signal_group(pgid: int, sig: int) -> bool:
    """Send ``sig`` to process group ``pgid``; ``False`` if it has no members."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _stop_overdue() -> bool:
    """A stop was requested and its grace has passed."""
    at = _stop_requested_at
    return (
        _cancelled is not None
        and at is not None
        and time.monotonic() - at >= _STOP_GRACE_S
    )


def _wait_for_exit(proc: subprocess.Popen) -> None:
    """Block until ``proc`` has exited, without reaping it where possible.

    An exited-but-unreaped process still owns its pid, so the process
    group it leads can be signalled with no chance of the id having been
    reused. :func:`reap_process_group` does the reaping.

    A stop request sends the group SIGTERM once (:func:`request_stop`).
    If ``proc`` is still running ``_STOP_GRACE_S`` later, its group is
    killed here: the waiting thread is the only one that can, since it
    alone knows the pid is still ``proc``'s (review of PR3.0,
    2026-12-10: a worker thread waited on a child that ignored SIGTERM
    for ever, past its parent's exit).
    """
    killed = False
    if os.name == "posix" and hasattr(os, "waitid"):
        flags = os.WEXITED | os.WNOWAIT | os.WNOHANG
        while os.waitid(os.P_PID, proc.pid, flags) is None:
            if not killed and _stop_overdue():
                _signal_group(proc.pid, signal.SIGKILL)
                killed = True
            time.sleep(_WAIT_POLL_S)
    else:  # Windows, and Pythons whose platform lacks waitid
        while True:
            try:
                proc.wait(timeout=_WAIT_POLL_S)
                return
            except subprocess.TimeoutExpired:
                if not killed and _stop_overdue():
                    proc.kill()
                    killed = True


def reap_process_group(proc: subprocess.Popen, *, grace_s: float = 5.0) -> int:
    """Stop everything in the process group ``proc`` leads; return its exit status.

    ``proc`` must have been started with ``start_new_session=True``, so
    that its pid is the id of a group holding it and its descendants and
    nothing else. Call it when ``proc`` has exited (it then only stops
    what ``proc`` left behind, and the status is ``proc``'s own) or to
    abandon a run (it stops ``proc`` too, and the status is the signal).
    SIGTERM first, SIGKILL for whatever is still there after ``grace_s``.
    """
    if os.name != "posix":
        if proc.poll() is None:
            proc.terminate()
        return proc.wait()
    pgid = proc.pid
    _signal_group(pgid, signal.SIGTERM)
    try:
        returncode = proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        _signal_group(pgid, signal.SIGKILL)
        returncode = proc.wait()
    # The leader is reaped; anything still in the group is an orphan.
    deadline = time.monotonic() + grace_s
    while _signal_group(pgid, 0):
        if time.monotonic() >= deadline:
            _signal_group(pgid, signal.SIGKILL)
            break
        time.sleep(0.05)
    return returncode


# Public names for the runners.
supervised = _supervised
launch = _launch
retire = _retire
wait_for_exit = _wait_for_exit
