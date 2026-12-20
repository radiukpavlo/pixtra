"""Absolute wall-clock bounds for blocking operations (launcher V3/V4; reviews FRESH1 finding 2, FIXCHECK1 4). Stdlib.

``call_within`` runs one blocking operation (an SDK launch, context exit, spawn, collect or stop; an HTTP
connection, TLS handshake or header parse) in a daemon worker thread, and the caller waits for it only until an
ABSOLUTE deadline. Its admission and result rules (V4-4):
  * an already expired deadline refuses BEFORE any worker starts (``NotStarted``: no effect);
  * the worker checks the deadline again at its effect entry, just before calling the operation; a worker that
    starts too late refuses the same way (``NotStarted``) and never calls it;
  * the worker stamps its completion time; a result (or exception) whose completion is after the deadline is NOT
    accepted (``LateCompletion``): the effect happened, the result is discarded, the late completion is tracked;
  * at the deadline the cancel hook runs (for HTTP it shuts the socket down) and the still-running worker is
    ABANDONED (``Abandoned``); an interrupt of the caller's wait also abandons a running worker (then re-raised).
Every abandoned or late operation is appended to the caller's ``unresolved`` list as ``<op>:abandoned`` or
``<op>:late``. The helper bounds the caller's WAIT; it cannot end the abandoned operation itself, so the caller must
treat each unresolved entry as a live liability (V4-2).

``read_within`` reads a response body in bounded partial reads: each ``read1`` performs at most one receive, the
socket timeout is set to the time left before each one, and the deadline is checked between receives. A peer that
trickles bytes cannot extend the transfer past the deadline, and the byte limit still applies.
"""
from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any

from cxr_audit.cloud.rehearsal_terms import RehearsalRefusal

POLL_S = 0.05            # the caller's wait slice: a deadline is noticed within this much of passing
CHUNK = 65536


class NotStarted(TimeoutError):
    """The deadline had passed before the operation was called: no effect was started."""


class Abandoned(TimeoutError):
    """The operation was still running at the deadline: the worker was abandoned, its effect is unknown."""


class LateCompletion(TimeoutError):
    """The operation completed after the deadline: its effect happened, its result was not accepted."""


def call_within(fn: Callable[[], Any], *, deadline: float, clock: Callable[[], float] = time.monotonic,
                cancel: Callable[[], None] | None = None, unresolved: list | None = None,
                op: str = "operation") -> Any:
    """``fn()`` with an absolute deadline in ``clock`` seconds, under the admission and result rules above."""
    if deadline - clock() <= 0:
        raise NotStarted("the deadline had passed before the operation started")
    box: dict[str, Any] = {}
    done = threading.Event()

    def work() -> None:
        try:
            if deadline - clock() <= 0:
                box["error"] = NotStarted("the deadline had passed at the operation's effect entry")
                return
            box["called"] = True
            try:
                box["value"] = fn()
            except BaseException as exc:  # noqa: BLE001 -- handed to the caller unchanged, below
                box["error"] = exc
            box["finished"] = clock()
        finally:
            done.set()

    def note(state: str) -> None:
        if unresolved is not None:
            unresolved.append(f"{op}:{state}")

    try:  # the start is inside: an interrupt at any point after it begins abandons a worker that is not done
        threading.Thread(target=work, name=f"cxr-bounded-{op}", daemon=True).start()
        while not done.is_set():
            left = deadline - clock()
            if left <= 0:
                break
            done.wait(min(left, POLL_S))
    except KeyboardInterrupt:
        if not done.is_set():
            note("abandoned")
            if cancel is not None:
                with contextlib.suppress(Exception):
                    cancel()
        raise
    if not done.is_set():
        note("abandoned")
        if cancel is not None:
            with contextlib.suppress(Exception):
                cancel()
        raise Abandoned("the operation passed its absolute deadline and was abandoned")
    if box.get("called") and box.get("finished", deadline) > deadline:
        note("late")
        raise LateCompletion("the operation completed after its absolute deadline; its result is not accepted")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def read_within(read1: Callable[[int], Any], *, deadline: float, limit: int,
                set_timeout: Callable[[float], None], clock: Callable[[], float] = time.monotonic) -> bytes:
    """A body of at most ``limit`` bytes by bounded partial reads, with the deadline checked between receives."""
    chunks: list[bytes] = []
    total = 0
    while True:
        left = deadline - clock()
        if left <= 0:
            raise TimeoutError("the transfer passed its absolute deadline")
        want = min(CHUNK, limit - total + 1)
        set_timeout(left)
        piece = read1(want)
        if type(piece) is not bytes or len(piece) > want:
            raise RehearsalRefusal("http_read", "the transport returned an unexpected read")
        if not piece:
            return b"".join(chunks)
        total += len(piece)
        if total > limit:
            raise RehearsalRefusal("blob_over_limit", "the body exceeds the declared blob limit")
        chunks.append(piece)
