"""Two-fit rehearsal output containment (CR-R1 generated controls, corrected under F-A..F-D and G-1..G-5): a pure,
default-deny filter over raw output bytes and a closed safe-output channel. Nothing here is wired to a process, pipe,
SDK or journal.

Rulings: CR-R1 of ``requests/20261026-0614_Codex_integrator_to_Stream2_IA0709143_APPROVE_RT_CR_LG_V2_DISPOSITION.md``
and the source review ``reviews/20261026_f08297b_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`` (F-A to F-D,
G-1 to G-5) with ``requests/20261026-0717_Codex_integrator_to_Stream2_F08297B_CHANGES_RT_CR_LG_V3_DISPOSITION.md``.
The rehearsal stays NOT_LAUNCHED.

* **Default deny.** :class:`Containment` receives raw byte chunks tagged with a known local source. No raw byte is
  returned for a public sink. The only bytes it keeps are complete lines that the genuine
  :func:`~cxr_audit.cloud.rehearsal_frame.parse_marker_line` accepts for this run and fit, kept byte for byte and never
  rewritten. There is no switch that replaces that predicate. Everything else is dropped and counted.
* **The first incident holds, and holding stops retention (F-A).** A tripwire hit, an unknown source, a rejected input
  type or the marker-retention limit moves the state to ``HELD`` at once: the rest of that chunk and every later chunk
  are only counted as discarded, and no line is parsed or kept any more. A filter fault moves it to ``FAILED`` in the
  same way. Both are sticky through ``close`` and later calls. Lines kept before the hold remain diagnostic only: the
  record says ``complete: false``, and it is never a successful capture.
* **Finite work per step (F-B).** A chunk is never copied, decoded or appended whole. It is processed in windows of at
  most ``WINDOW_BYTES`` through a memoryview; the tripwire scans each window with at most ``CARRY_BYTES`` of the
  previous one; a line buffer is checked for room before anything is appended, so it never exceeds
  ``MARKER_LINE_MAX``. After a hold, a failure or ``close`` nothing is scanned or decoded at all.
* **The tripwire is secondary and not exhaustive.** Known secret shapes (Modal token prefixes and headers, OAuth
  fields, presigned-URL signatures) are looked for in each carry-plus-window span, raw and in three one-level decoded
  views: percent-decoding, JSON ``\\u00XX`` unescaping, and base64 (standard alphabet ``A-Z a-z 0-9 + /``, runs of 16
  or more characters, each run decoded at its four 4-character alignments). A shape split across more than
  ``CARRY_BYTES`` plus one window, another encoding, or a nested encoding is not recognized; default deny, not the
  tripwire, is the protection. A hit records fixed metadata only: family, source and window index.
* **One owner (G-1).** One thread owns an instance: the thread that constructs it is the only one that may call
  ``feed`` and ``close``; any other thread is refused (``containment_owner``) without touching state. Readers that
  drain pipes must hand chunks to that owner through bounded queues; that process layer is a later increment.
* **Exact input types first (G-2).** ``type(source) is str`` and ``type(chunk) in (bytes, bytearray)`` are checked
  before any method of either is used; a subclass or another type holds as ``rejected_input`` under the fixed source
  name ``unknown``, and nothing from the object enters a count, an incident or a message.
* **Limits of the claims (G-3, G-4).** ``MARKER_RETENTION_MAX`` bounds kept marker bytes. It is not the per-attempt
  ``G_cap`` (``OUTPUT_CAP``) or ``F_cap`` of the envelope, and kept or counted local bytes are not a measurement of
  provider output or of a stream's completeness under ``G_cap``. The component does no blocking I/O and does finite
  work and retention per call under this contract; it does not drain an operating-system pipe, prove a watchdog, or
  guarantee that a writer can never block. Its regular-exception boundary catches ``Exception``; no Python function
  recovers from every resource exhaustion or asynchronous termination.
* **Kept markers are observations, not public output (G-5).** A kept marker line is evidence that a line had the
  marker's exact shape, never an authenticated provider ID, and never automatically safe to show. The contained-stream
  record is a new, separate record; it is not journal STREAM evidence. Only :func:`public_line` renders public output.
* **The public channel.** :func:`public_line` renders one registered event with exactly its fields: provider IDs in
  the observed S04 shapes (engineering syntax checks, not authentication of origin), a reason from the closed
  ``REASONS`` registry, or a bounded integer. SDK text is never an input.

This module reads no file, environment variable or clock and imports no cloud client.
"""
from __future__ import annotations

import base64
import binascii
import re
import threading
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_frame import MARKER_LINE_MAX, parse_marker_line
from cxr_audit.cloud.rehearsal_terms import (
    RehearsalRefusal,
    check_run_fit,
    refuse_unless,
)

CONTAINED_SCHEMA = "cxr_audit.rehearsal_contained_stream/1"
SOURCES = ("stdout", "stderr", "child_stdout", "child_stderr", "native")
STATES = ("OPEN", "HELD", "FAILED", "CLOSED")
WINDOW_BYTES = 4096                  # engineering bounds, not protocol values
CARRY_BYTES = 512
MARKER_RETENTION_MAX = 64 * 2**10    # kept marker bytes; not G_cap (OUTPUT_CAP) and not F_cap
FAMILIES: Mapping[str, re.Pattern[bytes]] = MappingProxyType({
    "modal_token": re.compile(rb"(?<![A-Za-z0-9])(?:ak|as)-[A-Za-z0-9]{8,}"),
    "modal_header": re.compile(rb"(?i)x-modal-(?:token|oauth)"),
    "oauth_field": re.compile(rb"(?i)oauth_(?:refresh_token|client_secret|client_id)"),
    "presigned_url": re.compile(rb"(?i)x-amz-(?:signature|credential)|[?&](?:signature|sig)="),
})
HOLD_FAMILIES = ("unknown_source", "rejected_input", "retention_limit", "filter_failed")
_BASE64_RUN = re.compile(rb"[A-Za-z0-9+/]{16,}")
_JSON_ESCAPE = re.compile(rb"\\u00([0-9a-fA-F]{2})")
_PREDICATE = parse_marker_line       # bound at import: the genuine marker predicate always runs
_FAULT_HOOK = None                   # generated controls only: called after the predicate accepts; it can only raise


def _views(data: bytes) -> list[bytes]:
    """``data`` (at most CARRY_BYTES + WINDOW_BYTES) and its one-level percent, JSON and base64 views."""
    views = [data, urllib.parse.unquote_to_bytes(data), _JSON_ESCAPE.sub(lambda m: bytes([int(m.group(1), 16)]), data)]
    for run in _BASE64_RUN.findall(data):
        for shift in range(4):
            part = run[shift:]
            part = part[: len(part) - len(part) % 4]
            if len(part) >= 16:
                try:
                    views.append(base64.b64decode(part, validate=True))
                except (binascii.Error, ValueError):
                    pass
    return views


def tripwire(data: bytes) -> tuple[str, ...]:
    """The secret families found in ``data`` or one of its views; never the matching bytes. ``data`` must already be
    bounded by the caller (Containment passes at most one carry plus one window)."""
    views = _views(data)
    return tuple(family for family, pattern in FAMILIES.items() if any(pattern.search(view) for view in views))


@dataclass(frozen=True)
class ContainedStream:
    """The kept marker lines (exact observed bytes, as text), the counts and the incidents. ``complete`` is true only
    when the stream closed with no hold, failure or retention limit; otherwise the lines are diagnostic only."""
    run_id: str
    fit: str
    state: str
    lines: tuple[str, ...]
    counts: Mapping[str, int]
    incidents: tuple[Mapping[str, Any], ...]

    @property
    def hold(self) -> bool:
        return self.state in ("HELD", "FAILED")

    @property
    def complete(self) -> bool:
        return self.state == "CLOSED"

    def record(self) -> dict:
        return {"schema": CONTAINED_SCHEMA, "run_id": self.run_id, "fit": self.fit, "state": self.state,
                "hold": self.hold, "complete": self.complete,
                "evidence": "contained_markers" if self.complete else "diagnostic_only",
                "lines": list(self.lines), "counts": dict(self.counts),
                "incidents": [dict(item) for item in self.incidents]}


class Containment:
    """One attempt's default-deny filter, owned by the thread that constructs it."""

    def __init__(self, run_id: str, fit: str) -> None:
        check_run_fit(run_id, fit)
        self.run_id, self.fit = run_id, fit
        self._owner = threading.get_ident()
        self.state = "OPEN"
        self._lines: list[str] = []
        self._buffers = {source: bytearray() for source in SOURCES}
        self._skipping = dict.fromkeys(SOURCES, False)
        self._carry = {source: b"" for source in SOURCES}
        self._windows = dict.fromkeys(SOURCES, 0)
        self._incidents: list[dict] = []
        self.counts = {"local_raw_bytes": 0, "kept_bytes": 0, "dropped_lines": 0, "dropped_long_line_bytes": 0,
                       "dropped_partial_bytes": 0, "discarded_bytes": 0, "rejected_inputs": 0}

    def _own(self) -> None:
        refuse_unless(threading.get_ident() == self._owner, "containment_owner",
                      "only the owning thread may feed or close this containment")

    def _hold(self, family: str, source: str, window: int, state: str = "HELD") -> None:
        self.state = state
        self._incidents.append({"family": family, "source": source, "window": window})
        for name in SOURCES:
            self._buffers[name].clear()

    def feed(self, source: Any, chunk: Any) -> None:
        """Take one raw chunk from the owning thread. Never raises for its input; holds instead."""
        self._own()
        # Identity only: tuple membership would call a metaclass __eq__ (B-1).
        if type(source) is not str or (type(chunk) is not bytes and type(chunk) is not bytearray):
            self.counts["rejected_inputs"] += 1
            if self.state == "OPEN":
                self._hold("rejected_input", "unknown", -1)
            return
        size = len(chunk)
        self.counts["local_raw_bytes"] += size
        if source not in SOURCES:
            if self.state == "OPEN":
                self._hold("unknown_source", "unknown", -1)
            self.counts["discarded_bytes"] += size
            return
        view = memoryview(chunk)
        start = 0
        try:
            while start < size and self.state == "OPEN":
                end = min(start + WINDOW_BYTES, size)
                self._window(source, bytes(view[start:end]))
                start = end
        except Exception:  # noqa: BLE001 - a filter fault fails closed; its text is never kept
            self._hold("filter_failed", source, self._windows[source], state="FAILED")
        finally:
            view.release()
        self.counts["discarded_bytes"] += size - start

    def _window(self, source: str, data: bytes) -> None:
        index = self._windows[source]
        self._windows[source] = index + 1
        families = tripwire(self._carry[source] + data)
        if families:
            for family in families:
                self._incidents.append({"family": family, "source": source, "window": index})
            self.state = "HELD"
            for name in SOURCES:
                self._buffers[name].clear()
            self.counts["discarded_bytes"] += len(data)
            return
        self._carry[source] = data[-CARRY_BYTES:]
        buffer, offset = self._buffers[source], 0
        while self.state == "OPEN":
            newline = data.find(b"\n", offset)
            end = len(data) if newline < 0 else newline
            piece_length = end - offset
            if self._skipping[source]:
                self.counts["dropped_long_line_bytes"] += piece_length + (0 if newline < 0 else 1)
            elif len(buffer) + piece_length > MARKER_LINE_MAX:            # checked before anything is appended
                self.counts["dropped_long_line_bytes"] += len(buffer) + piece_length + (0 if newline < 0 else 1)
                buffer.clear()
                self._skipping[source] = newline < 0
            else:
                buffer.extend(data[offset:end])
                if newline >= 0:
                    line = bytes(buffer)
                    buffer.clear()
                    self._line(source, index, line)
                    if self.state != "OPEN":                   # a hold inside the window: the rest is discarded
                        self.counts["discarded_bytes"] += len(data) - newline - 1
                        return
            if newline < 0:
                return
            self._skipping[source] = False
            offset = newline + 1

    def _line(self, source: str, window: int, line: bytes) -> None:
        try:
            text = line.decode("utf-8")
            _PREDICATE(text, run_id=self.run_id, fit=self.fit)
        except (UnicodeDecodeError, RehearsalRefusal):
            self.counts["dropped_lines"] += 1
            return
        if _FAULT_HOOK is not None:
            _FAULT_HOOK()
        if self.counts["kept_bytes"] + len(line) + 1 > MARKER_RETENTION_MAX:
            self.counts["dropped_lines"] += 1
            self._hold("retention_limit", source, window)
            return
        self.counts["kept_bytes"] += len(line) + 1
        self._lines.append(text)

    def close(self) -> ContainedStream:
        """End of input from the owning thread. An open stream becomes CLOSED (an unterminated partial line is dropped
        and counted); HELD and FAILED stay as they are. Later chunks are only discarded."""
        self._own()
        if self.state == "OPEN":
            for source in SOURCES:
                self.counts["dropped_partial_bytes"] += len(self._buffers[source])
                self._buffers[source].clear()
            self.state = "CLOSED"
        return ContainedStream(self.run_id, self.fit, self.state, tuple(self._lines),
                               MappingProxyType(dict(self.counts)),
                               tuple(MappingProxyType(dict(item)) for item in self._incidents))


# ---- the safe-output channel: a closed registry of structured events and reasons ----

_BASE62_22 = r"[A-Za-z0-9]{22}"
_ULID = r"[0-9A-HJKMNP-TV-Z]{26}"                  # the observed S04 shape of task and call IDs, not a provider term
ID_GRAMMARS: Mapping[str, re.Pattern[str]] = MappingProxyType({
    "app_id": re.compile(rf"ap-{_BASE62_22}"),
    "image_id": re.compile(rf"im-{_BASE62_22}"),
    "task_id": re.compile(rf"ta-{_ULID}"),
    "function_call_id": re.compile(rf"fc-{_ULID}"),
})
REASONS = frozenset({                              # reviewed membership; a shape-valid unlisted code is refused
    "authority_unavailable", "expected_authority_unavailable", "credential_override_present", "workspace_mismatch",
    "environment_mismatch", "runtime_self_check_failed", "release_mismatch", "l1_uncertain", "ack_uncertain",
    "ledger_loss_detected", "ledger_retired", "containment_held", "containment_failed", "envelope_breach",
    "deadline_passed", "cloud_route_disabled", "stop_unconfirmed",
})
EVENTS: Mapping[str, frozenset[str]] = MappingProxyType({
    "workspace_ok": frozenset(),
    "workspace_mismatch": frozenset(),
    "app_created": frozenset({"app_id"}),
    "attempt_observed": frozenset({"task_id"}),
    "call_submitted": frozenset({"function_call_id"}),
    "image_resolved": frozenset({"image_id"}),
    "app_stopped": frozenset({"app_id"}),
    "refused": frozenset({"reason"}),
    "contained": frozenset({"kept_lines", "dropped_lines", "incidents"}),
})
PUBLIC_PREFIX = "CXR_REHEARSAL_PUBLIC "


def public_line(event: Any, **fields: Any) -> str:
    """One public line for a registered event with exactly its fields, each in its closed set or finite grammar."""
    refuse_unless(type(event) is str and event in EVENTS, "public_event_invalid", "not a registered public event")
    refuse_unless(set(fields) == EVENTS[event], "public_event_invalid", "the event lacks or adds a field")
    parts = [PUBLIC_PREFIX + event]
    for name in sorted(fields):
        value = fields[name]
        if name in ID_GRAMMARS:
            ok = type(value) is str and ID_GRAMMARS[name].fullmatch(value) is not None
        elif name == "reason":
            ok = type(value) is str and value in REASONS
        else:
            ok = type(value) is int and 0 <= value <= 10**9
        refuse_unless(ok, "public_field_invalid", f"{name} is not an allowed value")
        parts.append(f"{name}={value}")
    return " ".join(parts)


__all__ = [
    "CARRY_BYTES",
    "CONTAINED_SCHEMA",
    "EVENTS",
    "FAMILIES",
    "HOLD_FAMILIES",
    "ID_GRAMMARS",
    "MARKER_RETENTION_MAX",
    "PUBLIC_PREFIX",
    "REASONS",
    "SOURCES",
    "STATES",
    "WINDOW_BYTES",
    "ContainedStream",
    "Containment",
    "public_line",
    "tripwire",
]
