"""Two-fit rehearsal plan: conditional exact arithmetic and a candidate import trace, never an operation (increment 2a).

Rulings: ``requests/20261025-0119_Codex_integrator_to_Stream2_0109_Q1_Q2_AND_INCREMENT2a_RULINGS.md`` (increment 2a),
R-2 and D-6 to D-9 of ``requests/20261025-0211_Codex_integrator_to_Stream2_bfe0600_SOURCE_AND_r21_PRELAUNCH_RULING.md``,
S-1 of ``requests/20261025-0535_Codex_integrator_to_Stream2_c8bcf23_SOURCE_r22_PRELAUNCH_REQUEST_CHANGES.md``, D-F
(with F-1 to F-6) and D-O of
``requests/20261025-0918_Codex_integrator_to_Stream2_0900_FENCE_DESIGN_FIVE_PATH_CHILD_AND_L2T_RULING.md``, REV3
sections 3 and 6 as amended by REV4, and B4 of the REV4 disposition.

* **Non-operating.** :func:`plan_report` interprets only the bytes it is given. It never appends a ledger row,
  consumes a reservation, creates a journal, J0, an App or a submission, reads an account, credit, bill or provider
  record, or looks anything up. ``launch_authorized`` is always false and the state stays ``NOT_LAUNCHED``. A
  written-provider record stays ``BLOCKED_PROVIDER_TERMS``: a parsed record is not an accepted provider statement, and
  a test fixture never clears the block. A PI M-4 record (REV5 R-b) is reported ``ASSUMED_UNDER_M4`` with its
  authority and limitations: planned bounds under assumptions, never verified provider terms.
* **Conditional arithmetic.** A terms record is read with the accepted reader against its pinned SHA-256, for the
  synthetic rehearsal purpose, and the accepted functions compute each fit's lifecycle, envelope (within the US$2.50
  cap per fit and the 300 seconds) and the USD5 total of the two-fit plan (PI1857 M-6, R-a). Only the
  configured snapshot rate of the pinned ``cloud.yaml`` is available here; the fresh launch-day rate is not, and
  r = max(fresh, configured), so every money figure is the lower end of what a launch would reserve. No term is
  guessed: a missing, unbounded or best-effort term refuses as the accepted reader does.
* **Candidate import trace.** :func:`candidate_import_trace` runs one fixed Linux child that imports the two fixed
  reviewed entries and lists the project source files loaded, with their SHA-256. Its scope is the execution of those
  import entries only: the import machinery and the imported modules' initialization run, but no rehearsal, plan or
  GPU function body and no unexecuted branch is exercised. It is ``CANDIDATE_IMPORT_TRACE_ONLY``: not the production
  allowlist, a signer approval or proof of completeness. Standard-library and dependency modules are excluded and named
  by top-level package. It reads no data and uploads nothing. It is meant to run only inside the approved isolated CPU
  test container.
* **The child's context (B4 of the 1757 ruling).** Without the selector ``CHILD_CONTEXT_KEY`` the child gets exactly
  the four fixed keys and no other environment value is read: the legacy contract, under which the child has no owner
  roots and its libraries fall back to their own defaults. With the selector, which must equal
  ``CHILD_CONTEXT_CONTRACT``, the child also gets the twelve benign root and cache keys ``CHILD_CONTEXT_KEYS`` of one
  owner context, and nothing else. Before any fence work or child, the twelve values must all be present and must be
  the exact derivation of one owner leaf of this process under ``CHILD_CONTEXT_BASES``. Each named directory must be
  this user's, closed to others and reached without a link, and the owner and binding records that the fixed external
  bootstrap wrote before any project import must name this process. The context is checked a second time just before
  the child is handed to the fence; a change refuses. Absent, partial, malformed, foreign, stale or changed context
  refuses ``trace_context_invalid``, ``trace_context_stale`` or ``trace_context_changed``. It never falls back to the
  legacy keys. The four fixed values cannot be replaced by an inherited one. The selector only chooses the branch: it
  authenticates no owner and admits no launch. The ownership is the same-UID logical ownership of the B2 contract, not
  an OS sandbox.
* **The child is bounded while it runs (R-2).** Its stdout and stderr are collected together under one combined
  ``TRACE_OUTPUT_MAX`` budget: no read asks for more than the remaining budget plus one byte, so no more than the
  budget is ever kept. Nothing is drained without a bound and only the owned trace child is ever stopped.
* **One supervision boundary and one absolute deadline (S-1, F-5).** The deadline, ``TRACE_TIMEOUT_S`` from one
  monotonic reading taken before any fence work or child, is passed to every later step. A deadline already within
  ``TRACE_KILL_OBSERVE_S`` of its end once the claim is written refuses before any child. Collection and the child's
  own exit end ``TRACE_KILL_OBSERVE_S`` before it; a stop waits at most the time remaining, never more than
  ``TRACE_KILL_OBSERVE_S``, and a wait begun at or after the deadline only polls once. From the claim on, the claim,
  ``Popen``, the child record, selector construction, registration, collection, the exit observation, the stop, the
  finalization and the end record run inside one boundary: any fault there, an interruption included, still stops the
  owned child once and closes its selector and pipes. Each cleanup step is guarded on its own, each cleanup fault is
  recorded and the remaining cleanup still runs. An exit already observed is never erased, and no cleanup fault turns
  an unknown end into an observed one. An overrun observed at the stop or only after the finalization is recorded,
  and an attempt that overran is refused even when everything else succeeded (D-O).
* **The trace fence (D-F).** Every trace attempt is recorded in the fixed directory ``TRACE_FENCE``, which no
  argument, option or environment variable can change. In the validation container it is on the container-lifetime
  ``/tmp`` tmpfs that pytest, its real-child tests and the runner's later trace interpreter all share, so it outlives
  any one process there. Before ``Popen`` an exclusive claim is written (attempt number, nonce, the fixed entries, the
  argv SHA-256, the SHA-256 of three bound source files, the engineering constants and this process's observation
  domain); after ``Popen`` a child record with the pid; and in the finalization an end record with the bounded facts.
  Records are exact canonical JSON with fixed keys and types (no float: a timeout travels as Python's shortest
  round-trip decimal string), at most ``TRACE_FENCE_RECORD_MAX`` bytes each and ``TRACE_FENCE_TOTAL_MAX`` together.
  Every record operation goes through one descriptor of the checked directory, without following a link or blocking,
  and is bounded on metadata before any body is read. An attempt is released only by an exact, self-consistent end
  record of an observed exit or of a start that never happened; any other state (a claim without an end, an unknown
  end, an invalid, partial, unexpected or contradictory entry, a replaced directory or a different binding) refuses
  every later trace before any child, and :func:`run_plan` checks the same, read-only, before any heavy import. A
  publication fault is recorded and never taken as proof that a record is absent: a published end record is checked
  as it is. Nothing here deletes, renames, rewrites, repairs or backfills a record or adopts a process. The fence lasts
  as long as its container; it is not durable across a reboot or a new container, not a proof of origin or of
  authority, and holds no tamper resistance against another actor of the same user. Across containers the hold is
  kept by the runner, the wrapper and the integrator's allocation of each attempt, not by this code.
* **What a failure keeps.** A child that cannot start, overflows, overruns, cannot be set up, read or finalized, or
  exits nonzero is refused as a :class:`TraceFailure`: ``trace_held`` when its end is unknown or not established in
  the fence, ``trace_fence_invalid`` or ``trace_fence_full`` for a fence that refuses, and ``trace_failed``
  otherwise. Its diagnostics are bounded, read-only facts: the stage, the attempt, the primary fault's type, the pid,
  the exit status (``None`` when unknown), whether the end was observed, the child and end record outcomes, the
  cleanup faults, the observation timeout used, the overrun, the bytes collected and at most ``TRACE_DIAGNOSTIC_MAX``
  bytes of stderr. The primary fault is chained as its cause. An interruption is re-raised as itself, carrying the same
  facts as ``trace_supervision``, with a different primary fault kept as its context. An end that could not be
  observed or established also sets ``TRACE_HOLD`` in this process, and every later trace here refuses ``trace_held``
  at the stage ``held`` before any child.
* **What is assumed.** Process creation (the synchronous ``Popen`` call), scheduling and each bounded wait are assumed
  to return promptly. Nothing here can interrupt them, so ``TRACE_TIMEOUT_S`` is an engineering bound whose overrun
  is recorded, not a proven wall-clock limit. An ``OSError`` raised by ``Popen`` is taken as its own report that no
  child remains (CPython reaps a child whose exec failed before raising it). Any other fault from ``Popen``, an
  interruption included, and an interruption arriving after ``Popen`` returns but before its child is bound, leave
  the creation unknown: the attempt holds with no pid, and nothing is stopped.
"""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import stat
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

from cxr_audit.cloud.rehearsal_app import SOURCE_ALLOWLIST, spec_record
from cxr_audit.cloud.rehearsal_terms import (
    BASIS_M4,
    FIT_USD_CAP,
    FITS,
    M4_NOTE,
    PI_M4_AUTHORITY_PATH,
    REHEARSAL_PURPOSE,
    USD_CEILING,
    RehearsalRefusal,
    canonical_bytes,
    ceiling_check,
    fit_envelope,
    parse_strict,
    pinned_configured_rate,
    read_terms,
    refuse_unless,
    sha256_hex,
)

PLAN_SCHEMA = "cxr_audit.rehearsal_plan/2"      # /2: USD5 keys and the terms basis (REV5)
TRACE_SCHEMA = "cxr_audit.rehearsal_import_trace/1"
TRACE_STATUS = "CANDIDATE_IMPORT_TRACE_ONLY"
TRACE_ENTRIES = ("cxr_audit.cloud.rehearsal_app", "cxr_audit.cloud.rehearsal_frame")
TRACE_TIMEOUT_S = 120                   # one absolute deadline from before any fence work or child (engineering guard)
TRACE_KILL_OBSERVE_S = 5                # reserved inside TRACE_TIMEOUT_S to observe the end of a stopped child
TRACE_OUTPUT_MAX = 1 << 20              # stdout and stderr combined, enforced while collecting (engineering guard)
TRACE_DIAGNOSTIC_MAX = 4096             # stderr bytes kept in a refusal's diagnostics
TRACE_HOLD = ("TRACE_CHILD_END_UNKNOWN: no further trace in this process; the source read and any advancement stay "
              "held until a separately allocated review resolves the end")
TRACE_FENCE = "/tmp/cxr_audit_trace_fence"   # fixed: the container-lifetime fence that every trace entry enforces
TRACE_FENCE_MAX_ATTEMPTS = 8            # attempts one fence can record (engineering retention guard)
TRACE_FENCE_MAX_NAMES = 3 * TRACE_FENCE_MAX_ATTEMPTS
TRACE_FENCE_RECORD_MAX = 4096           # bytes of one fence record (engineering guard)
TRACE_FENCE_TOTAL_MAX = 65536           # bytes of all fence records together (engineering guard)
CLAIM_SCHEMA = "cxr_audit.rehearsal_trace_claim/1"
CHILD_SCHEMA = "cxr_audit.rehearsal_trace_child/1"
END_SCHEMA = "cxr_audit.rehearsal_trace_end/1"
_READ_CHUNK = 1 << 16
_read = os.read                         # the child's pipe reads, named so that generated tests can observe them
_monotonic = time.monotonic             # the supervision's one clock, named so that generated tests can drive it
_HELD: list[Mapping[str, Any]] = []     # this process's unknown trace-child ends; each holds every later trace
UNAVAILABLE_PROVIDER_TERMS = "an accepted provider terms record (Q-M1 to Q-M14 unanswered; BLOCKED_PROVIDER_TERMS)"
UNAVAILABLE = (
    UNAVAILABLE_PROVIDER_TERMS,
    "the integrator's acceptance of the exact implementation commit (PI1857 M-5)",
    "the other-vendor APPROVE of that exact commit (PI1857 M-5)",
    "a fresh PI credit read that passes the project guard (PI1857 M-5; no agent reads billing, M-23)",
    "the PI launch go-ahead naming the implementation, fits, image instantiation and source allowlist",
    "the fresh launch-day list rate (r = max(fresh, configured))",
    "the credits remaining, entered fresh for the project guard",
    "the L1 ledger row and its re-read (written only at submission)",
    "an accepted launch implementation and its source allowlist",
    "a capture collector and a trusted clock",
    "the provider readers (App list, stop, inventory, retention, billing mapping)",
    "A-D1: the client environment, durable anchor and recovery proof",
)
_TRACE_CODE = (
    "import importlib, json, sys\n"
    "before = set(sys.modules)\n"
    "for name in sys.argv[1:]:\n"
    "    importlib.import_module(name)\n"
    "loaded = sorted(set(sys.modules) - before)\n"
    "print(json.dumps({'loaded': [[n, getattr(sys.modules[n], '__file__', None)] for n in loaded],\n"
    "                  'implementation': sys.implementation.name, 'version': list(sys.version_info[:3])}))\n"
)
_BOUND_SOURCES = ("cxr_audit/cloud/rehearsal_plan.py", "cxr_audit/cloud/rehearsal_app.py",
                  "cxr_audit/cloud/rehearsal_frame.py")
_KINDS = ("claim", "child", "end")
_FENCE_NAME = re.compile(r"attempt-([1-9][0-9]?)\.(claim|child|end)\.json")
_PROCESS_KEYS = ("pid", "process_start", "boot_id", "boot_scope", "pid_namespace")
_END_KEYS = frozenset({"schema", "attempt", "nonce", "stage", "termination", "pid", "returncode", "primary_fault",
                       "cleanup_faults", "cleanup_fault_count", "observe_timeout_s", "deadline_overrun",
                       "stdout_bytes", "stderr_bytes", "stderr_sha256", "child_record"})
_END_STAGES = (None, "start", "pre_start_deadline", "pre_start_fence", "child_record", "setup", "collect", "exit",
               "deadline", "output_limit", "finalize", "overrun")
_STEPPED = ("start", "child_record", "setup", "collect", "exit")    # the stages a primary fault names, only those
_NO_CHILD = ("start", "pre_start_deadline", "pre_start_fence")      # the stages before any child record
_EMPTY_SHA256 = sha256_hex(b"")
_CLEANUP_STEPS = ("kill", "wait", "selector_close", "close_stdout", "close_stderr", "stop", "finalize", "supervision")
_FAULTS_KEPT = 16
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_SAFE = re.compile(r"[A-Za-z0-9_.:\[\]-]{1,64}")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_INTEGER = re.compile(r"0|[1-9][0-9]{0,9}")


def _facts(stage: str | None, **known: Any) -> dict[str, Any]:
    """The supervision facts of one trace attempt, starting from nothing known."""
    facts = {"stage": stage, "entries": TRACE_ENTRIES, "attempt": None, "pid": None, "returncode": None,
             "termination": "not_started", "primary_fault": None, "cleanup_faults": [], "observe_timeout_s": None,
             "deadline_overrun": False, "child_record": "not_attempted", "fence_claim": None, "fence_end": None,
             "stdout_bytes": 0, "stderr_bytes": 0, "stderr_head": "", "hold": None}
    facts.update(known)
    return facts


def _frozen(facts: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({**facts, "cleanup_faults": tuple(facts["cleanup_faults"])})


class TraceFailure(RehearsalRefusal):
    """``trace_held`` when the attempt holds or is held, ``trace_fence_invalid`` or ``trace_fence_full`` when the
    fence refuses its claim, and ``trace_failed`` otherwise, with the bounded, read-only supervision facts of the
    attempt as ``diagnostics``."""

    def __init__(self, facts: Mapping[str, Any], reason: str | None = None):
        if reason is None:
            reason = "trace_failed" if facts["hold"] is None else "trace_held"
        if reason == "trace_failed":
            super().__init__(reason, f"the import trace failed at {facts['stage']}")
        else:
            super().__init__(reason, f"the import trace is held at {facts['stage']}; the source read and any "
                                     "advancement stay held")
        self.diagnostics = _frozen(facts)


class FenceWriteError(Exception):
    """A fence record whose publication did not complete: the step it stopped at, whether the final name already
    denoted the staged file (``published``) and the cause's type. A staging file it leaves is never deleted."""

    def __init__(self, step: str, published: bool, cause: BaseException | None):
        super().__init__(f"the fence record write stopped at {step}")
        self.step, self.published = step, published
        self.cause = None if cause is None else type(cause).__name__


class _NotStarted(Exception):
    """No child was started: the one deadline ended during the fence work (``pre_start_deadline``), or the fence
    path no longer named the held directory once the claim was published (``pre_start_fence``)."""

    def __init__(self, stage: str):
        super().__init__(stage)
        self.stage = stage


class _Fence:
    """The fence directory, held open by one descriptor, and the identity it had when it was checked."""

    def __init__(self, fd: int, identity: tuple[int, int]):
        self.fd, self.identity = fd, identity


def plan_report(*, terms_raw: bytes, terms_sha256: str, cloud_raw: bytes,
                weights_lengths: Mapping[str, int]) -> dict:
    """Both fits' conditional lifecycle and envelope at the configured rate, the conditional USD5 total and every
    unavailable prerequisite. Refuses as the accepted functions do; never authorizes anything."""
    terms = read_terms(terms_raw, terms_sha256, purpose=REHEARSAL_PURPOSE)
    configured = pinned_configured_rate(cloud_raw)
    refuse_unless(isinstance(weights_lengths, Mapping) and set(weights_lengths) == set(FITS), "term_invalid",
                  "an exact weight length is needed for each fit")
    envelopes = [fit_envelope(fit, terms, configured, weights_length=weights_lengths[fit]) for fit in FITS]
    first, second = envelopes
    total = ceiling_check(closed_actual_usd=(), unclosed_envelope_usd=(first.total_usd,), new_envelope=second,
                          total_bytes=(first.lifecycle.b_f,))
    assumed = terms.basis == BASIS_M4
    return {
        "schema": PLAN_SCHEMA,
        "state": "NOT_LAUNCHED",
        "provider_terms": terms.provider_terms,
        "launch_authorized": False,
        "terms_record_sha256": terms.sha256,
        "terms": terms.basis_record(),
        "terms_record_note": (f"ASSUMED under PI M-4 ({PI_M4_AUTHORITY_PATH}); not a provider statement" if assumed
                              else "parsed only; a parsed record is not an accepted provider statement"),
        "assumption": {"note": M4_NOTE, "limitations": list(terms.limitations)} if assumed else None,
        "rate": {"configured_usd_per_s": format(configured, "f"),
                 "note": "the fresh launch-day rate is unavailable; r = max(fresh, configured) is at least this"},
        "fits": {envelope.fit: envelope.to_record() for envelope in envelopes},
        "usd_total_at_configured_rate": format(total, "f"),
        "usd_ceiling": format(USD_CEILING, "f"),
        "fit_usd_cap": format(FIT_USD_CAP, "f"),
        "money_note": "lower ends of the envelopes a launch would reserve; not costs",
        "app_spec": spec_record(),
        "production_allowlist": list(SOURCE_ALLOWLIST),
        "unavailable": [item for item in UNAVAILABLE if not (assumed and item == UNAVAILABLE_PROVIDER_TERMS)],
    }


def _source_root() -> Path:
    import cxr_audit

    return Path(cxr_audit.__file__).resolve().parent.parent


def _trace_argv() -> list[str]:
    return [sys.executable, "-B", "-c", _TRACE_CODE, *TRACE_ENTRIES]


# ---- the trace child's context (B4 of the 1757 ruling) ----

CHILD_CONTEXT_KEY = "CXR_TRACE_CHILD_CONTEXT"           # selects the branch only; never an owner or a launch grant
CHILD_CONTEXT_CONTRACT = "cxr_audit.trace_child_context/1"
CHILD_CONTEXT_BASES = MappingProxyType({"tmp": "/tmp", "cache": "/cache", "root": "/root"})   # fixed owner bases
_CONTEXT_TMP_KEYS = ("TMPDIR", "TMP", "TEMP")
_CONTEXT_DERIVED = (("MPLCONFIGDIR", "tmp", "mpl"), ("XDG_CONFIG_HOME", "tmp", "config"),
                    ("XDG_DATA_HOME", "tmp", "data"), ("XDG_RUNTIME_DIR", "tmp", "runtime"),
                    ("XDG_CACHE_HOME", "cache", "xdg"), ("UV_CACHE_DIR", "cache", "uv"),
                    ("TORCH_HOME", "cache", "torch"), ("RUFF_CACHE_DIR", "cache", "ruff"))
CHILD_CONTEXT_KEYS = (*_CONTEXT_TMP_KEYS, "HOME", *(key for key, _root, _name in _CONTEXT_DERIVED))   # twelve
_CONTEXT_VALUE_MAX = 512                # characters of one context path (engineering guard)
_CONTEXT_RECORD_MAX = 16384             # bytes of one owner or binding record, as the bootstrap bounds them
_CONTEXT_DEPTH_MAX = 4                  # nesting levels of one record; the bootstrap writes two
_CONTEXT_INSTANCE = re.compile(r"[A-Za-z0-9_-]{1,96}")
_CONTEXT_LEAF = re.compile(r"(controller_controller_controller|worker_[0-9a-f]{32}_gw[0-9]{1,3})_([1-9][0-9]{0,9})")
_CONTEXT_BINDING_KEYS = frozenset({"profile", "instance", "source", "program", "writer"})


def _context_external(value: Any) -> bytes:
    """The external bootstrap's canonical record encoding, pinned by ``CHILD_CONTEXT_CONTRACT`` (never imported)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def _context_open(path: str, owned_from: int) -> int:
    """Hold ``path`` open, walked from ``/`` one component at a time without following a link; every component from
    index ``owned_from`` on (the ``cxr_`` instance directory and below) must be this user's directory closed to others.
    The caller closes the returned descriptor."""
    parts = path.split("/")[1:]
    refuse_unless(path.startswith("/") and all(part not in ("", ".", "..") for part in parts), "trace_context_invalid",
                  "a context path is not an absolute normal path")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        fd = os.open("/", flags)
    except OSError:
        raise RehearsalRefusal("trace_context_invalid", "the context root cannot be held") from None
    private = True
    try:
        for index, part in enumerate(parts):
            following = os.open(part, flags, dir_fd=fd)
            _close_quietly(fd)
            fd = following
            private = index < owned_from or _dir_ok(os.fstat(fd))
            if not private:
                break
    except OSError:
        _close_quietly(fd)
        raise RehearsalRefusal("trace_context_invalid", "a context directory cannot be held") from None
    except BaseException:
        _close_quietly(fd)
        raise
    if not private:
        _close_quietly(fd)
        raise RehearsalRefusal("trace_context_invalid", "a context directory is not a private directory of this user")
    return fd


def _context_depth_ok(raw: bytes) -> bool:
    """Whether the record nests no deeper than ``_CONTEXT_DEPTH_MAX``: one iterative, string-aware scan before any
    decoding, so no record can drive the decoder into deep recursion (B4-R1 of review 2130)."""
    depth, in_string, escaped = 0, False, False
    for byte in raw:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:                    # backslash
                escaped = True
            elif byte == 0x22:                    # closing quote
                in_string = False
        elif byte == 0x22:
            in_string = True
        elif byte in (0x5B, 0x7B):                # [ {
            depth += 1
            if depth > _CONTEXT_DEPTH_MAX:
                return False
        elif byte in (0x5D, 0x7D):                # ] }
            depth -= 1
    return True


def _context_record(directory: str, owned_from: int, name: str) -> Any:
    """One owner or binding record: a bounded regular file of this user, not a link, nested at most
    ``_CONTEXT_DEPTH_MAX`` deep, in the bootstrap's encoding."""
    parent = _context_open(directory, owned_from)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
    except OSError:
        raise RehearsalRefusal("trace_context_invalid", "a context record cannot be opened") from None
    finally:
        _close_quietly(parent)
    chunks, size = [], 0
    try:
        info = os.fstat(fd)
        regular = (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                   and 0 < info.st_size <= _CONTEXT_RECORD_MAX)
        while regular and size <= _CONTEXT_RECORD_MAX:
            chunk = os.read(fd, _CONTEXT_RECORD_MAX + 1 - size)
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
    except OSError:
        raise RehearsalRefusal("trace_context_invalid", "a context record cannot be read") from None
    finally:
        _close_quietly(fd)
    refuse_unless(regular, "trace_context_invalid", "a context record is not a bounded regular file of this user")
    raw = b"".join(chunks)
    try:
        value = json.loads(raw) if _context_depth_ok(raw) else None
        canonical = value is not None and _context_external(value) == raw
    except (ValueError, TypeError, RecursionError):   # malformed or too deep: refused, never a fallback
        canonical = False
    refuse_unless(canonical and len(raw) <= _CONTEXT_RECORD_MAX, "trace_context_invalid",
                  "a context record is not in the bootstrap's encoding")
    return value


def _child_context() -> tuple[str, dict[str, str], dict[str, tuple[int, int]]]:
    """``("legacy_four_key", {}, {})`` without the selector; otherwise ``("owner_context", values, identities)`` for
    the one owner context of this process, checked in full, or a refusal. Reads only the selector, the twelve named
    keys and the owner's own directories and records; writes nothing."""
    selector = os.environ.get(CHILD_CONTEXT_KEY)
    if selector is None:
        return "legacy_four_key", {}, {}
    refuse_unless(selector == CHILD_CONTEXT_CONTRACT, "trace_context_invalid",
                  "the child-context selector is not the contract")
    values = {key: os.environ.get(key) for key in CHILD_CONTEXT_KEYS}
    refuse_unless(all(type(value) is str and 0 < len(value) <= _CONTEXT_VALUE_MAX for value in values.values()),
                  "trace_context_invalid", "a child-context value is absent, empty or too long")
    tmp = values["TMPDIR"]
    owner_tmp, _slash, last = tmp.rpartition("/")
    prefix = CHILD_CONTEXT_BASES["tmp"] + "/cxr_"
    instance, _slash, leaf = owner_tmp[len(prefix):].partition("/") if owner_tmp.startswith(prefix) else ("", "", "")
    match = _CONTEXT_LEAF.fullmatch(leaf)
    refuse_unless(last == "tmp" and _is(instance, _CONTEXT_INSTANCE) and match is not None, "trace_context_invalid",
                  "TMPDIR is not the tmp directory of an owner leaf")
    head, pid = match.groups()
    refuse_unless(int(pid) == os.getpid(), "trace_context_stale", "the owner context belongs to another process")
    owners = {root: f"{base}/cxr_{instance}/{leaf}" for root, base in CHILD_CONTEXT_BASES.items()}
    expected = {**dict.fromkeys(_CONTEXT_TMP_KEYS, tmp),
                **{key: f"{owners[root]}/{name}" for key, root, name in _CONTEXT_DERIVED}}
    homes = {f"{owners['root']}/home": "root", f"{owners['tmp']}/home": "tmp"}
    refuse_unless(values["HOME"] in homes and all(values[key] == want for key, want in expected.items()),
                  "trace_context_invalid", "the child-context values are not the derivation of one owner leaf")
    roots = {**dict.fromkeys(_CONTEXT_TMP_KEYS, "tmp"), **{key: root for key, root, _name in _CONTEXT_DERIVED},
             "HOME": homes[values["HOME"]]}
    depth = {root: len(base.split("/")) - 1 for root, base in CHILD_CONTEXT_BASES.items()}  # index of cxr_<instance>
    role, runuid, workerid = head.split("_")
    binding = None
    for root in sorted(set(roots.values())):
        found = _context_record(f"{CHILD_CONTEXT_BASES[root]}/cxr_{instance}", depth[root], "binding")
        refuse_unless(type(found) is dict and set(found) == _CONTEXT_BINDING_KEYS
                      and all(type(item) is str for item in found.values()) and found["instance"] == instance
                      and found["writer"] == "controller_setup" and binding in (None, found), "trace_context_invalid",
                      "a binding record is not the one binding of this instance")
        binding = found
        owner = {"binding": binding, "role": role, "runuid": runuid, "workerid": workerid, "pid": int(pid)}
        refuse_unless(_context_record(owners[root], depth[root], "owner") == owner, "trace_context_invalid",
                      "an owner record does not name this process's leaf")
    identities = {}
    for key, value in values.items():
        fd = _context_open(value, depth[roots[key]])
        try:
            identities[key] = _identity(os.fstat(fd))
        finally:
            _close_quietly(fd)
    return "owner_context", values, identities


# ---- the trace fence (D-F) ----

def _decimal(value: Any) -> str:
    """An engineering number as text: an int's digits, or a float's ``repr`` round-trip text (exponent notation
    such as ``3e-05`` included), which parses back to the identical double; never a JSON float, never rounded."""
    if type(value) is int:
        return str(value)
    refuse_unless(type(value) is float and math.isfinite(value), "record_invalid", "not a finite engineering number")
    return repr(value)


def _decimal_ok(text: Any) -> bool:
    if type(text) is not str or not 0 < len(text) <= 32:
        return False
    if _INTEGER.fullmatch(text) is not None:
        return True
    try:
        value = float(text)
    except ValueError:
        return False
    return math.isfinite(value) and value >= 0 and repr(value) == text


def _is(value: Any, pattern: re.Pattern) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _token(name: Any) -> str:
    return name if _is(name, _TOKEN) else "UnnamedFault"


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _close_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass                                          # a descriptor close cannot change what was observed


def _fence_capable() -> bool:
    """Every held-directory capability the fence needs, from the platform's own capability sets."""
    flags = [getattr(os, name, None) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC")]
    return (all(type(flag) is int and flag > 0 for flag in flags)
            and {os.open, os.stat, os.link, os.unlink} <= os.supports_dir_fd
            and {os.stat, os.link} <= os.supports_follow_symlinks and os.scandir in os.supports_fd)


def _dir_ok(info: os.stat_result) -> bool:
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0


def _fence_open(*, create: bool) -> _Fence | None:
    """Hold the fixed fence directory open: a real directory, not a link, owned by this user and closed to others.
    ``create`` makes it (mode 0o700) when absent; otherwise an absent fence is ``None`` and nothing is created."""
    refuse_unless(_fence_capable(), "trace_fence_invalid", "a held-directory capability is missing")
    try:
        if create:
            try:
                os.mkdir(TRACE_FENCE, 0o700)
            except FileExistsError:
                pass
        try:
            before = os.lstat(TRACE_FENCE)
        except FileNotFoundError:
            if create:
                raise
            return None
        ok = _dir_ok(before)
        fd = os.open(TRACE_FENCE, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC) if ok else None
    except OSError:
        raise RehearsalRefusal("trace_fence_invalid", "the fence directory cannot be held") from None
    refuse_unless(fd is not None, "trace_fence_invalid", "the fence is not a private directory of this user")
    try:
        held = os.fstat(fd)
        same = _dir_ok(held) and _identity(held) == _identity(before)
    except OSError:
        same = False
    if not same:
        _close_quietly(fd)
        raise RehearsalRefusal("trace_fence_invalid", "the held fence is not the directory that was checked")
    return _Fence(fd, _identity(held))


def _fence_same(fence: _Fence) -> bool:
    """Whether the fixed fence path still names the held directory."""
    try:
        info = os.lstat(TRACE_FENCE)
    except OSError:
        return False
    return _dir_ok(info) and _identity(info) == fence.identity


def _fence_read(fence: _Fence, name: str, info: os.stat_result) -> bytes:
    """One record's bytes through the held directory: the regular file first observed, opened without following a
    link or blocking, and read only up to its observed size plus one byte."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fence.fd)
    except OSError:
        raise RehearsalRefusal("trace_fence_invalid", "a fence record cannot be opened") from None
    chunks, total = [], 0
    try:
        held = os.fstat(fd)
        same = (stat.S_ISREG(held.st_mode) and _identity(held) == _identity(info)
                and held.st_size == info.st_size)
        while same and total <= info.st_size:
            chunk = os.read(fd, info.st_size + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        raise RehearsalRefusal("trace_fence_invalid", "a fence record cannot be read") from None
    finally:
        _close_quietly(fd)
    refuse_unless(same, "trace_fence_invalid", "a fence record is not the file that was observed")
    raw = b"".join(chunks)
    refuse_unless(len(raw) == info.st_size, "trace_fence_invalid", "a fence record changed size while read")
    return raw


def _fence_entries(fence: _Fence) -> dict[str, tuple[int, str, os.stat_result]]:
    """Every fence entry, listed incrementally up to ``TRACE_FENCE_MAX_NAMES``; each name must be an expected record
    name, and each entry a regular file within the size bounds on metadata, before any body is read."""
    names: list[str] = []
    try:
        with os.scandir(fence.fd) as listing:
            for entry in listing:
                if len(names) >= TRACE_FENCE_MAX_NAMES:
                    raise RehearsalRefusal("trace_fence_invalid", "too many fence entries")
                names.append(entry.name)
    except RehearsalRefusal:
        raise
    except OSError:
        raise RehearsalRefusal("trace_fence_invalid", "the fence cannot be listed") from None
    parsed = {}
    for name in names:
        match = _FENCE_NAME.fullmatch(name)
        refuse_unless(match is not None and 1 <= int(match[1]) <= TRACE_FENCE_MAX_ATTEMPTS, "trace_fence_invalid",
                      "an unexpected fence entry")
        parsed[name] = (int(match[1]), match[2])
    entries, total = {}, 0
    for name, (number, kind) in parsed.items():
        try:
            info = os.stat(name, dir_fd=fence.fd, follow_symlinks=False)
        except OSError:
            raise RehearsalRefusal("trace_fence_invalid", "a fence entry cannot be observed") from None
        refuse_unless(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= TRACE_FENCE_RECORD_MAX,
                      "trace_fence_invalid", "a fence entry is not a bounded regular file")
        total += info.st_size
        refuse_unless(total <= TRACE_FENCE_TOTAL_MAX, "trace_fence_invalid", "the fence records exceed their bound")
        entries[name] = (number, kind, info)
    return entries


def _claim_ok(record: Any, number: int, binding: Mapping[str, Any]) -> bool:
    if type(record) is not dict or set(record) != {"schema", "attempt", "nonce", "binding", "process", "utc_start"}:
        return False
    process = record["process"]
    return (record["schema"] == CLAIM_SCHEMA and type(record["attempt"]) is int and record["attempt"] == number
            and _is(record["nonce"], _HEX32) and record["binding"] == binding and _is(record["utc_start"], _UTC)
            and type(process) is dict and set(process) == set(_PROCESS_KEYS)
            and type(process["pid"]) is int and process["pid"] > 0
            and all(process[key] is None or _is(process[key], _SAFE) for key in _PROCESS_KEYS[1:]))


def _child_ok(record: Any, number: int, nonce: str) -> bool:
    return (type(record) is dict and set(record) == {"schema", "attempt", "nonce", "pid"}
            and record["schema"] == CHILD_SCHEMA and type(record["attempt"]) is int and record["attempt"] == number
            and record["nonce"] == nonce and type(record["pid"]) is int and record["pid"] > 0)


def _end_ok(record: Any, number: int, nonce: str, child: Mapping[str, Any] | None) -> bool:
    """An end record of exactly this attempt whose facts agree with each other and with its child record."""
    if type(record) is not dict or set(record) != _END_KEYS:
        return False
    r, faults = record, record["cleanup_faults"]
    typed = (r["schema"] == END_SCHEMA and type(r["attempt"]) is int and r["attempt"] == number
             and r["nonce"] == nonce and r["stage"] in _END_STAGES
             and r["termination"] in ("observed", "not_started", "unknown")
             and (r["pid"] is None or (type(r["pid"]) is int and r["pid"] > 0))
             and (r["returncode"] is None or type(r["returncode"]) is int)
             and (r["primary_fault"] is None or _is(r["primary_fault"], _TOKEN))
             and type(faults) is list and len(faults) <= _FAULTS_KEPT
             and all(type(f) is list and len(f) == 2 and f[0] in _CLEANUP_STEPS and _is(f[1], _TOKEN) for f in faults)
             and type(r["cleanup_fault_count"]) is int and len(faults) <= r["cleanup_fault_count"]
             and (r["observe_timeout_s"] is None or _decimal_ok(r["observe_timeout_s"]))
             and type(r["deadline_overrun"]) is bool
             and type(r["stdout_bytes"]) is int and type(r["stderr_bytes"]) is int
             and 0 <= r["stdout_bytes"] and 0 <= r["stderr_bytes"]
             and r["stdout_bytes"] + r["stderr_bytes"] <= TRACE_OUTPUT_MAX
             and _is(r["stderr_sha256"], _HEX64) and r["child_record"] in ("written", "failed", "not_attempted"))
    if not typed:
        return False
    stage, termination, count = r["stage"], r["termination"], r["cleanup_fault_count"]
    if ((r["primary_fault"] is not None) != (stage in _STEPPED)
            or (stage is None and (termination != "observed" or r["child_record"] != "written" or count != 0
                                   or r["deadline_overrun"]))
            or (stage == "overrun" and (not r["deadline_overrun"] or count != 0))
            or (stage == "finalize" and count == 0)):
        return False
    if child is not None:
        if r["pid"] != child["pid"] or r["child_record"] == "not_attempted":
            return False
    elif r["child_record"] == "written":
        return False
    if termination == "observed":
        return (type(r["returncode"]) is int and r["pid"] is not None and stage not in _NO_CHILD
                and (child is not None or (r["child_record"] == "failed" and stage == "child_record")))
    if termination == "not_started":
        return (child is None and r["child_record"] == "not_attempted" and r["pid"] is None
                and r["returncode"] is None and stage in _NO_CHILD and count == 0 and r["stdout_bytes"] == 0
                and r["stderr_bytes"] == 0 and r["stderr_sha256"] == _EMPTY_SHA256
                and r["observe_timeout_s"] is None)
    if child is None:                                 # unknown, with no child record in the fence
        return r["returncode"] is None and (
            (stage == "start" and r["pid"] is None and r["child_record"] == "not_attempted")
            or (stage == "child_record" and r["pid"] is not None and r["child_record"] == "failed"))
    return r["returncode"] is None and stage not in _NO_CHILD


def _known(records: Mapping[str, Any]) -> bool:
    return "end" in records and records["end"]["termination"] in ("observed", "not_started")


def _fence_scan(fence: _Fence, binding: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """Every attempt's checked records. Anything that is not exactly the contiguous, self-consistent history of this
    invocation refuses ``trace_fence_invalid``. Reads only: it never writes, repairs or removes anything."""
    entries = _fence_entries(fence)
    claims = sorted(number for number, kind, _ in entries.values() if kind == "claim")
    refuse_unless(claims == list(range(1, len(claims) + 1)), "trace_fence_invalid",
                  "the attempts are not contiguous from 1")
    refuse_unless(all(number in claims for number, _, _ in entries.values()), "trace_fence_invalid",
                  "a child or end record has no claim")
    history: dict[int, dict[str, Any]] = {number: {} for number in claims}
    read = 0
    for name, (number, kind, info) in sorted(entries.items(), key=lambda item: (item[1][0], _KINDS.index(item[1][1]))):
        raw = _fence_read(fence, name, info)
        read += len(raw)
        refuse_unless(read <= TRACE_FENCE_TOTAL_MAX, "trace_fence_invalid", "the fence records exceed their bound")
        try:
            history[number][kind] = parse_strict(raw, limit=TRACE_FENCE_RECORD_MAX, canonical=True)
        except RehearsalRefusal:
            raise RehearsalRefusal("trace_fence_invalid", "a fence record is not canonical JSON") from None
    for number in claims:
        records = history[number]
        refuse_unless(_claim_ok(records["claim"], number, binding), "trace_fence_invalid",
                      "a claim is not this invocation's exact claim")
        nonce = records["claim"]["nonce"]
        refuse_unless("child" not in records or _child_ok(records["child"], number, nonce), "trace_fence_invalid",
                      "a child record does not match its claim")    # a present null is never an absent record
        child = records.get("child")
        refuse_unless("end" not in records or _end_ok(records["end"], number, nonce, child), "trace_fence_invalid",
                      "an end record is not exact or not self-consistent")
    return history


def _held_view(number: int, records: Mapping[str, Any]) -> Mapping[str, Any]:
    child, end = records.get("child"), records.get("end")
    pid = child["pid"] if child is not None else (None if end is None else end["pid"])
    return MappingProxyType({"attempt": number, "pid": pid,
                             "termination": "no_end" if end is None else end["termination"],
                             "stage": None if end is None else end["stage"]})


def _fence_admit(fence: _Fence, binding: Mapping[str, Any], *, for_trace: bool) -> int:
    """The next attempt number. Refuses an invalid or replaced fence, an attempt whose end is not known (``trace_held``,
    naming it) and, for a trace, a fence with no attempt left (``trace_fence_full``)."""
    history = _fence_scan(fence, binding)
    refuse_unless(_fence_same(fence), "trace_fence_invalid", "the fence directory was replaced")
    for number in sorted(history):
        if not _known(history[number]):
            raise TraceFailure(_facts("held", hold=TRACE_HOLD, held_attempt=number,
                                      held_by=_held_view(number, history[number])))
    refuse_unless(not for_trace or len(history) < TRACE_FENCE_MAX_ATTEMPTS, "trace_fence_full",
                  "the fence records no further attempt")
    return len(history) + 1


def _fence_publish(fence: _Fence, name: str, data: bytes) -> None:
    """Publish ``data`` as the new record ``name`` through the held directory: an exclusive staging file (no link
    followed), written, synced and checked, linked to the final name (never replacing one), verified there, the
    directory synced and only then the own staging name unlinked. Any stop raises :class:`FenceWriteError` naming the
    step and whether the final name was already published; an interruption is re-raised as itself with
    ``fence_published`` set. A staging file left by a failure is never deleted. A failed directory sync (``EINVAL``
    and ``ENOTSUP`` included) is such a stop: publication requires an actual successful directory fsync, and even a
    success establishes no durability across a reboot or a new container, nor origin or authority."""
    tmp = f".{name}.{os.getpid()}.{secrets.token_hex(8)}.part"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                     dir_fd=fence.fd)
    except OSError as exc:
        raise FenceWriteError("open", False, exc) from exc
    step, published = "write", False
    try:
        view, offset = memoryview(data), 0
        while offset < len(data):
            written = os.write(fd, view[offset:])
            if type(written) is not int or written <= 0:
                raise OSError("no write progress")    # zero progress is never retried forever
            offset += written
        step = "fsync"
        os.fsync(fd)
        step = "identity"
        staged = os.fstat(fd)
        if not stat.S_ISREG(staged.st_mode) or staged.st_size != len(data):
            raise OSError("the staged record is not the bytes written")
        step = "link"
        os.link(tmp, name, src_dir_fd=fence.fd, dst_dir_fd=fence.fd, follow_symlinks=False)
        published, step = True, "verify"
        info = os.stat(name, dir_fd=fence.fd, follow_symlinks=False)
        if _identity(info) != _identity(staged) or _fence_read(fence, name, info) != data:
            raise OSError("the published record is not the staged file")
        step = "dir_sync"
        os.fsync(fence.fd)
        step = "cleanup"
        if _identity(os.stat(tmp, dir_fd=fence.fd, follow_symlinks=False)) != _identity(staged):
            raise OSError("the staging name no longer denotes the staged file")    # never deleted
        os.unlink(tmp, dir_fd=fence.fd)
    except BaseException as exc:
        _close_quietly(fd)
        if not isinstance(exc, Exception):
            exc.fence_published = published
            raise
        raise FenceWriteError(step, published, exc) from exc
    try:
        os.close(fd)
    except OSError as exc:
        raise FenceWriteError("close", True, exc) from exc


def _binding(argv: list[str]) -> dict[str, Any]:
    """What every record of a fence must share with this invocation: the fixed entries, the argv SHA-256, three bound
    source files (only that disclosed subset; the runner binds the whole candidate) and the engineering constants."""
    root = _source_root()
    refuse_unless(len(str(root)) <= 512, "trace_failed", "the source root path is too long for the fence")
    try:
        files = [[relative, sha256_hex((root / relative).read_bytes())] for relative in _BOUND_SOURCES]
    except OSError:
        raise RehearsalRefusal("trace_failed", "a bound source file cannot be read") from None
    return {"entries": list(TRACE_ENTRIES), "argv_sha256": sha256_hex(canonical_bytes(list(argv), newline=False)),
            "source_root": str(root), "source_files": files,
            "constants": {"trace_timeout_s": _decimal(TRACE_TIMEOUT_S),
                          "kill_observe_s": _decimal(TRACE_KILL_OBSERVE_S), "output_max": _decimal(TRACE_OUTPUT_MAX),
                          "max_attempts": _decimal(TRACE_FENCE_MAX_ATTEMPTS)}}


def _claim_bytes(attempt: int, nonce: str, binding: Mapping[str, Any]) -> bytes:
    from cxr_audit.cloud.rehearsal_store import current_process, utc_now

    observed = current_process()
    process = {key: observed.get(key) for key in _PROCESS_KEYS}
    refuse_unless(type(process["pid"]) is int and process["pid"] > 0
                  and all(process[key] is None or _is(process[key], _SAFE) for key in _PROCESS_KEYS[1:]),
                  "trace_failed", "the process observation is outside the fence grammar")
    return canonical_bytes({"schema": CLAIM_SCHEMA, "attempt": attempt, "nonce": nonce, "binding": dict(binding),
                            "process": process, "utc_start": utc_now()}, newline=True)


def _end_bytes(facts: Mapping[str, Any], nonce: str, stderr: bytes) -> bytes:
    """The end record: the facts as observed before its publication, in the fixed exact schema."""
    timeout = facts["observe_timeout_s"]
    faults = list(facts["cleanup_faults"])
    return canonical_bytes({
        "schema": END_SCHEMA, "attempt": facts["attempt"], "nonce": nonce, "stage": facts["stage"],
        "termination": facts["termination"], "pid": facts["pid"],
        "returncode": facts["returncode"] if type(facts["returncode"]) is int else None,
        "primary_fault": None if facts["primary_fault"] is None else _token(facts["primary_fault"]),
        "cleanup_faults": [[step, _token(kind)] for step, kind in faults if step in _CLEANUP_STEPS][:_FAULTS_KEPT],
        "cleanup_fault_count": len(faults), "observe_timeout_s": None if timeout is None else _decimal(timeout),
        "deadline_overrun": facts["deadline_overrun"], "stdout_bytes": facts["stdout_bytes"],
        "stderr_bytes": facts["stderr_bytes"], "stderr_sha256": sha256_hex(stderr),
        "child_record": facts["child_record"]}, newline=True)


def _end_visible(fence: _Fence, attempt: int, data: bytes, binding: Mapping[str, Any]) -> bool:
    """Whether exactly ``data`` is this attempt's end record in a fence that is valid as a whole. Reads only."""
    try:
        records = _fence_scan(fence, binding).get(attempt, {})
    except (RehearsalRefusal, OSError):
        return False
    return "end" in records and canonical_bytes(records["end"], newline=True) == data and _fence_same(fence)


def _record_end(fence: _Fence, facts: dict[str, Any], nonce: str, stderr: bytes, binding: Mapping[str, Any],
                fault: Callable[[str, BaseException], None]) -> bool:
    """Publish the attempt's end record. ``True`` only when an exact, self-consistent end record of this attempt is
    visible in a valid fence; ``facts["fence_end"]`` says how (``published``, ``published_with_fault`` or
    ``not_established``). The record is first checked by the reader's own rules, against every child record state
    the fence can hold, so a process never releases itself on an end that a later scan refuses (``EndInconsistent``,
    not published). On every publication outcome, a publisher that returned normally included, the end is
    established only by a rescan that finds the fence valid as a whole and exactly this record in it: a partial or
    any invalid entry left earlier keeps the attempt held (``FenceInvalid``). A publication fault is recorded and is
    never taken as proof that the end name is absent; an interruption met while checking the published record is
    recorded and re-raised by the supervision."""
    try:
        data = _end_bytes(facts, nonce, stderr)
        record = parse_strict(data, limit=TRACE_FENCE_RECORD_MAX, canonical=True)
    except BaseException as exc:  # noqa: BLE001 - a fault serializing the end is recorded; the end is not established
        fault("fence_end", exc)
        facts["fence_end"] = "not_established"
        return False
    owned = {"pid": facts["pid"]}
    children = {"not_attempted": [None], "written": [owned]}.get(facts["child_record"], [None, owned])
    if not all(_end_ok(record, facts["attempt"], nonce, child) for child in children):
        facts["cleanup_faults"].append(("fence_end", "EndInconsistent"))
        facts["fence_end"] = "not_established"
        return False
    faulted, published = False, True
    try:
        _fence_publish(fence, f"attempt-{facts['attempt']}.end.json", data)
    except BaseException as exc:  # noqa: BLE001 - a publication fault is recorded and never read as the end's absence
        fault("fence_end", exc)
        faulted = True
        published = exc.published if isinstance(exc, FenceWriteError) else getattr(exc, "fence_published", None)
    try:
        if faulted and published is False:
            visible = False
        elif not _fence_same(fence):
            facts["cleanup_faults"].append(("fence_path", "FenceReplaced"))
            visible = False
        else:
            visible = _end_visible(fence, facts["attempt"], data, binding)
            if not visible and not faulted:
                facts["cleanup_faults"].append(("fence_end", "FenceInvalid"))
    except BaseException as exc:  # noqa: BLE001 - a visibility fault is recorded, not read as absence; re-raised later
        fault("fence_end", exc)
        visible = False
    facts["fence_end"] = ("published_with_fault" if faulted else "published") if visible else "not_established"
    return visible


def _fence_precheck(*, for_trace: bool) -> None:
    """:func:`run_plan`'s read-only check of this process's hold and the fixed fence: an absent fence is empty and is
    not created; nothing is written, repaired or removed."""
    if _HELD:
        raise TraceFailure(_facts("held", hold=TRACE_HOLD, held_attempt=_HELD[0]["attempt"], held_by=_HELD[0]))
    if not os.path.lexists(TRACE_FENCE):
        return
    fence = _fence_open(create=False)
    if fence is None:
        return
    try:
        _fence_admit(fence, _binding(_trace_argv()), for_trace=for_trace)
    finally:
        _close_quietly(fence.fd)


# ---- the supervised child ----

def _stop(child: Any, deadline: float, facts: dict[str, Any], fault: Callable[[str, BaseException], None]) -> None:
    """Stop the owned trace child once, unless its own end was already observed, and observe its end for at most the
    time remaining before ``deadline`` and never more than ``TRACE_KILL_OBSERVE_S``. A wait that cannot observe the end
    leaves it ``unknown``; an exit already observed is never erased."""
    import subprocess

    if facts["termination"] == "observed":
        return
    try:
        child.kill()
    except BaseException as exc:  # noqa: BLE001 - a kill fault is recorded; observing the owned child's end still runs
        fault("kill", exc)
    remaining = deadline - _monotonic()
    timeout = max(0.0, min(remaining, TRACE_KILL_OBSERVE_S))
    facts["observe_timeout_s"] = timeout
    facts["deadline_overrun"] = facts["deadline_overrun"] or remaining <= 0
    try:
        returncode = child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        facts["termination"] = "unknown"
        return
    except BaseException as exc:  # noqa: BLE001 - a failed wait is recorded and leaves the end unknown, never observed
        fault("wait", exc)
        facts["termination"] = "unknown"
        return
    if type(returncode) is int:
        facts.update(returncode=returncode, termination="observed")
    else:
        facts["termination"] = "unknown"


def _finalize(child: Any, selector: Any, fault: Callable[[str, BaseException], None]) -> None:
    """Close the selector and the owned pipes; every fault is recorded and the remaining closes still run."""
    if selector is not None:
        try:
            selector.close()
        except BaseException as exc:  # noqa: BLE001 - a selector close fault is recorded; the pipe closes still run
            fault("selector_close", exc)
    for name, stream in (("stdout", child.stdout), ("stderr", child.stderr)):
        try:
            stream.close()
        except BaseException as exc:  # noqa: BLE001 - a pipe close fault is recorded; the remaining close still runs
            fault("close_" + name, exc)


def _collect(selector: Any, until: float) -> str | None:
    """Read both pipes under the combined budget until both end (``None``), the collection time ends (``deadline``) or
    the budget is crossed (``output_limit``); the chunk that crosses it is never kept."""
    total = 0
    while selector.get_map():
        remaining = until - _monotonic()
        if remaining <= 0:
            return "deadline"
        for key, _ in selector.select(remaining):
            try:
                chunk = _read(key.fd, min(_READ_CHUNK, TRACE_OUTPUT_MAX - total + 1))
            except BlockingIOError:
                continue
            if not chunk:
                selector.unregister(key.fileobj)
                continue
            total += len(chunk)
            if total > TRACE_OUTPUT_MAX:
                return "output_limit"
            key.data.append(chunk)
    return None


def _run_child(argv: list[str], *, cwd: Path, env: dict[str, str]) -> tuple[Mapping[str, Any], bytes, bytes]:
    """Run the fixed trace child once under the fence, the combined output budget, one absolute deadline and one
    supervision boundary; return its read-only facts (its attempt, pid and observed exit status included), stdout and
    stderr, or raise :class:`TraceFailure` (an interruption is re-raised with the same facts). Linux only: other
    platforms refuse ``trace_unsupported``; a held process or fence refuses ``trace_held`` at the stage ``held``."""
    refuse_unless(sys.platform.startswith("linux"), "trace_unsupported", "the bounded trace child runs on Linux only")
    if _HELD:
        raise TraceFailure(_facts("held", hold=TRACE_HOLD, held_attempt=_HELD[0]["attempt"], held_by=_HELD[0]))
    deadline = _monotonic() + TRACE_TIMEOUT_S         # the one clock anchor, read before any fence work or child
    binding = _binding(argv)
    fence = _fence_open(create=True)
    try:
        attempt = _fence_admit(fence, binding, for_trace=True)
        return _supervise(argv, cwd=cwd, env=env, deadline=deadline, binding=binding, fence=fence, attempt=attempt)
    finally:
        _close_quietly(fence.fd)


def _supervise(argv: list[str], *, cwd: Path, env: dict[str, str], deadline: float, binding: Mapping[str, Any],
               fence: _Fence, attempt: int) -> tuple[Mapping[str, Any], bytes, bytes]:
    import selectors
    import subprocess

    facts = _facts(None, termination="unknown", attempt=attempt)   # unknown until a known end is established
    out: list[bytes] = []
    err: list[bytes] = []
    pending: list[BaseException] = []                 # an interruption met during cleanup, re-raised last

    def fault(step: str, exc: BaseException) -> None:
        facts["cleanup_faults"].append((step, type(exc).__name__))
        if not isinstance(exc, Exception) and not pending:
            pending.append(exc)

    child = selector = primary = None
    claimed = race = False
    nonce = secrets.token_hex(16)
    step = "claim_record"
    claim = _frozen(_facts("in_flight", termination="unknown", hold=TRACE_HOLD, attempt=attempt))
    _HELD.append(claim)                               # held by default: only an established known end releases it
    try:
        try:
            claim_data = _claim_bytes(attempt, nonce, binding)
            facts["fence_claim"] = "publishing"
            _fence_publish(fence, f"attempt-{attempt}.claim.json", claim_data)
            claimed, step = True, "start"
            facts["fence_claim"] = "published"
            if not _fence_same(fence):
                raise _NotStarted("pre_start_fence")  # the path no longer names the held fence: no child
            if _monotonic() >= deadline - TRACE_KILL_OBSERVE_S:
                raise _NotStarted("pre_start_deadline")
            child = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, close_fds=True)
            step = "child_record"
            facts.update(pid=child.pid, termination="running")
            facts["child_record"] = "failed"          # until the child record is published in full
            _fence_publish(fence, f"attempt-{attempt}.child.json", canonical_bytes(
                {"schema": CHILD_SCHEMA, "attempt": attempt, "nonce": nonce, "pid": child.pid}, newline=True))
            facts["child_record"] = "written"
            step = "setup"
            selector = selectors.DefaultSelector()
            for stream, sink in ((child.stdout, out), (child.stderr, err)):
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ, sink)
            step = "collect"
            facts["stage"] = _collect(selector, deadline - TRACE_KILL_OBSERVE_S)
            if facts["stage"] is None:
                step = "exit"
                try:
                    returncode = child.wait(timeout=max(deadline - TRACE_KILL_OBSERVE_S - _monotonic(), 0))
                except subprocess.TimeoutExpired:
                    facts["stage"] = "deadline"
                else:
                    if type(returncode) is int:
                        facts.update(returncode=returncode, termination="observed")
                    else:                             # not an exit status: never taken as an observed end
                        facts.update(stage="exit", primary_fault="ReturnCodeInvalid")
        except _NotStarted as exc:                    # the deadline ended, or the fence moved, before any child
            facts.update(stage=exc.stage, termination="not_started")
        except BaseException as exc:  # noqa: BLE001 - the primary fault is kept; an interruption is re-raised below
            primary = exc
            facts.update(stage=step, primary_fault=type(exc).__name__)
            if child is None and step == "claim_record":
                facts["termination"] = "not_started"
                if facts["fence_claim"] == "publishing":
                    published = exc.published if isinstance(exc, FenceWriteError) else getattr(
                        exc, "fence_published", None)
                    facts["fence_claim"] = {False: "failed_unpublished", True: "failed_published"}.get(
                        published, "failed_unknown")
                race = isinstance(exc, FenceWriteError) and exc.step == "link" and exc.cause == "FileExistsError"
            elif child is None and step == "start" and isinstance(exc, OSError):
                facts["termination"] = "not_started"  # Popen's own start-failure report (see "What is assumed")
        if child is not None:                         # each cleanup step guarded on its own; the rest still runs
            if facts["stage"] is not None:
                try:
                    _stop(child, deadline, facts, fault)
                except BaseException as exc:  # noqa: BLE001 - stop fault recorded; the finalization still runs
                    fault("stop", exc)
            try:
                _finalize(child, selector, fault)
            except BaseException as exc:  # noqa: BLE001 - a finalization fault is recorded; the hold still applies
                fault("finalize", exc)
    except BaseException as exc:  # noqa: BLE001 - an inter-step supervision fault is recorded; the default hold stays
        fault("supervision", exc)
    finally:                                          # whatever escaped above, an end not established stays held
        stdout, stderr = b"".join(out), b"".join(err)     # at most TRACE_OUTPUT_MAX bytes together
        facts.update(stdout_bytes=len(stdout), stderr_bytes=len(stderr),
                     stderr_head=stderr[:TRACE_DIAGNOSTIC_MAX].decode("utf-8", "replace"))
        if facts["stage"] is None and facts["cleanup_faults"]:
            facts["stage"] = "finalize"
        facts["deadline_overrun"] = facts["deadline_overrun"] or _monotonic() >= deadline
        if facts["stage"] is None and facts["deadline_overrun"]:
            facts["stage"] = "overrun"                # an overrun observed only at the end still refuses (D-O)
        if facts["termination"] == "running":
            facts["termination"] = "unknown"
        established = claimed and _record_end(fence, facts, nonce, stderr, binding, fault)
        if facts["stage"] is None and facts["fence_end"] != "published":
            facts["stage"] = "fence_end"              # a publication fault fails the trace even if the end is known
        if _monotonic() >= deadline:                  # after the end record, which keeps its earlier reading (D-O)
            facts["deadline_overrun"] = True
            if facts["stage"] is None:
                facts["stage"] = "overrun"
        known = established and facts["termination"] in ("observed", "not_started")
        if not known:
            facts["hold"] = TRACE_HOLD
        _HELD[:] = [held for held in _HELD if held is not claim] + ([] if known else [_frozen(facts)])
    interruption = pending[0] if pending else None
    if interruption is None and primary is not None and not isinstance(primary, Exception):
        interruption = primary
    if interruption is not None:
        interruption.trace_supervision = _frozen(facts)
        if primary is not None and primary is not interruption:
            interruption.__context__ = primary
        raise interruption
    if facts["stage"] is not None:
        reason = None
        if facts["stage"] == "claim_record":
            reason = "trace_held" if race else "trace_fence_invalid"
        raise TraceFailure(facts, reason) from primary
    return _frozen(facts), stdout, stderr


def candidate_import_trace(entries: tuple[str, ...] = TRACE_ENTRIES) -> dict:
    """The project source files that importing the two fixed reviewed entries loads, with their SHA-256: one fixed
    Linux child with the four fixed environment values and, under the selector, one validated owner context (see the
    child's context above), fenced, bounded and supervised while it runs. A candidate report only."""
    refuse_unless(entries == TRACE_ENTRIES, "trace_entry_invalid", "only the fixed reviewed entries are traced")
    root = _source_root()
    checked = _child_context()                        # before any fence work or child; refuses on any doubt
    env = {**checked[1], "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
           "PYTHONNOUSERSITE": "1"}                   # the four fixed values last: never replaced by an inherited one
    refuse_unless(_child_context() == checked, "trace_context_changed",
                  "the child context changed between its validation and the handoff")
    facts, stdout, _stderr = _run_child(_trace_argv(), cwd=root, env=env)
    if facts["returncode"] != 0:
        raise TraceFailure({**facts, "stage": "exit"})            # the child's own facts, its pid included
    package = root / "cxr_audit"
    files, excluded = {}, set()
    try:
        observed = json.loads(stdout)
        runtime = {"implementation": observed["implementation"], "version": observed["version"]}
        for name, file in observed["loaded"]:
            path = Path(file).resolve() if type(file) is str else None
            if path is not None and path.is_relative_to(package):
                files[path.relative_to(root).as_posix()] = sha256_hex(path.read_bytes())
            else:
                excluded.add(name.split(".")[0])
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise RehearsalRefusal("trace_failed", "the import-trace output is not the fixed report") from None
    return {
        "schema": TRACE_SCHEMA,
        "status": TRACE_STATUS,
        "entries": list(TRACE_ENTRIES),
        "scope": ("execution of the fixed import entries only: the import machinery and the imported modules' "
                  "initialization ran; no rehearsal, plan or GPU function body and no unexecuted branch was exercised"),
        "runtime": runtime,
        "build": "not observed by the trace; the runner pins the image",
        "output_limit": "1 MiB of stdout and stderr combined, enforced while collecting",
        "project_files": [{"path": path, "sha256": digest} for path, digest in sorted(files.items())],
        "excluded_top_level_modules": sorted(excluded),
        "excluded_rule": "standard-library, dependency and file-less modules are excluded and only named",
        "production_allowlist": list(SOURCE_ALLOWLIST),
    }


def run_plan(*, terms: str | None, terms_sha256: str | None, trace_report: str | None) -> dict:
    """The CLI's ``rehearsal --mode plan``: the plan report, and the candidate trace written exclusively to a new file
    when one is named. Nothing else is written. A held process or an open or invalid trace fence refuses before any
    heavy import or arithmetic, whether or not a trace is requested."""
    from cxr_audit import config
    from cxr_audit.cloud.rehearsal_frame import generated_weights_length
    from cxr_audit.cloud.rehearsal_store import raw_exclusive, read_final
    from cxr_audit.cloud.rehearsal_terms import RECORD_MAX

    refuse_unless(bool(terms) and bool(terms_sha256), "terms_missing", "the plan needs a pinned terms record")
    terms_raw = read_final(terms, limit=RECORD_MAX).raw                 # refuses as the strict record reader does
    if trace_report is not None:
        refuse_unless(not os.path.lexists(trace_report), "trace_exists", "the trace report path already exists")
    cloud_raw = config.v4_config_path("cloud").read_bytes()
    read_terms(terms_raw, terms_sha256, purpose=REHEARSAL_PURPOSE)      # both pins refuse before any heavy import
    pinned_configured_rate(cloud_raw)
    _fence_precheck(for_trace=trace_report is not None)                  # read-only; before any heavy import
    report = plan_report(terms_raw=terms_raw, terms_sha256=terms_sha256, cloud_raw=cloud_raw,
                         weights_lengths={fit: generated_weights_length(fit) for fit in FITS})   # lazy torch
    if trace_report is not None:
        receipt = raw_exclusive(Path(trace_report), canonical_bytes(candidate_import_trace(), newline=True))
        report["candidate_import_trace"] = {"status": TRACE_STATUS, "sha256": receipt["sha256"],
                                            "bytes": receipt["bytes"]}
    return report


__all__ = ["PLAN_SCHEMA", "TRACE_ENTRIES", "TRACE_SCHEMA", "TRACE_STATUS", "UNAVAILABLE", "TraceFailure",
           "candidate_import_trace", "plan_report", "run_plan"]
