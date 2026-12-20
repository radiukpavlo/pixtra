"""Minimal two-fit rehearsal: the remote synthetic payload as ONE standalone, stdlib-only file (root 1551, F2; U3
successor, root 1834).

Rulings: ``reviews/20261031-1551_MINIMAL1524_ROOT_F2_SINGLE_FILE_TL120_TS60_PREPARATION_ONLY.md`` and
``reviews/20261031-1834_M3_U3_MANAGER_SOURCE_SEAM_CLOSED_EXACT_PAYLOAD_SUCCESSOR_SOURCE_ONLY.md``. This file is the
whole proposed public code-transfer set. A future private child may, after L1, load it under the standalone module
name ``rehearsal_minimal_payload`` (empty ``__package__``, exact ``__file__``) so that the pinned SDK can select FILE
mode for :func:`rehearse_fit`. No loader, upload, mount or call exists yet, and nothing here is qualified.

* **Standalone and data-free at import.** Only ``datetime``, ``hashlib``, ``json``, ``re``, ``secrets`` and ``sys``
  from the standard library are imported; no ``cxr_audit``, Modal or third-party module. Importing the file defines
  constants, one exception class and functions only. Nothing here reads a file, env variable, network or process, and
  nothing reads the clock, the random source or the worker runtime at import.
* **Worker-reported marker (U3).** The caller passes only the run, the fit and the frame cap. Inside the same call
  the payload reads the already loaded worker runtime modules (exactly the three names in ``RUNTIME_MODULES``, from
  ``sys.modules`` only; it never loads, builds or wraps them) and binds: the raw active IO manager and lifecycle
  singletons and their link; the live task ID; a concurrency profile of exactly one; the one current, non-batched,
  unexited and uncancelled input context; its input and call IDs, equal to this call's context getters; a retry count
  of 0; and this very ``rehearse_fit`` as the context's callable. Only then does it read the clock once and draw one
  128-bit nonce, build the marker and check it with the unchanged marker checker. The marker is a WORKER-REPORTED
  local observation, not provider-origin proof: these checks do not authenticate the runtime, its source or its clock.
* **Worker SDK version (binding B3 commit 6; PI FINAL 20261112-0918 Q17 = B, -0945; requests/20261112-074600Z
  item 4).** Right after the runtime bind, the payload reads ``__version__`` of the already loaded ``modal`` module
  from ``sys.modules`` only (never an import), requires the fixed grammar (digits and dots, at most 32 characters)
  and puts it in the marker as ``worker_sdk_version`` (marker schema ``/2``). Anything else refuses with the one fixed
  code ``worker_sdk_invalid``. The value is WORKER-REPORTED, not provider proof.
* **Ownership re-read before every return.** Just before returning a weights or a ``payload_over_cap`` frame, the
  payload reads the runtime again and requires the same module, class, singleton, link, context and callable objects
  (identity, not equality) and the same task, input and call IDs, profile and retry state, and the same ``modal``
  module object with the same version.
* **Byte-equivalent to the reviewed sources, duplicated on purpose.** The 8 MiB payload is the SHA-256 counter-block
  stream of ``cxr_audit.cloud.rehearsal_minimal.payload_bytes``. Given the marker, the frame is the
  ``MAGIC || len(Hd) || Hd || W`` weights frame of ``cxr_audit.cloud.rehearsal_frame.weight_frame``: the same
  canonical header, the same marker checks and the same ``payload_over_cap`` refusal frame when the frame exceeds the
  cap. The client still verifies every received frame with the reviewed ``verify_frame``.
* **Bounded, fixed diagnostics.** A malformed, boolean or out-of-range argument raises :class:`PayloadRefusal` with a
  fixed code and message before any runtime read or payload byte. A missing, unexpected or changed runtime, clock or
  nonce refuses with a fixed code too; that refusal carries no ID, path or native exception text and no chained or
  context exception. The frame cap is at most the 256 MiB per-fit byte envelope. The returned frame is always about
  8 MiB, above the pinned 2 MiB inline output threshold, so any future download takes the provider's output-blob
  route, which is not qualified.
* **Step A: one fixed code per runtime value check (PI FINAL 20261114-1823; requests/20261114-160818Z and
  -162500Z).** M2 refused ``runtime_invalid`` on a real worker without saying which check failed. Each value check
  C1-C10 of the runtime bind now raises its own fixed code (``runtime_invalid_<check>``; an ID check also says whether
  the value is not text, longer than the 128-character bound, or empty or outside the grammar). Every check keeps its
  exact meaning, so nothing is relaxed, and a code carries no ID, value, path or native text. Any other fault inside
  the bind (C11) still refuses ``runtime_invalid``, and the re-read before a return still refuses ``runtime_changed``.
* **Step B diagnostic split (PI FINAL 20261115-1126, option A; requests/20261115-092800Z).** M1R refused
  ``runtime_invalid_input_id_chars`` on a real worker although the dashboard's input ID shape (``in-`` + 26
  uppercase letters and digits) fullmatches the unchanged grammar, so the worker's value differed. The one "chars"
  outcome of each ID check is split into fixed rule codes that name which rule the text breaks, never the text: empty;
  a non-ASCII character; a first character that is not an ASCII letter or digit; else the first later character
  outside the grammar, as a colon, a dot, a slash, ASCII whitespace or another ASCII character. The grammar, the
  length bound and every other check are unchanged, so nothing is relaxed.
* **Step C colon rule (PI FINAL 20261115-1744, option A).** M1R2 refused ``runtime_invalid_input_id_colon`` on a
  real worker: this call's input ID, as the worker runtime holds it, contains a colon. For this call's input ID and
  function call ID only (never the task ID), a text of at most PROVIDER_ID_MAX ASCII characters that starts with an
  ASCII letter or digit, contains a colon, and whose every character outside ``[A-Za-z0-9_-]`` is a colon now passes
  C4, and the marker records ``None`` for that ID (the marker checker already allows both IDs to be null). C5-C9
  still compare the raw value exactly, and the re-read before a return compares the raw IDs. Any other break still
  refuses with its Step B rule code. The task ID check, ``_PROVIDER_ID``, the marker checker, the frame and
  ``_contained`` are unchanged. This is the one relaxation the PI approved, and nothing wider.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import secrets
import sys

MAGIC = b"CXRRH01\n"
FRAME_SCHEMA = "cxr_audit.rehearsal_frame/1"
FIT_SCHEMA = "cxr_audit.rehearsal_fit/1"
MARKER_SCHEMA = "cxr_audit.rehearsal_attempt/2"   # commit 6: /1 plus the worker-reported worker_sdk_version
FITS = ("convnext_tiny", "resnet50")
FRAME_PREFIX = 16                       # MAGIC plus the 8-byte big-endian header length
HEADER_MAX = 64 * 2**10
PAYLOAD_BYTES = 8 * 2**20
F_CAP_MAX = 256 * 2**20                 # the per-fit byte envelope: no frame cap above it
PAYLOAD_OVER_CAP = "payload_over_cap"
MARKER_FIELDS = frozenset({"schema", "run_id", "fit", "task_id", "input_id", "function_call_id", "container_utc",
                           "nonce", "worker_sdk_version"})
SDK_MODULE = "modal"
WORKER_SDK_VERSION_MAX = 32
_WORKER_SDK_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_NONCE = re.compile(r"[0-9a-f]{32}")
_CONTAINER_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?Z")
RUNTIME_MODULES = ("modal._runtime.container_io_manager", "modal._runtime.task_lifecycle_manager",
                   "modal._runtime.execution_context")
RUNTIME_MISSING = "runtime_missing"
RUNTIME_INVALID = "runtime_invalid"
RUNTIME_CHANGED = "runtime_changed"
CLOCK_INVALID = "clock_invalid"
ENTROPY_INVALID = "entropy_invalid"
WORKER_SDK_INVALID = "worker_sdk_invalid"
# Step A: one fixed code per runtime value check of _read_runtime (C1-C10); RUNTIME_INVALID stays the C11 fallback.
RUNTIME_INVALID_LIFECYCLE = "runtime_invalid_lifecycle"        # C1
RUNTIME_INVALID_CONCURRENCY = "runtime_invalid_concurrency"    # C3
RUNTIME_INVALID_CURRENT = "runtime_invalid_current"            # C5 and C6
RUNTIME_INVALID_FLAGS = "runtime_invalid_flags"                # C7
RUNTIME_INVALID_SOLE = "runtime_invalid_sole"                  # C8
RUNTIME_INVALID_MATCH = "runtime_invalid_match"                # C9, the IDs
RUNTIME_INVALID_RETRY = "runtime_invalid_retry"                # C9, the retry count
RUNTIME_INVALID_CALLABLE = "runtime_invalid_callable"          # C10
PROVIDER_ID_MAX = 128                                          # the length bound of _PROVIDER_ID
# C2 (task ID) and C4 (input and call IDs): (role, shape) -> code. Shapes: "none" (absent or not text), "long" (over
# PROVIDER_ID_MAX characters), and, for any other text outside _PROVIDER_ID, the one rule it breaks (Step B, FINAL
# 20261115-1126): "empty"; "non_ascii" (any non-ASCII character); "first" (the first character is not an ASCII
# letter or digit); else the first later character outside [A-Za-z0-9_-]: "colon", "dot", "slash", "space" (ASCII
# whitespace) or "other_ascii". Every code and message is a fixed literal built from the two tables below.
_ID_ROLES = {"task_id": "the live task ID", "input_id": "this call's input ID",
             "call_id": "this call's function call ID"}
_ID_SHAPES = {
    "none": "is absent or not text",
    "long": "is longer than 128 characters",
    "empty": "is empty",
    "non_ascii": "contains a non-ASCII character",
    "first": "does not start with an ASCII letter or digit",
    "colon": "contains a colon",
    "dot": "contains a dot",
    "slash": "contains a slash",
    "space": "contains ASCII whitespace",
    "other_ascii": "contains another ASCII character outside the provider ID grammar",
}
_ID_CODES = {(role, shape): f"runtime_invalid_{role}_{shape}" for role in _ID_ROLES for shape in _ID_SHAPES}
_ID_ALNUM = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
_ID_REST = _ID_ALNUM | frozenset("_-")                         # the characters _PROVIDER_ID allows after the first
_ID_PUNCT = {":": "colon", ".": "dot", "/": "slash", " ": "space", "\t": "space", "\n": "space", "\r": "space",
             "\x0b": "space", "\x0c": "space"}
_MESSAGES = {
    RUNTIME_MISSING: "a preloaded worker runtime module, class, getter or singleton is missing or unexpected",
    RUNTIME_INVALID: "the worker runtime is not one sole, non-batched, first-attempt call of this function",
    RUNTIME_CHANGED: "the worker runtime changed before the frame was returned",
    CLOCK_INVALID: "the worker clock gave no valid UTC time",
    ENTROPY_INVALID: "the worker random source gave no valid nonce",
    WORKER_SDK_INVALID: "the preloaded worker SDK module gave no version of digits and dots of at most 32 characters",
    RUNTIME_INVALID_LIFECYCLE: "the worker IO manager is not linked to the task lifecycle singleton",
    RUNTIME_INVALID_CONCURRENCY: "the worker IO manager's maximum or target concurrency is not exactly 1",
    RUNTIME_INVALID_CURRENT: "the worker does not hold exactly one current input context, under this call's input ID",
    RUNTIME_INVALID_FLAGS: "the current input context is batched, exited or cancelled",
    RUNTIME_INVALID_SOLE: "the current input context does not hold exactly one input, call, retry count and argument",
    RUNTIME_INVALID_MATCH: "the current input context's input or call ID differs from this call's context getters",
    RUNTIME_INVALID_RETRY: "the current input context's retry count is not exactly 0 (not the first attempt)",
    RUNTIME_INVALID_CALLABLE: "the current input context's function is not this rehearse_fit",
    **{code: f"{_ID_ROLES[role]} {_ID_SHAPES[shape]}" for (role, shape), code in _ID_CODES.items()},
}


class PayloadRefusal(ValueError):
    """A refusal with a fixed code; the message never echoes an input."""

    def __init__(self, reason: str, message: str):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


def _require(ok: object, reason: str, message: str) -> None:
    if not ok:
        raise PayloadRefusal(reason, message)


def _check_run_fit(run_id: object, fit: object) -> None:
    _require(type(run_id) is str and _RUN_ID.fullmatch(run_id) is not None, "run_invalid",
             "the run ID must be a short identifier")
    _require(type(fit) is str and fit in FITS, "fit_invalid", "the fit must be convnext_tiny or resnet50")


def _provider_id(value: object, *, nullable: bool) -> bool:
    return (nullable and value is None) or (type(value) is str and _PROVIDER_ID.fullmatch(value) is not None)


def _container_utc(value: object) -> bool:
    if type(value) is not str or _CONTAINER_UTC.fullmatch(value) is None:
        return False
    try:
        datetime.datetime.strptime(value[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.UTC)      # a calendar check, not a clock read
    except ValueError:
        return False
    return True


def _sdk_version(value: object) -> bool:
    return (type(value) is str and len(value) <= WORKER_SDK_VERSION_MAX
            and _WORKER_SDK_VERSION.fullmatch(value) is not None)


def _check_marker(doc: object, *, run_id: str, fit: str) -> None:
    _require(type(doc) is dict and set(doc) == MARKER_FIELDS and doc["schema"] == MARKER_SCHEMA, "marker_invalid",
             "not an exact rehearsal attempt marker")
    _require(doc["run_id"] == run_id and doc["fit"] == fit, "marker_identity", "the marker names another run or fit")
    _require(_provider_id(doc["task_id"], nullable=False) and _provider_id(doc["input_id"], nullable=True)
             and _provider_id(doc["function_call_id"], nullable=True) and _container_utc(doc["container_utc"])
             and type(doc["nonce"]) is str and _NONCE.fullmatch(doc["nonce"]) is not None,
             "marker_invalid", "the marker's IDs, time or nonce are malformed")
    _require(_sdk_version(doc["worker_sdk_version"]), WORKER_SDK_INVALID, _MESSAGES[WORKER_SDK_INVALID])


def _canonical(obj: dict) -> bytes:
    """Sorted keys, compact separators, UTF-8 without escapes; every value here is null, a boolean, an int or a str."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _header(kind: str, *, run_id: str, fit: str, marker: dict, extra: dict) -> bytes:
    fit_record = {"schema": FIT_SCHEMA, "synthetic": True, "architecture": fit, "run_id": run_id, "fit": fit}
    raw = _canonical({"schema": FRAME_SCHEMA, "kind": kind, "run_id": run_id, "fit": fit, "marker": marker,
                      "fit_record": fit_record, **extra})
    _require(len(raw) <= HEADER_MAX, "header_too_large", "the header exceeds 64 KiB")
    return raw


def _frame(header: bytes, payload: bytes) -> bytes:
    return MAGIC + len(header).to_bytes(8, "big") + header + payload


def _payload(run_id: str, fit: str) -> bytes:
    """The fit's synthetic payload: SHA-256 counter blocks of ``run_id/fit``, exactly 8 MiB."""
    seed = f"{run_id}/{fit}".encode()
    return b"".join(hashlib.sha256(seed + i.to_bytes(8, "big")).digest() for i in range(PAYLOAD_BYTES // 32))


_MODULE = type(sys)
_FUNCTION = type(_require)


def _need(ok: object, reason: str) -> None:
    _require(ok, reason, _MESSAGES[reason])


def _module(name: str) -> object:
    """An already loaded worker runtime module, taken from ``sys.modules`` only; it is never loaded here."""
    module = sys.modules.get(name)
    _need(type(module) is _MODULE and vars(module).get("__name__") == name, RUNTIME_MISSING)
    return module


def _class(module: object, name: str) -> type:
    cls = vars(module).get(name)
    _need(type(cls) is type and cls.__name__ == name and vars(cls).get("__module__") == vars(module)["__name__"],
          RUNTIME_MISSING)
    return cls


def _getter(module: object, name: str) -> object:
    getter = vars(module).get(name)
    _need(type(getter) is _FUNCTION and getter.__name__ == name and getter.__module__ == vars(module)["__name__"],
          RUNTIME_MISSING)
    return getter


def _singleton(cls: type) -> object:
    """The raw class-level singleton itself, of exactly that class: no wrapper and no construction."""
    obj = vars(cls).get("_singleton")
    _need(type(obj) is cls, RUNTIME_MISSING)
    return obj


def _flag(state: dict, cls: type, name: str) -> object:
    return state[name] if name in state else vars(cls).get(name)


def _sole(value: object) -> object:
    """The one element of an exact list or tuple (the runtime unzips its inputs into tuples)."""
    _need(type(value) in (list, tuple) and len(value) == 1, RUNTIME_INVALID_SOLE)
    return value[0]


def _id_shape(value: object) -> str | None:
    """None for a provider ID (exactly ``_provider_id(value, nullable=False)``); otherwise which part fails: "none"
    (absent or not text), "long" (over PROVIDER_ID_MAX characters) or, for other text, the rule ``_id_rule`` names.
    Only fixed checks; the value itself is never kept or echoed."""
    if _provider_id(value, nullable=False):
        return None
    if type(value) is not str:
        return "none"
    return "long" if len(value) > PROVIDER_ID_MAX else _id_rule(value)


def _id_rule(value: str) -> str:
    """Step B (FINAL 20261115-1126): the one rule an exact str of at most PROVIDER_ID_MAX characters that is outside
    _PROVIDER_ID breaks, in this order: "empty"; "non_ascii"; "first" (not an ASCII letter or digit); else the first
    later character outside ``_ID_REST``, by ``_ID_PUNCT`` or "other_ascii". Such a text always has one; the
    ``other_ascii`` default for ``None`` is unreachable (a text with no such character fullmatches _PROVIDER_ID).
    Only membership tests on an exact str, so nothing here can raise; nothing of the value is kept or echoed."""
    if not value:
        return "empty"
    if not value.isascii():
        return "non_ascii"
    if value[0] not in _ID_ALNUM:
        return "first"
    bad = next((ch for ch in value[1:] if ch not in _ID_REST), None)
    return _ID_PUNCT.get(bad, "other_ascii")


def _need_id(value: object, role: str) -> None:
    shape = _id_shape(value)
    if shape is not None:
        _need(False, _ID_CODES[(role, shape)])


def _colon_only(value: object) -> bool:
    """Step C (FINAL 20261115-1744): an exact str of at most PROVIDER_ID_MAX ASCII characters that starts with an
    ASCII letter or digit, contains a colon, and whose every character outside ``_ID_REST`` is a colon. Such a text
    is never a provider ID (it contains a colon). Only type, length and membership tests on an exact str, so
    nothing here can raise; nothing of the value is kept or echoed."""
    return (type(value) is str and 0 < len(value) <= PROVIDER_ID_MAX and value.isascii() and value[0] in _ID_ALNUM
            and ":" in value and all(ch in _ID_REST or ch == ":" for ch in value))


def _need_call_id(value: object, role: str) -> None:
    """C4 for this call's input and call IDs: a provider ID or (Step C) a colon-only text passes; any other value
    refuses with its Step B rule code, exactly as ``_need_id``."""
    if not _colon_only(value):
        _need_id(value, role)


def _marker_id(value: str) -> str | None:
    """The marker's value for an input or call ID that passed C4: ``None`` for a colon-only text (Step C), else
    the provider ID itself, unchanged."""
    return None if _colon_only(value) else value


def _read_runtime() -> tuple[tuple, tuple]:
    """One snapshot of this call's runtime: the bound objects (compared by identity) and the IDs (by value)."""
    io_module, lifecycle_module, context_module = (_module(name) for name in RUNTIME_MODULES)
    io_class, context_class = _class(io_module, "_ContainerIOManager"), _class(io_module, "IOContext")
    lifecycle_class = _class(lifecycle_module, "_TaskLifecycleManager")
    _need(vars(io_module).get("_TaskLifecycleManager") is lifecycle_class
          and vars(context_module).get("_TaskLifecycleManager") is lifecycle_class
          and vars(context_module).get("_ContainerIOManager") is io_class, RUNTIME_MISSING)
    input_getter = _getter(context_module, "current_input_id")
    call_getter = _getter(context_module, "current_function_call_id")
    io, lifecycle = _singleton(io_class), _singleton(lifecycle_class)
    io_state = vars(io)
    _need(io_state.get("_task_lifecycle_manager") is lifecycle, RUNTIME_INVALID_LIFECYCLE)                # C1
    task_id = vars(lifecycle).get("task_id")                     # read live on every call, never cached
    _need_id(task_id, "task_id")                                                                          # C2
    _need(all(type(io_state.get(name)) is int and io_state[name] == 1
              for name in ("_max_concurrency", "_target_concurrency")), RUNTIME_INVALID_CONCURRENCY)      # C3
    input_id, call_id = input_getter(), call_getter()            # this call's context, never the manager's own field
    _need_call_id(input_id, "input_id")                                                                   # C4
    _need_call_id(call_id, "call_id")                                     # Step C: colon-only passes, marker None
    current = io_state.get("current_inputs")
    _need(type(current) is dict and len(current) == 1, RUNTIME_INVALID_CURRENT)                           # C5
    [(key, context)] = current.items()
    _need(type(key) is str and key == input_id and type(context) is context_class, RUNTIME_INVALID_CURRENT)  # C6
    state = vars(context)
    _need(state.get("_is_batched") is False and _flag(state, context_class, "_exited") is False
          and _flag(state, context_class, "_cancel_issued") is False, RUNTIME_INVALID_FLAGS)              # C7
    sole_input, sole_call = _sole(state.get("input_ids")), _sole(state.get("function_call_ids"))          # C8
    retry = _sole(state.get("retry_counts"))
    _sole(state.get("function_inputs"))                          # the one argument item of this call
    _need(type(sole_input) is str and sole_input == input_id and type(sole_call) is str and sole_call == call_id,
          RUNTIME_INVALID_MATCH)                                                                          # C9
    _need(type(retry) is int and retry == 0, RUNTIME_INVALID_RETRY)
    function = state.get("finalized_function")
    entry = function.callable                                    # an absent function refuses RUNTIME_INVALID (C11)
    _need(entry is rehearse_fit, RUNTIME_INVALID_CALLABLE)                                                # C10
    return ((io_module, lifecycle_module, context_module, io_class, context_class, lifecycle_class, input_getter,
             call_getter, io, lifecycle, current, context, function, entry), (task_id, input_id, call_id))


def _recheck(bound: tuple[tuple, tuple]) -> None:
    """The same runtime objects, by identity, and the same IDs, profile and retry state, just before a return."""
    objects, ids = _read_runtime()
    _need(len(objects) == len(bound[0]) and all(a is b for a, b in zip(objects, bound[0], strict=True))
          and ids == bound[1], RUNTIME_CHANGED)


def _worker_sdk() -> tuple[object, str]:
    """The already loaded worker SDK module, taken from ``sys.modules`` only (never imported here), and its
    ``__version__`` in the fixed grammar. Returns (module, version); the module is compared by identity later."""
    module = sys.modules.get(SDK_MODULE)
    _need(type(module) is _MODULE and vars(module).get("__name__") == SDK_MODULE, WORKER_SDK_INVALID)
    version = vars(module).get("__version__")
    _need(_sdk_version(version), WORKER_SDK_INVALID)
    return module, version


def _recheck_sdk(bound: tuple[object, str]) -> None:
    """The same ``modal`` module object, by identity, with the same version, just before a return."""
    module, version = _worker_sdk()
    _need(module is bound[0] and version == bound[1], RUNTIME_CHANGED)


def _worker_utc() -> str:
    """One read of the worker clock, as canonical UTC with at most 6 fractional digits and ``Z``."""
    now = datetime.datetime.now(datetime.UTC)
    _need(type(now) is datetime.datetime and now.tzinfo is datetime.UTC, CLOCK_INVALID)
    text = f"{now.year:04d}-{now.month:02d}-{now.day:02d}T{now.hour:02d}:{now.minute:02d}:{now.second:02d}"
    text += f".{now.microsecond:06d}Z" if now.microsecond else "Z"
    _need(_container_utc(text), CLOCK_INVALID)
    return text


def _worker_nonce() -> str:
    """One fresh 128-bit nonce from the worker's random source: 32 lowercase hex characters."""
    nonce = secrets.token_hex(16)
    _need(type(nonce) is str and _NONCE.fullmatch(nonce) is not None, ENTROPY_INVALID)
    return nonce


def _contained(read, *args, fault: str, keep: bool = True):
    """Run one runtime, clock or nonce read. Any failure becomes one fixed refusal, raised after the handler has
    finished, so no ID, path or native exception text and no chained or context exception travels with it."""
    reason = fault
    try:
        return read(*args)
    except PayloadRefusal as refusal:
        if keep and refusal.reason in _MESSAGES:
            reason = refusal.reason
    except Exception:  # noqa: BLE001 - every runtime, clock or nonce fault refuses with one fixed code
        reason = fault
    raise PayloadRefusal(reason, _MESSAGES[reason]) from None


def rehearse_fit(*, run_id: str, fit: str, f_cap: int) -> bytes:
    """The canonical weights frame of this fit's 8 MiB synthetic payload, or the ``payload_over_cap`` refusal frame
    when the weights frame would exceed ``f_cap``, carrying this call's worker-reported marker. Every argument is
    checked before any runtime read or payload byte, and the runtime is re-read before either frame is returned."""
    _require(type(f_cap) is int and f_cap > 0, "frame_cap_nonpositive", "F_cap must be a positive integer")
    _require(f_cap <= F_CAP_MAX, "frame_cap_too_large", "F_cap must be at most the 256 MiB per-fit envelope")
    _check_run_fit(run_id, fit)
    bound = _contained(_read_runtime, fault=RUNTIME_INVALID)
    sdk = _contained(_worker_sdk, fault=WORKER_SDK_INVALID)
    container_utc = _contained(_worker_utc, fault=CLOCK_INVALID)
    nonce = _contained(_worker_nonce, fault=ENTROPY_INVALID)
    task_id, input_id, call_id = bound[1]
    marker = {"schema": MARKER_SCHEMA, "run_id": run_id, "fit": fit, "task_id": task_id,
              "input_id": _marker_id(input_id), "function_call_id": _marker_id(call_id),
              "container_utc": container_utc, "nonce": nonce,
              "worker_sdk_version": sdk[1]}
    _check_marker(marker, run_id=run_id, fit=fit)
    weights = _payload(run_id, fit)
    header = _header("weights", run_id=run_id, fit=fit, marker=marker,
                     extra={"weights_length": len(weights), "weights_sha256": hashlib.sha256(weights).hexdigest()})
    if FRAME_PREFIX + len(header) + len(weights) > f_cap:
        out = _frame(_header("refusal", run_id=run_id, fit=fit, marker=marker,
                             extra={"reason": PAYLOAD_OVER_CAP}), b"")
    else:
        out = _frame(header, weights)
    _contained(_recheck, bound, fault=RUNTIME_CHANGED, keep=False)
    _contained(_recheck_sdk, sdk, fault=RUNTIME_CHANGED, keep=False)
    return out


__all__ = ["PayloadRefusal", "rehearse_fit"]
