"""Two-fit rehearsal frames: the weight and refusal frames, their bounded verifier and the weight sidecar.

Contract: REV4 section 7.3 under ruling B1 of ``reviews/20261024_two_fit_rehearsal_REV4_integrator_disposition.md``.
The digest domains are non-circular:

* **W**, the weight bytes: exactly what ``torch.save(state_dict, buffer)`` writes. ``weights_length`` is len(W) and
  ``weights_sha256`` is SHA-256(W); it is the only digest computed inside the container.
* **Hd**, the header: canonical JSON (sorted keys, compact separators, UTF-8, no float, no NaN, no duplicate keys) of
  at most 64 KiB. It holds no digest of itself or of the frame.
* **The frame**: ``MAGIC`` (8 bytes) || len(Hd) (8-byte big-endian) || Hd || W, with W only for kind ``"weights"``.
* **frame_sha256**: SHA-256 of the complete received frame, computed locally after receipt and recorded in J3 out of
  band (:mod:`cxr_audit.cloud.rehearsal_journal`). It never appears inside a frame.

:func:`verify_frame` is bounded before any parsing, requires the exact header keys, types and ranges, a recognized
kind and the marker's identity, and never deserializes torch data. Binding B3 commit 6: the marker is either the
exact /1 marker or the exact /2 marker, which adds the worker-reported ``worker_sdk_version``. Only the generated-length helpers import torch,
lazily, on the CPU.
"""
from __future__ import annotations

import datetime
import io
import re
from dataclasses import dataclass
from typing import Any

from cxr_audit.cloud.rehearsal_terms import (
    FITS,
    FRAME_PREFIX,
    HEADER_MAX,
    RehearsalRefusal,
    canonical_bytes,
    check_run_fit,
    parse_strict,
    refuse_unless,
    sha256_hex,
)

MAGIC = b"CXRRH01\n"
FRAME_SCHEMA = "cxr_audit.rehearsal_frame/1"
FIT_SCHEMA = "cxr_audit.rehearsal_fit/1"
MARKER_SCHEMA = "cxr_audit.rehearsal_attempt/1"
MARKER_PREFIX = "CXR_REHEARSAL_ATTEMPT "
MARKER_LINE_MAX = 4096
KINDS = ("weights", "refusal")
REFUSAL_REASONS = ("payload_over_cap", "deadline", "startup", "internal")
COMMON_FIELDS = frozenset({"schema", "kind", "run_id", "fit", "marker", "fit_record"})
HEADER_FIELDS = {"weights": COMMON_FIELDS | {"weights_length", "weights_sha256"},
                 "refusal": COMMON_FIELDS | {"reason"}}
MARKER_FIELDS = frozenset({"schema", "run_id", "fit", "task_id", "input_id", "function_call_id", "container_utc",
                           "nonce"})
# Binding B3 commit 6 (PI FINAL 20261112-0945; requests/20261112-074600Z item 4): the minimal payload's marker adds
# ONE worker-reported field, the worker's SDK version, under its own schema. The /1 marker stays exactly as it was
# for every other user of this module; the launcher alone requires /2.
MARKER_SCHEMA_V2 = "cxr_audit.rehearsal_attempt/2"
MARKER_FIELDS_V2 = MARKER_FIELDS | {"worker_sdk_version"}
WORKER_SDK_VERSION_MAX = 32
WORKER_SDK_INVALID = "worker_sdk_invalid"
_WORKER_SDK_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_NONCE = re.compile(r"[0-9a-f]{32}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_CONTAINER_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(\.[0-9]{1,6})?Z")


class FrameRefusal(RehearsalRefusal):
    """A frame refused at a numbered step of REV4 section 7.3.3."""

    def __init__(self, step: int, reason: str, message: str):
        super().__init__(reason, f"step {step}: {message}")
        self.step = step


def _provider_id(value: Any, *, nullable: bool) -> bool:
    return (nullable and value is None) or (type(value) is str and _PROVIDER_ID.fullmatch(value) is not None)


def _container_utc(value: Any) -> bool:
    if type(value) is not str or _CONTAINER_UTC.fullmatch(value) is None:
        return False
    try:
        datetime.datetime.strptime(value[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.UTC)
    except ValueError:
        return False
    return True


def worker_sdk_version_ok(value: Any) -> bool:
    """The fixed grammar of a worker-reported SDK version: digits and dots only (``1.6.1``), at most 32 characters."""
    return (type(value) is str and len(value) <= WORKER_SDK_VERSION_MAX
            and _WORKER_SDK_VERSION.fullmatch(value) is not None)


# ---- the attempt marker (REV3 section 4.5) ----

def check_marker(doc: Any, *, run_id: str, fit: str) -> dict:
    """The exact marker of one attempt of this run and fit: its task ID, optional input and call IDs, container UTC
    time and a fresh 128-bit nonce. Commit 6: a /2 marker has exactly one more field, the worker-reported SDK version
    (``worker_sdk_version_ok``; a malformed one refuses ``worker_sdk_invalid``). A WORKER-REPORTED value, not
    provider proof."""
    refuse_unless(type(doc) is dict and ((set(doc) == MARKER_FIELDS and doc["schema"] == MARKER_SCHEMA)
                                         or (set(doc) == MARKER_FIELDS_V2 and doc["schema"] == MARKER_SCHEMA_V2)),
                  "marker_invalid", "not an exact rehearsal attempt marker")
    refuse_unless(doc["run_id"] == run_id and doc["fit"] == fit, "marker_identity",
                  "the marker names another run or fit")
    refuse_unless(_provider_id(doc["task_id"], nullable=False) and _provider_id(doc["input_id"], nullable=True)
                  and _provider_id(doc["function_call_id"], nullable=True) and _container_utc(doc["container_utc"])
                  and type(doc["nonce"]) is str and _NONCE.fullmatch(doc["nonce"]) is not None,
                  "marker_invalid", "the marker's IDs, time or nonce are malformed")
    if doc["schema"] == MARKER_SCHEMA_V2:
        refuse_unless(worker_sdk_version_ok(doc["worker_sdk_version"]), WORKER_SDK_INVALID,
                      "the marker's worker SDK version is not digits and dots of at most 32 characters")
    return doc


def make_marker(*, run_id: str, fit: str, task_id: str, input_id: str | None, function_call_id: str | None,
                container_utc: str, nonce: str, worker_sdk_version: str | None = None) -> dict:
    """A /1 marker, or (commit 6) a /2 marker when ``worker_sdk_version`` is given."""
    check_run_fit(run_id, fit)
    doc = {"schema": MARKER_SCHEMA, "run_id": run_id, "fit": fit, "task_id": task_id, "input_id": input_id,
           "function_call_id": function_call_id, "container_utc": container_utc, "nonce": nonce}
    if worker_sdk_version is not None:
        doc.update(schema=MARKER_SCHEMA_V2, worker_sdk_version=worker_sdk_version)
    return check_marker(doc, run_id=run_id, fit=fit)


def marker_line(marker: dict) -> str:
    return MARKER_PREFIX + canonical_bytes(marker, newline=False).decode("utf-8")


def parse_marker_line(line: Any, *, run_id: str, fit: str) -> dict:
    """One streamed ``CXR_REHEARSAL_ATTEMPT <canonical JSON>`` line: supporting evidence, never the census."""
    refuse_unless(type(line) is str and line.startswith(MARKER_PREFIX) and len(line) <= MARKER_LINE_MAX,
                  "marker_invalid", "not a bounded marker line")
    try:
        raw = line[len(MARKER_PREFIX):].encode("utf-8")
    except UnicodeEncodeError:
        raise RehearsalRefusal("marker_invalid", "the marker is not UTF-8") from None
    doc = parse_strict(raw, limit=MARKER_LINE_MAX, canonical=True, newline=False)
    return check_marker(doc, run_id=run_id, fit=fit)


def fit_record(run_id: str, fit: str) -> dict:
    return {"schema": FIT_SCHEMA, "synthetic": True, "architecture": fit, "run_id": run_id, "fit": fit}


# ---- building frames (in the container; pure) ----

def _header(kind: str, *, run_id: str, fit: str, marker: dict, extra: dict) -> bytes:
    check_run_fit(run_id, fit)
    check_marker(marker, run_id=run_id, fit=fit)
    raw = canonical_bytes({"schema": FRAME_SCHEMA, "kind": kind, "run_id": run_id, "fit": fit, "marker": marker,
                           "fit_record": fit_record(run_id, fit), **extra}, newline=False)
    refuse_unless(len(raw) <= HEADER_MAX, "header_too_large", "the header exceeds 64 KiB")
    return raw


def _frame(header: bytes, payload: bytes) -> bytes:
    return MAGIC + len(header).to_bytes(8, "big") + header + payload


def refusal_frame(*, run_id: str, fit: str, marker: dict, reason: str) -> bytes:
    """A refusal frame: no weights, length exactly 16 + len(Hd) <= 16 + 64 KiB."""
    refuse_unless(reason in REFUSAL_REASONS, "frame_reason", "the refusal reason is not in the closed list")
    return _frame(_header("refusal", run_id=run_id, fit=fit, marker=marker, extra={"reason": reason}), b"")


def weight_frame(*, run_id: str, fit: str, marker: dict, weights: bytes, f_cap: int) -> bytes:
    """W, then weights_sha256, then Hd, then the frame; a frame longer than F_cap becomes a ``payload_over_cap``
    refusal frame with no weights."""
    refuse_unless(type(weights) is bytes and weights, "frame_weights", "W must be non-empty bytes")
    refuse_unless(type(f_cap) is int and f_cap > 0, "frame_cap_nonpositive", "F_cap must be a positive integer")
    header = _header("weights", run_id=run_id, fit=fit, marker=marker,
                     extra={"weights_length": len(weights), "weights_sha256": sha256_hex(weights)})
    if FRAME_PREFIX + len(header) + len(weights) > f_cap:
        return refusal_frame(run_id=run_id, fit=fit, marker=marker, reason="payload_over_cap")
    return _frame(header, weights)


# ---- verifying a received frame (on the client; REV4 section 7.3.3, steps 1 and 3 to 7) ----

@dataclass(frozen=True)
class VerifiedFrame:
    kind: str
    header_raw: bytes
    header: dict
    weights: bytes | None           # set only after the length and SHA-256 equality of step 7
    reason: str | None

    def validation_record(self) -> dict:
        """The parsed fields that J3v records once every check has passed."""
        record = {"kind": self.kind, "header_sha256": sha256_hex(self.header_raw), "marker": self.header["marker"]}
        if self.kind == "weights":
            record.update(weights_length=self.header["weights_length"], weights_sha256=self.header["weights_sha256"])
        else:
            record.update(reason=self.reason)
        return record


def verify_frame(frame: Any, *, f_cap: int, run_id: str, fit: str) -> VerifiedFrame:
    """Steps 1 and 3 to 7. Step 2 (save the frame, hash it, write J3) belongs to the journal and precedes this
    call; step 8 (the delivering marker against the inventory) belongs to the inventory."""
    check_run_fit(run_id, fit)
    refuse_unless(type(f_cap) is int and f_cap > 0, "frame_cap_nonpositive", "F_cap must be a positive integer")
    if type(frame) is not bytes or len(frame) > f_cap:
        raise FrameRefusal(1, "payload_refused", "the received object is not bytes within F_cap")
    if len(frame) < FRAME_PREFIX or frame[:8] != MAGIC:
        raise FrameRefusal(3, "frame_magic", "the frame does not start with the rehearsal magic")
    header_length = int.from_bytes(frame[8:FRAME_PREFIX], "big")
    if not 0 < header_length <= HEADER_MAX or FRAME_PREFIX + header_length > len(frame):
        raise FrameRefusal(4, "frame_header_length", "the header length is zero, above 64 KiB or past the end")
    header_raw = frame[FRAME_PREFIX:FRAME_PREFIX + header_length]
    try:
        header = parse_strict(header_raw, limit=HEADER_MAX, canonical=True, newline=False)
    except RehearsalRefusal:
        raise FrameRefusal(5, "frame_header", "the header is not strict, canonical JSON") from None
    if not (type(header) is dict and header.get("schema") == FRAME_SCHEMA and header.get("kind") in KINDS
            and set(header) == HEADER_FIELDS[header["kind"]]):
        raise FrameRefusal(5, "frame_header", "the header is not an exact frame header of a recognized kind")
    if (header["run_id"] != run_id or header["fit"] != fit
            or canonical_bytes(header["fit_record"], newline=False)
            != canonical_bytes(fit_record(run_id, fit), newline=False)):     # type-exact: true is never 1
        raise FrameRefusal(5, "frame_identity", "the header names another run, fit or fit record")
    try:
        check_marker(header["marker"], run_id=run_id, fit=fit)
    except RehearsalRefusal as exc:
        raise FrameRefusal(5, exc.reason, "the header's delivering marker is not this run's and fit's") from None
    trailing = len(frame) - FRAME_PREFIX - header_length
    if header["kind"] == "refusal":
        if trailing != 0 or header["reason"] not in REFUSAL_REASONS:
            raise FrameRefusal(6, "frame_refusal", "a refusal frame has trailing bytes or an unlisted reason")
        return VerifiedFrame("refusal", header_raw, header, None, header["reason"])
    length, digest = header["weights_length"], header["weights_sha256"]
    if not (type(length) is int and length >= 1 and type(digest) is str and _HEX64.fullmatch(digest) is not None):
        raise FrameRefusal(7, "frame_weights", "the weight length or digest is malformed")
    if length != trailing:
        raise FrameRefusal(7, "frame_weights", "weights_length is not the bytes after the header")
    weights = frame[FRAME_PREFIX + header_length:]
    if sha256_hex(weights) != digest:
        raise FrameRefusal(7, "frame_weights", "SHA-256 of the weight bytes is not weights_sha256")
    return VerifiedFrame("weights", header_raw, header, weights, None)


# ---- the sidecar and the published outputs (REV4 section 7.3.4) ----

def output_names(fit: str) -> tuple[str, str, str]:
    """``<fit>.weights.pt``, ``<fit>.header.json`` and ``<fit>.weights.pt.sha256``."""
    refuse_unless(fit in FITS, "fit_invalid", "the fit must be convnext_tiny or resnet50")
    return f"{fit}.weights.pt", f"{fit}.header.json", f"{fit}.weights.pt.sha256"


def sidecar(weights_sha256: str, fit: str) -> bytes:
    """One line: 64 lowercase hex characters, two spaces, the exact weight file name, LF."""
    refuse_unless(type(weights_sha256) is str and _HEX64.fullmatch(weights_sha256) is not None, "sidecar_invalid",
                  "the digest must be 64 lowercase hex characters")
    return f"{weights_sha256}  {output_names(fit)[0]}\n".encode("ascii")


def verify_outputs(*, fit: str, weights_raw: Any, header_raw: Any, sidecar_raw: Any, verified: VerifiedFrame) -> None:
    """Re-read check of the three published outputs over the same domain W: the weight file against the sidecar and
    the header, and the header file against the received Hd byte for byte."""
    refuse_unless(verified.kind == "weights" and verified.weights is not None, "outputs_invalid",
                  "only a verified weight frame is published")
    refuse_unless(type(weights_raw) is bytes and type(header_raw) is bytes and type(sidecar_raw) is bytes,
                  "outputs_invalid", "every output must be re-read as bytes")
    digest = verified.header["weights_sha256"]
    refuse_unless(sidecar_raw == sidecar(digest, fit), "sidecar_invalid",
                  "the sidecar is not the exact line for this weight digest and file name")
    refuse_unless(len(weights_raw) == verified.header["weights_length"] and sha256_hex(weights_raw) == digest,
                  "outputs_invalid", "the weight file is not the verified W")
    refuse_unless(header_raw == verified.header_raw, "outputs_invalid", "the header file is not the received Hd")


# ---- the exact generated weight length per architecture (CPU only, before any launch) ----

class _CountingWriter:
    """A write-and-flush sink that keeps only the number of bytes torch.save writes."""

    def __init__(self):
        self.length = 0

    def write(self, data) -> int:
        size = memoryview(data).nbytes
        self.length += size
        return size

    def flush(self) -> None:
        return None


def generated_state_dict(fit: str):
    """The fit's randomly initialized torchvision model (``weights=None``): no pretrained or CheXpert weights."""
    refuse_unless(fit in FITS, "fit_invalid", "the fit must be convnext_tiny or resnet50")
    import torchvision

    return getattr(torchvision.models, fit)(weights=None).state_dict()


def saved_length(obj) -> int:
    """len(torch.save(obj)) without holding the saved bytes in memory."""
    import torch

    sink = _CountingWriter()
    torch.save(obj, sink)
    return sink.length


def saved_bytes(obj) -> bytes:
    import torch

    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def generated_weights_length(fit: str) -> int:
    """The exact len(W) of the fit's generated state dict, for the frame-cap check of REV4 section 7.3.1."""
    return saved_length(generated_state_dict(fit))
