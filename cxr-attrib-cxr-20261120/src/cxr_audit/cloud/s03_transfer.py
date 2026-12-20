"""S03 transfer of ONE verified dry-run package to the Modal Volume, then read-back acceptance.

HG-9 gates every real upload. Without an explicit approving PI FINAL (its absolute path and SHA-256, and an
exact approval line naming the dry-run report hash) every upload refuses before any SDK import, as the
default "HG-9 blocks every upload" of :func:`cxr_audit.cloud.staging.cloud_stage` does. The FINAL is accepted
only from the fixed coordination authority root :data:`AUTHORITY_ROOT` (never a caller-supplied directory;
tests replace the constant by monkeypatching only). The Modal SDK sits behind the small injectable
:class:`VolumeTransport`; only :func:`modal_transport_factory` imports it, only for a verified gate and only
with a verified workspace identity.

Where docs/protocols/S03_TRANSPORT_CONTRACT.md is silent, this module fails closed:

- gates and packages are capabilities bound to the exact values this module issued; a replaced or
  reconstructed instance (``dataclasses.replace`` included) refuses at every consuming boundary;
- the transport must carry the verified workspace identity ``radiukp`` before any listing or byte moves;
- only the initial PadChest-GR train-only package (plus the admitted public initializer and trunks) moves;
- every remote object must be absent before the first byte moves: no overwrite, resume, retry or deletion; an
  unknown listing representation is an unknown remote state, never an absence;
- every object is read back in full and must equal its verified local length and SHA-256;
- fixed per-object and total byte caps, and the projected storage cost must fit the storage reserve;
- each read-back-verified object is ledgered;
- the receipt directory and an exclusive retained attempt record are prepared before the transport exists,
  and the outcome is published as fsynced bytes under a no-overwrite final name with a directory barrier.

Receipts hold aggregate hashes, counts and Volume names only, never local paths, rows, keys or pixels. No
acceptance, fold binding, admission or analysis eligibility is claimed.
"""
from __future__ import annotations

import enum
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from cxr_audit.cloud.allowlist import (
    CloudPolicyError,
    UploadItem,
    require_local_file_matches,
)
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.provenance.staging_snapshot import require_unlinked

WORKSPACE, ENVIRONMENT, VOLUME = "radiukp", "cxr", "cxr-canvases"
REMOTE_PREFIX = f"modal://{WORKSPACE}/{ENVIRONMENT}/{VOLUME}/"
# The fixed PI coordination authority store. It is never a CLI option or argument; only tests replace it.
AUTHORITY_ROOT = Path("__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests")
RECEIPT_SCHEMA = "cxr_audit.s03_upload_receipt/1"
GATE_LINE = "HG-9 APPROVED FOR S03 UPLOAD: {report_sha256}"
MAX_OBJECT_BYTES = 2**30          # fail-closed cap per object (a 512-row float32 shard is 512 MiB plus its header)
MAX_TOTAL_BYTES = 16 * 2**30      # fail-closed cap per package
MAX_GATE_BYTES = 2**20
_HEX = re.compile(r"[0-9a-f]{64}")
_GATE_NAME = re.compile(r"[0-9]{8}-[0-9]{4,6}Z?_PI_[A-Za-z0-9_.-]*FINAL\.md")
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_COMPARED = ("schema", "status", "uploads_performed", "destination", "file_count", "transport_crosslinks",
             "total_bytes", "files", "generated_files", "manifest_sha256", "storage_projection")
_FILE_KEYS = frozenset({"dataset", "partition", "kind", "bytes", "sha256", "rows", "destination"})
_FALSE_FLAGS = {"analysis_eligible": False, "fold_binding_verified": False, "real_input_admission": False,
                "final_acceptance_verified": False}
_ENTRY_KINDS = frozenset({"FILE", "DIRECTORY"})
# Every capability this module issued, kept alive with the exact field values it was issued with.
_ISSUED: dict[int, tuple[object, tuple[Any, ...]]] = {}


def _values(obj: Any) -> tuple[Any, ...]:
    # A deep value: astuple recurses into the nested _Object and UploadItem dataclasses (and their tuples) and
    # copies every leaf, so an in-place change one level down no longer equals the issued snapshot.
    return astuple(obj)


def _issue(obj: Any) -> Any:
    _ISSUED[id(obj)] = (obj, _values(obj))
    return obj


def _issued(obj: Any, cls: type) -> bool:
    """True only for the very instance this module issued, still holding its issued values."""
    record = _ISSUED.get(id(obj))
    return type(obj) is cls and record is not None and record[0] is obj and record[1] == _values(obj)


class VolumeTransport(Protocol):
    """The only remote seam. Paths are Volume-relative POSIX names (no scheme, no leading slash).

    ``workspace`` is the verified workspace identity of the exact client behind this transport; the transfer
    refuses before any call unless it is exactly :data:`WORKSPACE`.
    """

    workspace: str

    def exists(self, remote: str) -> bool:
        """True when ``remote`` exists on the Volume; raise when the state cannot be read."""

    def put(self, remote: str, source: BinaryIO) -> None:
        """Create ``remote`` from ``source``; must refuse (raise) if it already exists. Never overwrites."""

    def read(self, remote: str) -> Iterable[bytes]:
        """Stream the stored bytes of ``remote``."""


class TransferRefused(CloudPolicyError):
    """A refused or stopped transfer; ``receipt`` is the aggregate record of what was read back."""

    def __init__(self, message: str, receipt: dict[str, Any]) -> None:
        super().__init__(message)
        self.receipt = receipt


@dataclass(frozen=True)
class Hg9Gate:
    """A verified HG-9 approval of one exact dry-run report. Only :func:`require_hg9_gate` issues a valid one;
    a replaced or reconstructed instance is refused everywhere it is consumed."""

    final_name: str
    final_sha256: str
    report_sha256: str


@dataclass(frozen=True)
class _Object:
    remote: str
    bytes: int
    sha256: str
    dataset: str
    partition: str
    kind: str
    item: UploadItem | None
    data: bytes | None = field(repr=False)


@dataclass(frozen=True)
class VerifiedPackage:
    """One dry-run package as staging produced and checked it. Only :func:`verify_package` issues a valid one;
    a replaced or reconstructed instance is refused everywhere it is consumed."""

    report_sha256: str
    manifest_sha256: str
    objects: tuple[_Object, ...]
    total_bytes: int


def require_bound(package: Any, gate: Any) -> None:
    """Refuse unless both are the issued, unaltered capabilities and the gate approves exactly this package."""
    if not _issued(package, VerifiedPackage):
        raise CloudPolicyError("Nothing is uploaded without a package verified by verify_package")
    if not _issued(gate, Hg9Gate) or gate.report_sha256 != package.report_sha256:
        raise PermissionError("HG-9 blocks every upload; the gate does not approve this exact package")


def _no_link(path: Path) -> bool:
    return not path.is_symlink() and not path.is_junction()


def _authority_root() -> tuple[Path, tuple[int, int]]:
    """The fixed authority root, refused unless it is an absolute directory with no link or junction anywhere
    in its ancestry and resolves to itself; returns it with its (device, inode) identity."""
    root = AUTHORITY_ROOT
    try:
        if (not isinstance(root, Path) or not root.is_absolute() or not root.is_dir()
                or not all(_no_link(part) for part in (root, *root.parents))
                or root.resolve(strict=True) != root):
            raise ValueError("authority root is not a plain directory")
        require_unlinked(root)
        status = root.stat()
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        raise PermissionError("HG-9 gate authority root is absent, linked or not canonical") from None
    return root, (status.st_dev, status.st_ino)


def require_hg9_gate(gate: Any, report_sha256: str) -> Hg9Gate:
    """Verify the approving PI FINAL for this exact dry-run report; ``None`` keeps the default HG-9 refusal.

    The FINAL must be an unlinked, bounded file named ``*_PI_*FINAL.md`` directly in the fixed coordination
    authority root :data:`AUTHORITY_ROOT` (resolved and identity-checked; no caller-supplied directory), equal
    its declared SHA-256 and hold the exact line ``HG-9 APPROVED FOR S03 UPLOAD: <report SHA-256>``. This opens
    no SDK, network or package payload. It checks a record; the PI decision itself is the authority.
    """
    if gate is None:
        raise PermissionError("HG-9 blocks every upload; no approving PI FINAL path and SHA-256 were given")
    if (not isinstance(gate, Mapping) or set(gate) != {"final_path", "final_sha256"}
            or not isinstance(gate["final_path"], str) or not isinstance(gate["final_sha256"], str)
            or not _HEX.fullmatch(gate["final_sha256"])
            or not isinstance(report_sha256, str) or not _HEX.fullmatch(report_sha256)):
        raise PermissionError("HG-9 gate needs exactly an approving PI FINAL path and its SHA-256")
    path = Path(gate["final_path"])
    if not path.is_absolute() or not _GATE_NAME.fullmatch(path.name):
        raise PermissionError("HG-9 gate must name an absolute PI FINAL in the coordination authority root")
    root, identity = _authority_root()
    if path.parent != root:
        raise PermissionError("HG-9 gate PI FINAL is outside the coordination authority root")
    try:
        require_unlinked(path)
        if not path.is_file() or path.stat().st_size > MAX_GATE_BYTES or not path.parent.samefile(root):
            raise ValueError("not a bounded regular file in the authority root")
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            raw = handle.read(MAX_GATE_BYTES + 1)
        current = path.stat()
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise ValueError("the PI FINAL changed while it was read")
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        raise PermissionError("HG-9 gate PI FINAL is unreadable, linked or oversized") from None
    if _authority_root()[1] != identity:
        raise PermissionError("HG-9 gate authority root changed while the PI FINAL was read")
    if len(raw) > MAX_GATE_BYTES or hashlib.sha256(raw).hexdigest() != gate["final_sha256"]:
        raise PermissionError("HG-9 gate PI FINAL differs from its declared SHA-256")
    try:
        lines = [line.strip() for line in raw.decode("utf-8").splitlines()]
    except UnicodeDecodeError:
        raise PermissionError("HG-9 gate PI FINAL is not UTF-8 text") from None
    if GATE_LINE.format(report_sha256=report_sha256) not in lines:
        raise PermissionError("HG-9 gate PI FINAL does not approve this exact dry-run package")
    return _issue(Hg9Gate(path.name, gate["final_sha256"], report_sha256))


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise CloudPolicyError(message)


def _remote(destination: Any) -> str:
    _need(isinstance(destination, str) and destination.startswith(REMOTE_PREFIX),
          "Dry-run destination is outside the pinned Modal canvases Volume")
    remote = destination[len(REMOTE_PREFIX):]
    _need(all(_SEGMENT.fullmatch(part) for part in remote.split("/")), "Dry-run destination is not a safe Volume path")
    return remote


def _require_local(item: UploadItem) -> None:
    try:
        require_unlinked(Path(item.path))
        require_local_file_matches(item)
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        raise CloudPolicyError("A verified local payload is linked, missing or changed") from None


def verify_package(published: bytes, fresh: Mapping[str, Any], items: Sequence[UploadItem]) -> VerifiedPackage:
    """Bind the published (gate-approved) dry-run report to a fresh re-inspection and the verified local items.

    ``fresh`` must be the report :func:`cxr_audit.cloud.staging.build_dry_run` returns for the same inputs in
    this run, and ``items`` its validated manifest items. Every substantive report field must be equal; the
    generated descriptor is regenerated from its canonical encoding; every non-generated object maps to exactly
    one local item whose bytes still match. No byte is sent here.
    """
    _need(isinstance(published, bytes) and bool(published), "Upload needs the published dry-run report bytes")
    try:
        report = json.loads(published.decode("utf-8"))
        current = json.loads(json.dumps({key: fresh[key] for key in _COMPARED}, allow_nan=False))
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        raise CloudPolicyError("Published or re-inspected dry-run report is not a complete JSON report") from None
    _need(isinstance(report, dict) and all(key in report and report[key] == current[key] for key in _COMPARED),
          "The package changed since the approved dry run; run a new dry run and obtain a new HG-9 FINAL")
    _need(report["schema"] == "cxr_audit.s03_dry_run/1" and report["status"] == "DRAFT_HG9_BLOCKED"
          and report["uploads_performed"] == 0 and report["destination"] == "modal",
          "Only an unsent Modal S03 dry-run package can be uploaded")
    crosslinks = report["transport_crosslinks"]
    _need(isinstance(crosslinks, dict) and crosslinks.get("status") == "STRUCTURE_VERIFIED_FOLD_BINDING_PENDING"
          and crosslinks.get("fold_binding_verified") is False,
          "Upload needs the structure-verified transport descriptor; fold binding stays pending")
    files = report["files"]
    _need(isinstance(files, list) and bool(files) and report["file_count"] == len(files)
          and report["manifest_sha256"] == sha256_json(files), "Dry-run file inventory or manifest hash differs")
    generated = report["generated_files"]
    _need(isinstance(generated, list) and len(generated) == 1 and isinstance(generated[0], dict)
          and set(generated[0]) == {"content", "encoding", "file"},
          "Upload needs exactly one generated canvas descriptor")
    descriptor = generated[0]
    data = (json.dumps(descriptor["content"], sort_keys=True, indent=2) + "\n").encode("utf-8")
    _need(isinstance(descriptor["file"], dict) and descriptor["file"] in files
          and descriptor["file"].get("bytes") == len(data)
          and descriptor["file"].get("sha256") == hashlib.sha256(data).hexdigest(),
          "Generated canvas descriptor bytes differ from the report")
    remaining = list(items)
    _need(all(type(item) is UploadItem for item in remaining), "Upload needs the validated local manifest items")
    objects: list[_Object] = []
    remotes: set[str] = set()
    for entry in files:
        _need(isinstance(entry, dict) and set(entry) == _FILE_KEYS, "Dry-run file entry fields differ")
        remote, size, digest = _remote(entry["destination"]), entry["bytes"], entry["sha256"]
        _need(type(size) is int and 0 < size <= MAX_OBJECT_BYTES and isinstance(digest, str)
              and _HEX.fullmatch(digest) is not None and remote not in remotes,
              "A dry-run object is empty, oversize, unhashed or duplicated")
        remotes.add(remote)
        if entry["kind"] == "generated_descriptor":
            _need(entry == descriptor["file"] and entry["dataset"] == "padchest_gr"
                  and entry["partition"] == "training_side", "Generated descriptor entry differs")
            objects.append(_Object(remote, size, digest, entry["dataset"], entry["partition"], entry["kind"],
                                   None, data))
            continue
        _need(entry["dataset"] != "padchest_gr" or entry["partition"] == "train",
              "This transfer uploads only the initial train-only PadChest-GR package")
        key = (entry["dataset"], entry["partition"], entry["kind"], digest, size)
        match = [item for item in remaining if (item.dataset, item.partition, item.kind, item.sha256, item.bytes) == key]
        _need(len(match) == 1, "Dry-run objects and verified local items differ")
        remaining.remove(match[0])
        objects.append(_Object(remote, size, digest, entry["dataset"], entry["partition"], entry["kind"],
                               match[0], None))
    _need(not remaining, "A verified local item has no dry-run object")
    total = sum(obj.bytes for obj in objects)
    _need(total == report["total_bytes"] and total <= MAX_TOTAL_BYTES, "Package bytes differ or exceed the cap")
    for obj in objects:
        if obj.item is not None:
            _require_local(obj.item)
    return _issue(VerifiedPackage(hashlib.sha256(published).hexdigest(), report["manifest_sha256"],
                                  tuple(objects), total))


def require_storage_reserve(report: Mapping[str, Any], cloud_cfg: Mapping[str, Any]) -> float:
    """Projected storage USD times the safety factor must fit the configured storage reserve; returns it."""
    try:
        projected = float(report["storage_projection"]["modal_projected_usd"])
        budget = cloud_cfg["budget"]
        safety, reserve = float(budget["safety_factor"]), float(budget["storage_reserve_usd"])
    except (KeyError, TypeError, ValueError):
        raise CloudPolicyError("Upload needs the storage projection and the configured storage reserve") from None
    if (not all(math.isfinite(value) and value >= 0 for value in (projected, safety, reserve))
            or safety < 1 or projected * safety > reserve):
        raise CloudPolicyError("Projected storage cost times the safety factor exceeds the storage reserve")
    return projected * safety


def _read_back(transport: VolumeTransport, remote: str, expected: int) -> tuple[int, str]:
    digest, size = hashlib.sha256(), 0
    for chunk in transport.read(remote):
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("read-back chunk is not bytes")
        size += len(chunk)
        if size > expected:
            return size, ""
        digest.update(chunk)
    return size, digest.hexdigest()


def _receipt(package: VerifiedPackage, gate: Hg9Gate, status: str, done: list[_Object],
             stopped_at: str | None, workspace: str | None) -> dict[str, Any]:
    destination = None if workspace is None else f"modal://{workspace}/{ENVIRONMENT}/{VOLUME}/"
    return {"schema": RECEIPT_SCHEMA, "status": status, "workspace": workspace, "environment": ENVIRONMENT,
            "volume": VOLUME, "destination": destination, "workspace_verified": workspace is not None,
            "report_sha256": package.report_sha256, "manifest_sha256": package.manifest_sha256,
            "hg9_final": {"name": gate.final_name, "sha256": gate.final_sha256},
            "objects_planned": len(package.objects), "bytes_planned": package.total_bytes,
            "objects_read_back_verified": [{"remote": obj.remote, "bytes": obj.bytes, "sha256": obj.sha256}
                                           for obj in done],
            "bytes_read_back_verified": sum(obj.bytes for obj in done), "stopped_at": stopped_at,
            "read_back_complete": status == "UPLOADED_READ_BACK_VERIFIED",
            "retried": False, "deleted": False, "overwritten": False, **_FALSE_FLAGS}


def transfer_package(package: VerifiedPackage, transport: VolumeTransport, *, gate: Hg9Gate,
                     ledger: Callable[[Mapping[str, Any]], None]) -> dict[str, Any]:
    """Upload every object of a verified package, read each back in full and ledger it; refuse otherwise.

    Order: the issued gate/package binding (:func:`require_bound`); the transport's verified workspace identity
    (exactly :data:`WORKSPACE`, before any transport call); a preflight requiring every remote object to be
    absent (nothing moves if any exists or the state is unreadable or of unknown shape); then per object a local
    recheck, one create-only put, a full streamed read-back equal in length and SHA-256, and one ledger row. The
    first failure stops the transfer with :class:`TransferRefused`; objects already sent are kept and listed,
    and nothing is retried or deleted.
    """
    require_bound(package, gate)
    if not callable(ledger):
        raise CloudPolicyError("Upload needs the upload ledger writer")
    done: list[_Object] = []
    workspace: str | None = None

    def refuse(status: str, message: str, remote: str | None) -> None:
        raise TransferRefused(message, _receipt(package, gate, status, done, remote, workspace)) from None

    try:
        observed = transport.workspace
    except Exception:  # noqa: BLE001 - client text is never echoed
        observed = None
    if type(observed) is not str or observed != WORKSPACE:
        refuse("REFUSED_WORKSPACE_UNVERIFIED",
               "The transport is not bound to the verified radiukp workspace; nothing was listed or uploaded", None)
    workspace = observed
    for obj in package.objects:
        try:
            present = transport.exists(obj.remote)
        except Exception:  # noqa: BLE001 - SDK text is never echoed
            present = None
        if present is None:
            refuse("REFUSED_REMOTE_STATE_UNKNOWN", "The Volume state could not be read; nothing was uploaded", None)
        if present is not False:
            refuse("REFUSED_EXISTING_REMOTE_OBJECT",
                   "A package object already exists on the Volume; nothing was uploaded or overwritten", obj.remote)
    for obj in package.objects:
        if obj.item is not None:
            try:
                _require_local(obj.item)
            except CloudPolicyError:
                refuse("LOCAL_PAYLOAD_CHANGED", "A local payload changed before its upload; the upload stopped",
                       obj.remote)
        try:
            if obj.item is not None:
                with Path(obj.item.path).open("rb") as handle:
                    transport.put(obj.remote, handle)
            else:
                transport.put(obj.remote, io.BytesIO(obj.data or b""))
            sent = True
        except Exception:  # noqa: BLE001 - SDK and filesystem text is never echoed
            sent = False
        if not sent:
            refuse("PARTIAL_UPLOAD_REFUSED",
                   "An object upload failed; objects already sent are kept and nothing is retried", obj.remote)
        try:
            observed = _read_back(transport, obj.remote, obj.bytes)
        except Exception:  # noqa: BLE001 - SDK text is never echoed
            observed = None
        if observed is None:
            refuse("READ_BACK_FAILED", "An uploaded object could not be read back; the upload stopped", obj.remote)
        if observed != (obj.bytes, obj.sha256):
            refuse("READ_BACK_MISMATCH", "A read-back object differs from its verified bytes; the upload stopped",
                   obj.remote)
        done.append(obj)
        try:
            ledger({"action": "upload", "stage": "S03", "volume": VOLUME, "remote_path": obj.remote,
                    "bytes": obj.bytes, "sha256": obj.sha256, "client": "s03_transfer",
                    "note": f"read-back verified; dry-run report {package.report_sha256}"})
            ledgered = True
        except Exception:  # noqa: BLE001 - ledger paths are never echoed
            ledgered = False
        if not ledgered:
            refuse("LEDGER_FAILED", "A read-back-verified object could not be ledgered; the upload stopped",
                   obj.remote)
    return _receipt(package, gate, "UPLOADED_READ_BACK_VERIFIED", done, None, workspace)


def ledger_appender(ledger_path: Path, run_id: str) -> Callable[[Mapping[str, Any]], None]:
    """One locked, fsynced ``upload`` row per read-back-verified object in the Modal ledger (no local paths)."""
    from cxr_audit.cloud import budget

    def append(row: Mapping[str, Any]) -> None:
        with budget.ledger_lock(ledger_path):
            budget.append_ledger(ledger_path, [{**row, "run_id": run_id}], budget.MODAL_LEDGER_COLUMNS,
                                 budget.MODAL_ACTIONS)

    return append


@dataclass(frozen=True)
class ReceiptSlot:
    """The prepared, verified receipt destination of one upload attempt (see :func:`prepare_receipt`)."""

    target: Path
    attempt: Path


def _attempt_path(target: Path) -> Path:
    return target.with_name(target.name + ".attempt.json")


def _durable_dir(directory: Path) -> None:
    """Strict directory durability barrier for the S03 receipt path: open the directory and fsync it.

    Unlike the generic best-effort ``provenance.status.fsync_dir``, every failure (the directory cannot be
    opened, or its fsync fails) raises. Supported placement contract: the receipt directory and its newly
    created ancestors are on a POSIX filesystem where a directory can be opened read-only and fsynced (the Linux
    container's local or mounted volumes, as they behave at run time). Where that barrier cannot be established,
    including Windows, where a directory cannot be opened this way, the upload refuses before the transport
    exists, or, after remote changes, reports the outcome durability as unknown and never claims success.
    """
    fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare_receipt(target: Path, attempt: Mapping[str, Any]) -> ReceiptSlot:
    """Before any transport exists: verify the receipt directory and retain an exclusive attempt record.

    The final receipt and its attempt record must both be new, unlinked names in an unlinked directory. Every
    directory this creates is made durable in its parent with the strict barrier :func:`_durable_dir`; the
    attempt record is written exclusively and fsynced, and its directory entry is made durable with the same
    barrier. If any barrier fails, the upload refuses before the transport exists and every file is kept. The
    attempt record is never replaced or deleted, so an outcome that later cannot be published still leaves it.
    """
    try:
        require_unlinked(target)
        attempt_path = _attempt_path(target)
        require_unlinked(attempt_path)
        if target.exists() or attempt_path.exists():
            raise FileExistsError("receipt or attempt record exists")
        created = [directory for directory in (target.parent, *target.parent.parents) if not directory.exists()]
        target.parent.mkdir(parents=True, exist_ok=True)
        require_unlinked(target.parent)
        if not target.parent.is_dir():
            raise NotADirectoryError("receipt parent is not a directory")
        for directory in reversed(created):
            _durable_dir(directory.parent)
        data = (json.dumps(dict(attempt), sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        with attempt_path.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _durable_dir(target.parent)
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        raise CloudPolicyError("The upload receipt destination or its durability barrier cannot be prepared; "
                               "nothing was uploaded; every file is kept") from None
    return ReceiptSlot(target, attempt_path)


def _status_of(receipt: Mapping[str, Any]) -> str:
    status = receipt.get("status")
    return status if isinstance(status, str) and re.fullmatch(r"[A-Z_]{1,64}", status) else "UNKNOWN"


def publish_receipt(slot: ReceiptSlot, receipt: Mapping[str, Any]) -> None:
    """Publish the outcome as fsynced bytes under the no-overwrite final name, then a strict directory barrier.

    Follows provenance/acceptance_components.py ``_publish_new``, with the strict barrier :func:`_durable_dir`.
    It returns only when the complete outcome was serialized and fsynced, linked under the new final name and
    its directory barrier succeeded. Otherwise it refuses, says truthfully which of these was established, and
    keeps the attempt record and any outcome bytes (``.<name>.outcome-*``, complete or partial); nothing is
    retried, replaced or deleted. Messages carry the transfer status only, never a path.
    """
    if type(slot) is not ReceiptSlot:
        raise CloudPolicyError("Upload outcomes are published only to a prepared receipt destination")
    parent, status = slot.target.parent, _status_of(receipt)
    keep = "the attempt record is retained; nothing was retried or deleted"
    try:
        fd, name = tempfile.mkstemp(prefix=f".{slot.target.name}.outcome-", dir=parent)
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        raise CloudPolicyError(f"The upload outcome (transfer status {status}) could not be written; the outcome "
                               f"on disk and its durability are unknown; {keep}") from None
    temporary = Path(name)
    written = linked = published = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(dict(receipt), handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        written = True
        require_unlinked(slot.target)
        os.link(temporary, slot.target)
        linked = True
        _durable_dir(parent)
        published = True
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        try:
            _durable_dir(parent)
            barrier = "established"
        except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
            barrier = "unknown"
        if not written:
            state = ("could not be completely written and fsynced; any partial, unverified outcome bytes are "
                     "kept; the outcome on disk and its durability are unknown")
        elif not linked:
            state = ("could not be published under its final name; the complete fsynced outcome bytes are kept "
                     f"(directory durability {barrier})")
        else:
            state = ("was linked but its directory durability barrier failed; success is not claimed; the "
                     f"complete fsynced outcome bytes are kept (retained directory durability {barrier})")
        raise CloudPolicyError(f"The upload outcome (transfer status {status}) {state}; {keep}") from None
    finally:
        if published:
            temporary.unlink(missing_ok=True)


def _volume_kinds(listing: Any) -> dict[str, str]:
    """The complete supported listing shape: a list of entries, each with a ``str`` path of safe segments and
    an enum ``type`` named FILE or DIRECTORY, every path unique. Anything else is an unknown remote state."""
    if type(listing) is not list:
        raise CloudPolicyError("Unsupported Volume listing representation")
    kinds: dict[str, str] = {}
    for entry in listing:
        path, kind = getattr(entry, "path", None), getattr(entry, "type", None)
        if type(path) is not str or not isinstance(kind, enum.Enum) or kind.name not in _ENTRY_KINDS:
            raise CloudPolicyError("Unsupported Volume listing entry")
        name = path.removeprefix("/")
        if not name or not all(_SEGMENT.fullmatch(part) for part in name.split("/")) or name in kinds:
            raise CloudPolicyError("Unsupported Volume listing path")
        kinds[name] = kind.name
    return kinds


class _ModalVolumeTransport:
    """The only SDK seam; built solely by :func:`modal_transport_factory` after a verified gate and a verified
    workspace identity. Every call re-checks that identity first. Never built against the real SDK in tests."""

    def __init__(self, volume: Any, *, workspace: str) -> None:
        self._volume, self.workspace = volume, workspace

    def _require_workspace(self) -> None:
        if type(self.workspace) is not str or self.workspace != WORKSPACE:
            raise PermissionError("The Modal client is not bound to the verified radiukp workspace")

    def exists(self, remote: str) -> bool:
        # One recursive listing of the Volume root, so no missing-directory exception has to be interpreted;
        # any exception or unknown representation propagates and the preflight refuses (state unknown).
        self._require_workspace()
        kinds = _volume_kinds(self._volume.listdir("/", recursive=True))
        parts = remote.split("/")
        ancestors = ["/".join(parts[:index]) for index in range(1, len(parts))]
        return remote in kinds or any(kinds.get(name, "DIRECTORY") != "DIRECTORY" for name in ancestors)

    def put(self, remote: str, source: BinaryIO) -> None:
        self._require_workspace()
        with self._volume.batch_upload(force=False) as batch:
            batch.put_file(source, "/" + remote)

    def read(self, remote: str) -> Iterator[bytes]:
        self._require_workspace()
        yield from self._volume.read_file("/" + remote)


def modal_transport_factory(gate: Hg9Gate, *,
                            workspace_verifier: Callable[[Any], str] | None = None) -> VolumeTransport:
    """The real Modal Volume transport, only for an issued HG-9 gate and a verified workspace identity.

    ``workspace_verifier`` is a required binding: called with the imported SDK module, it must return the
    workspace name of the exact client the Volume handle will use. Its producer (a reviewed launcher check) is
    OPEN, so the production default ``None`` refuses before the SDK is imported. Any other name than
    :data:`WORKSPACE` refuses before the Volume handle is created, so nothing is listed or uploaded.
    """
    if not _issued(gate, Hg9Gate):
        raise PermissionError("HG-9 blocks every upload; the Modal SDK is imported only after a verified gate")
    if not callable(workspace_verifier):
        raise PermissionError("The Modal workspace identity is unverified (its producer is OPEN); nothing is "
                              "listed or uploaded")
    import modal

    try:
        observed = workspace_verifier(modal)
    except Exception:  # noqa: BLE001 - client text is never echoed
        observed = None
    if type(observed) is not str or observed != WORKSPACE:
        raise PermissionError("The Modal client is not bound to the verified radiukp workspace; nothing is "
                              "listed or uploaded")
    return _ModalVolumeTransport(modal.Volume.from_name(VOLUME, environment_name=ENVIRONMENT), workspace=observed)
