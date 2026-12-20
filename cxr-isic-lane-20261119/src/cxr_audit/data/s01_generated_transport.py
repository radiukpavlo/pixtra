"""Internal finite generated-file/FD library. No original or native carrier.

Only _make_fixture constructs a fresh private /tmp root from a finite literal
catalogue. Its objects are internal provenance bookkeeping, not a security
boundary against arbitrary Python running in this same process. No public
path/FD/buffer factory, original digest override, unlink or retry is supplied.
"""

import hashlib
import json
import os
import stat
import tempfile

from cxr_audit.data import blinded_format as bf
from cxr_audit.data import s01_generated_contract as contract

_FACTORY = object()


class _GeneratedFixture:
    __slots__ = ("prepared", "receipt", "relative_parts", "root_fd", "root_identity", "source_identity",
                 "spec", "state", "token")


class _GeneratedChannelLease:
    __slots__ = ("binding_fd", "closed", "fixture", "identities", "public_model", "request_fd", "request_state",
                 "result_fd", "result_readback_fd", "state", "token")


def _fixture_spec(case, fixture, filesystem="TMPFS_INTERFACE_ONLY"):
    return {"schema": "cxr.s01.generated-fixture-spec/1", "case_id": case, "fixture_id": fixture,
            "filesystem_class": filesystem, "bounds_id": "PI0056_FIXED_SYNTAX_LIMITS"}


def _public_shape_model():
    """Finite dummy public pins for generated tests; never real approval facts."""
    binding = {"schema": "cxr.s01.blinded-format-public-binding/1", "scope_sha256": bf.SCOPE_SHA256,
        "pi_final_sha256": bf.PI_SHA256,
        "source_ref": {"candidate_sha256": bf.CANDIDATE_SHA256, "candidate_bytes": bf.EXPECTED_INPUT_BYTES,
                       "inventory_sha256": bf.INVENTORY_SHA256},
        "code_ref": {"source_manifest_sha256": "a" * 64, "merged_commit": "b" * 40, "review_sha256": "c" * 64},
        "normal_record_ref": {"row_sha256": "d" * 64, "application_receipt_sha256": "e" * 64},
        "qualification_ref": {"receipt_sha256": "f" * 64, "disposition_sha256": "1" * 64},
        "root_allocation_ref": {"request_sha256": "2" * 64, "invocation_binding_sha256": "3" * 64},
        "carrier_binding_sha256": "4" * 64}
    return {"model_only": True, "binding_model": binding, "expected_scope_ref": bf.SCOPE_SHA256}


def _fixture_bytes(name):
    """Lazy finite literals; no caller byte buffer or import-time large fixture."""
    contract._require(type(name) is str and name in contract.SMALL_FIXTURES + contract.MAX_FIXTURES)
    if name in contract.SMALL_FIXTURES:
        return {"zero": b"0", "object": b'{"generated":[true,false,null,2,"x"]}',
                "syntax_bad": b"[", "duplicate": b'{"x":0,"x":1}', "utf8_bad": b"\xff"}[name]
    if name == "input8m":
        return b"0" + b" " * 8_388_607
    if name == "nodes2m":
        return b"[" + b"0," * 1_999_998 + b"0]"
    if name == "depth32":
        return b"[" * 32 + b"0" + b"]" * 32
    if name == "value1m":
        return b'"' + b"x" * 1_048_576 + b'"'
    if name == "key1m":
        return b'{"' + b"x" * 1_048_576 + b'":0}'
    return b'"' + b"\xe0\xa0\x80" * 349_525 + b'x"'


def _identity(fd):
    value = os.fstat(fd)
    return value.st_dev, value.st_ino


def _create_file(root_fd, name, raw):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    fd = os.open(name, flags, 0o600, dir_fd=root_fd)
    try:
        offset = 0
        while offset < len(raw):
            count = os.write(fd, raw[offset:])
            contract._require(type(count) is int and 0 < count <= len(raw) - offset, "IO_REFUSED")
            offset += count
        value = os.fstat(fd)
        contract._require(stat.S_ISREG(value.st_mode) and value.st_nlink == 1, "SOURCE_CUSTODY_REFUSED")
        return value.st_dev, value.st_ino
    finally:
        os.close(fd)


def _make_fixture(spec):
    """Internal test factory: fixed /tmp parent, exclusive root, finite bytes only.

    /tmp must belong to a separately admitted generated-only Linux profile. Its
    real filesystem class is NOT measured here. Other requested classes hold
    before any IO. Failures retain produced files; no retry or unlink.
    """
    contract._require(contract.validate_generated_fixture_spec(spec))
    if spec["filesystem_class"] != "TMPFS_INTERFACE_ONLY":
        return {"state": "HELD", "reason": "FILESYSTEM_PRODUCER_UNBOUND", "actual_filesystem_producer": None}
    bf._linux_primitives()
    fixture = _GeneratedFixture()
    fixture.token, fixture.spec = _FACTORY, dict(spec)
    fixture.state, fixture.prepared, fixture.root_fd = "POISONED", False, None
    try:
        contract._require(stat.S_ISDIR(os.lstat("/tmp").st_mode), "SOURCE_CUSTODY_REFUSED")
        directory = tempfile.mkdtemp(prefix="cxr-s01-generated-", dir="/tmp")
        fixture.root_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        root = os.fstat(fixture.root_fd)
        contract._require(stat.S_ISDIR(root.st_mode) and root.st_mode & 0o777 == 0o700,
                          "SOURCE_CUSTODY_REFUSED")
        fixture.root_identity = _identity(fixture.root_fd)
        fixture.relative_parts = ("source.json",)
        raw = _fixture_bytes(spec["fixture_id"])
        fixture.receipt = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        contract._require(bf._generated_receipt(fixture.receipt))
        fixture.source_identity = _create_file(fixture.root_fd, "source.json", raw)
        fixture.state = "READY"
        return fixture
    except bf.FormatRefusal:
        raise
    except MemoryError:
        raise bf.FormatRefusal("RESOURCE_REFUSED") from None
    except OSError:
        raise bf.FormatRefusal("IO_REFUSED") from None
    finally:
        if fixture.state != "READY" and fixture.root_fd is not None:
            fd, fixture.root_fd = fixture.root_fd, None
            try:
                os.close(fd)
            except OSError:
                raise bf.FormatRefusal("IO_REFUSED") from None


def _check_fixture(fixture):
    contract._require(type(fixture) is _GeneratedFixture and fixture.token is _FACTORY
                      and fixture.state == "READY", "PRIVATE_CHANNEL_REFUSED")
    try:
        contract._require(_identity(fixture.root_fd) == fixture.root_identity, "SOURCE_CUSTODY_REFUSED")
        leaf = os.stat("source.json", dir_fd=fixture.root_fd, follow_symlinks=False)
        contract._require(stat.S_ISREG(leaf.st_mode) and leaf.st_nlink == 1
                          and (leaf.st_dev, leaf.st_ino) == fixture.source_identity, "SOURCE_CUSTODY_REFUSED")
    except bf.FormatRefusal:
        raise
    except OSError:
        raise bf.FormatRefusal("SOURCE_CUSTODY_REFUSED") from None


def _open_generated(fixture, name, flags):
    return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY, dir_fd=fixture.root_fd)


def _model_raw(model):
    fields = ("model_only", "binding_model", "expected_scope_ref")
    contract._require(contract._record(model, fields) and model["model_only"] is True
                      and type(model["expected_scope_ref"]) is str and model["expected_scope_ref"] == bf.SCOPE_SHA256
                      and bf.validate_public_binding(model["binding_model"]), "AUTHORITY_NOT_BOUND")
    raw = (json.dumps(model["binding_model"], sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    contract._require(0 < len(raw) <= bf.MAX_ADMIN_BYTES, "PRIVATE_CHANNEL_REFUSED")
    return raw


def prepare_generated_channels(fixture, public_model):
    """Create three fresh admin files and the pre-work RO result view, once."""
    # Reject fabricated dict/FD/path inputs before IO; no arbitrary-FD constructor.
    contract._require(type(fixture) is _GeneratedFixture and fixture.token is _FACTORY
                      and fixture.state == "READY" and not fixture.prepared, "PRIVATE_CHANNEL_REFUSED")
    public_raw = _model_raw(public_model)
    lease = _GeneratedChannelLease()
    lease.token, lease.fixture, lease.closed = _FACTORY, fixture, False
    lease.binding_fd = lease.request_fd = lease.result_fd = lease.result_readback_fd = None
    lease.state, lease.request_state = "POISONED", "CALLER_OWNED_UNATTEMPTED"
    fixture.prepared = True
    try:
        _check_fixture(fixture)
        request = {"schema": "cxr.s01.blinded-format-private-request/1", "source_path": "/generated/source.json",
                   "public_binding_sha256": hashlib.sha256(public_raw).hexdigest()}
        request_raw = (json.dumps(request, sort_keys=True, separators=(",", ":")) + "\n").encode()
        _create_file(fixture.root_fd, "binding.json", public_raw)
        _create_file(fixture.root_fd, "request.json", request_raw)
        _create_file(fixture.root_fd, "result.json", b"")
        lease.binding_fd = _open_generated(fixture, "binding.json", os.O_RDONLY)
        lease.request_fd = _open_generated(fixture, "request.json", os.O_RDONLY)
        lease.result_fd = _open_generated(fixture, "result.json", os.O_WRONLY)
        lease.result_readback_fd = _open_generated(fixture, "result.json", os.O_RDONLY)
        bf._channel_shapes(lease.binding_fd, lease.request_fd, lease.result_fd)
        lease.identities = tuple(_identity(fd) for fd in
                                 (lease.binding_fd, lease.request_fd, lease.result_fd, lease.result_readback_fd))
        contract._require(lease.identities[2] == lease.identities[3], "PRIVATE_CHANNEL_REFUSED")
        lease.public_model = json.loads(public_raw)
        lease.state = "READY"
        return lease
    except bf.FormatRefusal:
        raise
    except OSError:
        raise bf.FormatRefusal("PRIVATE_CHANNEL_REFUSED") from None
    finally:
        if lease.state != "READY":
            _close_caller_owned(lease)


def _check_lease(lease, state):
    contract._require(type(lease) is _GeneratedChannelLease and lease.token is _FACTORY
                      and not lease.closed and lease.state == state, "PRIVATE_CHANNEL_REFUSED")


def accept_generated_request(lease):
    """Delegate ONE eligibility/read/close transition to frozen82ca, exactly once.

    A normal return reports the core's contractual close, not native attestation.
    Every exception after entry has UNKNOWN close bookkeeping: no probing the FD
    number, reclose, second acceptance or replay, even for pre-eligibility faults.
    """
    _check_lease(lease, "READY")
    lease.state = "POISONED"
    try:
        _check_fixture(lease.fixture)
        lease.request_state = "CORE_CALLED_CLOSE_UNKNOWN"
        public, request = bf._read_generated_channels(lease.binding_fd, lease.request_fd, lease.result_fd)
        contract._require(public == lease.public_model and request["source_path"] == "/generated/source.json",
                          "REQUEST_REFUSED")
        lease.request_state, lease.state = "CORE_RETURNED_CLOSE_REPORTED", "REQUEST_READ"
        return {"model_only": True, "public_shape": public, "request_shape": request,
                "request_bookkeeping": lease.request_state, "actual_native_close_provenance": None}
    except bf.FormatRefusal:
        raise
    except OSError:
        raise bf.FormatRefusal("PRIVATE_CHANNEL_REFUSED") from None
    finally:
        # Only core entry creates unknown closure. Earlier failures keep caller ownership.
        if lease.request_state != "CALLER_OWNED_UNATTEMPTED":
            lease.request_fd = None


def _capsule_from_wire(raw):
    contract._require(type(raw) is bytes and 0 < len(raw) <= bf.MAX_CAPSULE_BYTES,
                      "CAPSULE_DELIVERY_REFUSED")
    try:
        value = bf._admin_object(raw, 2)
        contract._require(bf.validate_capsule(value) and bf.capsule_bytes(value) == raw,
                          "CAPSULE_DELIVERY_REFUSED")
        return value
    except bf.FormatRefusal:
        raise bf.FormatRefusal("CAPSULE_DELIVERY_REFUSED") from None


def write_and_readback_generated_result(lease, raw):
    """One bounded write/readback attempt, never public forwarding or persistence."""
    _check_lease(lease, "REQUEST_READ")
    lease.state = "POISONED"
    try:
        _check_fixture(lease.fixture)
        _capsule_from_wire(raw)
        writer, reader = os.fstat(lease.result_fd), os.fstat(lease.result_readback_fd)
        identity = (writer.st_dev, writer.st_ino)
        contract._require(identity == lease.identities[2] == (reader.st_dev, reader.st_ino)
                          and stat.S_ISREG(reader.st_mode) and reader.st_nlink == writer.st_nlink == 1
                          and bf._fd_flags(lease.result_readback_fd) & os.O_ACCMODE == os.O_RDONLY,
                          "CAPSULE_DELIVERY_REFUSED")
        bf._write_generated_result(lease.result_fd, raw)
        before = bf._signature(os.fstat(lease.result_readback_fd))
        readback = bf._bounded_pread(lease.result_readback_fd, bf.MAX_CAPSULE_BYTES)
        after = bf._signature(os.fstat(lease.result_readback_fd))
        contract._require(before == after == bf._signature(os.fstat(lease.result_fd))
                          and readback == raw, "CAPSULE_DELIVERY_REFUSED")
        capsule = _capsule_from_wire(readback)
        lease.state = "READ_BACK"
        return {"model_only": True, "complete_record": True, "identity_equal": True, "postchecks_equal": True,
                "capsule_model": capsule, "publication_witness": None}
    except bf.FormatRefusal:
        raise
    except OSError:
        raise bf.FormatRefusal("CAPSULE_DELIVERY_REFUSED") from None


def _close_caller_owned(lease):
    """Close known caller-owned FDs once. Never retry unknown request closure.

    No file/directory deletion, result repair, capture/archive or hold release.
    The generated tree remains. Cleanup is not native provenance or durability.
    """
    contract._require(type(lease) is _GeneratedChannelLease and lease.token is _FACTORY,
                      "PRIVATE_CHANNEL_REFUSED")
    if lease.closed:
        return
    lease.closed = True
    names = ["binding_fd", "result_fd", "result_readback_fd"]
    if lease.request_state == "CALLER_OWNED_UNATTEMPTED":
        names.append("request_fd")
    failed = False
    for name in names:
        fd = getattr(lease, name)
        setattr(lease, name, None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                failed = True
    fd, lease.fixture.root_fd = lease.fixture.root_fd, None
    lease.fixture.state = "CLOSED_OR_UNKNOWN"
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            failed = True
    lease.state = "CLOSE_UNKNOWN" if failed else "CLOSED_REPORTED"
    if failed:
        raise bf.FormatRefusal("PRIVATE_CHANNEL_REFUSED") from None
