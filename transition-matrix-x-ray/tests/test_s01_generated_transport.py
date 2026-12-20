"""Future Linux generated-FD controls, authored not run. No native launcher."""

import os

import pytest

from cxr_audit.data import blinded_format as bf
from cxr_audit.data import s01_generated_transport as transport


@pytest.fixture
def lease():
    fixture = transport._make_fixture(transport._fixture_spec("N01", "zero"))
    value = transport.prepare_generated_channels(fixture, transport._public_shape_model())
    try:
        yield value
    finally:
        # Close only known caller-owned descriptors, never unlink or retry an unknown close.
        transport._close_caller_owned(value)


def model_bytes(lease):
    value = bf.finalize_capsule(lease.public_model, bf.scan_syntax(b"0"),
        {"source_digest_matches": True, "source_unchanged": True, "code_unchanged": False,
         "delivery_ready": False, "refusal": None})
    return bf.capsule_bytes(value)


def test_N06_factory_channels_distinct_but_readback_same_result_identity(lease):
    three = [os.fstat(fd) for fd in (lease.binding_fd, lease.request_fd, lease.result_fd)]
    assert len({(s.st_dev, s.st_ino) for s in three}) == 3
    reader = os.fstat(lease.result_readback_fd)
    assert (reader.st_dev, reader.st_ino) == (three[2].st_dev, three[2].st_ino)
    assert lease.result_readback_fd != lease.result_fd
    assert bf._fd_flags(lease.result_readback_fd) & os.O_ACCMODE == os.O_RDONLY
    assert lease.request_state == "CALLER_OWNED_UNATTEMPTED"


def test_N13_one_core_read_transition_no_separate_preaccept(lease, monkeypatch):
    real = bf._read_generated_channels
    real_accept = bf._accept_generated_request
    calls = []
    accept_calls = []

    def accepted(*fds):
        accept_calls.append(fds)
        return real_accept(*fds)

    def observed(*fds):
        calls.append(fds)
        return real(*fds)

    monkeypatch.setattr(bf, "_accept_generated_request", accepted)
    monkeypatch.setattr(bf, "_read_generated_channels", observed)
    admission = transport.accept_generated_request(lease)
    assert len(calls) == 1
    assert len(accept_calls) == 1
    assert accept_calls[0] == calls[0]
    assert admission["request_shape"]["source_path"] == "/generated/source.json"
    assert lease.request_state == "CORE_RETURNED_CLOSE_REPORTED"
    assert admission["actual_native_close_provenance"] is None
    with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
        transport.accept_generated_request(lease)
    assert len(calls) == 1
    assert len(accept_calls) == 1


def test_N07_binding_parse_failure_poisoned_unknown_not_probed_or_reclosed(lease, monkeypatch):
    real_close = os.close
    request_fd = lease.request_fd
    closed = []

    def closing(fd):
        closed.append(fd)
        return real_close(fd)

    def malformed(*_args):
        raise bf.FormatRefusal("AUTHORITY_NOT_BOUND")

    monkeypatch.setattr(os, "close", closing)
    monkeypatch.setattr(bf, "_admin_object", malformed)
    with pytest.raises(bf.FormatRefusal, match="AUTHORITY_NOT_BOUND"):
        transport.accept_generated_request(lease)
    assert closed.count(request_fd) == 1
    assert lease.state == "POISONED"
    assert lease.request_state == "CORE_CALLED_CLOSE_UNKNOWN"
    assert lease.request_fd is None
    transport._close_caller_owned(lease)
    assert closed.count(request_fd) == 1


def test_N09_result_wrong_mode_refuses_before_write(lease, monkeypatch):
    os.close(lease.result_fd)
    lease.result_fd = os.dup(lease.result_readback_fd)
    writes = []

    def forbidden(*args):
        writes.append(args)
        raise AssertionError("must not write")

    monkeypatch.setattr(os, "write", forbidden)
    with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
        transport.accept_generated_request(lease)
    assert writes == []
    assert lease.state == "POISONED"


@pytest.mark.parametrize("kind", ["directory", "pipe"])
def test_N05_N08_nonregular_binding_refuses_before_read_even_with_pipe_writer_open(lease, monkeypatch, kind):
    os.close(lease.binding_fd)
    pipe_reader, pipe_writer = os.pipe()
    lease.binding_fd = os.dup(lease.fixture.root_fd if kind == "directory" else pipe_reader)
    reads = []

    def no_read(*args):
        reads.append(args)
        raise AssertionError("type admission precedes every read")

    monkeypatch.setattr(bf, "_bounded_pread", no_read)
    try:
        with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
            transport.accept_generated_request(lease)
        assert reads == []
        assert lease.state == "POISONED"
    finally:
        os.close(pipe_reader)
        os.close(pipe_writer)


def test_N06_admin_object_alias_refuses_before_read(lease, monkeypatch):
    os.close(lease.binding_fd)
    lease.binding_fd = os.dup(lease.result_fd)
    reads = []

    def no_read(*args):
        reads.append(args)
        raise AssertionError("alias admission precedes reads")

    monkeypatch.setattr(bf, "_bounded_pread", no_read)
    with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
        transport.accept_generated_request(lease)
    assert reads == []


def test_N14_generated_regular_to_pipe_open_race_refuses_before_read(lease, monkeypatch):
    pipe_reader, pipe_writer = os.pipe()
    real_open = os.open
    reads = []

    def raced(path, flags, *args, **kwargs):
        if path == "source.json":
            assert flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW and flags & os.O_NOCTTY
            return os.dup(pipe_reader)
        return real_open(path, flags, *args, **kwargs)

    def no_read(*args):
        reads.append(args)
        raise AssertionError("immediate fstat precedes read")

    monkeypatch.setattr(os, "open", raced)
    monkeypatch.setattr(bf, "_bounded_pread", no_read)
    try:
        fixture = lease.fixture
        with pytest.raises(bf.FormatRefusal, match="SOURCE_CUSTODY_REFUSED"):
            bf._observe_generated(fixture.root_fd, fixture.relative_parts, fixture.receipt)
        assert reads == []
    finally:
        os.close(pipe_reader)
        os.close(pipe_writer)


def test_N10_positive_short_writes_use_preopened_reader_no_path_reopen(lease, monkeypatch):
    transport.accept_generated_request(lease)
    raw = model_bytes(lease)
    real_write = os.write
    sizes = []

    def short(fd, value):
        sizes.append(len(value))
        return real_write(fd, value[:7])

    def no_open(*_args, **_kwargs):
        raise AssertionError("result must not reopen")

    monkeypatch.setattr(os, "write", short)
    monkeypatch.setattr(os, "open", no_open)
    result = transport.write_and_readback_generated_result(lease, raw)
    assert sizes[0] == len(raw) and len(sizes) > 1
    assert result["complete_record"] is True and result["identity_equal"] is True
    assert os.pread(lease.result_readback_fd, len(raw) + 1, 0) == raw
    assert result["publication_witness"] is None


@pytest.mark.parametrize("failure", ["zero", "error"])
def test_N11_failed_write_retains_prefix_and_consumes_attempt(lease, monkeypatch, failure):
    transport.accept_generated_request(lease)
    raw = model_bytes(lease)
    real_write = os.write
    calls = []

    def broken(fd, value):
        calls.append(len(value))
        if len(calls) == 1:
            return real_write(fd, value[:9])
        if failure == "error":
            raise OSError("synthetic private write fault")
        return 0

    monkeypatch.setattr(os, "write", broken)
    with pytest.raises(bf.FormatRefusal, match="CAPSULE_DELIVERY_REFUSED"):
        transport.write_and_readback_generated_result(lease, raw)
    assert os.pread(lease.result_readback_fd, len(raw) + 1, 0) == raw[:9]
    assert lease.state == "POISONED"
    assert len(calls) == 2
    with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
        transport.write_and_readback_generated_result(lease, raw)
    assert len(calls) == 2


def test_N12_readback_fault_consumes_attempt_without_second_write(lease, monkeypatch):
    transport.accept_generated_request(lease)
    raw = model_bytes(lease)

    def changed(*_args):
        return b"generated-different"

    monkeypatch.setattr(bf, "_bounded_pread", changed)
    with pytest.raises(bf.FormatRefusal, match="CAPSULE_DELIVERY_REFUSED"):
        transport.write_and_readback_generated_result(lease, raw)
    assert lease.state == "POISONED"
    assert os.fstat(lease.result_readback_fd).st_size == len(raw)


@pytest.mark.parametrize("raw", [b"{}\n", b"not-json", b"", b"x" * 8193])
def test_N24_result_wire_rejects_nonclosed_capsules_before_write(lease, raw):
    transport.accept_generated_request(lease)
    with pytest.raises(bf.FormatRefusal, match="CAPSULE_DELIVERY_REFUSED"):
        transport.write_and_readback_generated_result(lease, raw)
    assert lease.state == "POISONED"
    assert os.fstat(lease.result_fd).st_size == 0


@pytest.mark.parametrize("filesystem", ["HOST_SHARE_SYNTHETIC_REQUIRED", "PERSISTENT_RW_SYNTHETIC_REQUIRED"])
def test_native_filesystem_and_forged_fixture_denied_before_any_io(monkeypatch, filesystem):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("no IO permitted")

    monkeypatch.setattr(os, "open", forbidden)
    monkeypatch.setattr(transport.tempfile, "mkdtemp", forbidden)
    held = transport._make_fixture(transport._fixture_spec("N01", "zero", filesystem))
    assert held["state"] == "HELD" and held["actual_filesystem_producer"] is None
    with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
        transport.prepare_generated_channels({"generated_only": True}, transport._public_shape_model())


def test_factory_root_close_fault_is_fixed_refusal_without_retry(monkeypatch):
    real_close = os.close
    closed = []

    def fail_fixture(_name):
        raise bf.FormatRefusal("REQUEST_REFUSED")

    def close_then_fail(fd):
        closed.append(fd)
        real_close(fd)
        raise OSError("generated-close-canary")

    monkeypatch.setattr(transport, "_fixture_bytes", fail_fixture)
    monkeypatch.setattr(os, "close", close_then_fail)
    with pytest.raises(bf.FormatRefusal, match="IO_REFUSED"):
        transport._make_fixture(transport._fixture_spec("N01", "zero"))
    assert len(closed) == 1


def test_readback_readwrite_mode_refuses_before_any_result_write(lease, monkeypatch):
    transport.accept_generated_request(lease)
    raw = model_bytes(lease)
    os.close(lease.result_readback_fd)
    lease.result_readback_fd = transport._open_generated(lease.fixture, "result.json", os.O_RDWR)
    writes = []

    def no_write(*args):
        writes.append(args)
        raise AssertionError("readback direction must be checked before writing")

    monkeypatch.setattr(os, "write", no_write)
    with pytest.raises(bf.FormatRefusal, match="CAPSULE_DELIVERY_REFUSED"):
        transport.write_and_readback_generated_result(lease, raw)
    assert writes == []
    assert os.fstat(lease.result_fd).st_size == 0
    assert lease.state == "POISONED"


def test_repeated_preparation_preserves_the_first_live_lease(lease, monkeypatch):
    root_fd = lease.fixture.root_fd
    attempts = []

    def no_create(*args):
        attempts.append(args[1])
        raise AssertionError("a consumed fixture must refuse before another creation attempt")

    monkeypatch.setattr(transport, "_create_file", no_create)
    with pytest.raises(bf.FormatRefusal, match="PRIVATE_CHANNEL_REFUSED"):
        transport.prepare_generated_channels(lease.fixture, transport._public_shape_model())
    assert attempts == []
    assert lease.fixture.root_fd == root_fd
    assert transport._identity(root_fd) == lease.fixture.root_identity
    assert lease.state == "READY" and lease.fixture.prepared is True
