"""The receiver's Content-Length rule under REAL HTTP framing (binding B4 commit 11; corrected by B5 commit 13 after
the Codex B4 fix-check finding 1).

The contract (B5 commit 13, option b): the receiver accepts exactly the HTTP-framed body. With a Content-Length of
N, http.client's HTTPResponse.read1 returns at most the N declared bytes and then closes its file; wire bytes after
them are not part of the response and never reach _stream, and _stream closes the connection after its one GET.
So:
- a frame followed by excess wire bytes gives exactly the N framed bytes (the excess is discarded, not refused);
- an N-byte prefix that is not a valid frame is returned by _stream and refused by _decode (decode_refused);
- a missing Content-Length (including chunked) refuses http_length_missing before any body byte is read;
- B6 commit 16 (Codex B5 finding 2): a Transfer-Encoding other than identity refuses http_transfer_encoding before
  any body byte is read, even with a Content-Length, because http.client then frames by chunks and ignores
  Content-Length; an identity Transfer-Encoding is still framed by Content-Length;
- a body shorter than declared refuses blob_truncated; a declaration over the global limit or malformed refuses
  blob_over_limit.
blob_over_declared, and blob_over_limit raised inside bounded.read_within, stay as DEFENSIVE checks for a reader
that over-delivers. With the Transfer-Encoding refusal, every accepted response is framed by Content-Length alone,
which cannot produce that reader, so those two are checked in isolation with an explicitly over-delivering reader
(the last test), not as a property of the real transport.

The real-framing tests replace http.client.HTTPSConnection by the REAL http.client.HTTPConnection whose connect()
attaches an in-memory socket: putrequest, endheaders, getresponse, HTTPResponse.begin and HTTPResponse.read1 are the
standard library's own code; only TCP and TLS are absent. No network, SDK import or credential."""
from __future__ import annotations

import http.client
import io
import time

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import sdk_modal

LIMIT = 2**17            # _decode needs blob_limit - 65536 >= the frame size
CRLF = bytes((13, 10))
HOST = "blob.example.com"


def payload(n):
    return bytes(range(256)) * (n // 256) + bytes(range(n % 256))


def frame(n=1000):
    """One exact protocol-4 pickle frame of n bytes, built by hand in the grammar _decode checks (no pickle)."""
    body = bytes((0x42,)) + n.to_bytes(4, "little") + payload(n) + bytes((0x94, 0x2E))
    return bytes((0x80, 0x04, 0x95)) + len(body).to_bytes(8, "little") + body


def http_wire(status, headers, body):
    lines = [f"HTTP/1.1 {status} TEST".encode("ascii")]
    lines += [f"{name}: {value}".encode("ascii") for name, value in headers.items()]
    return CRLF.join(lines) + CRLF + CRLF + body


class WireFile(io.BytesIO):
    """B6 commit 15: _stream closes the response in its finally, which closes this file, and tell() on a closed
    BytesIO raises ValueError. close() records the read position first; position() returns it after the close."""

    def __init__(self, data):
        super().__init__(data)
        self.position_at_close = None

    def close(self):
        if not self.closed:
            self.position_at_close = self.tell()
        super().close()

    def position(self):
        return self.position_at_close if self.closed else self.tell()


class WireSocket:
    def __init__(self, wire):
        self.wire = wire
        self.sent = []
        self.files = []

    def sendall(self, data):
        self.sent.append(bytes(data))

    def makefile(self, mode, *_args, **_kwargs):
        assert mode == "rb"
        fh = WireFile(self.wire)
        self.files.append(fh)
        return fh

    def settimeout(self, _seconds):
        pass

    def close(self):
        pass


CAUGHT = []   # Step D F1: the last refusal _real_stream caught, for the no-text checks


def _real_stream(monkeypatch, status, headers, body, raw=None):
    """_stream through the real http.client framing; returns (code or bytes, the socket, the wire). ``raw`` (Step D
    F1) replaces the built wire by exact bytes, for a malformed response."""
    for name in sdk_modal._TLS_ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    wire = http_wire(status, headers, body) if raw is None else raw
    conns = []

    class WireConnection(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)
            self.context = context
            self.wire_sock = None
            conns.append(self)

        def connect(self):
            self.wire_sock = WireSocket(wire)
            self.sock = self.wire_sock

    monkeypatch.setattr("http.client.HTTPSConnection", WireConnection)
    try:
        result = sdk_modal._stream(HOST, "/o?x=1", time.monotonic() + 5.0, LIMIT, {})
    except terms.RehearsalRefusal as exc:
        result = exc.reason
        CAUGHT[:] = [exc]
    assert len(conns) == 1
    assert (conns[0].host, conns[0].port) == (HOST, 443)
    assert conns[0].context.check_hostname is True
    sock = conns[0].wire_sock
    sent = b"".join(sock.sent)
    assert sent.count(b"GET ") == 1
    assert sent.startswith(b"GET /o?x=1 HTTP/1.1" + CRLF)
    assert b"Accept-Encoding: identity" + CRLF in sent
    return result, sock, wire


def test_an_exact_frame_is_received_and_decodes(monkeypatch):
    blob = frame()
    got, sock, wire = _real_stream(monkeypatch, 200, {"Content-Length": str(len(blob))}, blob)
    assert got == blob
    assert sdk_modal._decode(got, LIMIT) == payload(1000)
    # B6 commit 15, the instrument's positive control: the whole framed body was read from the wire
    assert sock.files[0].closed
    assert sock.files[0].position() == len(wire)


@pytest.mark.parametrize("excess", [1, 150, LIMIT + 1])
def test_wire_bytes_after_the_declared_frame_are_never_received(monkeypatch, excess):
    """Exactly the N framed bytes arrive; the excess is outside the HTTP response and is discarded, not refused."""
    blob = frame()
    got, sock, wire = _real_stream(monkeypatch, 200, {"Content-Length": str(len(blob))}, blob + payload(excess))
    assert got == blob
    assert sdk_modal._decode(got, LIMIT) == payload(1000)
    assert sock.files[0].position() == len(wire) - excess   # B6 commit 15: no excess byte was read


def test_an_n_byte_prefix_that_is_not_a_frame_refuses_at_decode(monkeypatch):
    blob = frame()
    got, _sock, _wire = _real_stream(monkeypatch, 200, {"Content-Length": str(len(blob) - 10)}, blob)
    assert got == blob[:-10]
    with pytest.raises(terms.RehearsalRefusal) as caught:
        sdk_modal._decode(got, LIMIT)
    assert caught.value.reason == "decode_refused"


@pytest.mark.parametrize(("headers", "body"), [
    ({}, b""),
    ({}, payload(10)),
    ({}, payload(LIMIT + 1)),
    ({"Transfer-Encoding": "chunked"}, b"a" + CRLF + payload(10) + CRLF + b"0" + CRLF + CRLF),
])
def test_a_missing_length_refuses_before_any_body_byte_is_read(monkeypatch, headers, body):
    got, sock, wire = _real_stream(monkeypatch, 200, headers, body)
    assert got == "http_length_missing"
    assert len(sock.files) == 1
    assert sock.files[0].closed   # B6 commit 15: _stream closed it, so the position is the one recorded at close
    assert sock.files[0].position() == len(wire) - len(body)


def chunked_body(data):
    return f"{len(data):x}".encode("ascii") + CRLF + data + CRLF + b"0" + CRLF + CRLF


@pytest.mark.parametrize(("declared", "decoded"), [
    ("100", 150),           # Content-Length smaller than the decoded chunked body
    ("1000", 10),           # Content-Length larger than the decoded chunked body
    ("100", LIMIT + 1),     # a small Content-Length over a decoded body past the global limit
])
@pytest.mark.parametrize("encoding", ["chunked", "Chunked", "gzip, chunked"])
def test_chunked_framing_with_a_content_length_refuses_before_any_body_byte_is_read(
        monkeypatch, declared, decoded, encoding):
    """B6 commit 16: _stream refuses every one before reading the body. ``chunked`` and ``Chunked`` are recognised
    chunked framing: the real HTTPResponse frames them by chunks and ignores Content-Length. ``gzip, chunked`` is a
    list form that http.client does not recognise as chunked (it compares the whole lower-cased field to
    "chunked"), so it would be framed by Content-Length; the adapter still refuses it conservatively before any
    body read (B7 commit 17)."""
    body = chunked_body(payload(decoded))
    got, sock, wire = _real_stream(monkeypatch, 200, {"Content-Length": declared, "Transfer-Encoding": encoding},
                                   body)
    assert got == "http_transfer_encoding"
    assert sock.files[0].closed
    assert sock.files[0].position() == len(wire) - len(body)


def test_an_identity_transfer_encoding_is_still_framed_by_content_length(monkeypatch):
    blob = frame()
    got, sock, wire = _real_stream(monkeypatch, 200, {"Content-Length": str(len(blob)),
                                                      "Transfer-Encoding": "identity"}, blob + payload(150))
    assert got == blob
    assert sock.files[0].position() == len(wire) - 150


@pytest.mark.parametrize(("status", "headers", "body", "code"), [
    (200, {"Content-Length": "1018"}, frame()[:-50], "blob_truncated"),
    (200, {"Content-Length": str(LIMIT + 1)}, payload(10), "blob_over_limit"),
    (200, {"Content-Length": "12a"}, payload(10), "blob_over_limit"),
    (200, {"Content-Length": "10", "Content-Encoding": "gzip"}, payload(10), "http_encoding"),
    (302, {"Content-Length": "0", "Location": "https://elsewhere.example.com/x"}, b"", "http_status"),
])
def test_each_refusal_the_real_transport_can_produce(monkeypatch, status, headers, body, code):
    got, _sock, _wire = _real_stream(monkeypatch, status, headers, body)
    assert got == code


SERVER_TEXT = "SRVTEXT9q"
STATUS_OK = b"HTTP/1.1 200 OK" + CRLF


@pytest.mark.parametrize("raw", [
    b"NOT-HTTP " + SERVER_TEXT.encode() + CRLF + CRLF,                     # BadStatusLine
    b"HTTP/1.1 2x0 " + SERVER_TEXT.encode() + CRLF + CRLF,                 # BadStatusLine (status not a number)
    b"HTTP/2.0 200 " + SERVER_TEXT.encode() + CRLF + CRLF,                 # UnknownProtocol
    STATUS_OK + b"X-A: " + SERVER_TEXT.encode() * 8000 + CRLF + CRLF,      # LineTooLong (header line)
    STATUS_OK + b"".join(b"X-%d: %s" % (i, SERVER_TEXT.encode()) + CRLF for i in range(101)) + CRLF,  # > 100 headers
    b"",                                                                   # RemoteDisconnected (an OSError)
])
def test_a_malformed_response_refuses_http_fault_without_server_text(monkeypatch, raw):
    """Step D F1 (reviewer 2): http.client raises HTTPException, not an OSError, for a malformed response. _stream
    maps it to the typed http_fault with no chained exception and no server text, like a transport fault."""
    CAUGHT.clear()
    got, _sock, _wire = _real_stream(monkeypatch, None, None, None, raw=raw)
    assert got == "http_fault"
    exc = CAUGHT[0]
    assert exc.__cause__ is None and exc.__suppress_context__ is True
    assert SERVER_TEXT not in str(exc) and SERVER_TEXT not in repr(exc)


def test_the_malformed_cases_really_are_http_exceptions():
    """The instrument's control: the same wires make the real http.client raise HTTPException (not OSError)."""
    for raw in (b"NOT-HTTP x" + CRLF + CRLF, b"HTTP/2.0 200 x" + CRLF + CRLF):
        response = http.client.HTTPResponse(WireSocket(raw))
        with pytest.raises(http.client.HTTPException) as caught:
            response.begin()
        assert not isinstance(caught.value, OSError)


class OverDeliveringReader:
    """DEFENSIVE only: a response whose read1 returns bytes past its declaration. http.client's Content-Length
    framing cannot behave like this; it exists to show the two defensive checks still refuse such a reader."""

    def __init__(self, declared, body):
        self.status, self.headers, self.body = 200, {"Content-Length": declared}, body

    def getheader(self, name):
        return self.headers.get(name)

    def read1(self, n):
        piece, self.body = self.body[:n], self.body[n:]
        return piece

    def close(self):
        pass


@pytest.mark.parametrize(("declared", "size", "code"), [
    ("100", 150, "blob_over_declared"),
    ("100", 101, "blob_over_declared"),
    ("1000", LIMIT + 1, "blob_over_limit"),
])
def test_the_defensive_checks_refuse_an_over_delivering_reader(monkeypatch, declared, size, code):
    for name in sdk_modal._TLS_ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    response = OverDeliveringReader(declared, payload(size))

    class Connection:
        def __init__(self, host, port, timeout=None, context=None):
            self.sock = None

        def putrequest(self, *_args, **_kwargs):
            pass

        def putheader(self, *_args):
            pass

        def endheaders(self):
            self.sock = WireSocket(b"")

        def getresponse(self):
            return response

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        sdk_modal._stream(HOST, "/o", time.monotonic() + 5.0, LIMIT, {})
    assert caught.value.reason == code
