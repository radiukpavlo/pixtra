"""The real SDK adapter of the minimal rehearsal launcher (PI FINAL 1332; SOURCE ONLY; NOT_RUN; NOT CONTROLLED).

V3 (review FRESH1 finding 2): collect runs under ONE absolute deadline (bounded.call_within, whose cancel hook shuts
the HTTPS socket down), and the body is read by bounded partial reads (bounded.read_within). The launcher bounds
open/enter/spawn/exit/stop the same way. Whether the real SDK behaves in a worker thread is NOT verified here.

The ONLY module of the launcher that imports ``modal``, and only inside its methods, after every launcher gate. The
self-controls never load this file; they use a fake adapter. Ported, not re-designed, from the reviewed LAYOUT child
(rehearsal_minimal_child.py 38668 B / 5cf4f930): the launch body (lines 241-301), the L6-C own-blob receiver and
restricted decoder (lines 304-557) and the AppStop prototype ``_stop_call`` (lines 585-623).

L6 (Step D, PI FINAL 20261116-1022, binds both values; every other Q26 rule below is unchanged):
* ``L6_BLOB_HOSTS`` holds exactly ONE PI-approved host, ``duot2hadvvkdh.cloudfront.net``, the host name m1host4's
  one BlobGet returned. The list is a root/PI qualification, never discovered here, matched exactly (no suffix or
  wildcard). While it was empty every real collect refused ``l6_blob_hosts_unbound`` (that check stays, fail-closed);
  a download URL on any other host refuses ``url_refused`` in ``_target`` before any GET, and only its host name is
  recorded.
  V9.2 (PI FINAL 20261112-0930 Q19 = A): that refusal now comes after the ONE BlobGet, and ``observed_host`` keeps the
  download URL's host name ALONE (``observed_blob_host``) for the run record; the scheme, port, path and query are
  never kept, and no GET is made to an unlisted host. A non-empty list with a malformed entry still refuses first.
  B4 commit 8: download URLs are split without urlsplit's lru_cache, so no complete URL outlives the operation.
  B4 commit 11: the download must declare its Content-Length (else ``http_length_missing``, before any body read),
  so a chunked or close-delimited download refuses; a declaration over the global limit or malformed refuses
  ``blob_over_limit`` and a shorter body ``blob_truncated``. B6 commit 16 (Codex B5 finding 2): a Transfer-Encoding
  other than identity refuses ``http_transfer_encoding`` before any body read even when a Content-Length is present,
  because http.client then frames by chunks and ignores Content-Length; so every accepted response is framed by
  Content-Length alone. B5 commit 14 (the narrower contract, option b): the receiver accepts exactly that
  HTTP-framed body. With Content-Length N, http.client's ``read1`` returns at most N bytes; wire bytes after them
  are not part of the response, never reach the receiver and are discarded when the connection is closed after the
  one GET. A frame's validity is decided by ``_decode``, so an N-byte prefix that is not a valid frame refuses
  ``decode_refused``. ``blob_over_declared`` (and ``blob_over_limit`` inside ``read_within``) are defensive checks
  for a reader that over-delivers; with the Transfer-Encoding refusal the real transport cannot reach them.
* ``L6_SIGNED_QUERY`` is True (Step D; CONTRACT U-1 decided by the PI): a pre-signed download URL carries its
  authorization in the query, which is allowed only together with the non-empty host list and is never logged,
  recorded, printed or kept.
Step C (PI FINAL 20261115-1744 item 2): a failed result (``result_status``) carries, on its refusal, the worker's
PayloadRefusal code token alone (``refusal_token``), and ``collect`` keeps it as ``observed_refusal`` for the run
record. modal 1.6.1 sets a failed result's ``exception`` text to ``repr(exc)`` (container_io_manager.py lines 367
and 388); only the token of at most 64 characters of ``[a-z0-9_]`` before ``: `` is taken from it, never the
message or any other text, and the launcher records the token only if it is one of P's fixed codes.
Every fault is a typed RehearsalRefusal or TimeoutError with a fixed code; no SDK, provider or URL text is kept.
"""
from __future__ import annotations

import contextlib
import os
import re
import socket
import time
from typing import Any, Self
from urllib.parse import urlsplit

from cxr_audit.cloud.rehearsal_terms import FRAME_PREFIX, RehearsalRefusal
from cxr_rehearsal_launcher import bounded

L6_BLOB_HOSTS: frozenset[str] = frozenset({"duot2hadvvkdh.cloudfront.net"})   # Step D (PI FINAL 20261116-1022)
L6_SIGNED_QUERY = True                              # Step D: the Q26 signed-query rule with the bound host
_OUTPUTS_TIMEOUT_S = 55.0                           # modal 1.6.1 OUTPUTS_TIMEOUT (child line 318)
_URL_MAX = 8192
_FRAME_TARGET = 65536
_PROTO4, _FRAME, _BINBYTES, _TAIL = b"\x80\x04", 0x95, 0x42, b"\x94."
_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+")
_BLOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_LENGTH = re.compile(r"[0-9]{1,10}")
_REFUSAL_REPR = re.compile(r"PayloadRefusal\(['\"]([a-z][a-z0-9_]{0,63}): ")   # Step C: repr(PayloadRefusal)
_TLS_ENV_OVERRIDES = ("SSL_CERT_FILE", "SSL_CERT_DIR")   # V9.3: would redirect the default trust store
# B4 commit 8 (Codex binding review finding 1): CPython's urlsplit is wrapped by functools.lru_cache (3.11+), which
# keeps every complete URL argument and its SplitResult (path and query included) in a process-global cache after
# the call returns. The receiver therefore splits download URLs with the undecorated function, which lru_cache
# exposes as ``__wrapped__`` (functools.update_wrapper): the same split, so every URL restriction below is
# unchanged, and no cache entry. Without an uncached parser the URL is refused (fail closed), never parsed by a
# caching one.


def _no_uncached_split(_url: str) -> Any:
    """The fail-closed stand-in: every caller maps this ValueError to its refusal."""
    raise ValueError("no uncached URL parser")


_SPLIT_UNCACHED = getattr(urlsplit, "__wrapped__", _no_uncached_split)


def _fault(code: str) -> RehearsalRefusal:
    return RehearsalRefusal(code, "the SDK adapter refused; no provider text is kept")


def refusal_token(exception: Any) -> str | None:
    """Step C: the code token alone of a worker's PayloadRefusal, from a failed result's ``exception`` text
    (``PayloadRefusal('<code>: ...`` or with double quotes), or None for any other value or form. The message and
    the rest of the text are never kept."""
    if type(exception) is not str:
        return None
    match = _REFUSAL_REPR.match(exception)
    return match.group(1) if match is not None else None


def _split(url: str) -> Any:
    """``urlsplit`` without its cache (commit 8). Raises ValueError when no uncached parser is available."""
    return _SPLIT_UNCACHED(url)


def observed_blob_host(url: Any) -> str | None:
    """V9.2: the host name ALONE of a BlobGet download URL (lower-case, no port), or None. The scheme, user info,
    port, path, query and fragment are never returned or kept."""
    if type(url) is not str or not 0 < len(url) <= _URL_MAX or not url.isascii() or not url.isprintable():
        return None
    try:
        parts = _split(url)   # commit 8: no cache keeps the URL
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme != "https" or type(host) is not str or _HOST.fullmatch(host) is None:
        return None
    return host


class _Session:
    """``with`` enters ``app.run(detach=True)``; ``app_id`` and ONE ``spawn`` are available inside."""

    def __init__(self, *, app_name: str, environment: str, image_id: str, options: dict, function: Any):
        import modal  # the launcher's only SDK import route, reached after every gate

        self._app = modal.App(app_name, include_source=True)
        image = modal.Image.from_id(image_id)
        self._function = self._app.function(image=image, **options)(function)
        self._run = self._app.run(detach=True, environment_name=environment)
        self._spawned = False

    def __enter__(self) -> Self:
        self._run.__enter__()
        return self

    def __exit__(self, *exc: object) -> Any:
        return self._run.__exit__(*exc)

    @property
    def app_id(self) -> Any:
        return self._app.app_id

    def spawn(self, **kwargs: Any) -> Any:
        if self._spawned:
            raise _fault("second_spawn")
        self._spawned = True
        call = self._function.spawn(**kwargs)
        return getattr(call, "object_id", None)


class ModalAdapter:
    def __init__(self) -> None:
        self.observed_host: str | None = None   # V9.2: the last collect's BlobGet host name alone, or None
        self.observed_refusal: str | None = None   # Step C: the last collect's refusal code token alone, or None

    def version(self) -> Any:
        import modal

        return getattr(modal, "__version__", None)

    def open_app(self, *, app_name: str, environment: str, image_id: str, options: Any, function: Any) -> _Session:
        return _Session(app_name=app_name, environment=environment, image_id=image_id, options=dict(options),
                        function=function)

    # ---- collect: the L6-C receiver ----

    def collect(self, call_id: str, *, timeout_s: float, blob_limit: int) -> bytes:
        """V3-2: the whole receive (RPC polls, BlobGet, DNS, connect, TLS, headers and body) has ONE absolute
        deadline; at the deadline the socket is shut down and the caller regains control (bounded.call_within).

        V9.3 (PI FINAL 20261112-0945 Q26, the approved signed-query rule, verbatim):
        "The rehearsal client follows a BlobGet `download_url` only if its host is exactly one PI-approved host
        (no suffix match), by HTTPS on port 443, with no user info, no fragment and no redirect, in ONE GET with no
        retry. TLS certificate and hostname verification use the default trust store and are never disabled or
        overridden. A query string is allowed (`L6_SIGNED_QUERY = True`) only together with a non-empty approved
        host list, because a pre-signed URL carries its authorization in the query. The query and the path are
        never logged, recorded, printed or kept. Only the host name (lower-case, no port) is recorded, in the run
        record. The body is read to at most 8,519,696 B under one absolute deadline (FINAL 1440 L6-C). While the
        list is empty, `L6_SIGNED_QUERY` stays False and every collect refuses."
        """
        self.observed_host = None
        self.observed_refusal = None   # Step C: a failed result's PayloadRefusal code token alone, or None
        if L6_BLOB_HOSTS and not all(_HOST.fullmatch(h) for h in L6_BLOB_HOSTS):
            raise _fault("l6_blob_hosts_unbound")
        deadline = time.monotonic() + timeout_s
        held: dict[str, Any] = {}

        def receive() -> bytes:
            try:
                url = _rpc(call_id, deadline)
            except RehearsalRefusal as refusal:
                self.observed_refusal = getattr(refusal, "refusal_token", None)   # Step C: the token alone
                raise
            self.observed_host = observed_blob_host(url)   # V9.2: the host name alone; the URL stays local
            if not L6_BLOB_HOSTS:
                raise _fault("l6_blob_hosts_unbound")     # V9.2: after the ONE BlobGet; no GET to the host
            host, target = _target(url)
            return _decode(_stream(host, target, deadline, blob_limit, held), blob_limit)

        def cancel() -> None:
            sock = getattr(held.get("conn"), "sock", None)
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                with contextlib.suppress(OSError):
                    sock.close()

        return bounded.call_within(receive, deadline=deadline, cancel=cancel)

    # ---- stop: one AppStop of the own App ----

    def stop(self, app_id: str, *, timeout_s: float) -> None:
        acknowledged = False
        try:
            from google.protobuf import empty_pb2
            from modal._utils.async_utils import synchronizer
            from modal.client import _Client
            from modal_proto import api_pb2

            async def _one_request() -> Any:
                client = await _Client.from_env()
                request = api_pb2.AppStopRequest(app_id=app_id, source=api_pb2.APP_STOP_SOURCE_PYTHON_CLIENT)
                return await client._stub.AppStop(request, retry=None, timeout=timeout_s)

            reply = synchronizer.create_blocking(_one_request)()
            if type(reply) is empty_pb2.Empty:
                size = reply.ByteSize()
                acknowledged = type(size) is int and size == 0
        except Exception:  # noqa: BLE001 - every import, bridge, auth, request, RPC or reply fault is one unknown stop
            acknowledged = False
        if acknowledged is not True:
            raise _fault("stop_unknown")


def _leg(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("collect window passed")
    return left


def _rpc(call_id: str, deadline: float) -> str:
    """ONE client acquisition, FunctionGetOutputs polls (retry None) within the window, then ONE BlobGet."""
    try:
        from modal._utils.async_utils import synchronizer
        from modal.client import _Client
        from modal_proto import api_pb2 as pb

        async def _requests() -> Any:
            client = await _Client.from_env()
            while True:
                leg = _leg(deadline)
                request = pb.FunctionGetOutputsRequest(function_call_id=call_id, timeout=min(_OUTPUTS_TIMEOUT_S, leg),
                                                       last_entry_id="0-0", clear_on_success=False, start_idx=0,
                                                       end_idx=0)
                response = await client._stub.FunctionGetOutputs(request, retry=None, timeout=leg)
                if type(response) is pb.FunctionGetOutputsResponse and len(response.outputs) == 0:
                    continue
                blob_id = _own_blob_id(response, pb)
                break
            reply = await client._stub.BlobGet(pb.BlobGetRequest(blob_id=blob_id), retry=None, timeout=_leg(deadline))
            if type(reply) is not pb.BlobGetResponse or type(reply.download_url) is not str:
                raise _fault("blob_get_reply")
            return reply.download_url

        return synchronizer.create_blocking(_requests)()
    except (RehearsalRefusal, TimeoutError):
        raise
    except Exception:  # noqa: BLE001 - every SDK or RPC fault is one fixed code
        raise _fault("collect_rpc") from None


def _own_blob_id(response: Any, pb: Any) -> str:
    if type(response) is not pb.FunctionGetOutputsResponse or len(response.outputs) != 1:
        raise _fault("result_cardinality")
    item = response.outputs[0]
    if type(item) is not pb.FunctionGetOutputsItem or item.idx != 0 or type(item.result) is not pb.GenericResult:
        raise _fault("result_identity")
    result = item.result
    if result.status != pb.GenericResult.GENERIC_STATUS_SUCCESS:
        refusal = _fault("result_status")
        refusal.refusal_token = refusal_token(result.exception)   # Step C: the worker's code token alone, or None
        raise refusal
    if item.data_format != pb.DATA_FORMAT_PICKLE:
        raise _fault("result_format")
    which = result.WhichOneof("data_oneof")
    if which == "data":
        raise _fault("inline_received_predecode")
    if which != "data_blob_id":
        raise _fault("result_oneof")
    blob_id = result.data_blob_id
    if type(blob_id) is not str or _BLOB_ID.fullmatch(blob_id) is None:
        raise _fault("blob_id")
    return blob_id


def _target(url: Any) -> tuple[str, str]:
    if (type(url) is not str or not 0 < len(url) <= _URL_MAX or not url.isascii() or not url.isprintable()
            or " " in url or "\\" in url or "#" in url):
        raise _fault("url_refused")
    try:
        parts = _split(url)   # commit 8: no cache keeps the URL
        port = parts.port
    except ValueError:
        raise _fault("url_refused") from None
    host = parts.hostname
    if (parts.scheme != "https" or type(host) is not str or host not in L6_BLOB_HOSTS
            or parts.netloc not in (host, host + ":443") or port not in (None, 443)
            or parts.username is not None or parts.password is not None or parts.fragment != ""
            or not parts.path.startswith("/") or (parts.query != "" and L6_SIGNED_QUERY is not True)):
        raise _fault("url_refused")
    return host, parts.path + ("?" + parts.query if parts.query else "")


def _tls_context() -> Any:
    """V9.3 (Q26 TLS sentence): the default trust store with certificate and hostname verification ON. An
    environment variable that would redirect the trust store refuses ``tls_override``; a context that is not
    CERT_REQUIRED with hostname checking refuses ``tls_unverified``. Nothing here weakens the default context."""
    import ssl

    if any(os.environ.get(name) for name in _TLS_ENV_OVERRIDES):
        raise _fault("tls_override")
    context = ssl.create_default_context()
    if context.verify_mode != ssl.CERT_REQUIRED or context.check_hostname is not True:
        raise _fault("tls_unverified")
    return context


def _stream(host: str, target: str, deadline: float, blob_limit: int, held: dict) -> bytes:
    import http.client

    conn = http.client.HTTPSConnection(host, 443, timeout=_leg(deadline), context=_tls_context())
    held["conn"] = conn  # the cancel hook of collect shuts this socket down at the deadline
    response = None
    try:
        conn.putrequest("GET", target, skip_accept_encoding=True)
        conn.putheader("Accept-Encoding", "identity")
        conn.endheaders()
        sock = conn.sock
        if sock is None:
            raise _fault("http_connection")
        response = conn.getresponse()
        if response.status != 200:
            raise _fault("http_status")
        encoding = response.getheader("Content-Encoding")
        if encoding is not None and encoding.strip().lower() != "identity":
            raise _fault("http_encoding")
        declared = response.getheader("Content-Length")
        if declared is None:   # B4 commit 11: fail closed; no body is read without a declared length
            raise _fault("http_length_missing")
        # B6 commit 16 (Codex B5 finding 2): http.client frames a chunked response by its chunks and ignores
        # Content-Length, so any Transfer-Encoding other than identity refuses before any body read, even with a
        # Content-Length. Every accepted response is then framed by Content-Length alone.
        transfer = response.getheader("Transfer-Encoding")
        if transfer is not None and transfer.strip().lower() != "identity":
            raise _fault("http_transfer_encoding")
        if _LENGTH.fullmatch(declared) is None or int(declared) > blob_limit:
            raise _fault("blob_over_limit")
        # V3-2: bounded partial reads (read1: at most one receive each), the deadline checked between receives;
        # with Content-Length framing (non-identity Transfer-Encoding refused above) http.client's read1 stops at the
        # declared length, so read_within's blob_over_limit is defensive (B5 commit 14; B6 commit 16)
        body = bounded.read_within(response.read1, deadline=deadline, limit=blob_limit, set_timeout=sock.settimeout)
        if len(body) < int(declared):
            raise _fault("blob_truncated")
        if len(body) > int(declared):   # defensive: only a reader that over-delivers (B5 commit 14; B6 commit 16)
            raise _fault("blob_over_declared")
        return body
    except (RehearsalRefusal, TimeoutError):
        raise
    except (OSError, http.client.HTTPException):   # Step D F1 (reviewer 2): a malformed response is typed too
        raise _fault("http_fault") from None
    finally:
        try:
            if response is not None:
                response.close()
        finally:
            conn.close()


def _decode(blob: Any, blob_limit: int) -> bytes:
    """The worker frame inside one exact protocol-4 pickle of a bytes object, by a finite grammar check only: no
    unpickler, opcode execution, global, import or constructor (child _l6_decode)."""
    frame_max = blob_limit - 65536
    if type(blob) is not bytes or not 9 <= len(blob) <= blob_limit or blob[:2] != _PROTO4:
        raise _fault("decode_refused")
    at = 2
    framed = blob[at] == _FRAME
    if framed:
        if len(blob) < 18 or int.from_bytes(blob[3:11], "little") != len(blob) - 11:
            raise _fault("decode_refused")
        at = 11
    if blob[at] != _BINBYTES:
        raise _fault("decode_refused")
    size = int.from_bytes(blob[at + 1:at + 5], "little")
    if not (max(FRAME_PREFIX, 0x100) <= size <= frame_max and (size < _FRAME_TARGET) == framed):
        raise _fault("decode_refused")
    end = at + 5 + size
    if len(blob) != end + 2 or blob[end:] != _TAIL:
        raise _fault("decode_refused")
    return blob[at + 5:end]
