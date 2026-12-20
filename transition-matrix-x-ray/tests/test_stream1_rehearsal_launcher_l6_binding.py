"""Step D (PI FINAL 20261116-1022): the real adapter's L6 host list is exactly the one PI-approved host and the signed
query is allowed; every other Q26 rule is unchanged. These checks use the BOUND constants (no monkeypatch of the list),
synthetic URLs only, and fakes for ``_rpc`` and ``_stream`` (the FIX2 test runs the real ``_stream`` and
http.client over an in-memory socket): no SDK, network, credential or state folder."""
from __future__ import annotations

import http.client
import io

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import sdk_modal

BOUND = "duot2hadvvkdh.cloudfront.net"
SECRET = "QUERYMARKER5e2a"
PATHMARK = "PATHMARKER8d4f"
LIMIT = 2**20


def refused(reason, function, *args, **kwargs):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        function(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


def _no_get(*_args, **_kwargs):
    raise AssertionError("no request may be made here")


def test_the_list_is_exactly_the_one_pi_host_and_the_signed_query_is_on():
    assert sdk_modal.L6_BLOB_HOSTS == frozenset({BOUND})
    assert sdk_modal.L6_SIGNED_QUERY is True
    assert all(sdk_modal._HOST.fullmatch(h) for h in sdk_modal.L6_BLOB_HOSTS)


@pytest.mark.parametrize("url", [
    f"https://{BOUND}/{PATHMARK}/o?X-Amz-Signature={SECRET}&X-Amz-Expires=60",
    f"https://{BOUND}:443/{PATHMARK}/o?Signature={SECRET}",
    f"https://{BOUND}/{PATHMARK}/o",
])
def test_a_url_on_the_bound_host_passes_the_target_check(url):
    host, target = sdk_modal._target(url)
    assert host == BOUND
    assert target.startswith("/" + PATHMARK + "/o")


@pytest.mark.parametrize("url", [
    f"https://x.{BOUND}/a?s={SECRET}",               # no suffix match
    f"https://{BOUND}.example.com/a?s={SECRET}",     # no prefix match
    f"https://other-store.example.com/a?s={SECRET}",
    f"https://{BOUND.upper()}/a",                    # the netloc must be the listed spelling
    f"http://{BOUND}/a",
    f"https://user@{BOUND}/a",
    f"https://{BOUND}:8443/a",
    f"https://{BOUND}/a#{SECRET}",
    f"https://{BOUND}",
    f"https://{BOUND}/a b",
])
def test_every_other_q26_rule_still_refuses(url):
    exc = refused("url_refused", sdk_modal._target, url)
    assert SECRET not in str(exc) and SECRET not in repr(exc)


def test_another_host_refuses_before_any_get_and_only_its_name_is_kept(monkeypatch):
    other = "other-store.example.com"
    monkeypatch.setattr(sdk_modal, "_rpc", lambda *_args: f"https://{other}/{PATHMARK}?s={SECRET}")
    monkeypatch.setattr(sdk_modal, "_stream", _no_get)
    adapter = sdk_modal.ModalAdapter()
    exc = refused("url_refused", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_host == other
    for text in (str(exc), repr(exc), repr(vars(adapter))):
        assert SECRET not in text and PATHMARK not in text


def test_the_bound_host_reaches_the_one_get_and_keeps_only_its_name(monkeypatch):
    seen = []

    def fake_stream(host, target, _deadline, _limit, _held):
        seen.append((host, target))
        return b"not a frame"

    monkeypatch.setattr(sdk_modal, "_rpc", lambda *_args: f"https://{BOUND}/{PATHMARK}/o?s={SECRET}")
    monkeypatch.setattr(sdk_modal, "_stream", fake_stream)
    adapter = sdk_modal.ModalAdapter()
    with pytest.raises(terms.RehearsalRefusal) as caught:
        adapter.collect("fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert caught.value.reason != "l6_blob_hosts_unbound" and caught.value.reason != "url_refused"
    assert seen == [(BOUND, f"/{PATHMARK}/o?s={SECRET}")]   # ONE GET, to the bound host only
    assert adapter.observed_host == BOUND
    for text in (str(caught.value), repr(caught.value), repr(vars(adapter))):
        assert SECRET not in text and PATHMARK not in text


def test_a_malformed_response_echoing_the_signed_target_refuses_http_fault_and_keeps_no_target(monkeypatch, capsys):
    """Step D FIX2 (Codex 20261116-104500Z finding 1; reviewer 2 F1): the bound host answers with its echo of the
    request line, so the real http.client raises BadStatusLine (an HTTPException, not an OSError) carrying the signed
    path and query. The adapter refuses the typed http_fault, chains nothing, and keeps and prints neither. The real
    _stream and http.client run; only TCP and TLS are replaced by an in-memory socket. No network."""
    for name in sdk_modal._TLS_ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    sent = []

    class EchoSocket:
        def sendall(self, data):
            sent.append(bytes(data))

        def makefile(self, mode, *_args, **_kwargs):
            assert mode == "rb"
            request_line = b"".join(sent).split(b"\r\n", 1)[0]
            return io.BytesIO(request_line + b"\r\n\r\n")

        def settimeout(self, _seconds):
            pass

        def close(self):
            pass

    hosts = []

    class EchoConnection(http.client.HTTPConnection):
        def __init__(self, host, port=None, timeout=None, context=None):
            super().__init__(host, port, timeout=timeout)
            hosts.append((host, port, context.check_hostname))

        def connect(self):
            self.sock = EchoSocket()

    monkeypatch.setattr("http.client.HTTPSConnection", EchoConnection)
    monkeypatch.setattr(sdk_modal, "_rpc", lambda *_args: f"https://{BOUND}/{PATHMARK}/o?s={SECRET}")
    adapter = sdk_modal.ModalAdapter()
    exc = refused("http_fault", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    wire = b"".join(sent)
    assert hosts == [(BOUND, 443, True)] and wire.count(b"GET ") == 1                    # ONE GET, the bound host
    assert wire.startswith(f"GET /{PATHMARK}/o?s={SECRET} HTTP/1.1".encode())           # control: the target was sent
    assert exc.__cause__ is None and exc.__suppress_context__ is True
    assert adapter.observed_host == BOUND
    printed = capsys.readouterr()
    for text in (str(exc), repr(exc), repr(vars(adapter)), printed.out, printed.err):
        assert SECRET not in text and PATHMARK not in text
