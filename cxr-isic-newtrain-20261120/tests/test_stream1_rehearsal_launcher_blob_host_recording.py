"""Binding B2 commit 3, launcher V9.2 (PI FINAL 20261112-0930, Q19 = A): the receiver keeps ONLY the host name of the
BlobGet download URL, never its query or path, and the collect record carries it; the refusal codes are unchanged
and the bound host list stays empty. Pure checks with fakes: no SDK, network, credential or state folder."""
from __future__ import annotations

import time

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import launcher, sdk_modal

SECRET = "QUERYMARKER7f3a"
PATHMARK = "PATHMARKER9c1e"
HOST = "blob-store.example.com"
URL = f"https://{HOST}/{PATHMARK}/object?X-Amz-Signature={SECRET}&X-Amz-Expires=60"
LIMIT = 2**20


def refused(reason, function, *args, **kwargs):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        function(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


def _no_get(*_args, **_kwargs):
    raise AssertionError("no request may be made here")


def _adapter_with(monkeypatch, url, hosts=frozenset()):
    monkeypatch.setattr(sdk_modal, "L6_BLOB_HOSTS", hosts)
    monkeypatch.setattr(sdk_modal, "_rpc", lambda *_args: url)
    monkeypatch.setattr(sdk_modal, "_stream", _no_get)
    return sdk_modal.ModalAdapter()


def _no_marker(*texts):
    for text in texts:
        assert SECRET not in text
        assert PATHMARK not in text


def test_only_the_host_name_is_kept():
    assert sdk_modal.observed_blob_host(URL) == HOST
    assert sdk_modal.observed_blob_host("https://Blob-Store.Example.com:443/a?b=c") == HOST
    for bad in (None, URL.encode("ascii"), "", "http://x.example.com/a", "https://localhost/a",
                "https://x.example.com" + chr(233) + "/a", "https://[::1]/a", "https://x.example.com/" + "a" * 9000):
        assert sdk_modal.observed_blob_host(bad) is None


def test_an_unbound_list_refuses_after_one_blob_get_and_keeps_the_host_alone(monkeypatch):
    adapter = _adapter_with(monkeypatch, URL)
    exc = refused("l6_blob_hosts_unbound", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_host == HOST
    _no_marker(str(exc), repr(exc), repr(vars(adapter)))


def test_a_host_outside_the_bound_list_refuses_url_refused_and_is_kept(monkeypatch):
    adapter = _adapter_with(monkeypatch, URL, frozenset({"other-store.example.com"}))
    exc = refused("url_refused", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_host == HOST
    _no_marker(str(exc), repr(exc), repr(vars(adapter)))


def test_a_malformed_url_keeps_no_host(monkeypatch):
    adapter = _adapter_with(monkeypatch, "http://" + HOST + "/" + PATHMARK + "?" + SECRET)
    refused("l6_blob_hosts_unbound", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_host is None


def test_a_malformed_bound_list_still_refuses_before_any_rpc(monkeypatch):
    monkeypatch.setattr(sdk_modal, "L6_BLOB_HOSTS", frozenset({"Not A Host"}))
    monkeypatch.setattr(sdk_modal, "_rpc", _no_get)
    adapter = sdk_modal.ModalAdapter()
    refused("l6_blob_hosts_unbound", adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert adapter.observed_host is None


def test_the_sealed_bound_list_is_the_one_pi_host():   # Step D (PI FINAL 20261116-1022): was the empty list
    assert sdk_modal.L6_BLOB_HOSTS == frozenset({"duot2hadvvkdh.cloudfront.net"})
    assert sdk_modal.L6_SIGNED_QUERY is True
    assert sdk_modal.ModalAdapter().observed_host is None


class _FakeFit:
    def __init__(self):
        self.call_id, self.run_id, self.fit = "fc-test", "reh-20261112-a", "convnext_tiny"
        self.unresolved = []
        self.records = []

    def record(self, phase, **fields):
        self.records.append((phase, fields))
        return fields


class _HostAdapter:
    observed_host = None

    def collect(self, *_args, **_kwargs):
        self.observed_host = HOST
        raise terms.RehearsalRefusal("l6_blob_hosts_unbound", "the SDK adapter refused; no provider text is kept")


def test_the_collect_record_carries_the_host_name_alone():
    fit = _FakeFit()
    collect = vars(launcher)["_collect"]
    code = collect(fit, _HostAdapter(), time.monotonic, time.monotonic() + 5.0, launcher.DEFAULT_BINDINGS)  # commit 6
    assert code == launcher.EXIT_COLLECT_FAILED
    assert fit.records == [(launcher.COLLECT_FAILED, {"blob_host": HOST, "reason": "l6_blob_hosts_unbound"})]
    _no_marker(repr(fit.records))


def test_an_absent_or_malformed_adapter_host_is_recorded_as_none():
    observed = vars(launcher)["_observed_host"]
    assert observed(object()) is None
    for value in (None, URL, "Not A Host", 7, HOST.upper()):
        assert observed(type("A", (), {"observed_host": value})()) is None
    assert observed(type("A", (), {"observed_host": HOST})()) == HOST
