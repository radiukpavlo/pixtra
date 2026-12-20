"""Binding B4 commit 8 (Codex binding review 20261112-083700Z, finding 1): the receiver splits the BlobGet download
URL without the lru_cache that wraps CPython's ``urllib.parse.urlsplit`` (3.11+; the image is 3.12), so no complete
signed URL stays in a process-global cache after an observation, a target check or a refused collect. Every URL
restriction and every refusal code is unchanged.

Fakes only: ``_rpc`` and ``_stream`` are replaced, so there is no SDK import, network, credential or state folder.
The control compares ``urlsplit.cache_info()`` (hits, misses, maxsize, currsize) before and after each operation; a
cached split always adds a hit or a miss, even when the cache is full, so an unchanged tuple means no cache entry was
read or written. A positive control shows that a direct cached split does change it."""
from __future__ import annotations

import urllib.parse

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import sdk_modal

HOST = "blob-store.example.com"
LIMIT = 2**20


def _url(tag):
    return f"https://{HOST}/PATHMARKER{tag}/object?X-Amz-Signature=QUERYMARKER{tag}&X-Amz-Expires=60"


def refused(reason, function, *args, **kwargs):
    with pytest.raises(terms.RehearsalRefusal) as caught:
        function(*args, **kwargs)
    assert caught.value.reason == reason, caught.value
    return caught.value


def _no_get(*_args, **_kwargs):
    raise AssertionError("no request may be made here")


def _adapter_with(monkeypatch, url, hosts=frozenset(), *, signed=False):
    monkeypatch.setattr(sdk_modal, "L6_BLOB_HOSTS", hosts)
    monkeypatch.setattr(sdk_modal, "L6_SIGNED_QUERY", signed)
    monkeypatch.setattr(sdk_modal, "_rpc", lambda *_args: url)
    monkeypatch.setattr(sdk_modal, "_stream", _no_get)
    return sdk_modal.ModalAdapter()


def _cache():
    return urllib.parse.urlsplit.cache_info()


def test_the_receiver_uses_the_undecorated_split():
    assert sdk_modal._SPLIT_UNCACHED is urllib.parse.urlsplit.__wrapped__
    assert sdk_modal._SPLIT_UNCACHED is not urllib.parse.urlsplit
    assert not hasattr(sdk_modal._SPLIT_UNCACHED, "cache_info")
    assert sdk_modal._split(_url("a1")) == urllib.parse.urlsplit.__wrapped__(_url("a1"))


def test_the_positive_control_a_cached_split_changes_the_cache_info():
    before = _cache()
    urllib.parse.urlsplit(_url("positive-control"))
    assert _cache() != before


def test_an_observation_leaves_no_cache_entry():
    url = _url("observe")
    before = _cache()
    assert sdk_modal.observed_blob_host(url) == HOST
    assert _cache() == before


def test_an_accepted_target_check_leaves_no_cache_entry(monkeypatch):
    monkeypatch.setattr(sdk_modal, "L6_BLOB_HOSTS", frozenset({HOST}))
    monkeypatch.setattr(sdk_modal, "L6_SIGNED_QUERY", True)
    url = _url("target")
    before = _cache()
    host, target = sdk_modal._target(url)
    assert _cache() == before
    assert host == HOST
    assert target.startswith("/PATHMARKERtarget/object?")


@pytest.mark.parametrize(("hosts", "signed", "code"), [
    (frozenset(), False, "l6_blob_hosts_unbound"),
    (frozenset({"other-store.example.com"}), False, "url_refused"),
    (frozenset({HOST}), False, "url_refused"),
])
def test_a_refused_collect_leaves_no_cache_entry(monkeypatch, hosts, signed, code):
    adapter = _adapter_with(monkeypatch, _url("collect-" + code), hosts, signed=signed)
    before = _cache()
    refused(code, adapter.collect, "fc-test", timeout_s=5.0, blob_limit=LIMIT)
    assert _cache() == before
    assert adapter.observed_host == HOST


@pytest.mark.parametrize("url", [
    "http://" + HOST + "/a",
    "https://user@" + HOST + "/a",
    "https://" + HOST + ":8443/a",
    "https://" + HOST + ":x/a",
    "https://" + HOST,
    "https://[::1]/a",
])
def test_every_url_restriction_is_unchanged(monkeypatch, url):
    monkeypatch.setattr(sdk_modal, "L6_BLOB_HOSTS", frozenset({HOST}))
    monkeypatch.setattr(sdk_modal, "L6_SIGNED_QUERY", True)
    before = _cache()
    refused("url_refused", sdk_modal._target, url)
    assert _cache() == before


def test_without_an_uncached_parser_the_url_is_refused(monkeypatch):
    monkeypatch.setattr(sdk_modal, "_SPLIT_UNCACHED", sdk_modal._no_uncached_split)
    monkeypatch.setattr(sdk_modal, "L6_BLOB_HOSTS", frozenset({HOST}))
    before = _cache()
    assert sdk_modal.observed_blob_host(_url("fallback")) is None
    refused("url_refused", sdk_modal._target, "https://" + HOST + "/a")
    assert _cache() == before
