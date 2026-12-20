"""Binding B3 commit 3b, launcher V9.3 (PI FINAL 20261112-0945 Q26): the approved signed-query rule with its TLS
sentence is in the receiver's docstring verbatim, and the download keeps the default trust store with certificate
and hostname verification on. Static source checks plus fakes: no SDK, network, credential or state folder."""
from __future__ import annotations

import re
import ssl
import time
from pathlib import Path

import pytest

from cxr_audit.cloud import rehearsal_terms as terms
from cxr_rehearsal_launcher import bounded, sdk_modal

RULE = (
    "The rehearsal client follows a BlobGet `download_url` only if its host is exactly one PI-approved host (no "
    "suffix match), by HTTPS on port 443, with no user info, no fragment and no redirect, in ONE GET with no retry. "
    "TLS certificate and hostname verification use the default trust store and are never disabled or overridden. "
    "A query string is allowed (`L6_SIGNED_QUERY = True`) only together with a non-empty approved host list, "
    "because a pre-signed URL carries its authorization in the query. The query and the path are never logged, "
    "recorded, printed or kept. Only the host name (lower-case, no port) is recorded, in the run record. The body "
    "is read to at most 8,519,696 B under one absolute deadline (FINAL 1440 L6-C). While the list is empty, "
    "`L6_SIGNED_QUERY` stays False and every collect refuses."
)
# Anything that would disable, weaken or redirect verification in the receiver's code path.
FORBIDDEN = [
    r"verify\s*=\s*False", r"CERT_NONE", r"CERT_OPTIONAL", r"check_hostname\s*=\s*False", r"_create_unverified_context",
    r"_create_default_https_context", r"PYTHONHTTPSVERIFY", r"\bSSLContext\s*\(", r"load_verify_locations",
    r"set_default_verify_paths", r"load_cert_chain", r"verify_mode\s*=(?!=)", r"check_hostname\s*=(?!=)",
    r"OP_NO_", r"set_ciphers", r"minimum_version\s*=", r"PROTOCOL_TLS", r"getenv\(", r"os\.environ\[",
]
RECEIVER_FILES = [Path(sdk_modal.__file__), Path(bounded.__file__)]


def _normal(text: str) -> str:
    return " ".join(text.split())


def test_the_approved_rule_is_in_the_receiver_docstring_verbatim():
    assert _normal(RULE) in _normal(sdk_modal.ModalAdapter.collect.__doc__)


@pytest.mark.parametrize("path", RECEIVER_FILES, ids=lambda p: p.name)
def test_no_verification_weakening_construct_in_the_receiver_code_path(path):
    source = path.read_text(encoding="utf-8")
    hits = [pattern for pattern in FORBIDDEN if re.search(pattern, source)]
    assert hits == []


def test_the_receiver_uses_the_default_context_only():
    source = Path(sdk_modal.__file__).read_text(encoding="utf-8")
    assert source.count("ssl.create_default_context()") == 1
    assert source.count("context=_tls_context()") == 1


def test_the_tls_context_verifies_certificates_and_hostnames(monkeypatch):
    for name in sdk_modal._TLS_ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    context = sdk_modal._tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


@pytest.mark.parametrize("name", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_a_trust_store_override_by_environment_refuses(monkeypatch, name):
    monkeypatch.setenv(name, "/tmp/elsewhere")
    with pytest.raises(terms.RehearsalRefusal) as caught:
        sdk_modal._tls_context()
    assert caught.value.reason == "tls_override"


def test_the_download_connection_receives_the_verifying_context(monkeypatch):
    for name in sdk_modal._TLS_ENV_OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    seen = {}

    class FakeConnection:
        def __init__(self, host, port, timeout=None, context=None):
            seen.update(host=host, port=port, context=context)
            self.sock = None

        def putrequest(self, *_args, **_kwargs):
            raise OSError("stop after the connection is built")

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", FakeConnection)
    with pytest.raises(terms.RehearsalRefusal) as caught:
        sdk_modal._stream("blob.example.com", "/o", time.monotonic() + 5.0, 1024, {})
    assert caught.value.reason == "http_fault"
    assert (seen["host"], seen["port"]) == ("blob.example.com", 443)
    assert seen["context"].verify_mode == ssl.CERT_REQUIRED
    assert seen["context"].check_hostname is True
