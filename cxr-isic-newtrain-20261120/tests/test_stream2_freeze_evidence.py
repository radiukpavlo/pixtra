"""F-1 increment 1: the OpenSSL Ed25519 primitive, its known-answer test, SSHSIG parsing and the signed tag (A-1 1-5).

Generated synthetic fixtures only. Ephemeral Ed25519 keys are made and used by the image's own OpenSSL CLI inside
``tmp_path``; no Ed25519 arithmetic is written here, no real key, signer, tag, record or evidence exists, and the
production route is tested with the pinned D-2 signer replaced by synthetic signers, or set to None for the refusal.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import inspect
import json
import os
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cxr_audit.provenance import freeze_evidence as fe

TAGGER = b"Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600 +0000"


def _openssl(*args):
    return subprocess.run([fe.OPENSSL, *args], env=dict(fe.OPENSSL_ENV), stdin=subprocess.DEVNULL,
                          capture_output=True, check=True, timeout=30)


class Key:
    """An ephemeral Ed25519 key pair held by OpenSSL in a private test folder."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True)
        self.folder, self.pem = folder, folder / "key.pem"
        _openssl("genpkey", "-algorithm", "ed25519", "-out", str(self.pem))
        der = folder / "public.der"
        _openssl("pkey", "-in", str(self.pem), "-pubout", "-outform", "DER", "-out", str(der))
        raw = der.read_bytes()
        assert raw[:12] == fe.SPKI_PREFIX and len(raw) == 44
        self.public = raw[12:]
        self.count = 0

    def sign(self, data: bytes) -> bytes:
        self.count += 1
        message, signature = self.folder / f"m{self.count}", self.folder / f"s{self.count}"
        message.write_bytes(data)
        _openssl("pkeyutl", "-sign", "-inkey", str(self.pem), "-rawin", "-in", str(message), "-out", str(signature))
        return signature.read_bytes()


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    root = tmp_path_factory.mktemp("ephemeral-keys")
    return Key(root / "k1"), Key(root / "k2")


def signer(key):
    return fe.ExpectedSigner(principal="__PIXTRA_CONTACT_1BA3858A0FD8__", public_key=key.public,
                             line_sha256="0" * 64, namespaces=fe.NAMESPACES)


def sshsig_blob(public, namespace, signature, *, magic=b"SSHSIG", version=1, key_type=b"ssh-ed25519",
                reserved=b"", hash_algorithm=b"sha512", signature_type=b"ssh-ed25519", trailing=b""):
    key_blob = fe.ssh_string(key_type) + fe.ssh_string(public)
    signature_blob = fe.ssh_string(signature_type) + fe.ssh_string(signature)
    return (magic + struct.pack(">I", version) + fe.ssh_string(key_blob) + fe.ssh_string(namespace)
            + fe.ssh_string(reserved) + fe.ssh_string(hash_algorithm) + fe.ssh_string(signature_blob) + trailing)


def armor(blob, width=70):
    body = base64.b64encode(blob)
    return fe.ARMOR_BEGIN + b"".join(body[i:i + width] + b"\n" for i in range(0, len(body), width)) + fe.ARMOR_END


def tag(key, *, namespace="git", payload=None, commit="a" * 40):
    payload = payload if payload is not None else (
        b"object " + commit.encode() + b"\ntype commit\ntag protocol-v4.0.0\ntagger " + TAGGER
        + b"\n\nSynthetic protocol tag fixture\n")
    signature = key.sign(fe.sshsig_signed_data(namespace, payload))
    raw = payload + armor(sshsig_blob(key.public, namespace.encode(), signature))
    return raw, fe.git_object_id("tag", raw)


# ---- B-1, B-2 and B-3 ----

def test_the_known_answer_self_test_passes_on_this_image():
    fe.self_test()
    for key_hex, message_hex, signature_hex in fe.KNOWN_ANSWERS:
        key, message, signature = (bytes.fromhex(v) for v in (key_hex, message_hex, signature_hex))
        assert fe.ed25519_verify(key, message, signature) is True
        assert fe.ed25519_verify(key, message + b"x", signature) is False
        assert fe.ed25519_verify(key, message, bytes([signature[0] ^ 1]) + signature[1:]) is False


@pytest.mark.parametrize("fault", ["accepts_everything", "accepts_nothing", "wrong_sha512"])
def test_a_deviating_known_answer_fails_closed(monkeypatch, fault):
    if fault == "wrong_sha512":
        monkeypatch.setattr(fe, "SHA512_ABC", "0" * 128)
    else:
        monkeypatch.setattr(fe, "ed25519_verify", lambda *_a, **_k: fault == "accepts_everything")
    with pytest.raises(fe.FreezeEvidenceError, match="known"):
        fe.self_test()


def test_the_workstation_binary_is_the_measured_one():
    identity = fe.openssl_identity()
    fe.require_workstation_openssl(identity)
    for key in ("path", "version", "sha256"):
        with pytest.raises(fe.FreezeEvidenceError, match="frozen workstation image"):
            fe.require_workstation_openssl({**identity, key: identity[key] + "x"})


@pytest.mark.parametrize("args", [(b"\x00" * 31, b"m", b"\x00" * 64), (b"\x00" * 32, b"m", b"\x00" * 63),
                                  (b"\x00" * 32, b"", b"\x00" * 64), (b"\x00" * 32, "m", b"\x00" * 64)])
def test_malformed_verification_inputs_refuse(args):
    with pytest.raises(fe.FreezeEvidenceError):
        fe.ed25519_verify(*args)


def _python(code):
    return [sys.executable, "-c", code]


def test_the_subprocess_output_is_capped_while_streaming():
    assert fe._bounded_run(_python("print('x' * 10)"), cap=11)[1] == b"x" * 10 + b"\n"     # exactly at the cap
    with pytest.raises(fe.FreezeEvidenceError, match="cap"):
        fe._bounded_run(_python("print('x' * 10)"), cap=10)
    for stream in ("stdout", "stderr"):
        started = time.monotonic()
        with pytest.raises(fe.FreezeEvidenceError, match="cap"):    # killed at the cap, not read to the end
            fe._bounded_run(_python(f"import sys, time\nsys.{stream}.write('x' * 70000)\nsys.{stream}.flush()\n"
                                    "time.sleep(30)"))
        assert time.monotonic() - started < 10


def test_the_subprocess_times_out_and_is_killed():
    started = time.monotonic()
    with pytest.raises(fe.FreezeEvidenceError, match="timeout"):
        fe._bounded_run(_python("import time; time.sleep(30)"), timeout_s=0.5)
    assert time.monotonic() - started < 10


def test_the_subprocess_has_no_stdin_no_shell_and_only_the_scrubbed_environment():
    code = "import json, os, sys; print(json.dumps({'stdin': sys.stdin.read(), 'env': dict(os.environ)}))"
    returncode, stdout, _stderr = fe._bounded_run(_python(code))
    seen = json.loads(stdout)
    assert returncode == 0 and seen["stdin"] == ""
    assert seen["env"] == fe.OPENSSL_ENV                             # nothing inherited from the test process
    returncode, stdout, _stderr = fe._bounded_run(_python("import sys; print(sys.argv[1:])") + ["$HOME;", "*"])
    assert stdout == b"['$HOME;', '*']\n"                            # argv is passed verbatim, never to a shell


def test_the_verification_files_are_private_and_always_removed(monkeypatch):
    seen = {}
    real_run = fe._bounded_run

    def spy(argv, **kwargs):
        folder = os.path.dirname(argv[argv.index("-inkey") + 1])
        seen["folder"] = folder
        seen["modes"] = {name: stat.S_IMODE(os.stat(os.path.join(folder, name)).st_mode)
                         for name in sorted(os.listdir(folder))}
        seen["folder_mode"] = stat.S_IMODE(os.stat(folder).st_mode)
        return real_run(argv, **kwargs)

    monkeypatch.setattr(fe, "_bounded_run", spy)
    key, message, signature = (bytes.fromhex(v) for v in fe.KNOWN_ANSWERS[0])
    assert fe.ed25519_verify(key, message, signature) is True
    assert seen["folder_mode"] == 0o700 and seen["modes"] == {"key.der": 0o600, "message": 0o600, "signature": 0o600}
    assert not os.path.exists(seen["folder"])

    def broken(argv, **kwargs):
        seen["folder"] = os.path.dirname(argv[argv.index("-inkey") + 1])
        raise fe.FreezeEvidenceError("synthetic subprocess failure")

    monkeypatch.setattr(fe, "_bounded_run", broken)
    with pytest.raises(fe.FreezeEvidenceError, match="synthetic subprocess failure"):
        fe.ed25519_verify(key, message, signature)
    assert not os.path.exists(seen["folder"])


# ---- B-4: SSHSIG ----

def test_an_sshsig_armor_parses_exactly(keys):
    k1, _k2 = keys
    signature = k1.sign(fe.sshsig_signed_data("git", b"payload"))
    parsed = fe.parse_sshsig_armor(armor(sshsig_blob(k1.public, b"git", signature)))
    assert parsed == fe.SshSignature(public_key=k1.public, namespace="git", signature=signature)
    assert fe.ed25519_verify(k1.public, fe.sshsig_signed_data("git", b"payload"), signature) is True


KEY, SIG = b"\x01" * 32, b"\x02" * 64
GOOD = sshsig_blob(KEY, b"git", SIG)
BLOB_FAULTS = {
    "magic": sshsig_blob(KEY, b"git", SIG, magic=b"SSHSIH"),
    "version_2": sshsig_blob(KEY, b"git", SIG, version=2),
    "rsa_key": sshsig_blob(KEY, b"git", SIG, key_type=b"ssh-rsa"),
    "short_key": sshsig_blob(KEY[:31], b"git", SIG),
    "long_key": sshsig_blob(KEY + b"\x00", b"git", SIG),
    "empty_namespace": sshsig_blob(KEY, b"", SIG),
    "long_namespace": sshsig_blob(KEY, b"n" * 65, SIG),
    "non_ascii_namespace": sshsig_blob(KEY, b"g\xe9t", SIG),
    "reserved_used": sshsig_blob(KEY, b"git", SIG, reserved=b"x"),
    "sha256": sshsig_blob(KEY, b"git", SIG, hash_algorithm=b"sha256"),
    "signature_type": sshsig_blob(KEY, b"git", SIG, signature_type=b"rsa-sha2-512"),
    "short_signature": sshsig_blob(KEY, b"git", SIG[:63]),
    "trailing_byte": sshsig_blob(KEY, b"git", SIG, trailing=b"\x00"),
    "truncated": GOOD[:-1],
    "length_past_end": GOOD[:10] + struct.pack(">I", 999),
    "string_over_bound": GOOD[:10] + struct.pack(">I", 1025) + b"x" * 1025,
    "blob_over_bound": sshsig_blob(KEY, b"git", SIG, trailing=b"\x00" * 4096),
}
ARMOR_FAULTS = {
    "text_before": b"x" + armor(GOOD),
    "text_after": armor(GOOD) + b"x",
    "no_end": armor(GOOD)[:-len(fe.ARMOR_END)],
    "crlf": armor(GOOD).replace(b"\n", b"\r\n"),
    "empty_body": fe.ARMOR_BEGIN + fe.ARMOR_END,
    "blank_line": armor(GOOD).replace(fe.ARMOR_BEGIN, fe.ARMOR_BEGIN + b"\n"),
    "non_base64": armor(GOOD).replace(fe.ARMOR_BEGIN, fe.ARMOR_BEGIN + b"*\n"),
    "long_line": armor(GOOD, width=77),
    "inner_padding": fe.ARMOR_BEGIN + b"QQ==\n" + base64.b64encode(GOOD) + b"\n" + fe.ARMOR_END,
    "non_canonical_bits": armor(GOOD)[:-len(fe.ARMOR_END) - 3] + b"B=\n" + fe.ARMOR_END,
    "over_bound": armor(GOOD + b"\x00" * 6200),
    "text_not_bytes": armor(GOOD).decode("ascii"),
}


def test_the_fault_fixtures_differ_only_where_named():
    assert fe.parse_sshsig_armor(armor(GOOD)) == fe.SshSignature(KEY, "git", SIG)       # the positive control
    assert len(armor(GOOD)) <= fe.LIMITS.armor_bytes and len(armor(GOOD + b"\x00" * 6200)) > fe.LIMITS.armor_bytes


@pytest.mark.parametrize("name", sorted(BLOB_FAULTS))
def test_every_malformed_sshsig_blob_refuses(name):
    with pytest.raises(fe.FreezeEvidenceError):
        fe.parse_sshsig_armor(armor(BLOB_FAULTS[name]))


@pytest.mark.parametrize("name", sorted(ARMOR_FAULTS))
def test_every_malformed_armor_refuses(name):
    with pytest.raises(fe.FreezeEvidenceError):
        fe.parse_sshsig_armor(ARMOR_FAULTS[name])


# ---- G-2a: the tag object ----

def test_the_tag_object_parses_and_binds_its_id(keys):
    raw, object_id = tag(keys[0], commit="b" * 40)
    parsed = fe.parse_tag_object(raw, object_id)
    assert parsed.commit == "b" * 40 and parsed.tagger == TAGGER.decode() and parsed.payload + parsed.armor == raw
    assert object_id == hashlib.sha1(b"tag %d\0" % len(raw) + raw).hexdigest()


def _headers(*lines):
    return b"\n".join(lines) + b"\n\nSynthetic protocol tag fixture\n"


OBJECT, TYPE, NAME, TAGGER_LINE = (b"object " + b"a" * 40, b"type commit", b"tag protocol-v4.0.0", b"tagger " + TAGGER)
TAG_FAULTS = {
    "headers_reordered": lambda key: tag(key, payload=_headers(TYPE, OBJECT, NAME, TAGGER_LINE)),
    "extra_header": lambda key: tag(key, payload=_headers(OBJECT, TYPE, NAME, TAGGER_LINE, b"encoding utf-8")),
    "missing_tagger": lambda key: tag(key, payload=_headers(OBJECT, TYPE, NAME)),
    "tree_type": lambda key: tag(key, payload=_headers(OBJECT, b"type tree", NAME, TAGGER_LINE)),
    "other_tag": lambda key: tag(key, payload=_headers(OBJECT, TYPE, b"tag protocol-v4.0.1", TAGGER_LINE)),
    "uppercase_object": lambda key: tag(key, payload=_headers(b"object " + b"A" * 40, TYPE, NAME, TAGGER_LINE)),
    "no_message": lambda key: tag(key, payload=b"\n".join((OBJECT, TYPE, NAME, TAGGER_LINE)) + b"\n"),
}


@pytest.mark.parametrize("name", sorted(TAG_FAULTS))
def test_every_malformed_tag_header_refuses(keys, name):
    raw, object_id = TAG_FAULTS[name](keys[0])
    with pytest.raises(fe.FreezeEvidenceError):
        fe.parse_tag_object(raw, object_id)


def _rehash(raw):
    return raw, fe.git_object_id("tag", raw)


@pytest.mark.parametrize("name", ["wrong_id", "uppercase_id", "second_armor", "pgp_block", "text_after_armor",
                                  "armor_mid_line", "oversized", "not_bytes"])
def test_every_malformed_tag_body_refuses(keys, name):
    raw, object_id = tag(keys[0])
    head, sep, rest = raw.partition(fe.ARMOR_BEGIN)
    cases = {
        "wrong_id": (raw, "0" * 40),
        "uppercase_id": (raw, object_id.upper()),
        "second_armor": _rehash(raw + armor(GOOD)),
        "pgp_block": _rehash(head + b"-----BEGIN PGP SIGNATURE-----\n" + sep + rest),
        "text_after_armor": _rehash(raw + b"x\n"),
        "armor_mid_line": _rehash(head[:-1] + b" " + sep + rest),
        "oversized": _rehash(head + b"x" * fe.LIMITS.tag_bytes + sep + rest),
        "not_bytes": (raw.decode("utf-8"), object_id),
    }
    with pytest.raises(fe.FreezeEvidenceError):
        fe.parse_tag_object(*cases[name])


# ---- A-1 steps 1 to 5 ----

def test_a_tag_signed_by_the_expected_key_verifies_on_the_internal_route(keys):
    raw, object_id = tag(keys[0], commit="c" * 40)
    assert fe._verify_tag(raw, object_id, signer(keys[0])).commit == "c" * 40


def test_a_self_consistent_tag_signed_by_another_key_refuses_before_verification(keys, monkeypatch):
    k1, k2 = keys
    raw, object_id = tag(k2)
    used = []
    real_verify = fe.ed25519_verify

    def recording(public_key, *args, **kwargs):
        used.append(public_key)
        return real_verify(public_key, *args, **kwargs)

    monkeypatch.setattr(fe, "ed25519_verify", recording)
    with pytest.raises(fe.FreezeEvidenceError, match="other than the independently pinned signer"):
        fe._verify_tag(raw, object_id, signer(k1))
    assert k1.public not in used and k2.public not in used                # step 4 refused before step 5
    assert fe._verify_tag(raw, object_id, signer(k2)).commit == "a" * 40  # the same bundle under its own signer


def test_another_namespace_or_altered_payload_refuses(keys):
    k1, _k2 = keys
    raw, object_id = tag(k1, namespace="file")
    with pytest.raises(fe.FreezeEvidenceError, match="namespace"):
        fe._verify_tag(raw, object_id, signer(k1))
    raw, _object_id = tag(k1)
    forged, forged_id = _rehash(raw.replace(b"Synthetic protocol tag fixture", b"Synthetic protocol tag fixturf"))
    with pytest.raises(fe.FreezeEvidenceError, match="does not verify"):
        fe._verify_tag(forged, forged_id, signer(k1))


class _Reached(BaseException):
    """Escapes any ``except Exception``: reaching this point at all fails the test."""


def test_the_production_signer_is_the_pi_approved_d2_line_of_the_repository():
    """The D-2 pin (PI FINAL 20261029-1542): the constant equals what the committed allowed_signers line parses to,
    the line's SHA-256 and the PI-approved key fingerprint; the dated row is in the amendment log."""

    repo = Path(__file__).resolve().parents[1]
    raw = (repo / fe.ALLOWED_SIGNERS_PATH).read_bytes()
    assert len(raw) == 147 and raw.count(b"\n") == 1 and raw.endswith(b"\n") and b"\r" not in raw
    signer = fe.PRODUCTION_SIGNER
    assert hashlib.sha256(raw).hexdigest() == signer.line_sha256
    assert fe.parse_allowed_signers(raw) == (signer.principal, signer.public_key, signer.namespaces)
    assert signer.principal == "__PIXTRA_CONTACT_E9188B746A90__" and signer.namespaces == fe.NAMESPACES
    blob = base64.b64decode(raw.split()[-1], validate=True)
    fingerprint = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    assert fingerprint == "c9dOTnKGvYWK6Sm1EazEB+5zVb9UfPXRHqVVWvwn+q8"
    fe._check_allowed_signers(raw, signer)
    rows = [line for line in (repo / "protocol/amendments.md").read_text(encoding="utf-8").splitlines()
            if "A7-REC-20261029-ACT01-2026-D2-TRUST-ROOT" in line]
    assert len(rows) == 1 and rows[0].startswith("| 2026-10-29 |") and "SHA256:c9dOTnKGvYWK6Sm1EazEB+5zVb9UfPXRHqVVWvwn+q8" in rows[0]


def test_the_production_route_refuses_at_step_one_before_anything_runs(keys, monkeypatch):
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", None)                     # the route as it was before the D-2 pin
    assert list(inspect.signature(fe.verify_protocol_tag).parameters) == ["raw", "object_id"]
    raw, object_id = tag(keys[0])

    def reached(*_args, **_kwargs):
        raise _Reached

    for name in ("self_test", "parse_tag_object", "parse_sshsig_armor", "ed25519_verify", "_bounded_run"):
        monkeypatch.setattr(fe, name, reached)
    monkeypatch.setattr(fe.subprocess, "Popen", reached)
    with pytest.raises(fe.FreezeEvidenceError, match="trust root not established"):
        fe.verify_protocol_tag(raw, object_id)


def test_the_production_route_uses_only_the_pinned_constant(keys, monkeypatch):
    k1, k2 = keys
    raw, object_id = tag(k1)
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", signer(k1))              # what a reviewed D-2 pin would make
    assert fe.verify_protocol_tag(raw, object_id).commit == "a" * 40
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", signer(k2))
    with pytest.raises(fe.FreezeEvidenceError, match="other than the independently pinned signer"):
        fe.verify_protocol_tag(raw, object_id)


@pytest.mark.parametrize("change", [{"principal": "two words"}, {"principal": ""}, {"public_key": b"\x00" * 31},
                                    {"line_sha256": "A" * 64}, {"namespaces": frozenset({"git"})}])
def test_a_malformed_expected_signer_refuses(change):
    fields = {"principal": "__PIXTRA_CONTACT_1BA3858A0FD8__", "public_key": b"\x00" * 32, "line_sha256": "0" * 64,
              "namespaces": fe.NAMESPACES} | change
    with pytest.raises(fe.FreezeEvidenceError):
        fe.ExpectedSigner(**fields)


def test_the_module_uses_no_cryptography_library_and_no_shell():
    tree = ast.parse(Path(fe.__file__).read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    # Step 10 (Q1) adds the standard library's datetime, json, math and time, and the one shared W parser.
    assert imported == {"__future__", "base64", "dataclasses", "datetime", "hashlib", "json", "math", "os", "re",
                        "struct", "subprocess", "sys", "tempfile", "threading", "time",
                        "cxr_audit.provenance.membership_witness"}
    shell = [kw for node in ast.walk(tree) if isinstance(node, ast.Call) for kw in node.keywords if kw.arg == "shell"]
    assert len(shell) == 1 and isinstance(shell[0].value, ast.Constant) and shell[0].value.value is False
