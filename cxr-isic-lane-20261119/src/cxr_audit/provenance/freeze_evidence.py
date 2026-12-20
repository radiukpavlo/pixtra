"""F-1 shared verifier: the signed protocol tag and its chain, checked before any real validation_select I/O.

Contract: F-1 revision 2 (B-1 to B-4, G-2a to G-2c, section 4), its addendum 1 (A-1 check order, A-2 limits), the
integrator's final generated-fixture contract and the D-3 disposition of 22 October 2026. Increment 1 implements
the OpenSSL Ed25519 primitive with bounded output, its known-answer self-test, strict SSHSIG parsing, the raw
tag-object parser and A-1 steps 1 to 5. Increment 2 adds steps 6 to 9 over a byte-bound Git object bundle: the
tagged allowed_signers consistency check, the tag manifest over the frozen scope, ancestry (G-2b) and the
executing package (G-2c). Increment 3 adds step 10 (addendum 2 and the integrator's disposition of 23 October
2026): strict canonical records, the signed OSF attestation and HG-9 approval chains, one aggregate evidence budget,
byte-closed evidence, and the two endpoints. The local read parses W only through the shared membership-witness
parser; the remote upload takes no W and refuses W's bytes anywhere in its evidence. The M-17 chronology correction
(A7-REC-20261026-M17-HG9-TIMING, ruling V-4) lets only the initial_upload approval precede the OSF submission.

The production signer :data:`PRODUCTION_SIGNER` is the reviewed pin that follows the PI's dated D-2 amendment row
(A7-REC-20261029-ACT01-2026-D2-TRUST-ROOT, PI FINAL 20261029-1542): the exact ``configs/signing/allowed_signers`` line.
Before that pin it was ``None`` and every production call refused before it parsed or ran anything. The expected
signer is never learned from the evidence it authenticates. No Ed25519 arithmetic is written here; the only signature primitive
is ``openssl pkeyutl -verify``. Runtime compromise of the executing verifier is outside this threat model.
"""
from __future__ import annotations

import base64
import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time

from cxr_audit.provenance.membership_witness import (
    WITNESS_LIMITS,
    WitnessError,
    parse_witness,
)

TAG_NAME = "protocol-v4.0.0"
TAG_NAMESPACE = "git"
NAMESPACES = frozenset({"git", "cxr-audit-osf", "cxr-audit-hg9"})
OPENSSL = "/usr/bin/openssl"
OPENSSL_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OPENSSL_CONF": "/dev/null"}
VERIFIED = b"Signature Verified Successfully\n"
SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")      # DER SubjectPublicKeyInfo of a raw Ed25519 key
# B-3: the frozen workstation image's binary, measured by guarded capability probe 3 (22 October 2026).
WORKSTATION_OPENSSL = {"path": "/usr/bin/openssl",
                       "version": "OpenSSL 3.0.13 30 Jan 2024 (Library: OpenSSL 3.0.13 30 Jan 2024)",
                       "sha256": "30cc7c491903d6d8bca54406889c0334a167777397458214b5bd498c51b6fd97"}
# B-2: RFC 8032 section 7.1 tests 2 and 3 (public key, message, signature), as verified by probe 3.
KNOWN_ANSWERS = (
    ("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     ("92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
      "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00")),
    ("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     ("6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
      "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a")),
)
SHA512_ABC = ("ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a"
              "2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f")
ARMOR_BEGIN = b"-----BEGIN SSH SIGNATURE-----\n"
ARMOR_END = b"-----END SSH SIGNATURE-----\n"
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_BASE64_LINE = re.compile(rb"[A-Za-z0-9+/]+={0,2}")


@dataclasses.dataclass(frozen=True)
class Limits:
    """A-2 bounds, checked before parsing; overflow refuses and nothing is truncated."""
    tag_bytes: int = 64 * 1024
    armor_bytes: int = 8 * 1024
    sshsig_bytes: int = 4 * 1024
    ssh_string_bytes: int = 1024
    namespace_bytes: int = 64
    armor_line_chars: int = 76
    openssl_timeout_s: float = 10.0
    openssl_output_bytes: int = 64 * 1024
    commit_bytes: int = 64 * 1024
    chain_objects: int = 10_000
    tree_bytes: int = 4 * 2**20
    tree_entries: int = 65_536                  # per tree, and per walk: every entry one walk visits (L2, R1, R3)
    path_depth: int = 32
    package_files: int = 4_096
    package_file_bytes: int = 16 * 2**20
    record_bytes: int = 2**20
    bundle_bytes: int = 64 * 2**20              # one budget for the Git bundle and every step 10 record and file
    record_depth: int = 16
    record_string_bytes: int = 4 * 1024         # UTF-8 bytes of every record key and string
    record_window_s: int = 72 * 3600            # a fail-closed ceiling for one HG-9 window, not a PI-approved period


LIMITS = Limits()


class FreezeEvidenceError(PermissionError):
    """The evidence does not authenticate; nothing it names may be read."""


def require(ok, message):
    if not ok:
        raise FreezeEvidenceError(message)


@dataclasses.dataclass(frozen=True)
class ExpectedSigner:
    """The independently fixed trust root: the exact allowed_signers line's SHA-256, key, principal and namespaces."""
    principal: str
    public_key: bytes
    line_sha256: str
    namespaces: frozenset

    def __post_init__(self):
        require(type(self.principal) is str and 0 < len(self.principal.encode("utf-8")) <= 256
                and not any(ord(c) < 0x21 or ord(c) == 0x7F for c in self.principal),
                "the expected signer principal must be bounded text without spaces or controls")
        require(type(self.public_key) is bytes and len(self.public_key) == 32,
                "the expected signer key must be exactly 32 Ed25519 bytes")
        require(type(self.line_sha256) is str and _HEX64.fullmatch(self.line_sha256) is not None,
                "the expected allowed_signers line hash must be a lowercase SHA-256")
        require(self.namespaces == NAMESPACES, f"the expected signer namespaces must be exactly {sorted(NAMESPACES)}")


# The reviewed pin after the PI's dated D-2 amendment row (A7-REC-20261029-ACT01-2026-D2-TRUST-ROOT; PI FINAL
# 20261029-1542): principal, Ed25519 key and SHA-256 of the exact 147-byte configs/signing/allowed_signers line,
# key fingerprint SHA256:c9dOTnKGvYWK6Sm1EazEB+5zVb9UfPXRHqVVWvwn+q8. Never set at runtime or from evidence.
PRODUCTION_SIGNER: ExpectedSigner | None = ExpectedSigner(
    principal="__PIXTRA_CONTACT_E9188B746A90__",
    public_key=bytes.fromhex("fa30edc669a5821ff1a877d5ef1f8c6e52333859b6214c80ef1801e1bddba8cc"),
    line_sha256="ddeec7b58b2f9d9b0288b597a90a767e22a4aafdb4abc974a59fffdaffcc3de9",
    namespaces=NAMESPACES)


# ---- B-1: the one signature primitive, as a bounded argv-only subprocess ----

def _bounded_run(argv, *, timeout_s=None, cap=None):
    """Run ``argv`` with no shell, no stdin and the scrubbed environment; stream both outputs under a byte cap.

    Returns ``(returncode, stdout, stderr)``. A timeout or an output over the cap kills the process and refuses."""
    timeout_s = LIMITS.openssl_timeout_s if timeout_s is None else timeout_s
    cap = LIMITS.openssl_output_bytes if cap is None else cap
    process = subprocess.Popen(list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=dict(OPENSSL_ENV), shell=False, close_fds=True)
    sinks = {"stdout": bytearray(), "stderr": bytearray()}
    overflow = threading.Event()

    def drain(pipe, sink):
        while True:
            chunk = pipe.read1(4096)
            if not chunk:
                return
            if len(sink) + len(chunk) > cap:
                overflow.set()
                process.kill()
                return
            sink.extend(chunk)

    readers = [threading.Thread(target=drain, args=(process.stdout, sinks["stdout"]), daemon=True),
               threading.Thread(target=drain, args=(process.stderr, sinks["stderr"]), daemon=True)]
    for reader in readers:
        reader.start()
    try:
        try:
            returncode = process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise FreezeEvidenceError(f"{argv[0]} exceeded its {timeout_s:g} s timeout") from None
    finally:
        for reader in readers:
            reader.join(timeout_s)
        process.stdout.close()
        process.stderr.close()
    require(not overflow.is_set(), f"{argv[0]} output exceeds the {cap}-byte cap")
    return returncode, bytes(sinks["stdout"]), bytes(sinks["stderr"])


def _write_private(folder, name, data):
    path = os.path.join(folder, name)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    return path


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes, *, openssl: str = OPENSSL) -> bool:
    """True only if OpenSSL exits 0 and prints exactly :data:`VERIFIED`; every other outcome is False."""
    require(type(public_key) is bytes and len(public_key) == 32, "an Ed25519 public key is exactly 32 bytes")
    require(type(signature) is bytes and len(signature) == 64, "an Ed25519 signature is exactly 64 bytes")
    require(type(message) is bytes and len(message) > 0, "the signed data must be non-empty bytes")
    folder = tempfile.mkdtemp(prefix="cxr-f1-verify-")
    created = []
    try:
        os.chmod(folder, 0o700)
        for name, data in (("key.der", SPKI_PREFIX + public_key), ("message", message), ("signature", signature)):
            created.append(_write_private(folder, name, data))
        returncode, stdout, _stderr = _bounded_run(
            [openssl, "pkeyutl", "-verify", "-pubin", "-inkey", created[0], "-keyform", "DER", "-rawin",
             "-in", created[1], "-sigfile", created[2]])
        return returncode == 0 and stdout == VERIFIED
    finally:
        for path in created:
            os.unlink(path)
        os.rmdir(folder)


# ---- B-2 and B-3: the known-answer self-test and the recorded binary identity ----

def self_test(*, openssl: str = OPENSSL) -> None:
    """Fail closed unless both RFC 8032 vectors verify, each tampered variant refuses and SHA-512("abc") matches."""
    require(hashlib.sha512(b"abc").hexdigest() == SHA512_ABC, "SHA-512 known answer differs")
    for key_hex, message_hex, signature_hex in KNOWN_ANSWERS:
        key, message, signature = (bytes.fromhex(v) for v in (key_hex, message_hex, signature_hex))
        flipped = bytes([signature[0] ^ 1]) + signature[1:]
        require(ed25519_verify(key, message, signature, openssl=openssl),
                "the OpenSSL Ed25519 known-answer test failed: a valid RFC 8032 signature did not verify")
        require(not ed25519_verify(key, message + b"x", signature, openssl=openssl)
                and not ed25519_verify(key, message, flipped, openssl=openssl),
                "the OpenSSL Ed25519 known-answer test failed: a tampered RFC 8032 input verified")


def openssl_identity(openssl: str = OPENSSL) -> dict:
    """B-3: the binary's path, version line and SHA-256, recorded for the run receipt (not trusted by itself)."""
    returncode, stdout, _stderr = _bounded_run([openssl, "version"])
    require(returncode == 0, f"{openssl} version failed")
    with open(openssl, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": openssl, "version": stdout.decode("ascii").strip(), "sha256": digest}


def require_workstation_openssl(identity: dict) -> None:
    """On the frozen workstation image, any change to the measured binary fails closed."""
    require(identity == WORKSTATION_OPENSSL, "the OpenSSL binary differs from the frozen workstation image")


# ---- B-4: strict SSHSIG armor and blob parsing (OpenSSH PROTOCOL.sshsig) ----

@dataclasses.dataclass(frozen=True)
class SshSignature:
    public_key: bytes
    namespace: str
    signature: bytes


def ssh_string(value: bytes) -> bytes:
    """The SSH wire string: a big-endian uint32 length, then the bytes."""
    return struct.pack(">I", len(value)) + value


def _read_string(blob, offset, what):
    require(offset + 4 <= len(blob), f"SSHSIG {what} is truncated")
    (length,) = struct.unpack(">I", blob[offset:offset + 4])
    require(length <= LIMITS.ssh_string_bytes, f"SSHSIG {what} exceeds the {LIMITS.ssh_string_bytes}-byte bound")
    end = offset + 4 + length
    require(end <= len(blob), f"SSHSIG {what} is truncated")
    return blob[offset + 4:end], end


def _typed_key(blob, size, what):
    kind, offset = _read_string(blob, 0, f"{what} type")
    require(kind == b"ssh-ed25519", f"SSHSIG {what} must be ssh-ed25519")
    value, offset = _read_string(blob, offset, what)
    require(len(value) == size and offset == len(blob), f"SSHSIG {what} must be exactly {size} bytes")
    return value


def parse_sshsig_armor(armor: bytes) -> SshSignature:
    """Parse one armored SSH signature exactly: nothing outside the armor, strict base64, every length in bounds."""
    require(type(armor) is bytes and len(armor) <= LIMITS.armor_bytes, "the SSH signature armor is not bounded bytes")
    require(armor.startswith(ARMOR_BEGIN) and armor.endswith(ARMOR_END)
            and len(armor) > len(ARMOR_BEGIN) + len(ARMOR_END), "the SSH signature armor is malformed")
    lines = armor[len(ARMOR_BEGIN):-len(ARMOR_END)].split(b"\n")
    require(lines[-1] == b"" and len(lines) > 1, "the SSH signature armor lines must each end with LF")
    lines = lines[:-1]
    require(all(0 < len(line) <= LIMITS.armor_line_chars and _BASE64_LINE.fullmatch(line) for line in lines)
            and all(b"=" not in line for line in lines[:-1]), "the SSH signature armor has a non-base64 line")
    body = b"".join(lines)
    try:
        blob = base64.b64decode(body, validate=True)
    except ValueError:
        raise FreezeEvidenceError("the SSH signature armor is not strict base64") from None
    require(base64.b64encode(blob) == body, "the SSH signature armor is not canonical base64")
    require(len(blob) <= LIMITS.sshsig_bytes, "the SSHSIG blob exceeds its bound")
    require(blob[:6] == b"SSHSIG", "the SSHSIG magic is missing")
    require(blob[6:10] == struct.pack(">I", 1), "the SSHSIG version must be 1")
    key_blob, offset = _read_string(blob, 10, "public key")
    namespace, offset = _read_string(blob, offset, "namespace")
    reserved, offset = _read_string(blob, offset, "reserved field")
    hash_algorithm, offset = _read_string(blob, offset, "hash algorithm")
    signature_blob, offset = _read_string(blob, offset, "signature")
    require(offset == len(blob), "the SSHSIG blob has trailing bytes")
    require(0 < len(namespace) <= LIMITS.namespace_bytes, "the SSHSIG namespace is empty or too long")
    try:
        namespace_text = namespace.decode("ascii")
    except UnicodeDecodeError:
        raise FreezeEvidenceError("the SSHSIG namespace is not ASCII") from None
    require(reserved == b"", "the SSHSIG reserved field must be empty")
    require(hash_algorithm == b"sha512", "the SSHSIG hash algorithm must be sha512")
    return SshSignature(public_key=_typed_key(key_blob, 32, "public key"), namespace=namespace_text,
                        signature=_typed_key(signature_blob, 64, "signature"))


def sshsig_signed_data(namespace: str, message: bytes) -> bytes:
    """The bytes an SSHSIG signature covers: magic, namespace, empty reserved field, sha512 and SHA-512(message)."""
    return (b"SSHSIG" + ssh_string(namespace.encode("ascii")) + ssh_string(b"") + ssh_string(b"sha512")
            + ssh_string(hashlib.sha512(message).digest()))


# ---- G-2a: the raw annotated tag object ----

@dataclasses.dataclass(frozen=True)
class TagObject:
    object_id: str
    commit: str
    tagger: str
    payload: bytes                                  # the signed bytes: the object up to the armor
    armor: bytes


_TAG_HEADERS = (re.compile(rb"object ([0-9a-f]{40})"), re.compile(rb"type commit"),
                re.compile(rb"tag " + re.escape(TAG_NAME.encode("ascii"))), re.compile(rb"tagger ([^\x00\n]+)"))


def git_object_id(kind: str, raw: bytes) -> str:
    """Git's native SHA-1 object ID with its type prefix (the D-3 binding, not a SHA-256 attestation)."""
    return hashlib.sha1(b"%s %d\0" % (kind.encode("ascii"), len(raw)) + raw).hexdigest()


def parse_tag_object(raw: bytes, object_id: str) -> TagObject:
    """Bind the raw tag bytes to ``object_id`` and require exactly the four headers and one trailing SSH signature."""
    require(type(raw) is bytes and len(raw) <= LIMITS.tag_bytes, "the tag object is not bounded bytes")
    require(type(object_id) is str and _HEX40.fullmatch(object_id) is not None,
            "the tag object ID must be 40 lowercase hex")
    require(git_object_id("tag", raw) == object_id, "the tag object bytes do not hash to the recorded tag ID")
    head, separator, _message = raw.partition(b"\n\n")
    require(separator == b"\n\n", "the tag object has no message")
    lines = head.split(b"\n")
    require(len(lines) == len(_TAG_HEADERS), "the tag object must have exactly the object, type, tag and tagger headers")
    found = [pattern.fullmatch(line) for pattern, line in zip(_TAG_HEADERS, lines)]
    require(all(found), f"the tag headers must be object, type commit, tag {TAG_NAME} and tagger, in that order")
    try:
        tagger = found[3].group(1).decode("utf-8")
    except UnicodeDecodeError:
        raise FreezeEvidenceError("the tagger line is not UTF-8") from None
    require(raw.count(b"-----BEGIN SSH SIGNATURE-----") == 1 and b"-----BEGIN PGP" not in raw,
            "the tag must carry exactly one SSH signature and no PGP block")
    start = raw.index(ARMOR_BEGIN) if ARMOR_BEGIN in raw else -1
    require(start > len(head) + 1 and raw[start - 1:start] == b"\n", "the SSH signature must start a message line")
    armor = raw[start:]
    require(armor.endswith(ARMOR_END) and armor.count(ARMOR_END) == 1,
            "nothing may follow the SSH signature in the tag object")
    return TagObject(object_id=object_id, commit=found[0].group(1).decode("ascii"), tagger=tagger,
                     payload=raw[:start], armor=armor)


# ---- A-1 steps 1 to 5 ----

def _verify_tag(raw: bytes, object_id: str, signer: ExpectedSigner, *, openssl: str = OPENSSL) -> TagObject:
    """Internal route (tests use ephemeral signers): steps 2 to 5 against an explicitly supplied expected signer."""
    require(type(signer) is ExpectedSigner, "an expected signer is required")
    self_test(openssl=openssl)                                                          # step 2
    tag = parse_tag_object(raw, object_id)                                              # step 3
    signature = parse_sshsig_armor(tag.armor)
    require(signature.public_key == signer.public_key,                                  # step 4: before any trust
            "the tag is signed by a key other than the independently pinned signer")
    require(signature.namespace == TAG_NAMESPACE and TAG_NAMESPACE in signer.namespaces,
            f"the tag signature namespace must be {TAG_NAMESPACE}")
    require(ed25519_verify(signer.public_key, sshsig_signed_data(TAG_NAMESPACE, tag.payload), signature.signature,
                           openssl=openssl),                                            # step 5
            "the tag signature does not verify")
    return tag


def verify_protocol_tag(raw: bytes, object_id: str) -> TagObject:
    """Production route: refuse at step 1 while no signer is pinned; it takes no signer argument by design."""
    signer = PRODUCTION_SIGNER
    require(signer is not None, "trust root not established: no reviewed D-2 signer is pinned; refusing before any "
                                "evidence is parsed or read")                          # step 1
    return _verify_tag(raw, object_id, signer)


# ---- A-1 steps 6 to 9: the tagged trust-root line, the tag manifest, ancestry and the executing package ----

ALLOWED_SIGNERS_PATH = "configs/signing/allowed_signers"
ALLOWED_SIGNERS_OPTIONS = b'namespaces="git,cxr-audit-osf,cxr-audit-hg9"'
TAG_MANIFEST_PATH = "protocol/tag_manifest_v4.0.0.sha256"
# SOP-04 section 1.3: the tracked files of this scope are exactly the files the tag manifest hashes.
FROZEN_SCOPE = ("SPECIFICATION.md", "registry", "configs", "uv.lock", "pyproject.toml", ".python-version", "Dockerfile",
                "compose.yaml", "docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md")
PACKAGE_PATH = "src/cxr_audit"
BLOB_MODES = frozenset({b"100644", b"100755"})
TREE_MODE = b"40000"
_REPARSE_POINT = 0x400                           # FILE_ATTRIBUTE_REPARSE_POINT (st_file_attributes is Windows-only)
_COMMIT_TREE = re.compile(rb"tree ([0-9a-f]{40})")
_COMMIT_PARENT = re.compile(rb"parent ([0-9a-f]{40})")
_COMMIT_PEOPLE = (re.compile(rb"author [^\x00\n]+"), re.compile(rb"committer [^\x00\n]+"))
_MANIFEST_LINE = re.compile(rb"([0-9a-f]{64})  ([^\x00\n\\][^\x00\n]*)")


@dataclasses.dataclass(frozen=True)
class FreezeBundle:
    """The offline evidence for one guard decision: the raw tag and every raw Git object the checks consult.

    ``objects`` maps a 40-hex object ID to the object's raw bytes without the type header; every lookup recomputes
    the ID with the type its role expects, so an object supplied in the wrong role refuses."""
    tag_object_id: str
    tag_raw: bytes
    executing_commit: str
    objects: dict


@dataclasses.dataclass(frozen=True)
class Commit:
    tree: str
    parents: tuple


@dataclasses.dataclass(frozen=True)
class TreeEntry:
    mode: bytes
    name: str
    object_id: str


class _Store:
    """Hash-checked, bounded access to the bundle's objects; at most ``chain_objects`` distinct objects are read.

    Each distinct object is hashed, and each distinct tree parsed, once (L2): a tree may name one subtree many times,
    so the work must not grow with the number of names."""

    def __init__(self, objects):
        self.objects, self.read, self.verified, self.trees = objects, set(), set(), {}

    def get(self, object_id, kind, cap):
        require(object_id in self.objects, f"the bundle lacks the {kind} object {object_id}")
        self.read.add(object_id)
        require(len(self.read) <= LIMITS.chain_objects, "the checks would read more objects than the chain bound")
        raw = self.objects[object_id]
        require(len(raw) <= cap, f"the {kind} object {object_id} exceeds its {cap}-byte bound")
        if (object_id, kind) not in self.verified:
            require(git_object_id(kind, raw) == object_id,
                    f"the object {object_id} does not hash to its ID as a {kind}")
            self.verified.add((object_id, kind))
        return raw


def _store(bundle: FreezeBundle) -> _Store:
    """A-2: the bundle's shape and total size, checked before any object is parsed."""
    require(type(bundle) is FreezeBundle, "a FreezeBundle is required")
    require(type(bundle.tag_raw) is bytes and type(bundle.objects) is dict, "the bundle must hold bytes and a dict")
    require(type(bundle.executing_commit) is str and _HEX40.fullmatch(bundle.executing_commit) is not None,
            "the executing commit must be 40 lowercase hex")
    require(len(bundle.objects) <= LIMITS.chain_objects,
            f"the bundle holds more objects than the chain bound ({LIMITS.chain_objects})")
    total = len(bundle.tag_raw)
    for object_id, raw in bundle.objects.items():
        require(type(object_id) is str and _HEX40.fullmatch(object_id) is not None and type(raw) is bytes,
                "every bundle object must be raw bytes under a 40 lowercase hex ID")
        total += len(raw)
        require(total <= LIMITS.bundle_bytes, f"the evidence bundle exceeds {LIMITS.bundle_bytes} bytes")
    return _Store(bundle.objects)


def parse_commit(raw: bytes) -> Commit:
    """Exactly one tree line, strict parent lines, then one author and one committer, then at most one gpgsig."""
    head, separator, _message = raw.partition(b"\n\n")
    require(separator == b"\n\n", "the commit object has no message separator")
    lines = head.split(b"\n")
    tree = _COMMIT_TREE.fullmatch(lines[0])
    require(tree is not None, "a commit must start with exactly one tree line of 40 lowercase hex")
    index, parents = 1, []
    while index < len(lines) and lines[index].startswith(b"parent "):
        parent = _COMMIT_PARENT.fullmatch(lines[index])
        require(parent is not None, "a commit parent line must be exactly 40 lowercase hex")
        parents.append(parent.group(1).decode("ascii"))
        index += 1
    people = lines[index:index + 2]
    require(len(people) == 2 and all(p.fullmatch(line) for p, line in zip(_COMMIT_PEOPLE, people)),
            "a commit needs exactly one author line and then one committer line after its parents")
    rest = lines[index + 2:]
    require(not rest or (rest[0].startswith(b"gpgsig ") and all(line.startswith(b" ") for line in rest[1:])),
            "a commit may carry only tree, parent, author and committer headers and one gpgsig block")
    return Commit(tree=tree.group(1).decode("ascii"), parents=tuple(parents))


def parse_tree(raw: bytes) -> tuple:
    """Plain blob and tree entries only, with safe names, in Git's canonical order and with no repeated name."""
    entries, offset = [], 0
    while offset < len(raw):
        space = raw.find(b" ", offset, offset + 7)
        require(space > offset, "a tree entry mode is malformed")
        mode = raw[offset:space]
        require(mode in BLOB_MODES or mode == TREE_MODE, f"the tree entry mode {mode!r} is not a plain blob or tree")
        end = raw.find(b"\0", space + 1)
        require(end > space + 1, "a tree entry name is empty or unterminated")
        name = raw[space + 1:end]
        require(name not in (b".", b"..") and b"/" not in name, "a tree entry name is not a plain path component")
        require(end + 21 <= len(raw), "a tree entry object ID is truncated")
        try:
            text = name.decode("utf-8")
        except UnicodeDecodeError:
            raise FreezeEvidenceError("a tree entry name is not UTF-8") from None
        entries.append(TreeEntry(mode=mode, name=text, object_id=raw[end + 1:end + 21].hex()))
        require(len(entries) <= LIMITS.tree_entries, f"a tree has more than {LIMITS.tree_entries} entries")
        offset = end + 21
    keys = [entry.name.encode("utf-8") + (b"/" if entry.mode == TREE_MODE else b"") for entry in entries]
    require(all(keys[i] < keys[i + 1] for i in range(len(keys) - 1))
            and len({entry.name for entry in entries}) == len(entries),
            "the tree entries are not in Git's canonical order or repeat a name")
    return tuple(entries)


def _tree(store, tree_id):
    if tree_id not in store.trees:
        store.trees[tree_id] = parse_tree(store.get(tree_id, "tree", LIMITS.tree_bytes))
    return store.trees[tree_id]


def _commit(store, commit_id):
    return parse_commit(store.get(commit_id, "commit", LIMITS.commit_bytes))


def _lookup(store, tree_id, path):
    """The entry at a relative path below ``tree_id``, walking only bounded, hash-checked tree objects."""
    parts = path.split("/")
    require(0 < len(parts) <= LIMITS.path_depth and all(parts), f"{path} is not a bounded relative path")
    entry = None
    for part in parts:
        if entry is not None:
            require(entry.mode == TREE_MODE, f"{path} passes through a non-tree entry")
            tree_id = entry.object_id
        entry = next((item for item in _tree(store, tree_id) if item.name == part), None)
        require(entry is not None, f"the tree has no {path}")
    return entry


def _blob_at(store, tree_id, path, cap):
    entry = _lookup(store, tree_id, path)
    require(entry.mode == b"100644", f"{path} must be a plain 100644 blob")
    return store.get(entry.object_id, "blob", cap)


class _Visits:
    """One finite budget of visited entries, shared by the walks that build one result: the whole frozen scope, the
    executing commit's package tree or the executing package's directories (L2, R1, R3). Each entry is counted
    before it is accumulated or enqueued, so a walk refuses before it holds more than ``tree_entries`` entries."""

    def __init__(self, what):
        self.what, self.count = what, 0

    def step(self):
        self.count += 1
        require(self.count <= LIMITS.tree_entries, f"the {self.what} visits more than {LIMITS.tree_entries} entries")


def _blobs_below(store, tree_id, visits):
    """Every blob below a tree as {relative path: entry}, depth-bounded. A tree may name one subtree many times, so
    the walk is bounded by the entries it visits (``visits``), not only by distinct objects (L2)."""
    found, pending = {}, [("", tree_id, 1)]
    while pending:
        prefix, current, depth = pending.pop()
        require(depth <= LIMITS.path_depth, f"a tree is nested deeper than {LIMITS.path_depth}")
        for entry in _tree(store, current):
            visits.step()
            if entry.mode == TREE_MODE:
                pending.append((f"{prefix}{entry.name}/", entry.object_id, depth + 1))
            else:
                found[prefix + entry.name] = entry
    return found


def parse_allowed_signers(raw: bytes) -> tuple:
    """Contract section 4: exactly one LF-terminated ``<principal> namespaces="..." ssh-ed25519 <base64>`` line."""
    require(type(raw) is bytes and 0 < len(raw) <= LIMITS.ssh_string_bytes, "allowed_signers is not a bounded line")
    require(raw.endswith(b"\n") and raw.count(b"\n") == 1 and b"\r" not in raw,
            "allowed_signers must be exactly one LF-terminated line")
    fields = raw[:-1].split(b" ")
    require(len(fields) == 4 and all(fields),
            "allowed_signers must hold exactly a principal, the namespaces option, the key type and the key")
    principal, options, key_type, key_text = fields
    require(options == ALLOWED_SIGNERS_OPTIONS, "allowed_signers must carry exactly the fixed namespaces option")
    require(key_type == b"ssh-ed25519", "allowed_signers must name an ssh-ed25519 key")
    try:
        key_blob = base64.b64decode(key_text, validate=True)
    except ValueError:
        raise FreezeEvidenceError("the allowed_signers key is not strict base64") from None
    require(base64.b64encode(key_blob) == key_text, "the allowed_signers key is not canonical base64")
    require(len(key_blob) == 51 and key_blob[:19] == ssh_string(b"ssh-ed25519") + struct.pack(">I", 32),
            "the allowed_signers key must be exactly one ssh-ed25519 32-byte key")
    try:
        principal_text = principal.decode("utf-8")
    except UnicodeDecodeError:
        raise FreezeEvidenceError("the allowed_signers principal is not UTF-8") from None
    return principal_text, key_blob[19:], NAMESPACES


def _check_allowed_signers(raw, signer):
    require(hashlib.sha256(raw).hexdigest() == signer.line_sha256,                       # step 7
            "the tagged allowed_signers differs from the pinned line")
    principal, key, namespaces = parse_allowed_signers(raw)
    require(principal == signer.principal and key == signer.public_key and namespaces == signer.namespaces,
            "the tagged allowed_signers line disagrees with the pinned signer")


def parse_tag_manifest(raw: bytes) -> dict:
    """``sha256sum`` lines (64 hex, two spaces, path), LF only, unescaped safe paths in strictly increasing order."""
    require(type(raw) is bytes and 0 < len(raw) <= LIMITS.record_bytes, "the tag manifest is not bounded bytes")
    require(raw.endswith(b"\n") and b"\r" not in raw, "the tag manifest must be LF-terminated lines")
    entries, previous = {}, None
    for line in raw[:-1].split(b"\n"):
        match = _MANIFEST_LINE.fullmatch(line)
        require(match is not None, "a tag manifest line is not '<sha256>  <path>'")
        path = match.group(2)
        try:
            text = path.decode("utf-8")
        except UnicodeDecodeError:
            raise FreezeEvidenceError("a tag manifest path is not UTF-8") from None
        require(all(part not in ("", ".", "..") for part in text.split("/")), f"unsafe tag manifest path {text}")
        require(previous is None or path > previous, "the tag manifest paths must be unique and sorted")
        previous, entries[text] = path, match.group(1).decode("ascii")
    return entries


def _check_manifest(store, tree_id, allowed_signers_raw):
    """Step 8: the tagged manifest lists exactly the frozen scope, and every tagged scope file has its SHA-256."""
    raw = _blob_at(store, tree_id, TAG_MANIFEST_PATH, LIMITS.record_bytes)
    manifest = parse_tag_manifest(raw)
    require(manifest.get(ALLOWED_SIGNERS_PATH) == hashlib.sha256(allowed_signers_raw).hexdigest(),
            "the tag manifest does not list the tagged allowed_signers SHA-256")
    scope, visits = {}, _Visits("frozen-scope walk")          # R1: one budget for all roots together
    for root in FROZEN_SCOPE:
        entry = _lookup(store, tree_id, root)
        if entry.mode == TREE_MODE:
            below = _blobs_below(store, entry.object_id, visits)
            scope.update({f"{root}/{path}": item for path, item in below.items()})
        else:
            visits.step()
            scope[root] = entry
    require(set(scope) == set(manifest), "the tag manifest does not list exactly the tagged frozen-scope files")
    digests = {}                                      # L2: a blob named at several paths is hashed once
    for path, entry in sorted(scope.items()):
        if entry.object_id not in digests:
            data = store.get(entry.object_id, "blob", LIMITS.package_file_bytes)
            digests[entry.object_id] = hashlib.sha256(data).hexdigest()
        require(digests[entry.object_id] == manifest[path], f"the tagged {path} differs from the manifest")
    return hashlib.sha256(raw).hexdigest(), len(manifest)


def _ancestry(store, start, target):
    """G-2b: a parent path from the executing commit to the tag's commit over byte-bound commits, recorded.

    The search is breadth-first with parents in order, so the first-parent path wins when it is shortest. A commit
    reached again through another parent (shared merge ancestry) is not explored again (I1), so the recorded path
    never repeats a commit, and at most ``chain_objects`` commits are discovered. A parent absent from the bundle is
    not followed: the tag's commit must be reached over commits that are all present and byte-bound, or the search
    refuses. A cycle among the explored commits refuses; content addressing is not relied on to exclude one. The tag's
    commit is the search boundary: its byte-bound parent links join the cycle check, so a link back into the explored
    commits or to itself refuses, but they are never followed, and nothing below the boundary is read."""
    previous, queue, index, parents = {start: None}, [start], 0, {}
    while index < len(queue):
        commit_id = queue[index]
        index += 1
        parents[commit_id] = _commit(store, commit_id).parents
        if commit_id == target:
            break
        for parent in parents[commit_id]:
            if parent not in previous and parent in store.objects:
                previous[parent] = commit_id
                require(len(previous) <= LIMITS.chain_objects,
                        "the ancestry search would discover more commits than the chain bound")
                queue.append(parent)
    else:
        raise FreezeEvidenceError("the executing commit does not descend from the tag's commit within the bundle")
    _require_acyclic(parents)
    path, node = [], target
    while node is not None:
        path.append(node)
        node = previous[node]
    return path[::-1]


def _require_acyclic(parents):
    """I1: no cycle among the explored commits and the boundary commit, by an iterative colouring walk over their
    parent links."""
    state = {}                                           # 1: on the current walk; 2: finished
    for start in parents:
        if start in state:
            continue
        state[start], stack = 1, [(start, iter(parents[start]))]
        while stack:
            node, links = stack[-1]
            child = next((c for c in links if c in parents and state.get(c) != 2), None)
            if child is None:
                state[node] = 2
                stack.pop()
                continue
            require(state.get(child) != 1, "the ancestry contains a cycle among the explored commits")
            state[child] = 1
            stack.append((child, iter(parents[child])))


def _unlinked_directory(path):
    """R2: ``path`` is an absolute, normalised path, and it and every ancestor up to the filesystem root are real
    directories: no symbolic link, junction or reparse point anywhere on the chain (lstat; no link is followed). An
    aliased root refuses; it is never normalised into acceptance."""
    require(type(path) is str and os.path.isabs(path) and os.path.normpath(path) == path,
            "the executing package directory must be an absolute, normalised path")
    chain, current = [path], path
    while os.path.dirname(current) != current:
        current = os.path.dirname(current)
        chain.append(current)
    for item in reversed(chain):
        try:
            attributes = getattr(os.lstat(item), "st_file_attributes", 0)
        except OSError:
            raise FreezeEvidenceError(f"the executing package path {item} cannot be inspected") from None
        require(not os.path.islink(item) and not os.path.isjunction(item) and not attributes & _REPARSE_POINT
                and os.path.isdir(item),
                f"the executing package path {item} is a link, junction or reparse point, or not a directory")
    require(os.path.realpath(path) == path, "the executing package directory resolves to another path")


def package_files(root: str) -> dict:
    """G-2c: the Git blob ID of every regular file under the executing package directory, refusing anything else.

    The root and every ancestor must be real directories (R2), and the walk counts every entry it visits, folders
    included, before it enqueues or accumulates it (R3)."""
    _unlinked_directory(root)
    found, pending, visits = {}, [("", root, 1)], _Visits("executing package walk")
    while pending:
        prefix, folder, depth = pending.pop()
        require(depth <= LIMITS.path_depth, f"the executing package is nested deeper than {LIMITS.path_depth}")
        with os.scandir(folder) as entries:
            for entry in entries:
                visits.step()
                relative = prefix + entry.name
                info = entry.stat(follow_symlinks=False)
                require(not entry.is_symlink() and not entry.is_junction()
                        and not getattr(info, "st_file_attributes", 0) & _REPARSE_POINT,
                        f"the executing package holds a link or reparse point: {relative}")
                if entry.is_dir(follow_symlinks=False):
                    require(entry.name != "__pycache__", f"the executing package holds bytecode: {relative}")
                    pending.append((relative + "/", entry.path, depth + 1))
                    continue
                require(entry.is_file(follow_symlinks=False),
                        f"the executing package holds a non-regular file: {relative}")
                require(not entry.name.endswith(".pyc"), f"the executing package holds bytecode: {relative}")
                require(info.st_size <= LIMITS.package_file_bytes, f"{relative} exceeds the package file bound")
                found[relative] = entry.path
                require(len(found) <= LIMITS.package_files, "the executing package has too many files")
    ids = {}
    for relative, path in found.items():
        with open(path, "rb") as handle:
            data = handle.read(LIMITS.package_file_bytes + 1)
        require(len(data) <= LIMITS.package_file_bytes, f"{relative} exceeds the package file bound")
        ids[relative] = git_object_id("blob", data)
    return ids


def _check_loaded_package(package_dir, modules):
    """G-2c: ``cxr_audit`` is one regular package at ``package_dir``, and every loaded submodule lives inside it.

    ``package_dir`` and its ancestors must be real directories (R2), and the import path and every module file must
    name it literally: an alias that only resolves to it refuses."""
    _unlinked_directory(package_dir)
    root = package_dir
    package = modules.get("cxr_audit")
    paths = list(getattr(package, "__path__", None) or [])
    require(type(getattr(package, "__file__", None)) is str and len(paths) == 1 and type(paths[0]) is str
            and os.path.normpath(paths[0]) == root,
            "cxr_audit must be loaded as one regular package from exactly the verified directory")
    for name, module in list(modules.items()):
        if name == "cxr_audit" or name.startswith("cxr_audit."):
            file = getattr(module, "__file__", None)
            require(type(file) is str and os.path.normpath(file).startswith(root + os.sep)
                    and os.path.realpath(file) == os.path.normpath(file),
                    f"the loaded module {name} is not a file inside the verified package directory")


def _verify_bundle(bundle: FreezeBundle, signer: ExpectedSigner, *, package_dir: str, modules,
                   openssl: str = OPENSSL, openssl_identities=(WORKSTATION_OPENSSL,)) -> dict:
    """Internal route (tests use ephemeral signers and fixture packages): A-1 steps 2 to 9 in order."""
    return _verify_chain(bundle, signer, package_dir=package_dir, modules=modules, openssl=openssl,
                         openssl_identities=openssl_identities)[0]


def _verify_chain(bundle, signer, *, package_dir, modules, openssl, openssl_identities):
    """Steps 2 to 9; returns the receipt, the bounded object store and the tagged tree that step 10 reads."""
    require(type(signer) is ExpectedSigner, "an expected signer is required")
    identity = openssl_identity(openssl)                                                # step 2: B-3 identity
    require(identity in openssl_identities, "the OpenSSL binary is not a measured, reviewed identity")
    store = _store(bundle)                                                              # A-2 bundle bounds
    tag = _verify_tag(bundle.tag_raw, bundle.tag_object_id, signer, openssl=openssl)    # steps 2 (B-2) to 5
    tagged = _commit(store, tag.commit)                                                 # step 6
    signers_raw = _blob_at(store, tagged.tree, ALLOWED_SIGNERS_PATH, LIMITS.ssh_string_bytes)
    _check_allowed_signers(signers_raw, signer)                                         # step 7
    manifest_sha256, manifest_entries = _check_manifest(store, tagged.tree, signers_raw)  # step 8
    path = _ancestry(store, bundle.executing_commit, tag.commit)                        # step 9: G-2b
    _check_loaded_package(package_dir, modules)                                         # step 9: G-2c
    package = _lookup(store, _commit(store, bundle.executing_commit).tree, PACKAGE_PATH)
    require(package.mode == TREE_MODE, f"{PACKAGE_PATH} must be a tree in the executing commit")
    below = _blobs_below(store, package.object_id, _Visits("executing commit's package tree walk"))
    expected = {relative: entry.object_id for relative, entry in below.items()}
    require(len(expected) <= LIMITS.package_files, "the executing commit's package has too many files")
    actual = package_files(package_dir)
    extra, missing = len(set(actual) - set(expected)), len(set(expected) - set(actual))
    changed = sum(actual[p] != expected[p] for p in set(actual) & set(expected))
    require(actual == expected, f"the executing package differs from the executing commit's {PACKAGE_PATH}: "
                                f"{extra} extra, {missing} missing, {changed} changed")
    blob_set = "".join(f"{expected[p]} {p}\n" for p in sorted(expected)).encode("utf-8")
    receipt = {"tag_object_id": tag.object_id, "tag_commit": tag.commit, "tagger": tag.tagger,
               "executing_commit": bundle.executing_commit, "ancestry_path": path,
               "allowed_signers_sha256": hashlib.sha256(signers_raw).hexdigest(),
               "tag_manifest_sha256": manifest_sha256, "tag_manifest_entries": manifest_entries,
               "package_tree": package.object_id, "package_files": len(expected),
               "package_blob_set_sha256": hashlib.sha256(blob_set).hexdigest(), "openssl": identity}
    return receipt, store, tagged.tree


def _production_route():
    """Step 1 of every production entry: refuse while no signer is pinned, before any evidence is parsed or read.
    It returns the pinned signer and the imported ``cxr_audit`` package directory."""
    signer = PRODUCTION_SIGNER
    require(signer is not None, "trust root not established: no reviewed D-2 signer is pinned; refusing before any "
                                "evidence is parsed or read")                          # step 1
    paths = list(getattr(sys.modules.get("cxr_audit"), "__path__", None) or [])
    require(len(paths) == 1, "cxr_audit must resolve to exactly one package directory")
    return signer, paths[0]


def verify_freeze_bundle(bundle: FreezeBundle) -> dict:
    """Production route: refuse at step 1 while no signer is pinned. It takes no signer and no package argument; the
    executing package is the imported ``cxr_audit``."""
    signer, package_dir = _production_route()
    return _verify_bundle(bundle, signer, package_dir=package_dir, modules=sys.modules)


# ---- A-1 step 10: the OSF attestation and the HG-9 approvals (addendum 2 and its binding disposition) ----

OSF_SCHEMA = "cxr_audit.osf_submission_attestation/1"
HG9_SCHEMA = "cxr_audit.hg9_approval/1"
RECORD_NAMESPACES = {OSF_SCHEMA: "cxr-audit-osf", HG9_SCHEMA: "cxr-audit-hg9"}
OSF_KEYS = frozenset({"schema", "registration_id", "project_id", "doi", "state", "submitted_utc", "embargo_end",
                      "tag_object_id", "tag_manifest_sha256", "files", "archived_evidence", "authority"})
HG9_KEYS = frozenset({"schema", "scope", "sequence", "supersedes_sha256", "manifest_sha256", "predecessor_sha256",
                      "destination", "object_count", "total_bytes", "exclusions", "issued_utc", "valid_until"})
OSF_STATES = frozenset({"pending_approval", "embargoed", "public"})
OSF_AUTHORITY = "pi_attested_with_archived_evidence"
# SOP-04 section 1.6 step 3 names four files; the fifth is the lock, because S05 began before the registration (Q2).
OSF_FILES = ("S05_RECIPE_LOCK.json", "SPECIFICATION.md", "SPECIFICATION_v4.0.0.pdf", "tag_manifest_v4.0.0.sha256",
             "tag_record.txt")
SPECIFICATION_PATH = "SPECIFICATION.md"
S05_LOCK_PATH = "protocol/S05_RECIPE_LOCK.json"
# Destination classes, never a path to construct or open and never a transfer grant by themselves (Q4). A test keeps
# them equal to configs/v4/cloud.yaml, because this module reads no YAML.
MODAL_CANVASES = {"kind": "modal_volume", "workspace": "radiukp", "environment": "cxr", "volume": "cxr-canvases"}
WORKSTATION_CANVASES = {"kind": "workstation_local", "path_class": "run_root_canvases"}
HG9_SCOPES = {"initial_upload": (MODAL_CANVASES, ["validation_select_labels", "validation_select_pixels"]),
              "validation_read": (WORKSTATION_CANVASES, ["labels", "transfer"]),
              "validation_upload": (MODAL_CANVASES, ["labels"])}
ENDPOINT_SCOPES = {"local_read": ("initial_upload", "validation_read"),
                   "remote_upload": ("initial_upload", "validation_read", "validation_upload")}
# A7-REC-20261026-M17-HG9-TIMING (PI FINAL 20261025-1857 M-17; ruling V-4 of 26 October 2026): the genuine signed
# initial_upload approval of the limited initial package may precede the OSF submission and the tag. It still counts
# only inside a later verified tag and OSF chain, with every signature, manifest, supersession and predecessor check;
# no endpoint consults it alone, and every validation scope stays at or after the OSF submission.
PRE_OSF_SCOPES = frozenset({"initial_upload"})
WITNESS_VERIFIED_LOCAL = "verified_local"                   # exact W bytes parsed and bound, not source truth
WITNESS_UNAVAILABLE = "restricted_predecessor_unavailable"  # remote: an opaque commitment, never shipped or opened
STATED_LIMITS = (
    ("a withheld higher-sequence record cannot be detected offline; the latest supplied authorities are re-checked "
     "at every launch, and no online revocation check is claimed"),
    "signed records do not prove that a past upload or read happened",
    "the decision clock is the host clock, read once; a wrong clock widens or narrows every window",
)
_MAX_RECORD_INT = 2**53 - 1
_GUID = re.compile(r"[a-z0-9]{5}")
_DOI = re.compile(r"10\.17605/OSF\.IO/([A-Z0-9]{5})")
_INSTANT = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})Z")
_DATE = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})")
_TAGGER_TIME = re.compile(r"[^\x00\n<>]* <[^\x00\n<>]*> (0|[1-9][0-9]{0,15}) [+-]([0-9]{2})([0-9]{2})")
_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)


@dataclasses.dataclass(frozen=True)
class RecordSet:
    """Step 10 evidence for one guard decision. ``records`` is a tuple of ``(record bytes, detached armored SSHSIG
    bytes)`` in any order; ``evidence`` maps a lowercase SHA-256 to the bytes of each file a consulted record
    references. Nothing outside the set is consulted, and an unreferenced file refuses."""
    records: tuple
    evidence: dict


@dataclasses.dataclass(frozen=True)
class _Approval:
    sha256: str                                     # of the exact record bytes
    doc: dict
    issued: int
    until: int


def _aggregate_bounds(bundle, record_set):
    """One budget for all the evidence a decision reads: the Git bundle and every record, signature and evidence byte
    count toward the one ``bundle_bytes`` budget, and all their entries toward the one ``chain_objects`` cap. It is
    checked before any parse, subprocess or known-answer work; there is no second, independent budget for this
    evidence. W's exact bytes at the local read endpoint are a separate input, bounded separately (see
    :func:`verify_local_read`)."""
    require(type(bundle) is FreezeBundle and type(record_set) is RecordSet,
            "a FreezeBundle and a RecordSet are required")
    require(type(bundle.tag_raw) is bytes and type(bundle.objects) is dict and type(record_set.records) is tuple
            and type(record_set.evidence) is dict, "the bundle and the record set must hold bytes, dicts and a tuple")
    require(len(bundle.objects) + len(record_set.records) + len(record_set.evidence) <= LIMITS.chain_objects,
            f"the evidence holds more entries than the chain bound ({LIMITS.chain_objects})")
    total = len(bundle.tag_raw)
    for raw in bundle.objects.values():
        require(type(raw) is bytes, "every bundle object must be raw bytes")
        total += len(raw)
    for item in record_set.records:
        require(type(item) is tuple and len(item) == 2 and all(type(part) is bytes for part in item),
                "every record must be a (record bytes, signature bytes) pair")
        require(len(item[0]) <= LIMITS.record_bytes and len(item[1]) <= LIMITS.armor_bytes,
                "a record or its signature exceeds its bound")
        total += len(item[0]) + len(item[1])
    for key, raw in record_set.evidence.items():
        require(type(key) is str and _HEX64.fullmatch(key) is not None and type(raw) is bytes,
                "every evidence file must be bytes under a lowercase SHA-256 key")
        total += len(raw)
    require(total <= LIMITS.bundle_bytes, f"the evidence exceeds the one {LIMITS.bundle_bytes}-byte budget")


def _record_pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "a record repeats a JSON key")
        result[key] = value
    return result


def _no_record_float(_text):
    raise FreezeEvidenceError("a record contains a non-integer number")


def _record_text(value):
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise FreezeEvidenceError("a record string is not valid UTF-8 text") from None
    require(size <= LIMITS.record_string_bytes, f"a record string exceeds {LIMITS.record_string_bytes} UTF-8 bytes")


def _record_value(value, depth):
    """R-1 bounds on every value: nesting, the UTF-8 bytes of every key and string, and integers in 0 .. 2**53 - 1
    (a boolean is not an integer)."""
    require(depth <= LIMITS.record_depth, f"a record nests deeper than {LIMITS.record_depth}")
    if type(value) is dict:
        for key, item in value.items():
            _record_text(key)
            _record_value(item, depth + 1)
    elif type(value) is list:
        for item in value:
            _record_value(item, depth + 1)
    elif type(value) is str:
        _record_text(value)
    elif type(value) is int:
        require(0 <= value <= _MAX_RECORD_INT, "a record integer is outside 0 .. 2**53 - 1")
    else:
        require(value is None or type(value) is bool, "a record holds an unsupported value")


def _canonical_record(doc):
    return (json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def parse_record(raw: bytes) -> dict:
    """R-1: one record's exact bytes, bounded before decoding, strict (no duplicate key, float, NaN or Infinity) and
    refused unless they are the canonical serialization: sorted keys, compact, UTF-8 and one trailing LF."""
    require(type(raw) is bytes and 0 < len(raw) <= LIMITS.record_bytes, "a record is not bounded bytes")
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_record_pairs, parse_float=_no_record_float,
                         parse_constant=_no_record_float)
    except FreezeEvidenceError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise FreezeEvidenceError("a record is not strict UTF-8 JSON") from None
    except RecursionError:
        raise FreezeEvidenceError(f"a record nests deeper than {LIMITS.record_depth}") from None
    except ValueError:                  # L1: e.g. an integer literal past the integer-string digit limit
        raise FreezeEvidenceError("a record has a number the strict decoder cannot convert") from None
    require(type(doc) is dict, "a record must be a JSON object")
    _record_value(doc, 1)
    require(_canonical_record(doc) == raw, "a record's bytes are not its canonical serialization")
    return doc


def _instant(value, what):
    """A UTC instant ``YYYY-MM-DDTHH:MM:SSZ`` on a real calendar date, as integer seconds since the epoch."""
    match = _INSTANT.fullmatch(value) if type(value) is str else None
    require(match is not None, f"{what} must be a UTC instant YYYY-MM-DDTHH:MM:SSZ")
    try:
        moment = datetime.datetime(*(int(part) for part in match.groups()), tzinfo=datetime.UTC)
    except ValueError:
        raise FreezeEvidenceError(f"{what} is not a real calendar instant") from None
    return int((moment - _EPOCH).total_seconds())


def _date(value, what):
    match = _DATE.fullmatch(value) if type(value) is str else None
    require(match is not None, f"{what} must be a date YYYY-MM-DD")
    try:
        return datetime.date(*(int(part) for part in match.groups()))
    except ValueError:
        raise FreezeEvidenceError(f"{what} is not a real calendar date") from None


def _tagger_instant(tagger):
    """The verified tag's UTC instant: the tagger line's terminal ``<seconds> <+|-hhmm>``, parsed strictly and
    boundedly (Git's seconds are UTC). Nothing else in the tagger text is compared, and no time is guessed."""
    match = (_TAGGER_TIME.fullmatch(tagger) if type(tagger) is str and len(tagger) <= LIMITS.ssh_string_bytes
             else None)
    require(match is not None and int(match.group(2)) <= 14 and int(match.group(3)) <= 59,
            "the verified tag's tagger line has no strict terminal timestamp and time zone")
    return int(match.group(1))


def _hex64(value):
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _count(value):
    return type(value) is int and value >= 1


def _exact_keys(doc, keys, what):
    require(type(doc) is dict and set(doc) == keys, f"{what} must have exactly the keys {sorted(keys)}")


def _verify_record_signature(raw, signature, signer, namespace, openssl):
    """R-1: a detached armored SSHSIG by the pinned key over the exact record bytes, in the record's own namespace."""
    parsed = parse_sshsig_armor(signature)
    require(parsed.public_key == signer.public_key,
            "a record is signed by a key other than the independently pinned signer")
    require(parsed.namespace == namespace and namespace in signer.namespaces,
            f"a record of this schema must be signed in the {namespace} namespace")
    require(ed25519_verify(signer.public_key, sshsig_signed_data(namespace, raw), parsed.signature, openssl=openssl),
            "a record signature does not verify")


def _check_approval(digest, doc):
    """R-3 for every HG-9 record, superseded or in force: exact keys, scope, links, destination, exclusions, counts
    and a window of at most ``record_window_s``."""
    _exact_keys(doc, HG9_KEYS, "an HG-9 approval")
    require(doc["schema"] == HG9_SCHEMA, f"an HG-9 approval must have the schema {HG9_SCHEMA}")
    scope = doc["scope"]
    require(type(scope) is str and scope in HG9_SCOPES,
            "an HG-9 scope must be initial_upload, validation_read or validation_upload")
    destination, exclusions = HG9_SCOPES[scope]
    require(_count(doc["sequence"]), "an HG-9 sequence must be a positive integer")
    require(doc["supersedes_sha256"] is None or _hex64(doc["supersedes_sha256"]),
            "an HG-9 supersedes_sha256 must be null or a lowercase SHA-256")
    require(_hex64(doc["manifest_sha256"]), "an HG-9 manifest_sha256 must be a lowercase SHA-256")
    if scope == "initial_upload":
        require(doc["predecessor_sha256"] is None, "an initial_upload approval has no predecessor")
    else:
        require(_hex64(doc["predecessor_sha256"]), f"a {scope} approval must name its predecessor by SHA-256")
    require(type(doc["destination"]) is dict and doc["destination"] == destination,
            f"a {scope} approval must name exactly the destination {destination}")
    require(doc["exclusions"] == exclusions, f"a {scope} approval must carry exactly the exclusions {exclusions}")
    require(_count(doc["object_count"]), "an HG-9 object_count must be a positive integer")
    if scope == "validation_read":
        require(doc["total_bytes"] is None,
                "a validation_read approval's total_bytes must be null (W has no byte total)")
    else:
        require(_count(doc["total_bytes"]), f"a {scope} approval's total_bytes must be a positive integer")
    issued = _instant(doc["issued_utc"], "an HG-9 issued_utc")
    until = _instant(doc["valid_until"], "an HG-9 valid_until")
    require(issued < until <= issued + LIMITS.record_window_s,
            f"an HG-9 window must be positive and at most {LIMITS.record_window_s} s")
    return _Approval(digest, doc, issued, until)


def _check_osf(doc, chain, store, tagged_tree, evidence, tag_time, now):
    """R-2: the one OSF attestation, bound to the verified tag, its manifest and the tagged files; returns its
    submission instant and the file hashes it references."""
    _exact_keys(doc, OSF_KEYS, "the OSF attestation")
    require(doc["schema"] == OSF_SCHEMA, f"the OSF attestation must have the schema {OSF_SCHEMA}")
    registration, project = doc["registration_id"], doc["project_id"]
    require(all(type(v) is str and _GUID.fullmatch(v) is not None for v in (registration, project))
            and registration != project, "the OSF registration and project IDs must be two different 5-character GUIDs")
    doi = doc["doi"]
    match = _DOI.fullmatch(doi) if type(doi) is str else None
    require(doi is None or (match is not None and match.group(1).lower() == registration),
            "the OSF DOI must be null or 10.17605/OSF.IO/<the registration ID in upper case>")
    require(type(doc["state"]) is str and doc["state"] in OSF_STATES,
            f"the OSF state must be one of {sorted(OSF_STATES)}")
    submitted = _instant(doc["submitted_utc"], "the OSF submitted_utc")
    embargo = _date(doc["embargo_end"], "the OSF embargo_end")
    require(embargo > (_EPOCH + datetime.timedelta(seconds=submitted)).date(),
            "the OSF embargo_end must be later than the submission date")
    require(doc["authority"] == OSF_AUTHORITY, f"the OSF authority must be {OSF_AUTHORITY}")
    require(doc["tag_object_id"] == chain["tag_object_id"], "the OSF attestation names another tag object")
    require(doc["tag_manifest_sha256"] == chain["tag_manifest_sha256"],
            "the OSF attestation names another tag manifest")
    files = doc["files"]
    require(type(files) is list and all(type(item) is dict and set(item) == {"name", "sha256"} for item in files)
            and [item["name"] for item in files] == list(OSF_FILES) and all(_hex64(item["sha256"]) for item in files),
            f"the OSF files must be exactly {list(OSF_FILES)}, in that order, each with a lowercase SHA-256")
    listed = {item["name"]: item["sha256"] for item in files}
    spec = hashlib.sha256(_blob_at(store, tagged_tree, SPECIFICATION_PATH, LIMITS.package_file_bytes)).hexdigest()
    lock = hashlib.sha256(_blob_at(store, tagged_tree, S05_LOCK_PATH, LIMITS.record_bytes)).hexdigest()
    require(listed["SPECIFICATION.md"] == spec, "the OSF SPECIFICATION.md is not the tagged one")
    require(listed["tag_manifest_v4.0.0.sha256"] == chain["tag_manifest_sha256"],
            "the OSF tag manifest is not the tagged one")
    require(listed["S05_RECIPE_LOCK.json"] == lock, "the OSF S05_RECIPE_LOCK.json is not the tagged lock")
    tag_record = (f"tag {TAG_NAME}\ncommit {chain['tag_commit']}\ntag_object {chain['tag_object_id']}\n"
                  f"tag_manifest_sha256 {chain['tag_manifest_sha256']}\n").encode("ascii")
    require(evidence.get(listed["tag_record.txt"]) == tag_record,
            "the OSF tag_record.txt is not the exact four-line record of the verified tag")
    require(_hex64(doc["archived_evidence"]), "the OSF archived_evidence must be a lowercase SHA-256")
    require(tag_time <= submitted <= now, "the OSF submission must follow the tag and precede the decision clock")
    return submitted, set(listed.values()) | {doc["archived_evidence"]}


def _records(items, signer, openssl):
    """Parse and classify every record by schema, verify its signature in its namespace, and check every HG-9
    record's shape; a record supplied twice, an unknown schema and anything but one OSF attestation refuse."""
    osf, approvals, seen = [], [], set()
    for raw, signature in items:
        digest = hashlib.sha256(raw).hexdigest()
        require(digest not in seen, "a record is supplied twice")
        seen.add(digest)
        doc = parse_record(raw)
        schema = doc.get("schema")
        require(type(schema) is str and schema in RECORD_NAMESPACES, "a record has an unknown schema")
        _verify_record_signature(raw, signature, signer, RECORD_NAMESPACES[schema], openssl)
        if schema == OSF_SCHEMA:
            osf.append((digest, doc))
        else:
            approvals.append(_check_approval(digest, doc))
    require(len(osf) == 1, "exactly one OSF attestation is required; a missing, duplicate or competing one refuses")
    return osf[0], approvals


def _in_force(approvals, endpoint, submitted):
    """Q3 and Q7: per scope one gapless, non-forking chain 1..n linked by ``supersedes_sha256`` with non-decreasing
    issue times, of which only record n is in force; the endpoint consults exactly its scopes, linked and ordered.
    Every validation_read and validation_upload record, superseded or in force, is issued at or after the OSF
    submission; initial_upload records may precede it (:data:`PRE_OSF_SCOPES`), and the in-force initial_upload
    precedes the in-force validation_read it supports."""
    wanted = ENDPOINT_SCOPES[endpoint]
    require({approval.doc["scope"] for approval in approvals} == set(wanted),
            f"the {endpoint} endpoint consults exactly the {', '.join(wanted)} approvals")
    force = {}
    for scope in wanted:
        chain = sorted((a for a in approvals if a.doc["scope"] == scope), key=lambda a: a.doc["sequence"])
        require([a.doc["sequence"] for a in chain] == list(range(1, len(chain) + 1)),
                f"the {scope} approvals are not one gapless sequence 1..n without a duplicate or fork")
        for position, current in enumerate(chain):
            previous = chain[position - 1] if position else None
            require(current.doc["supersedes_sha256"] == (previous.sha256 if previous else None),
                    f"a {scope} approval does not supersede exactly the record before it")
            require(previous is None or current.issued >= previous.issued,
                    f"a {scope} approval is issued before the record it supersedes")
        force[scope] = chain[-1]
    require(all(approval.issued >= submitted for approval in approvals if approval.doc["scope"] not in PRE_OSF_SCOPES),
            "every validation_read and validation_upload approval must be issued at or after the OSF submission")
    initial, read = force["initial_upload"], force["validation_read"]
    require(read.doc["predecessor_sha256"] == initial.doc["manifest_sha256"],
            "the in-force validation_read must name the in-force initial-package report")
    require(initial.issued <= read.issued, "the in-force initial_upload and validation_read approvals are out of order")
    if "validation_upload" in force:
        upload = force["validation_upload"]
        require(upload.doc["predecessor_sha256"] == read.sha256,
                "the in-force validation_upload must name the in-force validation_read record")
        require(read.issued <= upload.issued, "the validation_upload approval precedes the validation_read approval")
    return force


def _verify_endpoint(bundle, record_set, signer, *, endpoint, witness_raw, now, package_dir, modules, openssl,
                     openssl_identities):
    """Steps 2 to 10 for one endpoint, after step 1: the shapes and the one aggregate budget first, then the tag
    chain (steps 2 to 9), the tagger time, the records, the cross-scope links, the decision window, closure and W."""
    require(type(signer) is ExpectedSigner, "an expected signer is required")
    require((type(now) is int or (type(now) is float and math.isfinite(now))) and now > 0,
            "the decision clock must be a finite, positive time")
    if endpoint == "local_read":
        require(type(witness_raw) is bytes and len(witness_raw) <= WITNESS_LIMITS.max_witness_bytes,
                "the local W must be bounded bytes")
    _aggregate_bounds(bundle, record_set)
    chain, store, tagged_tree = _verify_chain(bundle, signer, package_dir=package_dir, modules=modules,
                                              openssl=openssl, openssl_identities=openssl_identities)
    tag_time = _tagger_instant(chain["tagger"])
    evidence = record_set.evidence
    for key, raw in evidence.items():
        require(hashlib.sha256(raw).hexdigest() == key, "an evidence file does not hash to its key")
    (osf_sha256, osf_doc), approvals = _records(record_set.records, signer, openssl)
    submitted, referenced = _check_osf(osf_doc, chain, store, tagged_tree, evidence, tag_time, now)
    force = _in_force(approvals, endpoint, submitted)
    read = force["validation_read"]
    acting = force["validation_upload"] if endpoint == "remote_upload" else read
    referenced = referenced | {force["initial_upload"].doc["manifest_sha256"]}
    if endpoint == "remote_upload":
        incoming = [bundle.tag_raw, *bundle.objects.values(), *evidence.values()]
        incoming += [part for item in record_set.records for part in item]
        require(all(hashlib.sha256(raw).hexdigest() != read.doc["manifest_sha256"] for raw in incoming),
                "the remote evidence holds bytes equal to the restricted W, which is never shipped or opened")
        referenced.add(acting.doc["manifest_sha256"])
    require(acting.issued <= now < acting.until,
            f"the in-force {acting.doc['scope']} approval is not valid at the decision clock")
    require(referenced <= set(evidence), "a file a consulted record references is missing from the evidence")
    require(set(evidence) <= referenced, "the evidence holds a file no consulted record references")
    if endpoint == "remote_upload":
        witness = {"sha256": read.doc["manifest_sha256"], "status": WITNESS_UNAVAILABLE}
    else:
        try:
            parsed = parse_witness(witness_raw)
        except WitnessError:
            raise FreezeEvidenceError("the local W does not parse under the shared membership-witness parser") from None
        require(parsed.sha256 == read.doc["manifest_sha256"],
                "the local W is not the W the in-force validation_read approves")
        require(len(parsed.member_keys) == read.doc["object_count"],
                "the local W member count differs from the approved object_count")
        witness = {"sha256": parsed.sha256, "status": WITNESS_VERIFIED_LOCAL}
    receipt = dict(chain)
    receipt.update({
        "endpoint": endpoint, "decision_clock": now, "tag_utc_seconds": tag_time,
        "osf": {"record_sha256": osf_sha256, "registration_id": osf_doc["registration_id"], "state": osf_doc["state"],
                "submitted_utc": osf_doc["submitted_utc"], "embargo_end": osf_doc["embargo_end"],
                "authority": OSF_AUTHORITY},
        "hg9": {scope: {"in_force_sha256": approval.sha256, "sequence": approval.doc["sequence"]}
                for scope, approval in force.items()},
        "authorizing": {key: acting.doc[key] for key in ("scope", "manifest_sha256", "destination", "object_count",
                                                          "total_bytes", "exclusions", "issued_utc", "valid_until")},
        "witness": witness, "evidence_files": len(evidence), "stated_limits": list(STATED_LIMITS)})
    if endpoint == "remote_upload":
        receipt["r_sha256"] = acting.doc["manifest_sha256"]
    return receipt


def _verify_local_read(bundle, record_set, witness_raw, signer, *, now, package_dir, modules, openssl=OPENSSL,
                       openssl_identities=(WORKSTATION_OPENSSL,)) -> dict:
    """Internal route of the local read endpoint (tests use ephemeral signers, fixture packages and a given clock)."""
    return _verify_endpoint(bundle, record_set, signer, endpoint="local_read", witness_raw=witness_raw, now=now,
                            package_dir=package_dir, modules=modules, openssl=openssl,
                            openssl_identities=openssl_identities)


def _verify_remote_upload(bundle, record_set, signer, *, now, package_dir, modules, openssl=OPENSSL,
                          openssl_identities=(WORKSTATION_OPENSSL,)) -> dict:
    """Internal route of the remote upload endpoint. Like the production entry, it takes no W at all."""
    return _verify_endpoint(bundle, record_set, signer, endpoint="remote_upload", witness_raw=None, now=now,
                            package_dir=package_dir, modules=modules, openssl=openssl,
                            openssl_identities=openssl_identities)


def verify_local_read(bundle: FreezeBundle, records: RecordSet, witness_raw: bytes) -> dict:
    """Production local read endpoint, for Stream 1's local producer before any real path conversion, stat or open.

    Step 1 refuses while no signer is pinned, before any record I/O; then the host clock is read once for the
    decision. W's exact bytes go only through the shared membership-witness parser.

    The local raw input is at most 128 MiB: the one 64 MiB ``bundle_bytes`` budget for the Git bundle and every
    record, signature and evidence byte (:func:`_aggregate_bounds`), plus W's exact bytes, bounded separately at
    64 MiB by ``WITNESS_LIMITS.max_witness_bytes`` and checked before parsing. The remote upload endpoint takes no W,
    so its raw input is the 64 MiB aggregate alone."""
    signer, package_dir = _production_route()
    return _verify_local_read(bundle, records, witness_raw, signer, now=time.time(), package_dir=package_dir,
                              modules=sys.modules)


def verify_remote_upload(bundle: FreezeBundle, records: RecordSet) -> dict:
    """Production remote upload endpoint, for the transfer tool and S06 on Modal. It takes no W by design: W's hash
    is an opaque, restricted predecessor commitment there, and W's bytes anywhere in the evidence refuse. It returns
    the verified SHA-256 of R; R's contents are checked by the S06 integration's existing typed reader (Q8)."""
    signer, package_dir = _production_route()
    return _verify_remote_upload(bundle, records, signer, now=time.time(), package_dir=package_dir,
                                 modules=sys.modules)
