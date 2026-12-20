"""N4 generated-only capture producer; not an upstream export or read permission.

Only the CLI's fixed fixture cases can reach the internal metadata reader. W is
serialized and parsed by the reviewed shared codec. No member is used as a path.
Snapshots detect stable drift, not a transient writer between rechecks.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from cxr_audit.provenance.membership_witness import (
    MEMBER_IDENTITY_DOMAIN,
    SCOPE,
    SYNTHETIC_ATTRIBUTION,
    WITNESS_LIMITS,
    WITNESS_SCHEMA,
    WitnessError,
    canonical_witness_bytes,
    parse_witness,
)
from cxr_audit.provenance.status import fsync_dir

SPLIT_SCHEMA = "cxr_audit.synthetic_split_capture/1"
PROVENANCE_SCHEMA = "cxr_audit.synthetic_source_owner_provenance/1"
CAPTURE_SCHEMA = "cxr_audit.synthetic_membership_capture/1"
FIXTURE_CASES = ("ordered_pair", "opaque_unicode")
PENDING = "N4_UPSTREAM_LABEL_FREE_ARTIFACT_PENDING"


class MembershipCaptureError(PermissionError):
    """Aggregate-only refusal; input values and paths never enter the message."""


def _require(ok, reason="N4_CAPTURE_INCONSISTENT"):
    if not ok:
        raise MembershipCaptureError(reason)


def _json_bytes(doc):
    return (json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, "N4_METADATA_JSON_REFUSED")
        result[key] = value
    return result


def _no_float(_):
    raise MembershipCaptureError("N4_METADATA_JSON_REFUSED")


def _depth(value, level=1):
    _require(level <= WITNESS_LIMITS.max_json_depth, "N4_METADATA_DEPTH_REFUSED")
    if type(value) is dict:
        for child in value.values():
            _depth(child, level + 1)
    elif type(value) is list:
        for child in value:
            _depth(child, level + 1)


def _metadata(raw):
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                         parse_float=_no_float, parse_constant=_no_float)
        _depth(doc)
        _require(type(doc) is dict and _json_bytes(doc) == raw, "N4_METADATA_JSON_REFUSED")
        return doc
    except (ValueError, RecursionError):
        raise MembershipCaptureError("N4_METADATA_JSON_REFUSED") from None


def _keys(doc, fields):
    _require(type(doc) is dict and set(doc) == set(fields))


def _path(path):
    """Scoped local metadata guard; deliberately does not alter the train firewall."""
    path = Path(path)
    _require(path.is_absolute() and ".." not in path.parts
             and not str(path).startswith(("//", "\\\\"))
             and all(p.casefold() not in {".env", ".aws", ".ssh", "credentials", "secrets"}
                     for p in path.parts), "N4_METADATA_PATH_REFUSED")
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        _require(not stat.S_ISLNK(info.st_mode)
                 and not getattr(info, "st_file_attributes", 0) & 0x400, "N4_METADATA_PATH_REFUSED")
    _require(path == path.resolve(), "N4_METADATA_PATH_REFUSED")
    return path


class _Snapshot:
    def __init__(self):
        self.files = {}

    def capture(self, path, limit, *, digest=None, size=None):
        path = _path(path)
        try:
            before = path.lstat()
        except FileNotFoundError:
            raise MembershipCaptureError(PENDING) from None
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, "N4_METADATA_PATH_REFUSED")
        _require(0 < before.st_size <= limit and (size is None or before.st_size == size),
                 "N4_METADATA_SIZE_REFUSED")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            opened = os.fstat(stream.fileno())
            _require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                     == (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns),
                     "N4_SNAPSHOT_DRIFT")
            raw = stream.read(limit + 1)
            after = os.fstat(stream.fileno())
        _path(path)
        final = path.lstat()
        def signature(s):
            return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink)
        _require(signature(opened) == signature(after) == signature(final)
                 and len(raw) == before.st_size, "N4_SNAPSHOT_DRIFT")
        actual = (hashlib.sha256(raw).hexdigest(), len(raw))
        _require((digest is None or actual[0] == digest) and (size is None or actual[1] == size),
                 "N4_CAPTURE_BYTES_DIFFER")
        _require(path not in self.files or self.files[path][:2] == actual, "N4_SNAPSHOT_DRIFT")
        self.files[path] = (*actual, limit)
        return raw

    def verify(self):
        for path, (digest, size, limit) in tuple(self.files.items()):
            self.capture(path, limit, digest=digest, size=size)


def _directory(path):
    path = _path(path)
    _require(stat.S_ISDIR(path.lstat().st_mode), "N4_METADATA_PATH_REFUSED")
    return path


def _write_fixture(path, raw):
    _directory(path.parent)
    _path(path)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class _Expected:
    release_id: str
    assignment_identity: str
    capture_identity: str
    configs: tuple[str, str, str, str]
    members: tuple[str, ...]

    def document(self):
        return {"source_release_identity": {"dataset": "padchest_gr", "release_id": self.release_id},
                "assignment_identity": self.assignment_identity, "capture_identity": self.capture_identity,
                "recipe_config_identities": dict(zip(("preprocessing_sha256", "adapter_sha256",
                    "cohort_config_sha256", "split_config_sha256"), self.configs, strict=True)),
                "member_identity_domain": MEMBER_IDENTITY_DOMAIN, "member_count": len(self.members)}


def _fixture(root, case):
    """Fixed generated expectations, established before loading either capture."""
    _require(case in FIXTURE_CASES, "N4_FIXTURE_CASE_REFUSED")
    root = _directory(root)
    members = (("padchest_gr/synthetic-B", "padchest_gr/synthetic-A") if case == "ordered_pair" else
               ("padchest_gr/ Synthetic/../é ", "padchest_gr/ Synthetic/../e\u0301 "))
    expected = _Expected("synthetic-release-v1", "synthetic-split-v1", "synthetic-owner-v1",
                         ("1" * 64, "2" * 64, "3" * 64, "4" * 64), members)
    e = expected.document()
    split = {"schema": SPLIT_SCHEMA, "mode": "synthetic_fixture", "scope": dict(SCOPE),
             "source_release_identity": e["source_release_identity"],
             "assignment_identity": e["assignment_identity"], "member_identity_domain": MEMBER_IDENTITY_DOMAIN,
             "member_count": len(members),
             "members": [{"ordinal": i, "source_member_key": key} for i, key in enumerate(members)]}
    split_raw = _json_bytes(split)
    provenance = {"schema": PROVENANCE_SCHEMA, "mode": "synthetic_fixture", "scope": dict(SCOPE),
                  "capture_identity": e["capture_identity"], "source_release_identity": e["source_release_identity"],
                  "split_capture_sha256": hashlib.sha256(split_raw).hexdigest(),
                  "recipe_config_identities": e["recipe_config_identities"], "attribution": SYNTHETIC_ATTRIBUTION}
    refs = {}
    for role, raw in (("split_capture", split_raw), ("provenance_capture", _json_bytes(provenance))):
        name = role + ".json"
        _write_fixture(root / name, raw)
        refs[role] = {"path": name, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    descriptor = {"schema": CAPTURE_SCHEMA, "mode": "synthetic_fixture", "scope": dict(SCOPE),
                  **refs, "expected": e}
    path = root / "capture.json"
    _write_fixture(path, _json_bytes(descriptor))
    return path, expected


def _produce_from_capture(descriptor, expected):
    """Internal generated-test seam, never exposed as a caller file-input route."""
    snapshot = _Snapshot()
    descriptor = _path(descriptor)
    doc = _metadata(snapshot.capture(descriptor, WITNESS_LIMITS.max_descriptor_bytes))
    _keys(doc, ("schema", "mode", "scope", "split_capture", "provenance_capture", "expected"))
    _require(doc["schema"] == CAPTURE_SCHEMA and doc["mode"] == "synthetic_fixture"
             and doc["scope"] == SCOPE and doc["expected"] == expected.document())
    refs = {}
    _require(2 <= WITNESS_LIMITS.max_provenance_refs)
    # Validate every nested reference/bound/path before opening either referenced file.
    for role in ("split_capture", "provenance_capture"):
        ref = doc[role]
        _keys(ref, ("path", "sha256", "bytes"))
        _require(ref["path"] == role + ".json", "N4_METADATA_PATH_REFUSED")
        _require(type(ref["bytes"]) is int and 0 < ref["bytes"] <= WITNESS_LIMITS.max_metadata_input_bytes,
                 "N4_METADATA_SIZE_REFUSED")
        digest = ref["sha256"]
        _require(type(digest) is str and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest))
        refs[role] = (_path(descriptor.parent / ref["path"]), ref)
    _require(sum(r[1]["bytes"] for r in refs.values()) <= WITNESS_LIMITS.max_total_input_bytes,
             "N4_METADATA_SIZE_REFUSED")
    raw = {role: snapshot.capture(path, WITNESS_LIMITS.max_metadata_input_bytes,
                                 digest=ref["sha256"], size=ref["bytes"]) for role, (path, ref) in refs.items()}
    split, provenance = (_metadata(raw[role]) for role in ("split_capture", "provenance_capture"))
    _keys(split, ("schema", "mode", "scope", "source_release_identity", "assignment_identity",
                  "member_identity_domain", "member_count", "members"))
    _keys(provenance, ("schema", "mode", "scope", "capture_identity", "source_release_identity",
                       "split_capture_sha256", "recipe_config_identities", "attribution"))
    e = expected.document()
    _require(split["schema"] == SPLIT_SCHEMA and provenance["schema"] == PROVENANCE_SCHEMA
             and split["mode"] == provenance["mode"] == "synthetic_fixture"
             and split["scope"] == provenance["scope"] == SCOPE
             and split["source_release_identity"] == provenance["source_release_identity"] == e["source_release_identity"]
             and split["assignment_identity"] == e["assignment_identity"]
             and provenance["capture_identity"] == e["capture_identity"]
             and provenance["recipe_config_identities"] == e["recipe_config_identities"]
             and provenance["split_capture_sha256"] == doc["split_capture"]["sha256"]
             and provenance["attribution"] == SYNTHETIC_ATTRIBUTION)
    witness = {"schema": WITNESS_SCHEMA, "mode": "synthetic_fixture", "scope": dict(SCOPE),
               "source_release_identity": split["source_release_identity"],
               "s01_split_assignment": {"assignment_identity": split["assignment_identity"],
                   "sha256": doc["split_capture"]["sha256"], "bytes": len(raw["split_capture"])},
               "recipe_config_identities": provenance["recipe_config_identities"],
               "source_owner_provenance": {"capture_identity": provenance["capture_identity"],
                   "sha256": doc["provenance_capture"]["sha256"], "bytes": len(raw["provenance_capture"]),
                   "attribution": SYNTHETIC_ATTRIBUTION},
               "member_identity_domain": split["member_identity_domain"], "member_count": split["member_count"],
               "members": split["members"]}
    encoded = canonical_witness_bytes(witness)
    parsed = parse_witness(encoded)
    _require(parsed.member_keys == expected.members, "N4_EXPECTED_MEMBERS_DIFFER")
    snapshot.verify()
    return encoded, snapshot


def _verified_witness(path, anchor, encoded, *, links):
    """Observe actual bytes and the still-open created inode; never repair drift.

    Keeping the original descriptor open also prevents unlink/recreate from
    recycling its inode while prepublication callbacks run. Rechecks alone do
    not exclude every transient writer after the last observation.
    """
    path = _path(path)
    before = path.lstat()

    def signature(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)

    reason = "N4_WITNESS_PUBLICATION_DRIFT"
    _require(stat.S_ISREG(before.st_mode) and before.st_nlink == links
             and 0 < before.st_size == len(encoded) <= WITNESS_LIMITS.max_witness_bytes
             and signature(before) == signature(os.fstat(anchor.fileno())), reason)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as observed:
        opened = os.fstat(observed.fileno())
        _require(signature(opened) == signature(before), reason)
        raw = observed.read(len(encoded) + 1)
        after = os.fstat(observed.fileno())
    _path(path)
    _require(signature(before) == signature(after) == signature(path.lstat())
             == signature(os.fstat(anchor.fileno())) and raw == encoded, reason)
    return parse_witness(raw), len(raw)


def produce_membership_witness(*, mode, case=None, out=None, code_execution=None):
    """Only generated cases are runnable; production refuses before any path I/O."""
    if mode != "synthetic_fixture":
        raise MembershipCaptureError(PENDING)
    _require(case in FIXTURE_CASES and out is not None and code_execution is not None,
             "N4_FIXTURE_CASE_REFUSED")
    try:
        out = _path(out)
        _require(not out.exists() and out.parent.is_dir(), "N4_OUTPUT_EXISTS_OR_PARENT_ABSENT")
        code_execution.require_unchanged()
        attempts = _path(out.with_name(out.name + ".execution"))
        attempts.mkdir(exist_ok=True)
        _directory(attempts)
        attempt = attempts / (uuid4().hex + ".partial")
        attempt.mkdir()
        _directory(attempts)
        _directory(attempt)
        descriptor, expected = _fixture(attempt, case)
        encoded, snapshot = _produce_from_capture(descriptor, expected)
        pending = attempt / "witness.json"
        _directory(attempt)
        with pending.open("x+b") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            fsync_dir(attempt)
            snapshot.verify()
            code_execution.require_unchanged()
            _verified_witness(pending, stream, encoded, links=1)
            _path(out)
            os.link(pending, out)  # atomic, exclusive publication; failed attempts are never removed
            fsync_dir(out.parent)
            _verified_witness(pending, stream, encoded, links=2)
            published, published_bytes = _verified_witness(out, stream, encoded, links=2)
        return {"stage": "S01", "status": "N4_SYNTHETIC_COMPONENT_ONLY", "member_count": len(expected.members),
                "witness_sha256": published.sha256, "witness_bytes": published_bytes,
                "analysis_eligible": False, "read_authorized": False, "upload_authorized": False,
                "remaining_requirements": [PENDING, "REAL_INPUT_ACCEPTANCE_PENDING", "F1_AUTHORITY_PENDING"]}
    except WitnessError:
        raise MembershipCaptureError("N4_WITNESS_CODEC_REFUSED") from None
    except (OSError, ValueError) as exc:
        if isinstance(exc, MembershipCaptureError):
            raise
        raise MembershipCaptureError("N4_CAPTURE_REFUSED_PRESERVE_ATTEMPT") from None
