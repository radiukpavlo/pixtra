"""Bounded four-column capture/private same-call verification; never admission.

Original invocation is governed by exact code/contract review and merge under
M27/M12. The actual physical profile is byte-pinned here; every actual semantic
domain remains UNBOUND. Only internally generated cases simulate bound domains.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import stat
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from cxr_audit.data import release_structure as transport
from cxr_audit.provenance.stage_start import CodeExecution
from cxr_audit.provenance.status import fsync_dir

MODES = ("synthetic_fixture", "local_metadata")
FIXTURE_CASES = ("unbound_repeat", "unbound_many", "opaque_text", "bound_train",
                 "bound_multi", "bound_patient_conflict", "bound_unknown_split")
SELECTED = ("StudyID", "ImageID", "PatientID", "split")
ACTUAL_RECEIPT_PIN = "2c62fd2bc583ab790a6d0d9c2d638221a6f4bc6ebccfaf3f93c08ff9094a6451"
ACTUAL_SOURCE_PIN = "3e1d27c603f7b89d36dec0b69d03b45714deb5e6aa866ba0e008987c2f40d9ba"
ACTUAL_INVENTORY_PIN = "4fff05ce193c04393d42f75e7fc852e72893410a0f2f8883e0abd16efda542be"
ACTUAL_HEADER_PIN = "5b33e06c30860721619f402b4579344a573a4bb707fa456210ad786f125aa8fc"
ACTUAL_MEMBER_PIN = "3661c29b576182c26b9ed47fbd8dd11ea52eb2fc595343c6c05f1ba5afdb0f52"
ACTUAL_COLUMNS = ("StudyID", "ImageID", "label", "boxes_count", "extra_boxes_count", "locations",
                  "prior_study", "progression_status", "prior_imageID", "sentence_en", "sentence_es",
                  "study_is_benchmark", "study_is_validation", "split", "PatientID", "patient_is_benchmark",
                  "PatientBirth", "PatientSex_DICOM", "StudyDate_DICOM", "StudyDate", "PatientAge", "label_group", "Year")
REASONS = frozenset({"MODE_REFUSED", "OPTIONS_REFUSED", "CODE_REFUSED", "PATH_REFUSED", "OUTPUT_EXISTS",
                     "DIRECTORY_DRIFT", "PROFILE_REFUSED", "SOURCE_REFUSED", "LIMIT_REFUSED", "PAYLOAD_DRIFT",
                     "CONTEXT_REFUSED", "CONTEXT_REUSED", "CONSERVATION_REFUSED", "PRIVATE_OPERATION_REFUSED"})


class ProjectionError(PermissionError):
    """Only fixed codes cross stdout/stderr/report/exception boundaries."""

    def __init__(self, reason):
        code = reason if type(reason) is str and reason in REASONS else "PRIVATE_OPERATION_REFUSED"
        self.reason = code
        super().__init__("PROJECTION_" + code)


def _require(ok, reason):
    if not ok:
        raise ProjectionError(reason)


def _json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8", errors="strict")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ProjectionLimits:
    archive_bytes: int = 67_108_864
    member_bytes: int = 536_870_912
    header_bytes: int = 65_536
    field_characters: int = 1_048_576
    field_utf8_bytes: int = 4_194_304
    record_characters: int = 4_194_304
    record_utf8_bytes: int = 8_388_608
    decoded_record_utf8_bytes: int = 2_097_152
    records: int = 100_000
    retained_field_utf8_bytes: int = 16_777_216
    relation_edges: int = 100_000
    ordinal_references: int = 100_000
    ledger_bytes: int = 67_108_864
    relation_bytes: int = 67_108_864
    descriptor_bytes: int = 65_536
    journal_bytes: int = 4096
    private_failure_bytes: int = 16_384
    public_report_bytes: int = 8192

    def csv_limits(self):
        return {key: getattr(self, key) for key in ("field_characters", "field_utf8_bytes",
                                                   "record_characters", "record_utf8_bytes", "records")}

    def validate(self):
        _require(all(type(value) is int and value > 0 for value in _limits_record(self).values()), "LIMIT_REFUSED")
        _require(self.archive_bytes <= transport.MAX_ARCHIVE and self.member_bytes <= transport.MAX_MEMBER
                 and self.header_bytes <= transport.MAX_HEADER and self.field_characters <= transport.MAX_FIELD
                 and self.records <= transport.MAX_ROWS and self.records <= self.ordinal_references
                 and self.relation_edges <= self.records and self.decoded_record_utf8_bytes == 2_097_152, "LIMIT_REFUSED")


LIMITS = ProjectionLimits()


def _limits_record(limits):
    return {name: getattr(limits, name) for name in ProjectionLimits.__dataclass_fields__}


@dataclass(frozen=True, repr=False)
class _Profile:
    mode: str
    receipt: dict
    receipt_pin: str
    header: dict
    member_name_pin: str
    member_bytes: int
    expected_records: int
    limits: ProjectionLimits
    simulated_binding: bool = False

    def document(self, execution):
        return {"schema": "cxr_audit.identity_physical_profile/1", "mode": self.mode,
                "source_receipt": self.receipt, "source_receipt_sha256": self.receipt_pin,
                "header": self.header, "member_name_sha256": self.member_name_pin,
                "member_declared_bytes": self.member_bytes, "expected_logical_records": self.expected_records,
                "selected_columns": list(SELECTED), "transport": "strict_utf8_csv_text_no_normalization",
                "limits": _limits_record(self.limits), "semantic_domains": "SIMULATED_FIXTURE_ONLY" if self.simulated_binding else "UNBOUND",
                "code_binding": _code_binding(execution),
                "source_attribution": "GENERATED_NOT_SOURCE_AUTHORITY" if self.mode == "synthetic_fixture" else "APPROVED_SOURCE_BYTE_PIN_SEMANTICS_UNBOUND"}


def _code_binding(execution):
    return {"stage": execution.stage, "run_id": execution.run_id, "code_commit": execution.code_commit}


def _actual_profile(receipt):
    expected = {"schema": "cxr_audit.release_structure_source/1", "relative_path": "master_table.csv.zip",
                "bytes": 590517, "sha256": ACTUAL_SOURCE_PIN, "inventory_sha256": ACTUAL_INVENTORY_PIN, "zip_member": None}
    _require(_json(receipt) == _json(expected), "PROFILE_REFUSED")
    header = {"sha256": ACTUAL_HEADER_PIN, "columns": list(ACTUAL_COLUMNS), "encoding": "utf-8", "bom": False,
              "terminator": "LF", "dialect": "excel_comma_doublequote", "bytes": 291}
    return _Profile("local_metadata", expected, ACTUAL_RECEIPT_PIN, header, ACTUAL_MEMBER_PIN, 2888674, 8787, LIMITS)


def _safe_chain(path, *, directory=False):
    path = Path(path)
    _require(path.is_absolute() and ".." not in path.parts and not str(path).startswith(("//", "\\\\")), "PATH_REFUSED")
    _require(not any(part.casefold() in {".env", ".aws", ".ssh", "secrets", "credentials", ".git"} for part in path.parts), "PATH_REFUSED")
    for parent in (*reversed(path.parents), path):
        try:
            info = parent.lstat()
        except FileNotFoundError:
            _require(parent == path and not directory, "PATH_REFUSED")
            continue
        _require(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400, "PATH_REFUSED")
        if parent != path or directory:
            _require(stat.S_ISDIR(info.st_mode), "PATH_REFUSED")
    _require(path == path.resolve(), "PATH_REFUSED")
    return path


def _directory(path):
    path = _safe_chain(path, directory=True)
    info = path.lstat()
    return info.st_dev, info.st_ino


def _new_root(path, *, private):
    path = _safe_chain(path)
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", path.name) is not None, "PATH_REFUSED")
    _require(not path.exists(), "OUTPUT_EXISTS")
    _directory(path.parent)
    code_root = Path(__file__).resolve().parents[3]
    _require(not path.is_relative_to(code_root), "PATH_REFUSED")
    _require(not any((p/".git").exists() for p in path.parents), "PATH_REFUSED")
    _require(not any(part.casefold() in {"validation_select", "validation_gate", "test", "rsna", "mimic", "sealed", "archive", "cxr-archive", "ckpt"} for part in path.parts), "PATH_REFUSED")
    if private:
        _require(not path.is_relative_to(Path("/evidence"))
                 and not any(part.casefold() == "cxr-coordination" for part in path.parts), "PATH_REFUSED")
    return path


def _disjoint(*paths):
    for i, a in enumerate(paths):
        for b in paths[i+1:]:
            _require(not a.is_relative_to(b) and not b.is_relative_to(a), "PATH_REFUSED")


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@dataclass(repr=False)
class _Held:
    role: str
    path: Path
    stream: object
    identity: tuple
    size: int
    digest: str
    limit: int

    def __repr__(self):
        return "<HeldIdentityPayload private>"


def _write_held(root, identity, name, chunks, limit, stack):
    _require(_directory(root) == identity, "DIRECTORY_DRIFT")
    path = root/name
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    digest, size = hashlib.sha256(), 0
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        for block in chunks:
            size += len(block)
            _require(size <= limit, "LIMIT_REFUSED")
            stream.write(block)
            digest.update(block)
        stream.flush()
        os.fsync(stream.fileno())
        written = _signature(os.fstat(stream.fileno()))
    fsync_dir(root)
    reader = stack.enter_context(os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                                                 | getattr(os, "O_NONBLOCK", 0)), "rb"))
    _require(_directory(root) == identity and written == _signature(os.fstat(reader.fileno()))
             == _signature(path.lstat()) and written[3] == 1, "PAYLOAD_DRIFT")
    return _Held(name, path, reader, written, size, digest.hexdigest(), limit)


def _read_held(held, *, links=1):
    _require(not held.stream.closed and not held.stream.writable(), "PAYLOAD_DRIFT")
    before = os.fstat(held.stream.fileno())
    expected = list(held.identity)
    expected[3] = links
    _require(stat.S_ISREG(before.st_mode) and _signature(before) == tuple(expected)
             == _signature(held.path.lstat()), "PAYLOAD_DRIFT")
    held.stream.seek(0)
    raw = held.stream.read(held.limit + 1)
    _require(len(raw) == held.size <= held.limit and _sha(raw) == held.digest
             and _signature(os.fstat(held.stream.fileno())) == tuple(expected)
             == _signature(held.path.lstat()), "PAYLOAD_DRIFT")
    return raw


def _scan(raw, profile):
    """One shared CSV decoder; retain selected transport strings and nothing else."""
    profile.limits.validate()
    _require(len(raw) <= profile.limits.archive_bytes, "LIMIT_REFUSED")
    rows, retained = [], 0
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        member = transport._member(archive, profile.receipt["zip_member"])
        _require(member.file_size == profile.member_bytes <= profile.limits.member_bytes
                 and _sha(member.filename.encode("utf-8")) == profile.member_name_pin, "PROFILE_REFUSED")
        header = transport._header(archive, member)
        _require(header == profile.header and header["bytes"] <= profile.limits.header_bytes, "PROFILE_REFUSED")
        positions = [header["columns"].index(name) for name in SELECTED]
        with transport.table_rows(archive, member, header, record_limits=profile.limits.csv_limits()) as table:
            for values in table:
                selected = tuple(values[index] for index in positions)
                retained += sum(len(value.encode("utf-8", errors="strict")) for value in selected)
                _require(retained <= profile.limits.retained_field_utf8_bytes
                         and len(rows) < profile.limits.ordinal_references, "LIMIT_REFUSED")
                rows.append(selected)
    _require(len(rows) == profile.expected_records, "CONSERVATION_REFUSED")
    return rows, retained


def _projection(rows, profile):
    groups = defaultdict(list)
    for ordinal, values in enumerate(rows):
        groups[values].append(ordinal)
    _require(len(groups) <= profile.limits.relation_edges, "LIMIT_REFUSED")
    dispositions = ["UNBOUND"] * len(rows)
    legacy = "UNBOUND"
    if profile.simulated_binding:
        _require(profile.mode == "synthetic_fixture", "PROFILE_REFUSED")
        bad = set()
        study_patients, image_links, patient_splits = defaultdict(set), defaultdict(set), defaultdict(set)
        for study, image, patient, split in rows:
            study_patients[study].add(patient)
            image_links[image].add((study, patient))
            patient_splits[patient].add(split)
        for ordinal, (study, image, patient, split) in enumerate(rows):
            if (not all((study, image, patient)) or split not in ("train", "validation", "test")
                    or len(study_patients[study]) != 1 or len(image_links[image]) != 1
                    or len(patient_splits[patient]) != 1):
                bad.add(ordinal)
        dispositions = ["UNRESOLVED_BOUND_CONTRADICTION" if i in bad else "RESOLVED_FIXTURE_ONLY" for i in range(len(rows))]
        if bad:
            legacy = "LEGACY_BOUND_CONTRADICTION_REFUSED"
        else:
            study_images = defaultdict(set)
            for study, image, _, _ in groups:
                study_images[study].add(image)
            if any(len(images) > 1 for images in study_images.values()):
                legacy = "LEGACY_TRAINING_INDEX_CARDINALITY_UNSUPPORTED"
            else:
                from cxr_audit.data.padchest_gr import (
                    BindingError,
                    validate_split_index,
                )
                from cxr_audit.data.splits import LeakageError

                try:
                    validate_split_index([dict(zip(SELECTED, values, strict=True)) for values in groups])
                    legacy = "LEGACY_TRAINING_INDEX_COMPATIBLE_NOT_ADMITTED"
                except (BindingError, LeakageError, TypeError, KeyError):
                    legacy = "LEGACY_TRAINING_INDEX_REFUSED"
    resolved = {i for i, status in enumerate(dispositions) if status == "RESOLVED_FIXTURE_ONLY"}
    unresolved = set(range(len(rows))) - resolved
    occurrences = [i for ordinals in groups.values() for i in ordinals]
    _require(not resolved & unresolved and resolved | unresolved == set(range(len(rows)))
             and len(occurrences) == len(rows) and set(occurrences) == set(range(len(rows))), "CONSERVATION_REFUSED")
    summary = {"logical_records": len(rows), "raw_relation_tuples": len(groups),
               "relation_ordinal_references": len(occurrences), "resolved_record_ordinals": len(resolved),
               "unresolved_record_ordinals": len(unresolved), "legacy_compatibility": legacy,
               "semantic_domains": "SIMULATED_FIXTURE_ONLY" if profile.simulated_binding else "UNBOUND"}
    ledger = (_json({"ordinal": i, "fields": list(values), "disposition": dispositions[i]}) for i, values in enumerate(rows))
    relation = (_json({"fields": list(values), "ordinals": ordinals}) for values, ordinals in sorted(groups.items()))
    return ledger, relation, summary


def _bounded_bytes(chunks, limit):
    result, size = [], 0
    for block in chunks:
        size += len(block)
        _require(size <= limit, "LIMIT_REFUSED")
        result.append(block)
    return b"".join(result)


class _LiveContext:
    __slots__ = ("active", "held", "nonce", "profile", "seal", "source")

    def __init__(self, nonce, seal, source, held, profile):
        self.nonce, self.seal, self.source = nonce, seal, source
        self.held, self.profile, self.active = held, profile, True

    def __repr__(self):
        return "<LiveIdentityCapture private>"


def _live_frame(source, held, profile, execution, nonce):
    return {"nonce": nonce.hex(), "source_fd": source.stream.fileno(), "source_path": str(source.path),
            "source_identity": list(os.fstat(source.stream.fileno())[:3]) + list(source.identity),
            "profile_sha256": _sha(_json(profile.document(execution))),
            "payloads": {role: {"fd": value.stream.fileno(), "identity": list(_signature(os.fstat(value.stream.fileno()))),
                                "path": str(value.path), "sha256": value.digest, "bytes": value.size}
                         for role, value in held.items()}}


def _make_consumer(source, held, profile, execution, *, root, root_identity):
    """Bind one call, plus real FD/source/payload checks; no serialized authority.

    The ephemeral MAC and object identity are only call-association checks. Proof
    of byte closure also requires actual live FD/path reads and rederivation from
    the held source. This does not defend a compromised host/Python process.
    """
    secret, nonce = secrets.token_bytes(32), secrets.token_bytes(32)
    _require(_directory(root) == root_identity and all(value.path == root/role for role, value in held.items()), "CONTEXT_REFUSED")
    frame = _live_frame(source, held, profile, execution, nonce)
    seal = hmac.digest(secret, _json(frame), "sha256")
    context = _LiveContext(nonce, seal, source, held, profile)
    used = False

    def consume(candidate):
        nonlocal used
        _require(not used, "CONTEXT_REUSED")
        used = True
        _require(candidate is context and context.active and source.active, "CONTEXT_REFUSED")
        _require(_directory(root) == root_identity and all(value.path == root/role for role, value in held.items()), "CONTEXT_REFUSED")
        current = _live_frame(source, held, profile, execution, context.nonce)
        _require(hmac.compare_digest(context.seal, hmac.digest(secret, _json(current), "sha256"))
                 and current == frame, "CONTEXT_REFUSED")
        execution.require_unchanged()
        observed_after = source.recheck()
        source.stream.seek(0)
        fresh_source = source.stream.read(profile.receipt["bytes"] + 1)
        _require(len(fresh_source) == profile.receipt["bytes"] and _sha(fresh_source) == profile.receipt["sha256"], "SOURCE_REFUSED")
        rows, retained = _scan(fresh_source, profile)
        ledger, relation, summary = _projection(rows, profile)
        expected = {"input_descriptor.json": _json(profile.document(execution)),
                    "rows.jsonl": _bounded_bytes(ledger, profile.limits.ledger_bytes),
                    "relation.jsonl": _bounded_bytes(relation, profile.limits.relation_bytes)}
        _require(set(held) == set(expected), "CONTEXT_REFUSED")
        for role, raw in expected.items():
            _require(_read_held(held[role]) == raw, "PAYLOAD_DRIFT")
        source.recheck()
        execution.require_unchanged()
        summary["retained_field_utf8_bytes"] = retained
        descriptor = {"schema": "cxr_audit.identity_capture_result/1", "technical_scope": "capture_provenance_conservation_only",
                      "status": "TECHNICALLY_COMPLETE_NOT_ADMITTED", "mode": profile.mode,
                      "source_before_actual": source.before.copy(), "source_after_actual": observed_after,
                      "physical_profile_sha256": held["input_descriptor.json"].digest,
                      "code_binding": _code_binding(execution), "totals": summary,
                      "files": {role: {"bytes": value.size, "sha256": value.digest} for role, value in held.items()},
                      "scientific_admission": False, "authorizing_object_count": None,
                      "limits": _limits_record(profile.limits), "source_semantic_authority": "UNAVAILABLE"}
        return descriptor, summary

    return context, consume


def _fixture_rows(case):
    a = ("generated-s1", "generated-i1", "generated-p1", "train")
    rows = [a, a, ("generated-s2", "generated-i2", "generated-p2", "validation")]
    if case in ("unbound_many", "bound_multi"):
        rows.append(("generated-s1", "generated-i3", "generated-p1", "train"))
    elif case == "opaque_text":
        rows = [("001", " ../\u00e9/ ", " p\n\"q ", "null"),
                ("1", " ../e\u0301/ ", "", "NaN"), ("[]", "None", "\x00", "unknown")]
    elif case == "bound_patient_conflict":
        rows.append(("generated-s3", "generated-i3", "generated-p1", "test"))
    elif case == "bound_unknown_split":
        rows.append(("generated-s3", "generated-i3", "generated-p3", "PRIVATE_UNKNOWN_SPLIT"))
    return rows


def _fixture(source_root, case):
    rows = _fixture_rows(case)
    columns = (*SELECTED, "Unselected")
    text = io.StringIO(newline="")
    writer = csv.writer(text, dialect="excel", lineterminator="\n")
    writer.writerow(columns)
    writer.writerows([*values, "NEVER_RETAIN_OUTCOME_SENTINEL"] for values in rows)
    payload = text.getvalue().encode("utf-8", errors="strict")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("fixture.csv", date_time=(2020, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, payload)
    raw = buffer.getvalue()
    path = source_root/"master_table.csv.zip"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(source_root)
    receipt = {"schema": "cxr_audit.release_structure_source/1", "relative_path": path.name, "bytes": len(raw),
               "sha256": _sha(raw), "inventory_sha256": _sha(b"GENERATED_INVENTORY_NOT_AUTHORITY"), "zip_member": None}
    header_raw = payload.split(b"\n", 1)[0] + b"\n"
    header = {"sha256": _sha(header_raw), "columns": list(columns), "encoding": "utf-8", "bom": False,
              "terminator": "LF", "dialect": "excel_comma_doublequote", "bytes": len(header_raw)}
    profile = _Profile("synthetic_fixture", receipt, _sha(_json(receipt)), header,
                       _sha(b"fixture.csv"), len(payload), len(rows), LIMITS, case.startswith("bound_"))
    return path, profile


def _public_view(profile, summary, source_before, source_after, execution):
    count_names = ("logical_records", "raw_relation_tuples", "relation_ordinal_references", "resolved_record_ordinals",
                   "unresolved_record_ordinals", "retained_field_utf8_bytes")
    _require(all(type(summary[name]) is int and summary[name] >= 0 for name in count_names), "CONSERVATION_REFUSED")
    _require(profile.mode in MODES and type(execution.code_commit) is str
             and re.fullmatch(r"[a-f0-9]{40}", execution.code_commit), "CODE_REFUSED")
    _require(summary["logical_records"] <= profile.limits.records
             and summary["raw_relation_tuples"] <= min(summary["logical_records"], profile.limits.relation_edges)
             and summary["logical_records"] == summary["relation_ordinal_references"] <= profile.limits.ordinal_references
             and summary["resolved_record_ordinals"] + summary["unresolved_record_ordinals"] == summary["logical_records"]
             and summary["retained_field_utf8_bytes"] <= profile.limits.retained_field_utf8_bytes, "CONSERVATION_REFUSED")
    _require(summary["semantic_domains"] in {"UNBOUND", "SIMULATED_FIXTURE_ONLY"}
             and summary["legacy_compatibility"] in {"UNBOUND", "LEGACY_BOUND_CONTRADICTION_REFUSED",
                 "LEGACY_TRAINING_INDEX_CARDINALITY_UNSUPPORTED", "LEGACY_TRAINING_INDEX_COMPATIBLE_NOT_ADMITTED",
                 "LEGACY_TRAINING_INDEX_REFUSED"}, "PROFILE_REFUSED")
    result = {"schema": "cxr_audit.identity_capture_public/1", "stage": "S01", "mode": profile.mode,
              "status": "IDENTITY_CAPTURE_VERIFIED_NOT_ADMITTED", "technical_capture_verified": True,
              "totals": {name: summary[name] for name in count_names}, "code_commit": execution.code_commit,
              "semantic_domains": summary["semantic_domains"], "legacy_compatibility": summary["legacy_compatibility"],
              "accepted": False, "scientific_admission": False, "read_authorized": False,
              "upload_authorized": False, "authorizing_object_count": "UNAVAILABLE", "real_input_acceptance": "HELD",
              "source_attribution": "GENERATED_NOT_SOURCE_AUTHORITY" if profile.mode == "synthetic_fixture" else "SOURCE_BYTE_PIN_ONLY_SEMANTICS_UNBOUND",
              "limits": _limits_record(profile.limits)}
    if profile.mode == "local_metadata":
        _require(source_before == source_after == {"bytes": 590517, "sha256": ACTUAL_SOURCE_PIN}, "SOURCE_REFUSED")
        result["source"] = {"bytes_before": source_before["bytes"], "sha256_before": source_before["sha256"],
                            "bytes_after": source_after["bytes"], "sha256_after": source_after["sha256"], "header_sha256": ACTUAL_HEADER_PIN}
    return result


def _publish(root, identity, held, *, name="descriptor.json"):
    _require(_directory(root) == identity, "DIRECTORY_DRIFT")
    _read_held(held)
    final = root/name
    os.link(held.path, final, follow_symlinks=False)
    fsync_dir(root)
    after = _signature(os.fstat(held.stream.fileno()))
    _require(_directory(root) == identity and after == _signature(final.lstat()) == _signature(held.path.lstat())
             and after[3] == 2 and after[:3] == held.identity[:3] and after[4:6] == held.identity[4:6], "PAYLOAD_DRIFT")
    held.identity = after
    _read_held(held, links=2)


def inspect_identity_projection(*, mode, private_out, out, code_execution, case=None,
                                source_receipt=None, source_receipt_sha256=None, data_root=None):
    """Publish a fixed public view and retain all selected values privately.

    No call on original bytes is permitted until this exact code and contract are
    approved/merged. There is no actual semantic binding or admission route here.
    """
    _require(type(mode) is str and mode in MODES, "MODE_REFUSED")
    _require(isinstance(code_execution, CodeExecution) and code_execution.stage == "S01"
             and type(code_execution.run_id) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", code_execution.run_id)
             and type(code_execution.code_commit) is str and re.fullmatch(r"[a-f0-9]{40}", code_execution.code_commit), "CODE_REFUSED")
    if mode == "synthetic_fixture":
        _require(type(case) is str and case in FIXTURE_CASES and source_receipt is None
                 and source_receipt_sha256 is None and data_root is None, "OPTIONS_REFUSED")
    else:
        _require(case is None and source_receipt is not None and data_root is not None
                 and type(source_receipt_sha256) is str and source_receipt_sha256 == ACTUAL_RECEIPT_PIN, "PROFILE_REFUSED")
    private, public, private_owned, public_owned = None, None, False, False
    private_identity = public_identity = None
    context = source = None
    try:
        private, public = _new_root(private_out, private=True), _new_root(out, private=False)
        source_root = _new_root(private.with_name(private.name + ".source"), private=True) if mode == "synthetic_fixture" else _safe_chain(data_root, directory=True)
        _disjoint(private, public, source_root)
        code_execution.require_unchanged()
        profile = None
        if mode == "local_metadata":
            metadata = _safe_chain(source_receipt)
            info = metadata.lstat()
            _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 65_536, "PROFILE_REFUSED")
            profile = _actual_profile(transport._load_metadata(metadata, ACTUAL_RECEIPT_PIN))
        with ExitStack() as stack:
            private.mkdir(mode=0o700)
            private_owned, private_identity = True, _directory(private)
            fsync_dir(private.parent)
            public.mkdir(mode=0o700)
            public_owned, public_identity = True, _directory(public)
            fsync_dir(public.parent)
            _write_held(private, private_identity, "pending.json", [_json({"status": "INCOMPLETE_IDENTITY_CAPTURE_ATTEMPT"})], LIMITS.journal_bytes, stack)
            if mode == "synthetic_fixture":
                source_root.mkdir(mode=0o700)
                fsync_dir(source_root.parent)
                path, profile = _fixture(source_root, case)
            else:
                path = _safe_chain(source_root/profile.receipt["relative_path"])
            profile.limits.validate()
            _require(type(profile.expected_records) is int and 0 <= profile.expected_records <= profile.limits.records, "PROFILE_REFUSED")
            with transport.capture_source(path, profile.receipt, readonly=mode == "local_metadata",
                                          code_check=code_execution.require_unchanged) as source:
                rows, retained = _scan(source.raw, profile)
                ledger, relation, summary = _projection(rows, profile)
                held = {"input_descriptor.json": _write_held(private, private_identity, "input_descriptor.json", [_json(profile.document(code_execution))], profile.limits.descriptor_bytes, stack),
                        "rows.jsonl": _write_held(private, private_identity, "rows.jsonl", ledger, profile.limits.ledger_bytes, stack),
                        "relation.jsonl": _write_held(private, private_identity, "relation.jsonl", relation, profile.limits.relation_bytes, stack)}
                context, consume = _make_consumer(source, held, profile, code_execution, root=private, root_identity=private_identity)
                descriptor, verified_summary = consume(context)
                _require(verified_summary["retained_field_utf8_bytes"] == retained
                         and verified_summary["logical_records"] == summary["logical_records"], "CONSERVATION_REFUSED")
                result_file = _write_held(private, private_identity, "descriptor.json.pending", [_json(descriptor)], profile.limits.descriptor_bytes, stack)
                source.recheck()
                code_execution.require_unchanged()
                _publish(private, private_identity, result_file)
                actual_before = source.before.copy()
            # The source finally-check has completed. Only approved source/header
            # metadata and fixed totals/status codes may now leave this call.
            _require(actual_before == source.after, "SOURCE_REFUSED")
            result = _public_view(profile, verified_summary, actual_before, source.after, code_execution)
            public_file = _write_held(public, public_identity, "report.json.pending", [_json(result)], profile.limits.public_report_bytes, stack)
            _publish(public, public_identity, public_file, name="report.json")
            code_execution.require_unchanged()
            return result
    except Exception as error:  # noqa: BLE001 - never expose private values/native text
        reason = error.reason if isinstance(error, ProjectionError) else "PRIVATE_OPERATION_REFUSED"
        if private_owned:
            try:
                diagnostic = {"status": "INCOMPLETE_REFUSED", "reason": reason,
                              "private_exception_type": type(error).__name__}
                if source is not None:
                    diagnostic.update(source_before_actual=source.before, source_after_actual=source.after)
                with ExitStack() as failure_stack:
                    _write_held(private, private_identity, "failure.json", [_json(diagnostic)], LIMITS.private_failure_bytes, failure_stack)
            except Exception:  # noqa: BLE001, S110 - diagnostic failure must not reveal a private path
                pass
        if public_owned:
            try:
                with ExitStack() as failure_stack:
                    _write_held(public, public_identity, "failure.json", [_json({"status": "INCOMPLETE_REFUSED", "reason": "PROJECTION_"+reason})], LIMITS.public_report_bytes, failure_stack)
            except Exception:  # noqa: BLE001, S110 - no secondary native diagnostic egress
                pass
        raise ProjectionError(reason) from None
    finally:
        if context is not None:
            context.active = False
