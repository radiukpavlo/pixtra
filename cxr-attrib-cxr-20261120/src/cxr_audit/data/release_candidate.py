"""Internally constructed generated release candidates; no actual data endpoint.

Classes, hashes, path names and mode flags confer no source or caller authority.
Only the current producer owns its fixture inputs and single-use live closure.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
import zipfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from cxr_audit.data import identity_projection as projection
from cxr_audit.data import release_contract as kernel
from cxr_audit.data import release_structure as transport
from cxr_audit.provenance.stage_start import CodeExecution

ORIGIN = "synthetic_fixture"
CASES = ("complete_three_strata", "unbound_semantics", "declared_multi_image", "ambiguous_join")
MAX_MASTER = MAX_ANNOTATIONS = 64
MAX_FINDINGS = 256
MAX_TOKENS = 1024
MAX_EDGES = 4096
ARCHIVE_BYTES = MEMBER_BYTES = ANNOTATION_BYTES = 1_048_576
DOCUMENT_BYTES = STRATA_BYTES = 65_536
LEDGER_BYTES = RELATION_BYTES = 262_144
CANDIDATE_BYTES = 4_194_304
PUBLIC_BYTES = 8192
FAILURE_BYTES = 4096
PRIVATE_FAILURE_BYTES = 16_384
SENTENCE = "INVENTED FIXTURE: explicit absence of scoliosis."
LABEL, CATEGORY = "scoliosis", "Scoliosis"
NORMATIVE_ROOT = "contracts/source_taxonomy/padchest_gr/arxiv_2411.05085v1"
REFERENCES = {
    "table_a1": (f"{NORMATIVE_ROOT}/Table_A1.html", 44853, kernel.TABLE_PIN),
    "memberships": (f"{NORMATIVE_ROOT}/expected_memberships.json", 5195, kernel.MEMBERSHIP_PIN),
    "split_policy": ("configs/splits.yaml", 1080, kernel.SPLIT_POLICY_PIN),
}
REASONS = frozenset({"B_MODE_REFUSED", "B_OPTIONS_REFUSED", "B_CASE_REFUSED", "B_PLATFORM_REFUSED",
    "B_CODE_REFUSED", "B_PATH_REFUSED", "B_OUTPUT_EXISTS", "B_CAPTURE_REFUSED", "B_PAYLOAD_REFUSED",
    "B_CONTEXT_REFUSED", "B_CONTEXT_REUSED", "B_KERNEL_REFUSED", "B_CONSERVATION_REFUSED",
    "B_LIMIT_REFUSED", "B_PUBLICATION_REFUSED", "B_PRIVATE_OPERATION_REFUSED"})
EXTRA_CAPS = {"annotations.jsonl": ANNOTATION_BYTES, "contract.json": DOCUMENT_BYTES, "strata.json": STRATA_BYTES}
LIMITS = projection.ProjectionLimits(archive_bytes=ARCHIVE_BYTES, member_bytes=MEMBER_BYTES,
    field_characters=1024, field_utf8_bytes=1024, record_characters=8192, record_utf8_bytes=16384,
    records=MAX_MASTER, relation_edges=MAX_MASTER, ordinal_references=MAX_MASTER,
    ledger_bytes=LEDGER_BYTES, relation_bytes=RELATION_BYTES, public_report_bytes=PUBLIC_BYTES)


class GeneratedReleaseError(PermissionError):
    """Only literal reviewed reasons cross the producer boundary."""

    def __init__(self, reason):
        self.reason = reason if type(reason) is str and reason in REASONS else "B_PRIVATE_OPERATION_REFUSED"
        super().__init__(self.reason)


def _require(condition, reason):
    if not condition:
        raise GeneratedReleaseError(reason)


def _selection(mode, case):
    _require(type(mode) is str and mode == ORIGIN, "B_MODE_REFUSED")
    _require(type(case) is str and case in CASES, "B_CASE_REFUSED")


def _check_code(execution):
    # Use the actual class method, not a duck-typed/instance-shadowed callback.
    try:
        CodeExecution.require_unchanged(execution)
    except Exception:  # noqa: BLE001 - code/native exception text is not public
        raise GeneratedReleaseError("B_CODE_REFUSED") from None


def _execution(execution):
    _require(type(execution) is CodeExecution, "B_CODE_REFUSED")
    _require(set(vars(execution)) == {"stage", "run_id", "code_commit", "started_utc"}, "B_CODE_REFUSED")
    _require(type(execution.stage) is str and execution.stage == "S01"
             and type(execution.run_id) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", execution.run_id)
             and type(execution.code_commit) is str and re.fullmatch(r"[a-f0-9]{40}", execution.code_commit)
             and type(execution.started_utc) is str and len(execution.started_utc) <= 64, "B_CODE_REFUSED")
    _check_code(execution)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(value, limit):
    raw = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for chunk in encoder.iterencode(value):
        block = chunk.encode("utf-8", errors="strict")
        _require(len(raw) + len(block) + 1 <= limit, "B_LIMIT_REFUSED")
        raw.extend(block)
    raw.extend(b"\n")
    return bytes(raw)


def _concat(chunks, limit):
    result = bytearray()
    for block in chunks:
        _require(len(result) + len(block) <= limit, "B_LIMIT_REFUSED")
        result.extend(block)
    return bytes(result)


class _ArchiveBuffer(io.BytesIO):
    def write(self, block):
        _require(self.tell() + len(block) <= ARCHIVE_BYTES, "B_LIMIT_REFUSED")
        return super().write(block)


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result, "B_PAYLOAD_REFUSED")
        result[key] = value
    return result


def _nonfinite(_):
    raise GeneratedReleaseError("B_PAYLOAD_REFUSED")


def _decode(raw, limit):
    _require(type(raw) is bytes and len(raw) <= limit, "B_LIMIT_REFUSED")
    try:
        text = raw.decode("utf-8", errors="strict")
        depth, quoted, escaped = 0, False, False
        for character in text:
            if quoted:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    quoted = False
            elif character == '"':
                quoted = True
            elif character in "[{":
                depth += 1
                _require(depth <= 8, "B_LIMIT_REFUSED")
            elif character in "]}":
                depth -= 1
                _require(depth >= 0, "B_PAYLOAD_REFUSED")
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_nonfinite)
    except (UnicodeError, ValueError, TypeError, RecursionError):
        raise GeneratedReleaseError("B_PAYLOAD_REFUSED") from None


def _normative():
    root = Path(__file__).resolve().parents[3]
    result = {}
    for role, (relative, size, digest) in REFERENCES.items():
        path = projection._safe_chain(root / relative)
        before = path.lstat()
        _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size == size <= 65536,
                 "B_PAYLOAD_REFUSED")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            raw = stream.read(size + 1)
            _require(len(raw) == size and _sha(raw) == digest
                     and projection._signature(before) == projection._signature(os.fstat(stream.fileno()))
                     == projection._signature(path.lstat()), "B_PAYLOAD_REFUSED")
        result[role] = raw
    return result


def _master(ordinal, study, image, patient, split):
    return {"ordinal": ordinal, "study": study, "image": image, "patient": patient, "split": split}


def _annotation(ordinal, study, image):
    evidence = "released_e2l" if ordinal in (0, 2) else "reviewed"
    sentence = SENTENCE if ordinal in (0, 1) else "INVENTED FIXTURE: another explicit observation."
    return {"ordinal": ordinal, "study": study, "image": image, "findings_complete": True, "normal_syntax": False,
            "findings": [{"assertion": ordinal > 2, "evidence": evidence, "sentence": sentence,
                          "tokens": [{"label": LABEL, "category": CATEGORY}]}]}


@dataclass(frozen=True, repr=False)
class _Recipe:
    archive: bytes
    profile: object
    extras: dict

    def __repr__(self):
        return "<GeneratedReleaseRecipe private>"


def _recipe(case, references):
    public = _decode(references["memberships"], DOCUMENT_BYTES)
    categories = {row["source_category"]: row["finding_labels"] for row in public["positive_categories"]}
    records = [_master(0, "generated-train-study", "generated-train-image", "generated-train-patient", "fixture-train"),
               _master(1, "generated-train-study", "generated-train-image", "generated-train-patient", "fixture-train")]
    annotations = [_annotation(0, "generated-train-study", "generated-train-image")]
    labels = {}
    for stratum, vector in (("positive", [1, 0, None]), ("negative", [0, 0]), ("indeterminate", [0, None])):
        for number in range(3):
            patient = f"generated-{stratum}-{number}"
            study, image = "study-" + patient, "image-" + patient
            records.append(_master(len(records), study, image, patient, "fixture-validation"))
            annotations.append(_annotation(len(annotations), study, image))
            labels[patient] = list(vector)
    records.append(_master(len(records), "generated-test-study", "generated-test-image", "generated-test-patient", "fixture-test"))
    annotations.append(_annotation(len(annotations), "generated-test-study", "generated-test-image"))
    if case == "declared_multi_image":
        records.append(_master(len(records), "generated-train-study", "generated-second-image", "generated-train-patient", "fixture-train"))
        annotations.append(_annotation(len(annotations), "generated-train-study", "generated-second-image"))
    elif case == "ambiguous_join":
        annotations.append(_annotation(len(annotations), "generated-train-study", "generated-train-image"))
    document = {"schema": "cxr_audit.generated_release_contract/1", "scope": "generated_only",
        "identifier_domain": "exact_nonempty_utf8_text",
        "split_mapping": [{"source": "fixture-" + name, "target": name} for name in ("train", "validation", "test")],
        "study_image_cardinality": "one_to_many" if case == "declared_multi_image" else "one_to_one",
        "join_cardinality": "many_master_to_one_annotation", "assertion_encoding": "boolean_present_absent",
        "evidence_encoding": "reviewed_or_released_e2l",
        "release_label_inventory": sorted({value for values in categories.values() for value in values}),
        "release_inventory_complete": True,
        "heads": [{"id": "fixture_core", "kind": "core", "source_category": None, "tokens": [LABEL]},
                  {"id": "fixture_spine", "kind": "category", "source_category": CATEGORY, "tokens": list(categories[CATEGORY])},
                  {"id": "fixture_heart", "kind": "category", "source_category": "Cardiomegaly", "tokens": list(categories["Cardiomegaly"])}],
        "negative_whitelist": [{"sentence": SENTENCE, "labels": [LABEL]}], "normal_eligibility": "UNBOUND",
        "primary_policy": "tiered_negatives_v3", "sensitivity_policy": "whitelist_only"}
    if case == "unbound_semantics":
        for name in ("identifier_domain", "split_mapping", "study_image_cardinality", "join_cardinality",
                     "assertion_encoding", "evidence_encoding", "release_label_inventory", "release_inventory_complete"):
            document[name] = None
    _model_limits(records, annotations)
    spec = kernel.validate_contract(document, expected_origin=ORIGIN, **references)
    text = io.StringIO(newline="")
    writer = csv.writer(text, dialect="excel", lineterminator="\n")
    columns = (*projection.SELECTED, "Unselected")
    writer.writerow(columns)
    writer.writerows([*(row[name] for name in kernel.IDENTITY_FIELDS), "NEVER_RETAIN_GENERATED_OUTCOME_CANARY"] for row in records)
    payload = text.getvalue().encode("utf-8", errors="strict")
    _require(len(payload) <= MEMBER_BYTES, "B_LIMIT_REFUSED")
    buffer = _ArchiveBuffer()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("generated.csv", date_time=(2020, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, payload)
    raw = buffer.getvalue()
    _require(len(raw) <= ARCHIVE_BYTES, "B_LIMIT_REFUSED")
    header_raw = payload.split(b"\n", 1)[0] + b"\n"
    header = {"sha256": _sha(header_raw), "columns": list(columns), "encoding": "utf-8", "bom": False,
              "terminator": "LF", "dialect": "excel_comma_doublequote", "bytes": len(header_raw)}
    receipt = {"schema": "cxr_audit.release_structure_source/1", "relative_path": "generated.zip", "bytes": len(raw),
               "sha256": _sha(raw), "inventory_sha256": _sha(b"GENERATED_NOT_AUTHORITY"), "zip_member": "generated.csv"}
    profile = projection._Profile(ORIGIN, receipt, _sha(_encode(receipt, DOCUMENT_BYTES)), header,
        _sha(b"generated.csv"), len(payload), len(records), LIMITS, False)
    annotation_raw = _concat((_encode(row, DOCUMENT_BYTES) for row in annotations), ANNOTATION_BYTES)
    return _Recipe(raw, profile, {"annotations.jsonl": annotation_raw,
                                "contract.json": spec.document, "strata.json": _encode(labels, STRATA_BYTES)})


def _model_limits(records, annotations):
    _require(type(records) is list and 0 < len(records) <= MAX_MASTER
             and type(annotations) is list and len(annotations) <= MAX_ANNOTATIONS, "B_LIMIT_REFUSED")
    findings, tokens = 0, 0
    for item in annotations:
        _require(type(item) is dict and type(item.get("findings")) is list, "B_PAYLOAD_REFUSED")
        findings += len(item["findings"])
        _require(findings <= MAX_FINDINGS, "B_LIMIT_REFUSED")
        for finding in item["findings"]:
            _require(type(finding) is dict and type(finding.get("tokens")) is list, "B_PAYLOAD_REFUSED")
            tokens += len(finding["tokens"])
            _require(tokens <= MAX_TOKENS, "B_LIMIT_REFUSED")
    _require(len(records) * len(annotations) <= MAX_EDGES, "B_LIMIT_REFUSED")


def _sync_owned_directory(path, identity):
    try:
        _require(projection._directory(path) == identity, "B_PUBLICATION_REFUSED")
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            observed = os.fstat(fd)
            _require(stat.S_ISDIR(observed.st_mode) and (observed.st_dev, observed.st_ino) == identity,
                     "B_PUBLICATION_REFUSED")
            os.fsync(fd)
            _require(projection._directory(path) == identity, "B_PUBLICATION_REFUSED")
        finally:
            os.close(fd)
    except Exception:  # noqa: BLE001 - no native path/flush text
        raise GeneratedReleaseError("B_PUBLICATION_REFUSED") from None


def _own_root(path, owned):
    parent_identity = projection._directory(path.parent)
    path.mkdir(mode=0o700)
    owned[path] = None  # Ownership starts only after successful exclusive mkdir.
    identity = projection._directory(path)
    owned[path] = identity
    _sync_owned_directory(path.parent, parent_identity)
    _sync_owned_directory(path, identity)
    return identity


def _write(root, identity, name, raw, cap, stack):
    _require(type(raw) is bytes and len(raw) <= cap, "B_LIMIT_REFUSED")
    held = projection._write_held(root, identity, name, [raw], cap, stack)
    _sync_owned_directory(root, identity)
    _require(projection._read_held(held) == raw, "B_PAYLOAD_REFUSED")
    return held


def _bind_extras(held, recipe, root, identity):
    _require(projection._directory(root) == identity and set(held) == set(EXTRA_CAPS) == set(recipe.extras),
             "B_CONTEXT_REFUSED")
    bindings = {}
    for name, cap in EXTRA_CAPS.items():
        value = held[name]
        _require(value.path == root / name and value.role == name and type(value.limit) is int
                 and value.limit == cap and type(value.size) is int and 0 <= value.size <= cap, "B_CONTEXT_REFUSED")
        _require(projection._read_held(value) == recipe.extras[name], "B_PAYLOAD_REFUSED")
        bindings[name] = (value, value.stream, value.stream.fileno(), value.identity, value.path, value.size, value.digest)
    return bindings


def _extra_bytes(held, recipe, bindings):
    _require(set(held) == set(EXTRA_CAPS) == set(recipe.extras), "B_CONTEXT_REFUSED")
    result = {}
    for name, cap in EXTRA_CAPS.items():
        value = held[name]
        bound = bindings[name]
        _require(value is bound[0] and value.stream is bound[1] and not value.stream.closed
                 and value.stream.fileno() == bound[2]
                 and (value.identity, value.path, value.size, value.digest) == bound[3:], "B_CONTEXT_REFUSED")
        _require(type(value.limit) is int and value.limit == cap
                 and type(value.size) is int and 0 <= value.size <= cap, "B_LIMIT_REFUSED")
        raw = projection._read_held(value)
        _require(raw == recipe.extras[name], "B_PAYLOAD_REFUSED")
        result[name] = raw
    return result


def _source_rows(source, profile):
    source.recheck()
    source.stream.seek(0)
    raw = source.stream.read(profile.receipt["bytes"] + 1)
    _require(len(raw) == profile.receipt["bytes"] and _sha(raw) == profile.receipt["sha256"], "B_CAPTURE_REFUSED")
    rows, _ = projection._scan(raw, profile)
    source.recheck()
    return [dict(zip(("ordinal", *kernel.IDENTITY_FIELDS), (ordinal, *values), strict=True))
            for ordinal, values in enumerate(rows)]


def _models(raw):
    annotation_raw = raw["annotations.jsonl"]
    _require(annotation_raw.endswith(b"\n") and annotation_raw.count(b"\n") <= MAX_ANNOTATIONS, "B_LIMIT_REFUSED")
    annotations = [_decode(line, DOCUMENT_BYTES) for line in annotation_raw[:-1].split(b"\n")]
    return annotations, _decode(raw["contract.json"], DOCUMENT_BYTES), _decode(raw["strata.json"], STRATA_BYTES)


def _check_candidate(candidate, records, annotations, spec):
    _require(type(candidate) is kernel.ReleaseCandidate and type(candidate.complete) is bool
             and candidate.accepted is candidate.scientific_admission is candidate.source_authenticated is False
             and candidate.real_input_acceptance == "HELD" and candidate.authorizing_object_count is None
             and candidate.normal_route == "UNBOUND_NO_SYNTAX_INFERENCE", "B_CONSERVATION_REFUSED")
    domains, findings = candidate.domains, candidate.findings
    _require(len(domains.rows) == len(records) and tuple(row.ordinal for row in domains.rows) == tuple(range(len(records)))
             and sorted(i for row in domains.relations for i in row.ordinals) == list(range(len(records)))
             and tuple(row.ordinal for row in findings.annotations) == tuple(range(len(annotations)))
             and len(findings.findings) == sum(len(item["findings"]) for item in annotations)
             and len(findings.tokens) == sum(len(finding["tokens"]) for item in annotations for finding in item["findings"])
             and len(candidate.join_edges) <= MAX_EDGES
             and candidate.selected_heads == tuple(head.id for head in spec.heads), "B_CONSERVATION_REFUSED")


def _make_consumer(source, identity_held, extra_held, bindings, recipe, references, execution, root, identity):
    context, verify = projection._make_consumer(source, identity_held, recipe.profile, execution,
                                               root=root, root_identity=identity)

    def consume(candidate):
        try:
            # The unchanged closure is first: a rejected first attempt consumes it.
            verify(candidate)
            _check_code(execution)
            records = _source_rows(source, recipe.profile)
            raw = _extra_bytes(extra_held, recipe, bindings)
            annotations, document, labels = _models(raw)
            _model_limits(records, annotations)
            spec = kernel.validate_contract(document, expected_origin=ORIGIN, **references)
            result = kernel.reconcile_candidate(records, annotations, expected_origin=ORIGIN,
                                                contract=spec, validation_labels=labels)
            _check_candidate(result, records, annotations, spec)
            _extra_bytes(extra_held, recipe, bindings)
            return result
        finally:
            try:
                source.recheck()
            finally:
                _check_code(execution)

    return context, consume


def _private_value(value):
    domains, findings = value.domains, value.findings
    return {"schema": "cxr_audit.generated_release_private/1", "status": "GENERATED_TECHNICAL_RECORD_NOT_ADMITTED",
        "complete": value.complete, "withheld_reasons": value.withheld_reasons,
        "master_rows": [{"ordinal": row.ordinal, "fields": row.fields, "present": row.present,
                         "canonical_split": row.canonical_split, "disposition": row.disposition} for row in domains.rows],
        "relations": [{"fields": row.fields, "present": row.present, "ordinals": row.ordinals} for row in domains.relations],
        "index": [{"study": row.study, "image": row.image, "patient": row.patient, "split": row.split,
                   "ordinals": row.ordinals} for row in domains.index],
        "validation_strata": domains.validation_strata, "validation_subroles": domains.validation_subroles,
        "domain_diagnostics": domains.diagnostics, "domain_withheld_reasons": domains.withheld_reasons,
        "legacy_compatibility": domains.legacy_compatibility,
        "annotations": [{"ordinal": row.ordinal, "study": row.study, "image": row.image,
                         "findings_complete": row.findings_complete, "normal_syntax": row.normal_syntax,
                         "disposition": row.disposition} for row in findings.annotations],
        "findings": [{"annotation_ordinal": row.annotation_ordinal, "finding_ordinal": row.finding_ordinal,
                      "assertion": row.assertion, "evidence": row.evidence, "sentence": row.sentence,
                      "disposition": row.disposition} for row in findings.findings],
        "tokens": [{"annotation_ordinal": row.annotation_ordinal, "finding_ordinal": row.finding_ordinal,
                    "token_ordinal": row.token_ordinal, "label": row.label, "category": row.category,
                    "disposition": row.disposition} for row in findings.tokens],
        "primary_released_e2l_occurrences": findings.primary_released_e2l_occurrences,
        "whitelist_negative_occurrences": findings.whitelist_negative_occurrences,
        "finding_diagnostics": findings.diagnostics, "finding_withheld_reasons": findings.withheld_reasons,
        "join_edges": value.join_edges, "master_join": value.master_join, "annotation_join": value.annotation_join,
        "selected_heads": value.selected_heads, "head_coverage": value.head_coverage,
        "contract_binding": domains.contract_binding, "primary_policy": value.primary_policy,
        "sensitivity_policy": value.sensitivity_policy, "normal_route": value.normal_route,
        "accepted": False, "scientific_admission": False, "source_authenticated": False,
        "real_input_acceptance": "HELD", "authorizing_object_count": None}


def _public_view(candidate, execution, case):
    domains, findings = candidate.domains, candidate.findings
    totals = {"master_ordinals": len(domains.rows), "raw_identity_relations": len(domains.relations),
        "relation_ordinal_references": domains.relation_ordinal_references,
        "annotation_objects": len(findings.annotations), "findings": len(findings.findings),
        "token_occurrences": len(findings.tokens), "join_edges": len(candidate.join_edges),
        "selected_heads": len(candidate.selected_heads),
        "unresolved_master_ordinals": sum(row.disposition != "CONTRACT_SHAPE_CONFORMING" for row in domains.rows),
        "unresolved_annotation_objects": sum(row.disposition != "CONTRACT_SHAPE_CONFORMING" for row in findings.annotations),
        "unresolved_token_occurrences": sum(row.disposition != "CONTRACT_SHAPE_CONFORMING" for row in findings.tokens)}
    caps = {"master_ordinals": MAX_MASTER, "raw_identity_relations": MAX_MASTER,
        "relation_ordinal_references": MAX_MASTER, "annotation_objects": MAX_ANNOTATIONS,
        "findings": MAX_FINDINGS, "token_occurrences": MAX_TOKENS, "join_edges": MAX_EDGES,
        "selected_heads": kernel.MAX_HEADS, "unresolved_master_ordinals": MAX_MASTER,
        "unresolved_annotation_objects": MAX_ANNOTATIONS, "unresolved_token_occurrences": MAX_TOKENS}
    _require(all(type(value) is int and 0 <= value <= caps[name] for name, value in totals.items()), "B_CONSERVATION_REFUSED")
    return {"schema": "cxr_audit.generated_release_facade_public/1", "stage": "S01", "mode": ORIGIN, "case": case,
        "status": "GENERATED_CANDIDATE_COMPLETE_NOT_ADMITTED" if candidate.complete else "GENERATED_CANDIDATE_WITHHELD_NOT_ADMITTED",
        "attribution": "INTERNALLY_CONSTRUCTED_FIXTURE_NOT_SOURCE_AUTHORITY", "code_commit": execution.code_commit,
        "candidate_complete": candidate.complete, "totals": totals, "accepted": False, "scientific_admission": False,
        "source_authenticated": False, "read_authorized": False, "upload_authorized": False,
        "real_input_acceptance": "HELD", "authorizing_object_count": "UNAVAILABLE",
        "normal_route": "UNBOUND_NO_SYNTAX_INFERENCE"}


def _publish(root, identity, held, name):
    try:
        projection._publish(root, identity, held, name=name)
        _sync_owned_directory(root, identity)
    except Exception:  # noqa: BLE001 - retain any ambiguous link without exposing native text
        raise GeneratedReleaseError("B_PUBLICATION_REFUSED") from None


def _reason(error):
    if type(error) is GeneratedReleaseError:
        return error.reason
    if isinstance(error, kernel.KernelError):
        return "B_KERNEL_REFUSED"
    if isinstance(error, transport.ReleaseStructureError):
        return "B_CAPTURE_REFUSED"
    if type(error) is projection.ProjectionError:
        reason = error.reason
        mapping = {"CONTEXT_REUSED": "B_CONTEXT_REUSED", "CONTEXT_REFUSED": "B_CONTEXT_REFUSED",
            "PATH_REFUSED": "B_PATH_REFUSED", "OUTPUT_EXISTS": "B_OUTPUT_EXISTS", "CODE_REFUSED": "B_CODE_REFUSED",
            "SOURCE_REFUSED": "B_CAPTURE_REFUSED", "PAYLOAD_DRIFT": "B_PAYLOAD_REFUSED",
            "LIMIT_REFUSED": "B_LIMIT_REFUSED", "CONSERVATION_REFUSED": "B_CONSERVATION_REFUSED"}
        return mapping.get(reason, "B_PRIVATE_OPERATION_REFUSED") if type(reason) is str else "B_PRIVATE_OPERATION_REFUSED"
    return "B_PRIVATE_OPERATION_REFUSED"


def _failure(owned, private, public, reason, phase):
    for root in (private, public):
        identity = owned.get(root)
        if identity is None:
            continue
        try:
            record = {"schema": "cxr_audit.generated_release_facade_failure/1", "stage": "S01",
                      "status": "INCOMPLETE_REFUSED", "reason": reason}
            if root == private:
                record["private_phase"] = phase
            cap = PRIVATE_FAILURE_BYTES if root == private else FAILURE_BYTES
            with ExitStack() as stack:
                _write(root, identity, "failure.json", _encode(record, cap), cap, stack)
        except Exception:  # noqa: BLE001, S110 - diagnostic failure never releases a hold or exports text
            pass


def inspect_release_candidate(*, mode, case, private_out, out, code_execution):
    """Construct all inputs internally; return only a fixed generated public view."""
    _selection(mode, case)  # Must precede even inspection of code/path objects.
    _require(sys.platform == "linux", "B_PLATFORM_REFUSED")
    _execution(code_execution)
    owned, private, public, context = {}, None, None, None
    phase = "preflight"
    try:
        private = projection._new_root(private_out, private=True)
        public = projection._new_root(out, private=False)
        source_root = projection._new_root(private.with_name(private.name + ".source"), private=True)
        projection._disjoint(private, public, source_root)
        references = _normative()
        recipe = _recipe(case, references)  # Canonical expectations fixed BEFORE any fixture file observation.
        _check_code(code_execution)
        with ExitStack() as stack:
            private_identity = _own_root(private, owned)
            public_identity = _own_root(public, owned)
            source_identity = _own_root(source_root, owned)
            _write(private, private_identity, "pending.json", _encode({"status": "INCOMPLETE_GENERATED_ATTEMPT"}, FAILURE_BYTES), FAILURE_BYTES, stack)
            _write(source_root, source_identity, "generated.zip", recipe.archive, ARCHIVE_BYTES, stack)
            extra = {name: _write(private, private_identity, name, recipe.extras[name], cap, stack)
                     for name, cap in EXTRA_CAPS.items()}
            bindings = _bind_extras(extra, recipe, private, private_identity)
            phase = "capture_and_consume"
            with transport.capture_source(source_root / "generated.zip", recipe.profile.receipt, readonly=False,
                                          code_check=lambda: _check_code(code_execution)) as source:
                rows, _ = projection._scan(source.raw, recipe.profile)
                ledger, relation, _ = projection._projection(rows, recipe.profile)
                identity_held = {
                    "input_descriptor.json": projection._write_held(private, private_identity, "input_descriptor.json",
                        [_encode(recipe.profile.document(code_execution), DOCUMENT_BYTES)], DOCUMENT_BYTES, stack),
                    "rows.jsonl": projection._write_held(private, private_identity, "rows.jsonl", ledger, LEDGER_BYTES, stack),
                    "relation.jsonl": projection._write_held(private, private_identity, "relation.jsonl", relation, RELATION_BYTES, stack)}
                _sync_owned_directory(private, private_identity)
                context, consume = _make_consumer(source, identity_held, extra, bindings, recipe, references,
                                                   code_execution, private, private_identity)
                candidate = consume(context)
                candidate_raw = _encode(_private_value(candidate), CANDIDATE_BYTES)
                candidate_file = _write(private, private_identity, "candidate.json.pending", candidate_raw, CANDIDATE_BYTES, stack)
            context.active = False
            _require(source.before == source.after == {"bytes": len(recipe.archive), "sha256": _sha(recipe.archive)}, "B_CAPTURE_REFUSED")
            _check_code(code_execution)
            phase = "private_publication"
            descriptor = {"schema": "cxr_audit.generated_release_descriptor/1", "status": "GENERATED_TECHNICAL_RECORD_NOT_ADMITTED",
                "mode": ORIGIN, "case": case, "code_commit": code_execution.code_commit,
                "source_before": source.before, "source_after": source.after,
                "files": {name: {"bytes": held.size, "sha256": held.digest} for name, held in {**identity_held, **extra}.items()},
                "candidate": {"bytes": candidate_file.size, "sha256": candidate_file.digest},
                "accepted": False, "scientific_admission": False, "source_authenticated": False,
                "real_input_acceptance": "HELD", "authorizing_object_count": None}
            descriptor_file = _write(private, private_identity, "descriptor.json.pending",
                _encode(descriptor, DOCUMENT_BYTES), DOCUMENT_BYTES, stack)
            _publish(private, private_identity, candidate_file, "candidate.json")
            _publish(private, private_identity, descriptor_file, "descriptor.json")
            report = _public_view(candidate, code_execution, case)
            report_file = _write(public, public_identity, "report.json.pending", _encode(report, PUBLIC_BYTES), PUBLIC_BYTES, stack)
            _extra_bytes(extra, recipe, bindings)
            for held in identity_held.values():
                projection._read_held(held)
            projection._read_held(candidate_file, links=2)
            projection._read_held(descriptor_file, links=2)
            _check_code(code_execution)
            _require(projection._directory(private) == private_identity, "B_PATH_REFUSED")
            phase = "public_publication"
            _publish(public, public_identity, report_file, "report.json")
            # No new source/code observation after the final public publish.
        # ExitStack has closed every payload descriptor before successful return.
        return report
    except Exception as error:  # noqa: BLE001 - bounded literal-code producer privacy boundary
        reason = _reason(error)
        _failure(owned, private, public, reason, phase)
        raise GeneratedReleaseError(reason) from None
    finally:
        if context is not None:
            context.active = False
