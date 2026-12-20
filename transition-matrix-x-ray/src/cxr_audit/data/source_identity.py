"""Generated S01 identity/split projection; no original reader or admission route.

The explicit fixture contract is a software expectation, not a measured release
binding. Repeated source rows are conserved; any unresolved identity withholds
the entire index. Private projected identities never enter the aggregate report.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from cxr_audit.data.split_policy import load_split_policy
from cxr_audit.data.splits import assign_validation_subroles
from cxr_audit.provenance.stage_start import CodeExecution
from cxr_audit.provenance.status import fsync_dir

FIXTURE_CASES = ("repeated_rows", "opaque_identity", "conflicting_identity", "missing_strata")
MAX_ROWS = 10_000
MAX_PAYLOAD_BYTES = 8_388_608
ROLES = ("study", "image", "patient", "official_split")
SPLITS = ("train", "validation", "test")
STRATA = ("positive", "negative", "indeterminate")


class IdentityError(PermissionError):
    """Fixed aggregate-only refusal, never source values or native error text."""


def _require(ok, reason):
    if not ok:
        raise IdentityError(reason)


def _json(value):
    try:
        return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                           separators=(",", ":")) + "\n").encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise IdentityError("IDENTITY_JSON_REFUSED") from None


def _sha(value):
    return hashlib.sha256(_json(value)).hexdigest()


def generated_contract():
    """Return a fresh explicit fixture binding, never aliases for real columns."""
    return {"schema": "cxr_audit.generated_identity_contract/1", "scope": "generated_only",
            "fields": dict(zip(ROLES, ("s", "i", "p", "partition"), strict=True)),
            "identifier_type": "exact_nonempty_utf8_string", "max_identifier_bytes": 1024,
            "string_normalization": "none", "official_split_vocabulary": list(SPLITS),
            "split_mapping": "identity_only", "study_image_cardinality": "one_to_one",
            "source_row_cardinality": "many_rows_per_identity_with_multiplicity",
            "index_order": "exact_unicode_tuple_study_image_patient_split",
            "unresolved_policy": "withhold_entire_index", "max_rows": MAX_ROWS}


def generated_provenance(rows, contract, validation_strata=None):
    """Bind generated buffers, field contract and optional strata, not authority.

    This is neither an archive receipt nor proof that a caller's data are synthetic.
    Operational callers are restricted to the internally generated fixture cases.
    """
    _require(type(rows) is list and 0 < len(rows) <= MAX_ROWS, "IDENTITY_ROW_LIMIT_REFUSED")
    raw = _json(rows)
    _require(len(raw) <= MAX_PAYLOAD_BYTES, "IDENTITY_PAYLOAD_LIMIT_REFUSED")
    return {"schema": "cxr_audit.generated_identity_provenance/1", "scope": "generated_only",
            "attribution": "SYNTHETIC_NOT_SOURCE_AUTHORITY", "source_rows": len(rows),
            "payload_sha256": hashlib.sha256(raw).hexdigest(), "payload_bytes": len(raw),
            "field_contract_sha256": _sha(contract), "validation_strata_sha256": _sha(validation_strata)}


@dataclass(frozen=True)
class IdentityRow:
    study_id: str
    image_id: str
    patient_id: str
    official_split: str
    source_rows: int

    def index_record(self):
        """Private legacy-index shape; no consumer admission is conferred."""
        return dict(zip(("StudyID", "ImageID", "PatientID", "split"),
                        (self.study_id, self.image_id, self.patient_id, self.official_split), strict=True))


@dataclass(frozen=True)
class IdentityProjection:
    index_rows: tuple[IdentityRow, ...]
    validation_subroles: tuple[tuple[str, str], ...]
    report: dict


def _row(row, fields):
    if type(row) is not dict or set(row) != set(fields.values()):
        return None, "FIELD_SET_REFUSED"
    values = tuple(row[fields[role]] for role in ROLES)
    if any(type(value) is not str for value in values[:3]):
        return None, "IDENTIFIER_TYPE_REFUSED"
    if any(not value or value.isspace() for value in values[:3]):
        return None, "IDENTIFIER_EMPTY_REFUSED"
    try:
        if any(len(value.encode("utf-8", errors="strict")) > 1024 for value in values[:3]):
            return None, "IDENTIFIER_SIZE_REFUSED"
    except UnicodeError:
        return None, "IDENTIFIER_ENCODING_REFUSED"
    if type(values[3]) is not str or values[3] not in SPLITS:
        return None, "OFFICIAL_SPLIT_VOCABULARY_REFUSED"
    return values, None


def project_identity(rows, *, mode, contract, provenance, validation_strata=None):
    """Require explicit fixture mode before inspecting any caller input."""
    _require(mode == "synthetic_fixture", "IDENTITY_PRODUCTION_ACTIVATION_HELD")
    try:
        return _project_identity(rows, contract, provenance, validation_strata)
    except Exception as error:  # noqa: BLE001 - sanitize private buffer/native failures
        reason = str(error) if isinstance(error, IdentityError) and re.fullmatch(r"IDENTITY_[A-Z0-9_]+", str(error)) else "IDENTITY_GENERATED_INPUT_REFUSED"
        raise IdentityError(reason) from None


def _project_identity(rows, contract, provenance, validation_strata):
    """Conserve all generated rows and project only a wholly consistent relation.

    This performs no I/O. It never decodes outcomes, derives strata, selects a
    convenient duplicate, casts identifiers or invents actual source semantics.
    """
    rows, contract, provenance, validation_strata = deepcopy((rows, contract, provenance, validation_strata))
    _require(_json(contract) == _json(generated_contract()), "IDENTITY_FIELD_CONTRACT_REFUSED")
    expected = generated_provenance(rows, contract, validation_strata)
    _require(_json(provenance) == _json(expected), "IDENTITY_PROVENANCE_CLOSURE_REFUSED")
    fields = contract["fields"]
    diagnostics, counts = Counter(), Counter()
    relations = {key: defaultdict(set) for key in ("study_images", "study_patients", "image_studies", "patient_splits")}
    valid = []
    for row in rows:
        values, reason = _row(row, fields)
        if reason:
            counts["invalid"] += 1
            diagnostics[reason] += 1
            continue
        study, image, patient, split = values
        valid.append(values)
        relations["study_images"][study].add(image)
        relations["study_patients"][study].add(patient)
        relations["image_studies"][image].add(study)
        relations["patient_splits"][patient].add(split)
    multiplicities = Counter()
    for values in valid:
        study, image, patient, _ = values
        failures = [code for code, relation, key in (
            ("STUDY_IMAGE_CARDINALITY_CONFLICT", "study_images", study),
            ("STUDY_PATIENT_CONFLICT", "study_patients", study),
            ("IMAGE_STUDY_CONFLICT", "image_studies", image),
            ("PATIENT_OFFICIAL_SPLIT_CONFLICT", "patient_splits", patient),
        ) if len(relations[relation][key]) != 1]
        if failures:
            counts["identity_conflict"] += 1
            diagnostics.update(failures)
        else:
            counts["locally_consistent"] += 1
            multiplicities[values] += 1
    _require(sum(counts.values()) == len(rows), "IDENTITY_ROW_CONSERVATION_REFUSED")
    clean = not diagnostics
    index = tuple(IdentityRow(*values, count) for values, count in sorted(multiplicities.items())) if clean else ()
    if clean:
        _require(sum(item.source_rows for item in index) == len(rows), "IDENTITY_PROJECTION_CONSERVATION_REFUSED")
    assignments, recipe_pin = {}, None
    subrole_status = "PENDING_EXPLICIT_DEVELOPMENT_STRATA" if clean else "WITHHELD_IDENTITY_UNRESOLVED"
    if validation_strata is not None:
        _require(clean, "IDENTITY_STRATA_WITH_UNRESOLVED_INDEX_REFUSED")
        wanted = {"padchest_gr/" + row.patient_id for row in index if row.official_split == "validation"}
        _require(type(validation_strata) is dict and set(validation_strata) == wanted
                 and all(type(value) is str and value in STRATA for value in validation_strata.values()),
                 "IDENTITY_VALIDATION_STRATA_REFUSED")
        try:
            policy = load_split_policy()
            assignments = assign_validation_subroles(validation_strata, salt=policy.validation_salt)
            _require(load_split_policy().sha256 == policy.sha256, "IDENTITY_REGISTERED_RECIPE_DRIFT")
            _require(set(assignments) == wanted, "IDENTITY_SUBROLE_CONSERVATION_REFUSED")
            recipe_pin = policy.sha256
            subrole_status = "GENERATED_RECIPE_EXERCISED_NOT_AUTHENTICATED"
        except ValueError:
            raise IdentityError("IDENTITY_REGISTERED_RECIPE_REFUSED") from None
    report = {"schema": "cxr_audit.generated_identity_inspection/1", "scope": "generated_only",
              "status": "GENERATED_PROJECTION_ONLY" if clean else "GENERATED_IDENTITY_UNRESOLVED",
              "total_rows": len(rows), "row_classes": {key: counts[key] for key in ("invalid", "identity_conflict", "locally_consistent")},
              "diagnostics": dict(sorted(diagnostics.items())), "diagnostic_counts_overlap": True,
              "projected_identities": len(index), "projected_source_rows": sum(item.source_rows for item in index),
              "repeated_rows_conserved": sum(item.source_rows - 1 for item in index),
              "unique_studies": len({item.study_id for item in index}),
              "unique_images": len({item.image_id for item in index}),
              "unique_patients": len({item.patient_id for item in index}),
              "index_available": clean, "validation_subroles": subrole_status,
              "split_recipe_sha256": recipe_pin,
              "generated_input_closure": expected, "accepted": False, "source_authenticated": False,
              "read_authorized": False, "upload_authorized": False, "real_input_acceptance": "HELD",
              "remaining_requirements": ["ACTUAL_IDENTITY_TYPES_VOCABULARY_CARDINALITY_AND_BINDING",
                  "AUTHENTICATED_RELEASE_AND_PROJECTION_PROVENANCE", "AUTHENTICATED_DEVELOPMENT_STRATA",
                  "ORIGINAL_JOINS_GEOMETRY_QC_COMPLETE_HEADS_AND_E2L", "REAL_CALLER_SIGNING_SHARED_HMAC_ACCEPTANCE"]}
    return IdentityProjection(index, tuple(sorted(assignments.items())), report)


def _fixture(case):
    rows = [{"s": "generated-study-01", "i": "generated-image-01", "p": "generated-patient-01", "partition": "train"},
            {"s": "generated-study-01", "i": "generated-image-01", "p": "generated-patient-01", "partition": "train"},
            {"s": "generated-study-02", "i": "generated-image-02", "p": "generated-patient-02", "partition": "validation"}]
    strata = {"padchest_gr/generated-patient-02": "indeterminate"}
    if case == "opaque_identity":
        rows = [{"s": "0001", "i": " ../opaque/\u00e9 ", "p": "00001", "partition": "train"},
                {"s": "0002", "i": " ../opaque/e\u0301 ", "p": "00002", "partition": "test"}]
        strata = {}
    elif case == "conflicting_identity":
        rows.append({"s": "generated-study-03", "i": "generated-image-03", "p": "generated-patient-01", "partition": "test"})
        strata = None
    elif case == "missing_strata":
        strata = None
    return rows, strata


def _directory(path):
    _require(path.is_absolute() and ".." not in path.parts and not str(path).startswith(("//", "\\\\")), "IDENTITY_OUTPUT_PATH_REFUSED")
    for parent in (path, *path.parents):
        info = parent.lstat()
        _require(stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)
                 and not getattr(info, "st_file_attributes", 0) & 0x400, "IDENTITY_OUTPUT_PATH_REFUSED")
    info = path.lstat()
    return info.st_dev, info.st_ino


def _write(path, raw, identity):
    _require(_directory(path.parent) == identity, "IDENTITY_OUTPUT_DRIFT")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(path.parent)


def _signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def produce_identity_inspection(*, mode, case=None, out=None, code_execution=None):
    """Only fixed generated fixtures; production refuses before path/code I/O."""
    _require(mode == "synthetic_fixture", "IDENTITY_PRODUCTION_ACTIVATION_HELD")
    _require(case in FIXTURE_CASES and out is not None and isinstance(code_execution, CodeExecution)
             and code_execution.stage == "S01", "IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED")
    root, owned, identity = None, False, None
    try:
        root = Path(out)
        forbidden = {"train", "validation", "validation_select", "validation_gate", "test", "rsna", "mimic",
                     "data", "archive", "cxr-archive", "ckpt", ".env", ".aws", ".ssh", "secrets", "credentials"}
        _require(root.is_absolute() and not any(part.casefold() in forbidden for part in root.parts)
                 and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", root.name) is not None, "IDENTITY_OUTPUT_PATH_REFUSED")
        _require(not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]), "IDENTITY_OUTPUT_INSIDE_CODE_REFUSED")
        parent_identity = _directory(root.parent)
        _require(not root.exists() and not root.is_symlink(), "IDENTITY_OUTPUT_EXISTS")
        code_execution.require_unchanged()
        root.mkdir(mode=0o700)
        owned = True
        identity = _directory(root)
        fsync_dir(root.parent)
        _require(_directory(root.parent) == parent_identity, "IDENTITY_OUTPUT_DRIFT")
        _write(root / "pending.json", _json({"status": "INCOMPLETE_GENERATED_IDENTITY_ATTEMPT"}), identity)
        rows, strata = _fixture(case)
        contract = generated_contract()
        result = project_identity(rows, mode="synthetic_fixture", contract=contract,
                                  provenance=generated_provenance(rows, contract, strata), validation_strata=strata)
        report = {**result.report, "stage": "S01", "code_execution": code_execution.record()}
        raw = _json(report)
        _write(root / "report.json.pending", raw, identity)
        code_execution.require_unchanged()
        _require(_directory(root) == identity, "IDENTITY_OUTPUT_DRIFT")
        os.link(root / "report.json.pending", root / "report.json", follow_symlinks=False)
        fsync_dir(root)
        _require(_directory(root) == identity, "IDENTITY_OUTPUT_DRIFT")
        pending, published = root / "report.json.pending", root / "report.json"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(published, flags), "rb") as stream:
            before = os.fstat(stream.fileno())
            _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 2
                     and _signature(before) == _signature(pending.lstat()) == _signature(published.lstat())
                     and stream.read(len(raw) + 1) == raw
                     and _signature(before) == _signature(os.fstat(stream.fileno()))
                     == _signature(pending.lstat()) == _signature(published.lstat()), "IDENTITY_OUTPUT_DRIFT")
        _require(_directory(root) == identity, "IDENTITY_OUTPUT_DRIFT")
        code_execution.require_unchanged()
        return report
    except Exception as error:  # noqa: BLE001 - private/native values never enter a refusal
        reason = str(error) if isinstance(error, IdentityError) and re.fullmatch(r"IDENTITY_[A-Z0-9_]+", str(error)) else "IDENTITY_PRIVATE_OPERATION_REFUSED"
        if owned and root is not None and identity is not None:
            try:
                _write(root / "failure.json", _json({"status": "INCOMPLETE_REFUSED", "reason": reason}), identity)
            except (OSError, IdentityError):
                pass
        raise IdentityError(reason) from None
