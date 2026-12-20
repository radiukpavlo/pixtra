"""Hash-bound S01 comparison against saved v3 allocations; never regenerates folds.

Only five non-outcome Parquet columns are decoded. A matching comparison is one
acceptance component, not S01 promotion or proof of historical authenticity: the
reference receipt still needs its original acquisition/provenance evidence.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.data.padchest_gr import BindingError, restricted_path, verify_source
from cxr_audit.data.splits import select_anchors
from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution
from cxr_audit.provenance.staging_snapshot import require_unlinked

COLUMNS = ("sample_id", "patient_id", "split", "outer_fold", "anchor")
REFERENCE_COLUMNS = ("sample_id", "patient_id", "split", "outer_fold", "is_anchor")
FOLD_ENCODING = "sha256_json_sorted_patient_id_outer_fold_records"
ANCHOR_RULE = "minimum_sha256_anchor-v3|patient_id|sample_id"


def _hashed(root: Path, name: str, digest: Any) -> Path:
    path = restricted_path(root, name)
    if not is_sha256(digest) or sha256_file(path) != digest:
        raise BindingError("S01 allocation artifact hash differs")
    return path


def _read_allocations(path: Path, *, historical: bool = False) -> dict[str, Any]:
    columns = REFERENCE_COLUMNS if historical else COLUMNS
    # ParquetFile.read does not implicitly add pandas index/other label columns.
    table = pq.ParquetFile(path).read(columns=list(columns), use_pandas_metadata=False)
    if table.column_names != list(columns) or table.num_rows < 1:
        raise BindingError("Allocation table columns or row count differ")
    for name in columns[:3]:
        if not pa.types.is_string(table.schema.field(name).type):
            raise BindingError("Allocation identifiers and partition must be typed strings")
    if (not pa.types.is_integer(table.schema.field("outer_fold").type)
            or not pa.types.is_boolean(table.schema.field(columns[-1]).type)):
        raise BindingError("Allocation folds and anchors must be typed integers and booleans")
    rows, patients, samples, grouped, marked = [], {}, {}, defaultdict(list), {}
    for source in table.to_pylist():
        row = {**source, "anchor": source[columns[-1]]}
        sid, patient = row["sample_id"], row["patient_id"]
        if (any(not isinstance(value, str) or not value.startswith("padchest_gr/")
                or value == "padchest_gr/" or any(c in value for c in "\r\n") for value in (sid, patient))
                or row["split"] != "train" or type(row["outer_fold"]) is not int
                or row["outer_fold"] not in range(5) or type(row["anchor"]) is not bool):
            raise BindingError("Allocation contains invalid IDs, folds, anchors or a non-training partition")
        if sid in samples:
            raise BindingError("Allocation contains repeated sample identifiers")
        if patients.setdefault(patient, row["outer_fold"]) != row["outer_fold"]:
            raise BindingError("A patient spans outer folds")
        if row["anchor"]:
            if patient in marked:
                raise BindingError("A patient has multiple anchors")
            marked[patient] = sid
        grouped[patient].append(sid)
        samples[sid] = {name: row[name] for name in ("patient_id", "outer_fold", "anchor")}
        rows.append({name: row[name] for name in COLUMNS})
    if marked != select_anchors(grouped):
        raise BindingError("Allocation anchors differ from the canonical per-patient rule")
    patient_records = [{"patient_id": patient, "outer_fold": patients[patient]} for patient in sorted(patients)]
    return {"rows": rows, "patients": patients, "samples": samples, "anchors": marked,
            "fold_sha256": sha256_json(patient_records), "ordered_row_sha256": hash_ids(row["sample_id"] for row in rows)}


def _require_execution(execution: CodeExecution) -> None:
    if not isinstance(execution, CodeExecution) or execution.stage != "S01":
        raise BindingError("Fold comparison requires its S01 code execution identity")
    execution.require_unchanged()


def _new_output(candidate_manifest: Path, reference_receipt: Path, reference_root: Path,
                out: Path, execution: CodeExecution) -> None:
    _require_execution(execution)
    for path in (candidate_manifest, reference_receipt, reference_root, out):
        require_unlinked(path)
    if out.exists():
        raise BindingError("Fold-comparison evidence exists; choose a new output path")
    if (out.resolve().is_relative_to(candidate_manifest.parent.resolve())
            or out.resolve().is_relative_to(reference_root.resolve())):
        raise BindingError("Fold-comparison evidence must be outside the immutable input directories")


def _inspect_saved_folds(*, candidate_manifest: Path, reference_receipt: Path,
                         reference_root: Path, code_execution: CodeExecution) -> tuple[dict[str, Any], dict[Path, str]]:
    """Recompute identities and assignments from captured, hash-bound train inputs."""
    _require_execution(code_execution)
    for path in (candidate_manifest, reference_receipt, reference_root):
        require_unlinked(path)
    candidate_raw, reference_raw = candidate_manifest.read_bytes(), reference_receipt.read_bytes()
    manifest, reference = _strict_json(candidate_raw), _strict_json(reference_raw)
    if (manifest.get("stage") != "S01" or manifest.get("scope") != "train_only"
            or manifest.get("status") != "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"):
        raise BindingError("Fold comparison requires a training-only S01 candidate")
    if (set(reference) != {"schema", "scope", "origin", "source"}
            or reference["schema"] != "cxr_audit.saved_v3_folds/1"
            or reference["scope"] != "train_only" or reference["origin"] != "saved_v3_cohort"):
        raise BindingError("Saved-v3 receipt scope or schema differs; no table was opened")
    root, files = candidate_manifest.parent, manifest["files"]
    sidecar_path = _hashed(root, "train_allocations.manifest.json", files.get("train_allocations.manifest.json"))
    sidecar = _strict_json(sidecar_path.read_bytes())
    if (sidecar.get("schema") != "cxr_audit.train_allocations/1"
            or sidecar.get("status") != "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
            or sidecar.get("fold_hash_encoding") != FOLD_ENCODING or sidecar.get("anchor_rule") != ANCHOR_RULE):
        raise BindingError("Candidate allocation manifest is incompatible")
    candidate_path = _hashed(root, "train_allocations.parquet", files.get("train_allocations.parquet"))
    if sidecar.get("file_sha256") != files["train_allocations.parquet"]:
        raise BindingError("Candidate allocation file hashes disagree")
    historical_path = verify_source(reference_root, reference["source"])
    candidate = _read_allocations(candidate_path)
    historical = _read_allocations(historical_path, historical=True)
    if ([row["sample_id"] for row in candidate["rows"]] != sorted(candidate["samples"])
            or sidecar.get("ordered_row_sha256") != candidate["ordered_row_sha256"]
            or manifest.get("ordered_row_sha256") != candidate["ordered_row_sha256"]
            or manifest.get("included") != len(candidate["rows"])
            or sidecar.get("rows") != len(candidate["rows"])
            or sidecar.get("patients") != len(candidate["patients"])
            or sidecar.get("anchor_assignments_sha256") != sha256_json(candidate["anchors"])
            or sidecar.get("fold_manifest_sha256") != candidate["fold_sha256"]
            or manifest.get("fold_manifest_sha256") != candidate["fold_sha256"]):
        raise BindingError("Candidate allocation identity or counts disagree with the manifests")
    cp, hp = candidate["patients"], historical["patients"]
    cs, hs = candidate["samples"], historical["samples"]
    differences = {"candidate_only_patients": len(cp.keys() - hp.keys()),
                   "reference_only_patients": len(hp.keys() - cp.keys()),
                   "patient_fold_mismatches": sum(cp[p] != hp[p] for p in cp.keys() & hp.keys()),
                   "candidate_only_samples": len(cs.keys() - hs.keys()),
                   "reference_only_samples": len(hs.keys() - cs.keys()),
                   "sample_assignment_mismatches": sum(cs[s] != hs[s] for s in cs.keys() & hs.keys())}
    matched = not any(differences.values())
    report = {"schema": "cxr_audit.saved_v3_fold_comparison/1", "stage": "S01",
              "status": "VERIFIED_MATCH" if matched else "FAILED", "analysis_eligible": False,
              "candidate_manifest_sha256": sha256(candidate_raw).hexdigest(),
              "candidate_allocation_sha256": files["train_allocations.parquet"],
              "reference_receipt_sha256": sha256(reference_raw).hexdigest(),
              "reference_allocation_sha256": reference["source"]["sha256"],
              "candidate_fold_sha256": candidate["fold_sha256"], "reference_fold_sha256": historical["fold_sha256"],
              "candidate_patients": len(cp), "reference_patients": len(hp),
              "candidate_rows": len(cs), "reference_rows": len(hs), "differences": differences,
              "decoded_columns": {"candidate": list(COLUMNS), "reference": list(REFERENCE_COLUMNS)},
              "remaining_requirements": ["historical_reference_provenance_acceptance", "full_stage_provenance",
                                         "all_other_S01_acceptance_checks"],
              "allocation_files_modified": False}
    for path, raw in ((candidate_manifest, candidate_raw), (reference_receipt, reference_raw)):
        require_unlinked(path)
        if path.read_bytes() != raw:
            raise BindingError("Fold-comparison input changed during inspection; no receipt emitted")
    for path, digest in ((sidecar_path, files["train_allocations.manifest.json"]),
                         (candidate_path, files["train_allocations.parquet"]),
                         (historical_path, reference["source"]["sha256"])):
        require_unlinked(path)
        if sha256_file(path) != digest:
            raise BindingError("Fold-comparison allocation changed during inspection; no receipt emitted")
    report["code_execution"] = code_execution.record()
    report["full_stage_provenance_verified"] = False
    snapshot = {candidate_manifest: sha256(candidate_raw).hexdigest(),
                reference_receipt: sha256(reference_raw).hexdigest(),
                sidecar_path: files["train_allocations.manifest.json"],
                candidate_path: files["train_allocations.parquet"],
                historical_path: reference["source"]["sha256"]}
    return report, snapshot


def _sync_directory(path: Path) -> None:
    """Require a container-visible POSIX directory barrier; Windows CRT opens are unsupported.

    Successful barriers do not qualify Docker/Windows mount configuration or
    establish a physical host-power-loss guarantee.
    """
    if os.name == "nt":
        raise BindingError("Fold evidence publication requires POSIX directory sync; Windows CRT directories are unsupported")
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _prepare_output_directory(directory: Path) -> None:
    """Create missing ancestors in order and re-establish every visible parent barrier.

    Existing children also need their parent synced: they may have survived an
    earlier failed barrier. A retry must not silently adopt that failed entry.
    """
    require_unlinked(directory)
    for child in reversed((directory, *directory.parents)):
        require_unlinked(child)
        if not child.exists():
            child.mkdir(exist_ok=True)
        require_unlinked(child)
        _sync_directory(child.parent)


def _publish_comparison(out: Path, report: dict[str, Any], execution: CodeExecution,
                        snapshot: dict[Path, str]) -> None:
    def verify() -> None:
        execution.require_unchanged()
        for path, digest in snapshot.items():
            require_unlinked(path)
            if sha256_file(path) != digest:
                raise BindingError("Fold-comparison input changed before publication; no receipt emitted")
        execution.require_unchanged()

    verify()
    require_unlinked(out)
    pending = out.with_name(f".{out.name}.tmp")
    require_unlinked(pending)
    if out.exists() or pending.exists():
        raise BindingError("Fold-comparison evidence appeared during inspection or is incomplete; preserve it")
    _prepare_output_directory(out.parent)
    # Exclusive creation and a no-overwrite link preserve other writers' evidence.
    # Keep the temporary on any failure, including a final input/code drift check.
    with pending.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    _sync_directory(out.parent)
    verify()
    require_unlinked(pending)
    require_unlinked(out)
    try:
        os.link(pending, out)
    except FileExistsError:
        raise BindingError("Fold-comparison evidence appeared during publication; preserve it") from None
    _sync_directory(out.parent)
    pending.unlink()
    _sync_directory(out.parent)


def compare_saved_folds(*, candidate_manifest: Path, reference_receipt: Path,
                        reference_root: Path, out: Path, code_execution: CodeExecution) -> dict[str, Any]:
    """Write a code-bound aggregate comparison; never promote or mutate inputs."""
    candidate_manifest, reference_receipt = Path(candidate_manifest), Path(reference_receipt)
    reference_root, out = Path(reference_root), Path(out)
    _new_output(candidate_manifest, reference_receipt, reference_root, out, code_execution)
    report, snapshot = _inspect_saved_folds(candidate_manifest=candidate_manifest, reference_receipt=reference_receipt,
                                  reference_root=reference_root, code_execution=code_execution)
    _publish_comparison(out, report, code_execution, snapshot)
    if report["status"] != "VERIFIED_MATCH":
        raise BindingError("Saved-v3 allocation comparison FAILED; aggregate evidence preserved; no folds changed")
    return report


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise BindingError("Fold input contains repeated JSON fields")
        result[key] = value
    return result


def _nonfinite_json(value: str) -> Any:
    raise BindingError("Fold input contains a non-finite JSON value")


def _finite_json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise BindingError("Fold input contains a non-finite JSON value")
    return result


def _strict_json(raw: bytes) -> dict[str, Any]:
    try:
        result = json.loads(raw, object_pairs_hook=_unique_json_object,
                            parse_constant=_nonfinite_json, parse_float=_finite_json_float)
    except (UnicodeError, ValueError):
        raise BindingError("Fold input is not valid JSON") from None
    if not isinstance(result, dict):
        raise BindingError("Fold input must be a JSON object")
    return result


def _comparison_identity(record: Any) -> None:
    """Check record structure, without authenticating its asserted producer identity."""
    fields = {"schema", "scope", "stage", "run_id", "code_commit", "dirty", "started_utc", "recorded_utc"}
    if (not isinstance(record, dict) or set(record) != fields
            or record["schema"] != "cxr_audit.code_execution/1"
            or record["scope"] != "code_identity_only" or record["stage"] != "S01"
            or record["dirty"] is not False
            or not isinstance(record["code_commit"], str)
            or re.fullmatch(r"[0-9a-f]{40}", record["code_commit"]) is None
            or not isinstance(record["run_id"], str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", record["run_id"]) is None):
        raise BindingError("Comparison receipt code identity is malformed")
    try:
        times = [datetime.fromisoformat(record[key]) for key in ("started_utc", "recorded_utc")]
        if any(t.utcoffset() != timedelta(0) for t in times) or times[0] > times[1]:
            raise ValueError("UTC order")
    except (TypeError, ValueError):
        raise BindingError("Comparison receipt UTC identity is malformed") from None


def reverify_saved_fold_receipt(*, comparison_receipt: Path, candidate_manifest: Path,
                               reference_receipt: Path, reference_root: Path, out: Path,
                               code_execution: CodeExecution) -> dict[str, Any]:
    """Recompute a comparison component; never trust a receipt's status or hashes alone.

    This is not the final S01/S02 acceptance producer, historical provenance
    authentication, or permission for a consumer to open study payloads.
    """
    candidate_manifest, reference_receipt = Path(candidate_manifest), Path(reference_receipt)
    reference_root, comparison_receipt, out = Path(reference_root), Path(comparison_receipt), Path(out)
    _new_output(candidate_manifest, reference_receipt, reference_root, out, code_execution)
    require_unlinked(comparison_receipt)
    raw = comparison_receipt.read_bytes()
    previous = _strict_json(raw)
    if (not isinstance(previous, dict) or previous.get("schema") != "cxr_audit.saved_v3_fold_comparison/1"
            or previous.get("stage") != "S01" or previous.get("status") != "VERIFIED_MATCH"
            or previous.get("analysis_eligible") is not False
            or previous.get("full_stage_provenance_verified") is not False):
        raise BindingError("Comparison receipt is not an unpromoted S01 match component")
    _comparison_identity(previous.get("code_execution"))
    recomputed, snapshot = _inspect_saved_folds(candidate_manifest=candidate_manifest, reference_receipt=reference_receipt,
                                     reference_root=reference_root, code_execution=code_execution)
    claimed = {key: value for key, value in previous.items() if key != "code_execution"}
    actual = {key: value for key, value in recomputed.items() if key != "code_execution"}
    try:
        matched = recomputed["status"] == "VERIFIED_MATCH" and sha256_json(claimed) == sha256_json(actual)
    except (TypeError, ValueError):
        matched = False
    require_unlinked(comparison_receipt)
    if comparison_receipt.read_bytes() != raw:
        raise BindingError("Comparison receipt changed during recomputation; no verification emitted")
    report = {"schema": "cxr_audit.saved_v3_fold_reverification/1", "stage": "S01",
              "status": "RECOMPUTED_MATCH" if matched else "FAILED",
              "analysis_eligible": False, "upload_authorized": False,
              "full_stage_provenance_verified": False, "original_code_identity_authenticated": False,
              "comparison_receipt_sha256": sha256(raw).hexdigest(),
              "recomputed_comparison": recomputed,
              "remaining_requirements": list(recomputed["remaining_requirements"])}
    snapshot[comparison_receipt] = sha256(raw).hexdigest()
    _publish_comparison(out, report, code_execution, snapshot)
    if not matched:
        raise BindingError("Comparison receipt differs from recomputed allocations; FAILED evidence preserved")
    return report
