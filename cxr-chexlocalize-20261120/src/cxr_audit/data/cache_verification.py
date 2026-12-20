"""Read-only S02 on-the-fly numeric reverification, never final stage admission."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.cloud.allowlist import CloudPolicyError
from cxr_audit.data import padchest_canvas as pc
from cxr_audit.data.fold_verification import _publish_comparison
from cxr_audit.data.padchest_gr import BindingError, restricted_path
from cxr_audit.provenance.acceptance_components import (
    ComponentInspectionError,
    _json,
    _Snapshot,
    _training_path,
)
from cxr_audit.provenance.hashing import is_sha256, sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution, require_clean_checkout


def _require(condition, message):
    if not condition:
        raise BindingError(message)


def _reverify(*, source_manifest: Path, data_root: Path, cache_root: Path, out: Path,
              execution: CodeExecution) -> dict[str, Any]:
    execution.require_unchanged()
    roots = (source_manifest.parent, data_root, cache_root)
    for path in (*roots, source_manifest, out):
        _training_path(path)
    _require(not out.exists() and all(not out.is_relative_to(root) for root in roots),
             "S02 verification output must be new and separate from all source/cache inputs")
    _require(not any(part.endswith((".pending", ".partial")) for root in roots for part in root.parts),
             "S02 verification refuses unpublished source/cache roots")
    snapshot = _Snapshot()
    source_raw = snapshot.capture(source_manifest, decode=True)
    source = _json(source_raw)
    _require(isinstance(source, dict) and source.get("stage") == "S01" and source.get("scope") == "train_only"
             and source.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE",
             "S02 verification requires an unpromoted training-only S01 candidate")
    _require(isinstance(source.get("files"), dict) and is_sha256(source["files"].get(pc.NORMALIZED)),
             "S02 source normalized ledger hash is missing or invalid")
    normalized_raw = snapshot.capture(source_manifest.parent / pc.NORMALIZED,
                                      digest=source["files"][pc.NORMALIZED], decode=True)
    records = [_json(line) for line in normalized_raw.splitlines()]
    original, decoded, source_sha = pc._records(source_manifest)
    _require(sha256_json(original) == sha256_json(source) and sha256_json(records) == sha256_json(decoded),
             "S02 source changed or differs from the captured strict input")
    identity_raw = snapshot.capture(cache_root / "identity.json", decode=True)
    identity = _json(identity_raw)
    binding = identity.get("code_binding") if isinstance(identity, dict) else None
    _require(isinstance(binding, dict) and set(binding) == {"stage", "run_id", "code_commit", "dirty"}
             and binding["stage"] == "S02" and binding["dirty"] is False
             and isinstance(binding["run_id"], str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", binding["run_id"])
             and isinstance(binding["code_commit"], str) and re.fullmatch(r"[0-9a-f]{40}", binding["code_commit"]),
             "S02 verification needs a structurally bound producer execution; kernel-only caches refuse")
    size = identity.get("shard_size")
    expected_identity = {"schema": "cxr_audit.padchest_local_cache/1", "partition": "train", "canvas": 512,
                         "dtype": "float32", "percentiles": list(pc.canvas.PERCENTILES), "shard_size": size,
                         "source_manifest_sha256": source_sha, "source_ordered_row_sha256": source["ordered_row_sha256"],
                         "preprocessing_sha256": sha256_file(pc.canvas.__file__), "adapter_sha256": sha256_file(pc.__file__),
                         "code_binding": binding}
    _require(type(size) is int and 1 <= size <= 512 and sha256_json(identity) == sha256_json(expected_identity),
             "S02 verification identity, source or preprocessing implementation differs")
    for name, module in (("preprocessing_sha256", pc.canvas), ("adapter_sha256", pc)):
        snapshot.capture(Path(module.__file__), digest=identity[name])
    manifest_raw = snapshot.capture(cache_root / "manifest.json", decode=True)
    manifest = _json(manifest_raw)
    _require(isinstance(manifest, dict) and manifest.get("stage") == "S02" and manifest.get("scope") == "train_only"
             and manifest.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
             and manifest.get("analysis_eligible") is False and manifest.get("upload_authorized") is False,
             "S02 verification refuses partial or promoted cache manifests")
    units, checked, exclusions = [], 0, 0
    identity_sha = sha256_json(identity)
    total = (len(records) + size - 1) // size
    for index in range(total):
        folder = cache_root / f"shard-{index:06d}"
        receipt_path = folder / "receipt.json"
        receipt_raw = snapshot.capture(receipt_path, decode=True)
        receipt = _json(receipt_raw)
        _require(isinstance(receipt, dict) and set(receipt) == {"schema", "identity", "included", "excluded",
                                                             "code_execution", "ordered_row_sha256", "files"},
                 "S02 verification unit schema differs")
        start = index * size
        subset = records[start:start + size]
        expected = {"cache_identity_sha256": identity_sha, "index": index, "start": start,
                    "source_rows": len(subset), "source_records_sha256": sha256_json(subset)}
        _require(isinstance(receipt.get("files"), dict)
                 and set(receipt["files"]) == {"canvases.npy", "rows.csv", "geometry.parquet"},
                 "S02 verification unit file inventory differs")
        geometry_raw = None
        for name, digest in receipt["files"].items():
            _require(is_sha256(digest), "S02 verification payload digest is invalid")
            raw = snapshot.capture(folder / name, digest=digest, decode=name == "geometry.parquet")
            if name == "geometry.parquet":
                geometry_raw = raw
        verified = pc._verify_unit(folder, expected, subset, code_binding=binding)
        _require(sha256_json(verified) == sha256_json(receipt), "S02 unit changed during verification")
        units.append({"directory": folder.name, "receipt_sha256": sha256_file(receipt_path),
                      "included": receipt["included"], "excluded": len(receipt["excluded"])})
        geometry = pq.ParquetFile(pa.BufferReader(geometry_raw)).read().to_pylist()
        cached = np.load(folder / "canvases.npy", mmap_mode="r", allow_pickle=False)
        try:
            for row in geometry:
                if checked == 20:
                    break
                record = records[row["source_row"]]
                _capture_image(record, data_root, snapshot)
                fresh, geom = pc._render(record, data_root)
                _require(fresh is not None and np.array_equal(cached[row["offset"]], fresh)
                         and all(row[key] == value for key, value in geom.items()),
                         "S02 independent cache/on-the-fly pixel or geometry equality failed")
                checked += 1
        finally:
            cached._mmap.close()
        for row in receipt["excluded"]:
            record = records[row["source_row"]]
            _capture_image(record, data_root, snapshot)
            fresh, geom = pc._render(record, data_root)
            _require(fresh is None and geom.get("reason") == row["reason"],
                     "S02 recorded exclusion differs from recomputed source QC")
            exclusions += 1
    included = sum(unit["included"] for unit in units)
    _require(all(type(manifest.get(key)) is int for key in ("included", "excluded", "source_rows", "shards"))
             and manifest["included"] == included and manifest["excluded"] == exclusions
             and manifest["source_rows"] == len(records) == included + exclusions and manifest["shards"] == len(units)
             and sha256_json(manifest.get("units")) == sha256_json(units)
             and manifest.get("source_manifest_sha256") == source_sha and manifest.get("identity_sha256") == identity_sha,
             "S02 verification needs the complete exact cache source and unit inventory")
    entry = manifest.get("execution_receipt")
    _require(isinstance(entry, dict) and set(entry) == {"path", "sha256"} and is_sha256(entry["sha256"])
             and isinstance(entry["path"], str) and re.fullmatch(r"executions/[0-9a-f]{64}\.json", entry["path"]),
             "S02 execution receipt reference is missing or noncanonical")
    session = _json(snapshot.capture(cache_root / entry["path"], digest=entry["sha256"], decode=True))
    _require(isinstance(session, dict) and set(session) == {"schema", "invocation_id", "code_execution",
                                                         "cache_identity_sha256", "status", "units"}
             and session["schema"] == "cxr_audit.s02_execution/1" and session["status"] == manifest["status"]
             and session["cache_identity_sha256"] == identity_sha
             and isinstance(session["invocation_id"], str) and re.fullmatch(r"[0-9a-f]{32}", session["invocation_id"])
             and sha256_json(session["units"]) == sha256_json(units)
             and sha256_json(session["code_execution"]) == sha256_json(manifest.get("code_execution"))
             and entry["path"] == "executions/" + sha256_json(session) + ".json",
             "S02 execution receipt differs from the exact manifest and units")
    pc._verify_code_record(session["code_execution"], binding)
    _require(checked == 20, "S02 independent numeric verification requires twenty retained source comparisons")
    snapshot.verify()
    report = {"schema": "cxr_audit.s02_cache_reverification/1", "stage": "S02", "scope": "train_only",
              "status": "RECOMPUTED_NUMERIC_MATCH", "source_manifest_sha256": source_sha,
              "cache_manifest_sha256": sha256_file(cache_root / "manifest.json"), "cache_identity_sha256": identity_sha,
              "execution_receipt_sha256": entry["sha256"], "source_rows": len(records), "included": included,
              "excluded": exclusions, "shards": len(units), "cache_equality_checked": checked,
              "required_equality_checks": 20, "exclusion_causes_recomputed": exclusions,
              "comparison_scope": "first_twenty_retained_in_source_order", "whole_cache_pixel_equality_verified": False,
              "numeric_cache_checks_passed": True, "analysis_eligible": False, "upload_authorized": False,
              "real_input_admission": False, "original_source_authenticated": False, "manual_QC_verified": False,
              "producer_code_identity_authenticated": False, "full_stage_provenance_verified": False,
              "code_execution": execution.record(),
              "remaining_requirements": ["full_S01_acceptance", "manual_QC_and_required_dispositions",
                                         "original_source_and_producer_authentication", "accepted_head_HMAC_final_receipts",
                                         "sealed_partition_adapters", "full_stage_provenance", "HG7_HG8_HG9"]}
    # Reuse the established exclusive/fsynced no-overwrite component publisher.
    _publish_comparison(out, report, execution, {path: digest for path, (digest, _) in snapshot.files.items()})
    return report


def _capture_image(record, data_root, snapshot):
    refs = [ref for ref in record["source_refs"] if ref.get("role") == "image"]
    _require(len(refs) == 1, "S02 numeric verification requires one source image identity")
    ref = refs[0]
    path = restricted_path(data_root, ref["path"])
    snapshot.capture(path, digest=ref["sha256"], size=ref["bytes"])


def reverify_cache(*, source_manifest: Path, data_root: Path, cache_root: Path, out: Path,
                   execution: CodeExecution) -> dict[str, Any]:
    """Recompute twenty retained canvases and every exclusion; preserve all inputs.

    This authenticates neither source annotations nor historical producer identity.
    The published result is a numeric component, never a final admission token.
    """
    _require(isinstance(execution, CodeExecution) and execution.stage == "S02"
             and isinstance(execution.run_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", execution.run_id)
             and isinstance(execution.code_commit, str) and re.fullmatch(r"[0-9a-f]{40}", execution.code_commit),
             "S02 reverification requires a typed S02 executing identity before input access")
    try:
        return _reverify(source_manifest=Path(source_manifest), data_root=Path(data_root),
                         cache_root=Path(cache_root), out=Path(out), execution=execution)
    except (BindingError, ComponentInspectionError, CloudPolicyError):
        raise
    except (KeyError, ValueError, TypeError, OSError, RuntimeError, IndexError, AttributeError):
        raise BindingError("S02 numeric reverification refused; local inputs and cache evidence preserved") from None


def canvas_cache(*, dataset: str | None = None, **options: Any) -> Any:
    """Single S02 CLI: existing construction or separate immutable reverification."""
    cache_root = options.pop("verify_cache", None)
    if cache_root is None:
        return pc.canvas_cache(dataset=dataset, **options)
    _require(dataset == "padchest_gr" and options.get("partition", "train") == "train",
             "S02 reverification supports only PadChest training; no payload was read")
    _require(all(options.get(k) for k in ("source_manifest", "data_root", "out", "run_id"))
             and options.get("max_shards") is None and options.get("receipt") is None,
             "S02 reverification needs explicit source, data root, cache, new receipt and run id; no build options")
    run_id = options["run_id"]
    _require(isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id),
             "A safe S02 verification run identifier is required")
    state = require_clean_checkout()
    execution = CodeExecution(stage="S02", run_id=run_id, code_commit=state["commit"])
    return reverify_cache(source_manifest=options["source_manifest"], data_root=options["data_root"],
                          cache_root=cache_root, out=options["out"], execution=execution)
