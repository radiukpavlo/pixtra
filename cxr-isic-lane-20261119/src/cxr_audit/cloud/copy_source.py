"""Captured S03 source inventory for future HMAC copying; never admission.

This inspects actual supplied S01/fold/S02 files. Optional numeric evidence is
bound to those files, not authenticated or rerun here. No secret, copy, upload,
final frozen-head file or shared acceptance receipt is produced.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.data.detector_geometry import REFERENCE
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import sha256_json
from cxr_audit.provenance.stage_start import CodeExecution


def _path(value):
    path = Path(value)
    ac._require(path.is_absolute(), "Copy-source routes must be absolute; relative routes are refused")
    ac._require(not any(part.casefold().startswith(".env") or part.casefold() in
                        {".netrc", "netrc", "secrets", "credentials"} for part in path.parts),
                "Copy-source inspection refuses credential or environment routes")
    ac._require(not any(part.endswith((".pending", ".partial")) for part in path.parts),
                "Copy-source inspection refuses unpublished routes")
    ac._training_path(path)
    return path


class _Inputs(ac._Snapshot):
    def capture(self, path, **options):
        return super().capture(_path(path), **options)


def _numeric(document, *, source, cache, execution):
    ac._require(isinstance(document, dict), "Numeric component must be an object")
    expected = {"schema": "cxr_audit.s02_cache_reverification/1", "stage": "S02", "scope": "train_only",
                "status": "RECOMPUTED_NUMERIC_MATCH", "source_manifest_sha256": source["sha256"],
                "cache_manifest_sha256": cache["sha256"], "execution_receipt_sha256": execution["sha256"]}
    ac._require(all(document.get(k) == v for k, v in expected.items()),
                "Numeric component differs from the inspected source/cache/execution")


def inspect_copy_source(*, graph: Path, out: Path, code_execution: CodeExecution,
                        numeric_receipt: Path | None = None):
    """Publish only a new aggregate source inventory, with explicit missing holds."""
    try:
        return _inspect(graph=graph, out=out, execution=code_execution, numeric_receipt=numeric_receipt)
    except ac.ComponentInspectionError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser text can expose private rows or paths
        raise ac.ComponentInspectionError(f"Copy-source inspection refused ({type(exc).__name__}); preserve inputs") from None


def _inspect(*, graph, out, execution, numeric_receipt, capture_only=False):
    ac._require(isinstance(execution, CodeExecution) and execution.stage == "S03", "S03 code identity is required")
    execution.require_unchanged()
    graph, out = _path(graph), _path(out)
    numeric_receipt = _path(numeric_receipt) if numeric_receipt is not None else None
    ac._require(out.name == ("training_copy_inspection.json" if capture_only else "hmac_source_inventory.json") and not out.exists(),
                "Copy-source inspection writes only a new hmac_source_inventory.json")
    snapshot = _Inputs()
    graph_raw = snapshot.capture(graph, decode=True)
    document = ac._json(graph_raw)
    nodes, order = ac._nodes(document)
    for node in nodes.values():
        ac._require(Path(node["path"]).is_absolute(), "Copy-source component routes must be absolute")
        _path(node["path"])
        if "source_root" in node:
            ac._require(Path(node["source_root"]).is_absolute(), "Historical source root must be absolute")
            _path(node["source_root"])
    roles = {node["role"]: node for node in nodes.values()}
    ac._require(set(ac.DEPENDENCIES) <= set(roles), "Copy-source inspection requires the complete component-role inventory")
    roots = [Path(roles[role]["path"]).parent for role in ("s01_candidate", "s02_identity")]
    roots.append(Path(roles["saved_v3_reference"]["source_root"]))
    ac._require(not any(out.is_relative_to(root) for root in roots)
                and out != graph and all(out != Path(node["path"]) for node in nodes.values()),
                "Copy-source output aliases immutable inputs")
    checked = ac._component_checks(nodes, order, document["source_s01_manifest_sha256"], snapshot)
    def read(role):
        node = roles[role]
        return ac._json(snapshot.capture(Path(node["path"]), digest=node["sha256"], size=node["bytes"], decode=True))
    source, cache = read("s01_candidate"), read("s02_manifest")
    reference_raw = snapshot.capture(roots[0] / REFERENCE, digest=source["files"][REFERENCE], decode=True)
    reference = pq.read_table(pa.BufferReader(reference_raw)).to_pylist()
    states = Counter(row["box_state"] for row in reference)
    ac._require(sum(states.values()) == source["included"], "Source geometry does not cover the complete population")
    # Unknown/nonlocalizable/QC states remain typed and null, never empty negatives.
    ac._require(all((row["official_boxes"] is not None) == (row["box_state"] == "OBSERVED") for row in reference),
                "Source geometry state/nullability differs")
    numeric_sha = None
    if numeric_receipt is not None:
        numeric_path = _path(numeric_receipt)
        ac._require(numeric_path != out, "Copy-source output aliases numeric input")
        raw = snapshot.capture(numeric_path, decode=True)
        numeric = ac._json(raw)
        _numeric(numeric, source=roles["s01_candidate"], cache=roles["s02_manifest"], execution=roles["s02_execution"])
        counts = {key: cache[key] for key in ("source_rows", "included", "excluded", "shards")}
        ac._require(all(type(numeric.get(k)) is int and numeric[k] == v for k, v in counts.items())
                    and cache["included"] >= 20 and numeric.get("cache_identity_sha256") == cache["identity_sha256"]
                    and type(numeric.get("cache_equality_checked")) is int and numeric["cache_equality_checked"] == 20
                    and type(numeric.get("required_equality_checks")) is int and numeric["required_equality_checks"] == 20
                    and type(numeric.get("exclusion_causes_recomputed")) is int
                    and numeric["exclusion_causes_recomputed"] == cache["excluded"]
                    and numeric.get("comparison_scope") == "first_twenty_retained_in_source_order"
                    and numeric.get("numeric_cache_checks_passed") is True,
                    "Numeric component counts, scope or identity differ")
        ac._require(all(numeric.get(flag) is False for flag in
                        ("whole_cache_pixel_equality_verified", "analysis_eligible", "upload_authorized", "real_input_admission",
                         "original_source_authenticated", "manual_QC_verified", "producer_code_identity_authenticated",
                         "full_stage_provenance_verified")), "Numeric component carries unsupported promotion claims")
        numeric_sha = hashlib.sha256(raw).hexdigest()
    report = {"schema": "cxr_audit.hmac_source_inventory/1", "scope": ac.SCOPE,
              "status": "SOURCE_COMPONENTS_INSPECTED_NOT_ACCEPTED", "graph_sha256": hashlib.sha256(graph_raw).hexdigest(),
              "source_manifest_sha256": document["source_s01_manifest_sha256"], "cache_manifest_sha256": roles["s02_manifest"]["sha256"],
              "numeric_receipt_sha256": numeric_sha, "numeric_receipt_binding_verified": numeric_sha is not None,
              "numeric_recomputation_performed": False, "head_order": source["head_order"],
              "candidate_head_scope_sha256": sha256_json(source["head_definitions"]),
              "source_rows": source["included"], "included": cache["included"], "excluded": cache["excluded"],
              "source_box_state_counts": dict(sorted(states.items())), "component_counts": dict(sorted(Counter(checked).items())),
              "files_hashed": len(snapshot.files), "analysis_eligible": False, "upload_authorized": False,
              "real_input_admission": False, "original_source_authenticated": False, "manual_QC_verified": False,
              "complete_frozen_heads_verified": False, "actual_copy_files_snapshot_verified": False,
              "HMAC_content_comparison_performed": False, "shared_acceptance_receipt_written": False,
              "remaining_requirements": list(ac.REMAINING), "code_execution": execution.record()}
    if capture_only:
        return report, snapshot, roles, nodes, source, cache
    def verify():
        ac._require(out not in snapshot.files, "Copy-source output aliases a captured input")
        snapshot.verify()
        execution.require_unchanged()
    ac._publish_new(out, report, verify)
    return report
