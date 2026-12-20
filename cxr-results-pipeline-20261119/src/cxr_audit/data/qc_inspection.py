"""Single-stage S01 non-admitting computational QC component inspection."""
from __future__ import annotations

from pathlib import Path

from cxr_audit.cloud.copy_source import _path
from cxr_audit.data.qc_capture import _strict_json, load_qc_capture
from cxr_audit.data.qc_semantics import verify_captured_qc
from cxr_audit.data.qc_verification import QCInspectionError
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.stage_start import CodeExecution


def inspect_qc_components(*, capture: Path, out: Path, code_execution: CodeExecution) -> dict:
    """Verify supplied training QC mechanics; never accept inputs or discharge gates."""
    try:
        if not isinstance(code_execution, CodeExecution) or code_execution.stage != "S01":
            raise QCInspectionError("S01 QC inspection requires verified code identity")
        code_execution.require_unchanged()
        out = _path(out)
        if any(p in {".", ".."} for p in out.parts) or out.exists():
            raise QCInspectionError("QC inspection needs a new explicit output; preserve evidence")
        captured = load_qc_capture(capture)
        if out.is_relative_to(captured.candidate_root) or out in captured.snapshot.files:
            raise QCInspectionError("QC inspection output must be outside all captured inputs")
        if out.name != captured.descriptor_sha256 + ".json":
            raise QCInspectionError("QC inspection output must use its capture SHA256 filename")
        result = verify_captured_qc(captured)
        summary = _strict_json(captured.files["qc/summary.json"])
        report = {"schema": "cxr_audit.qc_component_inspection/1", "scope": "padchest_gr/train",
                  "status": "QC_COMPONENTS_INSPECTED_NOT_ACCEPTED", "code_execution": code_execution.record(),
                  "capture_sha256": captured.descriptor_sha256,
                  "input_bindings": sorted(({"sha256": digest, "bytes": size} for digest, size in captured.snapshot.files.values()),
                                           key=lambda row: (row["sha256"], row["bytes"])),
                  "counts": result["counts"], "summary_sha256": captured.manifest["files"]["qc/summary.json"],
                  "limitations": list(summary["limitations"]), "unassessed_counts": dict(summary["unassessed_counts"]),
                  "remaining_requirements": {"manifest_pending_checks": result["pending_checks"],
                                             "inspection_limits": result["remaining"],
                                             "admission_holds": ["original_source_authentication", "complete_frozen_heads",
                                                                 "final_shared_acceptance", "HG7_HG8_HG9"]},
                  "computational_QC_verified": False, "manual_adjudication_performed": False,
                  "manual_QC_verified": False, "analysis_eligible": False, "sealed_partitions": "NOT_READ",
                  "upload_authorized": False}

        def unchanged():
            code_execution.require_unchanged()
            captured.verify_unchanged()

        ac._publish_new(out, report, unchanged)
        return report
    except QCInspectionError:
        raise
    except (PermissionError, OSError, TypeError, ValueError, KeyError, AttributeError):
        raise QCInspectionError("S01 QC inspection refused; preserve inputs and local evidence") from None
