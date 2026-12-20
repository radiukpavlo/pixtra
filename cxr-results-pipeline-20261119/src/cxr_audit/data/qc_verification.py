"""Pure QC-ledger mechanics for the future captured-input S01 inspector.

This verifies no source observation, panel bytes, disposition, policy approval or
admission. The caller must bind the complete candidate and all captured files.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from cxr_audit.data.qc_panels import (
    LEVELS,
    MANUAL_SCHEMA,
    RANK_NAMESPACE,
    SEVERITIES,
    TRIAGE_SCHEMA,
    select_panels,
)
from cxr_audit.provenance.hashing import is_sha256, sha256_json


class QCInspectionError(PermissionError):
    """Captured computational QC evidence is incomplete or inconsistent."""


def _require(ok: bool) -> None:
    if not ok:
        raise QCInspectionError("QC ledger mechanics differ; preserve evidence")


def verify_qc_ledgers(triage: list[dict[str, Any]], manual: list[dict[str, Any]],
                      summary: dict[str, Any], policy: dict[str, Any]) -> dict[str, int]:
    """Recompute ranks, selection and summary; never authenticate observations.

    This helper deliberately returns counts only. A passing result cannot close
    any pending check or establish computational_QC_verified/manual_QC_verified.
    """
    _require(type(triage) is list and bool(triage) and type(manual) is list
             and type(summary) is dict and type(policy) is dict)
    _require(set(policy) == {"qc_panels", "qc_severity"}
             and policy["qc_severity"] == SEVERITIES and type(policy["qc_panels"]) is dict)
    panels = policy["qc_panels"]
    _require(set(panels) == {"random_per_split_per_cohort", "include_all_high_and_critical", "adjudication_default"}
             and type(panels["random_per_split_per_cohort"]) is int
             and panels["random_per_split_per_cohort"] > 0
             and panels["include_all_high_and_critical"] is True
             and panels["adjudication_default"] == "pending_review")
    ids = []
    for row in triage:
        _require(type(row) is dict and set(row) == set(TRIAGE_SCHEMA.names))
        _require(type(row["sample_id"]) is str and bool(row["sample_id"])
                 and row["dataset"] == "padchest_gr" and row["split"] == "train")
        ids.append(row["sample_id"])
        for key in ("reasons", "unassessed"):
            values = row[key]
            _require(type(values) is list and all(type(v) is str and bool(v) for v in values))
            _require(values == sorted(set(values)))
        _require(set(row["reasons"]) <= {v for values in SEVERITIES.values() for v in values})
        # These two native binding failures abort before publication, never triage.
        _require(not {"identifier_mismatch", "annotation_frame_mismatch"}.intersection(row["reasons"]))
        always = {"monochrome1_inverted", "letterbox_padding_gt_0.25", "pixel_spacing_absent"}
        unassessed = set(row["unassessed"])
        allowed = always | {"mask_geometry", "view", "age_or_sex_unavailable", "nonfinite_pixels",
                            "lung_area_fraction", "lr_asymmetry"}
        _require(always <= unassessed <= allowed)
        reasons = set(row["reasons"])
        if "decode_failure" in reasons:
            _require(reasons == {"decode_failure"} and row["technical_qc_pass"] is False
                     and unassessed == always | {"mask_geometry", "view", "age_or_sex_unavailable", "nonfinite_pixels"})
        else:
            _require(not {"mask_geometry", "age_or_sex_unavailable", "nonfinite_pixels"}.intersection(unassessed))
            _require("nonfinite_pixels" not in reasons or row["technical_qc_pass"] is False)
            _require(not {"mask_missing", "mask_qc_fail"} <= reasons)
            area = {"lung_area_fraction_lt_0.05", "lung_area_fraction_gt_0.70"}
            _require(not area <= reasons)
            _require(not (area.intersection(reasons) and "lung_area_fraction" in unassessed))
            _require(not ("lung_asymmetry_gt_0.60" in reasons and "lr_asymmetry" in unassessed))
            _require(sum(v in reasons for v in ("view_AP", "view_AP_HORIZONTAL")) + ("view" in unassessed) <= 1)
            _require(not ("age_or_sex_unavailable" in reasons and "age_or_sex_unavailable" in unassessed))
        level = max((LEVELS[k] for k, values in SEVERITIES.items() if set(values).intersection(row["reasons"])), default=0)
        severity = next((k for k, v in LEVELS.items() if v == level), "no_observed_flag")
        _require(type(row["severity_level"]) is int and row["severity_level"] == level and row["severity"] == severity)
        _require(all(type(row[k]) is bool for k in
                     ("technical_qc_pass", "random_selected", "mandatory_selected", "selected")))
        _require(is_sha256(row["selection_rank_sha256"]))
    _require(ids == sorted(set(ids)))
    recomputed = select_panels(triage, policy)
    _require(triage == recomputed)
    selected = [row for row in recomputed if row["selected"]]
    _require(len(manual) == len(selected))
    for row, expected in zip(manual, selected, strict=True):
        _require(type(row) is dict and set(row) == set(MANUAL_SCHEMA.names))
        _require({k: row[k] for k in TRIAGE_SCHEMA.names} == expected)
        _require(row["adjudication"] == "pending_review")
        _require(row["panel_path"] == "panels/" + sha256_json(row["sample_id"]) + ".png")
        _require(row["panel_status"] in {"PENDING_RENDER", "RENDERED"})
        if row["panel_status"] == "PENDING_RENDER":
            _require(row["panel_sha256"] is None and row["panel_receipt_sha256"] is None)
        else:
            _require(is_sha256(row["panel_sha256"]) and is_sha256(row["panel_receipt_sha256"]))
    counts = {"population": len(triage), "selected": len(manual),
              "random_selected": sum(row["random_selected"] for row in triage),
              "mandatory_selected": sum(row["mandatory_selected"] for row in triage),
              "rendered": sum(row["panel_status"] == "RENDERED" for row in manual), "adjudicated": 0}
    expected_summary = {"schema": "cxr_audit.qc_summary/1", "scope": "padchest_gr/train",
                        "status": "COMPUTATIONAL_TRIAGE_ONLY", **counts,
                        "severity_counts": dict(Counter(row["severity"] for row in triage)),
                        "reason_counts": dict(Counter(v for row in triage for v in row["reasons"])),
                        "unassessed_counts": dict(Counter(v for row in triage for v in row["unassessed"])),
                        "policy_sha256": sha256_json(policy),
                        "selection": {"algorithm": "lowest_sha256_json_namespace_cohort_split_sample_id",
                                      "namespace": RANK_NAMESPACE, "tie_break": "sample_id",
                                      "sample_count": panels["random_per_split_per_cohort"]},
                        "analysis_eligible": False, "sealed_partitions": "NOT_READ",
                        "limitations": ["train_only", "manual_review_pending", "unbound_checks_unassessed",
                                        "binding_mismatch_aborts_before_candidate_publication",
                                        "mask_asymmetry_reading_pending_A7"]}
    # JSON canonical comparison also distinguishes true/1 and false/0 recursively.
    _require(sha256_json(summary) == sha256_json(expected_summary))
    # Ledger-only inference is not authentication of the original qc_nonconstant observation.
    return {**counts, "technical_blocked_without_severity": sum(
        row["technical_qc_pass"] is False and row["severity_level"] == 0 for row in triage),
        "constant_image_route_inferred": sum(row["technical_qc_pass"] is False
            and "decode_failure" not in row["reasons"] and "nonfinite_pixels" not in row["reasons"] for row in triage)}
