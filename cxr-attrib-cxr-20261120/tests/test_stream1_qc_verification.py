"""Synthetic ledger mechanics, without files, observations or admission."""
from __future__ import annotations

import copy

import pytest

from cxr_audit.data import qc_panels as qc
from cxr_audit.data.qc_verification import QCInspectionError, verify_qc_ledgers
from cxr_audit.provenance.hashing import sha256_json


def fixture(tmp_path):
    policy = qc.load_qc_policy()
    jobs = []
    for i in range(65):
        meta = {"sample_id": f"synthetic-{i:03}", "dataset": "padchest_gr", "split": "train",
                "qc_decode_ok": True, "qc_finite": True, "qc_nonconstant": True,
                "projection": "PA", "age_years": 50, "sex": "F"}
        row = qc.triage(meta, {"passed": True, "reasons": []})
        jobs.append({"meta": meta, "triage": row, "mask_source": None})
    # Put a high and a critical row outside the random selection.
    initially = qc.select_panels([j["triage"] for j in jobs], policy)
    outside = [r["sample_id"] for r in initially if not r["random_selected"]][:2]
    excluded, high = [j for j in jobs if j["meta"]["sample_id"] in outside]
    excluded["triage"] = qc.triage(excluded["meta"], None, excluded="DECODE_FAILURE")
    high["triage"] = qc.triage(high["meta"], {"passed": False, "reasons": ["MASK_MISSING"]})
    constant = next(j for j in jobs if j["meta"]["sample_id"] not in outside)
    constant["meta"]["qc_nonconstant"] = False
    constant["triage"] = qc.triage(constant["meta"], {"passed": True, "reasons": []})
    out = tmp_path / "qc"
    summary = qc.write_qc_bundle(jobs, root=tmp_path, out=out, policy=policy, render=False)
    import pyarrow.parquet as pq
    return pq.read_table(out / "triage.parquet").to_pylist(), pq.read_table(out / "manual_review.parquet").to_pylist(), summary, policy


def test_real_producer_ledgers_recompute_60_random_and_all_high_critical(tmp_path):
    rows, manual, summary, policy = fixture(tmp_path)
    result = verify_qc_ledgers(rows, manual, summary, policy)
    assert result == {"population": 65, "selected": 62, "random_selected": 60,
                      "mandatory_selected": 2, "rendered": 0, "adjudicated": 0,
                      "technical_blocked_without_severity": 1, "constant_image_route_inferred": 1}
    assert "synthetic-" not in str(result)
    assert not summary["analysis_eligible"]


@pytest.mark.parametrize("case", ["rank", "random", "mandatory", "selected", "missing_row", "duplicate",
                                  "severity", "bool_level", "unknown_reason", "abort_reason", "summary_count",
                                  "summary_bool_count", "limitations", "unassessed", "scope", "manual_value",
                                  "manual_missing", "panel_path", "pending_hash", "rendered_missing_hash", "extra_field"])
def test_tampered_ledger_or_summary_refused(tmp_path, case):
    rows, manual, summary, policy = fixture(tmp_path)
    if case == "rank": rows[0]["selection_rank_sha256"] = "0" * 64
    elif case == "random": rows[0]["random_selected"] = not rows[0]["random_selected"]
    elif case == "mandatory": rows[0]["mandatory_selected"] = not rows[0]["mandatory_selected"]
    elif case == "selected": rows[0]["selected"] = not rows[0]["selected"]
    elif case == "missing_row": rows.pop()
    elif case == "duplicate": rows.append(copy.deepcopy(rows[-1]))
    elif case == "severity": rows[0]["severity"] = "critical"
    elif case == "bool_level": rows[0]["severity_level"] = False
    elif case == "unknown_reason": rows[0]["reasons"] = ["invented"]
    elif case == "abort_reason": rows[0]["reasons"] = ["identifier_mismatch"]
    elif case == "summary_count": summary["population"] += 1
    elif case == "summary_bool_count": summary["adjudicated"] = False
    elif case == "limitations": summary["limitations"] = []
    elif case == "unassessed": rows[0]["unassessed"] = []
    elif case == "scope": rows[0]["split"] = "test"
    elif case == "manual_value": manual[0]["adjudication"] = "approved"
    elif case == "manual_missing": manual.pop()
    elif case == "panel_path": manual[0]["panel_path"] = "../escape.png"
    elif case == "pending_hash": manual[0]["panel_sha256"] = "0" * 64
    elif case == "rendered_missing_hash": manual[0]["panel_status"] = "RENDERED"
    elif case == "extra_field": summary["accepted"] = True
    before = copy.deepcopy((rows, manual, summary, policy))
    with pytest.raises(QCInspectionError):
        verify_qc_ledgers(rows, manual, summary, policy)
    assert (rows, manual, summary, policy) == before


def test_render_hash_declarations_only_count_no_panel_authentication(tmp_path):
    rows, manual, summary, policy = fixture(tmp_path)
    manual[0].update(panel_status="RENDERED", panel_sha256="0" * 64, panel_receipt_sha256="1" * 64)
    summary["rendered"] = 1
    assert verify_qc_ledgers(rows, manual, summary, policy)["rendered"] == 1
    assert summary["policy_sha256"] == sha256_json(policy)
    # This helper does not open the panel and cannot publish any acceptance.


def rewrite_consistent(rows, manual, summary, policy):
    """Attack fixture: keep ranks, selected copies and summary consistent."""
    from collections import Counter

    rows[:] = qc.select_panels(rows, policy)
    old = {row["sample_id"]: row for row in manual}
    manual[:] = [{**row, **{k: old[row["sample_id"]][k] for k in
                ("adjudication", "panel_status", "panel_path", "panel_sha256", "panel_receipt_sha256")}}
                for row in rows if row["selected"]]
    summary.update(severity_counts=dict(Counter(row["severity"] for row in rows)),
                   reason_counts=dict(Counter(v for row in rows for v in row["reasons"])),
                   unassessed_counts=dict(Counter(v for row in rows for v in row["unassessed"])))


@pytest.mark.parametrize("case", ["decode_technical", "decode_view", "unknown_unassessed", "missing_always",
                                  "mask_conflict", "view_conflict", "nonfinite_technical",
                                  "lung_area_unassessed", "lung_asymmetry_unassessed", "lung_area_both"])
def test_impossible_routes_refused_even_with_consistent_manual_and_summary(tmp_path, case):
    rows, manual, summary, policy = fixture(tmp_path)
    row = next(r for r in rows if "decode_failure" in r["reasons"])
    if case == "decode_technical": row["technical_qc_pass"] = True
    elif case == "decode_view": row["reasons"].append("view_AP")
    elif case == "unknown_unassessed": row["unassessed"].append("invented_check")
    elif case == "missing_always": row["unassessed"].remove("pixel_spacing_absent")
    elif case.startswith("lung_"):
        row = next(r for r in rows if "mask_missing" in r["reasons"])
        if case == "lung_area_unassessed":
            row["reasons"].append("lung_area_fraction_lt_0.05")
            row["unassessed"].append("lung_area_fraction")
        elif case == "lung_asymmetry_unassessed":
            row["reasons"].append("lung_asymmetry_gt_0.60")
            row["unassessed"].append("lr_asymmetry")
        else:
            row["reasons"].extend(["lung_area_fraction_lt_0.05", "lung_area_fraction_gt_0.70"])
    elif case in {"mask_conflict", "view_conflict"}:
        row = next(r for r in rows if "mask_missing" in r["reasons"])
        if case == "mask_conflict": row["reasons"].append("mask_qc_fail")
        else: row["reasons"].extend(["view_AP", "view_AP_HORIZONTAL"])
    else:
        row["reasons"] = ["nonfinite_pixels"]
        row["technical_qc_pass"] = True
        row["unassessed"] = ["letterbox_padding_gt_0.25", "monochrome1_inverted", "pixel_spacing_absent"]
    row["reasons"].sort()
    row["unassessed"].sort()
    rewrite_consistent(rows, manual, summary, policy)
    with pytest.raises(QCInspectionError):
        verify_qc_ledgers(rows, manual, summary, policy)


def test_ledger_cannot_authenticate_constant_observation_without_source_metadata(tmp_path):
    rows, manual, summary, policy = fixture(tmp_path)
    constant = next(r for r in rows if r["technical_qc_pass"] is False and not r["reasons"])
    constant["technical_qc_pass"] = True
    rewrite_consistent(rows, manual, summary, policy)
    # Indistinguishable from a valid passing row in this ledger alone. Capture must bind metadata/B/S02.
    assert verify_qc_ledgers(rows, manual, summary, policy)["constant_image_route_inferred"] == 0
