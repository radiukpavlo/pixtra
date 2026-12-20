"""Synthetic-only mask quality denominators, canonical receipts and source-policy tests."""
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import test_stream1_padchest_adapter as adapter

from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT, decode_masks
from cxr_audit.data.mask_diagnostics import mask_receipt, summarize_masks
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.semantics.build_b import extract, synthetic_record
from cxr_audit.semantics.geometry import MaskPolicy


def rle(mask):
    positions = np.flatnonzero(mask.ravel())
    runs = []
    for position in positions:
        if runs and position == runs[-1][0] + runs[-1][1] - 1:
            runs[-1][1] += 1
        else:
            runs.append([int(position) + 1, 1])
    return " ".join(str(value) for run in runs for value in run)


def mask_row():
    left, right, heart = (np.zeros((10, 10), dtype=bool) for _ in range(3))
    left[2:9, 6:9] = True
    right[2:9, 1:4] = True
    heart[3:6, 7:9] = True
    return {"ImageID": "synthetic0.png", "Dice RCA (Mean)": "0.8", "Height": "10", "Width": "10",
            "Left Lung": rle(left), "Right Lung": rle(right), "Heart": rle(heart)}


def test_decoder_consumes_the_passed_quality_policy():
    row = {**mask_row(), "Dice RCA (Mean)": "0.65"}
    relaxed = decode_masks(row, width=10, height=10, orientation_verified=True, policy=MaskPolicy(.6, .1, .01))
    assert relaxed["decode_sha256"] and relaxed["side_check"] == "passed"
    stricter = decode_masks(mask_row(), width=10, height=10, orientation_verified=True, policy=MaskPolicy(.85, .1, .01))
    assert stricter["qc_reason"] == "MASK_QC_FAIL" and stricter["decode_sha256"] is None
    assert decode_masks(row, width=10, height=10, orientation_verified=True)["qc_reason"] == "MASK_QC_FAIL"


def test_canonical_mask_companion_includes_missing_and_low_quality_rows(tmp_path):
    root, config, binding = adapter.release_fixture.__wrapped__(tmp_path)
    source = root / "masks.csv"
    source.write_text(adapter.csv_text([mask_row(), {**mask_row(), "ImageID": "synthetic1.png", "Dice RCA (Mean)": "0.6"}]))
    binding["runtime"].update(mask_source=adapter.receipt(source, root),
                              mask_decoder={"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True})
    config.write_text(json.dumps(binding))
    out = tmp_path / "built"
    report = build_training_tables(load_release(config, root=root), out)
    path = out / "chexmask/mask_records_padchest_gr.parquet"
    table = pq.read_table(path)
    rows = table.to_pylist()
    assert len(rows) == 3 and [r["sample_id"] for r in rows] == sorted(r["sample_id"] for r in rows)
    assert [r["mask_available"] for r in rows] == [True, True, False]
    assert rows[0]["geometry_qc_pass"] and rows[0]["observed_e3m_cells"] > 0
    assert rows[0]["decoder_commit"] == DECODER_COMMIT
    assert rows[1]["qc_reasons"] == ["MASK_QC_FAIL"] and rows[1]["decode_sha256"] is None
    assert rows[2]["qc_reasons"] == ["MASK_MISSING"] and rows[2]["dice_rca_mean"] is None
    assert rows[2]["height"] is None and rows[2]["width"] is None
    assert report["files"]["chexmask/mask_records_padchest_gr.parquet"] == sha256_file(path)
    summary = report["mask_diagnostics"]
    overall = summary["by_cohort"]["padchest_gr"]
    assert (overall["rows"], overall["with_quality"], overall["missing_quality"]) == (3, 2, 1)
    assert overall["mean"] == pytest.approx(.7) and overall["q25"] == pytest.approx(.65)
    assert summary["by_observed_core_value"]["true"]["mean"] == .8
    assert summary["by_observed_core_value"]["false"]["mean"] == .6
    assert summary["by_opacity_core_state"]["OBSERVED"]["with_quality"] == 2
    assert summary["dice_gate_pass"] == summary["geometry_gate_pass"] == 1
    assert summary["qc_reason_counts"] == {"MASK_MISSING": 1, "MASK_QC_FAIL": 1}
    assert "real_mask_QC_diagnostics" in report["pending_checks"]
    assert summary["sealed_partitions"] == "NOT_READ" and not summary["analysis_eligible"]
    assert all(r["sample_id"] not in json.dumps(summary) for r in rows)


def synthetic_receipt(*, technical_ok=True, mask=None):
    record = synthetic_record()
    record["meta"].update(sample_id="padchest_gr/synthetic", image_id="synthetic", image_width=10, image_height=10,
                           qc_orientation_verified=True, qc_nonconstant=technical_ok)
    record["mask_record"] = mask
    row, lineage, _ = extract(record)
    return record, row, lineage, mask_receipt(record, row, lineage, {"sha256": "a" * 64} if mask else None)


def test_technical_qc_keeps_mask_reason_provenance_and_null_distribution():
    _, row, lineage, receipt = synthetic_receipt(technical_ok=False)
    assert row["mask_lung_area_fraction__state"] == "QC_BLOCKED"
    assert lineage["mask_available"]["mask_qc"]["reasons"] == ["MASK_MISSING"]
    summary = summarize_masks([receipt])
    assert summary["technical_gate_pass"] == 0
    dist = summary["by_opacity_core_state"]["QC_BLOCKED"]
    assert dist["with_quality"] == 0 and dist["missing_quality"] == 1
    assert all(dist[k] is None for k in ("mean", "min", "q25", "median", "q75", "max"))


def test_dimension_failed_masks_remain_in_quality_denominator():
    mask = decode_masks({**mask_row(), "Width": "11"}, width=10, height=10, orientation_verified=True)
    _, _, _, receipt = synthetic_receipt(mask=mask)
    assert receipt["mask_qc_pass"] and not receipt["geometry_qc_pass"]
    summary = summarize_masks([receipt])
    assert summary["by_cohort"]["padchest_gr"]["mean"] == .8
    assert summary["qc_reason_counts"] == {"MASK_DIMENSION_MISMATCH": 1}


def test_diagnostics_refuse_scope_duplication_and_impossible_evidence():
    record, row, lineage, receipt = synthetic_receipt()
    for invalid in ([receipt, receipt], [{**receipt, "split": "test"}], [{**receipt, "dice_rca_mean": float("nan")} ]):
        with pytest.raises(BindingError):
            summarize_masks(invalid)
    row["mask_lung_area_fraction__evidence"] = "E3M_MASK_GEOMETRY"
    row["mask_lung_area_fraction__state"] = "OBSERVED"
    with pytest.raises(BindingError, match="Observed E3M"):
        mask_receipt(record, row, lineage, None)
