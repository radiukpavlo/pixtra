"""Synthetic-only QC scope, sampling, display provenance and pending review."""
import copy
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import test_stream1_padchest_adapter as adapter
from PIL import Image
from test_stream1_mask_diagnostics import mask_row

from cxr_audit.cli import build_parser
from cxr_audit.data import qc_panels
from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT
from cxr_audit.data.padchest_gr import BindingError, cohort_build, load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.provenance.hashing import sha256_file


def meta(index=0):
    return {"dataset": "padchest_gr", "split": "train", "sample_id": f"padchest_gr/synthetic-{index}",
            "qc_decode_ok": True, "qc_finite": True, "qc_nonconstant": True, "projection": "PA",
            "age_years": 42, "sex": "F"}


def test_exact_severity_boundaries_and_missing_checks_remain_explicit():
    result = qc_panels.triage(meta(), {"passed": True, "reasons": [], "lung_area_fraction": .05, "lr_asymmetry": .60})
    assert result["severity_level"] == 0 and result["reasons"] == []
    assert result["unassessed"] == ["letterbox_padding_gt_0.25", "monochrome1_inverted", "pixel_spacing_absent"]
    upper = qc_panels.triage(meta(), {"passed": True, "reasons": [], "lung_area_fraction": .70, "lr_asymmetry": 0})
    assert upper["severity_level"] == 0
    flagged = qc_panels.triage({**meta(), "projection": "AP_HORIZONTAL", "sex": None},
                             {"passed": False, "reasons": ["MASK_LR_ASYMMETRY"], "lung_area_fraction": .701, "lr_asymmetry": .601})
    assert flagged["severity_level"] == 3
    assert set(flagged["reasons"]) == {"mask_qc_fail", "lung_area_fraction_gt_0.70", "lung_asymmetry_gt_0.60", "view_AP_HORIZONTAL", "age_or_sex_unavailable"}
    assert qc_panels.triage(meta(), {"passed": False, "reasons": [], "lung_area_fraction": .049})["severity"] == "high"
    assert qc_panels.triage(meta(), None, excluded="DECODE_FAILURE")["severity"] == "critical"
    assert qc_panels.triage({**meta(), "qc_finite": False}, {"passed": False, "reasons": ["MASK_MISSING"]})["severity"] == "critical"


@pytest.mark.parametrize("bad", [{"split": "test"}, {"split": "validation_select"}, {"dataset": "rsna"}, {"qc_finite": 1}])
def test_scope_or_unbound_boolean_refused(bad):
    with pytest.raises(BindingError):
        qc_panels.triage({**meta(), **bad}, {"passed": True, "reasons": []})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 1.1, True])
def test_invalid_qc_measurement_refused(value):
    with pytest.raises(BindingError, match="finite fraction"):
        qc_panels.triage(meta(), {"passed": False, "reasons": [], "lung_area_fraction": value})


def test_sampling_is_order_independent_and_includes_all_high_and_critical():
    population = [qc_panels.triage(meta(index), {"passed": True, "reasons": []}) for index in range(100)]
    policy = qc_panels.load_qc_policy()
    initial = qc_panels.select_panels(population, policy)
    outside = [row["sample_id"] for row in initial if not row["selected"]][:2]
    for row in population:
        if row["sample_id"] in outside:
            row.update(severity="critical", severity_level=4, reasons=["decode_failure"])
    chosen = qc_panels.select_panels(population, policy)
    assert chosen == qc_panels.select_panels(population[::-1], policy)
    assert sum(row["random_selected"] for row in chosen) == 60
    assert sum(row["selected"] for row in chosen) == 62
    assert sum(row["mandatory_selected"] for row in chosen) == 2
    with pytest.raises(BindingError, match="unique"):
        qc_panels.select_panels([population[0], population[0]], policy)


def test_configured_sample_count_and_policy_validation(monkeypatch):
    policy = qc_panels.load_qc_policy()
    smaller = copy.deepcopy(policy)
    smaller["qc_panels"]["random_per_split_per_cohort"] = 2
    monkeypatch.setattr(qc_panels, "load_yaml", lambda _: smaller)
    assert qc_panels.load_qc_policy() == smaller
    rows = [qc_panels.triage(meta(index), {"passed": True, "reasons": []}) for index in range(5)]
    assert sum(row["selected"] for row in qc_panels.select_panels(rows, smaller)) == 2
    for change in ({"random_per_split_per_cohort": True}, {"include_all_high_and_critical": False}, {"adjudication_default": "approved"}):
        bad = copy.deepcopy(policy)
        bad["qc_panels"].update(change)
        monkeypatch.setattr(qc_panels, "load_yaml", lambda _, bad=bad: bad)
        with pytest.raises(BindingError, match="QC severity/panel"):
            qc_panels.load_qc_policy()


def test_candidate_writes_hash_bound_pending_review_without_rendering(tmp_path, monkeypatch):
    root, config, _ = adapter.release_fixture.__wrapped__(tmp_path)
    monkeypatch.setattr(qc_panels, "render_panel", lambda *args: pytest.fail("Unexpected image rendering"))
    report = build_training_tables(load_release(config, root=root), tmp_path / "built")
    summary = report["qc"]
    assert (summary["population"], summary["selected"], summary["mandatory_selected"], summary["rendered"], summary["adjudicated"]) == (3, 3, 3, 0, 0)
    assert summary["severity_counts"] == {"high": 3} and not summary["analysis_eligible"]
    assert summary["sealed_partitions"] == "NOT_READ"
    manual = pq.read_table(tmp_path / "built/qc/manual_review.parquet").to_pylist()
    assert all(row["adjudication"] == "pending_review" and row["panel_status"] == "PENDING_RENDER" for row in manual)
    assert all(row["panel_sha256"] is None for row in manual)
    assert all(row["sample_id"] not in json.dumps(summary) for row in manual)
    assert not (tmp_path / "built/qc/panels").exists()
    for name in ("qc/triage.parquet", "qc/manual_review.parquet", "qc/summary.json"):
        assert report["files"][name] == sha256_file(tmp_path / "built" / name)
    assert "full_QC_panels_and_manual_review" in report["pending_checks"]


def render_fixture(tmp_path):
    root, config, binding = adapter.release_fixture.__wrapped__(tmp_path)
    images = json.loads((root / "images.json").read_text())
    pixels = np.linspace(0, 65535, 100, dtype=np.uint16).reshape(10, 10)
    Image.fromarray(pixels).save(root / "synthetic0.png")
    (root / "synthetic2.png").write_bytes(b"synthetic undecodable PNG")
    for image in images:
        image["source"] = adapter.receipt(root / image["image_id"], root)
    (root / "images.json").write_text(json.dumps(images))
    binding["runtime"]["image_manifest"] = adapter.receipt(root / "images.json", root)
    source = root / "masks.csv"
    source.write_text(adapter.csv_text([{**mask_row(), "Dice RCA (Mean)": "0.6"}]))
    binding["runtime"].update(mask_source=adapter.receipt(source, root),
                             mask_decoder={"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True})
    config.write_text(json.dumps(binding))
    return root, config


def test_rendered_native_overlays_and_decode_failure_are_never_adjudicated(tmp_path):
    root, config = render_fixture(tmp_path)
    out = tmp_path / "built"
    report = build_training_tables(load_release(config, root=root), out, render_qc=True)
    assert report["included"] == 2 and report["excluded"] == 1
    assert report["qc"]["rendered"] == 3 and report["qc"]["adjudicated"] == 0
    manual = pq.read_table(out / "qc/manual_review.parquet").to_pylist()
    assert [row["severity_level"] for row in manual] == [3, 3, 4]
    for row in manual:
        panel = out / "qc" / row["panel_path"]
        assert sha256_file(panel) == row["panel_sha256"]
        assert sha256_file(panel.with_suffix(".json")) == row["panel_receipt_sha256"]
        with Image.open(panel) as image:
            assert image.size == (2000, 1200)
        receipt = json.loads(panel.with_suffix(".json").read_text())
        assert receipt["adjudication"] == "pending_review"
        assert receipt["display"]["mask_resampling"] is False
        assert receipt["display"]["inversion_applied"] is False
    first = json.loads((out / "qc" / manual[0]["panel_path"]).with_suffix(".json").read_text())
    assert first["mask_display_status"] == "display_only_not_quality_approval"
    assert first["native_official_boxes"] == [[1., 2., 6., 8.]]
    assert first["display"]["vmax"] == 65535
    assert first["registry_values"]["mask_lung_area_fraction__state"] == "QC_BLOCKED"
    assert report["mask_diagnostics"]["geometry_gate_pass"] == 0


def test_failed_mask_display_is_explicit_and_not_resampled():
    masks, status = qc_panels._visual_masks({**mask_row(), "Width": "11"}, (10, 10))
    assert not masks and status == "dimension_mismatch_no_overlay"
    masks, status = qc_panels._visual_masks({**mask_row(), "Left Lung": "999 10"}, (10, 10))
    assert not masks and status == "invalid_rle_no_overlay"


def test_render_cli_mode_cannot_be_combined_with_nonconstruction_modes(monkeypatch):
    options = vars(build_parser().parse_args(["S01", "--run-id", "synthetic", "--render-qc"]))
    assert options["render_qc"] is True
    monkeypatch.setattr("cxr_audit.data.padchest_gr.require_clean_checkout", lambda: pytest.fail("No source setup expected"))
    for mode in ("schema_only", "verify_folds"):
        with pytest.raises(BindingError, match="QC rendering requires"):
            cohort_build(run_id="synthetic", render_qc=True, **{mode: True})


def test_panel_rejects_sealed_scope_before_image_access(tmp_path, monkeypatch):
    monkeypatch.setattr(qc_panels, "verify_source", lambda *args: pytest.fail("Sealed source was accessed"))
    with pytest.raises(BindingError, match="training scope"):
        qc_panels.render_panel({"meta": {**meta(), "split": "test"}}, meta(), tmp_path, tmp_path / "panel.png")


def test_existing_manual_review_is_preserved(tmp_path):
    out = tmp_path / "qc"
    out.mkdir()
    record = out / "manual_review.parquet"
    record.write_bytes(b"synthetic prior review evidence")
    with pytest.raises(BindingError, match="preserved"):
        qc_panels.write_qc_bundle([], root=tmp_path, out=out, policy=qc_panels.load_qc_policy(), render=False)
    assert record.read_bytes() == b"synthetic prior review evidence"


def test_mask_source_drift_preserves_pending_panels_and_refuses_publication(tmp_path, monkeypatch):
    root, config = render_fixture(tmp_path)
    original = qc_panels.render_panel
    calls = 0

    def change_source(*args):
        nonlocal calls
        result = original(*args)
        calls += 1
        if calls == 1:
            (root / "masks.csv").write_bytes(b"synthetic changed mask source")
        return result

    monkeypatch.setattr(qc_panels, "render_panel", change_source)
    with pytest.raises(BindingError):
        build_training_tables(load_release(config, root=root), tmp_path / "built", render_qc=True)
    assert not (tmp_path / "built").exists()
    assert len(list((tmp_path / "built.pending/qc/panels").glob("*.png"))) == 3
    assert (root / "masks.csv").read_bytes() == b"synthetic changed mask source"
    assert not (tmp_path / "built.pending/B_padchest_gr.manifest.json").exists()


def test_qc_policy_drift_refuses_publication(tmp_path, monkeypatch):
    from cxr_audit.data import padchest_tables

    root, config, _ = adapter.release_fixture.__wrapped__(tmp_path)
    policy = qc_panels.load_qc_policy()
    changed = copy.deepcopy(policy)
    changed["qc_panels"]["random_per_split_per_cohort"] = 59
    values = iter([policy, changed])
    monkeypatch.setattr(padchest_tables, "load_qc_policy", lambda: next(values))
    with pytest.raises(BindingError, match="QC configuration changed"):
        build_training_tables(load_release(config, root=root), tmp_path / "built")
    assert not (tmp_path / "built").exists()
    assert (tmp_path / "built.pending/qc/manual_review.parquet").exists()
