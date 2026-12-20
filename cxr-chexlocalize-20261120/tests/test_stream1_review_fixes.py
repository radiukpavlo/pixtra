"""Regressions for the other-vendor S01 review; synthetic sources only."""
import copy
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from test_stream1_padchest_adapter import receipt
from test_stream1_padchest_adapter import release_fixture as source_release

release_fixture = source_release

from cxr_audit.data import padchest_tables
from cxr_audit.data.padchest_gr import BindingError, inspect_image, load_release
from cxr_audit.data.splits import anchor_rows, select_anchors
from cxr_audit.provenance.hashing import hash_ids
from cxr_audit.semantics.build_b import extract, synthetic_record
from cxr_audit.semantics.geometry import mask_shape_qc
from cxr_audit.semantics.registry import load_registry
from cxr_audit.transition import metrics


@pytest.mark.parametrize("mode", ["RGB", "P", "1"])
def test_non_grayscale_png_contract_errors_are_not_decode_exclusions(tmp_path, mode):
    path = tmp_path / "synthetic.png"
    Image.new(mode, (8, 8)).save(path)
    with pytest.raises(BindingError, match="single-channel"):
        inspect_image(tmp_path, receipt(path, tmp_path), {"width": 8, "height": 8})


def test_corrupt_image_is_decode_failure_but_png_depth_is_not_dicom_depth(tmp_path):
    path = tmp_path / "synthetic.png"
    path.write_bytes(b"synthetic corrupt image")
    assert inspect_image(tmp_path, receipt(path, tmp_path), {}) == {"excluded": "DECODE_FAILURE"}
    Image.fromarray(np.arange(64, dtype=np.uint16).reshape(8, 8)).save(path)
    assert inspect_image(tmp_path, receipt(path, tmp_path), {"width": 8, "height": 8})["decoded_png_bit_depth"] == 16


def test_corrupted_export_is_detected_by_independent_raw_master_check(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": {"min_positive_train_studies": 1}})
    original = padchest_tables._table

    def corrupt(rows, schema, path):
        original(rows, schema, path)
        if path.name == "Y_padchest_gr.parquet":
            saved = pq.read_table(path).to_pylist()
            saved[0]["Y_aux_consolidation"] = 0
            pq.write_table(pa.Table.from_pylist(saved, schema=schema), path)

    monkeypatch.setattr(padchest_tables, "_table", corrupt)
    with pytest.raises(BindingError, match="auxiliary-label recomputation"):
        padchest_tables.build_training_tables(load_release(config, root=root), tmp_path / "out")
    assert (tmp_path / "out.pending/train/Y_padchest_gr.parquet").exists()
    assert not (tmp_path / "out").exists()


def test_mutated_normalized_category_cannot_change_selected_heads(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    release = load_release(config, root=root)
    release.master[release.studies[0]["StudyID"]][0]["label_group"] = "Synthetic wrong category"
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": {"min_positive_train_studies": 1}})
    with pytest.raises(BindingError, match="head selection"):
        padchest_tables.build_training_tables(release, tmp_path / "out")


@pytest.mark.parametrize("al,ar,passed,reason", [(250, 250, True, None), (3500, 3500, True, None),
    (400, 100, True, None), (249, 250, False, "MASK_LUNG_AREA_OUT_OF_RANGE"),
    (3501, 3500, False, "MASK_LUNG_AREA_OUT_OF_RANGE"), (401, 100, False, "MASK_LR_ASYMMETRY")])
def test_mask_qc_boundaries(al, ar, passed, reason):
    left, right = (np.zeros(10000, dtype=bool) for _ in range(2))
    left[:al], right[al:al + ar] = True, True
    qc = mask_shape_qc(left.reshape(100, 100), right.reshape(100, 100), 100, 100)
    assert qc["passed"] is passed
    assert qc["reasons"] == ([] if reason is None else [reason])


def test_mask_shape_failure_blocks_all_mask_features_and_retains_image_orientation():
    record = synthetic_record(negative_category=True)
    record["meta"]["qc_orientation_verified"] = True
    left, right, heart = (np.zeros((100, 100), dtype=bool) for _ in range(3))
    left[:, 60:] = True
    right[:, :40] = True
    heart[40:60, 65:75] = True
    record["mask_record"] = {"dice_rca_mean": .9, "height": 100, "width": 100,
        "side_check": "passed", "left": left, "right": right, "heart": heart}
    row, lineage, _ = extract(record)
    assert row["mask_qc_pass"] is True and row["qc_orientation_verified"] is True
    for f in load_registry()["features"]:
        if f["family"] == "mask_geometry":
            assert row[f["name"] + "__state"] == "QC_BLOCKED"
            assert "MASK_LUNG_AREA_OUT_OF_RANGE" in lineage[f["name"]]["mask_qc"]["reasons"]
    assert row["box_union_fraction__value"] == 0


def test_cohort_unsupported_binding_and_disallowed_device_evidence_refuse(tmp_path):
    record = synthetic_record()
    record["supported_features"].append("edema")
    with pytest.raises(ValueError, match="cohort evidence"):
        extract(record)
    record = synthetic_record()
    feature = next(f for f in load_registry()["features"] if f["name"] == "device_electrical")
    record["findings"] = [{"finding_id": "synthetic/device", "assertion": "absent",
        "evidence_tier": "E2L_REPORT_LLM", "labels": feature["pcgr_tokens"]}]
    with pytest.raises(ValueError, match="disallowed"):
        extract(record)
    row, _, _ = extract(synthetic_record(negative_category=True))
    row["device_electrical__evidence"] = "E2L_REPORT_LLM"
    with pytest.raises(BindingError, match="disallowed"):
        padchest_tables.write_typed_b([row], tmp_path / "bad.parquet")


def test_derived_feature_does_not_override_explicit_unsupported_binding():
    record = synthetic_record(negative_category=True)
    record["supported_features"].remove("support_devices_any")
    row, _, _ = extract(record)
    assert row["support_devices_any__state"] == "UNSUPPORTED"


def test_one_anchor_implementation_and_canonical_id_hash(tmp_path):
    patients, samples = ["synthetic/p", "synthetic/p", "synthetic/q"], ["synthetic/a", "synthetic/b", "synthetic/c"]
    assert metrics.anchor_rows is anchor_rows
    selected = select_anchors({"synthetic/p": samples[:2], "synthetic/q": samples[2:]})
    assert anchor_rows(patients, samples).tolist() == [selected[p] == s for p, s in zip(patients, samples, strict=True)]
    np.testing.assert_array_equal(anchor_rows(patients[::-1], samples[::-1]), anchor_rows(patients, samples)[::-1])
    row, _, _ = extract(synthetic_record())
    assert padchest_tables.write_typed_b([copy.deepcopy(row)], tmp_path / "B.parquet") == hash_ids([row["sample_id"]])


@pytest.mark.parametrize("field,token", [("labels", "Consolidation"), ("labels", " consolidation "),
                                        ("locations", "Right"), ("locations", " right ")])
def test_positive_token_drift_refuses_before_false_negative(release_fixture, tmp_path, field, token):
    root, config, _ = release_fixture
    release = load_release(config, root=root)
    release.studies[0]["findings"][0][field] = [token]
    with pytest.raises(BindingError, match="casing or whitespace"):
        padchest_tables.build_training_tables(release, tmp_path / "drift")


def test_unregistered_positive_inventory_is_local_and_blocks_acceptance(release_fixture, tmp_path):
    root, config, _ = release_fixture
    release = load_release(config, root=root)
    release.studies[0]["findings"][0]["labels"].append("synthetic unregistered finding")
    out = tmp_path / "inventory"
    report = padchest_tables.build_training_tables(release, out)
    inventory = json.loads((out / "unregistered_positive_token_inventory.json").read_text())
    assert inventory["items"] == [{"field": "labels", "token": "synthetic unregistered finding", "count": 1,
                                   "disposition": "PENDING_SOURCE_DISPOSITION"}]
    assert report["unregistered_positive_token_types"] == 1
    assert "positive_token_inventory_disposition" in report["pending_checks"]
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert "synthetic unregistered finding" not in str(report)


def test_core_label_mismatch_is_a_hard_failure(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    monkeypatch.setattr(padchest_tables, "independent_core_label", lambda *a, **kw: 0)
    with pytest.raises(BindingError, match="core-label recomputation"):
        padchest_tables.build_training_tables(load_release(config, root=root), tmp_path / "core-mismatch")


@pytest.mark.parametrize("bad_binding", ["unsupported", "device_whitelist", "aux_whitelist"])
def test_source_binding_evidence_refusals(release_fixture, tmp_path, bad_binding):
    root, config, _ = release_fixture
    release = load_release(config, root=root)
    if bad_binding == "unsupported":
        release.binding["runtime"]["supported_features"].append("edema")
        message = "cohort evidence sources"
    else:
        token = "NSG tube" if bad_binding == "device_whitelist" else "goiter"
        release.binding["negative_sentence_whitelist"]["entries"] = [{"sentence_en": "Synthetic exact negative.", "labels": [token]}]
        message = "disallowed cohort evidence tier"
    with pytest.raises(BindingError, match=message):
        padchest_tables.build_training_tables(release, tmp_path / "binding-refusal")


def test_mask_policy_consumes_frozen_config_and_changes_only_synthetic_threshold_checks(monkeypatch):
    from cxr_audit import config
    from cxr_audit.semantics.geometry import MaskPolicy, load_mask_policy, mask_geometry
    policy = load_mask_policy()
    assert (policy.quality_threshold, policy.zone_threshold, policy.side_threshold) == (.70, .10, .01)
    monkeypatch.setattr(config, "load_yaml", lambda _: {"chexmask": {
        "quality_threshold": .95, "zone_threshold": .75, "side_threshold": .75}})
    changed = load_mask_policy()
    assert changed == MaskPolicy(.95, .75, .75)
    left, right, heart = (np.zeros((100, 100), dtype=bool) for _ in range(3))
    left[10:90, 60:90], right[10:90, 10:40], heart[40:60, 65:75] = True, True, True
    args = {"left_lung": left, "right_lung": right, "width": 100, "height": 100}
    baseline = mask_geometry([[60, 10, 61, 90]], **args, policy=policy)
    alternate = mask_geometry([[60, 10, 61, 90]], **args, policy=changed)
    assert baseline["mask_box_side_left"] and not alternate["mask_box_side_left"]
    baseline = mask_geometry([[60, 10, 75, 90]], **args, policy=policy)
    alternate = mask_geometry([[60, 10, 75, 90]], **args, policy=changed)
    assert baseline["mask_zone_count"] == 3 and alternate["mask_zone_count"] == 0
    record = synthetic_record(negative_category=True)
    record["mask_record"] = {"dice_rca_mean": .9, "height": 100, "width": 100,
        "side_check": "passed", "left": left, "right": right, "heart": heart}
    assert extract(record, mask_policy=policy)[0]["mask_qc_pass"]
    assert not extract(record, mask_policy=changed)[0]["mask_qc_pass"]


@pytest.mark.parametrize("bad", [float("nan"), -0.1, 1.1, True])
def test_mask_policy_refuses_invalid_thresholds(bad):
    from cxr_audit.semantics.geometry import MaskPolicy
    with pytest.raises(ValueError):
        MaskPolicy(bad, .1, .01)
