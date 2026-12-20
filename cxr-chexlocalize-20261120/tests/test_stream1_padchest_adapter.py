"""Synthetic-only S01 source, sealing, label and typed-storage acceptance controls."""
import copy
import csv
import io
import json
import zipfile

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from cxr_audit.data.padchest_gr import (
    BindingError,
    cohort_build,
    load_release,
    normalize_study,
    restricted_path,
)
from cxr_audit.data.padchest_tables import build_training_tables, write_typed_b
from cxr_audit.data.splits import LeakageError
from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json
from cxr_audit.semantics.build_b import extract, synthetic_record


def receipt(path, root):
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def csv_text(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


@pytest.fixture
def release_fixture(tmp_path):
    root = tmp_path / "restricted"
    root.mkdir()
    studies, master, projection, images = [], [], [], []
    for i in range(3):
        name, study = f"synthetic{i}.png", f"synthetic-study-{i}"
        Image.fromarray(np.arange(100, dtype=np.uint16).reshape(10, 10) + i).save(root / name)
        images.append({"image_id": name, "width": 10, "height": 10, "orientation_verified": True,
                       "source": receipt(root / name, root)})
        findings = ([{"abnormal": True, "sentence_en": "Synthetic positive.",
                      "labels": ["consolidation"], "locations": ["right"], "boxes": [[0.1, 0.2, 0.6, 0.8]],
                      "extra_boxes": [[0.2, 0.2, 0.7, 0.8]]}] if i == 0 else
                    [{"abnormal": False, "sentence_en": "Synthetic unmatched negative."}])
        studies.append({"StudyID": study, "ImageID": name, "findings": findings})
        master.append({"StudyID": study, "ImageID": name, "PatientID": f"synthetic-p{i}", "split": "train",
                       "label_group": "Consolidation" if i == 0 else "Normal", "PatientAge": "42",
                       "PatientSex_DICOM": "F", "Year": "2018"})
        projection.append({"ImageID": name, "Projection": "PA", "MethodProjection": "Manual review of DICOM fields"})
    # No sealed outcome file is mounted; only label-free partition metadata exists.
    split_rows = [{key: row[key] for key in ("StudyID", "ImageID", "PatientID", "split")} for row in master]
    split_rows.append({"StudyID": "synthetic-sealed", "ImageID": "sealed.png",
                       "PatientID": "synthetic-sealed-p", "split": "test"})
    (root / "split_index.csv").write_text(csv_text(split_rows))
    (root / "reports.json").write_text(json.dumps(studies))
    with zipfile.ZipFile(root / "master.zip", "w") as archive:
        archive.writestr("master.csv", csv_text(master))
    (root / "projection.csv").write_text(csv_text(projection))
    (root / "images.json").write_text(json.dumps(images))
    landmarks = []
    for i in range(2):
        path = root / f"synthetic-landmark-{i}.json"
        path.write_text(json.dumps({"synthetic": i}))
        landmarks.append({**receipt(path, root), "orientation_verified": True, "box_frame_verified": True})
    binding = {"cohort": "padchest_gr", "status": "frozen",
               "negative_sentence_whitelist": {"status": "frozen", "entries": []},
               "runtime": {"training_source_contract": {"schema": "cxr_audit.padchest_training_sources/1", "scope": "train_only",
                                                        "split_index": receipt(root / "split_index.csv", root)},
                           "core_label_tokens": ["alveolar pattern", "consolidation", "infiltrates"],
                           "sources": {"annotations": receipt(root / "reports.json", root),
                                      "patient_mapping": receipt(root / "master.zip", root),
                                      "projection": receipt(root / "projection.csv", root)},
                           "master_member": "master.csv", "dataset_version": "synthetic",
                           "image_manifest": receipt(root / "images.json", root),
                           "box_frame": "normalized_xyxy_pixel_edges", "landmark_receipts": landmarks,
                           "supported_features": synthetic_record()["supported_features"]}}
    config = tmp_path / "binding.json"
    config.write_text(json.dumps(binding))
    return root, config, binding


def test_separated_sources_keep_training_findings_and_sealed_metadata_counts(release_fixture):
    root, config, _ = release_fixture
    release = load_release(config, root=root)
    assert len(release.studies) == 3
    assert release.sealed_counts == {"test": 1}
    assert len(release.projections) == 3
    assert [ref["role"] for ref in release.source_refs] == ["annotations", "patient_mapping", "projection", "split_index"]


def test_source_hash_mismatch_refuses_without_disclosing_source(release_fixture):
    root, config, _ = release_fixture
    (root / "reports.json").write_text("private sentinel must not appear")
    with pytest.raises(BindingError, match="SHA-256 mismatch") as error:
        load_release(config, root=root)
    assert "private sentinel" not in str(error.value)


def test_unfrozen_binding_is_rejected_before_source_open(tmp_path):
    binding = tmp_path / "binding.json"
    binding.write_text('{"cohort":"padchest_gr","status":"partially_bound_on_mount"}')
    with pytest.raises(BindingError, match="not frozen"):
        load_release(binding, root=tmp_path / "does-not-exist")


def test_cross_partition_patient_is_refused(release_fixture):
    root, config, binding = release_fixture
    path = root / "split_index.csv"
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    rows[-1]["PatientID"] = rows[0]["PatientID"]
    path.write_text(csv_text(rows))
    binding["runtime"]["training_source_contract"]["split_index"] = receipt(path, root)
    config.write_text(json.dumps(binding))
    with pytest.raises(LeakageError):
        load_release(config, root=root)


def test_normalization_preserves_arbitration_and_exact_negatives(release_fixture):
    root, config, binding = release_fixture
    release = load_release(config, root=root)
    info = {"image_width": 10, "image_height": 10, "orientation_verified": True,
            "qc_finite": True, "qc_nonconstant": True}
    study = release.studies[0]
    record, quarantine = normalize_study(study, release.master[study["StudyID"]],
                                         release.projections[study["ImageID"]], info, binding, release.source_refs)
    assert not quarantine
    assert record["findings"][0]["boxes"] == [[1., 2., 6., 8.]]
    assert record["findings"][0]["extra_boxes"] == [[2., 2., 7., 8.]]
    assert record["findings"][0]["source_locator"] == "/0/findings/0"
    assert record["meta"]["stored_bit_depth"] is None
    binding["negative_sentence_whitelist"]["entries"] = [{"sentence_en": "Synthetic no consolidation.",
                                                         "labels": ["consolidation"]}]
    study["findings"].append({"abnormal": False, "sentence_en": "Synthetic no consolidation."})
    record, _ = normalize_study(study, release.master[study["StudyID"]],
                                release.projections[study["ImageID"]], info, binding, release.source_refs)
    row, _, label = extract(record)
    assert row["opacity_core__state"] == "CONFLICT"
    assert label["value"] is None
    with pytest.raises(BindingError, match="orientation"):
        normalize_study(study, release.master[study["StudyID"]], release.projections[study["ImageID"]],
                        {**info, "orientation_verified": False}, binding, release.source_refs)


def test_typed_storage_and_independent_labels(release_fixture, tmp_path, monkeypatch):
    root, config, _ = release_fixture
    from cxr_audit.data import padchest_tables
    # Synthetic threshold boundary; production still loads frozen min=100.
    monkeypatch.setattr(padchest_tables, "load_yaml", lambda _: {"heads": {"min_positive_train_studies": 1}})
    out = tmp_path / "training"
    report = build_training_tables(load_release(config, root=root), out)
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert report["included"] == 3 and report["excluded"] == 0 and report["sealed_studies"] == {"test": 1}
    assert report["quarantined_negative_sentences"] == 2
    assert report["core_label_counts"] == {"1": 1, "0": 2}
    assert report["auxiliary_head_counts"] == {"Y_aux_consolidation": 1}
    assert report["heads_status"] == "CANDIDATE_NOT_FROZEN"
    assert report["head_definitions"] == [
        {"id": "Y_pcgr_core", "kind": "core", "reference_feature": "opacity_core", "source_category": None},
        {"id": "Y_aux_consolidation", "kind": "auxiliary", "source_category": "Consolidation",
         "positive_train_studies": 1},
    ]
    table = pq.read_table(out / "train/B_padchest_gr.parquet")
    assert table.num_columns == 248 and table.num_rows == 3
    labels = pq.read_table(out / "train/Y_padchest_gr.parquet").to_pylist()
    assert [row["Y_aux_consolidation"] for row in labels] == [1, 0, 0]
    assert pq.read_table(out / "B_padchest_gr.provenance.parquet").num_rows == 3 * (75 + 23)
    normalized = [json.loads(line) for line in (out / "normalized_padchest_gr_train.jsonl").read_text().splitlines()]
    for record in normalized:
        refs = record["source_refs"]
        assert len({ref["role"] for ref in refs}) == len(refs)
        assert {ref["role"] for ref in refs} == {"annotations", "patient_mapping", "projection", "split_index", "image", "image_frame_manifest"}
        frame_ref, = [ref for ref in refs if ref["role"] == "image_frame_manifest"]
        assert frame_ref["source_kind"] == "image_frame_manifest" and frame_ref["sha256"] == sha256_file(root / "images.json")
    for path, digest in report["files"].items():
        assert sha256_file(out / path) == digest
    with pytest.raises(BindingError, match="already exists"):
        build_training_tables(load_release(config, root=root), out)


def test_invalid_semantic_null_or_row_order_cannot_be_written(tmp_path):
    row, _, _ = extract(synthetic_record())
    bad = copy.deepcopy(row)
    bad["pleural_effusion__value"] = False
    with pytest.raises(BindingError, match="state/null"):
        write_typed_b([bad], tmp_path / "bad.parquet")
    with pytest.raises(BindingError, match="unique and sorted"):
        write_typed_b([row, row], tmp_path / "duplicate.parquet")


@pytest.mark.parametrize("path", ["../outside", "__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/outside", "/outside", "x/../../outside",
                                   "PadChest_GR_progression_prior_studies/prior.json", ".env", "secrets/key"])
def test_forbidden_source_paths_never_open(tmp_path, path):
    with pytest.raises(BindingError):
        restricted_path(tmp_path, path)


def test_schema_only_cli_entry_writes_no_cohort_data(tmp_path, monkeypatch):
    from cxr_audit.data import padchest_gr

    monkeypatch.setattr(padchest_gr, "require_clean_checkout", lambda: {"commit": "a" * 40, "dirty": False})
    result = cohort_build(run_id="synthetic-schema-only", out=tmp_path / "schemas", schema_only=True)
    assert result["status"] == "BLOCKED_DATA_ACCESS"
    assert not list((tmp_path / "schemas").glob("*.parquet"))


def test_fractional_counts_and_nonfinite_metadata_are_not_coerced(tmp_path):
    row, _, _ = extract(synthetic_record())
    row["box_n__value"] = 1.5
    with pytest.raises(BindingError, match="Nonintegral"):
        write_typed_b([row], tmp_path / "fractional.parquet")
    row["box_n__value"] = 0
    row["age_years"] = float("nan")
    with pytest.raises(BindingError, match="numeric"):
        write_typed_b([row], tmp_path / "nan.parquet")


def test_stage_parser_errors_cannot_echo_restricted_identifiers(tmp_path, monkeypatch):
    from cxr_audit.data import padchest_gr

    def malformed(*args, **kwargs):
        raise KeyError("PRIVATE_SYNTHETIC_IMAGE_IDENTIFIER")

    monkeypatch.setattr(padchest_gr, "require_clean_checkout", lambda: {"commit": "a" * 40, "dirty": False})
    monkeypatch.setattr(padchest_gr, "load_release", malformed)
    with pytest.raises(BindingError, match="source validation/build failed") as error:
        cohort_build(run_id="synthetic-privacy", out=tmp_path / "privacy")
    assert "PRIVATE_SYNTHETIC_IMAGE_IDENTIFIER" not in str(error.value)


def test_reference_frame_and_fold_contract(release_fixture, tmp_path):
    root, config, _ = release_fixture
    out = tmp_path / "contract"
    report = build_training_tables(load_release(config, root=root), out)
    refs = pq.read_table(out / "train/reference_geometry_padchest_gr.parquet").to_pylist()
    assert refs[0]["official_boxes"] == [[1., 2., 6., 8.]]
    assert refs[0]["coordinate_frame"] == "native_xyxy_pixel_edges"
    assert refs[0]["image_width"] == refs[0]["image_height"] == 10
    assert refs[1]["official_boxes"] == [] and refs[1]["box_state"] == "OBSERVED"
    assert report["ordered_row_sha256"] == hash_ids(r["sample_id"] for r in refs)
    config_record = json.loads((out / "B_padchest_gr.config.json").read_text())
    assert report["registry_sha256"] == config_record["registry_sha256"]
    allocations = pq.read_table(out / "train_allocations.parquet").to_pylist()
    assignments = sorted(({"patient_id": r["patient_id"], "outer_fold": r["outer_fold"]}
                          for r in allocations), key=lambda r: r["patient_id"])
    manifest = json.loads((out / "train_allocations.manifest.json").read_text())
    assert report["fold_manifest_sha256"] == manifest["fold_manifest_sha256"] == sha256_json(assignments)
    assert manifest["file_sha256"] == sha256_file(out / "train_allocations.parquet")
    assert manifest["status"] == "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
    from cxr_audit.data.split_policy import load_split_policy

    config_record = json.loads((out / "B_padchest_gr.config.json").read_text())
    assert report["split_config_sha256"] == manifest["split_config_sha256"] == config_record["split_config_sha256"] == load_split_policy().sha256
    assert report["split_config_hash_encoding"] == "sha256_file_bytes"
    assert report["reference_geometry"]["canvas_transform_status"] == "PENDING_S02"
    assert report["head_order"] == ["Y_pcgr_core"]
    assert report["schema"] == "cxr_audit.s01_B_contract/2"
    assert set(report["partition_files"]) == {"train"}
    expected = {"B_padchest_gr.parquet", "Y_padchest_gr.parquet", "reference_geometry_padchest_gr.parquet"}
    assert set(report["partition_files"]["train"]) == expected
    for name, entry in report["partition_files"]["train"].items():
        assert not (out / name).exists()
        assert name not in report["files"]
        path = out / "train" / name
        table = pq.read_table(path)
        assert entry["sha256"] == sha256_file(path) == report["files"]["train/" + name]
        assert entry["rows"] == len(table) == 3
        assert entry["ordered_row_sha256"] == hash_ids(table["sample_id"].to_pylist())
    assert not any((out / p).exists() for p in ("validation_select", "validation_gate", "test"))


def test_unlocalized_reference_is_null_not_empty_negative(release_fixture, tmp_path):
    root, config, binding = release_fixture
    source = root / "reports.json"
    studies = json.loads(source.read_text())
    studies[0]["findings"][0]["boxes"] = []
    source.write_text(json.dumps(studies))
    binding["runtime"]["sources"]["annotations"] = receipt(source, root)
    config.write_text(json.dumps(binding))
    out = tmp_path / "unlocalized"
    build_training_tables(load_release(config, root=root), out)
    refs = pq.read_table(out / "train/reference_geometry_padchest_gr.parquet").to_pylist()
    assert refs[0]["box_state"] == "NOT_LOCALIZABLE"
    assert refs[0]["official_boxes"] is None
    assert refs[1]["box_state"] == "OBSERVED" and refs[1]["official_boxes"] == []


def test_s01_candidate_to_local_s02_preserves_pending_acceptance(release_fixture, tmp_path):
    from cxr_audit.data.padchest_canvas import build_padchest_cache

    root, config, _ = release_fixture
    s01 = tmp_path / "s01-canvas-input"
    source = build_training_tables(load_release(config, root=root), s01)
    result = build_padchest_cache(source_manifest=s01 / "B_padchest_gr.manifest.json",
                                 data_root=root, out=tmp_path / "s02-local")
    assert result["included"] == source["included"] == 3
    assert result["source_pending_checks"] == source["pending_checks"]
    assert result["analysis_eligible"] is False


def test_split_config_change_during_build_refuses_before_output(release_fixture, tmp_path, monkeypatch):
    from dataclasses import replace

    from cxr_audit.data import padchest_tables
    from cxr_audit.data.split_policy import load_split_policy

    root, config, _ = release_fixture
    original = load_split_policy()
    snapshots = iter([original, replace(original, sha256="0" * 64)])
    monkeypatch.setattr(padchest_tables, "load_split_policy", lambda: next(snapshots))
    out = tmp_path / "changed-policy"
    with pytest.raises(BindingError, match="Split configuration changed"):
        build_training_tables(load_release(config, root=root), out)
    assert not out.exists() and not out.with_name(out.name + ".pending").exists()
