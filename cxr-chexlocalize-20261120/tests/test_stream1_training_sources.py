"""Synthetic source-separation contracts; no sealed outcome file is needed."""
import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
import test_stream1_padchest_adapter as adapter
from test_stream1_mask_diagnostics import mask_row

from cxr_audit.data import padchest_gr, padchest_tables
from cxr_audit.data.chexmask import DECODER_COMMIT, DECODER_FORMAT
from cxr_audit.data.padchest_gr import BindingError, _csv, load_release
from cxr_audit.data.padchest_tables import build_training_tables
from cxr_audit.provenance.hashing import sha256_json


def fixture(tmp_path):
    return adapter.release_fixture.__wrapped__(tmp_path)


@pytest.mark.parametrize("contract", [None, {}, {"schema": "old", "scope": "train_only", "split_index": {}},
                                     {"schema": "cxr_audit.padchest_training_sources/1", "scope": "mixed", "split_index": {}},
                                     {"schema": "cxr_audit.padchest_training_sources/1", "scope": "train_only", "split_index": {}, "approved": True}])
def test_missing_or_ambiguous_partition_contract_refuses_before_source_hashing(tmp_path, monkeypatch, contract):
    root, config, binding = fixture(tmp_path)
    binding["runtime"]["training_source_contract"] = contract
    config.write_text(json.dumps(binding))
    monkeypatch.setattr(padchest_gr, "verify_source", lambda *args: pytest.fail("Payload touched before scope binding"))
    with pytest.raises(BindingError, match="source separation"):
        load_release(config, root=root)


def test_extra_split_index_column_refused_before_any_row_is_parsed(tmp_path, monkeypatch):
    class HeaderOnly(io.StringIO):
        def __next__(self):
            if self.tell():
                pytest.fail("Outcome-bearing split-index row was parsed")
            return super().__next__()

    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: HeaderOnly("StudyID,ImageID,PatientID,split,label_group\n"))
    with pytest.raises(BindingError, match="label-free"):
        _csv(tmp_path / "index.csv", columns=padchest_gr.SPLIT_INDEX_COLUMNS)


@pytest.mark.parametrize("mutation", ["duplicate_study", "duplicate_image", "missing_id", "bad_split", "no_train"])
def test_invalid_label_free_index_refuses_before_training_payload_hash(tmp_path, monkeypatch, mutation):
    root, config, binding = fixture(tmp_path)
    path = root / "split_index.csv"
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    if mutation == "duplicate_study":
        rows.append({**rows[0], "ImageID": "synthetic-other"})
    elif mutation == "duplicate_image":
        rows.append({**rows[0], "StudyID": "synthetic-other"})
    elif mutation == "missing_id":
        rows[0]["PatientID"] = ""
    elif mutation == "bad_split":
        rows[0]["split"] = "validation_select"
    else:
        for row in rows:
            row["split"] = "test"
    path.write_text(adapter.csv_text(rows))
    ref = adapter.receipt(path, root)
    binding["runtime"]["training_source_contract"]["split_index"] = ref
    config.write_text(json.dumps(binding))
    original = padchest_gr.verify_source

    def verify_index_only(source_root, receipt):
        assert receipt == ref, "Training payload hashed before validating split index"
        return original(source_root, receipt)

    monkeypatch.setattr(padchest_gr, "verify_source", verify_index_only)
    with pytest.raises(BindingError):
        load_release(config, root=root)


@pytest.mark.parametrize("role", ["annotations", "patient_mapping", "projection"])
@pytest.mark.parametrize("change", ["sealed_row", "missing_training_row"])
def test_training_payload_requires_exact_train_membership(tmp_path, role, change):
    root, config, binding = fixture(tmp_path)
    source = binding["runtime"]["sources"][role]
    path = root / source["path"]
    if role == "annotations":
        rows = json.loads(path.read_text())
        if change == "sealed_row":
            rows.append({"StudyID": "synthetic-sealed", "DO_NOT_NORMALIZE": "PRIVATE_SYNTHETIC_SENTINEL"})
        else:
            rows.pop()
        path.write_text(json.dumps(rows))
    elif role == "patient_mapping":
        with zipfile.ZipFile(path) as archive:
            rows = list(csv.DictReader(io.StringIO(archive.read("master.csv").decode())))
        if change == "sealed_row":
            rows.append({**rows[0], "StudyID": "synthetic-sealed", "ImageID": "sealed.png", "split": "test",
                         "PatientID": "synthetic-sealed-p", "label_group": "PRIVATE_SYNTHETIC_SENTINEL"})
        else:
            rows.pop()
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("master.csv", adapter.csv_text(rows))
    else:
        rows = list(csv.DictReader(io.StringIO(path.read_text())))
        if change == "sealed_row":
            rows.append({**rows[0], "ImageID": "sealed.png"})
        else:
            rows.pop()
        path.write_text(adapter.csv_text(rows))
    binding["runtime"]["sources"][role] = adapter.receipt(path, root)
    config.write_text(json.dumps(binding))
    with pytest.raises(BindingError) as error:
        load_release(config, root=root)
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)
    assert "sealed.png" not in str(error.value)


def test_training_metadata_identity_must_match_split_index(tmp_path):
    root, config, binding = fixture(tmp_path)
    path = root / "master.zip"
    with zipfile.ZipFile(path) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("master.csv").decode())))
    rows[0]["PatientID"] = "synthetic-wrong-patient"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("master.csv", adapter.csv_text(rows))
    binding["runtime"]["sources"]["patient_mapping"] = adapter.receipt(path, root)
    config.write_text(json.dumps(binding))
    with pytest.raises(BindingError, match="admitted split index"):
        load_release(config, root=root)


def test_training_frame_inventory_rejects_nontraining_entry_before_images(tmp_path, monkeypatch):
    root, config, binding = fixture(tmp_path)
    path = root / "images.json"
    images = json.loads(path.read_text())
    images.append({**images[0], "image_id": "sealed.png"})
    path.write_text(json.dumps(images))
    binding["runtime"]["image_manifest"] = adapter.receipt(path, root)
    config.write_text(json.dumps(binding))
    release = load_release(config, root=root)
    monkeypatch.setattr(padchest_tables, "inspect_image", lambda *args: pytest.fail("Image accessed before frame scope check"))
    with pytest.raises(BindingError, match="Training image-frame inventory"):
        build_training_tables(release, tmp_path / "built")
    assert not (tmp_path / "built.pending").exists()


def test_s01_rejects_mixed_mask_source_before_any_mask_decode(tmp_path, monkeypatch):
    root, config, binding = fixture(tmp_path)
    source = root / "masks.csv"
    source.write_text(adapter.csv_text([mask_row(), {**mask_row(), "ImageID": "sealed.png", "Left Lung": "DO NOT DECODE"}]))
    binding["runtime"].update(mask_source=adapter.receipt(source, root),
                             mask_decoder={"commit": DECODER_COMMIT, "format": DECODER_FORMAT, "verified": True})
    config.write_text(json.dumps(binding))
    release = load_release(config, root=root)
    monkeypatch.setattr(padchest_tables, "decode_masks", lambda *args, **kwargs: pytest.fail("Mask decoded before scope validation"))
    with pytest.raises(BindingError, match="Training mask source"):
        build_training_tables(release, tmp_path / "built")
    assert not (tmp_path / "built.pending").exists()


def test_sealed_outcome_sources_are_absent_but_split_counts_and_train_labels_survive(tmp_path):
    root, config, binding = fixture(tmp_path)
    assert not (root / "sealed.png").exists()
    assert all(row["StudyID"] != "synthetic-sealed" for row in json.loads((root / "reports.json").read_text()))
    release = load_release(config, root=root)
    assert release.sealed_counts == {"test": 1}
    report = build_training_tables(release, tmp_path / "built")
    assert report["included"] == 3 and report["core_label_counts"] == {"1": 1, "0": 2}
    assert report["source_partition_status"] == "BOUND_TRAIN_ONLY_SOURCES"
    assert report["training_source_contract_sha256"] == sha256_json(binding["runtime"]["training_source_contract"])
    index, = [ref for ref in release.source_refs if ref["role"] == "split_index"]
    assert index["source_kind"] == "label_free_split_index"
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"


@pytest.mark.parametrize("image_id", [None, "sealed.png", "synthetic1.png"])
def test_annotation_image_identity_is_checked_before_projection_or_image_access(tmp_path, monkeypatch, image_id):
    root, config, binding = fixture(tmp_path)
    path = root / "reports.json"
    rows = json.loads(path.read_text())
    rows[0]["ImageID"] = image_id
    path.write_text(json.dumps(rows))
    binding["runtime"]["sources"]["annotations"] = adapter.receipt(path, root)
    config.write_text(json.dumps(binding))
    original = padchest_gr._csv

    def no_projection(path, *args, **kwargs):
        assert path.name != "projection.csv", "Projection rows read before annotation identity check"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(padchest_gr, "_csv", no_projection)
    with pytest.raises(BindingError, match="annotation image differs"):
        load_release(config, root=root)
