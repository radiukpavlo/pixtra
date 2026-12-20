"""Synthetic duplicate controls without sealed images or identity disclosure."""
import copy
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import test_stream1_padchest_adapter as adapter
from PIL import Image

from cxr_audit.data.duplicate_control import (
    PIXEL_HASH_ALGORITHM,
    native_pixel_sha256,
    training_duplicate_summary,
)
from cxr_audit.data.padchest_gr import BindingError, inspect_image, load_release
from cxr_audit.data.padchest_tables import build_training_tables


@pytest.fixture
def release_fixture(tmp_path):
    return adapter.release_fixture.__wrapped__(tmp_path)


def test_native_hash_ignores_storage_but_not_values_or_shape():
    a = np.arange(12, dtype=np.uint16).reshape(3, 4)
    digest = native_pixel_sha256(a)
    assert native_pixel_sha256(a.astype(">u2")) == digest
    assert native_pixel_sha256(a.astype(np.uint8)) == digest
    assert native_pixel_sha256(np.asfortranarray(a)) == digest
    assert native_pixel_sha256(a.reshape(4, 3)) != digest
    assert native_pixel_sha256(a * 256) != digest
    assert native_pixel_sha256(a[:, ::-1]) != digest


@pytest.mark.parametrize("pixels", [np.zeros((0, 3), dtype=np.uint8), np.zeros((2, 3, 1), dtype=np.uint8),
                                    np.zeros((2, 3), dtype=float), np.zeros((2, 3), dtype=bool),
                                    np.array([[-1]], dtype=np.int32), np.array([[65536]], dtype=np.uint32)])
def test_native_hash_rejects_ambiguous_decoding(pixels):
    with pytest.raises(ValueError, match="Duplicate hashing"):
        native_pixel_sha256(pixels)


def rewrite_image_receipts(root, config, binding):
    path = root / "images.json"
    images = json.loads(path.read_text())
    for image in images:
        image["source"] = adapter.receipt(root / image["image_id"], root)
    path.write_text(json.dumps(images))
    binding["runtime"]["image_manifest"] = adapter.receipt(path, root)
    config.write_text(json.dumps(binding))


def test_s01_detects_reencoding_and_cross_patient_duplicates_without_dropping_rows(release_fixture, tmp_path):
    root, config, binding = release_fixture
    original = root / "synthetic0.png"
    (root / "synthetic1.png").write_bytes(original.read_bytes())
    with Image.open(original) as image:
        image.save(root / "synthetic2.png", compress_level=0)
    assert (root / "synthetic2.png").read_bytes() != original.read_bytes()
    rewrite_image_receipts(root, config, binding)
    out = tmp_path / "duplicates"
    report = build_training_tables(load_release(config, root=root), out)
    summary = report["duplicate_inventory"]
    assert report["included"] == 3 and report["excluded"] == 0
    assert summary["status"] == "REQUIRES_DISPOSITION" and summary["rows_removed"] == 0
    assert summary["counts"]["exact_file"] == {"groups": 1, "rows_in_duplicate_groups": 2, "cross_patient_groups": 1}
    assert summary["counts"]["decoded_pixel"] == {"groups": 1, "rows_in_duplicate_groups": 3, "cross_patient_groups": 1}
    inventory = pq.read_table(out / "duplicate_inventory_padchest_gr_train.parquet").to_pylist()
    assert [r["sample_id"] for r in inventory] == sorted(r["sample_id"] for r in inventory)
    assert len({r["decoded_pixel_sha256"] for r in inventory}) == 1
    assert all(r["split"] == "train" for r in inventory)
    assert "duplicate_control" in report["pending_checks"]
    assert summary["across_partitions_and_cohorts"] == "NOT_CHECKED_SEALED"
    assert not summary["analysis_eligible"]
    assert "duplicate_inventory_padchest_gr_train.parquet" in report["files"]
    public = json.dumps(report)
    assert all(r["sample_id"] not in public and r["patient_id"] not in public for r in inventory)
    assert all(r["decoded_pixel_sha256"] not in public for r in inventory)


def test_decode_failure_retains_file_receipt_with_no_pixel_hash(release_fixture, tmp_path):
    root, config, binding = release_fixture
    (root / "synthetic2.png").write_bytes(b"synthetic corrupt PNG")
    rewrite_image_receipts(root, config, binding)
    out = tmp_path / "failed-decode"
    report = build_training_tables(load_release(config, root=root), out)
    summary = report["duplicate_inventory"]
    assert summary["rows"] == 3 and summary["decoded_rows"] == 2
    assert report["included"] == 2 and report["excluded"] == 1
    rows = pq.read_table(out / "duplicate_inventory_padchest_gr_train.parquet").to_pylist()
    excluded = [r for r in rows if r["decode_status"] == "DECODE_FAILURE"]
    assert len(excluded) == 1 and excluded[0]["decoded_pixel_sha256"] is None
    assert excluded[0]["exact_file_sha256"] == adapter.receipt(root / "synthetic2.png", root)["sha256"]


def test_source_hash_verification_precedes_pixel_hashing(release_fixture, monkeypatch):
    root, _, _ = release_fixture
    source = adapter.receipt(root / "synthetic0.png", root)
    (root / "synthetic0.png").write_bytes(b"changed")
    monkeypatch.setattr("cxr_audit.data.padchest_gr.native_pixel_sha256", lambda _: pytest.fail("unverified pixels"))
    with pytest.raises(BindingError, match="SHA-256 mismatch"):
        inspect_image(root, source, {"width": 10, "height": 10})


def test_summary_does_not_treat_same_patient_duplicates_as_cross_patient():
    row = {"dataset": "padchest_gr", "split": "train", "sample_id": "padchest_gr/a", "patient_id": "padchest_gr/p",
           "exact_file_sha256": "a" * 64, "decoded_pixel_sha256": "b" * 64,
           "decode_status": "DECODED", "pixel_hash_algorithm": PIXEL_HASH_ALGORITHM}
    summary = training_duplicate_summary([row, {**row, "sample_id": "padchest_gr/b"}])
    assert summary["counts"]["decoded_pixel"]["cross_patient_groups"] == 0
    assert summary["counts"]["decoded_pixel"]["groups"] == 1
    for update in ({"split": "test"}, {"sample_id": "a"}, {"decoded_pixel_sha256": None},
                   {"pixel_hash_algorithm": "wrong"}, {"exact_file_sha256": "BAD"}):
        invalid = copy.deepcopy(row)
        invalid.update(update)
        with pytest.raises(ValueError):
            training_duplicate_summary([invalid])
    with pytest.raises(ValueError, match="repeats"):
        training_duplicate_summary([row, row])
