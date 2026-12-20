"""Synthetic complete-copy comparisons; no source provenance, real receipt or upload claim."""
import copy
import json

import numpy as np
import pytest

from cxr_audit.cloud.allowlist import CloudPolicyError
from cxr_audit.cloud.staging import compare_training_copy, plan_transport_rows

SECRET = b"synthetic-local-secret-for-tests!"
HEADS = ["Y_pcgr_core", "Y_aux_synthetic"]


def fixture(n=6):
    source = [{"source_id": f"synthetic-private-source-{i:02d}",
               "canvas": np.full((512, 512), i / 32, dtype=np.float32),
               "outer_fold": i % 5, "labels": [i % 2, 1], "label_mask": [1, 1],
               "boxes": [[-0.0, 0.123456789012345, 10.000000000000002, 12.5]]} for i in range(n)]
    plan = plan_transport_rows([r["source_id"] for r in source], SECRET, partition="train", shard_size=2)
    shards = {index: np.stack([source[a.source_position]["canvas"] for a in plan if a.shard == index])
              for index in sorted({a.shard for a in plan})}
    copied = [{"upload_key": a.upload_key, "partition": "train", "shard": a.shard, "offset": a.offset,
               "shape": [512, 512], "dtype": "float32", **{
                   key: copy.deepcopy(source[a.source_position][key])
                   for key in ("outer_fold", "labels", "label_mask", "boxes")}} for a in plan]
    return source, copied, shards


def compare(data, secret=SECRET):
    return compare_training_copy(*data, secret, head_order=HEADS, shard_size=2)


def test_actual_synthetic_repacking_compares_all_rows_without_private_output_or_admission():
    data = fixture(23)
    out = compare(data)
    assert out["rows_compared"] == 23 and out["shards_compared"] == 12
    assert out["hmac_positions_recomputed"] and out["all_supplied_pixels_bitwise_equal"]
    assert out["all_supplied_labels_masks_geometry_folds_equal"]
    assert out["status"] == "CONTENT_EQUAL_NOT_ACCEPTED"
    for field in ("original_source_authenticated", "source_receipt_binding_verified", "complete_frozen_heads_verified",
                  "saved_fold_provenance_verified", "actual_copy_files_snapshot_verified",
                  "shared_acceptance_receipt_written", "analysis_eligible", "upload_authorized"):
        assert out[field] is False
    serialized = json.dumps(out)
    assert all(row["source_id"] not in serialized for row in data[0])
    assert all(row["upload_key"] not in serialized for row in data[1])
    assert SECRET.decode() not in serialized
    assert data[0][0]["boxes"][0][0] == 0 and np.signbit(data[0][0]["boxes"][0][0])


@pytest.mark.parametrize("change", ["key", "source_id", "position", "fold", "labels", "mask", "box_precision",
    "box_sign", "canvas", "dtype", "private_column", "missing_row", "extra_shard", "extra_canvas", "partition"])
def test_structurally_plausible_wrong_copies_refuse_without_private_diagnostics(change):
    data = fixture()
    source, rows, shards = data
    row = rows[0]
    if change == "key": row["upload_key"] = "f" * 64
    elif change == "source_id": source[0]["source_id"] += "-changed"
    elif change == "position": row["offset"] = 1
    elif change == "fold": row["outer_fold"] = (row["outer_fold"] + 1) % 5
    elif change == "labels": row["labels"][0] = 1 - row["labels"][0]
    elif change == "mask": row["label_mask"][1], row["labels"][1] = 0, 0
    elif change == "box_precision": row["boxes"] = np.asarray(row["boxes"], dtype=np.float32)
    elif change == "box_sign": row["boxes"][0][0] = 0.0
    elif change == "canvas": shards[0][0, 0, 0] = np.nextafter(shards[0][0, 0, 0], np.float32(1))
    elif change == "dtype": shards[0] = shards[0].astype(np.float64)
    elif change == "private_column": row["source_id"] = "synthetic-private-should-not-transfer"
    elif change == "missing_row": rows.pop()
    elif change == "extra_shard": shards[3] = np.zeros((1, 512, 512), dtype=np.float32)
    elif change == "extra_canvas": shards[0] = np.concatenate([shards[0], shards[0][:1]])
    else: row["partition"] = "validation_select"
    with pytest.raises(CloudPolicyError) as error:
        compare(data)
    assert all(r["source_id"] not in str(error.value) for r in source)
    assert SECRET.decode() not in str(error.value)


def test_source_sort_order_and_keys_alone_cannot_prove_copied_content():
    source, rows, shards = fixture()
    shards[0][[0, 1]] = shards[0][[1, 0]]
    with pytest.raises(CloudPolicyError, match="pixels differ"):
        compare((source, rows, shards))
    # A different secret does not become valid just because the payload is intact.
    with pytest.raises(CloudPolicyError, match="HMAC"):
        compare(fixture(), secret=b"different synthetic key material!!")


def test_row_after_twenty_is_compared_and_boolean_fold_refuses():
    data = fixture(23)
    last = data[1][-1]
    data[2][last["shard"]][last["offset"], 511, 511] = np.float32(0.999)
    with pytest.raises(CloudPolicyError, match="pixels differ"):
        compare(data)
    data = fixture()
    data[1][0]["outer_fold"] = True
    with pytest.raises(CloudPolicyError, match="fold"):
        compare(data)


def test_masked_source_labels_and_malformed_private_fields_refuse():
    data = fixture()
    data[0][0]["label_mask"][1] = 0
    with pytest.raises(CloudPolicyError, match="labels or masks"):
        compare(data)
    data = fixture()
    data[0][0]["boxes"] = {"synthetic-private-value": "not geometry"}
    with pytest.raises(CloudPolicyError) as error:
        compare(data)
    assert "synthetic-private-value" not in str(error.value)
