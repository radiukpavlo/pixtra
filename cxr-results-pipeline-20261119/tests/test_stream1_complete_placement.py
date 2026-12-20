"""Pure P3 invariants on explicit synthetic buffers; no actual-file acceptance claim."""
import copy
import hashlib
import io
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cxr_audit.cloud import complete_placement as cp
from cxr_audit.cloud import typed_transport as tt
from cxr_audit.cloud.staging import canonical_transfer_parquet, plan_transport_rows

SECRET = b"synthetic-only-placement-key-never-a-production-key"


def npy(array):
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False)
    return out.getvalue()


def table(rows):
    return canonical_transfer_parquet(pd.DataFrame(rows, columns=cp.CANVAS_COLUMNS))


@pytest.fixture
def supplied():
    heads = ["Y_pcgr_core", "Y_aux_synthetic"]
    train_ids = ["SYNTHETIC_PRIVATE_TRAIN_A", "SYNTHETIC_PRIVATE_TRAIN_B"]
    plan = plan_transport_rows(train_ids, SECRET, partition="train", shard_size=2)
    train_raw = npy(np.stack([np.full((512, 512), 0.1 + i / 10, dtype=np.float32) for i in range(2)]))
    digest = hashlib.sha256(train_raw).hexdigest()
    initial = {"schema": "cxr_audit.padchest_canvases/2", "dataset": "padchest_gr", "canvas": 512,
               "dtype": "float32", "heads": heads, "shards": [{"path": f"padchest_gr/train/{digest}.npy",
               "partition": "train", "n": 2, "bytes": len(train_raw), "sha256": digest}],
               "fold_manifest_sha256": "a" * 64, "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON",
               "train_rows_table_schema": tt.TABLE_SCHEMA}
    train_rows = [{"upload_key": item.upload_key, "partition": "train", "shard": item.shard,
                   "offset": item.offset, "shape": [512, 512], "dtype": "float32", "outer_fold": 0,
                   "labels": [1, 0], "label_mask": [1, 0], "box_state": "OBSERVED",
                   "boxes": [[1.0, 1.0, 2.0, 2.0]]} for item in plan]
    validation_ids = ["SYNTHETIC_PRIVATE_VAL_C", "SYNTHETIC_PRIVATE_VAL_A", "SYNTHETIC_PRIVATE_VAL_B"]
    source = np.stack([np.full((512, 512), 0.6 + i / 10, dtype=np.float32) for i in range(3)])
    source_rows = [{"source_id": sid, "shard": 0, "offset": i} for i, sid in enumerate(validation_ids)]
    val_plan = plan_transport_rows(validation_ids, SECRET, partition="validation_select", shard_size=2, start_index=1)
    placed, packed = [], {}
    for item in val_plan:
        placed.append({"upload_key": item.upload_key, "partition": "validation_select", "shard": item.shard,
                       "offset": item.offset, "shape": [512, 512], "dtype": "float32"})
        packed.setdefault(item.shard, []).append(source[item.source_position])
    return {"initial_descriptor_raw": (json.dumps(initial, sort_keys=True, indent=2) + "\n").encode(),
            "train_rows_raw": tt.encode(train_rows, heads), "train_shards": {0: train_raw},
            "validation_source_rows": source_rows, "validation_source_shards": {0: npy(source)},
            "validation_rows_raw": table(placed), "validation_shards": {k: npy(np.stack(v)) for k, v in packed.items()},
            "head_order": heads, "fold_manifest_sha256": "a" * 64, "secret": SECRET,
            "shard_size": 2, "start_index": 1}


def test_complete_prefix_and_all_placements_remain_nonadmitting_and_private(supplied):
    before = copy.deepcopy(supplied)
    result = cp.compare_complete_placement(**supplied)
    assert supplied == before
    initial = json.loads(supplied["initial_descriptor_raw"])
    content = result["canvas_descriptor"]["content"]
    assert content["shards"][:1] == initial["shards"]
    assert [entry["partition"] for entry in content["shards"]] == ["train", "validation_select", "validation_select"]
    assert content["heads"] == supplied["head_order"]
    assert result["train_rows_sha256"] == hashlib.sha256(supplied["train_rows_raw"]).hexdigest()
    assert (result["train_rows"], result["validation_rows"], result["rows_compared"]) == (2, 3, 5)
    assert result["train_prefix_preserved"] and result["all_supplied_validation_pixels_equal"]
    assert result["actual_file_snapshot_verified"] is False
    assert result["labels_assessed"] is False and result["label_key_bijection_verified"] is None
    assert all(result[k] is False for k in ("accepted_first_package_verified", "authorized_delta_verified",
        "protocol_tag_verified", "submitted_OSF_verified", "manifest_specific_HG9_verified", "final_heads_verified",
        "shared_acceptance_verified", "original_source_authenticated", "computational_QC_accepted",
        "final_acceptance", "actual_file_snapshot_verified", "validation_population_bound_to_s01",
        "patient_partition_disjointness_verified", "analysis_eligible", "upload_authorized"))
    encoded = (json.dumps(content, sort_keys=True, indent=2) + "\n").encode()
    assert hashlib.sha256(encoded).hexdigest() == result["canvas_descriptor"]["sha256"]
    assert len(encoded) == result["canvas_descriptor"]["bytes"] and not result["canvas_descriptor"]["accepted"]
    text = json.dumps(result)
    assert "SYNTHETIC_PRIVATE" not in text and SECRET.decode() not in text
    assert all(row["upload_key"] not in text for row in cp.decode_placement(supplied["validation_rows_raw"]))


@pytest.mark.parametrize("field,value", [("path", "renamed.npy"), ("partition", "validation_select"),
    ("n", 3), ("bytes", 42), ("sha256", "b" * 64)])
def test_no_train_prefix_entry_change_is_allowed(supplied, field, value):
    initial = json.loads(supplied["initial_descriptor_raw"])
    initial["shards"][0][field] = value
    supplied["initial_descriptor_raw"] = (json.dumps(initial, sort_keys=True, indent=2) + "\n").encode()
    with pytest.raises(cp.PlacementError):
        cp.compare_complete_placement(**supplied)


@pytest.mark.parametrize("change", ["start", "gap", "heads", "fold", "schema", "encoding", "source_missing",
    "source_duplicate", "source_repeated_id", "source_outcome", "pixel", "missing_copy", "repeat_digest", "cross_key",
    "wrong_offset", "extra_column", "wrong_order", "dtype"])
def test_complete_scope_and_exact_wire_refusals(supplied, change):
    if change == "start": supplied["start_index"] = 2
    elif change == "gap": supplied["validation_shards"] = {1: supplied["validation_shards"][1], 3: supplied["validation_shards"][2]}
    elif change == "heads": supplied["head_order"] = ["Y_pcgr_core"]
    elif change == "fold": supplied["fold_manifest_sha256"] = "b" * 64
    elif change in {"schema", "encoding"}:
        initial = json.loads(supplied["initial_descriptor_raw"])
        if change == "schema": initial["schema"] = "cxr_audit.padchest_canvases/1"
        supplied["initial_descriptor_raw"] = json.dumps(initial).encode()
    elif change == "source_missing": supplied["validation_source_rows"].pop()
    elif change == "source_duplicate": supplied["validation_source_rows"].append(copy.deepcopy(supplied["validation_source_rows"][0]))
    elif change == "source_repeated_id": supplied["validation_source_rows"][1]["source_id"] = supplied["validation_source_rows"][0]["source_id"]
    elif change == "source_outcome": supplied["validation_source_rows"][0]["labels"] = [1]
    elif change == "pixel":
        array = np.load(io.BytesIO(supplied["validation_shards"][1]), allow_pickle=False)
        array[0, 0, 0] = np.nextafter(array[0, 0, 0], np.float32(1))
        supplied["validation_shards"][1] = npy(array)
    elif change == "missing_copy": supplied["validation_shards"].pop(2)
    elif change == "repeat_digest": supplied["validation_shards"][1] = supplied["train_shards"][0]
    elif change in {"cross_key", "wrong_offset", "extra_column", "wrong_order"}:
        rows = cp.decode_placement(supplied["validation_rows_raw"])
        if change == "cross_key": rows[0]["upload_key"] = tt.decode(supplied["train_rows_raw"], supplied["head_order"])[0]["upload_key"]
        elif change == "wrong_offset": rows[0]["offset"] = 1
        elif change == "wrong_order": rows.reverse()
        else:
            frame = pd.DataFrame(rows)
            frame["labels"] = [[1, 0]] * len(rows)
            supplied["validation_rows_raw"] = canonical_transfer_parquet(frame)
        if change != "extra_column": supplied["validation_rows_raw"] = table(rows)
    else:
        array = np.load(io.BytesIO(supplied["validation_shards"][1]), allow_pickle=False)
        supplied["validation_shards"][1] = npy(array.astype(np.float64))
    with pytest.raises((cp.PlacementError, PermissionError)):
        cp.compare_complete_placement(**supplied)


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1, 1.1])
def test_nonfinite_or_out_of_range_source_is_never_a_passing_pixel(supplied, value):
    array = np.load(io.BytesIO(supplied["validation_source_shards"][0]), allow_pickle=False)
    array[0, 0, 0] = value
    supplied["validation_source_shards"][0] = npy(array)
    with pytest.raises(cp.PlacementError):
        cp.compare_complete_placement(**supplied)


@pytest.mark.parametrize("state", ["UNCERTAIN", "QC_BLOCKED", "NOT_LOCALIZABLE"])
def test_train_typed_null_geometry_is_preserved_byte_for_byte(supplied, state):
    rows = tt.decode(supplied["train_rows_raw"], supplied["head_order"])
    rows[0]["box_state"], rows[0]["boxes"] = state, None
    if state != "NOT_LOCALIZABLE": rows[0]["labels"][0] = rows[0]["label_mask"][0] = 0
    supplied["train_rows_raw"] = tt.encode(rows, supplied["head_order"])
    raw = supplied["train_rows_raw"]
    result = cp.compare_complete_placement(**supplied)
    assert supplied["train_rows_raw"] == raw and result["train_rows_sha256"] == hashlib.sha256(raw).hexdigest()
    assert tt.decode(raw, supplied["head_order"])[0]["boxes"] is None


def test_nullable_or_metadata_bearing_placement_refuses_even_if_values_match(supplied):
    rows = cp.decode_placement(supplied["validation_rows_raw"])
    schema = pa.schema([pa.field(field.name, field.type, nullable=True) for field in cp.placement_schema()])
    out = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), out)
    supplied["validation_rows_raw"] = out.getvalue()
    with pytest.raises(cp.PlacementError):
        cp.compare_complete_placement(**supplied)



def test_same_source_id_in_train_and_validation_is_refused_without_claiming_patient_coverage(supplied):
    supplied["validation_source_rows"][0]["source_id"] = "SYNTHETIC_PRIVATE_TRAIN_A"
    source = np.load(io.BytesIO(supplied["validation_source_shards"][0]), allow_pickle=False)
    ids = [row["source_id"] for row in supplied["validation_source_rows"]]
    plan = plan_transport_rows(ids, SECRET, partition="validation_select", shard_size=2, start_index=1)
    rows, packed = [], {}
    for item in plan:
        rows.append({"upload_key": item.upload_key, "partition": "validation_select", "shard": item.shard,
                     "offset": item.offset, "shape": [512, 512], "dtype": "float32"})
        packed.setdefault(item.shard, []).append(source[item.source_position])
    supplied["validation_rows_raw"] = table(rows)
    supplied["validation_shards"] = {index: npy(np.stack(values)) for index, values in packed.items()}
    with pytest.raises(cp.PlacementError):
        cp.compare_complete_placement(**supplied)



@pytest.fixture
def two_train_shards(supplied):
    array = np.load(io.BytesIO(supplied["train_shards"][0]), allow_pickle=False)
    supplied["train_shards"] = {index: npy(array[index:index + 1]) for index in range(2)}
    initial = json.loads(supplied["initial_descriptor_raw"])
    initial["shards"] = []
    for index, raw in supplied["train_shards"].items():
        digest = hashlib.sha256(raw).hexdigest()
        initial["shards"].append({"path": f"padchest_gr/train/{digest}.npy", "partition": "train",
                                   "n": 1, "bytes": len(raw), "sha256": digest})
    supplied["initial_descriptor_raw"] = (json.dumps(initial, sort_keys=True, indent=2) + "\n").encode()
    rows = tt.decode(supplied["train_rows_raw"], supplied["head_order"])
    for index, row in enumerate(rows): row["shard"], row["offset"] = index, 0
    supplied["train_rows_raw"] = tt.encode(rows, supplied["head_order"])
    supplied["validation_shards"] = {index + 1: raw for index, raw in supplied["validation_shards"].items()}
    rows = cp.decode_placement(supplied["validation_rows_raw"])
    for row in rows: row["shard"] += 1
    supplied["validation_rows_raw"] = table(rows)
    supplied["start_index"] = 2
    return supplied


def test_entire_distinct_two_shard_prefix_and_global_delta_start(two_train_shards):
    supplied = two_train_shards
    before = copy.deepcopy(supplied)
    result = cp.compare_complete_placement(**supplied)
    initial = json.loads(supplied["initial_descriptor_raw"])
    assert supplied == before
    assert result["train_shards"] == 2 and result["train_prefix_preserved"]
    assert result["canvas_descriptor"]["content"]["shards"][:2] == initial["shards"]
    assert [row["shard"] for row in cp.decode_placement(supplied["validation_rows_raw"])] == [2, 2, 3]
    assert result["train_rows_sha256"] == hashlib.sha256(supplied["train_rows_raw"]).hexdigest()


def test_swapped_initial_train_prefix_entries_refuse(two_train_shards):
    supplied = two_train_shards
    initial = json.loads(supplied["initial_descriptor_raw"])
    initial["shards"].reverse()
    supplied["initial_descriptor_raw"] = (json.dumps(initial, sort_keys=True, indent=2) + "\n").encode()
    with pytest.raises(cp.PlacementError):
        cp.compare_complete_placement(**supplied)
