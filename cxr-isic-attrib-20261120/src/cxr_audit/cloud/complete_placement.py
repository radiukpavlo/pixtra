"""Pure P3 prefix/placement comparison on supplied synthetic bytes, never admission.

This module opens no path and writes no artifact. IO capture, original provenance,
permitted partition access, accepted first package/delta, final heads and shared
acceptance remain the caller's separate, unsatisfied responsibilities. Validation
labels are deliberately absent; no label-key or outcome claim follows from pixels.
"""
from __future__ import annotations

import hashlib
import io
import json
from copy import deepcopy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.cloud import typed_transport as tt
from cxr_audit.cloud.staging import canonical_transfer_parquet, plan_transport_rows
from cxr_audit.provenance.acceptance_components import _json
from cxr_audit.provenance.hashing import is_sha256

CANVAS_COLUMNS = ("upload_key", "partition", "shard", "offset", "shape", "dtype")
DESCRIPTOR_KEYS = {"schema", "dataset", "canvas", "dtype", "heads", "shards",
                   "fold_manifest_sha256", "fold_status", "train_rows_table_schema"}


class PlacementError(PermissionError):
    """Supplied fixture bytes do not establish the proposed placement component."""


def _require(ok):
    if not ok:
        raise PlacementError("Synthetic complete placement component is inconsistent")


def _canonical(content):
    return (json.dumps(content, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _array(raw):
    _require(isinstance(raw, bytes) and raw.startswith(b"\x93NUMPY\x01\x00"))
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    _require(isinstance(array, np.ndarray) and array.dtype == np.dtype("float32")
             and array.ndim == 3 and array.shape[0] > 0 and array.shape[1:] == (512, 512)
             and np.isfinite(array).all() and (array >= 0).all() and (array <= 1).all())
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False)
    _require(out.getvalue() == raw)
    return array


def placement_schema():
    return pa.schema([pa.field("upload_key", pa.string(), nullable=False),
                      pa.field("partition", pa.string(), nullable=False),
                      pa.field("shard", pa.int64(), nullable=False),
                      pa.field("offset", pa.int64(), nullable=False),
                      pa.field("shape", pa.list_(pa.field("element", pa.int32()), 2), nullable=False),
                      pa.field("dtype", pa.string(), nullable=False)])


def decode_placement(raw):
    file = pq.ParquetFile(pa.BufferReader(raw))
    _require(file.schema_arrow.equals(placement_schema(), check_metadata=True))
    table = file.read(use_pandas_metadata=False)
    table.validate(full=True)
    _require(raw == canonical_transfer_parquet(table.to_pandas()))
    return table.to_pylist()


def _shards(payloads, partition, start_index):
    _require(isinstance(payloads, dict) and payloads
             and all(type(i) is int for i in payloads)
             and list(payloads) == list(range(start_index, start_index + len(payloads))))
    arrays, entries = {}, []
    for index, raw in payloads.items():
        array = _array(raw)
        digest = hashlib.sha256(raw).hexdigest()
        arrays[index] = array
        entries.append({"path": f"padchest_gr/{partition}/{digest}.npy", "partition": partition,
                        "n": len(array), "bytes": len(raw), "sha256": digest})
    return arrays, entries


def _placements(rows, arrays, partition):
    _require(isinstance(rows, list) and rows)
    positions, keys = [], []
    for row in rows:
        _require(row["partition"] == partition and row["shape"] == [512, 512] and row["dtype"] == "float32"
                 and is_sha256(row["upload_key"]) and type(row["shard"]) is int and type(row["offset"]) is int
                 and row["shard"] in arrays and 0 <= row["offset"] < len(arrays[row["shard"]]))
        positions.append((row["shard"], row["offset"]))
        keys.append(row["upload_key"])
    expected = [(index, offset) for index, array in arrays.items() for offset in range(len(array))]
    _require(positions == expected and keys == sorted(set(keys)))
    return set(keys)


def compare_complete_placement(*, initial_descriptor_raw, train_rows_raw, train_shards,
                               validation_source_rows, validation_source_shards,
                               validation_rows_raw, validation_shards, head_order,
                               fold_manifest_sha256, secret, shard_size, start_index):
    """Preserve the entire initial prefix and compare every supplied validation pixel.

    Inputs are explicit byte buffers and fixture-only source placements, never
    authenticated original data or an accepted initial package. This pure kernel
    cannot read labels, establish seals, inspect files/inodes or publish a receipt.
    No unresolved selected head or typed train geometry is removed or recoded.
    """
    initial = _json(initial_descriptor_raw)
    _require(isinstance(initial, dict) and set(initial) == DESCRIPTOR_KEYS
             and initial_descriptor_raw == _canonical(initial)
             and initial["schema"] == "cxr_audit.padchest_canvases/2"
             and initial["dataset"] == "padchest_gr" and type(initial["canvas"]) is int
             and initial["canvas"] == 512 and initial["dtype"] == "float32"
             and initial["train_rows_table_schema"] == tt.TABLE_SCHEMA
             and initial["fold_status"] == "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
             and initial["heads"] == head_order and isinstance(head_order, list) and head_order
             and head_order[0] == "Y_pcgr_core" and len(set(head_order)) == len(head_order)
             and is_sha256(fold_manifest_sha256) and initial["fold_manifest_sha256"] == fold_manifest_sha256)
    train_arrays, train_entries = _shards(train_shards, "train", 0)
    _require(initial["shards"] == train_entries and type(start_index) is int
             and start_index == len(train_entries))
    train_rows = tt.decode(train_rows_raw, head_order)
    train_keys = _placements(train_rows, train_arrays, "train")
    source_arrays, _ = _shards(validation_source_shards, "validation_select", 0)
    copied_arrays, delta_entries = _shards(validation_shards, "validation_select", start_index)
    combined_entries = [*train_entries, *delta_entries]
    digests = [entry["sha256"] for entry in combined_entries]
    _require(len(digests) == len(set(digests)))
    _require(isinstance(validation_source_rows, list) and validation_source_rows
             and all(isinstance(row, dict) and set(row) == {"source_id", "shard", "offset"}
                     and isinstance(row["source_id"], str) and row["source_id"]
                     and type(row["shard"]) is int and type(row["offset"]) is int
                     and row["shard"] in source_arrays
                     and 0 <= row["offset"] < len(source_arrays[row["shard"]])
                     for row in validation_source_rows))
    source_positions = [(row["shard"], row["offset"]) for row in validation_source_rows]
    _require(len(source_positions) == len(set(source_positions))
             and set(source_positions) == {(index, offset) for index, array in source_arrays.items()
                                           for offset in range(len(array))})
    rows = decode_placement(validation_rows_raw)
    validation_keys = _placements(rows, copied_arrays, "validation_select")
    _require(not train_keys & validation_keys)
    plan = plan_transport_rows([row["source_id"] for row in validation_source_rows], secret,
                               partition="validation_select", shard_size=shard_size, start_index=start_index)
    _require(len(plan) == len(rows))
    for assignment, row in zip(plan, rows, strict=True):
        _require((row["upload_key"], row["partition"], row["shard"], row["offset"])
                 == (assignment.upload_key, assignment.partition, assignment.shard, assignment.offset))
        source = validation_source_rows[assignment.source_position]
        left = source_arrays[source["shard"]][source["offset"]]
        right = copied_arrays[row["shard"]][row["offset"]]
        _require(left.tobytes() == right.tobytes())
    combined = deepcopy(initial)
    combined["shards"] = deepcopy(combined_entries)
    _require(combined["shards"][:start_index] == initial["shards"])
    payload = _canonical(combined)
    return {"schema": "cxr_audit.synthetic_complete_placement_comparison/1",
            "status": "PURE_PLACEMENT_COMPARISON_NOT_IO_ACCEPTANCE",
            "canvas_descriptor": {"content": combined, "bytes": len(payload),
                                  "sha256": hashlib.sha256(payload).hexdigest(), "accepted": False},
            "initial_descriptor_sha256": hashlib.sha256(initial_descriptor_raw).hexdigest(),
            "train_rows_sha256": hashlib.sha256(train_rows_raw).hexdigest(),
            "validation_rows_sha256": hashlib.sha256(validation_rows_raw).hexdigest(),
            "validation_rows_table": {"path": "padchest_gr/validation_select/"
                                       + hashlib.sha256(validation_rows_raw).hexdigest() + ".parquet",
                                      "bytes": len(validation_rows_raw),
                                      "sha256": hashlib.sha256(validation_rows_raw).hexdigest()},
            "train_prefix_preserved": True, "train_shards": len(train_entries),
            "validation_shards": len(delta_entries), "train_rows": len(train_rows),
            "validation_rows": len(rows), "rows_compared": len(train_rows) + len(rows),
            "all_supplied_validation_pixels_equal": True, "head_order": deepcopy(head_order),
            "labels_assessed": False, "label_key_bijection_verified": None,
            "validation_population_bound_to_s01": False, "population_comparison_scope": "supplied_fixture_index_only",
            "patient_partition_disjointness_verified": False,
            "accepted_first_package_verified": False, "authorized_delta_verified": False,
            "protocol_tag_verified": False, "submitted_OSF_verified": False,
            "manifest_specific_HG9_verified": False, "final_heads_verified": False,
            "shared_acceptance_verified": False, "original_source_authenticated": False,
            "computational_QC_accepted": False, "final_acceptance": False,
            "actual_file_snapshot_verified": False, "analysis_eligible": False, "upload_authorized": False}
