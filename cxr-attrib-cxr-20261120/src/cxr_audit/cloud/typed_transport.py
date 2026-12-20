"""Explicit v2 local-copy table geometry; never a real-input admission codec."""
from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.cloud.allowlist import CloudPolicyError

TABLE_SCHEMA = "cxr_audit.transport_table/2"


def require(ok, message):
    if not ok:
        raise CloudPolicyError(message)


def schema():
    return pa.schema([
        pa.field("upload_key", pa.string(), nullable=False),
        pa.field("partition", pa.string(), nullable=False),
        pa.field("shard", pa.int64(), nullable=False),
        pa.field("offset", pa.int64(), nullable=False),
        pa.field("shape", pa.list_(pa.field("element", pa.int32()), 2), nullable=False),
        pa.field("dtype", pa.string(), nullable=False),
        pa.field("outer_fold", pa.int64(), nullable=False),
        pa.field("labels", pa.list_(pa.field("element", pa.int8())), nullable=False),
        pa.field("label_mask", pa.list_(pa.field("element", pa.int8())), nullable=False),
        pa.field("box_state", pa.string(), nullable=False),
        pa.field("boxes", pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float64()), 4))), nullable=True),
    ])


def geometry(row, width):
    """Validate typed core geometry without turning unknowns into negatives."""
    labels, masks = row["labels"], row["label_mask"]
    require(isinstance(labels, (list, tuple)) and isinstance(masks, (list, tuple))
            and len(labels) == len(masks) == width and width > 0
            and all(type(x) is int and x in (0, 1) for x in (*labels, *masks))
            and all(label == 0 for label, mask in zip(labels, masks, strict=True) if mask == 0),
            "Typed copy labels or canonical integer masks differ")
    state, boxes = row["box_state"], row["boxes"]
    require(type(state) is str and state in {"OBSERVED", "NOT_LOCALIZABLE", "UNCERTAIN", "QC_BLOCKED"},
            "Typed copy geometry state is invalid")
    if not masks[0]:
        require(state in {"UNCERTAIN", "QC_BLOCKED"} and boxes is None,
                "Masked core geometry must remain typed null")
    elif labels[0] == 1 and state == "NOT_LOCALIZABLE":
        require(boxes is None, "Unlocalized positive geometry must remain null")
    else:
        require(state == "OBSERVED" and isinstance(boxes, (list, tuple))
                and bool(boxes) == bool(labels[0]), "Observed geometry differs from the core label")
    if boxes is None:
        return None
    require(all(isinstance(box, (list, tuple)) and len(box) == 4
                and all(type(x) is float for x in box) for box in boxes),
            "Typed geometry requires explicit float64 coordinates")
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    require(np.isfinite(array).all() and (array >= 0).all() and (array <= 512).all()
            and (array[:, 2:] > array[:, :2]).all(), "Typed geometry is nonfinite or degenerate")
    return array


def encode(rows, head_order):
    require(bool(rows), "Typed copy table is empty")
    fields = set(schema().names)
    for row in rows:
        require(isinstance(row, dict) and set(row) == fields, "Typed copy table fields differ")
        geometry(row, len(head_order))
    table = pa.Table.from_pylist(rows, schema=schema())
    table.validate(full=True)
    out = io.BytesIO()
    pq.write_table(table, out, version="2.6", data_page_version="1.0", compression="NONE",
                   use_dictionary=False, write_statistics=False, store_schema=True, row_group_size=65536)
    return out.getvalue()


def decode(raw, head_order):
    parquet = pq.ParquetFile(pa.BufferReader(raw))
    require(parquet.schema_arrow.equals(schema(), check_metadata=True), "Typed copy table schema differs")
    table = parquet.read(use_pandas_metadata=False)
    table.validate(full=True)
    rows = table.to_pylist()
    require(raw == encode(rows, head_order), "Typed copy table bytes are not canonical")
    return rows


def compare(source_rows, copied_rows, copied_shards, secret, *, head_order, shard_size):
    """Pure versioned comparison; the IO caller must capture actual file bindings."""
    from cxr_audit.cloud.staging import compare_training_copy

    require(len(source_rows) == len(copied_rows) and bool(source_rows), "Typed copy population differs")
    # Match by HMAC plan, never zip the original source order with its new order.
    from cxr_audit.cloud.staging import plan_transport_rows

    plan = plan_transport_rows([row["source_id"] for row in source_rows], secret,
                               partition="train", shard_size=shard_size)
    for assignment, target in zip(plan, copied_rows, strict=True):
        source = source_rows[assignment.source_position]
        left, right = geometry(source, len(head_order)), geometry(target, len(head_order))
        require(source["box_state"] == target["box_state"] and (left is None) == (right is None),
                "Typed copy geometry state or nullability differs")
        if left is not None:
            require(left.shape == right.shape and left.tobytes() == right.tobytes(),
                    "Typed copy geometry bits differ")
    def legacy(row):
        return {key: ([] if value is None else value) for key, value in row.items() if key != "box_state"}
    report = compare_training_copy([legacy(row) for row in source_rows], [legacy(row) for row in copied_rows],
                                   copied_shards, secret, head_order=head_order, shard_size=shard_size)
    report["schema"] = "cxr_audit.training_copy_comparison/2"
    report["typed_geometry_state_and_nullability_equal"] = True
    return report
