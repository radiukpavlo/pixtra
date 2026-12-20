"""Local S03 dry-run packages; the PI's HG-9 upload hold is unconditional.

Only aggregate file metadata leave this function. Raw manifests stay on the workstation.
Transport and read-back acceptance are not claimed until HG-9 is separately approved.
S10 belongs to the analysis/training integration stream and remains explicitly pending.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cxr_audit._stub import stub
from cxr_audit.cloud.allowlist import (
    CloudPolicyError,
    UploadItem,
    require_local_file_matches,
    validate_upload_manifest,
)
from cxr_audit.config import load_v4, repo_root
from cxr_audit.provenance.gating import require_partition_access
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution, require_clean_checkout
from cxr_audit.provenance.staging_snapshot import StagingSnapshot, require_unlinked
from cxr_audit.provenance.status import write_json_atomic

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")
_KEY = re.compile(r"^[0-9a-f]{64}$")


def pseudonymous_key(source_id: str, secret: bytes) -> str:
    """SOP-02 HMAC key; the secret is generated/stored locally, never in a report."""
    if not isinstance(secret, bytes) or len(secret) < 32 or not source_id:
        raise ValueError("A nonempty source key and at least 32 secret bytes are required")
    return hmac.new(secret, source_id.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True, repr=False)
class TransportAssignment:
    """Restricted local plan row; source_position must never enter a transfer table."""

    source_position: int
    upload_key: str
    partition: str
    shard: int
    offset: int


def plan_transport_rows(source_ids: Sequence[str], secret: bytes, *, partition: str,
                        shard_size: int = 512, start_index: int | None = None) -> tuple[TransportAssignment, ...]:
    """Plan a new transport layout in each partition's ascending HMAC-key order.

    This pure local helper reads/writes no files and grants no data access or
    acceptance. The caller must later use each private source_position to copy
    the corresponding canvas and permitted fields into newly packed shards;
    publishing the assignments alone cannot prove that this copying occurred.
    Validation planning needs an explicit nonzero global start after train.
    The secret, keys and source-position mapping remain restricted local inputs.
    """
    if partition not in {"train", "validation_select"}:
        raise CloudPolicyError("Transport planning supports only training-side partitions")
    if (not isinstance(source_ids, Sequence) or isinstance(source_ids, (str, bytes)) or not source_ids
            or any(not isinstance(value, str) or not value for value in source_ids)):
        raise CloudPolicyError("Transport planning requires a nonempty sequence of local source keys")
    if len(set(source_ids)) != len(source_ids):
        raise CloudPolicyError("Transport planning refuses duplicate local source keys")
    if start_index is None and partition == "train":
        start_index = 0
    if (type(shard_size) is not int or shard_size <= 0
            or type(start_index) is not int or start_index < 0
            or partition == "train" and start_index != 0
            or partition == "validation_select" and start_index == 0
            or start_index + (len(source_ids) - 1) // shard_size > 2**63 - 1):
        raise CloudPolicyError("Transport planning requires valid new shard sizes and global indices")
    keyed = sorted((pseudonymous_key(source_id, secret), position)
                   for position, source_id in enumerate(source_ids))
    if len({key for key, _ in keyed}) != len(keyed):
        raise CloudPolicyError("Transport planning refuses duplicate pseudonymous keys")
    return tuple(TransportAssignment(position, key, partition,
                                     start_index + rank // shard_size, rank % shard_size)
                 for rank, (key, position) in enumerate(keyed))



def compare_training_copy(source_rows, copied_rows, copied_shards, secret: bytes, *,
                          head_order: Sequence[str], shard_size: int = 512) -> dict[str, Any]:
    """Compare all supplied training rows under recomputed HMAC positions.

    Pure content comparison only: no file, key or source provenance is read or
    authenticated here. A later receipt-backed IO caller must capture/recheck
    immutable S01/S02/fold/complete-head inputs and actual distinct copy files.
    This result is never a shared acceptance receipt or authority to repack,
    freeze, admit a real input, read another partition or upload anything.
    """
    try:
        return _compare_training_copy(source_rows, copied_rows, copied_shards, secret,
                                      head_order=head_order, shard_size=shard_size)
    except CloudPolicyError:
        raise
    except Exception:  # noqa: BLE001 - parser/array errors may contain restricted row values
        raise CloudPolicyError("Training copy comparison has invalid private input") from None


def _compare_training_copy(source_rows, copied_rows, copied_shards, secret, *, head_order, shard_size):
    import numpy as np

    def need(ok, message):
        if not ok:
            raise CloudPolicyError(message)

    need(isinstance(source_rows, Sequence) and not isinstance(source_rows, (str, bytes)) and bool(source_rows),
         "Training copy comparison needs nonempty local source rows")
    need(isinstance(head_order, Sequence) and not isinstance(head_order, (str, bytes)) and bool(head_order)
         and head_order[0] == "Y_pcgr_core"
         and all(isinstance(x, str) and x for x in head_order) and len(set(head_order)) == len(head_order),
         "Training copy comparison needs a declared whole head order")
    source_fields = {"source_id", "canvas", "outer_fold", "labels", "label_mask", "boxes"}
    need(all(isinstance(row, dict) and set(row) == source_fields for row in source_rows),
         "Training copy source fields differ")
    plan = plan_transport_rows([row["source_id"] for row in source_rows], secret,
                               partition="train", shard_size=shard_size)
    need(isinstance(copied_rows, Sequence) and not isinstance(copied_rows, (str, bytes))
         and len(copied_rows) == len(plan), "Training copy row coverage differs")
    counts = {}
    for assignment in plan:
        counts[assignment.shard] = counts.get(assignment.shard, 0) + 1
    need(isinstance(copied_shards, dict) and all(type(k) is int for k in copied_shards)
         and set(copied_shards) == set(counts), "Training copy shard inventory differs")
    for index, size in counts.items():
        array = copied_shards[index]
        need(isinstance(array, np.ndarray) and array.dtype == np.dtype("float32")
             and array.shape == (size, 512, 512), "Training copy canvas shard shape or dtype differs")
    target_fields = {"upload_key", "partition", "shard", "offset", "shape", "dtype",
                     "outer_fold", "labels", "label_mask", "boxes"}

    def vectors(row):
        labels, mask = np.asarray(row["labels"]), np.asarray(row["label_mask"])
        need(labels.dtype.kind in "iu" and mask.dtype.kind in "iu"
             and labels.shape == mask.shape == (len(head_order),)
             and np.isin(labels, [0, 1]).all() and np.isin(mask, [0, 1]).all()
             and (labels[mask == 0] == 0).all(), "Training copy labels or masks are invalid")
        boxes = np.asarray(row["boxes"])
        if boxes.size == 0:
            boxes = boxes.reshape(0, 4)
        need(boxes.dtype.kind in "iuf" and boxes.ndim == 2 and boxes.shape[1] == 4
             and np.isfinite(boxes).all() and (boxes >= 0).all() and (boxes <= 512).all()
             and (boxes[:, 2:] >= boxes[:, :2]).all(), "Training copy geometry is invalid")
        return labels, mask, boxes.astype(np.float64)

    for assignment, target in zip(plan, copied_rows, strict=True):
        source = source_rows[assignment.source_position]
        need(isinstance(target, dict) and set(target) == target_fields,
             "Training copy table fields differ or contain undeclared private fields")
        need(target["upload_key"] == assignment.upload_key and target["partition"] == "train"
             and type(target["shard"]) is int and target["shard"] == assignment.shard
             and type(target["offset"]) is int and target["offset"] == assignment.offset,
             "Training copy HMAC key, ordering or new position differs")
        need(isinstance(target["shape"], (list, tuple)) and len(target["shape"]) == 2
             and all(type(x) is int for x in target["shape"]) and list(target["shape"]) == [512, 512]
             and target["dtype"] == "float32", "Training copy row canvas declaration differs")
        need(type(source["outer_fold"]) is int and 0 <= source["outer_fold"] <= 4
             and type(target["outer_fold"]) is int and target["outer_fold"] == source["outer_fold"],
             "Training copy fold differs")
        source_labels, source_mask, source_boxes = vectors(source)
        labels, mask, boxes = vectors(target)
        need(np.array_equal(labels, source_labels) and np.array_equal(mask, source_mask),
             "Training copy labels or masks differ from the supplied source row")
        need(boxes.shape == source_boxes.shape and boxes.tobytes() == source_boxes.tobytes(),
             "Training copy geometry differs from the supplied source row")
        canvas = source["canvas"]
        need(isinstance(canvas, np.ndarray) and canvas.dtype == np.dtype("float32")
             and canvas.shape == (512, 512) and np.isfinite(canvas).all()
             and (canvas >= 0).all() and (canvas <= 1).all(), "Training copy source canvas is invalid")
        need(canvas.tobytes() == copied_shards[assignment.shard][assignment.offset].tobytes(),
             "Training copy pixels differ from the supplied source row")
    return {"schema": "cxr_audit.training_copy_comparison/1", "scope": "supplied_train_rows_only",
            "status": "CONTENT_EQUAL_NOT_ACCEPTED", "rows_compared": len(plan), "shards_compared": len(counts),
            "hmac_positions_recomputed": True, "all_supplied_pixels_bitwise_equal": True,
            "all_supplied_labels_masks_geometry_folds_equal": True,
            "original_source_authenticated": False, "source_receipt_binding_verified": False,
            "complete_frozen_heads_verified": False, "saved_fold_provenance_verified": False,
            "actual_copy_files_snapshot_verified": False, "shared_acceptance_receipt_written": False,
            "analysis_eligible": False, "upload_authorized": False}


def _check_canvas(item: UploadItem) -> int:
    """Inspect only numeric NPY canvases: no object payload, extra arrays or suffix data."""
    import numpy as np

    array = np.load(item.path, mmap_mode="r", allow_pickle=False)
    if (not isinstance(array, np.memmap) or array.dtype != np.dtype("float32")
            or array.ndim != 3 or array.shape[0] < 1 or array.shape[1:] != (512, 512)
            or array.offset + array.nbytes != item.bytes):
        raise CloudPolicyError("Canvas must be exactly one nonempty float32 N x 512 x 512 NPY array")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(array))
    with Path(item.path).open("rb") as handle:
        if handle.read(array.offset) != header.getvalue():
            raise CloudPolicyError("Canvas requires a canonical NPY 1.0 header without hidden content")
    for start in range(0, len(array), 16):
        chunk = array[start:start + 16]
        if not np.isfinite(chunk).all() or np.any(chunk < 0) or np.any(chunk > 1):
            raise CloudPolicyError("Canvas values must be finite and within [0, 1]")
    return len(array)


def canonical_transfer_parquet(table) -> bytes:
    """Encode validated transfer columns with no unused values or producer bytes.

    This is a serialization contract, not a semantic/partition approval. S03
    compares the complete input bytes with this encoding after validating values.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    types = {"upload_key": pa.string(), "partition": pa.string(), "shard": pa.int64(),
             "offset": pa.int64(), "shape": pa.list_(pa.int32(), 2), "dtype": pa.string(),
             "outer_fold": pa.int64(), "labels": pa.list_(pa.int8()),
             "label_mask": pa.list_(pa.int8()), "boxes": pa.list_(pa.list_(pa.float64(), 4))}
    names = [name for name in types if name in table.columns]
    if set(names) != set(table.columns):
        raise CloudPolicyError("Canonical transfer table has undeclared columns")
    rows = []
    for record in table.to_dict("records"):
        row = {}
        for name in names:
            value = record[name]
            if name in {"shape", "labels", "label_mask", "boxes"}:
                if isinstance(value, str):
                    value = json.loads(value)
                value = np.asarray(value).tolist()
            row[name] = value
        rows.append(row)
    schema = pa.schema([pa.field(name, types[name], nullable=False) for name in names])
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), buffer,
                   version="2.6", data_page_version="1.0", compression="NONE",
                   use_dictionary=False, write_statistics=False,
                   store_schema=True, row_group_size=65536)
    return buffer.getvalue()


def canonical_transfer_csv(table) -> bytes:
    """Encode validated values only, with one CSV spelling and no discarded text.

    As with the Parquet encoder, this is an encoding contract, not acceptance.
    Integral vectors stay integral; xyxy coordinates use their float64 values.
    """
    import numpy as np

    columns = ("upload_key", "partition", "shard", "offset", "shape", "dtype",
               "outer_fold", "labels", "label_mask", "boxes")
    names = [name for name in columns if name in table.columns]
    if set(names) != set(table.columns):
        raise CloudPolicyError("Canonical transfer table has undeclared columns")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(names)
    for record in table.to_dict("records"):
        row = []
        for name in names:
            value = record[name]
            if name in {"shape", "labels", "label_mask", "boxes"}:
                if isinstance(value, str):
                    value = json.loads(value)
                values = np.asarray(value)
                if name == "boxes":
                    value = np.asarray(value, dtype=np.float64).tolist()
                else:
                    if values.dtype.kind not in "iu":
                        raise CloudPolicyError("Shape, labels and masks require integer values")
                    value = values.tolist()
                value = json.dumps(value, separators=(",", ":"), allow_nan=False)
            row.append(value)
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def _check_table(item: UploadItem, root: Path) -> int:
    """Validate typed pseudonymous transfer tables; never emit source rows."""
    import numpy as np
    import pandas as pd

    if item.kind == "labels" and item.partition == "validation_select":
        require_partition_access(item.partition, root, purpose="outcomes")
    path = Path(item.path)
    if path.suffix.lower() == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow
        def has_metadata(field):
            dtype = field.type
            return bool(field.metadata) or any(has_metadata(dtype.field(i)) for i in range(dtype.num_fields))
        if (schema.metadata or any(has_metadata(field) for field in schema)
                or set(parquet.metadata.metadata or {}) - {b"ARROW:schema"}):
            raise CloudPolicyError("Parquet must omit pandas indexes and all custom metadata")
        for field in schema:
            if field.name in {"labels", "label_mask"}:
                if not (pa.types.is_list(field.type) or pa.types.is_fixed_size_list(field.type)):
                    raise CloudPolicyError("Labels and masks must be typed lists")
                dtype = field.type.value_type
                if not (pa.types.is_int8(dtype) or field.name == "label_mask" and pa.types.is_boolean(dtype)):
                    raise CloudPolicyError("Label lists require int8; masks require int8 or bool")
        table = parquet.read().to_pandas(ignore_metadata=True)
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader)
            if not header or len(set(header)) != len(header) or any(len(row) != len(header) for row in reader):
                raise CloudPolicyError("CSV must have unique headers and exact row widths, without an implicit index")
        table = pd.read_csv(path, dtype={"upload_key": str}, keep_default_na=False, index_col=False)
    else:
        raise CloudPolicyError("Staging tables must be CSV or Parquet")
    if "upload_key" not in table or not table.columns.is_unique or table.empty:
        raise CloudPolicyError("Staging table needs nonempty, unique-schema pseudonymous rows")
    if not table.upload_key.map(lambda key: isinstance(key, str) and bool(_KEY.fullmatch(key))).all():
        raise CloudPolicyError("Staging table has invalid pseudonymous keys")
    if table.upload_key.duplicated().any():
        raise CloudPolicyError("Staging table has duplicate pseudonymous keys")
    if not table.upload_key.is_monotonic_increasing:
        raise CloudPolicyError("Staging table rows must follow ascending pseudonymous key order")
    allowed = {"upload_key", "partition", "shard", "offset", "shape", "dtype"}
    if item.partition == "train":
        allowed |= {"outer_fold", "labels", "label_mask", "boxes"}
    elif item.kind == "labels" and item.partition == "validation_select":
        allowed |= {"labels", "label_mask"}
    if set(table.columns) - allowed:
        raise CloudPolicyError("Staging table contains undeclared or sealed fields")
    if "partition" not in table or not table.partition.eq(item.partition).all():
        raise CloudPolicyError("Staging table mixes or omits partitions")
    for field in ("shard", "offset", "outer_fold"):
        if field in table:
            values = table[field]
            if (values.dtype.kind not in "iu" or (values < 0).any()
                    or (field == "outer_fold" and (values > 4).any())):
                raise CloudPolicyError("Staging offsets, shard indices and folds must be bounded integers")
    if "dtype" in table and not table.dtype.eq("float32").all():
        raise CloudPolicyError("Only float32 canvases are supported")
    if ("labels" in table) != ("label_mask" in table):
        raise CloudPolicyError("Training labels require a same-length mask")
    widths = set()
    for record in table.to_dict("records"):
        for field in ("shape", "labels", "label_mask", "boxes"):
            if field not in record:
                continue
            value = record[field]
            if isinstance(value, str):
                value = json.loads(value)
            # Parquet nested lists may arrive as an object array of numeric arrays.
            value = np.asarray(value.tolist() if isinstance(value, np.ndarray) else value)
            if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                raise CloudPolicyError("Staging payload fields must contain only finite numeric values")
            if field == "shape" and (value.dtype.kind not in "iu" or value.shape != (2,)
                                     or not np.array_equal(value, [512, 512])):
                raise CloudPolicyError("Invalid canvas shape")
            if field in {"labels", "label_mask"}:
                if (value.ndim != 1 or not len(value) or not np.isin(value, [0, 1]).all()
                        or value.dtype.kind not in "iu"):
                    raise CloudPolicyError("Labels and masks must be nonempty binary vectors")
                record[field] = value
            if field == "boxes" and value.size == 0:
                value = value.reshape(0, 4)
            if field == "boxes" and (value.ndim != 2 or value.shape[1] != 4
                    or np.any(value < 0) or np.any(value > 512)
                    or np.any(value[:, 2:] < value[:, :2])):
                raise CloudPolicyError("Boxes must be numeric canvas xyxy coordinates")
        if "labels" in record:
            if len(record["labels"]) != len(record["label_mask"]):
                raise CloudPolicyError("Label and mask lengths differ")
            if np.any(record["labels"][record["label_mask"] == 0] != 0):
                raise CloudPolicyError("Masked labels must use the canonical zero placeholder")
            widths.add(len(record["labels"]))
    if len(widths) > 1:
        raise CloudPolicyError("Inconsistent label widths")
    encoder = canonical_transfer_parquet if path.suffix.lower() == ".parquet" else canonical_transfer_csv
    if path.read_bytes() != encoder(table):
        raise CloudPolicyError("Table must match the complete canonical transfer encoding")
    return len(table)


def _check_crosslinks(items: list[UploadItem], files: list[dict[str, Any]], transport: dict[str, Any]) -> dict[str, Any]:
    """Bind a numeric shard index to its exact bytes and require complete keyed row coverage.

    Only already validated, permitted tables are reopened. No row or local path is
    returned. This does not replace S01/S02 source acceptance or an HMAC-map audit.
    """
    import pandas as pd

    if set(transport) != {"schema", "shards", "head_order", "fold_manifest_sha256", "fold_status"} or transport["schema"] != "cxr_audit.s03_transport/1":
        raise CloudPolicyError("Unknown transport descriptor schema")
    if (transport["fold_status"] != "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON"
            or not isinstance(transport["fold_manifest_sha256"], str)
            or not _KEY.fullmatch(transport["fold_manifest_sha256"])):
        raise CloudPolicyError("Transport literal cannot establish accepted folds; receipt binding is pending")
    heads = transport["head_order"]
    if (not isinstance(heads, list) or not heads or heads[0] != "Y_pcgr_core"
            or any(not isinstance(h, str) or not re.fullmatch(r"Y_pcgr_core|Y_aux_[a-z0-9_]+", h) for h in heads)
            or len(set(heads)) != len(heads)):
        raise CloudPolicyError("Transport head order is missing, repeated or invalid")
    canvases = {i.sha256: i for i in items if i.kind == "canvas"}
    counts = {entry["sha256"]: entry["rows"] for entry in files if entry["kind"] == "canvas"}
    shards = {}
    seen_hashes = set()
    for shard in transport["shards"]:
        if not isinstance(shard, dict) or set(shard) != {"partition", "index", "sha256"}:
            raise CloudPolicyError("Invalid shard descriptor")
        key = (shard["partition"], shard["index"])
        digest = shard["sha256"]
        if (type(shard["index"]) is not int or shard["index"] < 0 or key in shards
                or digest not in canvases or digest in seen_hashes
                or canvases[digest].partition != shard["partition"]):
            raise CloudPolicyError("Shard identity, partition or index differs from the payload")
        shards[key] = counts[digest]
        seen_hashes.add(digest)
    if not shards or seen_hashes != set(canvases):
        raise CloudPolicyError("Every canvas shard needs exactly one descriptor")
    indices = [index for _, index in shards]
    if indices != list(range(len(shards))):
        raise CloudPolicyError("Shard descriptors must follow one global zero-based index sequence")
    partitions = {partition for partition, _ in shards}
    partition_order = [partition for partition, _ in shards]
    if ("train" not in partitions
            or partition_order != sorted(partition_order, key=lambda part: part != "train")):
        raise CloudPolicyError("Transport must retain train shards before appended validation shards")
    tables = {}
    for item in items:
        if item.kind not in {"manifest", "labels"}:
            continue
        key = (item.partition, item.kind)
        if item.partition not in partitions or key in tables:
            raise CloudPolicyError("Unexpected or ambiguous partition table")
        path = Path(item.path)
        tables[key] = (pd.read_parquet(path) if path.suffix.lower() == ".parquet"
                       else pd.read_csv(path, dtype={"upload_key": str}, keep_default_na=False))
    rows_checked = 0
    seen_keys: set[str] = set()
    for partition in sorted(partitions):
        metadata = tables.get((partition, "manifest"))
        if metadata is None or not {"upload_key", "partition", "shard", "offset", "shape", "dtype"} <= set(metadata):
            raise CloudPolicyError("Transport requires a complete keyed canvas manifest")
        partition_keys = set(metadata.upload_key)
        if seen_keys & partition_keys:
            raise CloudPolicyError("Transport has cross-partition pseudonymous image keys")
        seen_keys.update(partition_keys)
        if metadata[["shard", "offset"]].duplicated().any():
            raise CloudPolicyError("Two keys point to the same canvas row")
        positions = list(zip(metadata.shard.tolist(), metadata.offset.tolist(), strict=True))
        if positions != sorted(positions):
            raise CloudPolicyError("Transport positions must increase with each partition's pseudonymous keys")
        expected_indices = {index for part, index in shards if part == partition}
        if set(metadata.shard) != expected_indices:
            raise CloudPolicyError("Manifest shard indices do not match the declared payloads")
        for index in expected_indices:
            offsets = sorted(metadata.loc[metadata.shard == index, "offset"].tolist())
            if offsets != list(range(shards[(partition, index)])):
                raise CloudPolicyError("Manifest offsets do not cover each canvas row exactly once")
        rows_checked += len(metadata)
        if partition == "train" or (partition, "labels") in tables:
            if partition == "train" and "outer_fold" not in metadata:
                raise CloudPolicyError("Training transport lacks frozen fold assignments")
            labels = tables.get((partition, "labels"), metadata)
            if not {"labels", "label_mask"} <= set(labels) or set(labels.upload_key) != set(metadata.upload_key):
                raise CloudPolicyError("Training label keys differ from canvas keys")
            if labels is not metadata and {"labels", "label_mask"} & set(metadata):
                raise CloudPolicyError("Labels must have one unambiguous source")
            for field in {"shard", "offset"} & set(labels):
                if labels[field].tolist() != metadata[field].tolist():
                    raise CloudPolicyError("Label transport positions differ from the keyed canvas manifest")
            for row in labels.to_dict("records"):
                for field in ("labels", "label_mask"):
                    value = json.loads(row[field]) if isinstance(row[field], str) else row[field]
                    if len(value) != len(heads):
                        raise CloudPolicyError("Training label width differs from the declared head order")
    return {"status": "STRUCTURE_VERIFIED_FOLD_BINDING_PENDING", "descriptor_sha256": sha256_json(transport),
            "fold_binding_verified": False,
            "shards": len(shards), "rows": rows_checked, "partition_keys_disjoint": True,
            "head_order_sha256": sha256_json(heads),
            "fold_manifest_sha256": transport["fold_manifest_sha256"], "fold_status": transport["fold_status"]}


def _canvas_descriptor(files: list[dict[str, Any]], transport: dict[str, Any]) -> dict[str, Any]:
    """Generate the reader JSON solely from validated fields, with content-addressed paths."""
    by_hash = {entry["sha256"]: entry for entry in files if entry["kind"] == "canvas"}
    shards = []
    for shard in sorted(transport["shards"], key=lambda entry: entry["index"]):
        entry = by_hash[shard["sha256"]]
        shards.append({"path": entry["destination"].removeprefix("modal://radiukp/cxr/cxr-canvases/"),
                       "partition": entry["partition"], "n": entry["rows"],
                       "bytes": entry["bytes"], "sha256": entry["sha256"]})
    content = {"schema": "cxr_audit.padchest_canvases/1", "dataset": "padchest_gr",
               "canvas": 512, "dtype": "float32", "heads": transport["head_order"], "shards": shards,
               "fold_manifest_sha256": transport["fold_manifest_sha256"],
               "fold_status": transport["fold_status"]}
    payload = (json.dumps(content, sort_keys=True, indent=2) + "\n").encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return {"content": content, "encoding": "utf-8 sorted-keys indent-2 LF with final LF",
            "file": {"dataset": "padchest_gr", "partition": "training_side", "kind": "generated_descriptor",
                     "bytes": len(payload), "sha256": digest, "rows": None,
                     "destination": f"modal://radiukp/cxr/cxr-canvases/padchest_gr/manifests/{digest}.json"}}


def build_dry_run(rows: list[dict[str, Any]], *, destination: str, run_root: Path,
                  storage_days: float = 30.0, rates: dict[str, Any] | None = None,
                  completion_evidence: list[dict[str, Any]] | None = None,
                  transport: dict[str, Any] | None = None,
                  model_pin: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate files, produce content-addressed destinations and put seed-17 trunks last.

    The caller must supply an S02-produced manifest; this does not certify S01/S02
    acceptance, approve governance or send a byte to a cloud service.
    """
    if not math.isfinite(storage_days) or storage_days <= 0:
        raise ValueError("Storage duration must be finite and positive")
    try:
        items = validate_upload_manifest(rows, destination)
    except (CloudPolicyError, TypeError, ValueError) as exc:
        raise CloudPolicyError("Upload manifest failed the CPE-CXR-1 schema/allowlist") from exc
    # A dry run reads payloads too: enforce seals before hashing/opening any item.
    for item in items:
        if item.dataset == "padchest_gr":
            require_partition_access(item.partition, run_root, purpose="outcomes")
    evidence = {}
    for record in completion_evidence or []:
        try:
            fit = record["fit_id"]
            digest = record["trunk"]["sha256"]
            valid = (record["status"] == "completed_and_verified"
                     and fit in {"resnet50_seed17", "convnext_tiny_seed17"}
                     and isinstance(digest, str) and bool(_KEY.fullmatch(digest))
                     and str(record["archive"]["path"]).endswith("/trunk.pt"))
        except (KeyError, TypeError):
            valid = False
        if not valid:
            raise CloudPolicyError("Only verified S05a seed-17 trunk evidence is accepted")
        if digest in evidence or fit in evidence.values():
            raise CloudPolicyError("Duplicate or conflicting S05a completion evidence")
        evidence[digest] = fit
    if len({(i.sha256, i.kind, i.partition) for i in items}) != len(items):
        raise CloudPolicyError("Duplicate content in staging manifest")
    files = []
    for item in items:
        if item.dataset == "imagenet":
            model = model_pin if model_pin is not None else load_v4("models")["backbones"]["resnet50"]
            if (Path(item.path).name != model["file"] or item.sha256 != model["sha256"]
                    or item.bytes != model["bytes"]):
                raise CloudPolicyError("Public v3ref initializer must match the pinned ResNet50 ImageNet file, size and hash")
        require_unlinked(Path(item.path))
        try:
            require_local_file_matches(item)
        except (OSError, TypeError, ValueError, CloudPolicyError) as exc:
            raise CloudPolicyError("A staging file is missing or differs from its hash/byte count") from exc
        if item.kind in ("labels", "manifest"):
            try:
                row_count = _check_table(item, run_root)
            except (OSError, TypeError, ValueError, StopIteration, csv.Error) as exc:
                raise CloudPolicyError("Staging table failed its field, key or partition checks") from exc
        elif item.kind == "canvas":
            try:
                row_count = _check_canvas(item)
            except (OSError, TypeError, ValueError, CloudPolicyError) as exc:
                raise CloudPolicyError("Canvas payload failed its numeric-only schema") from exc
        else:
            row_count = None
        if item.dataset == "pretrained_trunk":
            fit = evidence.get(item.sha256)
            if fit is None or Path(item.path).suffix.lower() != ".pt":
                raise CloudPolicyError("Trunk must be a .pt file matching verified seed-17 completion and archive evidence")
            relative = f"pretrained_trunks/{fit}/trunk.pt"
        elif item.dataset == "imagenet":
            relative = f"imagenet/resnet50/{Path(item.path).name}"
        else:
            relative = f"padchest_gr/{item.partition}/{item.sha256}{Path(item.path).suffix.lower()}"
        location = f"modal://radiukp/cxr/cxr-canvases/{relative}"
        files.append({"dataset": item.dataset, "partition": item.partition, "kind": item.kind,
                      "bytes": item.bytes, "sha256": item.sha256, "rows": row_count,
                      "destination": location})
    if len({entry["destination"] for entry in files}) != len(files):
        raise CloudPolicyError("Multiple manifest entries target the same destination")
    crosslinks = None
    if transport is not None:
        try:
            crosslinks = _check_crosslinks(items, files, transport)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise CloudPolicyError("Transport descriptor and shard/table crosslinks failed") from exc
    # Validation reopens tables and memory-maps canvases. Refuse a stale inventory
    # if any admitted payload changed during that work, before emitting evidence.
    # This is a second byte/hash pass, not a filesystem snapshot or upload lease.
    for item in items:
        require_unlinked(Path(item.path))
        try:
            require_local_file_matches(item)
        except (OSError, TypeError, ValueError, CloudPolicyError):
            raise CloudPolicyError("A staging file changed during dry-run inspection; "
                                   "inputs preserved and no report emitted") from None
    generated = [_canvas_descriptor(files, transport)] if crosslinks else []
    files.extend(entry["file"] for entry in generated)
    files.sort(key=lambda entry: ({"padchest_gr": 0, "imagenet": 1, "pretrained_trunk": 2}[entry["dataset"]],
                                  entry["partition"] != "train", entry["destination"]))
    total = sum(entry["bytes"] for entry in files)
    cfg = rates or load_v4("cloud")["rates_snapshot"]
    rate = float(cfg["volume_usd_per_gib_month"])
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Invalid storage rate")
    return {"schema": "cxr_audit.s03_dry_run/1", "status": "DRAFT_HG9_BLOCKED",
            "uploads_performed": 0, "destination": destination, "file_count": len(files),
            "transport_crosslinks": crosslinks or {"status": "MISSING"},
            "total_bytes": total, "files": files, "generated_files": generated, "upload_order": "PadChest inputs first; pinned public ImageNet initializer next; S05a trunks last",
            "storage_projection": {"days": storage_days, "gib": total / 2**30,
                                   "rate_snapshot": cfg["date"], "modal_usd_per_gib_month": rate,
                                   "modal_projected_usd": total / 2**30 * rate * storage_days / 30},
            "preconditions_remaining": ["S01/S02 acceptance and source partition proof",
                                        "saved-v3 comparison and upload-key fold binding receipts",
                                        "HG-7", "HG-8", "HG-9", "Modal privacy/account checks"]
                + ([] if crosslinks else ["transport descriptor and shard-offset crosslinks"]),
            "manifest_sha256": sha256_json(files)}


def cloud_stage(*, run_id: str | None = None, manifest: str | None = None,
                destination: str | None = None, dry_run: bool = False,
                storage_days: float = 30.0, out: str | None = None, **options: Any) -> dict[str, Any]:
    """Single-CLI S03 inspections/dry run. Transfers fail closed while HG-9 is open."""
    inspection_modes = ("inspect_training_copy", "hmac_key", "canvas_descriptor_out", "inspect_copy_source",
                        "numeric_receipt", "inspect_components")
    upload_modes = ("upload_report", "hg9_final", "hg9_final_sha256", "transport_factory")
    if (any(options.get(name) is not None for name in upload_modes)
            and any(options.get(name) is not None for name in inspection_modes)):
        raise PermissionError("Upload options cannot be combined with an inspection mode")
    capture = options.get("inspect_training_copy")
    key_path = options.get("hmac_key")
    if capture is not None:
        from cxr_audit.cloud.copy_io import inspect_training_copy

        if (any(options.get(name) is not None for name in ("inspect_components", "inspect_copy_source", "numeric_receipt"))
                or dry_run or manifest is not None or destination is not None or not out or not key_path
                or not run_id or not _RUN_ID.fullmatch(run_id)):
            raise PermissionError("Training-copy inspection needs its local key, run ID and new output; no other modes")
        execution = CodeExecution("S03", run_id, require_clean_checkout()["commit"])
        report = inspect_training_copy(descriptor=Path(capture), key_path=Path(key_path), out=Path(out),
                                       code_execution=execution, descriptor_out=options.get("canvas_descriptor_out"))
        return {key: report[key] for key in ("schema", "status", "rows_compared", "analysis_eligible", "upload_authorized")}
    if options.get("canvas_descriptor_out") is not None:
        raise PermissionError("Standalone descriptor requires --inspect-training-copy")
    if key_path is not None:
        raise PermissionError("Local HMAC key requires --inspect-training-copy")
    copy_graph = options.get("inspect_copy_source")
    numeric = options.get("numeric_receipt")
    if copy_graph is not None:
        from cxr_audit.cloud.copy_source import inspect_copy_source

        if (options.get("inspect_components") is not None or dry_run or manifest is not None
                or destination is not None or not out or not run_id or not _RUN_ID.fullmatch(run_id)):
            raise PermissionError("Copy-source inspection needs run ID and new output; other modes cannot be combined")
        execution = CodeExecution("S03", run_id, require_clean_checkout()["commit"])
        report = inspect_copy_source(graph=Path(copy_graph), out=Path(out), code_execution=execution,
                                     numeric_receipt=Path(numeric) if numeric is not None else None)
        return {key: report[key] for key in ("schema", "status", "analysis_eligible", "upload_authorized", "component_counts", "files_hashed")}
    if numeric is not None:
        raise PermissionError("Numeric evidence binding requires --inspect-copy-source")
    component_graph = options.get("inspect_components")
    if component_graph is not None:
        from cxr_audit.provenance.acceptance_components import inspect_component_graph

        if dry_run or manifest is not None or destination is not None or not out or not run_id or not _RUN_ID.fullmatch(run_id):
            raise PermissionError("Component inspection needs run ID and new output; upload/dry-run options cannot be combined")
        execution = CodeExecution("S03", run_id, require_clean_checkout()["commit"])
        report = inspect_component_graph(graph=Path(component_graph), out=Path(out), code_execution=execution)
        return {key: report[key] for key in ("schema", "status", "analysis_eligible", "upload_authorized", "component_counts", "files_hashed")}
    upload_report = options.get("upload_report")
    gate_options = {name: options.get(name) for name in ("hg9_final", "hg9_final_sha256")}
    factory = options.get("transport_factory")
    if upload_report is None:
        if any(value is not None for value in gate_options.values()) or factory is not None:
            raise PermissionError("An HG-9 gate or transport needs --upload-report; HG-9 blocks every upload")
        if not dry_run:
            raise PermissionError("HG-9 blocks every upload; only --dry-run is implemented/authorized")
    else:
        if dry_run or not out:
            raise PermissionError("Upload is separate from --dry-run and needs a new receipt path (--out)")
        if any(value is None for value in gate_options.values()):
            raise PermissionError("HG-9 blocks every upload; an approving PI FINAL path and SHA-256 are required")
    if not run_id or not _RUN_ID.fullmatch(run_id) or not manifest or not destination:
        raise PermissionError("Dry run needs a safe run ID, manifest and destination")
    published = gate = None
    if upload_report is not None:
        # The gate is verified before any payload, configuration or SDK access (no SDK is imported here).
        published, gate = _approved_report_and_gate(upload_report, gate_options)
    execution = CodeExecution("S03", run_id, require_clean_checkout()["commit"])
    from cxr_audit.provenance import stage_start

    root = repo_root()
    require_unlinked(root)
    evidence_root_is_code_root = root.resolve() == Path(__file__).resolve().parents[3]
    evidence_root_git_state = dict(stage_start.git_state(root))
    run_root = root / "artifacts" / run_id
    target = Path(out) if out else run_root / "S03" / f"dry_run_{destination}.json"
    require_unlinked(target)
    if target.exists():
        raise PermissionError("Dry-run evidence exists; choose a new output path instead of replacing it")
    snapshot = StagingSnapshot()
    try:
        payload = snapshot.read_json(Path(manifest), role="input_manifest", name="staging_manifest")
        transport = None
        if isinstance(payload, dict) and set(payload) == {"files", "transport"}:
            transport, payload = payload["transport"], payload["files"]
        if not isinstance(payload, list):
            raise TypeError("not a file list or transport package")
        try:
            items = validate_upload_manifest(payload, destination)
        except (CloudPolicyError, TypeError, ValueError):
            raise CloudPolicyError("Upload manifest failed the CPE-CXR-1 schema/allowlist") from None
        partitions = sorted({item.partition for item in items if item.dataset == "padchest_gr"})
        markers = set()
        for partition in partitions:
            markers.update(require_partition_access(partition, run_root, purpose="outcomes"))
        for name in sorted(markers):
            snapshot.read_json(run_root / name, role="freeze_marker", name=name)
        qualification = root / "protocol/qualification"
        evidence_paths = sorted(qualification.glob("s05a_*_completion_*.json"))
        evidence = [snapshot.read_json(path, role="s05a_completion", name=path.name) for path in evidence_paths]
        cloud_cfg = snapshot.read_yaml(root / "configs/v4/cloud.yaml", name="configs/v4/cloud.yaml")
        rates = cloud_cfg["rates_snapshot"]
        model = None
        if any(item.dataset == "imagenet" for item in items):
            model = snapshot.read_yaml(root / "configs/v4/models.yaml", name="configs/v4/models.yaml")["backbones"]["resnet50"]
        sections = {"cloud.rates_snapshot": sha256_json(rates)}
        if model is not None:
            sections["models.backbones.resnet50"] = sha256_json(model)
        report = build_dry_run(payload, destination=destination, run_root=run_root,
                               storage_days=storage_days, completion_evidence=evidence, transport=transport,
                               rates=rates, model_pin=model)

        def verify_inspection(*, check_payloads=False):
            require_unlinked(root)
            if stage_start.git_state(root) != evidence_root_git_state:
                raise CloudPolicyError("Dry-run evidence-root Git state changed during inspection; preserve inputs")
            if sorted(qualification.glob("s05a_*_completion_*.json")) != evidence_paths:
                raise CloudPolicyError("S05a completion evidence inventory changed during dry-run inspection")
            for partition in partitions:
                require_partition_access(partition, run_root, purpose="outcomes")
            snapshot.verify()
            if check_payloads:
                for item in items:
                    try:
                        require_local_file_matches(item)
                    except (OSError, ValueError, TypeError, CloudPolicyError):
                        raise CloudPolicyError("A staging payload changed before report publication; preserve evidence") from None
            execution.require_unchanged()
            require_unlinked(target)
            if target.exists():
                raise PermissionError("Dry-run evidence appeared during inspection; preserve it")

        verify_inspection()
        report["inspection_provenance"] = {
            "schema": "cxr_audit.s03_inspection_provenance/1", "code_execution": execution.record(),
            "inputs": snapshot.records(), "consumed_sections_sha256": sections,
            "partitions_checked": partitions, "freeze_markers_checked": sorted(markers),
            "scope": "local_dry_run_inputs_and_code", "full_stage_provenance": False,
            "evidence_root_is_code_root": evidence_root_is_code_root,
            "evidence_root_git_state": evidence_root_git_state,
        }
        report["preconditions_remaining"].append("complete SOP-05 host/environment and stage acceptance record")
        if published is not None:
            return _upload_package(report, items, published, gate, cloud_cfg=cloud_cfg, factory=factory,
                                   target=target, root=root, run_id=run_id, verify_inspection=verify_inspection)
        target.parent.mkdir(parents=True, exist_ok=True)
        for generated in report["generated_files"]:
            companion = target.with_name("canvas_manifest_" + generated["file"]["sha256"] + ".json")
            require_unlinked(companion)
            payload_bytes = (json.dumps(generated["content"], sort_keys=True, indent=2) + "\n").encode("utf-8")
            with companion.open("xb") as handle:
                handle.write(payload_bytes)
        verify_inspection(check_payloads=True)
        write_json_atomic(target, report)
        return {"status": report["status"], "uploads_performed": 0, "file_count": report["file_count"],
                "total_bytes": report["total_bytes"], "report_sha256": sha256_file(target),
                "storage_projection": report["storage_projection"]}
    except PermissionError:
        raise
    except Exception as exc:  # noqa: BLE001 - parser/filesystem errors must not echo restricted text
        if upload_report is not None:
            raise CloudPolicyError(f"S03 upload refused ({type(exc).__name__}); existing evidence and remote "
                                   "objects preserved; nothing retried or deleted") from None
        raise CloudPolicyError(f"S03 dry-run refused ({type(exc).__name__}); existing evidence preserved; no upload") from None


def _approved_report_and_gate(upload_report: Any, gate_options: dict[str, Any]) -> tuple[bytes, Any]:
    """Capture the approved dry-run report bytes and verify the HG-9 FINAL that names their exact SHA-256."""
    from cxr_audit.cloud import s03_transfer

    path = Path(str(upload_report))
    if not path.is_absolute():
        raise PermissionError("The approved dry-run report path must be absolute")
    try:
        require_unlinked(path)
        published = path.read_bytes()
    except Exception:  # noqa: BLE001 - path-bearing errors never leave this boundary
        raise PermissionError("The approved dry-run report is unreadable or linked") from None
    gate = s03_transfer.require_hg9_gate({"final_path": str(gate_options["hg9_final"]),
                                          "final_sha256": str(gate_options["hg9_final_sha256"])},
                                         hashlib.sha256(published).hexdigest())
    return published, gate


def _upload_package(report: dict[str, Any], items: list[UploadItem], published: bytes, gate: Any, *,
                    cloud_cfg: dict[str, Any], factory: Any, target: Path, root: Path, run_id: str,
                    verify_inspection: Any) -> dict[str, Any]:
    """Transfer the one re-inspected package that the HG-9 FINAL approved; publish one exclusive receipt.

    The fresh re-inspection must equal the approved report. The storage guard and the existing ledger are
    checked, and the receipt directory plus an exclusive attempt record behind a strict directory durability
    barrier are prepared, before the transport (the Modal SDK by default) is created; a failed barrier refuses
    there and keeps every file. The issued gate/package binding is re-checked immediately before the transport.
    A stopped transfer still publishes its aggregate receipt, then refuses. Success is returned only after the
    complete outcome is fsynced, linked under the new final name and its directory barrier succeeds; otherwise
    the upload refuses, the attempt record and any outcome bytes are kept, and the refusal states truthfully
    whether complete fsynced outcome bytes exist and whether their durability is established or unknown.
    """
    from cxr_audit.cloud import budget, s03_transfer

    package = s03_transfer.verify_package(published, report, items)
    guarded_usd = s03_transfer.require_storage_reserve(report, cloud_cfg)
    try:
        ledger = root / cloud_cfg["budget"]["ledger"]
    except (KeyError, TypeError):
        raise CloudPolicyError("Upload needs the configured Modal ledger") from None
    require_unlinked(ledger)
    budget.read_ledger(ledger, budget.MODAL_LEDGER_COLUMNS)
    verify_inspection(check_payloads=True)
    code_execution = report["inspection_provenance"]["code_execution"]
    slot = s03_transfer.prepare_receipt(target, {
        "schema": "cxr_audit.s03_upload_attempt/1", "status": "ATTEMPT_STARTED_OUTCOME_PENDING",
        "run_id": run_id, "report_sha256": package.report_sha256, "manifest_sha256": package.manifest_sha256,
        "hg9_final": {"name": gate.final_name, "sha256": gate.final_sha256},
        "objects_planned": len(package.objects), "bytes_planned": package.total_bytes,
        "code_execution": code_execution})
    s03_transfer.require_bound(package, gate)
    transport = (factory or s03_transfer.modal_transport_factory)(gate)
    try:
        receipt = s03_transfer.transfer_package(package, transport, gate=gate,
                                                ledger=s03_transfer.ledger_appender(ledger, run_id))
        stopped = False
    except s03_transfer.TransferRefused as exc:
        receipt, stopped = exc.receipt, True
    receipt = {**receipt, "run_id": run_id, "guarded_storage_usd": guarded_usd, "code_execution": code_execution}
    s03_transfer.publish_receipt(slot, receipt)
    if stopped:
        raise CloudPolicyError(f"S03 upload stopped ({receipt['status']}); receipt written; "
                               "nothing retried or deleted")
    return {"status": receipt["status"], "uploads_performed": len(receipt["objects_read_back_verified"]),
            "file_count": receipt["objects_planned"], "total_bytes": receipt["bytes_planned"],
            "receipt_sha256": sha256_file(target)}


def checkpoint_pull(**options: Any) -> Any:
    stub("S10", "§14.2 Provenance requirements")
