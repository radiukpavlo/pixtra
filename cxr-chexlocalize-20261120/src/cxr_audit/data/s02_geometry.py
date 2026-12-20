"""Captured S01/S02 geometry and exclusion consistency, never detector admission.

This pure, bounded per-unit inspection never opens a path or source locator. The
caller must first inspect S01 native geometry, guard/capture the exact inputs and
recheck them before publication. Derived canvas boxes exist transiently only:
there is no persisted transported-reference artifact or receipt to compare here.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
from collections import Counter
from typing import Any

from cxr_audit.data.detector_geometry import (
    FRAME,
    NORMALIZED,
    REFERENCE,
    _boxes,
    _json,
    _reference_schema,
)
from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_json

CANDIDATE = "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
STATES = frozenset({"OBSERVED", "NOT_LOCALIZABLE", "UNCERTAIN", "QC_BLOCKED"})
REASONS = frozenset({"DECODE_FAILURE", "nonfinite_intensity", "zero_percentile_span"})
KEYS = ["sample_id", "source_row", "shard", "offset"]


class S02GeometryError(PermissionError):
    """The supplied cache and source geometry do not form one complete binding."""


def _require(condition, message):
    if not condition:
        raise S02GeometryError(message)


def _sha(raw):
    _require(type(raw) is bytes, "S02 geometry inspection requires captured immutable bytes")
    return hashlib.sha256(raw).hexdigest()


def _same(left, right):
    return sha256_json(left) == sha256_json(right)


def _geometry_schema():
    import pyarrow as pa

    return pa.schema([
        ("sample_id", pa.string()), ("source_row", pa.int64()), ("shard", pa.int32()), ("offset", pa.int32()),
        ("image_w", pa.int32()), ("image_h", pa.int32()), ("canvas_w", pa.int32()), ("canvas_h", pa.int32()),
        ("scale_x", pa.float64()), ("scale_y", pa.float64()), ("pad_x", pa.int32()), ("pad_y", pa.int32()),
        ("p_lo", pa.float64()), ("p_hi", pa.float64()), ("pad_fraction", pa.float64()),
        ("qc_finite", pa.bool_()), ("qc_nonconstant", pa.bool_()),
    ])


def _table(raw, *, schema, row_count):
    import pyarrow as pa
    import pyarrow.parquet as pq

    _sha(raw)
    parquet = pq.ParquetFile(pa.BufferReader(raw))
    _require(parquet.schema_arrow.equals(schema, check_metadata=True) and parquet.metadata.num_rows == row_count,
             "Captured S02 geometry Parquet schema, metadata or declared row count differs")
    table = parquet.read(use_pandas_metadata=False)
    table.validate(full=True)
    return table


def _canvas_boxes(reference, geometry):
    """The 20261019-0050 per-row transform; float64, no clipping/rounding/rotation."""
    if reference["box_state"] != "OBSERVED":
        _require(reference["official_boxes"] is None, "Nonobserved native geometry must remain null")
        return None
    boxes = _boxes(reference["official_boxes"], reference["image_width"], reference["image_height"])
    result = []
    for x0, y0, x1, y1 in boxes:
        box = [geometry["scale_x"] * x0 + geometry["pad_x"], geometry["scale_y"] * y0 + geometry["pad_y"],
               geometry["scale_x"] * x1 + geometry["pad_x"], geometry["scale_y"] * y1 + geometry["pad_y"]]
        _require(all(math.isfinite(value) for value in box) and box[0] < box[2] and box[1] < box[3],
                 "Native boxes cannot be represented as finite nondegenerate canvas geometry")
        result.append(box)
    return result


class S02GeometryInspection:
    """Additional pure consistency checks after existing S01 and S02 component checks.

    Retains source metadata and small per-unit identities/counts, never canvas
    tensors or every unit's raw bytes. NPY pixels and code-execution records remain
    checked by the existing component verifier. Their original-source authenticity,
    QC dispositions and on-the-fly equality are not established by this helper.
    """

    def __init__(self, *, manifest_raw: bytes, normalized_raw: bytes, reference_raw: bytes,
                 identity_raw: bytes, preprocessing_sha256: str, adapter_sha256: str):
        try:
            self._prepare(manifest_raw, normalized_raw, reference_raw, identity_raw,
                          preprocessing_sha256, adapter_sha256)
        except S02GeometryError:
            raise
        except Exception:  # noqa: BLE001 - Captured parser details and identifiers must stay private.
            raise S02GeometryError("Captured S01/S02 geometry inputs are malformed or inconsistent") from None

    def _prepare(self, manifest_raw, normalized_raw, reference_raw, identity_raw, preprocessing_sha256, adapter_sha256):
        source_sha = _sha(manifest_raw)
        _sha(identity_raw)
        manifest, identity = _json(manifest_raw), _json(identity_raw)
        _require(isinstance(manifest, dict) and manifest.get("schema") == "cxr_audit.s01_B_contract/2"
                 and manifest.get("stage") == "S01" and manifest.get("scope") == "train_only"
                 and manifest.get("status") == CANDIDATE and manifest.get("heads_status") == "CANDIDATE_NOT_FROZEN"
                 and type(manifest.get("included")) is int and manifest["included"] > 0
                 and isinstance(manifest.get("files"), dict)
                 and set(manifest.get("partition_files", {})) == {"train"},
                 "S02 geometry requires the pinned unpromoted training-only S01 source")
        _require(isinstance(identity, dict)
                 and set(identity) == {"schema", "partition", "canvas", "dtype", "percentiles", "shard_size",
                                       "source_manifest_sha256", "source_ordered_row_sha256", "preprocessing_sha256",
                                       "adapter_sha256", "code_binding"}
                 and identity["schema"] == "cxr_audit.padchest_local_cache/1" and identity["partition"] == "train"
                 and type(identity["canvas"]) is int and identity["canvas"] == 512 and identity["dtype"] == "float32"
                 and _same(identity["percentiles"], [0.5, 99.5])
                 and type(identity["shard_size"]) is int and 1 <= identity["shard_size"] <= 512
                 and identity["source_manifest_sha256"] == source_sha
                 and identity["source_ordered_row_sha256"] == manifest.get("ordered_row_sha256")
                 and is_sha256(preprocessing_sha256) and is_sha256(adapter_sha256)
                 and identity["preprocessing_sha256"] == preprocessing_sha256 and identity["adapter_sha256"] == adapter_sha256,
                 "S02 geometry cache/source or consumed producer contract differs")
        for name, raw in ((NORMALIZED, normalized_raw), (REFERENCE, reference_raw)):
            _require(is_sha256(manifest["files"].get(name)) and _sha(raw) == manifest["files"][name],
                     "A captured native geometry source differs from its S01 file hash")
        records = [_json(line) for line in normalized_raw.splitlines()]
        _require(all(isinstance(row, dict) and isinstance(row.get("meta"), dict)
                     and row["meta"].get("dataset") == "padchest_gr" and row["meta"].get("split") == "train"
                     and row["meta"].get("qc_orientation_verified") is True for row in records),
                 "S02 geometry source rows are outside verified training orientation/scope")
        ids = [row["meta"]["sample_id"] for row in records]
        _require(ids and all(isinstance(value, str) for value in ids) and ids == sorted(set(ids))
                 and len(records) == manifest["included"] and hash_ids(ids) == manifest.get("ordered_row_sha256"),
                 "S02 geometry source order or inventory differs")
        entry = manifest["partition_files"]["train"].get(REFERENCE.removeprefix("train/"))
        _require(_same(entry, {"sha256": manifest["files"][REFERENCE], "rows": len(records),
                               "ordered_row_sha256": manifest["ordered_row_sha256"]}),
                 "S02 geometry native reference inventory differs")
        # All scope/hash/producer checks precede this first Parquet allocation.
        reference = _table(reference_raw, schema=_reference_schema(), row_count=len(records))
        _require(reference.schema.equals(_reference_schema(), check_metadata=True) and len(reference) == len(records)
                 and all(reference[field.name].null_count == 0 for field in reference.schema if not field.nullable),
                 "S02 geometry native reference schema or required values differ")
        references = reference.to_pylist()
        for record, ref in zip(records, references, strict=True):
            meta = record["meta"]
            _require(all(type(meta.get(key)) is int and 0 < meta[key] <= 2**31 - 1
                         for key in ("image_width", "image_height"))
                     and _same([ref[k] for k in ("sample_id", "patient_id", "image_width", "image_height")],
                               [meta[k] for k in ("sample_id", "patient_id", "image_width", "image_height")])
                     and ref["coordinate_frame"] == FRAME and ref["box_state"] in STATES,
                     "S02 geometry native frame, dimensions, state or source-row join differs")
            if ref["box_state"] == "OBSERVED":
                _boxes(ref["official_boxes"], ref["image_width"], ref["image_height"])
            else:
                _require(ref["official_boxes"] is None, "Nonobserved native geometry must remain null")
        self.identity, self.records, self.references = identity, records, references
        self.source_sha, self.identity_sha = source_sha, sha256_json(identity)
        self.units: dict[int, dict[str, Any]] = {}
        self.retained, self.excluded, self.reasons = Counter(), Counter(), Counter()
        self.boxes = 0

    def inspect_unit(self, *, receipt_raw: bytes, rows_raw: bytes, geometry_raw: bytes) -> None:
        try:
            self._inspect_unit(receipt_raw, rows_raw, geometry_raw)
        except S02GeometryError:
            raise
        except Exception:  # noqa: BLE001 - Redact captured CSV/Parquet/JSON parser details.
            raise S02GeometryError("Captured S02 unit geometry or exclusion binding differs") from None

    def _inspect_unit(self, receipt_raw, rows_raw, geometry_raw):
        digest = _sha(receipt_raw)
        receipt = _json(receipt_raw)
        _require(isinstance(receipt, dict) and set(receipt) == {"schema", "identity", "included", "excluded",
                                                               "code_execution", "ordered_row_sha256", "files"}
                 and receipt["schema"] == "cxr_audit.padchest_cache_unit/1" and isinstance(receipt["identity"], dict),
                 "S02 geometry unit receipt schema differs")
        unit = receipt["identity"]
        index, size = unit.get("index"), self.identity["shard_size"]
        _require(type(index) is int and index >= 0 and index not in self.units, "S02 geometry unit is repeated or invalid")
        start = index * size
        records = self.records[start:start + size]
        _require(records and _same(unit, {"cache_identity_sha256": self.identity_sha, "index": index, "start": start,
                                         "source_rows": len(records), "source_records_sha256": sha256_json(records)})
                 and type(receipt["included"]) is int and receipt["included"] >= 0
                 and isinstance(receipt["excluded"], list)
                 and receipt["included"] + len(receipt["excluded"]) == len(records),
                 "S02 geometry unit source slice or included/excluded count differs")
        _require(isinstance(receipt["files"], dict) and set(receipt["files"]) == {"canvases.npy", "rows.csv", "geometry.parquet"}
                 and all(is_sha256(value) for value in receipt["files"].values())
                 and _sha(rows_raw) == receipt["files"]["rows.csv"]
                 and _sha(geometry_raw) == receipt["files"]["geometry.parquet"],
                 "Captured S02 row or geometry bytes differ from their unit receipt")
        table = _table(geometry_raw, schema=_geometry_schema(), row_count=receipt["included"])
        _require(table.schema.equals(_geometry_schema(), check_metadata=True)
                 and len(table) == receipt["included"] and all(table[name].null_count == 0 for name in table.column_names),
                 "S02 geometry schema, metadata, row count or required values differ")
        geometry = table.to_pylist()
        reader = csv.DictReader(io.StringIO(rows_raw.decode("utf-8"), newline=""), strict=True)
        rows = list(reader)
        _require(reader.fieldnames == KEYS and len(rows) == len(geometry)
                 and hash_ids(row["sample_id"] for row in geometry) == receipt["ordered_row_sha256"],
                 "S02 geometry row inventory or ordered-row hash differs")
        covered, retained, excluded, reasons = set(), Counter(), Counter(), Counter()
        boxes = 0

        def bind(item):
            position = item.get("source_row")
            _require(type(position) is int and start <= position < start + len(records) and position not in covered
                     and item.get("sample_id") == self.records[position]["meta"]["sample_id"],
                     "S02 geometry row/exclusion does not match one unique native source position")
            covered.add(position)
            return self.records[position]["meta"], self.references[position]

        previous = start - 1
        for offset, (row, geom) in enumerate(zip(rows, geometry, strict=True)):
            _require(set(row) == set(KEYS) and row == {key: str(geom[key]) for key in KEYS}
                     and geom["shard"] == index and geom["offset"] == offset and geom["source_row"] > previous,
                     "S02 geometry row, unit, offset or canonical survivor ordering differs")
            meta, ref = bind(geom)
            previous = geom["source_row"]
            width, height = meta["image_width"], meta["image_height"]
            # Exactly canvas.to_canvas's existing Python round convention.
            scale = 512 / float(max(height, width))
            canvas_h, canvas_w = max(1, round(height * scale)), max(1, round(width * scale))
            expected = {"image_w": width, "image_h": height, "canvas_w": canvas_w, "canvas_h": canvas_h,
                        "scale_x": canvas_w / float(width), "scale_y": canvas_h / float(height),
                        "pad_x": (512 - canvas_w) // 2, "pad_y": (512 - canvas_h) // 2,
                        "pad_fraction": 1.0 - canvas_w * canvas_h / float(512 * 512)}
            _require(all(geom[key] == value for key, value in expected.items())
                     and all(type(geom[key]) is float and math.isfinite(geom[key]) for key in ("scale_x", "scale_y", "p_lo", "p_hi"))
                     and geom["scale_x"] > 0 and geom["scale_y"] > 0 and geom["p_hi"] > geom["p_lo"]
                     and geom["qc_finite"] is True and geom["qc_nonconstant"] is True,
                     "S02 per-row geometry, padding, scales or recorded QC differs from its native source")
            transformed = _canvas_boxes(ref, geom)
            retained[ref["box_state"]] += 1
            boxes += len(transformed or [])
        previous = start - 1
        for row in receipt["excluded"]:
            _require(isinstance(row, dict) and set(row) == {"sample_id", "source_row", "reason"}
                     and row["reason"] in REASONS and type(row["source_row"]) is int and row["source_row"] > previous,
                     "S02 geometry exclusion reason, schema or ordering differs")
            _, ref = bind(row)
            previous = row["source_row"]
            excluded[ref["box_state"]] += 1
            reasons[row["reason"]] += 1
        _require(covered == set(range(start, start + len(records))), "S02 native survivor/exclusion coverage is incomplete")
        self.units[index] = {"directory": f"shard-{index:06d}", "receipt_sha256": digest,
                             "included": receipt["included"], "excluded": len(receipt["excluded"])}
        self.retained.update(retained)
        self.excluded.update(excluded)
        self.reasons.update(reasons)
        self.boxes += boxes

    def finish(self, manifest_raw: bytes) -> dict[str, Any]:
        try:
            _sha(manifest_raw)
            manifest = _json(manifest_raw)
            expected_units = (len(self.records) + self.identity["shard_size"] - 1) // self.identity["shard_size"]
            _require(set(self.units) == set(range(expected_units)), "S02 geometry inspection needs every exact source unit")
            units = [self.units[index] for index in sorted(self.units)]
            included, excluded = sum(self.retained.values()), sum(self.excluded.values())
            _require(isinstance(manifest, dict) and manifest.get("stage") == "S02" and manifest.get("scope") == "train_only"
                     and manifest.get("status") == CANDIDATE and manifest.get("identity_sha256") == self.identity_sha
                     and manifest.get("source_manifest_sha256") == self.source_sha
                     and all(type(manifest.get(key)) is int for key in ("source_rows", "included", "excluded", "shards"))
                     and manifest["source_rows"] == len(self.records) == included + excluded
                     and manifest["included"] == included and manifest["excluded"] == excluded
                     and manifest["shards"] == len(units) and _same(manifest.get("units"), units)
                     and manifest.get("analysis_eligible") is False and manifest.get("upload_authorized") is False,
                     "S02 geometry manifest source, exact unit inventory or coverage differs")
            return {"source_rows": len(self.records), "included": included, "excluded": excluded,
                    "retained_box_states": dict(sorted(self.retained.items())),
                    "excluded_box_states": dict(sorted(self.excluded.items())),
                    "recorded_exclusion_reasons": dict(sorted(self.reasons.items())), "transient_canvas_boxes": self.boxes,
                    "analysis_eligible": False, "upload_authorized": False, "real_input_admission": False,
                    "manual_QC_verified": False, "S02_on_the_fly_acceptance_verified": False,
                    "transport_geometry_verified": False, "original_source_authenticated": False}
        except S02GeometryError:
            raise
        except Exception:  # noqa: BLE001 - Public aggregate boundary must never echo private parser values.
            raise S02GeometryError("Captured S02 manifest geometry/exclusion binding differs") from None
