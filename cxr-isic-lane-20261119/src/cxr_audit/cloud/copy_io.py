"""Captured, distinct-file synthetic S03 copy inspection; never shared admission."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cxr_audit.cloud import copy_source as cs
from cxr_audit.cloud import typed_transport as tt
from cxr_audit.data.detector_geometry import REFERENCE
from cxr_audit.data.s02_geometry import _canvas_boxes
from cxr_audit.provenance import acceptance_components as ac
from cxr_audit.provenance.hashing import is_sha256

CAPTURE_SCHEMA = "cxr_audit.training_copy_capture/2"


def _ref(value, snapshot, *, decode=False):
    ac._require(isinstance(value, dict) and set(value) == {"path", "sha256", "bytes"}
                and isinstance(value["path"], str) and is_sha256(value["sha256"])
                and type(value["bytes"]) is int and value["bytes"] > 0,
                "Copy capture artifact reference fields differ")
    path = cs._path(value["path"])
    raw = snapshot.capture(path, digest=value["sha256"], size=value["bytes"], decode=decode)
    return path, raw


def _parquet(snapshot, path, digest):
    raw = snapshot.capture(path, digest=digest, decode=True)
    return pq.read_table(pa.BufferReader(raw)).to_pylist()


def _array(path, arrays):
    with path.open("rb") as handle:
        ac._require(handle.read(6) == b"\x93NUMPY", "Copy canvas requires an NPY payload")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(array, np.memmap):
        arrays.append(array)
    ac._require(isinstance(array, np.memmap) and array.dtype == np.dtype("float32")
                and array.ndim == 3 and array.shape[0] > 0 and array.shape[1:] == (512, 512)
                and array.offset + array.nbytes == path.stat().st_size,
                "Copy canvas must be one exact nonempty float32 NPY payload")
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(array))
    with path.open("rb") as handle:
        ac._require(handle.read(array.offset) == header.getvalue(), "Copy canvas header is not canonical")
    return array


def _source_rows(snapshot, roles, nodes, source, arrays):
    root = Path(roles["s01_candidate"]["path"]).parent
    label_ref = source["partition_files"]["train"]["Y_padchest_gr.parquet"]
    labels = _parquet(snapshot, root / "train/Y_padchest_gr.parquet", label_ref["sha256"])
    allocations = _parquet(snapshot, root / "train_allocations.parquet", source["files"]["train_allocations.parquet"])
    reference = _parquet(snapshot, root / REFERENCE, source["files"][REFERENCE])
    label_map = {row["sample_id"]: row for row in labels}
    fold_map = {row["sample_id"]: row["outer_fold"] for row in allocations}
    geometry_map = {row["sample_id"]: row for row in reference}
    ac._require(len(label_map) == len(labels) == len(fold_map) == len(allocations)
                == len(geometry_map) == len(reference) == source["included"]
                and set(label_map) == set(fold_map) == set(geometry_map), "Copy source whole-population bindings differ")
    rows = []
    units = [node for node in nodes.values() if node["role"] == "s02_unit"]
    units.sort(key=lambda node: str(node["path"]))
    for unit in units:
        path = Path(unit["path"])
        receipt = ac._json(snapshot.capture(path, digest=unit["sha256"], size=unit["bytes"], decode=True))
        files = receipt["files"]
        captured = {name: snapshot.capture(path.parent / name, digest=digest,
                                          decode=name != "canvases.npy") for name, digest in files.items()}
        positions = list(csv.DictReader(io.StringIO(captured["rows.csv"].decode("utf-8"))))
        geometries = pq.read_table(pa.BufferReader(captured["geometry.parquet"])).to_pylist()
        array = _array(path.parent / "canvases.npy", arrays) if receipt["included"] else None
        ac._require(len(positions) == len(geometries) == receipt["included"], "Copy source unit coverage differs")
        for position, geometry in zip(positions, geometries, strict=True):
            sid = position["sample_id"]
            ac._require(sid == geometry["sample_id"] and int(position["offset"]) == geometry["offset"],
                        "Copy source geometry position differs")
            values = [label_map[sid][head] for head in source["head_order"]]
            rows.append({"source_id": sid, "canvas": array[int(position["offset"])],
                         "outer_fold": fold_map[sid], "labels": [0 if value is None else value for value in values],
                         "label_mask": [int(value is not None) for value in values],
                         "box_state": geometry_map[sid]["box_state"], "boxes": _canvas_boxes(geometry_map[sid], geometry)})
    ac._require(len({row["source_id"] for row in rows}) == len(rows), "Copy retained source IDs repeat")
    return rows


def _canvas_descriptor(source, shard_paths, copied, snapshot):
    """Bind a non-admitting reader descriptor to compared actual copy files.

    Paths describe deterministic destinations only; no transfer or final head
    acceptance follows from these canonical bytes embedded in the inspection.
    """
    shards = []
    for index, path in sorted(shard_paths.items()):
        digest, size = snapshot.files[path]
        shards.append({"path": f"padchest_gr/train/{digest}.npy",
                       "partition": "train", "n": int(copied[index].shape[0]),
                       "bytes": size, "sha256": digest})
    content = {"schema": "cxr_audit.padchest_canvases/2", "dataset": "padchest_gr",
               "canvas": 512, "dtype": "float32", "heads": list(source["head_order"]),
               "shards": shards, "fold_manifest_sha256": source["fold_manifest_sha256"],
               "fold_status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON",
               "train_rows_table_schema": tt.TABLE_SCHEMA}
    payload = (json.dumps(content, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return {"content": content, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            "encoding": "utf-8 sorted-keys indent-2 LF with final LF",
            "path_scope": "content_addressed_destination_plan_only",
            "accepted": False}


def inspect_training_copy(*, descriptor, key_path, out, code_execution, descriptor_out=None):
    """Read a versioned local descriptor, compare actual files, publish aggregates only."""
    arrays = []
    try:
        descriptor, key_path, out = map(cs._path, (descriptor, key_path, out))
        ac._require(out.name == "training_copy_inspection.json" and not out.exists(), "Copy inspection output must be new")
        if descriptor_out is not None:
            descriptor_out = cs._path(descriptor_out)
            ac._require(descriptor_out.name == "canvas_descriptor.json" and not descriptor_out.exists()
                        and descriptor_out not in {descriptor, key_path, out},
                        "Standalone descriptor output must be new and distinct")
        # Dispatch never grants access: each branch recaptures/validates its own
        # schema and execution; a change between these reads refuses that branch.
        dispatch = cs._Inputs()
        doc = ac._json(dispatch.capture(cs._path(descriptor), decode=True))
        if (isinstance(doc, dict) and doc.get("schema") == "cxr_audit.training_copy_capture/3"
                and doc.get("scope") == "synthetic_complete_placement_component"):
            from cxr_audit.cloud.complete_copy import inspect_generator_copy

            return inspect_generator_copy(descriptor=descriptor, key_path=key_path, out=out,
                                          execution=code_execution, arrays=arrays, descriptor_out=descriptor_out)
        return _inspect(descriptor, key_path, out, code_execution, arrays, descriptor_out)
    except ac.ComponentInspectionError:
        raise
    except Exception as exc:  # noqa: BLE001 - never expose parser text, identifiers or key material
        raise ac.ComponentInspectionError(f"Training-copy inspection refused ({type(exc).__name__}); preserve inputs") from None
    finally:
        for array in arrays:
            array._mmap.close()


def _inspect(descriptor, key_path, out, execution, arrays, descriptor_out, *, defer_publication=False):
    descriptor, key_path, out = map(cs._path, (descriptor, key_path, out))
    ac._require(out.name == "training_copy_inspection.json" and not out.exists(), "Copy inspection output must be new")
    if descriptor_out is not None:
        descriptor_out = cs._path(descriptor_out)
        ac._require(descriptor_out.name == "canvas_descriptor.json" and not descriptor_out.exists()
                    and descriptor_out not in {descriptor, key_path, out},
                    "Standalone descriptor output must be new and distinct")
    initial = cs._Inputs()
    raw = initial.capture(descriptor, decode=True)
    doc = ac._json(raw)
    # Version refusal precedes all table, key and source-graph IO.
    fields = {"schema", "table_schema", "scope", "source_graph", "numeric_receipt", "head_order",
              "shard_size", "copy_root", "table", "shards"}
    ac._require(isinstance(doc, dict) and set(doc) == fields and doc["schema"] == CAPTURE_SCHEMA
                and doc["table_schema"] == tt.TABLE_SCHEMA and doc["scope"] == "padchest_gr/train",
                "Copy capture requires the explicit v2 descriptor and table versions")
    graph, _ = _ref(doc["source_graph"], initial)
    numeric, _ = _ref(doc["numeric_receipt"], initial)
    report, snapshot, roles, nodes, source, cache = cs._inspect(
        graph=graph, numeric_receipt=numeric, out=out, execution=execution, capture_only=True)
    ac._require(doc["head_order"] == source["head_order"] and type(doc["shard_size"]) is int
                and doc["shard_size"] > 0, "Copy capture whole head order or packing differs")
    copy_root = cs._path(doc["copy_root"])
    immutable_roots = [Path(roles[role]["path"]).parent for role in ("s01_candidate", "s02_identity")]
    immutable_roots.append(Path(roles["saved_v3_reference"]["source_root"]))
    ac._require(copy_root.is_dir() and not any(copy_root.is_relative_to(root) for root in immutable_roots)
                and not out.is_relative_to(copy_root) and key_path != out and key_path != descriptor
                and not key_path.is_relative_to(copy_root), "Copy payload, key or output routes alias inputs")
    if descriptor_out is not None:
        ac._require(not descriptor_out.is_relative_to(copy_root)
                    and not any(descriptor_out.is_relative_to(root) for root in immutable_roots),
                    "Standalone descriptor output aliases an immutable input directory")
    ac._require(32 <= key_path.stat().st_size <= 4096, "Local HMAC key has invalid length")
    secret = initial.capture(key_path, decode=True)
    table_path, table_raw = _ref(doc["table"], initial, decode=True)
    ac._require(isinstance(doc["shards"], list) and bool(doc["shards"]), "Copy shard inventory is empty")
    shard_paths, copied = {}, {}
    for item in doc["shards"]:
        ac._require(isinstance(item, dict) and set(item) == {"index", "file"}
                    and type(item["index"]) is int and item["index"] >= 0
                    and item["index"] not in shard_paths, "Copy shard inventory is invalid")
        path, _ = _ref(item["file"], initial)
        shard_paths[item["index"]] = path
    expected = {table_path, *shard_paths.values()}
    ac._require(len(expected) == len(shard_paths) + 1 and all(path.parent == copy_root for path in expected),
                "Copy files must be distinct direct payload members")
    def membership():
        ac._require(set(copy_root.iterdir()) == expected, "Copy directory contains undeclared payloads")
        for path in expected:
            cs._path(path)
            ac._require(path.is_file(), "Copy directory member is not a file")
    membership()
    def distinct():
        sources = set(snapshot.files) | {descriptor, key_path, graph, numeric}
        source_inodes = {(path.stat().st_dev, path.stat().st_ino) for path in sources}
        targets = [(path.stat().st_dev, path.stat().st_ino) for path in expected]
        ac._require(all(ino for _, ino in targets) and len(set(targets)) == len(targets)
                    and not set(targets) & source_inodes and not expected & sources,
                    "Copy files alias original inputs or each other")
        return targets
    target_inodes = distinct()
    for index, path in shard_paths.items():
        copied[index] = _array(path, arrays)
    source_rows = _source_rows(snapshot, roles, nodes, source, arrays)
    ac._require(len(source_rows) == cache["included"], "Copy retained population differs from S02")
    table_rows = tt.decode(table_raw, doc["head_order"])
    compared = tt.compare(source_rows, table_rows, copied, secret,
                          head_order=doc["head_order"], shard_size=doc["shard_size"])
    canvas_descriptor = _canvas_descriptor(source, shard_paths, copied, initial)
    report.update({"schema": "cxr_audit.training_copy_inspection/2", "table_schema": tt.TABLE_SCHEMA,
                   "canvas_descriptor": canvas_descriptor,
                   "status": "CONTENT_COPY_VERIFIED_NOT_ACCEPTED", "capture_sha256": hashlib.sha256(raw).hexdigest(),
                   "table_sha256": doc["table"]["sha256"], "copy_shard_sha256":
                   {str(index): initial.files[path][0] for index, path in sorted(shard_paths.items())},
                   "HMAC_content_comparison_performed": True, "actual_copy_files_snapshot_verified": True,
                   "rows_compared": compared["rows_compared"], "shards_compared": compared["shards_compared"],
                   "all_pixels_labels_masks_geometry_folds_equal": True,
                   "source_allocation_sha256": source["files"]["train_allocations.parquet"],
                   "source_labels_sha256": source["partition_files"]["train"]["Y_padchest_gr.parquet"]["sha256"]})
    def verify():
        membership()
        ac._require(distinct() == target_inodes,
                    "Copy file identity changed before publication")
        ac._require(out not in snapshot.files and out not in initial.files, "Copy output aliases captured input")
        snapshot.verify()
        initial.verify()
        execution.require_unchanged()
    if defer_publication:
        ac._require(descriptor_out is None, "Deferred train comparison cannot publish a standalone descriptor")
        return report, {"verify": verify, "files": set(snapshot.files) | set(initial.files),
                        "immutable_roots": immutable_roots, "copy_root": copy_root}
    if descriptor_out is not None:
        # This pair is deliberately not called atomic. If the later report
        # publication fails, retain the standalone component as incomplete evidence.
        # It grants no admission without the still-missing shared acceptance chain.
        ac._publish_new(descriptor_out, canvas_descriptor["content"], verify)
        initial.capture(descriptor_out, digest=canvas_descriptor["sha256"],
                        size=canvas_descriptor["bytes"])
        report["standalone_descriptor_written"] = True
    ac._publish_new(out, report, verify)
    return report
