"""S02 PadChest train-only cache using the locked preprocessing implementation.

Local row keys and geometry are restricted artifacts, never upload manifests.
An S01 candidate remains a candidate: numeric cache checks cannot grant analysis
eligibility, approve folds, open a sealed split or authorize a transfer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

from cxr_audit.config import repo_root
from cxr_audit.data import canvas
from cxr_audit.data.padchest_gr import BindingError, restricted_path, verify_source
from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_file, sha256_json
from cxr_audit.provenance.stage_start import CodeExecution, require_clean_checkout
from cxr_audit.provenance.status import fsync_dir, write_json_atomic

NORMALIZED = "normalized_padchest_gr_train.jsonl"
GEOMETRY = pa.schema([
    ("sample_id", pa.string()), ("source_row", pa.int64()), ("shard", pa.int32()), ("offset", pa.int32()),
    ("image_w", pa.int32()), ("image_h", pa.int32()), ("canvas_w", pa.int32()), ("canvas_h", pa.int32()),
    ("scale_x", pa.float64()), ("scale_y", pa.float64()), ("pad_x", pa.int32()), ("pad_y", pa.int32()),
    ("p_lo", pa.float64()), ("p_hi", pa.float64()), ("pad_fraction", pa.float64()),
    ("qc_finite", pa.bool_()), ("qc_nonconstant", pa.bool_()),
])


def _records(source_manifest: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    manifest_bytes = source_manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    # The public descriptor is checked before any source-table read or hash.
    if (manifest.get("stage") != "S01" or manifest.get("scope") != "train_only"
            or manifest.get("status") != "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"):
        raise BindingError("S02 currently requires the training-only S01 candidate contract")
    digest = manifest.get("files", {}).get(NORMALIZED)
    if not is_sha256(digest):
        raise BindingError("Missing normalized S01 source identity")
    source = restricted_path(source_manifest.parent, NORMALIZED)
    if sha256_file(source) != digest:
        raise BindingError("Normalized S01 source hash differs")
    with source.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    ids = []
    image_paths = set()
    for row in records:
        meta = row["meta"]
        if (meta.get("dataset") != "padchest_gr" or meta.get("split") != "train"
                or meta.get("qc_orientation_verified") is not True):
            raise BindingError("S02 row is outside the admitted training image scope")
        sid = meta.get("sample_id")
        if not isinstance(sid, str) or not sid.startswith("padchest_gr/") or any(c in sid for c in "\r\n"):
            raise BindingError("Invalid local sample identifier")
        if any(type(meta.get(k)) is not int or meta[k] <= 0 for k in ("image_width", "image_height")):
            raise BindingError("Missing native image dimensions")
        refs = [ref for ref in row["source_refs"] if ref.get("role") == "image"]
        if len(refs) != 1 or refs[0]["path"] in image_paths:
            raise BindingError("Image source identity is missing or repeated")
        image_paths.add(refs[0]["path"])
        ids.append(sid)
    if (not ids or ids != sorted(set(ids)) or len(ids) != manifest.get("included")
            or hash_ids(ids) != manifest.get("ordered_row_sha256")):
        raise BindingError("S01 count, ordering or row identity differs")
    return manifest, records, hashlib.sha256(manifest_bytes).hexdigest()


def _verify_source_snapshot(source_manifest: Path, manifest_sha256: str, normalized_sha256: str) -> None:
    """Only called after the train-only descriptor gate; never repair source drift."""
    try:
        if (sha256_file(source_manifest) != manifest_sha256
                or sha256_file(restricted_path(source_manifest.parent, NORMALIZED)) != normalized_sha256):
            raise ValueError("source hash changed")
    except (OSError, ValueError, TypeError):
        raise BindingError("S02 source changed during cache construction; inputs and existing cache evidence preserved") from None


def _render(row: dict[str, Any], data_root: Path) -> tuple[np.ndarray | None, dict[str, Any]]:
    ref = next(ref for ref in row["source_refs"] if ref["role"] == "image")
    path = verify_source(data_root, ref)
    try:
        with Image.open(path) as im:
            if (im.format != "PNG" or im.mode not in {"L", "I;16", "I;16B", "I"}
                    or getattr(im, "n_frames", 1) != 1):
                raise BindingError("S02 requires a native single-frame grayscale PNG")
            arr = np.asarray(im)
            if arr.ndim != 2 or arr.shape != (row["meta"]["image_height"], row["meta"]["image_width"]):
                raise BindingError("S02 native image dimensions differ from S01")
        return canvas.to_canvas(arr, size=canvas.CANVAS_FINETUNE)
    except BindingError:
        raise
    except (UnidentifiedImageError, OSError):
        return None, {"reason": "DECODE_FAILURE"}
    except canvas.CanvasQCError as exc:
        return None, {"reason": exc.reason}


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _code_binding(execution: CodeExecution | None) -> dict[str, Any] | None:
    if execution is None:
        return None
    return {"stage": execution.stage, "run_id": execution.run_id,
            "code_commit": execution.code_commit, "dirty": False}


def _verify_code_record(record: Any, binding: dict[str, Any] | None) -> None:
    if binding is None:
        if record is not None:
            raise BindingError("S02 kernel cache contains unexpected execution evidence")
        return
    expected = {"schema": "cxr_audit.code_execution/1", "scope": "code_identity_only", **binding}
    if (not isinstance(record, dict) or set(record) != set(expected) | {"started_utc", "recorded_utc"}
            or any(record.get(key) != value for key, value in expected.items()) or record.get("dirty") is not False):
        raise BindingError("S02 shard code execution differs from the cache binding")
    try:
        start, end = (datetime.fromisoformat(record[key]) for key in ("started_utc", "recorded_utc"))
        if start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0) or end < start:
            raise ValueError("Invalid execution interval")
    except (TypeError, ValueError):
        raise BindingError("S02 shard code execution has an invalid UTC interval") from None


def _verify_unit(path: Path, expected: dict[str, Any], source_records: list[dict[str, Any]],
                 code_binding: dict[str, Any] | None = None) -> dict[str, Any]:
    receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
    if (not isinstance(receipt, dict) or receipt.get("schema") != "cxr_audit.padchest_cache_unit/1"
            or receipt.get("identity") != expected):
        raise BindingError("S02 resume shard identity differs; preserved without overwrite")
    _verify_code_record(receipt.get("code_execution"), code_binding)
    if (type(receipt.get("included")) is not int or receipt["included"] < 0
            or not isinstance(receipt.get("excluded"), list)
            or receipt["included"] + len(receipt["excluded"]) != len(source_records)
            or len(source_records) != expected["source_rows"]
            or sha256_json(source_records) != expected["source_records_sha256"]):
        raise BindingError("S02 shard counts or source-slice binding differ")
    if not isinstance(receipt.get("files"), dict) or set(receipt["files"]) != {"canvases.npy", "rows.csv", "geometry.parquet"}:
        raise BindingError("S02 shard inventory differs")
    for name, digest in receipt["files"].items():
        target = restricted_path(path, name)
        if not is_sha256(digest) or sha256_file(target) != digest:
            raise BindingError("S02 resume shard hash differs; preserved without overwrite")
    arr = np.load(path / "canvases.npy", mmap_mode="r", allow_pickle=False)
    if arr.dtype != np.dtype("float32") or arr.shape != (receipt["included"], 512, 512):
        raise BindingError("S02 cached dtype or shape differs")
    if not np.isfinite(arr).all() or (arr.size and (arr.min() < 0 or arr.max() > 1)):
        raise BindingError("S02 cached values are outside the finite unit interval")
    rows = pq.read_table(path / "geometry.parquet")
    with (path / "rows.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        index = list(reader)
        if reader.fieldnames != ["sample_id", "source_row", "shard", "offset"]:
            raise BindingError("S02 local row-key columns differ")
    if (rows.schema != GEOMETRY or len(rows) != len(arr) or len(index) != len(arr)
            or hash_ids(rows["sample_id"].to_pylist()) != receipt["ordered_row_sha256"]):
        raise BindingError("S02 shard geometry or row alignment differs")
    covered = set()
    start, stop = expected["start"], expected["start"] + len(source_records)

    def bind_source(item: dict[str, Any]) -> dict[str, Any]:
        source_row = item.get("source_row")
        if (type(source_row) is not int or not start <= source_row < stop or source_row in covered
                or item.get("sample_id") != source_records[source_row - start]["meta"]["sample_id"]):
            raise BindingError("S02 shard row does not match its unique S01 source position")
        covered.add(source_row)
        return source_records[source_row - start]["meta"]

    previous = start - 1
    for offset, (item, geom) in enumerate(zip(index, rows.to_pylist(), strict=True)):
        if (set(item) != {"sample_id", "source_row", "shard", "offset"}
                or item["sample_id"] != geom["sample_id"] or item["source_row"] != str(geom["source_row"])
                or item["shard"] != str(expected["index"]) or geom["shard"] != expected["index"]
                or item["offset"] != str(offset) or geom["offset"] != offset):
            raise BindingError("S02 shard key and geometry cross-links differ")
        meta = bind_source(geom)
        if geom["source_row"] <= previous:
            raise BindingError("S02 retained source rows are not in canonical order")
        previous = geom["source_row"]
        width, height = meta["image_width"], meta["image_height"]
        scale = 512 / float(max(height, width))
        canvas_h, canvas_w = max(1, round(height * scale)), max(1, round(width * scale))
        expected_geometry = {
            "image_w": width, "image_h": height, "canvas_w": canvas_w, "canvas_h": canvas_h,
            "scale_x": canvas_w / float(width), "scale_y": canvas_h / float(height),
            "pad_x": (512 - canvas_w) // 2, "pad_y": (512 - canvas_h) // 2,
            "pad_fraction": 1.0 - (canvas_w * canvas_h) / float(512 * 512),
        }
        if (any(geom[key] != value for key, value in expected_geometry.items())
                or geom["qc_finite"] is not True or geom["qc_nonconstant"] is not True
                or any(not isinstance(geom[key], (int, float)) or not np.isfinite(geom[key]) for key in ("p_lo", "p_hi"))
                or not geom["p_hi"] > geom["p_lo"]):
            raise BindingError("S02 shard geometry or QC differs from the native S01 source contract")
    previous = start - 1
    for item in receipt["excluded"]:
        if (not isinstance(item, dict) or set(item) != {"sample_id", "source_row", "reason"}
                or item["reason"] not in {"DECODE_FAILURE", "nonfinite_intensity", "zero_percentile_span"}):
            raise BindingError("S02 excluded source row has an invalid reason or schema")
        bind_source(item)
        if item["source_row"] <= previous:
            raise BindingError("S02 excluded source rows are not in canonical order")
        previous = item["source_row"]
    if covered != set(range(start, stop)):
        raise BindingError("S02 shard source coverage is incomplete")
    return receipt


def _write_unit(out: Path, index: int, start: int, rows: list[dict[str, Any]],
                data_root: Path, identity: dict[str, Any], workers: int,
                code_execution: CodeExecution | None = None) -> dict[str, Any]:
    unit = out / f"shard-{index:06d}"
    expected = {"cache_identity_sha256": sha256_json(identity), "index": index, "start": start,
                "source_rows": len(rows), "source_records_sha256": sha256_json(rows)}
    if code_execution is not None:
        code_execution.require_unchanged()
    if unit.exists():
        return _verify_unit(unit, expected, rows, _code_binding(code_execution))
    # Incomplete attempts survive a power cut. A retry builds a separate attempt;
    # only an entirely fsynced, hash-verified directory becomes a committed shard.
    pending = Path(tempfile.mkdtemp(prefix=f".shard-{index:06d}.pending-", dir=out))
    arrays, geometry, excluded = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rendered = pool.map(lambda row: _render(row, data_root), rows)
        for source_offset, (row, (arr, geom)) in enumerate(zip(rows, rendered, strict=True)):
            sid = row["meta"]["sample_id"]
            if arr is None:
                excluded.append({"sample_id": sid, "source_row": start + source_offset, **geom})
                continue
            geometry.append({"sample_id": sid, "source_row": start + source_offset,
                             "shard": index, "offset": len(arrays), **geom})
            arrays.append(arr)
    array = np.stack(arrays) if arrays else np.empty((0, 512, 512), dtype=np.float32)
    with (pending / "canvases.npy").open("wb") as handle:
        np.lib.format.write_array(handle, array, version=(1, 0), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    with (pending / "rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ["sample_id", "source_row", "shard", "offset"], lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in geometry)
        handle.flush()
        os.fsync(handle.fileno())
    pq.write_table(pa.Table.from_pylist(geometry, schema=GEOMETRY), pending / "geometry.parquet")
    _fsync_file(pending / "geometry.parquet")
    receipt = {"schema": "cxr_audit.padchest_cache_unit/1",
               "identity": expected, "included": len(arrays), "excluded": excluded,
               "code_execution": code_execution.record() if code_execution is not None else None,
               "ordered_row_sha256": hash_ids(row["sample_id"] for row in geometry),
               "files": {name: sha256_file(pending / name) for name in ("canvases.npy", "rows.csv", "geometry.parquet")}}
    write_json_atomic(pending / "receipt.json", receipt)
    _verify_unit(pending, expected, rows, _code_binding(code_execution))
    fsync_dir(pending)
    if code_execution is not None:
        code_execution.require_unchanged()
    pending.rename(unit)
    fsync_dir(out)
    return receipt


def build_padchest_cache(*, source_manifest: Path, data_root: Path, out: Path,
                         shard_size: int = 512, workers: int = 1, max_shards: int | None = None,
                         partition: str = "train", code_execution: CodeExecution | None = None) -> dict[str, Any]:
    """Resumable local train cache; returns counts/hashes only, no private rows."""
    if partition != "train":
        raise BindingError("Sealed partition adapters are not enabled; no payload was read")
    if (type(shard_size) is not int or not 1 <= shard_size <= 512
            or type(workers) is not int or not 1 <= workers <= 16
            or max_shards is not None and (type(max_shards) is not int or max_shards <= 0)):
        raise BindingError("Invalid S02 shard size, worker count or shard bound")
    source_manifest, data_root, out = Path(source_manifest), Path(data_root), Path(out)
    if (out.resolve().is_relative_to(data_root.resolve()) or data_root.resolve().is_relative_to(out.resolve())
            or source_manifest.resolve().is_relative_to(out.resolve())):
        raise BindingError("Cache output must be separate from source inputs")
    if any(part.endswith((".pending", ".partial"))
           for path in (source_manifest.absolute(), source_manifest.resolve()) for part in path.parent.parts):
        raise BindingError("S02 source is an unpublished S01 candidate; no payload was read")
    if code_execution is not None:
        code_execution.require_unchanged()
    source, records, source_digest = _records(source_manifest)
    _verify_source_snapshot(source_manifest, source_digest, source["files"][NORMALIZED])
    identity = {"schema": "cxr_audit.padchest_local_cache/1", "partition": "train", "canvas": 512,
                "dtype": "float32", "percentiles": list(canvas.PERCENTILES), "shard_size": shard_size,
                "source_manifest_sha256": source_digest,
                "source_ordered_row_sha256": source["ordered_row_sha256"],
                "preprocessing_sha256": sha256_file(canvas.__file__), "adapter_sha256": sha256_file(__file__),
                "code_binding": _code_binding(code_execution)}
    if code_execution is not None:
        code_execution.require_unchanged()
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise BindingError("S02 cache identity changed; existing output preserved")
    elif any(out.iterdir()):
        raise BindingError("S02 output has files without a cache identity; preserved")
    else:
        write_json_atomic(identity_path, identity)
    units = []
    total_units = (len(records) + shard_size - 1) // shard_size
    requested_units = min(total_units, max_shards or total_units)
    new_rows = sum(len(records[index * shard_size:(index + 1) * shard_size])
                   for index in range(requested_units) if not (out / f"shard-{index:06d}").exists())
    # Float32 payload plus conservative sidecar/temporary metadata allowance.
    # Existing abandoned attempts are counted in actual disk usage, not deleted.
    required_bytes = new_rows * (512 * 512 * 4 + 8192) + (32 << 20)
    free_bytes = shutil.disk_usage(out).free
    if free_bytes < required_bytes:
        raise BindingError("Insufficient free space for the requested S02 shard batch")
    for index in range(min(total_units, max_shards or total_units)):
        start = index * shard_size
        receipt = _write_unit(out, index, start, records[start:start + shard_size], data_root, identity, workers,
                              code_execution=code_execution)
        units.append({"directory": f"shard-{index:06d}", "receipt_sha256": sha256_file(out / f"shard-{index:06d}" / "receipt.json"),
                      "included": receipt["included"], "excluded": len(receipt["excluded"])})
    included = sum(unit["included"] for unit in units)
    excluded = sum(unit["excluded"] for unit in units)
    complete = len(units) == total_units
    # Deterministic source-ordered sample, up to the required twenty. Fewer than
    # twenty is recorded honestly and cannot satisfy the real-stage acceptance.
    checked = 0
    if complete:
        for unit in units:
            folder = out / unit["directory"]
            geometry = pq.read_table(folder / "geometry.parquet").to_pylist()
            cached = np.load(folder / "canvases.npy", mmap_mode="r", allow_pickle=False)
            for row in geometry:
                if checked == 20:
                    break
                fresh, geom = _render(records[row["source_row"]], data_root)
                if fresh is None or not np.array_equal(cached[row["offset"]], fresh) or any(row[key] != value for key, value in geom.items()):
                    raise BindingError("S02 cache/on-the-fly canvas or geometry equality failed")
                checked += 1
            if checked == 20:
                break
    if included + excluded != min(len(records), len(units) * shard_size):
        raise BindingError("S02 included/excluded source coverage differs")
    abandoned = list(out.glob(".shard-*.pending-*"))
    if any(path.is_symlink() or any(child.is_symlink() for child in path.rglob("*")) for path in abandoned):
        raise BindingError("S02 abandoned attempt contains a linked path; preserve it")
    abandoned_bytes = sum(child.stat().st_size for path in abandoned for child in path.rglob("*") if child.is_file())
    report = {"stage": "S02", "status": "BUILT_NOT_YET_ANALYSIS_ELIGIBLE" if complete else "PARTIAL",
              "abandoned_attempts": {"count": len(abandoned), "bytes": abandoned_bytes, "deleted": False},
              "scope": "train_only", "identity_sha256": sha256_json(identity),
              "source_manifest_sha256": identity["source_manifest_sha256"],
              "source_status": source["status"], "source_pending_checks": source["pending_checks"],
              "included": included, "excluded": excluded, "source_rows": len(records), "shards": len(units),
              "cache_equality_checked": checked, "required_equality_checks": 20,
              "numeric_cache_checks_passed": complete and checked == 20,
              "preflight_free_bytes": free_bytes, "preflight_required_bytes": required_bytes,
              "analysis_eligible": False, "upload_authorized": False,
              "pending_checks": ["full_S01_acceptance", "sealed_partition_adapters", "HG9_transport_package", "full_stage_provenance"],
              "units": units}
    _verify_source_snapshot(source_manifest, source_digest, source["files"][NORMALIZED])
    report["code_execution"] = code_execution.record() if code_execution is not None else None
    report["execution_receipt"] = None
    if code_execution is not None:
        session = {"schema": "cxr_audit.s02_execution/1", "invocation_id": uuid.uuid4().hex,
                   "code_execution": report["code_execution"],
                   "cache_identity_sha256": report["identity_sha256"], "status": report["status"], "units": units}
        session_path = out / "executions" / (sha256_json(session) + ".json")
        if session_path.exists():
            if json.loads(session_path.read_text(encoding="utf-8")) != session:
                raise BindingError("S02 execution receipt already exists with different content; preserved")
        else:
            write_json_atomic(session_path, session)
        report["execution_receipt"] = {"path": session_path.relative_to(out).as_posix(), "sha256": sha256_file(session_path)}
        code_execution.require_unchanged()
    write_json_atomic(out / "manifest.json", report)
    # The manifest contains only aggregate counts and generated shard names; local
    # sample IDs, image paths, geometry and exclusion rows remain in the shard files.
    return report


def canvas_cache(*, dataset: str | None = None, **options: Any) -> Any:
    """Single CLI dispatcher; delegate CheXpert without changing its frozen path."""
    if dataset == "chexpert":
        return canvas.canvas_cache(dataset=dataset, **options)
    if dataset != "padchest_gr":
        raise BindingError("An explicit S02 dataset is required")
    if not options.get("source_manifest") or not options.get("out"):
        raise BindingError("PadChest S02 needs an explicit local S01 manifest and output directory")
    code_state = require_clean_checkout()
    run_id = options.get("run_id")
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) is None:
        raise BindingError("A safe S02 run identifier is required")
    code_execution = CodeExecution(stage="S02", run_id=run_id, code_commit=code_state["commit"])
    try:
        return build_padchest_cache(source_manifest=options["source_manifest"],
                                   data_root=options.get("data_root") or repo_root() / "data/restricted",
                                   out=options["out"], partition=options.get("partition") or "train",
                                   shard_size=options.get("shard_size", 512), workers=options.get("workers", 1),
                                   max_shards=options.get("max_shards"), code_execution=code_execution)
    except BindingError:
        raise
    except (KeyError, ValueError, TypeError, OSError, RuntimeError, IndexError) as exc:
        raise BindingError(f"S02 source validation/cache failed ({type(exc).__name__}); "
                           "local inputs and partial artifacts are preserved") from None
