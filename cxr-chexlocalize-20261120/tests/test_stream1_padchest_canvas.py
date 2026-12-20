"""Synthetic S02 controls: no source data or shared cache/volume writes."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from cxr_audit.data import canvas
from cxr_audit.data import padchest_canvas as cache
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance.hashing import hash_ids, sha256_file
from cxr_audit.stages import get_stage


def fixture(tmp_path, count=24):
    data = tmp_path / "restricted"
    source = tmp_path / "s01"
    data.mkdir()
    source.mkdir()
    records = []
    for i in range(count):
        h, w = (11, 17) if i % 2 else (19, 13)
        arr = np.arange(h * w, dtype=np.uint16).reshape(h, w) + i
        if i % 2:
            arr = arr.astype(np.uint8)
        path = data / f"private-synthetic-{i:03d}.png"
        Image.fromarray(arr).save(path)
        records.append({"meta": {"sample_id": f"padchest_gr/private-synthetic-{i:03d}",
                        "dataset": "padchest_gr", "split": "train", "qc_orientation_verified": True,
                        "image_width": w, "image_height": h},
                        "source_refs": [{"role": "image", "path": path.name,
                                         "bytes": path.stat().st_size, "sha256": sha256_file(path)}]})
    manifest = {"stage": "S01", "scope": "train_only", "status": "BUILT_NOT_YET_ANALYSIS_ELIGIBLE",
                "included": count, "pending_checks": ["saved_v3_fold_comparison"],
                "ordered_row_sha256": hash_ids(row["meta"]["sample_id"] for row in records)}
    path = source / "B_padchest_gr.manifest.json"
    save_source(path, records, manifest)
    return {"source_manifest": path, "data_root": data, "out": tmp_path / "cache"}, records, manifest


def save_source(path, records, manifest):
    normalized = path.parent / cache.NORMALIZED
    normalized.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    manifest["files"] = {cache.NORMALIZED: sha256_file(normalized)}
    path.write_text(json.dumps(manifest), encoding="utf-8")


def update_image(args, records, manifest, array):
    ref = records[0]["source_refs"][0]
    path = args["data_root"] / ref["path"]
    Image.fromarray(array).save(path)
    ref.update(bytes=path.stat().st_size, sha256=sha256_file(path))
    save_source(args["source_manifest"], records, manifest)


def test_cli_routes_padchest_without_replacing_locked_preprocessor():
    assert get_stage("S02").entrypoint == "cxr_audit.data.cache_verification:canvas_cache"
    with patch.object(canvas, "canvas_cache", return_value={"synthetic": True}) as dispatch:
        assert cache.canvas_cache(dataset="chexpert", workers=7) == {"synthetic": True}
        dispatch.assert_called_once_with(dataset="chexpert", workers=7)


def test_native_dtype_geometry_equality_and_unpromoted_status(tmp_path):
    args, records, _ = fixture(tmp_path)
    report = cache.build_padchest_cache(**args, shard_size=7, workers=2)
    assert report["included"] == 24 and report["excluded"] == 0
    assert report["cache_equality_checked"] == 20 and report["numeric_cache_checks_passed"]
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert not report["analysis_eligible"] and not report["upload_authorized"]
    assert "saved_v3_fold_comparison" in report["source_pending_checks"]
    assert "private-synthetic" not in json.dumps(report)
    for unit in report["units"]:
        directory = args["out"] / unit["directory"]
        with (directory / "canvases.npy").open("rb") as handle:
            assert np.lib.format.read_magic(handle) == (1, 0)
        actual = np.load(directory / "canvases.npy", allow_pickle=False)
        assert actual.dtype == np.float32
        rows = pq.read_table(directory / "geometry.parquet").to_pylist()
        for row in rows:
            native = args["data_root"] / records[row["source_row"]]["source_refs"][0]["path"]
            with Image.open(native) as im:
                expected, geom = canvas.to_canvas(np.asarray(im))
            assert np.array_equal(actual[row["offset"]], expected)
            assert all(row[key] == value for key, value in geom.items())
            assert row["scale_x"] == row["canvas_w"] / row["image_w"]
            assert row["scale_y"] == row["canvas_h"] / row["image_h"]
    # Rounded dimensions require distinct x/y scale factors on this fixture.
    assert any(row["scale_x"] != row["scale_y"] for row in rows)


def test_bounded_run_resumes_verified_shards_without_rewrite(tmp_path):
    args, _, _ = fixture(tmp_path)
    first = cache.build_padchest_cache(**args, shard_size=7, max_shards=1)
    assert first["status"] == "PARTIAL" and first["included"] == 7
    checkpoint = args["out"] / "shard-000000" / "canvases.npy"
    timestamp = checkpoint.stat().st_mtime_ns
    digest = sha256_file(checkpoint)
    completed = cache.build_padchest_cache(**args, shard_size=7, workers=2)
    assert completed["included"] == 24
    assert checkpoint.stat().st_mtime_ns == timestamp and sha256_file(checkpoint) == digest


def test_interrupted_attempt_is_preserved_and_retry_is_bitwise(tmp_path):
    args, _, _ = fixture(tmp_path)
    with patch.object(cache, "_fsync_file", side_effect=OSError("simulated power cut")), pytest.raises(OSError, match="simulated"):
        cache.build_padchest_cache(**args, shard_size=7)
    partial = list(args["out"].glob(".shard-*.pending-*"))
    assert len(partial) == 1 and not (args["out"] / "shard-000000").exists()
    partial_hash = sha256_file(partial[0] / "canvases.npy")
    assert cache.build_padchest_cache(**args, shard_size=7)["cache_equality_checked"] == 20
    assert partial[0].is_dir() and sha256_file(partial[0] / "canvases.npy") == partial_hash
    assert sha256_file(args["out"] / "shard-000000" / "canvases.npy") == partial_hash


@pytest.mark.parametrize("name", ["canvases.npy", "geometry.parquet", "rows.csv"])
def test_corrupt_committed_shard_is_refused_and_preserved(tmp_path, name):
    args, _, _ = fixture(tmp_path, 2)
    cache.build_padchest_cache(**args)
    path = args["out"] / "shard-000000" / name
    with path.open("ab") as handle:
        handle.write(b"corruption")
    digest = sha256_file(path)
    with pytest.raises(BindingError, match="hash differs"):
        cache.build_padchest_cache(**args)
    assert sha256_file(path) == digest


def test_wrong_source_hash_is_a_binding_failure_not_decode_exclusion(tmp_path, monkeypatch):
    monkeypatch.setattr("cxr_audit.provenance.stage_start.git_state", lambda *args: {"commit": "a" * 40, "dirty": False})
    args, records, _ = fixture(tmp_path, 1)
    path = args["data_root"] / records[0]["source_refs"][0]["path"]
    path.write_bytes(b"private bytes must not be disclosed")
    with pytest.raises(BindingError, match="SHA-256 mismatch") as exc:
        cache.canvas_cache(dataset="padchest_gr", run_id="synthetic-s02", **args)
    assert "private bytes" not in str(exc.value)
    assert not (args["out"] / "manifest.json").exists()


def test_bad_mode_and_dimensions_are_not_decode_failures(tmp_path):
    args, records, manifest = fixture(tmp_path, 1)
    update_image(args, records, manifest, np.zeros((19, 13, 3), dtype=np.uint8))
    with pytest.raises(BindingError, match="grayscale"):
        cache.build_padchest_cache(**args)
    # Separate output, same verified source receipt, now wrong dimensions.
    args["out"] = tmp_path / "cache-other"
    update_image(args, records, manifest, np.arange(110, dtype=np.uint16).reshape(10, 11))
    with pytest.raises(BindingError, match="dimensions"):
        cache.build_padchest_cache(**args)


def test_decode_and_constant_exclusions_have_local_evidence(tmp_path):
    args, records, manifest = fixture(tmp_path, 3)
    update_image(args, records, manifest, np.zeros((19, 13), dtype=np.uint16))
    ref = records[1]["source_refs"][0]
    path = args["data_root"] / ref["path"]
    path.write_bytes(b"not an image")
    ref.update(bytes=path.stat().st_size, sha256=sha256_file(path))
    save_source(args["source_manifest"], records, manifest)
    report = cache.build_padchest_cache(**args)
    assert report["included"] == 1 and report["excluded"] == 2
    assert report["cache_equality_checked"] == 1 and not report["numeric_cache_checks_passed"]
    receipt = json.loads((args["out"] / "shard-000000" / "receipt.json").read_text())
    assert {r["reason"] for r in receipt["excluded"]} == {"DECODE_FAILURE", "zero_percentile_span"}


@pytest.mark.parametrize("partition", ["validation_select", "validation_gate", "test", "external_rsna"])
def test_sealed_partition_refused_before_any_read(tmp_path, partition):
    with patch.object(Path, "read_text", side_effect=AssertionError("sealed read")), pytest.raises(BindingError, match="Sealed partition"):
        cache.build_padchest_cache(source_manifest=tmp_path / "absent", data_root=tmp_path / "data",
                                   out=tmp_path / "out", partition=partition)


def test_combined_source_refused_before_normalized_payload_access(tmp_path):
    args, _, manifest = fixture(tmp_path, 1)
    manifest["scope"] = "all_partitions"
    args["source_manifest"].write_text(json.dumps(manifest))
    with patch.object(cache, "sha256_file", side_effect=AssertionError("sealed payload hashed")), pytest.raises(BindingError, match="training-only"):
        cache.build_padchest_cache(**args)


def test_changed_recipe_or_source_cannot_reuse_cache(tmp_path):
    args, _, _ = fixture(tmp_path, 2)
    cache.build_padchest_cache(**args, shard_size=1)
    with pytest.raises(BindingError, match="identity changed"):
        cache.build_padchest_cache(**args, shard_size=2)


def test_too_few_rows_cannot_claim_twenty_checks(tmp_path):
    args, _, _ = fixture(tmp_path, 2)
    result = cache.build_padchest_cache(**args)
    assert result["cache_equality_checked"] == 2
    assert not result["numeric_cache_checks_passed"]


def test_all_excluded_rows_remain_explicit_without_empty_acceptance(tmp_path):
    args, records, manifest = fixture(tmp_path, 1)
    update_image(args, records, manifest, np.zeros((19, 13), dtype=np.uint16))
    report = cache.build_padchest_cache(**args)
    assert report["included"] == 0 and report["excluded"] == 1
    assert not report["numeric_cache_checks_passed"]


def test_disk_shortage_refuses_before_any_shard_write(tmp_path):
    from types import SimpleNamespace

    args, _, _ = fixture(tmp_path, 2)
    with patch.object(cache.shutil, "disk_usage", return_value=SimpleNamespace(free=0)), pytest.raises(BindingError, match="free space"):
        cache.build_padchest_cache(**args)
    assert not list(args["out"].glob("shard-*"))


def test_versioned_unit_and_abandoned_bytes_are_reported_without_cleanup(tmp_path):
    args, _, _ = fixture(tmp_path, count=2)
    with patch.object(cache, "_fsync_file", side_effect=OSError("simulated cut")), pytest.raises(OSError):
        cache.build_padchest_cache(**args, shard_size=2)
    abandoned, = args["out"].glob(".shard-*.pending-*")
    before = {path: path.read_bytes() for path in abandoned.rglob("*") if path.is_file()}
    report = cache.build_padchest_cache(**args, shard_size=2)
    receipt = json.loads((args["out"] / "shard-000000/receipt.json").read_text())
    assert receipt["schema"] == "cxr_audit.padchest_cache_unit/1"
    assert report["abandoned_attempts"] == {"count": 1, "bytes": sum(map(len, before.values())), "deleted": False}
    assert all(path.read_bytes() == data for path, data in before.items())
