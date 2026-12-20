"""S02 canvases (SPECIFICATION.md §8.2) and the resumable CheXpert shards (ADR-0004 decision 36). Synthetic images only."""
from __future__ import annotations

import io
import json
import zipfile

import pytest
from conftest import require_module

np = pytest.importorskip("numpy")
PIL = pytest.importorskip("PIL.Image")
canvas = require_module("cxr_audit.data.canvas")
cache = require_module("cxr_audit.data.chexpert_cache")
chexpert = require_module("cxr_audit.data.chexpert")


def _jpeg(arr):
    buf = io.BytesIO()
    PIL.fromarray(arr, mode="L").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.mark.parametrize("seed", range(40))
def test_uint8_percentiles_equal_numpy_bitwise(seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(1, 300, size=2)
    arr = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    if seed % 3 == 0:
        arr = np.clip(arr // 7 + 100, 0, 255).astype(np.uint8)   # few distinct values: ties at the cut-points
    pct = (0.5, 99.5) if seed % 2 else (float(rng.uniform(0, 50)), float(rng.uniform(50, 100)))
    fast = canvas.uint8_percentiles(arr, pct)
    ref = tuple(float(v) for v in np.percentile(arr.astype(np.float64), pct))
    assert fast == ref


def test_uint8_fast_path_gives_the_float64_canvas_bit_for_bit():
    rng = np.random.default_rng(5)
    arr = rng.integers(0, 256, size=(301, 217), dtype=np.uint8)
    c8, g8 = canvas.to_canvas(arr, 384)
    c64, g64 = canvas.to_canvas(arr.astype(np.float64), 384)
    assert c8.dtype == np.float32 and c8.shape == (384, 384)
    assert np.array_equal(c8, c64) and g8 == g64
    assert g8["canvas_h"] == 384 and g8["pad_x"] > 0 and 0.0 <= c8.min() and c8.max() <= 1.0


def test_constant_image_and_colour_image_are_refused():
    with pytest.raises(ValueError):
        canvas.to_canvas(np.full((20, 20), 7, dtype=np.uint8), 384)
    buf = io.BytesIO()
    PIL.new("RGB", (8, 8)).save(buf, format="JPEG")
    with pytest.raises(ValueError):
        canvas.decode_gray8(buf.getvalue())


def _rows(zip_name, n):
    return [chexpert.Row("train", f"patient{i:05d}/study1/view1_frontal.jpg", zip_name, f"b/patient{i:05d}/study1/"
                         "view1_frontal.jpg", i, (1.0,) * 14) for i in range(n)]


def test_plan_interleaves_zips_and_keeps_rows_in_order():
    rows = _rows("a.zip", 5) + _rows("b.zip", 3)
    plan = cache.plan_shards(rows, 2)
    assert [s["id"] for s in plan] == ["z1-0000", "z2-0000", "z1-0001", "z2-0001", "z1-0002"]
    assert sorted(i for s in plan for i in s["row_ids"]) == list(range(8))


def test_shard_is_built_skipped_when_valid_and_rebuilt_when_corrupt(tmp_path):
    rng = np.random.default_rng(1)
    zpath = tmp_path / "b.zip"
    rows = _rows("b.zip", 3)
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in rows:
            zf.writestr(r.member, _jpeg(rng.integers(0, 256, size=(40, 30), dtype=np.uint8)))
        zf.writestr("b/patient00009/study1/view1_frontal.jpg", b"not a jpeg")
    members = [(i, r.member) for i, r in enumerate(rows)] + [(3, "b/patient00009/study1/view1_frontal.jpg")]
    task = {"out": str(tmp_path / "out"), "id": "z1-0000", "zip_name": "b.zip", "zip_path": str(zpath), "size": 32,
            "members": members}
    first = cache._build_shard(task)
    assert first["status"] == "built" and first["n"] == 4 and first["failures"] == 1
    meta = json.loads((tmp_path / "out" / "shards" / "z1-0000.json").read_text(encoding="utf-8"))
    assert meta["failures"] == [{"row_id": 3, "error": "UnidentifiedImageError"}] and meta["geometry"]["p_lo"][3] is None
    arr = np.load(tmp_path / "out" / "shards" / "z1-0000.npy")
    fresh, _ = canvas.to_canvas(canvas.decode_gray8(zipfile.ZipFile(zpath).read(rows[1].member)), 32)
    assert np.array_equal(arr[1], fresh) and not arr[3].any()
    assert cache._build_shard(task)["status"] == "verified"
    with open(tmp_path / "out" / "shards" / "z1-0000.npy", "r+b") as fh:
        fh.seek(-4, 2)
        fh.write(b"\x00\x00\x80\x7f")
    assert cache._build_shard(task)["status"] == "built"
    assert not list((tmp_path / "out" / "shards").glob(".*.tmp"))


def test_block_reader_matches_zipfile_and_checks_crc(tmp_path, monkeypatch):
    zpath = tmp_path / "m.zip"
    names = [f"d/f{i}.bin" for i in range(6)]
    with zipfile.ZipFile(zpath, "w") as zf:
        for i, n in enumerate(names):
            zf.writestr(n, bytes([i]) * (1000 + i), compress_type=zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED)
    monkeypatch.setattr(cache, "BLOCK_BYTES", 2500)       # several blocks
    cache._ZIPS.clear()
    assert cache.read_members(str(zpath), names) == [zipfile.ZipFile(zpath).read(n) for n in names]
    raw = bytearray(zpath.read_bytes())
    raw[raw.find(bytes([2]) * 50)] = 9                     # corrupt one stored member
    bad = tmp_path / "bad.zip"
    bad.write_bytes(bytes(raw))
    with pytest.raises(zipfile.BadZipFile):
        cache.read_members(str(bad), names)
