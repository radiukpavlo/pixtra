#!/usr/bin/env python3
"""S4 tests D05-D08: image decoding, Parquet/Arrow, other formats and Git (docs/STRESS_TEST_AGENTS_PROMPT.md,
Section 4 S4).

    python scripts/stress/formats.py --out artifacts/stress/<run_id> [--smoke] [--tests D05,D06,D07,D08]

D05  Synthetic inputs: 16-bit PNG 2800 x 2800 (PadChest-like), 8-bit JPEG 2500 x 3000 (MIMIC-like; width x height),
     and pydicom 3 datasets with 12 bits stored: uncompressed MONOCHROME2 and MONOCHROME1, RLE Lossless (pydicom's
     native encoder), JPEG 2000 Lossless (a raw codestream from Pillow/OpenJPEG), and 8-bit JPEG Baseline
     encapsulated from a Pillow encode. Pipeline: decode -> VOI LUT (apply_voi_lut) -> MONOCHROME1 inversion ->
     scale to [0, 1] -> letterbox to 512 (antialiased bilinear) -> 3 x 512 x 512 tensor. Images/s with 1 and 8
     processes (one torch thread each); SHA-256 of decoded pixels and tensors across 3 runs and both process
     counts. JPEG-LS (no plugin in the image) must raise an error that names the missing plugin.
D06  A 40,000 x 2048 FP32 table (matrix A) plus a key column, Snappy Parquet via pyarrow and via pandas 3: bitwise
     round trips; jsonschema validation of the Section 5 result shape. Faults in child processes: a truncated file,
     a flipped footer magic byte and a corrupted footer length must raise ArrowInvalid or OSError.
D07  safetensors round trip of a ResNet-50 state_dict (weights=None; corrupted headers in child processes must raise
     SafetensorError); yaml.safe_load of every file in configs/ and registry/; matplotlib (Agg) figure at 300 dpi to
     PDF and PNG, rasterized again by pdftoppm.
D08  Read-only Git on the /workspace bind mount: `git --no-optional-locks status --porcelain` (no index refresh,
     so nothing is written to .git) and `git rev-parse HEAD`, 5 timed repeats each; HEAD cross-checked against
     .git/HEAD and the ref files; core.autocrlf=false and safe.directory in effect. The comparison with Windows Git
     is a host step for S0.

Smoke: 512 px images, one copy per format, a 1,000 x 64 table, ResNet-18; performance is recorded but not judged.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from common import (
    REPO,
    Result,
    median_iqr,
    parse_args,
    scratch,
    synthetic_radiograph,
    time_cpu,
    wanted,
)
from stresskit import add_child_flag, child_call, child_entry, q, sh, short

DX_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.1.1"   # Digital X-Ray Image Storage - For Presentation
FORMATS = ["png16", "jpeg8", "dcm_mono2", "dcm_mono1", "dcm_rle", "dcm_j2k", "dcm_jpeg_baseline"]
LOSSLESS = {"png16", "dcm_mono2", "dcm_rle", "dcm_j2k"}
RESULT_SCHEMA = {   # the result-file shape of the prompt's Section 5
    "type": "object",
    "required": ["test_id", "agent", "run_id", "started_utc", "finished_utc", "git_commit", "git_dirty", "image_id",
                 "host", "params", "metrics", "criteria", "verdict", "errors", "notes"],
    "properties": {
        "test_id": {"type": "string", "pattern": "^[A-Z][0-9]{2}"},
        "agent": {"type": "string", "pattern": "^S[0-9]$"},
        "run_id": {"type": "string"},
        "started_utc": {"type": "string"}, "finished_utc": {"type": ["string", "null"]},
        "git_commit": {"type": ["string", "null"]}, "git_dirty": {"type": ["boolean", "null"]},
        "image_id": {"type": ["string", "null"]},
        "host": {"type": "object"}, "params": {"type": "object"}, "metrics": {"type": "object"},
        "criteria": {"type": "object", "additionalProperties": {
            "type": "object", "required": ["value", "op", "threshold", "pass"]}},
        "verdict": {"enum": ["PASS", "FAIL", "FINDING", "NE"]},
        "errors": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}


# ---------------------------------------------------------------------------------------------------------------
# D05 image decoding
# ---------------------------------------------------------------------------------------------------------------
def dicom(arr: np.ndarray, name: str, photometric: str, bits: int):
    """A minimal DX dataset around `arr` with deterministic UIDs (uncompressed, explicit VR little endian)."""
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = DX_SOP_CLASS
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid(entropy_srcs=[name])
    ds.SOPClassUID, ds.SOPInstanceUID = DX_SOP_CLASS, ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated = 16 if bits > 8 else 8
    ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits - 1, 0
    if bits == 12:
        ds.WindowCenter, ds.WindowWidth = 2048, 4096   # a VOI LUT for apply_voi_lut to apply
    ds.PixelData = arr.tobytes()
    return ds


def encapsulated(ds, frame: bytes, syntax) -> None:
    from pydicom.encaps import encapsulate
    ds.file_meta.TransferSyntaxUID = syntax
    ds.PixelData = encapsulate([frame])
    ds["PixelData"].VR = "OB"
    ds["PixelData"].is_undefined_length = True


def write_inputs(folder: Path, smoke: bool, copies: int) -> dict[str, list[tuple[Path, np.ndarray]]]:
    """Encode `copies` synthetic images per format; returns {format: [(path, source array), ...]}."""
    from PIL import Image
    from pydicom.uid import JPEG2000Lossless, JPEGBaseline8Bit, RLELossless
    png, (jpg_h, jpg_w), dcm = (512, (600, 500), 512) if smoke else (2800, (3000, 2500), 2800)
    inputs: dict[str, list] = {fmt: [] for fmt in FORMATS}
    for c in range(copies):
        a16, _, _ = synthetic_radiograph(png, 100 + c, bits=16)
        path = folder / f"png16_{c}.png"
        Image.fromarray(a16).save(path, format="PNG")
        inputs["png16"].append((path, a16))
        a8 = synthetic_radiograph(max(jpg_h, jpg_w), 200 + c, bits=8)[0][:jpg_h, :jpg_w]
        path = folder / f"jpeg8_{c}.jpg"
        Image.fromarray(a8).save(path, format="JPEG", quality=95)
        inputs["jpeg8"].append((path, a8))
        a12 = synthetic_radiograph(dcm, 300 + c, bits=16)[0] >> 4          # 12 bits stored
        variants = {
            "dcm_mono2": dicom(a12, f"m2{c}", "MONOCHROME2", 12),
            "dcm_mono1": dicom((4095 - a12).astype(np.uint16), f"m1{c}", "MONOCHROME1", 12),
            "dcm_rle": dicom(a12, f"rle{c}", "MONOCHROME2", 12),
            "dcm_j2k": dicom(a12, f"j2k{c}", "MONOCHROME2", 12),
            "dcm_jpeg_baseline": dicom((a12 >> 4).astype(np.uint8), f"jpg{c}", "MONOCHROME2", 8),
        }
        variants["dcm_rle"].compress(RLELossless, a12)                   # pydicom's native RLE encoder
        buf = io.BytesIO()
        Image.fromarray(a12).save(buf, format="JPEG2000", no_jp2=True, irreversible=False)   # lossless codestream
        encapsulated(variants["dcm_j2k"], buf.getvalue(), JPEG2000Lossless)
        buf = io.BytesIO()
        Image.fromarray((a12 >> 4).astype(np.uint8)).save(buf, format="JPEG", quality=95)
        encapsulated(variants["dcm_jpeg_baseline"], buf.getvalue(), JPEGBaseline8Bit)
        for fmt, ds in variants.items():
            path = folder / f"{fmt}_{c}.dcm"
            ds.save_as(path, enforce_file_format=True)
            source = (4095 - a12) if fmt == "dcm_mono1" else (a12 >> 4 if fmt == "dcm_jpeg_baseline" else a12)
            inputs[fmt].append((path, source))
    return inputs


def letterbox(img: np.ndarray, size: int = 512):
    """Aspect-preserving antialiased bilinear resize to fit size x size, zero padding centred, 3 channels."""
    import torch
    h, w = img.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None]
    x = torch.nn.functional.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    out = torch.zeros(1, 1, size, size)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[..., top:top + nh, left:left + nw] = x
    return out[0].expand(3, size, size).contiguous()


def decode(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode one file; return (decoded pixels, [0, 1] image after VOI LUT and MONOCHROME1 inversion)."""
    if path.endswith((".png", ".jpg")):
        from PIL import Image
        with Image.open(path) as im:
            raw = np.asarray(im)
        return raw, raw / (65535.0 if raw.dtype == np.uint16 else 255.0)
    import pydicom
    from pydicom.pixels import apply_voi_lut
    ds = pydicom.dcmread(path)
    raw = ds.pixel_array
    top = 2 ** int(ds.BitsStored) - 1
    img = apply_voi_lut(raw, ds).astype(np.float64)   # the windowed output keeps the stored range [0, top]
    if ds.PhotometricInterpretation == "MONOCHROME1":
        img = top - img
    return raw, img / top


def process(path: str) -> dict:
    import torch
    torch.set_num_threads(1)
    start = time.perf_counter()
    raw, img = decode(path)
    tensor = letterbox(img)
    seconds = time.perf_counter() - start
    return {"file": Path(path).name, "fmt": Path(path).stem.rsplit("_", 1)[0], "seconds": seconds,
            "raw_sha256": hashlib.sha256(raw.tobytes() + str(raw.shape).encode()).hexdigest(),
            "tensor_sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest()}


def jpeg_ls_check() -> dict:
    """A JPEG-LS dataset with junk bytes: decoding must fail with an error naming the missing plugin."""
    from pydicom.uid import JPEGLSLossless
    ds = dicom(np.zeros((8, 8), dtype=np.uint16), "jls", "MONOCHROME2", 12)
    encapsulated(ds, b"\xff\xd8junk\xff\xd9", JPEGLSLossless)
    try:
        ds.pixel_array  # noqa: B018 - the attribute access decodes
    except Exception as exc:  # noqa: BLE001 - the type and message are the evidence
        message = str(exc)
        return {"raised": type(exc).__name__, "message": short(message, 400),
                "names_plugin": any(p in message for p in ("pyjpegls", "pylibjpeg", "gdcm"))}
    return {"raised": None, "names_plugin": False}


def d05(args) -> None:
    copies = 1 if args.smoke else 2
    per_file = 2 if args.smoke else 4    # decodes of each file per timed pass
    folder = scratch("data", args.run_id) / "d05"
    folder.mkdir(parents=True, exist_ok=True)
    params = {"formats": FORMATS, "copies_per_format": copies, "decodes_per_file_per_pass": per_file,
              "letterbox": 512, "torch_threads_per_process": 1, "processes": [1, 8]}
    with Result(args, "D05", "S4", params) as r:
        try:
            start = time.perf_counter()
            inputs = write_inputs(folder, args.smoke, copies)
            r.metric("encode_s", round(time.perf_counter() - start, 1))
            files = [str(p) for fmt in FORMATS for p, _ in inputs[fmt]]
            r.metric("file_bytes", {Path(f).name: Path(f).stat().st_size for f in files})

            # lossless formats must decode to the source pixels; MONOCHROME1 must match MONOCHROME2 after inversion
            exact = {fmt: all(np.array_equal(decode(str(p))[0], src) for p, src in inputs[fmt]) for fmt in LOSSLESS}
            r.metric("lossless_decode_equals_source", exact)
            m1 = [process(str(p))["tensor_sha256"] for p, _ in inputs["dcm_mono1"]]
            m2 = [process(str(p))["tensor_sha256"] for p, _ in inputs["dcm_mono2"]]
            t1 = letterbox(decode(str(inputs["dcm_mono1"][0][0]))[1])
            t2 = letterbox(decode(str(inputs["dcm_mono2"][0][0]))[1])
            mono_diff = float((t1 - t2).abs().max())
            r.metric("mono1_vs_mono2_tensor", {"max_abs_diff": mono_diff, "bitwise_equal": m1 == m2})

            # 1 process: 3 passes, per-format seconds per image
            items = [f for f in files for _ in range(per_file)]
            passes, per_fmt, hashes = [], {fmt: [] for fmt in FORMATS}, {}
            for f in files:
                process(f)   # warm-up: imports, codecs and page cache
            for _ in range(3):
                t0 = time.perf_counter()
                for f in items:
                    res = process(f)
                    per_fmt[res["fmt"]].append(res["seconds"])
                    hashes.setdefault(res["file"], set()).add((res["raw_sha256"], res["tensor_sha256"]))
                passes.append(time.perf_counter() - t0)
            one = median_iqr(passes)
            r.metric("one_process", {"images": len(items), "pass_s": one, "images_per_s": round(len(items) / one["median"], 2),
                                     "seconds_per_image_by_format": {k: median_iqr(v) for k, v in per_fmt.items()}})

            # 8 processes: the same files, twice as many decodes per pass
            items8 = items * 2
            passes8 = []
            with ProcessPoolExecutor(max_workers=8) as pool:
                list(pool.map(process, files))   # warm-up of every worker's imports
                for _ in range(3):
                    t0 = time.perf_counter()
                    for res in pool.map(process, items8, chunksize=2):
                        hashes.setdefault(res["file"], set()).add((res["raw_sha256"], res["tensor_sha256"]))
                    passes8.append(time.perf_counter() - t0)
            eight = median_iqr(passes8)
            r.metric("eight_processes", {"images": len(items8), "pass_s": eight,
                                         "images_per_s": round(len(items8) / eight["median"], 2)})
            r.metric("env_4_3_reference", "0.2-0.3 s per PadChest image (env §4.3); compare png16 seconds per image")
            jls = jpeg_ls_check()
            r.metric("jpeg_ls", jls)

            r.check("lossless_formats_decode_exactly", all(exact.values()), "==", True)
            r.check("mono1_inverted_equals_mono2", mono_diff, "<=", 1e-6)
            r.check("decoded_hashes_stable_3_runs_1_and_8_processes", all(len(v) == 1 for v in hashes.values()), "==", True)
            r.check("jpeg_ls_fails_naming_plugin", jls["names_plugin"], "==", True)
        finally:
            for f in folder.glob("*"):
                f.unlink()
            folder.rmdir()


# ---------------------------------------------------------------------------------------------------------------
# D06 Parquet, Arrow and jsonschema
# ---------------------------------------------------------------------------------------------------------------
def d06_dir(run_id: str) -> Path:
    return scratch("data", run_id) / "d06"


def parquet_fault(args) -> dict:
    """Child: read one corrupted Parquet file; ArrowInvalid or OSError is the clean outcome."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    try:
        pq.read_table(d06_dir(args.run_id) / f"{args.child}.parquet")
    except (pa.ArrowInvalid, OSError) as exc:
        return {"raised": type(exc).__name__, "clean": True, "message": short(exc)}
    except Exception as exc:  # noqa: BLE001 - any other type is recorded as not clean
        return {"raised": type(exc).__name__, "clean": False, "message": short(exc)}
    return {"raised": None, "clean": False}


def sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def d06(args) -> None:
    import jsonschema
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows, cols = (1000, 64) if args.smoke else (40_000, 2048)
    folder = d06_dir(args.run_id)
    folder.mkdir(parents=True, exist_ok=True)
    params = {"rows": rows, "columns": cols, "dtype": "float32", "compression": "snappy", "key_column": "image_id",
              "pyarrow": pa.__version__, "pandas": pd.__version__}
    with Result(args, "D06", "S4", params) as r:
        try:
            x = np.random.default_rng(2031).standard_normal((rows, cols), dtype=np.float32)
            names = [f"a{j:04d}" for j in range(cols)]
            xf = np.asfortranarray(x)   # contiguous columns
            table = pa.table({"image_id": [f"img_{i:06d}" for i in range(rows)], **{n: xf[:, j] for j, n in enumerate(names)}})
            ref = sha(x)
            path_pa, path_pd = folder / "matrix_a_pyarrow.parquet", folder / "matrix_a_pandas.parquet"
            box: dict = {}
            w_pa = time_cpu(lambda: pq.write_table(table, path_pa, compression="snappy"), warmup=1, repeats=3)
            r_pa = time_cpu(lambda: box.update(t=pq.read_table(path_pa)), warmup=1, repeats=3)
            back = np.column_stack([box["t"].column(n).to_numpy() for n in names])
            keys_ok = box["t"].column("image_id").to_pylist() == table.column("image_id").to_pylist()
            frame = pd.DataFrame(x, columns=names)
            w_pd = time_cpu(lambda: frame.to_parquet(path_pd, engine="pyarrow", compression="snappy", index=False),
                            warmup=1, repeats=3)
            r_pd = time_cpu(lambda: box.update(f=pd.read_parquet(path_pd, engine="pyarrow")), warmup=1, repeats=3)
            back_pd = box["f"].to_numpy(dtype=np.float32)
            r.metric("pyarrow", {"write_s": w_pa["s"], "read_s": r_pa["s"], "file_mb": round(path_pa.stat().st_size / 1e6, 1),
                                 "roundtrip_sha256_equal": sha(back) == ref, "keys_equal": keys_ok})
            r.metric("pandas", {"write_s": w_pd["s"], "read_s": r_pd["s"], "file_mb": round(path_pd.stat().st_size / 1e6, 1),
                                "roundtrip_sha256_equal": sha(back_pd) == ref})
            r.check("pyarrow_bitwise_roundtrip", sha(back) == ref and keys_ok, "==", True)
            r.check("pandas_bitwise_roundtrip", sha(back_pd) == ref, "==", True)
            del back, back_pd

            # jsonschema: a sample record of the Section 5 shape, and the result files already in --out
            validator = jsonschema.Draft202012Validator(RESULT_SCHEMA)
            sample = dict(r.data, verdict="PASS", finished_utc="2026-09-26T00:00:00Z")
            sample_errors = [e.message for e in validator.iter_errors(json.loads(json.dumps(sample, default=str)))]
            existing, invalid = 0, []
            for path in sorted(Path(args.out).glob("*.json")):
                if not re.fullmatch(r"[A-Z]\d{2}(_(?!progress)\w+)?\.json", path.name):   # results, not progress files
                    continue
                existing += 1
                errors = list(validator.iter_errors(json.loads(path.read_text(encoding="utf-8"))))
                if errors:
                    invalid.append(f"{path.name}: {short(errors[0].message, 120)}")
            r.metric("jsonschema", {"sample_errors": sample_errors, "result_files_checked": existing,
                                    "result_files_invalid": invalid})
            r.check("jsonschema_sample_valid", not sample_errors, "==", True)

            # faults: truncated file, flipped magic byte, corrupted footer length (each read in a child process)
            small = folder / "small.parquet"
            pq.write_table(pa.table({n: x[:200, j] for j, n in enumerate(names[:16])}), small, compression="snappy")
            data = small.read_bytes()
            (folder / "d06_truncated.parquet").write_bytes(data[: len(data) // 2])
            (folder / "d06_magic.parquet").write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
            length = int.from_bytes(data[-8:-4], "little")
            (folder / "d06_footer_len.parquet").write_bytes(data[:-8] + (length + 12345).to_bytes(4, "little") + data[-4:])
            faults = {}
            for case in ("d06_truncated", "d06_magic", "d06_footer_len"):
                res = child_call(__file__, args, case, 120)
                faults[case] = {"child_exit": res["returncode"], "timed_out": res["timed_out"],
                                "segfault": res["segfault"], **(res["result"] or {"raised": "no result"})}
            r.metric("faults", faults)
            r.check("faults_raise_arrowinvalid_or_oserror", all(f.get("clean") is True for f in faults.values()), "==", True)
            r.check("no_segfault", not any(f["segfault"] for f in faults.values()), "==", True)
        finally:
            for f in folder.glob("*"):
                f.unlink()
            folder.rmdir()


# ---------------------------------------------------------------------------------------------------------------
# D07 safetensors, YAML, matplotlib and pdftoppm
# ---------------------------------------------------------------------------------------------------------------
def d07_dir(run_id: str) -> Path:
    return scratch("data", run_id) / "d07"


def safetensors_fault(args) -> dict:
    """Child: load one safetensors file with a corrupted header; SafetensorError is the clean outcome."""
    from safetensors.torch import load_file
    try:
        load_file(str(d07_dir(args.run_id) / f"{args.child}.safetensors"))
    except Exception as exc:  # noqa: BLE001 - the type name decides; SafetensorError lives in a Rust module
        return {"raised": type(exc).__name__, "clean": type(exc).__name__ == "SafetensorError", "message": short(exc)}
    return {"raised": None, "clean": False}


def d07(args) -> None:
    import matplotlib
    import torch
    import torchvision
    import yaml
    from safetensors.torch import load_file, save_file
    folder = d07_dir(args.run_id)
    folder.mkdir(parents=True, exist_ok=True)
    arch = "resnet18" if args.smoke else "resnet50"
    with Result(args, "D07", "S4", {"state_dict": f"torchvision {arch}(weights=None)", "figure_dpi": 300}) as r:
        try:
            # safetensors round trip and corrupted headers
            state = getattr(torchvision.models, arch)(weights=None).state_dict()
            path = folder / "model.safetensors"
            start = time.perf_counter()
            save_file(state, str(path))
            loaded = load_file(str(path))
            same = state.keys() == loaded.keys() and all(torch.equal(state[k], loaded[k]) for k in state)
            r.metric("safetensors", {"tensors": len(state), "file_mb": round(path.stat().st_size / 1e6, 1),
                                     "roundtrip_s": round(time.perf_counter() - start, 2), "identical": same})
            data = path.read_bytes()
            header_len = int.from_bytes(data[:8], "little")
            (folder / "d07_bad_json.safetensors").write_bytes(data[:8] + b"X" + data[9:])        # JSON header broken
            (folder / "d07_bad_length.safetensors").write_bytes((header_len + 2**40).to_bytes(8, "little") + data[8:])
            faults = {}
            for case in ("d07_bad_json", "d07_bad_length"):
                res = child_call(__file__, args, case, 120)
                faults[case] = {"child_exit": res["returncode"], "timed_out": res["timed_out"],
                                "segfault": res["segfault"], **(res["result"] or {"raised": "no result"})}
            r.metric("safetensors_faults", faults)
            r.check("safetensors_roundtrip_identical", same, "==", True)
            r.check("safetensors_corruption_raises_safetensorerror", all(f.get("clean") is True for f in faults.values()),
                    "==", True)
            r.check("no_segfault", not any(f["segfault"] for f in faults.values()), "==", True)

            # yaml.safe_load of every configuration and registry file
            files = sorted(p for d in ("configs", "registry") for p in (REPO / d).rglob("*") if p.suffix in (".yaml", ".yml"))
            failures = []
            for p in files:
                try:
                    with open(p, encoding="utf-8") as fh:
                        yaml.safe_load(fh)
                except (OSError, yaml.YAMLError) as exc:
                    failures.append(f"{p.relative_to(REPO)}: {short(exc, 160)}")
            r.metric("yaml", {"files": len(files), "failures": failures})
            r.check("yaml_all_load", bool(files) and not failures, "==", True)

            # matplotlib Agg at 300 dpi to PDF and PNG, then pdftoppm
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
            t = np.linspace(0, 10, 2000)
            ax.plot(t, np.sin(t), label="sin")
            ax.hist(np.random.default_rng(1).normal(size=5000) / 3, bins=60, alpha=0.4)
            ax.set_title("stress D07")
            ax.legend()
            pdf, png = folder / "figure.pdf", folder / "figure.png"
            fig.savefig(pdf)
            fig.savefig(png, dpi=300)
            plt.close(fig)
            res = sh(f"pdftoppm -r 150 -png {q(pdf)} {q(folder / 'raster')}", 120)
            rasters = sorted(folder.glob("raster*.png"))
            r.metric("figure", {"backend": matplotlib.get_backend(), "pdf_bytes": pdf.stat().st_size,
                                "png_bytes": png.stat().st_size, "pdftoppm_exit": res["returncode"],
                                "raster_files": [p.name for p in rasters]})
            r.check("figure_pdf_png_and_pdftoppm", res["returncode"] == 0 and len(rasters) == 1 and png.stat().st_size > 0,
                    "==", True)
        finally:
            for f in folder.glob("*"):
                f.unlink()
            folder.rmdir()


# ---------------------------------------------------------------------------------------------------------------
# D08 Git inside the container (read-only)
# ---------------------------------------------------------------------------------------------------------------
def git(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), "--no-optional-locks", *argv], capture_output=True, text=True,
                          check=False)


def head_from_files() -> str | None:
    """Resolve HEAD by reading .git directly, independently of the git binary."""
    gitdir = REPO / ".git"
    head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    if (gitdir / ref).exists():
        return (gitdir / ref).read_text(encoding="utf-8").strip()
    for line in (gitdir / "packed-refs").read_text(encoding="utf-8").splitlines():
        if line.endswith(" " + ref):
            return line.split()[0]
    return None


def d08(args) -> None:
    with Result(args, "D08", "S4", {"repeats": 5, "status_command": "git --no-optional-locks status --porcelain"}) as r:
        status = time_cpu(lambda: git("status", "--porcelain"), warmup=1, repeats=5)
        revparse = time_cpu(lambda: git("rev-parse", "HEAD"), warmup=1, repeats=5)
        head = git("rev-parse", "HEAD").stdout.strip()
        porcelain = git("status", "--porcelain").stdout
        autocrlf = git("config", "--get", "core.autocrlf").stdout.strip()
        safe = git("config", "--get-all", "safe.directory").stdout.split()
        from_files = head_from_files()
        r.metric("status_ms", {k: (v * 1000 if isinstance(v, float) else v) for k, v in status["s"].items()})
        r.metric("rev_parse_ms", {k: (v * 1000 if isinstance(v, float) else v) for k, v in revparse["s"].items()})
        r.metric("head", head)
        r.metric("head_from_git_files", from_files)
        r.metric("porcelain", porcelain.splitlines()[:20])
        r.metric("core_autocrlf", autocrlf)
        r.metric("safe_directory", safe)
        r.metric("git_version", subprocess.run(["git", "--version"], capture_output=True, text=True, check=False).stdout.strip())
        r.note("Compare 'head' with Windows Git (host: git rev-parse HEAD) - a host step for S0.")
        r.check("head_is_a_commit_id", bool(re.fullmatch(r"[0-9a-f]{40}", head)), "==", True)
        r.check("head_matches_git_files", head == from_files, "==", True)
        r.check("core_autocrlf_false", autocrlf, "==", "false")
        r.check("safe_directory_covers_workspace", any(s in ("/workspace", "*") for s in safe), "==", True)
        if args.smoke:
            r.metric("porcelain_empty_not_evaluated_in_smoke", porcelain == "")
        else:
            r.check("porcelain_empty", porcelain == "", "==", True)


CHILDREN = {"d06_truncated": parquet_fault, "d06_magic": parquet_fault, "d06_footer_len": parquet_fault,
            "d07_bad_json": safetensors_fault, "d07_bad_length": safetensors_fault}


def add_flags(parser: argparse.ArgumentParser) -> None:
    add_child_flag(parser)


def main() -> int:
    args = parse_args("S4 image-decoding, Parquet, format and Git tests D05-D08", add_flags)
    if child_entry(args, CHILDREN):
        return 0
    for test_id, fn in (("D05", d05), ("D06", d06), ("D07", d07), ("D08", d08)):
        if wanted(args, test_id):
            fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
