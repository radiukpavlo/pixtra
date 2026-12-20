#!/usr/bin/env python3
"""Library crash matrix L01-L27 (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4.7; owners S2-S5).

    python scripts/stress/libs_matrix.py --out artifacts/stress/<run_id> [--smoke] [--tests L05,L11]

Each row writes <row>.json. The row runs in its own interpreter (`--child L..` under common.run with a timeout),
so a segmentation fault or hang in one library cannot take down the harness or the other rows. The child does:

  smoke   import, version and one functional call;
  stress  only where no other test covers the row's stress case (L02, L05's 8 GiB array, L07, L21, L22, L23);
          otherwise `stress_ref` names the covering test;
  fault   the fault case of the table, expecting its clean outcome (typed exception or non-zero exit).

Criteria: smoke_ok, fault_clean (not for L27, which has no fault case), stress_ok where a stress case runs here,
and no_segfault (the child's exit code is not -11 or 139). L01, L03 and L19 touch the GPU but stay tiny.
L22/L23 write temporary files only under /tmp; other rows use scratch("cache", run_id). No network (L27 runs
--version only). Smoke mode shrinks the stress cases.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import io
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common import REPO, Result, parse_args, run, scratch, wanted
from stresskit import add_child_flag, child_call, child_entry, short


@dataclass(frozen=True)
class Row:
    id: str
    component: str
    owner: str
    stress_ref: str
    fault: str | None
    timeout_s: float = 180


ROWS = [
    Row("L01", "torch (CUDA)", "S2", "G01, G05 (gpu_gemm.py, gpu_memory.py)",
        "allocation over the allocator cap -> torch.cuda.OutOfMemoryError; device-side assert -> RuntimeError, "
        "later CUDA calls raise"),
    Row("L02", "torch (CPU, autograd)", "S3", "here: 10^6-parameter float64 MLP, autograd vs central finite differences",
        "backward() twice without retain_graph -> RuntimeError"),
    Row("L03", "torch determinism", "S2", "G07 and train_digest x20 (S2)",
        "ops that the installed torch 2.14 use_deterministic_algorithms docstring lists as throwing -> RuntimeError"),
    Row("L04", "torchvision", "S5", "E04 (Faster R-CNN), G07 (ResNet-50)", "nms with mismatched shapes -> RuntimeError"),
    Row("L05", "numpy", "S3", "P01 (GEMM); 8 GiB array here",
        "np.seterr(all='raise'): int64 scalar overflow and float division by zero -> FloatingPointError", 300),
    Row("L06", "scipy", "S3", "P02", "singular solve -> LinAlgError; lsqr on an inconsistent system reports istop = 2"),
    Row("L07", "pandas", "S4", "here: group-by on 10^7 rows, checked against numpy.bincount",
        "concat with mismatched schemas -> typed error or explicit NA (recorded)"),
    Row("L08", "pyarrow", "S4", "D06", "truncated or magic-flipped Parquet -> ArrowInvalid or OSError"),
    Row("L09", "scikit-learn", "S3", "P03", "fit on NaN input -> ValueError"),
    Row("L10", "statsmodels", "S3", "P04", "empty table -> ValueError; Wilson 0/0 -> documented NaN (recorded)"),
    Row("L11", "pydicom", "S4", "D05",
        "truncated file -> typed error (table: InvalidDicomError or EOFError); JPEG-LS -> error naming the plugin"),
    Row("L12", "Pillow", "S4", "D05", "decompression bomb -> DecompressionBombError; truncated PNG -> OSError"),
    Row("L13", "PyYAML", "S4", "D07 (every file in configs/ and registry/)",
        "!!python/object tag under safe_load (and CSafeLoader) -> ConstructorError"),
    Row("L14", "jsonschema", "S4", "D06", "invalid instance -> ValidationError with a path"),
    Row("L15", "safetensors", "S4", "D07", "corrupted header (bad JSON, absurd length) -> SafetensorError"),
    Row("L16", "joblib", "S3", "P05", "worker SIGKILL -> TerminatedWorkerError; the next call works"),
    Row("L17", "threadpoolctl", "S3", "P01", "limits restored after the context exits, also after an exception"),
    Row("L18", "psutil", "S3", "P06 (memory sampling)", "non-existent PID -> NoSuchProcess"),
    Row("L19", "nvidia-ml-py", "S2", "common.TelemetrySampler (G04)",
        "unsupported queries under WSL -> NVMLError_NotSupported (recorded); invalid device index -> NVMLError"),
    Row("L20", "matplotlib", "S4", "D07 (300-dpi figure)", "invalid backend -> ValueError; headless Agg only"),
    Row("L21", "tqdm", "S4", "here: 10^6 iterations with progress written to a file", "non-TTY output does not crash"),
    Row("L22", "pytest and pytest-xdist", "S5", "here: synthetic 400-test suite in /tmp, pytest -q -n 8",
        "a deliberately failing /tmp test -> exit 1, the other tests unaffected", 600),
    Row("L23", "ruff and mypy", "S5", "here: ruff check scripts/stress; mypy scripts/stress --ignore-missing-imports",
        "syntax error in a /tmp file -> non-zero exit from both", 900),
    Row("L24", "git and git-lfs", "S4", "D08", "git -C /nonexistent status -> exit 128"),
    Row("L25", "7z, unzip, pigz, tar", "S4", "D04",
        "corrupted archive part -> non-zero exit, and no partial file left as if complete"),
    Row("L26", "rsync, sha256sum, jq, pv", "S4", "D04, D03", "missing source -> non-zero exit; bad checksum -> FAILED"),
    Row("L27", "wget, curl, aria2c", "S4", "--version only (rule 2: no downloads)", None),
]


def dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def outcome(fn, expected: tuple[type[BaseException], ...]) -> dict:
    """Run a fault; report whether it raised one of the expected exception types."""
    try:
        value = fn()
    except expected as exc:
        return {"raised": type(exc).__name__, "clean": True, "message": short(exc, 160)}
    except Exception as exc:  # noqa: BLE001 - an unexpected type is recorded as not clean
        return {"raised": type(exc).__name__, "clean": False, "message": short(exc, 160)}
    return {"raised": None, "clean": False, "returned": short(value, 120)}


def first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def tail(text: str, limit: int = 300) -> str:
    """The end of a stream on one line (tool summaries such as '1 failed, 400 passed' come last)."""
    return " ".join(text.split())[-limit:]


def cmd(argv: list[str], timeout_s: float = 120, env: dict | None = None) -> dict:
    """A tool invocation under common.run, reduced to what the row records."""
    res = run(argv, timeout_s, env)
    return {"exit": res["returncode"], "timed_out": res["timed_out"],
            "first_line": first_line(res["stdout_tail"]) or first_line(res["stderr_tail"]),
            "stdout_tail": tail(res["stdout_tail"]), "stderr_tail": tail(res["stderr_tail"])}


# ---------------------------------------------------------------------------------------------------------------
# rows L01-L10
# ---------------------------------------------------------------------------------------------------------------
def l01(args) -> dict:
    import torch
    x = torch.ones(64, 64, device="cuda")
    smoke = {"version": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
             "ok": float((x @ x).sum()) == 64.0**3}
    # OOM through the caching allocator's per-process cap: instant and typed. A driver-level oversized cudaMalloc
    # is avoided here: under WSL 2 it takes 15-20 s per attempt, and requests above the physical VRAM (9-16 GiB on
    # this 8 GiB card) were observed to succeed; G05 measures the real ceiling.
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(0.25)
    oom = outcome(lambda: torch.empty(total // 2, dtype=torch.uint8, device="cuda"), (torch.cuda.OutOfMemoryError,))
    oom["method"] = "set_per_process_memory_fraction(0.25), then allocate half the card"
    torch.cuda.set_per_process_memory_fraction(1.0)
    usable = float((x @ x).sum()) == 64.0**3

    def device_assert() -> None:
        torch.arange(4, device="cuda")[torch.tensor([7], device="cuda")]
        torch.cuda.synchronize()

    assert_res = outcome(device_assert, (RuntimeError,))
    later = outcome(lambda: float((x @ x).sum()), (RuntimeError,))   # the context is poisoned: must raise too
    fault = {"oversized_allocation": oom, "usable_after_oom": usable, "device_assert": assert_res,
             "later_cuda_call": later}
    fault["clean"] = oom["clean"] and usable and assert_res["clean"] and later["clean"]
    return {"smoke": smoke, "fault": fault}


def l02(args) -> dict:
    import torch
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    torch.manual_seed(0)
    xs = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    smoke = {"version": torch.__version__, "ok": bool(torch.autograd.gradcheck(lambda t: (t.sin() * t).sum(), (xs,)))}

    # stress: an MLP with ~10^6 parameters; autograd against central differences along a random direction and on
    # 20 random coordinates (float64, eps = 1e-6)
    width = 100 if args.smoke else 1000
    model = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.Tanh(), torch.nn.Linear(width, 1)).double()
    params = list(model.parameters())
    inputs = torch.randn(32, width, dtype=torch.float64)
    theta = parameters_to_vector(params).detach().clone()
    grad = torch.cat([g.reshape(-1) for g in torch.autograd.grad(model(inputs).pow(2).mean(), params)])

    def loss_at(vec: torch.Tensor) -> float:
        vector_to_parameters(vec, params)
        with torch.no_grad():
            return float(model(inputs).pow(2).mean())

    eps = 1e-6
    direction = torch.randn_like(theta)
    direction /= direction.norm()
    fd_dir = (loss_at(theta + eps * direction) - loss_at(theta - eps * direction)) / (2 * eps)
    ad_dir = float(grad @ direction)
    worst = 0.0
    for i in torch.randperm(theta.numel())[:20].tolist():
        step = torch.zeros_like(theta)
        step[i] = eps
        fd = (loss_at(theta + step) - loss_at(theta - step)) / (2 * eps)
        worst = max(worst, abs(fd - float(grad[i])) / max(abs(float(grad[i])), 1e-4))
    vector_to_parameters(theta, params)
    dir_err = abs(fd_dir - ad_dir) / max(abs(ad_dir), 1e-12)
    stress = {"parameters": int(theta.numel()), "directional_rel_err": dir_err, "coordinate_worst_rel_err": worst,
              "ok": dir_err <= 1e-5 and worst <= 1e-5}

    def twice() -> None:
        y = xs.exp().sum()   # exp saves its output, which the first backward frees
        y.backward()
        y.backward()

    fault = outcome(twice, (RuntimeError,))
    return {"smoke": smoke, "stress": stress, "fault": fault}


def documented_throwing_ops() -> list[str]:
    """The 'will throw a RuntimeError' list of the installed torch.use_deterministic_algorithms docstring."""
    import torch
    doc = torch.use_deterministic_algorithms.__doc__ or ""
    start = doc.find("will throw a")
    section = doc[start: doc.find("In addition", start)] if start >= 0 else ""
    items = [re.sub(r":\w+:`([^`]+)`", r"\1", line.strip()[2:]) for line in section.splitlines()
             if line.strip().startswith("* ")]
    return [item.replace("``", "") for item in items]


def l03(args) -> dict:
    import torch
    import torch.nn.functional as F
    from common import protocol_mode
    policy = protocol_mode(True)

    def conv_grad() -> torch.Tensor:
        torch.manual_seed(0)
        conv = torch.nn.Conv2d(3, 8, 3).cuda()
        x = torch.randn(2, 3, 32, 32, device="cuda", requires_grad=True)
        conv(x).square().sum().backward()
        return x.grad.cpu()

    enabled = torch.are_deterministic_algorithms_enabled()
    smoke = {"version": torch.__version__, "deterministic_enabled": enabled, "fp32_policy": policy,
             "ok": enabled and torch.equal(conv_grad(), conv_grad())}

    def req() -> torch.Tensor:
        return torch.rand(1, 1, 8, 8, device="cuda", requires_grad=True)

    # candidates taken from the docstring's "will throw a RuntimeError" list (verified offline for torch 2.14)
    candidates = {
        "AdaptiveAvgPool2d backward (CUDA)": lambda: F.adaptive_avg_pool2d(req(), (3, 3)).sum().backward(),
        "ReflectionPad2d backward (CUDA)": lambda: F.pad(req(), (2, 2, 2, 2), mode="reflect").sum().backward(),
        "interpolate bilinear backward (CUDA)": lambda: F.interpolate(req(), scale_factor=2, mode="bilinear").sum().backward(),
        "NLLLoss (CUDA)": lambda: F.nll_loss(torch.randn(4, 5, device="cuda").log_softmax(1),
                                             torch.tensor([0, 1, 2, 3], device="cuda")),
        "histc (CUDA)": lambda: torch.histc(torch.rand(100, device="cuda"), bins=10),
        "bincount with weights (CUDA)": lambda: torch.bincount(torch.tensor([0, 1, 1], device="cuda"),
                                                               weights=torch.ones(3, device="cuda")),
        "median with indices (CUDA)": lambda: torch.median(torch.rand(10, device="cuda"), dim=0),
    }
    results = {}
    for name, fn in candidates.items():
        res = outcome(lambda f=fn: (f(), torch.cuda.synchronize()), (RuntimeError,))
        res["names_op"] = "does not have a deterministic implementation" in res.get("message", "")
        results[name] = res
    raised = [n for n, v in results.items() if v["clean"] and v["names_op"]]
    fault = {"documented_throwing_ops": documented_throwing_ops(), "candidates": results,
             "raised_as_documented": raised,
             "documented_but_did_not_raise": [n for n, v in results.items() if v["raised"] is None],
             "clean": bool(raised)}
    return {"smoke": smoke, "fault": fault}


def l04(args) -> dict:
    import torch
    import torchvision
    from torchvision.ops import nms
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float32)
    keep = nms(boxes, torch.tensor([0.9, 0.8, 0.7]), 0.5).tolist()
    smoke = {"version": torchvision.__version__, "nms_keep": keep, "ok": keep == [0, 2]}
    fault = outcome(lambda: nms(torch.rand(5, 4), torch.rand(4), 0.5), (RuntimeError,))
    return {"smoke": smoke, "fault": fault}


def l05(args) -> dict:
    smoke = {"version": np.__version__, "ok": float(np.dot(np.arange(3.0), np.arange(3.0))) == 5.0}
    n = 2**23 if args.smoke else 2**30   # 64 MiB or 8 GiB of float64
    start = time.perf_counter()
    big = np.ones(n, dtype=np.float64)
    total = float(big.sum())
    del big
    stress = {"gib": n * 8 / 2**30, "seconds": round(time.perf_counter() - start, 2), "sum_exact": total == n,
              "ok": total == n}
    old = np.seterr(all="raise")
    try:
        scalar = outcome(lambda: np.int64(2**62) * np.int64(4), (FloatingPointError,))
        divide = outcome(lambda: np.float64(1.0) / np.float64(0.0), (FloatingPointError,))
    finally:
        np.seterr(**old)
    wrapped = int((np.array([2**62], dtype=np.int64) * 4)[0])
    fault = {"int64_scalar_overflow": scalar, "float_divide_by_zero": divide,
             "int64_array_overflow": f"wraps silently to {wrapped} (documented numpy behaviour, not an error)",
             "clean": scalar["clean"] and divide["clean"]}
    return {"smoke": smoke, "stress": stress, "fault": fault}


def l06(args) -> dict:
    import scipy
    import scipy.linalg
    import scipy.sparse.linalg
    a = np.array([[3.0, 1, 0], [1, 4, 1], [0, 1, 5]])
    b = np.array([1.0, 2, 3])
    smoke = {"version": scipy.__version__, "ok": bool(np.allclose(a @ scipy.linalg.solve(a, b), b))}
    singular = outcome(lambda: scipy.linalg.solve(np.ones((3, 3)), b), (scipy.linalg.LinAlgError,))
    rng = np.random.default_rng(6)
    istop = int(scipy.sparse.linalg.lsqr(rng.standard_normal((200, 20)), rng.standard_normal(200))[1])
    fault = {"singular_solve": singular, "lsqr_inconsistent_istop": istop,
             "clean": singular["clean"] and istop == 2}
    return {"smoke": smoke, "fault": fault}


def l07(args) -> dict:
    import pandas as pd
    df = pd.DataFrame({"g": [0, 0, 1], "v": [1.0, 3.0, 5.0]})
    smoke = {"version": pd.__version__, "ok": df.groupby("g")["v"].mean().tolist() == [2.0, 5.0]}
    n = 10**5 if args.smoke else 10**7
    rng = np.random.default_rng(7)
    keys, vals = rng.integers(0, 10_000, n), rng.standard_normal(n)
    start = time.perf_counter()
    means = pd.DataFrame({"k": keys, "v": vals}).groupby("k")["v"].mean()
    seconds = time.perf_counter() - start
    ref = np.bincount(keys, weights=vals, minlength=10_000) / np.bincount(keys, minlength=10_000)
    diff = float(np.abs(means.to_numpy() - ref[means.index.to_numpy()]).max())
    stress = {"rows": n, "groups": int(means.size), "seconds": round(seconds, 3), "max_abs_diff_vs_bincount": diff,
              "ok": diff <= 1e-9}
    left = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})
    right = pd.DataFrame({"a": [3], "c": ["x"]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = pd.concat([left, right], ignore_index=True)
            fault = {"result": "explicit NA", "columns": list(out.columns),
                     "na_counts": {c: int(out[c].isna().sum()) for c in out.columns},
                     "clean": int(out["b"].isna().sum()) == 1 and int(out["c"].isna().sum()) == 2}
        except (TypeError, ValueError) as exc:
            fault = {"result": f"typed error {type(exc).__name__}", "message": short(exc), "clean": True}
    fault["warnings"] = [short(w.message, 120) for w in caught]
    return {"smoke": smoke, "stress": stress, "fault": fault}


def l08(args) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({"x": [1.0, 2.0], "k": ["a", "b"]})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    data = sink.getvalue().to_pybytes()
    smoke = {"version": pa.__version__, "ok": pq.read_table(pa.BufferReader(data)).equals(table)}
    fault = {"truncated": outcome(lambda: pq.read_table(pa.BufferReader(data[: len(data) // 2])), (pa.ArrowInvalid, OSError)),
             "magic_flipped": outcome(lambda: pq.read_table(pa.BufferReader(data[:-1] + b"X")), (pa.ArrowInvalid, OSError))}
    fault["clean"] = fault["truncated"]["clean"] and fault["magic_flipped"]["clean"]
    return {"smoke": smoke, "fault": fault}


def l09(args) -> dict:
    import sklearn
    from sklearn.linear_model import Ridge
    x = np.arange(20.0).reshape(10, 2) + np.eye(10, 2)
    y = x @ np.array([1.0, 2.0])
    smoke = {"version": sklearn.__version__,
             "ok": bool(np.allclose(Ridge(alpha=1e-9).fit(x, y).predict(x), y, atol=1e-5))}
    x_nan = x.copy()
    x_nan[3, 1] = np.nan
    fault = outcome(lambda: Ridge().fit(x_nan, y), (ValueError,))
    return {"smoke": smoke, "fault": fault}


def l10(args) -> dict:
    import statsmodels
    from statsmodels.stats.contingency_tables import mcnemar
    from statsmodels.stats.proportion import proportion_confint
    low, high = proportion_confint(5, 10, method="wilson")
    smoke = {"version": statsmodels.__version__, "wilson_5_of_10": [low, high],
             "ok": abs(low - 0.2366) < 5e-5 and abs(high - 0.7634) < 5e-5}
    empty = outcome(lambda: mcnemar(np.empty((0, 0)), exact=True), (ValueError,))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        zero = proportion_confint(0, 0, method="wilson")
    fault = {"mcnemar_empty_table": empty, "wilson_0_of_0": [float(v) for v in zero],
             "wilson_0_of_0_warnings": sorted({short(w.message, 80) for w in caught}),
             "clean": empty["clean"] and all(np.isnan(zero))}
    return {"smoke": smoke, "fault": fault}


# ---------------------------------------------------------------------------------------------------------------
# rows L11-L21
# ---------------------------------------------------------------------------------------------------------------
def l11(args) -> dict:
    import pydicom
    from formats import dicom, jpeg_ls_check
    from pydicom.errors import InvalidDicomError
    arr = (np.arange(64 * 64) % 4096).astype(np.uint16).reshape(64, 64)
    buf = io.BytesIO()
    dicom(arr, "l11", "MONOCHROME2", 12).save_as(buf, enforce_file_format=True)
    raw = buf.getvalue()
    smoke = {"version": pydicom.__version__,
             "ok": bool(np.array_equal(pydicom.dcmread(io.BytesIO(raw)).pixel_array, arr))}
    cuts = []
    for cut in (100, 200, 400, len(raw) // 2, len(raw) - 100):
        stage = "dcmread"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                ds = pydicom.dcmread(io.BytesIO(raw[:cut]))
                stage = "pixel_array"
                ds.pixel_array  # noqa: B018 - the attribute access decodes
                cuts.append({"cut": cut, "raised": None})
            except Exception as exc:  # noqa: BLE001 - the type and stage are the evidence
                cuts.append({"cut": cut, "stage": stage, "raised": type(exc).__name__, "message": short(exc, 120)})
        cuts[-1]["warnings"] = len(caught)
    jls = jpeg_ls_check()
    typed = all(c["raised"] for c in cuts)
    fault = {"truncations": cuts, "all_truncations_raise": typed,
             "types_match_table": all(c["raised"] in (InvalidDicomError.__name__, "EOFError") for c in cuts),
             "jpeg_ls": jls, "clean": typed and jls["names_plugin"]}
    return {"smoke": smoke, "fault": fault}


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def l12(args) -> dict:
    import PIL
    from PIL import Image
    arr = (np.arange(64 * 64) * 16).astype(np.uint16).reshape(64, 64)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as im:
        back = np.asarray(im)
    smoke = {"version": PIL.__version__, "ok": bool(np.array_equal(back, arr))}
    # a valid PNG header that claims 20,000 x 20,000 pixels, more than twice Image.MAX_IMAGE_PIXELS
    bomb = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 20000, 20000, 1, 0, 0, 0, 0))
            + png_chunk(b"IDAT", zlib.compress(b"\0" * 100)) + png_chunk(b"IEND", b""))

    def load(blob: bytes) -> None:
        with Image.open(io.BytesIO(blob)) as im:
            im.load()

    fault = {"decompression_bomb": outcome(lambda: load(bomb), (Image.DecompressionBombError,)),
             "truncated_png": outcome(lambda: load(data[: len(data) // 2]), (OSError,))}
    fault["clean"] = fault["decompression_bomb"]["clean"] and fault["truncated_png"]["clean"]
    return {"smoke": smoke, "fault": fault}


def l13(args) -> dict:
    import yaml
    smoke = {"version": yaml.__version__, "libyaml": bool(yaml.__with_libyaml__),
             "ok": yaml.safe_load("a: [1, 2]") == {"a": [1, 2]}}
    doc = "!!python/object/apply:builtins.len [[1, 2]]"   # harmless even if it were ever constructed
    fault = {"safe_load": outcome(lambda: yaml.safe_load(doc), (yaml.constructor.ConstructorError,))}
    if yaml.__with_libyaml__:
        fault["CSafeLoader"] = outcome(lambda: yaml.load(doc, Loader=yaml.CSafeLoader), (yaml.constructor.ConstructorError,))
    fault["clean"] = all(v["clean"] for v in fault.values())
    return {"smoke": smoke, "fault": fault}


def l14(args) -> dict:
    import jsonschema
    from formats import RESULT_SCHEMA
    validator = jsonschema.Draft202012Validator(RESULT_SCHEMA)
    sample = {"test_id": "L14", "agent": "S4", "run_id": args.run_id, "started_utc": "2026-09-26T00:00:00Z",
              "finished_utc": None, "git_commit": None, "git_dirty": None, "image_id": None, "host": {}, "params": {},
              "metrics": {}, "criteria": {}, "verdict": "PASS", "errors": [], "notes": ""}
    smoke = {"version": dist_version("jsonschema"), "ok": validator.is_valid(sample)}
    try:
        validator.validate(dict(sample, verdict="MAYBE"))
        fault = {"raised": None, "clean": False}
    except jsonschema.ValidationError as exc:
        fault = {"raised": "ValidationError", "json_path": exc.json_path, "message": short(exc.message, 120),
                 "clean": exc.json_path == "$.verdict"}
    return {"smoke": smoke, "fault": fault}


def l15(args) -> dict:
    import safetensors
    from safetensors.numpy import load, save
    data = save({"w": np.arange(6, dtype=np.float32).reshape(2, 3)})
    smoke = {"version": safetensors.__version__,
             "ok": bool(np.array_equal(load(data)["w"], np.arange(6, dtype=np.float32).reshape(2, 3)))}
    n = int.from_bytes(data[:8], "little")
    cases = {"bad_json": data[:8] + b"X" + data[9:], "absurd_length": (n + 2**40).to_bytes(8, "little") + data[8:]}
    fault: dict = {}
    for name, blob in cases.items():
        res = outcome(lambda b=blob: load(b), ())
        res["clean"] = res["raised"] == "SafetensorError"   # the class lives in the Rust extension
        fault[name] = res
    fault["clean"] = all(v["clean"] for v in fault.values())
    return {"smoke": smoke, "fault": fault}


def suicide_at(i: int, bad: int, parent_pid: int) -> int:
    """joblib task that SIGKILLs its own worker process (never the parent)."""
    if i == bad and os.getpid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.05)
    return i


def l16(args) -> dict:
    import joblib
    from joblib import Parallel, delayed
    from joblib.externals.loky.process_executor import TerminatedWorkerError
    smoke = {"version": joblib.__version__, "ok": Parallel(n_jobs=2)(delayed(abs)(-i) for i in range(4)) == [0, 1, 2, 3]}
    killed = outcome(lambda: Parallel(n_jobs=2, timeout=120)(delayed(suicide_at)(i, 1, os.getpid()) for i in range(4)),
                     (TerminatedWorkerError,))
    after = Parallel(n_jobs=2, timeout=120)(delayed(abs)(-i) for i in range(4)) == [0, 1, 2, 3]
    fault = {"worker_sigkill": killed, "next_call_works": after, "clean": killed["clean"] and after}
    return {"smoke": smoke, "fault": fault}


def l17(args) -> dict:
    import threadpoolctl
    from threadpoolctl import threadpool_info, threadpool_limits

    def counts() -> list[int]:
        return [p["num_threads"] for p in threadpool_info()]

    before = counts()
    smoke = {"version": threadpoolctl.__version__, "pools": len(before), "ok": bool(before)}
    with threadpool_limits(limits=1):
        inside = counts()
    after_normal = counts()
    with contextlib.suppress(ValueError), threadpool_limits(limits=1):
        raise ValueError("injected inside the limit")
    after_exception = counts()
    fault = {"before": before, "inside": inside, "after_normal_exit": after_normal, "after_exception": after_exception,
             "clean": after_normal == before and after_exception == before and all(n == 1 for n in inside)}
    return {"smoke": smoke, "fault": fault}


def l18(args) -> dict:
    import psutil
    smoke = {"version": psutil.__version__, "ok": psutil.virtual_memory().total > 0}
    proc = subprocess.Popen(["true"])
    proc.wait()   # reaped, so its PID no longer exists
    fault = outcome(lambda: psutil.Process(proc.pid), (psutil.NoSuchProcess,))
    fault["pid"] = proc.pid
    return {"smoke": smoke, "fault": fault}


def l19(args) -> dict:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    smoke = {"version": dist_version("nvidia-ml-py"), "device": str(pynvml.nvmlDeviceGetName(handle)),
             "driver": str(pynvml.nvmlSystemGetDriverVersion()), "ok": True}
    probes = {
        "fan_speed": lambda: pynvml.nvmlDeviceGetFanSpeed(handle),
        "ecc_corrected_volatile": lambda: pynvml.nvmlDeviceGetTotalEccErrors(
            handle, pynvml.NVML_MEMORY_ERROR_TYPE_CORRECTED, pynvml.NVML_VOLATILE_ECC),
        "pcie_tx_throughput": lambda: pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES),
        "encoder_utilization": lambda: pynvml.nvmlDeviceGetEncoderUtilization(handle),
        "power_limit": lambda: pynvml.nvmlDeviceGetPowerManagementLimit(handle),
        "throttle_reasons": lambda: pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle),
        "compute_processes": lambda: len(pynvml.nvmlDeviceGetComputeRunningProcesses(handle)),
    }
    results = {name: outcome(fn, (pynvml.NVMLError,)) for name, fn in probes.items()}
    invalid = outcome(lambda: pynvml.nvmlDeviceGetHandleByIndex(64), (pynvml.NVMLError,))
    fault = {"probes": results, "invalid_index": invalid,
             "not_supported": [n for n, v in results.items() if v["raised"] == "NVMLError_NotSupported"],
             "clean": invalid["clean"] and all(v["raised"] is None or v["clean"] for v in results.values())}
    pynvml.nvmlShutdown()
    return {"smoke": smoke, "fault": fault}


def l20(args) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure()
    plt.plot([0, 1], [0, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    backend = matplotlib.get_backend()
    smoke = {"version": matplotlib.__version__, "backend": backend, "display": os.environ.get("DISPLAY"),
             "ok": buf.tell() > 0 and backend.lower() == "agg"}
    fault = outcome(lambda: matplotlib.use("no_such_backend"), (ValueError,))
    return {"smoke": smoke, "fault": fault}


def l21(args) -> dict:
    import tqdm
    buf = io.StringIO()
    for _ in tqdm.tqdm(range(100), file=buf):
        pass
    smoke = {"version": tqdm.__version__, "ok": "100/100" in buf.getvalue()}
    n = 10**5 if args.smoke else 10**6
    log = scratch("cache", args.run_id) / "libs_l21_tqdm.log"
    start = time.perf_counter()
    with open(log, "w", encoding="utf-8") as fh:
        for _ in tqdm.tqdm(range(n), file=fh, mininterval=0.1):
            pass
    seconds, size = time.perf_counter() - start, log.stat().st_size
    log.unlink()
    stress = {"iterations": n, "seconds": round(seconds, 2), "log_bytes": size, "ok": size > 0}

    def non_tty() -> str:
        for _ in tqdm.tqdm(range(1000), file=sys.stderr):   # stderr is a pipe under common.run
            pass
        return f"completed; stderr is a TTY: {sys.stderr.isatty()}"

    fault = outcome(non_tty, ())
    fault["clean"] = fault["raised"] is None
    return {"smoke": smoke, "stress": stress, "fault": fault}


# ---------------------------------------------------------------------------------------------------------------
# rows L22-L27: tools
# ---------------------------------------------------------------------------------------------------------------
def l22(args) -> dict:
    tmp = Path("/tmp") / f"stress_{args.run_id}_L22"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tests, workers = (40, 2) if args.smoke else (400, 8)
    env = {"PYTHONDONTWRITEBYTECODE": "1"}
    base = [sys.executable, "-m", "pytest", "-q", "-n", str(workers), "-p", "no:cacheprovider",
            "-c", str(tmp / "pytest.ini"), "--rootdir", str(tmp), str(tmp)]
    try:
        version = cmd([sys.executable, "-m", "pytest", "--version"], 120, env)
        smoke = {"pytest": version["first_line"],
                 "xdist": dist_version("pytest-xdist"), "ok": version["exit"] == 0}
        (tmp / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        (tmp / "test_pass.py").write_text(
            f"import pytest\n\n\__PIXTRA_CONTACT_FF5838CED1B3__('i', range({tests}))\ndef test_ok(i):\n    assert i * i >= 0\n",
            encoding="utf-8")
        passing = cmd(base, 540, env)
        stress = {"tests": tests, "workers": workers, **passing,
                  "ok": passing["exit"] == 0 and f"{tests} passed" in passing["stdout_tail"]}
        (tmp / "test_fail.py").write_text("def test_deliberate_failure():\n    assert 1 == 2\n", encoding="utf-8")
        failing = cmd(base, 540, env)
        fault = {**failing, "clean": failing["exit"] == 1 and f"1 failed, {tests} passed" in failing["stdout_tail"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"smoke": smoke, "stress": stress, "fault": fault}


def l23(args) -> dict:
    tmp = Path("/tmp") / f"stress_{args.run_id}_L23"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    stress_dir = REPO / "scripts" / "stress"
    try:
        versions = {tool: cmd([tool, "--version"], 60) for tool in ("ruff", "mypy")}
        smoke = {tool: v["first_line"] for tool, v in versions.items()}
        smoke["ok"] = all(v["exit"] == 0 for v in versions.values())
        ruff = cmd(["ruff", "check", "--no-cache", str(stress_dir)], 300)
        mypy_argv = ["mypy", str(stress_dir), "--ignore-missing-imports", "--cache-dir=/dev/null"]
        if args.smoke:   # keep the smoke run short: one file, imports not followed
            mypy_argv = ["mypy", str(stress_dir / "common.py"), "--ignore-missing-imports", "--follow-imports=skip",
                         "--cache-dir=/dev/null"]
        mypy = cmd(mypy_argv, 600)
        stress = {"ruff": ruff, "mypy": mypy, "mypy_summary": mypy["stdout_tail"][-160:],
                  "ok": ruff["exit"] == 0, "note": "ok = ruff clean; the mypy result is recorded, not judged"}
        bad = tmp / "bad.py"
        bad.write_text("def broken(:\n    return 1\n", encoding="utf-8")
        fault = {"ruff": cmd(["ruff", "check", "--no-cache", str(bad)], 60),
                 "mypy": cmd(["mypy", str(bad), "--cache-dir=/dev/null"], 120)}
        fault["clean"] = all(v["exit"] not in (0, None) for v in fault.values())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"smoke": smoke, "stress": stress, "fault": fault}


def l24(args) -> dict:
    git_v, lfs_v = cmd(["git", "--version"]), cmd(["git", "lfs", "version"])
    head = cmd(["git", "-C", str(REPO), "--no-optional-locks", "rev-parse", "HEAD"])
    smoke = {"git": git_v["first_line"], "git_lfs": lfs_v["first_line"], "head": head["first_line"],
             "ok": git_v["exit"] == 0 and lfs_v["exit"] == 0 and bool(re.fullmatch(r"[0-9a-f]{40}", head["first_line"]))}
    missing = cmd(["git", "-C", "/nonexistent", "status"])
    fault = {**missing, "clean": missing["exit"] == 128}
    return {"smoke": smoke, "fault": fault}


def leftover(path: Path, original: int) -> dict:
    size = path.stat().st_size if path.exists() else None
    return {"leftover_bytes": size, "leftover_full_size": size == original}


def l25(args) -> dict:
    work = scratch("cache", args.run_id) / "libs_L25"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        versions = {"7z": cmd(["bash", "-c", "7z i | head -3"]), "unzip": cmd(["bash", "-c", "unzip -v | head -1"]),
                    "pigz": cmd(["pigz", "--version"]),
                    "tar": cmd(["tar", "--version"])}
        payload = os.urandom(3 * 2**20)
        original = len(payload)
        (work / "f.bin").write_bytes(payload)
        made = cmd(["bash", "-c", f"cd {work} && 7z a -tzip -v1m -mx=0 -bd -y arc.zip f.bin && 7z t -bd arc.zip.001"])
        smoke = {tool: v["first_line"] for tool, v in versions.items()}
        smoke["multivolume_create_and_test_exit"] = made["exit"]
        smoke["ok"] = made["exit"] == 0 and all(v["exit"] == 0 for v in versions.values())

        def corrupt(path: Path, offset: int) -> None:
            data = bytearray(path.read_bytes())
            data[offset:offset + 4] = bytes(b ^ 0xFF for b in data[offset:offset + 4])
            path.write_bytes(bytes(data))

        fault: dict = {}
        corrupt(work / "arc.zip.002", 5000)   # a corrupted archive part
        res = cmd(["7z", "x", str(work / "arc.zip.001"), f"-o{work / 'out7z'}", "-y", "-bd"])
        fault["7z_x_corrupted_part"] = {"exit": res["exit"], **leftover(work / "out7z" / "f.bin", original)}
        import zipfile
        with zipfile.ZipFile(work / "s.zip", "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(work / "f.bin", arcname="f.bin")
        corrupt(work / "s.zip", 100_000)
        res = cmd(["unzip", "-q", "-o", str(work / "s.zip"), "-d", str(work / "outunzip")])
        fault["unzip_corrupted"] = {"exit": res["exit"], **leftover(work / "outunzip" / "f.bin", original)}
        (work / "outpigz").mkdir()
        gz = work / "outpigz" / "f.bin.gz"
        cmd(["bash", "-c", f"pigz -c {work / 'f.bin'} > {gz}"])
        corrupt(gz, 100_000)
        res = cmd(["pigz", "-d", str(gz)])
        fault["pigz_d_corrupted"] = {"exit": res["exit"], **leftover(work / "outpigz" / "f.bin", original)}
        (work / "outtar").mkdir()
        cmd(["tar", "-cf", str(work / "t.tar"), "-C", str(work), "f.bin"])
        (work / "tt.tar").write_bytes((work / "t.tar").read_bytes()[:1_000_000])
        res = cmd(["tar", "-xf", str(work / "tt.tar"), "-C", str(work / "outtar")])
        fault["tar_x_truncated"] = {"exit": res["exit"], **leftover(work / "outtar" / "f.bin", original)}
        cases = [v for v in fault.values() if isinstance(v, dict)]
        fault["complete_looking_leftovers"] = [k for k, v in fault.items() if isinstance(v, dict) and v["leftover_full_size"]]
        fault["partial_leftovers"] = [k for k, v in fault.items()
                                      if isinstance(v, dict) and v["leftover_bytes"] is not None and not v["leftover_full_size"]]
        fault["clean"] = all(v["exit"] not in (0, None) and not v["leftover_full_size"] for v in cases)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"smoke": smoke, "fault": fault}


def l26(args) -> dict:
    work = scratch("cache", args.run_id) / "libs_L26"
    shutil.rmtree(work, ignore_errors=True)
    (work / "dst").mkdir(parents=True)
    try:
        versions = {t: cmd([t, "--version"]) for t in ("rsync", "sha256sum", "jq", "pv")}
        (work / "abc.txt").write_bytes(b"abc")
        digest = cmd(["sha256sum", str(work / "abc.txt")])["first_line"].split()[0]
        jq_out = cmd(["bash", "-c", "echo '{\"a\": 1}' | jq -r .a"])["first_line"]
        synced = cmd(["rsync", "-a", str(work / "abc.txt"), str(work / "dst") + "/"])
        piped = cmd(["bash", "-c", f"pv -q {work / 'abc.txt'} > {work / 'pv.txt'}"])
        smoke = {t: v["first_line"] for t, v in versions.items()}
        smoke.update(sha256_abc=digest, jq_output=jq_out, rsync_exit=synced["exit"], pv_exit=piped["exit"])
        smoke["ok"] = (all(v["exit"] == 0 for v in versions.values()) and jq_out == "1" and synced["exit"] == 0
                       and digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
                       and piped["exit"] == 0 and (work / "pv.txt").read_bytes() == b"abc")
        (work / "sums.txt").write_text("0" * 64 + f"  {work / 'abc.txt'}\n", encoding="utf-8")
        fault = {"rsync_missing_source": cmd(["rsync", "-a", f"/nonexistent_{args.run_id}/x", str(work / "dst") + "/"]),
                 "sha256sum_bad_checksum": cmd(["sha256sum", "-c", str(work / "sums.txt")]),
                 "jq_invalid_json": cmd(["bash", "-c", "echo '{broken' | jq ."]),
                 "pv_missing_file": cmd(["pv", "-q", f"/nonexistent_{args.run_id}"])}
        bad_sum = fault["sha256sum_bad_checksum"]
        fault["clean"] = (all(v["exit"] not in (0, None) for v in fault.values()) and "FAILED" in bad_sum["stdout_tail"])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"smoke": smoke, "fault": fault}


def l27(args) -> dict:
    versions = {t: cmd([t, "--version"], 30) for t in ("wget", "curl", "aria2c")}
    smoke = {t: v["first_line"] for t, v in versions.items()}
    smoke["ok"] = all(v["exit"] == 0 for v in versions.values())
    return {"smoke": smoke}


CHILDREN = {name.upper(): fn for name, fn in list(globals().items()) if re.fullmatch(r"l\d\d", name)}   # "L01": l01
TORCH_ROWS = {"L01", "L02", "L03", "L04"}   # heavy imports and the GPU


def run_row(args: argparse.Namespace, row: Row) -> None:
    params = {"component": row.component, "stress_ref": row.stress_ref, "fault_case": row.fault or "none (table: -)",
              "timeout_s": row.timeout_s}
    with Result(args, row.id, row.owner, params) as r:
        res = child_call(__file__, args, row.id, row.timeout_s)
        out = res["result"] or {}
        r.metric("child", {"returncode": res["returncode"], "timed_out": res["timed_out"], "seconds": res["seconds"],
                           "stderr_tail": res["stderr_tail"][-800:]})
        for part in ("smoke", "stress", "fault"):
            if part in out:
                r.metric(part, out[part])
        r.check("smoke_ok", bool(out.get("smoke", {}).get("ok")), "==", True)
        if "stress" in out:
            r.check("stress_ok", bool(out["stress"].get("ok")), "==", True)
        if row.fault is not None:
            r.check("fault_clean", bool(out.get("fault", {}).get("clean")), "==", True)
        r.check("no_segfault", not res["segfault"], "==", True)
        if res["timed_out"]:
            r.error(f"child timed out after {row.timeout_s} s")
        if res["result"] is None:
            r.error("child returned no result: " + short(res["stderr_tail"]))


def main() -> int:
    args = parse_args("Library crash matrix L01-L27", add_child_flag)
    if child_entry(args, CHILDREN):
        return 0
    rows = [row for row in ROWS if wanted(args, row.id)]
    if not args.smoke:   # measured runs: strictly one row at a time
        for row in rows:
            run_row(args, row)
        return 0

    # smoke only: two lanes (the torch rows, everything else) keep the module within 60 s; every row still runs in
    # its own child process, and the torch rows never overlap, which keeps memory under 1 GB
    def run_lane(lane: list[Row]) -> None:
        for row in lane:
            run_row(args, row)

    lanes = [[r for r in rows if r.id in TORCH_ROWS], [r for r in rows if r.id not in TORCH_ROWS]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run_lane, lanes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
