#!/usr/bin/env python3
"""GPU matrix multiplication: throughput, accuracy and repeatability (stress suite G01-G03).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, rows G01-G03. The pass thresholds are 90 % of Appendix A
(the 2026-09-26 calibration probe, whose calib.py is the reference implementation for G01).

    docker compose run --rm cxr python scripts/stress/gpu_gemm.py --out artifacts/stress/<run_id> --run-id <run_id>
    docker compose run --rm cxr python scripts/stress/gpu_gemm.py --out artifacts/stress/<run_id> --run-id <run_id> --tests G03

G03 (2) needs three fresh containers: the runner calls the module once without --tests, then twice with --tests G03.
Every call appends its digest to /cache/stress/<run_id>/g03_container_digests.txt (smoke runs use <run_id>/smoke).

The "shared helpers" below are also imported by the other GPU modules (gpu_soak, gpu_memory, gpu_cudnn, gpu_linalg,
gpu_faults, gpu_tdr), because common.py is the suite's fixed contract.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from common import (
    KERNEL_GUARD_S,
    Result,
    TelemetrySampler,
    gemm_health,
    gpu_telemetry,
    kernel_ok,
    parse_args,
    protocol_mode,
    scratch,
    time_cuda,
    utc_now,
    wait_cool,
    wanted,
)

CUDA_CORES = 2560  # GTX 1080 (GP104): 20 SMs x 128 FP32 cores; peak FLOP/s = 2 x cores x SM clock

# Pass thresholds of Section 4 S2 (90 % of Appendix A).
FP32_N2048_MIN_TFLOPS = 6.6  # Appendix A: 7.37 TFLOPS
FP32_N4096_MIN_TFLOPS = 6.8  # Appendix A: 7.58 TFLOPS
FP64_MIN_TFLOPS = 0.27       # every FP64 n >= 2048; Appendix A: 0.303 (2048) and 0.306 (4096) TFLOPS
ACCURACY_MAX_REL_ERR = 1e-5  # standard-normal FP32 GEMM against FP64; Appendix A: 8.1e-7 at n = 2048
G03_MIN_CONTAINERS = 3       # G03 (2): digests equal across three fresh containers

SQUARE_SIZES = (256, 512, 1000, 1024, 2000, 2048, 3000, 4096, 6000, 8192)  # non-powers of two expose alignment
MAX_N = {"float32": 8192, "float64": 4096, "float16": 8192, "bfloat16": 2048}
SHAPE_SAFETY = 4.0  # non-square GEMMs may run far below square efficiency: project their duration 4x longer
G03_N = 2048        # G03 reuses the G03-short recipe of common.gemm_health (CPU generator, seed 2026)
COND_DECADES = 6    # G02 (b): condition number 10^6

# (3) runs in a child whose environment lacks CUBLAS_WORKSPACE_CONFIG. common.run() merges os.environ and common.py
# re-sets the variable when imported, so the child is a plain `python -c` that imports neither.
G03_CHILD = """
import hashlib, json, os
import torch
out = {"cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
gen = torch.Generator().manual_seed(2026)
a = torch.randn(2048, 2048, generator=gen).cuda()
b = torch.randn(2048, 2048, generator=gen).cuda()
torch.use_deterministic_algorithms(True)
try:
    (a @ b).sum().item()
    out["deterministic_mode"] = "no error"
except RuntimeError as exc:
    out["deterministic_mode"] = "RuntimeError: " + str(exc).strip().splitlines()[0][:300]
torch.use_deterministic_algorithms(False)
first = a @ b
out["in_process_mismatches"] = sum(0 if torch.equal(a @ b, first) else 1 for _ in range(19))
out["digest"] = hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest()
print(json.dumps(out))
"""


# ---- Shared helpers (also imported by the other GPU modules) ----

def scratch_id(args: argparse.Namespace) -> str:
    """Scratch key: smoke runs keep digest lists and their G03-short reference apart, in <run_id>/smoke."""
    return f"{args.run_id}/smoke" if args.smoke else args.run_id


def cool_down(args: argparse.Namespace, r: Result) -> None:
    """Rule 6: begin each full-mode GPU test at or below 60 °C; smoke runs skip the wait."""
    if not args.smoke:
        r.metric("temp_c_after_cooldown", wait_cool())


def single_seconds(fn: Callable[[], Any]) -> float:
    """Wall time of one synchronised call after one warm-up call: the seed for kernel-duration projections."""
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def matmul(a: torch.Tensor, b: torch.Tensor) -> Callable[[], torch.Tensor]:
    """A zero-argument GEMM for the timers (it binds its operands, which a lambda inside a loop would not)."""
    return lambda: a @ b


def first_line(exc: BaseException, limit: int = 300) -> str:
    """Exception type and the first line of its message, for JSON results."""
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0][:limit] if lines else ''}"


def last_json(text: str) -> dict:
    """The last JSON object a child process printed on a line of its own, or {}."""
    for line in reversed(text.strip().splitlines()):
        if line.startswith("{"):
            with contextlib.suppress(ValueError):
                return json.loads(line)
    return {}


def record_digest(path: Path, digest: str) -> list[tuple[str, str]]:
    """Append this container's digest under its hostname (the container ID); return every (host, digest) entry."""
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{utc_now()}\t{socket.gethostname()}\t{digest}\n")
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    return [(row[1], row[2]) for row in rows if len(row) == 3]


def cross_container(r: Result, entries: list[tuple[str, str]], minimum: int, how: str) -> bool:
    """Evaluate "cross_container_equal" over all entries; returns True while the verdict is still pending.

    A digest mismatch fails at once. Equal digests from fewer than `minimum` distinct containers stay pending,
    which the caller reports as FINDING.
    """
    digests = {digest for _, digest in entries}
    containers = len({host for host, _ in entries})
    r.metric("cross_container", {"entries": len(entries), "distinct_containers": containers,
                                 "distinct_digests": len(digests), "minimum_containers": minimum})
    if len(digests) > 1 or containers >= minimum:
        r.check("cross_container_equal", len(digests) == 1, "==", True)
        return False
    r.note(f"cross_container_equal pending: {containers} of {minimum} containers so far; {how}.")
    return True


def kernel_profile(fn: Callable[[], Any], top: int = 15) -> tuple[dict, Any]:
    """Run fn() once under torch.profiler and return (kernel statistics, fn's return value).

    Statistics: the `top` kernels by self CUDA time, the number of GPU activities, their total time and the longest
    single activity in seconds (None if the profiler recorded none; callers then fall back to a conservative
    wall-time bound). CUPTI delivers kernel records under WSL 2 (checked on 2026-09-26).
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        value = fn()
        torch.cuda.synchronize()
    def on_gpu(e: Any) -> bool:  # kernels, copies and memsets; GPU user annotations span many kernels
        return e.device_type == DeviceType.CUDA and not getattr(e, "is_user_annotation", False)

    activities = [e for e in prof.events() if on_gpu(e)]
    averages = sorted((e for e in prof.key_averages() if on_gpu(e)),
                      key=lambda e: e.self_device_time_total, reverse=True)
    total_us = sum(e.self_device_time_total for e in averages)
    kernels = [{"name": e.key[:200], "calls": e.count, "self_ms": round(e.self_device_time_total / 1e3, 3),
                "share": round(e.self_device_time_total / total_us, 4) if total_us else None} for e in averages[:top]]
    longest = max((e.time_range.elapsed_us() for e in activities), default=None)
    stats = {"kernels": kernels, "activities": len(activities), "total_kernel_ms": round(total_us / 1e3, 3),
             "max_kernel_s": None if longest is None else longest / 1e6}
    return stats, value


# ---- G01: throughput ----

def sm_clock(sampler: TelemetrySampler, t0: float, t1: float) -> float | None:
    """Median SM clock (MHz) sampled while [t0, t1] ran; one direct sample if the window was too short."""
    clocks = [s["sm_clock_mhz"] for s in sampler.samples[:]
              if t0 - 0.1 <= s["t"] <= t1 + 0.1 and isinstance(s.get("sm_clock_mhz"), float)]
    if clocks:
        return float(statistics.median(clocks))
    value = gpu_telemetry().get("sm_clock_mhz")
    return value if isinstance(value, float) else None


def measure(fn: Callable[[], Any], flops: float, timing: dict, sampler: TelemetrySampler) -> dict:
    """TFLOPS (median and IQR over CUDA-event windows) and efficiency against 2 x cores x the SM clock meanwhile."""
    t0 = time.time()
    timed = time_cuda(fn, warmup=3, max_iters=200_000, **timing)
    t1 = time.time()
    ms = timed["ms"]
    clock = sm_clock(sampler, t0, t1)
    tflops = flops / ms["median"] / 1e9
    peak = 2 * CUDA_CORES * clock / 1e6 if clock else None
    return {"flops": flops, "iters": timed["iters"], "ms": ms, "tflops": round(tflops, 4),
            "tflops_q1_q3": [round(flops / ms["q3"] / 1e9, 4), round(flops / ms["q1"] / 1e9, 4)],
            "sm_clock_mhz": clock, "peak_tflops": None if peak is None else round(peak, 3),
            "efficiency": None if peak is None else round(tflops / peak, 4)}


def sweep_square(dtype: torch.dtype, sizes: list[int], timing: dict, sampler: TelemetrySampler) -> list[dict]:
    """Square GEMMs in ascending n; each size must pass the kernel guard projected from the previous one."""
    rows: list[dict] = []
    try:
        seed = torch.randn(64, 64, device="cuda", dtype=dtype)
        prev_s, prev_n = single_seconds(matmul(seed, seed)), 64
    except RuntimeError as exc:  # a dtype without a CUDA GEMM on sm_61 (BF16 is the candidate)
        return [{"n": 64, "error": first_line(exc)}]
    for n in sizes:
        if not kernel_ok(prev_s, prev_n, n):
            projected = prev_s * (n / prev_n) ** 3
            rows.append({"n": n, "skipped": f"kernel-duration guard: {projected:.3f} s projected > {KERNEL_GUARD_S} s"})
            continue
        a = torch.randn(n, n, device="cuda", dtype=dtype)
        b = torch.randn(n, n, device="cuda", dtype=dtype)
        try:
            row = {"n": n} | measure(matmul(a, b), 2.0 * n**3, timing, sampler)
        except RuntimeError as exc:
            rows.append({"n": n, "error": first_line(exc)})
            break
        finally:
            del a, b
            torch.cuda.empty_cache()
        rows.append(row)
        prev_s, prev_n = row["ms"]["median"] / 1e3, n
    return rows


def pipeline_shapes(smoke: bool) -> list[dict]:
    """G01 pipeline shapes as (m x k) @ (k x n) GEMMs; smoke shrinks every dimension but keeps the code path."""
    shapes = [
        {"name": "A^T A, A = 40000 x 2048", "kind": "ata", "m": 40000, "k": 2048},
        {"name": "A T, 40000 x 2048 x 2048 x 75", "kind": "mm", "m": 40000, "k": 2048, "n": 75},
        {"name": "PCA projection, 40000 x 2048 x 2048 x 128", "kind": "mm", "m": 40000, "k": 2048, "n": 128},
    ]
    # ResNet-50 bottleneck 1x1 convolutions at 512 px: per stage (planes, output side), the reduce (4p -> p) and
    # expand (p -> 4p) convolutions as GEMMs of (batch x side^2 pixels) x channels.
    for batch in (4, 8):
        for stage, (planes, side) in enumerate(((64, 128), (128, 64), (256, 32), (512, 16)), start=1):
            pixels = batch * side * side
            shapes.append({"name": f"ResNet-50 layer{stage} 1x1 reduce, batch {batch}", "kind": "mm",
                           "m": pixels, "k": 4 * planes, "n": planes})
            shapes.append({"name": f"ResNet-50 layer{stage} 1x1 expand, batch {batch}", "kind": "mm",
                           "m": pixels, "k": planes, "n": 4 * planes})
    shapes += [
        {"name": "Faster R-CNN box head fc6, 1024 x 12544 x 1024", "kind": "mm", "m": 1024, "k": 12544, "n": 1024},
        {"name": "bmm 64 x 256^3", "kind": "bmm", "batch": 64, "n": 256},
        {"name": "bmm 256 x 128^3", "kind": "bmm", "batch": 256, "n": 128},
    ]
    if smoke:
        for shape in shapes:
            for key, divisor in (("m", 64), ("k", 8), ("n", 4), ("batch", 16)):
                if key in shape:
                    shape[key] = max(8, shape[key] // divisor)
    return shapes


def shape_flops(shape: dict) -> float:
    if shape["kind"] == "ata":
        return 2.0 * shape["k"] ** 2 * shape["m"]
    if shape["kind"] == "bmm":
        return 2.0 * shape["batch"] * shape["n"] ** 3
    return 2.0 * shape["m"] * shape["k"] * shape["n"]


def shape_fn(shape: dict) -> Callable[[], torch.Tensor]:
    """Allocate one pipeline shape's operands and return its GEMM."""
    if shape["kind"] == "ata":
        a = torch.randn(shape["m"], shape["k"], device="cuda")
        return lambda: a.T @ a
    if shape["kind"] == "bmm":
        x = torch.randn(shape["batch"], shape["n"], shape["n"], device="cuda")
        y = torch.randn_like(x)
        return lambda: torch.bmm(x, y)
    return matmul(torch.randn(shape["m"], shape["k"], device="cuda"), torch.randn(shape["k"], shape["n"], device="cuda"))


def sweep_shapes(shapes: list[dict], fp32_rows: list[dict], timing: dict, sampler: TelemetrySampler) -> list[dict]:
    """Pipeline shapes, each guarded by a FLOP-proportional projection from the largest measured FP32 square GEMM."""
    ref = max((row for row in fp32_rows if "ms" in row), key=lambda row: row["n"])
    ref_s, ref_flops = ref["ms"]["median"] / 1e3, ref["flops"]
    rows = []
    for shape in shapes:
        flops = shape_flops(shape)
        if not kernel_ok(ref_s * SHAPE_SAFETY, ref_flops, flops, power=1.0):
            rows.append(shape | {"flops": flops, "skipped": "kernel-duration guard"})
            continue
        rows.append(shape | measure(shape_fn(shape), flops, timing, sampler))
        torch.cuda.empty_cache()
    return rows


def g01(args: argparse.Namespace) -> None:
    sizes = (128, 256) if args.smoke else SQUARE_SIZES
    timing = {"seconds": 0.05, "repeats": 3} if args.smoke else {"seconds": 1.5, "repeats": 5}
    params = {"sizes": sizes, "max_n": MAX_N, "timing": timing, "warmup": 3, "cuda_cores": CUDA_CORES,
              "peak_tflops": "2 x cuda_cores x SM clock sampled every 0.25 s during each measurement",
              "shape_safety_factor": SHAPE_SAFETY}
    with Result(args, "G01", "S2", params) as r:
        cool_down(args, r)
        r.metric("fp32_policy", protocol_mode(True))
        sampler = TelemetrySampler(0.25)
        sampler.start()
        try:
            square = {name: sweep_square(getattr(torch, name), [n for n in sizes if n <= limit], timing, sampler)
                      for name, limit in MAX_N.items()}
            r.metric("square", square)
            r.metric("shapes", sweep_shapes(pipeline_shapes(args.smoke), square["float32"], timing, sampler))
        finally:
            sampler.stop()
        fp32 = {row["n"]: row["tflops"] for row in square["float32"] if "tflops" in row}
        fp16 = {row["n"]: row["tflops"] for row in square["float16"] if "tflops" in row}
        fp64 = {row["n"]: row["tflops"] for row in square["float64"] if "tflops" in row}
        r.metric("fp16_over_fp32", {n: round(fp16[n] / fp32[n], 3) for n in fp16 if n in fp32})
        r.metric("bfloat16_status", next((row["error"] for row in square["bfloat16"] if "error" in row), "supported"))
        if args.smoke:
            r.note("Smoke sizes are below the criteria's n, so the Appendix A thresholds are not applied.")
            return
        r.check("fp32_n2048_tflops", fp32.get(2048), ">=", FP32_N2048_MIN_TFLOPS)
        r.check("fp32_n4096_tflops", fp32.get(4096), ">=", FP32_N4096_MIN_TFLOPS)
        for n in (2048, 3000, 4096):
            if n in fp64 or n == 2048:
                r.check(f"fp64_n{n}_tflops", fp64.get(n), ">=", FP64_MIN_TFLOPS)
            else:
                r.note(f"FP64 n = {n} was not measured (kernel-duration guard), so it has no criterion.")


# ---- G02: accuracy ----

def conditioned(n: int, gen: torch.Generator) -> torch.Tensor:
    """FP64 matrix U diag(s) V^T with random orthogonal U, V and s log-spaced from 1 to 10^-COND_DECADES."""
    u, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    s = torch.logspace(0.0, -float(COND_DECADES), n, dtype=torch.float64)
    return (u * s) @ v.T


def rel_fro(x: torch.Tensor, ref: torch.Tensor) -> float:
    return float(torch.linalg.norm(x - ref) / torch.linalg.norm(ref))


def nan_inf(n: int, gen: torch.Generator) -> dict:
    """Three NaNs (two in rows of A, one in a column of B) and ±Inf in two rows of A; check the propagated patterns."""
    a = torch.randn(n, n, generator=gen).cuda()
    b = torch.randn(n, n, generator=gen).cuda()
    nan_rows, nan_col = [3, n // 2], n - 5
    a[nan_rows[0], 10] = float("nan")
    a[nan_rows[1], 20] = float("nan")
    b[30, nan_col] = float("nan")
    c = a @ b
    expected = torch.zeros(n, n, dtype=torch.bool, device="cuda")
    expected[nan_rows, :] = True
    expected[:, nan_col] = True
    a2 = torch.randn(n, n, generator=gen).cuda()
    b2 = torch.randn(n, n, generator=gen).cuda()
    a2[5, 7] = float("inf")
    a2[9, 11] = float("-inf")
    c2 = a2 @ b2
    inf_expected = torch.zeros(n, n, dtype=torch.bool, device="cuda")
    inf_expected[[5, 9], :] = True
    signs = (torch.equal(torch.sign(c2[5]), torch.sign(b2[7]))
             and torch.equal(torch.sign(c2[9]), -torch.sign(b2[11])))
    return {"n": n, "nan_rows": nan_rows, "nan_column": nan_col,
            "nan_pattern_exact": bool(torch.equal(torch.isnan(c), expected)),
            "nan_count": int(torch.isnan(c).sum()), "expected_nan_count": int(expected.sum()),
            "inf_rows": [5, 9], "inf_count": int(torch.isinf(c2).sum()),
            "inf_pattern_exact": bool(torch.equal(torch.isinf(c2), inf_expected) and signs
                                      and not torch.isnan(c2).any())}


def g02(args: argparse.Namespace) -> None:
    sizes = (64, 128) if args.smoke else (1024, 4096)
    nan_n = 64 if args.smoke else 1024
    params = {"sizes": sizes, "kinds": ["standard normal", f"condition number 1e{COND_DECADES} (prescribed SVD)"],
              "reference": "FP64 CPU product", "nan_inf_n": nan_n, "max_rel_error_normal": ACCURACY_MAX_REL_ERR}
    with Result(args, "G02", "S2", params) as r:
        cool_down(args, r)
        r.metric("fp32_policy", protocol_mode(True))
        gen = torch.Generator().manual_seed(2026)
        rows, prev = [], None
        for kind in ("normal", "cond_1e6"):
            for n in sizes:
                if prev is not None and not kernel_ok(prev[0], prev[1], n):
                    rows.append({"kind": kind, "n": n, "skipped": "kernel-duration guard"})
                    continue
                if kind == "normal":
                    a = torch.randn(n, n, generator=gen, dtype=torch.float64)
                    b = torch.randn(n, n, generator=gen, dtype=torch.float64)
                else:
                    a, b = conditioned(n, gen), conditioned(n, gen)
                a32, b32 = a.float().cuda(), b.float().cuda()
                gpu_s = single_seconds(matmul(a32, b32))
                product = (a32 @ b32).double().cpu()
                row = {"kind": kind, "n": n, "gpu_gemm_s": gpu_s,
                       "rel_frobenius_vs_fp64": rel_fro(product, a @ b),
                       # the same error against the product of the FP32-rounded inputs isolates the GEMM itself
                       "rel_frobenius_vs_rounded_inputs": rel_fro(product, a.float().double() @ b.float().double())}
                rows.append(row)
                if prev is None or n > prev[1]:
                    prev = (gpu_s, n)
                if kind == "normal":
                    r.check(f"normal_n{n}_rel_error", row["rel_frobenius_vs_fp64"], "<=", ACCURACY_MAX_REL_ERR)
        r.metric("accuracy", rows)
        special = r.metric("nan_inf", nan_inf(nan_n, gen))
        r.check("nan_pattern_exact", special["nan_pattern_exact"], "==", True)


# ---- G03: repeatability ----

def g03(args: argparse.Namespace) -> None:
    rid = scratch_id(args)
    params = {"n": G03_N, "repeats_in_process": 20, "recipe": "common.gemm_health (CPU generator seed 2026)",
              "min_containers": G03_MIN_CONTAINERS, "digest_file": f"/cache/stress/{rid}/g03_container_digests.txt"}
    with Result(args, "G03", "S2", params) as r:
        cool_down(args, r)
        r.metric("fp32_policy", protocol_mode(True))
        gen = torch.Generator().manual_seed(2026)
        a = torch.randn(G03_N, G03_N, generator=gen).cuda()
        b = torch.randn(G03_N, G03_N, generator=gen).cuda()
        first = a @ b
        mismatches = sum(0 if torch.equal(a @ b, first) else 1 for _ in range(19))
        digest = r.metric("digest", hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest())
        r.metric("in_process_mismatches", mismatches)
        r.check("bitwise_equal_in_process", mismatches == 0, "==", True)
        health = gemm_health(rid)
        r.metric("g03_short", health | {"equals_this_digest": health["digest"] == digest})
        env = {key: value for key, value in os.environ.items() if key != "CUBLAS_WORKSPACE_CONFIG"}
        try:
            proc = subprocess.run([sys.executable, "-c", G03_CHILD], env=env, capture_output=True, text=True,
                                  timeout=120, check=False)
            child = last_json(proc.stdout) | {"returncode": proc.returncode, "stderr_tail": proc.stderr[-500:]}
        except subprocess.TimeoutExpired:
            child = {"error": "timed out after 120 s"}
        child["digest_equals_protocol_run"] = child.get("digest") == digest
        r.metric("without_cublas_workspace_config", child)
        entries = record_digest(scratch("cache", rid) / "g03_container_digests.txt", digest)
        pending = cross_container(r, entries, G03_MIN_CONTAINERS,
                                  "the runner calls gpu_gemm.py --tests G03 in fresh containers until there are three")
        if pending and mismatches == 0:
            r.finish("FINDING")


def main() -> int:
    args = parse_args("GPU GEMM throughput, accuracy and repeatability (G01-G03)")
    if wanted(args, "G01"):
        g01(args)
    if wanted(args, "G02"):
        g02(args)
    if wanted(args, "G03"):
        g03(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
