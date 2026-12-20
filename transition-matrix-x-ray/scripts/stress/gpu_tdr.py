#!/usr/bin/env python3
"""TDR probe: the largest safe single-kernel duration on the WDDM desktop GPU (stress suite G10, human gate 9e).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, row G10, and Section 3, rules 5 and 9e. The GTX 1080 drives
the Windows desktop, whose timeout detection and recovery (TDR, 2 s by default) resets the driver when a single
kernel runs too long. This module launches single FP32 GEMMs with projected durations of 0.5, 0.75, 1.0, 1.25 and
1.5 s, one at a time, each followed by a 20-s pause that checks CUDA health every 2 s. It stops at the first CUDA
error and never projects a kernel above 1.5 s.

    docker compose run --rm cxr python scripts/stress/gpu_tdr.py --out artifacts/stress/<run_id> --run-id <run_id> --i-have-human-approval

Without --i-have-human-approval it refuses and exits with status 2 before touching the GPU. Each rung's size n is
projected as n^3 from the previous measured GEMM; the first from n = 8192, itself inside the 0.5-s guard. A progress
line precedes every launch, so the host runner can match a display flicker or a Display event to its rung.
--smoke checks only the refusal path and the sizing arithmetic and launches no long kernel.
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
from common import (
    Result,
    gemm_health,
    kernel_ok,
    parse_args,
    protocol_mode,
    run,
    time_cuda,
    wanted,
)
from gpu_gemm import cool_down, first_line, matmul, scratch_id

RUNGS_S = (0.5, 0.75, 1.0, 1.25, 1.5)
MAX_KERNEL_S = 1.5           # G10: never above 1.5 s
PAUSE_S = 20.0               # health-check pause after each rung
HEALTH_EVERY_S = 2.0
BASE_SIZES = (2048, 4096, 8192)
OVERRUN = 1.10               # stop the ladder if a rung ran more than 10 % over its projection
VRAM_MARGIN = 512 * 2**20    # keep this much VRAM free beside a rung's three n x n matrices
REFUSAL = ("G10 is gated (Section 3, rule 9e): it launches single GPU kernels of up to 1.5 s on the GPU that drives "
           "the Windows desktop, which may reset the display driver. Rerun with --i-have-human-approval only after "
           "S0 has the human's explicit OK.")


def add_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--i-have-human-approval", action="store_true", help="required: gate 9e was approved")
    parser.add_argument("--max-seconds", type=float, default=MAX_KERNEL_S,
                        help=f"highest rung to run (capped at {MAX_KERNEL_S} s)")


def ladder_size(target_s: float, ref_n: int, ref_s: float) -> tuple[int, float]:
    """Largest n (a multiple of 64) whose GEMM time, scaled as n^3 from a measured (ref_n, ref_s), stays <= target_s."""
    n = int(ref_n * (target_s / ref_s) ** (1 / 3)) // 64 * 64
    return n, ref_s * (n / ref_n) ** 3


def base_gemm(sizes: tuple[int, ...]) -> tuple[tuple[int, float], list[dict]]:
    """Time square FP32 GEMMs inside the 0.5-s guard; the largest measured one is the ladder's reference."""
    rows: list[dict] = []
    prev: tuple[int, float] | None = None
    for n in sizes:
        if prev is not None and not kernel_ok(prev[1], prev[0], n):
            rows.append({"n": n, "skipped": "kernel-duration guard"})
            break
        a, b = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
        seconds = time_cuda(matmul(a, b), warmup=2, seconds=0.5, repeats=3)["ms"]["median"] / 1e3
        del a, b
        torch.cuda.empty_cache()
        rows.append({"n": n, "seconds": seconds})
        prev = (n, seconds)
    if prev is None:
        raise RuntimeError("no reference GEMM could be measured")
    return prev, rows


def spot_check(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> float:
    """Largest error of four entries of C against FP64 dot products on the CPU, relative to |a_i| |b_j|."""
    n = a.shape[0]
    worst = 0.0
    for i, j in ((0, 0), (n - 1, n - 1), (n // 2, 7), (13, n // 3)):
        row, col = a[i].double().cpu(), b[:, j].double().cpu()
        worst = max(worst, abs(float(c[i, j]) - float(row @ col)) / float(row.norm() * col.norm()))
    return worst


def rung(n: int, target: float, projected: float) -> dict:
    """One single-GEMM rung, then PAUSE_S seconds of health checks (a tiny kernel every HEALTH_EVERY_S)."""
    gen = torch.Generator(device="cuda").manual_seed(2026)
    a = torch.randn(n, n, device="cuda", generator=gen)
    b = torch.randn(n, n, device="cuda", generator=gen)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    print(f"[G10] rung {target:.2f} s: launching one GEMM, n = {n}, projected {projected:.3f} s", flush=True)
    wall = time.perf_counter()
    begin.record()
    c = a @ b
    end.record()
    torch.cuda.synchronize()
    wall = time.perf_counter() - wall
    kernel_s = begin.elapsed_time(end) / 1e3
    spot = spot_check(a, b, c)
    del a, b, c
    torch.cuda.empty_cache()
    healthy, error, checks = True, None, 0
    start = time.perf_counter()
    while time.perf_counter() - start < PAUSE_S:
        time.sleep(HEALTH_EVERY_S)
        try:
            torch.ones(1, device="cuda").add_(1).item()
        except RuntimeError as exc:
            healthy, error = False, first_line(exc)
            break
        checks += 1
    print(f"[G10] rung {target:.2f} s: kernel {kernel_s:.3f} s, healthy={healthy}", flush=True)
    return {"target_s": target, "n": n, "projected_s": round(projected, 4), "kernel_s": round(kernel_s, 4),
            "wall_s": round(wall, 4), "spot_check_rel_error": spot, "health_checks": checks, "healthy": healthy,
            "health_error": error}


def g10(args: argparse.Namespace) -> None:
    limit = min(args.max_seconds, MAX_KERNEL_S)
    rungs = [t for t in RUNGS_S if t <= limit + 1e-9]
    params = {"rungs_s": rungs, "max_kernel_s": MAX_KERNEL_S, "pause_s": PAUSE_S, "health_every_s": HEALTH_EVERY_S,
              "base_sizes": BASE_SIZES, "overrun_stop": OVERRUN, "dtype": "float32"}
    with Result(args, "G10", "S2", params) as r:
        cool_down(args, r)
        r.metric("fp32_policy", protocol_mode(True))
        (ref_n, ref_s), base = base_gemm(BASE_SIZES)
        r.metric("base", base)
        results: list[dict] = []
        largest = None
        for target in rungs:
            n, projected = ladder_size(target, ref_n, ref_s)
            free, _total = torch.cuda.mem_get_info()
            if projected > MAX_KERNEL_S or 3 * n * n * 4 > free - VRAM_MARGIN:
                results.append({"target_s": target, "n": n, "projected_s": projected,
                                "skipped": "not enough free VRAM" if projected <= MAX_KERNEL_S else "above 1.5 s"})
                break
            try:
                row = rung(n, target, projected)
            except RuntimeError as exc:  # a driver reset during the rung surfaces here
                results.append({"target_s": target, "n": n, "error": first_line(exc)})
                break
            results.append(row)
            if not row["healthy"]:
                break
            largest = row["kernel_s"]
            if row["kernel_s"] > target * OVERRUN:
                r.note(f"Stopped after the {target} s rung: it ran {row['kernel_s']:.3f} s, over 110 % of target.")
                break
            ref_n, ref_s = n, row["kernel_s"]
        r.metric("rungs", results)
        r.metric("largest_safe_kernel_s", largest)
        try:
            r.metric("g03_short_after", gemm_health(scratch_id(args)))
        except RuntimeError as exc:
            r.error(f"G03-short after the ladder: {first_line(exc)}")
        r.note("The host runner checks Get-WinEvent (System log, provider Display) and the human watches for a "
               "flicker; either one caps the safe duration below the rung that caused it.")


def smoke_g10(args: argparse.Namespace) -> None:
    """Smoke: the refusal path (a real child without approval) and the sizing arithmetic; no long kernel runs."""
    with Result(args, "G10", "S2", {"smoke": "refusal path and sizing arithmetic only", "rungs_s": RUNGS_S}) as r:
        child = run([sys.executable, __file__, "--out", args.out, "--run-id", args.run_id], timeout_s=60)
        r.metric("refusal_child", {"returncode": child["returncode"], "stderr_tail": child["stderr_tail"][-300:]})
        r.check("refuses_without_approval",
                child["returncode"] == 2 and "--i-have-human-approval" in child["stderr_tail"], "==", True)
        (ref_n, ref_s), base = base_gemm((128, 256))
        plan = []
        for target in RUNGS_S:
            n, projected = ladder_size(target, ref_n, ref_s)
            plan.append({"target_s": target, "n": n, "projected_s": round(projected, 4),
                         "vram_gib": round(3 * n * n * 4 / 2**30, 2)})
        sizes = [p["n"] for p in plan]
        consistent = (sizes == sorted(set(sizes))
                      and all(0.9 * p["target_s"] <= p["projected_s"] <= p["target_s"] <= MAX_KERNEL_S for p in plan))
        r.metric("base", base)
        r.metric("plan_from_tiny_gemm_not_launched", plan)
        r.check("sizing_math_consistent", consistent, "==", True)


def main() -> int:
    args = parse_args("TDR probe (G10, gated)", add_flags)
    if not args.i_have_human_approval and not args.smoke:
        print(REFUSAL, file=sys.stderr, flush=True)
        return 2
    if wanted(args, "G10"):
        if args.smoke:
            smoke_g10(args)
        else:
            g10(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
