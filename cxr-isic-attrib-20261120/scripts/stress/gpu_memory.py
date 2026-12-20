#!/usr/bin/env python3
"""VRAM ceiling, out-of-memory recovery, transfer bandwidth and pinned memory (stress suite G05, G06).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, rows G05-G06; the thresholds are 90 % of Appendix A.

    docker compose run --rm cxr python scripts/stress/gpu_memory.py --out artifacts/stress/<run_id> --run-id <run_id>

G05 ramps 256-MiB blocks to torch.cuda.OutOfMemoryError, first in a child process with
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and then in this process (so each ramp shares the GPU with exactly
one CUDA context), re-allocates the same amount, runs G03-short, and records deterministic ResNet-50 training memory
at microbatch 4, 8, 12 and 16. G06 times pageable and pinned host-device copies and device-device copies, then ramps
pinned host allocations of 1, 2, 4 and 8 GiB to the first failure. --smoke uses tiny allocations and no ceilings.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
import torchvision
from common import (
    Result,
    gemm_health,
    kernel_ok,
    median_iqr,
    parse_args,
    protocol_mode,
    run,
    wanted,
)
from gpu_gemm import cool_down, first_line, kernel_profile, last_json, scratch_id

BLOCK_MIB = 256
CAP_FACTOR = 1.25  # stop a ramp at 1.25 x the dedicated VRAM: beyond it the Windows driver's system-memory fallback
MICROBATCHES = (4, 8, 12, 16)
IMAGE_PX = 512
TRANSFER_MIB = (64, 256, 1024)
PINNED_STEPS_MIB = (1024, 2048, 4096, 8192)
PINNED_H2D_MIN_GIB_S = 5.5  # 90 % of Appendix A (6.15 GiB/s pinned host-to-device at 256 MiB)
D2D_MIN_GIB_S = 195.0       # 90 % of Appendix A (217.9 GiB/s; read plus write bytes, as the probe counted them)
CRITERIA_MIB = 256          # Appendix A measured its transfers at 256 MiB
REPEATS = 5
ENV_4_4 = "env §4.4 projected 10-14 GB at microbatch 16; Appendix A measured 3.75 GiB allocated at microbatch 8"
SMOKE = {"block_mib": 16, "max_blocks": 2, "microbatches": (1, 2), "image_px": 64, "transfer_mib": (1, 4),
         "pinned_steps_mib": (16,), "repeats": 3}


def add_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--child-ceiling", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--block-mib", type=int, default=BLOCK_MIB, help=argparse.SUPPRESS)
    parser.add_argument("--max-blocks", type=int, default=0, help=argparse.SUPPRESS)


# ---- G05: VRAM ceiling and out-of-memory recovery ----

def fill_blocks(count: int, block_mib: int) -> tuple[list[torch.Tensor], str | None]:
    """Allocate and touch up to `count` blocks; stop at the first CUDA error, returned as text."""
    blocks: list[torch.Tensor] = []
    try:
        for _ in range(count):
            blocks.append(torch.empty(block_mib * 2**18, device="cuda").fill_(1.0))  # 2**18 float32 = 1 MiB
        torch.cuda.synchronize()
    except RuntimeError as exc:  # torch.cuda.OutOfMemoryError is the clean outcome; anything else is recorded
        return blocks, first_line(exc)
    return blocks, None


def ceiling(block_mib: int, max_blocks: int) -> dict:
    """Ramp blocks to the first out-of-memory error (or the cap), then free everything."""
    free, total = torch.cuda.mem_get_info()
    cap = max_blocks or int(CAP_FACTOR * total / (block_mib * 2**20))
    start = time.perf_counter()
    blocks, error = fill_blocks(cap, block_mib)
    count = len(blocks)
    reserved = torch.cuda.memory_reserved()
    del blocks
    torch.cuda.empty_cache()
    return {"alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "block_mib": block_mib, "cap_blocks": cap,
            "blocks": count, "allocated_gib": round(count * block_mib / 1024, 3),
            "reserved_gib_at_stop": round(reserved / 2**30, 3), "device_total_gib": round(total / 2**30, 3),
            "free_gib_at_start": round(free / 2**30, 3),
            # in use before the ramp: the desktop, other processes and this process's own CUDA context
            "in_use_gib_at_start": round((total - free) / 2**30, 3),
            "device_in_use_gib_at_stop": round((total - free) / 2**30 + count * block_mib / 1024, 3),
            "stop": error or "cap reached", "seconds": round(time.perf_counter() - start, 2)}


def oversize_request() -> dict:
    """One 1-TiB request: it must raise OutOfMemoryError at once, allocating nothing."""
    try:
        torch.empty(2**40, dtype=torch.uint8, device="cuda")
    except RuntimeError as exc:
        return {"bytes": 2**40, "error": first_line(exc)}
    return {"bytes": 2**40, "error": None}


def resnet_memory(microbatches: tuple[int, ...], size: int, rid: str) -> dict:
    """Peak allocated and reserved memory of deterministic ResNet-50 training steps per microbatch.

    Larger microbatches run only if the longest kernel of a profiled step at the smallest one, scaled linearly with
    the batch, stays inside the kernel-duration guard. The ramp stops at the first out-of-memory error, which must be
    a clean OutOfMemoryError followed by a passing G03-short (run after the model is released).
    """
    result = microbatch_ramp(microbatches, size)
    gc.collect()
    torch.cuda.empty_cache()
    health = gemm_health(rid) if result["oom"] else None
    return result | {"g03_short_after_oom": health,
                     "oom_clean": result["oom_clean"] and (health is None or health["matches_reference"])}


def microbatch_ramp(microbatches: tuple[int, ...], size: int) -> dict:
    """The training-step ramp of resnet_memory(); the model and optimizer go out of scope on return."""
    protocol_mode(True)
    model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step(mb: int) -> None:
        x = torch.rand(mb, 3, size, size, device="cuda")
        y = torch.zeros(mb, 4, device="cuda")
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()

    base = microbatches[0]
    step(base)  # creates the optimizer state before anything is measured
    stats, _ = kernel_profile(lambda: step(base), top=5)
    longest = stats["max_kernel_s"]
    rows: list[dict] = []
    oom, clean = False, True
    for mb in microbatches:
        if longest is None or not kernel_ok(longest, base, mb, power=1.0):
            rows.append({"microbatch": mb, "skipped": "kernel-duration guard" if longest else "no kernel records"})
            break
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            step(mb)
            step(mb)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            oom, clean = True, isinstance(exc, torch.cuda.OutOfMemoryError)
            rows.append({"microbatch": mb, "error": first_line(exc),
                         "peak_allocated_gib_at_failure": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                         "peak_reserved_gib_at_failure": round(torch.cuda.max_memory_reserved() / 2**30, 3)})
            break
        seconds = (time.perf_counter() - start) / 2
        rows.append({"microbatch": mb, "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                     "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                     "step_s": round(seconds, 3), "img_s": round(mb / seconds, 2)})
    opt.zero_grad(set_to_none=True)
    return {"image_px": size, "rows": rows, "base_microbatch": base, "longest_kernel_ms_at_base":
            None if longest is None else round(longest * 1e3, 3), "top_kernels_at_base": stats["kernels"],
            "oom": oom, "oom_clean": clean}


def g05(args: argparse.Namespace) -> None:
    smoke = args.smoke
    block_mib = SMOKE["block_mib"] if smoke else BLOCK_MIB
    max_blocks = SMOKE["max_blocks"] if smoke else 0
    microbatches = SMOKE["microbatches"] if smoke else MICROBATCHES
    size = SMOKE["image_px"] if smoke else IMAGE_PX
    rid = scratch_id(args)
    params = {"block_mib": block_mib, "cap": f"{CAP_FACTOR} x dedicated VRAM" if not max_blocks else max_blocks,
              "microbatches": microbatches, "image_px": size, "mode": "protocol (deterministic, IEEE FP32)"}
    with Result(args, "G05", "S2", params) as r:
        cool_down(args, r)
        if smoke:
            r.note("Ceiling skipped in smoke: two tiny blocks per ramp, no ramp to out-of-memory.")
        cmd = [sys.executable, __file__, "--out", args.out, "--run-id", args.run_id, "--child-ceiling",
               "--block-mib", str(block_mib), "--max-blocks", str(max_blocks)]
        child = run(cmd, timeout_s=300, env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        expandable = last_json(child["stdout_tail"]) | {"returncode": child["returncode"],
                                                        "timed_out": child["timed_out"],
                                                        "stderr_tail": child["stderr_tail"][-300:]}
        r.metric("ceiling_expandable_segments", expandable)
        default = r.metric("ceiling_default", ceiling(block_mib, max_blocks))
        blocks, error = fill_blocks(default["blocks"], block_mib)
        realloc = r.metric("reallocation", {"requested": default["blocks"], "allocated": len(blocks), "error": error})
        del blocks
        torch.cuda.empty_cache()
        after_ramp = r.metric("g03_short_after_ramp", gemm_health(rid))
        oversize = r.metric("oversize_request", oversize_request())
        after_oversize = r.metric("g03_short_after_oversize", gemm_health(rid))
        resnet = r.metric("resnet50_training_memory", resnet_memory(microbatches, size, rid))
        r.metric("env_4_4_reference", ENV_4_4)
        if not smoke:
            if default["stop"] == "cap reached":
                r.note("The ramp reached 1.25 x the dedicated VRAM without an OOM: the driver's system-memory "
                       "fallback is suspected, so the ramp criterion is not applied.")
            else:
                r.check("ramp_stops_with_OutOfMemoryError", default["stop"].startswith("OutOfMemoryError"), "==", True)
        r.check("reallocation_complete", realloc["allocated"] == realloc["requested"] and error is None, "==", True)
        r.check("g03_short_after_ramp", after_ramp["matches_reference"], "==", True)
        r.check("oversize_request_OutOfMemoryError", str(oversize["error"]).startswith("OutOfMemoryError"), "==", True)
        r.check("g03_short_after_oversize", after_oversize["matches_reference"], "==", True)
        r.check("resnet_oom_clean", resnet["oom_clean"], "==", True)


# ---- G06: transfer bandwidth and pinned memory ----

def empty_host_cache() -> None:
    """Release cached pinned blocks; PyTorch's host allocator otherwise keeps freed pinned memory (no public API)."""
    release = getattr(torch._C, "_host_emptyCache", None)
    if release is not None:
        release()


def copier(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> Callable[[], torch.Tensor]:
    return lambda: dst.copy_(src, non_blocking=non_blocking)


def rate(fn: Callable[[], torch.Tensor], nbytes: int, iters: int, repeats: int) -> dict:
    """GiB/s over `repeats` groups of `iters` copies, timed on the wall clock with synchronisation (as Appendix A)."""
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        samples.append(iters * nbytes / 2**30 / (time.perf_counter() - start))
    return {key: round(value, 3) if isinstance(value, float) else value for key, value in median_iqr(samples).items()}


def transfers(mib: int, repeats: int) -> dict:
    """Pageable and pinned host-device copies in both directions, and a device-device copy, of `mib` MiB."""
    nbytes = mib * 2**20
    device = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    device2 = torch.empty_like(device)
    pageable = torch.ones(nbytes, dtype=torch.uint8)  # touched, so page faults stay out of the timing
    row = {"mib": mib, "h2d_pageable": rate(copier(device, pageable), nbytes, 5, repeats),
           "d2h_pageable": rate(copier(pageable, device), nbytes, 5, repeats),
           "d2d_read_plus_write": rate(copier(device2, device), 2 * nbytes, 20, repeats)}
    try:
        pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True).fill_(1)
        row["h2d_pinned"] = rate(copier(device, pinned, True), nbytes, 5, repeats)
        row["d2h_pinned"] = rate(copier(pinned, device, True), nbytes, 5, repeats)
        del pinned
    except RuntimeError as exc:
        row["pinned_error"] = first_line(exc)
    del device, device2, pageable
    torch.cuda.empty_cache()
    empty_host_cache()
    return row


def pinned_ceiling(steps_mib: tuple[int, ...]) -> dict:
    """Pinned host allocations of increasing size, each freed (and uncached) before the next; stops at the first failure."""
    rows, largest = [], 0
    for mib in steps_mib:
        start = time.perf_counter()
        try:
            block = torch.empty(mib * 2**20, dtype=torch.uint8, pin_memory=True)
            pinned = block.is_pinned()
            del block
        except RuntimeError as exc:
            rows.append({"mib": mib, "ok": False, "error": first_line(exc)})
            break
        finally:
            empty_host_cache()
        rows.append({"mib": mib, "ok": pinned, "alloc_s": round(time.perf_counter() - start, 3)})
        if not pinned:
            break
        largest = mib
    return {"steps": rows, "largest_pinned_mib": largest}


def g06(args: argparse.Namespace) -> None:
    smoke = args.smoke
    sizes = SMOKE["transfer_mib"] if smoke else TRANSFER_MIB
    steps = SMOKE["pinned_steps_mib"] if smoke else PINNED_STEPS_MIB
    repeats = SMOKE["repeats"] if smoke else REPEATS
    params = {"transfer_mib": sizes, "pinned_steps_mib": steps, "repeats": repeats, "iters_h2d_d2h": 5,
              "iters_d2d": 20, "d2d_bytes": "read plus write (2 x size), as Appendix A"}
    with Result(args, "G06", "S2", params) as r:
        cool_down(args, r)
        if smoke:
            r.note("Ceiling skipped in smoke: one 16-MiB pinned block only; transfers at 1 and 4 MiB.")
        rows = r.metric("transfers_gib_s", [transfers(mib, repeats) for mib in sizes])
        pinned = r.metric("pinned_ceiling", pinned_ceiling(steps))
        r.metric("pin_memory_decision_input", f"largest pinned block {pinned['largest_pinned_mib']} MiB")
        at = next((row for row in rows if row["mib"] == CRITERIA_MIB), None)
        if at is None:
            r.note(f"No {CRITERIA_MIB}-MiB transfer in this run, so the Appendix A thresholds are not applied.")
            return
        r.check("pinned_h2d_256mib_gib_s", at.get("h2d_pinned", {}).get("median"), ">=", PINNED_H2D_MIN_GIB_S)
        r.check("d2d_256mib_gib_s", at["d2d_read_plus_write"]["median"], ">=", D2D_MIN_GIB_S)


def main() -> int:
    args = parse_args("VRAM ceiling, OOM recovery, transfers and pinned memory (G05, G06)", add_flags)
    if args.child_ceiling:  # G05's expandable_segments ramp, in a process of its own
        print(json.dumps(ceiling(args.block_mib, args.max_blocks)), flush=True)
        return 0
    if wanted(args, "G05"):
        g05(args)
    if wanted(args, "G06"):
        g06(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
