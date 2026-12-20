#!/usr/bin/env python3
"""S3 tests P06-P07: RAM ceiling and /dev/shm data loading (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S3).

    python scripts/stress/cpu_memory.py --out artifacts/stress/<run_id> [--smoke] [--tests P06,P07]
        [--max-gib 28] [--shm-gib 7] [--loader-seconds 120]

P06 (human gate 9c)  The parent spawns a child interpreter that touches numpy allocations cumulatively in steps of
     2, 4, ... 16, then 20, 24 and 28 GiB (--max-gib). The child raises its own oom_score_adj to 1000, so the
     kernel's OOM killer picks it first, and prints one JSON line per step. The parent records each step's time,
     `free -g`, the cgroup OOM counters and the child's exit code, and rewrites P06_progress.json after every step
     in case it is killed itself. Afterwards it runs the G03-short GPU health check. Exit -9 or 137 (OOM kill) is a
     clean pass if the parent survives; reaching the last step without an OOM is recorded as "no OOM up to N GiB"
     (RAM 20 GB + swap 16 GB). The host checks Docker (docker info, a fresh container, G03-short) afterwards.
P07  Fill /dev/shm to 7 GiB with one file, release it, then run a DataLoader (6 workers, persistent_workers=True,
     prefetch_factor=4, batches of 8 x 3 x 512 x 512 FP32) for 2 minutes with pin_memory False, then True.
     Records peak /dev/shm use and batches/s. Pass: no bus error or worker crash.

Smoke: P06 to 1 GiB in 0.5-GiB steps; P07 with 256 MiB and 10 s per mode (batch 2 instead of 8).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from common import Result, gemm_health, parse_args, wanted
from stresskit import (
    OOM_CODES,
    add_child_flag,
    cgroup_memory_events,
    memory_state,
    shm_used_bytes,
    short,
)

FULL_STEPS_GIB = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28]
MEMORY_ERROR_EXIT = 3        # the child's exit code when numpy raises MemoryError (a typed, clean failure)


def add_flags(parser) -> None:
    parser.add_argument("--max-gib", type=float, default=None, help="P06 ceiling in GiB (default 28; smoke 1)")
    parser.add_argument("--shm-gib", type=float, default=None, help="P07 /dev/shm fill in GiB (default 7; smoke 0.25)")
    parser.add_argument("--loader-seconds", type=float, default=None, help="P07 seconds per mode (default 120; smoke 10)")
    parser.add_argument("--steps", default="", help=argparse.SUPPRESS)   # P06 child only
    add_child_flag(parser)


# ---------------------------------------------------------------------------------------------------------------
# P06 RAM ceiling
# ---------------------------------------------------------------------------------------------------------------
def step_plan(max_gib: float, smoke: bool) -> list[float]:
    if smoke or max_gib <= 2:
        return [round(0.5 * i, 1) for i in range(1, int(max_gib / 0.5) + 1)]
    steps = [float(s) for s in FULL_STEPS_GIB if s <= max_gib]
    if not steps or steps[-1] < max_gib:
        steps.append(float(max_gib))
    return steps


def ram_child(steps: list[float]) -> int:
    """Child process: hold cumulative allocations of `steps` GiB, touching every page; one JSON line per step."""
    try:
        Path("/proc/self/oom_score_adj").write_text("1000", encoding="utf-8")   # be the OOM killer's first choice
        adjusted = True
    except OSError:
        adjusted = False
    print(json.dumps({"event": "start", "pid": os.getpid(), "oom_score_adj_1000": adjusted}), flush=True)
    blocks, held, t0 = [], 0.0, time.perf_counter()
    for target in steps:
        start = time.perf_counter()
        try:
            block = np.empty(int((target - held) * 2**30), dtype=np.uint8)
            block[::4096] = 1   # one write per 4 KiB page commits every page of the block
        except MemoryError as exc:
            print(json.dumps({"event": "memory_error", "gib_held": held, "message": short(exc)}), flush=True)
            return MEMORY_ERROR_EXIT
        blocks.append(block)
        held = target
        now = time.perf_counter()
        print(json.dumps({"event": "step", "gib": target, "step_s": round(now - start, 3),
                          "total_s": round(now - t0, 3)}), flush=True)
    print(json.dumps({"event": "done", "gib_held": held}), flush=True)
    return 0


def write_progress(path: Path, record: dict) -> None:
    """Atomic rewrite, so a killed parent still leaves a readable file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def p06(args) -> None:
    max_gib = args.max_gib if args.max_gib is not None else (1.0 if args.smoke else 28.0)
    steps = step_plan(max_gib, args.smoke)
    step_timeout = 60 if args.smoke else 300
    params = {"steps_gib": steps, "max_gib": max_gib, "step_timeout_s": step_timeout,
              "touch": "np.empty + one write per 4 KiB page", "child_oom_score_adj": 1000}
    with Result(args, "P06", "S3", params) as r:
        progress_path = Path(args.out) / "P06_progress.json"
        progress: dict = {"test_id": "P06", "run_id": args.run_id, "status": "running", "steps": [],
                          "before": memory_state() | {"cgroup_memory_events": cgroup_memory_events()}}
        write_progress(progress_path, progress)
        cmd = [sys.executable, "-u", __file__, "--out", args.out, "--run-id", args.run_id,
               "--child", "ram", "--steps", ",".join(str(s) for s in steps)]
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        lines: queue.Queue = queue.Queue()

        def reader() -> None:
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        stalled = False
        while True:
            try:
                line = lines.get(timeout=step_timeout)
            except queue.Empty:   # no progress line within the step timeout: stop the child (rule 10, no hang)
                stalled = True
                proc.kill()
                break
            if line is None:
                break
            try:
                event = json.loads(line)
            except ValueError:
                continue
            event["parent_t_s"] = round(time.perf_counter() - start, 2)
            event["memory"] = memory_state()
            progress["steps"].append(event)
            write_progress(progress_path, progress)
        code = proc.wait(timeout=120)
        stderr_tail = proc.stderr.read()[-2000:]
        reached = max([e["gib"] for e in progress["steps"] if e.get("event") == "step"], default=0.0)
        if code == 0:
            outcome = f"no OOM up to {reached:g} GiB"
        elif code in OOM_CODES:
            outcome = f"OOM kill (exit {code}) after {reached:g} GiB held"
        elif code == MEMORY_ERROR_EXIT:
            outcome = f"MemoryError (typed) after {reached:g} GiB held"
        else:
            outcome = f"unexpected exit {code}" + (" after a stall" if stalled else "")
        after = memory_state() | {"cgroup_memory_events": cgroup_memory_events()}
        progress.update(status="child_finished", child_exit_code=code, outcome=outcome, after=after)
        write_progress(progress_path, progress)

        r.metric("steps", progress["steps"])
        r.metric("child_exit_code", code)
        r.metric("child_stderr_tail", stderr_tail)
        r.metric("outcome", outcome)
        r.metric("usable_ceiling_gib", reached)
        r.metric("memory_before", progress["before"])
        r.metric("memory_after", after)
        r.note(outcome + ".")
        r.check("child_exit_clean", code in (0, MEMORY_ERROR_EXIT, *OOM_CODES) and not stalled, "==", True)
        r.check("parent_survived", True, "==", True)
        try:
            health = gemm_health(args.run_id)
        except (RuntimeError, AssertionError) as exc:   # CUDA unavailable or broken after the memory pressure
            health = {"error": short(exc), "matches_reference": False}
        r.metric("gemm_health_after", health)
        r.check("gpu_gemm_health_after", health.get("matches_reference"), "==", True)
        progress["status"] = "done"
        write_progress(progress_path, progress)


# ---------------------------------------------------------------------------------------------------------------
# P07 /dev/shm and the data-loading path
# ---------------------------------------------------------------------------------------------------------------
class ShmBatchDataset:
    """Map-style dataset of 3 x 512 x 512 FP32 items (about 3 MB); workers pass them through /dev/shm.

    torch is imported lazily throughout this module so that the P06 child holds numpy allocations only.
    """

    def __len__(self) -> int:
        return 10**7

    def __getitem__(self, index: int):
        import torch
        return torch.full((3, 512, 512), float(index % 251))


class ShmSampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak = shm_used_bytes()
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.peak = max(self.peak, shm_used_bytes())
            self._stop_event.wait(0.1)

    def stop(self) -> int:
        self._stop_event.set()
        self.join(timeout=2)
        return self.peak


def fill_shm(run_id: str, nbytes: int) -> dict:
    """Write one file of nbytes into /dev/shm, record usage, then delete it."""
    path = Path("/dev/shm") / f"stress_{run_id}_p07_fill.bin"
    stat = os.statvfs("/dev/shm")
    free = stat.f_bavail * stat.f_frsize
    if free < nbytes + 256 * 2**20:
        return {"skipped": f"only {free / 2**30:.2f} GiB free in /dev/shm"}
    chunk = b"\0" * (64 * 2**20)
    used_before = shm_used_bytes()
    start = time.perf_counter()
    try:
        with open(path, "wb") as fh:
            written = 0
            while written < nbytes:
                written += fh.write(chunk[: min(len(chunk), nbytes - written)])
        fill_s = time.perf_counter() - start
        used_full = shm_used_bytes()
    finally:
        path.unlink(missing_ok=True)
    return {"bytes": nbytes, "fill_s": round(fill_s, 2), "fill_gib_per_s": round(nbytes / 2**30 / fill_s, 2),
            "used_gib_before": round(used_before / 2**30, 3), "used_gib_full": round(used_full / 2**30, 3),
            "used_gib_after_release": round(shm_used_bytes() / 2**30, 3)}


def loader_run(seconds: float, batch: int, pin: bool) -> dict:
    import torch
    loader = torch.utils.data.DataLoader(ShmBatchDataset(), batch_size=batch, num_workers=6, persistent_workers=True,
                                         prefetch_factor=4, pin_memory=pin)
    sampler = ShmSampler()
    sampler.start()
    result: dict = {"pin_memory": pin, "batch": batch}
    try:
        start = time.perf_counter()
        batches = iter(loader)
        next(batches)
        result["first_batch_s"] = round(time.perf_counter() - start, 2)
        count, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            item = next(batches)
            count += 1
        elapsed = time.perf_counter() - t0
        result.update(batches=count, seconds=round(elapsed, 2), batches_per_s=round(count / elapsed, 2),
                      mb_per_s=round(count * item.numel() * 4 / 1e6 / elapsed, 1), pinned=bool(item.is_pinned()),
                      worker_crash=None)
    except RuntimeError as exc:   # "DataLoader worker (pid N) is killed by signal: Bus error" and similar
        result["worker_crash"] = short(exc)
    finally:
        del loader
        gc.collect()
        result["peak_shm_gib"] = round(sampler.stop() / 2**30, 3)
    return result


def p07(args) -> None:
    shm_gib = args.shm_gib if args.shm_gib is not None else (0.25 if args.smoke else 7.0)
    seconds = args.loader_seconds if args.loader_seconds is not None else (10.0 if args.smoke else 120.0)
    batch = 2 if args.smoke else 8
    import torch
    params = {"shm_fill_gib": shm_gib, "seconds_per_mode": seconds, "workers": 6, "persistent_workers": True,
              "prefetch_factor": 4, "batch_shape": [batch, 3, 512, 512], "dtype": "float32",
              "cuda_available": torch.cuda.is_available()}
    with Result(args, "P07", "S3", params) as r:
        stat = os.statvfs("/dev/shm")
        r.metric("shm_size_gib", round(stat.f_blocks * stat.f_frsize / 2**30, 2))
        fill = fill_shm(args.run_id, int(shm_gib * 2**30))
        r.metric("shm_fill", fill)
        r.check("shm_fill_completed_and_released",
                "skipped" not in fill and fill["used_gib_after_release"] <= fill["used_gib_before"] + 0.05, "==", True)
        runs = [loader_run(seconds, batch, pin) for pin in (False, True)]
        r.metric("dataloader", runs)
        for run in runs:
            r.check(f"no_worker_crash_pin_{run['pin_memory']}", run["worker_crash"] is None, "==", True)


def main() -> int:
    args = parse_args("S3 RAM-ceiling and /dev/shm tests P06-P07", add_flags)
    if args.child == "ram":
        return ram_child([float(s) for s in args.steps.split(",")])
    if wanted(args, "P06"):
        p06(args)
    if wanted(args, "P07"):
        p07(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
