#!/usr/bin/env python3
"""Shared helpers for the execution-environment stress suite (docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0).

Every module writes one JSON result per test into --out, in the schema of the prompt's Section 5, and never
reads cohort data. Modules run as `python scripts/stress/<module>.py --out artifacts/stress/<run_id>`, which
puts this folder on sys.path, so `from common import ...` works.

Health check used after every fault test (G03-short):
    python scripts/stress/common.py --health --run-id <run_id>
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

# cuBLAS requires this before CUDA initialises whenever deterministic algorithms are enabled.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

REPO = Path("/workspace")
sys.path.insert(0, str(REPO / "scripts"))

KERNEL_GUARD_S = 0.5    # longest single GPU kernel any test may launch (Section 3, rule 5)
THERMAL_ABORT_C = 85    # abort GPU load at this temperature (rule 6)
COOLDOWN_C = 60         # cool down to this before the next GPU measurement (rule 6)
INSTALL_DIGEST = "f61706aea8fb19fe11e88e92eb824d4b1d8406e9ee1359c1ca0713d28f6168f0"  # verify.json, 2026-09-25


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_args(description: str, add: Callable[[argparse.ArgumentParser], None] | None = None) -> argparse.Namespace:
    """Common CLI: --out DIR [--smoke] [--tests ID,ID] [--run-id RID]; modules add their own flags via `add`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", required=True, help="result directory, e.g. artifacts/stress/<run_id>")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes; the whole module must finish within 60 s")
    parser.add_argument("--tests", default="", help="comma-separated test IDs to run (default: all in the module)")
    parser.add_argument("--run-id", default=os.environ.get("STRESS_RUN_ID", "adhoc"))
    if add is not None:
        add(parser)
    args = parser.parse_args()
    args.selected = {t.strip() for t in args.tests.split(",") if t.strip()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    return args


def wanted(args: argparse.Namespace, test_id: str) -> bool:
    return not args.selected or test_id in args.selected


def scratch(kind: str, run_id: str) -> Path:
    """Per-run scratch folder (rule 4): kind is 'data', 'cache', 'archive' or 'artifacts'."""
    roots = {"data": "/workspace/data/stress", "cache": "/cache/stress",
             "archive": "/archive/stress", "artifacts": "/workspace/artifacts/stress"}
    path = Path(roots[kind]) / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


@functools.cache
def git_state() -> dict:
    """Commit and dirty state of /workspace, cached per process.

    `--no-optional-locks` keeps `git status` from refreshing .git/index from inside the container (rule 4; env §13).
    """
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    status = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "status", "--porcelain"],
                            capture_output=True, text=True, check=False)
    return {"commit": head.stdout.strip() or None, "dirty": bool(status.stdout.strip()),
            "error": (head.stderr or status.stderr).strip() or None}


def image_id() -> str | None:
    """The host records the image identifier in host_facts.json (env Appendix H); the container cannot query Docker."""
    try:
        with open("/archive/environment/host_facts.json", encoding="utf-8-sig") as fh:
            return json.load(fh).get("image_id")
    except (OSError, ValueError):
        return None


def median_iqr(values: list[float]) -> dict:
    values = sorted(float(v) for v in values)
    if not values:
        return {"n": 0}
    if len(values) == 1:
        return {"n": 1, "median": values[0], "q1": values[0], "q3": values[0], "iqr": 0.0}
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return {"n": len(values), "median": statistics.median(values), "q1": q1, "q3": q3, "iqr": q3 - q1}


def gpu_telemetry() -> dict:
    """One NVML sample; WSL 2 leaves some queries unsupported, which are recorded rather than raised."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception as exc:  # noqa: BLE001 - NVML may be absent or partial in a container
        return {"error": f"{type(exc).__name__}: {exc}"}
    probes = {
        "temp_c": lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
        "sm_clock_mhz": lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
        "power_w": lambda: pynvml.nvmlDeviceGetPowerUsage(handle) / 1000,
        "mem_used_mib": lambda: pynvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
    }
    sample: dict[str, Any] = {}
    for key, probe in probes.items():
        try:
            sample[key] = round(float(probe()), 1)
        except pynvml.NVMLError as exc:
            sample[key] = f"unsupported: {exc}"
    return sample


class TelemetrySampler(threading.Thread):
    """Background NVML sampler; sets `too_hot` at THERMAL_ABORT_C so GPU loops can stop themselves."""

    def __init__(self, interval_s: float = 5.0) -> None:
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self.too_hot = threading.Event()
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            sample = gpu_telemetry() | {"t": round(time.time(), 1)}
            self.samples.append(sample)
            temp = sample.get("temp_c")
            if isinstance(temp, float) and temp >= THERMAL_ABORT_C:
                self.too_hot.set()
            self._stop_event.wait(self.interval_s)

    def stop(self) -> list[dict]:
        self._stop_event.set()
        self.join(timeout=self.interval_s + 5)
        return self.samples

    def max_temp(self) -> float | None:
        temps = [s["temp_c"] for s in self.samples if isinstance(s.get("temp_c"), float)]
        return max(temps) if temps else None


def wait_cool(limit_c: float = COOLDOWN_C, timeout_s: float = 600) -> float | None:
    """Wait until the GPU is at or below limit_c; returns the last temperature, or None if NVML cannot read it."""
    deadline = time.time() + timeout_s
    while True:
        temp = gpu_telemetry().get("temp_c")
        if not isinstance(temp, float) or temp <= limit_c or time.time() > deadline:
            return temp if isinstance(temp, float) else None
        time.sleep(10)


def kernel_ok(prev_seconds: float, prev_size: float, size: float, power: float = 3.0) -> bool:
    """Kernel-duration guard: project a single kernel's time from the next-smaller size (rule 5)."""
    return prev_seconds * (size / prev_size) ** power <= KERNEL_GUARD_S


def time_cuda(fn: Callable[[], Any], warmup: int = 3, seconds: float = 1.0, repeats: int = 5,
              max_iters: int = 500) -> dict:
    """Median milliseconds per call over `repeats` CUDA-event-timed windows of about `seconds` each."""
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    single = time.perf_counter() - start
    iters = max(1, min(max_iters, int(seconds / max(single, 1e-6))))
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(begin.elapsed_time(end) / iters)
    return {"single_call_s": single, "iters": iters, "ms": median_iqr(samples)}


def time_cpu(fn: Callable[[], Any], warmup: int = 1, repeats: int = 3) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return {"s": median_iqr(samples)}


def protocol_mode(deterministic: bool = True) -> str:
    """The protocol's settings (rule 8); deterministic=False is for labelled comparisons only."""
    import torch
    from verify_environment import force_ieee_fp32
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    return force_ieee_fp32()


def gemm_health(run_id: str) -> dict:
    """G03-short: a seeded FP32 2048^3 GEMM whose SHA-256 must match the run's stored reference."""
    import torch
    gen = torch.Generator().manual_seed(2026)
    a = torch.randn(2048, 2048, generator=gen).cuda()
    b = torch.randn(2048, 2048, generator=gen).cuda()
    c = a @ b
    torch.cuda.synchronize()
    digest = hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest()
    ref = scratch("cache", run_id) / "g03_reference.sha256"
    created = not ref.exists()
    if created:
        ref.write_text(digest + "\n", encoding="utf-8")
    matches = ref.read_text(encoding="utf-8").strip() == digest
    return {"digest": digest, "matches_reference": matches, "reference_created": created}


def sha256_file(path: Path, chunk: int = 16 * 2**20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def run(cmd: list[str], timeout_s: float, env: dict | None = None) -> dict:
    """Run a child process under a timeout (rule 10); returns code, timing and the tails of both streams."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                              env=None if env is None else os.environ | env, check=False)
        code, out, err, timed_out = proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        code, timed_out = None, True
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    return {"cmd": " ".join(cmd), "returncode": code, "timed_out": timed_out,
            "seconds": round(time.perf_counter() - start, 2), "stdout_tail": out[-2000:], "stderr_tail": err[-2000:]}


def synthetic_radiograph(size: int, seed: int, bits: int = 16) -> tuple[Any, list[list[int]], int]:
    """A synthetic chest-radiograph-like image: two darker lung fields, noise and, for label 1, 1-2 opacity blobs.

    Returns (uint16 or uint8 array, boxes as [x0, y0, x1, y1], label). Purely synthetic; no cohort data.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = 0.55 + 0.08 * np.sin(3.1 * xx) + rng.normal(0.0, 0.02, (size, size)).astype(np.float32)
    for cx in (0.32, 0.68):
        lung = ((xx - cx) / 0.16) ** 2 + ((yy - 0.5) / 0.3) ** 2 <= 1.0
        img[lung] -= 0.25
    label = int(rng.random() < 0.5)
    boxes: list[list[int]] = []
    for _ in range(int(rng.integers(1, 3)) if label else 0):
        cx, cy, r = rng.uniform(0.25, 0.75), rng.uniform(0.3, 0.7), rng.uniform(0.04, 0.09)
        img += 0.3 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        boxes.append([int((cx - 2 * r) * size), int((cy - 2 * r) * size), int((cx + 2 * r) * size), int((cy + 2 * r) * size)])
    scale = 2**bits - 1
    arr = (np.clip(img, 0.0, 1.0) * scale).astype(np.uint16 if bits > 8 else np.uint8)
    return arr, boxes, label


class Result:
    """One test's JSON record (prompt Section 5). As a context manager, an exception becomes an error entry.

    Verdict rules: FAIL if any criterion fails; PASS if criteria exist and all pass; FINDING if only metrics
    were recorded; NE (not estimable) if nothing was measured. An explicit `verdict=` in finish() wins.
    """

    def __init__(self, args: argparse.Namespace, test_id: str, agent: str, params: dict | None = None) -> None:
        self.path = Path(args.out) / f"{test_id}.json"
        git = git_state()
        self.data: dict[str, Any] = {
            "test_id": test_id, "agent": agent, "run_id": args.run_id, "smoke": bool(args.smoke),
            "started_utc": utc_now(), "finished_utc": None,
            "git_commit": git.get("commit"), "git_dirty": git.get("dirty"), "image_id": image_id(),
            "host": {"telemetry_start": gpu_telemetry()}, "params": params or {}, "metrics": {},
            "criteria": {}, "verdict": None, "errors": [], "notes": "",
        }
        self._written = False

    def metric(self, key: str, value: Any) -> Any:
        self.data["metrics"][key] = value
        return value

    def check(self, name: str, value: Any, op: str, threshold: Any) -> bool:
        ops = {">=": lambda v, t: v >= t, "<=": lambda v, t: v <= t, "==": lambda v, t: v == t,
               ">": lambda v, t: v > t, "<": lambda v, t: v < t}
        try:
            passed = bool(ops[op](value, threshold))
        except TypeError:
            passed = False
        self.data["criteria"][name] = {"value": value, "op": op, "threshold": threshold, "pass": passed}
        return passed

    def note(self, text: str) -> None:
        self.data["notes"] = (self.data["notes"] + " " + text).strip()

    def error(self, text: str) -> None:
        self.data["errors"].append(text)

    def finish(self, verdict: str | None = None) -> dict:
        criteria = self.data["criteria"].values()
        if verdict is None:
            if any(not c["pass"] for c in criteria):
                verdict = "FAIL"
            elif criteria:
                verdict = "PASS"
            elif self.data["metrics"]:
                verdict = "FINDING"
            else:
                verdict = "NE"
        self.data["verdict"] = verdict
        self.data["finished_utc"] = utc_now()
        self.data["host"]["telemetry_end"] = gpu_telemetry()
        with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(self.data, indent=1, default=str) + "\n")
        self._written = True
        print(f"[{self.data['test_id']}] {verdict} -> {self.path}", flush=True)
        return self.data

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None and not issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            self.error(f"{exc_type.__name__}: {exc}")
        if not self._written:
            if exc_type is None:
                self.finish()
            else:  # an unexpected exception leaves the test incomplete unless a criterion already failed
                failed = any(not c["pass"] for c in self.data["criteria"].values())
                self.finish("FAIL" if failed else "NE")
        return exc_type is not None and not issubclass(exc_type, (KeyboardInterrupt, SystemExit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="G03-short GPU health check")
    parser.add_argument("--health", action="store_true")
    parser.add_argument("--run-id", default=os.environ.get("STRESS_RUN_ID", "adhoc"))
    ns = parser.parse_args()
    if ns.health:
        report = gemm_health(ns.run_id)
        print(json.dumps(report))
        raise SystemExit(0 if report["matches_reference"] else 1)
