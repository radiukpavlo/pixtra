#!/usr/bin/env python3
"""S3 test P08: all-core CPU soak (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S3; human gate 9b).

    python scripts/stress/cpu_soak.py --out artifacts/stress/<run_id> [--smoke] [--minutes 20] [--window-s 30]

Continuous FP64 GEMM (n = 4096) with 16 BLAS threads (threadpoolctl) for --minutes, reporting GFLOPS per window of
--window-s seconds and the CPU clock that /proc/cpuinfo reports. Pass: the last minute's GFLOPS are >= 90 % of the
first minute's. "No container restart" is checked on the host (the container runs to completion).

Smoke: 0.1 minutes, n = 1024, windows of one third of the run; the throughput criterion is not evaluated.
"""
from __future__ import annotations

import statistics
import time

import numpy as np
from common import Result, parse_args, wanted
from stresskit import perf_check
from threadpoolctl import threadpool_info, threadpool_limits

THREADS = 16
LAST_OVER_FIRST_MIN = 0.90


def add_flags(parser) -> None:
    parser.add_argument("--minutes", type=float, default=None, help="soak duration (default 20; smoke 0.1)")
    parser.add_argument("--window-s", type=float, default=30.0, help="reporting window in seconds (default 30)")


def cpu_mhz() -> float | None:
    """Mean 'cpu MHz' over /proc/cpuinfo (WSL 2 may report a constant nominal value)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            values = [float(line.split(":")[1]) for line in fh if line.startswith("cpu MHz")]
    except OSError:
        return None
    return round(statistics.fmean(values), 1) if values else None


def p08(args) -> None:
    minutes = args.minutes if args.minutes is not None else (0.1 if args.smoke else 20.0)
    total_s = minutes * 60
    window_s = min(args.window_s, total_s / 3)
    n = 1024 if args.smoke else 4096
    params = {"minutes": minutes, "window_s": window_s, "n": n, "dtype": "float64", "blas_threads": THREADS}
    with Result(args, "P08", "S3", params) as r:
        rng = np.random.default_rng(2030)
        a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
        c = np.empty((n, n))
        flops = 2.0 * n**3
        windows = []
        with threadpool_limits(limits=THREADS, user_api="blas"):
            r.metric("blas_threads_in_effect", [p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"])
            np.matmul(a, b, out=c)   # warm-up
            t_start = time.perf_counter()
            while time.perf_counter() - t_start < total_s:
                w_start, count = time.perf_counter(), 0
                while time.perf_counter() - w_start < window_s and time.perf_counter() - t_start < total_s:
                    np.matmul(a, b, out=c)
                    count += 1
                seconds = time.perf_counter() - w_start
                windows.append({"t_s": round(w_start - t_start, 1), "seconds": round(seconds, 2), "gemms": count,
                                "gflops": round(count * flops / seconds / 1e9, 2), "cpu_mhz": cpu_mhz()})
        r.metric("windows", windows)
        r.check("result_finite", bool(np.isfinite(c).all()), "==", True)
        # "a minute" is 60 s of windows, but never more than half of them (short or smoke runs)
        k = max(1, min(round(60 / window_s), len(windows) // 2))
        first = statistics.fmean(w["gflops"] for w in windows[:k])
        last = statistics.fmean(w["gflops"] for w in windows[-k:])
        r.metric("first_minute_gflops", round(first, 2))
        r.metric("last_minute_gflops", round(last, 2))
        r.metric("last_over_first", round(last / first, 3))
        perf_check(r, args, "last_minute_over_first_minute", round(last / first, 3), ">=", LAST_OVER_FIRST_MIN)


def main() -> int:
    args = parse_args("S3 CPU soak P08", add_flags)
    if wanted(args, "P08"):
        p08(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
