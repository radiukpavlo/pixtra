#!/usr/bin/env python3
"""GPU thermal soak (stress suite G04, human gate 9b).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, row G04: continuous FP32 n = 4096 GEMM for 20 minutes with
TFLOPS per 10-s window, then a 5-minute cool-down curve. The host runner samples nvidia-smi every 5 s in parallel
(Section 3, rule 6); this module prints one progress line per window for it and stops itself at 85 °C.

    docker compose run --rm cxr python scripts/stress/gpu_soak.py --out artifacts/stress/<run_id> --run-id <run_id>

Pass: the last minute reaches >= 90 % of the first minute's TFLOPS, the maximum temperature stays below 85 °C, no
CUDA error (driver reset) occurs, and the product is bitwise unchanged at the end. Throttle reasons are recorded per
window. --smoke soaks n = 1024 for 0.2 minutes in 2-s windows and skips the cool-down curve.
"""
from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable

import torch
from common import (
    THERMAL_ABORT_C,
    Result,
    TelemetrySampler,
    gpu_telemetry,
    kernel_ok,
    parse_args,
    protocol_mode,
    wanted,
)
from gpu_gemm import cool_down, first_line, matmul, single_seconds

SOAK_N = 4096
SOAK_MINUTES = 20.0
WINDOW_S = 10.0
COOLDOWN_CURVE_S = 300.0
COOLDOWN_STEP_S = 10.0
TELEMETRY_S = 5.0            # rule 6 sampling interval
LAST_MINUTE_MIN_RATIO = 0.90  # G04 pass: the last minute reaches 90 % of the first minute's TFLOPS
CHUNK = 10                   # GEMMs queued between synchronisations (about 0.2 s at n = 4096)
SMOKE = {"n": 1024, "window_s": 2.0, "minutes": 0.2}
# NVML clock-event ("throttle") reason bits, from nvml.h.
THROTTLE_BITS = {0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
                 0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
                 0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting"}


def add_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--minutes", type=float, default=None,
                        help=f"soak length in minutes (default {SOAK_MINUTES:g}; {SMOKE['minutes']} with --smoke)")


def throttle_reasons() -> list[str] | str:
    """Active clock-event (throttle) reasons from NVML, decoded; WSL may leave the query unsupported."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        query = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
        mask = int((query or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons)(handle))
    except Exception as exc:  # noqa: BLE001 - NVML may be absent or partial in a container
        return f"unsupported: {type(exc).__name__}: {exc}"
    return [name for bit, name in THROTTLE_BITS.items() if mask & bit] or ["none"]


def soak_window(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, window_s: float, start: float,
                sampler: TelemetrySampler) -> dict:
    """GEMMs for about window_s seconds, synchronising every CHUNK launches; the window's TFLOPS and telemetry."""
    w0 = time.perf_counter()
    gemms = 0
    while time.perf_counter() - w0 < window_s:
        for _ in range(CHUNK):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()
        gemms += CHUNK
    w1 = time.perf_counter()
    last = sampler.samples[-1] if sampler.samples else {}
    return {"t0_s": round(w0 - start, 2), "t1_s": round(w1 - start, 2), "gemms": gemms,
            "tflops": round(gemms * 2.0 * a.shape[0] ** 3 / (w1 - w0) / 1e12, 4), "temp_c": last.get("temp_c"),
            "sm_clock_mhz": last.get("sm_clock_mhz"), "power_w": last.get("power_w"), "throttle": throttle_reasons()}


def phase_median(windows: list[dict], keep: Callable[[float], bool]) -> float | None:
    """Median TFLOPS of the windows whose midpoint satisfies `keep`."""
    values = [w["tflops"] for w in windows if keep((w["t0_s"] + w["t1_s"]) / 2)]
    return statistics.median(values) if values else None


def cooldown_curve() -> list[dict]:
    """Temperature, SM clock and power every COOLDOWN_STEP_S for COOLDOWN_CURVE_S after the load stops."""
    curve = []
    start = time.perf_counter()
    while (elapsed := time.perf_counter() - start) <= COOLDOWN_CURVE_S:
        sample = {"t_s": round(elapsed, 1)} | gpu_telemetry()
        curve.append(sample)
        print(f"[G04] cool-down {elapsed:5.0f} s  {sample.get('temp_c')} C  {sample.get('sm_clock_mhz')} MHz",
              flush=True)
        time.sleep(COOLDOWN_STEP_S)
    return curve


def g04(args: argparse.Namespace) -> None:
    smoke = args.smoke
    minutes = args.minutes if args.minutes is not None else (SMOKE["minutes"] if smoke else SOAK_MINUTES)
    n = SMOKE["n"] if smoke else SOAK_N
    window_s = SMOKE["window_s"] if smoke else WINDOW_S
    params = {"minutes": minutes, "n": n, "dtype": "float32", "window_s": window_s, "chunk": CHUNK,
              "telemetry_interval_s": TELEMETRY_S, "cooldown_curve_s": 0 if smoke else COOLDOWN_CURVE_S,
              "last_minute_min_ratio": LAST_MINUTE_MIN_RATIO}
    with Result(args, "G04", "S2", params) as r:
        cool_down(args, r)
        r.metric("fp32_policy", protocol_mode(True))
        gen = torch.Generator(device="cuda").manual_seed(2026)
        a = torch.randn(n, n, device="cuda", generator=gen)
        b = torch.randn(n, n, device="cuda", generator=gen)
        half = n // 2
        half_s = single_seconds(matmul(a[:half, :half].contiguous(), b[:half, :half].contiguous()))
        if not kernel_ok(half_s, half, n):
            r.error(f"kernel-duration guard: n = {n} projected at {half_s * 8:.3f} s from n = {half}")
            r.finish("NE")
            return
        reference = a @ b
        out = torch.empty_like(reference)
        windows: list[dict] = []
        cuda_error, stop_reason, unchanged = None, "completed", None
        sampler = TelemetrySampler(TELEMETRY_S)
        sampler.start()
        start = time.perf_counter()
        try:
            while time.perf_counter() - start < minutes * 60:
                if sampler.too_hot.is_set():
                    stop_reason = f"thermal abort at {THERMAL_ABORT_C} C"
                    break
                w = soak_window(a, b, out, window_s, start, sampler)
                windows.append(w)
                print(f"[G04] {w['t1_s']:7.1f} s  window {len(windows):3d}  {w['tflops']:6.3f} TFLOPS  "
                      f"{w['temp_c']} C  {w['sm_clock_mhz']} MHz  {w['power_w']} W  {w['throttle']}", flush=True)
            unchanged = bool(torch.equal(out, reference))
        except RuntimeError as exc:  # a driver reset surfaces as a CUDA error
            cuda_error, stop_reason = first_line(exc), "cuda error"
        finally:
            samples = sampler.stop()
        del a, b, out, reference
        torch.cuda.empty_cache()
        if smoke:
            r.note("Smoke: the cool-down curve is skipped.")
        else:
            r.metric("cooldown_curve", cooldown_curve())

        end = windows[-1]["t1_s"] if windows else 0.0
        span = min(60.0, end / 3)  # one minute; a third of the run for shorter (smoke) soaks
        first = phase_median(windows, lambda mid: mid <= span)
        last = phase_median(windows, lambda mid: mid >= end - span)
        ratio = round(last / first, 4) if first and last else None
        temps = [s["temp_c"] for s in samples if isinstance(s.get("temp_c"), float)]
        max_temp = max(temps) if temps else None
        reasons = sorted({x for w in windows if isinstance(w["throttle"], list) for x in w["throttle"]})
        r.metric("stop_reason", stop_reason)
        r.metric("soak_s", end)
        r.metric("windows", windows)
        r.metric("first_minute_tflops", first)
        r.metric("last_minute_tflops", last)
        r.metric("phase_span_s", span)
        r.metric("max_temp_c", max_temp)
        r.metric("throttle_reasons_seen", reasons)
        r.metric("telemetry", samples)
        r.check("last_minute_over_first_minute", ratio, ">=", LAST_MINUTE_MIN_RATIO)
        if max_temp is None:
            r.note("NVML gave no temperature inside the container; use the host nvidia-smi log for the thermal criterion.")
        else:
            r.check("max_temp_c", max_temp, "<", THERMAL_ABORT_C)
        r.check("no_cuda_error", cuda_error is None, "==", True)
        if cuda_error:
            r.error(cuda_error)
        r.check("result_bitwise_unchanged", unchanged, "==", True)


def main() -> int:
    args = parse_args("GPU thermal soak (G04)", add_flags)
    if wanted(args, "G04"):
        g04(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
