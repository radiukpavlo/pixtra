#!/usr/bin/env python3
"""GPU fault injection (stress suite G09).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, row G09, judged by the crash-test pass rule of Section 3,
rule 10 (typed error or non-zero exit, no segmentation fault, no hang, the GPU healthy afterwards).

    docker compose run --rm cxr python scripts/stress/gpu_faults.py --out artifacts/stress/<run_id> --run-id <run_id>
    docker compose run --rm cxr python scripts/stress/gpu_faults.py --out artifacts/stress/<run_id> --run-id <run_id> --gemm-loop 60 --tag b

Cases (a) device-side assert, (c) SIGKILL of a training step, (d) torch.compile for one step and (e) an AMP float16
step with GradScaler each run in a child process under a 120-s timeout, followed by G03-short (common.py --health)
in a fresh child process; they write G09.json. Cases (b) `docker kill` and (f) two concurrent containers are driven
by the host runner through --gemm-loop SECONDS --tag T, which runs seeded FP32 2048 GEMMs, checks every product
against the first and writes G09_loop_<T>.json. The notes of G09.json list the runner's steps for (b) and (f).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO

import torch
import torch.nn.functional as F
import torchvision
from common import (
    Result,
    gpu_telemetry,
    kernel_ok,
    parse_args,
    protocol_mode,
    run,
    scratch,
    wanted,
)
from gpu_gemm import cool_down, first_line, kernel_profile, last_json, scratch_id

CASE_TIMEOUT_S = 120     # every fault case runs under this timeout (rule 10)
KILL_AFTER_STEPS = 2     # (c): SIGKILL once the child has finished this many training steps
CHILD_MAX_S = 100        # (c): the child stops by itself if the parent never kills it
AMP_PROBE_BATCH = 2      # (e): profiled first; the full batch runs only inside the kernel guard
LOOP_N = 2048            # (b), (f): the G03-short GEMM
SEGFAULT_CODES = (139, -11)
HOST_STEPS = (
    "Host-driven cases, run by S0's runner (nothing here): "
    "(b) docker kill: `docker compose run -d --name cxr-stress-g09b cxr python scripts/stress/gpu_faults.py "
    "--out artifacts/stress/<run_id> --run-id <run_id> --gemm-loop 60 --tag b`; once `docker logs cxr-stress-g09b` "
    "shows at least 3 progress lines, `docker kill cxr-stress-g09b`; expect State.ExitCode 137 in docker inspect, "
    "then `docker rm cxr-stress-g09b` and no leftover container in `docker ps -a`; then "
    "`docker compose run --rm cxr python scripts/stress/common.py --health --run-id <run_id>` must exit 0 "
    "(G09_loop_b.json is not written, by design). "
    "(f) concurrency: start `--gemm-loop 60 --tag f1` and `--gemm-loop 60 --tag f2` as two detached containers at "
    "the same time and wait for both; G09_loop_f1.json and G09_loop_f2.json must both pass all_results_equal_first; "
    "combined TFLOPS = the sum of the two median window rates, compared with G01 FP32 n = 2048; then the health check."
)


def add_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--case", choices=("a", "c", "d", "e"), help=argparse.SUPPRESS)
    parser.add_argument("--gemm-loop", type=float, default=0.0, metavar="SECONDS",
                        help="host-driven cases (b) and (f): seeded FP32 2048 GEMMs for SECONDS")
    parser.add_argument("--tag", default="loop", help="suffix of G09_loop_<tag>.json")


# ---- child side: one fault case per process, reporting one JSON line on stdout ----

def case_a(_smoke: bool) -> int:
    """(a): a device-side assert; any further CUDA call in the same process must then raise."""
    out: dict = {}
    try:
        torch.arange(4, device="cuda")[torch.tensor([7], device="cuda")]
        torch.cuda.synchronize()
        out["assert_raised"] = False
    except RuntimeError as exc:
        out |= {"assert_raised": True, "assert_error": first_line(exc)}
        print(f"first error: {exc}", file=sys.stderr, flush=True)
    try:
        (torch.ones(2, device="cuda") * 2).sum().item()
        out["next_call_raised"] = False
    except RuntimeError as exc:
        out |= {"next_call_raised": True, "next_call_error": first_line(exc)}
        print(f"next call error: {exc}", file=sys.stderr, flush=True)
    print(json.dumps(out), flush=True)
    return 1 if out["assert_raised"] else 0


def resnet_step(size: int, batch: int) -> tuple[torch.nn.Module, torch.optim.Optimizer, torch.Tensor, torch.Tensor]:
    model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, opt, torch.rand(batch, 3, size, size, device="cuda"), torch.zeros(batch, 4, device="cuda")


def case_c(smoke: bool) -> int:
    """(c): deterministic training steps, printing STEP k after each, until the parent's SIGKILL arrives."""
    protocol_mode(True)
    model, opt, x, y = resnet_step(64 if smoke else 512, 1 if smoke else 4)
    steps, deadline = 0, time.time() + CHILD_MAX_S
    while time.time() < deadline:
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()
        torch.cuda.synchronize()
        steps += 1
        print(f"STEP {steps}", flush=True)
    print(json.dumps({"finished_without_kill": True, "steps": steps}), flush=True)
    return 0


def case_d(smoke: bool) -> int:
    """(d): torch.compile for one training step (Triton needs sm_70+, env §5.2 rule 6); then eager must still work."""
    protocol_mode(True)
    if smoke:
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                                    torch.nn.Flatten(), torch.nn.Linear(8, 4)).cuda().train()
        x, y = torch.rand(2, 3, 32, 32, device="cuda"), torch.zeros(2, 4, device="cuda")
    else:
        model, _opt, x, y = resnet_step(512, 2)
    out: dict = {"model": "tiny CNN (smoke)" if smoke else "resnet50(weights=None), 512 px, batch 2"}
    compiled = torch.compile(model)
    start = time.perf_counter()
    try:
        F.binary_cross_entropy_with_logits(compiled(x), y).backward()
        torch.cuda.synchronize()
        out |= {"compile": "ok", "first_compiled_step_s": round(time.perf_counter() - start, 3)}
        start = time.perf_counter()
        F.binary_cross_entropy_with_logits(compiled(x), y).backward()
        torch.cuda.synchronize()
        out["compiled_step_s"] = round(time.perf_counter() - start, 4)
    except Exception as exc:  # noqa: BLE001 - record whatever Dynamo, Inductor or Triton raises
        out |= {"compile": "raised", "exception": f"{type(exc).__module__}.{type(exc).__name__}",
                "message": str(exc).strip()[:600], "seconds_to_error": round(time.perf_counter() - start, 2)}
    model.zero_grad(set_to_none=True)
    start = time.perf_counter()
    F.binary_cross_entropy_with_logits(model(x), y).backward()
    torch.cuda.synchronize()
    out |= {"eager_after_ok": True, "eager_step_s": round(time.perf_counter() - start, 4)}
    print(json.dumps(out), flush=True)
    return 0


def case_e(smoke: bool) -> int:
    """(e): AMP autocast(float16) training steps with GradScaler against the same steps in FP32 (a comparison)."""
    protocol_mode(True)
    size, batch, iters = (64, 2, 2) if smoke else (512, 8, 5)
    model, opt, _x, _y = resnet_step(size, 1)
    scaler = torch.amp.GradScaler("cuda")

    def amp_step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.binary_cross_entropy_with_logits(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss

    def fp32_step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()
        return loss

    def img_s(step: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], x: torch.Tensor,
              y: torch.Tensor) -> tuple[float, float]:
        for _ in range(2):
            step(x, y)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            loss = step(x, y)
        torch.cuda.synchronize()
        return round(x.shape[0] * iters / (time.perf_counter() - start), 2), loss.detach().item()

    probe_x = torch.rand(AMP_PROBE_BATCH, 3, size, size, device="cuda")
    probe_y = torch.zeros(AMP_PROBE_BATCH, 4, device="cuda")
    amp_step(probe_x, probe_y)
    stats, _ = kernel_profile(lambda: amp_step(probe_x, probe_y), top=3)
    longest = stats["max_kernel_s"]
    chosen = batch if longest is not None and kernel_ok(longest, AMP_PROBE_BATCH, batch, power=1.0) else AMP_PROBE_BATCH
    x, y = torch.rand(chosen, 3, size, size, device="cuda"), torch.zeros(chosen, 4, device="cuda")
    amp_rate, amp_loss = img_s(amp_step, x, y)
    fp32_rate, _ = img_s(fp32_step, x, y)
    print(json.dumps({"image_px": size, "batch": chosen, "amp_img_s": amp_rate, "fp32_img_s": fp32_rate,
                      "amp_over_fp32": round(amp_rate / fp32_rate, 3), "amp_loss_finite": math.isfinite(amp_loss),
                      "grad_scale": float(scaler.get_scale()), "finished": True,
                      "probe_longest_kernel_ms": None if longest is None else round(longest * 1e3, 3)}), flush=True)
    return 0


CASES = {"a": case_a, "c": case_c, "d": case_d, "e": case_e}


# ---- parent side ----

def child_cmd(args: argparse.Namespace, case: str) -> list[str]:
    cmd = [sys.executable, __file__, "--out", args.out, "--run-id", args.run_id, "--case", case]
    return [*cmd, "--smoke"] if args.smoke else cmd


def health(args: argparse.Namespace) -> dict:
    """G03-short in a fresh process (common.py --health), as rule 10 requires after every fault."""
    res = run([sys.executable, str(Path(__file__).with_name("common.py")), "--health", "--run-id", scratch_id(args)],
              timeout_s=CASE_TIMEOUT_S)
    report = last_json(res["stdout_tail"])
    return {"ok": res["returncode"] == 0 and report.get("matches_reference") is True, "returncode": res["returncode"],
            "timed_out": res["timed_out"], "reference_created": report.get("reference_created"),
            "seconds": res["seconds"]}


def clean(res: dict) -> bool:
    """Rule 10: no hang (timeout) and no segmentation fault."""
    return not res["timed_out"] and res["returncode"] not in (*SEGFAULT_CODES, None)


def brief(res: dict) -> dict:
    return {"returncode": res["returncode"], "timed_out": res["timed_out"], "seconds": res["seconds"],
            "stderr_tail": res["stderr_tail"][-600:]}


def pump(stream: IO[str], lines: queue.Queue) -> None:
    for line in stream:
        lines.put(line.rstrip("\n"))


def run_case_c(args: argparse.Namespace) -> dict:
    """(c): the parent sends SIGKILL while the child trains; the child must end with return code -9.

    common.run() blocks until the child exits, so this case uses subprocess.Popen under the same 120-s timeout.
    """
    mem_before = gpu_telemetry().get("mem_used_mib")
    start = time.perf_counter()
    proc = subprocess.Popen(child_cmd(args, "c"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=pump, args=(proc.stdout, lines), daemon=True).start()
    steps, killed_at, tail = 0, None, []
    while killed_at is None and time.perf_counter() - start < CASE_TIMEOUT_S and proc.poll() is None:
        with contextlib.suppress(queue.Empty):
            line = lines.get(timeout=1.0)
            tail.append(line)
            if line.startswith("STEP "):
                steps = int(line.split()[1])
            if steps >= KILL_AFTER_STEPS:
                proc.send_signal(signal.SIGKILL)
                killed_at = round(time.perf_counter() - start, 2)
    timed_out = killed_at is None and proc.poll() is None
    if timed_out:
        proc.kill()
    try:
        code = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        code = None
    time.sleep(2)  # let the driver release the killed context before reading memory
    return {"returncode": code, "steps_before_kill": steps, "killed_at_s": killed_at, "timed_out": timed_out,
            "mem_used_mib_before": mem_before, "mem_used_mib_after": gpu_telemetry().get("mem_used_mib"),
            "output_tail": tail[-5:]}


def health_after(args: argparse.Namespace, r: Result, case: str, last: bool = False) -> dict:
    """G03-short after a case, as a criterion. Smoke runs check once, after the last case, to stay within 60 s."""
    if args.smoke and not last:
        return {"skipped": "smoke: one health check after the last case"}
    result = health(args)
    r.check(f"{case}_g03_short_after", result["ok"], "==", True)
    return result


def g09(args: argparse.Namespace) -> None:
    params = {"cases": {"a": "device-side assert", "c": "SIGKILL of a training step", "d": "torch.compile one step",
                        "e": "AMP autocast(float16) + GradScaler"}, "timeout_s": CASE_TIMEOUT_S,
              "kill_after_steps": KILL_AFTER_STEPS, "health": "common.py --health in a fresh process after each case"
              + (" (smoke: after the last case only)" if args.smoke else ""),
              "host_driven": ["b: docker kill mid-GEMM (--gemm-loop)", "f: two concurrent containers (--gemm-loop)"]}
    with Result(args, "G09", "S2", params) as r:
        cool_down(args, r)
        cases: dict[str, dict] = {}
        res = run(child_cmd(args, "a"), timeout_s=CASE_TIMEOUT_S)
        report = last_json(res["stdout_tail"])
        stderr = res["stderr_tail"]
        a_ok = (clean(res) and res["returncode"] != 0 and report.get("next_call_raised") is True
                and ("device-side assert" in stderr or "CUDA error" in stderr))
        r.check("a_device_assert_fails_cleanly", a_ok, "==", True)
        cases["a"] = {"child": brief(res), "report": report, "health": health_after(args, r, "a")}

        cases["c"] = run_case_c(args)
        r.check("c_returncode_after_sigkill", cases["c"]["returncode"], "==", -signal.SIGKILL)
        r.check("c_killed_while_training", cases["c"]["steps_before_kill"] >= 1 and not cases["c"]["timed_out"],
                "==", True)
        cases["c"]["health"] = health_after(args, r, "c")

        for case in ("d", "e"):  # recorded outcomes; only the GPU's health afterwards is a criterion
            res = run(child_cmd(args, case), timeout_s=CASE_TIMEOUT_S)
            cases[case] = {"child": brief(res), "report": last_json(res["stdout_tail"]), "clean_exit": clean(res),
                           "health": health_after(args, r, case, last=case == "e")}
        r.metric("cases", cases)
        r.metric("d_torch_compile", {k: cases["d"]["report"].get(k) for k in ("compile", "exception", "message",
                                                                                "compiled_step_s", "eager_after_ok",
                                                                                "eager_step_s")})
        r.metric("e_amp", cases["e"]["report"])
        r.note(HOST_STEPS)


def gemm_loop(args: argparse.Namespace) -> None:
    """(b), (f): seeded FP32 2048 GEMMs for --gemm-loop seconds, each product compared with the first."""
    seconds, tag = args.gemm_loop, args.tag
    with Result(args, f"G09_loop_{tag}", "S2", {"seconds": seconds, "n": LOOP_N, "tag": tag,
                                                "check": "torch.equal with the first product, every GEMM"}) as r:
        r.metric("fp32_policy", protocol_mode(True))
        gen = torch.Generator().manual_seed(2026)  # the G03-short recipe of common.gemm_health
        a = torch.randn(LOOP_N, LOOP_N, generator=gen).cuda()
        b = torch.randn(LOOP_N, LOOP_N, generator=gen).cuda()
        first = a @ b
        digest = hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest()
        ref = scratch("cache", scratch_id(args)) / "g03_reference.sha256"
        r.metric("matches_g03_reference", ref.read_text(encoding="utf-8").strip() == digest if ref.exists()
                 else "no reference yet")
        flops = 2.0 * LOOP_N**3
        gemms = mismatches = window_gemms = 0
        windows: list[float] = []
        start = window_start = time.perf_counter()
        while True:
            mismatches += 0 if torch.equal(a @ b, first) else 1  # torch.equal synchronises every GEMM
            gemms += 1
            window_gemms += 1
            now = time.perf_counter()
            if now - window_start >= 1.0:
                windows.append(round(window_gemms * flops / (now - window_start) / 1e12, 4))
                print(f"[G09 loop {tag}] {now - start:6.1f} s  {gemms} GEMMs  {windows[-1]:.3f} TFLOPS  "
                      f"mismatches {mismatches}", flush=True)
                window_start, window_gemms = now, 0
            if now - start >= seconds:
                break
        r.metric("gemms", gemms)
        r.metric("mismatches", mismatches)
        r.metric("tflops_windows", windows)
        r.metric("tflops_median", sorted(windows)[len(windows) // 2] if windows else None)
        r.note("TFLOPS include the per-GEMM comparison and synchronisation.")
        r.check("all_results_equal_first", mismatches == 0, "==", True)


def main() -> int:
    args = parse_args("GPU fault injection (G09)", add_flags)
    if args.case:
        return CASES[args.case](args.smoke)
    if args.gemm_loop > 0:
        gemm_loop(args)
        return 0
    if wanted(args, "G09"):
        g09(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
