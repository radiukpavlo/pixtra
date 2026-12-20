#!/usr/bin/env python3
"""cuDNN convolutions and the determinism tax (stress suite G07 and its exploratory sub-test G07D).

docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0, Section 4 S2, row G07. Appendix A measured 8.2 (deterministic) against
25.8 (benchmark=True) ResNet-50 training images/s at 512 px and batch 8, with the tax in the backward pass.

    docker compose run --rm cxr python scripts/stress/gpu_cudnn.py --out artifacts/stress/<run_id> --run-id <run_id> --tests G07
    docker compose run --rm cxr python scripts/stress/gpu_cudnn.py --out artifacts/stress/<run_id> --run-id <run_id> --tests G07D

G07 (no pass threshold; FINDING): (1) forward, dgrad and wgrad of every distinct ResNet-50 convolution at 512 px and
batch 8, deterministic against benchmark=True, with the kernels each one launches; (2) the top 15 CUDA kernels of one
profiled training step per mode; (4) channels_last throughput in deterministic mode. G07D, part (3): deterministic=True
with benchmark=True (which env §10.1 currently forbids). Each fresh container appends its train_digest(17) to
/cache/stress/<run_id>/g07d_container_digests.txt and the runner calls it five times; a mismatch fails G07D, which
means the mitigation is not bitwise reproducible, not that the environment is broken. G07D runs before G07 when both
are selected, so its process holds no cuDNN autotuning state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable

import torch
import torch.nn.functional as F
import torchvision
from common import (
    INSTALL_DIGEST,
    Result,
    kernel_ok,
    parse_args,
    protocol_mode,
    scratch,
    time_cuda,
    wanted,
)
from gpu_gemm import (
    cool_down,
    cross_container,
    kernel_profile,
    record_digest,
    scratch_id,
    single_seconds,
)

IMAGE_PX = 512
BATCH = 8
ITERS = 10                 # timed training steps, as synthetic_throughput()
OPS = ("forward", "dgrad", "wgrad")
CL_PROBE_BATCH = 2         # channels_last is profiled at this batch before running at BATCH (kernel guard)
G07D_MIN_CONTAINERS = 5    # G07 (3): the digest must stay identical across five fresh containers
SMOKE = {"image_px": 64, "batch": 2, "convs": 3, "iters": 3}


# ---- (1) per-convolution timing ----

def describe(spec: dict) -> str:
    return (f"{spec['in']}->{spec['out']} k{spec['kernel']} s{spec['stride']} p{spec['padding']} "
            f"at {spec['hw'][0]}x{spec['hw'][1]}")


def resnet50_convs(size: int) -> list[dict]:
    """Distinct convolutions of torchvision's ResNet-50 at `size` px, found with forward hooks (CPU, batch 1)."""
    model = torchvision.models.resnet50(weights=None).eval()
    found: dict[str, dict] = {}

    def hook(name: str) -> Callable:
        def record(module: torch.nn.Conv2d, inputs: tuple, _output: torch.Tensor) -> None:
            height, width = inputs[0].shape[2:]
            spec = {"in": module.in_channels, "out": module.out_channels, "kernel": module.kernel_size[0],
                    "stride": module.stride[0], "padding": module.padding[0], "dilation": module.dilation[0],
                    "groups": module.groups, "hw": [int(height), int(width)]}
            found.setdefault(json.dumps(spec, sort_keys=True), {"spec": spec, "layers": []})["layers"].append(name)
        return record

    handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for handle in handles:
        handle.remove()
    return list(found.values())


def conv_ops(spec: dict, batch: int) -> dict[str, Callable[[], torch.Tensor]]:
    """forward, dgrad (input gradient) and wgrad (weight gradient) of one convolution, as zero-argument calls."""
    x = torch.randn(batch, spec["in"], *spec["hw"], device="cuda")
    w = torch.randn(spec["out"], spec["in"] // spec["groups"], spec["kernel"], spec["kernel"], device="cuda")
    geometry = (spec["stride"], spec["padding"], spec["dilation"], spec["groups"])
    grad_out = torch.randn_like(F.conv2d(x, w, None, *geometry))
    return {"forward": lambda: F.conv2d(x, w, None, *geometry),
            "dgrad": lambda: torch.nn.grad.conv2d_input(x.shape, w, grad_out, *geometry),
            "wgrad": lambda: torch.nn.grad.conv2d_weight(x, w.shape, grad_out, *geometry)}


def time_op(small: Callable[[], torch.Tensor], large: Callable[[], torch.Tensor], batch: int, timing: dict) -> dict:
    """Guard the op by projecting its batch-1 wall time linearly to `batch`, then time and profile it at `batch`."""
    one = single_seconds(small)
    if not kernel_ok(one, 1, batch, power=1.0):
        return {"skipped": f"kernel-duration guard: {one * batch:.3f} s projected from batch 1"}
    timed = time_cuda(large, warmup=2, **timing)
    stats, _ = kernel_profile(large, top=3)
    longest = stats["max_kernel_s"]
    return {"ms": timed["ms"], "kernels": [k["name"] for k in stats["kernels"]],
            "longest_kernel_ms": None if longest is None else round(longest * 1e3, 3)}


def time_convs(convs: list[dict], batch: int, timing: dict) -> list[dict]:
    """(1): each distinct convolution's forward, dgrad and wgrad, deterministic against benchmark=True."""
    rows = []
    for conv in convs:
        spec = conv["spec"]
        row = {"shape": describe(spec), "layers": conv["layers"], "count": len(conv["layers"])}
        for mode, deterministic in (("deterministic", True), ("benchmark", False)):
            protocol_mode(deterministic)
            small, large = conv_ops(spec, 1), conv_ops(spec, batch)
            row[mode] = {}
            for op in OPS:
                if op == "dgrad" and spec["in"] == 3:
                    row[mode][op] = {"skipped": "the stem's input needs no gradient in training"}
                else:
                    row[mode][op] = time_op(small[op], large[op], batch, timing)
            del small, large
            torch.cuda.empty_cache()
        rows.append(row)
    return rows


def attribute(rows: list[dict]) -> dict:
    """Where the tax sits: per-operation totals per step (time x occurrences) and the five costliest convolutions."""
    totals = {mode: dict.fromkeys(OPS, 0.0) for mode in ("deterministic", "benchmark")}
    ranked = []
    for row in rows:
        tax: dict[str, float] = {}
        for op in OPS:
            det, bench = row["deterministic"][op], row["benchmark"][op]
            if "ms" not in det or "ms" not in bench:
                continue
            det_ms, bench_ms = det["ms"]["median"] * row["count"], bench["ms"]["median"] * row["count"]
            totals["deterministic"][op] += det_ms
            totals["benchmark"][op] += bench_ms
            tax[op] = det_ms - bench_ms
        if tax:
            worst = max(tax, key=lambda op: tax[op])
            ranked.append({"shape": row["shape"], "layers": row["layers"], "tax_ms_per_step": round(sum(tax.values()), 3),
                           "tax_ms_by_op": {op: round(value, 3) for op, value in tax.items()}, "worst_op": worst,
                           "deterministic_kernels": row["deterministic"][worst]["kernels"],
                           "benchmark_kernels": row["benchmark"][worst]["kernels"]})
    ranked.sort(key=lambda item: item["tax_ms_per_step"], reverse=True)
    return {"conv_ms_per_step": {mode: {op: round(ms, 3) for op, ms in ops.items()} for mode, ops in totals.items()},
            "slowest_layers": ranked[:5]}


# ---- (2)-(4) training steps ----

def train_images_per_s(batch: int, size: int, iters: int, channels_last: bool = False) -> float | str:
    """synthetic_throughput()'s recipe with a configurable image size and memory format.

    Used for the channels_last arm and at smoke size; full-size NCHW figures come from synthetic_throughput().
    """
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    try:
        model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train().to(memory_format=fmt)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.rand(batch, 3, size, size, device="cuda").to(memory_format=fmt)
        y = torch.zeros(batch, 4, device="cuda")
        start = time.perf_counter()
        for i in range(iters + 2):
            if i == 2:
                torch.cuda.synchronize()
                start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(x), y).backward()
            opt.step()
        torch.cuda.synchronize()
        return round(batch * iters / (time.perf_counter() - start), 2)
    except torch.cuda.OutOfMemoryError:
        return "out_of_memory"


def step_profile(deterministic: bool, batch: int, size: int, channels_last: bool = False) -> dict:
    """One ResNet-50 training step under torch.profiler, after two warm-up steps (benchmark mode autotunes there)."""
    protocol_mode(deterministic)
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train().to(memory_format=fmt)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.rand(batch, 3, size, size, device="cuda").to(memory_format=fmt)
    y = torch.zeros(batch, 4, device="cuda")

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()

    step()
    step()
    stats, _ = kernel_profile(step, top=15)
    return stats


def throughput(deterministic: bool, batch: int, size: int, smoke: bool) -> float | str:
    """Training images/s: synthetic_throughput() at full size (Appendix A's figure), its recipe at smoke size."""
    from verify_environment import (
        synthetic_throughput,  # scripts/ is on sys.path once common is imported
    )

    protocol_mode(deterministic)
    value = train_images_per_s(batch, size, SMOKE["iters"]) if smoke else synthetic_throughput(batch, iters=ITERS)
    torch.cuda.empty_cache()
    return value


def channels_last(batch: int, size: int, smoke: bool) -> dict:
    """(4): channels_last in deterministic mode; the batch is chosen by the kernel guard from a profiled small step."""
    probe = step_profile(True, CL_PROBE_BATCH, size, channels_last=True)
    torch.cuda.empty_cache()
    longest = probe["max_kernel_s"]
    chosen = batch if longest is not None and kernel_ok(longest, CL_PROBE_BATCH, batch, power=1.0) else CL_PROBE_BATCH
    protocol_mode(True)
    img_s = train_images_per_s(chosen, size, SMOKE["iters"] if smoke else ITERS, channels_last=True)
    torch.cuda.empty_cache()
    return {"batch": chosen, "det_img_s": img_s,
            "probe_longest_kernel_ms": None if longest is None else round(longest * 1e3, 3),
            "probe_top_kernels": [k["name"] for k in probe["kernels"][:5]]}


def g07(args: argparse.Namespace) -> None:
    smoke = args.smoke
    size = SMOKE["image_px"] if smoke else IMAGE_PX
    batch = SMOKE["batch"] if smoke else BATCH
    timing = {"seconds": 0.02, "repeats": 3} if smoke else {"seconds": 0.25, "repeats": 3}
    params = {"image_px": size, "batch": batch, "timing": timing, "ops": OPS, "model": "resnet50(weights=None)",
              "modes": {"deterministic": "protocol_mode(True)", "benchmark": "protocol_mode(False), comparison only"}}
    with Result(args, "G07", "S2", params) as r:
        cool_down(args, r)
        convs = resnet50_convs(size)
        r.metric("distinct_convolutions", len(convs))
        if smoke:
            convs = convs[: SMOKE["convs"]]
            r.note(f"Smoke times only the first {SMOKE['convs']} distinct convolutions.")
        rows = r.metric("convolutions", time_convs(convs, batch, timing))
        r.metric("attribution", attribute(rows))
        profiles = {}
        for mode, deterministic in (("deterministic", True), ("benchmark", False)):
            profiles[mode] = step_profile(deterministic, batch, size)
            torch.cuda.empty_cache()
        r.metric("step_profile_top15", profiles)
        r.metric("slowest_kernels_deterministic", [k["name"] for k in profiles["deterministic"]["kernels"][:5]])
        det = r.metric("det_img_s", throughput(True, batch, size, smoke))
        bench = r.metric("bench_img_s", throughput(False, batch, size, smoke))
        numeric = isinstance(det, float) and isinstance(bench, float)
        r.metric("tax_ratio", round(bench / det, 3) if numeric else None)
        r.metric("channels_last", channels_last(batch, size, smoke))
        r.note("G07 has no pass threshold. A mitigation that keeps bitwise determinism is a PI decision (env §10.1).")


# ---- (3) G07D: deterministic=True with benchmark=True ----

def train_digest_at(seed: int, size: int, batch: int) -> str:
    """train_digest()'s recipe at a smaller size and batch; smoke only (full runs call train_digest(17) itself)."""
    torch.manual_seed(seed)
    model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    x = torch.rand(batch, 3, size, size, device="cuda")
    y = (torch.rand(batch, 4, device="cuda") > 0.5).float()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        F.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def g07d(args: argparse.Namespace) -> None:
    from verify_environment import force_ieee_fp32, synthetic_throughput, train_digest

    smoke = args.smoke
    rid = scratch_id(args)
    params = {"settings": "use_deterministic_algorithms(True), cudnn.deterministic=True, cudnn.benchmark=True",
              "digest": "train_digest(17)" if not smoke else f"train_digest recipe at {SMOKE['image_px']} px (smoke)",
              "throughput_batch": SMOKE["batch"] if smoke else BATCH, "min_containers": G07D_MIN_CONTAINERS,
              "digest_file": f"/cache/stress/{rid}/g07d_container_digests.txt"}
    with Result(args, "G07D", "S2", params) as r:
        cool_down(args, r)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True  # the exploratory mitigation; env §10.1 currently forbids it
        r.metric("fp32_policy", force_ieee_fp32())
        digest = r.metric("train_digest", train_digest_at(17, SMOKE["image_px"], 2) if smoke else train_digest(17))
        if smoke:
            r.metric("img_s", train_images_per_s(SMOKE["batch"], SMOKE["image_px"], SMOKE["iters"]))
        else:
            r.metric("img_s", synthetic_throughput(BATCH, iters=ITERS))
            r.metric("equals_installation_digest", digest == INSTALL_DIGEST)
        entries = record_digest(scratch("cache", rid) / "g07d_container_digests.txt", digest)
        cross_container(r, entries, G07D_MIN_CONTAINERS, "the runner calls gpu_cudnn.py --tests G07D in five fresh containers")
        r.note("Exploratory: a cross-container mismatch means benchmark=True is not bitwise reproducible even with "
               "deterministic=True; it is not an environment failure.")


def main() -> int:
    args = parse_args("cuDNN convolutions and the determinism tax (G07, G07D)")
    if wanted(args, "G07D"):  # first, so its process holds no cuDNN autotuning state from G07
        g07d(args)
    if wanted(args, "G07"):
        g07(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
