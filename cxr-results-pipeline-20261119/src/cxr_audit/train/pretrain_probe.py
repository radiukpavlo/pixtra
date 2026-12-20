"""Synthetic S04 measurement of the S05 training step; each candidate uses a fresh CUDA process."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import queue
import time
from pathlib import Path
from typing import Any

from cxr_audit.config import load_v4, repo_root
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.manifest import git_state
from cxr_audit.provenance.status import utc_now, write_json_atomic
from cxr_audit.train.recipe_lock import PROBE_CODE, probe_recipe_sha256


def _trial(result_queue, backbone: str, mb: int, steps: int, seed: int) -> None:
    import torch

    from cxr_audit.models.determinism import ieee_fp32, numeric_environment
    from cxr_audit.train.pretrain_core import (
        build_pretraining_model,
        configure_pretraining,
        make_optimizer,
        optimizer_step,
    )
    result: dict[str, Any] = {"microbatch": mb, "accumulation": 64 // mb}
    try:
        cfg, models = load_v4("pretraining"), load_v4("models")
        configure_pretraining(seed)
        dev = torch.device("cuda")
        env = numeric_environment(dev)
        if "GTX 1080" not in env["gpu_name"] or env["gpu_capability"] != "6.1":
            raise PermissionError("the S05 probe requires the workstation GTX 1080")
        if not ieee_fp32(env["flags"]):
            raise PermissionError("S05 requires strict IEEE FP32")
        model = build_pretraining_model(backbone, models, pretrained=False).to(dev).train()
        optimizer = make_optimizer(model, cfg)
        gen = torch.Generator().manual_seed(seed + 1000)
        mean = torch.tensor(models["input"]["mean"])[:, None, None]
        std = torch.tensor(models["input"]["std"])[:, None, None]
        batches = []
        for _ in range(64 // mb):
            gray = torch.rand(mb, 1, 384, 384, generator=gen)
            x = (gray.expand(-1, 3, -1, -1) - mean) / std
            y = (torch.rand(mb, 14, generator=gen) > .5).float()
            mask = torch.rand(mb, 14, generator=gen) > .1
            batches.append((x.pin_memory(), y.pin_memory(), mask.pin_memory()))
        warmup_start = time.perf_counter()
        optimizer_step(model, optimizer, batches, dev)
        torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warmup_start
        print(f"S04 pretrain: {backbone}, microbatch {mb}: warmup done ({warmup_seconds:.1f}s)", flush=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(steps):
            loss = optimizer_step(model, optimizer, batches, dev)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if not math.isfinite(loss):
            raise RuntimeError("non-finite synthetic loss")
        print(f"S04 pretrain: {backbone}, microbatch {mb}: {64 * steps / elapsed:.2f} images/s; checking partial batches",
              flush=True)
        # cuDNN also sees the final, shorter microbatch at the end of an epoch.
        partial_start = time.perf_counter()
        for count in range(1, mb):
            optimizer_step(model, optimizer, [tuple(t[:count] for t in batches[0])], dev)
            torch.cuda.synchronize()
            print(f"S04 pretrain: {backbone}, microbatch {mb}: partial {count}/{mb - 1} passed", flush=True)
        result.update(status="fits", steps=steps, warmup_steps=1, seconds=elapsed,
                      warmup_seconds=warmup_seconds, partial_batch_check_seconds=time.perf_counter() - partial_start,
                      images_per_second=64 * steps / elapsed, loss=loss,
                      partial_microbatches_checked=list(range(1, mb)),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), environment=env)
    except Exception as exc:  # noqa: BLE001 - child failures are reported; only actual OOM permits a smaller candidate
        message = str(exc).lower()
        oom = isinstance(exc, torch.cuda.OutOfMemoryError) or any(
            s in message for s in ("out of memory", "cudnn_status_alloc_failed", "cublas_status_alloc_failed"))
        result.update(status="oom" if oom else "error", error=f"{type(exc).__name__}: {exc}")
    result_queue.put(result)


def run_pretraining_probe(*, out: str, bench_steps: int = 10, seed: int = 17) -> dict[str, Any]:
    if bench_steps < 1:
        raise ValueError("bench_steps must be positive")
    root, cfg = repo_root(), load_v4("pretraining")
    git = git_state(root)
    if git["dirty"] is not False:
        raise PermissionError("commit reviewed changes before S04; a clean start is required by SOP-05")
    from cxr_audit.train.recipe_lock import model_inputs_sha256
    identity = {"recipe_sha256": probe_recipe_sha256(cfg),
                "model_inputs_sha256": model_inputs_sha256(root),
                "code_sha256": {p: sha256_file(root / p) for p in PROBE_CODE},
                "bench_steps": bench_steps, "seed": seed}
    path = Path(out)
    report: dict[str, Any] = {"stage": "S04", "purpose": "S05_pretraining_probe", "canvas": 384,
                             "effective_batch": 64, "created_utc": utc_now(), "backbones": {}, "passed": False,
                             "git": git, **identity}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k, v in identity.items()):
            raise PermissionError("existing probe differs; preserve it and choose a new output")
        report = previous
    ctx = mp.get_context("spawn")
    for backbone in ("resnet50", "convnext_tiny"):
        entry = report["backbones"].setdefault(backbone, {"trials": [], "selected": None})
        if entry["selected"] is not None:
            continue
        tried = {r["microbatch"]: r for r in entry["trials"]}
        for mb in (64, 32, 16, 8, 4, 2, 1):
            if mb in tried and tried[mb]["status"] == "oom":
                continue
            result_queue = ctx.Queue()
            proc = ctx.Process(target=_trial, args=(result_queue, backbone, mb, bench_steps, seed))
            proc.start()
            try:
                result = result_queue.get(timeout=1200)
            except queue.Empty:
                proc.terminate()
                result = {"microbatch": mb, "status": "error", "error": "candidate exceeded 1200 seconds or crashed"}
            finally:
                proc.join(timeout=30)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
                result_queue.close()
            entry["trials"].append(result)
            print(f"S04 pretrain: {backbone}, microbatch {mb}: {result['status']}", flush=True)
            if result["status"] == "fits":
                entry["selected"] = result
            write_json_atomic(path, report)
            if result["status"] == "error":
                raise RuntimeError(result["error"])
            if entry["selected"] is not None:
                break
        if entry["selected"] is None:
            raise PermissionError(f"no S05 microbatch fits for {backbone}; do not alter the recipe")
    report["passed"] = True
    report["completed_utc"] = utc_now()
    n = cfg["source"]["expected_counts"]["train_frontal_ap_pa"] * cfg["epochs"]
    report["projected_gpu_hours"] = {
        name: n / data["selected"]["images_per_second"] / 3600 for name, data in report["backbones"].items()}
    report["projection_note"] = "Synthetic throughput; excludes data loading, validation and checkpoint IO."
    write_json_atomic(path, report)
    return report
