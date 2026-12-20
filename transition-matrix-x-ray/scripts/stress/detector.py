#!/usr/bin/env python3
"""E04: detector feasibility under determinism (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S5).

Builds torchvision's Faster R-CNN ResNet-50 FPN with weights=None and weights_backbone=None (rule 2), loads the
cached IMAGENET1K_V1 backbone file explicitly into model.backbone.body (strict=False; missing and unexpected keys
reported) after checking its SHA-256, then matches what the production builder does when weights_backbone is
given (configs/base_model/detector.yaml, SPECIFICATION.md §8.4): FrozenBatchNorm2d in the backbone and
trainable_backbone_layers=3. With weights_backbone=None torchvision would otherwise train every layer with
ordinary BatchNorm2d, which is not the configuration M5 runs.

Then, at 512 px with synthetic boxes from common.synthetic_radiograph and SGD as in detector.yaml:
  - training steps at microbatch 1, 2, 4 and 8 under protocol settings: each either runs (images/s, peak
    allocated and reserved VRAM) or raises; a determinism RuntimeError is captured verbatim with the operation;
  - inference images/s (eval, batch 8);
  - if deterministic training raises, one labelled non-deterministic training measurement for comparison, and a
    labelled diagnostic step with warn_only=True that lists every non-deterministic operation in the step.
Verdict: FINDING when deterministic training works; FAIL with "BLOCKING for M5: <operation>" when it raises.

    docker compose run --rm cxr python scripts/stress/detector.py --out artifacts/stress/<run_id>
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from common import (
    Result,
    TelemetrySampler,
    median_iqr,
    parse_args,
    protocol_mode,
    sha256_file,
    synthetic_radiograph,
    wanted,
)
from torchvision.ops.misc import FrozenBatchNorm2d

SEED = 17                   # detector.yaml seed_primary
V1_FILE = Path("/cache/torch/hub/checkpoints/resnet50-0676ba61.pth")
V1_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
TRAINABLE_LAYERS = 3        # detector.yaml builder_args.trainable_backbone_layers
POOL_IMAGES = 16            # synthetic images reused cyclically; generation is not timed
SMOKE_VRAM_GIB = 1.2        # allocator cap in smoke runs (authoring shares the GPU; limit 1.5 GB with context)


def freeze_like_production(body: torch.nn.Module, trainable_layers: int) -> dict:
    """Swap BatchNorm2d for FrozenBatchNorm2d (loaded statistics kept) and freeze the layers torchvision's
    _resnet_fpn_extractor freezes for trainable_layers, i.e. what a pretrained backbone gets from the builder."""
    swapped = 0
    for module in list(body.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.BatchNorm2d):
                frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
                with torch.no_grad():
                    frozen.weight.copy_(child.weight)
                    frozen.bias.copy_(child.bias)
                    frozen.running_mean.copy_(child.running_mean)
                    frozen.running_var.copy_(child.running_var)
                setattr(module, name, frozen)
                swapped += 1
    layers = ["layer4", "layer3", "layer2", "layer1", "conv1"][:trainable_layers]
    if trainable_layers == 5:
        layers.append("bn1")
    frozen_params = 0
    for name, param in body.named_parameters():
        if not any(name.startswith(layer) for layer in layers):
            param.requires_grad_(False)
            frozen_params += 1
    return {"batchnorm_swapped": swapped, "trainable_layers": layers, "frozen_parameter_tensors": frozen_params}


def build_detector(canvas: int) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(SEED)
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=2,
        # base-class keyword arguments from detector.yaml; the canvas replaces 512 in smoke runs
        min_size=canvas, max_size=canvas, box_score_thresh=0.05, box_nms_thresh=0.5, box_detections_per_img=100)
    state = torch.load(V1_FILE, map_location="cpu", weights_only=True)
    keys = model.backbone.body.load_state_dict(state, strict=False)
    info = {"missing_keys_count": len(keys.missing_keys), "unexpected_keys": sorted(keys.unexpected_keys),
            "missing_keys_sample": sorted(keys.missing_keys)[:5],
            "missing_keys_all_num_batches_tracked": all(k.endswith("num_batches_tracked") for k in keys.missing_keys)}
    info |= freeze_like_production(model.backbone.body, TRAINABLE_LAYERS)
    return model.cuda(), info


def image_pool(canvas: int) -> list[tuple[torch.Tensor, dict]]:
    """Synthetic 8-bit radiographs as RGB tensors in [0, 1] with their boxes; negatives get empty targets."""
    pool = []
    for i in range(POOL_IMAGES):
        arr, boxes, _ = synthetic_radiograph(canvas, 5000 + i, bits=8)
        img = torch.from_numpy(arr.astype(np.float32) / 255.0).expand(3, -1, -1).contiguous().cuda()
        b = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4).clamp(0, canvas - 1).cuda()
        pool.append((img, {"boxes": b, "labels": torch.ones(b.shape[0], dtype=torch.int64, device="cuda")}))
    return pool


def batch_at(pool: list, step: int, mb: int) -> tuple[list, list]:
    items = [pool[(step * mb + j) % len(pool)] for j in range(mb)]
    return [x for x, _ in items], [t for _, t in items]


def determinism_operation(message: str) -> str | None:
    """PyTorch's message starts with '<op> does not have a deterministic implementation'."""
    match = re.search(r"^\s*(\S+) does not have a deterministic implementation", message, re.MULTILINE)
    return match.group(1) if match else None


def train_probe(canvas: int, mb: int, steps: int, warmup: int, pool: list) -> dict:
    """Seeded SGD training steps (detector.yaml optimizer) with CUDA-synchronized timing per step."""
    out: dict = {"microbatch": mb}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = None
    try:
        model, _ = build_detector(canvas)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
        times = []
        for step in range(warmup + steps):
            images, targets = batch_at(pool, step, mb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            losses = model(images, targets)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            if step >= warmup:
                times.append(time.perf_counter() - t0)
        stats = median_iqr(times)
        out |= {"status": "ok", "step_s": stats, "images_per_s": round(mb / stats["median"], 3),
                "loss_last": round(float(loss.detach()), 4)}
    except torch.cuda.OutOfMemoryError as exc:
        out |= {"status": "oom", "message": str(exc).splitlines()[0]}
    except RuntimeError as exc:
        message = str(exc)
        op = determinism_operation(message)
        out |= {"status": "determinism_error" if op or "deterministic" in message else "error",
                "operation": op, "message": message}
    finally:
        out["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        out["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        del model
        torch.cuda.empty_cache()
    return out


def enumerate_nondeterministic_ops(canvas: int, mb: int, pool: list) -> dict:
    """Diagnostic only: one training step with warn_only=True lists every operation in the step that has no
    deterministic CUDA implementation, so the PI sees whether the first raising operation is the only blocker.
    The protocol never runs with warn_only=True (env §10.1)."""
    import warnings
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            step = train_probe(canvas, mb, steps=1, warmup=0, pool=pool)
    finally:
        protocol_mode(True)
    messages = [str(w.message) for w in caught if "deterministic implementation" in str(w.message)]
    ops = sorted({determinism_operation(m) or m[:200] for m in messages})
    return {"label": "diagnostic enumeration with warn_only=True; never a protocol setting",
            "microbatch": mb, "operations": ops, "alerts": len(messages), "step_status": step["status"]}


def inference_probe(canvas: int, batch: int, iters: int, warmup: int, pool: list) -> dict:
    out: dict = {"batch": batch}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = None
    try:
        model, _ = build_detector(canvas)
        model.eval()
        times = []
        with torch.no_grad():
            for step in range(warmup + iters):
                images, _ = batch_at(pool, step, batch)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(images)
                torch.cuda.synchronize()
                if step >= warmup:
                    times.append(time.perf_counter() - t0)
        stats = median_iqr(times)
        out |= {"status": "ok", "batch_s": stats, "images_per_s": round(batch / stats["median"], 3)}
    except RuntimeError as exc:   # includes OutOfMemoryError
        out |= {"status": "error", "message": str(exc)}
    finally:
        out["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        out["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        del model
        torch.cuda.empty_cache()
    return out


def main() -> int:
    args = parse_args(__doc__.splitlines()[0])
    if args.smoke:
        canvas, mbs, steps, warmup, inf_batch, inf_iters, nondet_mb = 256, [1], 2, 0, 2, 2, 1
    else:
        canvas, mbs, steps, warmup, inf_batch, inf_iters, nondet_mb = 512, [1, 2, 4, 8], 8, 2, 8, 8, 4
    params = {"canvas": canvas, "microbatches": mbs, "timed_steps": steps, "warmup_steps": warmup,
              "inference_batch": inf_batch, "inference_iters": inf_iters, "nondeterministic_microbatch": nondet_mb,
              "builder": "fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2)",
              "backbone_file": str(V1_FILE), "production_equivalence": "FrozenBatchNorm2d + trainable_backbone_layers=3",
              "optimizer": "SGD lr 0.005 momentum 0.9 weight_decay 0.0005", "seed": SEED}
    if not wanted(args, "E04"):
        return 0
    with Result(args, "E04", "S5", params) as r:
        backbone_sha = sha256_file(V1_FILE)
        if not r.check("backbone_sha256_matches", backbone_sha, "==", V1_SHA256):
            raise RuntimeError(f"{V1_FILE} hash {backbone_sha} differs from the expected IMAGENET1K_V1 file")
        r.metric("fp32_policy", protocol_mode(True))
        free, total = torch.cuda.mem_get_info()
        if args.smoke:   # the GPU is shared during authoring: cap the allocator (the CUDA context adds ~0.3 GB)
            torch.cuda.set_per_process_memory_fraction(min(1.0, SMOKE_VRAM_GIB * 2**30 / total))
        r.metric("vram_free_at_start_gib", round(free / 2**30, 3))
        r.metric("vram_total_gib", round(total / 2**30, 3))
        model, load_info = build_detector(canvas)
        del model
        r.metric("backbone_load", load_info)
        pool = image_pool(canvas)

        hot = TelemetrySampler()
        hot.start()
        results = []
        for mb in mbs:
            if hot.too_hot.is_set():
                r.error("thermal guard: GPU reached 85 C; remaining microbatches skipped (rule 6)")
                break
            res = train_probe(canvas, mb, steps, warmup, pool)
            results.append(res)
            print(f"[E04] deterministic training mb={mb}: {res['status']} {res.get('images_per_s', '')}", flush=True)
        r.metric("deterministic_training", results)
        r.metric("inference", inference_probe(canvas, inf_batch, inf_iters, warmup, pool))

        raised = [res for res in results if res["status"] == "determinism_error"]
        if raised:
            protocol_mode(False)   # labelled comparison only (rule 8)
            comparison = train_probe(canvas, nondet_mb, steps, warmup, pool)
            protocol_mode(True)
            r.metric("nondeterministic_training_comparison", comparison | {"label": "benchmark=True, "
                     "deterministic=False; comparison only, never a protocol setting"})
            r.metric("nondeterministic_operations_diagnostic", enumerate_nondeterministic_ops(canvas, mbs[0], pool))
        hot.stop()
        r.metric("max_temp_c", hot.max_temp())
        ok = [res for res in results if res["status"] == "ok"]
        r.metric("deterministic_training_runs", bool(results) and not raised and bool(ok))
        if raised:
            op = raised[0]["operation"] or "unparsed operation (see message)"
            r.note(f"BLOCKING for M5: {op}. Deterministic Faster R-CNN training raises; the PI must decide on an "
                   "exactly equivalent deterministic replacement (env §10.1); warn_only=True is never acceptable.")
            r.finish("FAIL")
        else:
            r.finish("FINDING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
