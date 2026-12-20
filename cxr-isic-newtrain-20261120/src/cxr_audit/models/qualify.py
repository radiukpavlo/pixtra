"""S04 ``qualify``: synthetic determinism and throughput checks per device (ADR-0004 stage graph; risk note on
ConvNeXt depthwise-convolution and LayerNorm backward passes under deterministic algorithms).

Synthetic tensors only; no data is read and nothing is written except the returned report. For every cell:

* **determinism**: two independent short AdamW runs from the same seed (fresh model, fresh synthetic batch) must
  give bitwise-identical parameters and bitwise-identical eval-mode latents;
* **throughput**: training images per second (forward + backward + step) after one warm-up step;
* **numerics**: the strict IEEE FP32 flags (TF32 off) and the numeric environment of the device.

A failure (including an op without a deterministic implementation) is recorded in the report, never hidden;
under ADR-0004 it leads to an amendment, not a silent switch.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from cxr_audit.models.determinism import (
    configure_determinism,
    ieee_fp32,
    numeric_environment,
)
from cxr_audit.models.factory import CELL_IDS, build_cell


def _state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
    return digest.hexdigest()


def _tensor_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().to("cpu").contiguous().numpy().tobytes()).hexdigest()


def _synthetic(seed: int, batch: int, canvas: int, n_heads: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch, 3, canvas, canvas, generator=gen)
    y = (torch.rand(batch, n_heads, generator=gen) > 0.5).float()
    return x.to(device), y.to(device)


def _train_once(cell_id: str, *, seed: int, device: torch.device, canvas: int, batch: int, steps: int,
                n_heads: int) -> tuple[str, str]:
    configure_determinism(seed)
    model = build_cell(cell_id, n_heads).to(device)
    x, y = _synthetic(seed, batch, canvas, n_heads, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        latent = model.latent(x)
    return _state_hash(model), _tensor_hash(latent)


def _throughput(cell_id: str, *, seed: int, device: torch.device, canvas: int, batch: int, steps: int,
                n_heads: int) -> dict[str, Any]:
    configure_determinism(seed)
    model = build_cell(cell_id, n_heads).to(device).train()
    x, y = _synthetic(seed + 1, batch, canvas, n_heads, device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()

    step()  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    out: dict[str, Any] = {"steps": steps, "batch": batch, "seconds": seconds,
                           "images_per_second": steps * batch / seconds if seconds > 0 else None}
    if device.type == "cuda":
        out["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated(device))
    return out


def run_qualification(device: str = "cuda", *, cells: Sequence[str] = CELL_IDS, canvas: int = 512, batch: int = 8,
                      steps: int = 2, bench_steps: int = 10, seed: int = 17, n_heads: int = 8) -> dict[str, Any]:
    """Run the synthetic qualification; ``passed`` is True only if every cell is deterministic under IEEE FP32."""

    dev = torch.device(device)
    report: dict[str, Any] = {"stage": "S04", "device": str(dev), "canvas": canvas, "seed": seed, "cells": {}}
    for cell_id in cells:
        entry: dict[str, Any] = {}
        try:
            first = _train_once(cell_id, seed=seed, device=dev, canvas=canvas, batch=batch, steps=steps, n_heads=n_heads)
            second = _train_once(cell_id, seed=seed, device=dev, canvas=canvas, batch=batch, steps=steps, n_heads=n_heads)
            entry["state_sha256"] = [first[0], second[0]]
            entry["latent_sha256"] = [first[1], second[1]]
            entry["deterministic"] = first == second
            entry["throughput"] = _throughput(cell_id, seed=seed, device=dev, canvas=canvas, batch=batch,
                                              steps=bench_steps, n_heads=n_heads)
        except Exception as exc:  # noqa: BLE001 - recorded in the report, never hidden
            entry["deterministic"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report["cells"][cell_id] = entry
    env = numeric_environment(dev)
    report["numeric_environment"] = env
    report["ieee_fp32"] = ieee_fp32(env["flags"])
    report["passed"] = bool(report["ieee_fp32"] and all(c.get("deterministic") for c in report["cells"].values()))
    return report


def qualify_stage(*, device: str = "cuda", cells: Sequence[str] | None = None, canvas: int = 512, batch: int = 8,
                  steps: int = 2, bench_steps: int = 10, seed: int = 17, gpu_isolation_checked: bool = False,
                  pretraining: bool = False, out: str | None = None,
                  **_: Any) -> dict[str, Any]:
    """CLI entry of S04 on the workstation or Colab. A CUDA run on the workstation is a GPU job: it starts only
    after ``scripts/host/gpu_isolation_check.ps1`` exited 0 on the host (pass ``--gpu-isolation-checked``)."""

    if torch.device(device).type == "cuda" and not gpu_isolation_checked:
        raise PermissionError("a CUDA qualification is a GPU job: run scripts/host/gpu_isolation_check.ps1 on the host "
                              "first and pass --gpu-isolation-checked (SPECIFICATION.md §15.3)")
    if pretraining:
        if device != "cuda" or not out:
            raise ValueError("the S05 probe requires --device cuda and --out")
        from cxr_audit.train.pretrain_probe import run_pretraining_probe
        return run_pretraining_probe(out=out, bench_steps=bench_steps, seed=seed)
    return run_qualification(device, cells=tuple(cells) if cells else CELL_IDS, canvas=canvas, batch=batch,
                             steps=steps, bench_steps=bench_steps, seed=seed)
