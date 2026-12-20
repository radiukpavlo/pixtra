"""Shared S05 model, numerics and optimizer step, also used by the synthetic S04 probe."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cxr_audit.models.determinism import configure_determinism, precision_flags
from cxr_audit.models.factory import build_cell

CELLS = {"resnet50": "rn50_gap", "convnext_tiny": "cnxt_gap"}


def configure_pretraining(seed: int) -> dict[str, Any]:
    configure_determinism(seed)
    # D43: seeded strict FP32, but S05 is deliberately not bitwise deterministic.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    return precision_flags()


def build_pretraining_model(backbone: str, models: dict[str, Any], *, pretrained: bool = True):
    spec = models["backbones"][backbone]
    return build_cell(CELLS[backbone], 14,
                      spec["cache_path"] if pretrained else None,
                      weights_sha256=spec["sha256"] if pretrained else None,
                      execution_form=spec.get("execution_form"),
                      stochastic_depth_prob=spec.get("stochastic_depth_prob", 0.1))


def masked_bce(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if logits.shape != targets.shape or mask.shape != targets.shape:
        raise ValueError("logits, targets and mask must have the same shape")
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (losses * mask).sum() / mask.sum().clamp_min(1)


def optimizer_step(model, optimizer, batches: Sequence[tuple[torch.Tensor, ...]], device: torch.device) -> float:
    """One effective batch; divide each masked loss by the actual microbatch count, including the final group."""
    if not batches:
        raise ValueError("empty accumulation group")
    optimizer.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    for x, y, mask in batches:
        x, y, mask = (a.to(device, non_blocking=True) for a in (x, y, mask))
        loss = masked_bce(model(x), y, mask)
        (loss / len(batches)).backward()
        loss_sum += loss.detach()
    optimizer.step()
    return float(loss_sum / len(batches))


def make_optimizer(model, cfg: dict[str, Any]):
    return torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]),
                             weight_decay=float(cfg["weight_decay"]), betas=(0.9, 0.999), eps=1e-8)


def lr_factor(step: int, total: int, warmup_fraction: float) -> float:
    """LR at a completed-step boundary: zero initially, linear warm-up, cosine to zero at ``total``."""
    warmup = max(1, math.ceil(total * warmup_fraction))
    if step < warmup:
        return step / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def make_scheduler(optimizer, total: int, cfg: dict[str, Any]):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total, float(cfg["schedule"]["warmup_fraction_of_steps"])))


def capture_rng() -> dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def measured_batch(cfg: dict[str, Any], backbone: str) -> tuple[int, int]:
    batch = cfg["batch_size"]
    microbatches, accumulations = batch.get("microbatch"), batch.get("accumulation")
    mb = microbatches.get(backbone) if isinstance(microbatches, dict) else None
    accum = accumulations.get(backbone) if isinstance(accumulations, dict) else None
    if (type(mb) is not int or type(accum) is not int or mb < 1 or accum < 1
            or mb * accum != batch["effective"]):
        raise PermissionError(f"S04 has not entered valid microbatch/accumulation values for {backbone}")
    return mb, accum
