"""The fine-tuning epoch loop: early stopping, per-epoch atomic checkpoints and bit-exact resume
(SPECIFICATION.md §8.1.4; ADR-0004 decisions 6 and 36; SOP-01 §3.7).

One epoch visits every training row of the fit once, in the order derived from (seed, epoch), in microbatches grouped
into optimizer steps of ``accumulation`` microbatches (the final partial group divides by its actual count;
:func:`cxr_audit.train.pretrain_core.optimizer_step`). After each epoch the model is scored on ``validation_select``
(core-head average precision) and :class:`EarlyStopping` is updated.

**Storage (PI decision of 18 October 2026: leftover storage is paid).** A better epoch overwrites the single
weights-only file :data:`BEST_WEIGHTS` (the model ``state_dict`` only, atomic replace, SHA-256 sidecar). Then the full
epoch checkpoint (model, optimizer, RNG states, data-order position, early-stopping state, history) is written
atomically with its sidecar, and only one durable full checkpoint is kept (the PI's storage rule as read in review
2325): ``cxr_audit.train.checkpoint.save_checkpoint(keep=1)`` writes the successor to a temporary file, renames it,
writes its sidecar, re-hashes it, and only then deletes the predecessor. A failure anywhere before that point leaves
the predecessor verified on disk, and the resume uses it. The caller deletes the full checkpoint when the fit
completes.

**Resume.** A restart loads the newest verified checkpoint (else the previous one, which exists only while its
successor was being written) and continues, so an interrupted and resumed fit equals an uninterrupted one bit for bit.
With a single durable checkpoint there is no older fallback: if it no longer verifies, the fit refuses to restart. If the process stopped between writing a better
:data:`BEST_WEIGHTS` and that epoch's checkpoint, the file is ahead of the checkpoint; that epoch is redone and, being
deterministic, rewrites the file. The selected weights are verified against the early-stopping record at the end.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cxr_audit.provenance.hashing import sha256_bytes
from cxr_audit.provenance.status import utc_now
from cxr_audit.train.checkpoint import (
    list_checkpoints,
    load_latest,
    save_checkpoint,
    save_weights,
    verify_checkpoint,
)
from cxr_audit.train.pretrain_core import capture_rng, optimizer_step, restore_rng

CHECKPOINT_DIR = "checkpoints"
BEST_WEIGHTS = "best_weights.pt"
KEEP_CHECKPOINTS = 1


class EarlyStopping:
    """Maximise ``value``; an epoch improves when ``value > best + min_delta`` (the first epoch always does); stop after
    ``patience`` consecutive epochs without improvement (SPECIFICATION.md §8.1.4: patience 8, min delta 1e-4)."""

    def __init__(self, patience: int, min_delta: float, *, best: float | None = None, best_epoch: int | None = None,
                 bad_epochs: int = 0) -> None:
        if patience < 1 or min_delta < 0:
            raise ValueError("patience must be >= 1 and min_delta >= 0")
        self.patience, self.min_delta = int(patience), float(min_delta)
        self.best, self.best_epoch, self.bad_epochs = best, best_epoch, int(bad_epochs)

    def update(self, epoch: int, value: float) -> bool:
        if not math.isfinite(value):
            raise ValueError("the early-stopping metric is not finite; stop and debug, never skip an epoch")
        if self.best is None or value > self.best + self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = float(value), int(epoch), 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def to_dict(self) -> dict[str, Any]:
        return {"patience": self.patience, "min_delta": self.min_delta, "best": self.best,
                "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EarlyStopping:
        return cls(data["patience"], data["min_delta"], best=data["best"], best_epoch=data["best_epoch"],
                   bad_epochs=data["bad_epochs"])


def state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    """Byte-level hash of a state dict (name, dtype, shape and values, sorted by name); independent of file format."""

    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to("cpu").contiguous()
        digest.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def predict(model: nn.Module, loader: Any, device: torch.device) -> np.ndarray:
    """Logits of every row in loader order: eval mode, no gradient, no augmentation."""

    model.eval()
    out = []
    with torch.inference_mode():
        for x, _, _ in loader:
            out.append(model(x.to(device)).float().cpu().numpy())
    logits = np.concatenate(out).astype(np.float32, copy=False)
    if not np.isfinite(logits).all():
        raise RuntimeError("non-finite validation_select logits; stop and debug without changing the recipe")
    return logits


def validation_metrics(logits: np.ndarray, labels: np.ndarray, mask: np.ndarray, heads: list[str]) -> dict[str, Any]:
    """Aggregates only: core-head AP (the early-stopping metric), masked loss, per-head AP and logit hashes."""

    from sklearn.metrics import average_precision_score

    per_head: dict[str, float | None] = {}
    for h, name in enumerate(heads):
        keep = mask[:, h]
        y = labels[keep, h]
        per_head[name] = (float(average_precision_score(y, logits[keep, h].astype(np.float64)))
                          if y.size and 0 < y.sum() < y.size else None)
    core = per_head[heads[0]]
    if core is None:
        raise RuntimeError("validation_select core-head AP is undefined; stop and debug")
    z = logits.astype(np.float64)
    bce = np.logaddexp(0.0, z) - labels.astype(np.float64) * z
    keep = mask[:, 0]
    return {"core_ap": core, "loss": float((bce * mask).sum() / max(int(mask.sum()), 1)), "per_head_ap": per_head,
            "core_n": int(keep.sum()), "core_positives": int(labels[keep, 0].sum()),
            "core_logits_sha256": sha256_bytes(np.ascontiguousarray(logits[:, 0], dtype=np.float32).tobytes()),
            "logits_sha256": sha256_bytes(np.ascontiguousarray(logits, dtype=np.float32).tobytes())}


def run_training(*, model: nn.Module, optimizer: torch.optim.Optimizer, train_loader: Any, sampler: Any,
                 evaluate: Callable[[nn.Module], dict[str, Any]], n_train: int, accumulation: int, max_epochs: int,
                 stopper: EarlyStopping, fit_dir: Path, identity: Mapping[str, Any], device: torch.device,
                 on_epoch: Callable[[dict[str, Any], str], None],
                 on_checkpoint: Callable[[], Any] | None = None,
                 on_resume: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
                 ) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Train until early stopping or ``max_epochs``; returns (progress, resume event or ``None``).

    ``on_resume(event, progress)`` is called once a verified checkpoint is loaded and before any resumed step, so the
    caller can record the load durably even if the resumed attempt is itself interrupted.
    Refuses to restart silently: checkpoints that exist but none of which verifies, or that belong to another
    identity (spec, rows or overrides), stop the fit."""

    folder = fit_dir / CHECKPOINT_DIR
    best_path = fit_dir / BEST_WEIGHTS
    progress: dict[str, Any] = {"epoch": 0, "position_in_epoch": 0, "global_step": 0, "history": [],
                                "early_stopping": stopper.to_dict(), "best": None}
    event = None
    best_ahead = False
    if list_checkpoints(folder):
        loaded = load_latest(folder)
        if loaded is None:
            raise PermissionError("checkpoints exist but none verifies; refuse to restart the fit silently")
        state, info = loaded
        if state.get("identity") != dict(identity):
            raise PermissionError("the checkpoint belongs to another spec, input or override; refuse to resume")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        progress = state["progress"]
        stopper = EarlyStopping.from_dict(progress["early_stopping"])
        restore_rng(state["rng"])
        best = progress["best"]
        best_ahead = best is not None and verify_checkpoint(best_path) != best["sha256"]
        event = {"utc": utc_now(), "checkpoint": {k: info[k] for k in ("step", "sha256", "which", "rejected")},
                 "resumed_after_epoch": progress["epoch"], "best_weights_ahead_of_checkpoint": best_ahead}
        if on_resume is not None:
            on_resume(event, progress)
    while progress["epoch"] < max_epochs and not stopper.should_stop:
        epoch = progress["epoch"] + 1
        epoch_index = epoch - 1
        model.train()
        sampler.set_epoch(epoch_index)
        started = time.perf_counter()
        batches: Iterator[Any] = iter(train_loader)
        losses, seen, steps = [], 0, 0
        while group := list(itertools.islice(batches, accumulation)):
            loss = optimizer_step(model, optimizer, group, device)
            if not math.isfinite(loss):
                raise RuntimeError("non-finite fine-tuning loss; stop and debug without changing the recipe")
            losses.append(loss)
            seen += sum(len(batch[0]) for batch in group)
            steps += 1
        if seen != n_train:
            raise RuntimeError("the training loader did not visit every training row exactly once")
        train_seconds = time.perf_counter() - started
        progress["global_step"] += steps
        started = time.perf_counter()
        metrics = evaluate(model)
        eval_seconds = time.perf_counter() - started
        improved = stopper.update(epoch, metrics["core_ap"])
        if improved:
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            digest = save_weights(best_path, weights)
            best_ahead = False
            progress["best"] = {"epoch": epoch, "file": BEST_WEIGHTS, "sha256": digest,
                                "state_sha256": state_sha256(weights),
                                "validation_select_core_ap": metrics["core_ap"],
                                "core_logits_sha256": metrics["core_logits_sha256"],
                                "logits_sha256": metrics["logits_sha256"], "per_head_ap": metrics["per_head_ap"]}
        progress["history"].append({
            "epoch": epoch, "optimizer_steps": steps, "train_images": seen,
            "train_loss_mean": float(np.mean(losses)), "train_seconds": train_seconds,
            "images_per_second": seen / train_seconds if train_seconds > 0 else None,
            "order_sha256": _order_hash(sampler, epoch_index),
            "validation_select_core_ap": metrics["core_ap"], "validation_select_loss": metrics["loss"],
            "validation_select_core_n": metrics["core_n"], "validation_select_core_positives": metrics["core_positives"],
            "validation_select_core_logits_sha256": metrics["core_logits_sha256"], "eval_seconds": eval_seconds,
            "improved": improved, "bad_epochs": stopper.bad_epochs})
        progress["epoch"], progress["position_in_epoch"] = epoch, 0
        progress["early_stopping"] = stopper.to_dict()
        state = {"identity": dict(identity), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "rng": capture_rng(), "progress": progress, "saved_utc": utc_now()}
        _, digest = save_checkpoint(folder, epoch, state, keep=KEEP_CHECKPOINTS)
        on_epoch(progress, digest)
        if on_checkpoint is not None:
            on_checkpoint()
    if best_ahead:
        raise RuntimeError(f"{BEST_WEIGHTS} does not match the early-stopping record after resume; refuse to finish")
    return progress, event


def _order_hash(sampler: Any, epoch_index: int) -> str | None:
    order = getattr(sampler, "order", None)
    if order is None:
        return None
    from cxr_audit.train.finetune_data import order_sha256

    return order_sha256(order(epoch_index))
