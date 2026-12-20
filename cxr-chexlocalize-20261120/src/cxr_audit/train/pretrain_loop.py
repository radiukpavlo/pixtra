"""Optimizer-step recovery for S05; synthetic CPU tests exercise the same loop."""
from __future__ import annotations

import itertools
import json
import math
import signal
import time
from pathlib import Path
from typing import Any

import torch

from cxr_audit.provenance.status import utc_now, write_json_atomic
from cxr_audit.train.checkpoint import list_checkpoints, load_latest, save_checkpoint
from cxr_audit.train.pretrain_core import (
    capture_rng,
    make_optimizer,
    make_scheduler,
    optimizer_step,
    restore_rng,
)


class StopSignal:
    def __init__(self):
        self.requested = False
        self.previous = {}

    def __enter__(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.previous[sig] = signal.signal(sig, self._handle)
        return self

    def _handle(self, signum, frame):
        self.requested = True

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


def fit_epochs(*, model, cfg, loader_factory, monitor, n_train: int, microbatch: int, accumulation: int,
               folder: Path, identity: dict[str, Any], device: torch.device, resume: bool,
               stop_requested=lambda: False, stop_after_steps: int | None = None) -> dict[str, Any]:
    """The CLI never exposes numeric overrides or ``stop_after_steps`` (synthetic interruption test only)."""
    optimizer = make_optimizer(model, cfg)
    total = math.ceil(n_train / (microbatch * accumulation)) * cfg["epochs"]
    scheduler = make_scheduler(optimizer, total, cfg)
    progress = {"epoch": 0, "position_in_epoch": 0, "global_step": 0,
                "training_seconds": 0.0, "history": [], "resume_log": []}
    if resume:
        loaded = load_latest(folder)
        if loaded is None:
            raise PermissionError("no checkpoint verifies; refuse to silently restart a resumed fit")
        state, info = loaded
        if state.get("identity") != identity or state.get("total_steps") != total:
            raise PermissionError("checkpoint belongs to a different recipe, input, run or batch setting")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        progress = state["progress"]
        restore_rng(state["rng"])
        log_path = folder / "resume_log.json"
        events = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else progress["resume_log"]
        heartbeat_path = folder / "heartbeat.json"
        heartbeat = json.loads(heartbeat_path.read_text(encoding="utf-8")) if heartbeat_path.exists() else {}
        events.append({"utc": utc_now(), "checkpoint": info, "cause": "unknown",
                       "previous_checkpoint_reason": state.get("save_reason"), "training_seconds_lost": None,
                       "training_seconds_lost_lower_bound": max(0, heartbeat.get("training_seconds", 0)
                                                                  - progress["training_seconds"]),
                       "loss_note": "Exact work since the last durable progress update is unknown after an abrupt cut."})
        progress["resume_log"] = events
        write_json_atomic(log_path, events)  # survives falling back to a checkpoint predating this resume
    elif list_checkpoints(folder):
        raise PermissionError("checkpoints exist; use --resume rather than overwrite the fit")

    def save(reason):
        state = {"identity": identity, "total_steps": total, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "rng": capture_rng(), "progress": progress, "save_reason": reason, "saved_utc": utc_now()}
        path, digest = save_checkpoint(folder, progress["global_step"], state,
                                       keep=cfg["checkpointing"]["keep_last"])
        write_json_atomic(folder / "progress.json", {**progress, "checkpoint": path.name,
                                                     "checkpoint_sha256": digest, "save_reason": reason})

    if not resume:
        save("initial")
    saved_training_seconds = progress["training_seconds"]
    steps_this_session = 0
    for epoch in range(progress["epoch"], cfg["epochs"]):
        model.train()
        loader = loader_factory(epoch, progress["position_in_epoch"])
        batches = iter(loader)
        while progress["position_in_epoch"] < n_train:
            if stop_requested():
                save("safe_stop")
                return {"status": "paused", **progress}
            started = time.perf_counter()
            group = list(itertools.islice(batches, accumulation))
            if not group:
                raise RuntimeError("training loader ended before every pinned train image was consumed")
            loss = optimizer_step(model, optimizer, group, device)
            if not math.isfinite(loss):
                raise RuntimeError("non-finite S05 loss; stop and debug without changing the recipe")
            scheduler.step()
            progress["position_in_epoch"] += sum(len(batch[0]) for batch in group)
            progress["global_step"] += 1
            steps_this_session += 1
            progress["training_seconds"] += time.perf_counter() - started
            if progress["global_step"] % 50 == 0:
                print(f"S05: epoch {epoch + 1}, step {progress['global_step']}/{total}, loss {loss:.5f}", flush=True)
                write_json_atomic(folder / "heartbeat.json", {"step": progress["global_step"],
                                                              "training_seconds": progress["training_seconds"]})
            pause = stop_requested() or (stop_after_steps is not None and steps_this_session >= stop_after_steps)
            due = progress["training_seconds"] - saved_training_seconds >= 60 * cfg["checkpointing"]["every_minutes_of_training"]
            if pause or due:
                save("safe_stop" if pause else "periodic")
                saved_training_seconds = progress["training_seconds"]
            if pause:
                return {"status": "paused", **progress}
        if progress["position_in_epoch"] != n_train:
            raise RuntimeError("training loader consumed an unexpected number of rows")
        save("epoch_end_before_monitoring")
        progress["history"].append({"epoch": epoch + 1, **monitor(model, epoch)})
        progress["epoch"], progress["position_in_epoch"] = epoch + 1, 0
        save("epoch_end")
        saved_training_seconds = progress["training_seconds"]
        if stop_requested() and progress["epoch"] < cfg["epochs"]:
            return {"status": "paused", **progress}
    latest = load_latest(folder)
    if latest is None:
        raise RuntimeError("no verified final checkpoint")
    return {"status": "trained", "checkpoint_sha256": latest[1]["sha256"], **progress}
