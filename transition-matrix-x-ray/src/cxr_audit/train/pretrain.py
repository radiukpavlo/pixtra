"""S05 CheXpert-only pretraining under the D54 recipe lock; no cloud operations."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cxr_audit.config import load_v4, repo_root, section_hashes
from cxr_audit.data.chexpert import COMPETITION, OBSERVATIONS
from cxr_audit.models.determinism import ieee_fp32, numeric_environment
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.provenance.manifest import git_state
from cxr_audit.provenance.status import fsync_dir, utc_now, write_json_atomic
from cxr_audit.train.checkpoint import list_checkpoints, save_weights, verify_checkpoint
from cxr_audit.train.pretrain_core import (
    build_pretraining_model,
    configure_pretraining,
    measured_batch,
)
from cxr_audit.train.pretrain_data import CanvasCache, CanvasDataset, epoch_order
from cxr_audit.train.pretrain_loop import StopSignal, fit_epochs
from cxr_audit.train.recipe_lock import require_recipe_lock


def _loader(dataset, batch: int, seed: int, *, workers: int = 4):
    return DataLoader(dataset, batch_size=batch, shuffle=False, drop_last=False,
                      num_workers=workers, pin_memory=True,
                      generator=torch.Generator().manual_seed(seed),
                      **({"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}))


def monitor_validation(model, cache, models, microbatch: int, device) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score
    dataset = CanvasDataset(cache, cache.valid_ids, seed=0, epoch=0, augmentation=None,
                            mean=models["input"]["mean"], std=models["input"]["std"])
    logits, labels, masks = [], [], []
    model.eval()
    with torch.inference_mode():
        for x, y, mask in _loader(dataset, microbatch, 0, workers=0):
            logits.append(model(x.to(device)).cpu().numpy())
            labels.append(y.numpy())
            masks.append(mask.numpy())
    scores, labels, masks = (np.concatenate(a) for a in (logits, labels, masks))
    if not np.isfinite(scores).all():
        raise RuntimeError("non-finite monitoring predictions")
    per_head = {}
    for name in COMPETITION:
        col = OBSERVATIONS.index(name)
        keep = masks[:, col]
        y = labels[keep, col]
        per_head[name] = float(roc_auc_score(y, scores[keep, col])) if len(np.unique(y)) == 2 else None
    mean = float(np.mean(list(per_head.values()))) if all(v is not None for v in per_head.values()) else None
    if mean is None:
        raise PermissionError("a required CheXpert monitoring AUROC is undefined; stop and debug, never retune")
    return {"competition_auroc": per_head, "mean_auroc": mean, "purpose": "monitoring_only_no_selection"}


def _archive(trunk_path: Path, digest: str, archive: Path) -> Path:
    archive.mkdir(parents=True, exist_ok=True)
    target, tmp = archive / "trunk.pt", archive / ".trunk.pt.tmp"
    with open(trunk_path, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
    if sha256_file(tmp) != digest:
        raise RuntimeError("archive trunk copy failed SHA-256 verification")
    tmp.replace(target)
    fsync_dir(archive)
    return target


def pretrain_chexpert(*, backbone: str | None = None, seed: int | None = None, run_id: str | None = None,
                      precision: str = "fp32", gpu_isolation_checked: bool = False, canvases: str | None = None,
                      labels: str | None = None, out: str | None = None, resume: bool = False,
                      status_only: bool = False, isolation_report: str | None = None, **_: Any) -> dict[str, Any]:
    lock = require_recipe_lock()  # before CUDA, data, or checkpoint access, on every start and resume
    cfg, models = load_v4("pretraining"), load_v4("models")
    if not run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,120}", run_id):
        raise ValueError("--run-id must be a simple local run identifier")
    if status_only:
        fits = []
        for run in cfg["runs"]:
            fit = f"{run['backbone']}_seed{run['seed']}"
            path = repo_root() / "artifacts" / run_id / "pretrain" / fit / "fit_record.json"
            record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            fits.append({"fit_id": fit, "backbone": run["backbone"], "seed": run["seed"], "part": run["part"],
                         "status": record.get("status", "not_started"),
                         "has_checkpoint": bool(list_checkpoints(Path("/ckpt") / run_id / "pretrain" / fit))})
        return {"run_id": run_id, "fits": fits}
    if (backbone, seed) not in {(r["backbone"], r["seed"]) for r in cfg["runs"]}:
        raise PermissionError("select one of the four prespecified S05 runs")
    if precision != "fp32" or not gpu_isolation_checked:
        raise PermissionError("S05 requires strict FP32 and a passing host GPU-isolation check")
    if labels is not None:
        raise PermissionError("S05 reads only the sealed S02 index; a separate label override is forbidden")
    if not isolation_report:
        raise PermissionError("--isolation-report is required to preserve the passing host check")
    isolation = Path(isolation_report).read_text(encoding="utf-8-sig")
    if not any(line.startswith("ISOLATED:") for line in isolation.splitlines()):
        raise PermissionError("host isolation report does not record a passing check")
    if not os.path.ismount("/ckpt") or not os.path.ismount("/archive"):
        raise PermissionError("the host /ckpt and /archive bind mounts are required")
    git = git_state()
    if git["dirty"] is not False:
        raise PermissionError("commit reviewed changes before S05; a dirty or unknown tree cannot produce a reportable fit")
    microbatch, accumulation = measured_batch(cfg, backbone)
    fit_id = f"{backbone}_seed{seed}"
    checkpoint_dir = Path("/ckpt") / run_id / "pretrain" / fit_id
    output = Path(out) if out else repo_root() / "artifacts" / run_id / "pretrain" / fit_id
    record_path, trunk_path = output / "fit_record.json", output / "trunk.pt"
    with StopSignal() as stop:
        cache = CanvasCache(canvases or "/cache/canvases/chexpert384", cfg)
        if cache.manifest_sha256 != lock["canvas_cache"]["manifest_sha256"]:
            raise PermissionError("S05 requires the same locked canvas and eligibility set for all four fits")
        identity = {"run_id": run_id, "fit_id": fit_id, "recipe_lock_sha256": lock["marker_sha256"],
                    "canvas_manifest_sha256": cache.manifest_sha256, "microbatch": microbatch,
                    "accumulation": accumulation, "backbone": backbone, "seed": seed}
        previous = None
        if record_path.is_file():
            previous = json.loads(record_path.read_text(encoding="utf-8"))
            if previous.get("identity") != identity:
                raise PermissionError("existing fit record belongs to different inputs or recipe")
            if previous.get("status") == "completed":
                if verify_checkpoint(trunk_path) != previous.get("trunk_sha256"):
                    raise PermissionError("completed trunk fails verification")
                return {"stage": "S05", "fit_id": fit_id, "status": "already_completed",
                        "trunk_sha256": previous["trunk_sha256"]}
        if stop.requested:
            return {"stage": "S05", "status": "paused_before_training"}
        configure_pretraining(seed)
        device = torch.device("cuda")
        environment = numeric_environment(device)
        if ("GTX 1080" not in environment["gpu_name"] or environment["gpu_capability"] != "6.1"
                or not ieee_fp32(environment["flags"])):
            raise PermissionError("S05 requires the GTX 1080 in strict IEEE FP32")
        model = build_pretraining_model(backbone, models).to(device)
        started = time.perf_counter()
        record = {"stage": "S05", "fit_id": fit_id, "run_id": run_id, "purpose": "pretrain", "status": "running",
                  "identity": identity, "started_utc": previous["started_utc"] if previous else utc_now(),
                  "code_commit": git["commit"], "git": git,
                  "environment": environment, "backend": "local", "precision": precision,
                  "gpu_isolation": {"output": isolation, "sha256": sha256_file(isolation_report)},
                  "config_section_hashes": section_hashes(cfg), "uv_lock_sha256": lock["uv_lock_sha256"],
                  "input_hashes": {"canvas_manifest": cache.manifest_sha256, "recipe_lock": lock["marker_sha256"],
                                   "index": cache.manifest["index_sha256"],
                                   "imagenet": models["backbones"][backbone]["sha256"]},
                  "uploads": "blocked_until_HG-9; this stage has no upload code"}
        write_json_atomic(record_path, record)

        def training_loader(epoch, position):
            order = epoch_order(cache.train_ids, seed, epoch)[position:]
            ds = CanvasDataset(cache, order, seed=seed, epoch=epoch,
                               augmentation=cfg["augmentation"]["intensity_scale_uniform"],
                               mean=models["input"]["mean"], std=models["input"]["std"])
            return _loader(ds, microbatch, seed + epoch)

        outcome = fit_epochs(model=model, cfg=cfg, loader_factory=training_loader,
                             monitor=lambda net, epoch: monitor_validation(net, cache, models, microbatch, device),
                             n_train=len(cache.train_ids), microbatch=microbatch, accumulation=accumulation,
                             folder=checkpoint_dir, identity=identity, device=device, resume=resume,
                             stop_requested=lambda: stop.requested)
        record.update(outcome, session_wall_seconds=time.perf_counter() - started, ended_utc=utc_now())
        record["resumes"] = len(outcome["resume_log"])
        if outcome["status"] == "trained":
            final = outcome["history"][-1]["mean_auroc"]
            if final is None or final < cfg["monitoring"]["sanity_floor"]["final_mean_auroc_at_least"]:
                record["status"] = "failed_sanity_floor"
                write_json_atomic(record_path, record)
                raise PermissionError("final CheXpert monitoring AUROC failed the 0.80 sanity floor; debug, never retune")
            norm = model.head.norm
            payload = {"schema": "cxr_audit.pretrained_trunk/1", "identity": identity,
                       "backbone": backbone, "trunk": {k: v.cpu() for k, v in model.trunk.state_dict().items()},
                       "pre_head_norm": {k: v.cpu() for k, v in norm.state_dict().items()} if norm else None,
                       "execution_form": models["backbones"][backbone].get("execution_form")}
            digest = save_weights(trunk_path, payload)
            archive = Path("/archive/pretraining") / run_id / fit_id
            target = _archive(trunk_path, digest, archive)
            record.update(status="completed", trunk_sha256=digest, archive_path=str(target))
            write_json_atomic(archive / "fit_record.json", record)
        write_json_atomic(record_path, record)
        return {k: record[k] for k in ("stage", "fit_id", "status", "training_seconds", "history", "resumes")}
