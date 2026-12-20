"""S07 ``finetune-full`` and the single fit entry point (ADR-0004 decisions 6-7, 22, 36; ``configs/v4/finetune.yaml``).

512-pixel canvases, intensity-only augmentation x[0.95, 1.05], no flips, masked unweighted BCE with logits over the
frozen heads, AdamW (weight decay 1e-4), constant learning rate, effective batch 32 by gradient accumulation over the
S04 microbatch, at most 40 epochs, early stopping on ``validation_select`` core-head AP (patience 8, min delta 1e-4),
strict IEEE FP32 with deterministic algorithms; per-epoch hash-verified checkpoints with RNG state; resume after
preemption. :func:`run_fit_spec` serves S06, S07 and S08 on the Modal L40S (``cxr_audit/cloud/modal_app.py``; PI
decision of 18 October 2026: S08 moved from the Colab L4 to Modal and the hardware bridge was dropped). The wave
builders of this module plan S07: W2 (the remaining full-train seeds and the v3 reference cell) and W2b (the
pretraining-sensitivity fine-tunes, after S05b).

Order inside :func:`run_fit_spec`: validate the spec against the container's configs; refuse unless the running
``cxr_audit`` sources hash to the spec's ``code.source_sha256`` (review 1103 finding 2); on Modal, check its heads
against the image's frozen head file; **refuse unless the Freeze 1 marker ``PROTOCOL_TAG.json`` verifies** (``validation_select`` outcomes; SPECIFICATION.md §12.6); return an already
completed fit unchanged; set and read back the numerics; verify every input hash (the canvases once per process);
build the cell from the hash-verified CheXpert trunk (or the ImageNet weights for ``rn50_gap_v3ref``); train or resume;
write the fit record; delete the full checkpoints, keeping only the selected weights, their sidecar and the record.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch

from cxr_audit._stub import stub
from cxr_audit.provenance.fit_record import FitRecord
from cxr_audit.provenance.fit_record import fit_id as make_fit_id
from cxr_audit.provenance.gating import (
    PROTOCOL_TAG,
    PartitionAccessError,
    require_partition_access,
)
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.provenance.status import utc_now
from cxr_audit.train.fit_spec import (
    PlanContext,
    SpecError,
    bind_selection,
    check_frozen_heads,
    default_wave_path,
    filter_specs,
    package_source_sha256,
    require_count,
    require_pinned_trunk,
    resolve,
    selected_learning_rates,
    validate_spec_item,
    write_wave,
)

IMPLEMENTED = True
PRETRAINED_TRUNK_SCHEMA = "cxr_audit.pretrained_trunk/1"
TEST_OVERRIDE_KEYS = ("canvas", "model_factory", "num_workers")
FIT_RECORD = "fit_record.json"


def require_implemented() -> None:
    """Refuse before any cloud submission while the fit loop is a stub (no money is spent on a stub)."""

    if not IMPLEMENTED:
        stub("S07", "§8.1 Image-only multi-label predictor (D26)", what="the fine-tuning loop (run_fit_spec)")


def require_protocol_tag(item: Mapping[str, Any], canvases_dir: Path) -> tuple[Path, str]:
    """Freeze 1 gate: ``PROTOCOL_TAG.json`` must exist, validate (``cxr_audit.provenance.gating``) and hash to the
    value planned into the spec. Returns (marker root, marker SHA-256)."""

    ref = item["inputs"]["protocol_tag"]
    path = resolve(canvases_dir, ref)
    if path.name != PROTOCOL_TAG:
        raise PartitionAccessError(f"inputs.protocol_tag must name {PROTOCOL_TAG}")
    require_partition_access("validation_select", path.parent, purpose="outcomes")
    digest = sha256_file(path)
    if digest != ref["sha256"]:
        raise PartitionAccessError(f"{PROTOCOL_TAG} differs from the marker the wave was planned under")
    return path.parent, digest


def configure_numerics(seed: int, recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Seeded strict IEEE FP32 with deterministic algorithms (before the first CUDA call); returns the read-back flags."""

    from cxr_audit.models.determinism import configure_determinism, ieee_fp32

    expected = str(recipe["numerics"]["cublas_workspace_config"])
    current = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if current not in (None, expected):
        raise PermissionError(f"CUBLAS_WORKSPACE_CONFIG is {current!r}, the recipe needs {expected!r}")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = expected
    flags = configure_determinism(seed)
    ok = (flags["deterministic_algorithms"] is True and flags["deterministic_warn_only"] is False
          and flags["cudnn_deterministic"] is True and flags["cudnn_benchmark"] is False and ieee_fp32(flags)
          and flags["cublas_workspace_config"] == expected
          and all(flags.get(k) in (None, "none", "ieee")
                  for k in ("fp32_precision", "cuda_matmul_fp32_precision", "cudnn_fp32_precision")))
    if not ok:
        raise PermissionError(f"the read-back numerics are not strict deterministic IEEE FP32: {flags}")
    return flags


def load_trunk(model: torch.nn.Module, path: Path, sha256: str, *, backbone: str, execution_form: str | None) -> None:
    """Load a hash-verified S05 trunk (and, for ``cnxt_gap``, its pretrained LayerNorm2d) into ``model``."""

    from cxr_audit.models.backbones import load_verified_state_dict

    payload = load_verified_state_dict(path, sha256)
    if payload.get("schema") != PRETRAINED_TRUNK_SCHEMA or payload.get("backbone") != backbone:
        raise PermissionError(f"{path.name}: not a {backbone} trunk of schema {PRETRAINED_TRUNK_SCHEMA}")
    if payload.get("execution_form") != execution_form:
        raise PermissionError(f"{path.name}: trained in execution form {payload.get('execution_form')!r}, "
                              f"the cell uses {execution_form!r}")
    model.trunk.load_state_dict(payload["trunk"], strict=True)
    norm = getattr(model.head, "norm", None)
    if norm is not None:
        if payload.get("pre_head_norm") is None:
            raise PermissionError(f"{path.name}: the GAP cell needs the pretrained LayerNorm2d, which the trunk lacks")
        norm.load_state_dict(payload["pre_head_norm"], strict=True)


def build_fit_model(item: Mapping[str, Any], canvases_dir: Path, models_cfg: Mapping[str, Any], *,
                    model_factory: Callable[[str, int], torch.nn.Module] | None = None) -> torch.nn.Module:
    """The cell of the spec with its initialisation; new layers get torch defaults under the already seeded RNG
    (``configs/v4/models.yaml`` ``new_layer_init``)."""

    from cxr_audit.models.factory import build_cell

    cell, backbone, init = item["cell"], item["backbone"], item["init"]
    n_heads = len(item["heads"])
    bb = models_cfg["backbones"][backbone]
    form = bb.get("execution_form")
    depth = float(bb.get("stochastic_depth_prob", 0.1))
    path = resolve(canvases_dir, init)
    if init["kind"] == "imagenet":
        if model_factory is not None:
            raise ValueError("the ImageNet initialisation has no test-size model")
        return build_cell(cell, n_heads, path, weights_sha256=init["sha256"], execution_form=form,
                          stochastic_depth_prob=depth)
    if model_factory is not None:
        model = model_factory(cell, n_heads)
    else:
        model = build_cell(cell, n_heads, None, execution_form=form, stochastic_depth_prob=depth)
    load_trunk(model, path, init["sha256"], backbone=backbone, execution_form=form)
    return model


def _backend_name(backend: Mapping[str, Any], item: Mapping[str, Any]) -> str:
    name = backend.get("name") if isinstance(backend, Mapping) else None
    if name != item["platform"]:
        raise PermissionError(f"this {item['platform']} spec cannot run on backend {name!r}")
    return str(name)


def _overrides(test_overrides: Mapping[str, Any] | None, backend_name: str) -> dict[str, Any]:
    overrides = dict(test_overrides or {})
    if overrides and (backend_name != "workstation" or set(overrides) - set(TEST_OVERRIDE_KEYS)):
        raise PermissionError(f"test-size overrides {sorted(overrides)} are for synthetic workstation tests only")
    return overrides


def remove_resume_state(fit_dir: Path) -> None:
    """After completion: delete every full checkpoint and stray temporary file; keep the selected weights, their
    sidecar and the fit record (PI decision of 18 October 2026: leftover storage is paid)."""

    from cxr_audit.train.finetune_loop import BEST_WEIGHTS, CHECKPOINT_DIR

    shutil.rmtree(fit_dir / CHECKPOINT_DIR, ignore_errors=True)
    keep = {BEST_WEIGHTS, BEST_WEIGHTS + ".sha256", FIT_RECORD}
    for path in fit_dir.iterdir():
        if path.name not in keep:
            shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)


def _metrics(item: Mapping[str, Any], progress: Mapping[str, Any], data: Any, overrides: Iterable[str],
             stopped_by: str | None) -> dict[str, Any]:
    history = list(progress.get("history", []))
    best = progress.get("best")
    recipe = item["recipe"]
    return {
        "selection": {**recipe["early_stopping"], "max_epochs": recipe["max_epochs"], "stopped_by": stopped_by},
        "history": history,
        "selection_trace": [h["validation_select_core_ap"] for h in history],
        "best": best,
        "n_train_rows": len(data.rows), "n_train_table_rows": len(data.train),
        "excluded_fold": data.fold, "n_excluded_fold_rows": int(data.n_excluded),
        "n_validation_select_rows": len(data.val),
        "train_rows_sha256": data.train_rows_sha256, "validation_select_rows_sha256": data.val_rows_sha256,
        "partitions_read": ["train", "validation_select"],
        "test_overrides": sorted(overrides),
    }


def run_fit_spec(item: dict[str, Any], *, canvases_dir: Path, runs_dir: Path, device: str, backend: dict[str, Any],
                 on_checkpoint: Callable[[], Any] | None = None,
                 test_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Train one fit spec (or resume it, or return it if already completed); returns its fit record as a plain dict.

    Writes only ``runs_dir/<run_id>/<fit_id>/``: the fit record, the selected weights with their sidecar and, while
    the fit runs, one full checkpoint (two only while the successor is written and verified). ``test_overrides`` (synthetic workstation tests only; never set by the
    Modal app): ``canvas`` (a smaller canvas), ``model_factory`` (a test-size cell) and ``num_workers``."""

    from cxr_audit.config import load_v4
    from cxr_audit.models.determinism import numeric_environment, precision_flags
    from cxr_audit.train.checkpoint import verify_checkpoint
    from cxr_audit.train.finetune_data import load_fit_data, make_loaders
    from cxr_audit.train.finetune_loop import (
        BEST_WEIGHTS,
        EarlyStopping,
        predict,
        run_training,
        validation_metrics,
    )
    from cxr_audit.train.pretrain_core import make_optimizer

    session_started, wall = utc_now(), time.perf_counter()
    finetune_cfg, models_cfg = load_v4("finetune"), load_v4("models")
    item = validate_spec_item(item, finetune=finetune_cfg, models=models_cfg)   # against the container's configs
    code_sha = package_source_sha256()
    if code_sha != item["code"]["source_sha256"]:
        raise PermissionError(f"{item['fit_id']}: this container's cxr_audit sources ({code_sha}) are not the ones "
                              f"the wave was planned with ({item['code']['source_sha256']}); refuse to train")
    backend_name = _backend_name(backend, item)
    overrides = _overrides(test_overrides, backend_name)
    if backend_name == "modal":
        check_frozen_heads(item)                             # the image's frozen head file, before any data access
    canvases_dir, runs_dir = Path(canvases_dir), Path(runs_dir)
    marker_root, marker_sha = require_protocol_tag(item, canvases_dir)          # Freeze 1, before any data access
    recipe = item["recipe"]
    spec_sha = sha256_json(item)
    fit_dir = runs_dir / item["run_id"] / item["fit_id"]
    record_path = fit_dir / FIT_RECORD
    previous = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
    if previous is not None:
        if previous.get("spec") != item:
            raise PermissionError(f"{record_path} belongs to another spec; refuse to resume or overwrite it")
        if previous.get("status") == "completed":
            if verify_checkpoint(fit_dir / BEST_WEIGHTS) != previous["outputs"].get("selected_weights"):
                raise RuntimeError(f"{item['fit_id']}: the completed fit's selected weights fail verification")
            remove_resume_state(fit_dir)            # a stop between the record and the clean-up leaves nothing behind
            if on_checkpoint is not None:
                on_checkpoint()
            return previous

    flags = configure_numerics(item["seed"], recipe)
    dev = torch.device(device)
    env = numeric_environment(dev)
    if dev.type == "cuda" and item["expected_gpu"] and env.get("gpu_name") != item["expected_gpu"]:
        raise PermissionError(f"this fit is pinned to {item['expected_gpu']!r}; the device is {env.get('gpu_name')!r}")
    env = {**env, "flags": flags, "precision": "fp32", "autocast": False}
    canvas = int(overrides.get("canvas", recipe["canvas"]))
    data = load_fit_data(item, canvases_dir, canvas=canvas, n_folds=int(finetune_cfg["crossfit"]["folds"]),
                         marker_root=marker_root)
    model = build_fit_model(item, canvases_dir, models_cfg, model_factory=overrides.get("model_factory")).to(dev)
    optimizer = make_optimizer(model, {"learning_rate": item["learning_rate"], "weight_decay": recipe["weight_decay"]})
    workers = int(overrides.get("num_workers", recipe["dataloader"]["num_workers"]))
    loaders = make_loaders(data, seed=item["seed"], microbatch=item["microbatch"], recipe=recipe, num_workers=workers)
    inputs = {**data.input_hashes, "protocol_tag": marker_sha, "init_weights": item["init"]["sha256"], "spec": spec_sha}
    identity = {"fit_id": item["fit_id"], "run_id": item["run_id"], "spec_sha256": spec_sha,
                "train_rows_sha256": data.train_rows_sha256, "n_train_rows": len(data.rows),
                "validation_select_rows_sha256": data.val_rows_sha256, "canvas": canvas,
                "test_overrides": sorted(overrides)}
    resume =dict(previous["resume"]) if previous else {"attempts": 0, "resumes": 0, "log": [], "sessions": []}
    resume["attempts"] = int(resume.get("attempts", 0)) + 1
    resume["sessions"] = [*resume.get("sessions", []),
                          {"started_utc": session_started, "gpu_name": env.get("gpu_name"),
                           "gpu_uuid": env.get("gpu_uuid"), "task_id": backend.get("task_id")}]
    created = previous["created_utc"] if previous else session_started

    def write(status: str, progress: Mapping[str, Any], outputs: Mapping[str, str], *, stopped_by: str | None = None,
              extra: Mapping[str, Any] | None = None) -> FitRecord:
        history = progress.get("history", [])
        best = progress.get("best")
        timings = {"session_started_utc": session_started, "session_wall_seconds": time.perf_counter() - wall,
                   "train_seconds": float(sum(h["train_seconds"] for h in history)),
                   "eval_seconds": float(sum(h["eval_seconds"] for h in history))}
        record = FitRecord(fit_id=item["fit_id"], stage=item["stage"], role=item["role"], backend=backend_name,
                           seed=item["seed"], cell_id=item["cell"], backbone=item["backbone"], fold=item["fold"],
                           learning_rate=item["learning_rate"], status=status, created_utc=created,
                           config_hashes=dict(item["config_hashes"]), inputs=dict(inputs), outputs=dict(outputs),
                           selected_epoch=best["epoch"] if best else None, epochs_run=int(progress.get("epoch", 0)),
                           metrics={**_metrics(item, progress, data, overrides, stopped_by), **dict(extra or {})},
                           numeric_environment=dict(env), git={**dict(item["code"]), "code_sha256": code_sha},
                           resume=dict(resume), timings=timings, run_id=item["run_id"], spec=dict(item),
                           backend_facts=dict(backend))
        if status in ("completed", "failed"):
            record.finish(status)
        record.write(record_path)
        return record

    def evaluate(net: torch.nn.Module) -> dict[str, Any]:
        logits = predict(net, loaders[2], dev)
        return validation_metrics(logits, data.val.labels, data.val.mask, data.heads)

    progress: dict[str, Any] = {"epoch": 0, "history": [], "best": None}
    latest: dict[str, Any] = {"progress": progress, "outputs": {}}

    def on_epoch(progress: dict[str, Any], digest: str) -> None:
        latest["progress"], latest["outputs"] = progress, {"last_checkpoint": digest}
        write("started", progress, latest["outputs"])

    def on_resume(event: dict[str, Any], loaded: dict[str, Any]) -> None:
        # Recorded and published before any resumed step: a resumed attempt that is itself preempted keeps this load
        # (SOP-05 §3). The explicit publication (runs_volume.commit on Modal) runs here, not only after the next
        # epoch; if it fails, the attempt stops before the first resumed optimizer step (review 2300 item 1).
        resume["log"] = [*resume.get("log", []), event]
        resume["resumes"] = int(resume.get("resumes", 0)) + 1
        latest["progress"], latest["outputs"] = loaded, {"last_checkpoint": event["checkpoint"]["sha256"]}
        write("started", loaded, latest["outputs"])
        if on_checkpoint is not None:
            on_checkpoint()

    if previous is None:
        write("started", progress, {})
    try:
        progress, _ = run_training(
            model=model, optimizer=optimizer, train_loader=loaders[0], sampler=loaders[1], evaluate=evaluate,
            n_train=len(data.rows), accumulation=item["accumulation"], max_epochs=recipe["max_epochs"],
            stopper=EarlyStopping(recipe["early_stopping"]["patience"], recipe["early_stopping"]["min_delta"]),
            fit_dir=fit_dir, identity=identity, device=dev, on_epoch=on_epoch, on_checkpoint=on_checkpoint,
            on_resume=on_resume)
    except PermissionError:
        raise
    except Exception as exc:
        write("failed", latest["progress"], latest["outputs"], extra={"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        loaders = None                       # shuts persistent data-loader workers down before the next fit
    best = progress["best"]
    if best is None or verify_checkpoint(fit_dir / BEST_WEIGHTS) != best["sha256"]:
        raise RuntimeError(f"{item['fit_id']}: the selected-epoch weights fail verification")
    es = progress["early_stopping"]
    stopped_by = "early_stopping" if es["bad_epochs"] >= es["patience"] else "max_epochs"
    env["flags_at_end"] = precision_flags()
    record = write("completed", progress, {"selected_weights": best["sha256"], "selected_state": best["state_sha256"]},
                   stopped_by=stopped_by, extra={"selected_weights_file": BEST_WEIGHTS})
    remove_resume_state(fit_dir)
    if on_checkpoint is not None:
        on_checkpoint()
    return record.to_dict()


# --------------------------------------------------------------------------------------------- S07 wave builders


def counts_check(ctx: PlanContext) -> dict[str, Any]:
    from cxr_audit.models.factory import CELL_IDS

    counts = ctx.study["counts"]
    require_count("cells", len(CELL_IDS), int(counts["cells"]))
    require_count("fine-tuning seeds", len(ctx.finetune["seeds"]), int(counts["seeds"]))
    return counts


def reference_cell(ctx: PlanContext, cell: str = "rn50_gap_v3ref") -> dict[str, Any]:
    ref = next(r for r in ctx.study["reference_cells"] if r["id"] == cell)
    if float(ref["learning_rate"]) != float(ctx.finetune["selected_lr"][cell]):
        raise SpecError(f"{cell}: study_v4.yaml and finetune.yaml disagree on the fixed learning rate")
    return ref


def build_full_train_wave(*, run_id: str, inputs: Any, selection: Mapping[str, Any] | None = None,
                          cells: Iterable[str] | None = None, seeds: Iterable[int] | None = None,
                          wave_id: str | None = None, **context: Any) -> dict[str, Any]:
    """W2 on Modal: the four factorial cells x the full-train seeds other than 17 (the S06 run at the selected rate
    *is* the seed-17 full-train encoder), plus the full-train fit of ``rn50_gap_v3ref`` (seed 17, 1e-4): 16 + 1."""

    from cxr_audit.models.factory import CELL_IDS

    ctx = PlanContext(inputs, **context)
    counts = counts_check(ctx)
    lrs = selected_learning_rates(ctx.finetune, selection)
    bound = bind_selection(selection, ctx, run_id=run_id)
    s17 = int(ctx.finetune["lr_selection"]["seed"])
    others =[int(s) for s in ctx.finetune["seeds"] if int(s) != s17]
    specs = [ctx.spec(run_id=run_id, stage="S07", role="full", platform="modal", cell=c, seed=s, fold=None,
                      learning_rate=lrs[c], pretrain_seed=17, fit_id=make_fit_id("S07", c, s),
                      lr_selection_sha256=bound)
             for c in CELL_IDS for s in others]
    ref = reference_cell(ctx)
    for s in ref["seeds"]:
        specs.append(ctx.spec(run_id=run_id, stage="S07", role="full", platform="modal", cell=ref["id"], seed=int(s),
                              fold=None, learning_rate=lrs[ref["id"]], pretrain_seed=None,
                              fit_id=make_fit_id("S07", ref["id"], int(s))))
    require_count("S07 W2", len(specs), int(counts["cells"]) * (int(counts["seeds"]) - 1) + len(ref["seeds"]))
    specs = filter_specs(specs, cells=cells, seeds=seeds)
    return ctx.wave(stage="S07", label="W2", run_id=run_id, platform="modal", specs=specs, wave_id=wave_id,
                    extra={"learning_rates": {c: lrs[c] for c in sorted(lrs)}, "lr_selection_sha256": bound})


def build_sensitivity_wave(*, run_id: str, inputs: Any, selection: Mapping[str, Any] | None = None,
                           cells: Iterable[str] | None = None, wave_id: str | None = None,
                           **context: Any) -> dict[str, Any]:
    """W2b on Modal (waits for S05b): ``cnxt_grid`` and ``cnxt_gap``, fine-tuning seed 17, from the ConvNeXt-T
    pretraining seeds 23 and 42, at each cell's selected learning rate: 4 fits (SPECIFICATION.md §8.1.3). The S06
    selection binds as for W2; the only change it allows, the pretraining-seed trunk, needs its own evidence
    (:func:`cxr_audit.train.fit_spec.require_pinned_trunk`)."""

    from cxr_audit.models.factory import CELL_IDS, CELLS

    ctx = PlanContext(inputs, **context)
    counts = counts_check(ctx)
    lrs = selected_learning_rates(ctx.finetune, selection)
    bound = bind_selection(selection, ctx, run_id=run_id)
    s17 = int(ctx.finetune["lr_selection"]["seed"])
    specs = []
    for backbone, pseeds in ctx.study["seeds"]["pretraining_variance_sensitivity"].items():
        for c in (c for c in CELL_IDS if CELLS[c].backbone == backbone):
            for p in pseeds:
                require_pinned_trunk(ctx, c, int(p))
                specs.append(ctx.spec(run_id=run_id, stage="S07", role="full", platform="modal", cell=c, seed=s17,
                                      fold=None, learning_rate=lrs[c], pretrain_seed=int(p),
                                      fit_id=make_fit_id("S07", f"{c}-pt{int(p)}", s17),
                                      lr_selection_sha256=bound))
    require_count("S07 W2b", len(specs), int(counts["pretraining_sensitivity_finetunes"]))
    specs = filter_specs(specs, cells=cells)
    return ctx.wave(stage="S07", label="W2b", run_id=run_id, platform="modal", specs=specs, wave_id=wave_id,
                    extra={"waits_for": "S05b (ConvNeXt-T pretraining seeds 23 and 42)", "lr_selection_sha256": bound})


def read_json(path: str | os.PathLike[str] | None) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def finetune_full(*, run_id: str | None = None, cell: str | None = None, seed: int | None = None,
                  bridge: bool = False, sensitivity: bool = False, plan: bool = False, inputs: str | None = None,
                  selection: str | None = None, out: str | None = None, **_: Any) -> dict[str, Any]:
    """S07 CLI: ``--plan --inputs <file> [--selection <S06 file>]`` writes the W2 wave spec (``--sensitivity``: W2b).
    Fits run only in the Modal app, never from this command."""

    if bridge:
        raise PermissionError("the hardware bridge was dropped (PI decision of 18 October 2026: every fine-tune runs "
                              "on the Modal L40S)")
    if not plan:
        raise PermissionError("S07 fits run from a planned wave in the Modal app (--mode wave): use "
                              "--plan --inputs <file> [--selection <file>] to write the wave spec")
    if not run_id or not inputs:
        raise PermissionError("--run-id and --inputs are required to plan a wave")
    kwargs: dict[str, Any] = {"run_id": run_id, "inputs": inputs, "selection": read_json(selection),
                              "cells": [cell] if cell else None}
    if sensitivity:
        payload = build_sensitivity_wave(**kwargs)
    else:
        payload = build_full_train_wave(**kwargs, seeds=[seed] if seed else None)
    path = write_wave(payload, out or default_wave_path(run_id, payload["wave_id"]))
    return {"stage": "S07", "wave": payload["wave"], "wave_id": payload["wave_id"], "platform": payload["platform"],
            "n_specs": payload["n_specs"], "path": str(path)}
