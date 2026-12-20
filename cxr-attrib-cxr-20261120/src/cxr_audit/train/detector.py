"""S09 ``detector-train``: Faster R-CNN (ResNet-50 FPN, one foreground class), seed 17 (SPECIFICATION.md §8.4;
``configs/base_model/detector.yaml``; SOP-06 S09, Modal wave W4). Uses the deterministic RoIAlign backward of
``scripts/stress/deterministic_ops.py`` (ported unchanged to ``cxr_audit.models.roi_align``).

**Recipe [PRESPEC].** Constructed by torchvision's builder exactly as §8.4 states (``cxr_audit.train.detector_model``);
letterboxed RGB canvases in [0, 1], normalised once by the detector transform; official core-finding boxes in the
512-pixel letterbox frame; SGD (learning rate 0.005, momentum 0.9, weight decay 0.0005) over the trainable parameters,
constant learning rate, effective batch 8 by gradient accumulation over the measured microbatch (the final partial
group divides by its actual count, as for the classifiers), 30 epochs, primary seed 17, strict IEEE FP32 with
deterministic algorithms (the numerics of ``configs/v4/finetune.yaml``, the same container rules). No augmentation and
no early stopping are specified, so there are none: the fit trains for the fixed 30 epochs and keeps the last epoch's
weights. The detector keeps its ImageNet backbone (no CheXpert pretraining) and never shares weights with a
classifier. Its detection score threshold is not chosen here: §8.4 tunes it only on ``validation_select``, after this
fit, and S09 reads no ``validation_select`` table.

Order inside :func:`run_detector_spec` (as :func:`cxr_audit.train.finetune.run_fit_spec`): validate the spec against
the container's configs; refuse unless the running ``cxr_audit`` sources hash to the spec's ``code.source_sha256``; on
Modal, check its heads against the image's frozen head file; refuse unless the Freeze 1 marker ``PROTOCOL_TAG.json``
verifies (S09 is gated by Freeze 1); refuse unless the V1 initializer matches its independently authenticated pinned
full SHA-256 (none is pinned yet); return an already completed fit unchanged; set and read back the numerics; load
the inputs (the localization-status and S03 acceptance receipts first, before any payload; ``train`` canvases only);
build the detector from the verified V1 weights; train or resume from the single retained hash-verified checkpoint,
recording and explicitly publishing every checkpoint load before the resumed attempt trains (SOP-05 §3); write the fit
record; delete the full checkpoint, keeping the final weights, their sidecar, the resolved constructor defaults and
the record.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cxr_audit.config import load_v4, load_yaml, repo_root
from cxr_audit.provenance.fit_record import FitRecord
from cxr_audit.provenance.fit_record import fit_id as make_fit_id
from cxr_audit.provenance.hashing import is_sha256, sha256_file, sha256_json
from cxr_audit.provenance.status import utc_now
from cxr_audit.train.detector_model import (
    ARCHITECTURE,
    BACKBONE_ENUM,
    BASE_CLASS_KEYS,
    DOWNSAMPLE_FORM,
    ROI_ALIGN_FORM,
    weights_file_name,
    weights_hash_prefix,
)
from cxr_audit.train.fit_spec import (
    PLATFORM_GPU,
    PROTOCOL_TAG_PATH,
    PlanContext,
    SpecError,
    _file_ref,
    _input_ref,
    check_frozen_heads,
    check_heads,
    default_wave_path,
    package_source_sha256,
    resolve,
    safe_id,
    write_wave,
)

IMPLEMENTED = True
DETECTOR_SPEC_SCHEMA = "cxr_audit.detector_fit_spec/1"
DETECTOR_CONFIG = "configs/base_model/detector.yaml"
DETECTOR_KEY = "frcnn_r50_fpn"
DETECTOR_BACKBONE = "resnet50"
IMAGENET_KEY = "resnet50_detector"         # the inputs document's ``imagenet`` entry of the V1 backbone file
# configs/v4/models.yaml ``detector_initializers.resnet50_v1`` pin (Codex disposition 20261020-1220), set only by a
# dated amendment. Never under ``backbones``: the S05 recipe lock hashes ``backbones``, ``input`` and
# ``new_layer_init`` (train/recipe_lock.py model_inputs_sha256).
V1_PIN_SECTION = "detector_initializers"
V1_PIN_KEY = "resnet50_v1"
_LOCKED_PIN_KEYS = (V1_PIN_KEY, "resnet50_detector_v1")         # names a pin must never take under ``backbones``
MICROBATCH_KEY = "detector"                # the inputs document's ``microbatch`` entry (S04 memory probe), by role:
                                           # never the classifiers' ``resnet50`` entry, though the backbone is shared
DETECTOR_INPUTS = ("canvas_manifest", "train_rows", "protocol_tag")
WAVE_LABEL = "W4"                          # SOP-01 / SOP-06: W4 = S09 detector-train
FIT_RECORD = "fit_record.json"
WEIGHTS = "detector_weights.pt"
RESOLVED = "detector_resolved.yaml"
CHECKPOINT_DIR = "checkpoints"
KEEP_CHECKPOINTS = 1
TEST_OVERRIDE_KEYS = ("canvas", "epochs", "model_factory", "num_workers")
INPUT_FORM = "letterboxed_rgb_0_1_detector_transform_normalizes_once"
TARGETS = "official_core_finding_boxes_mapped_to_letterbox_frame"
EXCLUSIONS = "positives_with_any_unlocalized_core_finding_excluded_and_counted"
MICROBATCH_SELECTION = "measured_memory_probe_100_images"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SpecError(message)


def load_detector_config(root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    return load_yaml(Path(root) / DETECTOR_CONFIG if root is not None else repo_root() / DETECTOR_CONFIG)


def detector_recipe(detector: Mapping[str, Any], finetune: Mapping[str, Any]) -> dict[str, Any]:
    """The explicit recipe of ``configs/base_model/detector.yaml`` (plus the strict-FP32 numerics of
    ``configs/v4/finetune.yaml``); refuses any value this code does not implement, so a config change can never be
    silently ignored."""

    builder, base = detector.get("builder_args") or {}, detector.get("base_class_kwargs") or {}
    training = detector.get("training") or {}
    _require(detector.get("architecture") == ARCHITECTURE, f"the detector code implements {ARCHITECTURE} only")
    _require(set(builder) == {"weights", "weights_backbone", "trainable_backbone_layers", "num_classes"}
             and builder["weights"] is None and builder["weights_backbone"] == BACKBONE_ENUM
             and builder["num_classes"] == 2 and type(builder["trainable_backbone_layers"]) is int
             and 0 <= builder["trainable_backbone_layers"] <= 5,
             f"builder_args must be weights null, weights_backbone {BACKBONE_ENUM}, one foreground class "
             "(num_classes 2) and an integer trainable_backbone_layers (§8.4)")
    _require(set(base) == set(BASE_CLASS_KEYS), f"base_class_kwargs must hold exactly {BASE_CLASS_KEYS}")
    _require(detector.get("input") == INPUT_FORM and detector.get("targets") == TARGETS
             and detector.get("exclusions") == EXCLUSIONS,
             "the detector code implements the §8.4 input, target and exclusion rules only")
    _require(detector.get("shared_weights_with_classifier") is False, "classification and localization never share "
                                                                      "trained weights (§8.4)")
    _require(detector.get("score_threshold_selection") == "validation_select_only",
             "the detection score threshold is tuned only on validation_select (§8.4)")
    _require(training.get("optimizer") == "sgd" and training.get("schedule") == "constant",
             "the detector code implements SGD with a constant learning rate only")
    _require(training.get("execution_form") == {"roi_align_backward": ROI_ALIGN_FORM,
                                                "strided_1x1_downsample": DOWNSAMPLE_FORM},
             "the detector code implements the two §8.4 deterministic execution forms only")
    _require(training.get("microbatch_selection") == MICROBATCH_SELECTION,
             "the detector microbatch comes from the measured memory probe")
    canvas = int(finetune["input"]["canvas"])
    _require(int(base["min_size"]) == int(base["max_size"]) == canvas,
             f"the detector transform keeps the {canvas}-pixel letterboxed canvas (min_size = max_size = canvas)")
    num = finetune["numerics"]
    _require(num.get("precision") == "fp32_strict_ieee" and num.get("tf32") == "disabled"
             and num.get("float32_matmul_precision") == "highest" and num.get("deterministic_algorithms") is True
             and num.get("cudnn_benchmark") is False and bool(num.get("cublas_workspace_config")),
             "the detector numerics must be strict IEEE FP32 with deterministic algorithms")
    effective, epochs, seed = training.get("effective_batch"), training.get("epochs"), training.get("seed_primary")
    _require(all(type(v) is int and v > 0 for v in (effective, epochs, seed)),
             "effective_batch, epochs and seed_primary must be positive integers")
    rates = [training.get(k) for k in ("learning_rate", "momentum", "weight_decay")]
    _require(all(isinstance(v, float) and math.isfinite(v) and v >= 0 for v in rates) and rates[0] > 0,
             "learning_rate, momentum and weight_decay must be finite non-negative floats")
    return {
        "architecture": ARCHITECTURE, "builder_args": dict(builder), "base_class_kwargs": dict(base), "canvas": canvas,
        "input": INPUT_FORM, "targets": TARGETS, "exclusions": EXCLUSIONS, "augmentation": "none",
        "optimizer": "sgd", "learning_rate": rates[0], "momentum": rates[1], "weight_decay": rates[2],
        "effective_batch": effective, "epochs": epochs, "schedule": "constant", "seed": seed,
        "selection": "final_epoch", "execution_form": dict(training["execution_form"]),
        "microbatch_selection": MICROBATCH_SELECTION,
        "dataloader": {k: training["dataloader"][k] for k in sorted(training["dataloader"])},
        "numerics": {k: num[k] for k in sorted(num)},
        "score_threshold_selection": "validation_select_only",
    }


def detector_config_hashes(detector: Mapping[str, Any], finetune: Mapping[str, Any]) -> dict[str, Any]:
    return {"detector": sha256_json(detector),
            "finetune": {s: sha256_json(finetune[s]) for s in ("input", "numerics")}}


def require_v1_initializer(item: Mapping[str, Any], path: Path, models: Mapping[str, Any] | None = None) -> None:
    """The V1 detector initializer must match an independently authenticated full SHA-256, file name and byte count
    pinned in ``configs/v4/models.yaml`` (``detector_initializers.resnet50_v1``, set only by a dated amendment together
    with its HG-9 package entry; review 2300 contract item 2). The staged file's own digest and torchvision's published
    8-hex prefix are consistency checks, not trusted provenance. Without the pin every fit is refused here, before
    any data access; no digest is invented. A pin under ``backbones`` is refused: it would change the S05
    locked ``model_inputs_sha256``."""

    models = models if models is not None else load_v4("models")
    if any(key in (models.get("backbones") or {}) for key in _LOCKED_PIN_KEYS):
        raise PermissionError(f"init: the V1 detector initializer is pinned under configs/v4/models.yaml backbones, "
                              f"which the S05 recipe lock hashes; pin it as {V1_PIN_SECTION}.{V1_PIN_KEY}; nothing is "
                              "trained")
    pin = (models.get(V1_PIN_SECTION) or {}).get(V1_PIN_KEY)
    if not isinstance(pin, Mapping):
        raise PermissionError(f"init: no independently authenticated full SHA-256 of the ImageNet V1 detector "
                              f"initializer is pinned (configs/v4/models.yaml {V1_PIN_SECTION}.{V1_PIN_KEY}); the staged "
                              f"file's own hash and torchvision's prefix {weights_hash_prefix()} are not trusted "
                              "provenance; nothing is trained")
    if (pin.get("file") != weights_file_name() or pin.get("sha256") != item["init"]["sha256"]
            or not path.is_file() or path.stat().st_size != pin.get("bytes")):
        raise PermissionError("init: the fit spec's V1 initializer differs from the pinned file name, full SHA-256 or "
                              "byte count")


def check_detector_microbatch(microbatch: Any, recipe: Mapping[str, Any]) -> tuple[int, int]:
    effective = int(recipe["effective_batch"])
    _require(type(microbatch) is int and microbatch >= 1 and effective % microbatch == 0,
             f"the detector microbatch must be a positive integer that divides the effective batch {effective}")
    return microbatch, effective // microbatch


def validate_detector_spec(item: Mapping[str, Any], *, detector: Mapping[str, Any] | None = None,
                           finetune: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check one S09 spec against the frozen configuration; returns it unchanged. Raises :class:`SpecError`."""

    detector = dict(detector) if detector is not None else load_detector_config()
    finetune = dict(finetune) if finetune is not None else load_v4("finetune")
    recipe = detector_recipe(detector, finetune)
    _require(isinstance(item, Mapping) and item.get("schema") == DETECTOR_SPEC_SCHEMA,
             f"a detector fit spec needs schema {DETECTOR_SPEC_SCHEMA}")
    safe_id(item.get("fit_id"), "fit_id")
    safe_id(item.get("run_id"), "run_id")
    _require(item.get("stage") == "S09" and item.get("role") == "detector", "a detector spec is stage S09, role detector")
    platform = item.get("platform")
    _require(platform in PLATFORM_GPU and item.get("expected_gpu") == PLATFORM_GPU[platform],
             f"detector fits run on the pinned GPU of their platform ({PLATFORM_GPU})")
    seed = item.get("seed")
    _require(type(seed) is int and seed == recipe["seed"], f"the detector has the primary seed {recipe['seed']} only")
    _require(item.get("fit_id") == make_fit_id("S09", DETECTOR_KEY, seed), "the detector fit id is derived, not chosen")
    _require(item.get("model") == DETECTOR_KEY and item.get("backbone") == DETECTOR_BACKBONE,
             f"the S09 network is {DETECTOR_KEY} on {DETECTOR_BACKBONE}")
    _require(item.get("fold") is None, "the detector trains on the full train split (no fold)")
    lr = item.get("learning_rate")
    _require(isinstance(lr, float) and lr == recipe["learning_rate"], "the detector keeps the fixed learning rate")
    init = item.get("init")
    _require(isinstance(init, Mapping) and set(init) == {"kind", "key", "path", "sha256"}
             and init.get("kind") == "imagenet_v1" and init.get("key") == IMAGENET_KEY,
             f"the detector starts from the ImageNet V1 backbone ({BACKBONE_ENUM}) only, no CheXpert pretraining")
    ref = _file_ref(init, "init")
    public = f"imagenet/{DETECTOR_BACKBONE}/{weights_file_name()}"
    _require(ref["path"] == public, f"the public V1 backbone weights are staged as {public}")
    _require(ref["sha256"].startswith(weights_hash_prefix()),
             f"the V1 weights' SHA-256 must start with torchvision's published prefix {weights_hash_prefix()}")
    _, accumulation = check_detector_microbatch(item.get("microbatch"), recipe)
    _require(item.get("accumulation") == accumulation, "accumulation must equal effective batch / microbatch")
    check_heads(item.get("heads"))
    _require(is_sha256(item.get("heads_frozen_sha256")), "heads_frozen_sha256 must bind the frozen head file")
    _require(is_sha256(item.get("fold_manifest_sha256")), "fold_manifest_sha256 must bind the accepted S01 folds")
    inputs = item.get("inputs")
    _require(isinstance(inputs, Mapping) and set(inputs) == set(DETECTOR_INPUTS),
             f"detector inputs must hold exactly {DETECTOR_INPUTS} (no validation_select table)")
    for name in DETECTOR_INPUTS:
        _input_ref(name, inputs[name], f"inputs.{name}")
    _require(inputs["protocol_tag"]["path"] == PROTOCOL_TAG_PATH, f"inputs.protocol_tag travels as {PROTOCOL_TAG_PATH}")
    _require(item.get("partitions") == {"train": "train"}, "the detector reads the train split only")
    _require(item.get("recipe") == recipe, f"the spec's recipe differs from {DETECTOR_CONFIG} and finetune.yaml")
    _require(item.get("config_hashes") == detector_config_hashes(detector, finetune),
             "the spec was planned under other detector or numerics configuration than this checkout")
    code = item.get("code")
    _require(isinstance(code, Mapping) and is_sha256(code.get("source_sha256")),
             "code provenance (the planning commit and its source_sha256) is missing")
    _require(isinstance(code.get("commit"), str) and bool(re.fullmatch(r"[0-9a-f]{40}", code["commit"]))
             and code.get("dirty") is False,
             "code provenance must name a clean, known 40-hex planning commit (unknown, missing, non-hex or dirty "
             "code is refused)")
    return dict(item)


# --------------------------------------------------------------------------------------------- W4 wave builder


def build_detector_wave(*, run_id: str, inputs: Any, platform: str = "modal", wave_id: str | None = None,
                        detector: Mapping[str, Any] | None = None, **context: Any) -> dict[str, Any]:
    """W4: the single detector fit (seed 17) from the run's fine-tuning inputs document, which also lists the V1
    backbone file (``imagenet.resnet50_detector``) and the measured detector microbatch (``microbatch.detector``)."""

    ctx = PlanContext(inputs, **context)
    if detector is not None:
        ctx.synthetic_overrides = sorted([*ctx.synthetic_overrides, "detector"])
    detector = dict(detector) if detector is not None else load_detector_config()
    recipe = detector_recipe(detector, ctx.finetune)
    weights = ctx.inputs["imagenet"].get(IMAGENET_KEY)
    _require(weights is not None, f"the inputs document lists no imagenet.{IMAGENET_KEY} ({weights_file_name()})")
    microbatch, accumulation = check_detector_microbatch(ctx.inputs["microbatch"].get(MICROBATCH_KEY), recipe)
    seed = int(recipe["seed"])
    item = {"schema": DETECTOR_SPEC_SCHEMA, "fit_id": make_fit_id("S09", DETECTOR_KEY, seed), "run_id": run_id,
            "stage": "S09", "role": "detector", "platform": platform, "expected_gpu": PLATFORM_GPU.get(platform),
            "model": DETECTOR_KEY, "backbone": DETECTOR_BACKBONE, "seed": seed, "fold": None,
            "learning_rate": float(recipe["learning_rate"]),
            "init": {"kind": "imagenet_v1", "key": IMAGENET_KEY, **weights},
            "heads": list(ctx.inputs["heads"]), "heads_frozen_sha256": ctx.heads_frozen_sha256,
            "fold_manifest_sha256": ctx.inputs["fold_manifest_sha256"], "microbatch": microbatch,
            "accumulation": accumulation,
            "inputs": {k: dict(ctx.inputs["files"][k]) for k in DETECTOR_INPUTS},
            "partitions": {"train": "train"}, "recipe": recipe,
            "config_hashes": detector_config_hashes(detector, ctx.finetune), "code": dict(ctx.code)}
    spec = validate_detector_spec(item, detector=detector, finetune=ctx.finetune)
    return ctx.wave(stage="S09", label=WAVE_LABEL, run_id=run_id, platform=platform, specs=[spec], wave_id=wave_id,
                    extra={"config_hashes": spec["config_hashes"], "detector_config": DETECTOR_CONFIG})


# --------------------------------------------------------------------------------------------- training


def detector_step(model: nn.Module, optimizer: torch.optim.Optimizer, group: list[Any],
                  device: torch.device) -> tuple[float, dict[str, float]]:
    """One effective batch: each microbatch's summed detector losses divided by the actual microbatch count."""

    if not group:
        raise ValueError("empty accumulation group")
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    parts: dict[str, torch.Tensor] = {}
    for images, targets in group:
        images = [im.to(device, non_blocking=True) for im in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        losses = model(images, targets)
        names = sorted(losses)
        loss = torch.stack([losses[k] for k in names]).sum()
        (loss / len(group)).backward()
        total += loss.detach()
        for k in names:
            parts[k] = parts.get(k, torch.zeros((), device=device)) + losses[k].detach()
    optimizer.step()
    return float(total / len(group)), {k: float(v / len(group)) for k, v in parts.items()}


def run_detector_training(*, model: nn.Module, optimizer: torch.optim.Optimizer, loader: Any, sampler: Any,
                          n_rows: int, accumulation: int, epochs: int, fit_dir: Path, identity: Mapping[str, Any],
                          device: torch.device, on_epoch: Callable[[dict[str, Any], str], None],
                          on_checkpoint: Callable[[], Any] | None = None,
                          on_resume: Callable[[dict[str, Any], dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Train for ``epochs`` epochs with one durable hash-verified checkpoint per epoch (``keep=1``); returns the
    progress. ``on_resume(event, progress)`` runs once a verified checkpoint is loaded and before any resumed step.
    Refuses to restart silently: checkpoints that exist but none of which verifies, or that belong to another
    identity (spec, rows or overrides), stop the fit."""

    from cxr_audit.train.checkpoint import (
        list_checkpoints,
        load_latest,
        save_checkpoint,
    )
    from cxr_audit.train.finetune_data import order_sha256
    from cxr_audit.train.pretrain_core import capture_rng, restore_rng

    folder = fit_dir / CHECKPOINT_DIR
    progress: dict[str, Any] = {"epoch": 0, "global_step": 0, "history": []}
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
        restore_rng(state["rng"])
        event = {"utc": utc_now(), "checkpoint": {k: info[k] for k in ("step", "sha256", "which", "rejected")},
                 "resumed_after_epoch": progress["epoch"]}
        if on_resume is not None:
            on_resume(event, progress)
    while progress["epoch"] < epochs:
        epoch = progress["epoch"] + 1
        epoch_index = epoch - 1
        model.train()
        sampler.set_epoch(epoch_index)
        started = time.perf_counter()
        batches = iter(loader)
        losses: list[float] = []
        sums: dict[str, float] = {}
        seen = steps = 0
        while group := list(itertools.islice(batches, accumulation)):
            loss, parts = detector_step(model, optimizer, group, device)
            if not (math.isfinite(loss) and all(math.isfinite(v) for v in parts.values())):
                raise RuntimeError("non-finite detector loss; stop and debug without changing the recipe")
            losses.append(loss)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            seen += sum(len(batch[0]) for batch in group)
            steps += 1
        if seen != n_rows:
            raise RuntimeError("the training loader did not visit every detector row exactly once")
        seconds = time.perf_counter() - started
        progress["global_step"] += steps
        progress["history"].append({
            "epoch": epoch, "optimizer_steps": steps, "train_images": seen, "train_loss_mean": float(np.mean(losses)),
            "loss_components_mean": {k: sums[k] / steps for k in sorted(sums)}, "train_seconds": seconds,
            "images_per_second": seen / seconds if seconds > 0 else None,
            "order_sha256": order_sha256(sampler.order(epoch_index))})
        progress["epoch"] = epoch
        state = {"identity": dict(identity), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "rng": capture_rng(), "progress": progress, "saved_utc": utc_now()}
        _, digest = save_checkpoint(folder, epoch, state, keep=KEEP_CHECKPOINTS)
        on_epoch(progress, digest)
        if on_checkpoint is not None:
            on_checkpoint()
    return progress


def remove_resume_state(fit_dir: Path) -> None:
    """After completion: delete the full checkpoint and stray files; keep the final weights, their sidecar, the
    resolved constructor defaults and the fit record (PI decision of 18 October 2026: leftover storage is paid)."""

    shutil.rmtree(fit_dir / CHECKPOINT_DIR, ignore_errors=True)
    keep = {WEIGHTS, WEIGHTS + ".sha256", RESOLVED, FIT_RECORD}
    for path in fit_dir.iterdir():
        if path.name not in keep:
            shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)


def _overrides(test_overrides: Mapping[str, Any] | None, backend_name: str) -> dict[str, Any]:
    overrides = dict(test_overrides or {})
    if overrides and (backend_name != "workstation" or set(overrides) - set(TEST_OVERRIDE_KEYS)):
        raise PermissionError(f"test-size overrides {sorted(overrides)} are for synthetic workstation tests only")
    return overrides


def _write_resolved(path: Path, defaults: Mapping[str, Any]) -> str:
    """The resolved constructor defaults beside the record; a resumed attempt must resolve them identically."""

    import yaml

    from cxr_audit.train.checkpoint import _write_text_durable

    text = yaml.safe_dump(dict(defaults), sort_keys=True, default_flow_style=False)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise PermissionError(f"{path.name}: this attempt resolves the detector differently from the previous one; "
                                  "refuse to resume")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_text_durable(path, text)
    return sha256_file(path)


def run_detector_spec(item: dict[str, Any], *, canvases_dir: Path, runs_dir: Path, device: str,
                      backend: dict[str, Any], on_checkpoint: Callable[[], Any] | None = None,
                      test_overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Train the S09 spec (or resume it, or return it if already completed); returns its fit record as a plain dict.

    Writes only ``runs_dir/<run_id>/<fit_id>/``: the fit record, the resolved defaults, the final weights with their
    sidecar and, while the fit runs, one full checkpoint (two only while the successor is written and verified).
    ``test_overrides`` (synthetic workstation tests only; never set by the Modal app): ``canvas``, ``epochs``,
    ``model_factory`` (a test-size detector, called without arguments) and ``num_workers``."""

    from cxr_audit.models.determinism import numeric_environment, precision_flags
    from cxr_audit.models.roi_align import (
        deterministic_roi_align_installed,
        install_deterministic_roi_align,
    )
    from cxr_audit.train.checkpoint import save_weights, verify_checkpoint
    from cxr_audit.train.detector_data import load_detector_data, make_detector_loader
    from cxr_audit.train.detector_model import build_detector, resolved_defaults
    from cxr_audit.train.finetune import (
        _backend_name,
        configure_numerics,
        require_protocol_tag,
    )
    from cxr_audit.train.finetune_loop import state_sha256

    session_started, wall = utc_now(), time.perf_counter()
    detector_cfg, finetune_cfg = load_detector_config(), load_v4("finetune")
    item = validate_detector_spec(item, detector=detector_cfg, finetune=finetune_cfg)   # against the container's configs
    code_sha = package_source_sha256()
    if code_sha != item["code"]["source_sha256"]:
        raise PermissionError(f"{item['fit_id']}: this container's cxr_audit sources ({code_sha}) are not the ones "
                              f"the wave was planned with ({item['code']['source_sha256']}); refuse to train")
    backend_name = _backend_name(backend, item)
    overrides = _overrides(test_overrides, backend_name)
    if backend_name == "modal":
        check_frozen_heads(item)                             # the image's frozen head file, before any data access
    canvases_dir, runs_dir = Path(canvases_dir), Path(runs_dir)
    _, marker_sha = require_protocol_tag(item, canvases_dir)                     # Freeze 1, before any data access
    init_path = resolve(canvases_dir, item["init"])
    require_v1_initializer(item, init_path)                       # the trusted full V1 digest, before any data access
    recipe = item["recipe"]
    spec_sha = sha256_json(item)
    fit_dir = runs_dir / item["run_id"] / item["fit_id"]
    record_path = fit_dir / FIT_RECORD
    previous = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
    if previous is not None:
        if previous.get("spec") != item:
            raise PermissionError(f"{record_path} belongs to another spec; refuse to resume or overwrite it")
        if previous.get("status") == "completed":
            outputs = previous["outputs"]
            if (verify_checkpoint(fit_dir / WEIGHTS) != outputs.get("detector_weights")
                    or not (fit_dir / RESOLVED).is_file()
                    or sha256_file(fit_dir / RESOLVED) != outputs.get("resolved_defaults")):
                raise RuntimeError(f"{item['fit_id']}: the completed fit's weights or resolved defaults fail verification")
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
    epochs = int(overrides.get("epochs", recipe["epochs"]))
    data = load_detector_data(item, canvases_dir, canvas=canvas, n_folds=int(finetune_cfg["crossfit"]["folds"]))
    factory = overrides.get("model_factory")
    if factory is None:
        model = build_detector(init_path, item["init"]["sha256"], recipe)
        defaults = resolved_defaults(model, recipe)
    else:
        if not init_path.is_file() or sha256_file(init_path) != item["init"]["sha256"]:
            raise PermissionError("init: the V1 backbone file differs from the fit spec")
        install_deterministic_roi_align()
        model = factory()
        defaults = {"synthetic_test_model": type(model).__name__,
                    "roi_align_installed": deterministic_roi_align_installed()}
    model = model.to(dev)
    resolved_sha = _write_resolved(fit_dir / RESOLVED, defaults)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=item["learning_rate"], momentum=recipe["momentum"],
                                weight_decay=recipe["weight_decay"])
    workers = int(overrides.get("num_workers", recipe["dataloader"]["num_workers"]))
    loader, sampler = make_detector_loader(data, seed=item["seed"], microbatch=item["microbatch"],
                                           dataloader=recipe["dataloader"], num_workers=workers)
    inputs = {**data.input_hashes, "protocol_tag": marker_sha, "init_weights": item["init"]["sha256"],
              "spec": spec_sha}
    identity = {"fit_id": item["fit_id"], "run_id": item["run_id"], "spec_sha256": spec_sha,
                "rows_sha256": data.rows_sha256, "n_rows": len(data), "canvas": canvas, "epochs": epochs,
                "resolved_defaults_sha256": resolved_sha, "test_overrides": sorted(overrides)}
    resume = dict(previous["resume"]) if previous else {"attempts": 0, "resumes": 0, "log": [], "sessions": []}
    resume["attempts"] = int(resume.get("attempts", 0)) + 1
    resume["sessions"] = [*resume.get("sessions", []),
                          {"started_utc": session_started, "gpu_name": env.get("gpu_name"),
                           "gpu_uuid": env.get("gpu_uuid"), "task_id": backend.get("task_id")}]
    created = previous["created_utc"] if previous else session_started

    def write(status: str, progress: Mapping[str, Any], outputs: Mapping[str, str],
              extra: Mapping[str, Any] | None = None) -> FitRecord:
        history = progress.get("history", [])
        timings = {"session_started_utc": session_started, "session_wall_seconds": time.perf_counter() - wall,
                   "train_seconds": float(sum(h["train_seconds"] for h in history))}
        metrics = {"selection": {"rule": "final_epoch", "epochs": epochs}, "history": list(history),
                   "rows": dict(data.counts), "rows_sha256": data.rows_sha256, "partitions_read": ["train"],
                   "canvas_inspection": dict(data.inspection),
                   "score_threshold": "not selected in S09; tuned only on validation_select after this fit (§8.4)",
                   "trainable_parameters": int(sum(p.numel() for p in trainable)),
                   "test_overrides": sorted(overrides), **dict(extra or {})}
        record = FitRecord(fit_id=item["fit_id"], stage=item["stage"], role=item["role"], backend=backend_name,
                           seed=item["seed"], cell_id=item["model"], backbone=item["backbone"], fold=None,
                           learning_rate=item["learning_rate"], status=status, created_utc=created,
                           config_hashes=dict(item["config_hashes"]), inputs=dict(inputs), outputs=dict(outputs),
                           selected_epoch=int(progress["epoch"]) if status == "completed" else None,
                           epochs_run=int(progress.get("epoch", 0)), metrics=metrics, numeric_environment=dict(env),
                           git={**dict(item["code"]), "code_sha256": code_sha}, resume=dict(resume), timings=timings,
                           run_id=item["run_id"], spec=dict(item), backend_facts=dict(backend))
        if status in ("completed", "failed"):
            record.finish(status)
        record.write(record_path)
        return record

    progress: dict[str, Any] = {"epoch": 0, "global_step": 0, "history": []}
    latest: dict[str, Any] = {"progress": progress, "outputs": {"resolved_defaults": resolved_sha}}

    def on_epoch(progress: dict[str, Any], digest: str) -> None:
        latest["progress"] = progress
        latest["outputs"] = {"resolved_defaults": resolved_sha, "last_checkpoint": digest}
        write("started", progress, latest["outputs"])

    def on_resume(event: dict[str, Any], loaded: dict[str, Any]) -> None:
        # Recorded and published before any resumed step: a resumed attempt that is itself preempted keeps this load
        # (SOP-05 §3). The explicit publication (runs_volume.commit on Modal) runs here, not only after the next
        # epoch; if it fails, the attempt stops before the first resumed optimizer step (review 2300 item 1).
        resume["log"] = [*resume.get("log", []), event]
        resume["resumes"] = int(resume.get("resumes", 0)) + 1
        latest["progress"] = loaded
        latest["outputs"] = {"resolved_defaults": resolved_sha, "last_checkpoint": event["checkpoint"]["sha256"]}
        write("started", loaded, latest["outputs"])
        if on_checkpoint is not None:
            on_checkpoint()

    if previous is None:
        write("started", progress, latest["outputs"])
    try:
        progress = run_detector_training(
            model=model, optimizer=optimizer, loader=loader, sampler=sampler, n_rows=len(data),
            accumulation=item["accumulation"], epochs=epochs, fit_dir=fit_dir, identity=identity, device=dev,
            on_epoch=on_epoch, on_checkpoint=on_checkpoint, on_resume=on_resume)
    except PermissionError:
        raise
    except Exception as exc:
        write("failed", latest["progress"], latest["outputs"], extra={"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        loader = None                        # shuts persistent data-loader workers down
    weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    digest = save_weights(fit_dir / WEIGHTS, weights)
    if verify_checkpoint(fit_dir / WEIGHTS) != digest:
        raise RuntimeError(f"{item['fit_id']}: the final detector weights fail verification")
    env["flags_at_end"] = precision_flags()
    record = write("completed", progress, {"detector_weights": digest, "detector_state": state_sha256(weights),
                                           "resolved_defaults": resolved_sha},
                   extra={"detector_weights_file": WEIGHTS, "resolved_defaults_file": RESOLVED})
    remove_resume_state(fit_dir)
    if on_checkpoint is not None:
        on_checkpoint()
    return record.to_dict()


def detector_train(*, run_id: str | None = None, plan: bool = False, inputs: str | None = None,
                   out: str | None = None, **_: Any) -> dict[str, Any]:
    """S09 CLI: ``--plan --inputs <file>`` writes the W4 wave spec. The fit runs only in the Modal app."""

    if not plan:
        raise PermissionError("S09 fits run from a planned wave in the Modal app (--mode wave): use "
                              "--plan --inputs <file> to write the W4 wave spec")
    if not run_id or not inputs:
        raise PermissionError("--run-id and --inputs are required to plan a wave")
    payload = build_detector_wave(run_id=run_id, inputs=inputs)
    path = write_wave(payload, out or default_wave_path(run_id, payload["wave_id"]))
    return {"stage": "S09", "wave": payload["wave"], "wave_id": payload["wave_id"], "platform": payload["platform"],
            "n_specs": payload["n_specs"], "path": str(path)}
