"""S04 training-step qualification on the Modal L40S (SOP-01 §3.2: before any study wave ``modal.timeout_s`` becomes
ceil(2.5 x the longest qualified fit); review 1420 launch holds: both backbones are measured).

Synthetic tensors only, generated inside the container; no Volume is mounted and no study data is read. The fit path
is the production one: :func:`cxr_audit.train.finetune.configure_numerics` (strict IEEE FP32, deterministic
algorithms, read back), the cell of :func:`cxr_audit.models.factory.build_cell` with the backbone's execution form
and stochastic depth from ``configs/v4/models.yaml``, AdamW, the loaders of
:func:`cxr_audit.train.finetune_data.make_loaders` (memory-mapped ``.npy`` shards, the recipe's loader workers,
gradient accumulation to the effective batch) and :func:`cxr_audit.train.finetune_loop.run_training` with its
per-epoch validation and checkpoint. For every cell of the factorial:

* **memory probe** (``finetune.yaml`` ``microbatch_selection``, 100 images): every microbatch candidate first takes
  one optimizer step on one microbatch, so that the optimizer state exists, then the measured step over
  ``probe_images`` synthetic images (review 2237 item 2: the steady state, not a cold optimizer); a candidate
  qualifies when it runs, its loss is finite and its peak allocation stays within :data:`MEMORY_FRACTION` of the
  device memory. A backbone's microbatch is the largest candidate that qualifies for every one of its cells;
* **timed epochs**: ``epochs`` epochs of ``train_rows`` synthetic rows and ``validation_rows`` validation rows at
  that microbatch; each epoch keeps its training, validation and remaining (checkpoint) seconds, and the timed peak
  allocation must stay within the same margin;
* **phase timestamps**, so that a detached call can be shown to have outlived its submitting client.

The S09 detector (``configs/base_model/detector.yaml``, SPECIFICATION.md §8.4) is the third entry, ``detector``:
Faster R-CNN ResNet-50 FPN with one foreground class, built as the production model is (the builder with backbone
weights gives frozen batch norm and ``trainable_backbone_layers``) from a randomly initialised trunk whose frozen
batch-norm statistics are calibrated on synthetic images (:func:`_calibrated_resnet50`; only the weight values differ
from production, not the graph or the step time), in both §8.4 execution forms (the strided-downsample form of
:func:`cxr_audit.models.backbones.subsample_strided_downsample` and the sorted RoIAlign backward of
:mod:`cxr_audit.models.roi_align`, the S09 port). It gets the same memory probe over the candidates
that divide its effective batch (the measured ``microbatch.detector``) and timed epochs of SGD with accumulation,
``validation_select``-style inference and a per-epoch checkpoint, on synthetic images with synthetic boxes.

The projection to the largest fit and the verdict are computed from this report by the standard-library
:func:`cxr_audit.cloud.wave_journal.training_qualification_measured`, which the wave reader recomputes. Everything
is written under a private temporary directory, removed at the end. A failure (an op without a deterministic kernel,
no qualifying microbatch) is recorded in the report, never hidden; under ADR-0004 it leads to an amendment.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import math
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cxr_audit.cloud.wave_journal import (
    DETECTOR,
    DETECTOR_CONFIG,
    MEMORY_FRACTION,
    QUALIFICATION_REPORT_SCHEMA,
    canonical_sha256,
    microbatch_candidates,
    qualification_models_sha256,
)
from cxr_audit.models.factory import CELL_IDS, CELLS, build_cell

LEARNING_RATE = 1.0e-4                 # the middle of the S06 grid; the step time does not depend on it
SORTED_ROI_ALIGN = "sorted_index_put_accumulate"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # the detector transform's normalization
CALIBRATION_IMAGES, CALIBRATION_SIDE = 8, 128          # the synthetic batch that sets the surrogate trunk's statistics


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:2000]


def _cell(cell_id: str, n_heads: int, models_cfg: Mapping[str, Any]) -> torch.nn.Module:
    """The cell as :func:`cxr_audit.train.finetune.build_fit_model` builds it, before the trunk is loaded."""

    bb = models_cfg["backbones"][CELLS[cell_id].backbone]
    return build_cell(cell_id, n_heads, None, execution_form=bb.get("execution_form"),
                      stochastic_depth_prob=float(bb.get("stochastic_depth_prob", 0.1)))


def _peak(dev: torch.device) -> int | None:
    return int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None


def _reset_peak(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


def _release(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def _state_initialized(optimizer: torch.optim.Optimizer) -> bool:
    """Every parameter that received a gradient has its optimizer state (AdamW moments, SGD momentum)."""

    params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    return bool(params) and all(len(optimizer.state.get(p, {})) > 0 for p in params)


def _probe(cell_id: str, microbatch: int, *, recipe: Mapping[str, Any], models_cfg: Mapping[str, Any],
           dev: torch.device, canvas: int, n_heads: int, images: int, seed: int) -> dict[str, Any]:
    from cxr_audit.train.finetune import configure_numerics
    from cxr_audit.train.pretrain_core import make_optimizer, optimizer_step

    out: dict[str, Any] = {"microbatch": microbatch, "images": images}
    model = optimizer = None
    try:
        configure_numerics(seed, recipe)
        model = _cell(cell_id, n_heads, models_cfg).to(dev).train()
        optimizer = make_optimizer(model, {"learning_rate": LEARNING_RATE, "weight_decay": recipe["weight_decay"]})
        gen = torch.Generator().manual_seed(seed)
        group = []
        for start in range(0, images, microbatch):
            n = min(microbatch, images - start)
            group.append((torch.randn(n, 3, canvas, canvas, generator=gen),
                          (torch.rand(n, n_heads, generator=gen) > 0.5).float(), torch.ones(n, n_heads, dtype=torch.bool)))
        optimizer_step(model, optimizer, group[:1], dev)           # creates the AdamW state before the measured step
        out["optimizer_state_initialized"] = _state_initialized(optimizer)
        _reset_peak(dev)
        started = time.perf_counter()
        loss = optimizer_step(model, optimizer, group, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        out["seconds"] = time.perf_counter() - started
        out["loss_finite"] = math.isfinite(loss)
        out["peak_memory_bytes"] = _peak(dev)
        total = int(torch.cuda.get_device_properties(dev).total_memory) if dev.type == "cuda" else None
        out["total_memory_bytes"] = total
        out["fits"] = bool(out["loss_finite"] and (total is None or out["peak_memory_bytes"] <= MEMORY_FRACTION * total))
    except Exception as exc:  # noqa: BLE001 - an out-of-memory or missing deterministic kernel is recorded, never hidden
        out.update(fits=False, error=_error(exc))
    finally:
        del model, optimizer
        _release(dev)
    return out


def _timed_peak_failures(cells: Mapping[str, Mapping[str, Any]], total: int | None) -> list[str]:
    """The timed fits keep the probe's margin too (review 2237 item 2): a timed peak above :data:`MEMORY_FRACTION` of
    the device memory, or a missing one on the GPU, is a failure. ``total`` is None on the CPU (no measured peak)."""

    if total is None:
        return []
    return [f"{cell_id}: timed peak {cell.get('peak_memory_bytes')} bytes exceeds {MEMORY_FRACTION:g} of the device "
            f"memory {total}" for cell_id, cell in cells.items()
            if "epochs" in cell and (cell.get("peak_memory_bytes") is None
                                     or cell["peak_memory_bytes"] > MEMORY_FRACTION * total)]


def _synthetic_data(folder: Path, *, canvas: int, n_train: int, n_val: int, n_heads: int, seed: int) -> Any:
    """Synthetic canvases in two ``.npy`` shards, read through the production dataset (memory-mapped)."""

    from cxr_audit.train.finetune_data import FitData, RowTable

    rng = np.random.default_rng(seed)
    shards = []
    for name, n in (("train", n_train), ("validation", n_val)):
        path = folder / f"synthetic_{name}.npy"
        np.save(path, rng.random((n, canvas, canvas), dtype=np.float32), allow_pickle=False)
        shards.append(str(path))

    def table(shard: int, n: int) -> Any:
        labels = (rng.random((n, n_heads)) < 0.5).astype(np.float32)
        labels[0, :], labels[1, :] = 1.0, 0.0                     # both classes in every head: AP is defined
        return RowTable(keys=[f"synthetic-{shard}-{i}" for i in range(n)], shard=np.full(n, shard, dtype=np.int64),
                        offset=np.arange(n, dtype=np.int64), labels=labels, mask=np.ones((n, n_heads), dtype=np.bool_))

    return FitData(shards=shards, canvas=canvas, heads=[f"synthetic_head_{h}" for h in range(n_heads)],
                   train=table(0, n_train), val=table(1, n_val), rows=np.arange(n_train, dtype=np.int64), fold=None,
                   n_excluded=0)


def _timed_fit(cell_id: str, microbatch: int, *, data: Any, recipe: Mapping[str, Any], models_cfg: Mapping[str, Any],
               dev: torch.device, workers: int, epochs: int, seed: int, folder: Path) -> dict[str, Any]:
    from cxr_audit.train.finetune import configure_numerics
    from cxr_audit.train.finetune_data import make_loaders
    from cxr_audit.train.finetune_loop import (
        EarlyStopping,
        predict,
        run_training,
        validation_metrics,
    )
    from cxr_audit.train.pretrain_core import make_optimizer

    started = time.perf_counter()
    configure_numerics(seed, recipe)
    model = _cell(cell_id, len(data.heads), models_cfg).to(dev)
    optimizer = make_optimizer(model, {"learning_rate": LEARNING_RATE, "weight_decay": recipe["weight_decay"]})
    train_loader, sampler, val_loader = make_loaders(data, seed=seed, microbatch=microbatch, recipe=recipe,
                                                     num_workers=workers)
    _reset_peak(dev)
    setup = time.perf_counter() - started
    marks = [time.perf_counter()]

    def evaluate(net: torch.nn.Module) -> dict[str, Any]:
        return validation_metrics(predict(net, val_loader, dev), data.val.labels, data.val.mask, data.heads)

    try:
        progress, _ = run_training(
            model=model, optimizer=optimizer, train_loader=train_loader, sampler=sampler, evaluate=evaluate,
            n_train=len(data.rows), accumulation=int(recipe["effective_batch"]) // microbatch, max_epochs=epochs,
            stopper=EarlyStopping(epochs + 1, 0.0), fit_dir=folder,
            identity={"qualification": cell_id, "microbatch": microbatch}, device=dev,
            on_epoch=lambda progress, digest: marks.append(time.perf_counter()))
    finally:
        train_loader = val_loader = None                   # releases the persistent loader workers
        _release(dev)
    rows = []
    for record, start, end in zip(progress["history"], marks[:-1], marks[1:], strict=True):
        wall = end - start
        rows.append({"epoch": record["epoch"], "optimizer_steps": record["optimizer_steps"],
                     "train_images": record["train_images"], "train_seconds": record["train_seconds"],
                     "eval_images": len(data.val), "eval_seconds": record["eval_seconds"],
                     "checkpoint_seconds": max(wall - record["train_seconds"] - record["eval_seconds"], 0.0),
                     "wall_seconds": wall})
    return {"setup_seconds": setup, "epochs": rows, "peak_memory_bytes": _peak(dev)}


# ----------------------------------------------------------------------------- S09 detector (SPECIFICATION.md §8.4)
@contextlib.contextmanager
def _deterministic_roi_align() -> Iterator[None]:
    """Route Faster R-CNN's MultiScaleRoIAlign through the S09 sorted backward (:mod:`cxr_audit.models.roi_align`,
    torchvision's CUDA backward uses atomics and is not deterministic) for the duration of the block."""

    from torchvision.ops import poolers

    from cxr_audit.models.roi_align import sorted_roi_align

    saved = poolers.roi_align
    poolers.roi_align = sorted_roi_align
    try:
        yield
    finally:
        poolers.roi_align = saved


def _calibrated_resnet50(seed: int) -> torch.nn.Module:
    """A randomly initialised ResNet-50 whose batch-norm statistics are measured on one synthetic normalized batch
    and then frozen (``FrozenBatchNorm2d``): the stand-in for production's ImageNet V1 trunk.

    A freshly built ``FrozenBatchNorm2d`` holds identity statistics, so a random trunk is unnormalized: its features
    grow through the 16 blocks (mean absolute C5 about 27 at 256 pixels, against about 1 calibrated) and SGD at
    ``detector.yaml``'s rate diverged within three steps on the CPU, as the non-finite loss of attempt
    S04-train-qualify-20261019T200757Z did on the L40S. Calibrated statistics keep the synthetic fit finite; the
    graph and the step time are those of production."""

    from torchvision.models import resnet50
    from torchvision.ops.misc import FrozenBatchNorm2d

    net = resnet50(weights=None)
    for module in net.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.reset_running_stats()
            module.momentum = None                          # the plain average over the calibration batch
    gen = torch.Generator().manual_seed(seed)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))
    net.train()
    with torch.no_grad():
        net((torch.rand(CALIBRATION_IMAGES, 3, CALIBRATION_SIDE, CALIBRATION_SIDE, generator=gen) - mean) / std)

    def freeze(parent: torch.nn.Module) -> None:
        for name, child in parent.named_children():
            if isinstance(child, torch.nn.BatchNorm2d):
                frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
                for key in ("weight", "bias", "running_mean", "running_var"):
                    getattr(frozen, key).copy_(getattr(child, key).detach())
                setattr(parent, name, frozen)
            else:
                freeze(child)

    freeze(net)
    return net


def _detector(det_cfg: Mapping[str, Any], seed: int = 17) -> torch.nn.Module:
    """Faster R-CNN ResNet-50 FPN as ``fasterrcnn_resnet50_fpn`` builds it with backbone weights (frozen batch norm,
    ``trainable_backbone_layers`` trainable), on the calibrated random trunk, in the §8.4 strided-downsample form."""

    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor

    from cxr_audit.models.backbones import (
        RESNET_SUBSAMPLE_FORM,
        subsample_strided_downsample,
    )

    form = det_cfg["training"]["execution_form"]
    if (det_cfg["architecture"] != "fasterrcnn_resnet50_fpn" or form["roi_align_backward"] != SORTED_ROI_ALIGN
            or form["strided_1x1_downsample"] != RESNET_SUBSAMPLE_FORM):
        raise ValueError(f"{DETECTOR_CONFIG}: the qualification times fasterrcnn_resnet50_fpn in the §8.4 execution "
                         f"forms ({SORTED_ROI_ALIGN}, {RESNET_SUBSAMPLE_FORM}) only")
    args = det_cfg["builder_args"]
    backbone = _resnet_fpn_extractor(_calibrated_resnet50(seed), int(args["trainable_backbone_layers"]))
    if len(subsample_strided_downsample(backbone.body)) != 3:
        raise ValueError("the detector backbone did not take the strided-downsample execution form")
    return FasterRCNN(backbone, num_classes=int(args["num_classes"]), **dict(det_cfg["base_class_kwargs"]))


class _SyntheticDetection(Dataset):
    """Synthetic letterboxed RGB images in [0, 1] (the detector transform normalizes once) with zero to three
    synthetic boxes of the one foreground class; a fixed function of (seed, row)."""

    def __init__(self, shard: str, n: int, seed: int) -> None:
        self.shard, self.n, self.seed = shard, int(n), int(seed)
        self._map: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_map": None}

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, row: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self._map is None:
            self._map = np.load(self.shard, mmap_mode="r", allow_pickle=False)
        gray = np.array(self._map[int(row)], dtype=np.float32, copy=True)
        side = gray.shape[-1]
        rng = np.random.default_rng([self.seed, int(row)])
        k = int(rng.integers(0, 4))
        xy = rng.uniform(0.0, 0.6 * side, size=(k, 2))
        wh = rng.uniform(0.05 * side, 0.35 * side, size=(k, 2))
        boxes = torch.tensor(np.concatenate([xy, np.minimum(xy + wh, side)], axis=1), dtype=torch.float32)
        image = torch.from_numpy(gray).unsqueeze(0).expand(3, -1, -1).contiguous()
        return image, {"boxes": boxes.reshape(k, 4), "labels": torch.ones(k, dtype=torch.int64)}


def _detection_batch(items: list[Any]) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    return [image for image, _ in items], [target for _, target in items]


def _detection_loader(dataset: Dataset, microbatch: int, *, workers: int, seed: int, shuffle: bool,
                      dataloader: Mapping[str, Any]) -> DataLoader:
    extra: dict[str, Any] = {}
    if workers:
        extra = {"multiprocessing_context": "spawn", "prefetch_factor": 2,
                 "persistent_workers": bool(dataloader.get("persistent_workers", False))}
    return DataLoader(dataset, batch_size=microbatch, shuffle=shuffle, drop_last=False, num_workers=workers,
                      pin_memory=bool(dataloader.get("pin_memory", False)), collate_fn=_detection_batch,
                      generator=torch.Generator().manual_seed(seed), **extra)


def _detection_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, group: list[Any],
                    dev: torch.device) -> tuple[float, int]:
    """One effective batch: the summed Faster R-CNN losses of each microbatch divided by the group size."""

    optimizer.zero_grad(set_to_none=True)
    total, seen = 0.0, 0
    for images, targets in group:
        images = [image.to(dev) for image in images]
        targets = [{k: v.to(dev) for k, v in target.items()} for target in targets]
        loss = sum(model(images, targets).values())
        (loss / len(group)).backward()
        total += float(loss.detach())
        seen += len(images)
    optimizer.step()
    return total / len(group), seen


def _detector_optimizer(model: torch.nn.Module, training: Mapping[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=float(training["learning_rate"]),
                           momentum=float(training["momentum"]), weight_decay=float(training["weight_decay"]))


def _detector_probe(microbatch: int, *, det_cfg: Mapping[str, Any], recipe: Mapping[str, Any], dev: torch.device,
                    shard: str, images: int, seed: int) -> dict[str, Any]:
    from cxr_audit.train.finetune import configure_numerics

    out: dict[str, Any] = {"microbatch": microbatch, "images": images}
    model = optimizer = None
    try:
        configure_numerics(seed, recipe)
        model = _detector(det_cfg, seed).to(dev).train()
        optimizer = _detector_optimizer(model, det_cfg["training"])
        data = _SyntheticDetection(shard, images, seed)
        group = list(_detection_loader(data, microbatch, workers=0, seed=seed, shuffle=False, dataloader={}))
        with _deterministic_roi_align():
            _detection_step(model, optimizer, group[:1], dev)       # creates the SGD momentum before the measured step
            out["optimizer_state_initialized"] = _state_initialized(optimizer)
            _reset_peak(dev)
            started = time.perf_counter()
            loss, _ = _detection_step(model, optimizer, group, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        out["seconds"] = time.perf_counter() - started
        out["loss_finite"] = math.isfinite(loss)
        out["peak_memory_bytes"] = _peak(dev)
        total = int(torch.cuda.get_device_properties(dev).total_memory) if dev.type == "cuda" else None
        out["total_memory_bytes"] = total
        out["fits"] = bool(out["loss_finite"] and (total is None or out["peak_memory_bytes"] <= MEMORY_FRACTION * total))
    except Exception as exc:  # noqa: BLE001 - an out-of-memory or missing deterministic kernel is recorded, never hidden
        out.update(fits=False, error=_error(exc))
    finally:
        del model, optimizer
        _release(dev)
    return out


def _timed_detector(microbatch: int, *, det_cfg: Mapping[str, Any], recipe: Mapping[str, Any], dev: torch.device,
                    shards: list[str], train_rows: int, validation_rows: int, workers: int, epochs: int, seed: int,
                    folder: Path) -> dict[str, Any]:
    from cxr_audit.train.checkpoint import save_checkpoint
    from cxr_audit.train.finetune import configure_numerics

    training = det_cfg["training"]
    started = time.perf_counter()
    configure_numerics(seed, recipe)
    model = _detector(det_cfg, seed).to(dev)
    optimizer = _detector_optimizer(model, training)
    accumulation = int(training["effective_batch"]) // microbatch
    loader_cfg = training["dataloader"]
    train_loader = _detection_loader(_SyntheticDetection(shards[0], train_rows, seed), microbatch, workers=workers,
                                     seed=seed, shuffle=True, dataloader=loader_cfg)
    val_loader = _detection_loader(_SyntheticDetection(shards[1], validation_rows, seed + 1), microbatch, workers=0,
                                   seed=seed, shuffle=False, dataloader=loader_cfg)
    _reset_peak(dev)
    setup = time.perf_counter() - started
    rows = []
    try:
        with _deterministic_roi_align():
            for epoch in range(1, epochs + 1):
                began = time.perf_counter()
                model.train()
                batches, seen, steps = iter(train_loader), 0, 0
                while group := list(itertools.islice(batches, accumulation)):
                    loss, n = _detection_step(model, optimizer, group, dev)
                    if not math.isfinite(loss):
                        raise RuntimeError("non-finite detector loss in the synthetic qualification")
                    seen, steps = seen + n, steps + 1
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                trained = time.perf_counter()
                model.eval()
                with torch.inference_mode():
                    for images, _ in val_loader:
                        model([image.to(dev) for image in images])
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                evaluated = time.perf_counter()
                save_checkpoint(folder, epoch, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                                "epoch": epoch}, keep=1)
                done = time.perf_counter()
                rows.append({"epoch": epoch, "optimizer_steps": steps, "train_images": seen,
                             "train_seconds": trained - began, "eval_images": validation_rows,
                             "eval_seconds": evaluated - trained, "checkpoint_seconds": done - evaluated,
                             "wall_seconds": done - began})
    finally:
        train_loader = val_loader = None                   # releases the persistent loader workers
        _release(dev)
    return {"setup_seconds": setup, "epochs": rows, "peak_memory_bytes": _peak(dev)}


def _detector_entry(det: Mapping[str, Any], *, recipe: Mapping[str, Any], dev: torch.device, data: Any,
                    phase: Any, candidates: list[int], probe_images: int, train_rows: int, validation_rows: int,
                    workers: int, epochs: int, folder: Path) -> dict[str, Any]:
    """The detector's memory probe (peak memory per microbatch candidate), its measured microbatch and timed epochs
    at S09's single seed (``seed_primary``)."""

    seed = int(det["training"]["seed_primary"])
    phase(f"probe:{DETECTOR}")
    probes = [_detector_probe(mb, det_cfg=det, recipe=recipe, dev=dev, shard=data.shards[0], images=probe_images,
                              seed=seed) for mb in candidates]
    ok = [p["microbatch"] for p in probes if p["fits"]]
    entry: dict[str, Any] = {"backbone": DETECTOR, "microbatch": max(ok) if ok else None, "probe": probes,
                             "failures": []}
    if not ok:
        entry["failures"].append(f"{DETECTOR}: no microbatch candidate {candidates} qualifies")
        return entry
    phase(f"fit:{DETECTOR}")
    folder.mkdir()
    try:
        entry.update(_timed_detector(entry["microbatch"], det_cfg=det, recipe=recipe, dev=dev, shards=data.shards,
                                     train_rows=train_rows, validation_rows=validation_rows, workers=workers,
                                     epochs=epochs, seed=seed, folder=folder))
    except Exception as exc:  # noqa: BLE001 - recorded in the report, never hidden
        entry["error"] = _error(exc)
        entry["failures"].append(f"{DETECTOR}: {entry['error']}")
    return entry


def run_training_qualification(device: str = "cuda", *, cells: Sequence[str] = CELL_IDS, train_rows: int = 256,
                               validation_rows: int = 64, epochs: int = 3, probe_images: int = 100, n_heads: int = 16,
                               seed: int = 17, workers: int | None = None, detector: bool = True,
                               finetune_cfg: Mapping[str, Any] | None = None,
                               models_cfg: Mapping[str, Any] | None = None,
                               detector_cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Measure the memory probe and the timed epochs of every cell and of the S09 detector; ``passed`` is True only
    if each has a qualifying microbatch and its timed epochs, under strict IEEE FP32 with deterministic algorithms."""

    from cxr_audit.config import load_v4, load_yaml, repo_root
    from cxr_audit.models.determinism import ieee_fp32, numeric_environment
    from cxr_audit.train.fit_spec import recipe_from_config

    finetune = dict(finetune_cfg) if finetune_cfg is not None else load_v4("finetune")
    models = dict(models_cfg) if models_cfg is not None else load_v4("models")
    det = dict(detector_cfg) if detector_cfg is not None else load_yaml(repo_root() / DETECTOR_CONFIG)
    det_training = det["training"]
    det_candidates = microbatch_candidates(finetune, det_training["effective_batch"])
    recipe = recipe_from_config(finetune, models)
    effective, canvas = int(recipe["effective_batch"]), int(recipe["canvas"])
    candidates = microbatch_candidates(finetune, effective)
    n_workers = int(recipe["dataloader"]["num_workers"]) if workers is None else int(workers)
    dev = torch.device(device)
    report: dict[str, Any] = {
        "schema": QUALIFICATION_REPORT_SCHEMA, "stage": "S04", "kind": "training_step", "device": str(dev),
        "started_utc": _utc(), "phases": [],
        "settings": {"cells": list(cells), "train_rows": train_rows, "validation_rows": validation_rows,
                     "epochs": epochs, "probe_images": probe_images, "n_heads": n_heads, "seed": seed,
                     "workers": n_workers, "memory_fraction": MEMORY_FRACTION, "learning_rate": LEARNING_RATE,
                     "detector": detector},
        "configs_sha256": {"finetune": canonical_sha256(finetune), "models": qualification_models_sha256(models),
                           "detector": canonical_sha256(det)},
        "recipe": {"canvas": canvas, "effective_batch": effective, "max_epochs": int(recipe["max_epochs"]),
                   "microbatch_candidates": candidates,
                   "detector": {"effective_batch": int(det_training["effective_batch"]),
                                "epochs": int(det_training["epochs"]), "seed": int(det_training["seed_primary"]),
                                "microbatch_candidates": det_candidates}},
        "cells": {}, "failures": []}

    def phase(name: str) -> None:
        report["phases"].append({"phase": name, "utc": _utc()})

    probes: dict[str, list[dict[str, Any]]] = {}
    for cell_id in cells:
        phase(f"probe:{cell_id}")
        probes[cell_id] = [_probe(cell_id, mb, recipe=recipe, models_cfg=models, dev=dev, canvas=canvas,
                                  n_heads=n_heads, images=probe_images, seed=seed) for mb in candidates]
    microbatch: dict[str, int | None] = {}
    for backbone in sorted({CELLS[c].backbone for c in cells}):
        ok = [mb for mb in candidates
              if all(p["fits"] for c in cells if CELLS[c].backbone == backbone for p in probes[c] if p["microbatch"] == mb)]
        microbatch[backbone] = max(ok) if ok else None
        if not ok:
            report["failures"].append(f"{backbone}: no microbatch candidate {candidates} qualifies")
    report["microbatch_by_backbone"] = microbatch
    with tempfile.TemporaryDirectory(prefix="cxr-s04-train-") as tmp:
        phase("synthetic-data")
        data = _synthetic_data(Path(tmp), canvas=canvas, n_train=train_rows, n_val=validation_rows, n_heads=n_heads,
                               seed=seed)
        for cell_id in cells:
            backbone = CELLS[cell_id].backbone
            entry: dict[str, Any] = {"backbone": backbone, "microbatch": microbatch[backbone], "probe": probes[cell_id]}
            if microbatch[backbone] is not None:
                phase(f"fit:{cell_id}")
                folder = Path(tmp) / cell_id
                folder.mkdir()
                try:
                    entry.update(_timed_fit(cell_id, microbatch[backbone], data=data, recipe=recipe, models_cfg=models,
                                            dev=dev, workers=n_workers, epochs=epochs, seed=seed, folder=folder))
                except Exception as exc:  # noqa: BLE001 - recorded in the report, never hidden
                    entry["error"] = _error(exc)
                    report["failures"].append(f"{cell_id}: {entry['error']}")
            report["cells"][cell_id] = entry
        if detector:
            report["cells"][DETECTOR] = _detector_entry(det, recipe=recipe, dev=dev, data=data, phase=phase,
                                                        candidates=det_candidates, probe_images=probe_images,
                                                        train_rows=train_rows, validation_rows=validation_rows,
                                                        workers=n_workers if workers is not None else
                                                        int(det_training["dataloader"]["num_workers"]),
                                                        epochs=epochs, folder=Path(tmp) / DETECTOR)
            microbatch[DETECTOR] = report["cells"][DETECTOR]["microbatch"]
            report["failures"].extend(report["cells"][DETECTOR].pop("failures"))
    phase("done")
    env = numeric_environment(dev)
    total = env.get("gpu_total_memory_bytes") if dev.type == "cuda" else None
    report["total_memory_bytes"] = total
    if dev.type == "cuda" and not (isinstance(total, int) and total > 0):
        report["failures"].append("the device memory is unknown, so no peak can be checked against the margin")
        total = None
    report["failures"].extend(_timed_peak_failures(report["cells"], total))
    flags = env["flags"]
    report["numeric_environment"] = env
    report["ieee_fp32"] = ieee_fp32(flags)
    report["deterministic_algorithms"] = bool(flags["deterministic_algorithms"] is True
                                              and flags["deterministic_warn_only"] is False
                                              and flags["cudnn_deterministic"] is True
                                              and flags["cudnn_benchmark"] is False)
    report["passed"] = bool(report["ieee_fp32"] and report["deterministic_algorithms"] and not report["failures"]
                            and all("epochs" in c for c in report["cells"].values()))
    report["finished_utc"] = _utc()
    return report
