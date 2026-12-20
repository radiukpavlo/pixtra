#!/usr/bin/env python3
"""E02, E03, E05 and E06: the synthetic end-to-end mini-pipeline (docs/STRESS_TEST_AGENTS_PROMPT.md, Section 4 S5).

The pipeline runs E02's nine stages:
  1. synthetic data: N x 1024^2 16-bit PNGs from common.synthetic_radiograph, written once with a hash manifest;
     synthetic "patients" group three consecutive images;
  2. dataset: decode -> per-image 0.5/99.5 percentile scaling -> letterbox -> 3 channels -> ImageNet
     normalization, with no random augmentation;
  3. training: ResNet-50 built with weights=None and loaded from the cached IMAGENET1K_V2 file (hash checked
     against configs/base_model/classifier.yaml), one BCE output, microbatch 4 x accumulation 8 (effective 32),
     AdamW, cosine schedule, protocol settings. Shuffling comes from a generator re-seeded as base_seed + epoch,
     so a resume at an epoch boundary replays the same order although persistent workers restart;
  4. one checkpoint per epoch with model, optimizer, scheduler, counters and every RNG state;
  5. matrix A: the 2048-d penultimate activations (eval, batch 32) to Parquet (pyarrow, Snappy), with the
     SHA-256 of the float32 bytes;
  6. the ridge transition on the CPU (standardize -> PCA 128 -> ridge, 7 lambda values, 5 x 4 grouped folds);
  7. 200 patient-cluster bootstrap replicates of a logistic readout's AUROC with joblib (8 workers, 1 BLAS thread);
  8. a matplotlib (Agg) figure;
  9. a manifest with the Git commit, the image ID, the uv.lock, configuration and data hashes and all hashes above.

Invocations by S0's runner, each in a fresh container (`docker compose run --rm cxr python scripts/stress/...`):
  --tag run1 --phase full                                                -> E02_run1.json and the run1 manifest
  --tag run2 --phase full                                                -> E02.json (run1's hashes reproduced?)
  --tag resume --phase train   (detached; docker kill during epoch 2)    -> E03_prekill.json only if never killed
  --tag resume --resume --phase train                                    -> E03.json (final weights == run1's?)
  --tag e05 --phase train --minutes 30 --epochs 999 --keep-checkpoints 2 -> E05_train.json
  --tag e06 --phase train --epochs 1                                     -> E06_train.json

Synthetic data only; never reads cohort data.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import yaml
from common import (
    REPO,
    Result,
    TelemetrySampler,
    git_state,
    image_id,
    parse_args,
    protocol_mode,
    scratch,
    sha256_file,
    synthetic_radiograph,
    utc_now,
    wanted,
)
from PIL import Image

SEED = 17                  # configs/base_model/classifier.yaml, seed_primary
DATA_SEED = 20260926       # image i is synthetic_radiograph(1024, DATA_SEED + i)
BOOT_SEED = 2026           # bootstrap replicate b uses default_rng(BOOT_SEED + b)
IMAGE_SIZE = 1024
ACCUMULATION = 8           # microbatch 4 x 8 = effective batch 32 (classifier.yaml)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
WORKERS = 6                # env §10.3
EXTRACT_BATCH = 32
PCA_RANK = 128             # configs/transition.yaml rank_cap
LAMBDAS = (0.0, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0)   # configs/transition.yaml lambda_grid (7 values)
N_TARGETS = 20
BOOT_JOBS = 8              # env §10.4
READOUT_COMPONENTS = 32
SMOKE_VRAM_GIB = 1.2       # allocator cap in smoke runs (authoring shares the GPU; limit 1.5 GB with context)
V2_FILE = Path("/cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
TEST_IDS = {"run1": "E02_run1", "run2": "E02", "e05": "E05_train", "e06": "E06_train"}


def log(tag: str, message: str) -> None:
    print(f"[e2e {tag} {utc_now()}] {message}", flush=True)


def paths_for(args) -> dict[str, Path]:
    """Scratch layout; smoke runs use separate folders so they never collide with the measured run."""
    base = "e2e_smoke" if args.smoke else "e2e"
    data = scratch("data", args.run_id) / base
    art = scratch("artifacts", args.run_id) / base
    return {"data": data, "images": data / "images", "data_manifest": data / "manifest.json",
            "tag": art / args.tag, "run1_manifest": art / "run1" / "manifest.json"}


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: dict) -> None:
    """Atomic write: a kill never leaves a half-written file under the final name."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- stage 1: synthetic data

def make_image(i: int, folder: str) -> dict:
    """One synthetic radiograph as a 16-bit PNG plus the facts the synthetic targets B are built from."""
    arr, boxes, label = synthetic_radiograph(IMAGE_SIZE, DATA_SEED + i, bits=16)
    name = f"img{i:04d}.png"
    Image.fromarray(arr).save(Path(folder) / name, compress_level=6)
    mask = np.zeros(arr.shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    values = arr.astype(np.float64) / 65535.0
    return {"image_id": f"img{i:04d}", "patient_id": f"pt{i // 3:04d}", "file": name, "label": int(label),
            "boxes": boxes, "n_boxes": len(boxes), "box_area_fraction": float(mask.mean()),
            "blob_intensity": float(values[mask].mean()) if mask.any() else 0.0,
            "sha256": sha256_file(Path(folder) / name)}


def ensure_data(paths: dict[str, Path], n_images: int) -> dict:
    """Generate the images once; later runs re-hash every file against the manifest and reuse them."""
    manifest = read_json(paths["data_manifest"])
    if manifest is not None and manifest.get("n_images") == n_images:
        bad = [rec["file"] for rec in manifest["images"]
               if not (paths["images"] / rec["file"]).exists()
               or sha256_file(paths["images"] / rec["file"]) != rec["sha256"]]
        if bad:
            raise RuntimeError(f"synthetic data differ from their manifest in {len(bad)} files, e.g. {bad[:3]}")
        return {"manifest": manifest, "reused": True}
    paths["images"].mkdir(parents=True, exist_ok=True)
    with multiprocessing.get_context("fork").Pool(8) as pool:   # forked before CUDA initializes
        records = pool.starmap(make_image, [(i, str(paths["images"])) for i in range(n_images)])
    manifest = {"n_images": n_images, "image_size": IMAGE_SIZE, "bits": 16, "data_seed": DATA_SEED,
                "generator": "scripts/stress/common.py:synthetic_radiograph", "images_per_patient": 3,
                "created_utc": utc_now(), "images": records}
    write_json(paths["data_manifest"], manifest)
    return {"manifest": manifest, "reused": False}


# ---------------------------------------------------------------- stage 2: dataset and loader

def letterbox(image: torch.Tensor, canvas: int) -> torch.Tensor:
    """Long side to `canvas` (bilinear, antialiased) and centred zero padding; H x W in, 1 x canvas x canvas out."""
    h, w = image.shape
    scale = canvas / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = F.interpolate(image[None, None], size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    out = torch.zeros(1, canvas, canvas)
    top, left = (canvas - nh) // 2, (canvas - nw) // 2
    out[:, top:top + nh, left:left + nw] = resized[0]
    return out


class SyntheticRadiographs(torch.utils.data.Dataset):
    """Decode -> percentile scaling -> letterbox -> 3 channels -> ImageNet normalization; deterministic."""

    def __init__(self, folder: Path, records: list[dict], canvas: int) -> None:
        self.folder, self.records, self.canvas = folder, records, canvas

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        rec = self.records[index]
        with Image.open(self.folder / rec["file"]) as im:
            pixels = np.asarray(im, dtype=np.float32)
        lo, hi = np.percentile(pixels, [0.5, 99.5])
        pixels = np.clip((pixels - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
        x = letterbox(torch.from_numpy(pixels), self.canvas).expand(3, -1, -1)
        return (x - MEAN) / STD, torch.tensor(float(rec["label"])), index


class EpochSampler(torch.utils.data.Sampler[int]):
    """A permutation from a generator re-seeded as base_seed + epoch: each epoch's order depends only on
    (seed, epoch), so a resumed process replays it exactly although the persistent workers restart."""

    def __init__(self, n: int, base_seed: int) -> None:
        self.n, self.base_seed, self.epoch = n, base_seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.base_seed + self.epoch)
        return iter(torch.randperm(self.n, generator=gen).tolist())

    def __len__(self) -> int:
        return self.n


def seed_worker(worker_id: int) -> None:
    """Seeded workers (env §10.1); one CPU thread each so six workers do not oversubscribe the CPU."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(1)


def make_loader(ds, batch: int, sampler=None, persistent: bool = False):
    # An explicit generator keeps the loader from drawing worker seeds from the global torch RNG.
    return torch.utils.data.DataLoader(ds, batch_size=batch, sampler=sampler, shuffle=False, num_workers=WORKERS,
                                       persistent_workers=persistent, pin_memory=False, worker_init_fn=seed_worker,
                                       generator=torch.Generator().manual_seed(SEED), drop_last=False)


# ---------------------------------------------------------------- stages 3-4: training and checkpoints

def build_model() -> torch.nn.Module:
    """ResNet-50 with weights=None, loaded explicitly from the cached V2 file (rule 2), one output."""
    torch.manual_seed(SEED)
    model = torchvision.models.resnet50(weights=None)
    model.load_state_dict(torch.load(V2_FILE, map_location="cpu", weights_only=True))   # strict
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model.cuda()


def state_digest(model: torch.nn.Module) -> str:
    """SHA-256 over every state_dict entry (parameters and buffers) in order, names included."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_epoch(path: Path) -> int:
    match = re.fullmatch(r"ckpt_epoch(\d+)\.pt", path.name)
    return int(match.group(1)) if match else -1


def list_checkpoints(folder: Path) -> list[Path]:
    return sorted((p for p in folder.glob("ckpt_epoch*.pt") if checkpoint_epoch(p) >= 0), key=checkpoint_epoch)


def clear_tag_dir(folder: Path) -> None:
    """A fresh (non-resumed) run starts from an empty tag folder; only files this module writes are removed."""
    folder.mkdir(parents=True, exist_ok=True)
    for pattern in ("ckpt_epoch*.pt", "*.tmp", "manifest.json", "A.parquet", "T_ridge.npy", "figure.png"):
        for path in folder.glob(pattern):
            path.unlink()


def save_checkpoint(path: Path, model, opt, sched, epoch: int, global_step: int, loss_history: list) -> None:
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
             "epoch": epoch, "global_step": global_step, "loss_history": loss_history,
             "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                     "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)   # atomic: a kill during the save never leaves a truncated ckpt_epoch<N>.pt


def train(args, paths: dict[str, Path], ds) -> dict:
    """Stages 3-4. Returns per-epoch timings, checkpoint facts and the final weights hash."""
    tag = args.tag
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    n_micro = math.ceil(len(ds) / args.microbatch)
    steps_per_epoch = math.ceil(n_micro / ACCUMULATION)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    start_epoch, global_step, loss_history, resumed_from = 0, 0, [], None
    folder = paths["tag"]
    if args.resume:
        existing = list_checkpoints(folder)
        if not existing:
            raise RuntimeError(f"--resume: no checkpoint in {folder}")
        state = torch.load(existing[-1], map_location="cpu", weights_only=False)   # our own file
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch, global_step, loss_history = state["epoch"], state["global_step"], state["loss_history"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch_cpu"])
        torch.cuda.set_rng_state_all(state["rng"]["torch_cuda"])
        resumed_from = {"checkpoint": existing[-1].name, "epoch": start_epoch, "global_step": global_step,
                        "checkpoints_found": [p.name for p in existing]}
        log(tag, f"resumed from {existing[-1].name} (epoch {start_epoch}, step {global_step})")
    else:
        clear_tag_dir(folder)

    sampler = EpochSampler(len(ds), SEED)
    loader = make_loader(ds, args.microbatch, sampler=sampler, persistent=True)
    hot = TelemetrySampler()
    hot.start()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    epochs, micro_done, stop_reason = [], 0, "epochs_completed"
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        t0, wait = time.perf_counter(), 0.0
        batches = iter(loader)
        group_loss = torch.zeros((), device="cuda")
        for i in range(n_micro):
            tw = time.perf_counter()
            x, y, _ = next(batches)
            wait += time.perf_counter() - tw
            # Divide by the actual group size so the final partial group is weighted correctly (spec §8.1).
            group = min(ACCUMULATION, n_micro - (i // ACCUMULATION) * ACCUMULATION)
            loss = F.binary_cross_entropy_with_logits(model(x.cuda()).squeeze(1), y.cuda())
            (loss / group).backward()
            group_loss += loss.detach() / group
            if (i + 1) % ACCUMULATION == 0 or i + 1 == n_micro:
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                loss_history.append(float(group_loss))
                group_loss.zero_()
            micro_done += 1
            if (i + 1) % 50 == 0:
                log(tag, f"epoch {epoch + 1} microbatch {i + 1}/{n_micro}")
            if args.hard_exit_after_microbatches and micro_done >= args.hard_exit_after_microbatches:
                log(tag, f"simulated kill after {micro_done} microbatches (os._exit(137))")
                os._exit(137)   # testing aid only: behaves like SIGKILL, nothing else runs
            if hot.too_hot.is_set():
                raise RuntimeError("thermal guard: GPU reached 85 C; training aborted (rule 6)")
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        path = folder / f"ckpt_epoch{epoch + 1}.pt"
        tc = time.perf_counter()
        save_checkpoint(path, model, opt, sched, epoch + 1, global_step, loss_history)
        save_s = time.perf_counter() - tc
        pruned = []
        if args.keep_checkpoints > 0:
            for old in list_checkpoints(folder)[:-args.keep_checkpoints]:
                old.unlink()
                pruned.append(old.name)
        info = {"epoch": epoch + 1, "seconds": round(seconds, 3), "images_per_s": round(len(ds) / seconds, 3),
                "data_wait_s": round(wait, 3), "optimizer_steps": global_step, "loss_last": loss_history[-1],
                "checkpoint": path.name, "checkpoint_utc": utc_now(), "checkpoint_save_s": round(save_s, 3),
                "checkpoint_mib": round(path.stat().st_size / 2**20, 1),
                "elapsed_s": round(time.perf_counter() - t_start, 1), "pruned": pruned}
        epochs.append(info)
        log(tag, f"epoch {epoch + 1}/{args.epochs} done: {seconds:.1f} s, {info['images_per_s']:.2f} img/s, "
                 f"loss {info['loss_last']:.4f}, checkpoint {path.name}")
        if args.minutes and time.perf_counter() - t_start >= args.minutes * 60:
            stop_reason = "time_bound"
            break
    train_s = time.perf_counter() - t_start
    hot.stop()
    return {"model": model, "epochs": epochs, "start_epoch": start_epoch, "resumed_from": resumed_from,
            "stop_reason": stop_reason, "train_seconds": round(train_s, 2), "loss_history": loss_history,
            "final_weights_sha256": state_digest(model), "global_step": global_step,
            "checkpoints_retained": [p.name for p in list_checkpoints(folder)],
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "max_temp_c": hot.max_temp(), "steps_per_epoch": steps_per_epoch, "microbatches_per_epoch": n_micro}


# ---------------------------------------------------------------- stage 5: matrix A

def penultimate(model, x: torch.Tensor) -> torch.Tensor:
    """ResNet-50 up to avgpool + flatten (classifier.yaml latent layer), 2048-d."""
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    return torch.flatten(model.avgpool(x), 1)


def extract_matrix_a(model, ds, out: Path) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    model.eval()
    loader = make_loader(ds, EXTRACT_BATCH)
    feats, forward_s = [], 0.0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, _, _ in loader:
            tf = time.perf_counter()
            feats.append(penultimate(model, x.cuda()).cpu())   # .cpu() synchronizes
            forward_s += time.perf_counter() - tf
    wall = time.perf_counter() - t0
    a = np.ascontiguousarray(torch.cat(feats).numpy(), dtype=np.float32)
    ids = [rec["image_id"] for rec in ds.records]
    at = np.ascontiguousarray(a.T)   # one contiguous row per Parquet column
    columns = {"image_id": pa.array(ids)} | {f"a{j:04d}": pa.array(at[j]) for j in range(a.shape[1])}
    pq.write_table(pa.table(columns), out, compression="snappy")
    back = pq.read_table(out)
    roundtrip = np.stack([back.column(f"a{j:04d}").to_numpy() for j in range(a.shape[1])], axis=1)
    return {"a": a, "matrix_a_sha256": hashlib.sha256(a.tobytes()).hexdigest(), "shape": list(a.shape),
            "all_finite": bool(np.isfinite(a).all()), "parquet_sha256": sha256_file(out),
            "parquet_mib": round(out.stat().st_size / 2**20, 2),
            "parquet_roundtrip_bitwise": bool(np.array_equal(roundtrip.astype(np.float32), a)),
            "wall_s": round(wall, 3), "images_per_s": round(len(ds) / wall, 3),
            "forward_images_per_s": round(len(ds) / forward_s, 3)}


# ---------------------------------------------------------------- stage 6: ridge transition (CPU)

def synthetic_targets(records: list[dict]) -> np.ndarray:
    """B: the four generating facts plus 16 seeded mixtures of them with noise (20 columns)."""
    base = np.array([[r["label"], r["n_boxes"], r["box_area_fraction"], r["blob_intensity"]] for r in records])
    z = (base - base.mean(axis=0)) / np.where(base.std(axis=0) > 0, base.std(axis=0), 1.0)
    rng = np.random.default_rng(SEED)
    mixed = z @ rng.normal(size=(4, N_TARGETS - 4))
    mixed[:, :4] = np.log1p(np.abs(mixed[:, :4]))   # a few non-linear targets
    return np.hstack([base, mixed + 0.3 * rng.normal(size=mixed.shape)])


def fit_ridge_all(a: np.ndarray, y: np.ndarray) -> dict:
    """Standardize A (zero-variance columns removed) and Y on the fitting rows, project A on its top principal
    components (rank <= 128 and <= n - 1), and solve ridge by SVD for every lambda (mean-loss convention,
    penalty n * lambda; singular values below max(n, r) * eps * s1 are dropped, configs/transition.yaml)."""
    sd = a.std(axis=0)
    keep = sd > 0
    mu, sd = a[:, keep].mean(axis=0), sd[keep]
    x = (a[:, keep] - mu) / sd
    n = x.shape[0]
    rank = min(PCA_RANK, n - 1, x.shape[1])
    v = np.linalg.svd(x, full_matrices=False)[2][:rank].T
    z = x @ v
    y_mu, y_sd = y.mean(axis=0), y.std(axis=0)
    y_sd = np.where(y_sd > 0, y_sd, 1.0)
    u, s, wt = np.linalg.svd(z, full_matrices=False)
    usable = s > max(n, rank) * np.finfo(float).eps * s[0]
    uty = u.T @ ((y - y_mu) / y_sd)
    w = np.stack([wt.T @ (np.where(usable, s / (s**2 + n * lam), 0.0)[:, None] * uty) for lam in LAMBDAS])
    return {"keep": keep, "mu": mu, "sd": sd, "v": v, "w": w, "y_mu": y_mu, "y_sd": y_sd, "rank": rank}


def selected_w(fit: dict, lam_index: np.ndarray) -> np.ndarray:
    return fit["w"][lam_index, :, np.arange(lam_index.size)].T      # r x targets, one lambda per target


def predict(fit: dict, a: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = ((a[:, fit["keep"]] - fit["mu"]) / fit["sd"]) @ fit["v"]
    return (z @ w) * fit["y_sd"] + fit["y_mu"]


def choose_lambda(a: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int) -> np.ndarray:
    """Per-target lambda by grouped inner folds, MAE in original units; ties go to the larger lambda."""
    from sklearn.model_selection import GroupKFold
    maes = []
    for tr, va in GroupKFold(n_splits=folds).split(a, groups=groups):
        fit = fit_ridge_all(a[tr], y[tr])
        maes.append([np.abs(predict(fit, a[va], fit["w"][k]) - y[va]).mean(axis=0) for k in range(len(LAMBDAS))])
    mae = np.mean(maes, axis=0)                                       # lambdas x targets
    return len(LAMBDAS) - 1 - np.argmin(mae[::-1], axis=0)


def transition_matrix(fit: dict, lam_index: np.ndarray) -> np.ndarray:
    """T = D_A^-1 V_r W (k_kept x targets), in standardized-target units."""
    return (fit["v"] / fit["sd"][:, None]) @ selected_w(fit, lam_index)


def ridge_transition(a32: np.ndarray, records: list[dict], outer: int, inner: int, out: Path) -> dict:
    from sklearn.model_selection import GroupKFold
    a = a32.astype(np.float64)
    y = synthetic_targets(records)
    groups = np.array([r["patient_id"] for r in records])
    digest = hashlib.sha256()
    folds, t0 = [], time.perf_counter()
    for tr, te in GroupKFold(n_splits=outer).split(a, groups=groups):
        lam = choose_lambda(a[tr], y[tr], groups[tr], inner)
        fit = fit_ridge_all(a[tr], y[tr])
        mae = np.abs(predict(fit, a[te], selected_w(fit, lam)) - y[te]).mean(axis=0)
        mae_mean = np.abs(y[tr].mean(axis=0) - y[te]).mean(axis=0)     # mean baseline, for context
        t_fold = transition_matrix(fit, lam)
        digest.update(t_fold.tobytes())
        digest.update(lam.astype(np.int64).tobytes())
        folds.append({"mae_pooled": float(mae.mean()), "mean_baseline_mae_pooled": float(mae_mean.mean()),
                      "lambda_index": lam.tolist(), "rank": fit["rank"]})
    lam_final = choose_lambda(a, y, groups, inner)
    fit_final = fit_ridge_all(a, y)
    t_final = transition_matrix(fit_final, lam_final)
    digest.update(t_final.tobytes())
    digest.update(lam_final.astype(np.int64).tobytes())
    np.save(out, t_final)
    return {"ridge_coef_sha256": digest.hexdigest(), "t_final_shape": list(t_final.shape),
            "lambda_final": [LAMBDAS[k] for k in lam_final], "outer_folds": folds,
            "outer": outer, "inner": inner, "seconds": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------- stage 7: bootstrap (joblib)

def bootstrap_replicate(b: int, z: np.ndarray, y: np.ndarray, members: list[np.ndarray]) -> float:
    """One patient-cluster bootstrap replicate: fit a logistic readout on the resample, AUROC out of bag."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rng = np.random.default_rng(BOOT_SEED + b)
        idx = np.concatenate([members[p] for p in rng.integers(0, len(members), size=len(members))])
        oob = np.setdiff1d(np.arange(y.size), idx)
        if np.unique(y[idx]).size < 2 or np.unique(y[oob]).size < 2:
            return float("nan")
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(z[idx], y[idx])
        return float(roc_auc_score(y[oob], clf.decision_function(z[oob])))


def bootstrap(a32: np.ndarray, records: list[dict], n_boot: int) -> dict:
    from joblib import Parallel, delayed
    a = a32.astype(np.float64)
    a = a[:, a.std(axis=0) > 0]
    x = (a - a.mean(axis=0)) / a.std(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = min(READOUT_COMPONENTS, s.size)
    z = u[:, :k] * s[:k]
    z = (z - z.mean(axis=0)) / np.where(z.std(axis=0) > 0, z.std(axis=0), 1.0)
    y = np.array([r["label"] for r in records])
    patients = sorted({r["patient_id"] for r in records})
    members = [np.array([i for i, r in enumerate(records) if r["patient_id"] == p]) for p in patients]
    t0 = time.perf_counter()
    aucs = np.array(Parallel(n_jobs=BOOT_JOBS)(delayed(bootstrap_replicate)(b, z, y, members)
                                               for b in range(n_boot)), dtype=np.float64)
    wall = time.perf_counter() - t0
    ok = aucs[np.isfinite(aucs)]
    summary = {"n": int(n_boot), "n_nan": int(n_boot - ok.size),
               "mean": float(ok.mean()) if ok.size else None, "sd": float(ok.std(ddof=1)) if ok.size > 1 else None,
               "p2_5": float(np.percentile(ok, 2.5)) if ok.size else None,
               "p97_5": float(np.percentile(ok, 97.5)) if ok.size else None}
    return {"aucs": aucs, "summary": summary, "wall_s": round(wall, 3), "n_jobs": BOOT_JOBS,
            "seconds_per_replicate_wall": round(wall / n_boot, 5),
            # the replicate vector itself is hashed, which is stricter than hashing the rounded summary
            "bootstrap_summary_sha256": hashlib.sha256(aucs.tobytes()).hexdigest()}


# ---------------------------------------------------------------- stage 8: figure

def figure(loss_history: list, aucs: np.ndarray, out: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))
    ax1.plot(range(1, len(loss_history) + 1), loss_history)
    ax1.set(xlabel="optimizer step", ylabel="BCE loss", title="training loss")
    ax2.hist(aucs[np.isfinite(aucs)], bins=20)
    ax2.set(xlabel="out-of-bag AUROC", ylabel="replicates", title="bootstrap")
    fig.tight_layout()
    fig.savefig(out, dpi=100, metadata={"Software": None})
    plt.close(fig)
    return sha256_file(out)


# ---------------------------------------------------------------- orchestration

def pipeline_config(args, outer: int, inner: int, n_boot: int) -> dict:
    """Everything that determines the hashes; the configuration hash is taken over this dict."""
    return {"seed": SEED, "data_seed": DATA_SEED, "boot_seed": BOOT_SEED, "n_images": args.n_images,
            "image_size": IMAGE_SIZE, "canvas": args.canvas, "epochs": args.epochs, "microbatch": args.microbatch,
            "accumulation": ACCUMULATION, "optimizer": "adamw", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "schedule": "cosine_per_optimizer_step", "workers": WORKERS, "extract_batch": EXTRACT_BATCH,
            "pca_rank": PCA_RANK, "lambdas": list(LAMBDAS), "n_targets": N_TARGETS, "outer_folds": outer,
            "inner_folds": inner, "n_boot": n_boot, "boot_jobs": BOOT_JOBS, "readout_components": READOUT_COMPONENTS}


def run_pipeline(args, r: Result) -> dict:
    paths = paths_for(args)
    paths["tag"].mkdir(parents=True, exist_ok=True)
    outer, inner, n_boot = (2, 2, 20) if args.smoke else (5, 4, 200)
    config = pipeline_config(args, outer, inner, n_boot)
    stages: dict[str, float] = {}
    classifier = yaml.safe_load((REPO / "configs/base_model/classifier.yaml").read_text(encoding="utf-8"))

    t = time.perf_counter()
    data = ensure_data(paths, args.n_images)
    stages["1_data"] = round(time.perf_counter() - t, 3)
    records = data["manifest"]["images"]
    r.metric("data", {"reused": data["reused"], "n_images": len(records), "folder": str(paths["images"]),
                      "positives": sum(rec["label"] for rec in records),
                      "patients": len({rec["patient_id"] for rec in records})})

    t = time.perf_counter()
    ds = SyntheticRadiographs(paths["images"], records, args.canvas)
    first = ds[0][0]
    stages["2_dataset_first_item"] = round(time.perf_counter() - t, 3)
    r.metric("dataset_item_shape", list(first.shape))

    init_sha = sha256_file(V2_FILE)
    if not r.check("init_weights_sha256_matches_classifier_yaml", init_sha, "==", classifier["init_weights_sha256"]):
        raise RuntimeError(f"{V2_FILE} hash {init_sha} differs from classifier.yaml")
    r.metric("fp32_policy", protocol_mode(True))
    if args.smoke:   # the GPU is shared during authoring: cap the allocator (the CUDA context adds ~0.3 GB)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, SMOKE_VRAM_GIB * 2**30 / total))

    t = time.perf_counter()
    trained = train(args, paths, ds)
    stages["3_4_train_and_checkpoints"] = round(time.perf_counter() - t, 3)
    manifest = {"tag": args.tag, "phase": args.phase, "run_id": args.run_id, "smoke": bool(args.smoke),
                "created_utc": utc_now(), "git": git_state(), "image_id": image_id(),
                "uv_lock_sha256": sha256_file(REPO / "uv.lock"),
                "config": config, "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                "classifier_yaml_sha256": sha256_file(REPO / "configs/base_model/classifier.yaml"),
                "runtime_env_sha256": sha256_file(REPO / "configs/runtime.env"),
                "data_manifest_sha256": sha256_file(paths["data_manifest"]), "init_weights_sha256": init_sha,
                "final_weights_sha256": trained["final_weights_sha256"], "epochs": trained["epochs"],
                "resumed_from": trained["resumed_from"], "stop_reason": trained["stop_reason"]}

    if args.phase == "full":
        t = time.perf_counter()
        mat = extract_matrix_a(trained["model"], ds, paths["tag"] / "A.parquet")
        stages["5_matrix_a"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        ridge = ridge_transition(mat["a"], records, outer, inner, paths["tag"] / "T_ridge.npy")
        stages["6_ridge"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        boot = bootstrap(mat["a"], records, n_boot)
        stages["7_bootstrap"] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        fig_sha = figure(trained["loss_history"], boot["aucs"], paths["tag"] / "figure.png")
        stages["8_figure"] = round(time.perf_counter() - t, 3)
        manifest |= {"matrix_a_sha256": mat["matrix_a_sha256"], "matrix_a_parquet_sha256": mat["parquet_sha256"],
                     "ridge_coef_sha256": ridge["ridge_coef_sha256"],
                     "bootstrap_summary_sha256": boot["bootstrap_summary_sha256"],
                     "bootstrap_summary": boot["summary"], "figure_sha256_informational": fig_sha}
        r.metric("matrix_a", {k: v for k, v in mat.items() if k != "a"})
        r.metric("ridge", ridge)
        r.metric("bootstrap", {k: v for k, v in boot.items() if k != "aucs"})

    t = time.perf_counter()
    manifest["stage_seconds"] = stages
    write_json(paths["tag"] / "manifest.json", manifest)
    stages["9_manifest"] = round(time.perf_counter() - t, 3)

    r.metric("stage_seconds", stages)
    r.metric("training", {k: v for k, v in trained.items() if k not in ("model", "loss_history", "epochs")})
    r.metric("epochs", trained["epochs"])
    r.metric("hashes", {k: v for k, v in manifest.items() if k.endswith(("sha256", "_informational"))})
    r.metric("manifest_path", str(paths["tag"] / "manifest.json"))
    final = (f"DONE tag={args.tag} phase={args.phase} epochs_completed={len(trained['epochs'])} "
             f"stop={trained['stop_reason']} final_weights_sha256={trained['final_weights_sha256']}")
    log(args.tag, final)
    manifest["final_log_line"] = final
    return manifest | {"_trained": trained, "_paths": paths}


def evaluate(args, r: Result, result: dict) -> None:
    """Tag-specific criteria against run1's manifest (E02, E03) or the E05/E06 facts."""
    trained, paths = result["_trained"], result["_paths"]
    ref = read_json(paths["run1_manifest"]) if args.tag != "run1" else None
    if args.tag in ("run2", "resume") and args.resume == (args.tag == "resume"):
        if ref is None:
            r.note(f"run1 manifest missing at {paths['run1_manifest']}: the comparison is not estimable.")
            r.finish("NE")
            return
        r.metric("run1_git_commit", ref.get("git", {}).get("commit"))
        r.check("config_sha256_equals_run1", result["config_sha256"], "==", ref.get("config_sha256"))
        r.check("data_manifest_sha256_equals_run1", result["data_manifest_sha256"], "==",
                ref.get("data_manifest_sha256"))
        if args.tag == "run2":
            for key in ("matrix_a_sha256", "ridge_coef_sha256", "bootstrap_summary_sha256"):
                r.check(f"{key}_equals_run1", result.get(key), "==", ref.get(key))
            r.metric("final_weights_equal_run1", result["final_weights_sha256"] == ref.get("final_weights_sha256"))
        else:
            # A kill that lands after the last checkpoint would make the resume trivial, so require a real one.
            r.check("resume_started_before_final_epoch", trained["start_epoch"], "<", args.epochs)
            r.check("final_weights_sha256_equals_run1", result["final_weights_sha256"], "==",
                    ref.get("final_weights_sha256"))
    elif args.tag == "resume":
        r.note("Pre-kill run completed without being killed; for E03 the runner must docker kill it in epoch 2.")
    elif args.tag == "e05":
        retained = trained["checkpoints_retained"]
        r.metric("epochs_completed", len(trained["epochs"]))
        r.metric("checkpoint_times", [{k: e[k] for k in ("epoch", "checkpoint_utc", "elapsed_s", "checkpoint_save_s")}
                                      for e in trained["epochs"]])
        r.metric("checkpoints_retained_names", retained)
        r.metric("final_log_line", result["final_log_line"])
        if args.minutes:
            r.check("ran_until_time_bound", trained["train_seconds"], ">=", args.minutes * 60)
        if args.keep_checkpoints:
            r.check("checkpoints_retained", len(retained), "==", min(args.keep_checkpoints, len(trained["epochs"])))
    elif args.tag == "e06":
        epoch_s = trained["epochs"][0]["seconds"] if trained["epochs"] else None
        r.metric("wall_s", trained["train_seconds"])
        r.metric("epoch1_seconds", epoch_s)
        ref_s = (ref or {}).get("epochs", [{}])[0].get("seconds") if ref else None
        r.metric("run1_epoch1_seconds", ref_s)
        r.metric("slowdown_vs_run1", round(epoch_s / ref_s, 3) if epoch_s and ref_s else None)
        if ref_s is None:
            r.note("run1 manifest missing, so the slowdown against run1 is not estimable here (T01 can pair them).")


def main() -> int:
    def add(p):
        p.add_argument("--tag", required=True, help="run1, run2, resume, e05, e06 (other tags: ad hoc runs)")
        p.add_argument("--phase", choices=("full", "train"), default="full", help="full = stages 1-9; train = 1-4")
        p.add_argument("--resume", action="store_true", help="continue from the tag's latest checkpoint")
        p.add_argument("--epochs", type=int, default=None, help="maximum epochs (default 2; smoke 1)")
        p.add_argument("--minutes", type=float, default=0.0, help="stop after the epoch that passes this bound")
        p.add_argument("--keep-checkpoints", type=int, default=0, help="keep only the newest K (0 = all)")
        p.add_argument("--n-images", type=int, default=None, help="synthetic images (default 600; smoke 24)")
        p.add_argument("--microbatch", type=int, default=None, help="default 4; smoke 2")
        p.add_argument("--canvas", type=int, default=None, help="letterbox size (default 512; smoke 256)")
        p.add_argument("--hard-exit-after-microbatches", type=int, default=0,
                       help="testing aid: os._exit(137) after N microbatches, a scripted stand-in for docker kill")
    args = parse_args(__doc__.splitlines()[0], add)
    args.epochs = args.epochs or (1 if args.smoke else 2)
    args.n_images = args.n_images or (24 if args.smoke else 600)
    args.microbatch = args.microbatch or (2 if args.smoke else 4)
    args.canvas = args.canvas or (256 if args.smoke else 512)
    if args.tag == "resume":
        test_id = "E03" if args.resume else "E03_prekill"
    else:
        test_id = TEST_IDS.get(args.tag, f"E02_{args.tag}")
    if not wanted(args, test_id):
        return 0
    params = {k: getattr(args, k) for k in ("tag", "phase", "resume", "epochs", "minutes", "keep_checkpoints",
                                            "n_images", "microbatch", "canvas", "hard_exit_after_microbatches")}
    with Result(args, test_id, "S5", params) as r:
        result = run_pipeline(args, r)
        evaluate(args, r, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
