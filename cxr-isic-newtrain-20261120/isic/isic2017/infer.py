"""Inference of the frozen study models on a cached split (validation pass and test opening; design plan 10, 11).

Per cell: the full-train model and the five fold models, each loaded from its verified ``best.pt`` (the ImageNet
weight file is hash-checked by the factory before the architecture is built); per image the identity-view logits,
the mean logits over the 8 D4 views (TTA), and the identity-view A of the full-train model; optionally the identity
view Grad-CAM of head 0 and, for grid cells, the exact grid contributions of the full-train model. The variants of
section 11: ``full``, ``ensemble`` (mean of the five fold models' logits), ``full_tta``, ``ensemble_tta``. TTA is for
predictions only; A and every map use the identity view. Labels are never passed to the models (zero placeholders).

The randomisation control at test (decision A11 of the analysis decisions payload): ``randomisation_maps`` repeats
the ``rand`` stage of ``steps/fit.py`` on the full-train model (deep copy; ``torch.manual_seed(randomization_seed)``;
``train.reinit_`` of the head, then also of ``train.last_stage``; ``train.attribution_maps``, identity view) for the
given rows; no learning.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from . import adapter as AD
from . import train as T
from .common import file_sha256

FOLD_FITS = ("0", "1", "2", "3", "4")
VARIANTS = ("full", "ensemble", "full_tta", "ensemble_tta")
RAND_VARIANTS = ("head", "head_last_stage")       # steps/fit.py VARIANTS (the cascading randomisation control)


def ckpt_file(cfg: dict, cell: str, fit: str) -> Path:
    """``<ckpt>/<cell>/<fold k | full>/best.pt`` (the layout of steps/fit.fit_dirs, study tree)."""
    return Path(cfg["paths"]["ckpt"]) / cell / ("full" if fit == "full" else f"fold{fit}") / "best.pt"


def load_model(cfg: dict, cell: str, fit: str, dev: torch.device) -> tuple[T.IsicCell, str]:
    w = cfg["classifier"]["weights"][T.backbone_of(cell)]
    model = T.build_isic_cell(cell, len(AD.HEADS), Path(cfg["paths"]["weights"]) / w["file"], str(w["sha256"]))
    f = ckpt_file(cfg, cell, fit)
    sha = file_sha256(f)
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    return model.to(dev).eval(), sha


@torch.no_grad()
def predict_views(model, npy: Path, n: int, im: dict, run: dict, dev: torch.device,
                  flag: T.RequeueFlag = T.NO_FLAG) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(identity logits, D4-mean logits, identity A) for canvas rows 0..n-1, in row order."""
    ds = T.CanvasRGBSet(npy, np.arange(n), np.zeros((n, len(AD.HEADS)), np.float32), 0, False)
    L0, L8, A, R = [], [], [], []
    for x, _, r in T.loader(ds, int(run["eval_batch"]), run):
        flag.check()
        x = T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
        logits, a = model(x)
        views = [logits] + [model(T.d4_torch(x, k))[0] for k in range(1, T.D4_ORDER)]
        L0.append(logits.double().cpu().numpy())
        L8.append(torch.stack(views).mean(0).double().cpu().numpy())
        A.append(a.float().cpu().numpy())
        R.append(r.numpy())
    rows = np.concatenate(R)
    if not np.array_equal(rows, np.arange(n)):
        raise RuntimeError("inference rows are out of order")
    return np.concatenate(L0), np.concatenate(L8), np.concatenate(A)


def randomisation_maps(model, rows: np.ndarray, npy: Path, n: int, im: dict, run: dict, dev: torch.device,
                       flag: T.RequeueFlag = T.NO_FLAG) -> dict:
    """The ``rand`` stage of ``steps/fit.py`` on ``model`` for canvas ``rows`` (sorted): per variant (head; head + last
    stage) a deep copy re-initialised under ``torch.manual_seed(run["randomization_seed"])`` and its identity-view
    Grad-CAM (len(rows), 16, 16) and grid contributions (len(rows), 4, 4) or None. ``model`` itself is unchanged."""
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    Y0 = np.zeros((n, len(AD.HEADS)), np.float32)                # labels never reach the model
    out = {"rows": rows, "gradcam": {}, "grid": {}, "seed": int(run["randomization_seed"])}
    for variant in RAND_VARIANTS:
        m2 = copy.deepcopy(model)
        torch.manual_seed(int(run["randomization_seed"]))
        T.reinit_(m2.cell.head)
        if variant == "head_last_stage":
            T.reinit_(T.last_stage(m2))
        m2.eval()
        cams, ct, rr = T.attribution_maps(m2, rows, npy, Y0, im, run, dev, int(run["gradcam_batch"]), flag)
        if not np.array_equal(rr, rows):
            raise RuntimeError("randomisation rows are out of order")
        out["gradcam"][variant], out["grid"][variant] = cams, ct
        del m2
    if all(v is None for v in out["grid"].values()):
        out["grid"] = None
    return out


def cell_inference(cfg: dict, cell: str, npy: Path, n: int, dev: torch.device, maps: bool,
                   flag: T.RequeueFlag = T.NO_FLAG, rand_rows: np.ndarray | None = None) -> dict:
    """The four variants' logits (n, 2), A of the full-train model, the checkpoint hashes and (``maps``) the
    full-train model's identity-view Grad-CAM (n, 16, 16) and grid contributions (n, 4, 4) or None; with ``maps``
    and ``rand_rows`` also the randomisation control of the full-train model on those rows (``randomisation``)."""
    im, run = cfg["imaging"], cfg["_run"]
    if np.load(npy, mmap_mode="r").shape[0] != n:
        raise RuntimeError("the canvas array does not match the index")
    model, sha_full = load_model(cfg, cell, "full", dev)
    full, full_tta, A = predict_views(model, npy, n, im, run, dev, flag)
    out = {"A": A, "ckpt_sha256": {"full": sha_full}, "gradcam": None, "grid": None, "randomisation": None}
    if maps:
        cams, ct, rr = T.attribution_maps(model, np.arange(n), npy, np.zeros((n, len(AD.HEADS)), np.float32), im, run,
                                          dev, int(run["gradcam_batch"]), flag)
        if not np.array_equal(rr, np.arange(n)):
            raise RuntimeError("attribution rows are out of order")
        out["gradcam"], out["grid"] = cams, ct
        if rand_rows is not None:
            out["randomisation"] = randomisation_maps(model, rand_rows, npy, n, im, run, dev, flag)
    del model
    fold_l, fold_t = [], []
    for k in FOLD_FITS:
        m, sha = load_model(cfg, cell, k, dev)
        out["ckpt_sha256"][k] = sha
        l0, l8, _ = predict_views(m, npy, n, im, run, dev, flag)
        fold_l.append(l0)
        fold_t.append(l8)
        del m
    out["variants"] = {"full": full, "ensemble": np.mean(fold_l, axis=0), "full_tta": full_tta,
                       "ensemble_tta": np.mean(fold_t, axis=0)}
    for v, L in out["variants"].items():
        if L.shape != (n, len(AD.HEADS)) or not np.isfinite(L).all():
            raise RuntimeError(f"{cell} {v}: non-finite or misshaped logits")
    return out


# ------------------------------------------------------------------------------------------------ seeds 2-3 (1642)
FULL_VARIANTS = ("full", "full_tta")              # the full-train model's variants (no fold model is used)


class NonFiniteOutput(RuntimeError):
    """A seed 2-3 model output that is not finite (logits, T0 or t_model): a NON-INTEGRITY failure that the openings
    record as ``evaluation_failed`` (integrator 20261119-233710Z ruling L1). Raised only by the seed 2-3 code."""


def release_memory() -> None:
    """After a recorded seed 2-3 failure (L1): free unreachable tensors and the CUDA cache before the next model."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def full_model_inference(cfg: dict, cell: str, ckpt: Path, npy: Path, n: int, dev: torch.device, maps: bool,
                         flag: T.RequeueFlag = T.NO_FLAG, rand_rows: np.ndarray | None = None) -> dict:
    """PI FINAL 20261119-1642 (B): ``cell_inference`` for ONE full-train model given by its checkpoint file (a seed
    2-3 full fit, ``fit.fit_dirs`` of the seeded config): the variants ``full`` and ``full_tta`` only, A, the
    checkpoint hash and (``maps``) Grad-CAM, grid contributions and the randomisation control on ``rand_rows``, by the
    same functions and in the same order as ``cell_inference``. It never loads a seed 1 file and changes nothing of
    ``cell_inference``."""
    im, run = cfg["imaging"], cfg["_run"]
    if np.load(npy, mmap_mode="r").shape[0] != n:
        raise RuntimeError("the canvas array does not match the index")
    w = cfg["classifier"]["weights"][T.backbone_of(cell)]
    model = T.build_isic_cell(cell, len(AD.HEADS), Path(cfg["paths"]["weights"]) / w["file"], str(w["sha256"]))
    sha = file_sha256(ckpt)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model = model.to(dev).eval()
    full, full_tta, A = predict_views(model, npy, n, im, run, dev, flag)
    out = {"A": A, "ckpt_sha256": {"full": sha}, "gradcam": None, "grid": None, "randomisation": None,
           "variants": {"full": full, "full_tta": full_tta}}
    if maps:
        cams, ct, rr = T.attribution_maps(model, np.arange(n), npy, np.zeros((n, len(AD.HEADS)), np.float32), im, run,
                                          dev, int(run["gradcam_batch"]), flag)
        if not np.array_equal(rr, np.arange(n)):
            raise RuntimeError("attribution rows are out of order")
        out["gradcam"], out["grid"] = cams, ct
        if rand_rows is not None:
            out["randomisation"] = randomisation_maps(model, rand_rows, npy, n, im, run, dev, flag)
    del model
    for v, L in out["variants"].items():
        if L.shape != (n, len(AD.HEADS)):
            raise RuntimeError(f"{cell} {v}: misshaped logits")
        if not np.isfinite(L).all():
            raise NonFiniteOutput(f"{cell} {v}: non-finite logits")
    return out
