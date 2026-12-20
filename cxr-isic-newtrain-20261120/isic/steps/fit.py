#!/usr/bin/env python3
"""ISIC fit step: one cell, one fit (an outer fold 0-4 or the full-train fit ``full``). PORTED from
pilot/steps/s03_prelim_fold.py at commit 6a0dbecf (integrator decision O1: never import pilot/), with the ISIC
changes of the design plan: ImageNet initialisation from the hash-pinned public weights (no CheXpert trunk), RGB
canvases, D4 plus intensity augmentation, two heads (melanoma = head 0, seborrheic keratosis), and a cooperative
requeue: on SIGUSR1/SIGTERM the running epoch or stage is abandoned and the process exits with code 99, which the
Slurm wrapper turns into ``scontrol requeue``; the rerun resumes from the last epoch checkpoint.

Outer fold k: train on the fold's ``fit`` groups, early-stop on the melanoma AP of ``select``, calibrate (per-head
temperature and the max-F1 threshold t_model) on ``select``; extract A, logits and calibrated probabilities for every
train image (identity view); Grad-CAM of head 0 and, for grid cells, the exact grid contributions on the held-out fold;
the cascading randomisation control (head; head + last stage) on held-out melanoma positives.

Full-train fit: all train images, a FIXED number of epochs = median of the cell's five fold best epochs plus one
(fixed from the verified fold records before the fit); extraction of A and logits for every train image. Its
temperatures and threshold come from the official validation split in the validation pass (design plan 11), not here.

Power-cut and pre-emption safety (as the source): ``last.pt`` (model, optimiser, state, torch RNG, best weights) is
written atomically after every epoch and bound to the run identity; every output is atomic; each stage publishes a
receipt LAST and is skipped only when its receipt verifies.

``--memprobe N --probe-mb M``: N training microbatches at microbatch M, one evaluation batch and one attribution batch
of the backbone's grid cell on the GPU; writes ``microbatch_choice_<backbone>.json`` when no OOM occurred and the peak
reserved memory is at most ``run.memprobe_max_gib``, else exits 3.

``--smoke N``: a separate tree (``<artifacts>/smoke``, ``<ckpt>/smoke``) that the study never reads; N fit images (half
melanoma where possible), a few select and held-out images, ``--smoke-epochs`` epochs.

Seeds (PI FINAL 20261119-1526 decision 2; config block ``seeds``): ``--seed n`` (1, 2 or 3; default 1) runs the fit
with the classifier seed ``seeds.values[n]`` (``seeded``). Seed 1 is the primary run: its folders are unchanged
(``<artifacts|ckpt>/<cell>/<fold k | full>``); seeds 2 and 3 write to ``<artifacts|ckpt>/<cell>/seed<n>/...``. The
folds come from the train cache and are the same for every seed. Every fit identity carries ``"seed": n`` and the
classifier block with that seed's value, so no receipt of one seed can stand for another. The memory probe and the
smoke fit run with seed 1 only.

Exploratory, not pre-registered.

    python isic/steps/fit.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
        --cell cnxt_grid --fold 0 [--seed 2]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
import yaml
from isic2017 import adapter as AD
from isic2017 import train as T
from isic2017.cache import ADMISSION_BY, verify_audit, verify_cache
from isic2017.common import (
    StageStore,
    atomic_save_npy,
    atomic_torch_save,
    atomic_write_json,
    code_sha256,
    environment,
    file_sha256,
    get_logger,
    hash_ids,
    load_config,
    now_utc,
)
from sklearn.metrics import average_precision_score, roc_auc_score

FITS = ("0", "1", "2", "3", "4", "full")
SEEDS = (1, 2, 3)               # PI FINAL 20261119-1526 decision 2
PRIMARY_SEED = 1
SENSITIVITY_SEEDS = (2, 3)
VARIANTS = ("head", "head_last_stage")
EXTRACT_FOLD = ("A.npy", "logits.npy", "probs.npy", "rows.npy", "calibration.json")
EXTRACT_FULL = ("A.npy", "logits.npy", "rows.npy")
CODE_FILES = ["isic/steps/fit.py", "isic/isic2017/train.py", "isic/isic2017/common.py", "isic/isic2017/cache.py",
              "isic/isic2017/adapter.py", "src/cxr_audit/models/factory.py", "src/cxr_audit/models/heads.py",
              "src/cxr_audit/models/backbones.py", "src/cxr_audit/provenance/hashing.py"]
LABEL = "exploratory, not pre-registered"


def load_all(config: str, run_config: str) -> dict:
    cfg = load_config(config)
    run = yaml.safe_load(Path(run_config).read_text(encoding="utf-8"))
    cfg["_run"] = run["run"]
    cfg["_run_config_sha256"] = file_sha256(run_config)
    return cfg


def seed_value(cfg: dict, seed: int) -> int:
    """The declared classifier seed of seed ``seed`` (config ``seeds.values``)."""
    vals = cfg["seeds"]["values"]
    if sorted(vals) != list(SEEDS) or int(cfg["seeds"]["primary"]) != PRIMARY_SEED:
        raise RuntimeError(f"the config declares seeds {sorted(vals)}, not {list(SEEDS)} with primary {PRIMARY_SEED}")
    if seed not in SEEDS:
        raise RuntimeError(f"seed {seed!r} is not one of {list(SEEDS)}")
    return int(vals[seed])


def seed_of(cfg: dict) -> int:
    """The seed a config belongs to (a config without ``_seed`` is seed 1, the primary run), checked against its
    classifier seed: seed 1's declared value must equal ``classifier.seed`` as written."""
    seed = int(cfg.get("_seed", PRIMARY_SEED))
    if int(cfg["classifier"]["seed"]) != seed_value(cfg, seed):
        raise RuntimeError(f"classifier.seed {cfg['classifier']['seed']} is not the declared value of seed {seed}")
    return seed


def seeded(cfg: dict, seed: int) -> dict:
    """The config of seed ``seed``, from the config as loaded (seed 1): ``classifier.seed`` set to the seed's declared
    value and ``_seed`` = ``seed``. Seed 1 leaves the classifier block unchanged."""
    if seed_of(cfg) != PRIMARY_SEED:
        raise RuntimeError("seeded() takes the config as loaded (seed 1)")
    out = copy.deepcopy(cfg)
    out["classifier"]["seed"] = seed_value(cfg, seed)
    out["_seed"] = seed
    return out


def fit_dirs(cfg: dict, cell: str, fit: str, smoke: bool) -> tuple[Path, Path]:
    art, ck = Path(cfg["paths"]["artifacts"]), Path(cfg["paths"]["ckpt"])
    seed = seed_of(cfg)
    if smoke:
        if seed != PRIMARY_SEED:
            raise RuntimeError("the smoke fit runs with seed 1 only")
        art, ck = art / "smoke", ck / "smoke"
    tag = "full" if fit == "full" else f"fold{fit}"
    if seed != PRIMARY_SEED:
        return art / cell / f"seed{seed}" / tag, ck / cell / f"seed{seed}" / tag
    return art / cell / tag, ck / cell / tag


def is_grid(cell: str) -> bool:
    from cxr_audit.models.factory import CELLS
    return CELLS[cell].bottleneck == "grid"


def required(stage: str, out: Path, ck: Path, cell: str, full: bool) -> list[Path]:
    """The exact member set of each stage receipt (ported from s03_prelim_fold.required)."""
    g = is_grid(cell)
    att = [out / "gradcam_heldout.npy", out / "gradcam_rows.npy"] + ([out / "grid_contrib_heldout.npy"] if g else [])
    rnd = ([out / f"gradcam_rand_{v}.npy" for v in VARIANTS]
           + ([out / f"grid_contrib_rand_{v}.npy" for v in VARIANTS] if g else []) + [out / "rand_rows.npy"])
    ext = [out / n for n in (EXTRACT_FULL if full else EXTRACT_FOLD)]
    return {"train": [out / "train_done.json", ck / "best.pt"], "extract": ext, "attrib": att, "rand": rnd,
            "complete": [out / "train_done.json", *ext, *([] if full else att + rnd), out / "MANIFEST.fit.json",
                         ck / "best.pt"]}[stage]


def load_inputs(cfg: dict):
    """The verified train cache AND the verified label-free validation audit (review B-M3): a smoke fit, a study fit
    and the memory probe all refuse to start while the audit is missing, stale or altered. Both identities are bound
    into the fit identity."""
    cache = Path(cfg["paths"]["cache"])
    ident = verify_cache(cache, "train")
    ident = {**ident, "validation_audit": verify_audit(cfg, cache, ident)}
    idx = pd.read_parquet(cache / "train_index.parquet")
    AD.assert_split(idx["split"], "train")
    if hash_ids(idx["image_id"]) != ident["ordered_id_sha256"]:
        raise RuntimeError("the train index differs from the cache receipt")
    Y = idx[list(AD.HEADS)].to_numpy(dtype=np.float32)
    npy = cache / "train_canvas_512.npy"
    if np.load(npy, mmap_mode="r").shape != (len(idx), 512, 512, 3):
        raise RuntimeError("the canvas array does not match the index")
    return idx, Y, npy, ident


def weights_of(cfg: dict, cell: str) -> tuple[Path, str]:
    w = cfg["classifier"]["weights"][T.backbone_of(cell)]
    return Path(cfg["paths"]["weights"]) / w["file"], str(w["sha256"])


def microbatch(cfg: dict, cell: str, ck_root: Path, dev: torch.device) -> tuple[int, int, str | None]:
    run, bb = cfg["_run"], T.backbone_of(cell)
    mb, choice_sha = int(run["microbatch"][bb]), None
    if dev.type == "cuda" and run.get("require_memprobe", True):
        f = ck_root / f"microbatch_choice_{bb}.json"
        if not f.is_file():
            raise RuntimeError(f"{f.name} is missing: run the memory probe (--memprobe) first")
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec.get("passed") is not True:
            raise RuntimeError(f"{f.name}: the memory probe did not pass")
        mb, choice_sha = int(rec["microbatch"]), file_sha256(f)
    eff = int(cfg["classifier"]["effective_batch"])
    if mb < 1 or eff % mb:
        raise ValueError(f"effective batch {eff} is not a multiple of microbatch {mb}")
    return mb, eff // mb, choice_sha


def make_identity(cfg: dict, cell: str, fit: str, smoke: dict | None, dev: torch.device, mb: int, accum: int,
                  choice_sha: str | None, inputs: dict, plan: dict | None) -> dict:
    c, run = cfg["classifier"], cfg["_run"]
    return {"run_id": cfg["run_id"], "cell": cell, "fit": fit, "seed": seed_of(cfg), "smoke": smoke,
            "device": dev.type,
            "classifier": {k: c[k] for k in sorted(c)}, "imaging": cfg["imaging"],
            "run": {k: run[k] for k in ("eval_batch", "gradcam_batch", "randomization_seed")},
            "microbatch": mb, "accumulation": accum, "microbatch_choice_sha256": choice_sha,
            "weights_sha256": weights_of(cfg, cell)[1], "inputs": inputs, "config_sha256": cfg["_config_sha256"],
            "code_sha256": code_sha256(CODE_FILES), "full_train_plan": plan, "label": LABEL}


def smoke_rows(rows: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Up to k rows, half positives of head 0 where possible (both classes are needed for an AP)."""
    pos, neg = rows[y[rows] == 1], rows[y[rows] != 1]
    take = min(len(pos), max(1, k // 2))
    return np.sort(np.concatenate([pos[:take], neg[: k - take]]))


def fit_rows_of(idx: pd.DataFrame, Y: np.ndarray, fit: str, smoke: dict | None):
    """(fit rows, select rows, held-out rows, rows to extract)."""
    n = len(idx)
    if fit == "full":
        rows = np.arange(n)
        if smoke:
            rows = smoke_rows(rows, Y[:, 0], smoke["n"])
        return rows, np.array([], dtype=int), np.array([], dtype=int), rows
    role = idx[f"role_f{fit}"].to_numpy()
    fr, sr, hr = (np.flatnonzero(role == r) for r in ("fit", "select", "heldout"))
    if not smoke:
        return fr, sr, hr, np.arange(n)
    fr = smoke_rows(fr, Y[:, 0], smoke["n"])
    sr = smoke_rows(sr, Y[:, 0], max(4, smoke["n"] // 4))
    hr = smoke_rows(hr, Y[:, 0], max(4, smoke["n"] // 4))
    return fr, sr, hr, np.sort(np.concatenate([fr, sr, hr]))


def fold_records(cfg, cell, mb, accum, choice_sha, inputs, dev, smoke) -> list[dict]:
    """Ported from s03_prelim_fold.fold_records: the five completed outer folds of ``cell``, each verified by the full
    completion verifier under the identity the current recipe gives that fold."""
    recs = []
    for k in range(5):
        out, ck = fit_dirs(cfg, cell, str(k), smoke is not None)
        store = StageStore(out, make_identity(cfg, cell, str(k), smoke, dev, mb, accum, choice_sha, inputs, None))
        if not store.done("complete", required("complete", out, ck, cell, False)):
            raise RuntimeError(f"{cell} fold {k} is not complete and verified; the full-train fit needs all five")
        td = json.loads((out / "train_done.json").read_text(encoding="utf-8"))
        if not (td.get("cell") == cell and td.get("fit") == str(k)
                and 0 <= int(td["best_epoch"]) < int(cfg["classifier"]["max_epochs"])):
            raise RuntimeError(f"{cell} fold {k}: its train record fails the checks")
        recs.append({"train_done": td, "receipt_sha256": file_sha256(store.receipt("complete"))})
    return recs


def full_train_plan(cfg, cell, mb, accum, choice_sha, inputs, dev, smoke) -> dict:
    """Ported from s03_prelim_fold.full_train_plan, without the fold-median temperatures (validation pass instead)."""
    recs = fold_records(cfg, cell, mb, accum, choice_sha, inputs, dev, smoke)
    best = [int(r["train_done"]["best_epoch"]) for r in recs]
    return {"fold_best_epochs": best, "n_epochs": int(np.median(best)) + 1,
            "fold_receipts_sha256": [r["receipt_sha256"] for r in recs],
            "rule": "n_epochs = median(best_epoch over folds 0-4) + 1; fixed before the fit from the verified fold "
                    "records; temperatures and threshold from the official validation split (validation pass)"}


def verify_study_complete(cfg: dict, dev: torch.device, cells: tuple[str, ...] = T.CELL_IDS) -> dict:
    """The full completion verifier of the current STUDY fits (reviews M7, B-M1), run before any validation file is
    listed. For every cell and every fit (folds 0-4, then ``full``) it rebuilds the identity the current recipe,
    config, code, inputs (train cache + audit), microbatch choice and device give that fit (smoke = None), and asks
    the StageStore verifier: the ``complete`` receipt must carry exactly that identity, list exactly the required
    members, and every member must re-hash equal. The full-train identity includes the plan rebuilt from the five
    verified fold records. Missing outputs, changed hashes, a wrong study or recipe, smoke receipts and placeholder
    receipts all refuse. ``dev`` is the device the study ran on (``cuda`` on the cluster). The seed is the config's
    (``seeded``); the config as loaded is seed 1, the primary study."""
    _, _, _, inputs = load_inputs(cfg)
    ck_root = Path(cfg["paths"]["ckpt"])
    fits = {}
    for cell in cells:
        mb, accum, choice_sha = microbatch(cfg, cell, ck_root, dev)
        for fit in FITS:
            full = fit == "full"
            out, ck = fit_dirs(cfg, cell, fit, False)
            try:
                plan = full_train_plan(cfg, cell, mb, accum, choice_sha, inputs, dev, None) if full else None
                store = StageStore(out, make_identity(cfg, cell, fit, None, dev, mb, accum, choice_sha, inputs, plan))
                ok = store.done("complete", required("complete", out, ck, cell, full))
            except RuntimeError as exc:                          # written under another identity (smoke, recipe)
                raise AD.AdapterError(f"{cell} {fit}: {exc}") from None
            if not ok:
                raise AD.AdapterError(f"{cell} {fit}: no complete, verified study fit")
            fits[f"{cell}/{fit}"] = file_sha256(store.receipt("complete"))
    return {"verified_by": ADMISSION_BY, "verified_utc": now_utc(), "device": dev.type, "fits": fits}


def seed_status(cfg: dict, dev: torch.device, started: frozenset[str] = frozenset(),
                cells: tuple[str, ...] = T.CELL_IDS) -> dict:
    """The REPORTING completion check of one sensitivity seed (``cfg`` from ``seeded``; PI FINAL 20261119-1526): per
    fit ``complete`` (the full verifier of ``verify_study_complete``: identity, exact members, re-hash), ``not_run``
    (no fit folder and no start record among ``started``, keys ``cell/fit``) or ``incomplete`` (with the reason). The
    seed is ``complete`` (all 24), ``not_run`` (none started) or ``partial``. A missing or partial fit never raises:
    a sensitivity seed is reported, never required. Seed 1 goes through ``verify_study_complete`` only."""
    seed = seed_of(cfg)
    if seed == PRIMARY_SEED:
        raise RuntimeError("seed 1 is verified by verify_study_complete, never by the reporting check")
    _, _, _, inputs = load_inputs(cfg)
    ck_root = Path(cfg["paths"]["ckpt"])
    fits = {}
    for cell in cells:
        mb, accum, choice_sha = microbatch(cfg, cell, ck_root, dev)
        for fit in FITS:
            full, key = fit == "full", f"{cell}/{fit}"
            out, ck = fit_dirs(cfg, cell, fit, False)
            if not out.exists() and not ck.exists():
                fits[key] = ({"status": "incomplete", "reason": "a start record exists but no fit folder"}
                             if key in started else {"status": "not_run"})
                continue
            try:
                plan = full_train_plan(cfg, cell, mb, accum, choice_sha, inputs, dev, None) if full else None
                store = StageStore(out, make_identity(cfg, cell, fit, None, dev, mb, accum, choice_sha, inputs, plan))
                ok, reason = store.done("complete", required("complete", out, ck, cell, full)), "no complete receipt"
            except RuntimeError as exc:
                ok, reason = False, str(exc)
            fits[key] = ({"status": "complete", "receipt_sha256": file_sha256(store.receipt("complete"))} if ok
                         else {"status": "incomplete", "reason": reason})
    n = {s: sum(f["status"] == s for f in fits.values()) for s in ("complete", "incomplete", "not_run")}
    status = "complete" if n["complete"] == len(fits) else "not_run" if n["not_run"] == len(fits) else "partial"
    return {"seed": seed, "seed_value": seed_value(cfg, seed), "status": status, "counts": n, "fits": fits,
            "device": dev.type}


def memprobe(cfg, cell, n_mb, probe_mb, idx, Y, npy, ck_root: Path, log, dev) -> int:
    """Ported from s03_prelim_fold.memprobe, for either backbone (its grid cell)."""
    c, run, im = cfg["classifier"], cfg["_run"], cfg["imaging"]
    bb = T.backbone_of(cell)
    f = ck_root / f"microbatch_choice_{bb}.json"
    if f.exists():
        log.info("memory probe skipped: %s exists", f.name)
        return 0
    if dev.type != "cuda":
        raise RuntimeError("the memory probe runs on the GPU")
    T.set_determinism(int(c["seed"]))
    torch.cuda.reset_peak_memory_stats()
    model = T.build_isic_cell(cell, len(AD.HEADS), *weights_of(cfg, cell)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    role = idx["role_f0"].to_numpy()
    fit_rows = np.flatnonzero(role == "fit")[: n_mb * probe_mb]
    accum = int(c["effective_batch"]) // probe_mb
    oom, t0 = False, time.time()
    try:
        ds = T.CanvasRGBSet(npy, fit_rows, Y, int(c["seed"]), True, tuple(c["augmentation"]["intensity_scale"]))
        model.train()
        for k, (x, y, _) in enumerate(T.loader(ds, probe_mb, run)):
            logits, _ = model(T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
            s, m = T.masked_bce(logits, y.to(dev))
            (s / m.clamp(min=1) / accum).backward()
            if (k + 1) % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
        model.eval()
        sel = np.flatnonzero(role == "select")[: int(run["eval_batch"])]
        T.predict(model, T.loader(T.CanvasRGBSet(npy, sel, Y, 0, False), int(run["eval_batch"]), run), im, dev)
        held = np.flatnonzero(role == "heldout")[: int(run["gradcam_batch"])]
        T.attribution_maps(model, held, npy, Y, im, run, dev, int(run["gradcam_batch"]))
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        oom = True
    peak = torch.cuda.max_memory_reserved() / 2**30
    ok = (not oom) and peak <= float(run["memprobe_max_gib"])
    rec = {"cell": cell, "backbone": bb, "microbatch": probe_mb, "accumulation": accum, "probe_microbatches": n_mb,
           "eval_batch": int(run["eval_batch"]), "gradcam_batch": int(run["gradcam_batch"]),
           "peak_reserved_gib": peak, "oom": oom, "limit_gib": float(run["memprobe_max_gib"]),
           "seconds": time.time() - t0, "passed": ok, "utc": now_utc(), "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__}
    log.info("memory probe: %s", json.dumps(rec, sort_keys=True))
    if ok:
        atomic_write_json(f, rec)
        return 0
    return 3


def train(fit, cell, cfg, Y, rows, out: Path, ck: Path, ident: dict, plan: dict | None, mb: int, accum: int, log,
          dev, flag: T.RequeueFlag, smoke: dict | None) -> dict:
    """Ported from s03_prelim_fold.train: train or resume; writes ck/best.pt and out/train_done.json (both atomic)."""
    c, run, im = cfg["classifier"], cfg["_run"], cfg["imaging"]
    full = fit == "full"
    fit_rows, sel_rows = rows[0], rows[1]
    T.set_determinism(int(c["seed"]))
    model = T.build_isic_cell(cell, len(AD.HEADS), *weights_of(cfg, cell)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    aug = c["augmentation"]
    ds = T.CanvasRGBSet(rows[4], fit_rows, Y, int(c["seed"]), True, tuple(aug["intensity_scale"]),
                        bool(aug["dihedral_d4"]))
    samp = T.EpochSampler(len(ds), int(c["seed"]))
    dl = T.loader(ds, mb, run, samp)
    dl_sel = None if full else T.loader(T.CanvasRGBSet(rows[4], sel_rows, Y, int(c["seed"]), False),
                                        int(run["eval_batch"]), run)
    ck_last = ck / "last.pt"
    state = {"epoch": 0, "best": -np.inf, "best_epoch": -1, "bad": 0, "history": []}
    best_model = None
    if ck_last.exists():
        k = torch.load(ck_last, map_location="cpu", weights_only=False)
        if k.get("identity") != ident:
            raise RuntimeError(f"{ck_last.name} was written under another run identity; refusing to resume from it")
        model.load_state_dict(k["model"])
        opt.load_state_dict(k["opt"])
        state, best_model = k["state"], k["best_model"]
        torch.set_rng_state(k["rng_cpu"])
        if torch.cuda.is_available() and k["rng_cuda"] is not None:
            torch.cuda.set_rng_state(k["rng_cuda"])
        log.info("resumed %s %s at epoch %d (best %.4f at %d)", cell, fit, state["epoch"], state["best"],
                 state["best_epoch"])
    if smoke:
        max_epochs = int(smoke["epochs"])
    else:
        max_epochs = int(plan["n_epochs"]) if full else int(c["max_epochs"])

    def running() -> bool:
        return state["epoch"] < max_epochs and (full or state["bad"] < int(c["patience"]))

    while running():
        e = state["epoch"]
        samp.set_epoch(e)
        model.train()
        t0, seen, tot, cnt = time.time(), 0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        n_mb = len(dl)
        for k, (x, y, _) in enumerate(dl):
            flag.check()
            group_len = min(accum, n_mb - (k // accum) * accum)
            logits, _ = model(T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
            s, m = T.masked_bce(logits, y.to(dev))
            ((s / m.clamp(min=1)) / group_len).backward()
            tot += float(s.detach())
            cnt += int(m)
            seen += x.shape[0]
            if (k + 1) % accum == 0 or k + 1 == n_mb:
                opt.step()
                opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        rec = {"epoch": e, "train_loss": tot / max(cnt, 1), "seconds": dt, "img_per_s": seen / max(dt, 1e-9),
               "max_mem_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else 0.0}
        if full:
            improved, ap, auc = True, float("nan"), float("nan")
        else:
            lg, _, rr = T.predict(model, dl_sel, im, dev, flag)
            ysel = Y[rr, 0]
            both = 0 < ysel.sum() < len(ysel)
            ap = float(average_precision_score(ysel, lg[:, 0])) if both else float("nan")
            auc = float(roc_auc_score(ysel, lg[:, 0])) if both else float("nan")
            improved = bool(np.isfinite(ap) and ap > state["best"] + float(c["min_delta"]))
        rec.update(select_core_ap=ap, select_core_auroc=auc)
        state["history"].append(rec)
        if improved:
            state.update(best=ap, best_epoch=e, bad=0)
            best_model = {k2: v.detach().cpu().clone() for k2, v in model.state_dict().items()}
        else:
            state["bad"] += 1
        state["epoch"] = e + 1
        atomic_torch_save({"identity": ident, "model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                           "best_model": best_model, "rng_cpu": torch.get_rng_state(),
                           "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, ck_last)
        log.info("%s %s epoch %2d loss %.4f select AP %.4f AUROC %.4f %.1f img/s %.2f GiB%s", cell, fit, e,
                 rec["train_loss"], ap, auc, rec["img_per_s"], rec["max_mem_reserved_gib"], " *" if improved else "")
    if best_model is None:
        raise RuntimeError(f"{cell} {fit}: no epoch improved the select AP; no weights to keep")
    atomic_torch_save(best_model, ck / "best.pt")
    atomic_write_json(out / "train_done.json", {"finished_utc": now_utc(), "cell": cell, "fit": fit,
                                                "fit_n": len(fit_rows), "select_n": len(sel_rows),
                                                "microbatch": mb, "accumulation": accum, **state})
    return state


def run_fit(a, cfg, log, dev, flag: T.RequeueFlag) -> int:
    c, run = cfg["classifier"], cfg["_run"]
    smoke = {"n": a.smoke, "epochs": a.smoke_epochs} if a.smoke else None
    idx, Y, npy, inputs = load_inputs(cfg)
    out, ck = fit_dirs(cfg, a.cell, a.fold, smoke is not None)
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    ck_root = Path(cfg["paths"]["ckpt"])          # the memory-probe choice is shared by smoke and study fits
    mb, accum, choice_sha = microbatch(cfg, a.cell, ck_root, dev)
    full = a.fold == "full"
    plan = full_train_plan(cfg, a.cell, mb, accum, choice_sha, inputs, dev, smoke) if full else None
    ident = make_identity(cfg, a.cell, a.fold, smoke, dev, mb, accum, choice_sha, inputs, plan)
    store = StageStore(out, ident)

    def req(stage: str) -> list[Path]:
        return required(stage, out, ck, a.cell, full)

    if store.done("complete", req("complete")):
        log.info("%s %s already complete (receipt verified)", a.cell, a.fold)
        return 0
    fr, sr, hr, xr = fit_rows_of(idx, Y, a.fold, smoke)
    log.info("device %s; torch %s; cell %s fit %s; microbatch %d x %d; fit %d select %d heldout %d", dev,
             torch.__version__, a.cell, a.fold, mb, accum, len(fr), len(sr), len(hr))
    if not store.done("train", req("train")):
        train(a.fold, a.cell, cfg, Y, (fr, sr, hr, xr, npy), out, ck, ident, plan, mb, accum, log, dev, flag, smoke)
        store.commit("train", req("train"))
    T.set_determinism(int(c["seed"]))
    model = T.build_isic_cell(a.cell, len(AD.HEADS), *weights_of(cfg, a.cell)).to(dev)
    model.load_state_dict(torch.load(ck / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    im = cfg["imaging"]
    if not store.done("extract", req("extract")):
        t0 = time.time()
        L, A, R = T.predict(model, T.loader(T.CanvasRGBSet(npy, xr, Y, 0, False), int(run["eval_batch"]), run),
                            im, dev, flag)
        order = np.argsort(R)
        L, A, R = L[order], A[order], R[order]
        if not np.isfinite(A).all() or A.shape != (len(xr), model.a_dim) or not np.array_equal(R, xr):
            raise RuntimeError("non-finite, wrong-width or misaligned activations")
        atomic_save_npy(out / "A.npy", A.astype(np.float32))
        atomic_save_npy(out / "logits.npy", L)
        atomic_save_npy(out / "rows.npy", R)
        if not full:
            pos = {int(r): i for i, r in enumerate(R)}
            si = np.array([pos[int(r)] for r in sr])
            temps = [T.fit_temperature(L[si, h], Y[sr, h]) for h in range(len(AD.HEADS))]
            P = 1.0 / (1.0 + np.exp(-L / np.asarray(temps)[None, :]))
            t_model = T.max_f1_threshold(P[si, 0], Y[sr, 0])
            atomic_save_npy(out / "probs.npy", P)
            atomic_write_json(out / "calibration.json", {
                "temperatures": dict(zip(AD.HEADS, temps, strict=True)), "t_model": t_model, "fit_on": "select",
                "ordered_id_sha256": hash_ids(idx["image_id"].iloc[R])})
        store.commit("extract", req("extract"))
        log.info("extracted A (%d wide) for %d images in %.1fs", A.shape[1], len(R), time.time() - t0)
    if not full:
        if not store.done("attrib", req("attrib")):
            t0 = time.time()
            cams, ct, rr = T.attribution_maps(model, hr, npy, Y, im, run, dev, int(run["gradcam_batch"]), flag)
            atomic_save_npy(out / "gradcam_heldout.npy", cams)
            atomic_save_npy(out / "gradcam_rows.npy", rr)
            if ct is not None:
                atomic_save_npy(out / "grid_contrib_heldout.npy", ct)
            store.commit("attrib", req("attrib"))
            log.info("Grad-CAM%s for %d held-out images in %.1fs", " + grid" if ct is not None else "", len(rr),
                     time.time() - t0)
        if not store.done("rand", req("rand")):
            t0 = time.time()
            prow = hr[Y[hr, 0] == 1]
            for variant in VARIANTS:
                m2 = copy.deepcopy(model)
                torch.manual_seed(int(run["randomization_seed"]))
                T.reinit_(m2.cell.head)
                if variant == "head_last_stage":
                    T.reinit_(T.last_stage(m2))
                m2.eval()
                cams, ct, rr = T.attribution_maps(m2, prow, npy, Y, im, run, dev, int(run["gradcam_batch"]), flag)
                atomic_save_npy(out / f"gradcam_rand_{variant}.npy", cams)
                if ct is not None:
                    atomic_save_npy(out / f"grid_contrib_rand_{variant}.npy", ct)
                del m2
            atomic_save_npy(out / "rand_rows.npy", rr)
            store.commit("rand", req("rand"), extra={"n_core_positive_heldout": len(prow),
                                                     "seed": int(run["randomization_seed"])})
            log.info("randomisation control on %d held-out melanoma positives in %.1fs", len(prow), time.time() - t0)
    members = [m for m in req("complete") if m.name not in ("MANIFEST.fit.json", "best.pt")]
    atomic_write_json(out / "MANIFEST.fit.json", {
        "step": "isic_fit", "cell": a.cell, "fit": a.fold, "finished_utc": now_utc(), "label": LABEL,
        "identity": ident, "environment": environment(), "run_config_sha256": cfg["_run_config_sha256"],
        "outputs": {**{f.name: file_sha256(f) for f in members}, "best.pt": file_sha256(ck / "best.pt")}})
    store.commit("complete", req("complete"))
    log.info("%s %s complete", a.cell, a.fold)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--cell", required=True, choices=T.CELL_IDS)
    ap.add_argument("--fold", choices=FITS, help="outer fold 0-4, or 'full' for the full-train fit")
    ap.add_argument("--memprobe", type=int, default=0, help="N training microbatches (microbatch choice)")
    ap.add_argument("--probe-mb", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0, help="N fit images in the separate smoke tree")
    ap.add_argument("--smoke-epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, choices=SEEDS, default=PRIMARY_SEED,
                    help="1 (primary, default), 2 or 3 (sensitivity; PI FINAL 20261119-1526)")
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    a = ap.parse_args(argv)
    if a.seed != PRIMARY_SEED and (a.memprobe or a.smoke):
        raise SystemExit("the memory probe and the smoke fit run with seed 1 only")
    cfg = seeded(load_all(a.config, a.run_config), a.seed)
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flag = T.RequeueFlag().install()
    if a.memprobe:
        if a.probe_mb < 1:
            raise SystemExit("--memprobe needs --probe-mb")
        idx, Y, npy, _ = load_inputs(cfg)
        ck_root = Path(cfg["paths"]["ckpt"])
        log = get_logger(f"memprobe_{a.cell}", ck_root / "memprobe.log")
        return memprobe(cfg, a.cell, a.memprobe, a.probe_mb, idx, Y, npy, ck_root, log, dev)
    if a.fold is None:
        raise SystemExit("--fold is required")
    if dev.type != "cuda" and not a.allow_cpu:
        raise RuntimeError("a fit needs the GPU")
    out, _ = fit_dirs(cfg, a.cell, a.fold, bool(a.smoke))
    log = get_logger(f"isicfit_{a.cell}_{a.fold}{'' if a.seed == PRIMARY_SEED else f'_seed{a.seed}'}_"
                     f"{'smoke' if a.smoke else 'study'}", out / "fit.log")
    try:
        return run_fit(a, cfg, log, dev, flag)
    except T.RequeueRequested:
        log.info("requeue requested (SIGUSR1/SIGTERM): exiting with %d; the rerun resumes from last.pt",
                 T.REQUEUE_EXIT)
        return T.REQUEUE_EXIT


if __name__ == "__main__":
    sys.exit(main())
