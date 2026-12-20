#!/usr/bin/env python3
"""ISIC new-training fit step (PI FINAL 20261120-1655 items 11-14, 25, 26, 28): one new cell, one fit (outer fold 0-4
or ``full``), one seed. Built from the main study's fit step (``isic/steps/fit.py``, frozen and unchanged; its
helpers ``load_inputs``, ``fit_rows_of``, ``seeded`` and ``seed_of`` are imported, not copied) with these changes:

* the cell is one of the six new cells of ``isic/newtrain/models.py`` (grid 2x2 or 8x8; joint CBM);
* the CBM trains jointly on L = mean task BCE + 1.0 x mean concept BCE (``CONCEPT_LOSS_WEIGHT``, fixed; no search),
  with the 4 presence targets of the verified train cache (``train_B.parquet``) as concept targets;
* a fold fit of a grid cell adds the deletion/insertion stage (``isic/newtrain/deletion.py``) on its held-out fold;
* every output goes to the new tree ``<tree>/{artifacts,ckpt}/<cell>/seed<n>/<fold k | full>``, where ``<tree>`` is
  the new root for seed 1 and its fresh subtree ``seeds23_attempt2`` for seeds 2-3 (``guard.new_tree``, PI FINAL
  20261121-0646: attempt 2; attempt 1's folders are never read or written);
* the log is words-only: no loss, AP or AUROC is printed (the history stays in ``train_done.json``);
* it runs only under the read guard (``isic/newtrain/guard.py``), which ``steps/newtrain_fit_start.py`` activates.

Outer fold k: train on ``fit``, early-stop on the melanoma AP of ``select`` (patience 6, max 30 epochs), calibrate on
``select`` (per-head temperature, max-F1 t_model); extract A, logits, calibrated probabilities (and, for the CBM, the
concept logits) for every train image; Grad-CAM of head 0 and, for grid cells, the exact contributions on the held-out
fold; the randomisation control on held-out melanoma positives; for grid cells, deletion and insertion curves.
Full-train fit: all train images for median(fold best epochs) + 1 epochs; extraction only; no estimate uses it.

No validation or test file is opened; seeds 1-3 use the main config's seed values. Exploratory, post hoc.

    python isic/steps/newtrain_fit_start.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml --newtrain-config isic/configs/isic2017_newtrain.yaml \
        --cell cnxt_grid8 --fold 0 --seed 1
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT  # isic/steps/fit.py (frozen): cache admission, fold rows, seeds
import numpy as np
import torch
import yaml
from isic2017 import adapter as AD
from isic2017 import analysis as AN
from isic2017 import train as T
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
    now_utc,
)
from newtrain import deletion as DL
from newtrain import guard as G
from newtrain import models as NM
from sklearn.metrics import average_precision_score

FITS = FIT.FITS
SEEDS = FIT.SEEDS
PRIMARY_SEED = FIT.PRIMARY_SEED
VARIANTS = FIT.VARIANTS
LABEL = "exploratory, post hoc"
CONFIG_SCHEMA_RUN_ID = "isic2017_newtrain1655"
CONCEPT_LOSS_WEIGHT = 1.0          # plan section 3: fixed before any fit; no search, no second value
CONCEPTS = tuple(AN.PRESENCE)      # the 4 <pattern>_present targets, in pattern order
ORDERS = ("exact_grid", "gradcam", "random")
CURVES = ("deletion", "insertion")
START_SCHEMA = "isic2017.newtrain_start/1"
CODE_FILES = ["isic/steps/newtrain_fit.py", "isic/steps/newtrain_fit_start.py", "isic/newtrain/__init__.py",
              "isic/newtrain/models.py", "isic/newtrain/guard.py", "isic/newtrain/deletion.py",
              "isic/configs/isic2017_newtrain.yaml", *FIT.CODE_FILES]


class NewtrainConfigError(RuntimeError):
    """The new config differs from what this code implements, or does not bind the main config."""


# ------------------------------------------------------------------------------------------------ config
def load_newtrain(path: str | Path, cfg: dict) -> dict:
    """The new config, checked against this code and bound to the main config ``cfg`` by its SHA-256."""
    p = Path(path)
    raw = p.read_bytes()
    n = yaml.safe_load(raw)
    n["_config_path"], n["_config_sha256"] = str(p), hashlib.sha256(raw).hexdigest()
    bad = []
    if n.get("run_id") != CONFIG_SCHEMA_RUN_ID or n.get("label") != LABEL:
        bad.append("run_id/label")
    if n.get("binds", {}).get("main_config_sha256") != cfg["_config_sha256"]:
        bad.append("main config binding")
    want_cells = {c: {k: v for k, v in (("backbone", s.backbone), ("kind", s.kind), ("grid", s.grid)) if v is not None}
                  for c, s in NM.NEW_CELLS.items()}
    if n.get("cells") != want_cells or list(n["cells"]) != list(NM.NEW_CELL_IDS):
        bad.append("cells")
    if n.get("comparators") != NM.COMPARATORS:
        bad.append("comparators")
    cb = n.get("cbm", {})
    if (cb.get("concepts") != list(CONCEPTS) or float(cb.get("concept_loss_weight", -1)) != CONCEPT_LOSS_WEIGHT
            or cb.get("task_input") != "concept_logits"):
        bad.append("cbm")
    d = n.get("deletion", {})
    if (d.get("random_salt") != DL.RANDOM_SALT or d.get("orders") != list(ORDERS)
            or d.get("methods") != ["exact_grid", "gradcam"] or d.get("rows") != "heldout_fold_images"):
        bad.append("deletion")
    ev = n.get("evaluation", {})
    if ev.get("validation") != "not_used" or ev.get("test") != "never_read":
        bad.append("evaluation")
    if bad:
        raise NewtrainConfigError(f"the new config differs from this code ({', '.join(bad)})")
    root = os.path.normcase(os.path.abspath(n["paths"]["root"]))
    for k in ("raw", "extracted", "cache", "weights", "artifacts", "ckpt", "results"):
        m = os.path.normcase(os.path.abspath(cfg["paths"][k]))
        if root == m or root.startswith(m + os.sep) or m.startswith(root + os.sep):
            raise NewtrainConfigError(f"the new output tree overlaps the main study's {k} folder")
    return n


def fit_dirs(ncfg: dict, cell: str, fit: str, seed: int) -> tuple[Path, Path]:
    root = G.new_tree(ncfg, seed)
    tag = "full" if fit == "full" else f"fold{fit}"
    return root / "artifacts" / cell / f"seed{seed}" / tag, root / "ckpt" / cell / f"seed{seed}" / tag


def weights_of(cfg: dict, cell: str) -> tuple[Path, str]:
    w = cfg["classifier"]["weights"][NM.NEW_CELLS[cell].backbone]
    return Path(cfg["paths"]["weights"]) / w["file"], str(w["sha256"])


def microbatch(cfg: dict, cell: str, dev: torch.device) -> tuple[int, int, str | None]:
    """As ``fit.microbatch``: on the GPU the main study's passed memory-probe choice of the cell's backbone."""
    run, bb = cfg["_run"], NM.NEW_CELLS[cell].backbone
    mb, choice_sha = int(run["microbatch"][bb]), None
    if dev.type == "cuda" and run.get("require_memprobe", True):
        f = Path(cfg["paths"]["ckpt"]) / f"microbatch_choice_{bb}.json"
        rec = G.read_json(f)
        if rec.get("passed") is not True:
            raise RuntimeError(f"{f.name}: the memory probe did not pass")
        mb, choice_sha = int(rec["microbatch"]), file_sha256(f)
    eff = int(cfg["classifier"]["effective_batch"])
    if mb < 1 or eff % mb:
        raise ValueError(f"effective batch {eff} is not a multiple of microbatch {mb}")
    return mb, eff // mb, choice_sha


def make_identity(cfg, ncfg, cell, fit, dev, mb, accum, choice_sha, inputs, plan) -> dict:
    c, run, spec = cfg["classifier"], cfg["_run"], NM.NEW_CELLS[cell]
    return {"run_id": ncfg["run_id"], "main_run_id": cfg["run_id"], "cell": cell, "cell_spec": asdict(spec),
            "fit": fit, "seed": FIT.seed_of(cfg), "device": dev.type,
            "classifier": {k: c[k] for k in sorted(c)}, "imaging": cfg["imaging"],
            "run": {k: run[k] for k in ("eval_batch", "gradcam_batch", "randomization_seed")},
            "microbatch": mb, "accumulation": accum, "microbatch_choice_sha256": choice_sha,
            "weights_sha256": weights_of(cfg, cell)[1], "inputs": inputs, "config_sha256": cfg["_config_sha256"],
            "newtrain_config_sha256": ncfg["_config_sha256"],
            "concept_loss_weight": CONCEPT_LOSS_WEIGHT if spec.kind == "cbm" else None,
            "deletion": DL.DEFINITION if spec.kind == "grid" else None,
            "code_sha256": code_sha256(CODE_FILES), "full_train_plan": plan, "label": LABEL}


def required(stage: str, out: Path, ck: Path, cell: str, full: bool) -> list[Path]:
    spec = NM.NEW_CELLS[cell]
    grid, cbm = spec.kind == "grid", spec.kind == "cbm"
    att = [out / "gradcam_heldout.npy", out / "gradcam_rows.npy"] + ([out / "grid_contrib_heldout.npy"] if grid else [])
    rnd = ([out / f"gradcam_rand_{v}.npy" for v in VARIANTS]
           + ([out / f"grid_contrib_rand_{v}.npy" for v in VARIANTS] if grid else []) + [out / "rand_rows.npy"])
    ext = [out / n for n in (FIT.EXTRACT_FULL if full else FIT.EXTRACT_FOLD)] + ([out / "concepts.npy"] if cbm else [])
    dele = ([out / "deletion_rows.npy"] + [out / f"{cv}_{o}.npy" for o in ORDERS for cv in CURVES]
            if grid and not full else [])
    return {"train": [out / "train_done.json", ck / "best.pt"], "extract": ext, "attrib": att, "rand": rnd,
            "deletion": dele,
            "complete": [out / "train_done.json", *ext, *([] if full else att + rnd + dele),
                         out / "MANIFEST.newtrain_fit.json", ck / "best.pt"]}[stage]


def load_concepts(cfg: dict, idx) -> np.ndarray:
    """(n, 4) float32 0/1: the cached presence targets in train index order (verified)."""
    b = G.read_parquet(Path(cfg["paths"]["cache"]) / "train_B.parquet")
    if b["image_id"].tolist() != idx["image_id"].tolist():
        raise RuntimeError("train_B is not in train index order")
    c = b[list(CONCEPTS)].to_numpy(dtype=np.float32)
    if not np.isin(c, (0.0, 1.0)).all():
        raise RuntimeError("a concept target is not 0 or 1")
    return c


# ------------------------------------------------------------------------------------------------ fold records
def fold_records(cfg, ncfg, cell, mb, accum, choice_sha, inputs, dev) -> list[dict]:
    """The five completed fold fits of ``cell`` (this seed), each verified by the full completion verifier."""
    seed, recs = FIT.seed_of(cfg), []
    for k in range(5):
        out, ck = fit_dirs(ncfg, cell, str(k), seed)
        store = StageStore(out, make_identity(cfg, ncfg, cell, str(k), dev, mb, accum, choice_sha, inputs, None))
        if not store.done("complete", required("complete", out, ck, cell, False)):
            raise RuntimeError(f"{cell} seed {seed} fold {k} is not complete and verified")
        td = G.read_json(out / "train_done.json")
        if not (td.get("cell") == cell and td.get("fit") == str(k)
                and 0 <= int(td["best_epoch"]) < int(cfg["classifier"]["max_epochs"])):
            raise RuntimeError(f"{cell} fold {k}: its train record fails the checks")
        recs.append({"train_done": td, "receipt_sha256": file_sha256(store.receipt("complete"))})
    return recs


def full_train_plan(cfg, ncfg, cell, mb, accum, choice_sha, inputs, dev) -> dict:
    recs = fold_records(cfg, ncfg, cell, mb, accum, choice_sha, inputs, dev)
    best = [int(r["train_done"]["best_epoch"]) for r in recs]
    return {"fold_best_epochs": best, "n_epochs": int(np.median(best)) + 1,
            "fold_receipts_sha256": [r["receipt_sha256"] for r in recs],
            "rule": "n_epochs = median(best_epoch over folds 0-4) + 1, from the verified fold records; no estimate "
                    "uses the full-train fit (out of fold on train only)"}


# ------------------------------------------------------------------------------------------------ model passes
@torch.no_grad()
def predict_all(model, dl, im: dict, dev, flag: T.RequeueFlag = T.NO_FLAG):
    """(logits float64, A float32, concept logits float64 or None, rows); identity view."""
    model.eval()
    L, A, C, R = [], [], [], []
    for x, _, r in dl:
        flag.check()
        x = T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
        logits, a, c = model.forward_all(x)
        L.append(logits.double().cpu().numpy())
        A.append(a.float().cpu().numpy())
        if c is not None:
            C.append(c.double().cpu().numpy())
        R.append(r.numpy())
    return np.concatenate(L), np.concatenate(A), (np.concatenate(C) if C else None), np.concatenate(R)


def attribution_maps_g(model, rows, npy, Y, im, run, dev, bs, flag):
    """``train.attribution_maps`` (frozen; it checks that the grid contributions add up to the logit) with the empty
    case shaped for any grid size."""
    if len(rows) == 0:
        g = model.spec.grid
        return (np.zeros((0, 16, 16), np.float32), np.zeros((0, g, g), np.float32) if model.is_grid else None,
                np.zeros(0, np.int64))
    return T.attribution_maps(model, rows, npy, Y, im, run, dev, bs, flag)


def deletion_stage(model, out: Path, npy, Y, im, run, dev, flag) -> int:
    """Deletion and insertion curves of every held-out image by its fold model, for the three orders."""
    g = model.spec.grid
    rows = G.np_load(out / "gradcam_rows.npy")
    cams = G.np_load(out / "gradcam_heldout.npy")
    ct = G.np_load(out / "grid_contrib_heldout.npy")
    orders = {"exact_grid": DL.attribution_order(ct), "gradcam": DL.attribution_order(AN.block_mean(cams, g)),
              "random": DL.random_order(rows, g * g)}
    pos = {int(r): i for i, r in enumerate(rows)}
    res = {(cv, o): np.full((len(rows), g * g + 1), np.nan) for o in ORDERS for cv in CURVES}
    dl = T.loader(T.CanvasRGBSet(npy, rows, Y, 0, False), int(run["eval_batch"]), run)
    model.eval()
    for x, _, r in dl:
        flag.check()
        x = T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
        idx = np.array([pos[int(v)] for v in r.numpy()])
        for o in ORDERS:
            d, i = DL.curves(model, x, torch.from_numpy(orders[o][idx]).to(dev), g)
            res[("deletion", o)][idx] = d.cpu().numpy()
            res[("insertion", o)][idx] = i.cpu().numpy()
    if not all(np.isfinite(v).all() for v in res.values()):
        raise RuntimeError("non-finite deletion or insertion curve")
    for (cv, o), arr in res.items():
        atomic_save_npy(out / f"{cv}_{o}.npy", arr)
    atomic_save_npy(out / "deletion_rows.npy", rows)
    return len(rows)


# ------------------------------------------------------------------------------------------------ training
def train(fit, cell, cfg, Ylab, rows, out: Path, ck: Path, ident: dict, plan, mb, accum, log, dev, flag) -> dict:
    """``fit.train`` with the new cell and, for the CBM, the joint concept loss; words-only log lines."""
    c, run, im = cfg["classifier"], cfg["_run"], cfg["imaging"]
    full = fit == "full"
    fit_rows, sel_rows, npy = rows[0], rows[1], rows[4]
    T.set_determinism(int(c["seed"]))
    model = NM.build_new_cell(cell, len(AD.HEADS), *weights_of(cfg, cell)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    aug = c["augmentation"]
    ds = T.CanvasRGBSet(npy, fit_rows, Ylab, int(c["seed"]), True, tuple(aug["intensity_scale"]),
                        bool(aug["dihedral_d4"]))
    samp = T.EpochSampler(len(ds), int(c["seed"]))
    dl = T.loader(ds, mb, run, samp)
    dl_sel = None if full else T.loader(T.CanvasRGBSet(npy, sel_rows, Ylab, int(c["seed"]), False),
                                        int(run["eval_batch"]), run)
    nh = len(AD.HEADS)
    ck_last = ck / "last.pt"
    state = {"epoch": 0, "best": -np.inf, "best_epoch": -1, "bad": 0, "history": []}
    best_model = None
    if ck_last.exists():
        k = G.torch_load(ck_last, weights_only=False)
        if k.get("identity") != ident:
            raise RuntimeError(f"{ck_last.name} was written under another run identity; refusing to resume from it")
        model.load_state_dict(k["model"])
        opt.load_state_dict(k["opt"])
        state, best_model = k["state"], k["best_model"]
        torch.set_rng_state(k["rng_cpu"])
        if torch.cuda.is_available() and k["rng_cuda"] is not None:
            torch.cuda.set_rng_state(k["rng_cuda"])
        log.info("resumed %s %s at epoch %d", cell, fit, state["epoch"])
    max_epochs = int(plan["n_epochs"]) if full else int(c["max_epochs"])

    def running() -> bool:
        return state["epoch"] < max_epochs and (full or state["bad"] < int(c["patience"]))

    while running():
        e = state["epoch"]
        samp.set_epoch(e)
        model.train()
        t0, seen, tot, cnt, ctot = time.time(), 0, 0.0, 0, 0.0
        opt.zero_grad(set_to_none=True)
        n_mb = len(dl)
        for k, (x, y, _) in enumerate(dl):
            flag.check()
            group_len = min(accum, n_mb - (k // accum) * accum)
            logits, _, cl = model.forward_all(T.normalise_rgb(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
            y = y.to(dev)
            s, m = T.masked_bce(logits, y[:, :nh])
            loss = s / m.clamp(min=1)
            if cl is not None:
                sc, mc = T.masked_bce(cl, y[:, nh:])
                loss = loss + CONCEPT_LOSS_WEIGHT * (sc / mc.clamp(min=1))
                ctot += float(sc.detach())
            (loss / group_len).backward()
            tot += float(s.detach())
            cnt += int(m)
            seen += x.shape[0]
            if (k + 1) % accum == 0 or k + 1 == n_mb:
                opt.step()
                opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        rec = {"epoch": e, "train_loss": tot / max(cnt, 1), "concept_loss_sum": ctot, "seconds": dt,
               "img_per_s": seen / max(dt, 1e-9),
               "max_mem_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else 0.0}
        if full:
            improved, ap = True, float("nan")
        else:
            lg, _, rr = T.predict(model, dl_sel, im, dev, flag)
            ysel = Ylab[rr, 0]
            both = 0 < ysel.sum() < len(ysel)
            ap = float(average_precision_score(ysel, lg[:, 0])) if both else float("nan")
            improved = bool(np.isfinite(ap) and ap > state["best"] + float(c["min_delta"]))
        rec.update(select_core_ap=ap)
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
        log.info("%s %s epoch %d done: %.1f s, %.1f img/s, %.2f GiB, improved %s", cell, fit, e, dt,
                 rec["img_per_s"], rec["max_mem_reserved_gib"], "yes" if improved else "no")
    if best_model is None:
        raise RuntimeError(f"{cell} {fit}: no epoch improved the select AP; no weights to keep")
    atomic_torch_save(best_model, ck / "best.pt")
    atomic_write_json(out / "train_done.json", {"finished_utc": now_utc(), "cell": cell, "fit": fit,
                                                "fit_n": len(fit_rows), "select_n": len(sel_rows),
                                                "microbatch": mb, "accumulation": accum, **state})
    return state


def run_fit(a, cfg: dict, ncfg: dict, log, dev, flag: T.RequeueFlag) -> int:
    run, im = cfg["_run"], cfg["imaging"]
    spec = NM.NEW_CELLS[a.cell]
    seed = FIT.seed_of(cfg)
    idx, Y, npy, inputs = FIT.load_inputs(cfg)
    Ylab = np.concatenate([Y, load_concepts(cfg, idx)], axis=1) if spec.kind == "cbm" else Y
    out, ck = fit_dirs(ncfg, a.cell, a.fold, seed)
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    mb, accum, choice_sha = microbatch(cfg, a.cell, dev)
    full = a.fold == "full"
    plan = full_train_plan(cfg, ncfg, a.cell, mb, accum, choice_sha, inputs, dev) if full else None
    ident = make_identity(cfg, ncfg, a.cell, a.fold, dev, mb, accum, choice_sha, inputs, plan)
    store = StageStore(out, ident)

    def req(stage: str) -> list[Path]:
        return required(stage, out, ck, a.cell, full)

    if store.done("complete", req("complete")):
        log.info("%s %s seed %d already complete (receipt verified)", a.cell, a.fold, seed)
        return 0
    fr, sr, hr, xr = FIT.fit_rows_of(idx, Y, a.fold, None)
    log.info("device %s; cell %s fit %s seed %d; microbatch %d x %d; fit %d select %d heldout %d", dev, a.cell,
             a.fold, seed, mb, accum, len(fr), len(sr), len(hr))
    if not store.done("train", req("train")):
        train(a.fold, a.cell, cfg, Ylab, (fr, sr, hr, xr, npy), out, ck, ident, plan, mb, accum, log, dev, flag)
        store.commit("train", req("train"))
    T.set_determinism(int(cfg["classifier"]["seed"]))
    model = NM.build_new_cell(a.cell, len(AD.HEADS), *weights_of(cfg, a.cell)).to(dev)
    model.load_state_dict(G.torch_load(ck / "best.pt"))
    model.eval()
    if not store.done("extract", req("extract")):
        t0 = time.time()
        L, A, C, R = predict_all(model, T.loader(T.CanvasRGBSet(npy, xr, Y, 0, False), int(run["eval_batch"]), run),
                                 im, dev, flag)
        order = np.argsort(R)
        L, A, R = L[order], A[order], R[order]
        if not np.isfinite(A).all() or A.shape != (len(xr), model.a_dim) or not np.array_equal(R, xr):
            raise RuntimeError("non-finite, wrong-width or misaligned activations")
        atomic_save_npy(out / "A.npy", A.astype(np.float32))
        atomic_save_npy(out / "logits.npy", L)
        atomic_save_npy(out / "rows.npy", R)
        if C is not None:
            C = C[order]
            if not np.isfinite(C).all():
                raise RuntimeError("non-finite concept logits")
            atomic_save_npy(out / "concepts.npy", C)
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
        log.info("extracted A (%d wide) for %d images in %.1f s", A.shape[1], len(R), time.time() - t0)
    if not full:
        bs_att = int(run["gradcam_batch"])
        if not store.done("attrib", req("attrib")):
            cams, ct, rr = attribution_maps_g(model, hr, npy, Y, im, run, dev, bs_att, flag)
            atomic_save_npy(out / "gradcam_heldout.npy", cams)
            atomic_save_npy(out / "gradcam_rows.npy", rr)
            if ct is not None:
                atomic_save_npy(out / "grid_contrib_heldout.npy", ct)
            store.commit("attrib", req("attrib"))
            log.info("attribution maps for %d held-out images", len(rr))
        if not store.done("rand", req("rand")):
            prow = hr[Y[hr, 0] == 1]
            for variant in VARIANTS:
                m2 = copy.deepcopy(model)
                torch.manual_seed(int(run["randomization_seed"]))
                T.reinit_(m2.cell.head)
                if variant == "head_last_stage":
                    T.reinit_(T.last_stage(m2))
                m2.eval()
                cams, ct, rr = attribution_maps_g(m2, prow, npy, Y, im, run, dev, bs_att, flag)
                atomic_save_npy(out / f"gradcam_rand_{variant}.npy", cams)
                if ct is not None:
                    atomic_save_npy(out / f"grid_contrib_rand_{variant}.npy", ct)
                del m2
            atomic_save_npy(out / "rand_rows.npy", rr)
            store.commit("rand", req("rand"), extra={"n_core_positive_heldout": len(prow),
                                                     "seed": int(run["randomization_seed"])})
            log.info("randomisation control on %d held-out melanoma positives", len(prow))
        if spec.kind == "grid" and not store.done("deletion", req("deletion")):
            t0 = time.time()
            n_del = deletion_stage(model, out, npy, Y, im, run, dev, flag)
            store.commit("deletion", req("deletion"), extra={"definition": DL.DEFINITION, "n_rows": n_del})
            log.info("deletion and insertion curves for %d held-out images in %.1f s", n_del, time.time() - t0)
    members = [m for m in req("complete") if m.name not in ("MANIFEST.newtrain_fit.json", "best.pt")]
    atomic_write_json(out / "MANIFEST.newtrain_fit.json", {
        "step": "isic_newtrain_fit", "cell": a.cell, "fit": a.fold, "seed": seed, "finished_utc": now_utc(),
        "label": LABEL, "identity": ident, "environment": environment(),
        "run_config_sha256": cfg["_run_config_sha256"],
        "outputs": {**{f.name: file_sha256(f) for f in members}, "best.pt": file_sha256(ck / "best.pt")}})
    store.commit("complete", req("complete"))
    log.info("%s %s seed %d complete", a.cell, a.fold, seed)
    return 0


# ------------------------------------------------------------------------------------------------ entry
def write_start(ncfg: dict, cell: str, fold: str, seed: int) -> Path:
    """One exclusive start record per launch (never overwritten), in the new tree."""
    utc = now_utc()
    rec = {"schema": START_SCHEMA, "cell": cell, "fit": fold, "seed": seed, "utc": utc, "pid": os.getpid(),
           "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT", "ISIC_PACK_SLOT",
                                                     "CUDA_VISIBLE_DEVICES", "ISIC_MAX_RESTARTS")},
           "label": LABEL}
    stamp = utc.replace("-", "").replace(":", "")
    f = G.new_tree(ncfg, seed) / "logs" / "starts" / f"{cell}_{fold}_seed{seed}_{stamp}_{os.getpid()}.json"
    G.exclusive_write_json(f, rec)
    return f


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--newtrain-config", required=True)
    ap.add_argument("--cell", required=True, choices=NM.NEW_CELL_IDS)
    ap.add_argument("--fold", required=True, choices=FITS)
    ap.add_argument("--seed", type=int, choices=SEEDS, default=PRIMARY_SEED)
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if G.active() is None:
        print("NEWTRAIN_STOP the fit runs only through steps/newtrain_fit_start.py (read guard inactive)")
        return 2
    cfg = FIT.seeded(FIT.load_all(a.config, a.run_config), a.seed)
    ncfg = load_newtrain(a.newtrain_config, cfg)
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not a.allow_cpu:
        raise RuntimeError("a fit needs the GPU")
    flag = T.RequeueFlag().install()
    out, _ = fit_dirs(ncfg, a.cell, a.fold, a.seed)
    log = get_logger(f"newtrain_{a.cell}_{a.fold}_seed{a.seed}", out / "fit.log")
    try:
        return run_fit(a, cfg, ncfg, log, dev, flag)
    except T.RequeueRequested:
        log.info("stop requested (SIGUSR1/SIGTERM): exiting with %d; new-training jobs never rerun", T.REQUEUE_EXIT)
        return T.REQUEUE_EXIT


if __name__ == "__main__":
    sys.exit(main())
