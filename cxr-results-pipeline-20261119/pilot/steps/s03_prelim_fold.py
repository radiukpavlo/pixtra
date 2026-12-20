#!/usr/bin/env python3
"""Step 3 of the preliminary 2x2 run (PI FINALs 20261118-1041 and -1059; GPU, isolated): one cell, one fit.

A fit is an outer fold ``0``-``4`` or the full-train fit ``full`` (FINAL 1059 D-P3).

Outer fold k (as pilot 01 ``s03_gpu_fold.py``): train on the fold's ``fit`` patients, early-stop and calibrate on
``select``, extract A, logits and calibrated probabilities for every train image, Grad-CAM of the core head on the
held-out fold, and for grid cells the exact per-cell core-head logit contributions; then the cascading
model-randomisation control on held-out core positives (re-initialise the head, then the head and the last trunk
stage).

Full-train fit: all train rows, a FIXED number of epochs equal to the median best epoch of the cell's five folds
plus one (fixed from the fold records before the fit; no held-out data), temperatures and ``t_model`` equal to the
per-head medians of the five folds' values; extraction of A, logits and probabilities for every train image only.

Power-cut safety:
* ``last.pt`` (one atomic file on ``paths.ckpt``) holds the model, the optimiser, the state, the torch RNG and the
  best weights so far, so best and resume state can never disagree; it is bound to the run identity.
* every output file is written atomically; each stage publishes a receipt LAST (``cxr_pilot.prelim.StageStore``),
  and a stage is skipped only when its receipt verifies (identity and every member's SHA-256). A partial stage is
  recomputed. ``stage_complete.json`` is published after ``MANIFEST.s03.json``.

``--memprobe N --probe-mb M``: N training microbatches at microbatch M (with optimiser steps), one evaluation batch
and one attribution batch of a ConvNeXt cell; exit 0 and write ``microbatch_choice.json`` when no OOM occurred and
the peak reserved memory is at most ``memprobe_max_gib``, else exit 3 and write nothing but the log.

Every result is "preliminary, single seed, development-stage".

    python pilot/steps/s03_prelim_fold.py --config pilot/configs/prelim01.yaml --cell cnxt_grid --fold 0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import s03_gpu_fold as base
import torch
from cxr_pilot.common import (
    get_logger,
    hash_ids,
    load_config,
    now_utc,
    read_json,
    write_manifest,
)
from cxr_pilot.model import normalise, set_determinism
from cxr_pilot.prelim import (
    CELL_IDS,
    StageStore,
    atomic_save_npy,
    atomic_torch_save,
    atomic_write_bytes,
    atomic_write_json,
    backbone_of,
    build_prelim_cell,
    canvas_payload_sha256,
    file_sha256,
    last_stage,
    reinit_,
)
from sklearn.metrics import average_precision_score, roc_auc_score

CHOICE = "microbatch_choice.json"
FITS = ("0", "1", "2", "3", "4", "full")
REPO = Path(__file__).resolve().parents[2]
CODE_FILES = ("pilot/steps/s03_prelim_fold.py", "pilot/steps/s03_gpu_fold.py", "pilot/cxr_pilot/prelim.py",
              "pilot/cxr_pilot/model.py", "pilot/cxr_pilot/common.py", "src/cxr_audit/models/factory.py",
              "src/cxr_audit/models/heads.py", "src/cxr_audit/models/backbones.py", "src/cxr_audit/train/finetune.py",
              "src/cxr_audit/config.py", "configs/v4/models.yaml")
VARIANTS = ("head", "head_last_stage")
EXTRACT = ("A.npy", "logits.npy", "probs.npy", "rows.npy", "calibration.json")


def is_grid(cell: str) -> bool:
    from cxr_audit.models.factory import CELLS
    return CELLS[cell].bottleneck == "grid"


def required(stage: str, out: Path, ck: Path, cell: str, full: bool) -> list[Path]:
    """The exact member set of each stage receipt."""
    g = is_grid(cell)
    att = [out / "gradcam_heldout.npy", out / "gradcam_rows.npy"] + ([out / "grid_contrib_heldout.npy"] if g else [])
    rnd = ([out / f"gradcam_rand_{v}.npy" for v in VARIANTS]
           + ([out / f"grid_contrib_rand_{v}.npy" for v in VARIANTS] if g else []) + [out / "rand_rows.npy"])
    ext = [out / n for n in EXTRACT]
    return {"train": [out / "train_done.json", ck / "best.pt"], "extract": ext, "attrib": att, "rand": rnd,
            "complete": [out / "train_done.json", *ext, *([] if full else att + rnd), out / "MANIFEST.s03.json",
                         ck / "best.pt"]}[stage]


def input_identity(p: dict) -> dict:
    """Hashes of every input C0 rebuilt from source (paths.cohort, paths.cache; PI FINAL 20261118-1137 item 1); they
    must equal those recorded by the passed C0 receipt (paths.ckpt/C0_RECEIPT.json) and are bound into every fit's
    identity, so a changed input stops a resume."""
    rc = p["ckpt"] / "C0_RECEIPT.json"
    if not rc.is_file():
        raise RuntimeError(f"{rc} is missing: C0 must pass first")
    r = json.loads(rc.read_text(encoding="utf-8"))
    coh = p["cohort"]
    ids = {"cohort_Y": file_sha256(coh / "Y_cohort_padchest_gr_train.parquet"),
           "cohort_B": file_sha256(coh / "B_padchest_gr_train.parquet"),
           "heads_json": file_sha256(coh / "heads.json"),
           "canvas_index": file_sha256(p["cache"] / "canvas_512_index.parquet"),
           "canvas_payload": canvas_payload_sha256(np.load(p["cache"] / "canvas_512.npy", mmap_mode="r"))}
    if r.get("passed") is not True or r.get("recorded", {}).get("inputs") != ids:
        raise RuntimeError("the rebuilt inputs differ from the passed C0 receipt; stopping before any reuse or write")
    return {**ids, "c0_receipt": file_sha256(rc)}


def make_identity(cfg: dict, cell: str, fit: str, mb: int, accum: int, choice_sha: str | None, inputs: dict,
                  plan: dict | None) -> dict:
    c = cfg["classifier"]
    return {"run_id": cfg["run_id"], "cell": cell, "fit": fit, "classifier": {k: c[k] for k in sorted(c)},
            "imaging": cfg["imaging"], "microbatch": mb, "accumulation": accum, "microbatch_choice_sha256": choice_sha,
            "trunk_sha256": cfg["trunks"][backbone_of(cell)]["sha256"], "inputs": inputs,
            "cohort_ordered_id_sha256": cfg["pilot01_inputs"]["ordered_id_sha256"],
            "config_sha256": cfg["_config_sha256"],
            "code_sha256": {f: file_sha256(REPO / f) for f in CODE_FILES}, "full_train_plan": plan}


def load_inputs(cfg: dict):
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    coh = pd.read_parquet(p["cohort"] / "Y_cohort_padchest_gr_train.parquet")
    heads = read_json(p["cohort"] / "heads.json")["heads"]
    Y = coh[heads].to_numpy(dtype=np.float32)
    idx = pd.read_parquet(p["cache"] / "canvas_512_index.parquet")
    if idx["sample_id"].tolist() != coh["sample_id"].tolist() or not idx["qc_decode_ok"].all():
        raise RuntimeError("canvas cache misaligned or has decode failures")
    if len(coh) != cfg["pilot01_inputs"]["n_rows"] or hash_ids(coh["sample_id"]) != cfg["pilot01_inputs"]["ordered_id_sha256"]:
        raise RuntimeError("the rebuilt cohort differs from the configured identity")
    return p, coh, heads, Y


def microbatch(cfg: dict, cell: str, ckpt_root: Path) -> tuple[int, int, str | None]:
    c = cfg["classifier"]
    bb = backbone_of(cell)
    mb, choice_sha = int(c["microbatch"][bb]), None
    if bb == "convnext_tiny":
        f = ckpt_root / CHOICE
        if not f.exists():
            raise RuntimeError(f"{f} is missing: run the C1 memory probe (--memprobe) first")
        mb, choice_sha = int(read_json(f)["microbatch"]), file_sha256(f)
    if mb < 1 or c["effective_batch"] % mb:
        raise ValueError(f"effective batch {c['effective_batch']} is not a multiple of microbatch {mb}")
    return mb, c["effective_batch"] // mb, choice_sha


def fold_records(p: dict, cfg: dict, cell: str, heads: list[str], mb: int, accum: int, choice_sha: str | None,
                 inputs: dict) -> list[dict]:
    """The five completed outer folds of ``cell``, each verified by the full completion verifier under the identity
    the current recipe gives that fold; then train_done.json and calibration.json are read and checked."""
    recs = []
    for k in range(5):
        d, ckd = p["artifacts"] / cell / f"fold{k}", p["ckpt"] / cell / f"fold{k}"
        store = StageStore(d, make_identity(cfg, cell, str(k), mb, accum, choice_sha, inputs, None))
        if not store.done("complete", required("complete", d, ckd, cell, False)):
            raise RuntimeError(f"{cell} fold {k} is not complete and verified; the full-train fit needs all five")
        td = json.loads((d / "train_done.json").read_text(encoding="utf-8"))
        cal = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
        temps = [cal["temperatures"].get(h) for h in heads]
        ok = (td.get("cell") == cell and td.get("fit") == str(k)
              and 0 <= int(td["best_epoch"]) < int(cfg["classifier"]["max_epochs"])
              and all(isinstance(t, (int, float)) and np.isfinite(t) and t > 0 for t in temps)
              and 0.0 < float(cal["t_model"]) <= 1.0)
        if not ok:
            raise RuntimeError(f"{cell} fold {k}: its train or calibration record fails the checks")
        recs.append({"train_done.json": td, "calibration.json": cal,
                     "receipt_sha256": file_sha256(store.receipt("complete"))})
    return recs


def full_train_plan(p: dict, cfg: dict, cell: str, heads: list[str], mb: int, accum: int, choice_sha: str | None,
                    inputs: dict) -> dict:
    recs = fold_records(p, cfg, cell, heads, mb, accum, choice_sha, inputs)
    best = [int(r["train_done.json"]["best_epoch"]) for r in recs]
    if min(best) < 0:
        raise RuntimeError(f"{cell}: a fold never improved; no full-train epoch count can be fixed")
    temps = {h: float(np.median([r["calibration.json"]["temperatures"][h] for r in recs])) for h in heads}
    return {"fold_best_epochs": best, "n_epochs": int(np.median(best)) + 1,
            "temperatures": temps, "t_model": float(np.median([r["calibration.json"]["t_model"] for r in recs])),
            "fold_receipts_sha256": [r["receipt_sha256"] for r in recs],
            "rule": "n_epochs = median(best_epoch over folds 0-4) + 1; temperatures and t_model = per-head medians "
                    "of the folds' select-fitted values; fixed before the fit (PI FINAL 20261118-1059 D-P3)"}


def memprobe(cfg, cell, n_mb, probe_mb, coh, Y, heads, ckpt_root: Path, log, dev) -> int:
    c = cfg["classifier"]
    f = ckpt_root / CHOICE
    if f.exists():
        log.info("memory probe skipped: %s exists (%s)", f, f.read_text(encoding="utf-8").strip())
        return 0
    if backbone_of(cell) != "convnext_tiny" or dev.type != "cuda":
        raise RuntimeError("the memory probe is for a ConvNeXt cell on the GPU")
    set_determinism(c["seed"])
    torch.cuda.reset_peak_memory_stats()
    model = build_prelim_cell(cfg, cell, len(heads)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    role = coh["role_f0"].to_numpy()
    fit_rows = np.flatnonzero(role == "fit")[: n_mb * probe_mb]
    npy = Path(cfg["paths"]["cache"]) / "canvas_512.npy"
    im = cfg["imaging"]
    oom, t0 = False, time.time()
    accum = c["effective_batch"] // probe_mb
    try:
        dl = base.loader(base.CanvasSet(npy, fit_rows, Y, c["seed"], True, tuple(c["intensity_scale"])), probe_mb, cfg)
        model.train()
        for k, (x, y, _) in enumerate(dl):
            logits, _ = model(normalise(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
            s, m = base.masked_bce(logits, y.to(dev))
            (s / m.clamp(min=1) / accum).backward()
            if (k + 1) % accum == 0 or k + 1 == len(dl):
                opt.step()
                opt.zero_grad(set_to_none=True)
        model.eval()
        sel = np.flatnonzero(role == "select")[: int(c["eval_batch"])]
        base.predict(model, base.loader(base.CanvasSet(npy, sel, Y, 0, False), int(c["eval_batch"]), cfg), cfg, dev)
        held = np.flatnonzero(role == "heldout")[: int(c["gradcam_batch"])]
        attribution_maps(model, held, npy, Y, cfg, dev, int(c["gradcam_batch"]))
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        oom = True
    peak = torch.cuda.max_memory_reserved() / 2**30
    ok = (not oom) and peak <= float(c["memprobe_max_gib"])
    rec = {"cell": cell, "microbatch": probe_mb, "accumulation": accum, "probe_microbatches": n_mb,
           "eval_batch": int(c["eval_batch"]), "gradcam_batch": int(c["gradcam_batch"]),
           "peak_reserved_gib": peak, "oom": oom, "limit_gib": float(c["memprobe_max_gib"]),
           "seconds": time.time() - t0, "passed": ok, "utc": now_utc(),
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    log.info("memory probe: %s", json.dumps(rec, sort_keys=True))
    if ok:
        atomic_write_json(f, rec)
        return 0
    return 3


def train(fit, cell, cfg, coh, Y, heads, out: Path, ck: Path, ident: dict, plan: dict | None, mb: int, accum: int,
          log, dev) -> dict:
    """Train or resume; returns the final state. Writes ck/best.pt and out/train_done.json (both atomic)."""
    c = cfg["classifier"]
    full = fit == "full"
    if full:
        fit_rows, sel_rows = np.arange(len(coh)), np.array([], dtype=int)
    else:
        role = coh[f"role_f{fit}"].to_numpy()
        fit_rows, sel_rows = np.flatnonzero(role == "fit"), np.flatnonzero(role == "select")
    set_determinism(c["seed"])
    npy = Path(cfg["paths"]["cache"]) / "canvas_512.npy"
    model = build_prelim_cell(cfg, cell, len(heads)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    ds = base.CanvasSet(npy, fit_rows, Y, c["seed"], True, tuple(c["intensity_scale"]))
    samp = base.EpochSampler(len(ds), c["seed"])
    dl = base.loader(ds, mb, cfg, samp)
    dl_sel = None if full else base.loader(base.CanvasSet(npy, sel_rows, Y, c["seed"], False), int(c["eval_batch"]), cfg)
    ck_last = ck / "last.pt"
    state = {"epoch": 0, "best": -np.inf, "best_epoch": -1, "bad": 0, "history": []}
    best_model = None
    if ck_last.exists():
        k = torch.load(ck_last, map_location="cpu", weights_only=False)
        if k.get("identity") != ident:
            raise RuntimeError(f"{ck_last} was written under another run identity; refusing to resume from it")
        model.load_state_dict(k["model"]); opt.load_state_dict(k["opt"]); state = k["state"]
        best_model = k["best_model"]
        torch.set_rng_state(k["rng_cpu"])
        if torch.cuda.is_available() and k["rng_cuda"] is not None:
            torch.cuda.set_rng_state(k["rng_cuda"])
        log.info("resumed %s %s at epoch %d (best %.4f at %d)", cell, fit, state["epoch"], state["best"],
                 state["best_epoch"])
    im = cfg["imaging"]
    max_epochs = plan["n_epochs"] if full else int(c["max_epochs"])

    def running() -> bool:
        return state["epoch"] < max_epochs and (full or state["bad"] < c["patience"])

    while running():
        e = state["epoch"]
        samp.set_epoch(e)
        model.train()
        t0, seen, tot, cnt = time.time(), 0, 0.0, 0
        opt.zero_grad(set_to_none=True)
        n_mb = len(dl)
        for k, (x, y, _) in enumerate(dl):
            group_start = (k // accum) * accum
            group_len = min(accum, n_mb - group_start)
            logits, _ = model(normalise(x.to(dev), im["imagenet_mean"], im["imagenet_std"]))
            s, m = base.masked_bce(logits, y.to(dev))
            ((s / m.clamp(min=1)) / group_len).backward()
            tot += float(s.detach()); cnt += int(m); seen += x.shape[0]
            if (k + 1) % accum == 0 or k + 1 == n_mb:
                opt.step()
                opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        rec = {"epoch": e, "train_loss": tot / max(cnt, 1), "seconds": dt, "img_per_s": seen / dt,
               "max_mem_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if torch.cuda.is_available() else 0.0}
        if full:
            improved = True
            ap = auc = float("nan")
        else:
            lg, _, rr = base.predict(model, dl_sel, cfg, dev)
            ysel = Y[rr, 0]
            ap = float(average_precision_score(ysel, lg[:, 0])) if 0 < ysel.sum() < len(ysel) else float("nan")
            auc = float(roc_auc_score(ysel, lg[:, 0])) if 0 < ysel.sum() < len(ysel) else float("nan")
            improved = bool(np.isfinite(ap) and ap > state["best"] + c["min_delta"])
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


def attribution_maps(model, rows, npy, Y, cfg, dev, bs: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Grad-CAM of the core head on the last-stage map and, for grid cells, the exact core-head cell contributions.
    The map is computed without gradients; only the head (after the map) is differentiated."""
    im = cfg["imaging"]
    dl = base.loader(base.CanvasSet(npy, rows, Y, 0, False), bs, cfg)
    cams, contribs, rr = [], [], []
    for x, _, r in dl:
        x = normalise(x.to(dev), im["imagenet_mean"], im["imagenet_std"])
        with torch.no_grad():
            fmap = model.feature_map(x)
        fmap = fmap.detach().requires_grad_(True)
        logits = model.logits_from_map(fmap)
        (g,) = torch.autograd.grad(logits[:, 0].sum(), fmap)
        w = g.mean(dim=(2, 3), keepdim=True)
        cams.append(torch.relu((w * fmap).sum(1)).detach().float().cpu().numpy())
        if model.is_grid:
            with torch.no_grad():
                ct = model.contributions_from_map(fmap.detach())[:, 0]
                bias = model.cell.head.linear.bias[0]
                if not torch.allclose(ct.sum(dim=(-2, -1)) + bias, logits[:, 0].detach(), atol=1e-4, rtol=1e-5):
                    raise RuntimeError("grid contributions do not add up to the core logit")
            contribs.append(ct.float().cpu().numpy())
        rr.append(r.numpy())
    rr = np.concatenate(rr)
    order = np.argsort(rr)
    cams = np.concatenate(cams)[order].astype(np.float32)
    ct = np.concatenate(contribs)[order].astype(np.float32) if model.is_grid else None
    return cams, ct, rr[order]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cell", required=True, choices=CELL_IDS)
    ap.add_argument("--fold", required=True, choices=FITS, help="outer fold 0-4, or 'full' for the full-train fit")
    ap.add_argument("--memprobe", type=int, default=0, help="N training microbatches only (ConvNeXt microbatch choice)")
    ap.add_argument("--probe-mb", type=int, default=0, help="microbatch tested by --memprobe")
    a = ap.parse_args()
    cfg = load_config(a.config)
    p, coh, heads, Y = load_inputs(cfg)
    c = cfg["classifier"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.memprobe:
        if a.probe_mb < 1:
            raise SystemExit("--memprobe needs --probe-mb")
        log = get_logger(f"memprobe_{a.cell}", p["ckpt"] / "memprobe.log")
        return memprobe(cfg, a.cell, a.memprobe, a.probe_mb, coh, Y, heads, p["ckpt"], log, dev)
    if dev.type != "cuda":
        raise RuntimeError("a fit needs the GPU")
    tag = "full" if a.fold == "full" else f"fold{a.fold}"
    out, ck = p["artifacts"] / a.cell / tag, p["ckpt"] / a.cell / tag
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"s03p_{a.cell}_{tag}", out / "s03.log")
    mb, accum, choice_sha = microbatch(cfg, a.cell, p["ckpt"])
    inputs = input_identity(p)
    full = a.fold == "full"
    plan = full_train_plan(p, cfg, a.cell, heads, mb, accum, choice_sha, inputs) if full else None
    ident = make_identity(cfg, a.cell, a.fold, mb, accum, choice_sha, inputs, plan)
    store = StageStore(out, ident)

    def req(stage: str) -> list[Path]:
        return required(stage, out, ck, a.cell, full)

    if store.done("complete", req("complete")):
        log.info("%s %s already complete (receipt verified)", a.cell, tag)
        return 0
    log.info("device %s; torch %s; cell %s fit %s; microbatch %d x %d", dev, torch.__version__, a.cell, a.fold, mb, accum)

    if not store.done("train", req("train")):
        train(a.fold, a.cell, cfg, coh, Y, heads, out, ck, ident, plan, mb, accum, log, dev)
        store.commit("train", req("train"))
    set_determinism(c["seed"])
    model = build_prelim_cell(cfg, a.cell, len(heads)).to(dev)
    model.load_state_dict(torch.load(ck / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    npy = p["cache"] / "canvas_512.npy"
    rows_all = np.arange(len(coh))
    role = None if a.fold == "full" else coh[f"role_f{a.fold}"].to_numpy()

    if not store.done("extract", req("extract")):
        t0 = time.time()
        dl = base.loader(base.CanvasSet(npy, rows_all, Y, 0, False), int(c["eval_batch"]), cfg)
        L, A, R = base.predict(model, dl, cfg, dev)
        order = np.argsort(R)
        L, A, R = L[order], A[order], R[order]
        if not np.isfinite(A).all() or A.shape != (len(coh), model.a_dim) or not np.array_equal(R, rows_all):
            raise RuntimeError("non-finite, wrong-width or misaligned activations")
        if plan is None:
            sel = role[R] == "select"
            temps = [base.fit_temperature(L[sel, h], Y[R[sel], h]) for h in range(len(heads))]
            t_model = base.max_f1_threshold(1.0 / (1.0 + np.exp(-L[sel, 0] / temps[0])), Y[R[sel], 0])
            fit_on = "select"
        else:
            temps = [plan["temperatures"][h] for h in heads]
            t_model = plan["t_model"]
            fit_on = "median of the five folds (full-train fit; no held-out data)"
        P = 1.0 / (1.0 + np.exp(-L / np.asarray(temps)[None, :]))
        atomic_save_npy(out / "A.npy", A.astype(np.float32))
        atomic_save_npy(out / "logits.npy", L)
        atomic_save_npy(out / "probs.npy", P)
        atomic_save_npy(out / "rows.npy", R)
        atomic_write_json(out / "calibration.json", {"temperatures": dict(zip(heads, temps)), "t_model": t_model,
                                                     "fit_on": fit_on,
                                                     "ordered_id_sha256": hash_ids(coh["sample_id"].iloc[R])})
        store.commit("extract", req("extract"))
        log.info("extracted A (%d wide) for %d images in %.1fs; t_model = %.4f", A.shape[1], len(R),
                 time.time() - t0, t_model)

    if plan is None:
        hrows = rows_all[role == "heldout"]
        if not store.done("attrib", req("attrib")):
            t0 = time.time()
            cams, ct, rr = attribution_maps(model, hrows, npy, Y, cfg, dev, int(c["gradcam_batch"]))
            atomic_save_npy(out / "gradcam_heldout.npy", cams)
            atomic_save_npy(out / "gradcam_rows.npy", rr)
            if ct is not None:
                atomic_save_npy(out / "grid_contrib_heldout.npy", ct)
            store.commit("attrib", req("attrib"))
            log.info("Grad-CAM%s for %d held-out images in %.1fs", " + grid contributions" if ct is not None else "",
                     len(rr), time.time() - t0)
        if not store.done("rand", req("rand")):
            t0 = time.time()
            prow = hrows[Y[hrows, 0] == 1]
            for variant in VARIANTS:
                m2 = copy.deepcopy(model)
                torch.manual_seed(int(c["randomization_seed"]))
                reinit_(m2.cell.head)
                if variant == "head_last_stage":
                    reinit_(last_stage(m2))
                m2.eval()
                cams, ct, rr = attribution_maps(m2, prow, npy, Y, cfg, dev, int(c["gradcam_batch"]))
                atomic_save_npy(out / f"gradcam_rand_{variant}.npy", cams)
                if ct is not None:
                    atomic_save_npy(out / f"grid_contrib_rand_{variant}.npy", ct)
                del m2
            atomic_save_npy(out / "rand_rows.npy", rr)
            store.commit("rand", req("rand"),
                         extra={"n_core_positive_heldout": len(prow), "seed": int(c["randomization_seed"])})
            log.info("randomisation control on %d held-out core positives in %.1fs", len(prow), time.time() - t0)

    members = [m for m in req("complete") if m.name not in ("MANIFEST.s03.json", "best.pt")]
    iso = sorted(f.name for f in p["ckpt"].glob("isolation_*.txt"))
    tmp_manifest = out / "MANIFEST.s03.json.tmp.json"
    write_manifest(tmp_manifest, cfg, f"s03_prelim_{a.cell}_{tag}",
                   inputs={**inputs, "trunk": ident["trunk_sha256"]},
                   outputs={**{f.name: file_sha256(f) for f in members}, "best.pt": file_sha256(ck / "best.pt")},
                   extra={"cell": a.cell, "fit": a.fold, "label": "preliminary, single seed, development-stage",
                          "identity": ident, "isolation_checks": iso})
    atomic_write_bytes(out / "MANIFEST.s03.json", tmp_manifest.read_bytes())
    tmp_manifest.unlink()
    store.commit("complete", req("complete"))
    log.info("%s %s complete", a.cell, tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
