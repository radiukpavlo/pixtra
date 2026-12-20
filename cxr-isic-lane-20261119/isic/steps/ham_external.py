#!/usr/bin/env python3
"""HAM10000 J2: inference of the frozen ISIC 2017 seed 1 full-train models and the estimates (``isic2017/ham10000.py``;
plan 20261121-181816Z section 2 with addendum 1; PI FINAL 2038; Claude main 183841Z). Runs once.

1. Admission, before any label (each a refusal): no HAM STARTED or COMPLETED record and no J2 output exists; the audit
   summary equals ``--audit-summary-sha256`` (pinned in the J2 go); the HAM cache verifies; the analysis settings
   load; the freeze receipt verifies (``sealing.verify_freeze``: the current config and frozen code, every frozen
   payload and all 24 checkpoints re-hashed), covers exactly the four cells and binds the same settings and analysis
   decisions; the four cells of the HAM config are those cells; with CUDA, the job's CUDA_VISIBLE_DEVICES lists at
   least four devices (checked first) and at least four GPUs are visible.
2. ``HAM_EXTERNAL_STARTED.json``, written exclusively. A STARTED record without COMPLETED refuses every rerun.
3. The labels (``ham10000.read_labels``; its own refusals), the non-linked mask (J1's link record) and the
   lesion_id-clustered bootstraps.
4. Four worker processes, one cell per GPU (``--worker CELL``; worker k gets the k-th entry of the job's own
   CUDA_VISIBLE_DEVICES list, as fit_pack.sbatch; ``-B``): each infers the cell's
   frozen full-train model (``infer.full_model_inference``: variants full and full_tta, identity-view Grad-CAM and
   the exact grid; no randomisation control) on the HAM canvases and writes ``records/cells/<cell>.npz``. No label
   reaches a worker. ANY worker failure fails the job: no partial results, no COMPLETED.
5. Per cell, the checkpoint hash of the worker must equal the frozen one; the estimates of ``ham10000.
   subset_estimates`` on the non-linked rows (primary) and the full set (sensitivity).
6. ``HAM_RESULTS.json`` (aggregates only), ``HAM_RECEIPT.json`` (outputs: the audit summary and the results, with the
   other hashes at top level; ``--amendment-row`` and ``--plan`` given in the go) and ``HAM_EXTERNAL_COMPLETED.json``.

Prints words, counts and hashes only (``HAM_CELL_DONE <cell>``, ``HAM_EXTERNAL_COMPLETE``). Exploratory, post hoc.

    python isic/steps/ham_external.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml --ham-config isic/configs/isic2017_ham10000.yaml \
        --audit-summary-sha256 <sha256> --amendment-row "<row reference>" --plan "<plan reference>"
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps"), str(ISIC / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT
import numpy as np
import torch
import validation_pass as VP
from isic2017 import analysis as AN
from isic2017 import ham10000 as H
from isic2017 import infer as INF
from isic2017 import sealing as SE
from isic2017 import train as T
from isic2017.common import code_sha256, file_sha256, get_logger, now_utc

N_GPUS = 4
UNSET_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE")


# ------------------------------------------------------------------------------------------------ worker (one cell)
def run_worker(cfg: dict, hcfg: dict, cell: str, dev: torch.device) -> Path:
    """One cell's inference into ``records/cells/<cell>.npz`` (create-only). Refuses unless the STARTED record exists
    (a worker never runs outside J2). Writes logits of the full variant, the Grad-CAM maps and the grid maps (or an
    empty array in a GAP cell) and the checkpoint hash; no label is read."""
    paths = H.ham_paths(cfg, hcfg)
    guard = H.WriteGuard(paths)
    if not paths["started"].is_file():
        raise H.HamStop("a HAM worker runs only after the STARTED record")
    out = guard.new(paths["cells"] / f"{cell}.npz")
    ident = H.verify_cache(paths)
    inf = INF.full_model_inference(cfg, cell, INF.ckpt_file(cfg, cell, "full"), ident["npy"], ident["n"], dev,
                                   maps=True, rand_rows=None)
    paths["cells"].mkdir(parents=True, exist_ok=True)
    grid = inf["grid"] if inf["grid"] is not None else np.zeros((0,), np.float32)
    with open(out, "xb") as fh:
        np.savez(fh, logits_full=inf["variants"]["full"], gradcam=inf["gradcam"], grid=grid,
                 has_grid=np.array(inf["grid"] is not None), ckpt_sha256=np.array(inf["ckpt_sha256"]["full"]),
                 cache_receipt_sha256=np.array(ident["receipt_sha256"]))
    return out


def visible_gpus() -> list[str]:
    """The entries of the job's own CUDA_VISIBLE_DEVICES list (review 194450Z LOW-1; fit_pack.sbatch L66). Refuses
    if the variable is unset or lists fewer than four devices."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = [g.strip() for g in (raw or "").split(",") if g.strip()]
    if raw is None or len(gpus) < N_GPUS:
        raise H.HamStop(f"J2 needs CUDA_VISIBLE_DEVICES with {N_GPUS} devices; it is "
                        f"{'unset' if raw is None else f'listing {len(gpus)}'}")
    return gpus


def launch_workers(cells: list[str], base_argv: list[str], use_cuda: bool) -> None:
    """One subprocess per cell, cell k on the k-th entry of the job's CUDA_VISIBLE_DEVICES list (fit_pack.sbatch
    L122); all run in parallel; any non-zero exit is a HamStop. ``-B`` and the environment of ``run_step.sh`` (no
    PYTHONPATH, PYTHONHOME, PYTHONSTARTUP or PYTHONUSERBASE; no user site), not ``-I``, which would drop
    PYTHONHASHSEED=0."""
    gpus = visible_gpus() if use_cuda else None
    procs = []
    for k, cell in enumerate(cells):
        env = {key: v for key, v in os.environ.items() if key not in UNSET_ENV}
        env["PYTHONNOUSERSITE"] = "1"
        if gpus is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpus[k]
        procs.append((cell, subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()),
                                              *base_argv, "--worker", cell], env=env)))
    failed = [cell for cell, p in procs if p.wait() != 0]
    if failed:
        raise H.HamStop(f"HAM worker(s) failed: {', '.join(failed)}; no results are written")


def load_cell(paths: dict, cell: str, n: int, frozen_ckpt_sha256: str, cache_receipt_sha256: str) -> dict:
    with np.load(paths["cells"] / f"{cell}.npz") as z:
        if str(z["ckpt_sha256"]) != frozen_ckpt_sha256:
            raise SE.SealStop(f"{cell}: the inferred checkpoint differs from the frozen one")
        if str(z["cache_receipt_sha256"]) != cache_receipt_sha256:
            raise H.HamStop(f"{cell}: the worker read another HAM cache")
        L, cam, has_grid = z["logits_full"], z["gradcam"], bool(z["has_grid"])
        grid = z["grid"] if has_grid else None
    if L.shape != (n, 2) or not np.isfinite(L).all() or cam.shape[0] != n or (grid is not None and grid.shape[0] != n):
        raise H.HamStop(f"{cell}: misshaped or non-finite worker output")
    if has_grid != cell.endswith("_grid"):
        raise H.HamStop(f"{cell}: the grid map presence does not match the cell")
    return {"L": L, "gradcam": cam, "grid": grid}


# ------------------------------------------------------------------------------------------------ the job
def admission(cfg: dict, hcfg: dict, paths: dict, guard: H.WriteGuard, audit_sha: str, use_cuda: bool) -> dict:
    if use_cuda:
        visible_gpus()                                       # unset or fewer than four: refused, nothing written
    if paths["completed"].exists():
        raise SE.SealStop("HAM_EXTERNAL: already COMPLETED; it runs once")
    if paths["started"].exists():
        raise SE.SealStop("HAM_EXTERNAL: a STARTED record exists without COMPLETED: STOP (a rerun needs a written "
                          "Claude main or PI decision)")
    for name in (H.RESULTS, H.RECEIPT):
        guard.new(paths["results"] / name)
    if paths["cells"].exists():
        raise H.HamStop("records/cells exists: J2 runs once")
    summ = paths["results"] / H.AUDIT_SUMMARY
    if not summ.is_file() or file_sha256(summ) != audit_sha:
        raise H.HamStop("the audit summary is missing or differs from the pinned hash")
    ident = H.verify_cache(paths)
    if json.loads(summ.read_bytes()).get("inputs_sha256", {}).get("ham_cache_receipt") != ident["receipt_sha256"]:
        raise H.HamStop("the HAM cache differs from the one the audit summary binds")
    st = AN.settings(cfg)
    fz = SE.verify_freeze(cfg, VP.FROZEN_CODE_FILES)
    body = fz["body"]
    cells = list(T.CELL_IDS)
    if sorted(body.get("cells", [])) != sorted(cells) or sorted(body.get("per_cell", {})) != sorted(cells):
        raise SE.SealStop("the freeze receipt does not cover exactly the four configured cells")
    if sorted(hcfg["cells"]) != sorted(cells) or len(hcfg["cells"]) != len(cells):
        raise H.HamStop("the HAM config's cells are not exactly the four study cells")
    if body.get("analysis_decisions_sha256") != st["analysis_decisions_sha256"]:
        raise SE.SealStop("the analysis decisions payload differs from the frozen one")
    if AN.canonical_json(body.get("settings")) != AN.canonical_json(st):
        raise SE.SealStop("the analysis settings differ from the frozen ones")
    if use_cuda and torch.cuda.device_count() < N_GPUS:
        raise H.HamStop(f"J2 needs {N_GPUS} GPUs, {torch.cuda.device_count()} visible")
    return {"ident": ident, "st": st, "fz": fz, "body": body, "cells": list(hcfg["cells"])}


def run(cfg: dict, hcfg: dict, hcfg_sha: str, a, base_argv: list[str], use_cuda: bool, log, launch=None) -> dict:
    paths = H.ham_paths(cfg, hcfg)
    guard = H.WriteGuard(paths)
    adm = admission(cfg, hcfg, paths, guard, a.audit_summary_sha256, use_cuda)
    ident, st, fz, body, cells = adm["ident"], adm["st"], adm["fz"], adm["body"], adm["cells"]
    started_sha = SE.exclusive_write_json(guard.new(paths["started"]), {
        "schema": H.RECORD_SCHEMA, "record": "STARTED", "name": "HAM_EXTERNAL", "utc": now_utc(),
        "audit_summary_sha256": a.audit_summary_sha256, "ham_cache_receipt_sha256": ident["receipt_sha256"],
        "freeze_receipt_sha256": fz["freeze_receipt_sha256"], "config_sha256": cfg["_config_sha256"],
        "ham_config_sha256": hcfg_sha, "code_sha256": code_sha256(H.CODE_FILES), "cells": cells,
        "label": H.LABEL})
    # ---------------------------------------------------------------- labels: only after admission and STARTED
    Y, groups = H.read_labels(paths, hcfg, ident["ids"], a.audit_summary_sha256)
    thr = int(cfg["grouping"]["max_hamming"])
    masks = {"non_linked": H.nonlinked_mask(paths, ident["ids"], thr), "full": np.ones(ident["n"], dtype=bool)}
    boots = H.bootstraps(groups, masks, st)
    lesion64 = np.load(paths["cache"] / H.CACHE_MEMBERS[2])
    centre = np.load(paths["cache"] / H.CACHE_MEMBERS[3])
    # ---------------------------------------------------------------- inference: four workers, then all or nothing
    (launch or launch_workers)(cells, base_argv, use_cuda)
    results = {}
    for cell in cells:
        entry = body["per_cell"][cell]
        arr = load_cell(paths, cell, ident["n"], entry["ckpt_sha256"]["full"], ident["receipt_sha256"])
        var = entry["variants"]["full"]
        results[cell] = {"subsets": {s: H.subset_estimates(arr["L"], arr["gradcam"], arr["grid"], Y, groups,
                                                           lesion64, centre, masks[s], boots[s], st,
                                                           var["temperatures"], var["t_model"])
                                     for s in H.SUBSETS}}
        log.info("HAM_CELL_DONE %s", cell)
    paths["results"].mkdir(parents=True, exist_ok=True)
    res_sha = H.write_json(guard, paths["results"] / H.RESULTS, H.results_doc(results, masks, st, {
        "audit_summary_sha256": a.audit_summary_sha256, "ham_cache_receipt_sha256": ident["receipt_sha256"],
        "freeze_receipt_sha256": fz["freeze_receipt_sha256"],
        "analysis_decisions_sha256": st["analysis_decisions_sha256"]}))
    receipt = {"schema": H.RECEIPT_SCHEMA, "created_utc": now_utc(), "label": H.LABEL, "point": H.POINT,
               "outputs": {H.AUDIT_SUMMARY: a.audit_summary_sha256, H.RESULTS: res_sha},
               "amendment_row": a.amendment_row, "plan": a.plan, "code_sha256": code_sha256(H.CODE_FILES),
               "config_sha256": cfg["_config_sha256"], "ham_config_sha256": hcfg_sha,
               "freeze_receipt_sha256": fz["freeze_receipt_sha256"],
               "raw_sha256": {p["name"]: p["sha256"] for p in hcfg["raw"].values()},
               "ham_cache_receipt_sha256": ident["receipt_sha256"], "started_sha256": started_sha}
    rec_sha = H.write_json(guard, paths["results"] / H.RECEIPT, receipt)
    SE.exclusive_write_json(guard.new(paths["completed"]), {
        "schema": H.RECORD_SCHEMA, "record": "COMPLETED", "name": "HAM_EXTERNAL", "utc": now_utc(),
        "started_sha256": file_sha256(paths["started"]), "receipt_sha256": rec_sha, "results_sha256": res_sha,
        "audit_summary_sha256": a.audit_summary_sha256, "label": H.LABEL})
    log.info("HAM_EXTERNAL_COMPLETE results_sha256 %s receipt_sha256 %s", res_sha, rec_sha)
    return {"results_sha256": res_sha, "receipt_sha256": rec_sha}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--ham-config", required=True)
    ap.add_argument("--audit-summary-sha256")
    ap.add_argument("--amendment-row")
    ap.add_argument("--plan")
    ap.add_argument("--worker", choices=T.CELL_IDS, help="internal: one cell's inference (started by the job)")
    ap.add_argument("--allow-cpu", action="store_true", help="synthetic CPU tests only")
    a = ap.parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    hcfg, hcfg_sha = H.load_ham_config(a.ham_config)
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    use_cuda = torch.cuda.is_available()
    if not use_cuda and not a.allow_cpu:
        raise RuntimeError("J2 runs on the GPU (--allow-cpu: synthetic tests only)")
    T.set_determinism(int(cfg["classifier"]["seed"]))
    if a.worker:
        run_worker(cfg, hcfg, a.worker, torch.device("cuda" if use_cuda else "cpu"))
        return 0
    for k in ("audit_summary_sha256", "amendment_row", "plan"):
        if not (getattr(a, k) or "").strip():
            raise H.HamStop(f"--{k.replace('_', '-')} is required")
    base = ["--config", a.config, "--run-config", a.run_config, "--ham-config", a.ham_config]
    if a.allow_cpu:
        base.append("--allow-cpu")
    run(cfg, hcfg, hcfg_sha, a, base, use_cuda, get_logger("isic_ham_external"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
