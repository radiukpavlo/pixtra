#!/usr/bin/env python3
"""ISIC cross-fitted train analyses (design plan section 10 stage 6; Appendix A.2-A.7; section 9 fold rulebooks).

Reads ONLY the verified train cache and the verified fold fits of each cell (``fit.fold_records``: every fold's
``complete`` receipt is rebuilt under the current recipe's identity and every member re-hashed); no validation or
test file is listed or opened. Per cell and fold, the decision record (T_f, t_model_f from the fold's ``select``
calibration) is written and hashed BEFORE the transition, decoders and rules (``analysis.crossfit_cell``). Writes
aggregate JSON only (``<results>/train_analysis/<cell>.json``, ``factorial.json``) and a receipt binding the inputs,
the analysis decisions payload and the outputs; the fold decision records and rulebooks go to
``<artifacts>/analysis/<cell>/fold<k>/``. ``--cells`` may select a subset for development, but the validation pass
admits only a receipt of all four cells that still verifies (``verify_receipt``, review M2).

Exploratory, not pre-registered.

    python isic/steps/analyze_train.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT  # isic/steps/fit.py: the fold identities and the completion verifier
import numpy as np
import pandas as pd
import torch
from isic2017 import adapter as AD
from isic2017 import analysis as AN
from isic2017 import train as T
from isic2017.common import (
    atomic_write_json,
    code_sha256,
    file_sha256,
    get_logger,
    hash_ids,
    now_utc,
)

CODE_FILES = ["isic/steps/analyze_train.py", "isic/isic2017/analysis.py", "isic/isic2017/transition.py",
              "isic/isic2017/semtra.py", "isic/isic2017/evaluate.py", "isic/isic2017/adapter.py",
              "isic/isic2017/common.py", "isic/steps/fit.py"]
RECEIPT = "ANALYZE_TRAIN_RECEIPT.json"
SCHEMA = "isic2017.analyze_train/1"


def load_train(cfg: dict) -> tuple[dict, dict]:
    """The verified train cache (and audit) as analysis arrays, in index order."""
    idx, Y, _, inputs = FIT.load_inputs(cfg)
    cache = Path(cfg["paths"]["cache"])
    Bdf = pd.read_parquet(cache / "train_B.parquet")
    if Bdf["image_id"].tolist() != idx["image_id"].tolist():
        raise AN.AnalysisStop("train_B is not in index order")
    B = Bdf[list(AN.TARGETS)].to_numpy(dtype=np.float64)
    k = int(cfg["folds"]["n_outer"])
    # A5: the full-resolution centre-point hits of the verified train cache (train is past its seal here)
    data = {"image_ids": idx["image_id"].to_numpy(), "groups": idx["group_id"].astype(str).to_numpy(),
            "roles": np.stack([idx[f"role_f{f}"].astype(str).to_numpy() for f in range(k)], axis=1),
            "B": B, "Y": Y.astype(np.float64), "lesion64": np.load(cache / "train_lesion_cov64.npy"),
            "pattern64": np.load(cache / "train_pattern_cov64.npy"),
            "present": B[:, [AN.TIDX[t] for t in AN.PRESENCE]],
            "centre_hits": AN.check_centre_hits(np.load(cache / "train_centre_hits.npy"), len(idx))}
    return data, inputs


def load_fold(cfg: dict, cell: str, k: int, n: int, ids_sha: str) -> dict:
    out, _ = FIT.fit_dirs(cfg, cell, str(k), False)
    rows = np.load(out / "rows.npy")
    if not np.array_equal(rows, np.arange(n)):
        raise AN.AnalysisStop(f"{cell} fold {k}: the extracted rows are not every train image in index order")
    cal = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    if cal.get("ordered_id_sha256") != ids_sha or cal.get("fit_on") != "select":
        raise AN.AnalysisStop(f"{cell} fold {k}: calibration.json does not belong to this train index")
    fd = {"A": np.load(out / "A.npy"), "logits": np.load(out / "logits.npy"), "probs": np.load(out / "probs.npy"),
          "calibration": cal, "calibration_sha256": file_sha256(out / "calibration.json"),
          "gradcam": np.load(out / "gradcam_heldout.npy"), "gradcam_rows": np.load(out / "gradcam_rows.npy"),
          "rand_rows": np.load(out / "rand_rows.npy"),
          "rand_gradcam": {v: np.load(out / f"gradcam_rand_{v}.npy") for v in FIT.VARIANTS}}
    grid = FIT.is_grid(cell)
    fd["grid"] = np.load(out / "grid_contrib_heldout.npy") if grid else None
    fd["rand_grid"] = {v: np.load(out / f"grid_contrib_rand_{v}.npy") for v in FIT.VARIANTS} if grid else None
    if fd["A"].shape[0] != n or fd["logits"].shape != (n, len(AD.HEADS)) or fd["probs"].shape != (n, len(AD.HEADS)):
        raise AN.AnalysisStop(f"{cell} fold {k}: misaligned extraction arrays")
    return fd


def run(cfg: dict, cells: tuple[str, ...], dev: torch.device, log) -> dict:
    st = AN.settings(cfg)
    data, inputs = load_train(cfg)
    n = len(data["image_ids"])
    ids_sha = hash_ids(list(data["image_ids"]))
    res_dir = Path(cfg["paths"]["results"]) / "train_analysis"
    rec_dir = Path(cfg["paths"]["artifacts"]) / "analysis"
    ck_root = Path(cfg["paths"]["ckpt"])
    bs = AN.bootstrap(data["groups"], st)
    verified, outputs, pooled = {}, {}, {}
    for cell in cells:
        mb, accum, choice = FIT.microbatch(cfg, cell, ck_root, dev)
        recs = FIT.fold_records(cfg, cell, mb, accum, choice, inputs, dev, None)   # identity + re-hash, folds 0-4
        verified[cell] = [r["receipt_sha256"] for r in recs]
        folds = [load_fold(cfg, cell, k, n, ids_sha) for k in range(int(cfg["folds"]["n_outer"]))]
        result, pooled[cell] = AN.crossfit_cell(cell, data, folds, st, rec_dir, bs, log)
        result["fold_complete_receipts_sha256"] = verified[cell]
        f = res_dir / f"{cell}.json"
        atomic_write_json(f, result)
        outputs[f.name] = file_sha256(f)
        log.info("%s: rho_ISIC %s", cell, result["rho_mae"]["aggregate"]["rho"].get("value"))
    fac = AN.factorial(pooled, bs, st)
    f = res_dir / "factorial.json"
    atomic_write_json(f, {"scope": "cross-fitted on train", "contrasts": fac, "label": AN.LABEL})
    outputs[f.name] = file_sha256(f)
    receipt = {"schema": SCHEMA, "created_utc": now_utc(), "cells": list(cells), "config_sha256": cfg["_config_sha256"],
               "code_sha256": code_sha256(CODE_FILES), "train_inputs": inputs, "train_ordered_id_sha256": ids_sha,
               "fold_complete_receipts_sha256": verified, "settings": st,
               "analysis_decisions_sha256": st["analysis_decisions_sha256"], "outputs": outputs,
               "touched": "train cache and fold fits only (no validation or test file)", "label": AN.LABEL}
    atomic_write_json(res_dir / RECEIPT, receipt)
    return receipt


class ReceiptStop(RuntimeError):
    """The train-analysis receipt is absent, stale or partial: the validation pass may not open (review M2)."""


def verify_receipt(cfg: dict, st: dict, inputs: dict, study_fits: dict[str, str]) -> dict:
    """The admission of the validation pass to the stage 6 results (design plan 10; review M2), metadata and train
    outputs only: ``ANALYZE_TRAIN_RECEIPT.json`` exists, covers exactly the four configured cells, and matches NOW the
    current config SHA-256, code SHA-256, settings and analysis decisions payload, the verified train inputs, the
    fold ``complete`` receipt hashes of the current 24-fit verification (``study_fits``, recomputed by the caller),
    and the exact output set with every aggregate file re-hashing equal. Returns the receipt's path, SHA-256 and the
    bound files. Raises ReceiptStop."""
    res_dir = Path(cfg["paths"]["results"]) / "train_analysis"
    f = res_dir / RECEIPT
    if not f.is_file():
        raise ReceiptStop(f"{RECEIPT} is absent: the cross-fitted train analyses (stage 6) must precede validation")
    raw = f.read_bytes()
    try:
        rec = json.loads(raw)
    except ValueError:
        raise ReceiptStop(f"{RECEIPT} is not valid JSON") from None
    cells = list(T.CELL_IDS)
    if rec.get("schema") != SCHEMA:
        raise ReceiptStop(f"{RECEIPT} has another schema")
    if sorted(rec.get("cells", [])) != sorted(cells) or len(rec["cells"]) != len(cells):
        raise ReceiptStop(f"{RECEIPT} is partial: it covers {rec.get('cells')}, not exactly the four cells")
    stale = []
    if rec.get("config_sha256") != cfg["_config_sha256"]:
        stale.append("config")
    if rec.get("code_sha256") != code_sha256(CODE_FILES):
        stale.append("code")
    if AN.canonical_json(rec.get("settings")) != AN.canonical_json(st):
        stale.append("settings")
    if rec.get("analysis_decisions_sha256") != st["analysis_decisions_sha256"]:
        stale.append("analysis decisions payload")
    if rec.get("train_inputs") != inputs or rec.get("train_ordered_id_sha256") != inputs.get("ordered_id_sha256"):
        stale.append("train inputs")
    folds = {c: [study_fits.get(f"{c}/{k}") for k in range(int(cfg["folds"]["n_outer"]))] for c in cells}
    if rec.get("fold_complete_receipts_sha256") != folds:
        stale.append("fold complete receipts")
    if stale:
        raise ReceiptStop(f"{RECEIPT} is stale ({', '.join(stale)} changed since the train analyses)")
    want = {f"{c}.json" for c in cells} | {"factorial.json"}
    outputs = rec.get("outputs", {})
    if set(outputs) != want:
        raise ReceiptStop(f"{RECEIPT} is partial: its outputs are {sorted(outputs)}")
    bound = {}
    for name, digest in outputs.items():
        p = res_dir / name
        if not p.is_file() or file_sha256(p) != digest:
            raise ReceiptStop(f"{RECEIPT} is stale: the output {name} differs from the receipt")
        bound[str(p)] = digest
    sha = AN.sha256_bytes(raw)
    bound[str(f)] = sha
    return {"path": str(f), "sha256": sha, "bound_files": bound}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda",
                    help="the device the study fits ran on (cpu: synthetic tests only)")
    ap.add_argument("--cells", nargs="+", choices=T.CELL_IDS, default=list(T.CELL_IDS))
    a = ap.parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    log = get_logger("isic_analyze_train", Path(cfg["paths"]["artifacts"]) / "analysis" / "analyze_train.log")
    rec = run(cfg, tuple(a.cells), torch.device(a.fit_device), log)
    log.info("train analyses written: %s", sorted(rec["outputs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
