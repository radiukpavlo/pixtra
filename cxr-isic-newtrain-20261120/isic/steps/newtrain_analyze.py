#!/usr/bin/env python3
"""ISIC new-training analyses of one seed (PI FINAL 20261120-1655 items 13, 25, 26, 30): cross-fitted on the official
TRAIN split only, under the read guard (``isic/newtrain/guard.py``; no validation or test file is listed or opened).

For each new cell: its five fold fits are verified (identity, exact members, re-hash), then ``crossfit_cell_g``
(classification, transition rho, presence decoding, rules, localisation at the grid's own resolution, randomisation
control); for grid cells the deletion and insertion AUCs; for the CBM the concept presence of its concept logits.
For each main-study comparator cell of the same seed (the 4x4 grid and GAP cells, read-only train fold outputs): the
transition part is recomputed with the frozen functions and checked against the main study's own stored aggregate
(``match``; a difference is a STOP), then the delta rho contrasts per backbone. When the main study stored no
aggregate for a comparator cell, that cell's fits are not loaded and its contrasts are NE, with the status recorded
(integrator ruling 20261120-165728Z on review MEDIUM-1). Aggregates only, written to ``<tree>/results/seed<n>/``;
the decision records and rulebooks to ``<tree>/artifacts/analysis``. ``<tree>`` is ``guard.new_tree``: the new root
for seed 1, attempt 2's subtree ``seeds23_attempt2`` for seeds 2-3 (PI FINAL 20261121-0646), whose guard refuses
every new-tree path outside it, so this analysis reads only its own seed's attempt-2 fits (and the main study's).
The log is words-only (no rho, AP or AUC value). Exploratory, post hoc.

    python isic/steps/newtrain_analyze.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml --newtrain-config isic/configs/isic2017_newtrain.yaml --seed 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_train as AT  # isic/steps/analyze_train.py (frozen): train data loader, main fold loader
import fit as FIT  # isic/steps/fit.py (frozen)
import newtrain_fit as NF
import numpy as np
import torch
from isic2017 import analysis as AN
from isic2017.common import (
    atomic_write_json,
    code_sha256,
    file_sha256,
    get_logger,
    hash_ids,
    now_utc,
)
from newtrain import analysis_g as AG
from newtrain import guard as G
from newtrain import models as NM

LABEL = "exploratory, post hoc"
RECEIPT = "NEWTRAIN_ANALYZE_RECEIPT.json"
SCHEMA = "isic2017.newtrain_analyze/1"
CODE_FILES = ["isic/steps/newtrain_analyze.py", "isic/newtrain/analysis_g.py", *NF.CODE_FILES, *AT.CODE_FILES]


MATCH = "match"
NE_ABSENT = "ne_stored_aggregate_absent"
ABSENT_REASON = ("the main study's stored train aggregate of this cell and seed is absent (the main study did not "
                 "estimate it); its fold fits are not loaded and feed no contrast")


class ComparatorMismatch(AN.AnalysisStop):
    """The recomputed transition of a main-study cell differs from the main study's stored aggregate: STOP."""


def load_fold_new(ncfg: dict, cell: str, seed: int, k: int, n: int, ids_sha: str) -> dict:
    """``analyze_train.load_fold`` for a new cell (new tree), plus the CBM concept logits and the deletion curves."""
    out, _ = NF.fit_dirs(ncfg, cell, str(k), seed)
    spec = NM.NEW_CELLS[cell]
    rows = G.np_load(out / "rows.npy")
    if not np.array_equal(rows, np.arange(n)):
        raise AN.AnalysisStop(f"{cell} fold {k}: the extracted rows are not every train image in index order")
    cal = G.read_json(out / "calibration.json")
    if cal.get("ordered_id_sha256") != ids_sha or cal.get("fit_on") != "select":
        raise AN.AnalysisStop(f"{cell} fold {k}: calibration.json does not belong to this train index")
    fd = {"A": G.np_load(out / "A.npy"), "logits": G.np_load(out / "logits.npy"), "probs": G.np_load(out / "probs.npy"),
          "calibration": cal, "calibration_sha256": file_sha256(out / "calibration.json"),
          "gradcam": G.np_load(out / "gradcam_heldout.npy"), "gradcam_rows": G.np_load(out / "gradcam_rows.npy"),
          "rand_rows": G.np_load(out / "rand_rows.npy"),
          "rand_gradcam": {v: G.np_load(out / f"gradcam_rand_{v}.npy") for v in NF.VARIANTS}}
    grid = spec.kind == "grid"
    fd["grid"] = G.np_load(out / "grid_contrib_heldout.npy") if grid else None
    fd["rand_grid"] = {v: G.np_load(out / f"grid_contrib_rand_{v}.npy") for v in NF.VARIANTS} if grid else None
    fd["concepts"] = G.np_load(out / "concepts.npy") if spec.kind == "cbm" else None
    if grid:
        fd["deletion_rows"] = G.np_load(out / "deletion_rows.npy")
        fd["curves"] = {(cv, o): G.np_load(out / f"{cv}_{o}.npy") for o in NF.ORDERS for cv in NF.CURVES}
    if fd["A"].shape[0] != n or fd["logits"].shape[0] != n or fd["probs"].shape[0] != n:
        raise AN.AnalysisStop(f"{cell} fold {k}: misaligned extraction arrays")
    return fd


def pooled_curves(folds: list[dict], n: int, g: int) -> dict:
    out = {(cv, o): np.full((n, g * g + 1), np.nan) for o in NF.ORDERS for cv in NF.CURVES}
    for fd in folds:
        r = fd["deletion_rows"]
        for key, arr in fd["curves"].items():
            out[key][r] = arr
    return out


def pooled_concepts(folds: list[dict], roles: np.ndarray, n: int) -> np.ndarray:
    c = np.full((n, len(NF.CONCEPTS)), np.nan)
    for k, fd in enumerate(folds):
        held = roles[:, k] == "heldout"
        c[held] = fd["concepts"][held]
    return c


def stored_dir_of(cfg: dict, seed: int) -> Path:
    """Where the main study stored its cross-fitted train aggregates of a seed (stage 6; analyze_seeds)."""
    res = Path(cfg["paths"]["results"])
    return res / "train_analysis" if seed == 1 else res / "seed_sensitivity" / f"seed{seed}"


def comparators(cfg: dict, data: dict, st: dict, bs, inputs: dict, dev: torch.device, ids_sha: str, stored_dir: Path,
                log) -> tuple[dict, dict, dict]:
    """The main-study comparator cells of this seed (integrator ruling 20261120-165728Z on MEDIUM-1):

    * stored aggregate ABSENT (the main study did not estimate the cell, e.g. analyze_seeds excluded it): status
      ``ne_stored_aggregate_absent`` with the reason; the cell's fold fits are NOT loaded and feed no contrast, whose
      entries are then NE;
    * stored aggregate PRESENT: the transition is recomputed from the cell's verified fold fits; equal -> ``match``
      and the contrasts are estimated; different -> ComparatorMismatch (a STOP).

    Returns (pooled arrays of the matched cells, the check per cell, the fold receipts of the matched cells)."""
    seed, n, k_outer = FIT.seed_of(cfg), len(data["image_ids"]), int(cfg["folds"]["n_outer"])
    ck_root = Path(cfg["paths"]["ckpt"])
    pooled, checks, verified = {}, {}, {}
    for bb, comps in NM.COMPARATORS.items():
        for main_cell in comps.values():
            stored = stored_dir / f"{main_cell}.json"
            if not stored.is_file():
                checks[main_cell] = {"status": NE_ABSENT, "reason": ABSENT_REASON}
                log.info("seed %d comparator %s (%s): %s; its contrasts are NE", seed, main_cell, bb, NE_ABSENT)
                continue
            mb, accum, choice = FIT.microbatch(cfg, main_cell, ck_root, dev)
            recs = FIT.fold_records(cfg, main_cell, mb, accum, choice, inputs, dev, None)
            folds = [AT.load_fold(cfg, main_cell, k, n, ids_sha) for k in range(k_outer)]
            pooled_cell = AG.transition_pooled(data, folds, st, bs)
            if not AG.same_aggregate(pooled_cell["res_mae"], G.read_json(stored)):
                raise ComparatorMismatch(f"{main_cell} seed {seed}: the recomputed transition differs from the main "
                                         "study's stored aggregate")
            pooled[main_cell] = pooled_cell
            verified[main_cell] = [r["receipt_sha256"] for r in recs]
            checks[main_cell] = {"status": MATCH, "stored_sha256": file_sha256(stored)}
            log.info("seed %d comparator %s (%s): transition recomputed, %s", seed, main_cell, bb, MATCH)
    return pooled, checks, verified


def run(cfg: dict, ncfg: dict, dev: torch.device, log) -> dict:
    seed = FIT.seed_of(cfg)
    st = AN.settings(cfg)
    data, inputs = AT.load_train(cfg)
    n = len(data["image_ids"])
    ids_sha = hash_ids(list(data["image_ids"]))
    root = G.new_tree(ncfg, seed)
    res_dir, rec_dir = root / "results" / f"seed{seed}", root / "artifacts" / "analysis" / f"seed{seed}"
    k_outer = int(cfg["folds"]["n_outer"])
    bs = AN.bootstrap(data["groups"], st)
    pos = data["Y"][:, 0] == 1
    outputs, verified, pooled_new = {}, {}, {}
    for cell in NM.NEW_CELL_IDS:
        spec = NM.NEW_CELLS[cell]
        mb, accum, choice = NF.microbatch(cfg, cell, dev)
        recs = NF.fold_records(cfg, ncfg, cell, mb, accum, choice, inputs, dev)
        verified[cell] = [r["receipt_sha256"] for r in recs]
        folds = [load_fold_new(ncfg, cell, seed, k, n, ids_sha) for k in range(k_outer)]
        result, pooled_new[cell] = AG.crossfit_cell_g(cell, data, folds, st, rec_dir, bs, spec.grid, log)
        if spec.kind == "grid":
            result["deletion"] = AG.deletion_summary(pooled_curves(folds, n, spec.grid), pos, bs)
        else:
            result["concepts"] = AG.concept_summary(pooled_concepts(folds, data["roles"], n), data["present"], bs)
        result.update(seed=seed, seed_value=FIT.seed_value(cfg, seed), role="primary" if seed == 1 else "sensitivity",
                      cell_spec={"backbone": spec.backbone, "kind": spec.kind, "grid": spec.grid},
                      fold_complete_receipts_sha256=verified[cell], label=LABEL)
        f = res_dir / f"{cell}.json"
        atomic_write_json(f, result)
        outputs[f"seed{seed}/{f.name}"] = file_sha256(f)
        log.info("seed %d %s: aggregates written", seed, cell)
    pooled_main, checks, verified_main = comparators(cfg, data, st, bs, inputs, dev, ids_sha,
                                                     stored_dir_of(cfg, seed), log)
    verified.update(verified_main)
    ne = {c: v["reason"] for c, v in checks.items() if v["status"] != MATCH}
    fac = AG.contrasts(pooled_new, pooled_main, ncfg["cells"], NM.COMPARATORS, bs, st, ne)
    f = res_dir / "contrasts.json"
    atomic_write_json(f, {"scope": "cross-fitted on train", "seed": seed, "contrasts": fac,
                          "comparator_checks": checks, "label": LABEL})
    outputs[f"seed{seed}/{f.name}"] = file_sha256(f)
    receipt = {"schema": SCHEMA, "created_utc": now_utc(), "seed": seed, "seed_value": FIT.seed_value(cfg, seed),
               "cells": list(NM.NEW_CELL_IDS), "comparators": checks, "config_sha256": cfg["_config_sha256"],
               "newtrain_config_sha256": ncfg["_config_sha256"], "code_sha256": code_sha256(CODE_FILES),
               "train_inputs": inputs, "train_ordered_id_sha256": ids_sha, "fold_complete_receipts_sha256": verified,
               "settings": st, "outputs": outputs,
               "touched": "train cache, the new fold fits and the main study's train fold fits only (no validation "
                          "or test file)", "label": LABEL}
    atomic_write_json(res_dir / RECEIPT, receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--newtrain-config", required=True)
    ap.add_argument("--seed", type=int, choices=NF.SEEDS, default=NF.PRIMARY_SEED)
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda",
                    help="the device the fits ran on (cpu: synthetic tests only)")
    a = ap.parse_args(argv)
    base = FIT.load_all(a.config, a.run_config)
    ncfg = NF.load_newtrain(a.newtrain_config, base)
    cfg = FIT.seeded(base, a.seed)
    with G.activated(G.build_guard(base, ncfg, a.seed)):
        torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
        log = get_logger(f"newtrain_analyze_seed{a.seed}",
                         G.new_tree(ncfg, a.seed) / "artifacts" / "analysis" / f"analyze_seed{a.seed}.log")
        rec = run(cfg, ncfg, torch.device(a.fit_device), log)
        log.info("seed %d analyses written: %d files", a.seed, len(rec["outputs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
