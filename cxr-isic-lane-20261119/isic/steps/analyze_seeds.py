#!/usr/bin/env python3
"""ISIC seed sensitivity (PI FINAL 20261119-1526 decision 2; design plan 5.3 and 12): the per-seed cross-fitted train
estimates of seeds 2 and 3 and the range table over seeds 1-3. Labelled SENSITIVITY everywhere: no pooling, no
selection of a seed, no hypothesis test; seed 1 stays the declared primary run and its estimates are never changed.

* **Seed 1** is read, never recomputed: the full 24-fit verifier (``validation_pass.verify_full_study``; seed 1
  incomplete refuses) and the all-four-cell train-analysis receipt (``analyze_train.verify_receipt``; absent or stale
  refuses). Its aggregate files ``<results>/train_analysis/<cell>.json`` and ``factorial.json`` are the seed-1 column.
* **Seeds 2 and 3** go through the reporting check (``fit.seed_status``, start records from
  ``fit_admission.check_starts``). A cell is estimated for a seed only when its five fold fits are complete and
  verify (``fit.fold_records``); otherwise the cell is reported as ``not_run`` (no fold fit started) or ``partial``,
  never dropped. When the validation pass has started, its ``sensitivity_seeds`` block is the cut: a fit that was not
  complete there (with the same receipt hash) is reported as ``completed_after_the_validation_opening`` and is not
  used; a fit the cut labels ``not_run_declared`` (a not-run declaration, ``isic2017.declaration``) and that is still
  unfinished keeps that label, and a cell whose folds are all not run or declared not run is ``not_run``.
  The analysis is ``analysis.crossfit_cell`` exactly as stage 6, on the train cache and the seed's fold fits
  only (no validation or test file); its fold decision records and rulebooks go to
  ``<artifacts>/analysis_sensitivity/seed<n>/`` (never the primary ``<artifacts>/analysis/``), its aggregates to
  ``<results>/seed_sensitivity/seed<n>/``. The full-train fits of seeds 2 and 3 are reported (status) but not
  analysed here: under PI FINAL 20261119-1642 (B) they are evaluated as SENSITIVITY inside the same single
  validation pass and test opening (``validation_pass.sensitivity_freeze``, ``test_opening.sensitivity_test``: their
  own validation temperatures and thresholds, classification and calibration, test localisation and the full-train
  rule agreement), in files apart from every seed 1 output; this step reads none of those test-side results.
* **Range table** ``<results>/seed_sensitivity/RANGE_TABLE.json``: for every estimate (each ``value`` leaf of the
  seed-1 aggregate files), the value of each seed that has one, the seeds' minimum, maximum and range (max - min,
  over finite values; null for fewer than two). A receipt binds the inputs, the seed status and every output.

Exploratory, not pre-registered.

    python isic/steps/analyze_seeds.py --config isic/configs/isic2017.yaml \
        --run-config isic/configs/isic2017_run.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_train as AT  # isic/steps/analyze_train.py: the primary (seed 1) analyses and their receipt
import fit as FIT  # isic/steps/fit.py: seeds, fit identities and the completion checks
import torch
import validation_pass as VP  # isic/steps/validation_pass.py: the seed-1 verifier and the sensitivity role
from isic2017 import analysis as AN
from isic2017 import fit_admission as FA
from isic2017 import sealing as SE
from isic2017 import train as T
from isic2017.common import (
    atomic_write_json,
    code_sha256,
    file_sha256,
    get_logger,
    hash_ids,
    now_utc,
)

CODE_FILES = ["isic/steps/analyze_seeds.py", *AT.CODE_FILES]
RECEIPT = "SEED_SENSITIVITY_RECEIPT.json"
RANGE_TABLE = "RANGE_TABLE.json"
SCHEMA = "isic2017.seed_sensitivity/1"
LABEL = ("SENSITIVITY (seeds 1-3; PI FINAL 20261119-1526 decision 2): per-seed estimates and their range only; no "
         "pooling, no seed selection, no hypothesis test; seed 1 is the declared primary run; exploratory, not "
         "pre-registered")
BACKBONE_CELLS = {"convnext_tiny": ("cnxt_grid", "cnxt_gap"), "resnet50": ("rn50_grid", "rn50_gap")}


def frozen_cut(cfg: dict) -> dict | None:
    """The ``sensitivity_seeds`` block of the validation pass STARTED record, if the pass has started."""
    started, _ = SE.records(cfg, SE.VALIDATION_PASS)
    if not started.exists():
        return None
    block = json.loads(started.read_bytes()).get("sensitivity_seeds")
    if not isinstance(block, dict):
        raise SE.SealStop("the validation pass STARTED record has no sensitivity_seeds block")
    return block


def apply_cut(status: dict, cut: dict | None) -> dict:
    """Fits complete now but not complete (same receipt) at the validation opening are not used (module docstring)."""
    if cut is None:
        return status
    frozen = cut["seeds"].get(f"seed{status['seed']}", {}).get("fits", {})
    fits = {}
    for key, r in status["fits"].items():
        f = frozen.get(key, {})
        if r["status"] == "complete" and not (f.get("status") == "complete"
                                              and f.get("receipt_sha256") == r["receipt_sha256"]):
            r = {"status": "completed_after_the_validation_opening", "receipt_sha256": r["receipt_sha256"]}
        elif r["status"] == "incomplete" and f.get("status") == "not_run_declared":   # review L2: declared at the cut
            r = {"status": "not_run_declared", "reason": r.get("reason", "")}
        fits[key] = r
    return {**status, "fits": fits}


def cell_status(status: dict, cell: str, n_outer: int) -> str:
    folds = [status["fits"][f"{cell}/{k}"]["status"] for k in range(n_outer)]
    if all(s == "complete" for s in folds):
        return "estimated"
    return "not_run" if all(s in ("not_run", "not_run_declared") for s in folds) else "partial"


def value_leaves(obj, path: str = ""):
    """(path, value) of every ``value`` leaf (a number or null) of an aggregate result."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}/{k}"
            if k == "value" and (v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))):
                yield p, v
            else:
                yield from value_leaves(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from value_leaves(v, f"{path}[{i}]")


def range_table(primary_dir: Path, seed_dirs: dict[int, Path], files: list[str]) -> list[dict]:
    rows = []
    for name in files:
        per_seed = {1: dict(value_leaves(json.loads((primary_dir / name).read_text(encoding="utf-8"))))}
        for s, d in seed_dirs.items():
            f = d / name
            per_seed[s] = dict(value_leaves(json.loads(f.read_text(encoding="utf-8")))) if f.is_file() else None
        for path, v1 in per_seed[1].items():
            vals = {f"seed{s}": (v1 if s == 1 else (leaves or {}).get(path)) for s, leaves in per_seed.items()}
            finite = [float(v) for v in vals.values() if v is not None and math.isfinite(float(v))]
            rows.append({"file": name, "path": path, "values": vals,
                         "seeds_with_estimate": [k for k, v in vals.items() if v is not None
                                                 and math.isfinite(float(v))],
                         "min": min(finite) if finite else None, "max": max(finite) if finite else None,
                         "range": (max(finite) - min(finite)) if len(finite) >= 2 else None})
    return rows


def run(cfg: dict, dev: torch.device, log) -> dict:
    st = AN.settings(cfg)
    data, inputs = AT.load_train(cfg)
    n, k_outer = len(data["image_ids"]), int(cfg["folds"]["n_outer"])
    ids_sha = hash_ids(list(data["image_ids"]))
    primary = VP.verify_full_study(cfg, dev)                       # seed 1 incomplete refuses
    atr = AT.verify_receipt(cfg, st, inputs, primary["fits"])       # the primary analyses, unchanged
    fig_starts = FA.check_starts(cfg, FA.verify_witness(cfg), VP.study_fit_keys())
    cut = frozen_cut(cfg)
    res_root = Path(cfg["paths"]["results"]) / "seed_sensitivity"
    primary_dir = Path(cfg["paths"]["results"]) / "train_analysis"
    ck_root = Path(cfg["paths"]["ckpt"])
    bs = AN.bootstrap(data["groups"], st)
    seeds, outputs, seed_dirs = {}, {}, {}
    for s in FIT.SENSITIVITY_SEEDS:
        cfg_s = FIT.seeded(cfg, s)
        started = frozenset(fig_starts["sensitivity_started"].get(f"seed{s}", []))
        status = apply_cut(FIT.seed_status(cfg_s, dev, started), cut)
        out_dir, cells, pooled = res_root / f"seed{s}", {}, {}
        seed_dirs[s] = out_dir
        for cell in T.CELL_IDS:
            cs = cell_status(status, cell, k_outer)
            cells[cell] = {"status": cs}
            if cs != "estimated":
                continue
            mb, accum, choice = FIT.microbatch(cfg_s, cell, ck_root, dev)
            recs = FIT.fold_records(cfg_s, cell, mb, accum, choice, inputs, dev, None)
            folds = [AT.load_fold(cfg_s, cell, k, n, ids_sha) for k in range(k_outer)]
            result, pooled[cell] = AN.crossfit_cell(cell, data, folds, st,
                                                    Path(cfg["paths"]["artifacts"]) / "analysis_sensitivity"
                                                    / f"seed{s}", bs, log)
            result.update(seed=s, seed_value=FIT.seed_value(cfg, s), role="sensitivity", label=LABEL,
                          fold_complete_receipts_sha256=[r["receipt_sha256"] for r in recs])
            f = out_dir / f"{cell}.json"
            atomic_write_json(f, result)
            outputs[f"seed{s}/{f.name}"] = file_sha256(f)
            cells[cell]["fold_complete_receipts_sha256"] = [r["receipt_sha256"] for r in recs]
            log.info("seed %d %s: rho_ISIC %s (sensitivity)", s, cell, result["rho_mae"]["aggregate"]["rho"].get("value"))
        fac = AN.factorial(pooled, bs, st)
        if fac:
            f = out_dir / "factorial.json"
            atomic_write_json(f, {"scope": "cross-fitted on train", "seed": s, "role": "sensitivity",
                                  "contrasts": fac, "label": LABEL})
            outputs[f"seed{s}/{f.name}"] = file_sha256(f)
        seeds[f"seed{s}"] = {"seed_value": FIT.seed_value(cfg, s), "fit_status": status["status"],
                             "fit_counts": status["counts"], "fits": status["fits"], "cells": cells,
                             "factorial_backbones": sorted(fac)}
    files = [f"{c}.json" for c in T.CELL_IDS] + ["factorial.json"]
    rows = range_table(primary_dir, seed_dirs, files)
    f = res_root / RANGE_TABLE
    atomic_write_json(f, {"scope": "per-seed cross-fitted train estimates, seeds 1-3", "rows": rows,
                          "seed_status": {k: {"fit_status": v["fit_status"],
                                              "cells": {c: e["status"] for c, e in v["cells"].items()}}
                                          for k, v in seeds.items()},
                          "primary": "seed1 (the values of the primary analyses, unchanged)", "label": LABEL})
    outputs[RANGE_TABLE] = file_sha256(f)
    receipt = {"schema": SCHEMA, "created_utc": now_utc(), "config_sha256": cfg["_config_sha256"],
               "code_sha256": code_sha256(CODE_FILES), "train_inputs": inputs, "train_ordered_id_sha256": ids_sha,
               "primary": {"seed": FIT.PRIMARY_SEED, "seed_value": FIT.seed_value(cfg, FIT.PRIMARY_SEED),
                           "analyze_train_receipt_sha256": atr["sha256"], "study_fits": primary["fits"]},
               "validation_opening_cut": cut is not None, "seeds": seeds, "settings": st,
               "analysis_decisions_sha256": st["analysis_decisions_sha256"], "outputs": outputs,
               "touched": "train cache and fold fits only (no validation or test file)",
               "role": VP.SENSITIVITY_ROLE, "label": LABEL}
    atomic_write_json(res_root / RECEIPT, receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda",
                    help="the device the study fits ran on (cpu: synthetic tests only)")
    a = ap.parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    log = get_logger("isic_analyze_seeds", Path(cfg["paths"]["artifacts"]) / "analysis_sensitivity" / "seeds.log")
    rec = run(cfg, torch.device(a.fit_device), log)
    log.info("seed sensitivity written: %s", sorted(rec["outputs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
