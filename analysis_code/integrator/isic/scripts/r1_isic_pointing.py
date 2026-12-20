"""PH-2 4x4 pointing and rank agreement from the saved ISIC training maps."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
CODE_COMMIT = "554392175b0086f9091bee7f4f165c125c902777"
TRAIN_RECEIPT_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
RANDOMISATION = ("head", "head_last_stage")


def load_pin(path, pin):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != pin:
            raise ValueError("input pin differs: " + path.name)
    return path


def spatial_spearman(trained, randomised):
    """Spearman per row on the same sixteen cells. Constant ranks have no coefficient."""
    a = rankdata(trained.reshape(-1, 16), axis=1, nan_policy="propagate")
    b = rankdata(randomised.reshape(-1, 16), axis=1, nan_policy="propagate")
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), norm, out=np.full(len(a), np.nan), where=norm > 0)


def fold_maps(cell, fold, pin, held, n, analysis):
    folder = ROOT / "artifacts" / cell / f"fold{fold}"
    record = json.loads(load_pin(folder / "stage_complete.json", pin).read_bytes())
    if record["schema"] != "isic2017.stage/1" or record["stage"] != "complete":
        raise ValueError("invalid fold stage receipt")

    def array(name):
        return np.load(load_pin(folder / name, record["members"][name]), allow_pickle=False)

    rows, rand = array("gradcam_rows.npy"), array("rand_rows.npy")
    if not np.array_equal(np.sort(rows), np.flatnonzero(held)):
        raise ValueError("trained maps are not on the heldout fold")
    if (rand < 0).any() or (rand >= n).any() or not held[rand].all() or len(np.unique(rand)) != len(rand):
        raise ValueError("invalid randomised map cohort")
    maps = {"gradcam": (rows, analysis.block_mean(array("gradcam_heldout.npy"), 4))}
    if cell.endswith("_grid"):
        maps["exact-grid"] = rows, array("grid_contrib_heldout.npy")
    for mode in RANDOMISATION:
        maps["gradcam-" + mode] = rand, analysis.block_mean(array(f"gradcam_rand_{mode}.npy"), 4)
        if cell.endswith("_grid"):
            maps["exact-grid-" + mode] = rand, array(f"grid_contrib_rand_{mode}.npy")
    return maps


def analyse(output: Path, script_pin: str, amendment_pin: str):
    receipt_path = ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"
    doc = json.loads(load_pin(receipt_path, TRAIN_RECEIPT_SHA).read_bytes())
    code = ROOT / "code" / CODE_COMMIT
    for path, pin in doc["code_sha256"].items():
        load_pin(code / path, pin)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import analysis
    from isic2017.common import hash_ids

    cache = ROOT / "cache"
    pins = doc["train_inputs"]["members"]
    roles = [f"role_f{k}" for k in range(5)]
    index = pd.read_parquet(load_pin(cache / "train_index.parquet", pins["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *roles])
    presence = pd.read_parquet(load_pin(cache / "train_B.parquet", pins["train_B.parquet"]),
                               columns=["image_id", *analysis.PRESENCE])
    if not index["image_id"].equals(presence["image_id"]) or not index["split"].eq("train").all():
        raise ValueError("index and pattern references do not have the same training rows")
    if hash_ids(index["image_id"]) != doc["train_ordered_id_sha256"]:
        raise ValueError("training index order differs")
    held = index[roles].eq("heldout").to_numpy()
    if not (held.sum(axis=1) == 1).all():
        raise ValueError("heldout fold roles are invalid")
    lesions = np.load(load_pin(cache / "train_lesion_cov64.npy", pins["train_lesion_cov64.npy"]),
                      allow_pickle=False, mmap_mode="r")
    patterns = np.load(load_pin(cache / "train_pattern_cov64.npy", pins["train_pattern_cov64.npy"]),
                       allow_pickle=False, mmap_mode="r")
    region_map = analysis.regions(lesions, patterns, presence[list(analysis.PRESENCE)].to_numpy(), 4)
    groups = index["group_id"].astype(str).to_numpy()
    bs = analysis.bootstrap(groups, doc["settings"])
    n = len(index)
    result = {"schema": "pixtra.r1.isic_pointing/1", "scope": "out of fold on the training split",
              "source_receipt_sha256": TRAIN_RECEIPT_SHA, "script_sha256": script_pin,
              "amendment_sha256": amendment_pin, "cells": {}}

    for cell in CELLS:
        fold_pins = doc["fold_complete_receipts_sha256"][cell]
        if len(fold_pins) != 5:
            raise ValueError("wrong number of folds")
        pooled = {}
        for fold, pin in enumerate(fold_pins):
            for key, (rows, maps) in fold_maps(cell, fold, pin, held[:, fold], n, analysis).items():
                if maps.shape != (len(rows), 4, 4):
                    raise ValueError("map shape differs")
                if key not in pooled:
                    pooled[key] = np.full((n, 4, 4), np.nan)
                pooled[key][rows] = maps
        methods = ["gradcam"]
        if "exact-grid" in pooled:
            methods.append("exact-grid")
        rank = {m: {mode: spatial_spearman(pooled[m], pooled[m + "-" + mode]) for mode in RANDOMISATION}
                for m in methods}
        regions = {}
        for name, (coverage, selection, _) in region_map.items():
            points = {m: analysis.pointing(pooled[m], coverage) for m in methods}
            points["centre"] = (coverage[:, 2, 2] > 0).astype(float)
            points["uniform"] = (coverage > 0).mean(axis=(1, 2))
            common = selection & np.logical_and.reduce([np.isfinite(v) for v in points.values()])
            point_metrics = {key: analysis._gw_ne(bs, value, common) for key, value in points.items()}
            paired = {
                f"{key}-minus-exact-grid": analysis._gw_ne(bs, points[key] - points["exact-grid"], common)
                for key in ("gradcam", "centre", "uniform")
            } if "exact-grid" in points else {}
            agreement = {m: {mode.replace("_", "-"): analysis._gw_ne(bs, v, selection) for mode, v in by_mode.items()}
                         for m, by_mode in rank.items()}
            regions[name] = {"pointing": point_metrics, "paired": paired, "rank-agreement": agreement}
        result["cells"][cell] = {"fold_sha256": fold_pins, "regions": regions}

    with output.open("x", encoding="ascii", newline="\n") as file:
        json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    try:
        analyse(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    except Exception as error:
        print("PH-2 STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-2 ISIC saved-map estimate OK")
