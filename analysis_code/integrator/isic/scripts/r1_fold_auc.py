"""Compute descriptive fold AUROC from the admitted ISIC training predictions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

TRAIN_RECEIPT_SHA = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
CODE_COMMIT = "554392175b0086f9091bee7f4f165c125c902777"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")


def verified_sha(path: Path, expected: str) -> str:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError("input pin differs: " + path.name)
    return digest


def fold_auroc(labels, scores, groups, settings):
    import numpy as np
    from isic2017 import analysis, evaluate

    if labels.shape != scores.shape or labels.shape != groups.shape:
        raise ValueError("fold arrays are misaligned")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("fold has invalid primary endpoint input")
    mask = np.ones(len(labels), dtype=bool)
    bootstrap = analysis.bootstrap(groups, settings)
    return analysis.stat_ci(
        bootstrap, mask, lambda indices: evaluate.auroc(labels[indices], scores[indices])
    )


def run(root: Path, output: Path, script_sha: str, amendment_sha: str) -> None:
    import numpy as np
    import pandas as pd

    code = root / "code" / CODE_COMMIT
    receipt_path = root / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"
    verified_sha(receipt_path, TRAIN_RECEIPT_SHA)
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["schema"] != "isic2017.analyze_train/1":
        raise ValueError("unexpected analysis receipt")
    if set(receipt["cells"]) != set(CELLS):
        raise ValueError("unexpected analysis cell set")
    for name, digest in receipt["code_sha256"].items():
        if not Path(name).is_relative_to("isic") or ".." in Path(name).parts:
            raise ValueError("unexpected source path")
        verified_sha(code / name, digest)

    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017.adapter import HEADS
    from isic2017.common import hash_ids

    train = receipt["train_inputs"]
    index_path = root / "cache/train_index.parquet"
    index_sha = verified_sha(index_path, train["members"][index_path.name])
    roles = [f"role_f{fold}" for fold in range(5)]
    index = pd.read_parquet(index_path, columns=["image_id", "group_id", "split", HEADS[0], *roles])
    if not index["split"].eq("train").all() or index["group_id"].isna().any():
        raise ValueError("not the verified training cohort")
    if hash_ids(index["image_id"]) != receipt["train_ordered_id_sha256"]:
        raise ValueError("training index order differs")
    heldout = index[roles].eq("heldout").to_numpy()
    if not (heldout.sum(axis=1) == 1).all():
        raise ValueError("training rows do not belong to exactly one heldout fold")
    if index.assign(fold=heldout.argmax(axis=1)).groupby("group_id")["fold"].nunique().max() != 1:
        raise ValueError("a training group crosses heldout folds")

    labels = index[HEADS[0]].to_numpy()
    groups = index["group_id"].astype(str).to_numpy()
    settings = receipt["settings"]
    result = {"schema": "pixtra.r1.fold_auroc/1", "scope": "heldout training folds",
              "source_receipt_sha256": TRAIN_RECEIPT_SHA, "train_index_sha256": index_sha,
              "source_code_commit": CODE_COMMIT, "script_sha256": script_sha,
              "amendment_sha256": amendment_sha, "cells": {}}
    expected_rows = np.arange(len(index))
    for cell in CELLS:
        entries = {}
        fold_pins = receipt["fold_complete_receipts_sha256"][cell]
        if len(fold_pins) != len(roles):
            raise ValueError("unexpected fold receipt count")
        for fold, pin in enumerate(fold_pins):
            folder = root / "artifacts" / cell / f"fold{fold}"
            stage_path = folder / "stage_complete.json"
            verified_sha(stage_path, pin)
            stage = json.loads(stage_path.read_bytes())
            if stage["schema"] != "isic2017.stage/1" or stage["stage"] != "complete":
                raise ValueError("unexpected fold receipt")
            paths = {name: folder / name for name in ("rows.npy", "probs.npy")}
            for name, path in paths.items():
                verified_sha(path, stage["members"][name])
            rows = np.load(paths["rows.npy"], allow_pickle=False)
            scores = np.load(paths["probs.npy"], allow_pickle=False, mmap_mode="r")
            if not np.array_equal(rows, expected_rows) or scores.shape != (len(index), len(HEADS)):
                raise ValueError("fold predictions are out of order")
            mask = heldout[:, fold]
            entries[f"fold{fold}"] = fold_auroc(labels[mask], scores[mask, 0], groups[mask], settings)
        points = [entry["value"] for entry in entries.values()]
        entries["mean"] = {"value": None if None in points else float(np.mean(points)), "ci95": None}
        result["cells"][cell] = entries

    with output.open("x", encoding="ascii", newline="\n") as file:
        json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as error:
        print("PH-9 STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-9 OK")
