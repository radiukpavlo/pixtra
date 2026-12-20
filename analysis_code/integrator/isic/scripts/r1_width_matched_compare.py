"""Compare the three PH-7 arms on the same admitted ISIC training-fold rows."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from r1_width_matched_fit import (
    CODE_COMMIT, CONFIG_SHA, ROOT, TRAIN_RECEIPT_SHA, verified_sha,
)

VARIANTS = ("grid", "matched-control", "standard-pooling")
PAIRS = (("grid", "matched-control"), ("matched-control", "standard-pooling"))


def predictions(root, expected, cohort, settings, analysis, kind, cohort_fit_pin, cohort_amendment_pin):
    """Pool heldout scores and fit-row-only reconstructions, leaving gate rows out of scoring."""
    labels, targets, groups, roles = cohort
    n = len(labels)
    base = np.full_like(targets, np.nan)
    pred = np.full_like(targets, np.nan)
    scores = np.full(n, np.nan)
    fitted = np.ones(targets.shape[1], dtype=bool)
    pins = []
    for f, role in enumerate(roles.T):
        folder = root / f"fold{f}" if kind != "matched-control" else root.parent / f"{root.name}-fold{f}"
        file = folder / "stage_complete.json"
        if kind == "matched-control":
            pins.append(analysis.sha256_bytes(file.read_bytes()))
        else:
            pins.append(verified_sha(file, expected[f]))
        receipt = json.loads(file.read_bytes())
        if receipt["schema"] != "isic2017.stage/1" or receipt["stage"] != "complete":
            raise ValueError("invalid fold receipt")
        identity = receipt["identity"]
        if identity["fit"] != str(f) or identity["config_sha256"] != CONFIG_SHA:
            raise ValueError("fold identity differs")
        if kind == "matched-control" and (
            identity.get("variant") != "width_matched_gap"
            or identity.get("original_fold_sha256") != expected[f]
            or identity.get("runner_sha256") != cohort_fit_pin
            or identity.get("amendment_sha256") != cohort_amendment_pin
        ):
            raise ValueError("matched control identity differs")
        paths = {name: folder / name for name in ("A.npy", "probs.npy", "rows.npy")}
        arrays = {}
        for name, path in paths.items():
            verified_sha(path, receipt["members"][name])
            arrays[name] = np.load(path, allow_pickle=False, mmap_mode="r")
        a, p, rows = (arrays[name] for name in paths)
        if a.ndim != 2 or a.shape[0] != n or p.shape != (n, 2) or not np.array_equal(rows, np.arange(n)):
            raise ValueError("artifact rows do not equal the common train index")
        fit, heldout = role == "fit", role == "heldout"
        mapping = analysis.fit_transition(a[fit], targets[fit], groups[fit], settings)
        pred[heldout] = mapping.ridge.predict(a[heldout])
        base[heldout] = mapping.mean
        scores[heldout] = p[heldout, 0]
        fitted &= mapping.ridge.fitted
    if not np.isfinite(scores).all():
        raise ValueError("a common heldout AUROC row is missing")
    return {"pred": pred, "base": base, "ref": targets, "groups": groups, "fitted": fitted}, scores, pins


def compare(run: Path, cohort_fit_pin: str, cohort_amendment_pin: str, analysis_pin: str) -> None:
    code = ROOT / "code" / CODE_COMMIT
    receipt_path = ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"
    verified_sha(receipt_path, TRAIN_RECEIPT_SHA)
    receipt = json.loads(receipt_path.read_bytes())
    for name, digest in receipt["code_sha256"].items():
        verified_sha(code / name, digest)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import adapter, analysis, evaluate
    from isic2017.common import hash_ids

    index_file = ROOT / "cache/train_index.parquet"
    targets_file = ROOT / "cache/train_B.parquet"
    for path in (index_file, targets_file):
        verified_sha(path, receipt["train_inputs"]["members"][path.name])
    role_keys = [f"role_f{k}" for k in range(5)]
    index = pd.read_parquet(index_file, columns=["image_id", "group_id", "split", adapter.HEADS[0], *role_keys])
    targets = pd.read_parquet(targets_file, columns=["image_id", *analysis.TARGETS])
    if not index["image_id"].equals(targets["image_id"]) or not index["split"].eq("train").all():
        raise ValueError("index and target records are not aligned training rows")
    if hash_ids(index["image_id"]) != receipt["train_ordered_id_sha256"]:
        raise ValueError("training index order differs")
    roles = index[role_keys].to_numpy()
    if not ((roles == "heldout").sum(axis=1) == 1).all() or index["group_id"].isna().any():
        raise ValueError("unexpected heldout membership")
    if index.assign(fold=(roles == "heldout").argmax(axis=1)).groupby("group_id")["fold"].nunique().max() != 1:
        raise ValueError("a training group crosses heldout folds")
    labels = index[adapter.HEADS[0]].to_numpy()
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("AUROC labels are not binary")
    groups = index["group_id"].astype(str).to_numpy()
    target_values = targets[list(analysis.TARGETS)].to_numpy(dtype=np.float64)
    settings = receipt["settings"]
    bs = analysis.bootstrap(groups, settings)
    mask = np.ones(len(index), dtype=bool)
    result = {
        "schema": "pixtra.r1.width_matched_pooling/1",
        "scope": "five fixed out-of-fold training folds",
        "post_hoc": True, "source_receipt_sha256": TRAIN_RECEIPT_SHA,
        "fit_script_sha256": cohort_fit_pin, "amendment_sha256": cohort_amendment_pin,
        "analysis_script_sha256": analysis_pin, "backbones": {},
    }

    for backbone in ("cnxt", "rn50"):
        transitions, auroc, rho, pins, points, reps = {}, {}, {}, {}, {}, {}
        for variant, cell in zip(VARIANTS, (f"{backbone}_grid", f"{backbone}_grid", f"{backbone}_gap"), strict=True):
            root = (run if variant == "matched-control" else ROOT / "artifacts") / cell
            expected = receipt["fold_complete_receipts_sha256"][cell]
            transition, scores, pins[variant] = predictions(
                root, expected, (labels, target_values, groups, roles), settings, analysis, variant,
                cohort_fit_pin, cohort_amendment_pin,
            )
            points[variant] = evaluate.auroc(labels, scores)
            reps[variant] = evaluate.boot_stat(bs, mask, lambda rows: evaluate.auroc(labels[rows], scores[rows]))
            auroc[variant] = analysis.interval(points[variant], reps[variant])
            report, _ = analysis.rho_analysis(
                transition["pred"], transition["base"], target_values, groups, transition["fitted"], bs, settings
            )
            rho[variant] = report["aggregate"]["rho"]
            transitions[variant] = {**transition, "res": report}
        for left, right in PAIRS:
            key = f"{left}-minus-{right}"
            auroc[key] = analysis.interval(points[left] - points[right], reps[left] - reps[right])
            rho[key] = analysis.delta_rho(transitions[left], transitions[right], bs, settings)["delta"]
        result["backbones"][backbone] = {"auroc": auroc, "reconstruction-skill": rho, "fold_sha256": pins}
    with (run / "WIDTH_MATCHED_OOF.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump(result, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    try:
        compare(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
    except Exception as error:
        print("PH-7 comparison STOP: " + type(error).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-7 comparison OK")
