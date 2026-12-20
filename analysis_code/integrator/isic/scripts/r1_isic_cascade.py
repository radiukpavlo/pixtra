"""PH-8 full cumulative model randomisation on the admitted saved-map cohort."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn

ROOT = Path("__R1_ISIC2017_PROJECT_HOME__")
EXPORT = "554392175b0086f9091bee7f4f165c125c902777"
TRAIN_RECEIPT = "dadc198a8d340d8bd95ee4ce44b2869596ed6a9bfe1f315e3b1694323b9437d0"
CONFIG = "88895be9dad0925efb3235541afdec45c84a4b73026bf35e1987226ff26f6f6d"
RUNTIME = "0f84b3ab697b758016b569b3dd454ac2be80a87d40ebffc96cd5e4c757435f44"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")


def pinned(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("input pin differs: " + path.name)
    return path


def cascade(cell):
    head, trunk = cell.head, cell.trunk
    if hasattr(trunk, "layer4"):
        return [("head", head), ("layer4", trunk.layer4), ("layer3", trunk.layer3), ("layer2", trunk.layer2),
                ("layer1", trunk.layer1), ("input", nn.Sequential(trunk.conv1, trunk.bn1))]
    if len(trunk.features) != 8:
        raise ValueError("unexpected ConvNeXt trunk")
    return [("head", head)] + [
        (f"features{i}" if i else "input", trunk.features[i]) for i in range(7, -1, -1)
    ]


def rank_agreement(a, b):
    u = rankdata(a.reshape(-1, 16), axis=1, nan_policy="propagate")
    v = rankdata(b.reshape(-1, 16), axis=1, nan_policy="propagate")
    u -= u.mean(axis=1, keepdims=True)
    v -= v.mean(axis=1, keepdims=True)
    weights = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    return np.divide((u * v).sum(axis=1), weights, out=np.full(len(u), np.nan), where=weights > 0)


def run(index, dest, script_sha, amendment):
    cell = CELLS[index]
    code = ROOT / "code" / EXPORT
    receipt = json.loads(pinned(ROOT / "results/train_analysis/ANALYZE_TRAIN_RECEIPT.json", TRAIN_RECEIPT).read_bytes())
    for name, sha in receipt["code_sha256"].items():
        pinned(code / name, sha)
    sys.path[:0] = [str(code / "isic"), str(code / "src")]
    from isic2017 import adapter, analysis, cache, infer, train
    from isic2017.common import hash_ids
    from steps import fit

    cfg = fit.load_all(str(pinned(code / "isic/configs/isic2017.yaml", CONFIG)),
                       str(pinned(code / "isic/configs/isic2017_run.yaml", RUNTIME)))
    cache_root = ROOT / "cache"
    train_input = receipt["train_inputs"]
    # The cache verification covers the already admitted training canvases only.
    cache_id = cache.verify_cache(cache_root, "train")
    if cache_id["receipt_sha256"] != train_input["receipt_sha256"]:
        raise ValueError("training canvas cache differs")
    roles = [f"role_f{k}" for k in range(5)]
    frame = pd.read_parquet(pinned(cache_root / "train_index.parquet", train_input["members"]["train_index.parquet"]),
                            columns=["image_id", "group_id", "split", *roles])
    if not frame["split"].eq("train").all() or hash_ids(frame["image_id"]) != receipt["train_ordered_id_sha256"]:
        raise ValueError("unexpected training cohort")
    n = len(frame)
    groups = frame["group_id"].astype(str).to_numpy()
    bs = analysis.bootstrap(groups, receipt["settings"])
    lesions = np.load(pinned(cache_root / "train_lesion_cov64.npy",
                             train_input["members"]["train_lesion_cov64.npy"]), mmap_mode="r")
    cov = analysis.block_mean(lesions, 4)
    npy = cache_root / "train_canvas_512.npy"
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("cascade needs a GPU")
    torch.set_num_threads(int(cfg["_run"]["torch_threads"]))
    rng_seed = int(cfg["_run"]["randomization_seed"])
    flag = train.RequeueFlag().install()
    no_labels = np.zeros((n, len(adapter.HEADS)), dtype=np.float32)
    reports = {}
    methods = ("gradcam", "exact-grid") if cell.endswith("_grid") else ("gradcam",)
    mk = {"gradcam": "gradcam_heldout.npy", "exact-grid": "grid_contrib_heldout.npy"}
    metrics = ("mass-share", "pointing", "rank-correlation")
    allowed = np.zeros(n, dtype=bool)
    pins = receipt["fold_complete_receipts_sha256"][cell]
    if len(pins) != 5:
        raise ValueError("unexpected admitted folds")
    for fold, sha in enumerate(pins):
        print("PH-8 fold admitted", flush=True)
        folder = ROOT / "artifacts" / cell / f"fold{fold}"
        stage = json.loads(pinned(folder / "stage_complete.json", sha).read_bytes())
        if stage["schema"] != "isic2017.stage/1" or stage["stage"] != "complete":
            raise ValueError("unexpected fold record")
        for name in fit.CODE_FILES:
            pinned(code / name, stage["identity"]["code_sha256"][name])
        members = stage["members"]

        def array(name):
            return np.load(pinned(folder / name, members[name]), allow_pickle=False)

        archived_rows = array("rand_rows.npy")
        trained_rows = array("gradcam_rows.npy")
        held = frame[roles[fold]].eq("heldout").to_numpy()
        if not np.array_equal(np.sort(trained_rows), np.flatnonzero(held)):
            raise ValueError("trained attribution row list differs")
        if (any(int(row) < 0 or int(row) >= n for row in archived_rows)
                or not held[archived_rows].all() or len(set(archived_rows.tolist())) != len(archived_rows)):
            raise ValueError("archived randomisation cohort differs")
        allowed[archived_rows] = True
        if not len(archived_rows):
            continue
        positions = {int(row): i for i, row in enumerate(trained_rows)}
        pos = [positions[int(row)] for row in archived_rows]
        trained = {method: array(mk[method])[pos] for method in methods}
        trained["gradcam"] = analysis.block_mean(trained["gradcam"], 4)
        ck = infer.ckpt_file(cfg, cell, str(fold))
        pinned(ck, members[str(ck)])
        train.set_determinism(int(cfg["classifier"]["seed"]))
        model, digest = infer.load_model(cfg, cell, str(fold), device)
        if digest != members[str(ck)]:
            raise ValueError("loaded fold checkpoint differs")
        torch.manual_seed(rng_seed)
        for name, module in cascade(model.cell):
            train.reinit_(module)
            model.eval()
            cam, grid, rows = train.attribution_maps(model, archived_rows, npy, no_labels, cfg["imaging"],
                                                      cfg["_run"], device, int(cfg["_run"]["gradcam_batch"]), flag)
            if not np.array_equal(rows, archived_rows):
                raise ValueError("randomised maps differ from archived cohort order")
            arrays = {"gradcam": analysis.block_mean(cam, 4), "exact-grid": grid}
            for method in methods:
                key = name, method
                if key not in reports:
                    reports[key] = {metric: np.full(n, np.nan) for metric in metrics}
                m = arrays[method]
                estimate = {
                    "mass-share": analysis.mass_share(m, cov[rows]),
                    "pointing": analysis.pointing(m, cov[rows]),
                    "rank-correlation": rank_agreement(trained[method], m),
                }
                for metric, value in estimate.items():
                    reports[key][metric][rows] = value
        del model
    if not allowed.any():
        raise ValueError("no rows in the admitted randomisation cohort")
    results = {}
    for (stage, method), measures in reports.items():
        results.setdefault(stage, {})[method] = {
            metric: analysis._gw_ne(bs, vector, allowed) for metric, vector in measures.items()
        }
    doc = {"schema": "pixtra.r1.isic_cascade/1", "cell": cell, "scope": "saved heldout randomisation cohort unchanged",
           "analysis_receipt_sha256": TRAIN_RECEIPT, "fold_receipts_sha256": pins, "runner_sha256": script_sha,
           "amendment_sha256": amendment, "stages": results, "cohort_n": int(allowed.sum())}
    with (dest / f"{cell}_CASCADE.json").open("x", encoding="ascii", newline="\n") as file:
        json.dump(doc, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    try:
        run(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    except Exception as e:
        print("PH-8 STOP: " + type(e).__name__, file=sys.stderr)
        sys.exit(1)
    print("PH-8 cascade cell OK")
