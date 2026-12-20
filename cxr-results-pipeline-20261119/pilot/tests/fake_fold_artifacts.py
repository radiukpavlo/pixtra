#!/usr/bin/env python3
"""Synthetic integration control: fake per-fold GPU outputs so steps 5-7 can be dry-run without a GPU.

Writes into a SEPARATE run directory (config `pilot01_fake`), never into pilot01. The fake A matrix is random
noise plus a linear image of the reference B, so every downstream code path is exercised; its numbers mean
nothing and are never reported.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/tests/fake_fold_artifacts.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cxr_pilot.common import load_config, write_json  # noqa: E402

REAL = load_config()
cfg_path = Path(__file__).resolve().parents[1] / "configs" / "pilot01_fake.yaml"
raw = yaml.safe_load(open(REAL["_config_path"], encoding="utf-8"))
raw["run_id"] = "pilot01_fake"
raw["paths"]["artifacts"] = "/workspace/artifacts/pilot01_fake"
raw["paths"]["results"] = "/workspace/pilot/results/pilot01_fake"
raw["semtra"]["n_boot_stability"] = 50
raw["evaluation"]["n_boot"] = 200
raw["transition"]["mlp"]["seeds"] = [0, 1]
cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
cfg = load_config(cfg_path)
art = Path(cfg["paths"]["artifacts"]); art.mkdir(parents=True, exist_ok=True)
shutil.copytree(Path(REAL["paths"]["artifacts"]) / "cohort", art / "cohort", dirs_exist_ok=True)
coh = pd.read_parquet(art / "cohort" / "Y_cohort_padchest_gr_train.parquet")
B = pd.read_parquet(art / "cohort" / "B_padchest_gr_train.parquet")
vals = np.nan_to_num(B[[c for c in B.columns if c.endswith("__value")]].to_numpy(dtype=np.float64))
rng = np.random.default_rng(0)
n = len(coh)
for f in range(cfg["folds"]["n_outer"]):
    fd = art / f"fold{f}"; fd.mkdir(exist_ok=True)
    W = rng.normal(size=(vals.shape[1], 2048)) * 3
    A = np.maximum(rng.normal(size=(n, 2048)) + vals @ W * 0.2, 0).astype(np.float32)
    y = coh["Y_pcgr_core"].to_numpy()
    p = 1 / (1 + np.exp(-(3 * (y - 0.5) + rng.normal(size=n))))
    heads = 17
    P = np.tile(p[:, None], (1, heads))
    np.save(fd / "A.npy", A); np.save(fd / "rows.npy", np.arange(n)); np.save(fd / "probs.npy", P)
    np.save(fd / "logits.npy", np.log(P / (1 - P)))
    write_json(fd / "calibration.json", {"t_model": 0.5, "temperatures": {}})
    h = np.flatnonzero(coh[f"role_f{f}"].to_numpy() == "heldout")
    np.save(fd / "gradcam_heldout.npy", rng.random((len(h), 16, 16)).astype(np.float32)); np.save(fd / "gradcam_rows.npy", h)
print("fake artifacts written:", art)
