#!/usr/bin/env python3
"""Step 5b (CPU): optimism of development-stage estimates computed on encoder-training images.

For each fold, compares the transition's inner out-of-fold estimate on the `fit` rows (whose images trained that
fold's classifier; SPECIFICATION.md 9.3 notes that such folds are out of fold only conditional on the encoder) with
the same quantity on the fold's held-out patients; the classifier's own core-head AUROC is compared the same way.
Post hoc analysis motivated by the gap between the reconstruction gate and the held-out result; labelled as such.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s05b_optimism.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import evaluate as EV  # noqa: E402
from cxr_pilot.common import ensure_dirs, get_logger, load_config, write_json  # noqa: E402

TARGETS = ["opacity_core", "cardiomegaly", "pleural_effusion", "support_devices_any", "core_left", "core_right",
           "box_union_fraction", "box_n", "box_span_width", "box_centroid_x", "box_centroid_y",
           "box_band_middle_fraction", "mask_opacity_lung_fraction"]


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    log = get_logger("s05b", p["artifacts"] / "s05b.log")
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    names = json.loads((p["results"] / "transition_metrics.json").read_text(encoding="utf-8"))["targets"]
    reg_bool = {n: bool(np.isin(B[f"{n}__value"].dropna().unique(), [0, 1]).all()) and "fraction" not in n
                and not n.startswith("box_") for n in TARGETS}
    rows = []
    y_core = coh["Y_pcgr_core"].to_numpy()
    for f in range(cfg["folds"]["n_outer"]):
        fd = p["artifacts"] / f"fold{f}"
        role = coh[f"role_f{f}"].to_numpy()
        fit, held = role == "fit", role == "heldout"
        probs = np.load(fd / "probs.npy")[:, 0]
        rows.append({"fold": f, "target": "classifier_core_head", "metric": "AUROC",
                     "fit_rows": EV.auroc(y_core[fit], probs[fit]), "heldout": EV.auroc(y_core[held], probs[held])})
        oof = np.load(fd / "transition" / "oof_fit.npy")
        P = np.load(fd / "transition" / "P_ridge.npy")
        fit_idx = np.flatnonzero(fit)
        for t in TARGETS:
            j = names.index(t)
            v = B[f"{t}__value"].to_numpy()
            obs = np.isfinite(v)
            of, oh = obs[fit_idx] & np.isfinite(oof[:, j]), obs & held & np.isfinite(P[:, j])
            yf, pf = v[fit_idx][of], oof[of, j]
            yh, ph = v[oh], P[oh, j]
            mf = yf.mean()                                   # fit-row mean baseline for both comparisons
            rho_f = 1 - np.mean(np.abs(pf - yf)) / np.mean(np.abs(mf - yf))
            rho_h = 1 - np.mean(np.abs(ph - yh)) / np.mean(np.abs(mf - yh))
            rows.append({"fold": f, "target": t, "metric": "rho_MAE", "fit_rows": float(rho_f), "heldout": float(rho_h)})
            if reg_bool[t]:
                rows.append({"fold": f, "target": t, "metric": "AUROC", "fit_rows": EV.auroc(yf, pf), "heldout": EV.auroc(yh, ph)})
    df = pd.DataFrame(rows)
    summ = (df.groupby(["target", "metric"])[["fit_rows", "heldout"]].median().reset_index())
    summ["gap"] = summ["fit_rows"] - summ["heldout"]
    write_json(p["results"] / "optimism.json", {"per_fold": rows, "median_over_folds": summ.to_dict(orient="records"),
                                                "note": "post hoc; fit rows trained the fold's classifier"})
    log.info("\n%s", summ.to_string())


if __name__ == "__main__":
    main()
