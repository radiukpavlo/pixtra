#!/usr/bin/env python3
"""Step 4 (CPU): cross-fitted held-out performance of the base classifier (SPECIFICATION.md 8.1, 13.2 base prediction).

Pools each fold's calibrated held-out probabilities; reports every head's AUROC and AP, and for the audited core head
Brier score, equal-mass ECE, calibration intercept/slope (evaluation-only) and the operating point at t_model.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s04_predictive.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import evaluate as EV  # noqa: E402
from cxr_pilot.common import ensure_dirs, get_logger, load_config, read_json, sha256_file, write_json, write_manifest  # noqa: E402


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    log = get_logger("s04", p["artifacts"] / "s04.log")
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    heads = read_json(p["artifacts"] / "cohort" / "heads.json")["heads"]
    K = cfg["folds"]["n_outer"]
    P = np.full((len(coh), len(heads)), np.nan)
    dm = np.full(len(coh), -1)
    fold_rows = []
    for f in range(K):
        fd = p["artifacts"] / f"fold{f}"
        pr = np.load(fd / "probs.npy")
        cal = read_json(fd / "calibration.json")
        td = read_json(fd / "train_done.json")
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        P[h] = pr[h]
        dm[h] = (pr[h, 0] >= cal["t_model"]).astype(int)
        y = coh.loc[h, "Y_pcgr_core"].to_numpy()
        fold_rows.append({"fold": f, "t_model": cal["t_model"], "best_epoch": td["best_epoch"],
                          "epochs_run": td["epoch"], "select_best_ap": td["best"],
                          "heldout_core_auroc": EV.auroc(y, pr[h, 0]), "heldout_core_ap": EV.average_precision(y, pr[h, 0]),
                          "heldout_n": int(h.sum()), "heldout_pos": int(y.sum()),
                          "temperature_core": cal["temperatures"].get("Y_pcgr_core")})
    groups = coh["patient_id"].to_numpy()
    bs = EV.PatientBootstrap(groups, cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"] + 3)
    allr = np.ones(len(coh), dtype=bool)
    heads_out = {}
    for j, hname in enumerate(heads):
        y = coh[hname].to_numpy().astype(float)
        s = P[:, j]
        rep = EV.boot_stat(bs, allr, lambda ix: EV.auroc(y[ix], s[ix]))
        heads_out[hname] = {"prevalence": float(y.mean()), "n_pos": int(y.sum()), "auroc": EV.auroc(y, s),
                            "auroc_ci": list(EV.ci(rep)[:2]), "ap": EV.average_precision(y, s)}
    y = coh["Y_pcgr_core"].to_numpy().astype(float)
    s = P[:, 0]
    tp = int(((dm == 1) & (y == 1)).sum()); fp = int(((dm == 1) & (y == 0)).sum())
    fn = int(((dm == 0) & (y == 1)).sum()); tn = int(((dm == 0) & (y == 0)).sum())
    core = {"brier": float(np.mean((s - y) ** 2)), "brier_prevalence": float(np.mean((y.mean() - y) ** 2)),
            "ece_equal_mass": EV.ece_equal_mass(y, s)[0], "ece_bins": EV.ece_equal_mass(y, s)[1],
            "calibration_intercept_slope": EV.calibration_slope_intercept(y, s),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "ppv": tp / (tp + fp) if tp + fp else None, "npv": tn / (tn + fn) if tn + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn), "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
            "d_model_positive_share": float((dm == 1).mean())}
    strata = {}
    for proj in ("PA", "AP", "AP_HORIZONTAL", "UNKNOWN"):
        m = coh["projection"].to_numpy() == proj
        strata[proj] = {"n": int(m.sum()), "n_pos": int(y[m].sum()),
                        "auroc": EV.auroc(y[m], s[m]) if 0 < y[m].sum() < m.sum() else None}
    # confounder audit (SPECIFICATION.md 13.4): does the core head respond to support devices?
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    dev = B["support_devices_any__value"].to_numpy()
    obs = np.isfinite(dev)
    conf = {"n_device_observed": int(obs.sum()), "n_device_present": int(np.nansum(dev))}
    neg = obs & (y == 0)
    conf["auroc_pcore_for_devices_among_core_negative"] = EV.auroc(dev[neg], s[neg])
    rep = EV.boot_stat(bs, neg, lambda ix: EV.auroc(dev[ix], s[ix]))
    conf["auroc_pcore_for_devices_among_core_negative_ci"] = list(EV.ci(rep)[:2])
    conf["n_core_negative_with_device"] = int((neg & (dev == 1)).sum())
    for lab, msk in (("device_present", obs & (dev == 1)), ("device_absent", obs & (dev == 0))):
        conf[f"core_auroc_{lab}"] = EV.auroc(y[msk], s[msk]) if 0 < y[msk].sum() < msk.sum() else None
        conf[f"core_prevalence_{lab}"] = float(y[msk].mean()) if msk.any() else None
        conf[f"d_model_positive_share_{lab}_core_negative"] = float((dm[msk & (y == 0)] == 1).mean()) if (msk & (y == 0)).any() else None
    # stricter contrast: core-negative ABNORMAL studies only; the positive inventory is complete, so a device that is
    # not reported is absent (inventory definition, as for Y); this removes the normal-study contrast
    abn = (~coh["is_normal_study"].to_numpy()) & (y == 0)
    dev_inv = (dev == 1).astype(float)
    conf["abnormal_core_negative_n"] = int(abn.sum()); conf["abnormal_core_negative_with_device"] = int(dev_inv[abn].sum())
    conf["auroc_pcore_for_devices_abnormal_core_negative"] = EV.auroc(dev_inv[abn], s[abn])
    rep = EV.boot_stat(bs, abn, lambda ix: EV.auroc(dev_inv[ix], s[ix]))
    conf["auroc_pcore_for_devices_abnormal_core_negative_ci"] = list(EV.ci(rep)[:2])
    for lab, v in (("with_device", 1.0), ("without_device", 0.0)):
        msk = abn & (dev_inv == v)
        conf[f"d_model_false_positive_share_abnormal_{lab}"] = float((dm[msk] == 1).mean())
    res = {"folds": fold_rows, "confounder_audit_support_devices": conf, "heads": heads_out, "core_operating_point": core, "core_by_projection": strata,
           "note": "cross-fitted held-out predictions; each fold's classifier, temperature and t_model were fitted without its held-out patients"}
    write_json(p["results"] / "predictive_metrics.json", res)
    log.info("core AUROC %.4f (%s), AP %.4f", heads_out["Y_pcgr_core"]["auroc"], heads_out["Y_pcgr_core"]["auroc_ci"],
             heads_out["Y_pcgr_core"]["ap"])
    write_manifest(p["artifacts"] / "MANIFEST.s04.json", cfg, "s04_predictive", inputs={},
                   outputs={"predictive_metrics.json": sha256_file(p["results"] / "predictive_metrics.json")})


if __name__ == "__main__":
    main()
