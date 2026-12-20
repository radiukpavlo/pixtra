#!/usr/bin/env python3
"""Step 9 (CPU): supplementary aggregates requested by the internal manuscript review (post hoc; aggregates only).

1. Denominators of the Block-A AUROCs: reconstructed core-union score and the classifier's core probability on the
   same observed rows (positives versus normal or explicitly negated studies) and against Y_pcgr_core on all rows.
2. Per-class coverage of every rulebook (accepted share of model-negative and model-positive decisions).
3. Eligible-only primary aggregate (SPECIFICATION.md 3.3 aggregates over eligible targets) with the same bootstrap.
4. Image-level pointing counts.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s09_review_checks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import evaluate as EV  # noqa: E402
from cxr_pilot.common import ensure_dirs, load_config, read_json, write_json  # noqa: E402


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    tm = read_json(p["results"] / "transition_metrics.json")
    names = tm["targets"]
    K = cfg["folds"]["n_outer"]
    groups = coh["patient_id"].to_numpy()
    bs = EV.PatientBootstrap(groups, cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"])
    P = EV.assemble_oof(cfg, coh, "P_ridge"); Pm = EV.assemble_oof(cfg, coh, "P_mean")
    pc = np.full(len(coh), np.nan); dm = np.full(len(coh), -1)
    for f in range(K):
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        pr = np.load(p["artifacts"] / f"fold{f}" / "probs.npy")[:, 0]
        t = read_json(p["artifacts"] / f"fold{f}" / "calibration.json")["t_model"]
        pc[h] = pr[h]; dm[h] = (pr[h] >= t).astype(int)
    y = coh["Y_pcgr_core"].to_numpy().astype(float)
    oc = B["opacity_core__value"].to_numpy()
    obs = np.isfinite(oc)
    s_tr = P[:, names.index("opacity_core")]
    res = {"denominators": {
        "opacity_core_observed_rows": int(obs.sum()), "positives": int((oc == 1).sum()),
        "negatives_by_tier": B.loc[obs & (oc == 0), "opacity_core__evidence"].value_counts().to_dict(),
        "not_mentioned_rows": int((B["opacity_core__state"] == "NOT_MENTIONED").sum()),
        "transition_auroc_observed_rows": EV.auroc(oc[obs], s_tr[obs]),
        "classifier_auroc_observed_rows": EV.auroc(oc[obs], pc[obs]),
        "transition_score_auroc_vs_Y_all_rows": EV.auroc(y, s_tr),
        "classifier_auroc_vs_Y_all_rows": EV.auroc(y, pc)}}
    for key, s in (("transition_score_auroc_vs_Y_all_rows_ci", s_tr), ("classifier_auroc_observed_rows_ci", pc)):
        rows = np.ones(len(coh), bool) if "all_rows" in key else obs
        tgt = y if "all_rows" in key else oc
        res["denominators"][key] = list(EV.ci(EV.boot_stat(bs, rows, lambda ix: EV.auroc(tgt[ix], s[ix])))[:2])
    # per-class coverage of every rulebook from the cached routes
    books = {}
    for f in range(K):
        rj = read_json(p["artifacts"] / f"fold{f}" / "semtra" / "routes.json")
        for b, (rows, routes, dmh) in rj.items():
            e = books.setdefault(b, {"acc0": 0, "n0": 0, "acc1": 0, "n1": 0, "acc1_contradicted": 0})
            for r, d in zip(routes, dmh):
                a = r["route"] == "EXACT_ACCEPT"
                e[f"n{int(d)}"] += 1
                e[f"acc{int(d)}"] += int(a)
                if a and d == 1 and r.get("accepted_consequent") != 1:
                    e["acc1_contradicted"] += 1
    for b, e in books.items():
        e["coverage_model_negative"] = e["acc0"] / e["n0"]; e["coverage_model_positive"] = e["acc1"] / e["n1"]
    res["per_class_coverage"] = books
    res["constant_negative_fidelity_all_images"] = float((dm == 0).mean())
    # eligible-only primary aggregate: targets eligible (pre-discretisation gate) in every fold
    sm = read_json(p["results"] / "semtra_metrics.json")
    prim = {"union_area": ["box_union_fraction"], "centroid": ["box_centroid_x", "box_centroid_y"],
            "bands": ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]}
    elig = {t: sm["eligibility_summary"][t]["eligible_in_folds"] for fam in prim.values() for t in fam}
    fam_reps, fam_pts = {}, {}
    for fam, tg in prim.items():
        ok = [t for t in tg if elig[t] == K]
        reps, pts = [], []
        for t in ok:
            j = names.index(t)
            o = np.isfinite(B[f"{t}__value"].to_numpy()) & np.isfinite(P[:, j])
            v = B[f"{t}__value"].to_numpy()
            er = np.abs(np.nan_to_num(P[:, j]) - np.nan_to_num(v)); em = np.abs(np.nan_to_num(Pm[:, j]) - np.nan_to_num(v))
            pr_, rr = bs.pw_mean(er, o); pm_, rm = bs.pw_mean(em, o)
            pts.append(1 - pr_ / pm_); reps.append(1 - rr / rm)
        if ok:
            fam_pts[fam] = float(np.mean(pts)); fam_reps[fam] = np.mean(np.stack(reps), axis=0)
    agg = np.mean(np.stack(list(fam_reps.values())), axis=0)
    res["eligible_only_primary"] = {"eligible_in_all_folds": elig, "families": list(fam_pts),
                                    "rho": float(np.mean(list(fam_pts.values()))), "ci": list(EV.ci(agg)[:2]),
                                    "per_family": fam_pts}
    loc = pd.read_parquet(p["artifacts"] / "localization_rows.parquet")
    res["pointing_image_level"] = {"gradcam_argmax_hits": int(loc["hit_gradcam_argmax"].sum()), "n": len(loc),
                                   "transition_centroid_hits": int(loc["hit_transition_centroid"].sum()),
                                   "transition_band_tv_n": int(np.isfinite(loc["tv_bands_transition"]).sum())}
    est = [r for r in tm["per_feature"] if r.get("status") == "ESTIMATED"]
    res["bh_F1"] = {"n_comparisons": len(est),
                    "significant_favouring_ridge": [r["feature"] for r in est if r.get("bh_F1") and r["rho_ridge_vs_mean"] > 0],
                    "significant_favouring_mean": int(sum(1 for r in est if r.get("bh_F1") and r["rho_ridge_vs_mean"] < 0))}
    write_json(p["results"] / "review_checks.json", res)
    print(json.dumps(res, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
