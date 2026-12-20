#!/usr/bin/env python3
"""Step 10 (CPU): controls requested by the manuscript review of 2026-09-30 (post hoc; aggregates only).

1. Geometry baselines on the six primary targets: training median, zero (extent targets only) and unregularised least
   squares in the same fold-local PCA space as the ridge (separates regularisation from dimensionality), next to the
   saved ridge, mean and raw-space pseudoinverse; family aggregates as in the primary estimand.
2. Extent on boxed core positives only (presence versus geometry): MAE of ridge, mean, median and zero, and the
   Spearman correlation of the ridge prediction with the reference.
3. Block-A AUROCs split by the tier of the negatives: normal studies (E2N) versus negated sentences (E2L).
4. Grad-CAM controls on the localisation images: image-centre point and uniform map (pointing, centroid error, band
   distance) and the mean-position point, beside the saved Grad-CAM and transition summaries.
5. Rule accounting for the primary geometry book (original and gate replay): numerators, image-weighted and
   patient-weighted coverage and covered fidelity, each with a patient-cluster interval of the same estimand.

Intervals resample patients after all fold models were fitted; they are conditional on the five fitted bundles.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s10_review_controls.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from cxr_pilot import evaluate as EV, semantics as S, transition as TR  # noqa: E402
from cxr_pilot.cohort import load_release  # noqa: E402
from cxr_pilot.common import ensure_dirs, load_config, read_json, sha256_file, write_json, write_manifest  # noqa: E402

PRIMARY = {"union_area": ["box_union_fraction"], "centroid": ["box_centroid_x", "box_centroid_y"],
           "bands": ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]}
TARGETS = [t for fam in PRIMARY.values() for t in fam]
EXTENT = ["box_union_fraction", "box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]
BANDS = PRIMARY["bands"]


def rel_improvement(bs, v, obs, pred, base):
    """Relative patient-weighted MAE reduction of `pred` over `base` with paired replicates."""
    e1 = np.abs(np.nan_to_num(pred) - np.nan_to_num(v)); e0 = np.abs(np.nan_to_num(base) - np.nan_to_num(v))
    ok = obs & np.isfinite(pred) & np.isfinite(base)
    m1, r1 = bs.pw_mean(e1, ok); m0, r0 = bs.pw_mean(e0, ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = 1 - r1 / r0
    return float(1 - m1 / m0), reps, float(m1), float(m0)


def ci2(reps):
    lo, hi, _ = EV.ci(reps)
    return [lo, hi]


def rule_accounting(cfg, p, coh, groups, sub, book="primary_shared_geometry"):
    K = cfg["folds"]["n_outer"]
    rows_all, acc_all, faith_all, dm_all, out_all, routes_seen = [], [], [], [], [], []
    for f in range(K):
        fp = p["artifacts"] / f"fold{f}" / sub / "routes.json"
        if not fp.exists():
            return None
        rj = read_json(fp)
        if book not in rj:           # empty rulebook in this fold: every held-out image abstains (RULEBOOK_EMPTY)
            sf = read_json(p["artifacts"] / f"fold{f}" / sub / "semtra_fold.json")
            role = coh[f"role_f{f}"].to_numpy()
            rows = np.flatnonzero(role == "heldout").tolist()
            t = sf["t_model"]
            dmh = (np.load(p["artifacts"] / f"fold{f}" / "probs.npy")[rows, 0] >= t).astype(int).tolist()
            routes = [{"route": "RULEBOOK_EMPTY"} for _ in rows]
        else:
            rows, routes, dmh = rj[book]
        for r, d, i in zip(routes, dmh, rows):
            a = r["route"] == "EXACT_ACCEPT"
            routes_seen.append(r["route"])
            rows_all.append(i); acc_all.append(a); dm_all.append(int(d))
            out_all.append(r.get("accepted_consequent") if a else None)
            faith_all.append(a and r.get("accepted_consequent") == d)
    rows = np.asarray(rows_all); acc = np.asarray(acc_all); faith = np.asarray(faith_all); dm = np.asarray(dm_all)
    bs = EV.PatientBootstrap(groups[rows], cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"] + 31)
    c = bs.counts[:, bs.inv].astype(np.float64)          # replicate weight of every row (image-weighted ratios)

    def img_ratio(num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (c @ (num & den).astype(float)) / (c @ den.astype(float))
        return float((num & den).sum() / den.sum()) if den.sum() else np.nan, ci2(reps)

    allr = np.ones(len(rows), dtype=bool)
    res = {"n_images": int(len(rows)), "n_patients": int(len(np.unique(groups[rows]))),
           "accepted": int(acc.sum()), "faithful": int(faith.sum()),
           "accepted_model_negative": int((acc & (dm == 0)).sum()), "accepted_model_positive": int((acc & (dm == 1)).sum()),
           "model_negative": int((dm == 0).sum()), "model_positive": int((dm == 1).sum()),
           "accepted_consequents": {str(k): int(sum(1 for o in out_all if o == k)) for k in (0, 1)},
           "faithful_model_positive": int((faith & (dm == 1)).sum())}
    res["coverage_image"], res["coverage_image_ci"] = img_ratio(acc, allr)
    res["fid_cov_image"], res["fid_cov_image_ci"] = img_ratio(faith, acc)
    res["faithful_coverage_all_image"], res["faithful_coverage_all_image_ci"] = img_ratio(faith, allr)
    pt, rp = bs.pw_mean(acc.astype(float), allr)
    res["coverage_patient"], res["coverage_patient_ci"] = pt, ci2(rp)
    res["images_with_empty_rulebook"] = int(sum(1 for r in routes_seen if r == "RULEBOOK_EMPTY"))
    if acc.any():
        pt, rp = bs.pw_mean(faith.astype(float), acc)
        res["fid_cov_patient"], res["fid_cov_patient_ci"] = pt, ci2(rp)
    return res


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    p = ensure_dirs(cfg)
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    tm = read_json(p["results"] / "transition_metrics.json")
    names = tm["targets"]
    K = cfg["folds"]["n_outer"]
    tcfg = cfg["transition"]
    groups = coh["patient_id"].to_numpy()
    bs = EV.PatientBootstrap(groups, cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"])  # same draws as s05
    P = EV.assemble_oof(cfg, coh, "P_ridge"); Pm = EV.assemble_oof(cfg, coh, "P_mean"); Pp = EV.assemble_oof(cfg, coh, "P_pinv")
    V = {t: B[f"{t}__value"].to_numpy(dtype=np.float64) for t in names}
    O = {t: (B[f"{t}__state"] == "OBSERVED").to_numpy() for t in names}
    y_core = coh["Y_pcgr_core"].to_numpy()
    res = {"note": "post hoc controls (review of 2026-09-30); intervals conditional on the five fitted fold bundles"}

    # ---- 1. geometry baselines: median, zero, same-PCA OLS
    med = {t: np.full(len(coh), np.nan) for t in TARGETS}
    ols = {t: np.full(len(coh), np.nan) for t in TARGETS}
    for f in range(K):
        fd = p["artifacts"] / f"fold{f}"
        A = np.load(fd / "A.npy").astype(np.float64)
        if not np.array_equal(np.load(fd / "rows.npy"), np.arange(len(coh))):
            raise RuntimeError("A rows are not aligned with the cohort table")
        role = coh[f"role_f{f}"].to_numpy()
        fit, h = role == "fit", role == "heldout"
        prep = TR.fit_latent(A[fit], tcfg["pca_variance"], tcfg["pca_cap"])
        Z = prep.transform(A)
        for t in TARGETS:
            fo = fit & O[t]
            med[t][h] = np.median(V[t][fo])
            X = np.c_[Z[fo], np.ones(fo.sum())]
            coef, *_ = np.linalg.lstsq(X, V[t][fo], rcond=None)
            ols[t][h] = np.c_[Z[h], np.ones(h.sum())] @ coef
    geo, fam_reps = {}, {k: {} for k in ("median", "zero", "ols_pca", "pinv_raw")}
    for t in TARGETS:
        j = names.index(t)
        preds = {"ridge": P[:, j], "median": med[t], "ols_pca": ols[t], "pinv_raw": Pp[:, j]}
        if t in EXTENT:
            preds["zero"] = np.zeros(len(coh))
        row = {}
        for k, pr in preds.items():
            imp, reps, m1, m0 = rel_improvement(bs, V[t], O[t], pr, Pm[:, j])
            row[k] = {"mae": m1, "rho_vs_mean": imp, "ci": ci2(reps)}
            if k in fam_reps:
                fam_reps[k][t] = (imp, reps)
        row["mae_mean"] = m0
        # the MAE-optimal constant: is ridge better than the median?
        imp, reps, _, _ = rel_improvement(bs, V[t], O[t], P[:, j], med[t])
        row["ridge_vs_median"] = {"rho": imp, "ci": ci2(reps)}
        geo[t] = row
    agg = {}
    for k, d in fam_reps.items():
        fams = {fam: [t for t in tg if t in d] for fam, tg in PRIMARY.items()}
        fams = {fam: tg for fam, tg in fams.items() if tg}
        pts = [np.mean([d[t][0] for t in tg]) for tg in fams.values()]
        reps = np.mean(np.stack([np.mean(np.stack([d[t][1] for t in tg]), 0) for tg in fams.values()]), 0)
        agg[k] = {"families": list(fams), "rho_vs_mean": float(np.mean(pts)), "ci": ci2(reps)}
    res["geometry_baselines"] = {"per_target": geo, "family_aggregate": agg,
                                 "ridge_lambda_zero_note": "ols_pca is ridge with lambda = 0 in the ridge's PCA design"}

    # ---- 2. extent on boxed core positives only
    pos = (y_core == 1) & O["box_union_fraction"] & (V["box_union_fraction"] > 0)
    ext = {"n_images": int(pos.sum()), "n_patients": int(len(np.unique(groups[pos])))}
    for t in EXTENT:
        j = names.index(t)
        ok = pos & O[t]
        row = {}
        for k, pr in (("ridge", P[:, j]), ("mean", Pm[:, j]), ("median", med[t]), ("zero", np.zeros(len(coh)))):
            e = np.abs(np.nan_to_num(pr) - np.nan_to_num(V[t]))
            m, rp = bs.pw_mean(e, ok & np.isfinite(pr))
            row[f"mae_{k}"] = {"mae": m, "ci": ci2(rp)}
        rho_s = stats.spearmanr(P[ok, j], V[t][ok]).statistic
        rep = EV.boot_stat(bs, ok, lambda ix: stats.spearmanr(P[ix, j], V[t][ix]).statistic)
        row["spearman_ridge"] = {"rho": float(rho_s), "ci": ci2(rep)}
        ext[t] = row
    res["extent_positive_only"] = ext

    # ---- 3. Block-A AUROC by negative tier
    reg = S.load_registry(p["registry"])
    block_a = [f["name"] for f in reg["features"] if f["family"] == "finding_assertion" and f["name"] in names]
    tier = {}
    for n in block_a:
        j = names.index(n)
        y = V[n]; ev = B[f"{n}__evidence"].astype(str).to_numpy()
        posr = O[n] & (y == 1)
        e2n = O[n] & (y == 0) & np.char.startswith(ev.astype("U"), "E2N")
        e2l = O[n] & (y == 0) & np.char.startswith(ev.astype("U"), "E2L")
        row = {"n_pos": int(posr.sum()), "n_neg_E2N": int(e2n.sum()), "n_neg_E2L": int(e2l.sum()),
               "auroc_all": EV.auroc(y[posr | e2n | e2l], P[posr | e2n | e2l, j])}
        for key, neg in (("E2N", e2n), ("E2L", e2l)):
            rows = posr | neg
            row[f"auroc_{key}"] = EV.auroc(y[rows], P[rows, j]) if neg.sum() >= 5 and posr.sum() >= 5 else None
        tier[n] = row
    core = "opacity_core"
    j = names.index(core); y = V[core]; ev = B[f"{core}__evidence"].astype(str).to_numpy().astype("U")
    for key in ("E2N", "E2L"):
        rows = O[core] & ((y == 1) | ((y == 0) & np.char.startswith(ev, key)))
        rep = EV.boot_stat(bs, rows, lambda ix: EV.auroc(y[ix], P[ix, j]))
        tier[core][f"auroc_{key}_ci"] = ci2(rep)
    summ = {}
    for key in ("all", "E2N", "E2L"):
        vals = [r[f"auroc_{key}"] for r in tier.values() if r.get(f"auroc_{key}") is not None and np.isfinite(r[f"auroc_{key}"])]
        summ[key] = {"n_findings": len(vals), "n_ge_075": int(sum(v >= 0.75 for v in vals)),
                     "median": float(np.median(vals)) if vals else None}
    res["block_a_by_negative_tier"] = {"per_finding": tier, "summary": summ}

    # ---- 4. Grad-CAM controls on the localisation images
    loc = pd.read_parquet(p["artifacts"] / "localization_rows.parquet")
    rel = load_release(cfg)
    ct = cfg["cohort"]["core_tokens"]
    rr = loc["row"].to_numpy()
    xs, ys_ = names.index("box_centroid_x"), names.index("box_centroid_y")
    ctrl = {"hit_centre": [], "err_centre": [], "tv_uniform": [], "hit_mean_point": []}
    for r in rr:
        rects = S.core_rectangles(S.core_findings(rel.findings[coh.at[r, "sample_id"]], ct))
        ref = (V["box_centroid_x"][r], V["box_centroid_y"][r])
        refb = np.asarray([V[b][r] for b in BANDS]); refb = refb / refb.sum()
        ctrl["hit_centre"].append(any(q[0] <= 0.5 <= q[2] and q[1] <= 0.5 <= q[3] for q in rects))
        ctrl["err_centre"].append(float(np.hypot(0.5 - ref[0], 0.5 - ref[1])))
        ctrl["tv_uniform"].append(float(0.5 * np.abs(np.full(3, 1 / 3) - refb).sum()))
        mp = (Pm[r, xs], Pm[r, ys_])
        ctrl["hit_mean_point"].append(any(q[0] <= mp[0] <= q[2] and q[1] <= mp[1] <= q[3] for q in rects))
    lg = loc["patient_id"].to_numpy()
    lbs = EV.PatientBootstrap(lg, cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"] + 7)  # same draws as s07
    allr = np.ones(len(loc), dtype=bool)
    gc = {"n_images": int(len(loc)), "n_patients": int(len(np.unique(lg)))}
    cols = {**{k: np.asarray(v, dtype=float) for k, v in ctrl.items()},
            **{k: loc[k].to_numpy(dtype=float) for k in ("hit_gradcam_argmax", "hit_transition_centroid",
                                                          "err_centroid_gradcam", "err_centroid_transition",
                                                          "err_centroid_mean", "tv_bands_gradcam", "tv_bands_transition")}}
    for k, v in cols.items():
        ok = allr & np.isfinite(v)
        pt, rp = lbs.pw_mean(np.nan_to_num(v), ok)
        gc[k] = {"patient_weighted": pt, "ci": ci2(rp), "image_level": float(np.nanmean(v)),
                 "count": int(np.nansum(v)) if k.startswith("hit") else None, "n": int(ok.sum())}
    gc["audit"] = ("core logit (head 0) of the best checkpoint in eval mode; layer-4 map; channel weights = spatial mean "
                   "of the gradient; ReLU of the weighted sum; bilinear upsampling to the 512 canvas; letterbox crop "
                   "(s07.cam_to_native). With a linear head on global average pooling the weights equal head weights / 256, "
                   "so this Grad-CAM equals the classical class-activation map; no implementation fault was found.")
    res["gradcam_controls"] = gc

    # ---- 5. rule accounting, original and gate replay
    rsub = cfg["gate_replay"]["outputs"]["fold_subdir"]
    res["rule_accounting"] = {f"{tag}:{book}": rule_accounting(cfg, p, coh, groups, sub, book)
                              for tag, sub in (("original", "semtra"), ("gate_replay", rsub))
                              for book in ("primary_shared_geometry", "internal_rich")}
    write_json(p["results"] / "review_controls.json", res)
    write_manifest(p["artifacts"] / "MANIFEST.s10.json", cfg, "s10_review_controls", inputs={},
                   outputs={"review_controls.json": sha256_file(p["results"] / "review_controls.json")})
    print({k: v for k, v in res["geometry_baselines"]["family_aggregate"].items()})
    print(res["block_a_by_negative_tier"]["summary"])
    print({k: v for k, v in res["rule_accounting"].items() if v})


if __name__ == "__main__":
    main()
