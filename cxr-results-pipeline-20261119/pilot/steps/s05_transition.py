#!/usr/bin/env python3
"""Step 5 (CPU): per-fold transition fits (mean, pseudoinverse, masked ridge, MLP), Boolean calibrators, and the
cross-fitted reconstruction evaluation with patient-cluster bootstrap (SPECIFICATION.md 3.3, 9.1-9.6, 13.1-13.3).

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s05_transition.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import evaluate as EV, semantics as S, transition as TR  # noqa: E402
from cxr_pilot.common import (ensure_dirs, get_logger, load_config, read_json, sha256_file, write_json,  # noqa: E402
                              write_manifest)

PRIMARY = {"union_area": ["box_union_fraction"], "centroid": ["box_centroid_x", "box_centroid_y"],
           "bands": ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]}
CORE_SUBSET = ["box_union_fraction", "box_centroid_x", "box_centroid_y", "box_band_top_fraction",
               "box_band_middle_fraction", "box_band_bottom_fraction", "core_left", "core_right", "opacity_core"]


def numeric_projection(B: pd.DataFrame, reg: dict) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    feats = [f for f in reg["features"] if f.get("transition_role") in ("candidate", "candidate_secondary")]
    names = [f["name"] for f in feats]
    V = np.stack([B[f"{n}__value"].to_numpy(dtype=np.float64) for n in names], axis=1)
    M = np.stack([(B[f"{n}__state"] == "OBSERVED").to_numpy() for n in names], axis=1)
    if np.isnan(V[M]).any() or np.isfinite(V[~M]).any():
        raise RuntimeError("value/state contract violated")
    is_bool = np.asarray([f["dtype"] == "bool" for f in feats])
    return names, V, M, is_bool


def fit_logistic_calibrator(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """sigmoid(a*score + b) with a >= 0, maximum likelihood on the select rows (SPECIFICATION.md 9.5)."""
    from scipy.optimize import minimize

    def nll(t):
        eta = np.exp(t[0]) * score + t[1]
        return float(np.mean(np.logaddexp(0, eta) - y * eta))
    if len(np.unique(y)) < 2:
        return 0.0, float(np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6)))
    res = minimize(nll, np.array([np.log(4.0), 0.0]), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10})
    return float(np.exp(res.x[0])), float(res.x[1])


def run_fold(f, cfg, coh, names, V, M, is_bool, log, out) -> dict:
    tcfg = cfg["transition"]
    fold_dir = Path(cfg["paths"]["artifacts"]) / f"fold{f}"
    A = np.load(fold_dir / "A.npy").astype(np.float64)
    rows = np.load(fold_dir / "rows.npy")
    if not np.array_equal(rows, np.arange(len(coh))):
        raise RuntimeError("A rows are not aligned with the cohort table")
    role = coh[f"role_f{f}"].to_numpy()
    fit = role == "fit"
    groups = coh["patient_id"].to_numpy()
    t0 = time.time()
    rf = TR.fit_ridge_nested(A[fit], V[fit], M[fit], groups[fit], is_bool, tcfg["lambda_grid"], tcfg["n_inner"],
                             tcfg["min_observed_fit_rows"], tcfg["pca_variance"], tcfg["pca_cap"],
                             f"pilot01-inner|{f}|", A_all=A)
    t_ridge = time.time() - t0
    P_ridge = rf.predict(A)
    mean = TR.fit_mean(V[fit], M[fit])
    P_mean = np.tile(mean, (len(coh), 1)); P_mean[:, ~rf.fitted] = np.nan
    t0 = time.time()
    pinv_pred = TR.fit_pinv_all(A[fit], V[fit], M[fit], rf.prep.keep, rf.fitted)
    P_pinv = pinv_pred(A)
    t_pinv = time.time() - t0
    # nonlinear comparator on the same Z, rows, masks (hyper-parameters on the inner folds, seed 0)
    t0 = time.time()
    m = tcfg["mlp"]
    fold_lab = rf.extra["inner_fold_labels"]
    Afit, Vfit, Mfit = A[fit], V[fit], M[fit]
    inner = []
    for q in range(tcfg["n_inner"]):
        tr, va = fold_lab != q, fold_lab == q
        prep = TR.fit_latent(Afit[tr], tcfg["pca_variance"], tcfg["pca_cap"])
        tp = TR.fit_targets(Vfit[tr], Mfit[tr], is_bool)
        inner.append((prep.transform(Afit[tr]), np.where(Mfit[tr], tp.fwd(np.nan_to_num(Vfit[tr])), np.nan)[:, rf.fitted],
                      Mfit[tr][:, rf.fitted], prep.transform(Afit[va]),
                      np.where(Mfit[va], tp.fwd(np.nan_to_num(Vfit[va])), np.nan)[:, rf.fitted], Mfit[va][:, rf.fitted]))
    best_cfg, best_loss, best_epochs = None, np.inf, None
    for lr in m["lr"]:
        for wd in m["weight_decay"]:
            losses, eps = [], []
            for Ztr, Ytr, Mtr, Zva, Yva, Mva in inner:
                _, vloss, ep = TR.fit_mlp(Ztr, Ytr, Mtr, Zva, Yva, Mva, lr, wd, 0, m["max_epochs"], m["patience"],
                                          m["batch"], hidden=tuple(m["hidden"]), dropout=m["dropout"])
                losses.append(vloss); eps.append(ep)
            if np.mean(losses) < best_loss:
                best_cfg, best_loss, best_epochs = (lr, wd), float(np.mean(losses)), int(round(np.mean(eps)))
    Z = rf.prep.transform(A)
    Yfit = np.where(Mfit, rf.tprep.fwd(np.nan_to_num(Vfit)), np.nan)
    preds = []
    for seed in m["seeds"]:
        pr, _, _ = TR.fit_mlp(Z[fit], Yfit[:, rf.fitted], Mfit[:, rf.fitted], None, None, None, best_cfg[0],
                              best_cfg[1], seed, m["max_epochs"], m["patience"], m["batch"],
                              fixed_epochs=max(best_epochs, 1), hidden=tuple(m["hidden"]), dropout=m["dropout"])
        preds.append(pr(Z))
    P_mlp = np.full_like(P_ridge, np.nan)
    Ymlp = np.mean(preds, axis=0)
    full = np.zeros((len(coh), len(names))); full[:, rf.fitted] = Ymlp
    P_mlp[:, rf.fitted] = rf.tprep.inv(full)[:, rf.fitted]
    P_mlp_seeds = np.stack(preds)            # standardised units, fitted targets only
    t_mlp = time.time() - t0
    # Boolean calibrators on `select` (raw ridge score -> probability)
    sel = role == "select"
    calib = {}
    for j in np.flatnonzero(is_bool & rf.fitted):
        o = sel & M[:, j]
        if o.sum() >= 5:
            a, b = fit_logistic_calibrator(P_ridge[o, j], V[o, j])
            calib[names[j]] = {"a": a, "b": b, "n_select": int(o.sum()), "n_select_pos": int(V[o, j].sum())}
    T, c0 = rf.operator()
    np.save(out / "P_ridge.npy", P_ridge); np.save(out / "P_mean.npy", P_mean); np.save(out / "P_pinv.npy", P_pinv)
    np.save(out / "P_mlp.npy", P_mlp); np.save(out / "P_mlp_seeds_std.npy", P_mlp_seeds)
    np.save(out / "oof_fit.npy", rf.oof); np.save(out / "inner_all.npy", rf.inner_oof_all)
    np.save(out / "T_operator.npy", T); np.save(out / "T_intercept.npy", c0)
    info = {"fold": f, "rank": rf.prep.rank, "explained_variance": rf.prep.explained, "k_retained": int(rf.prep.keep.size),
            "lambda": dict(zip(names, rf.lam.tolist())), "fitted": dict(zip(names, rf.fitted.tolist())),
            "salience_l2": dict(zip(names, np.linalg.norm(np.nan_to_num(rf.W), axis=0).tolist())),
            "inner_fold_mae": {n: rf.fold_mae[:, j].tolist() for j, n in enumerate(names)},
            "inner_fold_mae_mean": {n: rf.fold_mae_mean[:, j].tolist() for j, n in enumerate(names)},
            "mlp_config": {"lr": best_cfg[0], "weight_decay": best_cfg[1], "epochs": best_epochs,
                           "inner_val_loss": best_loss},
            "calibrators": calib, "seconds": {"ridge_nested": t_ridge, "pinv": t_pinv, "mlp": t_mlp},
            "n_fit": int(fit.sum())}
    write_json(out / "transition_info.json", info)
    log.info("fold %d: rank %d (%.3f var), ridge %.1fs, pinv %.1fs, mlp %.1fs (lr %g wd %g ep %d)", f, rf.prep.rank,
             rf.prep.explained, t_ridge, t_pinv, t_mlp, best_cfg[0], best_cfg[1], best_epochs)
    return info


def assemble_oof(cfg, coh, key: str) -> np.ndarray:
    k = cfg["folds"]["n_outer"]
    out = None
    for f in range(k):
        P = np.load(Path(cfg["paths"]["artifacts"]) / f"fold{f}" / "transition" / f"{key}.npy")
        if out is None:
            out = np.full_like(P, np.nan)
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        out[h] = P[h]
    return out


def evaluate_all(cfg, coh, names, V, M, is_bool, infos, log) -> dict:
    ev = cfg["evaluation"]
    groups = coh["patient_id"].to_numpy()
    bs = EV.PatientBootstrap(groups, ev["n_boot"], ev["boot_seed"])
    P = {m: assemble_oof(cfg, coh, f"P_{m}") for m in ("ridge", "mean", "pinv", "mlp")}
    fold_of = np.full(len(coh), -1)
    for f in range(cfg["folds"]["n_outer"]):
        fold_of[coh[f"role_f{f}"].to_numpy() == "heldout"] = f
    # training SD per fold for normalised errors (fit rows of that fold)
    sd = np.full((cfg["folds"]["n_outer"], len(names)), np.nan)
    for f in range(cfg["folds"]["n_outer"]):
        fit = coh[f"role_f{f}"].to_numpy() == "fit"
        for j in range(len(names)):
            v = V[fit & M[:, j], j]
            sd[f, j] = v.std(ddof=1) if v.size > 1 else np.nan
    # calibrated probabilities (per fold calibrators applied to that fold's held-out rows)
    Pcal = np.full_like(P["ridge"], np.nan)
    for f, inf in enumerate(infos):
        h = fold_of == f
        for n, cb in inf["calibrators"].items():
            j = names.index(n)
            Pcal[h, j] = 1.0 / (1.0 + np.exp(-np.clip(cb["a"] * P["ridge"][h, j] + cb["b"], -50, 50)))
    per = []
    reps_rho = {}
    for j, n in enumerate(names):
        obs = M[:, j] & (fold_of >= 0) & np.isfinite(P["ridge"][:, j])
        row = {"feature": n, "is_bool": bool(is_bool[j]), "n_obs": int(obs.sum()),
               "n_patients": int(len(np.unique(groups[obs]))),
               "fitted_all_folds": all(inf["fitted"][n] for inf in infos)}
        if obs.sum() < 10 or not row["fitted_all_folds"]:
            row["status"] = "NE_INSUFFICIENT_OBSERVED_ROWS" if obs.sum() < 10 else "NE_NOT_FITTED_IN_EVERY_FOLD"
            per.append(row); continue
        y = V[:, j]
        errs = {}
        for mth in ("ridge", "mean", "pinv", "mlp"):
            e = np.abs(np.nan_to_num(P[mth][:, j]) - np.nan_to_num(y))
            pt, rp = bs.pw_mean(e, obs)
            lo, hi, nv = EV.ci(rp)
            row[f"mae_{mth}"], row[f"mae_{mth}_ci"] = pt, [lo, hi]
            errs[mth] = (e, rp)
            s = sd[np.clip(fold_of, 0, None), j]
            en = e / np.where(s > 0, s, np.nan)
            ptn, _ = bs.pw_mean(np.nan_to_num(en), obs & np.isfinite(en))
            row[f"nmae_{mth}"] = ptn
            sq = (np.nan_to_num(P[mth][:, j]) - np.nan_to_num(y)) ** 2
            row[f"rmse_{mth}"] = float(np.sqrt(bs.pw_mean(sq, obs)[0]))
        rho_pt = 1.0 - row["mae_ridge"] / row["mae_mean"] if row["mae_mean"] > 0 else np.nan
        rho_rep = 1.0 - errs["ridge"][1] / errs["mean"][1]
        reps_rho[n] = rho_rep
        lo, hi, nv = EV.ci(rho_rep)
        row.update(rho_ridge_vs_mean=rho_pt, rho_ci=[lo, hi], rho_valid_reps=nv,
                   p_ridge_vs_mean=EV.boot_pvalue(errs["mean"][1] - errs["ridge"][1]))
        dmlp = errs["mlp"][1] - errs["ridge"][1]
        row.update(diff_mlp_minus_ridge=row["mae_mlp"] - row["mae_ridge"], diff_mlp_minus_ridge_ci=list(EV.ci(dmlp)[:2]),
                   p_ridge_vs_mlp=EV.boot_pvalue(dmlp))
        yo, so = y[obs], P["ridge"][obs, j]
        row["pearson"] = float(np.corrcoef(yo, so)[0, 1]) if np.std(yo) > 0 and np.std(so) > 0 else np.nan
        from scipy.stats import spearmanr
        row["spearman"] = float(spearmanr(yo, so).statistic) if np.std(yo) > 0 else np.nan
        row["bias_ridge"] = float(np.mean(so - yo))
        row["median_ae_ridge"] = float(np.median(np.abs(so - yo)))
        if not is_bool[j]:
            d = so - yo
            row["bland_altman"] = {"bias": float(d.mean()), "loa": [float(d.mean() - 1.96 * d.std(ddof=1)),
                                                                    float(d.mean() + 1.96 * d.std(ddof=1))]}
            row["out_of_domain_share"] = float(np.mean((so < -1e-9) | (so > 1 + 1e-9))) if n.startswith(("box_", "mask_")) and "count" not in n and n != "box_n" else None
        if is_bool[j] and 0 < yo.sum() < len(yo):
            row["auroc"] = EV.auroc(yo, so)
            rep = EV.boot_stat(bs, obs, lambda idx: EV.auroc(y[idx], P["ridge"][idx, j]), n_boot=ev["n_boot"])
            row["auroc_ci"] = list(EV.ci(rep)[:2])
            row["ap"] = EV.average_precision(yo, so)
            row["prevalence"] = float(yo.mean())
            row["brier_raw"] = float(np.mean((so - yo) ** 2))
            row["brier_prevalence"] = float(np.mean((yo.mean() - yo) ** 2))
            pc = Pcal[obs, j]
            if np.isfinite(pc).all():
                row["brier_calibrated"] = float(np.mean((pc - yo) ** 2))
                row["ece_calibrated"], row["ece_bins"] = EV.ece_equal_mass(yo, pc)
            row["auroc_mlp"] = EV.auroc(yo, P["mlp"][obs, j])
            row["auroc_pinv"] = EV.auroc(yo, P["pinv"][obs, j])
        row["status"] = "ESTIMATED"
        per.append(row)
    # primary aggregate rho (families first) with the same patient draws
    fam_pt, fam_rep = {}, {}
    for fam, tg in PRIMARY.items():
        ok = [t for t in tg if t in reps_rho]
        if ok:
            fam_pt[fam] = float(np.mean([next(r for r in per if r["feature"] == t)["rho_ridge_vs_mean"] for t in ok]))
            fam_rep[fam] = np.nanmean(np.stack([reps_rho[t] for t in ok]), axis=0)
    primary = {"families": {}, "estimable_families": list(fam_pt)}
    if len(fam_pt) >= 2:
        rho_pt = float(np.mean(list(fam_pt.values())))
        rho_rep = np.nanmean(np.stack(list(fam_rep.values())), axis=0)
        lo, hi, nv = EV.ci(rho_rep)
        primary.update(rho=rho_pt, rho_ci=[lo, hi], valid_reps=nv, smallest_effect=ev["smallest_effect"],
                       success_lower_bound_gt_sesoi=bool(np.isfinite(lo) and lo > ev["smallest_effect"]),
                       superiority_lower_bound_gt_0=bool(np.isfinite(lo) and lo > 0))
    for fam in fam_pt:
        lo, hi, nv = EV.ci(fam_rep[fam])
        primary["families"][fam] = {"rho": fam_pt[fam], "ci": [lo, hi]}
    # multiplicity: BH within families F1 (ridge vs mean) and F2 (ridge vs MLP)
    est = [r for r in per if r.get("status") == "ESTIMATED"]
    for key, fam in (("p_ridge_vs_mean", "bh_F1"), ("p_ridge_vs_mlp", "bh_F2")):
        rej = EV.benjamini_hochberg(np.asarray([r[key] for r in est]))
        for r, z in zip(est, rej):
            r[fam] = bool(z)
    # frozen linearity criterion (SPECIFICATION.md 9.4): pooled masked MAE in standardised units per outer fold
    crit = []
    for f in range(cfg["folds"]["n_outer"]):
        h = fold_of == f
        num_r = num_m = cnt = 0.0
        for j, n in enumerate(names):
            o = h & M[:, j] & np.isfinite(P["ridge"][:, j]) & np.isfinite(P["mlp"][:, j])
            if not o.any():
                continue
            s = 1.0 if is_bool[j] else sd[f, j]
            if not np.isfinite(s) or s <= 0:
                continue
            num_r += np.abs(P["ridge"][o, j] - V[o, j]).sum() / s
            num_m += np.abs(P["mlp"][o, j] - V[o, j]).sum() / s
            cnt += o.sum()
        crit.append({"fold": f, "pooled_mae_ridge": num_r / cnt, "pooled_mae_mlp": num_m / cnt,
                     "relative_reduction_mlp": 1 - num_m / num_r})
    n_better = sum(c["relative_reduction_mlp"] >= 0.02 for c in crit)
    core_degrade = [r["feature"] for r in est if r["feature"] in CORE_SUBSET and np.isfinite(r["diff_mlp_minus_ridge_ci"][1])
                    and r["diff_mlp_minus_ridge_ci"][1] > 0 and r["diff_mlp_minus_ridge_ci"][0] > 0]
    linearity = {"per_fold": crit, "folds_with_ge_2pct_reduction": n_better,
                 "core_targets_where_mlp_worse_ci_excludes_0": core_degrade,
                 "mlp_declared_better": bool(n_better >= 4 and not core_degrade)}
    return {"per_feature": per, "primary": primary, "linearity": linearity,
            "n_heldout_rows": int((fold_of >= 0).sum())}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None,
                    help="fit only these folds (as soon as their GPU outputs exist); evaluation needs all folds")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = ensure_dirs(cfg)
    log = get_logger("s05", p["artifacts"] / "s05.log")
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    if B["sample_id"].tolist() != coh["sample_id"].tolist():
        raise RuntimeError("B/Y misaligned")
    reg = S.load_registry(p["registry"])
    names, V, M, is_bool = numeric_projection(B, reg)
    log.info("numeric projection: %d targets", len(names))
    infos = []
    for f in (args.folds if args.folds is not None else range(cfg["folds"]["n_outer"])):
        out = p["artifacts"] / f"fold{f}" / "transition"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "transition_info.json").exists():
            infos.append(read_json(out / "transition_info.json"))
            continue
        infos.append(run_fold(f, cfg, coh, names, V, M, is_bool, log, out))
    if args.folds is not None:
        log.info("fitted folds %s; run without --folds for the cross-fitted evaluation", args.folds)
        return
    res = evaluate_all(cfg, coh, names, V, M, is_bool, infos, log)
    res["fold_info"] = [{k: v for k, v in inf.items() if k in ("fold", "rank", "explained_variance", "k_retained",
                                                                 "mlp_config", "seconds", "n_fit")} for inf in infos]
    res["lambda_by_fold"] = [inf["lambda"] for inf in infos]
    res["targets"] = names
    write_json(p["results"] / "transition_metrics.json", res)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in res["per_feature"]]).to_csv(
        p["results"] / "transition_per_feature.csv", index=False)
    log.info("primary rho: %s", res["primary"])
    log.info("linearity: %s", res["linearity"]["folds_with_ge_2pct_reduction"])
    write_manifest(p["artifacts"] / "MANIFEST.s05.json", cfg, "s05_transition",
                   inputs={f"A_fold{f}": sha256_file(p["artifacts"] / f"fold{f}" / "A.npy") for f in range(cfg["folds"]["n_outer"])},
                   outputs={"transition_metrics.json": sha256_file(p["results"] / "transition_metrics.json")})


if __name__ == "__main__":
    main()
