"""Cross-fitted train analyses of the ISIC new training (PI FINAL 20261120-1655 items 13, 25, 26, 30).

``crossfit_cell_g`` is ``isic2017.analysis.crossfit_cell`` (frozen, unchanged) with the grid size as a parameter: the
grid maps are (n, g, g) instead of (n, 4, 4), and the paired grid-minus-Grad-CAM comparison is made at g x g
(Grad-CAM 16 x 16 block-averaged to g x g, never interpolated). Every statistic is the frozen module's function. With
g = 4 it reproduces ``crossfit_cell`` exactly (tested); with g = None it is the GAP path (used for the CBM's A).

The additions, all out of fold on train and all with the study's group bootstrap (paired draws, no multiplicity
adjustment): deletion and insertion AUC per method and order, with the paired exact-grid minus Grad-CAM difference
(``deletion_summary``); the CBM's concept presence from its concept logits (``concept_summary``); the transition-only
recomputation of a main-study comparator cell (``transition_pooled``) and the contrasts delta rho
(``contrasts``). Exploratory, post hoc.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from isic2017 import analysis as AN
from isic2017 import evaluate as EV
from isic2017.common import atomic_write_bytes

from newtrain import deletion as DL

LABEL = "exploratory, post hoc"


def grid_minus_gradcam_g(grid: np.ndarray, gradcam16: np.ndarray, lesion64: np.ndarray, pattern64: np.ndarray,
                         present: np.ndarray, bs: EV.GroupBootstrap, g: int) -> dict:
    """``analysis.grid_minus_gradcam`` at g x g: paired mass share and pointing on the images with both maps."""
    gcg = AN.block_mean(gradcam16, g)
    have = np.isfinite(grid).all(axis=(-2, -1)) & np.isfinite(gcg).all(axis=(-2, -1))
    return {name: AN._paired(bs, grid, gcg, cov, sel & have)
            for name, (cov, sel, _) in AN.regions(lesion64, pattern64, present, g).items()}


def crossfit_cell_g(cell: str, data: dict, folds: list[dict], st: dict, record_dir: Path, bs: EV.GroupBootstrap,
                    g: int | None, log=None) -> tuple[dict, dict]:
    """``analysis.crossfit_cell`` with grid size ``g`` (None: no grid maps). Same order per fold: the decision record
    is written and hashed BEFORE the transition, decoders and rules."""
    n = len(data["image_ids"])
    B, Y, groups, ids = data["B"], data["Y"], np.asarray(data["groups"]).astype(str), data["image_ids"]
    pred_r = np.full((n, len(AN.TARGETS)), np.nan)
    pred_m, pred_p = pred_r.copy(), pred_r.copy()
    fitted_all = np.ones(len(AN.TARGETS), dtype=bool)
    sds, P_oof, thr = [], np.full((n, 2), np.nan), np.full(n, np.nan)
    book_dec, d_pool, fired_pool = np.full(n, -1), np.full(n, -1), np.full(n, -2)
    cert_pool = np.zeros(n, dtype=bool)
    base_pool = {k: np.full(n, -1) for k in ("cart", "one_r", "majority")}
    gc = np.full((n, 16, 16), np.nan)
    has_grid = folds[0].get("grid") is not None
    if has_grid != (g is not None):
        raise AN.AnalysisStop(f"{cell}: grid size {g} does not match the fold outputs")
    grid = np.full((n, g, g), np.nan) if has_grid else None
    rand_gc = {v: np.full((n, 16, 16), np.nan) for v in folds[0]["rand_gradcam"]}
    rand_grid = ({v: np.full((n, g, g), np.nan) for v in folds[0]["rand_grid"]} if grid is not None else None)
    fold_out = []
    rc = [AN.TIDX[t] for t in AN.RULE_TARGETS]
    pc = [AN.TIDX[t] for t in AN.PRESENCE]
    for k, fd in enumerate(folds):
        role = data["roles"][:, k]
        fit, sel, gate, held = (role == "fit"), (role == "select"), (role == "gate"), (role == "heldout")
        rdir = Path(record_dir) / cell / f"fold{k}"
        rec = AN.decision_record({"cell": cell, "fit": str(k), "variant": "fold"},
                                 fd["calibration"]["temperatures"], fd["calibration"]["t_model"],
                                 {"calibration_json_sha256": fd["calibration_sha256"], "fit_on": "select"},
                                 analysis_decisions_sha256=st["analysis_decisions_sha256"])
        rec_sha = AN.write_decision_record(rdir / "decision_record.json", rec)     # BEFORE any transition or rule
        d_f = AN.decide(fd["logits"][:, 0], rec)
        tf = AN.fit_transition(fd["A"][fit], B[fit], groups[fit], st)
        allp = tf.ridge.predict(fd["A"])
        pred_r[held], pred_m[held] = allp[held], np.broadcast_to(tf.mean, (int(held.sum()), len(AN.TARGETS)))
        pred_p[held] = tf.pinv(fd["A"][held])
        fitted_all &= tf.ridge.fitted
        sds.append(tf.sd0)
        dec = AN.fit_decoders(allp[sel][:, pc], B[sel][:, pc], st)
        feat = allp.copy()
        feat[fit] = tf.ridge.oof
        anchors = AN.anchor_rows(ids, groups, fit, st["anchor_salt"])
        book = AN.fit_rulebook(feat[anchors][:, rc], d_f[anchors], groups[anchors], dec, st, rec_sha)
        bdata = AN.canonical_json(book)
        atomic_write_bytes(rdir / "rulebook.json", bdata)
        book_sha = AN.sha256_bytes(bdata)
        S_all = AN.symbols(book, feat[:, rc])
        gate_rows = AN.rule_agreement(book, S_all[gate], d_f[gate], label_tiers=True)
        tiers = {(i if i < len(book["rules"]) else -1): gr["tier"] for i, gr in enumerate(gate_rows)}
        bdec, fired = AN.apply_rulebook(book, S_all)
        book_dec[held], d_pool[held], fired_pool[held] = bdec[held], d_f[held], fired[held]
        cert_pool[held] = np.array([tiers[int(f)] == AN.CERTIFIED for f in fired[held]], dtype=bool)
        base = AN.fit_baselines(S_all[anchors], d_f[anchors], st)
        for name, pr in AN.predict_baselines(base, S_all).items():
            if pr is not None:
                base_pool[name][held] = pr[held]
        P_oof[held] = fd["probs"][held]
        thr[held] = fd["calibration"]["t_model"]
        hr = fd["gradcam_rows"]
        if not np.array_equal(np.sort(hr), np.flatnonzero(held)):
            raise AN.AnalysisStop(f"{cell} fold {k}: the attribution rows are not the held-out fold")
        gc[hr] = fd["gradcam"]
        if grid is not None:
            grid[hr] = fd["grid"]
        rr = fd["rand_rows"]
        for v, arr in rand_gc.items():
            arr[rr] = fd["rand_gradcam"][v]
            if rand_grid is not None:
                rand_grid[v][rr] = fd["rand_grid"][v]
        fold_out.append({
            "fold": k, "decision_record_sha256": rec_sha, "T0": rec["T0"], "t_model": rec["t_model"],
            "n_fit": int(fit.sum()), "n_select": int(sel.sum()), "n_gate": int(gate.sum()), "n_heldout": int(held.sum()),
            "transition": {"rank": int(tf.ridge.prep.rank), "explained": AN._f(tf.ridge.prep.explained),
                           "fitted": [t for t, f in zip(AN.TARGETS, tf.ridge.fitted, strict=True) if f],
                           "lambda": {t: AN._f(x) for t, x, f in zip(AN.TARGETS, tf.ridge.lam, tf.ridge.fitted,
                                                                     strict=True) if f}},
            "decoders": {t: {k2: v for k2, v in dv.items()} for t, dv in dec.items()},
            "rulebook_sha256": book_sha, "rulebook": book, "gate": gate_rows,
            "gate_tier_counts": {t: sum(1 for gr in gate_rows if gr["tier"] == t)
                                 for t in (AN.CERTIFIED, AN.UNCERTIFIED, AN.PROVISIONAL)},
            "baselines": AN.baseline_summary(base, book["attributes"]),
        })
        if log:
            log.info("%s fold %d: rulebook frozen", cell, k)
    sd_rep = np.nanmean(np.stack(sds), axis=0) if AN.REPORTING_SD_POOLING == "mean_of_fold_fit_sd_ddof0" else None
    res_mae, _ = AN.rho_analysis(pred_r, pred_m, B, groups, fitted_all, bs, st, "mae", sd=sd_rep)
    res_rmse, _ = AN.rho_analysis(pred_r, pred_m, B, groups, fitted_all, bs, st, "rmse", sd=sd_rep)
    ok = d_pool >= 0
    rules = {"routes_heldout": AN.route_metrics(book_dec, d_pool, fired_pool, cert_pool, bs, ok),
             "qualified_means": "gate-CERTIFIED (first fired rule, fold gate)",
             "baselines_heldout": {name: (AN.stat_ci(bs, ok & (b >= 0),
                                                     lambda i, b=b: float(np.mean(b[i] == d_pool[i]))),
                                          AN.stat_ci(bs, ok & (b >= 0),
                                                     lambda i, b=b: AN.balanced_fidelity(b[i], d_pool[i])))
                                   for name, b in base_pool.items()}}
    rules["baselines_heldout"] = {k2: {"fidelity": v[0], "balanced_fidelity": v[1]}
                                  for k2, v in rules["baselines_heldout"].items()}
    loc = {"gradcam": AN.localisation(gc, data["lesion64"], data["pattern64"], data["present"], bs,
                                      data["centre_hits"]),
           "randomisation_gradcam": AN.randomisation_change(gc, rand_gc, data["lesion64"], data["pattern64"],
                                                            data["present"], bs)}
    if grid is not None:
        loc["grid"] = AN.localisation(grid, data["lesion64"], data["pattern64"], data["present"], bs,
                                      data["centre_hits"])
        loc[f"grid_minus_gradcam_{g}x{g}"] = grid_minus_gradcam_g(grid, gc, data["lesion64"], data["pattern64"],
                                                                 data["present"], bs, g)
        loc["randomisation_grid"] = AN.randomisation_change(grid, rand_grid, data["lesion64"], data["pattern64"],
                                                            data["present"], bs)
    result = {
        "cell": cell, "scope": "cross-fitted on the official train split (pooled out-of-fold held-out rows)",
        "n_images": n, "n_groups": int(np.unique(groups).size), "folds": fold_out,
        "rho_mae": res_mae, "rho_rmse": res_rmse,
        "pinv_comparator": AN.pinv_comparator(pred_p, pred_m, B, bs, AN.estimable_targets(res_mae)),
        "presence_decoding": AN.presence_decoding(pred_r, B, bs),
        "classification": AN.classification(P_oof, Y, thr, bs, st),
        "rules": rules, "localisation": loc, "reporting_sd": AN.REPORTING_SD_POOLING,
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "label": AN.LABEL,
    }
    pooled = {"pred": pred_r, "base": pred_m, "ref": B, "groups": groups, "fitted": fitted_all,
              "res_mae": res_mae, "res_rmse": res_rmse}
    return result, pooled


def transition_pooled(data: dict, folds: list[dict], st: dict, bs: EV.GroupBootstrap) -> dict:
    """The transition part of ``crossfit_cell`` only (same functions, same order): the pooled arrays of a main-study
    comparator cell for the delta rho contrasts."""
    n = len(data["image_ids"])
    B, groups = data["B"], np.asarray(data["groups"]).astype(str)
    pred_r = np.full((n, len(AN.TARGETS)), np.nan)
    pred_m = pred_r.copy()
    fitted_all = np.ones(len(AN.TARGETS), dtype=bool)
    sds = []
    for k, fd in enumerate(folds):
        role = data["roles"][:, k]
        fit, held = (role == "fit"), (role == "heldout")
        tf = AN.fit_transition(fd["A"][fit], B[fit], groups[fit], st)
        allp = tf.ridge.predict(fd["A"])
        pred_r[held], pred_m[held] = allp[held], np.broadcast_to(tf.mean, (int(held.sum()), len(AN.TARGETS)))
        fitted_all &= tf.ridge.fitted
        sds.append(tf.sd0)
    sd_rep = np.nanmean(np.stack(sds), axis=0)
    res_mae, _ = AN.rho_analysis(pred_r, pred_m, B, groups, fitted_all, bs, st, "mae", sd=sd_rep)
    res_rmse, _ = AN.rho_analysis(pred_r, pred_m, B, groups, fitted_all, bs, st, "rmse", sd=sd_rep)
    return {"pred": pred_r, "base": pred_m, "ref": B, "groups": groups, "fitted": fitted_all,
            "res_mae": res_mae, "res_rmse": res_rmse}


def same_aggregate(recomputed: dict, stored: dict) -> bool:
    """The recomputed aggregate rho (MAE) equals the main study's stored one (both NE, or equal to 1e-12)."""
    a = recomputed["aggregate"]["rho"].get("value")
    b = stored.get("rho_mae", {}).get("aggregate", {}).get("rho", {}).get("value")
    if a is None or b is None:
        return a is None and b is None
    return bool(np.isclose(a, b, rtol=1e-12, atol=1e-12))


def contrasts(pooled_new: dict[str, dict], pooled_main: dict[str, dict], cells: dict, comparators: dict,
              bs: EV.GroupBootstrap, st: dict, ne: dict[str, str] | None = None) -> dict:
    """delta rho = rho(new cell) - rho(main 4x4 grid) and - rho(main GAP), same backbone and seed, MAE and RMSE.
    A comparator in ``ne`` (cell -> reason) gives NE entries with that reason and is never computed; it must not
    be in ``pooled_main``."""
    ne = ne or {}
    if set(ne) & set(pooled_main):
        raise AN.AnalysisStop("an NE comparator has pooled arrays; it must feed no contrast")
    out = {}
    for cell, spec in cells.items():
        if cell not in pooled_new:
            continue
        for tag, main_cell in comparators[spec["backbone"]].items():
            key = f"{cell} - {main_cell}"
            if main_cell not in pooled_main:
                reason = ne.get(main_cell, "the comparator cell was not analysed")
                out[key] = {"contrast": key, "comparator": tag, "estimable": False, "ne_reason": reason,
                            **{kind: {"estimable": False, "delta": {"value": None, "ne": True}}
                               for kind in ("mae", "rmse")}}
                continue
            out[key] = {"contrast": key, "comparator": tag, "estimable": True}
            for kind in ("mae", "rmse"):
                a = {**pooled_new[cell], "res": pooled_new[cell][f"res_{kind}"]}
                b = {**pooled_main[main_cell], "res": pooled_main[main_cell][f"res_{kind}"]}
                out[key][kind] = AN.delta_rho(a, b, bs, st, kind)
    return out


def deletion_summary(curves: dict[tuple[str, str], np.ndarray], positives: np.ndarray, bs: EV.GroupBootstrap) -> dict:
    """``curves[(curve, order)]``: (n, K + 1) pooled out-of-fold curves (NaN rows: no curve). Per order and curve the
    group-weighted mean AUC with its interval and NE count, on all images and on melanoma positives; the paired
    exact-grid minus Grad-CAM AUC difference per curve (item 30: no multiplicity adjustment); the random order is a
    descriptive comparator with no paired test."""
    out = {"definition": DL.DEFINITION, "orders": {}, "paired_exact_grid_minus_gradcam": {}}
    subsets = {"all": np.ones(len(positives), dtype=bool), "melanoma_positive": np.asarray(positives, dtype=bool)}
    aucs = {key: DL.auc(c) for key, c in curves.items()}
    for (cv, o), v in aucs.items():
        out["orders"].setdefault(o, {})[cv] = {s: AN._gw_ne(bs, v, rows & np.isfinite(v)) for s, rows in
                                               subsets.items()}
    for cv in ("deletion", "insertion"):
        d = aucs[(cv, "exact_grid")] - aucs[(cv, "gradcam")]
        out["paired_exact_grid_minus_gradcam"][cv] = {s: AN._gw_ne(bs, d, rows & np.isfinite(d))
                                                      for s, rows in subsets.items()}
    out["note"] = "exploratory, post hoc; paired bootstrap, no multiplicity adjustment; random order descriptive"
    return out


def concept_summary(concept_logits: np.ndarray, present: np.ndarray, bs: EV.GroupBootstrap) -> dict:
    """The CBM's out-of-fold concept logits against ``<p>_present``: AUROC and AP per pattern (threshold-free)."""
    out = {}
    for k, t in enumerate(AN.PRESENCE):
        s, y = concept_logits[:, k], present[:, k]
        rows = np.isfinite(s) & np.isfinite(y)
        out[t] = {"auroc": AN.stat_ci(bs, rows, lambda i, s=s, y=y: EV.auroc(y[i], s[i]) if AN._both(y[i]) else np.nan),
                  "ap": AN.stat_ci(bs, rows, lambda i, s=s, y=y: EV.average_precision(y[i], s[i])
                                   if AN._both(y[i]) else np.nan)}
    return out
