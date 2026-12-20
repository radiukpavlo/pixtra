#!/usr/bin/env python3
"""Step 6 (CPU): symbolic audit per fold - decoders, eligibility gates, discretisation with bootstrap stability,
variable-precision rough-set rules, the independent gate and inference routes on the held-out fold
(SPECIFICATION.md 11.1-11.7, 13.2). Rulebooks: primary shared geometry (d_model), internal rich (d_model),
label companion (Y_pcgr_core) and the measured-B oracle (d_model); discretiser comparison for the primary book.

    docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s06_semtra.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cxr_pilot import evaluate as EV, semantics as S, semtra as SM  # noqa: E402
from cxr_pilot.common import ensure_dirs, get_logger, load_config, read_json, sha256_file, write_json, write_manifest  # noqa: E402

PRIMARY_CANDIDATES = ["box_n", "box_union_fraction", "box_span_width", "box_span_height", "box_band_top_fraction",
                      "box_band_middle_fraction", "box_band_bottom_fraction", "box_band_count"]
BANDS = ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]
NATIVE_ORDINAL = {"box_band_count": 3, "core_zone_count": 3}
TAUTOLOGY_Y = {"opacity_core", "alveolar_pattern", "consolidation", "infiltrates"}


def numeric_projection(B, reg):
    feats = [f for f in reg["features"] if f.get("transition_role") in ("candidate", "candidate_secondary")]
    names = [f["name"] for f in feats]
    V = np.stack([B[f"{n}__value"].to_numpy(dtype=np.float64) for n in names], axis=1)
    M = np.stack([(B[f"{n}__state"] == "OBSERVED").to_numpy() for n in names], axis=1)
    return feats, names, V, M


class Decoder:
    """Frozen decoders of reconstructed targets (SPECIFICATION.md 9.5, 11.3)."""

    def __init__(self, feat: dict, calib: dict | None, theta_delta: tuple | None):
        self.f, self.calib, self.td = feat, calib, theta_delta
        self.kind = "bool" if feat["dtype"] == "bool" else ("count" if feat.get("unit") == "count" else "fraction")

    def value(self, x: np.ndarray) -> np.ndarray:
        """Decoded continuous value (NaN = NUMERIC_DOMAIN_BLOCKED)."""
        x = np.asarray(x, dtype=np.float64)
        if self.kind == "bool":
            a, b = self.calib["a"], self.calib["b"]
            return 1.0 / (1.0 + np.exp(-np.clip(a * x + b, -50, 50)))
        if self.kind == "count":
            out = np.where(x < -0.1, np.nan, np.clip(x, 0, None))
            hi = self.f["domain"][1]
            return out if hi is None else np.minimum(out, hi)
        lo, hi = self.f["domain"]
        w = hi - lo
        return np.where((x < lo - 0.05 * w) | (x > hi + 0.05 * w), np.nan, np.clip(x, lo, hi))

    def symbols(self, x: np.ndarray, cuts=None) -> np.ndarray:
        v = self.value(x)
        if self.kind == "bool":
            return SM.boolean_states(v, *self.td)
        if self.f["name"] in NATIVE_ORDINAL:
            s = np.where(np.isfinite(v), np.rint(np.clip(v, 0, NATIVE_ORDINAL[self.f["name"]])), -1)
            return s.astype(np.int64)
        return SM.apply_cuts(v, cuts or [])


def bounds_text(dec: Decoder, sym: int, cuts) -> str:
    if dec.kind == "bool":
        return "present" if sym == 1 else "absent"
    if dec.f["name"] in NATIVE_ORDINAL:
        return f"= {sym}"
    c = [-np.inf] + list(cuts) + [np.inf]
    return f"({c[sym]:.4g}, {c[sym + 1]:.4g}]"


def eligibility(j, feat, names, V, M, groups, fit, sel, oof_fit, info, is_primary) -> dict:
    """Pre-discretisation gates of SPECIFICATION.md 11.2 on development rows only (pilot adaptation D-4)."""
    n = names[j]
    r = {"feature": n, "fails": []}
    if not info["fitted"].get(n, False):
        r["fails"].append("NOT_FITTED")
        return r
    obs_fit = fit & M[:, j]
    npat = len(np.unique(groups[obs_fit]))
    r["observed_fit_patients"] = npat
    if npat < 50:
        r["fails"].append("REFERENCE_AVAILABILITY_LT_50_PATIENTS")
    if is_primary:
        share = obs_fit.sum() / max(fit.sum(), 1)
        r["observed_share_fit"] = float(share)
        if share < 0.80:
            r["fails"].append("PRIMARY_AVAILABILITY_LT_80PCT")
    y = V[obs_fit, j]
    if feat["dtype"] == "bool":
        pos = len(np.unique(groups[obs_fit][y == 1])); neg = len(np.unique(groups[obs_fit][y == 0]))
        r["fit_pos_patients"], r["fit_neg_patients"] = pos, neg
        if pos < 20 or neg < 20:
            r["fails"].append("BINARY_SUPPORT_LT_20")
    if len(np.unique(y)) < 3 and feat["dtype"] != "bool":
        r["fails"].append("VARIABILITY_LT_3_VALUES")
    if y.size < 2 or np.std(y) == 0:
        r["fails"].append("ZERO_SD")
    # reconstruction gate from the inner out-of-fold ledger of the fit rows
    fit_idx = np.flatnonzero(fit)
    o = M[fit_idx, j] & np.isfinite(oof_fit[:, j])
    yo, po = V[fit_idx[o], j], oof_fit[o, j]
    mae_r, mae_m = np.mean(np.abs(po - yo)), np.mean(np.abs(yo.mean() - yo))
    r["oof_mae_improvement"] = float(1 - mae_r / mae_m) if mae_m > 0 else np.nan
    fm, fmm = np.asarray(info["inner_fold_mae"][n], float), np.asarray(info["inner_fold_mae_mean"][n], float)
    r["inner_folds_improved"] = int(np.sum(fm < fmm))
    if not (np.isfinite(r["oof_mae_improvement"]) and r["oof_mae_improvement"] >= 0.05 and r["inner_folds_improved"] >= 3):
        r["fails"].append("RECONSTRUCTION_GATE")
    if feat["dtype"] == "bool":
        b_r, b_p = np.mean((po - yo) ** 2), np.mean((yo.mean() - yo) ** 2)
        r["oof_brier"], r["oof_brier_prevalence"] = float(b_r), float(b_p)
        if not b_r < b_p:
            r["fails"].append("BRIER_NOT_BELOW_PREVALENCE")
    nsel = len(np.unique(groups[sel & M[:, j]]))
    r["select_patients"] = nsel
    if nsel < 20:
        r["fails"].append("VALIDATION_SUPPORT_LT_20")
    r["eligible_pre"] = not r["fails"]
    return r


def replay_gate(r, j, feat, V, M, groups, fit, sel, P, rc, seed) -> dict:
    """Gate replay (post hoc sensitivity, config `gate_replay`): the amended reconstruction gate of SPECIFICATION.md
    11.2 on the fold's `select` rows with the frozen fold transition; the inner-OOF result stays as a diagnostic."""
    r["fails"] = [x for x in r["fails"] if x not in ("RECONSTRUCTION_GATE", "BRIER_NOT_BELOW_PREVALENCE")]
    r["oof_gate_diagnostic_only"] = True
    obs_fit = fit & M[:, j]
    o = sel & M[:, j] & np.isfinite(P[:, j])
    if "NOT_FITTED" in r["fails"] or o.sum() == 0 or obs_fit.sum() == 0:
        r.update(select_mae_improvement=np.nan, rank_score=np.nan, eligible_pre=False)
        r["fails"].append("RECONSTRUCTION_GATE_SELECT")
        return r
    y, pr, base = V[o, j], P[o, j], V[obs_fit, j].mean()
    bs = EV.PatientBootstrap(groups[o], rc["n_boot"], seed)
    allr = np.ones(int(o.sum()), dtype=bool)
    mr, rr = bs.pw_mean(np.abs(pr - y), allr)
    mm, rm = bs.pw_mean(np.abs(base - y), allr)
    imp = 1 - mr / mm if mm > 0 else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = 1 - rr / rm
    lo, hi, nv = EV.ci(reps)
    r.update(select_rows=int(o.sum()), select_mae_ridge=float(mr), select_mae_mean=float(mm),
             select_mae_improvement=float(imp), select_improvement_ci=[lo, hi], select_valid_reps=nv)
    if not (np.isfinite(imp) and imp >= rc["min_relative_mae_improvement"] and np.isfinite(lo) and lo > rc["lower_bound_gt"]):
        r["fails"].append("RECONSTRUCTION_GATE_SELECT")
    if feat["dtype"] == "bool":
        br, _ = bs.pw_mean((pr - y) ** 2, allr)
        bp, _ = bs.pw_mean((base - y) ** 2, allr)
        r["select_brier"], r["select_brier_prevalence"] = float(br), float(bp)
        if not br < bp:
            r["fails"].append("BRIER_NOT_BELOW_PREVALENCE_SELECT")
    r["rank_score"] = float(imp)
    r["eligible_pre"] = not r["fails"]
    return r


def run_rulebook(tag, cand, consequent_all, sym_fit, sym_gate, sym_ref_gate, sym_held, fit_anchor, gate_anchor,
                 held, d_model, yref, groups, scfg, log):
    """Discovery on fit anchors, gate on gate anchors, routes on all held-out rows."""
    q = len(cand)
    if q == 0:
        return {"rulebook": tag, "status": "EMPTY", "reason": "NO_ELIGIBLE_ANTECEDENT", "rules": [], "routes": None}
    d_fit = consequent_all[fit_anchor]
    classes = {c: int(np.sum(d_fit == c)) for c in (0, 1)}
    one_class = [c for c, k in classes.items() if k < 20]
    rules = SM.discover_rules(sym_fit, d_fit, cand, beta=scfg["beta"], min_antecedent=scfg["min_antecedent"],
                              min_conf=scfg["min_conf"], max_len=scfg["max_len"], max_rules=scfg["max_rules"],
                              groups=groups[fit_anchor])
    rules = [r for r in rules if r["consequent"] not in one_class]
    gated = SM.gate_rules(rules, sym_gate, consequent_all[gate_anchor], sym_ref_gate,
                          min_matched=scfg["gate_min_matched"], min_wilson=scfg["gate_min_wilson"])
    routes = SM.route(sym_held, gated)
    return {"rulebook": tag, "rules": gated, "routes": routes, "consequent_class_support_fit": classes,
            "one_class_excluded": one_class, "summary": SM.rulebook_summary(gated),
            "empty": SM.empty_rulebook_report(gated, tag)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="process only these folds (cached per fold)")
    ap.add_argument("--gate-replay", action="store_true",
                    help="post hoc sensitivity: amended reconstruction gate on `select` rows (config `gate_replay`)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    p = ensure_dirs(cfg)
    rc = cfg["gate_replay"] if args.gate_replay else None
    sub = rc["outputs"]["fold_subdir"] if rc else "semtra"
    res_dir = p["results"] / rc["outputs"]["results_subdir"] if rc else p["results"]
    res_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("s06", p["artifacts"] / ("s06_gate_replay.log" if rc else "s06.log"))
    scfg = cfg["semtra"]
    coh = pd.read_parquet(p["artifacts"] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(p["artifacts"] / "cohort" / "B_padchest_gr_train.parquet")
    reg = S.load_registry(p["registry"])
    feats, names, V, M = numeric_projection(B, reg)
    fmap = {f["name"]: f for f in feats}
    groups = coh["patient_id"].to_numpy()
    anchor = coh["is_anchor"].to_numpy()
    yc = coh["Y_pcgr_core"].to_numpy().astype(float)
    K = cfg["folds"]["n_outer"]
    all_routes = {}
    per_fold = []
    for f in (args.folds if args.folds is not None else range(K)):
        t0 = time.time()
        cache = p["artifacts"] / f"fold{f}" / sub
        if (cache / "semtra_fold.json").exists() and (cache / "routes.json").exists():
            per_fold.append(read_json(cache / "semtra_fold.json"))
            for book, (rows_, routes_, dm_) in read_json(cache / "routes.json").items():
                all_routes.setdefault(book, []).append((np.asarray(rows_), routes_, np.asarray(dm_)))
            log.info("fold %d loaded from cache", f)
            continue
        fold_routes: dict = {}
        fd = p["artifacts"] / f"fold{f}"
        td = fd / "transition"
        out = fd / sub; out.mkdir(exist_ok=True)
        info = read_json(td / "transition_info.json")
        P = np.load(td / "P_ridge.npy"); oof_fit = np.load(td / "oof_fit.npy"); inner_all = np.load(td / "inner_all.npy")
        t_model = read_json(fd / "calibration.json")["t_model"]
        d_model = (np.load(fd / "probs.npy")[:, 0] >= t_model).astype(int)
        role = coh[f"role_f{f}"].to_numpy()
        fit, sel, gate, held = role == "fit", role == "select", role == "gate", role == "heldout"
        fit_anchor, gate_anchor = fit & anchor, gate & anchor
        fit_idx = np.flatnonzero(fit)
        # reconstructed values: inner OOF on fit rows, final mapper elsewhere (SPECIFICATION.md 11.3.1)
        R = P.copy(); R[fit_idx] = oof_fit
        # --- eligibility (pre-discretisation)
        elig = {}
        for j, n in enumerate(names):
            elig[n] = eligibility(j, fmap[n], names, V, M, groups, fit, sel, oof_fit, info, n in PRIMARY_CANDIDATES)
            elig[n]["rank_score"] = elig[n].get("oof_mae_improvement")
            if rc:
                replay_gate(elig[n], j, fmap[n], V, M, groups, fit, sel, P, rc, rc["boot_seed"] + f)
        # --- Boolean decoders on select
        dec = {}
        for j, n in enumerate(names):
            ft = fmap[n]
            if ft["dtype"] == "bool":
                cb = info["calibrators"].get(n)
                o = sel & M[:, j]
                if cb is None or len(np.unique(V[o, j])) < 2:
                    elig[n]["fails"].append("NO_SELECT_CALIBRATION"); elig[n]["eligible_pre"] = False
                    continue
                prob = 1 / (1 + np.exp(-np.clip(cb["a"] * P[o, j] + cb["b"], -50, 50)))
                dec[n] = Decoder(ft, cb, SM.fit_boolean_thresholds(prob, V[o, j]))
            else:
                dec[n] = Decoder(ft, None, None)
        # --- books and their candidate antecedents
        rich_pool = [n for n in names if fmap[n].get("rule_role") in ("candidate_internal", "candidate_shared_geometry")
                     and n not in ("box_centroid_x", "box_centroid_y")]

        def ranked(pool, q):
            ok = [n for n in pool if elig[n]["eligible_pre"] and n in dec]
            ok.sort(key=lambda n: (-(elig[n]["rank_score"] or 0), names.index(n)))
            if "box_union_fraction" in ok and all(b in ok for b in BANDS):     # never the total plus all three bands
                worst = min(BANDS, key=lambda b: (elig[b]["rank_score"], -names.index(b)))
                ok.remove(worst)
            return ok[:q]
        books = {"primary_shared_geometry": (ranked(PRIMARY_CANDIDATES, scfg["q_primary"]), d_model),
                 "internal_rich": (ranked(rich_pool, 12), d_model),
                 "label_companion_shared_geometry": (ranked(PRIMARY_CANDIDATES, scfg["q_primary"]), yc),
                 "label_companion_internal_rich": (ranked([n for n in rich_pool if n not in TAUTOLOGY_Y], 12), yc)}
        fold_res = {"fold": f, "t_model": t_model, "eligibility": elig, "books": {}, "discretizers": {}}
        thresholds = {}

        def symbolise(cand, profile, consequent, cache_key):
            """Cuts on fit anchors (bootstrap-stable only), symbols for fit/gate/held rows and gate references."""
            cuts, stab = {}, {}
            for n in cand:
                if dec[n].kind == "bool" or n in NATIVE_ORDINAL:
                    continue
                j = names.index(n)
                vals = dec[n].value(R[fit_anchor, j])
                bsr = SM.bootstrap_stability(vals, consequent[fit_anchor], groups[fit_anchor], profile,
                                             n_boot=scfg["n_boot_stability"], seed=20260906 + f, n_jobs=8)
                cuts[n] = list(bsr["retained_cuts"])
                stab[n] = {"cuts": bsr.get("cuts"), "recurrence": bsr.get("recurrence"), "retained": cuts[n]}
            usable = [n for n in cand if dec[n].kind == "bool" or n in NATIVE_ORDINAL or cuts.get(n)]
            def sym(rows, source="rec", stable=False):
                cols = []
                for n in usable:
                    j = names.index(n)
                    x = R[rows, j] if source == "rec" else np.where(M[rows, j], V[rows, j], np.nan)
                    if source == "ref" and dec[n].kind == "bool":
                        s = np.where(np.isfinite(x), x, -1).astype(np.int64)
                    elif source == "ref" and n in NATIVE_ORDINAL:
                        s = np.where(np.isfinite(x), x, -1).astype(np.int64)
                    elif source == "ref":
                        s = SM.apply_cuts(x, cuts[n])
                    else:
                        s = dec[n].symbols(x, cuts.get(n))
                    if stable:    # per-object stability: >= 3 of 4 inner mappers agree (pilot adaptation D-5)
                        fs = np.stack([dec[n].symbols(inner_all[q][rows, j], cuts.get(n)) for q in range(inner_all.shape[0])], 1)
                        ok, _ = SM.per_object_stability(fs, s, min_agree=3)
                        s = np.where(ok, s, -1)
                    cols.append(s)
                return np.stack(cols, 1) if cols else np.zeros((rows.sum(), 0), dtype=np.int64)
            return usable, cuts, stab, sym

        for book, (cand, cons) in books.items():
            usable, cuts, stab, sym = symbolise(cand, scfg["profile_primary"], cons, book)
            res = run_rulebook(book, usable, cons, sym(fit_anchor), sym(gate_anchor, stable=True),
                               sym(gate_anchor, "ref"), sym(held, stable=True), fit_anchor, gate_anchor, held,
                               d_model, yc, groups, scfg, log)
            thresholds[book] = {"candidates": cand, "usable": usable, "cuts": cuts, "stability": stab}
            for r in res["rules"]:
                r["antecedents_text"] = [f"{a[1]} {bounds_text(dec[a[1]], a[2], cuts.get(a[1]))}" for a in r["antecedents"]]
            fold_res["books"][book] = {k: v for k, v in res.items() if k != "routes"}
            if res["routes"] is not None:
                rm = SM.rule_metrics(res["routes"], d_model[held], yc[held], d_model[held])
                fold_res["books"][book]["metrics"] = rm
                fold_routes[book] = (np.flatnonzero(held), res["routes"], d_model[held])
        # discretiser comparison for the primary book
        cand, cons = books["primary_shared_geometry"]
        for prof in scfg["comparators"]:
            usable, cuts, stab, sym = symbolise(cand, prof, cons, prof)
            res = run_rulebook(f"primary_{prof}", usable, cons, sym(fit_anchor), sym(gate_anchor, stable=True),
                               sym(gate_anchor, "ref"), sym(held, stable=True), fit_anchor, gate_anchor, held,
                               d_model, yc, groups, scfg, log)
            m = SM.rule_metrics(res["routes"], d_model[held], yc[held], d_model[held]) if res["routes"] else None
            fold_res["discretizers"][prof] = {"cuts": cuts, "stability": stab, "summary": res.get("summary"),
                                              "metrics": m}
            if res["routes"] is not None:
                fold_routes[f"primary_{prof}"] = (np.flatnonzero(held), res["routes"], d_model[held])
        # measured-B oracle (thresholds fitted on measured values of the fit anchors; routes on measured held-out B)
        ocand = [n for n in PRIMARY_CANDIDATES if n in names]
        ocuts, osyms = {}, {}
        for n in ocand:
            j = names.index(n)
            if n in NATIVE_ORDINAL:
                continue
            x = np.where(M[:, j], V[:, j], np.nan)
            bsr = SM.bootstrap_stability(x[fit_anchor], d_model[fit_anchor], groups[fit_anchor], scfg["profile_primary"],
                                         n_boot=scfg["n_boot_stability"], seed=20260906 + f, n_jobs=8)
            ocuts[n] = list(bsr["retained_cuts"])
        ousable = [n for n in ocand if n in NATIVE_ORDINAL or ocuts.get(n)]
        def osym(rows):
            cols = []
            for n in ousable:
                j = names.index(n)
                x = np.where(M[rows, j], V[rows, j], np.nan)
                cols.append(np.where(np.isfinite(x), x, -1).astype(np.int64) if n in NATIVE_ORDINAL else SM.apply_cuts(x, ocuts[n]))
            return np.stack(cols, 1) if cols else np.zeros((rows.sum(), 0), dtype=np.int64)
        res = run_rulebook("measured_oracle_model", ousable, d_model, osym(fit_anchor), osym(gate_anchor),
                           None, osym(held), fit_anchor, gate_anchor, held, d_model, yc, groups, scfg, log)
        for r in res["rules"]:
            r["antecedents_text"] = [f"{a[1]} (measured) " + (f"= {a[2]}" if a[1] in NATIVE_ORDINAL else
                                     bounds_text(Decoder(fmap[a[1]], None, None), a[2], ocuts.get(a[1])))
                                     for a in r["antecedents"]]
        if res["routes"] is not None:
            fold_res["books"]["measured_oracle_model"] = {k: v for k, v in res.items() if k != "routes"}
            fold_res["books"]["measured_oracle_model"]["metrics"] = SM.rule_metrics(res["routes"], d_model[held], yc[held], d_model[held])
            fold_routes["measured_oracle_model"] = (np.flatnonzero(held), res["routes"], d_model[held])
        thresholds["measured_oracle_model"] = {"usable": ousable, "cuts": ocuts}
        write_json(out / "thresholds.json", thresholds)
        write_json(out / "routes.json", {b: [v[0].tolist(), v[1], v[2].tolist()] for b, v in fold_routes.items()})
        write_json(out / "semtra_fold.json", fold_res)
        for b, v in fold_routes.items():
            all_routes.setdefault(b, []).append(v)
        per_fold.append(fold_res)
        log.info("fold %d done in %.0fs: %s", f, time.time() - t0,
                 {b: (v.get("summary") or {}).get("n_eligible") for b, v in fold_res["books"].items()})
    if args.folds is not None:
        log.info("processed folds %s; run without --folds to pool all folds", args.folds)
        return
    # --- pooled held-out metrics per rulebook with patient-bootstrap intervals
    pooled = {}
    for book, parts in all_routes.items():
        rows = np.concatenate([p_[0] for p_ in parts])
        routes = [r for p_ in parts for r in p_[1]]
        dm = np.concatenate([p_[2] for p_ in parts])
        m = SM.rule_metrics(routes, dm, yc[rows], dm)
        acc = np.asarray([r["route"] == "EXACT_ACCEPT" for r in routes])
        faith = np.asarray([r["route"] == "EXACT_ACCEPT" and r.get("accepted_consequent") == d for r, d in zip(routes, dm)])
        bs = EV.PatientBootstrap(groups[rows], cfg["evaluation"]["n_boot"], cfg["evaluation"]["boot_seed"] + 11)
        allr = np.ones(len(rows), dtype=bool)
        _, rep_cov = bs.pw_mean(acc.astype(float), allr)
        m["coverage_patient_weighted_ci"] = list(EV.ci(rep_cov)[:2])
        if acc.any():
            _, rep_f = bs.pw_mean(faith.astype(float), acc)
            m["fid_cov_patient_weighted_ci"] = list(EV.ci(rep_f)[:2])
        m["accepted_consequents"] = {str(c): int(sum(1 for r in routes if r["route"] == "EXACT_ACCEPT" and r.get("accepted_consequent") == c)) for c in (0, 1)}
        pooled[book] = m
    # --- eligibility summary over folds
    elig_sum = {}
    for n in names:
        passes = [pf["eligibility"][n]["eligible_pre"] for pf in per_fold]
        fails = sorted({x for pf in per_fold for x in pf["eligibility"][n]["fails"]})
        imp = [pf["eligibility"][n].get("oof_mae_improvement") for pf in per_fold]
        elig_sum[n] = {"eligible_in_folds": int(sum(passes)), "fail_codes": fails,
                       "oof_improvement_median": float(np.nanmedian([np.nan if v is None else v for v in imp]))}
        if rc:
            si = [pf["eligibility"][n].get("select_mae_improvement") for pf in per_fold]
            elig_sum[n]["select_improvement_per_fold"] = [None if v is None else float(v) for v in si]
    rules_out = {}
    for pf in per_fold:
        for book, v in pf["books"].items():
            for r in v["rules"]:
                if r.get("eligibility") == "ELIGIBLE":
                    rules_out.setdefault(book, []).append({"fold": pf["fold"], "antecedents": r.get("antecedents_text", r["antecedents"]),
                                                           "consequent": r["consequent"], "tier": r["tier"],
                                                           "antecedent_n": r["antecedent_n"], "confidence": r["confidence"],
                                                           "gate": {k: r.get(k) for k in r if k.startswith("gate_") or k.startswith("validation_")}})
    summary = {"pooled": pooled, "eligibility_summary": elig_sum, "eligible_rules": rules_out,
               "per_fold_counts": [{"fold": pf["fold"], "t_model": pf["t_model"],
                                    **{b: (v.get("summary") or {}) for b, v in pf["books"].items()}} for pf in per_fold],
               "discretizers_per_fold": [{"fold": pf["fold"], **{k: {"summary": d["summary"], "retained_cuts": d["cuts"]}
                                                                 for k, d in pf["discretizers"].items()}} for pf in per_fold]}
    if rc:
        summary["gate_replay_criteria"] = rc
    write_json(res_dir / "semtra_metrics.json", summary)
    log.info("pooled: %s", {b: (m.get("coverage"), m.get("fid_cov")) for b, m in pooled.items()})
    write_manifest(p["artifacts"] / ("MANIFEST.s06_gate_replay.json" if rc else "MANIFEST.s06.json"), cfg,
                   "s06_semtra_gate_replay" if rc else "s06_semtra", inputs={},
                   outputs={"semtra_metrics.json": sha256_file(res_dir / "semtra_metrics.json")})


if __name__ == "__main__":
    main()
