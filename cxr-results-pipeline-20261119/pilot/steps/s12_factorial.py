#!/usr/bin/env python3
"""Step 12 (CPU) of the preliminary 2x2 run (PI FINAL 20261118-1041): factorial aggregates over the requested cells.

Scope is explicit: the cells named with ``--cells`` (the wrapper passes them). Each requested cell must pass
``cxr_pilot.prelim_admit.check_cell``: all five folds admitted under the identity s03 gives them (stage_complete.json
with the exact member inventory and digests) and a current C3 cell seal over the fold-level CPU outputs and the raw
per-cell results. Any requested cell that is not admitted, or any missing or inconsistent input, exits non-zero after
writing the admission diagnostics to /artifacts/prelim01/s12_admission_failed.json; cells that were not requested are
listed as not requested, never as missing. Fold arrays are read only from admitted folds.

Writes one aggregate JSON, /artifacts/prelim01/results/factorial.json (validated by cxr_pilot.prelim_schema):

* per cell: every head's pooled held-out AUROC with its 95 % interval (as written by s04) and the core head's
  calibration summaries; the geometry estimand rho of pilot 01 / SPECIFICATION.md 3.3 (relative MAE reduction of the
  ridge transition over the observed-training-mean baseline, families first) with its patient-cluster interval;
  Spearman correlations of the primary targets as a separate diagnostic ("spearman_diagnostic");
* H2 contrasts per backbone (grid minus GAP) on rho and on the core AUROC as estimates with paired patient-cluster
  bootstrap intervals (identical patient draws and identical targets for both cells); no p-value, no criterion
  (PI FINAL 20261118-1110 Q-M1);
* permutation controls, reported as diagnostics under "permutation_control_diagnostics": rho recomputed under
  within-fold, patient-block permutations of the image-to-target pairing, and rule fidelity under within-fold,
  patient-block permutations of the model decisions (saved s06 routes; no rule is refitted; folds whose rulebook is
  empty contribute their held-out images as abstentions, as s10 rule_accounting does).

Everything is train out-of-fold (5-fold patient-grouped cross-fitting on PadChest-GR `train`), "preliminary, single
seed, development-stage", and descriptive. Nothing here is the registered test-set H1 or H2. Only the fold folders
fold0..fold4 are read; a full-train fit under <cell>/full/ is never used for these out-of-fold metrics.

    python pilot/steps/s12_factorial.py /artifacts/prelim01/config_aggregate.yaml \
        --s03-config pilot/configs/prelim01.yaml --cells cnxt_grid cnxt_gap
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from cxr_pilot import evaluate as EV
from cxr_pilot import prelim_admit as PA
from cxr_pilot import prelim_schema as PS
from cxr_pilot.common import (
    ensure_dirs,
    get_logger,
    load_config,
    read_json,
    sha256_file,
    write_json,
    write_manifest,
)

LABEL = "preliminary, single seed, development-stage"
SCOPE = "train out-of-fold (5-fold patient-grouped cross-fitting on PadChest-GR train); descriptive; not the registered test-set H1/H2"
CELLS = ("cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap")
CONTRASTS = {"convnext_tiny": ("cnxt_grid", "cnxt_gap"), "resnet50": ("rn50_grid", "rn50_gap")}
PRIMARY = {"union_area": ["box_union_fraction"], "centroid": ["box_centroid_x", "box_centroid_y"],
           "bands": ["box_band_top_fraction", "box_band_middle_fraction", "box_band_bottom_fraction"]}
TARGETS = [t for fam in PRIMARY.values() for t in fam]
BOOKS_FIXED = ("primary_shared_geometry", "internal_rich", "label_companion_shared_geometry",
               "label_companion_internal_rich")
N_PERM = 1000
PERM_SEED_OFFSET = 101       # rho permutation null: default_rng(evaluation.boot_seed + 101)
FID_PERM_SEED_OFFSET = 103   # fidelity permutation null: default_rng(evaluation.boot_seed + 103)
EXIT_INPUTS = 2

DEFINITION = {
    "label": LABEL,
    "scope": SCOPE,
    "rho": ("pilot 01 estimand (pilot/steps/s05_transition.py evaluate_all; SPECIFICATION.md 3.3 family "
            "aggregation): for each primary target j, rho_j = 1 - MAE_ridge,j / MAE_mean,j, where each MAE is the "
            "patient-weighted mean absolute error (mean within patient, then over patients) over the cross-fitted "
            "held-out rows with an OBSERVED reference and a finite ridge prediction; MAE_mean,j uses the fold's "
            "observed-fit-row mean. rho_fam = mean of rho_j within the family {union_area}, {centroid}, {bands}; "
            "rho = mean over estimable families (at least two). Raw MAE as in pilot 01 (fold-specific SDs cancel "
            "within rho_j; SPECIFICATION.md 2.5). Reported as an estimate with its interval only."),
    "eligible_targets": ("primary targets with status ESTIMATED in the cell's s05 transition_metrics.json (at least "
                         "10 observed held-out rows and fitted in every fold); for a contrast, only targets ESTIMATED "
                         "in both cells and families estimable in both cells enter both aggregates"),
    "interval": ("95 % percentile interval of the patient-cluster bootstrap (cxr_pilot.evaluate.PatientBootstrap) "
                 "over all cohort patients, n_boot = evaluation.n_boot, seed = evaluation.boot_seed (the s05 draws), "
                 "ridge and mean on the same draw; replicate rho uses the same family aggregation"),
    "h2": ("delta = estimand(grid cell) - estimand(GAP cell) per backbone, on rho and on the pooled held-out core "
           "AUROC, with the 95 % interval of the paired bootstrap: both cells use the same patient draws (seed "
           "evaluation.boot_seed) over the same held-out rows (the folds are shared) and the same eligible targets. "
           "Estimates with intervals only; no hypothesis test and no criterion"),
    "auroc_per_head": "copied from the cell's s04 predictive_metrics.json (patient bootstrap seed evaluation.boot_seed + 3)",
    "rho_permutation": ("diagnostic: null distribution of the same rho estimand (same targets, rows and patient "
                        "weighting) with the image-to-target pairing permuted: within each outer fold, patients are "
                        "permuted as whole blocks among patients with the same number of held-out images, and each "
                        "image receives the whole ridge prediction vector of the matched image; references and the "
                        f"mean baseline stay. {N_PERM} permutations, seed evaluation.boot_seed + {PERM_SEED_OFFSET}. "
                        "one-sided share (1 + #{null >= observed}) / (1 + n_perm)"),
    "fidelity_permutation": ("diagnostic: saved s06 held-out routes per fold (fold<k>/semtra/routes.json); no rule is "
                             "refitted. A fold whose rulebook is empty (book absent from routes.json) contributes all "
                             "its held-out images as abstentions with the model decision probs[:, 0] >= t_model "
                             "(semtra_fold.json), as s10 rule_accounting does. fid_cov = faithful accepted / accepted "
                             "(image level, pooled over folds), faithful = EXACT_ACCEPT and accepted consequent equal "
                             "to the model decision; coverage_image = accepted / all held-out images of the five "
                             "folds. Null: the model decisions are permuted within each fold as whole patient blocks "
                             f"(patients with equal image counts), routes fixed. {N_PERM} permutations, seed "
                             f"evaluation.boot_seed + {FID_PERM_SEED_OFFSET}; one-sided share as for rho. A book empty "
                             "in every fold is reported as NE"),
    "spearman_diagnostic": "per-target Spearman of ridge prediction versus reference (s05), a diagnostic only, not rho",
    "ne": "NE = not estimable: a typed result for an intentionally empty or insufficient population, with its reason",
}


class InputMismatch(RuntimeError):
    """A required input is inconsistent; ``counts`` holds aggregate mismatch counts only (no identifiers)."""

    def __init__(self, code: str, counts: dict | None = None) -> None:
        super().__init__(f"{code} {counts or {}}")
        self.code, self.counts = code, counts or {}


# ----------------------------------------------------------------------------------------------- pure functions
def rho_estimand(errs: dict, bs: EV.PatientBootstrap, targets: list[str], with_reps: bool = True) -> dict:
    """Family-first rho of s05 from per-row absolute errors.

    errs[t] = (e_ridge, e_mean, obs) over all cohort rows; `targets` are the eligible primary targets."""
    tpt, trep = {}, {}
    for t in targets:
        e_r, e_m, obs = errs[t]
        if with_reps:
            m_r, r_r = bs.pw_mean(e_r, obs)
            m_m, r_m = bs.pw_mean(e_m, obs)
            with np.errstate(invalid="ignore", divide="ignore"):
                trep[t] = 1.0 - r_r / r_m
        else:
            m_r = float(bs.patient_means(e_r, obs)[1].mean())
            m_m = float(bs.patient_means(e_m, obs)[1].mean())
        tpt[t] = 1.0 - m_r / m_m if m_m > 0 else np.nan
    fam_pt, fam_rep = {}, {}
    for fam, tg in PRIMARY.items():
        ok = [t for t in tg if t in tpt]
        if ok:
            fam_pt[fam] = float(np.mean([tpt[t] for t in ok]))
            if with_reps:
                fam_rep[fam] = np.nanmean(np.stack([trep[t] for t in ok]), axis=0)
    out = {"targets": tpt, "families": fam_pt, "rho": np.nan, "reps": None, "family_reps": fam_rep}
    if len(fam_pt) >= 2 and len(tpt) >= 2:
        out["rho"] = float(np.mean(list(fam_pt.values())))
        if with_reps:
            out["reps"] = np.nanmean(np.stack(list(fam_rep.values())), axis=0)
    return out


def patient_blocks(strata: np.ndarray, groups: np.ndarray) -> list[np.ndarray]:
    """Exchangeable patient blocks: one (n_patients, k) row-index array per (stratum, k = rows per patient)."""
    blocks = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        by_pat: dict = {}
        for i in idx:
            by_pat.setdefault(groups[i], []).append(i)
        by_size: dict = {}
        for rows in by_pat.values():
            by_size.setdefault(len(rows), []).append(rows)
        blocks.extend(np.asarray(v, dtype=np.int64) for _, v in sorted(by_size.items()))
    return blocks


def permute_blocks(blocks: list[np.ndarray], n: int, rng: np.random.Generator) -> np.ndarray:
    """Source index per row: row i takes the value of row src[i]; patients swap whole within their block."""
    src = np.arange(n)
    for b in blocks:
        src[b.ravel()] = b[rng.permutation(len(b))].ravel()
    return src


def perm_summary(observed: float, null: np.ndarray) -> dict:
    """Diagnostic summary of a permutation null (reported only under permutation_control_diagnostics)."""
    v = null[np.isfinite(null)]
    if not np.isfinite(observed) or len(v) == 0:
        return {"observed": observed, "status": "NE", "reason": "non-finite observed value or null"}
    return {"observed": float(observed), "n_perm": len(null), "n_finite": len(v),
            "null_mean": float(v.mean()), "null_95_range": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))],
            "p_one_sided": float((1 + (v >= observed).sum()) / (1 + len(v)))}


def fidelity(acc: np.ndarray, cons: np.ndarray, dm: np.ndarray) -> float:
    """Covered fidelity: share of accepted images whose accepted consequent equals the model decision."""
    if not acc.any():
        return np.nan
    return float((acc & (cons == dm)).sum() / acc.sum())


def errors_for(P_r: np.ndarray, P_m: np.ndarray, V: np.ndarray, O: np.ndarray, held: np.ndarray) -> tuple:
    """Absolute errors as s05 forms them (nan_to_num) and the observed held-out mask with a finite ridge prediction."""
    obs = O & held & np.isfinite(P_r)
    return np.abs(np.nan_to_num(P_r) - np.nan_to_num(V)), np.abs(np.nan_to_num(P_m) - np.nan_to_num(V)), obs


def expected_books(cfg: dict) -> list[str]:
    """Every rulebook s06 writes per fold: the four books, primary_<comparator> and the measured-B oracle."""
    return list(BOOKS_FIXED) + [f"primary_{p}" for p in cfg["semtra"]["comparators"]] + ["measured_oracle_model"]


def fold_book_rows(rj: dict, book: str, held: np.ndarray, dm_fold: np.ndarray) -> tuple:
    """(rows, acc, cons, dm, has_book) of one book in one fold. A book absent from routes.json (empty rulebook)
    gives every held-out row as an abstention (acc False, no consequent) with the fold's model decision, as s10
    rule_accounting does. A present book must route exactly the fold's held-out rows, once each."""
    if book not in rj:
        return held, np.zeros(len(held), bool), np.full(len(held), -1), dm_fold[held].astype(int), False
    rows, routes, dmh = rj[book]
    rows = np.asarray(rows, dtype=np.int64)
    bad = {"length_mismatch": int(not (len(rows) == len(routes) == len(dmh))),
           "duplicate_rows": int(len(rows) - len(np.unique(rows))),
           "rows_not_heldout": len(np.setdiff1d(rows, held)),
           "heldout_rows_missing": len(np.setdiff1d(held, rows))}
    if any(bad.values()):
        raise InputMismatch("ROUTES_INCONSISTENT", bad)
    acc = np.asarray([r["route"] == "EXACT_ACCEPT" for r in routes], dtype=bool)
    cons = np.asarray([-1 if r.get("accepted_consequent") is None else int(r["accepted_consequent"]) for r in routes])
    return rows, acc, cons, np.asarray([int(d) for d in dmh]), True


def fidelity_null(fold_inputs: list[dict], books: list[str], groups: np.ndarray, ev: dict) -> dict:
    """Covered fidelity and coverage of every expected rulebook over the five folds, with the fidelity null under
    patient-block permuted model decisions. fold_inputs[f] = {"routes": routes.json dict, "held": held-out rows,
    "dm": model decision for every cohort row (probs[:, 0] >= t_model of semtra_fold.json)}."""
    extra = sorted({b for fi in fold_inputs for b in fi["routes"]} - set(books))
    if extra:
        raise InputMismatch("UNEXPECTED_ROUTE_BOOK", {"n_unexpected_books": len(extra)})
    rng = np.random.default_rng(ev["boot_seed"] + FID_PERM_SEED_OFFSET)
    outb = {"label": LABEL}
    for book in books:
        parts = [(f,) + fold_book_rows(fi["routes"], book, fi["held"], fi["dm"]) for f, fi in enumerate(fold_inputs)]
        with_book = [p[0] for p in parts if p[5]]
        rows = np.concatenate([p[1] for p in parts])
        acc = np.concatenate([p[2] for p in parts])
        cons = np.concatenate([p[3] for p in parts])
        dm = np.concatenate([p[4] for p in parts])
        fold = np.concatenate([np.full(len(p[1]), p[0]) for p in parts])
        row = {"folds_with_book": with_book,
               "folds_without_book_abstain": [p[0] for p in parts if not p[5]],
               "n_images": len(rows), "images_without_book": int(sum(len(p[1]) for p in parts if not p[5])),
               "accepted": int(acc.sum()), "coverage_image": float(acc.mean()) if len(acc) else None}
        if not with_book:
            row.update(status="NE", reason="rulebook empty in every fold (every held-out image abstains)")
        elif book.startswith("label_companion"):
            row.update(status="not computed", reason="this rulebook explains the reference label, not the model decision")
        elif not acc.any():
            row.update(status="NE", reason="no accepted image")
        else:
            blocks = patient_blocks(fold, groups[rows])
            null = np.full(N_PERM, np.nan)
            for b in range(N_PERM):
                null[b] = fidelity(acc, cons, dm[permute_blocks(blocks, len(rows), rng)])
            row["fid_cov"] = perm_summary(fidelity(acc, cons, dm), null)
        outb[book] = row
    return outb


# ----------------------------------------------------------------------------------------------- I/O helpers
def _ci(reps) -> list:
    lo, hi, _ = EV.ci(reps)
    return [lo, hi]


def oof(cd: Path, coh: pd.DataFrame, K: int, rel: str, col: int | None = None) -> np.ndarray:
    out = None
    for f in range(K):
        P = np.load(cd / f"fold{f}" / rel)
        if P.shape[0] != len(coh) or (out is not None and P.shape[1:] != out.shape[1:]):
            raise InputMismatch("FOLD_ARRAY_SHAPE", {"fold": f, "rows": int(P.shape[0]), "expected": len(coh)})
        if col is not None:
            P = P[:, col]
        if out is None:
            out = np.full(P.shape, np.nan, dtype=np.float64)
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        out[h] = P[h]
    return out


def fold_inputs_for(cd: Path, coh: pd.DataFrame, K: int) -> list[dict]:
    res = []
    for f in range(K):
        held = np.flatnonzero(coh[f"role_f{f}"].to_numpy() == "heldout")
        t = read_json(cd / f"fold{f}" / "semtra" / "semtra_fold.json")["t_model"]
        pr = np.load(cd / f"fold{f}" / "probs.npy")
        if pr.shape[0] != len(coh):
            raise InputMismatch("FOLD_ARRAY_SHAPE", {"fold": f, "rows": int(pr.shape[0]), "expected": len(coh)})
        res.append({"routes": read_json(cd / f"fold{f}" / "semtra" / "routes.json"), "held": held,
                    "dm": (pr[:, 0] >= t).astype(int)})
    return res


def run(cfg: dict, cells: list[str], ctx, log) -> dict:
    p = ensure_dirs(cfg)
    art = p["artifacts"]
    K = cfg["folds"]["n_outer"]
    if K != len(PA.FOLDS):
        raise InputMismatch("FOLD_COUNT", {"n_outer": K})
    ev = cfg["evaluation"]
    adm = PA.require_cells(ctx, cells)               # raises AdmissionError when a requested cell is not admitted
    out = {"label": LABEL, "run_id": cfg["run_id"], "definition": DEFINITION,
           "inventory": {"label": LABEL, "requested_cells": cells,
                         "not_requested": [c for c in CELLS if c not in cells],
                         "admission": {c: {"reason": a["reason"],
                                           "folds": {str(f): r["reason"] for f, r in a["folds"].items()}}
                                       for c, a in adm.items()}},
           "cells": {"label": LABEL}, "h2": {"label": LABEL},
           PS.DIAGNOSTICS: {"label": LABEL, "rho": {}, "rule_fidelity": {}}}
    inputs = {}
    coh = pd.read_parquet(art / cells[0] / "cohort" / "Y_cohort_padchest_gr_train.parquet")
    B = pd.read_parquet(art / cells[0] / "cohort" / "B_padchest_gr_train.parquet")
    if B["sample_id"].tolist() != coh["sample_id"].tolist():
        raise InputMismatch("B_Y_MISALIGNED")
    for c in cells[1:]:
        other = pd.read_parquet(art / c / "cohort" / "Y_cohort_padchest_gr_train.parquet", columns=["sample_id"])
        if other["sample_id"].tolist() != coh["sample_id"].tolist():
            raise InputMismatch("COHORT_COPIES_DIFFER")
    n = len(coh)
    fold_of = np.full(n, -1)
    for f in range(K):
        h = coh[f"role_f{f}"].to_numpy() == "heldout"
        if (fold_of[h] >= 0).any():
            raise InputMismatch("ROW_HELDOUT_TWICE")
        fold_of[h] = f
    held = fold_of >= 0
    groups = coh["patient_id"].to_numpy()
    y = coh["Y_pcgr_core"].to_numpy().astype(float)
    V = {t: B[f"{t}__value"].to_numpy(dtype=np.float64) for t in TARGETS}
    O = {t: (B[f"{t}__state"] == "OBSERVED").to_numpy() for t in TARGETS}
    bs = EV.PatientBootstrap(groups, ev["n_boot"], ev["boot_seed"])
    blocks_all = patient_blocks(fold_of, groups)
    allr = np.ones(n, dtype=bool)
    books = expected_books(cfg)
    data = {}
    for c in cells:
        cd = art / c
        raw = cd / PA.RAW_RESULTS
        tm = read_json(raw / "transition_metrics.json")
        pm = read_json(raw / "predictive_metrics.json")
        names = tm["targets"]
        if any(t not in names for t in TARGETS):
            raise InputMismatch("TARGETS_MISSING", {"n_missing": sum(t not in names for t in TARGETS)})
        status = {r["feature"]: r.get("status") for r in tm["per_feature"]}
        Pr = oof(cd, coh, K, "transition/P_ridge.npy")
        Pm = oof(cd, coh, K, "transition/P_mean.npy")
        pc = oof(cd, coh, K, "probs.npy", col=0)
        if not np.isfinite(pc[held]).all():
            raise InputMismatch("NONFINITE_CORE_PROBABILITY", {"n": int((~np.isfinite(pc[held])).sum())})
        elig = [t for t in TARGETS if status.get(t) == "ESTIMATED"]
        cols = {t: names.index(t) for t in TARGETS}
        errs = {t: errors_for(Pr[:, cols[t]], Pm[:, cols[t]], V[t], O[t], held) for t in TARGETS}
        auc_rep = EV.boot_stat(bs, allr, lambda ix, s=pc: EV.auroc(y[ix], s[ix]))
        data[c] = {"errs": errs, "elig": elig, "pc": pc, "auc_rep": auc_rep}
        for name in ("transition_metrics.json", "predictive_metrics.json"):
            inputs[f"{c}/{PA.RAW_RESULTS}/{name}"] = sha256_file(raw / name)
        est = rho_estimand(errs, bs, elig)
        h1 = {"label": LABEL, "scope": SCOPE, "eligible_targets": elig, "rho": est["rho"],
              "rho_ci": _ci(est["reps"]) if est["reps"] is not None else [None, None],
              "families": {fam: {"rho": v, "ci": _ci(est["family_reps"][fam])} for fam, v in est["families"].items()},
              "targets": est["targets"],
              "s05_primary_rho": tm.get("primary", {}).get("rho"),
              "s05_primary_rho_ci": tm.get("primary", {}).get("rho_ci")}
        if est["reps"] is None:
            h1.update(status="NE", reason="fewer than two geometry families estimable in this cell")
        else:
            s05 = h1["s05_primary_rho"]
            h1["matches_s05_primary"] = bool(s05 is not None and abs(s05 - est["rho"]) < 1e-9)
        spear = {r["feature"]: r.get("spearman") for r in tm["per_feature"] if r["feature"] in TARGETS}
        core = pm.get("core_operating_point", {})
        out["cells"][c] = {
            "label": LABEL, "scope": SCOPE,
            "auroc_per_head": {h: {k: v.get(k) for k in ("auroc", "auroc_ci", "ap", "n_pos", "prevalence")}
                               for h, v in pm["heads"].items()},
            "core_calibration": {k: core.get(k) for k in ("brier", "brier_prevalence", "ece_equal_mass",
                                                         "calibration_intercept_slope")},
            "core_auroc_recomputed": EV.auroc(y, pc), "core_auroc_ci_boot_seed": _ci(auc_rep),
            "folds": [{k: r.get(k) for k in ("fold", "best_epoch", "epochs_run", "heldout_core_auroc", "heldout_n")}
                      for r in pm.get("folds", [])],
            "h1_rho": h1,
            "spearman_diagnostic": {"label": LABEL, "note": "diagnostic only; not the rho estimand", "per_target": spear}}

        # ---- rho permutation null (diagnostic; same estimand, same targets, point estimates only)
        if np.isfinite(est["rho"]):
            rng = np.random.default_rng(ev["boot_seed"] + PERM_SEED_OFFSET)
            null = np.full(N_PERM, np.nan)
            for b in range(N_PERM):
                src = permute_blocks(blocks_all, n, rng)
                pe = {t: errors_for(Pr[src, cols[t]], Pm[:, cols[t]], V[t], O[t], held) for t in elig}
                null[b] = rho_estimand(pe, bs, elig, with_reps=False)["rho"]
            out[PS.DIAGNOSTICS]["rho"][c] = {"label": LABEL, **perm_summary(est["rho"], null)}
        else:
            out[PS.DIAGNOSTICS]["rho"][c] = {"label": LABEL, "status": "NE", "reason": "rho not estimable in this cell"}

        # ---- rule fidelity under permuted model decisions (saved routes only; empty-book folds abstain)
        out[PS.DIAGNOSTICS]["rule_fidelity"][c] = fidelity_null(fold_inputs_for(cd, coh, K), books, groups, ev)
        log.info("%s: rho %.4f %s", c, est["rho"], h1["rho_ci"])

    # ---- H2 contrasts per backbone (estimates with paired intervals)
    for bb, (g, a) in CONTRASTS.items():
        if g not in data or a not in data:
            out["h2"][bb] = {"label": LABEL, "status": "not requested",
                             "reason": f"cell(s) not in the requested scope: {[c for c in (g, a) if c not in data]}"}
            continue
        elig = [t for t in TARGETS if t in data[g]["elig"] and t in data[a]["elig"]]
        fam_ok = [fam for fam, tg in PRIMARY.items() if any(t in elig for t in tg)]
        eg = rho_estimand(data[g]["errs"], bs, elig)
        ea = rho_estimand(data[a]["errs"], bs, elig)
        row = {"label": LABEL, "scope": SCOPE, "contrast": f"{g} - {a}", "common_targets": elig,
               "common_families": fam_ok}
        if eg["reps"] is not None and ea["reps"] is not None:
            d = eg["reps"] - ea["reps"]
            row["rho"] = {"grid": eg["rho"], "gap": ea["rho"], "delta": eg["rho"] - ea["rho"], "delta_ci": _ci(d),
                          "families_delta": {fam: eg["families"][fam] - ea["families"][fam] for fam in fam_ok},
                          "families_delta_ci": {fam: _ci(eg["family_reps"][fam] - ea["family_reps"][fam])
                                                for fam in fam_ok}}
        else:
            row["rho"] = {"status": "NE", "reason": "fewer than two families estimable in both cells"}
        ag, aa = EV.auroc(y, data[g]["pc"]), EV.auroc(y, data[a]["pc"])
        d = data[g]["auc_rep"] - data[a]["auc_rep"]
        row["core_auroc"] = {"grid": ag, "gap": aa, "delta": ag - aa, "delta_ci": _ci(d)}
        out["h2"][bb] = row
    out["_inputs"] = inputs
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cells", nargs="+", required=True, choices=CELLS)
    ap.add_argument("--s03-config", default=str(Path(__file__).resolve().parents[1] / "configs" / "prelim01.yaml"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    p = ensure_dirs(cfg)
    log = get_logger("s12", p["artifacts"] / "s12.log")
    try:
        ctx = PA.build_context(a.s03_config)
        if ctx.paths["artifacts"].resolve() != p["artifacts"].resolve():
            raise PA.AdmissionError("ROOT_MISMATCH", "paths.artifacts differs from the s03 config")
        out = run(cfg, list(a.cells), ctx, log)
    except (PA.AdmissionError, InputMismatch) as exc:
        diag = {"label": LABEL, "step": "s12_factorial", "requested_cells": list(a.cells), "error": exc.code,
                "exception": type(exc).__name__, "counts": getattr(exc, "counts", {}),
                "inventory": getattr(exc, "inventory", None)}
        write_json(p["artifacts"] / "s12_admission_failed.json", diag)
        log.error("s12 stopped: %s %s", type(exc).__name__, exc.code)
        return EXIT_INPUTS
    inputs = out.pop("_inputs")
    PS.write_result(p["results"] / "factorial.json", out)
    log.info("wrote %s (cells %s)", p["results"] / "factorial.json", a.cells)
    write_manifest(p["artifacts"] / "MANIFEST.s12.json", cfg, "s12_factorial", inputs=inputs,
                   outputs={"factorial.json": sha256_file(p["results"] / "factorial.json")},
                   extra={"label": LABEL, "requested_cells": list(a.cells)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
