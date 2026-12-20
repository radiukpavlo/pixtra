"""Synthetic release builders. Each builder mirrors the key tree of one producer file (sources cited in
:mod:`results_pipeline.contracts`) with planted, exactly representable values, so the tests can assert the printed
text. Every file carries ``"synthetic": true`` and a SYNTHETIC label; nothing here is a result.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from results_pipeline.common import (
    CELLS,
    GRID_CELLS,
    ISIC_LESION_TARGETS,
    ISIC_PATTERNS,
    ISIC_PRESENCE_TARGETS,
    ISIC_RHO_TARGETS,
    ISIC_VARIANTS,
)

L_CXR = "preliminary, single seed, development-stage (SYNTHETIC)"
L_ISIC = "exploratory, not pre-registered (SYNTHETIC)"
DEC_SHA = "d" * 64
FREEZE_SHA = "f" * 64
# a stand-in for isic/configs/isic2017.yaml (SYNTHETIC); the receipt binds its bytes as the producer does
CONFIG_BYTES = (b"# SYNTHETIC config\nadjustments:\n  variants: [full, ensemble, full_tta, ensemble_tta]\n"
                b"  primary_classifier: full\n")


def dumps(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("ascii")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# the form every manifest's pass_note must have (Claude main 151043Z section 2: the cut-off binds every release)
PASS_NOTE = "requests/20261120-000000Z_Claude_main_to_standin_integrator_SYNTHETIC_PASS.md (sha256 " + "0" * 64 + ")"


def write_release(root: Path, study: str, point: str, files: dict[str, Any], *, seed: int | None = None,
                  synthetic: bool = True, extra_files: dict[str, bytes] | None = None,
                  release_rule: str = "SYNTHETIC test release") -> Path:
    """Write ``files`` (objects or bytes) and a RELEASE.json listing them; ``extra_files`` are written unlisted."""
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for rp, obj in sorted(files.items()):
        data = obj if isinstance(obj, bytes) else dumps(obj)
        p = root / rp
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        entries.append({"path": rp, "bytes": len(data), "sha256": sha(data)})
    for rp, data in (extra_files or {}).items():
        p = root / rp
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    man = {"schema": "results_pipeline.release/1", "study": study, "point": point, "seed": seed,
           "synthetic": synthetic, "created_utc": "2026-11-20T00:00:00Z",
           "release_rule": release_rule, "pass_note": PASS_NOTE, "files": entries}
    (root / "RELEASE.json").write_bytes(dumps(man))
    return root


# ================================================================================================ CXR
def leaf(v: float, lo: float, hi: float, n: int = 50) -> dict:
    return {"patient_weighted": v, "ci": [lo, hi], "image_level": v, "n": n}


def perm(observed: float, mean: float, lo: float, hi: float) -> dict:
    return {"observed": observed, "n_perm": 1000, "n_finite": 1000, "null_mean": mean, "null_95_range": [lo, hi],
            "p_one_sided": 0.001}


def cxr_factorial(ne_cells: tuple[str, ...] = ()) -> dict:
    cells: dict[str, Any] = {"label": L_CXR}
    diag: dict[str, Any] = {"label": L_CXR, "rho": {}, "rule_fidelity": {}}
    for i, c in enumerate(CELLS):
        h1: dict[str, Any] = {"label": L_CXR, "scope": "s", "eligible_targets": ["t1", "t2"],
                              "rho": 0.3 + 0.05 * i, "rho_ci": [0.25 + 0.05 * i, 0.35 + 0.05 * i],
                              "families": {"union_area": {"rho": 0.3, "ci": [0.2, 0.4]}}, "targets": {},
                              "s05_primary_rho": 0.3 + 0.05 * i, "s05_primary_rho_ci": [0.25, 0.35],
                              "matches_s05_primary": True}
        if c in ne_cells:
            h1.update(rho=None, rho_ci=[None, None], status="NE",
                      reason="fewer than two geometry families estimable in this cell")
            h1.pop("matches_s05_primary")
            diag["rho"][c] = {"label": L_CXR, "status": "NE", "reason": "rho not estimable in this cell"}
        else:
            diag["rho"][c] = {"label": L_CXR, **perm(0.3 + 0.05 * i, 0.002 * (i + 1), -0.02, 0.03)}
        cells[c] = {
            "label": L_CXR, "scope": "s",
            "auroc_per_head": {
                "Y_pcgr_core": {"auroc": 0.8 + 0.01 * i, "auroc_ci": [0.77 + 0.01 * i, 0.83 + 0.01 * i],
                                "ap": 0.5 + 0.01 * i, "n_pos": 300, "prevalence": 0.25},
                "Y_aux_effusion": {"auroc": 0.7 + 0.01 * i, "auroc_ci": [0.66, 0.74], "ap": 0.3, "n_pos": 80,
                                   "prevalence": 0.07}},
            "core_calibration": {"brier": 0.1 + 0.01 * i, "brier_prevalence": 0.19, "ece_equal_mass": 0.02 + 0.005 * i,
                                 "calibration_intercept_slope": [0.01, 0.98]},
            "core_auroc_recomputed": 0.8 + 0.01 * i, "core_auroc_ci_boot_seed": [0.77, 0.83],
            "folds": [{"fold": k, "best_epoch": 9, "epochs_run": 12, "heldout_core_auroc": 0.8, "heldout_n": 100 + k}
                      for k in range(5)],
            "h1_rho": h1,
            "spearman_diagnostic": {"label": L_CXR, "note": "diagnostic only", "per_target": {"t1": 0.4}}}
        diag["rule_fidelity"][c] = {"primary_shared_geometry": {"folds_with_book": [0, 1, 2, 3, 4], "folds_without_book_abstain": [],
                                                  "n_images": 500, "images_without_book": 0, "accepted": 400,
                                                  "coverage_image": 0.8, "fid_cov": perm(0.9, 0.5, 0.45, 0.55)}}
    h2 = {"label": L_CXR,
          "convnext_tiny": {"label": L_CXR, "scope": "s", "contrast": "cnxt_grid - cnxt_gap", "common_targets": ["t1"],
                            "common_families": ["union_area"],
                            "rho": {"grid": 0.3, "gap": 0.18, "delta": 0.12, "delta_ci": [0.05, 0.19],
                                    "families_delta": {}, "families_delta_ci": {}},
                            "core_auroc": {"grid": 0.8, "gap": 0.796, "delta": 0.004, "delta_ci": [-0.01, 0.02]}},
          "resnet50": {"label": L_CXR, "scope": "s", "contrast": "rn50_grid - rn50_gap", "common_targets": ["t1"],
                       "common_families": ["union_area"],
                       "rho": {"grid": 0.4, "gap": 0.48, "delta": -0.08, "delta_ci": [-0.15, -0.01],
                               "families_delta": {}, "families_delta_ci": {}},
                       "core_auroc": {"grid": 0.82, "gap": 0.822, "delta": -0.002, "delta_ci": [-0.02, 0.016]}}}
    return {"synthetic": True, "label": L_CXR, "run_id": "prelim01", "definition": {"label": L_CXR},
            "inventory": {"label": L_CXR, "requested_cells": list(CELLS), "not_requested": [], "admission": {}},
            "cells": cells, "h2": h2, "permutation_control_diagnostics": diag}


def cxr_grid_vs_gradcam() -> dict:
    cells: dict[str, Any] = {"label": L_CXR}
    for i, c in enumerate(CELLS):
        grid = c in GRID_CELLS
        metrics = {"gradcam_cell_hit": leaf(0.62, 0.55, 0.69), "gradcam_pixel_hit": leaf(0.6 + 0.01 * i, 0.5, 0.7),
                   "gradcam_centroid_err": leaf(0.12, 0.1, 0.14), "gradcam_mass_share": leaf(0.4, 0.35, 0.45)}
        if grid:
            metrics.update(grid_cell_hit=leaf(0.7 + 0.01 * i, 0.6, 0.8), grid_centroid_err=leaf(0.09, 0.07, 0.11),
                           grid_mass_share=leaf(0.45, 0.4, 0.5))
        keys = list(metrics)
        rand = {"label": L_CXR}
        for v in ("head", "head_last_stage"):
            r = {k: leaf(0.2 if "hit" in k else 0.3, 0.1, 0.3) for k in keys}
            if grid:
                r["grid_cell_hit"] = leaf(0.25, 0.15, 0.35)
            rand[v] = {"n_images": 120, "n_patients": 110, "n_zero_maps_randomised": {},
                       "trained": dict(metrics), "randomised": r,
                       "change_trained_minus_randomised": {k: leaf(0.3, 0.2, 0.4) for k in keys}}
        cell = {"label": L_CXR, "folds_used": [0, 1, 2, 3, 4], "n_images": 120, "n_patients": 110,
                "n_excluded_core_finding_unboxed": 3, "n_zero_maps": {"gradcam": 0},
                "metrics": metrics, "baseline_centre": {"pixel_hit": leaf(0.35, 0.3, 0.4)},
                "baseline_uniform_supplementary": {"cell_hit": leaf(0.2, 0.15, 0.25),
                                                   "pixel_hit": leaf(0.2, 0.15, 0.25),
                                                   "centroid_err": leaf(0.2, 0.18, 0.22),
                                                   "mass_share": leaf(0.25, 0.2, 0.3)},
                "s07_hit_gradcam_argmax_crosscheck": 0.6, "randomisation_control": rand}
        if grid:
            cell["paired_grid_minus_gradcam"] = {"mass_share_grid_minus_gradcam": leaf(0.05, 0.01, 0.09)}
        cells[c] = cell
    return {"synthetic": True, "label": L_CXR, "run_id": "prelim01", "definition": {}, "cells": cells}


def cxr_allocation() -> dict:
    return {"synthetic": True, "schema": "prelim01.allocation_receipt/1", "label": L_CXR,
            "read_utc": "2026-11-22T13:00:00Z", "n_validation_studies_public": 600, "n_select_patients": 280,
            "n_select_studies": 300, "n_select_images": 310, "n_qc_excluded_select": 4}


# The synthetic rulebook card (rulebook_card.py): two rules and the default, in first-match order; per rule the
# predicate names, consequent, selection-half tier, share_decided and precision (rule 2 matched nothing: NE).
CARD_RULES = ((["SYNTH_feat_a == present"], 1, "CERTIFIED", 0.4, 0.95),
              (["SYNTH_feat_b <= 0.5", "SYNTH_feat_c > 2"], 0, "PROVISIONAL", 0.0, None),
              ([], 0, "UNCERTIFIED", 0.6, 0.7))
CARD_LABELS = {"0": "SYNTH_class_0", "1": "SYNTH_class_1"}


def _formal(names: list[str], consequent: int) -> str:
    lhs = " AND ".join(f"({n})" for n in names) if names else "TRUE"
    return f"{lhs} => d_model[Y_pcgr_core] = {consequent}"


def cxr_frozen(cell: str) -> dict:
    rules = [{"index": i, "names": names, "consequent": c, "is_default": not names, "formal": _formal(names, c),
              "level": None, "predicates": []} for i, (names, c, *_rest) in enumerate(CARD_RULES)]
    return {"synthetic": True, "schema": "prelim01.frozen_rules/1", "nested_schema": "prelim01.frozen_rules.nested/1",
            "label": L_CXR, "cell": cell, "head": "Y_pcgr_core", "rulebook_sha256": "a" * 64,
            "rulebook": {"class_labels": dict(CARD_LABELS), "n_rules": len(CARD_RULES) - 1, "rules": rules},
            "cross_validated": {"status": "DONE", "fidelity": 0.9}, "full_train_bundle": {"n_epochs": 12}}


def cxr_card_records() -> list[dict]:
    out = []
    for i, (names, c, tier, share, prec) in enumerate(CARD_RULES):
        matched = 0 if prec is None else 30
        out.append({"position": i + 1, "rule_id": None, "sentence": "s", "formal": _formal(names, c),
                    "consequent": c, "ladder_level": 1, "tier": tier,
                    "valsel": {"matched": matched, "correct": 0 if prec is None else 28, "precision": prec,
                               "wilson_lb": None if prec is None else 0.8, "wilson_ub": None if prec is None else 0.99,
                               "share_decided": share, "ne_reason": "ZERO_SUPPORT" if prec is None else None}})
    return out


def route(fid: float, cov: float, lo: float, hi: float) -> dict:
    return {"n": 100, "N": 400, "agree": 90, "fidelity": fid, "fidelity_ci95": [fid - 0.04, fid + 0.03],
            "coverage": cov, "coverage_ci95": [lo, hi], "faithful_coverage": 0.2, "faithful_coverage_ci95": [0.1, 0.3],
            "n_d1": 50, "agree_d1": 45, "n_d0": 50, "agree_d0": 45, "balanced_fidelity": 0.9,
            "balanced_fidelity_ci95": [0.85, 0.95], "ne_reason": None}


def cxr_rules_valsel(cell: str, i: int, alloc_sha: str, frozen_sha: str) -> dict:
    *rules, default = cxr_card_records()
    return {"synthetic": True, "schema": "prelim01.rule_certification/1", "label": L_CXR,
            "tier_word": "CERTIFIED (preliminary; selection half)", "partition": "validation_select", "cell": cell,
            "head": "Y_pcgr_core", "consequent": "d_model_full_train", "frozen_rules_sha256": frozen_sha,
            "allocation_receipt_sha256": alloc_sha, "code_commit": "0" * 40, "N": 400, "n_select_studies": 300,
            "n_select_patients": 280, "n_select_images": 310, "n_qc_excluded": 4, "n_rules": 5 + i, "rules": rules,
            "default_rule": default,
            "tier_counts_nondefault": {"CERTIFIED": 2, "PROVISIONAL": 1, "UNCERTIFIED": 2 + i},
            "certified_rules_by_class_all": {"positive": 1, "negative": 1}, "n_certified_minority_all": 0,
            "n_rules_zero_matched": 0,
            "routes": {"certified": route(0.95, 0.4, 0.35, 0.45), "provisional": route(0.8, 0.1, 0.05, 0.15),
                       "uncertified": route(0.7, 0.25, 0.2, 0.3), "default": route(0.6, 0.25, 0.2, 0.3),
                       "overall": route(0.9, 1.0, 1.0, 1.0)},
            "conflict_encounter_rate": 0.01, "conflict_encounter_count": 4, "conflict_encounter_rate_ci95": [0.0, 0.02],
            "unstable_estimate_by_route": {}, "baselines": {"cart": {}, "one_r": {}, "majority": {}},
            "not_computed": ["semantic_support"], "not_estimable": []}


def cxr_ensemble(cell: str, alloc_sha: str, frozen_sha: str, primary_sha: str) -> dict:
    return {"synthetic": True, "schema": "prelim01.rule_certification_ensemble/1", "label": L_CXR, "cell": cell,
            "frozen_rules_sha256": frozen_sha, "allocation_receipt_sha256": alloc_sha,
            "primary_certification_sha256": primary_sha, "code_commit": "0" * 40,
            # prelim_certify.py:291-298: N, rules, default_rule and the SUMMARY_KEYS (168-170)
            "ensemble_sensitivity": {"N": 400, "n_rules": 6, "tier_counts_nondefault": {"CERTIFIED": 3,
                                                                                       "PROVISIONAL": 1,
                                                                                       "UNCERTIFIED": 2},
                                     "routes": {"overall": route(0.89, 1.0, 1.0, 1.0),
                                                "certified": route(0.94, 0.45, 0.4, 0.5)}},
            "per_fold_diagnostic": {"descriptive": True, "folds": [], "fidelity_min": 0.85, "fidelity_max": 0.92}}


def cxr_receipt(mode: str, entries: dict[str, str | None], alloc_sha: str, key: str,
                frozen: dict[str, str]) -> dict:
    """prelim_infer.py:367-371 and 429-434: every receipt cell (NOT_RUN too) names its frozen rulebook hash;
    files.results lists the result files of the DONE cells."""
    cells = {c: ({"combination": {}, "status": "DONE", "N": 400, key: s} if s else
                 {"combination": {}, "status": "NOT_RUN"}) for c, s in entries.items()}
    suffix = ".json" if mode == "primary" else ".ensemble.json"
    return {"synthetic": True, "schema": "prelim01.c5_receipt/1", "label": L_CXR, "mode": mode,
            "code_commit": "0" * 40, "allocation_receipt_sha256": alloc_sha,
            "frozen_rules_sha256": {c: frozen[c] for c in entries}, "runtime": {}, "cells": cells,
            "files": {"inference": [], "results": [f"rules_valsel_{c}{suffix}" for c, s in entries.items() if s]}}


def cxr_ops() -> dict:
    return {"synthetic": True, "schema": "results_pipeline.ops_summary/1", "study": "cxr_prelim", "label": L_CXR,
            "created_utc": "2026-11-23T00:00:00Z", "source": "SYNTHETIC",
            "fits": {"planned": 24, "completed": 24, "not_run": []},
            "gpu_hours": {"total": 61.5, "per_fit_min": 2.4, "per_fit_max": 3.9, "unit": "GPU-hours"},
            "node_hours": {"total": None},
            "run_dates": {"first_utc": "2026-11-18T10:00:00Z", "last_utc": "2026-11-21T08:00:00Z"},
            "resumes": [{"fit": "cnxt_grid/fold3", "utc": "2026-11-18T18:21:00Z", "cause": "GPU fault",
                         "resumed_epoch": 2},
                        {"fit": "cnxt_grid/fold3", "utc": "2026-11-18T19:31:00Z", "cause": "power loss",
                         "resumed_epoch": 5},
                        {"fit": "cnxt_gap/fold0", "utc": "2026-11-19T08:41:00Z", "cause": "power loss",
                         "resumed_epoch": 12}]}


# PI FINAL 0736 decision 4: the s09 eligible-only block (s09_review_checks.py:27-47 at 63d22e6); made-up counts
ELIG_COMPUTED_COUNTS = {"box_union_fraction": 5, "box_centroid_x": 2, "box_centroid_y": 0, "box_band_top_fraction": 0,
                        "box_band_middle_fraction": 5, "box_band_bottom_fraction": 4}
ELIG_EMPTY_COUNTS = {"box_union_fraction": 2, "box_centroid_x": 0, "box_centroid_y": 1, "box_band_top_fraction": 0,
                     "box_band_middle_fraction": 4, "box_band_bottom_fraction": 3}


def eligible_block(empty: bool) -> dict:
    if empty:
        return {"eligible_in_all_folds": dict(ELIG_EMPTY_COUNTS), "families": [], "rho": None, "ci": None,
                "per_family": {}}
    return {"eligible_in_all_folds": dict(ELIG_COMPUTED_COUNTS), "families": ["union_area", "bands"], "rho": 0.18,
            "ci": [0.1, 0.25], "per_family": {"union_area": 0.21, "bands": 0.15}}


def cxr_review_checks(cell: str, block: Any) -> dict:
    """The s15 reported copy of s09 (s15_prelim_cell_results.py:34-44 at 63d22e6); only the eligible-only block."""
    return {"label": L_CXR, "scope": "s", "cell": cell, "source_step": "s09", "source_sha256": "0" * 64,
            "adapter": "a", "dropped_key_paths": [], "renamed_keys": [], "data": {"eligible_only_primary": block}}


def cxr_c3agg_release(root: Path, *, ne_cells: tuple[str, ...] = (), synthetic: bool = True,
                      eligible_empty: tuple[str, ...] = ("rn50_grid", "rn50_gap"),
                      review_checks: dict[str, Any] | None = None) -> Path:
    files = {"results/factorial.json": cxr_factorial(ne_cells), "results/grid_vs_gradcam.json": cxr_grid_vs_gradcam(),
             "OPS_SUMMARY.json": cxr_ops()}
    for c in CELLS:
        files[f"results/{c}/review_checks.json"] = cxr_review_checks(c, eligible_block(c in eligible_empty))
    for path, doc in (review_checks or {}).items():                  # overrides; None drops the file
        if doc is None:
            files.pop(path)
        else:
            files[path] = doc
    return write_release(root, "cxr_prelim", "c3agg", files, synthetic=synthetic)


def cxr_c5_files(not_run: tuple[str, ...] = ()) -> dict[str, Any]:
    alloc = dumps(cxr_allocation())
    files: dict[str, Any] = {"vsel/allocation_receipt.json": alloc}
    shas: dict[str, str | None] = {}
    frozen: dict[str, str] = {}
    for i, c in enumerate(CELLS):
        fr = dumps(cxr_frozen(c))
        files[f"{c}/g3/PRELIM_FROZEN_RULES_{c}.json"] = fr
        frozen[c] = sha(fr)
        if c in not_run:
            shas[c] = None
            continue
        cert = dumps(cxr_rules_valsel(c, i, sha(alloc), sha(fr)))
        files[f"results/g3/rules_valsel_{c}.json"] = cert
        shas[c] = sha(cert)
    files["vsel/inference/INFERENCE_RECEIPT.json"] = cxr_receipt("primary", shas, sha(alloc), "certification_sha256",
                                                                 frozen)
    return files


def cxr_c5_release(root: Path, *, not_run: tuple[str, ...] = ()) -> Path:
    return write_release(root, "cxr_prelim", "c5_primary", cxr_c5_files(not_run))


def cxr_ensemble_release(root: Path, primary_files: dict[str, Any], cells: tuple[str, ...] = ("cnxt_grid",)) -> Path:
    alloc = primary_files["vsel/allocation_receipt.json"]
    files: dict[str, Any] = {}
    shas: dict[str, str | None] = {}
    for c in CELLS:
        if c not in cells:
            shas[c] = None
            continue
        fr = primary_files[f"{c}/g3/PRELIM_FROZEN_RULES_{c}.json"]
        prim = primary_files[f"results/g3/rules_valsel_{c}.json"]
        e = dumps(cxr_ensemble(c, sha(alloc), sha(fr), sha(prim)))
        files[f"results/g3/rules_valsel_{c}.ensemble.json"] = e
        shas[c] = sha(e)
    frozen = {c: sha(primary_files[f"{c}/g3/PRELIM_FROZEN_RULES_{c}.json"]) for c in CELLS}
    files["vsel/inference/ENSEMBLE_RECEIPT.json"] = cxr_receipt("ensemble", shas, sha(alloc), "ensemble_sha256",
                                                                frozen)
    return write_release(root, "cxr_prelim", "c5_ensemble", files)


# ================================================================================================ ISIC
def iv(v: float, lo: float, hi: float, **extra: Any) -> dict:
    return {"value": v, "ci95": [lo, hi], "interval_ne": False, "n_finite_replicates": 40, "n_ne_replicates": 0,
            **extra}


def sci(v: float, lo: float, hi: float) -> dict:
    return iv(v, lo, hi, n_rows=400)


def gw(v: float, lo: float, hi: float) -> dict:
    return iv(v, lo, hi, n_rows=400, n_ne=0)


NE = {"value": None, "ne": True}


def region(mass: float, point: float) -> dict:
    return {"n_images": 400, "n_zero_positive_mass_ne": 0, "mass_share": gw(mass, mass - 0.03, mass + 0.03),
            "pointing": gw(point, point - 0.05, point + 0.05),
            "centre_baseline": {"mass_share": gw(0.2, 0.18, 0.22), "mass_share_grid": 4,
                                "pointing": gw(0.5, 0.45, 0.55), "pointing_source": "full_resolution_mask_centre_pixel"},
            "uniform_baseline": {"mass_share": gw(0.3, 0.28, 0.32), "pointing": gw(0.3, 0.25, 0.35)}}


def loc(r: int, lesion: float) -> dict:
    out: dict[str, Any] = {"resolution": r, "n_maps": 400, "lesion": region(lesion, 0.8)}
    for k, q in enumerate(ISIC_PATTERNS):
        out[q] = region(0.1 + 0.02 * k, 0.3)
    return out


def paired_regions(mass: float) -> dict:
    regions = ["lesion", *ISIC_PATTERNS]
    return {q: {"n_images": 400, "mass_share": gw(mass, mass - 0.04, mass + 0.04), "pointing": gw(0.0, -0.1, 0.1)}
            for q in regions}


# all 23 targets of B (adapter.py:306-319): two NE rho_ISIC targets, plus one NE lesion and one NE presence target
# that isic-ne-targets must NOT count (integrator ruling H4)
NE_TARGETS = {"milia_like_cysts_centroid_x": ["observed_groups_below_20"],
              "streaks_peripheral_share": ["not_fitted_in_every_fit", "baseline_error_not_positive"],
              "lesion_centroid_y": ["observed_groups_below_20"],
              "negative_network_present": ["not_fitted_in_every_fit"]}


def rho_mae(agg: float) -> dict:
    targets = {t: ({"estimable": False, "ne_reasons": NE_TARGETS[t], "n_rows": 12, "n_groups": 11, "mae_ridge": 0.2,
                    "mae_mean": 0.2, "rho": NE} if t in NE_TARGETS else
                   {"estimable": True, "ne_reasons": [], "n_rows": 400, "n_groups": 380, "mae_ridge": 0.1,
                    "mae_mean": 0.13, "rho": iv(0.23, 0.15, 0.3)})
               for t in (*ISIC_LESION_TARGETS, *ISIC_RHO_TARGETS, *ISIC_PRESENCE_TARGETS)}
    return {"targets": targets, "families": {"area": {"estimable": True, "targets": ["t"], "rho": iv(0.2, 0.1, 0.3)}},
            "aggregate": {"estimable": True, "families": ["area", "centroid"], "n_targets": 6, "kind": "mae",
                          "note": "lesion family reported separately", "rho": iv(agg, agg - 0.05, agg + 0.05)}}


def classification(base: float) -> dict:
    return {"Y_melanoma": {"n_rows": 400, "n_positive": 80, "auroc": sci(base, base - 0.04, base + 0.04),
                           "ap": sci(0.5, 0.4, 0.6), "brier": sci(0.12, 0.1, 0.14),
                           "ece_equal_mass": sci(0.03, 0.02, 0.05), "calibration_intercept": sci(0.0, -0.1, 0.1),
                           "calibration_slope": sci(1.0, 0.8, 1.2), "sensitivity": sci(0.7, 0.6, 0.8),
                           "specificity": sci(0.8, 0.75, 0.85)},
            "Y_seborrheic_keratosis": {"n_rows": 400, "n_positive": 50, "auroc": sci(base + 0.05, base, base + 0.1),
                                       "ap": sci(0.4, 0.3, 0.5)}}


def fold(k: int) -> dict:
    rules = [{"rule_id": f"r{j}", "consequent": j % 2} for j in range(3 + k % 2)]
    return {"fold": k, "decision_record_sha256": "e" * 64, "T0": 0.5, "t_model": 0.5, "n_fit": 1200, "n_select": 200,
            "n_gate": 200, "n_heldout": 400 + k, "transition": {"rank": 10, "explained": 0.9, "fitted": [], "lambda": {}},
            "decoders": {}, "rulebook_sha256": "b" * 64,
            "rulebook": {"rules": rules, "default": {"consequent": 0}, "attributes": []}, "gate": [],
            "gate_tier_counts": {"CERTIFIED": 1 + k % 3, "UNCERTIFIED": 1, "PROVISIONAL": 0}, "baselines": {}}


def isic_train_cell(c: str, i: int, seed: int) -> dict:
    s = 0.001 * (seed - 1)
    lz: dict[str, Any] = {"gradcam": loc(16, 0.5 + 0.01 * i + s),
                          "randomisation_gradcam": {v: paired_regions(-0.1) for v in ("head", "head_last_stage")}}
    if c in GRID_CELLS:
        lz["grid"] = loc(4, 0.55 + 0.01 * i + s)
        lz["grid_minus_gradcam_4x4"] = paired_regions(0.05)
        lz["randomisation_grid"] = {"head": paired_regions(-0.1), "head_last_stage": paired_regions(-0.2)}
    return {"synthetic": True, "cell": c, "scope": "cross-fitted (SYNTHETIC)", "n_images": 2000, "n_groups": 1950,
            "folds": [fold(k) for k in range(5)], "rho_mae": rho_mae(0.25 + 0.02 * i + s), "rho_rmse": rho_mae(0.2),
            "pinv_comparator": {},
            "presence_decoding": {f"{q}_present": {"auroc": sci(0.6 + 0.05 * k, 0.55, 0.8),
                                                   "brier": sci(0.2, 0.15, 0.25), "prevalence": 0.3}
                                  for k, q in enumerate(ISIC_PATTERNS)},
            "classification": classification(0.78 + 0.01 * i + s),
            "rules": {"routes_heldout": {"fidelity": sci(0.88, 0.85, 0.91), "balanced_fidelity": sci(0.8, 0.75, 0.85),
                                         "coverage_by_rules": sci(0.6, 0.55, 0.65),
                                         "qualified_coverage": sci(0.42, 0.38, 0.46)},
                      "qualified_means": "gate-CERTIFIED (first fired rule, fold gate)",
                      "baselines_heldout": {b: {"fidelity": sci(0.8, 0.76, 0.84), "balanced_fidelity": sci(0.7, 0.65, 0.75)}
                                            for b in ("cart", "one_r", "majority")}},
            "localisation": lz, "reporting_sd": "mean_of_fold_fit_sd_ddof0",
            "analysis_decisions_sha256": DEC_SHA, "label": L_ISIC, "fold_complete_receipts_sha256": ["c" * 64] * 5}


def criteria(met2: bool = True) -> dict:
    return {"1_qualified_rules_for_both_classes": {"per_class": {"0": True, "1": True}, "met": True, "label": "q"},
            "2_balanced_fidelity_lower_bound_ge_0.70": {"lower_bound": 0.72 if met2 else 0.6, "threshold": 0.7,
                                                        "source": "s", "met": met2, "ne": False,
                                                        "ne_counts_as": "not met", "label": "q"},
            "3_qualified_coverage": {"reported": sci(0.38, 0.33, 0.43), "threshold": None, "label": "q"},
            "not_computed": {"1_minority": "plan"}}


def isic_test_cell(c: str, i: int, seed: int) -> dict:
    s = 0.001 * (seed - 1)
    info = {"model": "full-train model", "view": "identity", "variants": ["head", "head_last_stage"], "seed": 1017,
            "repeats": 1, "rows": "test melanoma positives of this subset", "n_melanoma_positives": 117}
    lz: dict[str, Any] = {"model": "full-train model, identity view", "gradcam": loc(16, 0.48 + 0.01 * i + s),
                          "randomisation_gradcam": {**info, "change": {"head": paired_regions(-0.1),
                                                                       "head_last_stage": paired_regions(-0.12)}}}
    if c in GRID_CELLS:
        lz["grid"] = loc(4, 0.53 + 0.01 * i + s)
        lz["grid_minus_gradcam_4x4"] = paired_regions(0.04)
        lz["randomisation_grid"] = {**info, "change": {"head": paired_regions(-0.1),
                                                       "head_last_stage": paired_regions(-0.15)}}
    return {"n_images": 600, "rho_mae": rho_mae(0.22 + 0.02 * i + s), "rho_rmse": rho_mae(0.2), "pinv_comparator": {},
            "presence_decoding": {}, "classification": {v: classification(0.8 + 0.01 * i + 0.002 * j + s)
                                                        for j, v in enumerate(ISIC_VARIANTS)},
            "localisation": lz,
            "rules": {"routes": {"fidelity": sci(0.86, 0.83, 0.89), "balanced_fidelity": sci(0.8, 0.72, 0.88),
                                 "coverage_by_rules": sci(0.55, 0.5, 0.6), "qualified_coverage": sci(0.38, 0.33, 0.43)},
                      "qualified_means": "q", "label": "q", "caveat": "c", "criteria": criteria(),
                      "baselines": {}}}


def ne_obj(reason: str) -> dict:
    return {"value": None, "ne": True, "n_images": 0, "reason": reason}


def isic_test_results(seed: int, empty_clean: bool = False, test_cache_sha: str = "9" * 64) -> dict:
    fac = {"convnext_tiny": {"contrast": "cnxt_grid - cnxt_gap", "primary": True,
                             "mae": {"kind": "mae", "estimable": True, "delta": iv(0.05, 0.0, 0.1)}, "rmse": {}},
           "resnet50": {"contrast": "rn50_grid - rn50_gap", "primary": False,
                        "mae": {"kind": "mae", "estimable": True, "delta": iv(-0.02, -0.07, 0.03)}, "rmse": {}}}
    full = {"cells": {c: isic_test_cell(c, i, seed) for i, c in enumerate(CELLS)}, "factorial": fac, "n_images": 600}
    if empty_clean:
        reason = "the subset has no image (n_images 0)"
        e = ne_obj(reason)
        cells = {}
        for c in CELLS:
            lz = {"model": "full-train model, identity view", "gradcam": e, "randomisation_gradcam": e}
            if c in GRID_CELLS:
                lz.update(grid=e, grid_minus_gradcam_4x4=e, randomisation_grid=e)
            cells[c] = {"n_images": 0, "ne": True, "reason": reason, "rho_mae": e, "rho_rmse": e,
                        "pinv_comparator": e, "presence_decoding": e,
                        "classification": {v: e for v in ISIC_VARIANTS}, "localisation": lz,
                        "rules": {"routes": e, "criteria": criteria(False), "baselines": {}}}
        clean = {"cells": cells, "n_images": 0, "ne": True, "reason": reason,
                 "factorial": {bb: {"contrast": "x", "primary": bb == "convnext_tiny", "mae": e, "rmse": e}
                               for bb in ("convnext_tiny", "resnet50")}}
    else:
        clean = {"cells": {c: isic_test_cell(c, i, seed) for i, c in enumerate(CELLS)}, "factorial": fac, "n_images": 598}
    return {"synthetic": True, "scope": "SYNTHETIC test opening", "primary": "full_split",
            "sensitivity": "clean_subset (no detected duplicate link to train)",
            "duplicate_audit": {"max_hamming": 6, "policy": "p",
                                "test_train": {"n_pairs": 3, "n_linked_test_images": 2, "n_linked_train_images": 2},
                                "test_validation": {"n_pairs": 1, "n_linked_test_images": 1,
                                                    "n_linked_validation_images": 1},
                                "n_test_images": 600, "n_clean_subset": 0 if empty_clean else 598},
            "freeze_receipt_sha256": FREEZE_SHA, "analysis_decisions_sha256": DEC_SHA,
            "test_cache_receipt_sha256": test_cache_sha, "results": {"full_split": full, "clean_subset": clean},
            "label": L_ISIC}


def opening(name: str, record: str, **body: Any) -> dict:
    return {"synthetic": True, "schema": "isic2017.opening_record/1", "record": record, "name": name,
            "utc": "2026-11-23T10:00:00Z", **body, "label": L_ISIC}


def cache_receipt(split: str, n: int) -> dict:
    agg: dict[str, Any] = {"n_images": n, "expected_images": n, "matches_expected": True,
                           "diagnosis_counts": {}, "n_groups": n - 50,
                           "group_size_histogram": {"1": n - 104, "2": 48, "3": 2}, "pattern_present_counts": {},
                           "groups_with_conflicting_diagnoses": 1}
    if split == "train":
        agg["fold_melanoma_support"] = {f"f{k}": {"fit": 250, "select": 40, "gate": 40, "heldout": 70 + k}
                                        for k in range(5)}
    return {"synthetic": True, "schema": "isic2017.cache_receipt/2", "split": split, "aggregates": agg,
            "label": L_ISIC}


def figure_selection() -> dict:
    def img(n: int, lic: str, att: str) -> dict:
        return {"isic_id": f"SYNTH_S{n:03d}", "copyright_license": lic, "attribution": att,
                "retrieved_utc": "2026-11-19T11:00:00Z", "http_status": 200, "response_sha256": "1" * 64}
    # review M1: archive attributions carry non-ASCII text (an accented i, a copyright sign)
    clinic = "Hospital Cl" + chr(0xED) + "nic de Barcelona " + chr(0xA9)
    strata = {"melanoma": {"main": [img(1, "CC-0", "Anonymous")], "supplement": [img(2, "CC-BY", "A & B_C")],
                           "disposition": "ok", "n_eligible": 10, "n_candidates": 2},
              "seborrheic_keratosis": {"main": [img(3, "CC-BY", clinic)], "supplement": [], "disposition": "ok"},
              "nevus": {"main": [img(4, "CC-BY", "Clinic 50%")], "supplement": [], "disposition": "ok"}}
    return {"synthetic": True, "schema": "isic2017.figure_selection/2", "created_utc": "2026-11-19T11:00:00Z",
            "label": L_ISIC, "rule": "fixed outcome-independent walk (SYNTHETIC)", "sources": {}, "strata": strata,
            "queried": []}


# ------------------------------------------------------------------ seeds 2-3 (PI FINAL 1642 B; ISIC lane d32998dd)
SENS_FREEZE_SHA = "5" * 64
SEED_SCHEMA = "isic2017.seed_sensitivity/1"
SIDE_OK = {"train": "estimated", "val": "evaluated", "test": "evaluated"}


def val_cell(seed: int, i: int) -> dict:
    """One full-train model's validation block (validation_pass.py:325-346 / 405-425): its rulebook and the per-rule
    descriptive agreement; 2 + i + seed rules, of which 1 + (seed + i) % 3 meet the thresholds (default rule never)."""
    n = 2 + i + seed
    meets = 1 + (seed + i) % 3

    def agree(j: int) -> dict:
        return {"rule": f"r{j}" if j < n else "default", "consequent": j % 2, "matched": 40, "agree": 36,
                "agreement": 0.9, "wilson95": [0.77, 0.96], "label": "q",
                "meets_tier_thresholds_descriptively": j < meets}

    return {"variants": {v: {"temperatures": [1.1, 0.9], "t_model": 0.4 + 0.01 * seed} for v in ("full", "full_tta")},
            "decision_record_sha256": "e" * 64, "decoders": {},
            "rulebook": {"rules": [{"rule_id": f"r{j}", "consequent": j % 2} for j in range(n)],
                         "default": {"consequent": 0}, "attributes": []},
            "validation_agreement": {"full_split": [agree(j) for j in range(n + 1)],
                                     "clean_subset": [agree(j) for j in range(n + 1)]},
            "agreement_label": "q"}


def not_evaluated(status: str) -> dict:
    out: dict[str, Any] = {"status": status, "evaluated": False}
    if status == "evaluation_failed":                   # integrator ruling L1 (233940Z): marked, never a number
        out["error_class"] = "RuntimeError"
    return out


def seed_test_cell(c: str, i: int, seed: int) -> dict:
    """test_opening.py:299-345: classification (full, full_tta), localisation and rules of one full-train model."""
    full = isic_test_cell(c, i, seed)
    s = 0.001 * (seed - 1)
    return {"status": "evaluated", "n_images": 600,
            "classification": {v: classification(0.8 + 0.01 * i + 0.002 * j + s) for j, v in
                               ((0, "full"), (2, "full_tta"))},
            "localisation": full["localisation"], "rules": full["rules"]}


def seed_files(atr_sha: str, status: dict[tuple[int, str, str], str]) -> tuple[dict[str, Any], bytes, bytes]:
    """(train-side files of seeds 2-3 with their receipt, SENSITIVITY_SEEDS_RESULTS bytes, TEST_SENSITIVITY_SEEDS
    bytes). ``status[(seed, side, cell)]`` overrides the default estimated / evaluated."""
    def st(seed: int, side: str, c: str) -> str:
        return status.get((seed, side, c), SIDE_OK[side])

    files: dict[str, Any] = {}
    outputs: dict[str, str] = {}
    rseeds: dict[str, Any] = {}
    vseeds: dict[str, Any] = {}
    tseeds: dict[str, Any] = {"full_split": {}, "clean_subset": {}}
    for seed in (2, 3):
        key = f"seed{seed}"
        rcells, vcells, tcells = {}, {}, {}
        for i, c in enumerate(CELLS):
            rcells[c] = {"status": st(seed, "train", c)}
            if st(seed, "train", c) == "estimated":
                b = dumps({**isic_train_cell(c, i, seed), "seed": seed, "role": "sensitivity"})
                files[f"results/seed_sensitivity/{key}/{c}.json"] = b
                outputs[f"{key}/{c}.json"] = sha(b)
            vcells[c] = ({"status": "evaluated", **val_cell(seed, i)} if st(seed, "val", c) == "evaluated"
                         else not_evaluated(st(seed, "val", c)))
            tcells[c] = (seed_test_cell(c, i, seed) if st(seed, "test", c) == "evaluated"
                         else not_evaluated(st(seed, "test", c)))
        backbones = [bb for bb, cs in (("convnext_tiny", ("cnxt_grid", "cnxt_gap")),
                                       ("resnet50", ("rn50_grid", "rn50_gap")))
                     if all(rcells[c]["status"] == "estimated" for c in cs)]
        if backbones:
            d = 0.001 * (seed - 1)
            con = {"convnext_tiny": iv(0.06 + d, 0.01, 0.11), "resnet50": iv(-0.03 + d, -0.09, 0.03)}
            b = dumps({"synthetic": True, "scope": "cross-fitted on train", "seed": seed, "role": "sensitivity",
                       "contrasts": {bb: {"mae": {"kind": "mae", "estimable": True, "delta": con[bb]}}
                                     for bb in backbones}, "label": L_ISIC})
            files[f"results/seed_sensitivity/{key}/factorial.json"] = b
            outputs[f"{key}/factorial.json"] = sha(b)
        rseeds[key] = {"seed_value": 1000 + seed, "fit_status": "complete", "cells": rcells,
                       "factorial_backbones": backbones}
        vseeds[key] = {"seed": seed, "seed_value": 1000 + seed, "seed_status": "complete", "cells": vcells}
        for sub_seeds in tseeds.values():
            sub_seeds[key] = {"cells": tcells}
    rt = dumps({"synthetic": True, "rows": [], "label": L_ISIC})
    files["results/seed_sensitivity/RANGE_TABLE.json"] = rt
    outputs["RANGE_TABLE.json"] = sha(rt)
    files["results/seed_sensitivity/SEED_SENSITIVITY_RECEIPT.json"] = {
        "synthetic": True, "schema": SEED_SCHEMA, "config_sha256": sha(CONFIG_BYTES),
        "primary": {"seed": 1, "seed_value": 1001, "analyze_train_receipt_sha256": atr_sha}, "seeds": rseeds,
        "outputs": outputs, "analysis_decisions_sha256": DEC_SHA, "label": L_ISIC}
    head = {"synthetic": True, "class": "sensitivity, not primary (SYNTHETIC)", "primary_seed": 1, "role": "r",
            "endpoints": "e", "analysis_decisions_sha256": DEC_SHA, "label": L_ISIC}
    vs = dumps({**head, "scope": "SYNTHETIC validation", "seeds": vseeds, "n_images": 150, "n_clean_subset": 147})
    ts = dumps({**head, "scope": "SYNTHETIC test", "primary": "full_split", "sensitivity_subset": "clean_subset",
                "sensitivity_freeze_sha256": SENS_FREEZE_SHA, "freeze_receipt_sha256": FREEZE_SHA,
                "results": {sub: {"n_images": 600, "seeds": seeds} for sub, seeds in tseeds.items()}})
    return files, vs, ts


def isic_files(seed: int = 1, *, empty_clean: bool = False,
               status: dict[tuple[int, str, str], str] | None = None) -> dict[str, Any]:
    files: dict[str, Any] = {}
    outputs = {}
    for i, c in enumerate(CELLS):
        b = dumps(isic_train_cell(c, i, seed))
        files[f"results/train_analysis/{c}.json"] = b
        outputs[f"{c}.json"] = sha(b)
    fac = dumps({"synthetic": True, "scope": "cross-fitted on train", "label": L_ISIC, "contrasts": {
        "convnext_tiny": {"contrast": "cnxt_grid - cnxt_gap", "primary": True,
                          "mae": {"kind": "mae", "estimable": True, "delta": iv(0.06, 0.01, 0.11)}, "rmse": {}},
        "resnet50": {"contrast": "rn50_grid - rn50_gap", "primary": False,
                     "mae": {"kind": "mae", "estimable": True, "delta": iv(-0.03, -0.09, 0.03)}, "rmse": {}}}})
    files["results/train_analysis/factorial.json"] = fac
    outputs["factorial.json"] = sha(fac)
    atr = dumps({"synthetic": True, "schema": "isic2017.analyze_train/1", "cells": list(CELLS), "outputs": outputs,
                 "analysis_decisions_sha256": DEC_SHA, "config_sha256": sha(CONFIG_BYTES), "label": L_ISIC})
    files["results/train_analysis/ANALYZE_TRAIN_RECEIPT.json"] = atr
    # every producer-written cross-file hash is present (review L3/H1): validation_pass.py:288-293,
    # test_opening.py:281-284 and 318-327, cache.py:423
    fig = dumps(figure_selection())
    caches = {s: dumps(cache_receipt(s, n)) for s, n in (("train", 2000), ("validation", 150), ("test", 600))}
    vp = dumps({"synthetic": True, "scope": "SYNTHETIC validation pass",
                "cells": {c: val_cell(1, i) for i, c in enumerate(CELLS)},
                "n_images": 150, "n_clean_subset": 147, "n_linked_to_train": 3, "prevalence": {},
                "analysis_decisions_sha256": DEC_SHA, "label": L_ISIC})
    tr = dumps(isic_test_results(seed, empty_clean, sha(caches["test"])))
    files["results/validation_pass/VALIDATION_PASS_RESULTS.json"] = vp
    files["results/test_opening/TEST_RESULTS.json"] = tr
    started = {"VALIDATION_PASS": {"analysis_decisions_sha256": DEC_SHA, "analyze_train_receipt_sha256": sha(atr),
                                   "figure_selection_record_sha256": sha(fig),
                                   "validation_cache_receipt_sha256": sha(caches["validation"])},
               "TEST_OPENING": {"freeze_receipt_sha256": FREEZE_SHA, "analysis_decisions_sha256": DEC_SHA}}
    sfiles, vsens, tsens = seed_files(sha(atr), status or {})
    files.update(sfiles)
    files["results/validation_pass/SENSITIVITY_SEEDS_RESULTS.json"] = vsens
    files["results/test_opening/TEST_SENSITIVITY_SEEDS.json"] = tsens
    sens = {"sensitivity_freeze_sha256": SENS_FREEZE_SHA}       # validation_pass.py:598, test_opening.py:450
    completed = {"VALIDATION_PASS": {**sens, "sensitivity_freeze": "SYNTHETIC/SENSITIVITY_FREEZE.json",
                                     "sensitivity_results_sha256": sha(vsens)},
                 "TEST_OPENING": {"test_cache_receipt_sha256": sha(caches["test"]), **sens,
                                  "sensitivity_results_sha256": sha(tsens)}}
    for name, res in (("VALIDATION_PASS", vp), ("TEST_OPENING", tr)):
        st = dumps(opening(name, "STARTED", **started[name]))
        files[f"artifacts/sealing/{name}_STARTED.json"] = st
        files[f"artifacts/sealing/{name}_COMPLETED.json"] = opening(
            name, "COMPLETED", started_sha256=sha(st), freeze_receipt_sha256=FREEZE_SHA, results_sha256=sha(res),
            **completed[name])
    files["artifacts/frozen/FIGURE_SELECTION_RECORD.json"] = fig
    for s, b in caches.items():
        files[f"cache/CACHE_RECEIPT_{s}.json"] = b
    files["cache/CROSS_SPLIT_AUDIT_validation.json"] = {"synthetic": True, "schema": "isic2017.cross_split_audit/2",
                                                        "train_cache_receipt_sha256": sha(caches["train"]),
                                                        "n_validation_images": 150, "n_pairs": 4,
                                                        "n_linked_validation_images": 3, "n_linked_train_images": 3,
                                                        "label": L_ISIC}
    files["OPS_SUMMARY.json"] = {"synthetic": True, "schema": "results_pipeline.ops_summary/1", "study": "isic2017",
                                 "label": L_ISIC, "fits": {"planned": 24, "completed": 24, "not_run": []},
                                 "gpu_hours": {"total": 30.0, "per_fit_min": 1.0, "per_fit_max": 1.5},
                                 "node_hours": {"total": 7.5},
                                 "run_dates": {"first_utc": "2026-11-20T06:00:00Z", "last_utc": "2026-11-21T06:00:00Z"},
                                 "resumes": []}
    return files


def isic_release(root: Path, **kw: Any) -> Path:
    """The single ISIC release: the seed-1 test opening, carrying seeds 2-3 inside it (PI FINAL 1642 B)."""
    return write_release(root, "isic2017", "test_opening", isic_files(1, **kw), seed=1)


# ------------------------------------------------------------------ CXR prelim inputs (integrator 173526Z, 173654Z)
PRELIM_YAML = (b"run_id: prelim01-SYNTH\n"
               b"scope:\n  note: SYNTHETIC test config\n"
               b"classifier:\n  seed: 17\n  lr: 0.0001\n  weight_decay: 5.0e-05\n  effective_batch: 64\n"
               b"  max_epochs: 30\n  patience: 5\n  microbatch:\n    resnet50: 16\n    convnext_tiny: 8\n"
               b"evaluation:\n  n_boot: 2000\n  boot_seed: 7\n")


def cxr_cohort_summary() -> dict:
    return {"n_train_studies": 1200, "n_train_patients": 900, "label": L_CXR,
            "heads": ["Y_pcgr_core", "pleural_effusion", "cardiomegaly"],
            "aux_heads": {"pleural effusion": 40, "cardiomegaly": 30}, "ordered_id_sha256": "c" * 64}


def cxr_c0_receipt(summary_sha: str, config_sha: str, passed: bool = True) -> dict:
    return {"passed": passed, "config_sha256": config_sha, "label": L_CXR,
            "checks": {"cohort_rows": passed, "cohort_patients": True, "canvas_decode_all_ok": True},
            "recorded": {"tracked_summary_sha256": summary_sha, "rebuild": {"decode_failures": 0},
                         "release_train": {"counts": {"discarded_records": 3}}}}


def cxr_prelim_inputs_files(**c0_kw: Any) -> dict[str, Any]:
    summary = dumps(cxr_cohort_summary())
    files: dict[str, Any] = {"cohort_summary.json": summary, "prelim01.yaml": PRELIM_YAML}
    kw = {"summary_sha": sha(summary), "config_sha": sha(PRELIM_YAML), **c0_kw}
    files["C0_RECEIPT.json"] = cxr_c0_receipt(**kw)
    return files


def cxr_prelim_inputs_release(root: Path, **c0_kw: Any) -> Path:
    return write_release(root, "cxr_prelim", "prelim_inputs", cxr_prelim_inputs_files(**c0_kw))


def all_releases(tmp: Path) -> list[Path]:
    """The complete synthetic set: CXR c3agg, C5 primary (rn50_gap NOT_RUN), C5 ensemble (primary cell), the CXR
    prelim inputs and ISIC seed 1."""
    prim = cxr_c5_files(not_run=("rn50_gap",))
    return [cxr_c3agg_release(tmp / "rel_cxr_c3agg", ne_cells=("rn50_gap",)),
            write_release(tmp / "rel_cxr_c5", "cxr_prelim", "c5_primary", prim),
            cxr_ensemble_release(tmp / "rel_cxr_ens", prim),
            cxr_prelim_inputs_release(tmp / "rel_cxr_prelim_inputs"),
            isic_release(tmp / "rel_isic_s1")]


# ---- PI FINAL 1655 addition producers, shaped like their writers (integrator 213010Z; producer code via git show)
ATTR_METHODS_FX = ("exact", "gradcam", "gradcampp", "ig", "occlusion")


def isic_gw(v: float | None, lo: float = 0.0, hi: float = 0.0) -> dict:
    """analysis.py at 533b653: _gw_ne over _gw / interval ({"value": null, "ne": true} when no finite row)."""
    if v is None:
        return {"value": None, "ne": True, "n_rows": 0, "n_ne": 3}
    return {"value": v, "ci95": [lo, hi], "interval_ne": False, "n_finite_replicates": 1000, "n_ne_replicates": 0,
            "n_rows": 40, "n_ne": 0}


def isic_attr_cell(cell: str, i: int) -> dict:
    """attrib_benchmark.py at 533b653, aggregate() l.293-327: one cell's aggregate (synthetic numbers)."""
    regions = ("lesion", *ISIC_PATTERNS)

    def entry(base: float, paired: bool) -> dict:
        d = -0.05 if paired else 0.0
        return {"regions": {r: {"n_images": 40, "mass_share": isic_gw(base + d + 0.01 * k, base + d - 0.03,
                                                                        base + d + 0.04),
                                "pointing": isic_gw(base + d + 0.1, base + d + 0.05, base + d + 0.15)}
                            for k, r in enumerate(regions)},
                "deletion_auc": isic_gw(0.3 + d, 0.25 + d, 0.35 + d), "insertion_auc": isic_gw(0.7 + d, 0.65 + d, 0.75 + d)}

    methods = {m: entry(0.5 + 0.02 * j + 0.001 * i, False) for j, m in enumerate(ATTR_METHODS_FX)}
    methods["occlusion"]["regions"]["lesion"]["pointing"] = isic_gw(None)          # an NE value (A6): never 0
    return {"schema": "isic2017.attrib_benchmark_cell/1", "cell": cell, "label": "Exploratory, post hoc.", "seed": 1,
            "n_images": 40, "n_folds": 5, "exact_method": "exact_grid" if cell.endswith("_grid") else "exact_cam",
            "methods": methods,
            "random_order": {"deletion_auc": isic_gw(0.4, 0.35, 0.45), "insertion_auc": isic_gw(0.6, 0.55, 0.65),
                             "role": "descriptive comparator; no paired test"},
            "paired_minus_exact": {m: entry(0.5 + 0.02 * j, True) for j, m in enumerate(ATTR_METHODS_FX) if j},
            "ig_completeness": {"tolerance_relative": 0.05, "n_images": 40, "n_over_tolerance": 1}}


def isic_attr_benchmark() -> dict:
    """attrib_benchmark.py at 533b653, run_parent l.448-455."""
    return {"schema": "isic2017.attrib_benchmark/1", "label": "Exploratory, post hoc.", "study": "isic2017", "seed": 1,
            "head": "melanoma", "methods": list(ATTR_METHODS_FX), "orders": [*ATTR_METHODS_FX, "random"],
            "synthetic": True, "cells": {c: isic_attr_cell(c, i) for i, c in enumerate(CELLS)}}


def isic_attr_files(bench: dict | None = None) -> dict[str, Any]:
    """The ISIC attribution release: the benchmark and its receipt (cells named, not released; 5834d51)."""
    raw = dumps(bench if bench is not None else isic_attr_benchmark())
    receipt = {"schema": "isic2017.attrib_benchmark_receipt/1", "synthetic": True,
               "outputs": {"attribution/ATTRIBUTION_BENCHMARK.json": sha(raw),
                           **{f"attribution/cells/{c}.json": "e" * 64 for c in CELLS}},
               "amendment_row": "row 2026-11-20 SYNTH", "plan": "requests/plan.md"}
    return {"results/attribution/ATTRIBUTION_BENCHMARK.json": raw,
            "results/attribution/ATTRIBUTION_RECEIPT.json": receipt}


def cxr_pw(v: float | None, lo: float = 0.0, hi: float = 0.0) -> dict:
    """s13_grid_vs_gradcam.py at 7aee5cb, summarise() l.207-213 (a null point after _clean when no finite row)."""
    if v is None:
        return {"patient_weighted": None, "ci": [None, None], "image_level": None, "n": 0}
    return {"patient_weighted": v, "ci": [lo, hi], "image_level": v + 0.001, "n": 30}


CXR_NE_CELL = {"label": "Exploratory, post hoc.", "status": "NE", "reason": "no eligible image in the five folds"}


def cxr_attr_files(ne_cell: str = "rn50_gap") -> dict[str, Any]:
    """s18_attrib_benchmark.py at 7aee5cb, aggregate_cell() l.296-345 and main l.483-500: the benchmark, the aggregate
    grids and the receipt (keys as the producer writes them, results/attribution/...; 5834d51). ``ne_cell`` has no
    eligible image (written as an NE cell in both files)."""
    def entry(base: float, paired: bool) -> dict:
        d = -0.04 if paired else 0.0
        return {"mass_share": cxr_pw(base + d, base + d - 0.03, base + d + 0.03),
                "cell_hit": cxr_pw(base + d + 0.1, base + d + 0.07, base + d + 0.13),
                "deletion_auc": cxr_pw(0.2 + d, 0.15 + d, 0.25 + d), "insertion_auc": cxr_pw(0.8 + d, 0.75 + d, 0.85 + d)}

    bench, grids = {}, {}
    for c in CELLS:
        if c == ne_cell:
            bench[c] = grids[c] = dict(CXR_NE_CELL)
            continue
        methods = {m: {**entry(0.4 + 0.02 * j, False), "n_zero_maps": 1} for j, m in enumerate(ATTR_METHODS_FX)}
        methods["ig"]["cell_hit"] = cxr_pw(None)                                   # a null point: NE, never 0
        bench[c] = {"label": "Exploratory, post hoc.", "status": "estimated", "n_images": 30, "n_patients": 25,
                    "folds_used": [0, 1, 2, 3, 4], "exact_method": "exact_grid" if c in GRID_CELLS else "exact_cam",
                    "methods": methods,
                    "random_order": {"deletion_auc": cxr_pw(0.3, 0.25, 0.35), "insertion_auc": cxr_pw(0.7, 0.65, 0.75),
                                     "role": "descriptive comparator; no paired test"},
                    "paired_minus_exact": {m: entry(0.4 + 0.02 * j, True) for j, m in enumerate(ATTR_METHODS_FX) if j},
                    "ig_completeness": {"tolerance_relative": 0.05, "n_images": 30, "n_over_tolerance": 0}}
        g = {"label": "Exploratory, post hoc.", "n_images": 30 + CELLS.index(c)}
        for m in (("exact", "gradcam") if c in GRID_CELLS else ("gradcam",)):
            g["exact_grid" if m == "exact" else "gradcam"] = {
                "mean_normalised_positive_4x4": [[0.1] * 4 for _ in range(4)], "n": 29 - (m == "gradcam"),
                "n_ne_zero_positive_mass": 1 + (m == "gradcam"),
                "rows_are": "canvas 4x4 cells, row 0 at the top (512 px letterboxed canvas)"}
        grids[c] = g
    common = {"schema": "prelim01.attrib1655/1", "label": "Exploratory, post hoc.", "study": "cxr_prelim", "seed": None,
              "synthetic": True, "head": "core", "requested_cells": list(CELLS)}
    raw_b = dumps({**common, "methods": list(ATTR_METHODS_FX), "orders": [*ATTR_METHODS_FX, "random"], "cells": bench})
    raw_g = dumps({**common, "figure": "item 16: on an empty canvas", "cells": grids})
    receipt = {**common, "outputs": {"results/attribution/ATTRIBUTION_BENCHMARK.json": sha(raw_b),
                                     "results/attribution/AGGREGATE_GRIDS.json": sha(raw_g)},
               "amendment_row": "row 2026-11-20 SYNTH", "plan": "requests/plan.md"}
    return {"results/attribution/ATTRIBUTION_BENCHMARK.json": raw_b, "results/attribution/AGGREGATE_GRIDS.json": raw_g,
            "results/attribution/ATTRIBUTION_RECEIPT.json": receipt}


CHEXLOC_TASKS_FX = ("Airspace Opacity", "Consolidation")


def chexloc_mlu(v: float) -> dict:
    """A leaf of NEW LANE 2's release script (b51cb146; plan 181938Z section 3): {mean, lower, upper} only."""
    return {"mean": round(v, 3), "lower": round(v - 0.05, 3), "upper": round(v + 0.05, 3)}


def chexloc_eval(base: float) -> dict:
    """An evaluation block of the release (plan 181938Z section 3): status, tasks/<Task> and overall, each a
    {mean, lower, upper} leaf (chexlocalize_eval.py evaluation() l.626-661 with the counts and texts dropped)."""
    return {"status": "estimated",
            "tasks": {t: chexloc_mlu(base + 0.01 * k) for k, t in enumerate(CHEXLOC_TASKS_FX)},
            "overall": chexloc_mlu(base + 0.005)}


def cxr_chexloc_files(cells: tuple[str, ...] = ("cnxt_grid", "cnxt_gap", "rn50_grid")) -> dict[str, Any]:
    """The CheXlocalize release of NEW LANE 2's blind script (b51cb146; plan 181938Z sections 3 and 6.1):
    CHEXLOCALIZE_AGGREGATES.json (/cells/<cell>/methods/<m>/<A_iou|B_iou|hit>/<view> evaluation blocks and
    ours_patient_bootstrap/all/<Task>/<mass_share|pointing_4x4> leaves of {mean = patient_weighted, lower, upper})
    and the bare-name CHEXLOCALIZE_RELEASE_RECEIPT.json with outputs, amendment_row and plan. The real release holds
    the primary cell only; the extra cells here keep the pointer tests over several cells. In the primary cell,
    occlusion's hit under "all" is NE, and every method's frontal patient bootstrap is NE ({status: NE})."""
    cell_docs = {}
    for i, c in enumerate(cells):
        methods = {}
        for j, m in enumerate(ATTR_METHODS_FX):
            b = 0.30 + 0.02 * j + 0.001 * i
            ours = {"all": {"status": "estimated",
                            **{t: {"mass_share": chexloc_mlu(b + 0.2 + 0.01 * k),
                                   "pointing_4x4": chexloc_mlu(b + 0.3 + 0.01 * k)}
                               for k, t in enumerate(CHEXLOC_TASKS_FX)}},
                    "frontal": {"status": "NE"}}
            methods[m] = {"A_iou": {"all": chexloc_eval(b), "frontal": chexloc_eval(b - 0.01)},
                          "B_iou": {"all": chexloc_eval(b + 0.1)},
                          "hit": {"all": chexloc_eval(b + 0.4)},
                          "ours_patient_bootstrap": ours}
        if i == 0:
            methods["occlusion"]["hit"]["all"] = {"status": "NE"}
        cell_docs[c] = {"methods": methods}
    body = {"schema": "prelim01.chexlocalize_release/1", "label": "Exploratory, post hoc.",
            "prelim_label": "Preliminary, single seed, development-stage.", "split": "test", "synthetic": True,
            "cells": cell_docs, "human_benchmark": {"status": "absent"}}
    raw = dumps(body)
    receipt = {"schema": "prelim01.chexlocalize_release_receipt/1", "label": "Exploratory, post hoc.",
               "synthetic": True, "outputs": {"CHEXLOCALIZE_AGGREGATES.json": sha(raw)},
               "amendment_row": "row 2026-11-21 SYNTH", "plan": "requests/plan.md", "go": "requests/go.md",
               "created_utc": "2026-11-21T18:31:14Z"}
    return {"results/chexlocalize/CHEXLOCALIZE_AGGREGATES.json": raw,
            "results/chexlocalize/CHEXLOCALIZE_RELEASE_RECEIPT.json": receipt}


# ---- ISIC new_fits (NEW LANE 1 181831Z sections 1 and 4; newtrain_analyze.py and analysis_g.py at 461e631)
NF_RULE = ("SYNTHETIC new_fits release; FINAL 1655 item 3: plan "
           "requests/20261120-150815Z_NEW_LANE_1_to_standin_integrator_ISIC_CBM_GRID_ABLATION_PI1655_PLAN.md "
           "(sha256 893d9951f61f070ef6125e9f16b8f7862ebebcc02e319c1789c25576bd9d63b2); rows "
           "0e4331fa17f369176df3d39e9d10c95f993c9b10 and a72aa2dce72acd1bb53d7403c470851e8fabb311, "
           "protocol/amendments.md l.150")
NF_CELLS = ("cnxt_grid2", "cnxt_grid8", "rn50_grid2", "rn50_grid8", "cnxt_cbm", "rn50_cbm")


def nf_cell(cell: str, seed: int, ne: bool = False) -> dict:
    """One new cell of one seed (crossfit_cell_g l.146-155 plus deletion / concepts and the seed keys, l.170-177)."""
    b = 0.6 + 0.01 * NF_CELLS.index(cell) + 0.002 * seed

    def gw(v: float) -> dict:
        return isic_gw(None) if ne else isic_gw(v, v - 0.03, v + 0.03)

    doc = {"cell": cell, "scope": "cross-fitted on the official train split", "n_images": 2000, "n_groups": 1900,
           "folds": {"0": {"rulebook": {"rules": [{"rule_id": "0123456789abcdef"}]}}},
           "rho_mae": {"aggregate": {"rho": gw(b - 0.3)}}, "rho_rmse": {"aggregate": {"rho": gw(b - 0.31)}},
           "classification": {"Y_melanoma": {"auroc": gw(b + 0.2), "ap": gw(b)},
                              "Y_seborrheic_keratosis": {"auroc": gw(b + 0.25)}},
           "rules": {"routes_heldout": {"fidelity": gw(b + 0.1), "balanced_fidelity": gw(b + 0.05),
                                        "coverage_by_rules": gw(b), "qualified_coverage": gw(b - 0.1)}},
           "localisation": {"gradcam": {"lesion": {"mass_share": gw(b - 0.1), "pointing": gw(b)}}},
           "label": "exploratory, not pre-registered", "seed": seed, "seed_value": 1000 + seed,
           "role": "primary" if seed == 1 else "sensitivity",
           "cell_spec": {"backbone": cell.split("_")[0], "kind": "cbm" if cell.endswith("cbm") else "grid"},
           "fold_complete_receipts_sha256": ["c" * 64] * 5}
    if cell.endswith("_cbm"):
        doc["concepts"] = {f"{p}_present": {"auroc": gw(b + 0.01 * k), "ap": gw(b)}
                           for k, p in enumerate(ISIC_PATTERNS)}
    else:
        doc["localisation"]["grid"] = {"lesion": {"mass_share": gw(b - 0.05), "pointing": gw(b)}}
        sub = {"all": gw(b - 0.3), "melanoma_positive": gw(b - 0.28)}
        doc["deletion"] = {"definition": {"source": "plan 20261120-150815Z section 4"},
                           "orders": {o: {c: dict(sub) for c in ("deletion", "insertion")}
                                      for o in ("exact_grid", "gradcam", "random")},
                           "paired_exact_grid_minus_gradcam": {c: dict(sub) for c in ("deletion", "insertion")}}
    return doc


def nf_contrasts(seed: int) -> dict:
    """seed<s>/contrasts.json (newtrain_analyze.py l.186-189; analysis_g.contrasts l.194-219)."""
    main = {"cnxt": ("cnxt_grid", "cnxt_gap"), "rn50": ("rn50_grid", "rn50_gap")}
    out = {}
    for cell in NF_CELLS:
        for tag, m in zip(("grid4", "gap"), main[cell.split("_")[0]], strict=True):
            key = f"{cell} - {m}"
            out[key] = {"contrast": key, "comparator": tag, "estimable": True,
                        **{k: {"delta": isic_gw(0.01 * seed, -0.02, 0.04), "rho_a": isic_gw(0.3), "rho_b": isic_gw(0.29)}
                           for k in ("mae", "rmse")}}
    return {"scope": "cross-fitted on train", "seed": seed, "contrasts": out,
            "comparator_checks": {m: {"status": "match"} for pair in main.values() for m in pair},
            "label": "exploratory, post hoc"}


def new_fits_release_files(ne_seed: int | None = None) -> dict[str, Any]:
    """The 24 files of the release: per seed the six cells, contrasts.json and the receipt binding those seven
    (keys seed<s>/<name>, l.180 and l.190). ``ne_seed``: every leaf of that seed's cells is NE."""
    files: dict[str, Any] = {}
    for s in (1, 2, 3):
        outs = {f"seed{s}/{c}.json": dumps(nf_cell(c, s, ne=(s == ne_seed))) for c in NF_CELLS}
        outs[f"seed{s}/contrasts.json"] = dumps(nf_contrasts(s))
        receipt = {"schema": "isic2017.newtrain_analyze/1", "created_utc": "2026-11-21T12:00:00Z", "seed": s,
                   "seed_value": 1000 + s, "cells": list(NF_CELLS), "comparators": {"cnxt_grid": {"status": "match"}},
                   "config_sha256": "d" * 64, "newtrain_config_sha256": "d" * 64,
                   "code_sha256": ("1" if s == 1 else "2") * 64, "fold_complete_receipts_sha256": {},
                   "outputs": {k: sha(v) for k, v in outs.items()}, "label": "exploratory, post hoc",
                   "synthetic": True}
        files.update({f"results/new_fits/{k}": v for k, v in outs.items()})
        files[f"results/new_fits/seed{s}/NEWTRAIN_ANALYZE_RECEIPT.json"] = receipt
    return files


def new_fits_release(root: Path, files: dict[str, Any] | None = None, release_rule: str = NF_RULE) -> Path:
    return write_release(root, "isic2017", "new_fits", files if files is not None else new_fits_release_files(),
                         seed=1, release_rule=release_rule)


# ---- ISIC ham10000 (Package P; Claude main 200032Z section 2 and 200540Z). The producer's three documents at 1ff3e7a in
# the ISIC lane's clone: HAM_RESULTS.json (isic/isic2017/ham10000.py results_doc l.491-498, subset_estimates l.463-482;
# the value forms of analysis.interval l.217-222 and _gw/_gw_ne l.779-793), DHASH_AUDIT_SUMMARY.json (audit_summary
# l.398-411) and HAM_RECEIPT.json (isic/steps/ham_external.py l.181-187). Their key sets equal the C4 check's
# (isic/scripts/ham_results_check.py, blob sha256 fd1edf2010266b8557e1e1d26eca97c6e67d4c209cbaa02716d86f796b77d9ec); test_ham10000 pins the count and digest of each set,
# computed once from that script at 1ff3e7a. Fixture values only.
HAM_LABEL = "exploratory, post hoc; not a registered test (SYNTHETIC)"
HAM_ROW = "protocol/amendments.md row HAM10000 (SYNTHETIC)"
HAM_SUBSETS = ("non_linked", "full")
HAM_N = {"non_linked": 40, "full": 48}
HAM_LINKS = {"train": 6, "validation": 0, "test": 2}           # 0 is allowed (C4 n_ge_2: 0 or >= 2)
HAM_PATTERNS = ("pigment_network", "negative_network", "streaks", "milia_like_cysts")   # adapter.PATTERNS
HAM_CODE_FILES = ("isic/isic2017/ham10000.py", "isic/steps/ham_audit.py", "isic/steps/ham_external.py",
                  "isic/scripts/ham_results_check.py", "isic/configs/isic2017_ham10000.yaml", "isic/isic2017/adapter.py",
                  "isic/isic2017/cache.py", "isic/isic2017/analysis.py", "isic/isic2017/infer.py",
                  "isic/isic2017/evaluate.py", "isic/isic2017/train.py", "isic/isic2017/common.py",
                  "isic/isic2017/sealing.py")                     # ham10000.CODE_FILES (l.84-88)


def ham_rule(row: str = HAM_ROW) -> str:
    from results_pipeline import additions as AD

    return (f"SYNTHETIC ham10000 release; plan {AD.HAM_PLAN[0]} (sha256 {AD.HAM_PLAN[1]}); addendum "
            f"{AD.HAM_ADDENDUM[0]} (sha256 {AD.HAM_ADDENDUM[1]}); row {row}")


def ham_plan_path() -> str:
    from results_pipeline import additions as AD

    return AD.HAM_PLAN[0]


def ham_stat(v: float, n: int = 40) -> dict:
    """analysis.interval plus n_rows: the classification metric form (stat_ci)."""
    return {"value": v, "ci95": [v - 0.05, v + 0.05], "interval_ne": False, "n_finite_replicates": 2000,
            "n_ne_replicates": 0, "n_rows": n}


def ham_gw(v: float | None, n: int = 40) -> dict:
    """_gw_ne: the value form (with the NE count), or the NE form when ``v`` is None."""
    if v is None:
        return {"value": None, "ne": True, "n_rows": 0, "n_ne": 0}
    return {**ham_stat(v, n), "n_ne": 0}


def ham_region(v: float | None) -> dict:
    out = {"n_images": 40, "n_zero_positive_mass_ne": 0}
    for pre in ("", "centre_baseline", "uniform_baseline"):
        block = {k: ham_gw(None if v is None else v - (0.1 if pre else 0.0)) for k in ("mass_share", "pointing")}
        if pre == "":
            out.update(block)
        else:
            out[pre] = block
    out["centre_baseline"].update({"mass_share_grid": 4, "pointing_source": "full_resolution_mask_centre_pixel"})
    return out


def ham_localisation(v: float) -> dict:
    return {"resolution": 4, "n_maps": 40, "lesion": ham_region(v), **{p: ham_region(None) for p in HAM_PATTERNS}}


def ham_subset(cell: str, s: str, k: int) -> dict:
    base = 0.7 + 0.01 * k + (0.02 if s == "full" else 0.0)
    head0 = {"n_rows": HAM_N[s], "n_positive": 10, **{m: ham_stat(base) for m in (
        "auroc", "ap", "brier", "ece_equal_mass", "calibration_intercept", "calibration_slope", "sensitivity",
        "specificity")}}
    head1 = {"n_rows": HAM_N[s], "n_positive": 6, "auroc": ham_stat(base - 0.1), "ap": ham_stat(base - 0.2)}
    loc = {"model": "full-train model, identity view", "gradcam": ham_localisation(0.5 + 0.01 * k),
           "exact_grid": (ham_localisation(0.6 + 0.01 * k) if cell.endswith("_grid") else
                          {"status": "NE", "reason": "no exact grid map in a GAP cell"})}
    return {"n_images": HAM_N[s], "n_mel": 10, "n_lesions": HAM_N[s] - 6,
            "classification": {"full": {"Y_melanoma": head0, "Y_seborrheic_keratosis": head1}}, "localisation": loc}


def ham_results(audit_sha: str) -> dict:
    cells = {c: {"subsets": {s: ham_subset(c, s, k) for s in HAM_SUBSETS}} for k, c in enumerate(CELLS)}
    ne = {"status": "NE", "reason": "SYNTHETIC reason"}
    return {"schema": "isic2017.ham10000_results/1", "created_utc": "2026-11-24T08:00:00Z", "label": HAM_LABEL,
            "point": "ham10000", "seed": 1, "variant": "full", "primary_subset": "non_linked",
            "sensitivity_subset": "full", "subset_n_images": dict(HAM_N),
            "bootstrap": {"unit": "lesion_id", "n_boot": 2000, "seed": 20261121}, "cells": cells, "sk_head": ne,
            "pattern_endpoints": dict(ne), "rules": dict(ne), "audit_summary_sha256": audit_sha,
            "ham_cache_receipt_sha256": "c" * 64, "freeze_receipt_sha256": FREEZE_SHA,
            "analysis_decisions_sha256": DEC_SHA}


def ham_audit() -> dict:
    splits = ("train", "validation", "test")
    raw = {n: "a" * 64 for n in ("HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip",
                                 "HAM10000_segmentations_lesion_tschandl.zip", "HAM10000_metadata")}
    return {"schema": "isic2017.ham10000_dhash_audit/1", "created_utc": "2026-11-23T08:00:00Z", "label": HAM_LABEL,
            "label_free": True, "point": "ham10000", "n_images": HAM_N["full"],
            "links_total": HAM_N["full"] - HAM_N["non_linked"], "links_by_split": dict(HAM_LINKS),
            "n_nonlinked": HAM_N["non_linked"], "max_hamming": 10, "hash": "dhash_d4_256", "links_count": "images",
            "config_sha256": "b" * 64, "ham_config_sha256": "b" * 64,
            "inputs_sha256": {"raw": raw, "ham_cache_receipt": "c" * 64, "isic_dhash": dict.fromkeys(splits, "e" * 64),
                              "isic_cache_receipt": dict.fromkeys(splits, "e" * 64), "links_record": "e" * 64},
            "code_sha256": dict.fromkeys(HAM_CODE_FILES, "1" * 64)}


def ham_release_files(row: str = HAM_ROW) -> dict[str, Any]:
    """The three files of the release (results/external_ham10000/): the audit, the results binding it, the receipt."""
    audit = dumps(ham_audit())
    results = dumps(ham_results(sha(audit)))
    receipt = {"schema": "isic2017.ham10000_receipt/1", "created_utc": "2026-11-24T08:00:01Z", "label": HAM_LABEL,
               "point": "ham10000", "outputs": {"DHASH_AUDIT_SUMMARY.json": sha(audit), "HAM_RESULTS.json": sha(results)},
               "amendment_row": row, "plan": f"{ham_plan_path()} (SYNTHETIC)", "code_sha256": "1" * 64,
               "config_sha256": "b" * 64, "ham_config_sha256": "b" * 64, "freeze_receipt_sha256": FREEZE_SHA,
               "raw_sha256": {"HAM10000_metadata": "a" * 64}, "ham_cache_receipt_sha256": "c" * 64,
               "started_sha256": "9" * 64}
    return {"results/external_ham10000/DHASH_AUDIT_SUMMARY.json": audit,
            "results/external_ham10000/HAM_RESULTS.json": results,
            "results/external_ham10000/HAM_RECEIPT.json": receipt}


def ham_release(root: Path, files: dict[str, Any] | None = None, release_rule: str | None = None) -> Path:
    return write_release(root, "isic2017", "ham10000", files if files is not None else ham_release_files(), seed=1,
                         release_rule=release_rule if release_rule is not None else ham_rule())


def table_tex(path: Path) -> str:
    """A built LaTeX table with the layout break points removed (so tests compare the escaped text)."""
    from results_pipeline.supp_tables import TOKEN_BREAK, UNDERSCORE_BREAK

    return path.read_text(encoding="ascii").replace(UNDERSCORE_BREAK, r"\_").replace(TOKEN_BREAK, "")
