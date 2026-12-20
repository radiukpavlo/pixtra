"""Appendix A of the ISIC design plan as functions on arrays (increment 3): the transition (A.2), rho_ISIC, its RMSE
analogue and delta rho with the paired group bootstrap (A.3), the Boolean decoders (A.4), the decision record of
section 9, the rules with the fold gate tiers and the baselines (A.5), localisation (A.6) and classification and
calibration (A.7). Every numeric setting comes from the config blocks ``analysis``, ``folds``, ``targets`` and
``evaluation`` (``settings``); where the plan is silent a named module constant below fixes the simplest choice and
says so. The functions take arrays and return aggregates only; the steps (``isic/steps/analyze_train.py``,
``validation_pass.py``, ``test_opening.py``) read and write the files. No pilot import (integrator decision O1): the
numeric work is done by the increment 3 ports ``transition``, ``semtra`` and ``evaluate``.

Exploratory, not pre-registered.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.special import expit

from . import adapter as AD
from . import evaluate as EV
from . import semtra as S
from . import transition as TR
from .common import _finite, _json_default, atomic_write_bytes

LABEL = "exploratory, not pre-registered"
TARGETS: tuple[str, ...] = tuple(AD.target_names())
FAMILIES: dict[str, list[str]] = AD.target_families()
PRESENCE: tuple[str, ...] = tuple(FAMILIES["presence"])
IS_BOOL = np.array([t in PRESENCE for t in TARGETS])
TIDX = {t: j for j, t in enumerate(TARGETS)}
# The analysis choices the plan leaves open are fixed by the integrator's rulings in the canonical, versioned payload
# ``configs/isic2017_analysis_decisions.yaml`` (review M3). The constants below are those rulings; ``load_decisions``
# refuses to run when the payload's machine values differ from them, and its SHA-256 is bound into every decision
# record, the train-analysis receipt and the freeze receipt.
DECISIONS_FILE = Path(__file__).resolve().parents[1] / "configs" / "isic2017_analysis_decisions.yaml"
DECISIONS_SCHEMA = "isic2017.analysis_decisions/1"
DECISIONS_VERSION = 2            # version 2: A5 centre point from the full-resolution masks (fix-check R-M3)
# A1: the rule attributes are the decoded PATTERN features (section 1 Q4): every target except the lesion family, in
# the registry (target) order.
RULE_TARGETS: tuple[str, ...] = tuple(t for t in TARGETS if t not in FAMILIES["lesion"])

CERTIFIED, UNCERTIFIED, PROVISIONAL = "CERTIFIED", "UNCERTIFIED", "PROVISIONAL"
TIER_MIN_MATCHED = 30            # A.5 fold gate tiers (config analysis.rules.tiers_fold_gate); A10 qualified rules
TIER_MIN_LOWER = 0.75            # A.5: Wilson 95 % lower bound of agreement with d_model; A10 qualified rules
CRITERION2_MIN_LOWER = 0.70      # A10: SPECIFICATION 3.3 (D36) criterion 2 bound (section 9 step 8)
CRITERION2_SOURCE = "6a0dbecf:SPECIFICATION.md section 3.3 (D36) item 2"
CRITERION2_NE = "not_met_with_ne_flag"   # A10 departure 3: an NE lower bound is criterion 2 NOT MET, ne flag reported
QUALIFIED_LABEL = "descriptive; validation reused; not certification"   # A10: every output built on qualified rules
# A5 (payload version 2, fix-check R-M3): the centre-point comparator. Pointing: a hit iff the image's centre point
# lies in the FULL-RESOLUTION region mask (the native lesion mask, or R_p = pattern AND lesion): the centre point
# (W / 2, H / 2) in native half-open pixel coordinates lies in pixel (H // 2, W // 2), the middle pixel for an odd
# side and the lower-right of the four middle pixels for an even side (``cache.CENTRE_POINT``). Computed during the
# authorized cache construction (``<split>_centre_hits.npy``, bound in the cache receipt) and consumed only after the
# split's seal; never derived from the coverage grid. No argmax, no tie-break. Mass share: equal mass on the central
# 2 x 2 cells of the even map grid (16 x 16 and 4 x 4), unchanged.
CENTRE_CELLS = 2
CENTRE_HIT_COLUMNS: tuple[str, ...] = ("lesion", *AD.PATTERNS)
POINTING_COMPARATOR = {"point": "image_centre_w_over_2_h_over_2", "coordinates": "native_image_pixels_half_open",
                       "pixel": "row_h_floordiv_2_col_w_floordiv_2",
                       "even_side": "lower_right_of_the_four_middle_pixels", "odd_side": "the_middle_pixel",
                       "mask": "full_resolution_lesion_or_r_p", "hit": "centre_pixel_in_region_mask",
                       "computed": "authorized_cache_construction_bound_in_the_cache_receipt",
                       "consumed": "after_the_split_seal", "from_coverage_grid": False, "tie_break": "none"}
# A7: the normalised MAE / RMSE of the cross-fitted version divides by the mean over the five folds of the observed
# fit rows' SD (ddof 0); reports only, never in rho.
REPORTING_SD_POOLING = "mean_of_fold_fit_sd_ddof0"
RANDOMISATION_VARIANTS = ("head", "head_last_stage")      # A.6 / A11 (the fit step's VARIANTS)
# The machine values of the payload this code implements (A1-A14); any difference refuses the run.
DECISION_VALUES: dict[str, dict] = {
    "A1": {"rule_attributes": list(RULE_TARGETS), "lesion_family_is_rule_attribute": False},
    "A2": {"continuous_without_retained_cut": "dropped_and_recorded"},
    "A3": {"boolean_decoder_missing_class": "ne_attribute_dropped_and_recorded"},
    "A4": {"rule_counting": "first_match"},
    "A5": {"pointing_comparator": POINTING_COMPARATOR,
           "mass_share_comparator": {"centre_cells": CENTRE_CELLS, "grid_sizes": [16, 4]}},
    "A6": {"zero_mass_pointing": "ne", "ne_count_beside_every_pointing_summary": True},
    "A7": {"reporting_sd_pooling": REPORTING_SD_POOLING, "used_in_rho": False},
    "A8": {"localisation_weights": "equal_per_near_duplicate_group", "intervals": "shared_group_bootstrap"},
    "A9": {"validation_head_missing_class": "stop", "test_degenerate_estimate": "ne"},
    "A10": {"criterion2_min_lower": CRITERION2_MIN_LOWER, "criterion2_source": CRITERION2_SOURCE,
            "criterion2_source_sha256": "e747b67d197aa1044a09f34c24f056622126dcac87c293ddf8238cf9b3fbefe3",
            "qualified_min_matched": TIER_MIN_MATCHED, "qualified_min_wilson_lower": TIER_MIN_LOWER,
            "qualified_label": QUALIFIED_LABEL, "ne_lower_bound": CRITERION2_NE,
            "d36_departures": ["criterion1_uses_qualified_rules", "criterion1_minority_not_computed",
                               "ne_lower_bound_counts_as_not_met", "bootstrap_unit_near_duplicate_group"]},
    "A11": {"randomisation_at_test": True, "model": "full_train", "variants": list(RANDOMISATION_VARIANTS),
            "seed": 1017, "repeats": 1, "view": "identity", "rows": "test_melanoma_positives",
            "subsets": ["full_split", "clean_subset"]},
    "A12": {"accepted": True}, "A13": {"accepted": True}, "A14": {"accepted": True, "figure_record": "mandatory"},
}
# Presence decoding Brier, fidelity and coverage are row means; every interval is the group bootstrap percentile
# interval of A.3 (same draws per split, so cells are paired).
DECISION_SCHEMA = "isic2017.decision_record/1"
RULEBOOK_SCHEMA = "isic2017.rulebook/1"


class DecisionRecordError(RuntimeError):
    """A decision record exists with other values: d_model is never re-derived (design plan 9)."""


class AnalysisStop(RuntimeError):
    """A condition the plan defines as a stop (e.g. a calibration set without both classes)."""


# ------------------------------------------------------------------------------------------------ settings
def settings(cfg: dict) -> dict[str, Any]:
    """Every analysis setting from the config (Appendix A); refuses a config whose fixed strings differ."""
    a, ev = cfg["analysis"], cfg["evaluation"]
    tr, rho, rules = a["transition"], a["rho"], a["rules"]
    ridge, lat = tr["ridge"], tr["latent"]
    disc, stab, dis = rules["discretiser"], rules["stability"], rules["discovery"]
    checks = [ridge["ties"] == "larger_lambda", ridge["inner_groups"] == "group_id",
              rho["error"] == "group_weighted_mae", rho["pooling"] == "pooled_out_of_fold",
              rho["family_estimable"] == "at_least_one_target", rho["bootstrap"]["unit"] == "group_id",
              float(rho["bootstrap"]["min_finite_share_for_interval"]) == 0.95,
              rho["bootstrap"]["interval"] == "percentile_95", disc["min_leaf"] == "default_max10_ceil2pct",
              rules["anchors"] == "one_per_group_among_fit_rows",
              rules["default_rule"] == "majority_d_model_of_uncovered_anchors_ties_negative",
              f">= {TIER_MIN_MATCHED}" in rules["tiers_fold_gate"]["CERTIFIED"]
              and f">= {TIER_MIN_LOWER}" in rules["tiers_fold_gate"]["CERTIFIED"],
              a["decoders"]["boolean"]["objective"] == "youden_ties_smallest",
              a["calibration_metrics"]["ece_binning"] == "equal_mass", int(ridge["min_obs"]) == int(
                  cfg["targets"]["min_observed_fit_rows"]), stab["groups"] == "group_id"]
    if not all(checks):
        raise AnalysisStop("the analysis block differs from the fixed specification of Appendix A")
    _, decisions_sha = load_decisions()
    rnd = a["localisation"]["randomisation"]
    if (list(rnd["variants"]) != list(RANDOMISATION_VARIANTS) or int(rnd["seed"]) != DECISION_VALUES["A11"]["seed"]
            or int(rnd["repeats"]) != 1 or a["localisation"]["zero_positive_mass"] != "ne_counted"):
        raise AnalysisStop("the localisation block differs from the analysis decisions payload (A6, A11)")
    cart = rules["baselines"]["cart"]
    return {
        "analysis_decisions_sha256": decisions_sha,
        "lambdas": [float(x) for x in ridge["lambdas"]], "n_inner": int(ridge["n_inner"]),
        "min_obs": int(ridge["min_obs"]), "var_frac": float(lat["var_frac"]), "cap": int(lat["cap"]),
        "inner_salt": str(cfg["folds"]["inner_salt"]), "anchor_salt": str(cfg["folds"]["anchor_salt"]),
        "n_boot": int(ev["n_boot"]), "boot_seed": int(ev["boot_seed"]),
        "rho_families": list(cfg["targets"]["rho_families"]),
        "min_heldout_groups": int(rho["target_estimable"]["min_heldout_groups"]),
        "min_families": int(rho["aggregate_estimable"]["min_families"]),
        "min_targets": int(rho["aggregate_estimable"]["min_targets"]),
        "central_fraction": float(a["decoders"]["boolean"]["central_fraction"]),
        "discretiser": {"profile": str(disc["profile"]), "max_bins": int(disc["max_bins"]),
                        "max_depth": int(disc["max_depth"]), "min_gain_bits": float(disc["min_gain_bits"]),
                        "w_entropy": float(disc["w_entropy"])},
        "stability": {"n_boot": int(stab["n_boot"]), "seed": int(stab["seed"]), "tol_iqr": float(stab["tol_iqr"]),
                      "min_recurrence": float(stab["min_recurrence"])},
        "discovery": {"beta": float(dis["beta"]), "min_antecedent": int(dis["min_antecedent"]),
                      "min_conf": float(dis["min_conf"]), "max_len": int(dis["max_len"]),
                      "max_rules": int(dis["max_rules"])},
        "cart": {"max_leaf_nodes": int(cart["max_leaf_nodes"]), "min_samples_leaf": int(cart["min_samples_leaf"]),
                 "criterion": str(cart["criterion"]), "random_state": int(cart["random_state"])},
        "ece_bins": int(a["calibration_metrics"]["ece_bins"]),
    }


def load_decisions(path: str | Path | None = None) -> tuple[dict, str]:
    """The analysis decisions payload (review M3) and the SHA-256 of its bytes. Refuses (AnalysisStop) a payload
    with another schema, a missing decision, or machine values that differ from the constants this code implements."""
    p = Path(DECISIONS_FILE if path is None else path)
    if not p.is_file():
        raise AnalysisStop(f"the analysis decisions payload is missing: {p.name}")
    raw = p.read_bytes()
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError:
        raise AnalysisStop("the analysis decisions payload is not valid YAML") from None
    if not isinstance(doc, dict) or doc.get("schema") != DECISIONS_SCHEMA or doc.get("label") != LABEL:
        raise AnalysisStop("the analysis decisions payload has another schema")
    if doc.get("version") != DECISIONS_VERSION:
        raise AnalysisStop(f"the analysis decisions payload is version {doc.get('version')!r}, this code implements "
                           f"version {DECISIONS_VERSION}")
    dec = doc.get("decisions")
    if not isinstance(dec, dict) or set(dec) != set(DECISION_VALUES):
        raise AnalysisStop("the analysis decisions payload does not hold exactly the decisions A1-A14")
    for k, want in DECISION_VALUES.items():
        d = dec[k]
        if not isinstance(d, dict) or not str(d.get("text", "")).strip():
            raise AnalysisStop(f"analysis decision {k}: no text")
        if json.loads(canonical_json(d.get("values"))) != json.loads(canonical_json(want)):
            raise AnalysisStop(f"analysis decision {k}: the payload's values differ from this code's constants")
    return doc, sha256_bytes(raw)


def canonical_json(obj: Any) -> bytes:
    return json.dumps(_finite(obj), sort_keys=True, separators=(",", ":"), default=_json_default,
                      allow_nan=False).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _f(x: Any) -> float | None:
    """A JSON-ready float (NE -> None)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------ bootstrap
def bootstrap(groups: np.ndarray, st: dict) -> EV.GroupBootstrap:
    """The A.3 group bootstrap (seed 20260906, 2000 replicates) over the given rows; one object per evaluated row set,
    shared by every cell so that all contrasts are paired."""
    return EV.GroupBootstrap(np.asarray(groups).astype(str), st["n_boot"], st["boot_seed"])


def interval(point: float, reps: np.ndarray) -> dict[str, Any]:
    """Point, 95 % percentile interval (NE when fewer than 95 % of the replicates are finite) and the NE count."""
    lo, hi, k = EV.ci(np.asarray(reps, dtype=np.float64))
    ok = math.isfinite(lo) and math.isfinite(hi)
    return {"value": _f(point), "ci95": [lo, hi] if ok else None, "interval_ne": not ok,
            "n_finite_replicates": int(k), "n_ne_replicates": int(len(reps) - k)}


def stat_ci(bs: EV.GroupBootstrap, rows: np.ndarray, fn) -> dict[str, Any]:
    """A statistic of the selected rows (bool mask over the bootstrap's rows) with its group bootstrap interval."""
    rows = np.asarray(rows, dtype=bool)
    idx = np.flatnonzero(rows)
    try:
        point = float(fn(idx)) if idx.size else math.nan
    except (ValueError, FloatingPointError, ZeroDivisionError):
        point = math.nan
    out = interval(point, EV.boot_stat(bs, rows, fn))
    out["n_rows"] = int(idx.size)
    return out


# ------------------------------------------------------------------------------------------------ A.2 transition
@dataclass
class TransitionFit:
    ridge: TR.RidgeFit
    mean: np.ndarray            # observed-fit mean per target (fit_mean)
    pinv: Any                   # fit_pinv_all predictor (comparator)
    sd0: np.ndarray             # observed fit rows' SD, ddof 0 (A.3 reporting SD)


def fit_transition(A_fit: np.ndarray, B_fit: np.ndarray, groups_fit: np.ndarray, st: dict) -> TransitionFit:
    """A.2: ``fit_ridge_nested`` per target (lambda grid, 4 inner folds grouped by group_id with the inner salt, min
    observed fit rows), ``fit_mean`` and ``fit_pinv_all`` on the fit rows; unobserved targets are NaN in B."""
    A = np.asarray(A_fit, dtype=np.float64)
    B = np.asarray(B_fit, dtype=np.float64)
    if B.shape[1] != len(TARGETS) or A.shape[0] != B.shape[0]:
        raise ValueError("A and B must align, with the 23 targets of B")
    M = np.isfinite(B)
    rf = TR.fit_ridge_nested(A, B, M, np.asarray(groups_fit).astype(str), IS_BOOL, st["lambdas"], st["n_inner"],
                             st["min_obs"], st["var_frac"], st["cap"], st["inner_salt"])
    mean = TR.fit_mean(B, M)
    pinv = TR.fit_pinv_all(A, B, M, rf.prep.keep, rf.fitted)
    sd0 = np.array([B[M[:, j], j].std(ddof=0) if M[:, j].any() else np.nan for j in range(B.shape[1])])
    return TransitionFit(rf, mean, pinv, sd0)


@dataclass
class FrozenTransition:
    """The refit ridge transition as plain arrays (frozen and hashed by the validation pass; used on test)."""
    keep: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    V: np.ndarray
    W: np.ndarray
    c: np.ndarray
    tmu: np.ndarray
    ts: np.ndarray
    fitted: np.ndarray
    lam: np.ndarray
    mean: np.ndarray

    @classmethod
    def of(cls, t: TransitionFit) -> FrozenTransition:
        r = t.ridge
        return cls(r.prep.keep, r.prep.mu, r.prep.sd, r.prep.V, r.W, r.c, r.tprep.mu, r.tprep.s, r.fitted, r.lam,
                   t.mean)

    def predict(self, A: np.ndarray) -> np.ndarray:
        """Exactly ``RidgeFit.predict``: B_hat in original units, NaN for targets not fitted."""
        Z = ((np.asarray(A, dtype=np.float64)[:, self.keep] - self.mu) / self.sd) @ self.V
        out = (Z @ np.nan_to_num(self.W) + self.c) * self.ts + self.tmu
        out[:, ~self.fitted] = np.nan
        return out

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, **{k: getattr(self, k) for k in self.__dataclass_fields__})
        return buf.getvalue()

    @classmethod
    def from_file(cls, path: str | Path) -> FrozenTransition:
        with np.load(path) as z:
            return cls(**{k: z[k] for k in cls.__dataclass_fields__})


# ------------------------------------------------------------------------------------------------ A.3 rho
def _target_errors(pred: np.ndarray, base: np.ndarray, ref: np.ndarray, bs: EV.GroupBootstrap, kind: str):
    obs = np.isfinite(ref) & np.isfinite(pred) & np.isfinite(base)
    if not obs.any():
        nan = np.full(bs.n_boot, np.nan)
        return obs, math.nan, nan, math.nan, nan
    if kind == "mae":
        er, em = np.abs(pred - ref), np.abs(base - ref)
    elif kind == "rmse":
        er, em = (pred - ref) ** 2, (base - ref) ** 2
    else:
        raise ValueError(kind)
    er, em = np.where(obs, er, 0.0), np.where(obs, em, 0.0)
    pr, rr = bs.pw_mean(er, obs)
    pm, rm = bs.pw_mean(em, obs)
    if kind == "rmse":
        pr, rr, pm, rm = math.sqrt(pr), np.sqrt(rr), math.sqrt(pm), np.sqrt(rm)
    return obs, pr, rr, pm, rm


def rho_analysis(pred: np.ndarray, base: np.ndarray, ref: np.ndarray, groups: np.ndarray, fitted: np.ndarray,
                 bs: EV.GroupBootstrap, st: dict, kind: str = "mae", restrict: set[str] | None = None,
                 sd: np.ndarray | None = None) -> tuple[dict, dict]:
    """A.3 on pooled rows: per target the group-weighted error of the ridge prediction and of the baseline (each
    group's observed rows share weight 1), rho_j = 1 - E_ridge / E_mean on the pooled rows, NE by the estimability
    rules (fitted in all fits, observed rows from >= 20 groups, E_mean > 0); families = mean of their estimable
    targets; rho_ISIC = mean over the estimable families of ``rho_families`` (>= 2 families and >= 2 targets).
    The replicates share the bootstrap draw (paired); a zero denominator gives an NE replicate, counted. ``restrict``
    limits the targets (delta rho). Returns (aggregates, replicate arrays)."""
    groups = np.asarray(groups).astype(str)
    per, reps = {}, {}
    for j, t in enumerate(TARGETS):
        if restrict is not None and t not in restrict:
            continue
        obs, pr, rr, pm, rm = _target_errors(pred[:, j], base[:, j], ref[:, j], bs, kind)
        n_groups = int(np.unique(groups[obs]).size)
        reasons = []
        if not bool(fitted[j]):
            reasons.append("not_fitted_in_every_fit")
        if n_groups < st["min_heldout_groups"]:
            reasons.append(f"observed_groups_below_{st['min_heldout_groups']}")
        if not (pm > 0):
            reasons.append("baseline_error_not_positive")
        rho = 1.0 - pr / pm if pm > 0 else math.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            rj = np.where(rm > 0, 1.0 - rr / np.where(rm > 0, rm, 1.0), np.nan)
        est = not reasons
        d = {"estimable": est, "ne_reasons": reasons, "n_rows": int(obs.sum()), "n_groups": n_groups,
             f"{kind}_ridge": _f(pr), f"{kind}_mean": _f(pm)}
        if sd is not None:
            s = float(sd[j])
            d["reporting_sd"] = _f(s)
            d[f"{kind}_ridge_normalised"] = _f(pr / s) if s > 0 else None
            d[f"{kind}_mean_normalised"] = _f(pm / s) if s > 0 else None
        d["rho"] = interval(rho, rj) if est else {"value": None, "ne": True}
        per[t] = d
        if est:
            reps[t] = rj
    fams, frep = {}, {}
    for fam in [*st["rho_families"], "lesion"]:
        est = [t for t in FAMILIES[fam] if t in reps]
        if est:
            point = float(np.mean([per[t]["rho"]["value"] for t in est]))
            r = np.mean(np.stack([reps[t] for t in est]), axis=0)        # an NE target replicate makes it NE
            fams[fam] = {"estimable": True, "targets": est, "rho": interval(point, r)}
            frep[fam] = r
        else:
            fams[fam] = {"estimable": False, "targets": [], "rho": {"value": None, "ne": True}}
    est_f = [f for f in st["rho_families"] if f in frep]
    n_t = sum(len(fams[f]["targets"]) for f in est_f)
    agg_ok = len(est_f) >= st["min_families"] and n_t >= st["min_targets"]
    agg = {"estimable": agg_ok, "families": est_f, "n_targets": n_t, "kind": kind,
           "note": "lesion family reported separately, never in the aggregate"}
    if agg_ok:
        r = np.mean(np.stack([frep[f] for f in est_f]), axis=0)
        agg["rho"] = interval(float(np.mean([fams[f]["rho"]["value"] for f in est_f])), r)
        frep["_aggregate"] = r
    else:
        agg["rho"] = {"value": None, "ne": True}
    return {"targets": per, "families": fams, "aggregate": agg}, frep


def estimable_targets(res: dict) -> set[str]:
    return {t for t, d in res["targets"].items() if d["estimable"]}


def delta_rho(a: dict, b: dict, bs: EV.GroupBootstrap, st: dict, kind: str = "mae") -> dict:
    """A.3 delta rho = rho(a) - rho(b) on the targets (and so the families) estimable in BOTH cells, both recomputed
    with the same bootstrap draw. ``a`` and ``b`` are dicts with ``pred``, ``base``, ``ref``, ``groups``, ``fitted``
    and the first-pass result ``res`` of ``rho_analysis`` for that kind."""
    common = estimable_targets(a["res"]) & estimable_targets(b["res"])
    ra, pa = rho_analysis(a["pred"], a["base"], a["ref"], a["groups"], a["fitted"], bs, st, kind, common)
    rb, pb = rho_analysis(b["pred"], b["base"], b["ref"], b["groups"], b["fitted"], bs, st, kind, common)
    out = {"kind": kind, "common_targets": sorted(common), "families": {}}
    for fam in st["rho_families"]:
        if fam in pa and fam in pb:
            out["families"][fam] = interval(ra["families"][fam]["rho"]["value"] - rb["families"][fam]["rho"]["value"],
                                            pa[fam] - pb[fam])
        else:
            out["families"][fam] = {"value": None, "ne": True}
    ok = ra["aggregate"]["estimable"] and rb["aggregate"]["estimable"]
    out["estimable"] = ok
    out["rho_a"] = ra["aggregate"]["rho"]
    out["rho_b"] = rb["aggregate"]["rho"]
    out["delta"] = (interval(ra["aggregate"]["rho"]["value"] - rb["aggregate"]["rho"]["value"],
                             pa["_aggregate"] - pb["_aggregate"]) if ok else {"value": None, "ne": True})
    return out


def pinv_comparator(pred_p: np.ndarray, base: np.ndarray, ref: np.ndarray, bs: EV.GroupBootstrap,
                    estimable: set[str]) -> dict:
    """A.2 comparator: the pseudoinverse's group-weighted MAE ratio per estimable target (point estimates only)."""
    out = {}
    for t in sorted(estimable, key=TIDX.get):
        j = TIDX[t]
        _, pr, _, pm, _ = _target_errors(pred_p[:, j], base[:, j], ref[:, j], bs, "mae")
        out[t] = {"mae_pinv": _f(pr), "rho_pinv": _f(1.0 - pr / pm) if pm > 0 else None}
    return out


def _both(y: np.ndarray) -> bool:
    return bool((y == 1).any() and (y == 0).any())


def presence_decoding(pred: np.ndarray, ref: np.ndarray, bs: EV.GroupBootstrap) -> dict:
    """Section 8: per pattern, AUROC and Brier of the transition's Boolean score against ``<p>_present``."""
    out = {}
    for t in PRESENCE:
        j = TIDX[t]
        s, y = pred[:, j], ref[:, j]
        rows = np.isfinite(s) & np.isfinite(y)
        out[t] = {"auroc": stat_ci(bs, rows, lambda i, s=s, y=y: EV.auroc(y[i], s[i]) if _both(y[i]) else np.nan),
                  "brier": stat_ci(bs, rows, lambda i, s=s, y=y: float(np.mean((s[i] - y[i]) ** 2))
                                   if _both(y[i]) else np.nan),
                  "prevalence": _f(np.mean(y[rows])) if rows.any() else None}
    return out


# ------------------------------------------------------------------------------------------------ A.4 decoders
def fit_decoders(scores: np.ndarray, ref: np.ndarray, st: dict) -> dict[str, dict]:
    """A.4: per pattern, ``fit_boolean_thresholds`` (Youden, ties to the smallest score, central 20 % band) of the
    ridge score against the reference presence. A set without both classes (or a target not fitted) leaves that
    decoder NE; its attribute is then unavailable (decision A3 of the analysis decisions payload)."""
    out = {}
    for k, t in enumerate(PRESENCE):
        s, r = scores[:, k], ref[:, k]
        try:
            theta, delta, det = S.fit_boolean_thresholds(s, r, st["central_fraction"], return_details=True)
            out[t] = {"fitted": True, "theta": float(theta), "delta": float(delta), "details": det}
        except ValueError as exc:
            out[t] = {"fitted": False, "ne_reason": str(exc)}
    return out


def decoder_states(scores: np.ndarray, decoders: dict) -> np.ndarray:
    """(n, 4) present 1 / absent 0 / uncertain or NE -1."""
    out = np.full(scores.shape, S.UNAVAILABLE, dtype=np.int64)
    for k, t in enumerate(PRESENCE):
        d = decoders[t]
        if d["fitted"]:
            out[:, k] = S.boolean_states(scores[:, k], d["theta"], d["delta"])
    return out


# ------------------------------------------------------------------------------------------------ section 9 record
def decision_record(scope: dict, temperatures: dict[str, float], t_model: float, source: dict, *,
                    analysis_decisions_sha256: str) -> dict:
    """The section 9 decision record; it binds the analysis decisions payload (M3) that the transition, decoders and
    rules fitted after it follow."""
    T0 = float(temperatures[AD.HEADS[0]])
    if not (math.isfinite(T0) and T0 > 0 and math.isfinite(float(t_model))):
        raise DecisionRecordError("a decision record needs a positive finite T0 and a finite t_model")
    if not (isinstance(analysis_decisions_sha256, str) and len(analysis_decisions_sha256) == 64):
        raise DecisionRecordError("a decision record binds the SHA-256 of the analysis decisions payload")
    return {"schema": DECISION_SCHEMA, "scope": scope, "head": AD.HEADS[0],
            "rule": "d_model = 1 if sigmoid(L0 / T0) >= t_model (design plan 9)",
            "temperatures": {h: float(temperatures[h]) for h in AD.HEADS}, "T0": T0, "t_model": float(t_model),
            "source": source, "analysis_decisions_sha256": analysis_decisions_sha256, "label": LABEL}


def write_decision_record(path: str | Path, rec: dict) -> str:
    """Writes the record once, atomically, BEFORE any transition, decoder or rule of that model is fitted; returns
    its SHA-256. An existing identical record is kept; one with any other value (T0, t_model, scope or source) is
    refused: the decision is never re-derived (design plan 9)."""
    path = Path(path)
    data = canonical_json(rec)
    if path.exists():
        old = path.read_bytes()
        if old != data:
            raise DecisionRecordError(f"{path.name}: a decision record with other values exists; d_model is never "
                                      "re-derived (design plan 9)")
        return sha256_bytes(old)
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def load_decision_record(path: str | Path, sha256: str | None = None) -> dict:
    raw = Path(path).read_bytes()
    if sha256 is not None and sha256_bytes(raw) != sha256:
        raise DecisionRecordError(f"{Path(path).name} differs from its bound SHA-256")
    rec = json.loads(raw)
    if rec.get("schema") != DECISION_SCHEMA:
        raise DecisionRecordError(f"{Path(path).name}: not a decision record")
    return rec


def decide(L0: np.ndarray, rec: dict, T0: float | None = None, t_model: float | None = None) -> np.ndarray:
    """d_model = 1[sigmoid(L0 / T0) >= t_model] with the RECORD's values. A caller that passes other values is
    refused (the record binds the decision)."""
    if (T0 is not None and float(T0) != rec["T0"]) or (t_model is not None and float(t_model) != rec["t_model"]):
        raise DecisionRecordError("T0 or t_model differs from the decision record; the decision is frozen")
    return (expit(np.asarray(L0, dtype=np.float64) / rec["T0"]) >= rec["t_model"]).astype(np.int64)


# ------------------------------------------------------------------------------------------------ A.5 rules
def anchor_rows(image_ids, groups, rows: np.ndarray, salt: str) -> np.ndarray:
    """One anchor per group among ``rows``: the image with the smallest SHA-256 of ``salt`` + image id (section 6)."""
    best: dict[str, tuple[str, int]] = {}
    for r in np.flatnonzero(rows):
        key = hashlib.sha256((salt + str(image_ids[r])).encode("utf-8")).hexdigest()
        g = str(groups[r])
        if g not in best or key < best[g][0]:
            best[g] = (key, int(r))
    return np.sort(np.array([r for _, r in best.values()], dtype=np.int64))


def _majority(d: np.ndarray) -> int:
    """Majority class; ties (and an empty set) go to negative."""
    d = np.asarray(d)
    return 1 if int((d == 1).sum()) > int((d == 0).sum()) else 0


def fit_rulebook(values: np.ndarray, d: np.ndarray, groups: np.ndarray, decoders: dict, st: dict,
                 decision_record_sha256: str) -> dict:
    """A.5 on the anchors. ``values``: (n_anchor, len(RULE_TARGETS)) feature values (presence columns are ridge
    scores). Continuous attributes: ``bootstrap_stability`` (which fits ``fit_discretizer`` once on all anchors) and
    only the retained cuts; an attribute without a retained cut carries one bin and is left out (decision A2).
    Boolean attributes: the A.4 decoder states (left out when NE, A3). Left-out attributes are recorded with their
    reasons (``dropped_attributes``) beside the explicit attribute list (``rule_attributes``, A1). Discovery:
    ``discover_rules`` with group counts, ranked as it ranks them; default rule = the majority d_model of the uncovered
    anchors, ties to negative. Returns the frozen rulebook (no per-image value)."""
    d = np.asarray(d, dtype=np.int64)
    groups = np.asarray(groups).astype(str)
    attrs, cols, stability, dropped = [], [], [], []
    disc, stab = st["discretiser"], st["stability"]
    for k, t in enumerate(RULE_TARGETS):
        v = values[:, k]
        if t in PRESENCE:
            dec = decoders[t]
            if dec["fitted"]:
                attrs.append({"name": t, "kind": "boolean", "theta": dec["theta"], "delta": dec["delta"]})
                cols.append(S.boolean_states(v, dec["theta"], dec["delta"]))
            else:                                                  # A3: an NE decoder leaves the attribute out
                dropped.append({"name": t, "kind": "boolean",
                                "reason": "decoder NE: " + str(dec.get("ne_reason", "not fitted"))})
            continue
        rec = {"name": t, "retained_cuts": [], "cuts": [], "recurrence": []}
        if np.isfinite(v).sum() >= 2:
            try:
                sb = S.bootstrap_stability(v, d, groups, disc["profile"], n_boot=stab["n_boot"], seed=stab["seed"],
                                           tol_iqr=stab["tol_iqr"], min_recurrence=stab["min_recurrence"],
                                           max_bins=disc["max_bins"], max_depth=disc["max_depth"],
                                           min_gain_bits=disc["min_gain_bits"], w_entropy=disc["w_entropy"])
                rec.update(cuts=[float(c) for c in sb["cuts"]], retained_cuts=[float(c) for c in sb["retained_cuts"]],
                           recurrence=[_f(x) for x in sb["recurrence"]], min_leaf=int(sb["fit"]["min_leaf"]))
            except ValueError as exc:
                rec["ne_reason"] = str(exc)
        else:
            rec["ne_reason"] = "fewer than two finite anchor values"
        stability.append(rec)
        if rec["retained_cuts"]:
            attrs.append({"name": t, "kind": "continuous", "cuts": rec["retained_cuts"]})
            cols.append(S.apply_cuts(v, rec["retained_cuts"]))
        else:                                                      # A2: no retained cut, no attribute
            dropped.append({"name": t, "kind": "continuous",
                            "reason": rec.get("ne_reason") or "no retained cut (bootstrap stability)"})
    Sm = np.stack(cols, axis=1) if cols else np.zeros((len(d), 0), dtype=np.int64)
    rules, stats = [], {}
    if Sm.shape[1]:
        dis = st["discovery"]
        found, stats = S.discover_rules(Sm, d, [a["name"] for a in attrs], beta=dis["beta"],
                                        min_antecedent=dis["min_antecedent"], min_conf=dis["min_conf"],
                                        max_len=dis["max_len"], max_rules=dis["max_rules"], groups=groups,
                                        return_stats=True)
        stats = {k: v for k, v in stats.items() if k != "excluded_by_subset"}
        rules = [{"rule_id": r["rule_id"], "antecedents": [[int(j), n, int(v)] for j, n, v in r["antecedents"]],
                  "consequent": int(r["consequent"]), "antecedent_n": int(r["antecedent_n"]),
                  "joint_n": int(r["joint_n"]), "confidence": float(r["confidence"]),
                  "discovery_tier": r["tier"], "discovery_rank": int(r["discovery_rank"])} for r in found]
    book = {"schema": RULEBOOK_SCHEMA, "rule_attributes": list(RULE_TARGETS), "dropped_attributes": dropped,
            "attributes": attrs, "rules": rules, "default": {}, "n_anchors": len(d),
            "anchor_d_model_positive": int(d.sum()), "stability": stability, "discovery_stats": stats,
            "decision_record_sha256": decision_record_sha256, "settings": {k: st[k] for k in (
                "discretiser", "stability", "discovery")}, "label": LABEL}
    _, fired = apply_rulebook(book, Sm)
    book["default"] = {"consequent": _majority(d[fired < 0]), "n_uncovered_anchors": int((fired < 0).sum()),
                       "rule": "majority d_model of the uncovered anchors, ties to negative"}
    return book


def rulebook_sha256(book: dict) -> str:
    return sha256_bytes(canonical_json(book))


def symbols(book: dict, values: np.ndarray) -> np.ndarray:
    """The book's symbol matrix for rows with feature ``values`` (n, len(RULE_TARGETS))."""
    cols = []
    for a in book["attributes"]:
        v = values[:, RULE_TARGETS.index(a["name"])]
        cols.append(S.boolean_states(v, a["theta"], a["delta"]) if a["kind"] == "boolean"
                    else S.apply_cuts(v, a["cuts"]))
    return np.stack(cols, axis=1) if cols else np.zeros((values.shape[0], 0), dtype=np.int64)


def apply_rulebook(book: dict, Sm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ordered first-match decision: (decision, index of the first fired rule; -1 = the default rule)."""
    n = Sm.shape[0]
    fired = np.full(n, -1, dtype=np.int64)
    dec = np.full(n, int(book["default"].get("consequent", 0)), dtype=np.int64)
    for i in range(len(book["rules"]) - 1, -1, -1):           # reverse order: the earliest match is written last
        r = book["rules"][i]
        m = np.ones(n, dtype=bool)
        for j, _, v in r["antecedents"]:
            m &= Sm[:, j] == v
        fired[m] = i
        dec[m] = r["consequent"]
    return dec, fired


def tier_of(matched: int, agree: int) -> tuple[str, float | None]:
    lb = S.wilson_interval(agree, matched)[0] if matched > 0 else math.nan
    if matched < TIER_MIN_MATCHED:
        return PROVISIONAL, _f(lb)
    return (CERTIFIED if lb >= TIER_MIN_LOWER else UNCERTIFIED), _f(lb)


def rule_agreement(book: dict, Sm: np.ndarray, d: np.ndarray, label_tiers: bool) -> list[dict]:
    """Each rule's (and the default rule's) agreement with d_model on the rows it fires FIRST (first-match counting,
    as in the D36 certification convention). ``label_tiers`` gives the fold gate tiers (A.5); without it (the
    validation split, which is reused) only DESCRIPTIVE agreement is reported and no tier word is used."""
    _, fired = apply_rulebook(book, Sm)
    out = []
    for i in [*range(len(book["rules"])), -1]:
        cons = book["rules"][i]["consequent"] if i >= 0 else book["default"]["consequent"]
        m = fired == i
        matched, agree = int(m.sum()), int((d[m] == cons).sum())
        lo, hi = S.wilson_interval(agree, matched) if matched else (math.nan, math.nan)
        rec = {"rule": book["rules"][i]["rule_id"] if i >= 0 else "default", "consequent": int(cons),
               "matched": matched, "agree": agree, "agreement": _f(agree / matched) if matched else None,
               "wilson95": [_f(lo), _f(hi)]}
        if label_tiers:
            rec["tier"] = tier_of(matched, agree)[0]
        else:
            rec["label"] = QUALIFIED_LABEL
            rec["meets_tier_thresholds_descriptively"] = bool(matched >= TIER_MIN_MATCHED and math.isfinite(lo)
                                                              and lo >= TIER_MIN_LOWER)
        out.append(rec)
    return out


def balanced_fidelity(dec: np.ndarray, d: np.ndarray) -> float:
    if not _both(d):
        return math.nan
    return 0.5 * (float(np.mean(dec[d == 1] == 1)) + float(np.mean(dec[d == 0] == 0)))


def route_metrics(dec: np.ndarray, d: np.ndarray, fired: np.ndarray, qualified: np.ndarray,
                  bs: EV.GroupBootstrap, rows: np.ndarray | None = None) -> dict:
    """Fidelity and balanced fidelity of a decision to d_model, coverage by rules (a non-default rule fired) and the
    share routed to qualified rules (CERTIFIED on the fold gate; on test, rules meeting the tier thresholds in the
    descriptive validation agreement), each with its group bootstrap interval."""
    rows = np.ones(len(d), dtype=bool) if rows is None else rows
    return {"fidelity": stat_ci(bs, rows, lambda i: float(np.mean(dec[i] == d[i]))),
            "balanced_fidelity": stat_ci(bs, rows, lambda i: balanced_fidelity(dec[i], d[i])),
            "coverage_by_rules": stat_ci(bs, rows, lambda i: float(np.mean(fired[i] >= 0))),
            "qualified_coverage": stat_ci(bs, rows, lambda i: float(np.mean(qualified[i])))}


def fit_baselines(Sm: np.ndarray, d: np.ndarray, st: dict) -> dict:
    """A.5 baselines on the anchors' symbols: CART (sklearn, <= 12 leaves, min leaf 30, gini, random_state 0), 1R
    (the best single attribute by anchor accuracy, ties in registry order; per symbol the majority d_model, ties to
    negative; an unseen symbol gets the overall majority) and the majority class (ties to negative)."""
    d = np.asarray(d, dtype=np.int64)
    out: dict[str, Any] = {"majority": _majority(d)}
    if Sm.shape[1] == 0:
        out["cart"] = out["one_r"] = None
        return out
    from sklearn.tree import DecisionTreeClassifier
    c = st["cart"]
    out["cart"] = DecisionTreeClassifier(max_leaf_nodes=c["max_leaf_nodes"], min_samples_leaf=c["min_samples_leaf"],
                                         criterion=c["criterion"], random_state=c["random_state"]).fit(Sm, d)
    best = None
    for j in range(Sm.shape[1]):
        table = {int(v): _majority(d[Sm[:, j] == v]) for v in np.unique(Sm[:, j])}
        acc = float(np.mean(np.array([table[int(v)] for v in Sm[:, j]]) == d))
        if best is None or acc > best["train_accuracy"]:
            best = {"attribute": j, "table": table, "train_accuracy": acc}
    out["one_r"] = {**best, "fallback": out["majority"]}
    return out


def predict_baselines(base: dict, Sm: np.ndarray) -> dict[str, np.ndarray | None]:
    """The baselines' decisions on the rows of ``Sm``; zero rows give empty decisions (CART never sees zero rows)."""
    n = Sm.shape[0]
    out: dict[str, np.ndarray | None] = {"majority": np.full(n, base["majority"], dtype=np.int64)}
    if base["cart"] is None:
        out["cart"] = None
    else:
        out["cart"] = base["cart"].predict(Sm).astype(np.int64) if n else np.zeros(0, dtype=np.int64)
    o = base["one_r"]
    out["one_r"] = (np.array([o["table"].get(int(v), o["fallback"]) for v in Sm[:, o["attribute"]]], dtype=np.int64)
                    if o is not None else None)
    return out


def baseline_summary(base: dict, attrs: list[dict]) -> dict:
    o = base["one_r"]
    return {"majority": base["majority"],
            "cart_leaves": int(base["cart"].get_n_leaves()) if base["cart"] is not None else None,
            "one_r": {"attribute": attrs[o["attribute"]]["name"], "train_accuracy": o["train_accuracy"],
                      "table": {str(k): v for k, v in o["table"].items()}} if o is not None else None}


# ------------------------------------------------------------------------------------------------ A.6 localisation
def block_mean(cov: np.ndarray, r: int) -> np.ndarray:
    """(..., s, s) coverage -> (..., r, r) exact block means (s a multiple of r); maps are never interpolated."""
    s = cov.shape[-1]
    if cov.shape[-2] != s or s % r:
        raise ValueError("coverage must be square with a side divisible by the map resolution")
    f = s // r
    return cov.reshape(*cov.shape[:-2], r, f, r, f).mean(axis=(-3, -1))


def mass_share(maps: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """sum(positive map x coverage) / sum(positive map); zero positive mass (or a missing map) -> NaN (NE)."""
    pos = np.maximum(maps, 0.0)
    tot = pos.sum(axis=(-2, -1))
    num = (pos * cov).sum(axis=(-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, num / np.where(tot > 0, tot, 1.0), np.nan)


def pointing(maps: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Hit (1.0) when the coverage of the argmax cell (ties to the lowest row-major index) is > 0. The argmax is taken
    on the positive part, and a map without positive mass is NE, as for mass share (decision A6)."""
    pos = np.nan_to_num(np.maximum(maps, 0.0), nan=0.0)
    n = pos.shape[0]
    if n == 0:                                                   # zero rows (an empty sensitivity subset)
        return np.zeros(0, dtype=np.float64)
    flat = pos.reshape(n, -1)
    am = flat.argmax(axis=1)                                     # numpy returns the first maximum
    hit = cov.reshape(n, -1)[np.arange(n), am] > 0
    ok = np.isfinite(maps).all(axis=(-2, -1)) & (flat.sum(axis=1) > 0)
    return np.where(ok, hit.astype(np.float64), np.nan)


def check_centre_hits(hits: np.ndarray, n: int) -> np.ndarray:
    """A5: the cached centre-point hits of ``n`` images (columns ``CENTRE_HIT_COLUMNS``, values 0/1) as float64. They
    are the full-resolution mask memberships computed at cache construction (never the coverage grid)."""
    h = np.asarray(hits)
    if h.shape != (n, len(CENTRE_HIT_COLUMNS)) or not np.isin(h, (0, 1)).all():
        raise AnalysisStop(f"the centre-point hits must be ({n}, {len(CENTRE_HIT_COLUMNS)}) values 0/1")
    return h.astype(np.float64)


def baseline_map(kind: str, r: int, n: int) -> np.ndarray:
    m = np.zeros((r, r))
    if kind == "uniform":
        m[:] = 1.0
    elif kind == "centre":
        lo = r // 2 - CENTRE_CELLS // 2
        m[lo:lo + CENTRE_CELLS, lo:lo + CENTRE_CELLS] = 1.0
    else:
        raise ValueError(kind)
    return np.broadcast_to(m, (n, r, r))


def _gw(bs: EV.GroupBootstrap, values: np.ndarray) -> dict:
    """A8: the group-weighted mean (each near-duplicate group's rows share weight 1) of the finite values, with the
    shared group bootstrap interval."""
    rows = np.isfinite(values)
    if not rows.any():
        return {"value": None, "ne": True, "n_rows": 0}
    point, reps = bs.pw_mean(np.where(rows, values, 0.0), rows)
    return {**interval(point, reps), "n_rows": int(rows.sum())}


def _gw_ne(bs: EV.GroupBootstrap, values: np.ndarray, rows: np.ndarray) -> dict:
    """``_gw`` of ``values`` on ``rows`` with the NE count beside it (A6): rows whose value is NE (zero positive mass
    or no map) are counted in ``n_ne`` and never imputed."""
    rows = np.asarray(rows, dtype=bool)
    return {**_gw(bs, np.where(rows, values, np.nan)), "n_ne": int((rows & ~np.isfinite(values)).sum())}


def regions(lesion64: np.ndarray, pattern64: np.ndarray, present: np.ndarray, r: int,
            centre_hits: np.ndarray | None = None) -> dict[str, tuple]:
    """The A.6 regions at map resolution: the lesion (all images) and each R_p on the images where it is present.
    Each entry: (coverage at resolution r, image selection, the A5 centre-point hit of each image from the
    full-resolution mask (``centre_hits`` column, float 0/1), or None when ``centre_hits`` is not given)."""
    n = lesion64.shape[0]
    h = None if centre_hits is None else check_centre_hits(centre_hits, n)
    out = {"lesion": (block_mean(lesion64, r), np.ones(n, dtype=bool), None if h is None else h[:, 0])}
    for k, p in enumerate(AD.PATTERNS):
        out[p] = (block_mean(pattern64[:, k], r), present[:, k] == 1, None if h is None else h[:, 1 + k])
    return out


def localisation(maps: np.ndarray, lesion64: np.ndarray, pattern64: np.ndarray, present: np.ndarray,
                 bs: EV.GroupBootstrap, centre_hits: np.ndarray) -> dict:
    """A.6 for one map type on the bootstrap's rows (NaN maps = rows without a map): group-weighted mean mass share
    and pointing per region (A8), each with its NE count (A6); the centre-point comparator (A5: mass share on the
    central 2 x 2 cells of the map grid; pointing = the cached full-resolution membership of the image's centre point,
    ``centre_hits``, columns ``CENTRE_HIT_COLUMNS``) and the uniform map, on the same rows."""
    r = maps.shape[-1]
    have = np.isfinite(maps).all(axis=(-2, -1))
    out = {"resolution": r, "n_maps": int(have.sum())}
    for name, (cov, sel, hit) in regions(lesion64, pattern64, present, r, centre_hits).items():
        rows = sel & have
        ms, pt = mass_share(maps, cov), pointing(maps, cov)
        res = {"n_images": int(rows.sum()), "n_zero_positive_mass_ne": int((rows & ~np.isfinite(ms)).sum()),
               "mass_share": _gw_ne(bs, ms, rows), "pointing": _gw_ne(bs, pt, rows)}
        cen, uni = baseline_map("centre", r, maps.shape[0]), baseline_map("uniform", r, maps.shape[0])
        res["centre_baseline"] = {"mass_share": _gw_ne(bs, mass_share(cen, cov), rows), "mass_share_grid": r,
                                  "pointing": _gw_ne(bs, hit, rows),
                                  "pointing_source": "full_resolution_mask_centre_pixel"}
        res["uniform_baseline"] = {"mass_share": _gw_ne(bs, mass_share(uni, cov), rows),
                                   "pointing": _gw_ne(bs, pointing(uni, cov), rows)}
        out[name] = res
    return out


def _paired(bs: EV.GroupBootstrap, a: np.ndarray, b: np.ndarray, cov: np.ndarray, rows: np.ndarray) -> dict:
    """Paired a-minus-b mass share and pointing on ``rows`` (NE when either map is NE; counted)."""
    return {"n_images": int(rows.sum()),
            "mass_share": _gw_ne(bs, mass_share(a, cov) - mass_share(b, cov), rows),
            "pointing": _gw_ne(bs, pointing(a, cov) - pointing(b, cov), rows)}


def grid_minus_gradcam(grid: np.ndarray, gradcam16: np.ndarray, lesion64: np.ndarray, pattern64: np.ndarray,
                       present: np.ndarray, bs: EV.GroupBootstrap) -> dict:
    """Paired grid-minus-Grad-CAM mass share and pointing at 4 x 4 (Grad-CAM block-averaged to 4 x 4, never
    interpolated), on the images that have both maps, each with its NE count."""
    gc4 = block_mean(gradcam16, 4)
    have = np.isfinite(grid).all(axis=(-2, -1)) & np.isfinite(gc4).all(axis=(-2, -1))
    return {name: _paired(bs, grid, gc4, cov, sel & have)
            for name, (cov, sel, _) in regions(lesion64, pattern64, present, 4).items()}


def randomisation_change(trained: np.ndarray, randomised: dict[str, np.ndarray], lesion64: np.ndarray,
                         pattern64: np.ndarray, present: np.ndarray, bs: EV.GroupBootstrap) -> dict:
    """A.6 control: per variant (head; head + last stage) the change randomised - trained of mass share and of
    pointing on the same rows (those with both maps), with intervals and NE counts; descriptive, no pass or fail
    threshold."""
    r = trained.shape[-1]
    have = np.isfinite(trained).all(axis=(-2, -1))
    out = {}
    for v, m in randomised.items():
        hv = have & np.isfinite(m).all(axis=(-2, -1))
        out[v] = {name: _paired(bs, m, trained, cov, sel & hv)
                  for name, (cov, sel, _) in regions(lesion64, pattern64, present, r).items()}
    return out


# ------------------------------------------------------------------------------------------------ A.7 classification
def _guard(fn):
    def g(y, p):
        return fn(y, p) if _both(y) else np.nan
    return g


def _head_metrics(y: np.ndarray, p: np.ndarray, pred: np.ndarray | None, bins: int) -> dict:
    """The A.7 statistics of one head as functions of row indices (head 0 adds the calibration and threshold ones)."""
    def g(fn):
        return lambda i: fn(y[i], p[i], None if pred is None else pred[i]) if _both(y[i]) else np.nan
    fns = {"auroc": g(lambda yy, pp, _: EV.auroc(yy, pp)), "ap": g(lambda yy, pp, _: EV.average_precision(yy, pp))}
    if pred is not None:
        fns.update(
            brier=g(lambda yy, pp, _: float(np.mean((pp - yy) ** 2))),
            ece_equal_mass=g(lambda yy, pp, _: EV.ece_equal_mass(yy, pp, bins)[0]),
            calibration_intercept=g(lambda yy, pp, _: EV.calibration_slope_intercept(yy, pp)[0]),
            calibration_slope=g(lambda yy, pp, _: EV.calibration_slope_intercept(yy, pp)[1]),
            sensitivity=g(lambda yy, _, dd: float(np.mean(dd[yy == 1]))),
            specificity=g(lambda yy, _, dd: float(np.mean(~dd[yy == 0]))))
    return fns


def classification(P: np.ndarray, Y: np.ndarray, thr: np.ndarray, bs: EV.GroupBootstrap, st: dict) -> dict:
    """A.7: AUROC and AP per head; head 0: Brier, equal-mass ECE (10 bins), calibration intercept and slope,
    sensitivity and specificity at the threshold (per row, so pooled folds keep their own). One class -> NE."""
    out = {}
    for h, head in enumerate(AD.HEADS):
        p, y = P[:, h], Y[:, h]
        rows = np.isfinite(p) & np.isfinite(y)
        res = {"n_rows": int(rows.sum()), "n_positive": int((y[rows] == 1).sum())}
        fns = _head_metrics(y, p, (p >= thr) if h == 0 else None, st["ece_bins"])
        res.update({name: stat_ci(bs, rows, fn) for name, fn in fns.items()})
        out[head] = res
    return out


def calibrate_variant(L: np.ndarray, Y: np.ndarray, fit_temperature, max_f1_threshold) -> dict:
    """Section 11: per head the NLL temperature in [0.05, 20] and the max-F1 threshold of head 0 over the unique
    calibrated probabilities (ties to the larger). A validation head without both classes STOPS (decision A9: the
    plan's stop for the threshold set applies to every head's temperature as well). Never called on test, where a
    degenerate estimate is NE."""
    temps = {}
    for h, head in enumerate(AD.HEADS):
        if not _both(Y[:, h]):
            raise AnalysisStop(f"{head}: the calibration set lacks a class (design plan 11: stop)")
        temps[head] = float(fit_temperature(L[:, h], Y[:, h]))
    p0 = expit(L[:, 0] / temps[AD.HEADS[0]])
    return {"temperatures": temps, "t_model": float(max_f1_threshold(p0, Y[:, 0]))}


def calibrated(L: np.ndarray, temps: dict[str, float]) -> np.ndarray:
    return expit(L / np.asarray([temps[h] for h in AD.HEADS])[None, :])


# ------------------------------------------------------------------------------------------------ cross-fitting
def crossfit_cell(cell: str, data: dict, folds: list[dict], st: dict, record_dir: Path, bs: EV.GroupBootstrap,
                  log=None) -> tuple[dict, dict]:
    """Section 9 fold rulebooks and A.2-A.7 cross-fitted on train for one cell. ``data``: image_ids, groups, roles
    (n, K) strings, B (n, 23), Y (n, 2), lesion64, pattern64, present, centre_hits (A5). ``folds``: per fold A, logits,
    probs (n, .), calibration dict and its SHA-256, and the attribution arrays. Per fold, in this order: the decision
    record (binding the analysis decisions payload) is written and hashed; then the transition on ``fit`` rows; decoders on ``select``; cuts, stability and discovery on
    the ``fit`` anchors (inner out-of-fold features); the rulebook is frozen and hashed; the gate tiers; the held-out
    routes and baselines. Returns (aggregates, pooled arrays for the factorial contrasts; never written)."""
    n = len(data["image_ids"])
    B, Y, groups, ids = data["B"], data["Y"], np.asarray(data["groups"]).astype(str), data["image_ids"]
    pred_r = np.full((n, len(TARGETS)), np.nan)
    pred_m, pred_p = pred_r.copy(), pred_r.copy()
    fitted_all = np.ones(len(TARGETS), dtype=bool)
    sds, P_oof, thr = [], np.full((n, 2), np.nan), np.full(n, np.nan)
    book_dec, d_pool, fired_pool = np.full(n, -1), np.full(n, -1), np.full(n, -2)
    cert_pool = np.zeros(n, dtype=bool)
    base_pool = {k: np.full(n, -1) for k in ("cart", "one_r", "majority")}
    gc = np.full((n, 16, 16), np.nan)
    grid = np.full((n, 4, 4), np.nan) if folds[0].get("grid") is not None else None
    rand_gc = {v: np.full((n, 16, 16), np.nan) for v in folds[0]["rand_gradcam"]}
    rand_grid = ({v: np.full((n, 4, 4), np.nan) for v in folds[0]["rand_grid"]} if grid is not None else None)
    fold_out = []
    rc = [TIDX[t] for t in RULE_TARGETS]
    pc = [TIDX[t] for t in PRESENCE]
    for k, fd in enumerate(folds):
        role = data["roles"][:, k]
        fit, sel, gate, held = (role == "fit"), (role == "select"), (role == "gate"), (role == "heldout")
        rdir = Path(record_dir) / cell / f"fold{k}"
        rec = decision_record({"cell": cell, "fit": str(k), "variant": "fold"}, fd["calibration"]["temperatures"],
                              fd["calibration"]["t_model"], {"calibration_json_sha256": fd["calibration_sha256"],
                                                             "fit_on": "select"},
                              analysis_decisions_sha256=st["analysis_decisions_sha256"])
        rec_sha = write_decision_record(rdir / "decision_record.json", rec)     # BEFORE any transition or rule
        d_f = decide(fd["logits"][:, 0], rec)
        tf = fit_transition(fd["A"][fit], B[fit], groups[fit], st)
        allp = tf.ridge.predict(fd["A"])
        pred_r[held], pred_m[held] = allp[held], np.broadcast_to(tf.mean, (int(held.sum()), len(TARGETS)))
        pred_p[held] = tf.pinv(fd["A"][held])
        fitted_all &= tf.ridge.fitted
        sds.append(tf.sd0)
        dec = fit_decoders(allp[sel][:, pc], B[sel][:, pc], st)
        feat = allp.copy()
        feat[fit] = tf.ridge.oof                                   # inner out-of-fold values on the fit rows (A.5)
        anchors = anchor_rows(ids, groups, fit, st["anchor_salt"])
        book = fit_rulebook(feat[anchors][:, rc], d_f[anchors], groups[anchors], dec, st, rec_sha)
        bdata = canonical_json(book)
        atomic_write_bytes(rdir / "rulebook.json", bdata)
        book_sha = sha256_bytes(bdata)
        S_all = symbols(book, feat[:, rc])
        gate_rows = rule_agreement(book, S_all[gate], d_f[gate], label_tiers=True)
        tiers = {(i if i < len(book["rules"]) else -1): g["tier"] for i, g in enumerate(gate_rows)}
        bdec, fired = apply_rulebook(book, S_all)
        book_dec[held], d_pool[held], fired_pool[held] = bdec[held], d_f[held], fired[held]
        cert_pool[held] = np.array([tiers[int(f)] == CERTIFIED for f in fired[held]], dtype=bool)
        base = fit_baselines(S_all[anchors], d_f[anchors], st)
        for name, pr in predict_baselines(base, S_all).items():
            if pr is not None:
                base_pool[name][held] = pr[held]
        P_oof[held] = fd["probs"][held]
        thr[held] = fd["calibration"]["t_model"]
        hr = fd["gradcam_rows"]
        if not np.array_equal(np.sort(hr), np.flatnonzero(held)):
            raise AnalysisStop(f"{cell} fold {k}: the attribution rows are not the held-out fold")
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
            "transition": {"rank": int(tf.ridge.prep.rank), "explained": _f(tf.ridge.prep.explained),
                           "fitted": [t for t, f in zip(TARGETS, tf.ridge.fitted, strict=True) if f],
                           "lambda": {t: _f(x) for t, x, f in zip(TARGETS, tf.ridge.lam, tf.ridge.fitted, strict=True)
                                      if f}},
            "decoders": {t: {k2: v for k2, v in dv.items()} for t, dv in dec.items()},
            "rulebook_sha256": book_sha, "rulebook": book, "gate": gate_rows,
            "gate_tier_counts": {t: sum(1 for g in gate_rows if g["tier"] == t)
                                 for t in (CERTIFIED, UNCERTIFIED, PROVISIONAL)},
            "baselines": baseline_summary(base, book["attributes"]),
        })
        if log:
            log.info("%s fold %d: %d rules, gate %s", cell, k, len(book["rules"]), fold_out[-1]["gate_tier_counts"])
    sd_rep = np.nanmean(np.stack(sds), axis=0) if REPORTING_SD_POOLING == "mean_of_fold_fit_sd_ddof0" else None
    res_mae, _ = rho_analysis(pred_r, pred_m, B, groups, fitted_all, bs, st, "mae", sd=sd_rep)
    res_rmse, _ = rho_analysis(pred_r, pred_m, B, groups, fitted_all, bs, st, "rmse", sd=sd_rep)
    ok = d_pool >= 0
    rules = {"routes_heldout": route_metrics(book_dec, d_pool, fired_pool, cert_pool, bs, ok),
             "qualified_means": "gate-CERTIFIED (first fired rule, fold gate)",
             "baselines_heldout": {name: (stat_ci(bs, ok & (b >= 0), lambda i, b=b: float(np.mean(b[i] == d_pool[i]))),
                                          stat_ci(bs, ok & (b >= 0), lambda i, b=b: balanced_fidelity(b[i], d_pool[i])))
                                   for name, b in base_pool.items()}}
    rules["baselines_heldout"] = {k2: {"fidelity": v[0], "balanced_fidelity": v[1]}
                                  for k2, v in rules["baselines_heldout"].items()}
    loc = {"gradcam": localisation(gc, data["lesion64"], data["pattern64"], data["present"], bs,
                                    data["centre_hits"]),
           "randomisation_gradcam": randomisation_change(gc, rand_gc, data["lesion64"], data["pattern64"],
                                                         data["present"], bs)}
    if grid is not None:
        loc["grid"] = localisation(grid, data["lesion64"], data["pattern64"], data["present"], bs,
                                   data["centre_hits"])
        loc["grid_minus_gradcam_4x4"] = grid_minus_gradcam(grid, gc, data["lesion64"], data["pattern64"],
                                                           data["present"], bs)
        loc["randomisation_grid"] = randomisation_change(grid, rand_grid, data["lesion64"], data["pattern64"],
                                                         data["present"], bs)
    result = {
        "cell": cell, "scope": "cross-fitted on the official train split (pooled out-of-fold held-out rows)",
        "n_images": n, "n_groups": int(np.unique(groups).size), "folds": fold_out,
        "rho_mae": res_mae, "rho_rmse": res_rmse,
        "pinv_comparator": pinv_comparator(pred_p, pred_m, B, bs, estimable_targets(res_mae)),
        "presence_decoding": presence_decoding(pred_r, B, bs),
        "classification": classification(P_oof, Y, thr, bs, st),
        "rules": rules, "localisation": loc, "reporting_sd": REPORTING_SD_POOLING,
        "analysis_decisions_sha256": st["analysis_decisions_sha256"], "label": LABEL,
    }
    pooled = {"pred": pred_r, "base": pred_m, "ref": B, "groups": groups, "fitted": fitted_all,
              "res_mae": res_mae, "res_rmse": res_rmse}
    return result, pooled


def factorial(pooled: dict[str, dict], bs: EV.GroupBootstrap, st: dict) -> dict:
    """Q2: delta rho = rho(grid) - rho(GAP) per backbone (ConvNeXt-T primary), MAE and the RMSE analogue."""
    out = {}
    for bb, (g, p) in {"convnext_tiny": ("cnxt_grid", "cnxt_gap"), "resnet50": ("rn50_grid", "rn50_gap")}.items():
        if g in pooled and p in pooled:
            out[bb] = {"contrast": f"{g} - {p}", "primary": bb == "convnext_tiny"}
            for kind in ("mae", "rmse"):
                a = {**pooled[g], "res": pooled[g][f"res_{kind}"]}
                b = {**pooled[p], "res": pooled[p][f"res_{kind}"]}
                out[bb][kind] = delta_rho(a, b, bs, st, kind)
    return out
