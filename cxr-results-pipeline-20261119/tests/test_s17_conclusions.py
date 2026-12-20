"""Post-S17 RSNA conclusions record (``cxr.rsna-conclusions/1``) on generated fixtures only.

No data, image, model, engine or actual runtime is touched: every fixture lives under a marked ``GENERATED_ONLY`` root
in ``tmp_path``, and every actual-mode call must refuse before any file access. The positive inventory is a literal,
contract-based generated expansion descriptor written out below (settled catalogue metrics, generated frozen axes and
a generated F3 definition); it is not derived from the implementation constants it checks. Case keys and their
organisation labels are read from the root-selected asset ``s17_conclusions_ne_cases.json`` itself.
"""

from __future__ import annotations

import builtins
import copy
import hashlib
import json
import math
from pathlib import Path

import pytest
from conftest import require_module

sc = require_module("cxr_audit.stageio.s17_conclusions")

ASSET = Path(sc.__file__).with_name("s17_conclusions_ne_cases.json")
CASES = {c["case_key"]: c for c in json.loads(ASSET.read_bytes().decode("utf-8"))["cases"]}
LABEL = {k: c["organization_label_not_permission"] for k, c in CASES.items()}
TO_R14 = {"R72.c1": "R14.c1", "R72.c2": "R14.c2", "R72.c3": "R14.c3", "R72.c4": "R14.c4"}

# --------------------------------------------------------------------------- literal generated expansion inventory

CELLS = ["cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap"]
SEEDS = [17, 23, 42, 101, 202]
TIERS = ["certified", "provisional", "uncertified", "default"]
BOOTSTRAP = {"replicates": 2000, "seed": 20260906, "confidence": 0.95, "unit": "patient", "min_valid_fraction": 0.95}
ALL20 = [(c, s) for c in CELLS for s in SEEDS]
FOUR17 = [(c, 17) for c in CELLS]
MAIN = [("cnxt_grid", 17)]
GRID = [("cnxt_grid", 17), ("rn50_grid", 17)]
COHORT = [(None, None)]
COORDS = {**dict.fromkeys(["R03", "R04", "R05", "R06", "R07", "R08", "R09", "R10", "R44", "R49"], COHORT),
          **dict.fromkeys(["R11", "R12", "R13", "R14", "R15", "R16", "R22", "R38", "R40", "R42"], ALL20),
          **dict.fromkeys(["R17", "R20", "R23", "R24", "R37", "R39", "R46", "R47", "R48", "R72", "R73"], FOUR17),
          **dict.fromkeys(["R25", "R26", "R27", "R29", "R33", "R41", "R43"], FOUR17),
          **dict.fromkeys(["R18", "R31", "R35", "R34"], MAIN), "R45": GRID}
SPREAD = {"R17": "aggregate_mae_rho_bundle", "R19": "f3_member_statistic_bundle"}
R48_POP = "spec1678_seed17_complete_nonempty_box"
AXES = {
    "core_head": "core",
    "auxiliary_heads": ["aux_effusion", "aux_cardiomegaly"],
    "target_sets": {"continuous": ["box_union_fraction", "centroid_x", "band_upper"],
                    "localization": ["centroid_x", "band_upper"], "count": ["box_count"],
                    "boolean": ["opacity_core", "consolidation_any"], "opacity": ["opacity_core"],
                    "laterality": ["core_left", "core_right", "core_bilateral"], "rsna_target": ["rsna_target"],
                    "e3m": ["mask_zone_upper"], "e3m_boolean": ["mask_zone_any"]},
    "route_tiers": TIERS,
    "rho_families": {"extent": ["box_union_fraction", "box_area"], "position": ["centroid_x", "centroid_y"],
                     "band": ["band_upper", "band_lower"]},
    "rho_subsets": {"R20": {"extent": ["box_union_fraction"], "position": ["centroid_x"]}, "R73": {}},
    "reason_codes": ["gen_reason_a", "gen_reason_b", "gen_reason_c"],
}
CONFUSION = ["true_positive", "false_positive", "false_negative", "true_negative"]
RESOLUTIONS = ["grid_4x4", "full_canvas"]
NULL_MAPS = ["centre_grid_4x4", "uniform_grid_4x4", "centre_full_canvas", "uniform_full_canvas"]
GRID_DIFF = ["exact_grid_minus_centre", "exact_grid_minus_uniform", "exact_grid_minus_gradcam_grid_4x4"]
CAM_DIFF = ["gradcam_grid_4x4_minus_centre", "gradcam_grid_4x4_minus_uniform", "gradcam_full_canvas_minus_centre",
            "gradcam_full_canvas_minus_uniform"]
# PI1822 D: pointing keeps the centre null only; the uniform energy strata above stay required.
CENTRE_NULLS = ["centre_grid_4x4", "centre_full_canvas"]
GRID_P_DIFF = ["exact_grid_minus_centre", "exact_grid_minus_gradcam_grid_4x4"]
CAM_P_DIFF = ["gradcam_grid_4x4_minus_centre", "gradcam_full_canvas_minus_centre"]


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


F3_DEFINITION, F3_APPROVAL = _sha(b"generated F3 definition"), _sha(b"generated F3 approval")
SOURCE_CONTRACT, SOURCE_VECTOR = _sha(b"generated SOURCE_CONTRACT.json"), _sha(b"generated source vector")


def est(kind="observed_reference", state="continuous", *, normalized=False, family=False, paired=False, rate=False,
        frame=None, anchor=None):
    return {"denominator_kind": kind, "state_kind": state, "normalized": normalized, "family_reduction": family,
            "paired": paired, "rate_required": rate, "frame": frame, "anchor_sample": anchor}


def M(gid, metric, role, domain, keys, *, comp="main", interval=True, ref_free=False, pop="valid_a",
      expo="descriptive", head="none", tset=None, tier="none", strata=None, e=None, link=None):
    return {"catalogue_id": gid, "component": comp, "metric_id": metric, "role": role, "value_domain": domain,
            "interval_required": interval, "reference_free": ref_free, "population": pop, "exposure": expo,
            "expand": {"head": head, "target_set": tset, "tier": tier, "strata": strata},
            "estimand": e or est(), "allowed_case_keys": keys, "link": link}


BOOL = est("class_support", "reconstructed_boolean_state")
RHO = est("observed_reference", "rho_reduction", normalized=True, family=True)
ENERGY = est("localization_energy", "localization", frame="canvas")
POINTING = est("observed_reference", "localization", rate=True, frame="canvas")
E_DIFF = est("localization_energy", "localization", paired=True, frame="canvas")
P_DIFF = est("observed_reference", "localization", paired=True, frame="canvas")


def metrics():
    m = [
        M("R03", "inclusion_count", "inclusion_count", "count", [], interval=False, expo="accounting",
          e=est("none", "cohort")),
        M("R04", "exclusion_count", "exclusion_count", "count", [], interval=False, expo="accounting",
          e=est("none", "cohort")),
        M("R05", "duplicate_count", "duplicate_count", "count", [], interval=False, expo="accounting",
          e=est("none", "cohort")),
        M("R06", "reference_availability", "reference_availability", "proportion", ["R06.c1"], interval=False,
          e=est("valid_a_n", "cohort", rate=True)),
        M("R07", "localization_inventory", "localization_inventory", "count", [], interval=False, expo="accounting",
          e=est("none", "cohort")),
        M("R08", "route_coverage", "coverage", "proportion", ["R08.c1"], interval=False, ref_free=True, tier="tiers",
          e=est("valid_a_n", "route", rate=True)),
        M("R09", "rca_median", "rca_median", "real", ["R09.c1", "R09.c2"], e=est("observed_reference", "localization")),
        M("R10", "orientation_failures", "orientation_failures", "count", [], interval=False, expo="accounting",
          e=est("none", "accounting")),
        M("R44", "detector_ap", "detector_ap", "average_precision", ["R44.c1", "R44.c2"],
          e=est("observed_reference", "localization")),
        M("R49", "reader_sensitivity", "reader_sensitivity", "proportion", ["R49.c1", "R49.c2"], e=est(rate=True)),
    ]
    m += [M("R11", r, r, d, ["R11.c1", "R11.c2"], tset="continuous") for r, d in
          [("mae", "nonnegative"), ("rmse", "nonnegative"), ("median_absolute_error", "nonnegative"),
           ("signed_bias", "real")]]
    m += [M("R12", r, r, "nonnegative", ["R12.c1", "R12.c2", "R12.c3"], tset="continuous", e=est(normalized=True))
          for r in ("normalized_mae", "normalized_rmse")]
    m += [M("R13", r, r, d, ["R13.c1", "R13.c2"], tset="continuous") for r, d in
          [("pearson", "correlation"), ("spearman", "correlation"), ("lin_ccc", "correlation"),
           ("bland_altman_bias", "real"), ("bland_altman_lower_limit", "real"), ("bland_altman_upper_limit", "real")]]
    m += [M("R14", "brier", "brier", "proportion", ["R14.c1", "R14.c3", "R14.c4"], tset="boolean", e=BOOL),
          M("R14", "auroc", "auroc", "auroc", ["R14.c1", "R14.c2", "R14.c3", "R14.c4"], tset="boolean", e=BOOL),
          M("R14", "average_precision", "average_precision", "average_precision",
            ["R14.c1", "R14.c2", "R14.c3", "R14.c4"], tset="boolean", e=BOOL),
          M("R14", "confusion_at_calibrated_threshold", "confusion_count", "count", ["R14.c3"], interval=False,
            expo="accounting", tset="boolean", strata=list(CONFUSION), e=BOOL),
          M("R14", "calibration_intercept", "calibration_intercept", "real", ["R14.c1", "R14.c3", "R14.c4"],
            tset="boolean", e=BOOL),
          M("R14", "calibration_slope", "calibration_slope", "real", ["R14.c1", "R14.c3", "R14.c4"], tset="boolean",
            e=BOOL),
          M("R14", "ece_10_equal_mass", "ece_10_equal_mass", "proportion", ["R14.c1", "R14.c3", "R14.c4"],
            tset="boolean", e=BOOL),
          M("R14", "ece_realized_bins", "ece_realized_bins", "count", [], interval=False, expo="accounting",
            tset="boolean", e=BOOL),
          M("R15", "count_level_mae", "count_level_mae", "nonnegative", ["R15.c1", "R15.c2"], tset="count",
            e=est(state="count_ordinal")),
          M("R15", "level_spearman", "count_level_spearman", "correlation", ["R15.c1", "R15.c2"], tset="count",
            e=est(state="count_ordinal")),
          M("R16", "range_violation_rate", "range_violation_rate", "proportion", ["R16.c1", "R16.c2"],
            tset="continuous", e=est(rate=True)),
          M("R17", "mae_rho", "mae_rho", "real", ["R17.c1", "R17.c2", "R17.c3", "R17.c4"], comp="cell_rho", e=RHO),
          M("R17", "bundle_mae_rho", "mae_rho", "real", ["R17.c1", "R17.c2", "R17.c3", "R17.c4"],
            comp=SPREAD["R17"], e=RHO),
          M("R18", "mae_rho", "mae_rho", "real", ["R18.c1", "R18.c2", "R18.c3"], comp="h6", expo="inferential",
            e=RHO),
          M("R20", "rmse_rho", "rmse_rho", "real", ["R20.c1", "R20.c2", "R20.c3"], e=RHO),
          M("R22", "e3m_normalized_error", "e3m_normalized_error", "nonnegative", ["R22.c1", "R22.c2", "R22.c5"],
            tset="e3m", e=est(normalized=True)),
          M("R22", "e3m_auroc", "auroc", "auroc", ["R22.c1", "R22.c3", "R22.c4", "R22.c5"], tset="e3m_boolean",
            e=BOOL)]
    m += [M("R23", r, r, d, keys, tset="laterality", e=BOOL) for r, d, keys in
          [("brier", "proportion", ["R23.c1", "R23.c3", "R23.c4"]),
           ("prevalence", "proportion", ["R23.c1", "R23.c3", "R23.c4"]),
           ("auroc", "auroc", ["R23.c1", "R23.c2", "R23.c3", "R23.c4"])]]
    m[-2]["estimand"] = est("class_support", "reconstructed_boolean_state", rate=True)
    m.append(M("R23", "confusion_at_development_threshold", "confusion_count", "count", ["R23.c3"], interval=False,
               expo="accounting", tset="laterality", strata=list(CONFUSION), e=BOOL))
    raw = est("matched_target", "raw_score")
    m += [M("R24", "prevalence", "prevalence", "proportion", ["R24.c1", "R24.c3"], tset="rsna_target",
            e=est("matched_target", "raw_score", rate=True)),
          M("R24", "auroc", "auroc", "auroc", ["R24.c1", "R24.c2", "R24.c3"], tset="rsna_target", e=raw),
          M("R24", "average_precision", "average_precision", "average_precision", ["R24.c1", "R24.c2", "R24.c3"],
            tset="rsna_target", e=raw),
          M("R25", "rule_endpoint_accuracy", "rule_endpoint_accuracy", "proportion", ["R25.c1", "R25.c3"],
            tier="tiers_and_overall", e=est("matched_target", "route", rate=True)),
          M("R25", "accuracy_difference", "accuracy_difference", "real", ["R25.c2", "R25.c3"],
            tier="tiers_and_overall", e=est("pairs", "route", paired=True)),
          M("R26", "routed_count", "routed_count", "count", [], interval=False, expo="accounting", tier="tiers",
            e=est("none", "route")),
          M("R27", "coverage", "coverage", "proportion", ["R27.c1", "R27.c3"], ref_free=True,
            tier="tiers_and_overall", e=est("valid_a_n", "route", rate=True)),
          M("R27", "fidelity", "fidelity", "proportion", ["R27.c1", "R27.c3"], tier="tiers_and_overall",
            e=est("route_occupancy", "route", rate=True)),
          M("R27", "balanced_fidelity", "balanced_fidelity", "proportion", ["R27.c2", "R27.c3"],
            tier="tiers_and_overall", e=est("route_occupancy", "route")),
          M("R27", "faithful_coverage", "faithful_coverage", "proportion", ["R27.c1", "R27.c3"],
            tier="tiers_and_overall", e=est("valid_a_n", "route", rate=True)),
          M("R29", "conflict_encounter_rate", "conflict_encounter_rate", "proportion", ["R29.c1", "R29.c2"],
            ref_free=True, e=est("valid_a_n", "route", rate=True)),
          M("R31", "shared_fidelity", "fidelity", "proportion", ["R31.c1", "R31.c4"], tier="tiers_and_overall",
            e=est("route_occupancy", "route", rate=True)),
          M("R31", "shared_balanced_fidelity", "balanced_fidelity", "proportion", ["R31.c2", "R31.c4"],
            tier="tiers_and_overall", e=est("route_occupancy", "route")),
          M("R31", "symbol_agreement", "symbol_agreement", "proportion", ["R31.c3", "R31.c4"],
            strata=["antecedent_a", "antecedent_b"], e=est(rate=True)),
          M("R33", "unprojected_coverage", "unprojected_coverage", "proportion", ["R33.c1"], interval=False,
            ref_free=True, tier="tiers", e=est("valid_a_n", "route", rate=True))]
    aux = {"head": "auxiliary"}
    m += [M("R34", r, r, d, keys, ref_free=ref, tier=tier, e=e, interval=iv, expo=ex, **aux) for r, d, keys, ref, tier,
          e, iv, ex in [
              ("coverage", "proportion", ["R34.c1", "R34.c3"], True, "tiers_and_overall",
               est("valid_a_n", "route", rate=True), True, "descriptive"),
              ("fidelity", "proportion", ["R34.c1", "R34.c3"], False, "tiers_and_overall",
               est("route_occupancy", "route", rate=True), True, "descriptive"),
              ("balanced_fidelity", "proportion", ["R34.c2", "R34.c3"], False, "tiers_and_overall",
               est("route_occupancy", "route"), True, "descriptive"),
              ("faithful_coverage", "proportion", ["R34.c1", "R34.c3"], False, "tiers_and_overall",
               est("valid_a_n", "route", rate=True), True, "descriptive"),
              ("route_count", "count", [], True, "tiers", est("none", "route"), False, "accounting"),
              ("conflict_encounter_rate", "proportion", ["R34.c1", "R34.c3"], True, "none",
               est("valid_a_n", "route", rate=True), True, "descriptive")]]
    m += [M("R34", "near_miss_count", "near_miss_count", "count", [], interval=False, ref_free=True,
            expo="accounting", e=est("none", "route"), **aux),
          M("R34", "reason_code_count", "reason_code_count", "count", [], interval=False, ref_free=True,
            expo="accounting", strata=list(AXES["reason_codes"]), e=est("none", "route"), **aux),
          M("R34", "unprojected_route_count", "unprojected_route_count", "count", [], interval=False, ref_free=True,
            expo="accounting", tier="tiers", e=est("none", "route"), **aux)]
    r35 = {"comp": "label_companion"}
    m += [M("R35", "route_count", "route_count", "count", [], interval=False, expo="accounting", ref_free=True,
            tier="tiers", e=est("none", "route"), **r35),
          M("R35", "coverage", "coverage", "proportion", ["R35.c1", "R35.c2"], ref_free=True,
            e=est("valid_a_n", "route", rate=True), **r35),
          M("R35", "conflict_encounter_rate", "conflict_encounter_rate", "proportion", ["R35.c1", "R35.c2"],
            ref_free=True, e=est("valid_a_n", "route", rate=True), **r35),
          M("R35", "acc_tau_target", "acc_tau_target", "proportion", ["R35.c1", "R35.c2"], tier="tiers_and_overall",
            e=est("matched_target", "route", rate=True, anchor="anchor_r35_target"), **r35),
          M("R35", "audit_tax_same_case", "audit_tax_same_case", "real", ["R35.c1", "R35.c2"],
            tier="tiers_and_overall", e=est("pairs", "route", paired=True), **r35),
          M("R35", "audit_tax_coverage", "audit_tax_coverage", "proportion", ["R35.c1", "R35.c2"],
            tier="tiers_and_overall", e=est("valid_a_n", "route", rate=True), **r35),
          M("R37", "k49_oof_auroc", "k49_oof_auroc", "auroc", ["R37.c1", "R37.c2", "R37.c3"],
            e=est("cohort_class", "cohort")),
          M("R38", "availability_shift", "availability_shift", "proportion", ["R38.c1", "R38.c2"],
            e=est("valid_a_n", "cohort", rate=True)),
          M("R39", "view_mae", "view_mae", "nonnegative", ["R39.c1", "R39.c2"], strata=["pa", "ap", "unknown_view"]),
          M("R40", "qc_stratum_mae", "qc_stratum_mae", "nonnegative", ["R40.c1", "R40.c2"], tset="continuous",
            strata=["localized", "unlocalized"]),
          M("R41", "confident_error_rate", "confident_error_rate", "proportion", ["R41.c1", "R41.c2"],
            e=est(rate=True)),
          M("R42", "sex_stratum_mae", "sex_stratum_mae", "nonnegative", ["R42.c1", "R42.c2"],
            strata=["female", "male", "unknown_sex"])]
    for comp, strata, keys, anchor in [
            ("mask_QC_enrichment", ["default_route", "uncertified_route", "unfaithful_decision"], ["R43.c1", "R43.c2"],
             "anchor_mask_qc"),
            ("support_devices_any", ["support_devices_any"], ["R43.c3"], "anchor_device")]:
        for role, kind in (("stratum_proportion", "stratum"), ("complement_proportion", "complement")):
            m.append(M("R43", f"{comp}_{role}", role, "proportion", keys, comp=comp, strata=strata,
                       e=est(kind, "accounting", rate=True, anchor=anchor)))
    loc = [("R45", "map_energy", "proportion", ["grid_4x4"], ENERGY),           # E33 on the 4x4 grid (grid cells)
           ("R45", "map_pointing", "proportion", ["grid_4x4"], POINTING),
           ("R45", "energy_difference", "real", GRID_DIFF, E_DIFF),
           ("R45", "pointing_difference", "real", GRID_P_DIFF, P_DIFF),         # PI1822 D: centre-only pointing
           ("R46", "map_energy", "proportion", RESOLUTIONS, ENERGY),            # Grad-CAM, grid-summed and canvas
           ("R46", "map_pointing", "proportion", RESOLUTIONS, POINTING),
           ("R47", "null_energy", "proportion", NULL_MAPS, ENERGY),             # centre/uniform nulls, paired diffs
           ("R47", "null_pointing", "proportion", CENTRE_NULLS, POINTING),
           ("R47", "energy_difference", "real", CAM_DIFF, E_DIFF),
           ("R47", "pointing_difference", "real", CAM_P_DIFF, P_DIFF)]
    m += [M(g, r, r, d, [f"{g}.c1", f"{g}.c2"], pop="complete_nonempty_core_box", strata=list(st), e=e)
          for g, r, d, st, e in loc]

    def linked(gid, role, tset=None):           # R48: every existing linked metric on the SPEC1678 population
        return [M("R48", f"{role}_{x['metric_id']}", role, x["value_domain"],
                  ["R48.c1", "R48.c2"] if x["interval_required"] else [], interval=x["interval_required"],
                  ref_free=x["reference_free"], pop=R48_POP, expo=x["exposure"],
                  tset=tset or x["expand"]["target_set"], strata=x["expand"]["strata"],
                  e={**x["estimand"], "frame": "original_canvas"},
                  link={"catalogue_id": gid, "metric_id": x["metric_id"]}) for x in m if x["catalogue_id"] == gid]

    m += linked("R11", "linked_r11", "localization") + linked("R22", "linked_r22") + linked("R23", "linked_r23")
    m += [{**copy.deepcopy(x), "catalogue_id": "R72", "expand": {**x["expand"], "target_set": "opacity"},
           "allowed_case_keys": [k.replace("R14.", "R72.") for k in x["allowed_case_keys"]],
           "link": {"catalogue_id": "R14", "metric_id": x["metric_id"]}} for x in m if x["catalogue_id"] == "R14"]
    m.append(M("R73", "gated_rho", "gated_rho", "real", ["R73.c1", "R73.c2", "R73.c3"], e=RHO))
    return m


def members():
    return [{"target": "box_union_fraction", "metric_id": "mae_difference", "role": "mae_difference",
             "value_domain": "real", "null": 0.0, "direction": "two_sided", "population": "complete_box",
             "estimand": est(), "allowed_case_keys": ["R19.c1", "R19.c5"]},
            {"target": "opacity_core", "metric_id": "auroc", "role": "auroc", "value_domain": "auroc", "null": 0.5,
             "direction": "two_sided", "population": "complete_box", "estimand": BOOL,
             "allowed_case_keys": ["R19.c1", "R19.c3", "R19.c4", "R19.c5"]},
            {"target": None, "metric_id": "family_mae_rho", "role": "family_mae_rho", "value_domain": "real",
             "null": 0.0, "direction": "two_sided", "population": "complete_box",
             "estimand": est("observed_reference", "rho_reduction", family=True),
             "allowed_case_keys": ["R19.c1", "R19.c2", "R19.c5"]}]


def descriptor():
    return {"schema": "cxr.rsna-scope-expansion/1", "source_mode": "GENERATED_ONLY", "partition": "external_rsna",
            "catalogue_ref": dict(sc.BASIS), "case_policy_sha256": sc.CASE_POLICY_LF_SHA256,
            "frozen_axes": copy.deepcopy(AXES),
            "f3": {"definition_sha256": F3_DEFINITION, "approval_sha256": F3_APPROVAL,
                   "members": copy.deepcopy(members())},
            "conditional_not_applicable": {}, "metrics": copy.deepcopy(metrics())}


def rid(gid, comp, metric, head=None, target=None, tier=None, stratum=None, cell=None, seed=None):
    return ".".join("x" if v is None else str(v) for v in (gid, comp, metric, head, target, tier, stratum, cell, seed))


def _values(m, axes):
    e = m["expand"]
    heads = {"none": [None], "core": [axes["core_head"]], "auxiliary": axes["auxiliary_heads"]}[e["head"]]
    targets = [None] if e["target_set"] is None else axes["target_sets"][e["target_set"]]
    tiers = {"none": [None], "tiers": TIERS, "tiers_and_overall": [*TIERS, "overall"]}[e["tier"]]
    return [(h, t, ti, st) for h in heads for t in targets for ti in tiers for st in (e["strata"] or [None])]


def make_scope(desc):
    """The generated scope expanded test-locally from the literal descriptor."""

    rows, by_metric = [], {(m["catalogue_id"], m["metric_id"]): m for m in desc["metrics"]}
    for m in desc["metrics"]:
        gid, comp = m["catalogue_id"], m["component"]
        for cell, seed in (ALL20 if comp in SPREAD.values() else COORDS[gid]):
            for head, target, tier, stratum in _values(m, desc["frozen_axes"]):
                link = None
                if m["link"]:
                    lm = by_metric[(m["link"]["catalogue_id"], m["link"]["metric_id"])]
                    link = rid(lm["catalogue_id"], lm["component"], lm["metric_id"], head, target, tier, stratum,
                               cell, 17)
                rows.append({"row_id": rid(gid, comp, m["metric_id"], head, target, tier, stratum, cell, seed),
                             "catalogue_id": gid, "component": comp,
                             "axes": {"cell": cell, "seed": seed, "head": head, "target": target, "tier": tier,
                                      "stratum": stratum},
                             **{k: copy.deepcopy(m[k]) for k in ("exposure", "metric_id", "role", "value_domain",
                                                                 "interval_required", "allowed_case_keys",
                                                                 "reference_free", "population", "estimand")},
                             "link": link})
    for mem in desc["f3"]["members"]:
        for comp in ("f3_inferential", SPREAD["R19"]):
            for cell, seed in (FOUR17 if comp == "f3_inferential" else ALL20):
                rows.append({"row_id": rid("R19", comp, mem["metric_id"], None, mem["target"], None, None, cell, seed),
                             "catalogue_id": "R19", "component": comp,
                             "axes": {"cell": cell, "seed": seed, "head": None, "target": mem["target"], "tier": None,
                                      "stratum": None},
                             "exposure": "inferential" if comp == "f3_inferential" else "descriptive",
                             "metric_id": mem["metric_id"], "role": mem["role"], "value_domain": mem["value_domain"],
                             "interval_required": True, "allowed_case_keys": list(mem["allowed_case_keys"]),
                             "reference_free": False, "population": mem["population"],
                             "estimand": copy.deepcopy(mem["estimand"]), "link": None})
    return {"schema": "cxr.rsna-approved-scope/1", "source_mode": "GENERATED_ONLY", "partition": "external_rsna",
            "catalogue_ref": dict(sc.BASIS), "case_policy_sha256": sc.CASE_POLICY_LF_SHA256, "expansion_sha256": None,
            "bootstrap": dict(BOOTSTRAP), "conditional_not_applicable": dict(desc["conditional_not_applicable"]),
            "rows": rows}


def support(observed=40, eligible=60, selected=70):
    return {"selected": {"rows": selected, "patients": selected}, "eligible": {"rows": eligible, "patients": eligible},
            "observed": {"rows": observed, "patients": observed}}


def pair(n):
    return {"rows": n, "patients": n}


DEN = {"valid_a_n": 60, "route_occupancy": 30}
POINT = {"auroc": 0.7, "average_precision": 0.6, "correlation": 0.4, "real": 0.2, "nonnegative": 0.3,
         "proportion": 0.5, "count": 3}
F3_LE = {"mae_difference": [1, 20, 30, 500], "auroc": [2, 40, 300, 900], "family_mae_rho": [5, 600, 1000, 10]}
CM = {"true_positive": 12, "false_positive": 8, "false_negative": 6, "true_negative": 14}    # sums to 40 observed rows


THRESHOLD = {"R14": "frozen_calibrated", "R72": "frozen_calibrated", "R23": "frozen_development",
             "R48": "frozen_development"}


def k40_frames(head, which):
    return _sha(f"generated K40 {which} decision frames {head}".encode())


def k40_ref(head, which, frames=None):
    return {"role": which, "frames_sha256": frames or k40_frames(head, which),
            "procedure_sha256": _sha(f"generated K40 {which} procedure".encode())}


def inference(statistic, null, le, valid=2000):
    return {"statistic": statistic, "null": null, "direction": "two_sided", "valid_replicates": valid,
            "n_le_null": le, "n_ge_null": valid - le}


def make_results(scope):
    results = {}
    for srow in scope["rows"]:
        e = srow["estimand"]
        rate = None
        if e["rate_required"]:
            den = DEN.get(e["denominator_kind"], 40)
            rate = {"numerator": den // 2, "denominator": den}
            v = rate["numerator"] / den
        else:
            v = POINT[srow["value_domain"]]
        iv = {"lower": v - 0.1, "upper": v + 0.1, "valid_replicates": 2000} if srow["interval_required"] else None
        a = srow["axes"]
        prov = {"artifact": f"agg{len(results)}", "sha256": _sha(srow["row_id"].encode()),
                "population": srow["population"]}
        if srow["value_domain"] == "count" and a["stratum"] in CONFUSION:    # F1: one matrix artifact, 40 rows
            v = CM[a["stratum"]]
            key = rid(srow["catalogue_id"], srow["component"], srow["metric_id"], a["head"], a["target"], a["tier"],
                      None, a["cell"], a["seed"]).encode()
            prov.update(artifact="cm-" + _sha(key)[:16], sha256=_sha(key))
        if srow["catalogue_id"] == "R34" and srow["metric_id"] in ("route_count", "unprojected_route_count"):
            prov["sha256"] = k40_frames(a["head"], "projected" if srow["metric_id"] == "route_count" else "unprojected")
        results[srow["row_id"]] = {
            "outcome": {"tag": "RESULT", "value": v, "interval": iv, "support": support(), "rate": rate,
                        "supplement": None, "test": None},
            "provenance": prov,
            "conditions": {"sharing": "AGGREGATE_ONLY", "weighting": "patient", "bootstrap": dict(BOOTSTRAP)}}
    h6 = results[rid("R18", "h6", "mae_rho", cell="cnxt_grid", seed=17)]["outcome"]
    h6["test"] = {"p": 0.01, "q": None, "decision": "reject", "inference": inference("mae_rho", 0.0, 10)}
    return results


def make_binding():
    ident = {k: {"id": f"{k}-gen", "sha256": _sha(k.encode())} for k in ("protocol", "config", "registry",
                                                                        "crosswalk", "frozen")}
    return {**ident, "bundles": [{"cell": c, "seed": s, "sha256": _sha(f"{c}{s}".encode())} for c, s in ALL20],
            "f3_family_record": {"id": "f3-gen", "sha256": F3_DEFINITION, "approval_sha256": F3_APPROVAL},
            "witnesses": {}}


def bh(p, q=0.05):
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj, run = [0.0] * m, 1.0
    for r in range(m, 0, -1):
        i = order[r - 1]
        run = min(run, p[i] * m / r)
        adj[i] = min(1.0, run)
    k = max([r for r in range(1, m + 1) if p[order[r - 1]] <= q * r / m], default=0)
    rej = [False] * m
    for r in range(1, k + 1):
        rej[order[r - 1]] = True
    return adj, rej


class Layout:
    def __init__(self, root: Path) -> None:
        self.root = root

    def metrics(self, split: str) -> Path:
        return self.root / "metrics" / split


class Fx:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        (root / sc.MARKER_NAME).write_bytes(sc.MARKER_BYTES)
        self.desc = descriptor()
        self.scope = make_scope(self.desc)
        self.binding = make_binding()
        self.results = make_results(self.scope)
        self.attachments = {"R52": {"template_provenance_sha256": _sha(b"tpl"), "validation_coverage_sha256":
                                    _sha(b"cov"), "coverage_cohort": "frozen_validation"},
                            "R70": {"qc_generation_status": "COMPLETE", "generated_count": 12,
                                    "pending_review_count": 3}}
        self.identity = {"source_contract_sha256": SOURCE_CONTRACT, "source_vector_sha256": SOURCE_VECTOR}
        self.adoption = None
        self.scope_sha = self.expansion_sha = None
        self.f3_extra = None
        self.manual: set[str] = set()
        self.views = True                             # C2: bind each R48 row's SPEC1678 view on every sync
        self.qualify: dict[str, dict] = {}            # F3: R48 rows whose view proves a reused source qualifies
        self.k40: dict[str, dict | None] = {}         # F2: per-head K40 witness changes (None: not bound)
        self.thresholds: dict[tuple, dict | None] = {}  # F1a: per-matrix threshold witness changes (None: not bound)
        self.n = 0

    # ----------------------------------------------------------------------------------------- generated inputs

    def rescope(self):
        self.scope = make_scope(self.desc)
        self.results = make_results(self.scope)

    def srow(self, row_id):
        return next(r for r in self.scope["rows"] if r["row_id"] == row_id)

    def context(self, row_id):
        r = self.srow(row_id)
        a = r["axes"]
        bundles = {(b["cell"], b["seed"]): b["sha256"] for b in self.binding["bundles"]}
        bundle = bundles.get((a["cell"], a["seed"]))
        return {"catalogue_id": r["catalogue_id"], "cell": a["cell"], "seed": a["seed"], "head": a["head"],
                "target": a["target"], "population": r["population"], "bundle_sha256": bundle}

    def witness(self, wid, doc):
        raw = json.dumps(doc, sort_keys=True).encode()
        (self.root / sc.WITNESS_DIR).mkdir(exist_ok=True)
        (self.root / sc.WITNESS_DIR / f"{wid}.json").write_bytes(raw)
        self.binding["witnesses"][wid] = _sha(raw)

    def ctx_witness(self, row_id, kind, **fields):
        self.n += 1
        wid = f"c{self.n}"
        self.witness(wid, {"kind": kind, "context": self.context(row_id), **fields})
        return wid

    def ne(self, row_id, key, facts, point=None):
        self.n += 1
        wid = f"w{self.n}"
        self.witness(wid, {"kind": "ne_facts", "row_id": row_id, "case_key": key, "facts": facts})
        self.results[row_id]["outcome"] = {"tag": "NE", "case_key": key, "reason_code": key, "witness": wid,
                                           "facts": facts, "descriptive_auroc": point}
        self.manual.add(row_id)

    def sync(self):
        for r in self.scope["rows"]:
            if r["catalogue_id"] == "R72" and r["row_id"] not in self.manual and r["link"] in self.results:
                self.results[r["row_id"]] = copy.deepcopy(self.results[r["link"]])
        for r in self.scope["rows"] if self.views else []:
            if r["catalogue_id"] == "R48" and r["row_id"] in self.results:
                res = self.results[r["row_id"]]
                o, q = res["outcome"], None
                if r["row_id"] in self.qualify:
                    q = {"provenance": copy.deepcopy(self.results[r["link"]]["provenance"]), "population": R48_POP,
                         "frame": "original_canvas", "target": r["axes"]["target"],
                         "support": copy.deepcopy(o["support"] if o["tag"] == "RESULT" else o["facts"]["support"]),
                         **self.qualify[r["row_id"]]}
                self.witness(sc.view_witness_id(r["row_id"]), {
                    "kind": "localization_view", "context": self.context(r["row_id"]), "source_row_id": r["link"],
                    "frame": "original_canvas", "provenance": res["provenance"], "outcome": o,
                    "source_qualification": q})
        for r in self.scope["rows"]:                  # F2: each head's bound K40 decision-frame identities
            head = r["axes"]["head"]
            if r["catalogue_id"] == "R34" and r["metric_id"] == "unprojected_route_count" and \
                    r["axes"]["tier"] == TIERS[0] and self.k40.get(head, {}) is not None:
                self.witness(sc.k40_witness_id(head), {
                    "kind": "decision_frame_sensitivity", "context": self.context(r["row_id"]),
                    "sensitivity": "K40_unprojected_symbolic_decision_frames",
                    "projected": k40_ref(head, "projected"), "unprojected": k40_ref(head, "unprojected"),
                    **self.k40.get(head, {})})
        for r in self.scope["rows"]:                  # F1a: each matrix's bound frozen-threshold relationship
            key = sc.matrix_key(r)
            if r["value_domain"] == "count" and r["axes"]["stratum"] == "true_positive" and \
                    r["row_id"] in self.results and self.thresholds.get(key, {}) is not None:
                self.witness(sc.threshold_witness_id(key), {
                    "kind": "frozen_threshold", "context": self.context(r["row_id"]),
                    "threshold_role": THRESHOLD[r["catalogue_id"]], "frozen": copy.deepcopy(self.binding["frozen"]),
                    "threshold_definition_sha256": _sha(f"generated threshold definition {key}".encode()),
                    "matrix_provenance": copy.deepcopy(self.results[r["row_id"]]["provenance"]),
                    **self.thresholds.get(key, {})})
        ids = [r["row_id"] for r in self.scope["rows"] if r["component"] == "f3_inferential"]
        for i in ids:
            o, r = self.results[i]["outcome"], self.srow(i)
            if o["tag"] == "RESULT" and o["test"] is None:
                mem = next(m for m in self.desc["f3"]["members"] if m["metric_id"] == r["metric_id"])
                le = F3_LE[r["metric_id"]][CELLS.index(r["axes"]["cell"])]
                o["test"] = {"p": 2 * le / 2000, "q": 0.0, "decision": "not_reject",
                             "inference": inference(mem["metric_id"], mem["null"], le)}
        p = [self.results[i]["outcome"]["test"]["p"] if self.results[i]["outcome"]["tag"] == "RESULT" else 1.0
             for i in ids]
        adj, rej = bh(p + list(self.f3_extra or []))
        for i, q, r in zip(ids, adj, rej, strict=False):
            o = self.results[i]["outcome"]
            if o["tag"] == "RESULT":
                o["test"]["q"], o["test"]["decision"] = q, "reject" if r else "not_reject"
        raw = json.dumps(self.desc, sort_keys=True).encode()
        (self.root / "expansion.json").write_bytes(raw)
        self.expansion_sha = _sha(raw)
        self.scope["expansion_sha256"] = self.expansion_sha
        raw = json.dumps(self.scope, sort_keys=True).encode()
        (self.root / "scope.json").write_bytes(raw)
        self.scope_sha = _sha(raw)

    def contract(self, **over):
        c = {"mode": sc.GENERATED, "fixture_root": str(self.root),
             "scope": {"path": "scope.json", "sha256": self.scope_sha},
             "expansion": {"path": "expansion.json", "sha256": self.expansion_sha},
             "binding_sha256": _bsha(self.binding), "source_identity": dict(self.identity), "adoption": self.adoption}
        c.update(over)
        return c

    def build(self, scope=None):
        self.sync()
        loaded = json.loads((self.root / "scope.json").read_bytes()) if scope is None else scope
        return sc.build_conclusions(self.binding, loaded, self.results, self.attachments, contract=self.contract())

    def write(self, record=None):
        record = self.build() if record is None else record
        path, _ = sc.write_conclusions(Layout(self.root), record, contract=self.contract())
        return path

    def adopt(self, path, **over):
        doc = {"schema": sc.ADOPTION_SCHEMA, "source_mode": sc.GENERATED, "record_sha256": _sha(path.read_bytes()),
               "scope_sha256": self.scope_sha, "expansion_sha256": self.expansion_sha,
               "binding_sha256": _bsha(self.binding), "case_policy_sha256": sc.CASE_POLICY_LF_SHA256,
               "source_contract_sha256": SOURCE_CONTRACT, "source_vector_sha256": SOURCE_VECTOR}
        doc.update(over)
        raw = json.dumps(doc, sort_keys=True).encode()
        (self.root / "adoption.json").write_bytes(raw)
        self.adoption = {"path": "adoption.json", "sha256": _sha(raw)}

    def admit(self, path):
        return sc.admit_conclusions(path, contract=self.contract())

    def raw_record(self, path, record):
        path.write_bytes(json.dumps(record, sort_keys=True).encode())
        return path

    def metric(self, gid, metric_id):
        return next(m for m in self.desc["metrics"] if (m["catalogue_id"], m["metric_id"]) == (gid, metric_id))

    def rows(self, **match):
        return [r for r in self.scope["rows"] if all(
            (r["axes"].get(k) if k in r["axes"] else r.get(k)) == v for k, v in match.items())]


def _bsha(binding) -> str:
    return _sha(json.dumps(binding, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def code(fn, *args, **kwargs):
    with pytest.raises(sc.ConclusionsError) as err:
        fn(*args, **kwargs)
    return err.value.code


@pytest.fixture()
def fx(tmp_path):
    return Fx(tmp_path / "fixture")


def admitted(fx):
    path = fx.write()
    fx.adopt(path)
    return fx.admit(path)


# ------------------------------------------------------------------------- generated true/false facts per family


def facts_for(fx, row_id, label, truth=True):
    """Aggregate facts whose exact condition is true (or false) in this row's metric/estimand context."""

    srow, ctx = fx.srow(row_id), fx.context(row_id)
    kind = srow["estimand"]["denominator_kind"]
    if label == sc.EMPTY:
        if kind == "localization_energy":
            value = 0.0 if truth else 2.5
            wid = fx.ctx_witness(row_id, "map_energy", observed_rows=30, sum_m_plus=value)
            return {"context": ctx, "support": support(30, 40, 50), "denominator": {"kind": kind, "value": value},
                    "reference_supported": True, "reference_inventory_witness": None, "map_energy_witness": wid}
        n = 0 if truth else 5
        s = support(n, n, 10) if kind == "valid_a_n" else support(n, 40, 50)
        return {"context": ctx, "support": s, "denominator": {"kind": kind, "value": n}, "reference_supported": True,
                "reference_inventory_witness": None, "map_energy_witness": None}
    if label == sc.BOOT:
        return {"context": ctx, "statistic": srow["metric_id"], "replicates": 2000, "seed": 20260906,
                "confidence": 0.95, "unit": "patient", "valid": 1800 if truth else 1900, "support": support()}
    if label == sc.ONE_CLASS:
        return {"context": ctx, "support": support(), "positive": pair(0 if truth else 4),
                "negative": pair(40 if truth else 36), "masked_rows": 3}
    if label == sc.K38:
        slope = 0.0 if truth else 0.3
        wid = fx.ctx_witness(row_id, "frozen_calibrator", feature_state="reconstructed_boolean", slope=slope)
        return {"context": ctx, "calibrator_witness": wid, "slope": slope}
    if label == sc.TRAIN_SD:
        return {"context": ctx, "train_n": 100, "train_sd": 0.0 if truth else 0.2}
    if label == sc.RHO_LT2:
        gid = srow["catalogue_id"]
        frozen = AXES["rho_families"] if gid in ("R17", "R18", "R19") else AXES["rho_subsets"][gid]
        eligible = copy.deepcopy(frozen)
        if truth:
            estimable = {f: t[:1] for f, t in list(frozen.items())[:1]}
        elif frozen:
            estimable = copy.deepcopy(frozen)
        else:                                          # a frozen empty subset is never "false"; it can only drift
            eligible = estimable = {"extent": ["box_union_fraction"]}
        wid = fx.ctx_witness(row_id, "rho_inventory", eligible=eligible, estimable=estimable)
        return {"context": ctx, "eligible": eligible, "estimable": estimable, "inventory_witness": wid}
    if label == sc.ROUTE:
        if kind == "valid_a_n":
            num, den, n = (0, 0, 0) if truth else (10, 50, 50)
        else:
            num, den, n = (0, 0, 50) if truth else (10, 20, 50)
        return {"context": ctx, "denominator_kind": kind, "numerator": num, "denominator": den, "valid_a_n": n}
    if label == sc.BF:
        tier = srow["axes"]["tier"]
        level, route = ("overall", None) if tier in (None, "overall") else ("route", tier)
        pos, neg = (0, 12) if truth else (3, 9)
        return {"context": ctx, "level": level, "route": route, "positive": pos, "negative": neg,
                "support": support(12, 40, 50)}
    if label == sc.PAIRED:
        if truth:
            return {"context": ctx, "eligible_pairs": 0, "rule_side_observed": 10, "base_side_observed": 0,
                    "support": support(0, 40, 50)}
        return {"context": ctx, "eligible_pairs": 4, "rule_side_observed": 10, "base_side_observed": 6,
                "support": support(4, 40, 50)}
    if label == sc.K49:
        internal, external = (120, 0) if truth else (80, 40)
        return {"context": ctx, "internal_patients": internal, "external_patients": external, "folds": 5,
                "support": support(120, 140, 150)}
    if label == sc.DEVICE:
        rows = 0 if truth else 3
        wid = fx.ctx_witness(row_id, "reference_inventory", source_kind="reference", supported_reference_rows=rows)
        return {"context": ctx, "support": support(0, 40, 50), "reference_inventory_witness": wid,
                "source_kind": "reference", "supported_reference_rows": rows}
    raise AssertionError(label)


def row_for(fx, key):
    rows = [r for r in fx.scope["rows"] if key in r["allowed_case_keys"]]
    return ([r for r in rows if r["axes"]["seed"] != 17] or rows)[0]["row_id"]


def set_case(fx, key, truth=True):
    """Set one NE for ``key``; an R72 key also sets its linked seed-17 R14 measurement (counted once)."""

    if key in TO_R14:
        row = row_for(fx, key)
        src = fx.srow(row)["link"]
        fx.ne(src, TO_R14[key], facts_for(fx, src, LABEL[key], truth))
        fx.ne(row, key, facts_for(fx, row, LABEL[key], truth))
        fx.results[row]["provenance"] = copy.deepcopy(fx.results[src]["provenance"])
        return row
    row = row_for(fx, key)
    fx.ne(row, key, facts_for(fx, row, LABEL[key], truth))
    return row


# ------------------------------------------------------------------------------------ policy, labels and constants


def test_case_policy_is_the_root_selected_asset_in_lf_and_supplied_crlf_form():
    cases = sc.case_policy()
    assert len(cases) == 99 and all(c["reason_code"] == k for k, c in cases.items())
    raw = ASSET.read_bytes().replace(b"\r\n", b"\n")
    assert _sha(raw) == sc.CASE_POLICY_LF_SHA256
    assert _sha(raw.replace(b"\n", b"\r\n")) == sc.CASE_POLICY_SUPPLIED_SHA256
    assert set(LABEL.values()) == set(sc.PREDICATES) == set(sc.PERMISSIONS)
    assert [k for k, c in cases.items() if c["descriptive_point_permitted"]] == ["R37.c3"]


def test_all_73_labels_are_traceable_exactly_once_and_never_expanded():
    places = [set(sc.PROFILE), set(sc.COMMON_CONDITIONS), set(sc.ALIASES), set(sc.ATTACHMENT_GROUPS),
              set(sc.OUTSIDE_PREDICATE), set(sc.EXCLUDED_GROUPS)]
    assert sum(len(p) for p in places) == 73
    assert set().union(*places) == {f"R{i:02d}" for i in range(1, 74)}
    assert set(COORDS) | {"R19"} == set(sc.PROFILE)          # the literal inventory covers every result group


def test_bootstrap_and_bh_constants_match_the_frozen_project_settings():
    boot = require_module("cxr_audit.eval.bootstrap")
    mult = require_module("cxr_audit.eval.multiplicity")
    assert (boot.REPLICATES, boot.SEED, boot.CONFIDENCE, boot.MIN_VALID_FRACTION) == \
        (sc.BOOTSTRAP["replicates"], sc.BOOTSTRAP["seed"], sc.BOOTSTRAP["confidence"],
         sc.BOOTSTRAP["min_valid_fraction"])
    assert mult.Q == sc.BH_Q
    p = [0.001, 0.02, 0.03, 0.5, 1.0]
    ref = mult.benjamini_hochberg([*p[:4], float("nan")])            # the frozen helper: NE member as NaN
    adj, rej = sc._bh(p)                                              # this module: NE member internally as p = 1
    assert adj[:4] == pytest.approx(list(ref.adjusted)[:4])          # the four finite adjusted values agree
    assert math.isnan(list(ref.adjusted)[4]) and adj[4] == 1.0       # frozen NE adjustment NaN, internal p1 gives 1
    assert not bool(ref.rejected[4]) and rej[4] is False              # the NE member is never rejected by either
    assert rej == [bool(r) for r in ref.rejected]                     # the full rejection vector is equal
    assert len(p) == 5                                                # the NE member stays in m (denominator 5)


# ----------------------------------------------------------------------------------------- A1-A15 (plan v2)


def test_a1_complete_generated_scope_with_detached_adoption_is_admitted_generated_only(fx):
    got = admitted(fx)
    assert got.kind == "GENERATED_ONLY" and got.mimic_ready is False and got.ne_rows == got.ne_measurements == 0
    assert got.rows == len(fx.scope["rows"]) and got.adoption_sha256 not in (got.record_sha256, got.scope_sha256)


def test_a2_bootstrap_ne_is_an_interval_and_quantity_ne_without_a_point(fx):
    set_case(fx, "R11.c2")
    assert admitted(fx).ne_rows == 1


def test_a3_bootstrap_ne_with_a_retained_point_or_a_low_valid_result_is_refused(fx, tmp_path):
    row = set_case(fx, "R11.c2")
    fx.results[row]["outcome"]["descriptive_auroc"] = 0.4
    fx.ne(row, "R11.c2", fx.results[row]["outcome"]["facts"], point=0.4)
    assert code(fx.build) == "OUTCOME"
    other = Fx(tmp_path / "second")
    other.results[row]["outcome"]["interval"]["valid_replicates"] = 1899
    assert code(other.build) == "BOOTSTRAP"


def test_a4_only_r37_c3_keeps_a_labelled_descriptive_auroc(fx):
    row = rid("R37", "main", "k49_oof_auroc", cell="cnxt_gap", seed=17)
    fx.ne(row, "R37.c3", facts_for(fx, row, sc.BOOT), point=0.61)
    assert admitted(fx).ne_rows == 1


def test_a5_device_ne_needs_its_reference_inventory_witness_and_reference_source(fx, tmp_path):
    set_case(fx, "R43.c3")
    assert admitted(fx).ne_rows == 1
    unbound = Fx(tmp_path / "unbound")
    row = row_for(unbound, "R43.c3")
    facts = facts_for(unbound, row, sc.DEVICE)
    facts["reference_inventory_witness"] = "never-bound"
    unbound.ne(row, "R43.c3", facts)
    assert code(unbound.build) == "WITNESS"
    proxy = Fx(tmp_path / "proxy")
    facts = facts_for(proxy, row, sc.DEVICE)
    facts["source_kind"] = "prediction"
    proxy.ne(row, "R43.c3", facts)
    assert code(proxy.build) == "NE_CASE_NOT_ALLOWED"


def test_a6_an_ne_f3_member_stays_in_m_as_p_one_and_is_never_rejected(fx):
    row = rid("R19", "f3_inferential", "auroc", target="opacity_core", cell="rn50_gap", seed=17)
    fx.ne(row, "R19.c5", facts_for(fx, row, sc.BOOT))
    assert admitted(fx).ne_rows == 1
    record = json.loads((fx.root / "metrics" / "external_rsna" / sc.RECORD_NAME).read_bytes())
    members = [r for r in record["rows"] if r["component"] == "f3_inferential" and r["outcome"]["tag"] == "RESULT"]
    adj, rej = bh([r["outcome"]["test"]["p"] for r in members])      # m = 11 wrongly drops the NE member
    for r, q, rejected in zip(members, adj, rej, strict=True):
        r["outcome"]["test"]["q"] = q
        r["outcome"]["test"]["decision"] = "reject" if rejected else "not_reject"
    path = fx.raw_record(fx.root / "bad.json", record)
    assert code(fx.admit, path) == "K13"


@pytest.mark.parametrize("tag", ["MISSING", "HELD", "NOT_RUN", "BLOCKED_AS_NE"])
def test_a7_missing_held_or_not_run_outcomes_are_refused(fx, tag):
    fx.results[fx.rows(catalogue_id="R26")[0]["row_id"]]["outcome"] = {"tag": tag}
    assert code(fx.build) == "OUTCOME"


def test_a7_a_case_key_of_another_group_or_component_is_not_allowed(fx, tmp_path):
    row = rid("R11", "main", "mae", target="box_union_fraction", cell="rn50_gap", seed=23)
    fx.ne(row, "R12.c2", {"context": fx.context(row), "train_n": 10, "train_sd": 0.0})
    assert code(fx.build) == "NE_CASE_NOT_ALLOWED"
    other = Fx(tmp_path / "component")
    row = other.rows(component="mask_QC_enrichment")[0]["row_id"]
    other.ne(row, "R43.c3", facts_for(other, row, sc.DEVICE))
    assert code(other.build) == "NE_CASE_NOT_ALLOWED"


def test_a8_a_caller_scope_list_or_a_minimal_scope_never_approves(fx, tmp_path):
    fx.sync()
    short = json.loads((fx.root / "scope.json").read_bytes())
    short["rows"] = short["rows"][:5]
    assert code(fx.build, scope=short) == "SCOPE"
    minimal = Fx(tmp_path / "minimal")
    minimal.scope["rows"] = [r for r in minimal.scope["rows"] if r["catalogue_id"] != "R44"]
    assert code(minimal.build) == "SCOPE"
    empty = Fx(tmp_path / "empty")
    empty.scope["rows"] = []
    assert code(empty.build) == "SCOPE"


@pytest.mark.parametrize("change", ["drop", "extra", "duplicate"])
def test_a9_missing_extra_or_duplicate_rows_are_refused(fx, change):
    path = fx.write()
    record = json.loads(path.read_bytes())
    if change == "drop":
        record["rows"].pop()
    elif change == "extra":
        extra = copy.deepcopy(record["rows"][0])
        extra["row_id"] = "R03.main.extra"
        record["rows"].append(extra)
    else:
        record["rows"].append(copy.deepcopy(record["rows"][0]))
    fx.raw_record(path, record)
    fx.adopt(path)
    assert code(fx.admit, path) == "ROW_SET"


def test_a10_without_detached_adoption_the_record_is_not_admitted(fx):
    path = fx.write()
    with pytest.raises(sc.NotAdmitted) as err:
        fx.admit(path)
    assert err.value.code == "NOT_ADOPTED"
    fx.adopt(path, record_sha256=_sha(b"other bytes"))
    assert code(fx.admit, path) == "ADOPTION"


def test_a10_an_adoption_inside_the_record_is_refused(fx):
    path = fx.write()
    record = json.loads(path.read_bytes())
    record["adoption"] = {"record_sha256": _sha(path.read_bytes())}
    fx.raw_record(path, record)
    fx.adopt(path)
    assert code(fx.admit, path) == "SCHEMA"


def test_a10_a_record_scope_or_expansion_cannot_adopt_itself(fx):
    path = fx.write()
    fx.adoption = {"path": "metrics/external_rsna/" + sc.RECORD_NAME, "sha256": _sha(path.read_bytes())}
    assert code(fx.admit, path) == "ADOPTION"
    fx.adoption = {"path": "scope.json", "sha256": fx.scope_sha}
    assert code(fx.admit, path) == "ADOPTION"
    fx.adoption = {"path": "expansion.json", "sha256": fx.expansion_sha}
    assert code(fx.admit, path) == "ADOPTION"


@pytest.mark.parametrize("gid", ["R01", "R30", "R52", "R53", "R70", "R21", "R71"])
def test_a11_conditions_aliases_provenance_and_exclusions_never_become_rows(fx, gid):
    row = copy.deepcopy(fx.scope["rows"][0])
    row["row_id"], row["catalogue_id"] = f"{gid}.main.x", gid
    fx.scope["rows"].append(row)
    assert code(fx.build) == "SCOPE"
    fx.scope["rows"].pop()
    m = copy.deepcopy(fx.desc["metrics"][0])
    m["catalogue_id"] = gid
    fx.desc["metrics"].append(m)
    assert code(fx.build) == "EXPANSION"


def test_a12_seed17_only_rows_and_per_bundle_intervals(fx, tmp_path):
    fx.scope["rows"][next(i for i, r in enumerate(fx.scope["rows"]) if r["catalogue_id"] == "R20")]["axes"]["seed"] \
        = 23
    assert code(fx.build) == "SCOPE"
    spread = Fx(tmp_path / "spread")
    row = rid("R17", SPREAD["R17"], "bundle_mae_rho", cell="rn50_gap", seed=101)
    spread.results[row]["outcome"]["interval"] = None
    assert code(spread.build) == "SCHEMA"
    seeds = Fx(tmp_path / "seeds")
    seeds.scope["rows"] = [r for r in seeds.scope["rows"]
                           if not (r["component"] == SPREAD["R19"] and r["axes"]["seed"] == 202
                                   and r["axes"]["cell"] == "rn50_gap")]
    assert code(seeds.build) == "SCOPE"


def test_a13_the_independent_f3_family_record_is_required_and_is_the_expanded_definition(fx, tmp_path):
    fx.binding["f3_family_record"] = None
    assert code(fx.build) == "BINDING"
    selfish = Fx(tmp_path / "self")
    selfish.binding["f3_family_record"]["approval_sha256"] = selfish.binding["f3_family_record"]["sha256"]
    assert code(selfish.build) == "BINDING"
    other = Fx(tmp_path / "other")
    other.binding["f3_family_record"]["sha256"] = _sha(b"another F3 definition")
    assert code(other.build) == "BINDING"


def test_a14_witness_scope_and_expansion_pins_must_match(fx, tmp_path):
    row = set_case(fx, "R27.c1")
    wid = fx.results[row]["outcome"]["witness"]
    fx.sync()
    (fx.root / sc.WITNESS_DIR / f"{wid}.json").write_bytes(b'{"tampered": true}')
    assert code(sc.build_conclusions, fx.binding, json.loads((fx.root / "scope.json").read_bytes()), fx.results,
                fx.attachments, contract=fx.contract()) == "SEAL_MISMATCH"
    other = Fx(tmp_path / "scope")
    other.sync()
    loaded = json.loads((other.root / "scope.json").read_bytes())
    for k in ("scope", "expansion"):
        bad = {"path": f"{k}.json", "sha256": _sha(b"x")}
        assert code(sc.build_conclusions, other.binding, loaded, other.results, other.attachments,
                    contract=other.contract(**{k: bad})) == "SEAL_MISMATCH"


def test_a15_raw_or_private_payloads_and_outside_paths_are_refused(fx, tmp_path):
    row = rid("R11", "main", "mae", target="centroid_x", cell="cnxt_grid", seed=17)
    fx.results[row]["outcome"]["patient_ids"] = ["p1", "p2"]
    assert code(fx.build) == "SCHEMA"
    art = Fx(tmp_path / "artifact")
    art.results[row]["provenance"]["artifact"] = "__PIXTRA_DRIVE_ROOT_82179DA17054__/data/image.png"
    assert code(art.build) == "SCHEMA"
    out = Fx(tmp_path / "outside")
    path = out.write()
    out.adopt(path)
    outside = tmp_path / "elsewhere.json"
    outside.write_bytes(path.read_bytes())
    assert code(out.admit, outside) == "PATH_OUTSIDE_ROOT"
    trav = Fx(tmp_path / "traversal")
    trav.sync()
    assert code(sc.admit_conclusions, trav.root / "record.json",
                contract=trav.contract(scope={"path": "../scope.json", "sha256": trav.scope_sha})) == \
        "PATH_OUTSIDE_ROOT"


# --------------------------------------------------------------------- all 99 cases: implementation and truth map


@pytest.mark.parametrize("key", sorted(CASES))
def test_every_one_of_the_99_cases_admits_its_true_exact_condition(fx, key):
    set_case(fx, key)
    got = admitted(fx)
    assert (got.ne_rows, got.ne_measurements) == ((2, 1) if key in TO_R14 else (1, 1))


@pytest.mark.parametrize("key", sorted(CASES))
def test_every_one_of_the_99_cases_refuses_its_false_or_drifted_condition(fx, key):
    set_case(fx, key, truth=False)
    assert code(fx.build) == ("INCONSISTENT" if key == "R73.c2" else "NE_CONDITION_FALSE")


def test_every_case_is_permitted_somewhere_in_the_literal_inventory_and_nowhere_else(fx):
    allowed = {k for r in fx.scope["rows"] for k in r["allowed_case_keys"]}
    assert allowed == set(CASES)
    assert all(k.startswith(r["catalogue_id"] + ".") for r in fx.scope["rows"] for k in r["allowed_case_keys"])


# ------------------------------------------------------------------------------ R1: complete independent expansion


@pytest.mark.parametrize("drop", [
    {"catalogue_id": "R11", "metric_id": "mae"},                      # a whole metric across all 20 coordinates
    {"catalogue_id": "R11", "target": "centroid_x"},                  # a whole target across all coordinates
    {"catalogue_id": "R34", "head": "aux_cardiomegaly"},              # one frozen auxiliary head
    {"catalogue_id": "R43", "role": "complement_proportion"},         # the R43 complements
    {"catalogue_id": "R35", "metric_id": "audit_tax_same_case"},      # the R35 audit tax
])
def test_r1_removing_expanded_rows_refuses_despite_a_repinned_scope(fx, drop):
    before = len(fx.scope["rows"])
    fx.scope["rows"] = [r for r in fx.scope["rows"] if not all(
        (r["axes"].get(k) if k in r["axes"] else r.get(k)) == v for k, v in drop.items())]
    assert len(fx.scope["rows"]) < before
    kept = {r["row_id"] for r in fx.scope["rows"]}
    fx.results = {k: v for k, v in fx.results.items() if k in kept}
    assert code(fx.build) == "SCOPE"


def test_r1_removing_all_route_tiers_refuses(fx):
    fx.scope["rows"] = [r for r in fx.scope["rows"] if not (r["catalogue_id"] == "R27" and r["axes"]["tier"] in TIERS)]
    assert code(fx.build) == "SCOPE"


def test_r1_an_invented_metric_token_in_the_scope_refuses(fx):
    row = copy.deepcopy(fx.rows(catalogue_id="R26")[0])
    row["row_id"], row["metric_id"] = "R26.invented", "invented_metric"
    fx.scope["rows"].append(row)
    assert code(fx.build) == "SCOPE"


def _drop_metric(fx, gid, metric_id):
    """Consistently reduce the descriptor: drop the metric and every display linked to it (R14 auroc -> R72 auroc)."""
    gone = {(gid, metric_id)}
    gone |= {(m["catalogue_id"], m["metric_id"]) for m in fx.desc["metrics"]
             if m["link"] and (m["link"]["catalogue_id"], m["link"]["metric_id"]) in gone}
    kept = [m for m in fx.desc["metrics"] if (m["catalogue_id"], m["metric_id"]) not in gone]
    assert len(kept) == len(fx.desc["metrics"]) - len(gone)                  # every dropped metric was present
    assert not any(m["link"] and (m["link"]["catalogue_id"], m["link"]["metric_id"]) in gone for m in kept)
    fx.desc["metrics"] = kept
    fx.rescope()                                                             # scope and results re-derived, no dangle
    return gone


@pytest.mark.parametrize(("gid", "metric_id"), [
    ("R35", "audit_tax_same_case"), ("R35", "acc_tau_target"), ("R43", "mask_QC_enrichment_complement_proportion"),
    ("R11", "signed_bias"), ("R13", "lin_ccc"), ("R14", "auroc"), ("R48", "linked_r23_auroc"), ("R27", "fidelity"),
    ("R44", "detector_ap"),
    # C1: whole-metric deletions of the prescribed outputs now present in the literal positive inventory
    ("R14", "confusion_at_calibrated_threshold"), ("R14", "calibration_slope"), ("R14", "ece_10_equal_mass"),
    ("R14", "ece_realized_bins"), ("R15", "level_spearman"), ("R23", "confusion_at_development_threshold"),
    ("R34", "near_miss_count"), ("R34", "reason_code_count"), ("R34", "unprojected_route_count"),
    ("R45", "map_pointing"), ("R45", "pointing_difference"), ("R46", "map_pointing"), ("R47", "null_pointing"),
    ("R47", "energy_difference"), ("R48", "linked_r11_rmse")])
def test_r1_a_consistently_reduced_descriptor_and_scope_still_refuse(fx, gid, metric_id):
    gone = _drop_metric(fx, gid, metric_id)
    if (gid, metric_id) == ("R14", "auroc"):        # R72 keeps every other R14 display; R14 lacks its required AUROC
        assert gone == {("R14", "auroc"), ("R72", "auroc")}
        assert {r["metric_id"] for r in fx.rows(catalogue_id="R72")} == \
            {m["metric_id"] for m in fx.desc["metrics"] if m["catalogue_id"] == "R14"}
    assert code(fx.build) == "EXPANSION"


@pytest.mark.parametrize("change", [
    "aux_head_dropped_from_r34", "r27_without_tiers", "r43_ratio", "r43_one_stratum", "r48_full_cohort",
    "r48_raw_frame", "r14_without_opacity_core", "two_aux_free_tiers", "r35_reference_free_target",
    "r72_other_target", "r72_unmapped_case", "r11_mixed_targets", "h6_two_rows", "rho_two_families",
    "r14_confusion_three_cells", "r34_reason_codes_subset", "r46_one_resolution", "r47_one_null",
    "r48_new_localization_estimand"])
def test_r1_settled_r35_r43_r48_and_axis_requirements_are_encoded(fx, change):
    d = fx.desc
    if change == "aux_head_dropped_from_r34":
        fx.metric("R34", "coverage")["expand"]["head"] = "core"
    elif change == "r27_without_tiers":
        fx.metric("R27", "coverage")["expand"]["tier"] = "none"
    elif change == "r43_ratio":
        m = fx.metric("R43", "mask_QC_enrichment_complement_proportion")
        m["role"], m["value_domain"] = "enrichment_ratio", "real"
        m["estimand"]["rate_required"] = False
    elif change == "r43_one_stratum":
        fx.metric("R43", "mask_QC_enrichment_stratum_proportion")["expand"]["strata"] = ["default_route"]
    elif change == "r48_full_cohort":
        fx.metric("R48", "linked_r11_mae")["population"] = "valid_a"
    elif change == "r48_raw_frame":
        fx.metric("R48", "linked_r11_mae")["estimand"]["frame"] = "raw_frame"
    elif change == "r14_without_opacity_core":
        d["frozen_axes"]["target_sets"]["boolean"] = ["consolidation_any"]
    elif change == "two_aux_free_tiers":
        d["frozen_axes"]["route_tiers"] = ["certified", "default"]
    elif change == "r35_reference_free_target":
        fx.metric("R35", "acc_tau_target")["reference_free"] = True
    elif change == "r72_other_target":
        fx.metric("R72", "auroc")["expand"]["target_set"] = "boolean"
    elif change == "r72_unmapped_case":
        fx.metric("R72", "auroc")["allowed_case_keys"] = ["R72.c1", "R72.c4"]
    elif change == "r11_mixed_targets":
        fx.metric("R11", "mae")["expand"]["target_set"] = "localization"
    elif change == "h6_two_rows":
        m = copy.deepcopy(fx.metric("R18", "mae_rho"))
        m["metric_id"] = "mae_rho_again"
        d["metrics"].append(m)
    elif change == "rho_two_families":
        d["frozen_axes"]["rho_families"].pop("band")
    elif change == "r14_confusion_three_cells":
        for gid in ("R14", "R72"):
            fx.metric(gid, "confusion_at_calibrated_threshold")["expand"]["strata"] = CONFUSION[:3]
    elif change == "r34_reason_codes_subset":
        fx.metric("R34", "reason_code_count")["expand"]["strata"] = AXES["reason_codes"][:2]
    elif change == "r46_one_resolution":
        fx.metric("R46", "map_energy")["expand"]["strata"] = ["grid_4x4"]
    elif change == "r47_one_null":
        fx.metric("R47", "null_energy")["expand"]["strata"] = NULL_MAPS[:2]
    elif change == "r48_new_localization_estimand":
        fx.metric("R48", "linked_r11_mae")["estimand"] = est(state="localization", frame="original_canvas")
    assert code(fx.build) == "EXPANSION"


# ------------------------------------------------------- PI1822 D: centre-only pointing, every energy row kept

EXCLUDED_POINTING = [("R45", "pointing_difference", "exact_grid_minus_uniform"),
                     ("R47", "null_pointing", "uniform_grid_4x4"), ("R47", "null_pointing", "uniform_full_canvas"),
                     ("R47", "pointing_difference", "gradcam_grid_4x4_minus_uniform"),
                     ("R47", "pointing_difference", "gradcam_full_canvas_minus_uniform")]
CENTRE_POINTING = [("R45", "pointing_difference", "exact_grid_minus_centre"),
                   ("R47", "null_pointing", "centre_grid_4x4"), ("R47", "null_pointing", "centre_full_canvas"),
                   ("R47", "pointing_difference", "gradcam_grid_4x4_minus_centre"),
                   ("R47", "pointing_difference", "gradcam_full_canvas_minus_centre")]
UNIFORM_ENERGY = [("R45", "energy_difference", "exact_grid_minus_uniform"),
                  ("R47", "null_energy", "uniform_grid_4x4"), ("R47", "null_energy", "uniform_full_canvas"),
                  ("R47", "energy_difference", "gradcam_grid_4x4_minus_uniform"),
                  ("R47", "energy_difference", "gradcam_full_canvas_minus_uniform")]


def _refusal(fn):
    with pytest.raises(sc.ConclusionsError) as err:
        fn()
    return err.value.code, str(err.value)


def test_pi1822_d_the_complete_centre_only_expansion_admits_with_every_energy_row(fx):
    assert sc.PI1822_EXCLUDED_POINTING == frozenset(EXCLUDED_POINTING) and sc.UNRESOLVED_DEFINITIONS == {}
    assert sc.BASIS == {                                                 # root 1924: literal, not derived from source
        "catalogue_sha256": "228869f259475c1fc3e317078f54ff0257417475eba12789b3649581cbfe39a8",
        "completion_table_sha256": "bbf2a7b59b987bfb364e94b93eaf20a3582185930d4803e1657b1e8305154f00",
        "seal_sha256": "39f024e5c7bcf220ef1daf1f24acf1eb936b4ca5c9dad9360a4192f2821d32a1"}
    assert sc.CASE_POLICY_TABLE_SHA256 == "97daa85adc31eec9df2e5498559807c6f4867ea311ab929564da0140f9ce11cd"
    for gid, role, strata in [("R45", "pointing_difference", GRID_P_DIFF), ("R47", "null_pointing", CENTRE_NULLS),
                              ("R47", "pointing_difference", CAM_P_DIFF), ("R45", "energy_difference", GRID_DIFF),
                              ("R47", "null_energy", NULL_MAPS), ("R47", "energy_difference", CAM_DIFF)]:
        assert fx.metric(gid, role)["expand"]["strata"] == strata
    for gid, role, stratum in UNIFORM_ENERGY + CENTRE_POINTING:          # every applicable cell, at each resolution
        assert {(r["axes"]["cell"], r["axes"]["seed"]) for r in fx.rows(catalogue_id=gid, role=role, stratum=stratum)} \
            == set(COORDS[gid])
    for gid, role, stratum in EXCLUDED_POINTING:
        assert fx.rows(catalogue_id=gid, role=role, stratum=stratum) == []
    assert len([r for r in fx.scope["rows"] if r["catalogue_id"] in ("R45", "R46", "R47")]) == 78     # 96 - 18
    assert admitted(fx).ne_rows == 0


@pytest.mark.parametrize(("gid", "role", "stratum"), EXCLUDED_POINTING)
def test_pi1822_d_an_expansion_naming_an_excluded_pointing_slot_refuses(fx, gid, role, stratum):
    fx.metric(gid, role)["expand"]["strata"].append(stratum)
    fx.rescope()                                                        # scope and results re-pinned consistently
    got, message = _refusal(fx.build)
    assert got == "EXPANSION" and "excluded by PI1822 D" in message and stratum in message


@pytest.mark.parametrize(("gid", "role", "stratum"), CENTRE_POINTING)
def test_pi1822_d_a_missing_centre_pointing_stratum_refuses_as_incomplete(fx, gid, role, stratum):
    fx.metric(gid, role)["expand"]["strata"].remove(stratum)
    fx.rescope()
    got, message = _refusal(fx.build)
    assert got == "EXPANSION" and "PI1822" not in message


@pytest.mark.parametrize(("gid", "role", "stratum"), UNIFORM_ENERGY)
def test_pi1822_d_every_uniform_null_energy_and_energy_difference_stays_required(fx, gid, role, stratum):
    assert (gid, role.replace("energy", "pointing"), stratum) in EXCLUDED_POINTING     # same string, other role
    fx.metric(gid, role)["expand"]["strata"].remove(stratum)
    fx.rescope()
    got, message = _refusal(fx.build)
    assert got == "EXPANSION" and "PI1822" not in message


@pytest.mark.parametrize(("gid", "role", "stratum"), EXCLUDED_POINTING)
def test_pi1822_d_an_excluded_scope_row_under_the_correct_descriptor_refuses(fx, gid, role, stratum):
    row = copy.deepcopy(fx.rows(catalogue_id=gid, role=role)[0])
    a = row["axes"]
    a["stratum"] = stratum
    row["row_id"] = rid(gid, row["component"], row["metric_id"], a["head"], a["target"], a["tier"], stratum,
                        a["cell"], a["seed"])
    fx.scope["rows"].append(row)
    assert code(fx.build) == "SCOPE"


def test_r1_conditional_groups_need_metrics_or_a_not_applicable_entry(fx, tmp_path):
    _drop_metric(fx, "R49", "reader_sensitivity")
    assert code(fx.build) == "EXPANSION"
    fx.desc["conditional_not_applicable"]["R49"] = "no_reader_annotations"
    fx.rescope()
    assert admitted(fx).ne_rows == 0
    both = Fx(tmp_path / "both")
    both.desc["conditional_not_applicable"]["R14"] = "declared_but_present"
    assert code(both.build) == "EXPANSION"


def test_r1_scope_and_expansion_must_agree_on_not_applicable_groups(fx):
    fx.scope["conditional_not_applicable"]["R42"] = "scope_only"
    assert code(fx.build) == "SCOPE"


# ------------------------------------------------------------- R2: exact case/metric/estimand context per case


def test_r2_zero_map_energy_with_nonempty_localization_support_is_ne(fx, tmp_path):
    row = rid("R45", "main", "map_energy", stratum="grid_4x4", cell="rn50_grid", seed=17)
    fx.ne(row, "R45.c1", facts_for(fx, row, sc.EMPTY))
    assert admitted(fx).ne_rows == 1
    empty = Fx(tmp_path / "empty")
    facts = facts_for(empty, row, sc.EMPTY)
    facts["support"] = support(0, 40, 50)
    empty.ne(row, "R45.c1", facts)
    assert code(empty.build) == "NE_CONDITION_FALSE"                 # an empty population is not the E33 case
    forged = Fx(tmp_path / "forged")
    facts = facts_for(forged, row, sc.EMPTY)
    facts["denominator"]["value"] = 0.0
    facts["map_energy_witness"] = forged.ctx_witness(row, "map_energy", observed_rows=30, sum_m_plus=1.5)
    forged.ne(row, "R45.c1", facts)
    assert code(forged.build) == "WITNESS"


def test_r2_an_empty_route_with_full_valid_a_n_is_coverage_zero_not_ne(fx, tmp_path):
    row = rid("R27", "main", "coverage", tier="uncertified", cell="cnxt_gap", seed=17)
    fx.ne(row, "R27.c1", {"context": fx.context(row), "denominator_kind": "valid_a_n", "numerator": 0,
                          "denominator": 60, "valid_a_n": 60})
    assert code(fx.build) == "NE_CONDITION_FALSE"
    zero = Fx(tmp_path / "zero")
    zero.results[row]["outcome"].update({"value": 0.0, "rate": {"numerator": 0, "denominator": 60},
                                         "interval": {"lower": 0.0, "upper": 0.05, "valid_replicates": 2000}})
    assert admitted(zero).ne_rows == 0
    occupancy = Fx(tmp_path / "occupancy")
    occupancy.ne(row, "R27.c1", {"context": occupancy.context(row), "denominator_kind": "route_occupancy",
                                 "numerator": 0, "denominator": 0, "valid_a_n": 60})
    assert code(occupancy.build) == "NE_CASE_NOT_ALLOWED"           # the empty route cannot stand in for N


CE_ROW = rid("R35", "label_companion", "conflict_encounter_rate", cell="cnxt_grid", seed=17)


def test_r2_r35_ce_is_e20_events_over_full_valid_a_n_never_route_occupancy(fx, tmp_path):
    full = {"support": support(observed=10, eligible=100, selected=120),
            "interval": {"lower": 0.0, "upper": 0.06, "valid_replicates": 2000}}
    fx.results[CE_ROW]["outcome"].update({**full, "value": 0.02, "rate": {"numerator": 2, "denominator": 100}})
    assert admitted(fx).ne_rows == 0                                  # full N 100, 2 conflicts: CE 0.02
    route = Fx(tmp_path / "route_result")
    route.results[CE_ROW]["outcome"].update({**full, "value": 0.2, "rate": {"numerator": 2, "denominator": 10},
                                             "interval": {"lower": 0.1, "upper": 0.3, "valid_replicates": 2000}})
    assert code(route.build) == "INCONSISTENT"                        # route 10 never turns 0.02 into 0.2
    repinned = Fx(tmp_path / "route_descriptor")
    repinned.metric("R35", "conflict_encounter_rate")["estimand"]["denominator_kind"] = "route_occupancy"
    repinned.rescope()                                                # self-consistently re-pinned scope/results
    assert code(repinned.build) == "EXPANSION"


def test_r2_a_nonempty_supported_target_denominator_is_not_ne_and_never_inferred(fx, tmp_path):
    row = rid("R35", "label_companion", "acc_tau_target", tier="overall", cell="cnxt_grid", seed=17)
    facts = facts_for(fx, row, sc.EMPTY, truth=False)
    fx.ne(row, "R35.c1", facts)
    assert code(fx.build) == "NE_CONDITION_FALSE"
    inferred = Fx(tmp_path / "inferred")
    facts = facts_for(inferred, row, sc.EMPTY)
    facts["support"] = support(30, 40, 50)                            # denominator 0 beside 30 observed rows
    inferred.ne(row, "R35.c1", facts)
    assert code(inferred.build) == "INCONSISTENT"


def test_r2_an_unsupported_target_is_ne_only_for_the_named_compatibility_metric(fx, tmp_path):
    row = rid("R35", "label_companion", "acc_tau_target", tier="overall", cell="cnxt_grid", seed=17)
    inv = fx.ctx_witness(row, "reference_inventory", source_kind="reference", supported_reference_rows=0)
    fx.ne(row, "R35.c1", {"context": fx.context(row), "support": support(0, 40, 50),
                          "denominator": {"kind": "matched_target", "value": 0}, "reference_supported": False,
                          "reference_inventory_witness": inv, "map_energy_witness": None})
    assert admitted(fx).ne_rows == 1
    rate = Fx(tmp_path / "rate")
    row = rid("R35", "label_companion", "coverage", cell="cnxt_grid", seed=17)
    inv = rate.ctx_witness(row, "reference_inventory", source_kind="reference", supported_reference_rows=0)
    rate.ne(row, "R35.c1", {"context": rate.context(row), "support": support(0, 40, 50),
                            "denominator": {"kind": "valid_a_n", "value": 40}, "reference_supported": False,
                            "reference_inventory_witness": inv, "map_energy_witness": None})
    assert code(rate.build) in ("NE_CASE_NOT_ALLOWED", "INCONSISTENT")
    other = Fx(tmp_path / "other_context")
    row = rid("R35", "label_companion", "acc_tau_target", tier="overall", cell="cnxt_grid", seed=17)
    elsewhere = rid("R24", "main", "auroc", target="rsna_target", cell="cnxt_grid", seed=17)
    inv = other.ctx_witness(elsewhere, "reference_inventory", source_kind="reference", supported_reference_rows=0)
    other.ne(row, "R35.c1", {"context": other.context(row), "support": support(0, 40, 50),
                             "denominator": {"kind": "matched_target", "value": 0}, "reference_supported": False,
                             "reference_inventory_witness": inv, "map_energy_witness": None})
    assert code(other.build) == "WITNESS"                             # no blanket permission for another context


def test_r2_family_reduction_case_never_applies_to_an_auroc_member(fx, tmp_path):
    row = rid("R19", "f3_inferential", "auroc", target="opacity_core", cell="cnxt_gap", seed=17)
    fx.ne(row, "R19.c2", facts_for(fx, rid("R19", "f3_inferential", "family_mae_rho", cell="cnxt_gap", seed=17),
                                   sc.RHO_LT2))
    assert code(fx.build) == "NE_CASE_NOT_ALLOWED"
    granted = Fx(tmp_path / "granted")
    granted.desc["f3"]["members"][1]["allowed_case_keys"].append("R19.c2")
    assert code(granted.build) == "EXPANSION"


def test_r2_k38_never_applies_to_a_raw_score_metric(fx):
    fx.metric("R14", "auroc")["estimand"] = est("class_support", "raw_score")
    fx.metric("R72", "auroc")["estimand"] = est("class_support", "raw_score")
    fx.rescope()
    assert code(fx.build) == "EXPANSION"


def test_r2_a_frozen_empty_r73_subset_satisfies_fewer_than_two_only_with_its_witness(fx, tmp_path):
    row = rid("R73", "main", "gated_rho", cell="rn50_gap", seed=17)
    facts = facts_for(fx, row, sc.RHO_LT2)
    assert facts["eligible"] == facts["estimable"] == {}
    fx.ne(row, "R73.c2", facts)
    assert admitted(fx).ne_rows == 1
    missing = Fx(tmp_path / "missing")
    facts = facts_for(missing, row, sc.RHO_LT2)
    facts["inventory_witness"] = "absent"
    missing.ne(row, "R73.c2", facts)
    assert code(missing.build) == "WITNESS"


def test_r2_an_absent_witness_or_unimplemented_input_refuses_and_never_becomes_ne(fx, tmp_path):
    row = rid("R14", "main", "auroc", target="opacity_core", cell="rn50_grid", seed=42)
    fx.ne(row, "R14.c3", {"context": fx.context(row), "calibrator_witness": "not-bound", "slope": 0.0})
    assert code(fx.build) == "WITNESS"
    moments = Fx(tmp_path / "moments")
    row = rid("R12", "main", "normalized_mae", target="box_union_fraction", cell="rn50_grid", seed=202)
    moments.ne(row, "R12.c2", {"context": moments.context(row), "train_n": 0, "train_sd": 0.0})
    assert code(moments.build) == "NE_CONDITION_FALSE"
    authority = Fx(tmp_path / "authority")
    row = rid("R11", "main", "mae", target="box_union_fraction", cell="rn50_gap", seed=23)
    authority.ne(row, "R11.c1", {"context": authority.context(row), "support": support(0, 40, 50),
                                 "denominator": {"kind": "observed_reference", "value": 0},
                                 "reference_supported": False, "reference_inventory_witness": None,
                                 "map_energy_witness": None})
    assert code(authority.build) == "WITNESS"


def test_c3_r35_ce_empty_occupied_route_with_nonempty_full_n_is_zero_never_ne(fx, tmp_path):
    fx.results[CE_ROW]["outcome"].update({"support": support(observed=0, eligible=100, selected=120), "value": 0.0,
                                          "rate": {"numerator": 0, "denominator": 100},
                                          "interval": {"lower": 0.0, "upper": 0.04, "valid_replicates": 2000}})
    assert admitted(fx).ne_rows == 0                                  # empty route, full N 100: CE 0/100 = 0
    for kind, want in (("route_occupancy", "NE_CASE_NOT_ALLOWED"), ("valid_a_n", "INCONSISTENT")):
        empty = Fx(tmp_path / kind)                                   # R35.c1 with denominator 0 and full N 100
        empty.ne(CE_ROW, "R35.c1", {"context": empty.context(CE_ROW), "support": support(0, 100, 120),
                                    "denominator": {"kind": kind, "value": 0}, "reference_supported": True,
                                    "reference_inventory_witness": None, "map_energy_witness": None})
        assert code(empty.build) == want


def test_c4_r19_c2_never_applies_to_the_auroc_member_even_with_a_true_family_flag(fx, tmp_path):
    allow = sc.PERMISSIONS[sc.RHO_LT2]
    assert allow("auroc", "auroc", True, {**BOOL, "family_reduction": True}, "f3_inferential") is False
    assert allow("family_mae_rho", "real", True, est("observed_reference", "rho_reduction", family=True),
                 "f3_inferential") is True
    row = rid("R19", "f3_inferential", "family_mae_rho", cell="cnxt_gap", seed=17)
    fx.ne(row, "R19.c2", facts_for(fx, row, sc.RHO_LT2))
    assert admitted(fx).ne_rows == 1                                  # genuine family-reduction positive
    coordinated = Fx(tmp_path / "coordinated")                        # AUROC + true flag + R19.c2 + coherent facts
    mem = coordinated.desc["f3"]["members"][1]
    assert mem["value_domain"] == "auroc"
    mem["estimand"] = {**mem["estimand"], "family_reduction": True}
    mem["allowed_case_keys"] = [*mem["allowed_case_keys"], "R19.c2"]
    coordinated.rescope()
    auroc = rid("R19", "f3_inferential", "auroc", target="opacity_core", cell="cnxt_gap", seed=17)
    coordinated.ne(auroc, "R19.c2", facts_for(coordinated, auroc, sc.RHO_LT2))
    assert code(coordinated.build) == "EXPANSION"


R48_ROW = rid("R48", "main", "linked_r11_mae", target="centroid_x", cell="rn50_gap", seed=17)


def test_c2_r48_shows_every_linked_metric_as_its_bound_spec1678_view_never_the_full_cohort(fx, tmp_path):
    shown = {(m["link"]["catalogue_id"], m["link"]["metric_id"]) for m in fx.desc["metrics"]
             if m["catalogue_id"] == "R48"}
    assert shown == {(m["catalogue_id"], m["metric_id"]) for m in fx.desc["metrics"]
                     if m["catalogue_id"] in ("R11", "R22", "R23")}
    assert fx.srow(fx.srow(R48_ROW)["link"])["population"] == "valid_a"        # the linked row is full-cohort
    assert admitted(fx).ne_rows == 0                                  # complete, correctly joined positive
    one = Fx(tmp_path / "one_metric_dropped")                         # linked_r11 token kept, R11 rmse dropped
    one.desc["metrics"] = [m for m in one.desc["metrics"] if m["metric_id"] != "linked_r11_rmse"]
    one.rescope()
    assert code(one.build) == "EXPANSION"
    pointer = Fx(tmp_path / "full_cohort_pointer")                    # full-cohort measurement, correct R48 label
    src = pointer.srow(R48_ROW)["link"]
    pointer.results[R48_ROW]["provenance"] = {**pointer.results[src]["provenance"], "population": R48_POP}
    assert code(pointer.build) == "ROW_SET"
    wider = Fx(tmp_path / "wider_support")                            # self-consistent view, support > full cohort
    wider.results[R48_ROW]["outcome"]["support"] = support(observed=40, eligible=60, selected=90)
    assert code(wider.build) == "ROW_SET"
    unbound = Fx(tmp_path / "unbound")
    unbound.views = False
    assert code(unbound.build) == "WITNESS"
    for change in ("support", "provenance"):                          # row changed after its view was bound
        moved = Fx(tmp_path / change)
        moved.sync()
        moved.views = False
        if change == "support":
            moved.results[R48_ROW]["outcome"]["support"] = support(observed=30, eligible=50, selected=60)
        else:
            moved.results[R48_ROW]["provenance"]["sha256"] = _sha(b"another view")
        assert code(moved.build) == "WITNESS"


def _matrix(cell="rn50_gap", seed=23):
    return {st: rid("R14", "main", "confusion_at_calibrated_threshold", target="opacity_core", stratum=st, cell=cell,
                    seed=seed) for st in CONFUSION}


def test_f1_each_confusion_matrix_is_one_joined_aggregate_over_its_observed_rows(fx, tmp_path):
    m = _matrix()
    assert sum(fx.results[r]["outcome"]["value"] for r in m.values()) == 40
    auroc = rid("R14", "main", "auroc", target="opacity_core", cell="rn50_gap", seed=23)
    fx.ne(auroc, "R14.c2", facts_for(fx, auroc, sc.ONE_CLASS))        # no observed positive: AUROC is NE ...
    for st, n in zip(CONFUSION, (0, 10, 0, 30), strict=True):          # ... the defined counts stay, zeros included
        fx.results[m[st]]["outcome"]["value"] = n
    assert admitted(fx).ne_rows == 1
    rows44 = support()
    rows44["observed"] = {"rows": 44, "patients": 40}
    for name in ("cell", "common_support", "patients_not_rows", "mixed_context", "mixed_tag"):
        bad = Fx(tmp_path / name)
        cells = [bad.results[r] for r in m.values()]
        if name == "cell":
            cells[0]["outcome"]["value"] = 13
        elif name in ("common_support", "patients_not_rows"):
            for c in cells:
                c["outcome"]["support"] = support(observed=41) if name == "common_support" else copy.deepcopy(rows44)
        elif name == "mixed_context":
            other = _matrix(cell="rn50_grid")["false_positive"]
            cells[1]["provenance"] = copy.deepcopy(bad.results[other]["provenance"])
        else:
            row = m["true_negative"]
            bad.ne(row, "R14.c3", facts_for(bad, row, sc.K38))
        assert code(bad.build) == "INCONSISTENT", name


def test_f1a_each_counted_matrix_is_bound_to_its_frozen_threshold_relationship(fx, tmp_path):
    key = sc.matrix_key(fx.srow(_matrix()["true_positive"]))
    other = copy.deepcopy(fx.results[_matrix(cell="rn50_grid")["true_positive"]]["provenance"])
    for name, change in (("missing", None), ("other_frozen", {"frozen": {"id": "frozen-other",
                                                                        "sha256": _sha(b"other frozen")}}),
                         ("wrong_threshold_role", {"threshold_role": "frozen_development"}),
                         ("other_matrix", {"matrix_provenance": other})):
        bad = Fx(tmp_path / name)                     # counts, support, context and binding stay coherent
        bad.thresholds[key] = change
        assert code(bad.build) == "WITNESS", name


def test_f1b_a_permitted_all_ne_matrix_shares_one_case_its_facts_and_conditions(fx, tmp_path):
    m = _matrix()
    for row in m.values():
        fx.ne(row, "R14.c3", facts_for(fx, row, sc.K38))                 # no numeric threshold or sum demanded
    assert admitted(fx).ne_rows == 4
    drift = Fx(tmp_path / "weighting")
    for row in m.values():
        drift.ne(row, "R14.c3", facts_for(drift, row, sc.K38))
    drift.results[m["false_negative"]]["conditions"]["weighting"] = "study"
    assert code(drift.build) == "INCONSISTENT"


def test_f2_k40_binds_role_specific_decision_frames_per_head_and_allows_equal_content(fx, tmp_path):
    assert admitted(fx).ne_rows == 0              # different bound frames with equal route totals are valid
    head = AXES["auxiliary_heads"][0]
    same = Fx(tmp_path / "equal_content")         # projection changed no decision: identical frame content
    frames = _sha(b"generated identical decision frames")
    for r in same.rows(catalogue_id="R34", head=head):
        if r["metric_id"] in ("route_count", "unprojected_route_count"):
            same.results[r["row_id"]]["provenance"]["sha256"] = frames
    same.k40[head] = {w: k40_ref(head, w, frames) for w in ("projected", "unprojected")}
    assert admitted(same).ne_rows == 0
    cases = {"missing": (None, "WITNESS"),
             "unnamed": ({"sensitivity": "route_counts_only"}, "WITNESS"),
             "wrong_role": ({"projected": {**k40_ref(head, "projected"), "role": "unprojected"}}, "WITNESS"),
             "missing_procedure": ({"unprojected": {**k40_ref(head, "unprojected"), "procedure_sha256": None}},
                                   "WITNESS"),
             "wrong_frame_provenance_equal_route_totals": (
                 {"unprojected": k40_ref(head, "unprojected", _sha(b"unjoined frames"))}, "INCONSISTENT"),
             "swapped": ({"projected": k40_ref(head, "projected", k40_frames(head, "unprojected")),
                          "unprojected": k40_ref(head, "unprojected", k40_frames(head, "projected"))},
                         "INCONSISTENT")}
    for name, (change, want) in cases.items():
        bad = Fx(tmp_path / name)
        bad.k40[head] = change
        assert code(bad.build) == want, name


def _reuse(f, **qualification):
    src = f.srow(R48_ROW)["link"]
    f.results[R48_ROW]["provenance"] = {**f.results[src]["provenance"], "population": R48_POP}
    f.results[R48_ROW]["outcome"] = copy.deepcopy(f.results[src]["outcome"])
    f.qualify[R48_ROW] = qualification
    return src


def test_f3_r48_reuses_an_identical_measurement_only_with_bound_spec1678_qualification(fx, tmp_path):
    _reuse(fx)
    assert admitted(fx).ne_rows == 0                                  # identical, qualified: no duplicate artifact
    ne = Fx(tmp_path / "ne")
    src = _reuse(ne)
    ne.ne(src, "R11.c1", facts_for(ne, src, sc.EMPTY))
    ne.ne(R48_ROW, "R48.c1", facts_for(ne, R48_ROW, sc.EMPTY))
    got = admitted(ne)
    assert (got.ne_rows, got.ne_measurements) == (2, 1)               # shown twice, counted once
    unproven = Fx(tmp_path / "unproven")
    _reuse(unproven)
    del unproven.qualify[R48_ROW]
    assert code(unproven.build) == "ROW_SET"                          # missing qualification proof refuses
    for name, change in (("population", {"population": "valid_a"}), ("target", {"target": "band_upper"}),
                         ("support", {"support": support(observed=30)})):
        wrong = Fx(tmp_path / name)
        _reuse(wrong, **change)
        assert code(wrong.build) == "ROW_SET", name
    drift = Fx(tmp_path / "drift")
    _reuse(drift)
    drift.results[R48_ROW]["outcome"]["value"] = 0.31
    assert code(drift.build) == "ROW_SET"                             # reuse must be the identical result
    other = Fx(tmp_path / "unreused")
    other.qualify[R48_ROW] = {}
    assert code(other.build) == "WITNESS"                             # a distinct view carries no qualification
    for name in ("result_weighting", "ne_weighting"):                 # identical reuse keeps the source conditions
        w = Fx(tmp_path / name)
        src = _reuse(w)
        if name == "ne_weighting":
            w.ne(src, "R11.c1", facts_for(w, src, sc.EMPTY))
            w.ne(R48_ROW, "R48.c1", facts_for(w, R48_ROW, sc.EMPTY))
        w.results[R48_ROW]["conditions"]["weighting"] = "study"
        assert code(w.build) == "ROW_SET", name


# --------------------------------------------------------------------- R3: shared R14/R72 measurement, linked NE


@pytest.mark.parametrize("key", ["R72.c1", "R72.c2", "R72.c3", "R72.c4"])
def test_r3_a_seed17_opacity_core_r14_ne_and_its_r72_display_are_counted_once(fx, key):
    set_case(fx, key)
    got = admitted(fx)
    assert (got.ne_rows, got.ne_measurements) == (2, 1)


def test_r3_a_changed_fact_or_an_unrelated_case_on_the_linked_display_refuses(fx, tmp_path):
    row = set_case(fx, "R72.c4")
    facts = copy.deepcopy(fx.results[row]["outcome"]["facts"])
    facts["valid"] = 1700
    fx.ne(row, "R72.c4", facts)
    assert code(fx.build) == "ROW_SET"
    unrelated = Fx(tmp_path / "unrelated")
    row = row_for(unrelated, "R72.c2")
    src = unrelated.srow(row)["link"]
    unrelated.ne(src, "R14.c4", facts_for(unrelated, src, sc.BOOT))
    unrelated.ne(row, "R72.c2", facts_for(unrelated, row, sc.ONE_CLASS))
    unrelated.results[row]["provenance"] = copy.deepcopy(unrelated.results[src]["provenance"])
    assert code(unrelated.build) == "ROW_SET"
    alone = Fx(tmp_path / "alone")
    row = row_for(alone, "R72.c1")
    alone.ne(row, "R72.c1", facts_for(alone, row, sc.EMPTY))
    alone.results[row]["provenance"] = copy.deepcopy(alone.results[alone.srow(row)["link"]]["provenance"])
    assert code(alone.build) == "ROW_SET"


def test_r3_a_changed_shared_result_or_a_missing_link_refuses(fx, tmp_path):
    path = fx.write()
    record = json.loads(path.read_bytes())
    changed = [r for r in record["rows"] if r["catalogue_id"] == "R72" and r["metric_id"] == "brier"
               and r["axes"]["cell"] == "rn50_gap" and r["axes"]["target"] == "opacity_core"]
    assert len(changed) == 1
    assert changed[0]["outcome"]["value"] == 0.5
    changed[0]["outcome"]["value"] = 0.51
    fx.raw_record(path, record)
    fx.adopt(path)
    assert code(fx.admit, path) == "ROW_SET"
    unlinked = Fx(tmp_path / "unlinked")
    unlinked.rows(catalogue_id="R72")[0]["link"] = None
    assert code(unlinked.build) == "SCOPE"


# --------------------------------------------------------------- R4: arithmetic, supplement and inference joins


def _r43(fx):
    return rid("R43", "mask_QC_enrichment", "mask_QC_enrichment_stratum_proportion", stratum="default_route",
               cell="rn50_gap", seed=17)


def test_r4_a_proportion_must_equal_its_numerator_over_denominator(fx, tmp_path):
    row = _r43(fx)
    fx.results[row]["outcome"]["rate"] = {"numerator": 0, "denominator": 40}     # value stays 0.5
    assert code(fx.build) == "INCONSISTENT"
    support_drift = Fx(tmp_path / "support")
    support_drift.results[row]["outcome"].update({"value": 0.25, "rate": {"numerator": 10, "denominator": 40},
                                                  "support": support(50, 60, 70)})
    assert code(support_drift.build) == "INCONSISTENT"


def _wilson(n):
    z2 = 1.959963984540054 ** 2
    return {"lower": 0.0, "upper": z2 / (n + z2)}


def test_r4_the_corrected_zero_event_wilson_positive_is_admitted(fx):
    row = _r43(fx)
    fx.results[row]["outcome"].update({
        "value": 0.0, "rate": {"numerator": 0, "denominator": 40},
        "interval": {"lower": 0.0, "upper": 0.06, "valid_replicates": 2000},
        "supplement": {"method": "wilson", **_wilson(40), "anchor_sample": "anchor_mask_qc", "numerator": 0,
                       "denominator": 40}})
    assert admitted(fx).ne_rows == 0


@pytest.mark.parametrize(("change", "want"), [
    ("other_anchor", "INCONSISTENT"), ("other_counts", "INCONSISTENT"), ("wrong_bounds", "INCONSISTENT"),
    ("mid_events", "OUTCOME"), ("not_an_r35_r43_rate", "OUTCOME")])
def test_r4_a_wilson_supplement_belongs_to_the_same_anchor_sample_at_zero_or_all_events(fx, change, want):
    row = _r43(fx)
    sup = {"method": "wilson", **_wilson(40), "anchor_sample": "anchor_mask_qc", "numerator": 0, "denominator": 40}
    out = {"value": 0.0, "rate": {"numerator": 0, "denominator": 40},
           "interval": {"lower": 0.0, "upper": 0.06, "valid_replicates": 2000}, "supplement": sup}
    if change == "other_anchor":
        sup["anchor_sample"] = "anchor_device"
    elif change == "other_counts":
        sup["denominator"] = 35
    elif change == "wrong_bounds":
        sup["upper"] = 0.2
    elif change == "mid_events":
        out.update({"value": 0.175, "rate": {"numerator": 7, "denominator": 40}})
        sup.update({"numerator": 7, "lower": 0.08, "upper": 0.33})
    else:
        row = rid("R27", "main", "coverage", tier="overall", cell="cnxt_gap", seed=17)
        out["rate"] = {"numerator": 0, "denominator": 60}
        sup.update({"denominator": 60, **_wilson(60)})
    fx.results[row]["outcome"].update(out)
    assert code(fx.build) == want


def test_r4_inconsistent_class_totals_and_a_wrong_bundle_calibrator_refuse(fx, tmp_path):
    row = rid("R14", "main", "auroc", target="opacity_core", cell="cnxt_gap", seed=23)
    facts = facts_for(fx, row, sc.ONE_CLASS)
    facts["negative"] = pair(30)
    fx.ne(row, "R14.c2", facts)
    assert code(fx.build) == "INCONSISTENT"
    cal = Fx(tmp_path / "calibrator")
    other = rid("R14", "main", "auroc", target="opacity_core", cell="cnxt_gap", seed=42)
    wid = cal.ctx_witness(other, "frozen_calibrator", feature_state="reconstructed_boolean", slope=0.0)
    cal.ne(row, "R14.c3", {"context": cal.context(row), "calibrator_witness": wid, "slope": 0.0})
    assert code(cal.build) == "WITNESS"


H6_ROW = rid("R18", "h6", "mae_rho", cell="cnxt_grid", seed=17)


@pytest.mark.parametrize("change", ["large_p_reject", "not_reject_above_null", "valid_drift", "p_not_k12",
                                    "null_drift", "direction_drift", "statistic_drift"])
def test_r4_h6_conclusion_and_k12_metadata_must_be_consistent(fx, change):
    test = fx.results[H6_ROW]["outcome"]["test"]
    if change == "large_p_reject":
        test.update({"p": 0.9, "inference": inference("mae_rho", 0.0, 900)})
    elif change == "not_reject_above_null":
        test["decision"] = "not_reject"
    elif change == "valid_drift":
        test["inference"] = inference("mae_rho", 0.0, 10, valid=1990)
    elif change == "p_not_k12":
        test["p"] = 0.004
    elif change == "null_drift":
        test["inference"]["null"] = 0.1
    elif change == "direction_drift":
        test["inference"]["direction"] = "greater"
    else:
        test["inference"]["statistic"] = "rmse_rho"
    assert code(fx.build) == "INCONSISTENT"


@pytest.mark.parametrize("change", ["null_drift", "direction_drift", "valid_drift"])
def test_r4_f3_member_null_direction_and_valid_counts_must_match_its_definition(fx, change):
    row = rid("R19", "f3_inferential", "auroc", target="opacity_core", cell="cnxt_gap", seed=17)
    le = F3_LE["auroc"][1]
    inf = inference("auroc", 0.5, le)
    if change == "null_drift":
        inf["null"] = 0.0
    elif change == "direction_drift":
        inf["direction"] = "less"
    else:
        inf = inference("auroc", 0.5, le, valid=1950)
    fx.results[row]["outcome"]["test"] = {"p": 2 * le / inf["valid_replicates"], "q": 0.0, "decision": "not_reject",
                                          "inference": inf}
    assert code(fx.build) == "INCONSISTENT"


def test_h6_is_never_a_bh_member(fx, tmp_path):
    fx.results[H6_ROW]["outcome"]["test"]["q"] = 0.01
    assert code(fx.build) == "K13"
    counted = Fx(tmp_path / "counted")
    counted.f3_extra = [0.01]                                         # H6 p wrongly added to the F3 ranking
    assert code(counted.build) == "K13"


def test_descriptive_spread_rows_carry_no_test(fx):
    row = rid("R19", SPREAD["R19"], "auroc", target="opacity_core", cell="cnxt_gap", seed=23)
    fx.results[row]["outcome"]["test"] = {"p": 0.01, "q": 0.02, "decision": "reject",
                                          "inference": inference("auroc", 0.5, 10)}
    assert code(fx.build) == "K13"


# ------------------------------------------------------------------------------- R5: detached adoption identity


@pytest.mark.parametrize("field", ["source_contract_sha256", "source_vector_sha256"])
def test_r5_a_changed_source_contract_or_vector_invalidates_an_old_adoption(fx, field):
    path = fx.write()
    fx.adopt(path)
    assert fx.admit(path).ne_rows == 0
    fx.identity[field] = _sha(b"a later, different " + field.encode())
    assert code(fx.admit, path) == "ADOPTION"                         # same record/scope/binding/case bytes


def test_r5_predecessors_are_distinct_and_the_adoption_is_none_of_them(fx):
    path = fx.write()
    fx.adopt(path)
    assert fx.admit(path).ne_rows == 0
    fx.identity["source_vector_sha256"] = fx.scope_sha
    assert code(fx.admit, path) == "AUTHORITY"
    fx.identity["source_vector_sha256"] = SOURCE_VECTOR
    fx.adoption = {"path": "adoption.json", "sha256": SOURCE_CONTRACT}
    assert code(fx.admit, path) == "ADOPTION"


def test_r5_an_adoption_without_the_source_identities_is_refused(fx):
    path = fx.write()
    fx.adopt(path)
    doc = json.loads((fx.root / "adoption.json").read_bytes())
    for k in ("source_contract_sha256", "source_vector_sha256", "expansion_sha256"):
        doc.pop(k)
    raw = json.dumps(doc, sort_keys=True).encode()
    (fx.root / "adoption.json").write_bytes(raw)
    fx.adoption = {"path": "adoption.json", "sha256": _sha(raw)}
    assert code(fx.admit, path) == "SCHEMA"


# ----------------------------------------------------------------------------- authority, writer and JSON


def test_actual_mode_refuses_before_any_file_access(fx, monkeypatch):
    contract = fx.contract(mode="ACTUAL", fixture_root="/nonexistent/actual")

    def no_access(*args, **kwargs):
        raise AssertionError("file access before the authority check")

    monkeypatch.setattr(builtins, "open", no_access)
    monkeypatch.setattr(Path, "read_bytes", no_access)
    monkeypatch.setattr(Path, "is_file", no_access)
    monkeypatch.setattr(Path, "exists", no_access)
    assert code(sc.admit_conclusions, "/nonexistent/actual/r.json", contract=contract) == "UNBOUND_ACTUAL_RUNTIME"
    assert code(sc.build_conclusions, {}, {}, {}, {}, contract=contract) == "UNBOUND_ACTUAL_RUNTIME"
    assert code(sc.write_conclusions, Layout(Path("/nonexistent")), {}, contract=contract) == \
        "UNBOUND_ACTUAL_RUNTIME"
    assert code(sc.admit_conclusions, "/x", contract=None) == "UNBOUND_ACTUAL_RUNTIME"
    assert sc.ACTUAL_BINDING is None


def test_fixture_root_must_be_marked_and_outside_data_directories(tmp_path):
    under = Fx(tmp_path / "data" / "fixture")
    assert code(under.build) == "AUTHORITY"
    unmarked = Fx(tmp_path / "unmarked")
    (unmarked.root / sc.MARKER_NAME).unlink()
    assert code(unmarked.build) == "AUTHORITY"


def test_writer_never_overwrites_a_different_existing_record(fx):
    record = fx.build()
    path = fx.write(record)
    before = path.read_bytes()
    assert fx.write(record) == path
    changed = copy.deepcopy(record)
    changed["attachments"]["R70"]["pending_review_count"] = 4
    assert code(fx.write, changed) == "OVERWRITE"
    assert path.read_bytes() == before


@pytest.mark.parametrize("text", ['{"schema": 1, "schema": 2}', '{"value": NaN}'])
def test_duplicate_keys_and_non_finite_numbers_are_refused(fx, text):
    path = fx.write()
    path.write_bytes(text.encode())
    fx.adopt(path)
    assert code(fx.admit, path) == "SCHEMA"
