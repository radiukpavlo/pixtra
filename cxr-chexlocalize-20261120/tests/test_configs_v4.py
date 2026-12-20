"""The v4 configuration overlay (ADR-0004 annex): every file loads, hashes canonically and holds the ADR values."""
from __future__ import annotations

import ast
import hashlib
import re

import pytest
from conftest import REPO, require_module

config = require_module("cxr_audit.config")
yaml = pytest.importorskip("yaml")


# Overlays their own module reads through config.load_yaml: config.py (and so V4_CONFIG_NAMES) is covered by
# protocol/S05_RECIPE_LOCK.json and stays unchanged.
DIRECT_OVERLAYS = {"nonlinear_comparator",              # src/cxr_audit/transition/nonlinear.py (kit K43)
                   "mscxr_localization", "shift_audit",  # S18 matching; src/cxr_audit/audits/shift.py (kit K49)
                   "mimic_crosswalk",                    # src/cxr_audit/stageio/mimic_crosswalk.py (kit K46)
                   "xhw_tolerance"}                      # src/cxr_audit/stageio/checkpoints.py (FINAL 20261117-2004)


@pytest.fixture(scope="module")
def cfg():
    return {name: config.load_v4(name) for name in config.V4_CONFIG_NAMES}


def test_annex_file_set():
    assert set(config.V4_CONFIG_NAMES) == {"study_v4", "rules", "models", "pretraining", "finetune", "cloud", "audits",
                                           "gates"}
    present = {p.stem for p in (REPO / "configs" / "v4").glob("*.yaml")}
    assert present == set(config.V4_CONFIG_NAMES) | DIRECT_OVERLAYS


def test_the_nonlinear_overlay_holds_the_pi_decided_settings():
    # PI decision record 20261023-1243, section 2, "Resulting values" (SHA-256 cc9f315d...6799)
    data = config.load_yaml(REPO / "configs" / "v4" / "nonlinear_comparator.yaml")
    assert list(data) == ["comparators", "scope", "full_train"] and list(data["comparators"]) == ["nonlinear"]
    # PI decisions Q18 and Q17, record 20261023-1343 (SHA-256 1dff3b3f...2d83): the four seed-17 factorial units and
    # the full-train refit rule (Q17 fixes the epoch source; the grid point and its pooling over the outer folds are
    # Stream 3's reading, to confirm)
    assert data["scope"] == {"fine_tuning_seed": 17, "cells": ["cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap"]}
    assert data["full_train"] == {
        "grid_selection": "outer_mean_of_fold_mean_inner_score_finite_in_every_inner_fold_of_every_outer_fold",
        "refit_epochs": "refit_epochs_statistic_over_every_outer_by_inner_best_epoch_of_the_seed"}
    assert data["comparators"]["nonlinear"] == {
        "optimizer": {"name": "adamw", "beta1": 0.9, "beta2": 0.999, "eps": 1.0e-8, "decay_biases": True},
        "batch_size": 256, "max_epochs": 1000, "patience": 20,
        "monitor": "inner_loss", "grid_selection_metric": "inner_pooled_mae",
        "init": "torch_linear_default", "gelu": "exact",
        "seeds": [0, 1, 2, 3, 4], "seed_combination": "mean_error",
        "refit_epochs": "mean_inner_best_epoch", "loss_normalization": "fitting_observed_count",
        "target_standardization": "ridge_e3_fold_local", "precision_device": "float64_cpu",
        "pooled_mae": "cells_standardized_study", "bool_error": "absolute",
        "ridge_comparator": "crossfit_t_k",
        "paired_ci": {"method": "patient_cluster_percentile_bootstrap", "scope": "pooled_oof"}}
    assert all(len(h) == 64 for h in config.section_hashes(data).values())
    base = yaml.safe_load((REPO / "configs" / "transition.yaml").read_text(encoding="utf-8"))
    assert not set(base["comparators"]["nonlinear"]) & set(data["comparators"]["nonlinear"])   # never in the base


def _overlay(name):
    assert name in DIRECT_OVERLAYS
    return config.load_yaml(REPO / "configs" / "v4" / f"{name}.yaml")


def test_mscxr_localization_overlay_values():
    m = _overlay("mscxr_localization")
    assert set(m) == {"metric", "system", "stratum", "matching", "assignment", "iou_threshold", "iou_rule",
                      "operating_point", "denominator"}
    assert (m["metric"], m["system"], m["stratum"], m["matching"], m["assignment"]) == (
        "matched_box_recall", "detector", "mimic_mscxr_selected_positive", "one_to_one", "greedy_descending_score")
    assert type(m["iou_threshold"]) is float and m["iou_threshold"] == 0.5 and m["iou_rule"] == "at_least"
    op = m["operating_point"]
    assert op == {"source": "frozen_detector_score_threshold", "registry_object": "detector_score_threshold",
                  "selection_rule_config": "configs/base_model/detector.yaml"}       # no threshold value is set here
    assert (REPO / op["selection_rule_config"]).is_file() and m["denominator"] == "selected"
    assert all(len(h) == 64 for h in config.section_hashes(m).values())


def test_shift_audit_overlay_values():
    s = _overlay("shift_audit")
    shift = require_module("cxr_audit.audits.shift")
    bootstrap = require_module("cxr_audit.eval.bootstrap")
    settings, record = shift.load_settings()                  # the module's strict reader accepts the file
    assert {k: set(v) for k, v in s.items()} == {k: set(v) for k, v in shift.SCHEMA.items()}
    c, f, b = s["classifier"], s["folds"], s["interval"]
    assert (c["penalty"], c["C"], c["tuned"], c["class_weight"], c["standardizer"], c["features"], c["unit"]) == (
        "l2", 1.0, False, None, None, "Z_as_is", "image")
    assert type(c["C"]) is float and type(f["n_folds"]) is int and type(b["replicates"]) is int
    assert (f["n_folds"], f["unit"], f["patient_key"], f["seed"], f["assignment"]) == (
        5, "patient", "cohort_namespaced", 20260906, "pooled_permuted_round_robin")
    assert s["implementation"]["on_nonconvergence"] == "report_never_refit"
    assert b["resampling"] == "pooled_patients_unstratified"
    assert s["auroc"]["scores"] == "pooled_out_of_fold"
    assert (b["method"], b["confidence"], b["replicates"], b["seed"], b["min_valid_fraction"]) == (
        "patient_cluster_percentile_bootstrap", bootstrap.CONFIDENCE, bootstrap.REPLICATES, bootstrap.SEED,
        bootstrap.MIN_VALID_FRACTION)                         # the §13.1 bootstrap
    assert s["cohorts"] == {"internal": "validation_select", "external": ["external_rsna", "external_mimic"],
                            "pooling": "never"}
    assert settings["selected_on"] == "none" and record["sections"] == config.section_hashes(s)


def test_mimic_crosswalk_overlay_values():
    # PI decision record 20261023-1243, sections 3-4; amendment row A7-SCI-20261023-K46; integrator Q-XW-14
    x = _overlay("mimic_crosswalk")
    crosswalk = require_module("cxr_audit.stageio.mimic_crosswalk")
    data, digest = crosswalk.read_config()                    # the module's strict reader accepts the file
    assert data == x and digest == hashlib.sha256((REPO / crosswalk.CONFIG).read_bytes()).hexdigest()
    assert (x["schema"], x["status"], x["authority"]["amendment"]) == (
        "cxr_audit.mimic_crosswalk/1", "DECIDED_NOT_ACTIVATED", "A7-SCI-20261023-K46")
    assert x["authority"]["pi_record"]["sha256"] == "cc9f315d780377dd219e4522d5fae9066f50a8c7e1dac63e0f55bd6f567d6799"
    assert (x["activation"]["real"]["path"], x["activation"]["synthetic"]["path"]) == (
        "mimic/MIMIC_CROSSWALK.json", "mimic/SYNTHETIC_CROSSWALK.json")
    assert x["activation"]["synthetic"]["satisfies_real_membership"] is False
    c2 = x["f3"]["condition_2"]                               # FINAL 3.1; the K46 row
    assert c2["eligible"] == ["HARMONIZABLE_NOT_EXACT", "HARMONIZABLE_SAME_ARITHMETIC", "HARMONIZABLE_SAME_ALGORITHM",
                              "HARMONIZABLE_VIA_IMAGENOME*", "REFERENCE_FOR_*"]
    assert c2["excluded"] == ["HARMONIZABLE_COMPARATOR", "HARMONIZABLE_WEAK", "COMPARATOR_ONLY"]
    assert x["f3"]["all_predicates_mandatory"] is True and x["f3"]["membership_decided"] is False
    assert [e["id"] for e in x["exclusions"]] == [
        "condition_2_comparator_classes", "rsna_core_laterality", "gold_silver_coalescing",
        "costophrenic_angle_blunting", "mimic_bilateral_and_zones", "imagenome_extra_sidecars",
        "radiologist_test_set", "primary_no_finding_backfill"]
    rows = {r["id"]: r for r in x["rows"]}
    assert len(rows) == 120 and all(i in rows for e in x["exclusions"] for i in e["rows"])
    statuses = [r["status"] for r in x["rows"]]
    assert {s: statuses.count(s) for s in set(statuses)} == {"MAPPED": 25, "DECIDED": 32, "NOT_A_MEMBER": 63}
    assert crosswalk.provisional_rows(x) == [] and x["questions"]["open_items"] == {}
    for rid in ("XW-R-CM-10", "XW-R-CM-11", "XW-R-CM-12"):  # C9: integrator Q-XW-13 with the FINAL section 6 routing
        assert rows[rid]["status"] == "DECIDED" and rows[rid]["decided_by"].startswith("integrator Q-XW-13")
        assert rows[rid]["orientation_condition"].startswith("fail-closed, per image:")
    assert x["conflicts"]["C9"]["status"] == "decided"
    sens = x["sensitivities"]["mimic_nofinding_negatives"]   # FINAL 4.3
    assert "configs/cohorts.yaml SHA-256 db14f2e376283cc39967c44e0532f1564857786a6bb259820bd8f7a04d1ba7fc" in sens[
        "citation_check"]                                     # stated inline: the config has no inputs block
    assert (sens["status"], sens["role"], sens["condition"]["column"], sens["condition"]["value"]) == (
        "DECIDED", "named_sensitivity_only", "No Finding", "1.0")
    assert x["state_maps"]["SM-E2C"]["no_finding_backfill"] is False        # the primary contract never backfills
    assert x["state_maps"]["SM-E2C"]["blank"] == {"state": "NOT_MENTIONED", "value": None}
    assert rows["XW-R-02"]["rule"].startswith("Target 1 -> OBSERVED 1; Target 0 -> OBSERVED 0 for both source classes")
    assert x["arithmetic"]["AR-IG-SIDE"]["CORE"] == ["airspace opacity", "consolidation", "infiltration"]   # FINAL 3.4
    assert x["arithmetic"]["AR-IG-PE"]["never_use"] == "costophrenic angle blunting"                       # FINAL 4.1
    assert x["arithmetic"]["AR-IG-ZONE"]["active"] is False                                               # FINAL 4.4
    assert all(len(h) == 64 for h in config.section_hashes(x).values())


def test_every_section_hashes_canonically(cfg):
    for name, data in cfg.items():
        hashes = config.section_hashes(data)
        assert hashes and all(len(h) == 64 for h in hashes.values()), name


def test_study_cells_seeds_hypotheses(cfg):
    s = cfg["study_v4"]
    assert [c["id"] for c in s["cells"]] == ["cnxt_grid", "cnxt_gap", "rn50_grid", "rn50_gap"]
    assert {c["id"]: c["a_dim"] for c in s["cells"]} == {"cnxt_grid": 512, "cnxt_gap": 768, "rn50_grid": 512,
                                                         "rn50_gap": 2048}
    assert s["seeds"]["finetune"] == [17, 23, 42, 101, 202] and s["seeds"]["primary_bundle"] == 17
    assert s["seeds"]["pretraining"] == {"resnet50": [17], "convnext_tiny": [17, 23, 42]}
    assert s["counts"]["total"] == 128 and s["counts"]["finetunes"] == 120
    c = s["counts"]
    assert c["grand_total"] == 138 == c["total"] + c["pretraining_sensitivity_finetunes"] + c["v3_reference_finetunes"]
    assert "hardware_bridge_fits" not in c                                # late-18-Oct PI: bridge struck
    assert [(r["id"], r["init"], r["seeds"]) for r in s["reference_cells"]] == [("rn50_gap_v3ref", "imagenet_only", [17])]
    assert s["hypotheses"]["sequence"] == ["H1", "H2"] and s["hypotheses"]["alpha"] == 0.05
    assert s["dates"] == {"submission_target": "2026-11-30", "mimic_access_cutoff": "2026-11-06",
                          "w2b_deferral_check": "2026-11-20", "special_issue_deadline": "2027-06-29"}
    assert s["deferral"]["deferrable"] == ["W2b"]                       # D55: nothing else is deferrable
    k9 = s["hypotheses"]["superiority_over_mean_cnxt_grid"]
    assert (k9["criterion"], k9["bh_family"], k9["in_fixed_sequence"]) == ("lower bound > 0", "F6", False)
    assert "superiority_over_mean_cnxt_grid" in s["hypotheses"]["bh_family_F6"]
    for path in s["base_configs"].values():
        assert (REPO / path).is_file(), path


def test_finetune_and_pretraining_values(cfg):
    f, p = cfg["finetune"], cfg["pretraining"]
    assert f["lr_selection"]["grid"] == [3.0e-5, 1.0e-4, 3.0e-4]
    assert all(isinstance(x, float) for x in f["lr_selection"]["grid"])
    assert (f["max_epochs"], f["early_stopping"]["patience"], f["early_stopping"]["min_delta"]) == (40, 8, 1.0e-4)
    assert f["effective_batch"] == 32 and f["input"]["canvas"] == 512 and f["numerics"]["tf32"] == "disabled"
    assert f["augmentation"]["flips"] == "forbidden" and f["weight_decay"] == 1.0e-4
    assert p["input"]["canvas"] == 384 and p["precision"] == "fp32_strict" and p["source"]["location"] == "workstation_only"
    assert p["data"]["uncertain_minus_one"] == "masked_U_Ignore" and len(p["data"]["observations"]) == 14
    assert p["data"]["labels"] == "train_cheXbert.csv" and p["data"]["labels"] in p["source"]["archive_files"]
    assert p["source"]["archive_dir"] == "__PIXTRA_DRIVE_ROOT_4EAC808749FA__/cxr-chexpert" and len(p["source"]["archive_files"]) == 7
    assert list(p["source"]["archive_sha256"]) == p["source"]["archive_files"]
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in p["source"]["archive_sha256"].values())
    assert p["source"]["container_dir"] == "/chexpert" and p["data"]["label_columns"] == "by_name"
    assert p["source"]["expected_counts"]["train_frontal_ap_pa"] == 191010
    assert [(r["backbone"], r["seed"]) for r in p["runs"]] == [("resnet50", 17), ("convnext_tiny", 17),
                                                               ("convnext_tiny", 23), ("convnext_tiny", 42)]
    assert (p["optimizer"], p["learning_rate"], p["weight_decay"], p["epochs"]) == ("adamw", 1.0e-4, 1.0e-4, 3)
    assert p["batch_size"]["effective"] == 64 and p["checkpoint_selection"] == "last_epoch"
    assert p["augmentation"] == f["augmentation"]
    assert p["workstation"]["slots"] == "any_hour_with_power_unless_mri_needs_gpu"   # decision 36
    ck = p["checkpointing"]
    assert (ck["every_minutes_of_training"], ck["at_epoch_end"], ck["keep_last"]) == (15, True, 2)
    assert ck["destination"].startswith("/ckpt/") and ck["resume"] == "newest_verified_else_previous"
    assert p["lock"]["marker"] == "protocol/S05_RECIPE_LOCK.json" and p["lock"]["on_hash_mismatch"] == "refuse"
    assert [r["part"] for r in p["runs"]] == ["S05a", "S05a", "S05b", "S05b"]
    assert p["monitoring"]["sanity_floor"]["final_mean_auroc_at_least"] == 0.80
    assert f["selected_lr"]["rn50_gap_v3ref"] == 1.0e-4


def test_model_weights_are_pinned(cfg):
    m = cfg["models"]["backbones"]
    v3 = yaml.safe_load((REPO / "configs" / "base_model" / "classifier.yaml").read_text(encoding="utf-8"))
    assert m["resnet50"]["sha256"] == v3["init_weights_sha256"]
    assert m["convnext_tiny"]["sha256"] == "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
    assert m["convnext_tiny"]["sha256"].startswith(m["convnext_tiny"]["file"].split("-")[1].split(".")[0])
    assert cfg["models"]["bottlenecks"]["grid"]["a_dim"] == 512


def test_cloud_values(cfg):
    c = cfg["cloud"]
    assert c["budget"]["cap_usd"] == 200.0 and c["budget"]["ledger"] == "cloud/modal_ledger.csv"   # decision 35
    assert (c["modal"]["workspace"], c["modal"]["environment"], c["modal"]["app"]) == ("radiukp", "cxr", "cxr-train")
    assert c["modal"]["gpu"] == "L40S" and c["modal"]["gpu_fallback"] == "none"
    assert c["modal"]["volumes"] == {"canvases": "cxr-canvases", "runs": "cxr-runs"}
    assert c["colab"]["ledger"] == "cloud/colab_ledger.csv" and c["colab"]["stages"] == []
    assert c["colab"]["gpu"] == "NVIDIA L4" and c["colab"]["gpu_fallback"] == "none"
    assert c["colab"]["drive_folder"] is None and c["colab"]["generative_ai_features"] == "never_invoked_use_rule"
    assert c["colab"]["budget"]["safety_factor"] == 1.5 and "S08" in c["modal"]["stages"]
    assert all(set(a["destinations"]) == {"modal"} for a in c["cpe_cxr_1"]["allowed"])
    allowlist = require_module("cxr_audit.cloud.allowlist")
    assert set(allowlist.DESTINATIONS) == {"modal"}
    assert c["cpe_cxr_1"]["chexpert_data_local_only"] is True and "chexpert" in c["cpe_cxr_1"]["never_leave_workstation"]
    assert c["budget"]["credits_only"] is True and c["budget"]["spend_limit_usd"] == 0.0


def test_audits_values(cfg):
    a = cfg["audits"]
    assert a["decision_span"]["n_subspaces"] == 1000
    assert a["controls"]["permuted_b_transition"]["permutations"] == 200
    assert a["controls"]["permuted_label_rules"]["permutations"] == 200
    assert a["attribution"]["nulls"] == ["centre", "uniform"] and a["etm"]["status"] == "required"


def test_rules_config_matches_the_learner_defaults(cfg):
    pr = require_module("cxr_audit.semtra.production_rules")
    assert pr.RulePolicy.from_config(cfg["rules"]) == pr.RulePolicy()
    assert cfg["rules"]["tautology_exclusions"]["Y_pcgr_core"] == list(pr.TAUTOLOGY_EXCLUSIONS["Y_pcgr_core"])


def test_gates_config_matches_the_enforced_policy(cfg):
    gating = require_module("cxr_audit.provenance.gating")
    g = cfg["gates"]
    assert [f["marker"] for f in g["freezes"]] == list(gating.MARKER_CHAIN)
    assert g["partition_access"] == {p: dict(roles) for p, roles in gating.POLICY.items()}


def test_modal_app_is_syntactically_valid_and_never_imported():
    source = (REPO / "src" / "cxr_audit" / "cloud" / "modal_app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {"qualify", "finetune", "main"} <= functions
    assert "PINNED_GPU = \"L40S\"" in source


def test_a7_config_corrections_are_explicit(cfg):
    assert cfg["audits"]["decision_span"]["null_seed"] == 20260924
    assert yaml.safe_load((REPO / "configs/etm.yaml").read_text())["status"] == "required"
    rules = cfg["rules"]
    assert rules["candidate_ladder"]["max_candidates_per_class"] == 50
    assert rules["eligibility"] == {"min_consequent_class_support_train_anchors": 20,
                                    "max_post_discretization_object_disagreement": 0.10}
    assert rules["near_miss"]["changes_decision_or_route"] is False
    assert cfg["cloud"]["colab"]["allowed_work"] == []
