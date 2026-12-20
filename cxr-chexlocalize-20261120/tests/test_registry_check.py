"""Registry integrity (Section 15.2 item 14). These tests run against the delivered files."""
from __future__ import annotations

import collections
import csv
import pathlib

EXPECTED_FEATURES = 75
EXPECTED_METADATA = 23
EXPECTED_COLUMNS = 248
REQUIRED_FIELDS = [
    "name", "family", "meaning", "dtype", "unit", "domain", "evidence_sources", "algorithm_id",
    "source_requirement", "target_transform", "discretization", "transition_role", "rule_role",
    "primary_family", "key_secondary", "harmonization", "dependencies", "standard_ref", "notes",
]


def test_counts_match_specification(registry):
    features = registry["features"]
    assert len(features) == EXPECTED_FEATURES == registry["counts"]["features"]
    assert len(registry["metadata_columns"]) == EXPECTED_METADATA == registry["counts"]["metadata_context_columns"]
    assert EXPECTED_METADATA + 3 * EXPECTED_FEATURES == EXPECTED_COLUMNS == registry["counts"]["total_typed_B_columns"]


def test_feature_names_unique_and_snake_case(registry):
    names = [f["name"] for f in registry["features"]]
    dupes = [n for n, c in collections.Counter(names).items() if c > 1]
    assert not dupes, dupes
    assert all(n == n.lower() and " " not in n for n in names)


def test_every_feature_has_required_fields(registry):
    missing = {f["name"]: [k for k in REQUIRED_FIELDS if k not in f] for f in registry["features"]}
    missing = {k: v for k, v in missing.items() if v}
    assert not missing, missing


def test_primary_and_secondary_sets_resolve(registry):
    names = {f["name"] for f in registry["features"]}
    for group in ("primary_target_set", "key_secondary_targets", "primary_rulebook_antecedent_candidates"):
        unknown = [n for n in registry[group] if n not in names]
        assert not unknown, (group, unknown)
    assigned = {f["name"] for f in registry["features"] if f.get("primary_family")}
    assert assigned == set(registry["primary_target_set"])
    family_members = {n for members in registry["primary_families"].values() for n in members}
    assert family_members == set(registry["primary_target_set"])
    assert {f["name"] for f in registry["features"] if f.get("key_secondary")} == set(registry["key_secondary_targets"])


def test_centroids_never_rule_antecedents(registry):
    for f in registry["features"]:
        if f["name"].startswith("box_centroid"):
            assert f["rule_role"] == "reconstruction_and_etm_only"
            assert f["name"] not in registry["primary_rulebook_antecedent_candidates"]


def test_reserved_columns_are_excluded_everywhere(registry):
    reserved = [f for f in registry["features"] if f["family"] == "reserved_unsupported"]
    assert len(reserved) == 2
    for f in reserved:
        assert f["transition_role"] == "excluded" and f["rule_role"] == "excluded"


def test_mask_tier_is_secondary_and_mask_free_primary(registry):
    for f in registry["features"]:
        if f["family"] == "mask_geometry":
            assert f["transition_role"] == "candidate_secondary"
            assert f.get("primary_family") is None
            assert f["name"] not in registry["primary_rulebook_antecedent_candidates"]


def test_states_and_tiers_declared(registry):
    assert set(registry["states"]) == {
        "OBSERVED", "UNCERTAIN", "NOT_MENTIONED", "UNSUPPORTED", "NOT_LOCALIZABLE",
        "NOT_APPLICABLE", "QC_BLOCKED", "CONFLICT",
    }
    tiers = set(registry["evidence_tiers"])
    for f in registry["features"]:
        for cohort, value in f["evidence_sources"].items():
            if value != "UNSUPPORTED":
                assert set(value) <= tiers, (f["name"], cohort, value)


def test_reason_codes_cover_all_routes(reason_codes):
    abstention_routes = set(reason_codes["routes"]) - {"EXACT_ACCEPT"}  # accepted outputs carry no reason code
    coded_routes = {c["route"] for c in reason_codes["codes"] if c["route"]}
    assert coded_routes == abstention_routes
    assert len({c["code"] for c in reason_codes["codes"]}) == len(reason_codes["codes"])


def test_estimator_partition_registry_has_no_forbidden_fitting(repo_root: pathlib.Path):
    path = repo_root / "registry" / "estimator_partition_registry.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    forbidden = {"test", "validation_gate", "external_rsna", "external_mimic", "mimic_mscxr_selected_positive"}
    for row in rows:
        fitted = {p.strip() for p in row["fitted_on"].split(";")}
        selected = {p.strip() for p in row["selected_on"].split(";")}
        # validation_gate may appear as the one-time rule gate but never as a fitting or selection partition
        assert not (fitted & (forbidden - {"validation_gate"})), row["object"]
        assert not (selected & forbidden), row["object"]


def test_k49_rows_are_complete(repo_root: pathlib.Path):
    """PI decisions of 23 October 2026 (K49): six appended rows, every value filled, no PENDING_PI left."""
    with (repo_root / "registry" / "estimator_partition_registry.csv").open(encoding="utf-8", newline="") as fh:
        header, *body = list(csv.reader(fh))
    assert len(header) == 7 and all(len(r) == 7 for r in body)
    assert not any("PENDING_PI" in cell for r in body for cell in r)
    rows = {r[0]: dict(zip(header, r)) for r in body}
    assert len(rows) == len(body)
    k49 = ["mimic_patient_sample_manifest_2000_v4", "mscxr_category_whitelist_v4",
           "mimic_mscxr_selected_positive_stratum_manifest_v4", "mscxr_matched_box_recall_matching_v4",
           "shift_audit_two_sample_classifier_external_mimic_per_cell_v4",
           "shift_audit_two_sample_classifier_external_rsna_per_cell_v4"]
    assert list(rows)[-7:-1] == k49                 # the K43 Q17 row follows them (test_k43_full_train_mapper_row)
    assert all(rows[o]["selected_on"] == "none" for o in k49)
    paths = {"mimic_patient_sample_manifest_2000_v4": "scripts/data/mimic_sample.py",     # integrator Q3 and Q6
             "mimic_mscxr_selected_positive_stratum_manifest_v4": "src/cxr_audit/data/mimic.py",
             "mscxr_matched_box_recall_matching_v4": "configs/v4/mscxr_localization.yaml",
             "shift_audit_two_sample_classifier_external_mimic_per_cell_v4": "src/cxr_audit/audits/shift.py",
             "shift_audit_two_sample_classifier_external_rsna_per_cell_v4": "src/cxr_audit/audits/shift.py"}
    for o, path in paths.items():
        assert rows[o]["code_path"] == path and (repo_root / path).is_file(), o


def test_k43_full_train_mapper_row(repo_root: pathlib.Path):
    """PI decision Q17 (record 20261023-1343): one appended row for the frozen full-train mapper, fitted on train,
    selected on train inner folds and evaluated on test; and the editorial code_path correction of the
    hyperparameter row (integrator review of a332837), whose train-only selection and evaluation are unchanged."""
    with (repo_root / "registry" / "estimator_partition_registry.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    last, hyper = rows[-1], next(r for r in rows if r["object"] == "nonlinear_mapper_hyperparameters")
    assert last["object"] == "nonlinear_full_train_mapper_frozen_test_v4"
    assert last["fitted_on"].startswith("train(") and last["selected_on"].startswith("train inner folds(")
    assert "no test loss is ever read during selection" in last["selected_on"]
    assert last["evaluated_on"].startswith("test(") and "test" not in last["forbidden_partitions"].split(";")
    assert set(last["forbidden_partitions"].split(";")) == {"validation_select", "validation_gate", "external_rsna",
                                                            "external_mimic", "mimic_mscxr_selected_positive"}
    for row in (last, hyper):
        assert row["code_path"] == "src/cxr_audit/transition/nonlinear.py"
        assert (repo_root / row["code_path"]).is_file() and row["hash"] == ""
    assert (hyper["fitted_on"], hyper["selected_on"], hyper["evaluated_on"]) == (
        "train outer folds", "train inner folds", "train outer held-out folds")
    assert "test" in hyper["forbidden_partitions"].split(";")
