"""Leakage firewall (Section 15.2 item 11; Section 12.3)."""
from __future__ import annotations

import csv

import pytest
from conftest import require_module


def test_patient_disjointness_rejects_shared_patient():
    splits = require_module("cxr_audit.data.splits")
    with pytest.raises(splits.LeakageError):
        splits.assert_patient_disjoint({"p1": "train", "p2": "test"}, {"p1": "test"})


def test_validation_subrole_hash_is_deterministic():
    splits = require_module("cxr_audit.data.splits")
    patients = {"padchest_gr/p1": "positive", "padchest_gr/p2": "positive", "padchest_gr/p3": "negative"}
    a = splits.assign_validation_subroles(patients, salt="validation-v3|")
    b = splits.assign_validation_subroles(patients, salt="validation-v3|")
    assert a == b
    assert set(a.values()) <= {"validation_select", "validation_gate"}
    assert a["padchest_gr/p3"] == "validation_select"  # singleton stratum goes to select


def test_external_extraction_requires_frozen_flag(tmp_path):
    extract = require_module("cxr_audit.extract.latents")
    with pytest.raises(extract.FrozenFlagMissing):
        extract.extract_external(cohort="rsna", checkpoint_dir=tmp_path)


def test_mimic_patient_sample_is_label_blind_and_deterministic():
    mimic = require_module("cxr_audit.data.mimic")
    ids = [f"mimic:{i}" for i in range(50)]
    a = mimic.select_patients(ids, n=10, salt="cxr-trans-audit-mimic-v1|")
    b = mimic.select_patients(ids, n=10, salt="cxr-trans-audit-mimic-v1|")
    assert a == b and len(a) == 10
    # signature must not accept labels
    import inspect

    assert "label" not in inspect.signature(mimic.select_patients).parameters


# The §12.3 evaluation-only shift diagnostic carve-out (PI decision K49 5.1; A7-CFG-20261023-K49): the two registry
# objects below may fit cohort membership on external latents, each on its own external cohort, and nothing else may.
SHIFT_DIAGNOSTIC_CARVE_OUT = {
    "shift_audit_two_sample_classifier_external_mimic_per_cell_v4": "external_mimic",
    "shift_audit_two_sample_classifier_external_rsna_per_cell_v4": "external_rsna",
}
EXTERNAL_PARTITIONS = ("external_rsna", "external_mimic", "mimic_mscxr_selected_positive")


def test_shift_diagnostic_carve_out_is_the_only_fit_on_external_partitions(repo_root):
    """The carve-out never exempts encoder, mapper, detector, rule or threshold fitting: only the two named shift
    rows name an external partition in ``fitted_on``, they point to the shift module and select nothing, and each
    names one external cohort only (never pooled)."""
    shift = require_module("cxr_audit.audits.shift")
    with (repo_root / "registry" / "estimator_partition_registry.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    external = {r["object"]: r for r in rows if any(p in r["fitted_on"] for p in EXTERNAL_PARTITIONS)}
    assert set(external) == set(SHIFT_DIAGNOSTIC_CARVE_OUT) == set(shift.REGISTRY_OBJECTS.values())
    for name, row in external.items():
        cohort = SHIFT_DIAGNOSTIC_CARVE_OUT[name]
        assert shift.REGISTRY_OBJECTS[cohort] == name
        assert row["code_path"] == "src/cxr_audit/audits/shift.py" and row["selected_on"] == "none"
        assert [p for p in EXTERNAL_PARTITIONS if p in row["fitted_on"]] == [cohort]
    protected = ("encoder", "predictor", "trunk", "transition", "mapper", "scaler", "pca", "detector", "rule",
                 "threshold", "cut", "calibrat", "temperature", "ridge", "wedd", "granule")
    for row in rows:
        if any(word in row["object"].lower() for word in protected):
            assert not any(p in row["fitted_on"] for p in EXTERNAL_PARTITIONS), row["object"]
