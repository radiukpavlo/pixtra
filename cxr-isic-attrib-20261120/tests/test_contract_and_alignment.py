"""Construction contract, row alignment, states and no-fabrication (Section 15.2 items 3, 15; Section 7.4-7.7)."""
from __future__ import annotations

import pytest
from conftest import require_module


@pytest.fixture
def contract():
    return require_module("cxr_audit.semantics.build_b")


def test_self_test_passes(contract):
    contract.self_test()


def test_resolve_assertion_state_logic(contract):
    present = {"finding_id": "f1", "assertion": "present", "evidence_tier": "E2_REPORT_REVIEWED"}
    absent = {"finding_id": "f2", "assertion": "absent", "evidence_tier": "E2L_REPORT_LLM"}
    uncertain = {"finding_id": "f3", "assertion": "uncertain", "evidence_tier": "E2_REPORT_REVIEWED"}
    assert contract.resolve_assertion([])[1] == "NOT_MENTIONED"
    assert contract.resolve_assertion([present, absent])[1] == "CONFLICT"
    assert contract.resolve_assertion([uncertain])[1] == "UNCERTAIN"
    value, state, tier, _ = contract.resolve_assertion([absent])
    assert value is False and state == "OBSERVED" and tier == "E2L_REPORT_LLM"


def test_normal_study_negatives_use_e2n_tier(contract):
    record = contract.synthetic_record(negative_category=True)
    row, _provenance, label = contract.extract(record)
    assert label["value"] == 0
    assert row["pleural_effusion__value"] is False
    assert row["pleural_effusion__evidence"] == "E2N_NORMAL_STUDY"


def test_unboxed_positive_is_not_localizable(contract):
    record = contract.synthetic_record(core_positive_unboxed=True)
    row, _, label = contract.extract(record)
    assert label["value"] == 1
    assert row["box_union_fraction__value"] is None
    assert row["box_union_fraction__state"] == "NOT_LOCALIZABLE"


def test_conflicting_core_assertions_mask_the_label(contract):
    record = contract.synthetic_record(core_conflict=True)
    row, _, label = contract.extract(record)
    assert row["opacity_core__state"] == "CONFLICT" and label["value"] is None


def test_value_null_unless_observed(contract):
    record = contract.synthetic_record(core_positive_unboxed=True)
    row, _, _ = contract.extract(record)
    for name in contract.REGISTRY_NAMES:
        if row[f"{name}__state"] != "OBSERVED":
            assert row[f"{name}__value"] is None, name


def test_row_alignment_rejects_permutation_and_duplicates():
    align = require_module("cxr_audit.provenance")
    ids_a = ["padchest_gr:1", "padchest_gr:2", "padchest_gr:3"]
    with pytest.raises(align.AlignmentError):
        align.assert_aligned(ids_a, list(reversed(ids_a)))
    with pytest.raises(align.AlignmentError):
        align.assert_aligned(ids_a, ids_a[:-1] + [ids_a[0]])
    with pytest.raises(align.AlignmentError):
        align.assert_aligned(ids_a, ids_a[:-1])


def test_schema_only_mode_writes_no_data_bearing_artifact(tmp_path, contract):
    contract.write_schemas(tmp_path)
    produced = {p.name for p in tmp_path.iterdir()}
    assert not any(name.endswith(".parquet") for name in produced)
    assert "artifact_status.json" in produced


def test_blocked_mode_status(tmp_path):
    status = require_module("cxr_audit.provenance")
    status.write_blocked(tmp_path, reason="BLOCKED_DATA_ACCESS", resources=["padchest_gr"])
    assert (tmp_path / "artifact_status.json").exists()
    assert not list(tmp_path.glob("B_*.parquet"))
