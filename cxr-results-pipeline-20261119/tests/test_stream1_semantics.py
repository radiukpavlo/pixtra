"""Contract edge cases beyond the inherited synthetic controls."""
import pytest

from cxr_audit.semantics.build_b import REGISTRY_NAMES, extract, synthetic_record


def test_inventory_absence_does_not_backfill_semantic_negatives():
    row, provenance, label = extract(synthetic_record())
    assert label["value"] == 0  # complete positive inventory defines the study endpoint
    assert row["opacity_core__value"] is None
    assert row["opacity_core__state"] == "NOT_MENTIONED"
    assert row["box_union_fraction__value"] == 0
    assert len(row) == 248
    assert set(REGISTRY_NAMES).issubset(provenance)


def test_incomplete_inventory_cannot_produce_zero_extent():
    record = synthetic_record()
    record["inventory_complete"] = False
    row, _, label = extract(record)
    assert label["value"] is None
    assert row["box_union_fraction__value"] is None
    assert row["box_union_fraction__state"] == "UNCERTAIN"


def test_normal_category_with_positive_assertion_conflicts():
    row, _, label = extract(synthetic_record(negative_category=True, core_positive_unboxed=True))
    assert row["opacity_core__state"] == "CONFLICT"
    assert label["value"] is None


def test_qc_failure_masks_every_supported_cell_and_label():
    record = synthetic_record(negative_category=True)
    record["meta"]["qc_nonconstant"] = False
    row, _, label = extract(record)
    assert label["state"] == "QC_BLOCKED" and label["value"] is None
    for name in REGISTRY_NAMES:
        assert row[f"{name}__value"] is None
        assert row[f"{name}__state"] in {"QC_BLOCKED", "UNSUPPORTED"}


def test_alternative_boxes_cannot_enter_primary_geometry():
    record = synthetic_record(core_positive_unboxed=True)
    record["findings"][0]["box_set"] = "extra"
    with pytest.raises(ValueError, match="official"):
        extract(record)
