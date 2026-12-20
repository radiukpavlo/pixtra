"""Candidate inventories preserve every selected head; declared relationships grant no admission."""
import copy
import json

import pytest
import test_stream1_head_support as head_tests

from cxr_audit.data.head_candidates import (
    HeadCandidateError,
    build_head_candidate_inventory,
)
from cxr_audit.data.head_support import HeadSupportError
from cxr_audit.provenance.hashing import sha256_bytes
from cxr_audit.stageio.contract import load_registry

release_fixture = head_tests.release_fixture
selected = head_tests.selected


def build(data, relationship=None, taxonomy=None):
    return build_head_candidate_inventory(manifest_raw=json.dumps(data["manifest"]).encode(),
                                          records=data["records"], labels=data["labels"], expected_policy=data["policy"],
                                          registry=load_registry(), relationship_raw=relationship, taxonomy_raw=taxonomy)


def relation(data, labels):
    taxonomy = b"synthetic declared taxonomy document; no annotation authentication"
    doc = {"schema": "cxr_audit.s01_category_finding_relationship/1",
           "source_s01_manifest_sha256": sha256_bytes(json.dumps(data["manifest"]).encode()),
           "taxonomy_source_sha256": sha256_bytes(taxonomy), "taxonomy_release": "synthetic", "taxonomy_version": "1",
           "category_finding_labels": {"Consolidation": labels}}
    return json.dumps(doc).encode(), taxonomy


def test_missing_relationship_preserves_all_selected_heads(selected):
    before = copy.deepcopy(selected["manifest"])
    out = build(selected)
    assert out["head_order"] == selected["manifest"]["head_order"]
    assert len(out["head_definitions"]) == len(out["head_order"]) == 2
    assert out["head_definitions"][1]["positive_train_studies"] == 1
    assert {x["code"] for x in out["diagnostics"]} >= {"MISSING_EXACT_CATEGORY_RELATIONSHIP"}
    assert selected["manifest"] == before
    assert out["heads_status"] == "CANDIDATE_NOT_FROZEN"
    assert not any(out[k] for k in ("original_source_authenticated", "relationship_authenticated", "manual_qc_accepted",
                                   "final_acceptance_verified", "frozen_head_file_written", "analysis_eligible", "upload_authorized"))


def test_partial_mapping_keeps_unmapped_exact_label(selected):
    raw, taxonomy = relation(selected, ["consolidation", "Synthetic UNMAPPED finding"])
    out = build(selected, raw, taxonomy)
    head = out["head_definitions"][1]
    assert head["source_finding_labels"] == ["consolidation", "Synthetic UNMAPPED finding"]
    assert "Synthetic UNMAPPED finding" in head["category_mapping"]["unmapped_labels"]
    assert any(x["code"] == "UNMAPPED_EXACT_FINDING_LABEL" for x in out["diagnostics"])
    assert any(x["code"] == "CATEGORY_RELATIONSHIP_INTERPRETATION_UNAUTHENTICATED" for x in out["diagnostics"])
    assert not out["relationship_authenticated"]


@pytest.mark.parametrize("mutation", ["manifest", "taxonomy", "duplicate_label", "version", "extra", "case"])
def test_relationship_provenance_and_exact_strings(selected, mutation):
    raw, taxonomy = relation(selected, ["consolidation"])
    doc = json.loads(raw)
    if mutation == "manifest": doc["source_s01_manifest_sha256"] = "0" * 64
    elif mutation == "taxonomy": taxonomy += b"changed"
    elif mutation == "duplicate_label": doc["category_finding_labels"]["Consolidation"] *= 2
    elif mutation == "version": doc["taxonomy_version"] = ""
    elif mutation == "extra": doc["accepted"] = True
    else:
        doc["category_finding_labels"] = {"consolidation": ["consolidation"]}
        out = build(selected, json.dumps(doc).encode(), taxonomy)
        assert any(x["code"] == "MISSING_EXACT_CATEGORY_RELATIONSHIP" for x in out["diagnostics"])
        return
    with pytest.raises(HeadCandidateError): build(selected, json.dumps(doc).encode(), taxonomy)


def test_source_support_cannot_be_reselected_or_promoted(selected):
    selected["manifest"]["auxiliary_head_counts"]["Y_aux_consolidation"] = 0
    with pytest.raises(HeadSupportError): build(selected)


def test_resolved_declared_mapping_still_withholds_frozen_file(selected):
    raw, taxonomy = relation(selected, ["consolidation"])
    out = build(selected, raw, taxonomy)
    assert out["head_definitions"][1]["category_mapping"]["unmapped_labels"] == []
    assert out["head_definitions"][0]["positive_train_studies"] == 1
    assert not out["frozen_head_file_written"] and not out["analysis_eligible"]


@pytest.mark.parametrize("reverse_categories", [False, True])
def test_complete_relationship_overlap_inventory_preserves_heads_and_labels(selected, reverse_categories):
    raw, taxonomy = relation(selected, ["consolidation", "Unmapped Shared"])
    doc = json.loads(raw)
    entries = [("Consolidation", ["consolidation", "Unmapped Shared"]),
               ("Unselected Category", ["Unmapped Shared", "consolidation"]),
               ("Third Category", ["Unmapped Shared"])]
    doc["category_finding_labels"] = dict(reversed(entries) if reverse_categories else entries)
    before = copy.deepcopy(doc)
    out = build(selected, json.dumps(doc).encode(), taxonomy)
    expected = [{"finding_label": "Unmapped Shared",
                 "categories": ["Consolidation", "Third Category", "Unselected Category"]},
                {"finding_label": "consolidation", "categories": ["Consolidation", "Unselected Category"]}]
    assert out["category_relationship_overlaps"] == expected
    assert [x for x in out["diagnostics"] if x["code"] == "FINDING_LABEL_IN_MULTIPLE_CATEGORIES"] == [
        {"code": "FINDING_LABEL_IN_MULTIPLE_CATEGORIES", **x} for x in expected]
    assert out["head_order"] == selected["manifest"]["head_order"]
    assert out["head_definitions"][1]["source_finding_labels"] == ["consolidation", "Unmapped Shared"]
    assert doc == before
    assert not out["relationship_authenticated"] and not out["frozen_head_file_written"]


def test_overlap_inventory_keeps_case_distinct_and_missing_table_empty(selected):
    assert build(selected)["category_relationship_overlaps"] == []
    raw, taxonomy = relation(selected, ["consolidation"])
    doc = json.loads(raw)
    doc["category_finding_labels"]["Other"] = ["Consolidation"]
    out = build(selected, json.dumps(doc).encode(), taxonomy)
    assert out["category_relationship_overlaps"] == []
    assert not any(x["code"] == "FINDING_LABEL_IN_MULTIPLE_CATEGORIES" for x in out["diagnostics"])
