"""Pure candidate-head diagnostics; never a frozen-file or acceptance publisher.

The caller supplies captured training artifacts. A taxonomy document hash binds
bytes, not their scientific interpretation or the original annotation release.
The real stage readers therefore keep their unconditional admission holds.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from cxr_audit.data.head_support import verify_training_head_support
from cxr_audit.data.taxonomy_table import (
    FORMAT,
    TaxonomyTableError,
    parse_category_table,
)
from cxr_audit.provenance.acceptance_components import _json
from cxr_audit.provenance.hashing import is_sha256, sha256_bytes, sha256_json
from cxr_audit.stageio.contract import REGISTRY_HASH_ENCODING
from cxr_audit.stageio.fitting import category_mapping

SCHEMA = "cxr_audit.head_candidate_inventory/1"
RELATIONSHIP_SCHEMA = "cxr_audit.s01_category_finding_relationship/1"


class HeadCandidateError(PermissionError):
    """Candidate metadata is malformed; no final artifact may be produced."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise HeadCandidateError(message)


def _relationship(raw: bytes, manifest_sha: str, taxonomy_raw: bytes | None) -> dict[str, Any]:
    doc = _json(raw)
    fields = {"schema", "source_s01_manifest_sha256", "taxonomy_source_sha256",
              "taxonomy_release", "taxonomy_version", "category_finding_labels"}
    parsed_table = isinstance(doc, dict) and doc.get("schema") == "cxr_audit.s01_category_finding_relationship/2"
    if parsed_table:
        fields = fields | {"taxonomy_format"}
    _require(isinstance(doc, dict) and set(doc) == fields
             and doc["schema"] in {RELATIONSHIP_SCHEMA, "cxr_audit.s01_category_finding_relationship/2"},
             "Category relationship fields or schema differ")
    _require(doc["source_s01_manifest_sha256"] == manifest_sha,
             "Category relationship names another S01 manifest")
    _require(isinstance(taxonomy_raw, bytes) and is_sha256(doc["taxonomy_source_sha256"])
             and doc["taxonomy_source_sha256"] == sha256_bytes(taxonomy_raw),
             "Category relationship taxonomy bytes are absent or hash-mismatched")
    _require(all(isinstance(doc[k], str) and doc[k].strip() for k in ("taxonomy_release", "taxonomy_version")),
             "Category relationship release/version provenance is absent")
    table = doc["category_finding_labels"]
    _require(isinstance(table, dict) and bool(table), "Category relationship has no exact-label table")
    for category, labels in table.items():
        _require(isinstance(category, str) and bool(category) and isinstance(labels, list) and bool(labels)
                 and all(isinstance(x, str) and bool(x) for x in labels) and len(set(labels)) == len(labels),
                 "Category relationship has an invalid category or repeated/empty finding labels")
    if parsed_table:
        _require(doc["taxonomy_format"] == FORMAT, "Unsupported captured taxonomy format")
        try:
            parsed = parse_category_table(taxonomy_raw)
        except TaxonomyTableError as exc:
            raise HeadCandidateError("Captured taxonomy table cannot be decoded faithfully") from exc
        _require(table == parsed, "Declared category membership differs from complete captured table")
    return doc


def build_head_candidate_inventory(*, manifest_raw: bytes, records: list[dict[str, Any]], labels,
                                   expected_policy: dict[str, Any], registry,
                                   relationship_raw: bytes | None = None,
                                   taxonomy_raw: bytes | None = None) -> dict[str, Any]:
    """Recompute source-ledger support and preserve every selected head and label.

    This pure kernel writes nothing. It does not authenticate original sources,
    derive a relationship from a PDF/hash/category name/co-occurrence, resolve QC,
    or grant frozen-head status even when every declared mapping resolves.
    """
    _require(isinstance(manifest_raw, bytes), "Captured S01 manifest bytes are required")
    source = _json(manifest_raw)
    _require(isinstance(source, dict) and source.get("stage") == "S01" and source.get("scope") == "train_only"
             and source.get("status") == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE",
             "Head inventory requires an unpromoted training-only S01 candidate")
    _require(source.get("registry_sha256") == registry.sha256
             and source.get("registry_hash_encoding") == REGISTRY_HASH_ENCODING,
             "Head inventory registry differs from the S01 consumed registry")
    support = verify_training_head_support(source, records, labels, expected_policy=expected_policy)
    source_sha = sha256_bytes(manifest_raw)
    _require(relationship_raw is None or isinstance(relationship_raw, bytes), "Relationship must be captured bytes")
    _require(relationship_raw is not None or taxonomy_raw is None, "Taxonomy bytes require a relationship document")
    relationship = _relationship(relationship_raw, source_sha, taxonomy_raw) if relationship_raw is not None else None
    table = relationship["category_finding_labels"] if relationship is not None else {}
    diagnostics = [{"code": code} for code in
                   ("ORIGINAL_SOURCE_AUTHENTICATION_PENDING", "MANUAL_QC_PENDING", "FINAL_ACCEPTANCE_PENDING")]
    if relationship is not None and relationship["schema"].endswith("/2"):
        diagnostics.append({"code": "CAPTURED_PAPER_TABLE_MEMBERSHIP_MATCHES_NOT_RELEASE_AUTHENTICATED"})
    if relationship is not None:
        diagnostics.append({"code": "CATEGORY_RELATIONSHIP_INTERPRETATION_UNAUTHENTICATED"})
    # Inspect the complete declared table, including categories not selected as
    # heads. An overlap is evidence to resolve against the original taxonomy,
    # never permission to discard a label or assume categories are disjoint.
    label_categories: dict[str, list[str]] = {}
    for category, exact_labels in table.items():
        for finding in exact_labels:
            label_categories.setdefault(finding, []).append(category)
    overlaps = [{"finding_label": finding, "categories": sorted(categories)}
                for finding, categories in sorted(label_categories.items()) if len(categories) > 1]
    for overlap in overlaps:
        diagnostics.append({"code": "FINDING_LABEL_IN_MULTIPLE_CATEGORIES", **deepcopy(overlap)})
    heads = deepcopy(source["head_definitions"])
    for head in heads:
        if head["kind"] == "core":
            head["positive_train_studies"] = support["core_observed_positive_studies"]
            continue
        category = head["source_category"]
        exact = table.get(category)
        head["source_finding_labels"] = deepcopy(exact)
        head["category_mapping"] = None
        if exact is None:
            diagnostics.append({"code": "MISSING_EXACT_CATEGORY_RELATIONSHIP", "head": head["id"]})
            continue
        mapping = category_mapping(registry, exact)
        head["category_mapping"] = mapping
        for finding in mapping["unmapped_labels"]:
            diagnostics.append({"code": "UNMAPPED_EXACT_FINDING_LABEL", "head": head["id"], "finding_label": finding})
    return {"schema": SCHEMA, "heads_status": "CANDIDATE_NOT_FROZEN",
            "source_s01_manifest_sha256": source_sha,
            "relationship_sha256": sha256_bytes(relationship_raw) if relationship_raw is not None else None,
            "taxonomy_source_sha256": relationship["taxonomy_source_sha256"] if relationship is not None else None,
            "registry_sha256": registry.sha256, "registry_hash_encoding": REGISTRY_HASH_ENCODING,
            "head_selection_policy": deepcopy(expected_policy), "head_selection_policy_sha256": sha256_json(expected_policy),
            "head_order": list(source["head_order"]), "head_definitions": heads, "support_recomputed": support,
            "category_relationship_overlaps": overlaps,
            "diagnostics": diagnostics, "original_source_authenticated": False, "relationship_authenticated": False,
            "manual_qc_accepted": False, "final_acceptance_verified": False, "frozen_head_file_written": False,
            "analysis_eligible": False, "upload_authorized": False}
