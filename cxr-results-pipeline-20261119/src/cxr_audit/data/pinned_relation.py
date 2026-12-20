"""Pinned public taxonomy composition; every original-source admission stays pending."""
from __future__ import annotations

import json
from copy import deepcopy

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from cxr_audit.config import repo_root
from cxr_audit.data.head_candidates import build_head_candidate_inventory
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.data.taxonomy_table import FORMAT, parse_category_table
from cxr_audit.provenance.acceptance_components import _json
from cxr_audit.stageio.contract import load_registry

ROOT = "contracts/source_taxonomy/padchest_gr/arxiv_2411.05085v1"
PINS = {
    'ATTRIBUTION.md': 'fd7eb9f0448c33779e5c9d8b408d86eb4e763a0d59c0f151e6bd8879f9dbb475',
    'Table_A1.html': 'f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58',
    'binding.json': '6b3498a0409f041f509dc2182e98af38c5e7fe136bf29c1d84a7cedc8bf6a5b3',
    'expected_memberships.json': '41f8b0fea80698222660788fa4832fdbcf3bd697161d5072bc9baadfaa8973d5',
}


def _require(ok):
    if not ok:
        raise BindingError("Pinned taxonomy relation has inconsistent captured inputs")


def load_normative(snapshot):
    """Require fixed full excerpt, independent membership constant and decoder bytes."""
    root = repo_root()
    raw = {name: snapshot.capture(root / ROOT / name, digest=digest, decode=True)
           for name, digest in PINS.items()}
    binding = _json(raw["binding.json"])
    _require(binding["normative_version"] == "arXiv:2411.05085v1 Table A.1"
             and binding["decoder"]["format"] == FORMAT)
    snapshot.capture(root / binding["decoder"]["module"], digest=binding["decoder"]["sha256"])
    table = parse_category_table(raw["Table_A1.html"])
    expected = _json(raw["expected_memberships.json"])
    positive = {x["source_category"]: x["finding_labels"] for x in expected["positive_categories"]}
    _require(len(raw["Table_A1.html"]) == 44853 and len(positive) == 24
             and sum(map(len, positive.values())) == 83
             and table == {**positive, "Negative": ["N/A"]}
             and list(table) == ["Negative", *positive]
             and expected["normal_category"] == {"source_category": "Negative", "finding_labels": None,
                                               "not_applicable_literal": "N/A"})
    return binding, positive, raw["Table_A1.html"]


def relate_pairs(joined, table, heads):
    """Keep exact source pairs and mark every affected selected category unresolved."""
    selected = {h["source_category"]: h["id"] for h in heads if h["kind"] != "core"}
    reasons = {category: [] for category in selected}
    diagnostics, label_groups, unattributable = [], {}, []
    for group, labels in table.items():
        for label in labels:
            label_groups.setdefault(label, []).append(group)

    def add(code, groups, **details):
        item = {"code": code, **details}
        diagnostics.append(item)
        for group in groups:
            if group in reasons:
                reasons[group].append(deepcopy(item))

    for label, groups in label_groups.items():
        if len(groups) > 1:
            add("FINDING_LABEL_IN_MULTIPLE_CATEGORIES", groups, finding_label=label,
                normative_groups=groups)
    for pair in joined["direct_source_pairs"]:
        group, label, count = pair["source_category"], pair["finding_label"], pair["rows"]
        groups = label_groups.get(label, [])
        if not groups:
            add("SOURCE_FINDING_OUTSIDE_NORMATIVE_MAP", [group], source_group=group,
                finding_label=label, count=count)
        if group not in table:
            add("SOURCE_GROUP_OUTSIDE_NORMATIVE_MAP", [group, *groups], source_group=group,
                finding_label=label, count=count)
        for normative in groups:
            if normative != group:
                add("SOURCE_NORMATIVE_GROUP_CONFLICT", [group, normative], source_group=group,
                    normative_group=normative, finding_label=label, count=count)
    direct = {(p["source_category"], p["finding_label"]): p["rows"] for p in joined["direct_source_pairs"]}
    for pair in joined["all_source_pairs"]:
        group, label = pair["source_category"], pair["finding_label"]
        remainder = pair["rows"] - direct.get((group, label), 0)
        if remainder:
            if not group and label not in label_groups:
                unattributable.append({"code": "UNATTRIBUTABLE_MASTER_PAIR", "count": remainder})
            add("SOURCE_PAIR_NOT_UNIQUELY_POSITIVE", [group, *label_groups.get(label, [])],
                source_group=group, finding_label=label, count=remainder)
    for item in joined["unassigned_positive_labels"]:
        if item["finding_label"] not in label_groups:
            unattributable.append({"code": "UNATTRIBUTABLE_JSON_POSITIVE_TOKEN", "count": item["tokens"]})
        add("UNASSIGNED_POSITIVE_FINDING", label_groups.get(item["finding_label"], []), **item)
    for item in joined.get("diagnostics", []):
        if item["code"] in {"POSITIVE_FINDING_WITHOUT_TOKEN", "INVALID_POSITIVE_TOKEN_LIST"}:
            unattributable.append(deepcopy(item))
    if unattributable:
        for group_reasons in reasons.values():
            group_reasons.append({"code": "UNATTRIBUTABLE_SOURCE_STATE"})
    return diagnostics, reasons, unattributable


def extend_relation(*, doc, snapshot, manifest, binding, manifest_raw, manifest_path, joined):
    """Recompute whole selected-head support/coverage inside the source capture snapshot."""
    normative, table, taxonomy_raw = load_normative(snapshot)
    identities = doc["normative"]
    _require(isinstance(identities, dict)
             and set(identities) == {"binding_sha256", "registry_sha256", "amendments_sha256"}
             and identities["binding_sha256"] == PINS["binding.json"])
    normal = normative["normal_study_rule"]
    rule = binding["bindings"]["negative_category_key"]
    _require(rule["tier"] == normal["tier"] and rule["bound"] == normal["expected_bound"])
    root = repo_root()
    amendment = snapshot.capture(root / "protocol/amendments.md", digest=identities["amendments_sha256"], decode=True)
    _require(any(line.startswith("| 2026-10-22 |") and "Table A.1" in line and "E2N_NORMAL_STUDY" in line
                 for line in amendment.decode("utf-8").splitlines()))
    names = ("configs/base_model/classifier.yaml", "registry/semantic_registry.yaml")
    hashes = manifest["publication_identity"]["configuration_sources"]
    policy_raw = snapshot.capture(root / names[0], digest=hashes[names[0]], decode=True)
    _require(identities["registry_sha256"] == hashes[names[1]])
    snapshot.capture(root / names[1], digest=identities["registry_sha256"])
    registry = load_registry()
    files = manifest["files"]
    normalized = "normalized_padchest_gr_train.jsonl"
    labels_name = "train/Y_padchest_gr.parquet"
    records_raw = snapshot.capture(manifest_path.parent / normalized, digest=files[normalized], decode=True)
    labels_raw = snapshot.capture(manifest_path.parent / labels_name, digest=files[labels_name], decode=True)
    records = [_json(line) for line in records_raw.splitlines()]
    labels = pq.read_table(pa.BufferReader(labels_raw))
    # The positive-only relationship is mechanically derived from the pinned
    # parser/independent constant above. Negative/N/A stays separate metadata.
    relationship = {"schema": "cxr_audit.s01_category_finding_relationship/1",
                    "source_s01_manifest_sha256": doc["inputs"]["manifest"]["sha256"],
                    "taxonomy_source_sha256": PINS["Table_A1.html"],
                    "taxonomy_release": "arXiv:2411.05085", "taxonomy_version": "v1 Table A.1",
                    "category_finding_labels": table}
    inventory = build_head_candidate_inventory(
        manifest_raw=manifest_raw, records=records, labels=labels, registry=registry,
        expected_policy={"min_positive_train_studies": yaml.safe_load(policy_raw)["heads"]["min_positive_train_studies"]},
        relationship_raw=json.dumps(relationship).encode(), taxonomy_raw=taxonomy_raw)
    pair_diagnostics, reasons, unattributable = relate_pairs(joined, table, manifest["head_definitions"])
    for head in inventory["head_definitions"]:
        if head["kind"] == "core":
            # Core is defined by exact registry tokens, not a paper category.
            # Unattributable source states still block it with every other head.
            head["unresolved_reasons"] = ([{"code": "UNATTRIBUTABLE_SOURCE_STATE"}] if unattributable else [])
            head["mapping_status"] = "UNRESOLVED" if unattributable else "CORE_REGISTRY_ENDPOINT_NOT_ACCEPTED"
            continue
        category = head["source_category"]
        for diagnostic in inventory["diagnostics"]:
            if diagnostic.get("head") == head["id"]:
                reasons[category].append(deepcopy(diagnostic))
        head["unresolved_reasons"] = reasons[category]
        head["mapping_status"] = "UNRESOLVED" if reasons[category] else "PUBLIC_MAPPING_ONLY_NOT_ACCEPTED"
    return {"schema": "cxr_audit.synthetic_source_join_inspection/2",
            "status": "PINNED_TAXONOMY_RELATION_INSPECTED_NOT_ACCEPTED",
            "normative_bindings": {**identities, "files": deepcopy(PINS),
                                   "decoder_sha256": normative["decoder"]["sha256"]},
            "normal_study_rule": deepcopy(normal), "normal_publication_metadata": {"group": "Negative", "finding": "N/A"},
            "relationship": relationship, "head_candidate_inventory": inventory,
            "source_normative_diagnostics": pair_diagnostics,
            "unattributable_unresolved": unattributable,
            "unresolved_selected_heads": [h["id"] for h in inventory["head_definitions"] if h["unresolved_reasons"]],
            "unresolved_selected_categories": [g for g in reasons if reasons[g]],
            "source_format_authority": "PENDING_SOURCE_CONTRACT",
            "negative_row_authority": "PENDING_SOURCE_CONTRACT",
            "computational_QC_accepted": False, "final_acceptance": False,
            "shared_acceptance_available": False, "whole_frozen_heads_withheld": True}
