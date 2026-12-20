"""Pure S01 B/provenance closure; no source authentication, QC approval or admission."""
from __future__ import annotations

import json
import math
from typing import Any

from cxr_audit.provenance.hashing import hash_ids, is_sha256, sha256_json
from cxr_audit.semantics.registry import allowed_evidence

# build_b.extract computes these fields after copying the normalized metadata.
# Mask presence and stored Dice remain independently checkable without arrays.
DERIVED_MASK_METADATA = frozenset({"mask_available", "mask_dice_rca_mean", "mask_qc_pass", "mask_ctr_proxy"})


class S01InventoryError(PermissionError):
    """Bound B, configuration or per-cell lineage disagrees with its inventory."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise S01InventoryError(message)


def _same(actual, expected) -> bool:
    try:
        return sha256_json(actual) == sha256_json(expected)
    except (TypeError, ValueError, UnicodeError):
        raise S01InventoryError("S01 inventory contains an invalid typed JSON value") from None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "S01 lineage JSON contains repeated fields")
        result[key] = value
    return result


def _nonfinite(_):
    raise S01InventoryError("S01 lineage JSON contains a nonfinite value")


def _finite_float(value):
    number = float(value)
    _require(math.isfinite(number), "S01 lineage JSON contains a nonfinite value")
    return number


def _lineage(raw):
    try:
        result = json.loads(raw, object_pairs_hook=_unique, parse_constant=_nonfinite, parse_float=_finite_float)
    except (TypeError, ValueError, UnicodeError):
        raise S01InventoryError("S01 lineage is not valid JSON") from None
    _require(isinstance(result, dict), "S01 lineage must be a JSON object")
    return result


def _expected_b_schema(registry):
    """The Bv2 typed contract, using only the already captured registry argument."""
    import pyarrow as pa

    types = {"string": pa.string(), "bool": pa.bool_(), "int32": pa.int32(), "float64": pa.float64()}
    fields = [pa.field(name, types[spec["dtype"]], nullable=not spec.get("required", False))
              for name, spec in registry["metadata_columns"].items()]
    for feature in registry["features"]:
        fields.extend((pa.field(feature["name"] + "__value", types[feature["dtype"]]),
                       pa.field(feature["name"] + "__state", pa.string(), nullable=False),
                       pa.field(feature["name"] + "__evidence", pa.string())))
    return pa.schema(fields, metadata={b"registry_version": b"4.0.0", b"cohort": b"padchest_gr"})


def verify_s01_inventory(manifest: dict[str, Any], config: dict[str, Any], schema_document: dict[str, Any],
                         records: list[dict[str, Any]], table, provenance, *, registry: dict[str, Any]) -> dict[str, int]:
    """Check the existing Bv2 schema, bound training rows and all 98 lineage cells per study.

    Source references and annotation locators are compared as data, never opened.
    Mask presence, stored Dice and absent-mask defaults bind to the normalized
    record. This does not rederive mask pixels, QC/CTR, B semantics or the core endpoint.
    """
    import pyarrow as pa

    _require(isinstance(registry, dict) and registry.get("registry_version") == "4.0.0",
             "S01 inventory requires the bound version-4 registry")
    metadata = registry["metadata_columns"]
    features = {feature["name"]: feature for feature in registry["features"]}
    _require(len(metadata) == 23 and len(registry["features"]) == len(features) == 75
             and not set(metadata) & set(features), "S01 registry cell inventory differs")
    digest = sha256_json(registry)
    identity = manifest.get("publication_identity")
    _require(isinstance(identity, dict) and isinstance(config, dict)
             and manifest.get("registry_hash_encoding") == "sha256_json_loaded_registry"
             and all(value == digest for value in (manifest.get("registry_sha256"), config.get("registry_sha256"),
                                                   identity.get("registry_sha256"))),
             "S01 registry hashes differ between captured registry, manifest, configuration and publication identity")
    for name, key in (("bindings_sha256", "source_binding_sha256"), ("split_config_sha256", "split_config_sha256"),
                      ("mask_policy_sha256", "mask_policy_sha256")):
        _require(is_sha256(config.get(name)) and config[name] == identity.get(key)
                 and (name == "bindings_sha256" or config[name] == manifest.get(name)),
                 "S01 configuration bindings differ from the manifest or publication identity")
    _require(_same(config.get("mask_policy_sha256"), sha256_json(config.get("mask_policy"))),
             "S01 mask policy differs from its canonical hash")
    supported = config.get("supported_features")
    _require(isinstance(supported, list) and all(isinstance(name, str) and name in features for name in supported)
             and len(set(supported)) == len(supported)
             and all(allowed_evidence(features[name], "padchest_gr") for name in supported),
             "S01 supported-feature inventory is malformed or disallowed for its cohort")
    _require(isinstance(records, list) and records and type(manifest.get("included")) is int
             and len(records) == manifest["included"], "S01 normalized and B population differs")
    ids = []
    by_sample = {}
    finding_inventory = {}
    for record in records:
        _require(isinstance(record, dict) and isinstance(record.get("meta"), dict), "S01 normalized metadata is malformed")
        meta = record["meta"]
        sid = meta.get("sample_id")
        _require(isinstance(sid, str) and sid.startswith("padchest_gr/") and sid != "padchest_gr/"
                 and meta.get("dataset") == "padchest_gr" and meta.get("split") == "train"
                 and isinstance(config.get("dataset_version"), str) and bool(config["dataset_version"])
                 and meta.get("dataset_version") == config["dataset_version"]
                 and _same(record.get("supported_features"), supported)
                 and isinstance(record.get("source_refs"), list) and isinstance(record.get("annotation_locator"), str),
                 "S01 normalized scope, version or source metadata differs")
        findings = record.get("findings")
        _require(isinstance(findings, list) and all(isinstance(item, dict)
                 and isinstance(item.get("finding_id"), str) and item["finding_id"] for item in findings),
                 "S01 normalized finding inventory is malformed")
        identifiers = [item["finding_id"] for item in findings]
        _require(len(set(identifiers)) == len(identifiers), "S01 normalized finding inventory is repeated")
        finding_inventory[sid] = set(identifiers)
        if record.get("negative_inventory_tier") == "E2N_NORMAL_STUDY" and meta.get("source_class") == "Normal":
            finding_inventory[sid].add("normal-category")
        ids.append(sid)
        by_sample[sid] = record
    _require(ids == sorted(set(ids)) and hash_ids(ids) == manifest.get("ordered_row_sha256")
             and manifest.get("ordered_row_hash_encoding") == "utf8_newline_join_no_trailing_newline",
             "S01 normalized rows are not unique, ordered and hash-bound")
    entry = manifest.get("partition_files", {}).get("train", {}).get("B_padchest_gr.parquet")
    _require(isinstance(entry, dict) and set(entry) == {"sha256", "ordered_row_sha256", "rows"}
             and is_sha256(entry["sha256"]) and entry["sha256"] == manifest["files"].get("train/B_padchest_gr.parquet")
             and type(entry["rows"]) is int and entry["rows"] == len(ids)
             and entry["ordered_row_sha256"] == manifest["ordered_row_sha256"], "S01 B partition identity differs")
    expected_schema = _expected_b_schema(registry)
    expected_document = {"registry_version": "4.0.0", "fields": [
        {"name": field.name, "type": str(field.type), "nullable": field.nullable} for field in expected_schema]}
    _require(_same(schema_document, expected_document), "S01 B schema sidecar differs from the bound registry")
    _require(isinstance(table, pa.Table) and table.schema.equals(expected_schema, check_metadata=True)
             and len(table) == len(ids), "S01 B Arrow schema, metadata or row count differs")
    table.validate(full=True)
    for field in expected_schema:
        _require(field.nullable or table[field.name].null_count == 0, "S01 B contains a null required value")
        if pa.types.is_floating(field.type):
            _require(all(value is None or math.isfinite(value) for value in table[field.name].to_pylist()),
                     "S01 B contains a nonfinite numeric value")
    rows = table.to_pylist()
    _require([row["sample_id"] for row in rows] == ids, "S01 B rows differ from the exact normalized order")
    for row, record in zip(rows, records, strict=True):
        for name, specification in metadata.items():
            value = row[name]
            _require(not specification.get("required") or bool(value), "S01 B required metadata is empty")
            _require("enum" not in specification or value in specification["enum"], "S01 B metadata enumeration differs")
            if name not in DERIVED_MASK_METADATA:
                _require(_same(value, record["meta"].get(name)), "S01 B metadata differs from its exact normalized row")
        mask = record.get("mask_record")
        _require(row["mask_available"] is (mask is not None), "S01 mask availability differs from its normalized record")
        if mask is None:
            _require(_same([row[name] for name in ("mask_available", "mask_dice_rca_mean", "mask_qc_pass", "mask_ctr_proxy")],
                           [False, None, False, None]), "S01 absent-mask metadata differs from producer defaults")
        else:
            _require(isinstance(mask, dict) and "dice_rca_mean" in mask
                     and _same(row["mask_dice_rca_mean"], mask["dice_rca_mean"]),
                     "S01 stored mask Dice differs from its normalized record")
        for name, feature in features.items():
            value, state, tier = (row[name + suffix] for suffix in ("__value", "__state", "__evidence"))
            allowed = allowed_evidence(feature, "padchest_gr")
            _require(state in registry["states"] and (state == "OBSERVED") == (value is not None),
                     "S01 B semantic state/null contract differs")
            _require((state == "UNSUPPORTED") == (tier == "E5_UNSUPPORTED")
                     and (state in {"OBSERVED", "UNSUPPORTED"} or tier is None),
                     "S01 B state/evidence coupling differs from the existing extractor")
            _require((tier in {None, "E5_UNSUPPORTED"} or tier in allowed) and (state != "OBSERVED" or tier in allowed),
                     "S01 B evidence is disallowed for its feature and cohort")
            _require((bool(allowed) and name in supported) or (state == "UNSUPPORTED" and tier == "E5_UNSUPPORTED"),
                     "S01 B materializes a feature absent from its supported cohort inventory")
    lineage_schema = pa.schema([("sample_id", pa.string()), ("feature", pa.string()), ("lineage_json", pa.string())])
    names = set(metadata) | set(features)
    _require(isinstance(provenance, pa.Table) and provenance.schema.equals(lineage_schema, check_metadata=True)
             and len(provenance) == len(ids) * len(names), "S01 provenance schema or 98-cell population differs")
    provenance.validate(full=True)
    b_rows = dict(zip(ids, rows, strict=True))
    seen = set()
    source_keys = {"source_refs", "annotation_locator"}
    feature_keys = source_keys | {"state", "evidence_tier", "finding_ids", "algorithm_id", "upstream_reader_tier"}
    for cell in provenance.to_pylist():
        sid, name = cell["sample_id"], cell["feature"]
        pair = (sid, name)
        _require(sid in by_sample and name in names and pair not in seen, "S01 provenance has a foreign, repeated or missing cell")
        seen.add(pair)
        lineage = _lineage(cell["lineage_json"])
        record = by_sample[sid]
        _require(source_keys <= lineage.keys() and _same(lineage["source_refs"], record["source_refs"])
                 and _same(lineage["annotation_locator"], record["annotation_locator"]),
                 "S01 lineage source references or annotation locator differs from its normalized row")
        if name in metadata:
            expected_keys = source_keys | ({"mask_qc"} if name == "mask_available" else set())
            _require(set(lineage) == expected_keys and (name != "mask_available" or isinstance(lineage["mask_qc"], dict)),
                     "S01 metadata lineage fields differ from the existing producer")
        else:
            feature = features[name]
            finding_ids = lineage.get("finding_ids")
            _require(feature_keys <= lineage.keys() <= feature_keys | {"assertion_evidence_tiers", "mask_qc"}
                     and isinstance(finding_ids, list) and all(isinstance(value, str) for value in finding_ids)
                     and finding_ids == sorted(set(finding_ids)) and set(finding_ids) <= finding_inventory[sid],
                     "S01 feature lineage fields or finding inventory differs")
            if "assertion_evidence_tiers" in lineage:
                tiers = lineage["assertion_evidence_tiers"]
                _require(isinstance(tiers, list) and all(isinstance(tier, str)
                         and tier in allowed_evidence(feature, "padchest_gr") for tier in tiers)
                         and tiers == sorted(set(tiers)), "S01 assertion lineage evidence inventory differs")
            if "mask_qc" in lineage:
                _require(isinstance(lineage["mask_qc"], dict), "S01 mask lineage QC metadata is malformed")
            row = b_rows[sid]
            tier = row[name + "__evidence"]
            upstream = "E1_EXISTING_READER" if tier in {"E3_BOX_GEOMETRY", "E3M_MASK_GEOMETRY"} and finding_ids else None
            _require(_same(lineage["state"], row[name + "__state"]) and _same(lineage["evidence_tier"], tier)
                     and _same(lineage["algorithm_id"], feature.get("algorithm_id"))
                     and _same(lineage["upstream_reader_tier"], upstream), "S01 lineage state, evidence or algorithm differs from B/registry")
    return {"rows": len(ids), "B_columns": len(expected_schema), "provenance_cells": len(seen)}
